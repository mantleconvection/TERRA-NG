#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

#include "communication/shell/communication.hpp"
#include "communication/shell/redistribute.hpp"
#include "fe/strong_algebraic_dirichlet_enforcement.hpp"
#include "fe/strong_algebraic_freeslip_enforcement.hpp"
#include "fe/wedge/integrands.hpp"
#include "fe/wedge/operators/shell/epsilon_divdiv_stokes.hpp"
#include "fe/wedge/operators/shell/kmass.hpp"
#include "fe/wedge/operators/shell/mass.hpp"
#include "fe/wedge/operators/shell/prolongation_constant.hpp"
#include "fe/wedge/operators/shell/restriction_constant.hpp"
#include "fe/wedge/operators/shell/stokes.hpp"
#include "fe/wedge/operators/shell/unsteady_advection_diffusion_supg_kerngen.hpp"
#include "fe/wedge/operators/shell/vector_mass.hpp"
#include "geophysics/viscosity/viscosity_interpolation.hpp"
#include "grid/grid_types.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "io/xdmf.hpp"
#include "kernels/common/grid_operations.hpp"
#include "linalg/diagonally_scaled_operator.hpp"
#include "linalg/solvers/block_preconditioner_2x2.hpp"
#include "linalg/solvers/chebyshev.hpp"
#include "linalg/solvers/diagonal_solver.hpp"
#include "linalg/solvers/fgmres.hpp"
#include "linalg/solvers/gca/gca.hpp"
#include "linalg/solvers/jacobi.hpp"
#include "linalg/solvers/multigrid.hpp"
#include "linalg/solvers/pcg.hpp"
#include "linalg/solvers/power_iteration.hpp"
#include "linalg/vector_w1_iso_w2_w1.hpp"
#include "mpi/mpi.hpp"
#include "shell/spherical_harmonics.hpp"
#include "src/build_radii.hpp"
#include "src/diagnostics.hpp"
#include "src/energy_solver.hpp"
#include "src/hbm_probe.hpp"
#include "src/interpolators.hpp"
#include "src/io.hpp"
#include "src/parameters.hpp"
#include "src/pda_utils.hpp"
#include "src/plates.hpp"
#include "src/stokes_solver.hpp"
#include "src/temperature_init.hpp"
#include "src/utils/energy_coefficients.hpp"
#include "util/bit_masking.hpp"
#include "util/filesystem.hpp"
#include "util/logging.hpp"
#include "util/result.hpp"
#include "util/table.hpp"
#include "util/timer.hpp"

using ScalarType = double;

namespace terra::mantlecirculation {

using grid::Grid2DDataScalar;
using grid::Grid3DDataScalar;
using grid::Grid3DDataVec;
using grid::Grid4DDataScalar;
using grid::Grid4DDataVec;
using grid::shell::DistributedDomain;
using grid::shell::DomainInfo;
using grid::shell::SubdomainInfo;
using linalg::VectorW1IsoW2W1;
using linalg::VectorW1Scalar;
using linalg::VectorW1Vec;
using linalg::solvers::TwoGridGCA;
using terra::kernels::common::scale;
using util::logroot;
using util::Ok;
using util::Result;

using grid::shell::BoundaryConditions;
using grid::shell::BoundaryConditionFlag::DIRICHLET;
using grid::shell::BoundaryConditionFlag::FREESLIP;
using grid::shell::BoundaryConditionFlag::NEUMANN;
using grid::shell::ShellBoundaryFlag::BOUNDARY;
using grid::shell::ShellBoundaryFlag::CMB;
using grid::shell::ShellBoundaryFlag::SURFACE;

Result<> run( const Parameters& prm )
{
    auto table = std::make_shared< util::Table >();

    if ( const auto create_directories_result = create_output_directories( prm.io_parameters );
         create_directories_result.is_err() )
    {
        return create_directories_result.error();
    }

    // Set up domains and masks (node ownership and boundary) for all levels.
    //
    // What do the various level indices mean?
    //
    // The refinement levels from the parameter file determine the global number of micro-elements, regardless
    // of the number of subdomains. Then subdomain refinement is applied. In order to refine the domain into
    // subdomains, the global refinement level must be greater or equal to the subdomain refinement level
    // (since we cannot split micro elements).
    //
    // Since we store various things in std::vectors, the indexing therein always starts with 0.
    // That may not be equal to the coarsest refinement level. So the index in the std::vectors must be set to
    //
    //   idx = refinement_level - min_refinement_level
    //
    // Better not mix that up.

    std::vector< std::shared_ptr< DistributedDomain > >               domains;
    std::vector< Grid3DDataVec< ScalarType, 3 > >                     coords_shell;
    std::vector< Grid2DDataScalar< ScalarType > >                     coords_radii;
    std::vector< Grid4DDataScalar< grid::NodeOwnershipFlag > >        ownership_mask_data;
    std::vector< Grid4DDataScalar< grid::shell::ShellBoundaryFlag > > boundary_mask_data;

    const int lat_sdr = ( prm.mesh_parameters.lat_sdr >= 0 ) ? prm.mesh_parameters.lat_sdr :
                                                               prm.mesh_parameters.refinement_level_subdomains;
    const int rad_sdr = ( prm.mesh_parameters.rad_sdr >= 0 ) ? prm.mesh_parameters.rad_sdr :
                                                               prm.mesh_parameters.refinement_level_subdomains;

    // MG-level communicator + subdomain-to-rank ladder for the (optional) MG
    // preconditioner agglomeration.  Every DistributedDomain built below is
    // created on its level's sub-comm, so all downstream Stokes objects (eta,
    // A_c, smoothers, inverse_diagonals, coarse_grid_solver, tmp_mg_*)
    // automatically live on the correct communicator.  StokesContext consumes
    // the same `agglom` for its upper-comm meshes and Redistribute plans.
    MGAgglomeration agglom( prm );

    for ( int level = prm.mesh_parameters.refinement_level_mesh_min;
          level <= prm.mesh_parameters.refinement_level_mesh_max;
          level++ )
    {
        const int idx       = level - prm.mesh_parameters.refinement_level_mesh_min;
        const int lat_level = level;
        const int rad_level = level + prm.mesh_parameters.radial_extra_levels;

        domains.push_back( std::make_shared< DistributedDomain >( DistributedDomain::create_uniform_on_comm(
            agglom.comm( idx ),
            lat_level,
            build_shell_radii< double >( prm.mesh_parameters, ( 1 << rad_level ) + 1 ),
            lat_sdr,
            rad_sdr,
            agglom.subdomain_fn( idx ) ) ) );
        coords_shell.push_back(
            grid::shell::subdomain_unit_sphere_single_shell_coords< ScalarType >( ( *domains[idx] ) ) );
        coords_radii.push_back( grid::shell::subdomain_shell_radii< ScalarType >( ( *domains[idx] ) ) );
        ownership_mask_data.push_back( grid::setup_node_ownership_mask_data( ( *domains[idx] ) ) );
        boundary_mask_data.push_back( grid::shell::setup_boundary_mask_data( ( *domains[idx] ) ) );
    }

    const auto subdomain_distr = grid::shell::subdomain_distribution( ( *domains.back() ) );
    logroot << "Subdomain distribution (subdomains per MPI process): \n";
    logroot << " - total: " << subdomain_distr.total << "\n";
    logroot << " - min:   " << subdomain_distr.min << "\n";
    logroot << " - avg:   " << subdomain_distr.avg << "\n";
    logroot << " - max:   " << subdomain_distr.max << "\n\n";

    const int  num_levels     = domains.size();
    const auto velocity_level = num_levels - 1;
    const auto pressure_level = num_levels - 2;

    Grid2DDataScalar< int > subdomain_shell_idx = grid::shell::subdomain_shell_idx( ( *domains[velocity_level] ) );

    // Set up the prognostic W1 temperature.
    VectorW1Scalar< ScalarType > T( "T", ( *domains[velocity_level] ), ownership_mask_data[velocity_level] );
    VectorW1Scalar< ScalarType > Tdev( "Tdev", ( *domains[velocity_level] ), ownership_mask_data[velocity_level] );

    // True when compressibility is on and any PDA form is used.
    const bool pda_form =
        ( prm.physics_parameters.compressible &&
          ( prm.physics_parameters.compressible_form == CompressibleForm::PDA ||
            prm.physics_parameters.compressible_form == CompressibleForm::PDA_ENTROPY ) );

    // Optional PDA class constructor
    std::optional< PDAManager< ScalarType > > pda;

    if ( pda_form )
    {
        pda.emplace( *domains[velocity_level], coords_radii[velocity_level], ownership_mask_data[velocity_level], prm );
    }

    // Radial parameter profiles
    Grid2DDataScalar< ScalarType > T_ref(
        "T_ref", coords_radii[velocity_level].extent( 0 ), coords_radii[velocity_level].extent( 1 ) );
    Grid2DDataScalar< ScalarType > rho_profile(
        "rho_profile", coords_radii[velocity_level].extent( 0 ), coords_radii[velocity_level].extent( 1 ) );
    Grid2DDataScalar< ScalarType > alpha_profile(
        "alpha_profile", coords_radii[velocity_level].extent( 0 ), coords_radii[velocity_level].extent( 1 ) );
    Grid2DDataScalar< ScalarType > cp_profile(
        "cp_profile", coords_radii[velocity_level].extent( 0 ), coords_radii[velocity_level].extent( 1 ) );

    // Counting DoFs.
    int world_size = mpi::num_processes();

    const auto num_dofs_fe_scalar =
        kernels::common::count_masked< long >( ownership_mask_data[num_levels - 1], grid::NodeOwnershipFlag::OWNED );
    const auto num_dofs_velocity = 3 * num_dofs_fe_scalar;
    const auto num_dofs_pressure =
        kernels::common::count_masked< long >( ownership_mask_data[num_levels - 2], grid::NodeOwnershipFlag::OWNED );
    const auto num_dofs_temperature = domains[velocity_level]->domain_info().num_global_micro_hex_cells();

    logroot << "Degrees of freedom in (T,u,p) = (" << num_dofs_temperature << ", " << num_dofs_velocity << ", "
            << num_dofs_pressure << ")" << std::endl;
    logroot << "Avg DoFs/process in (T,u,p)   = (" << num_dofs_temperature / world_size << ", "
            << num_dofs_velocity / world_size << ", " << num_dofs_pressure / world_size << ")" << std::endl;

    // Logging nondimensional numbers
    logroot << "\n----------Simulation parameters-----------" << std::endl;
    if ( pda_form )
        logroot << "Rayleigh number (PDA): " << prm.physics_parameters.pda_parameters.rayleigh_number_pda << std::endl;
    else
        logroot << "Rayleigh number: " << prm.physics_parameters.rayleigh_number << std::endl;
    logroot << "Peclet number: " << prm.physics_parameters.peclet_number << std::endl;
    logroot << "Reference viscosity: " << prm.physics_parameters.viscosity_parameters.reference_viscosity << std::endl;
    logroot << "Thermal diffusivity: " << prm.physics_parameters.thermal_diffusivity_dim << std::endl;
    if ( !prm.devel_parameters.nondimensional_input )
        logroot << "Characteristic velocity: " << prm.physics_parameters.characteristic_velocity << std::endl;
    logroot << "------------------------------------------\n" << std::endl;

    // Fill radial profile arrays
    radial_profile_init(
        T_ref, rho_profile, alpha_profile, cp_profile, *domains[velocity_level], coords_radii[velocity_level], prm );

    // Setting up Stokes velocity boundary conditions.
    //
    // We can choose either no-slip or free-slip.
    // Plates are also a Dirichlet BC.
    BoundaryConditions bcs = {
        { CMB, DIRICHLET },
        { SURFACE, DIRICHLET },
    };

    if ( prm.boundary_parameters.velocity_bc_cmb == BoundaryConditionsParameters::VelocityBC::FREE_SLIP )
    {
        grid::shell::set_boundary_condition_flag( bcs, CMB, FREESLIP );
    }

    if ( prm.boundary_parameters.velocity_bc_surface == BoundaryConditionsParameters::VelocityBC::FREE_SLIP )
    {
        grid::shell::set_boundary_condition_flag( bcs, SURFACE, FREESLIP );
    }

    // ---- Stokes solver context: viscosity hierarchy, GCA, MG, Schur, FGMRES.
    if ( prm.devel_parameters.extended_diagnostics )
        log_hbm( "before StokesContext (domains + grids only)" );

    StokesContext< ScalarType > stokes(
        domains, coords_shell, coords_radii, ownership_mask_data, boundary_mask_data, bcs, agglom, prm, table );

    auto& u = stokes.solution();

    /////////////////////
    /// ENERGY SOLVER ///
    /////////////////////

    logroot << "Setting up energy equation solver ..." << std::endl;

    // Loading checkpoint
    int        timestep_from_checkpoint   = 0;
    ScalarType model_time_from_checkpoint = 0;
    if ( prm.io_parameters.load_checkpoint )
    {
        load_temperature_checkpoint(
            u.block_1(),
            T,
            timestep_from_checkpoint,
            model_time_from_checkpoint,
            ( *domains[velocity_level] ),
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            prm );
    }

    else // no checkpoint
    {
        initialize_temperature_fields(
            T,
            T_ref,
            ( *domains[velocity_level] ),
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            ownership_mask_data[velocity_level],
            boundary_mask_data[velocity_level],
            prm );
    }

    // Update Tdev
    subtract_radial_profile( Tdev, T, T_ref, *domains[velocity_level] );

    // Compute temperature-dependent viscosity
    if ( prm.physics_parameters.viscosity_parameters.law != ViscosityLaw::CONSTANT )
    {
        logroot << "Computing initial temperature-dependent viscosity ..." << std::endl;
        if ( prm.physics_parameters.viscosity_parameters.law == ViscosityLaw::FK_TYPE3 )
        {
            stokes.update_viscosity( Tdev );
        }
        else
        {
            stokes.update_viscosity( T );
        }
    }

    // Initialise density W1 field for PDA from initial temperature via lookup-table
    if ( pda_form )
    {
        pda->update_density_from_table( T );
        // Save density history for first timestep -> density will change after energy solve
        pda->seed_history();
    }

    // Reference conductive temperature profile (also used for the Nusselt number).
    VectorW1Scalar< ScalarType > T_cond( "T_cond", ( *domains[velocity_level] ), ownership_mask_data[velocity_level] );
    compute_reference_conductive_profile(
        T_cond, ( *domains[velocity_level] ), coords_shell[velocity_level], coords_radii[velocity_level], prm );

    table->add_row( {
        { "tag", "setup" },
        { "dofs_velocity", num_dofs_velocity },
        { "dofs_temperature", num_dofs_temperature },
        { "dofs_pressure", num_dofs_pressure },
        { "level_velocity", prm.mesh_parameters.refinement_level_mesh_max },
        { "level_pressure", prm.mesh_parameters.refinement_level_mesh_max - 1 },
    } );

    table->print_pretty();
    table->clear();

    // Setting up XDMF output (serves for both checkpointing and visualization).

    // Initialize two XDMFOutput insances - one at the finest level (velocity_level) and a second optional one if pressure (at pressure_level) is written out.
    // Both are created as std::optional objects so that access syntax remains uniform.
    std::optional< io::XDMFOutput< ScalarType > > xdmf_output;
    std::optional< io::XDMFOutput< ScalarType > > xdmf_output_pressure;

    const auto coords_scale_factor =
        prm.mesh_parameters.mantle_thickness_m /
        prm.mesh_parameters.radius_surface_m; // Used to rescale output coords to unit sphere

    xdmf_output.emplace(
        prm.io_parameters.outdir + "/" + prm.io_parameters.xdmf_dir,
        ( *domains[velocity_level] ),
        coords_shell[velocity_level],
        coords_radii[velocity_level],
        coords_scale_factor );

    xdmf_output->add( T.grid_data() );                 // Temperature
    xdmf_output->add( Tdev.grid_data() );              // Temperature deviation
    xdmf_output->add( u.block_1().grid_data() );       // Velocity
    xdmf_output->add( stokes.eta_fine().grid_data() ); // Viscosity
    if ( pda_form )
    {
        xdmf_output->add( pda->density().grid_data() ); // Density
    }

    if ( prm.io_parameters.output_pressure )
    {
        xdmf_output_pressure.emplace(
            prm.io_parameters.outdir + "/" + prm.io_parameters.xdmf_dir + "_p",
            ( *domains[pressure_level] ),
            coords_shell[pressure_level],
            coords_radii[pressure_level],
            coords_scale_factor );

        xdmf_output_pressure->add( u.block_2().grid_data() ); // Pressure
    }

    // Helper function to gather all xdmf output fields for write_xdmf().
    // Combine with corresponding scaling factor for redimensionalisation and a flag specifying if the nondimensional field should be restored or not.
    auto collect_xdmf_fields = [&]() -> XdmfFields {
        XdmfFields fields;

        fields.scalar_fields = {
            { T.grid_data(), prm.boundary_parameters.delta_T_K, true },
            { Tdev.grid_data(), prm.boundary_parameters.delta_T_K, false },
            { stokes.eta_fine().grid_data(), prm.physics_parameters.viscosity_parameters.reference_viscosity, true },
        };

        fields.vector_fields = {
            { u.block_1().grid_data(), prm.physics_parameters.calc_cm_per_year, true },
        };

        if ( pda_form ) // Add density output
        {
            fields.scalar_fields.push_back(
                { pda->density().grid_data(), prm.physics_parameters.reference_density, true } );
        }

        if ( prm.io_parameters.output_pressure )
        {
            fields.pressure_field.emplace(
                u.block_2().grid_data(),
                prm.physics_parameters.viscosity_parameters.reference_viscosity *
                    prm.physics_parameters.characteristic_velocity / prm.mesh_parameters.mantle_thickness_m,
                true );
        }

        return fields;
    };

    // Store in xdmf output whether their content is dimensional or not.
    xdmf_output->set_is_dimensional( prm.devel_parameters.output_dimensional );

    if ( prm.io_parameters.output_pressure )
    {
        xdmf_output_pressure->set_is_dimensional( prm.devel_parameters.output_dimensional );
    }

    // Initialise and update plates, if applicable
    const ScalarType plate_velocity_nondim_scale =
        ScalarType( 1 ) / ( prm.physics_parameters.characteristic_velocity *
                            prm.boundary_parameters.plate_parameters.plate_velocity_scaling );

    std::shared_ptr< plates::PlateVelocityProvider > oracle;
    std::optional< VectorW1IsoW2W1< ScalarType > >   plate_velocities;

    if ( prm.boundary_parameters.plate_parameters.apply_plate_velocities )
    {
        // Initialise plate velocity grid
        plate_velocities.emplace(
            "plate_velocities",
            *domains[velocity_level],
            *domains[pressure_level],
            ownership_mask_data[velocity_level],
            ownership_mask_data[pressure_level] );

        oracle = initialise_plates(
            prm.boundary_parameters.plate_parameters.plates_topologies_path,
            prm.boundary_parameters.plate_parameters.plates_reconstructions_path );

        // Extract plate velocities at initial_plate_age and pass to stokes solve for dirichlet boundary enforcement.
        extract_plate_velocities(
            static_cast< ScalarType >( prm.boundary_parameters.plate_parameters.initial_plate_age ),
            plate_velocities->block_1().grid_data(),
            *oracle,
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            prm.boundary_parameters.plate_parameters.interpolate_plates_in_time,
            plate_velocity_nondim_scale,
            *domains[velocity_level] );
    }

    // If we start from a checkpoint but it is not supposed to be a continuation of the simulation
    // (continue_simulation == false), determine initial velocities through stokes solve.
    // Else, use the velocities read from checkpoint and skip stokes solve.
    const bool is_continue = prm.io_parameters.load_checkpoint && prm.io_parameters.continue_simulation;
    if ( !is_continue )
    {
        // ----- Initial Stokes solve -----
        logroot << "\n--------- Initial Stokes solve -----------------\n" << std::endl;

        // Pass full 3-D density to Stokes for PDA, else radial density profile.
        if ( pda_form )
            stokes.solve_pda(
                pda->density(),
                pda->drho_dt(), // No density history yet, this should be zeroes.
                plate_velocities,
                /*log_convergence=*/true );

        else
            stokes.solve_tala_or_incompressible(
                Tdev,
                rho_profile,
                alpha_profile,
                plate_velocities,
                prm.physics_parameters.compressible,
                /*log_convergence=*/true );

        if ( prm.devel_parameters.extended_diagnostics )
            log_hbm( "after first Stokes solve (peak)" );
    }

    // Initialise and set timestep and time/age counters.
    // A simulation with plate velocities applied will count plate age
    // backwards in time (from intial_plate_age towards present-day),
    // a simulation without plates will count model time forward in time
    // (starting at 0 or the checkpoint time).
    int        timestep_initial         = 0;
    ScalarType model_time_or_age_nondim = 0;
    ScalarType model_time_or_age_Ma     = 0;

    int output_time      = 0;
    int last_output_time = 0; // Needed if we want to write out every x Ma.
    int last_plate_update_time =
        prm.boundary_parameters.plate_parameters.initial_plate_age; // Needed for discrete plate update intervals

    // Time gets set to initial_plate_age, timestep counter continues if
    // is_continue.
    if ( prm.boundary_parameters.plate_parameters.apply_plate_velocities )
    {
        model_time_or_age_Ma = static_cast< ScalarType >( prm.boundary_parameters.plate_parameters.initial_plate_age );
        model_time_or_age_nondim = model_time_or_age_Ma / prm.physics_parameters.calc_time_Ma;

        if ( is_continue )
        {
            timestep_initial = timestep_from_checkpoint;
        }

        if ( prm.io_parameters.output_per_Ma )
        {
            output_time      = prm.boundary_parameters.plate_parameters.initial_plate_age;
            last_output_time = output_time;
        }
    }

    // Time and timestep continue for is_continue.
    // Both start from 0 otherwise.
    else
    {
        if ( is_continue )
        {
            timestep_initial         = timestep_from_checkpoint;
            model_time_or_age_Ma     = model_time_from_checkpoint;
            model_time_or_age_nondim = model_time_or_age_Ma / prm.physics_parameters.calc_time_Ma;
        }

        if ( prm.io_parameters.output_per_Ma )
        {
            output_time      = static_cast< int >( std::floor( model_time_or_age_Ma ) );
            last_output_time = output_time;
        }
    }

    // Most negative temperature seen so far; only a new record is logged (see the guard below).
    ScalarType T_min_record = ScalarType( 0 );

    // We need some global h. Let's, for simplicity (does not need to be too accurate) just choose the smallest h in
    // radial direction.
    const auto h = grid::shell::min_radial_h( domains[velocity_level]->domain_info().radii() );

    // --- Energy solver (polymorphic dispatch via EnergySolver) ---
    // Construct before the initial XDMF write so that EV's optional
    // nu_h_nodal_view() can be registered with the XDMF output.

    std::unique_ptr< EnergySolver< ScalarType > > energy;
    switch ( prm.energy_solver_parameters.energy_solver )
    {
    case EnergySolverType::SUPG:
        energy = std::make_unique< SUPGSolver< ScalarType > >(
            domains[velocity_level],
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            boundary_mask_data[velocity_level],
            ownership_mask_data[velocity_level],
            u.block_1(),
            T,
            h,
            prm,
            table );
        break;
    case EnergySolverType::ENTROPY_VISCOSITY: {
        using EnergyEqnCoeffT = EnergyEquationCoeffT<
            DiffusionCoefficient,
            InternalHeatingCoefficient,
            AdiabaticCoefficient,
            ShearHeatingCoefficient >;

        const auto diffusion_coefficient = DiffusionCoefficient(
            prm.physics_parameters.peclet_number, rho_profile, cp_profile, coords_radii[velocity_level] );

        const auto internal_heating_coefficient = InternalHeatingCoefficient(
            prm.physics_parameters.internal_heating,
            prm.physics_parameters.h_number,
            cp_profile,
            coords_radii[velocity_level] );

        const auto adiabatic_heating_coefficient = AdiabaticCoefficient(
            prm.physics_parameters.compressible,
            prm.physics_parameters.dissipation_number,
            alpha_profile,
            cp_profile,
            coords_radii[velocity_level] );

        const auto shear_heating_coefficient = ShearHeatingCoefficient(
            prm.physics_parameters.shear_heating,
            prm.physics_parameters.dissipation_number,
            prm.physics_parameters.peclet_number,
            prm.physics_parameters.rayleigh_number,
            rho_profile,
            cp_profile,
            coords_radii[velocity_level] );

        energy = std::make_unique< EVSolver< ScalarType, EnergyEqnCoeffT > >(
            domains[velocity_level],
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            boundary_mask_data[velocity_level],
            ownership_mask_data[velocity_level],
            stokes.eta_fine(),
            u.block_1(),
            T,
            diffusion_coefficient,
            prm.physics_parameters.thermal_diffusivity_nondim,
            internal_heating_coefficient,
            adiabatic_heating_coefficient,
            shear_heating_coefficient,
            h,
            prm,
            table );
    }
    break;
    case EnergySolverType::MMOC: {
        using EnergyEqnCoeffT = EnergyEquationCoeffT<
            DiffusionCoefficient,
            InternalHeatingCoefficient,
            AdiabaticCoefficient,
            ShearHeatingCoefficient >;

        const auto diffusion_coefficient = DiffusionCoefficient(
            prm.physics_parameters.peclet_number, rho_profile, cp_profile, coords_radii[velocity_level] );

        const auto internal_heating_coefficient = InternalHeatingCoefficient(
            prm.physics_parameters.internal_heating,
            prm.physics_parameters.h_number,
            cp_profile,
            coords_radii[velocity_level] );

        const auto adiabatic_heating_coefficient = AdiabaticCoefficient(
            prm.physics_parameters.compressible,
            prm.physics_parameters.dissipation_number,
            alpha_profile,
            cp_profile,
            coords_radii[velocity_level] );

        const auto shear_heating_coefficient = ShearHeatingCoefficient(
            prm.physics_parameters.shear_heating,
            prm.physics_parameters.dissipation_number,
            prm.physics_parameters.peclet_number,
            prm.physics_parameters.rayleigh_number,
            rho_profile,
            cp_profile,
            coords_radii[velocity_level] );

        energy = std::make_unique< MMOCSolver< ScalarType, EnergyEqnCoeffT > >(
            domains[velocity_level],
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            boundary_mask_data[velocity_level],
            ownership_mask_data[velocity_level],
            stokes.eta_fine(),
            u.block_1(),
            T,
            diffusion_coefficient,
            internal_heating_coefficient,
            adiabatic_heating_coefficient,
            shear_heating_coefficient,
            h,
            prm,
            table );
    }
    break;
    }

    // EV-specific: register the W1-projected per-wedge ν_h diagnostic field
    // with XDMF if the energy solver exposes one.  Must happen before any
    // xdmf_output.write() call.
    if ( auto* nu_h_view = energy->nu_h_nodal_view() )
    {
        xdmf_output->add( nu_h_view->grid_data() );
    }

    // Do not write initial XDMF in case continue_simulation and outdir and
    // checkpoint_dir are the same, we do not want to overwrite the checkpoint
    // that is read in.
    const bool same_dir = std::filesystem::weakly_canonical( prm.io_parameters.checkpoint_dir ) ==
                          std::filesystem::weakly_canonical( prm.io_parameters.outdir );
    if ( !prm.io_parameters.no_xdmf && !( is_continue && same_dir ) )
    {
        logroot << "Writing initial XDMF ..." << std::endl;

        // Write to xdmf
        auto fields = collect_xdmf_fields();
        write_xdmf(
            xdmf_output,
            xdmf_output_pressure,
            timestep_initial,
            model_time_or_age_Ma,
            prm.io_parameters.output_per_Ma,
            prm.devel_parameters.output_dimensional,
            fields.scalar_fields,
            fields.vector_fields,
            fields.pressure_field );
    }

    // ---Radial profiles---

    // Scaling factors for redimensionalisation
    ScalarType T_scale   = ScalarType( 1 );
    ScalarType eta_scale = ScalarType( 1 );
    ScalarType u_scale   = ScalarType( 1 );

    // We either want to write out dimensional depth or nondimensional radius
    std::vector< double > radial_coords = domains[velocity_level]->domain_info().radii();
    std::string           radial_label  = "radius";

    if ( prm.devel_parameters.output_dimensional )
    {
        T_scale   = prm.boundary_parameters.delta_T_K;
        eta_scale = prm.physics_parameters.viscosity_parameters.reference_viscosity;
        u_scale   = prm.physics_parameters.calc_cm_per_year;

        // Convert radii to dimensional depth
        std::transform( radial_coords.begin(), radial_coords.end(), radial_coords.begin(), [&]( double r ) {
            return std::max( 0.0, prm.mesh_parameters.radius_surface_m - r * prm.mesh_parameters.mantle_thickness_m );
        } );
        radial_label = "depth";
    }

    // Same logic as initial xdmf write-out.
    if ( !prm.io_parameters.no_radial_profiles && !( is_continue && same_dir ) )
    {
        int out_tag = prm.io_parameters.output_per_Ma ? output_time : timestep_initial;

        logroot << "Writing initial radial profiles ..." << std::endl;
        compute_and_write_radial_profiles( T, subdomain_shell_idx, radial_coords, prm, out_tag, T_scale, radial_label );
        compute_and_write_radial_profiles(
            stokes.eta_fine(), subdomain_shell_idx, radial_coords, prm, out_tag, eta_scale, radial_label );
        compute_and_write_velocity_radial_profiles(
            u.block_1(),
            coords_shell[velocity_level],
            subdomain_shell_idx,
            ( *domains[velocity_level] ),
            radial_coords,
            ownership_mask_data[velocity_level],
            prm,
            out_tag,
            u_scale,
            radial_label );

        // EV-specific diagnostic profiles: per-wedge h_w (geometry-only,
        // available from construction).  lap_T_ is not meaningful before any
        // time step has run, so skip the lap profile here.
        if ( auto* hw_view = energy->h_w_diag_view() )
        {
            compute_and_write_radial_profiles(
                *hw_view, subdomain_shell_idx, domains[velocity_level]->domain_info().radii(), prm, out_tag );
        }
    }

    // Heatflow at timestep 0
    const auto [heatflow_surface_0, heatflow_cmb_0] = compute_heatflow(
        ( *domains[velocity_level] ),
        T,
        coords_shell[velocity_level],
        coords_radii[velocity_level],
        boundary_mask_data[velocity_level],
        ownership_mask_data[velocity_level] );

    log_heatflow(
        heatflow_surface_0,
        heatflow_cmb_0,
        prm.devel_parameters.output_dimensional,
        prm.physics_parameters.calc_heatflow_TW );

    // Constant heatflow from T_cond for Nusselt computation
    const auto [heatflow_surface_ref, heatflow_cmb_ref] = compute_heatflow(
        ( *domains[velocity_level] ),
        T_cond,
        coords_shell[velocity_level],
        coords_radii[velocity_level],
        boundary_mask_data[velocity_level],
        ownership_mask_data[velocity_level] );

    // Compute Nusselt at timestep 0 for diagnostics.
    if ( prm.devel_parameters.extended_diagnostics )
    {
        const auto Nu_top_0 = std::abs( heatflow_surface_0 ) / std::abs( heatflow_surface_ref );

        const auto V_rms_0 = compute_v_rms(
            ( *domains[velocity_level] ), u.block_1(), coords_shell[velocity_level], coords_radii[velocity_level] );
        logroot << "Nu_top (W1) = " << Nu_top_0 << ", V_rms = " << V_rms_0 << "  [timestep 0, before time stepping]"
                << std::endl;
    }

    // Time stepping

    logroot << "Starting time stepping!" << std::endl;
    
    ScalarType dt_prev = ScalarType( 0 ); // needed for pda

    for ( int timestep = timestep_initial + 1; timestep <= prm.time_stepping_parameters.max_timesteps; timestep++ )
    {
        logroot << "\n### Timestep " << timestep << " ###" << std::endl;
        util::Timer timer_timestep( "timestep" );

        const int num_picard = prm.time_stepping_parameters.picard_iterations;

        // Per-step pre-hook (e.g. EV marks ν_h stale here, every step). Always called;
        // the backup copies inside are individually gated on num_picard > 1, so no
        // unallocated backup buffers are touched when there is a single Picard sweep.
        energy->snapshot_for_picard();

        // Compute dt once from current velocity (before Picard loop).
        ScalarType dt = energy->compute_dt( timestep );

        // Plate data extraction before picard loop, will then be written to velocity field every picard iteration.
        bool       end_simulation_after_solve = false;
        ScalarType new_plate_age              = 0;
        if ( prm.boundary_parameters.plate_parameters.apply_plate_velocities )
        {
            // plate_age should never go beyond the specified final_plate_age
            const ScalarType dt_to_final_age =
                ( model_time_or_age_Ma - prm.boundary_parameters.plate_parameters.final_plate_age ) /
                prm.physics_parameters.calc_time_Ma;

            // Explicit last step to deal with floating-point rounding errors around zero
            if ( dt >= dt_to_final_age )
            {
                dt            = dt_to_final_age;
                new_plate_age = prm.boundary_parameters.plate_parameters.final_plate_age;

                logroot << "Last timestep changed to " << dt * prm.physics_parameters.calc_time_Ma
                        << " Ma to hit final plate age." << std::endl;

                end_simulation_after_solve = true;
            }
            else
            {
                new_plate_age = model_time_or_age_Ma - ( prm.energy_solver_parameters.energy_substeps * dt *
                                                         prm.physics_parameters.calc_time_Ma );
            }

            // Update plates every timestep if interpolate_plates_in_time, else update every 1 Ma.
            bool plate_update = true;
            if ( !prm.boundary_parameters.plate_parameters.interpolate_plates_in_time )
            {
                // Don't update if we have not passed at least 1 Ma since last update.
                if ( std::ceil( new_plate_age ) < last_plate_update_time )
                {
                    plate_update           = true;
                    last_plate_update_time = static_cast< int >( std::ceil( new_plate_age ) );
                }
                else
                    plate_update = false;
            }
            if ( plate_update )
            {
                extract_plate_velocities(
                    new_plate_age,
                    plate_velocities->block_1().grid_data(),
                    *oracle,
                    coords_shell[velocity_level],
                    coords_radii[velocity_level],
                    prm.boundary_parameters.plate_parameters.interpolate_plates_in_time,
                    plate_velocity_nondim_scale,
                    *domains[velocity_level] );
            }
        }

        for ( int picard = 0; picard < num_picard; picard++ )
        {
            if ( num_picard > 1 )
                logroot << "--- Picard iteration " << picard << " / " << num_picard << " ---" << std::endl;

            // Restore solver state to start-of-timestep so each Picard iteration redoes
            // the energy update from the same starting point.
            if ( picard > 0 )
            {
                energy->restore_for_picard();
            }

            // --- Energy solve (polymorphic dispatch) ---
            energy->step( dt, /*print_convergence=*/( picard == num_picard - 1 ) );

            // Update Tdev
            subtract_radial_profile( Tdev, T, T_ref, *domains[velocity_level] );

            // Update viscosity from the new temperature field.
            if ( prm.physics_parameters.viscosity_parameters.law == ViscosityLaw::FK_TYPE3 )
            {
                stokes.update_viscosity( Tdev );
            }
            else
            {
                stokes.update_viscosity( T );
            }

            // --- Stokes solve ---
            // Pass 3-D density and its precomputed time-derivative for PDA, radial density profile else.
            if ( pda_form )
            {
                // Update density from tables (pda) -- and compute time-derivative
                pda->update_density_from_table( T );
                pda->compute_density_time_derivative( timestep - timestep_initial, dt, dt_prev );

                stokes.solve_pda(
                    pda->density(),
                    pda->drho_dt(),
                    plate_velocities,
                    /*log_convergence=*/( picard == num_picard - 1 ) );
            }
            else
            {
                stokes.solve_tala_or_incompressible(
                    Tdev,
                    rho_profile,
                    alpha_profile,
                    plate_velocities,
                    prm.physics_parameters.compressible,
                    /*log_convergence=*/( picard == num_picard - 1 ) );
            }

        } // end Picard loop

        // Progress time variables
        // Backwards with plates, forwards without
        if ( prm.boundary_parameters.plate_parameters.apply_plate_velocities )
        {
            model_time_or_age_Ma = new_plate_age;
            // Nondimensional age is not actually used.
        }
        else
        {
            model_time_or_age_nondim += prm.energy_solver_parameters.energy_substeps * dt;
            model_time_or_age_Ma = model_time_or_age_nondim * prm.physics_parameters.calc_time_Ma;
        }

        // Update density history and store previous timestep length for pda
        dt_prev = prm.energy_solver_parameters.energy_substeps * dt;
        if ( pda_form )
        {
            pda->shift_history();
        }

        // Output stuff, logging etc.

        table->add_row( {} );

        output_time = prm.boundary_parameters.plate_parameters.apply_plate_velocities ?
                          static_cast< int >( std::ceil( model_time_or_age_Ma ) ) :
                          static_cast< int >( std::floor( model_time_or_age_Ma ) );

        bool write_output = false;
        if ( prm.io_parameters.output_per_Ma )
        {
            if ( std::abs( output_time - last_output_time ) >= prm.io_parameters.output_frequency )
            {
                write_output     = true;
                last_output_time = output_time;
            }
        }
        else
        {
            write_output = ( ( timestep - timestep_initial ) % prm.io_parameters.output_frequency == 0 );
        }

        if ( write_output && !prm.io_parameters.no_xdmf )
        {
            // Write to xdmf
            auto fields = collect_xdmf_fields();

            write_xdmf(
                xdmf_output,
                xdmf_output_pressure,
                timestep,
                model_time_or_age_Ma,
                prm.io_parameters.output_per_Ma,
                prm.devel_parameters.output_dimensional,
                fields.scalar_fields,
                fields.vector_fields,
                fields.pressure_field );
        }

        int out_tag = prm.io_parameters.output_per_Ma ? output_time : timestep;

        // Energy-solver-specific diagnostics dump first — refreshes EV
        // diagnostic views (lap_diag_) so the radial-profile pass below sees
        // up-to-date data.
        if ( write_output )
        {
            energy->dump_diagnostics( out_tag, prm.io_parameters.outdir );
        }

        if ( write_output && !prm.io_parameters.no_radial_profiles )
        {
            logroot << "Writing radial profiles ..." << std::endl;
            compute_and_write_radial_profiles(
                T, subdomain_shell_idx, radial_coords, prm, out_tag, T_scale, radial_label );
            compute_and_write_radial_profiles(
                stokes.eta_fine(), subdomain_shell_idx, radial_coords, prm, out_tag, eta_scale, radial_label );
            compute_and_write_velocity_radial_profiles(
                u.block_1(),
                coords_shell[velocity_level],
                subdomain_shell_idx,
                ( *domains[velocity_level] ),
                radial_coords,
                ownership_mask_data[velocity_level],
                prm,
                out_tag,
                u_scale,
                radial_label );

            // EV-specific diagnostic profiles (refreshed by dump_diagnostics).
            if ( auto* lap_view = energy->lap_diag_view() )
            {
                compute_and_write_radial_profiles(
                    *lap_view, subdomain_shell_idx, domains[velocity_level]->domain_info().radii(), prm, out_tag );
            }
            if ( auto* hw_view = energy->h_w_diag_view() )
            {
                compute_and_write_radial_profiles(
                    *hw_view, subdomain_shell_idx, domains[velocity_level]->domain_info().radii(), prm, out_tag );
            }
        }

        // Heatflow computation
        const auto [heatflow_surface, heatflow_cmb] = compute_heatflow(
            ( *domains[velocity_level] ),
            T,
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            boundary_mask_data[velocity_level],
            ownership_mask_data[velocity_level] );

        log_heatflow(
            heatflow_surface,
            heatflow_cmb,
            prm.devel_parameters.output_dimensional,
            prm.physics_parameters.calc_heatflow_TW );

        // Nusselt number: computed and appended to <outdir>/nu.csv at the
        // same cadence as XDMF output (output_frequency).
        if ( write_output && prm.devel_parameters.extended_diagnostics )
        {
            const auto Nu_top = std::abs( heatflow_surface ) / std::abs( heatflow_surface_ref );

            const auto V_rms = compute_v_rms(
                ( *domains[velocity_level] ), u.block_1(), coords_shell[velocity_level], coords_radii[velocity_level] );
            if ( timestep % 10 == 0 )
            {
                logroot << "Nu_top (W1) = " << Nu_top << ", V_rms = " << V_rms << std::endl;
            }
            // Per-step CSV. simulated_time is updated below; the value here is
            // the time at the *end* of this step (current T just solved).
            if ( mpi::rank() == 0 )
            {
                const std::string path = prm.io_parameters.outdir + "/nu.csv";
                std::ofstream     out( path, std::ios::app );
                if ( out.tellp() == 0 )
                {
                    out << "timestep,sim_time,Nu_top_W1,V_rms\n";
                }
                const double t_end_of_step =
                    model_time_or_age_nondim + prm.energy_solver_parameters.energy_substeps * dt;
                out << timestep << "," << t_end_of_step << "," << Nu_top << ","
                    << "," << V_rms << "\n";
            }
        }

        // Log time progress
        if ( prm.boundary_parameters.plate_parameters.apply_plate_velocities )
        {
            logroot << "Model plate age: " << model_time_or_age_Ma << " Ma" << std::endl;
            logroot << " Stopping at " << prm.boundary_parameters.plate_parameters.final_plate_age << " Ma, "
                    << std::round(
                           ( prm.boundary_parameters.plate_parameters.initial_plate_age - model_time_or_age_Ma ) /
                           ( prm.boundary_parameters.plate_parameters.initial_plate_age -
                             prm.boundary_parameters.plate_parameters.final_plate_age ) *
                           1000.0 ) /
                           10.0
                    << "% done." << std::endl;
        }
        else
        {
            if ( prm.devel_parameters.output_dimensional )
            {
                logroot << "Simulated time: " << model_time_or_age_Ma << " Ma" << std::endl;
                logroot << "  Stopping at " << prm.time_stepping_parameters.t_end_Ma << " Ma, ";
            }
            else
            {
                logroot << "Simulated time: " << model_time_or_age_nondim << std::endl;
                logroot << "Stopping at nondimensional time " << prm.time_stepping_parameters.t_end << ", ";
            }
            logroot << std::round( model_time_or_age_nondim / prm.time_stepping_parameters.t_end * 1000.0 ) / 10.0
                    << "% done." << std::endl;
        }

        // Memory footprint
        if ( prm.devel_parameters.extended_diagnostics )
            log_hbm( "after timestep " + std::to_string( timestep ) );
        logroot << std::endl;

        timer_timestep.stop();

        if ( write_output )
        {
            write_timer_tree( prm.io_parameters, out_tag );
        }

        if ( prm.boundary_parameters.plate_parameters.apply_plate_velocities )
        {
            if ( end_simulation_after_solve )
            {
                logroot << "Final plate age " << prm.boundary_parameters.plate_parameters.final_plate_age
                        << " Ma reached. Exiting simulation." << std::endl;
                logroot << "###################################################" << std::endl;

                break;
            }
        }
        else if ( model_time_or_age_nondim >= prm.time_stepping_parameters.t_end )
        {
            break;
        }

        if ( has_nan_or_inf( T ) )
        {
            logroot << "\nDETECTED NAN OR INF.\n\n"
                       "For some reason the temperature vector contains NaN or inf values.\n"
                       "Those might come from anywhere (not necessarily the energy solve).\n"
                       "To avoid burning compute time, the simulation will exit now.\n\n"
                       "You may be able to recover the simulation from an earlier checkpoint.\n\n"
                       "Good luck and bye."
                    << std::endl;
            break;
        }

        // MMOC is semi-Lagrangian with a quintic reconstruction, i.e. not monotone, so a small
        // undershoot below T_min is expected and harmless -- a strict "any negative value" test
        // aborts healthy runs on it. Abort past a tolerance instead, and report the minimum
        // whenever it sets a new negative record so a genuine blow-up stays visible.
        const ScalarType T_min_global = kernels::common::min_entry( T.grid_data() );
        if ( T_min_global < T_min_record )
        {
            T_min_record = T_min_global;
            logroot << "[WARN] minimum temperature " << T_min_global << " is negative (abort below "
                    << -prm.devel_parameters.negative_temperature_tolerance << ")." << std::endl;
        }

        if ( T_min_global < -static_cast< ScalarType >( prm.devel_parameters.negative_temperature_tolerance ) )
        {
            logroot << "\nDETECTED NEGATIVE TEMPERATURE VALUES.\n"
                       "Minimum temperature: "
                    << T_min_global << "\nAborting simulation...\n"
                    << std::endl;
            break;
        }
    }

    return { Ok{} };
}
} // namespace terra::mantlecirculation

int main( int argc, char** argv )
{
    util::terra_initialize( &argc, &argv );

    const auto parameters = mantlecirculation::parse_parameters( argc, argv );

    if ( parameters.is_err() )
    {
        logroot << parameters.error() << std::endl;
        return EXIT_FAILURE;
    }

    if ( std::holds_alternative< mantlecirculation::CLIHelp >( parameters.unwrap() ) )
    {
        return EXIT_SUCCESS;
    }

    const auto actual_parameters = std::get< mantlecirculation::Parameters >( parameters.unwrap() );

    if ( !actual_parameters.output_config_file.empty() )
    {
        return EXIT_SUCCESS;
    }

    if ( auto run_result = run( actual_parameters ); run_result.is_err() )
    {
        logroot << run_result.error() << std::endl;
        return EXIT_FAILURE;
    }
}
