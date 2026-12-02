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
#include "src/grid_hierarchy.hpp"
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

    // Create grid hierarchy managing domain distribution, multigrid agglomerations,
    // coordinate handling, ownership and boundary masks
    GridHierarchy< ScalarType > terra_grid( prm );

    // Provide information on subdomain distribution for logging
    logroot << terra_grid.subdomain_distribution_info();

    const auto num_levels     = terra_grid.num_levels();
    const auto velocity_level = terra_grid.velocity_level();
    const auto pressure_level = terra_grid.pressure_level();

    Grid2DDataScalar< int > subdomain_shell_idx =
        grid::shell::subdomain_shell_idx( ( terra_grid[velocity_level].get_domain() ) );

    // Set up the prognostic W1 temperature.
    VectorW1Scalar< ScalarType > T(
        "T", terra_grid[velocity_level].get_domain(), terra_grid[velocity_level].ownership_mask );
    VectorW1Scalar< ScalarType > dT(
        "dT", terra_grid[velocity_level].get_domain(), terra_grid[velocity_level].ownership_mask );

    // True when compressibility is on and any PDA form is used.
    const bool pda_form =
        ( prm.physics_parameters.compressible &&
          ( prm.physics_parameters.compressible_form == CompressibleForm::PDA ||
            prm.physics_parameters.compressible_form == CompressibleForm::PDA_ENTROPY ) );

    // Optional PDA class constructor
    std::optional< PDAManager< ScalarType > > pda;

    if ( pda_form )
    {
        pda.emplace(
            terra_grid[velocity_level].get_domain(),
            terra_grid[velocity_level].coords_radii,
            terra_grid[velocity_level].ownership_mask,
            prm );
    }

    const auto n_local_subdomains_vlevel = terra_grid[velocity_level].coords_radii.extent( 0 );
    const auto n_local_nodes_vlevel      = terra_grid[velocity_level].coords_radii.extent( 1 );

    // Radial parameter profiles
    Grid2DDataScalar< ScalarType > T_ref( "T_ref", n_local_subdomains_vlevel, n_local_nodes_vlevel );
    Grid2DDataScalar< ScalarType > rho_profile( "rho_profile", n_local_subdomains_vlevel, n_local_nodes_vlevel );
    Grid2DDataScalar< ScalarType > alpha_profile( "alpha_profile", n_local_subdomains_vlevel, n_local_nodes_vlevel );
    Grid2DDataScalar< ScalarType > cp_profile( "cp_profile", n_local_subdomains_vlevel, n_local_nodes_vlevel );

    // Counting DoFs.
    int world_size = mpi::num_processes();

    const auto num_dofs_fe_scalar = kernels::common::count_masked< long >(
        terra_grid[num_levels - 1].ownership_mask, grid::NodeOwnershipFlag::OWNED );
    const auto num_dofs_velocity = 3 * num_dofs_fe_scalar;
    const auto num_dofs_pressure = kernels::common::count_masked< long >(
        terra_grid[num_levels - 2].ownership_mask, grid::NodeOwnershipFlag::OWNED );
    const auto num_dofs_temperature = terra_grid[velocity_level].domain->domain_info().num_global_micro_hex_cells();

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
        T_ref,
        rho_profile,
        alpha_profile,
        cp_profile,
        terra_grid[velocity_level].get_domain(),
        terra_grid[velocity_level].coords_radii,
        prm );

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

    StokesContext< ScalarType > stokes( terra_grid, bcs, prm, table );

    auto& u = stokes.solution();

    // Loading checkpoint
    io::StepAndTime checkpoint_state{ 0, 0.0 }; // Timestep and model time from checkpoint
    if ( prm.io_parameters.load_checkpoint )
    {
        checkpoint_state = load_temperature_checkpoint( u.block_1(), T, terra_grid[velocity_level].get_domain(), prm );
    }

    else // no checkpoint
    {
        initialize_temperature_fields(
            T,
            T_ref,
            terra_grid[velocity_level].get_domain(),
            terra_grid[velocity_level].coords_shell,
            terra_grid[velocity_level].coords_radii,
            terra_grid[velocity_level].ownership_mask,
            terra_grid[velocity_level].boundary_mask,
            prm );
    }

    // Update dT
    subtract_radial_profile( dT, T, T_ref, terra_grid[velocity_level].get_domain() );

    // Compute temperature-dependent viscosity
    if ( prm.physics_parameters.viscosity_parameters.law != ViscosityLaw::CONSTANT )
    {
        logroot << "Computing initial temperature-dependent viscosity ..." << std::endl;
        if ( prm.physics_parameters.viscosity_parameters.law == ViscosityLaw::FK_TYPE3 )
        {
            stokes.update_viscosity( dT );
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
    VectorW1Scalar< ScalarType > T_cond(
        "T_cond", terra_grid[velocity_level].get_domain(), terra_grid[velocity_level].ownership_mask );
    compute_reference_conductive_profile(
        T_cond, terra_grid[velocity_level].get_domain(), terra_grid[velocity_level].coords_shell.coords_radii, prm );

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

    // Initialize two XDMFOutput instances - one at the finest level (velocity_level) and a second optional one if pressure (at pressure_level) is written out.
    // Both are created as std::optional objects so that access syntax remains uniform.
    std::optional< io::XDMFOutput< ScalarType > > xdmf_output;
    std::optional< io::XDMFOutput< ScalarType > > xdmf_output_pressure;

    const auto coords_scale_factor =
        prm.mesh_parameters.mantle_thickness_m /
        prm.mesh_parameters.radius_surface_m; // Used to rescale output coords to unit sphere

    xdmf_output.emplace(
        prm.io_parameters.outdir + "/" + prm.io_parameters.xdmf_dir,
        terra_grid[velocity_level].get_domain(),
        terra_grid[velocity_level].coords_shell,
        terra_grid[velocity_level].coords_radii,
        coords_scale_factor );

    xdmf_output->add( T.grid_data() );                 // Temperature
    xdmf_output->add( dT.grid_data() );                // Temperature deviation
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
            terra_grid[pressure_level].get_domain(),
            terra_grid[pressure_level].coords_shell,
            terra_grid[pressure_level].coords_radii,
            coords_scale_factor );

        xdmf_output_pressure->add( u.block_2().grid_data() ); // Pressure
    }

    // Helper function to gather all xdmf output fields for write_xdmf().
    // Combine with corresponding scaling factor for redimensionalisation and a flag specifying if the nondimensional field should be restored or not.
    auto collect_xdmf_fields = [&]() -> XdmfFields {
        XdmfFields fields;

        fields.scalar_fields = {
            { T.grid_data(), prm.boundary_parameters.delta_T_K, true },
            { dT.grid_data(), prm.boundary_parameters.delta_T_K, false },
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

    // Check whether we have a continued simulation from a checkpoint:
    // -> timestep/time counters continue, new plate age is determined
    // from checkpoint, etc. Otherwise, everything is reset.
    const bool is_continue = prm.io_parameters.load_checkpoint && prm.io_parameters.continue_simulation;

    // Initialise and set timestep and time counters.
    // Internally, the nondimensional simulation_time always runs forward in
    // time, but for a simulation with plate velocities, we log as model age,
    // i.e. initial_plate_age - simulation_time.
    int    timestep_initial = 0;
    double simulation_time  = 0; // double, since it accumulates

    int output_time = 0;

    // Time/step counters continues if is_continue, reset to 0 otherwise.
    if ( is_continue )
    {
        timestep_initial = checkpoint_state.timestep;
        simulation_time  = checkpoint_state.model_time / prm.physics_parameters.calc_time_Ma;

        // Output time markers are needed dimensional
        if ( prm.io_parameters.output_per_Ma )
        {
            output_time = static_cast< int >( std::floor( checkpoint_state.model_time + epsilon_f ) );
        }
    }

    // Initialise and update plates, if applicable
    const bool plates = prm.boundary_parameters.plate_parameters.apply_plate_velocities;

    const int initial_plate_age          = prm.boundary_parameters.plate_parameters.initial_plate_age;
    const int final_plate_age            = prm.boundary_parameters.plate_parameters.final_plate_age;
    int       discrete_plate_update_time = initial_plate_age; // Needed for discrete plate update intervals

    const ScalarType plate_velocity_nondim_scale =
        ScalarType( 1 ) / ( prm.physics_parameters.characteristic_velocity *
                            prm.boundary_parameters.plate_parameters.plate_velocity_scaling );

    std::shared_ptr< plates::PlateVelocityProvider > oracle;
    std::optional< VectorW1IsoW2W1< ScalarType > >   plate_velocities;

    if ( plates )
    {
        if ( is_continue )
        {
            discrete_plate_update_time =
                static_cast< int >( std::ceil( initial_plate_age - checkpoint_state.model_time - epsilon_f ) );
        }

        // Initialise plate velocity grid
        plate_velocities.emplace(
            "plate_velocities",
            terra_grid[velocity_level].get_domain(),
            terra_grid[pressure_level].get_domain(),
            terra_grid[velocity_level].ownership_mask,
            terra_grid[pressure_level].ownership_mask );

        oracle = initialise_plates(
            prm.boundary_parameters.plate_parameters.plates_topologies_path,
            prm.boundary_parameters.plate_parameters.plates_reconstructions_path );

        // Extract plate velocities at (new) initial_plate_age and pass to stokes solve for dirichlet boundary enforcement.
        extract_plate_velocities(
            prm.boundary_parameters.plate_parameters.interpolate_plates_in_time ?
                initial_plate_age - simulation_time * prm.physics_parameters.calc_time_Ma :
                discrete_plate_update_time,
            plate_velocities->block_1().grid_data(),
            *oracle,
            terra_grid[velocity_level].coords_shell,
            terra_grid[velocity_level].coords_radii,
            prm.boundary_parameters.plate_parameters.interpolate_plates_in_time,
            plate_velocity_nondim_scale,
            terra_grid[velocity_level].get_domain() );
    }

    // If we start from a checkpoint but it is not supposed to be a continuation of the simulation
    // (continue_simulation == false), determine initial velocities through stokes solve.
    // Else, use the velocities read from checkpoint and skip stokes solve.
    if ( !is_continue )
    {
        // ----- Initial Stokes solve -----
        logroot << "\n--------- Initial Stokes solve -----------------\n" << std::endl;

        // Pass full 3-D density to Stokes for PDA, else radial density profile.
        if ( pda_form )
            stokes.solve_pda(
                pda->density(),
                pda->drho_dt(), // No density history yet, this should be zeroes.
                rho_profile,
                plate_velocities,
                /*log_convergence=*/true );

        else
            stokes.solve_tala_or_incompressible(
                dT,
                rho_profile,
                alpha_profile,
                plate_velocities,
                prm.physics_parameters.compressible,
                /*log_convergence=*/true );

        if ( prm.devel_parameters.extended_diagnostics )
            log_hbm( "after first Stokes solve (peak)" );
    }

    // Most negative temperature seen so far; only a new record is logged (see the guard below).
    ScalarType T_min_record = ScalarType( 0 );

    // We need some global h. Let's, for simplicity (does not need to be too accurate) just choose the smallest h in
    // radial direction.
    const auto h = grid::shell::min_radial_h( terra_grid[velocity_level].domain->domain_info().radii() );

    /////////////////////
    /// ENERGY SOLVER ///
    /////////////////////

    logroot << "Setting up energy equation solver ..." << std::endl;

    // --- Energy solver (polymorphic dispatch via EnergySolver) ---
    // Construct before the initial XDMF write so that EV's optional
    // nu_h_nodal_view() can be registered with the XDMF output.

    // Threshold radii for shear heating modifier.
    // shear_heating_r_off: Radius above which shear heating is set to 0.
    // shear_heating_r_on: Radius below which shear heating is unscaled.
    // Smoothstep transition between r_off and r_on.
    const double shear_heating_r_off =
        prm.mesh_parameters.radius_max - prm.physics_parameters.shear_heating_limiter_depth / 2.0;
    const double shear_heating_r_on =
        prm.mesh_parameters.radius_max - prm.physics_parameters.shear_heating_limiter_depth;

    std::unique_ptr< EnergySolver< ScalarType > > energy;
    switch ( prm.energy_solver_parameters.energy_solver )
    {
    case EnergySolverType::SUPG:
        energy = std::make_unique< SUPGSolver< ScalarType > >(
            terra_grid[velocity_level].domain,
            terra_grid[velocity_level].coords_shell,
            terra_grid[velocity_level].coords_radii,
            terra_grid[velocity_level].boundary_mask,
            terra_grid[velocity_level].ownership_mask,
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
            prm.physics_parameters.peclet_number, rho_profile, cp_profile, terra_grid[velocity_level].coords_radii );

        const auto internal_heating_coefficient = InternalHeatingCoefficient(
            prm.physics_parameters.internal_heating,
            prm.physics_parameters.h_number,
            cp_profile,
            terra_grid[velocity_level].coords_radii );

        const auto adiabatic_heating_coefficient = AdiabaticCoefficient(
            prm.physics_parameters.compressible,
            prm.physics_parameters.dissipation_number,
            alpha_profile,
            cp_profile,
            terra_grid[velocity_level].coords_radii );

        const auto shear_heating_coefficient = ShearHeatingCoefficient(
            prm.physics_parameters.shear_heating,
            prm.physics_parameters.dissipation_number,
            prm.physics_parameters.peclet_number,
            prm.physics_parameters.rayleigh_number,
            rho_profile,
            cp_profile,
            terra_grid[velocity_level].coords_radii,
            shear_heating_r_on,
            shear_heating_r_off );

        energy = std::make_unique< EVSolver< ScalarType, EnergyEqnCoeffT > >(
            terra_grid[velocity_level].domain,
            terra_grid[velocity_level].coords_shell,
            terra_grid[velocity_level].coords_radii,
            terra_grid[velocity_level].boundary_mask,
            terra_grid[velocity_level].ownership_mask,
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
            prm.physics_parameters.peclet_number, rho_profile, cp_profile, terra_grid[velocity_level].coords_radii );

        const auto internal_heating_coefficient = InternalHeatingCoefficient(
            prm.physics_parameters.internal_heating,
            prm.physics_parameters.h_number,
            cp_profile,
            terra_grid[velocity_level].coords_radii );

        const auto adiabatic_heating_coefficient = AdiabaticCoefficient(
            prm.physics_parameters.compressible,
            prm.physics_parameters.dissipation_number,
            alpha_profile,
            cp_profile,
            terra_grid[velocity_level].coords_radii );

        const auto shear_heating_coefficient = ShearHeatingCoefficient(
            prm.physics_parameters.shear_heating,
            prm.physics_parameters.dissipation_number,
            prm.physics_parameters.peclet_number,
            prm.physics_parameters.rayleigh_number,
            rho_profile,
            cp_profile,
            terra_grid[velocity_level].coords_radii,
            shear_heating_r_on,
            shear_heating_r_off );

        energy = std::make_unique< MMOCSolver< ScalarType, EnergyEqnCoeffT > >(
            terra_grid[velocity_level].domain,
            terra_grid[velocity_level].coords_shell,
            terra_grid[velocity_level].coords_radii,
            terra_grid[velocity_level].boundary_mask,
            terra_grid[velocity_level].ownership_mask,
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

    // Filename tags for xdmf and radial profile output.
    // Can be either timestep or physical time in Ma.
    // With plates, time is plate age (counting backwards); without plates,
    // time is internal model time.
    const bool tag_with_time = ( prm.io_parameters.output_per_Ma && prm.devel_parameters.output_dimensional );
    int        age_tag       = plates ? initial_plate_age - output_time : output_time;
    int        out_tag       = tag_with_time ? age_tag : timestep_initial;

    if ( !prm.io_parameters.no_xdmf && !( is_continue && same_dir ) )
    {
        logroot << "Writing initial XDMF ..." << std::endl;

        // Write to xdmf
        auto fields = collect_xdmf_fields();
        write_xdmf(
            xdmf_output,
            xdmf_output_pressure,
            timestep_initial,
            simulation_time * prm.physics_parameters.calc_time_Ma,
            out_tag,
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
    std::vector< double > radial_coords = terra_grid[velocity_level].domain->domain_info().radii();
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
        logroot << "Writing initial radial profiles ..." << std::endl;
        compute_and_write_radial_profiles( T, subdomain_shell_idx, radial_coords, prm, out_tag, T_scale, radial_label );
        compute_and_write_radial_profiles(
            stokes.eta_fine(), subdomain_shell_idx, radial_coords, prm, out_tag, eta_scale, radial_label );
        compute_and_write_velocity_radial_profiles(
            u.block_1(),
            terra_grid[velocity_level].coords_shell,
            subdomain_shell_idx,
            ( terra_grid[velocity_level].get_domain() ),
            radial_coords,
            terra_grid[velocity_level].ownership_mask,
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
                *hw_view, subdomain_shell_idx, terra_grid[velocity_level].domain->domain_info().radii(), prm, out_tag );
        }
    }

    // Heatflow at timestep 0
    const auto [heatflow_surface_0, heatflow_cmb_0] = compute_heatflow(
        terra_grid[velocity_level].get_domain(),
        T,
        terra_grid[velocity_level].coords_shell,
        terra_grid[velocity_level].coords_radii,
        terra_grid[velocity_level].boundary_mask,
        terra_grid[velocity_level].ownership_mask );

    log_heatflow(
        heatflow_surface_0,
        heatflow_cmb_0,
        prm.devel_parameters.output_dimensional,
        prm.physics_parameters.calc_heatflow_TW );

    // Constant heatflow from T_cond for Nusselt computation
    const auto [heatflow_surface_ref, heatflow_cmb_ref] = compute_heatflow(
        terra_grid[velocity_level].get_domain(),
        T_cond,
        terra_grid[velocity_level].coords_shell,
        terra_grid[velocity_level].coords_radii,
        terra_grid[velocity_level].boundary_mask,
        terra_grid[velocity_level].ownership_mask );

    // Compute Nusselt at timestep 0 for diagnostics.
    if ( prm.devel_parameters.extended_diagnostics )
    {
        const auto Nu_top_0 = std::abs( heatflow_surface_0 ) / std::abs( heatflow_surface_ref );

        const auto V_rms_0 = compute_v_rms(
            terra_grid[velocity_level].get_domain(),
            u.block_1(),
            terra_grid[velocity_level].coords_shell,
            terra_grid[velocity_level].coords_radii );
        logroot << "Nu_top (W1) = " << Nu_top_0 << ", V_rms = " << V_rms_0 << "  [timestep 0, before time stepping]"
                << std::endl;
    }

    // Time stepping

    logroot << "Starting time stepping!" << std::endl;

    ScalarType dt_prev = 0; // needed for pda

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
        bool end_simulation_after_solve = false;
        if ( plates )
        {
            const int energy_steps = prm.energy_solver_parameters.energy_substeps;

            // plate_age should never go beyond the specified final_plate_age
            const ScalarType dt_to_final_age =
                ( initial_plate_age - final_plate_age ) / prm.physics_parameters.calc_time_Ma - simulation_time;

            // Total advance of the timestep is energy_substeps * dt.
            // Explicit last step to deal with floating-point rounding errors around zero
            if ( dt * energy_steps >= dt_to_final_age )
            {
                dt = dt_to_final_age / energy_steps;

                logroot << "Last timestep changed to " << dt * energy_steps * prm.physics_parameters.calc_time_Ma
                        << " Ma (" << energy_steps << " substeps of " << dt * prm.physics_parameters.calc_time_Ma
                        << " Ma) to hit final plate age." << std::endl;

                end_simulation_after_solve = true;
            }

            // Clamp so rounding can never push the age below final_plate_age
            ScalarType new_plate_age = std::max< ScalarType >(
                final_plate_age,
                initial_plate_age - ( simulation_time + prm.energy_solver_parameters.energy_substeps * dt ) *
                                        prm.physics_parameters.calc_time_Ma );

            // Update plates every timestep if interpolate_plates_in_time, else update every 1 Ma.
            bool plate_update = true;
            if ( !prm.boundary_parameters.plate_parameters.interpolate_plates_in_time )
            {
                // Don't update if we have not passed at least 1 Ma since last update.
                new_plate_age = std::ceil( new_plate_age - epsilon_f ); // discrete: integer Ma
                plate_update  = new_plate_age < discrete_plate_update_time;
                if ( plate_update )
                {
                    discrete_plate_update_time = static_cast< int >( new_plate_age );
                }
            }

            if ( plate_update )
            {
                extract_plate_velocities(
                    new_plate_age,
                    plate_velocities->block_1().grid_data(),
                    *oracle,
                    terra_grid[velocity_level].coords_shell,
                    terra_grid[velocity_level].coords_radii,
                    prm.boundary_parameters.plate_parameters.interpolate_plates_in_time,
                    plate_velocity_nondim_scale,
                    terra_grid[velocity_level].get_domain() );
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

            // Update dT
            subtract_radial_profile( dT, T, T_ref, terra_grid[velocity_level].get_domain() );

            // Update viscosity from the new temperature field.
            if ( prm.physics_parameters.viscosity_parameters.law == ViscosityLaw::FK_TYPE3 )
            {
                stokes.update_viscosity( dT );
            }
            else
            {
                stokes.update_viscosity( T );
            }

            // --- Stokes solve ---
            // Pass 3-D density and its precomputed time-derivative for PDA, radial density profile else.
            if ( pda_form )
            {
                const int energy_steps = prm.energy_solver_parameters.energy_substeps;

                // Update density from tables (pda) -- and compute time-derivative
                pda->update_density_from_table( T );
                pda->compute_density_time_derivative(
                    timestep - timestep_initial, dt * energy_steps, dt_prev * energy_steps );

                stokes.solve_pda(
                    pda->density(),
                    pda->drho_dt(),
                    rho_profile,
                    plate_velocities,
                    /*log_convergence=*/( picard == num_picard - 1 ) );
            }
            else
            {
                stokes.solve_tala_or_incompressible(
                    dT,
                    rho_profile,
                    alpha_profile,
                    plate_velocities,
                    prm.physics_parameters.compressible,
                    /*log_convergence=*/( picard == num_picard - 1 ) );
            }

        } // end Picard loop

        // Progress time variables
        simulation_time += prm.energy_solver_parameters.energy_substeps * dt;
        const double simulation_time_Ma = simulation_time * prm.physics_parameters.calc_time_Ma;

        // Update density history and store previous timestep length for pda
        dt_prev = dt;
        if ( pda_form )
        {
            pda->shift_history();
        }

        // Output stuff, logging etc.

        table->add_row( {} );

        const bool last_step =
            plates ? end_simulation_after_solve : simulation_time >= prm.time_stepping_parameters.t_end;

        // Add a small tolerance to simulation_time_Ma so std::floor does not
        // erroneously round to the wrong number with floating-point errors.
        const int rounded_time_Ma = static_cast< int >( std::floor( simulation_time_Ma + epsilon_f ) );

        bool write_output = last_step;
        if ( prm.io_parameters.output_per_Ma )
        {
            // Write output if at least output_frequency Ma has passed since
            // last write.
            write_output |= ( rounded_time_Ma - output_time >= prm.io_parameters.output_frequency );
        }
        else
        {
            // Write output if output_frequency timesteps have passed since
            // last write.
            write_output |= ( ( timestep - timestep_initial ) % prm.io_parameters.output_frequency == 0 );
        }

        if ( write_output )
        {
            output_time = rounded_time_Ma;
            age_tag     = plates ? initial_plate_age - output_time : output_time;
            out_tag     = tag_with_time ? age_tag : timestep;

            if ( !prm.io_parameters.no_xdmf )
            {
                // Write to xdmf
                auto fields = collect_xdmf_fields();

                write_xdmf(
                    xdmf_output,
                    xdmf_output_pressure,
                    timestep,
                    simulation_time_Ma,
                    out_tag,
                    prm.devel_parameters.output_dimensional,
                    fields.scalar_fields,
                    fields.vector_fields,
                    fields.pressure_field );
            }

            // Energy-solver-specific diagnostics dump first — refreshes EV
            // diagnostic views (lap_diag_) so the radial-profile pass below sees
            // up-to-date data.
            energy->dump_diagnostics( out_tag, prm.io_parameters.outdir );

            if ( !prm.io_parameters.no_radial_profiles )
            {
                logroot << "Writing radial profiles ..." << std::endl;
                compute_and_write_radial_profiles(
                    T, subdomain_shell_idx, radial_coords, prm, out_tag, T_scale, radial_label );
                compute_and_write_radial_profiles(
                    stokes.eta_fine(), subdomain_shell_idx, radial_coords, prm, out_tag, eta_scale, radial_label );
                compute_and_write_velocity_radial_profiles(
                    u.block_1(),
                    terra_grid[velocity_level].coords_shell,
                    subdomain_shell_idx,
                    terra_grid[velocity_level].get_domain(),
                    radial_coords,
                    terra_grid[velocity_level].ownership_mask,
                    prm,
                    out_tag,
                    u_scale,
                    radial_label );

                // EV-specific diagnostic profiles (refreshed by dump_diagnostics).
                if ( auto* lap_view = energy->lap_diag_view() )
                {
                    compute_and_write_radial_profiles(
                        *lap_view,
                        subdomain_shell_idx,
                        terra_grid[velocity_level].domain->domain_info().radii(),
                        prm,
                        out_tag );
                }
                if ( auto* hw_view = energy->h_w_diag_view() )
                {
                    compute_and_write_radial_profiles(
                        *hw_view,
                        subdomain_shell_idx,
                        terra_grid[velocity_level].domain->domain_info().radii(),
                        prm,
                        out_tag );
                }
            }
        }

        // Heatflow computation
        const auto [heatflow_surface, heatflow_cmb] = compute_heatflow(
            terra_grid[velocity_level].get_domain(),
            T,
            terra_grid[velocity_level].coords_shell,
            terra_grid[velocity_level].coords_radii,
            terra_grid[velocity_level].boundary_mask,
            terra_grid[velocity_level].ownership_mask );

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
                terra_grid[velocity_level].get_domain(),
                u.block_1(),
                terra_grid[velocity_level].coords_shell,
                terra_grid[velocity_level].coords_radii );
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
                out << timestep << "," << simulation_time << "," << Nu_top << "," << V_rms << "\n";
            }
        }

        // Log time progress
        if ( plates )
        {
            logroot << "Model age: " << initial_plate_age - simulation_time_Ma << " Ma" << std::endl;
            logroot << " Stopping at " << final_plate_age << " Ma, "
                    << std::round( ( simulation_time_Ma ) / ( initial_plate_age - final_plate_age ) * 1000.0 ) / 10.0
                    << "% done." << std::endl;
        }
        else
        {
            if ( prm.devel_parameters.output_dimensional )
            {
                logroot << "Simulated time: " << simulation_time_Ma << " Ma" << std::endl;
                logroot << "  Stopping at " << prm.time_stepping_parameters.t_end_Ma << " Ma, ";
            }
            else
            {
                logroot << "Simulated time: " << simulation_time << std::endl;
                logroot << "Stopping at nondimensional time " << prm.time_stepping_parameters.t_end << ", ";
            }
            logroot << std::round( simulation_time / prm.time_stepping_parameters.t_end * 1000.0 ) / 10.0 << "% done."
                    << std::endl;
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

        if ( last_step )
        {
            if ( plates )
            {
                logroot << "Final plate age " << prm.boundary_parameters.plate_parameters.final_plate_age
                        << " Ma reached. Exiting simulation." << std::endl;
            }

            logroot << "###################################################" << std::endl;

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
            return std::string( "NaN or inf in temperature." );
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
            return std::string( "Temperature below negative tolerance." );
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
