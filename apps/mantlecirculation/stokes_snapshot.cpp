/// Stokes solve on a temperature snapshot.
///
/// Reads the temperature (and the velocity) of one XDMF snapshot / checkpoint written by the mantle circulation
/// app and solves the Stokes system for it with the production Stokes solver (`StokesContext`: FGMRES with the
/// multigrid / Schur block preconditioner), once per requested relative residual tolerance.
///
/// All physical, mesh, boundary and solver parameters are the mantle circulation parameters (same config file,
/// same command line). The snapshot is selected with --load-checkpoint / --checkpoint-dir / --checkpoint-step.
/// On top of that, the options below (all prefixed --sweep-) steer the tolerance sweep:
///
///   --sweep-tolerances 1e-2,1e-4,...     relative residual tolerances, one solve each
///   --sweep-max-iterations N             FGMRES iteration budget per solve (default: --stokes-krylov-max-iterations)
///   --sweep-initial-guess zero|snapshot  start vector of every solve (default: zero, the tolerance is then
///                                        relative to the norm of the right-hand side)
///   --sweep-lagged-velocity snapshot|zero  velocity in the compressible mass right-hand side (default: snapshot)
///   --sweep-surface-velocity snapshot|plates  with --apply-plate-velocities: take the surface velocity boundary
///                                        values from the snapshot velocity (default, needs no plate data and is
///                                        exactly what the run applied) or evaluate the plate reconstruction
///   --sweep-plate-age-Ma X               plate age for "plates" (default: --initial-plate-age-Ma)
///   --sweep-write-xdmf                   write (T, u, eta) per tolerance, step index = position in the sweep
///
/// The Stokes solver options are the mantle circulation ones. The block preconditioner tuned on a 0-400 Ma
/// MT256 (level 8) plate run with a 1e6 viscosity contrast (21 iterations to 1e-8 from a zero start) is
///   --stokes-krylov-restart 100 --stokes-viscous-pc-gcr-steps 2
///   --stokes-velocity-deflation-nodes 0.75,0.8125,0.875,0.90625,0.9375,0.96875
///   --stokes-schur-chebyshev-steps 3 --stokes-schur-laplacian-iterations 10 --stokes-coarse-max-iterations 5
///   --refinement-level-mesh-min 3 (optional: --stokes-async-vector-kernels true)
///
/// Every solve starts from the same state. The solve with the tightest tolerance runs first and serves as the
/// reference the others are compared against. Results: <outdir>/stokes_sweep.csv (one row per tolerance) and
/// <outdir>/stokes_sweep_history.csv (residual history of every solve).

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

#include "communication/shell/communication.hpp"
#include "fe/wedge/integrands.hpp"
#include "fe/wedge/linearforms/shell/energy_source_terms.hpp"
#include "fe/wedge/operators/shell/kmass.hpp"
#include "fe/wedge/operators/shell/epsilon_divdiv_stokes.hpp"
#include "grid/grid_types.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "io/xdmf.hpp"
#include "kernels/common/grid_operations.hpp"
#include "linalg/vector_w1_iso_w2_w1.hpp"
#include "mpi/mpi.hpp"
#include "src/assess_stokes_solution.hpp"
#include "src/build_radii.hpp"
#include "src/diagnostics.hpp"
#include "src/interpolators.hpp"
#include "src/io.hpp"
#include "src/parameters.hpp"
#include "src/plates.hpp"
#include "src/stokes_solver.hpp"
#include "src/temperature_init.hpp"
#include "util/filesystem.hpp"
#include "util/logging.hpp"
#include "util/result.hpp"
#include "util/table.hpp"
#include "util/timer.hpp"

using ScalarType = double;

namespace terra::mantlecirculation {

using grid::Grid2DDataScalar;
using grid::Grid3DDataVec;
using grid::Grid4DDataScalar;
using grid::shell::DistributedDomain;
using linalg::VectorW1IsoW2W1;
using linalg::VectorW1Scalar;
using linalg::VectorW1Vec;
using util::logroot;
using util::Ok;
using util::Result;

using grid::shell::BoundaryConditions;
using grid::shell::BoundaryConditionFlag::DIRICHLET;
using grid::shell::BoundaryConditionFlag::FREESLIP;
using grid::shell::ShellBoundaryFlag::CMB;
using grid::shell::ShellBoundaryFlag::SURFACE;

struct SweepParameters
{
    std::vector< double > tolerances         = { 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8 };
    int                   max_iterations     = -1;    // -1: take --stokes-krylov-max-iterations
    bool                  guess_from_snapshot = false; // start vector: zero (false) or snapshot (u, p) (true)
    bool                  lagged_from_snapshot = true; // velocity in the compressible mass right-hand side
    bool                  surface_from_snapshot = true; // surface Dirichlet values: snapshot (true) or plate data
    double                plate_age_Ma       = -1;    // -1: take --initial-plate-age-Ma
    bool                  write_xdmf         = false;
    bool                  diagnose           = false;
    double                hg_baseline_tol    = 0; // agent BF-C: > 0: first solve the unstabilised system (hourglass C = 0) to this tolerance
    int                   deflproof_off_from = -1; // sweep index from which the velocity deflation is switched off
    int                   deflproof          = 0; // bitmask: 1 tracking, 4 profiles, 8 fields, 16 LOBPCG (A,D), 32 LOBPCG V A
    // agent HB (TARGET-GEN G3, nonlinear rheology): after the sweep, g3_picard Picard solves with a strain-rate dependent
    // viscosity built from the current velocity: 1 = pseudo-plastic yielding, 2 = power law (exponent g3_n).
    int                   g3_mode   = 0;
    int                   g3_picard = 0;
    double                g3_weaken = 1e3; // yielding: max weakening (at the largest lid stress); power law: clamp of eta / eta_T to [1/w, w]
    double                g3_n      = 3.0;
    double                g3_lid    = 0.1; // depth (fraction of the shell thickness) of the layer that sets the yield stress
    int                   g3_cold     = -1;  // 1: every Picard solve from zero, 0: warm starts, -1 (auto): warm only with free slip at both boundaries
    int                   g3_dump_at  = -1;  // write the Picard-k viscosity per rank (raw) to <outdir>/g3_eta_k<k>_r<rank>.bin
    double                g3_quantile = 0.9; // yield stress = this quantile of the lid stress 2 eta_T eps_II (first Picard step, then fixed)
    // agent SC: analytic assess problem instead of a snapshot (--sweep-assess)
    bool                  assess             = false;
    double                assess_rmu         = 1.0;  // viscosity contrast
    double                assess_amp         = 0.0;  // lateral Y_32 amplitude in T (lateral contrast rmu^(2 amp max|Y_32|))
    double                assess_jump_width  = 0.0;  // > 0: tanh radial step of this width (nondim, mantle thickness 1)
    double                assess_jump_depth  = 660.0 / 2891.0; // depth of the step below the surface (nondim)
    int                   assess_l = 2, assess_m = 2, assess_k = 2;
};
/// agent HB: unit coefficient for the shear-heating linear form (strain-rate invariant).
struct G3UnitCoefficient
{
    template < typename Q >
    KOKKOS_INLINE_FUNCTION ScalarType operator()( int, int, int, int, int, const Q& ) const
    {
        return ScalarType( 1 );
    }
};

/// Removes the --sweep-* options from the argument list (the mantle circulation parser does not know them)
/// and returns them parsed.
inline Result< SweepParameters > extract_sweep_parameters( std::vector< char* >& args )
{
    SweepParameters       sweep;
    std::vector< char* >  remaining;
    const auto            starts_with = []( const std::string& s, const std::string& p ) { return s.rfind( p, 0 ) == 0; };

    for ( size_t i = 0; i < args.size(); i++ )
    {
        const std::string arg = args[i];
        if ( i == 0 || !starts_with( arg, "--sweep-" ) )
        {
            remaining.push_back( args[i] );
            continue;
        }

        if ( arg == "--sweep-write-xdmf" )
        {
            sweep.write_xdmf = true;
            continue;
        }
        if ( arg == "--sweep-deflproof-off-from" && i + 1 < args.size() )
        {
            sweep.deflproof_off_from = std::stoi( args[++i] );
            continue;
        }
        if ( arg == "--sweep-deflproof" && i + 1 < args.size() )
        {
            sweep.deflproof = std::stoi( args[++i] );
            continue;
        }
        if ( arg == "--sweep-assess" )
        {
            sweep.assess = true;
            continue;
        }
        if ( arg == "--sweep-diagnose" )
        {
            sweep.diagnose = true;
            continue;
        }

        // All other options take a value, either "--opt value" or "--opt=value".
        std::string key   = arg;
        std::string value;
        if ( const auto eq = arg.find( '=' ); eq != std::string::npos )
        {
            key   = arg.substr( 0, eq );
            value = arg.substr( eq + 1 );
        }
        else if ( i + 1 < args.size() )
        {
            value = args[++i];
        }
        else
        {
            return { "Missing value for " + arg };
        }

        try
        {
            if ( key == "--sweep-tolerances" )
            {
                sweep.tolerances.clear();
                std::stringstream ss( value );
                std::string       item;
                while ( std::getline( ss, item, ',' ) )
                    if ( !item.empty() )
                        sweep.tolerances.push_back( std::stod( item ) );
            }
            else if ( key == "--sweep-max-iterations" )
                sweep.max_iterations = std::getenv( "S2_MAXITS" ) ? std::atoi( std::getenv( "S2_MAXITS" ) ) : std::stoi( value ); // search2 CLEAN-H m19 diagnostic override
            else if ( key == "--sweep-g3" && ( value == "yield" || value == "power" || value == "powerpure" ) )
                sweep.g3_mode = ( value == "yield" ) ? 1 : ( value == "power" ? 2 : 3 );
            else if ( key == "--sweep-g3-picard" )
                sweep.g3_picard = std::stoi( value );
            else if ( key == "--sweep-g3-weaken" )
                sweep.g3_weaken = std::stod( value );
            else if ( key == "--sweep-g3-n" )
                sweep.g3_n = std::stod( value );
            else if ( key == "--sweep-g3-cold" )
                sweep.g3_cold = std::stoi( value );
            else if ( key == "--sweep-g3-dump-at" )
                sweep.g3_dump_at = std::stoi( value );
            else if ( key == "--sweep-g3-quantile" )
                sweep.g3_quantile = std::stod( value );
            else if ( key == "--sweep-g3-lid" )
                sweep.g3_lid = std::stod( value );
            else if ( key == "--sweep-assess-rmu" )
                sweep.assess_rmu = std::stod( value );
            else if ( key == "--sweep-assess-amp" )
                sweep.assess_amp = std::stod( value );
            else if ( key == "--sweep-assess-jump-width" )
                sweep.assess_jump_width = std::stod( value );
            else if ( key == "--sweep-assess-jump-depth" )
                sweep.assess_jump_depth = std::stod( value );
            else if ( key == "--sweep-assess-l" )
                sweep.assess_l = std::stoi( value );
            else if ( key == "--sweep-assess-m" )
                sweep.assess_m = std::stoi( value );
            else if ( key == "--sweep-assess-k" )
                sweep.assess_k = std::stoi( value );
            else if ( key == "--sweep-hg-baseline-tol" )
                sweep.hg_baseline_tol = std::stod( value );
            else if ( key == "--sweep-plate-age-Ma" )
                sweep.plate_age_Ma = std::stod( value );
            else if ( key == "--sweep-initial-guess" && ( value == "zero" || value == "snapshot" ) )
                sweep.guess_from_snapshot = ( value == "snapshot" );
            else if ( key == "--sweep-lagged-velocity" && ( value == "zero" || value == "snapshot" ) )
                sweep.lagged_from_snapshot = ( value == "snapshot" );
            else if ( key == "--sweep-surface-velocity" && ( value == "plates" || value == "snapshot" ) )
                sweep.surface_from_snapshot = ( value == "snapshot" );
            else
                return { "Unknown sweep option or value: " + key + " " + value };
        }
        catch ( const std::exception& )
        {
            return { "Could not parse the value of " + key + ": " + value };
        }
    }

    if ( sweep.tolerances.empty() )
        return { "--sweep-tolerances is empty." };

    // Tightest tolerance first: it is the reference for the others.
    std::sort( sweep.tolerances.begin(), sweep.tolerances.end() );

    args = remaining;
    return sweep;
}

/// agent SC: analytic Stokes problem (Kramer et al. 2021 "assess" solution, l = m = k = 2 smooth forcing by default)
/// with a manufactured variable viscosity, solved with the production StokesContext and every solver option of
/// the command line. The exact (u, p) does not depend on the viscosity; the body force is manufactured,
/// f = eta (f0 - grad p) + grad p - 2 eps(u) grad eta. Boundary conditions: no-slip/no-slip or free-slip/free-slip
/// from the configuration. Per tolerance: iterations, time, relative l2 errors of u and p against the exact
/// solution (nodal, pressure mean removed). Output: log lines "ASSESS_RESULT ..." and <outdir>/stokes_assess.csv.
Result<> run_assess( const Parameters& prm, const SweepParameters& sweep )
{
    auto table = std::make_shared< util::Table >();

    if ( const auto r = create_output_directories( prm.io_parameters ); r.is_err() )
        return r.error();

    std::vector< std::shared_ptr< DistributedDomain > >               domains;
    std::vector< Grid3DDataVec< ScalarType, 3 > >                     coords_shell;
    std::vector< Grid2DDataScalar< ScalarType > >                     coords_radii;
    std::vector< Grid4DDataScalar< grid::NodeOwnershipFlag > >        ownership_mask_data;
    std::vector< Grid4DDataScalar< grid::shell::ShellBoundaryFlag > > boundary_mask_data;

    const int lat_sdr = ( prm.mesh_parameters.lat_sdr >= 0 ) ? prm.mesh_parameters.lat_sdr :
                                                               prm.mesh_parameters.refinement_level_subdomains;
    const int rad_sdr = ( prm.mesh_parameters.rad_sdr >= 0 ) ? prm.mesh_parameters.rad_sdr :
                                                               prm.mesh_parameters.refinement_level_subdomains;
    MGAgglomeration agglom( prm );
    for ( int level = prm.mesh_parameters.refinement_level_mesh_min; level <= prm.mesh_parameters.refinement_level_mesh_max;
          level++ )
    {
        const int idx = level - prm.mesh_parameters.refinement_level_mesh_min;
        domains.push_back( std::make_shared< DistributedDomain >( DistributedDomain::create_uniform_on_comm(
            agglom.comm( idx ),
            level,
            build_shell_radii< double >( prm.mesh_parameters, ( 1 << ( level + prm.mesh_parameters.radial_extra_levels ) ) + 1 ),
            lat_sdr,
            rad_sdr,
            agglom.subdomain_fn( idx ) ) ) );
        coords_shell.push_back( grid::shell::subdomain_unit_sphere_single_shell_coords< ScalarType >( ( *domains[idx] ) ) );
        coords_radii.push_back( grid::shell::subdomain_shell_radii< ScalarType >( ( *domains[idx] ) ) );
        ownership_mask_data.push_back( grid::setup_node_ownership_mask_data( ( *domains[idx] ) ) );
        boundary_mask_data.push_back( grid::shell::setup_boundary_mask_data( ( *domains[idx] ) ) );
    }
    const int num_levels = domains.size();
    const int vl         = num_levels - 1;
    const int pl         = num_levels - 2;

    const auto ndof_s = kernels::common::count_masked< long >( ownership_mask_data[vl], grid::NodeOwnershipFlag::OWNED );
    const auto ndof_p = kernels::common::count_masked< long >( ownership_mask_data[pl], grid::NodeOwnershipFlag::OWNED );
    logroot << "Degrees of freedom in (u,p) = (" << 3 * ndof_s << ", " << ndof_p << ")" << std::endl;

    const bool fs_cmb = prm.boundary_parameters.velocity_bc_cmb == BoundaryConditionsParameters::VelocityBC::FREE_SLIP;
    const bool fs_srf = prm.boundary_parameters.velocity_bc_surface == BoundaryConditionsParameters::VelocityBC::FREE_SLIP;
    if ( fs_cmb != fs_srf )
        return { "--sweep-assess needs no-slip/no-slip or free-slip/free-slip boundary conditions." };
    if ( prm.boundary_parameters.plate_parameters.apply_plate_velocities )
        return { "--sweep-assess: switch off --apply-plate-velocities." };
    BoundaryConditions bcs = { { CMB, DIRICHLET }, { SURFACE, DIRICHLET } };
    if ( fs_cmb )
    {
        grid::shell::set_boundary_condition_flag( bcs, CMB, FREESLIP );
        grid::shell::set_boundary_condition_flag( bcs, SURFACE, FREESLIP );
    }

    StokesContext< ScalarType > stokes(
        domains, coords_shell, coords_radii, ownership_mask_data, boundary_mask_data, bcs, agglom, prm, table );
    auto& u = stokes.solution();

    assess_solution::Params ap;
    ap.l        = sweep.assess_l;
    ap.m        = sweep.assess_m;
    ap.k        = sweep.assess_k;
    ap.freeslip = fs_cmb;
    ap.Rp       = prm.mesh_parameters.radius_max;
    ap.Rm       = prm.mesh_parameters.radius_min;
    if ( !assess_solution::valid( ap ) )
        return { "--sweep-assess: invalid (l, m, k)." };
    const assess_solution::Coeffs coeffs = assess_solution::make_coeffs( ap );
    assess_solution::Visc         vv;
    vv.rmu    = sweep.assess_rmu;
    vv.amp    = sweep.assess_amp;
    vv.Rp     = ap.Rp;
    vv.Rm     = ap.Rm;
    vv.jump_w = sweep.assess_jump_width;
    vv.jump_r = ap.Rp - sweep.assess_jump_depth;

    const auto cs_v = coords_shell[vl];
    const auto cr_v = coords_radii[vl];
    const auto cs_p = coords_shell[pl];
    const auto cr_p = coords_radii[pl];

    // Viscosity on the fine level, then every preconditioner part from it.
    {
        auto eta = stokes.eta_fine().grid_data();
        Kokkos::parallel_for(
            "assess_viscosity", grid::shell::local_domain_md_range_policy_nodes( *domains[vl] ),
            KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r ) {
                const auto c       = grid::shell::coords( sd, x, y, r, cs_v, cr_v );
                eta( sd, x, y, r ) = assess_solution::viscosity( vv, c( 0 ), c( 1 ), c( 2 ) );
            } );
        Kokkos::fence();
        stokes.gn_stress_modify_eta_(); // (SC) HC auto switches see the manufactured viscosity
        stokes.refresh_preconditioner_viscosity();
        VectorW1Scalar< ScalarType > inv( "assess_inv_eta", *domains[vl], ownership_mask_data[vl] );
        linalg::assign( inv, stokes.eta_fine() );
        linalg::invert_entries( inv );
        logroot << "[assess] " << ( fs_cmb ? "free-slip/free-slip" : "no-slip/no-slip" ) << ", l m k = " << ap.l << " "
                << ap.m << " " << ap.k << ", Rm " << ap.Rm << " Rp " << ap.Rp << "; viscosity rmu " << vv.rmu
                << ", lateral amp " << vv.amp << ", "
                << ( vv.jump_w > 0 ? "tanh step width " + std::to_string( vv.jump_w ) + " at r " + std::to_string( vv.jump_r ) :
                                     std::string( "linear FK profile" ) )
                << "; eta min " << 1.0 / linalg::norm_inf( inv ) << " max " << linalg::norm_inf( stokes.eta_fine() )
                << std::endl;
    }

    VectorW1Vec< ScalarType, 3 > force( "assess_force", *domains[vl], ownership_mask_data[vl] );
    {
        auto f = force.grid_data();
        Kokkos::parallel_for(
            "assess_force", grid::shell::local_domain_md_range_policy_nodes( *domains[vl] ),
            KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r ) {
                const auto c = grid::shell::coords( sd, x, y, r, cs_v, cr_v );
                double     fx, fy, fz;
                assess_solution::manufactured_body_force( coeffs, vv, c( 0 ), c( 1 ), c( 2 ), fx, fy, fz );
                f( sd, x, y, r, 0 ) = fx;
                f( sd, x, y, r, 1 ) = fy;
                f( sd, x, y, r, 2 ) = fz;
            } );
    }
    VectorW1IsoW2W1< ScalarType > exact(
        "assess_exact", *domains[vl], *domains[pl], ownership_mask_data[vl], ownership_mask_data[pl] );
    VectorW1IsoW2W1< ScalarType > err(
        "assess_err", *domains[vl], *domains[pl], ownership_mask_data[vl], ownership_mask_data[pl] );
    {
        auto ue = exact.block_1().grid_data();
        auto pe = exact.block_2().grid_data();
        Kokkos::parallel_for(
            "assess_exact_u", grid::shell::local_domain_md_range_policy_nodes( *domains[vl] ),
            KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r ) {
                const auto c = grid::shell::coords( sd, x, y, r, cs_v, cr_v );
                double     a, b, d;
                assess_solution::velocity_cartesian( coeffs, c( 0 ), c( 1 ), c( 2 ), a, b, d );
                ue( sd, x, y, r, 0 ) = a;
                ue( sd, x, y, r, 1 ) = b;
                ue( sd, x, y, r, 2 ) = d;
            } );
        Kokkos::parallel_for(
            "assess_exact_p", grid::shell::local_domain_md_range_policy_nodes( *domains[pl] ),
            KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r ) {
                const auto c      = grid::shell::coords( sd, x, y, r, cs_p, cr_p );
                pe( sd, x, y, r ) = assess_solution::nodal_pressure( coeffs, c( 0 ), c( 1 ), c( 2 ) );
            } );
        Kokkos::fence();
    }
    const auto remove_mean = [&]( VectorW1Scalar< ScalarType >& p ) {
        const ScalarType mean =
            kernels::common::masked_sum( p.grid_data(), p.mask_data(), grid::NodeOwnershipFlag::OWNED ) /
            static_cast< ScalarType >( ndof_p );
        linalg::lincomb( p, { ScalarType( 1 ) }, { p }, -mean );
    };
    remove_mean( exact.block_2() );
    const ScalarType nu = linalg::norm_2( exact.block_1() ), np = linalg::norm_2( exact.block_2() );
    const ScalarType nu_inf = linalg::norm_inf( exact.block_1() );

    const int max_iterations =
        ( sweep.max_iterations > 0 ) ? sweep.max_iterations : prm.stokes_solver_parameters.krylov_max_iterations;

    std::ofstream csv;
    if ( mpi::rank() == 0 )
    {
        csv.open( prm.io_parameters.outdir + "/stokes_assess.csv" );
        csv << "level,rmu,amp,jump_width,freeslip,tolerance,converged,iterations,final_relative_residual,"
               "true_residual_over_rhs,solve_time_s,u_rel_l2_err,u_rel_max_err,p_rel_l2_err\n"
            << std::setprecision( 10 );
    }

    for ( size_t i = 0; i < sweep.tolerances.size(); i++ )
    {
        const double tol = sweep.tolerances[i];
        logroot << "\n=== Assess sweep " << i << ": relative tolerance " << tol << " ===" << std::endl;
        linalg::assign( u, ScalarType( 0 ) );
        stokes.set_krylov_stopping_criteria( tol, ScalarType( 0 ), max_iterations );
        Kokkos::fence();
        const double t0 = MPI_Wtime();
        stokes.solve_with_body_force( force, true );
        Kokkos::fence();
        const double solve_time = MPI_Wtime() - t0;

        const auto       history   = stokes.last_residual_history();
        const ScalarType final_rel = history.empty() ? ScalarType( 0 ) : history.back().relative_residual;
        const int        its       = history.empty() ? 0 : history.back().iteration;
        const bool       converged = !history.empty() && final_rel <= tol;
        const ScalarType true_rel  = stokes.residual_norm() / stokes.rhs_norm();

        linalg::assign( err, u );
        remove_mean( err.block_2() );
        linalg::lincomb( err, { 1.0, -1.0 }, { err, exact } );
        const ScalarType eu = linalg::norm_2( err.block_1() ) / nu, ep = linalg::norm_2( err.block_2() ) / np;
        const ScalarType eu_inf = linalg::norm_inf( err.block_1() ) / nu_inf;

        logroot << "ASSESS_RESULT level " << prm.mesh_parameters.refinement_level_mesh_max << " bc "
                << ( fs_cmb ? "fs" : "d" ) << " rmu " << vv.rmu << " amp " << vv.amp << " jumpw " << vv.jump_w << " tol "
                << tol << " its " << its << " conv " << converged << " rel_res " << final_rel << " true_res "
                << true_rel << " time " << solve_time << " vel_rel " << eu << " vel_inf " << eu_inf << " pre_rel " << ep
                << std::endl;
        if ( mpi::rank() == 0 )
            csv << prm.mesh_parameters.refinement_level_mesh_max << "," << vv.rmu << "," << vv.amp << "," << vv.jump_w
                << "," << fs_cmb << "," << tol << "," << converged << "," << its << "," << final_rel << "," << true_rel
                << "," << solve_time << "," << eu << "," << eu_inf << "," << ep << std::endl;
    }

    write_timer_tree( prm.io_parameters, 0 );
    return { Ok{} };
}

Result<> run( const Parameters& prm, const SweepParameters& sweep )
{
    if ( sweep.assess )
        return run_assess( prm, sweep );
    auto table = std::make_shared< util::Table >();

    if ( !prm.io_parameters.load_checkpoint )
    {
        return { "No snapshot given. Pass --load-checkpoint true --checkpoint-dir <xdmf dir> --checkpoint-step <step>." };
    }

    if ( const auto create_directories_result = create_output_directories( prm.io_parameters );
         create_directories_result.is_err() )
    {
        return create_directories_result.error();
    }

    // ---- Mesh hierarchy (identical to the mantle circulation app) ----

    std::vector< std::shared_ptr< DistributedDomain > >               domains;
    std::vector< Grid3DDataVec< ScalarType, 3 > >                     coords_shell;
    std::vector< Grid2DDataScalar< ScalarType > >                     coords_radii;
    std::vector< Grid4DDataScalar< grid::NodeOwnershipFlag > >        ownership_mask_data;
    std::vector< Grid4DDataScalar< grid::shell::ShellBoundaryFlag > > boundary_mask_data;

    const int lat_sdr = ( prm.mesh_parameters.lat_sdr >= 0 ) ? prm.mesh_parameters.lat_sdr :
                                                               prm.mesh_parameters.refinement_level_subdomains;
    const int rad_sdr = ( prm.mesh_parameters.rad_sdr >= 0 ) ? prm.mesh_parameters.rad_sdr :
                                                               prm.mesh_parameters.refinement_level_subdomains;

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

    const int  num_levels     = domains.size();
    const auto velocity_level = num_levels - 1;
    const auto pressure_level = num_levels - 2;

    VectorW1Scalar< ScalarType > T( "T", ( *domains[velocity_level] ), ownership_mask_data[velocity_level] );
    VectorW1Scalar< ScalarType > Tdev( "Tdev", ( *domains[velocity_level] ), ownership_mask_data[velocity_level] );

    const bool pda_form =
        ( prm.physics_parameters.compressible &&
          ( prm.physics_parameters.compressible_form == CompressibleForm::PDA ||
            prm.physics_parameters.compressible_form == CompressibleForm::PDA_ENTROPY ) );
    if ( pda_form )
    {
        return { "The PDA formulations need the 3-D density of the energy solver and are not supported here." };
    }

    Grid2DDataScalar< ScalarType > T_ref(
        "T_ref", coords_radii[velocity_level].extent( 0 ), coords_radii[velocity_level].extent( 1 ) );
    Grid2DDataScalar< ScalarType > rho_profile(
        "rho_profile", coords_radii[velocity_level].extent( 0 ), coords_radii[velocity_level].extent( 1 ) );
    Grid2DDataScalar< ScalarType > alpha_profile(
        "alpha_profile", coords_radii[velocity_level].extent( 0 ), coords_radii[velocity_level].extent( 1 ) );
    Grid2DDataScalar< ScalarType > cp_profile(
        "cp_profile", coords_radii[velocity_level].extent( 0 ), coords_radii[velocity_level].extent( 1 ) );

    const auto num_dofs_fe_scalar =
        kernels::common::count_masked< long >( ownership_mask_data[num_levels - 1], grid::NodeOwnershipFlag::OWNED );
    const auto num_dofs_velocity = 3 * num_dofs_fe_scalar;
    const auto num_dofs_pressure =
        kernels::common::count_masked< long >( ownership_mask_data[num_levels - 2], grid::NodeOwnershipFlag::OWNED );

    logroot << "Degrees of freedom in (u,p) = (" << num_dofs_velocity << ", " << num_dofs_pressure << ")"
            << std::endl;
    logroot << "Rayleigh number: " << prm.physics_parameters.rayleigh_number << std::endl;
    logroot << "Reference viscosity: " << prm.physics_parameters.viscosity_parameters.reference_viscosity << std::endl;

    radial_profile_init(
        T_ref, rho_profile, alpha_profile, cp_profile, *domains[velocity_level], coords_radii[velocity_level], prm );

    BoundaryConditions bcs = {
        { CMB, DIRICHLET },
        { SURFACE, DIRICHLET },
    };
    if ( prm.boundary_parameters.velocity_bc_cmb == BoundaryConditionsParameters::VelocityBC::FREE_SLIP )
        grid::shell::set_boundary_condition_flag( bcs, CMB, FREESLIP );
    if ( prm.boundary_parameters.velocity_bc_surface == BoundaryConditionsParameters::VelocityBC::FREE_SLIP )
        grid::shell::set_boundary_condition_flag( bcs, SURFACE, FREESLIP );

    // ---- The production Stokes solver ----

    StokesContext< ScalarType > stokes(
        domains, coords_shell, coords_radii, ownership_mask_data, boundary_mask_data, bcs, agglom, prm, table );

    auto& u = stokes.solution();

    // ---- Snapshot ----

    // Fills T_ref (the initial temperature in T is overwritten by the snapshot below).
    initialize_temperature_fields(
        T,
        T_ref,
        ( *domains[velocity_level] ),
        coords_shell[velocity_level],
        coords_radii[velocity_level],
        ownership_mask_data[velocity_level],
        boundary_mask_data[velocity_level],
        prm );

    VectorW1IsoW2W1< ScalarType > snapshot(
        "snapshot",
        *domains[velocity_level],
        *domains[pressure_level],
        ownership_mask_data[velocity_level],
        ownership_mask_data[pressure_level] );
    linalg::assign( snapshot, ScalarType( 0 ) );

    int        snapshot_timestep   = 0;
    ScalarType snapshot_model_time = 0;
    // Agent GN: TERRA_GN_LOAD_LEVEL=L loads the checkpoint on a separate level-L mesh (same subdomain layout) and
    // transfers T and u to the solve level: injection when coarser, index-space (tri)linear interpolation when
    // finer by one level. Snapshot pressure, the viscosity check and TERRA_GN_GUESS_STEP are skipped then.
    const int gn_load_level = std::getenv( "TERRA_GN_LOAD_LEVEL" ) ? std::atoi( std::getenv( "TERRA_GN_LOAD_LEVEL" ) ) :
                                                                     prm.mesh_parameters.refinement_level_mesh_max;
    const bool gn_transfer = gn_load_level != prm.mesh_parameters.refinement_level_mesh_max;
    if ( !gn_transfer )
    {
        load_temperature_checkpoint(
            snapshot.block_1(),
            T,
            snapshot_timestep,
            snapshot_model_time,
            ( *domains[velocity_level] ),
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            prm );
    }
    else
    {
        const int fine = prm.mesh_parameters.refinement_level_mesh_max;
        if ( gn_load_level != fine + 1 && gn_load_level != fine - 1 )
            Kokkos::abort( "TERRA_GN_LOAD_LEVEL must differ from the solve level by one" );
        const int  idx_top   = velocity_level;
        const int  rad_level = gn_load_level + prm.mesh_parameters.radial_extra_levels;
        auto       dom_l     = std::make_shared< DistributedDomain >( DistributedDomain::create_uniform_on_comm(
            agglom.comm( idx_top ),
            gn_load_level,
            build_shell_radii< double >( prm.mesh_parameters, ( 1 << rad_level ) + 1 ),
            lat_sdr,
            rad_sdr,
            agglom.subdomain_fn( idx_top ) ) );
        auto cs_l  = grid::shell::subdomain_unit_sphere_single_shell_coords< ScalarType >( *dom_l );
        auto cr_l  = grid::shell::subdomain_shell_radii< ScalarType >( *dom_l );
        auto own_l = grid::setup_node_ownership_mask_data( *dom_l );
        VectorW1Scalar< ScalarType >  T_l( "T_load", *dom_l, own_l );
        VectorW1Vec< ScalarType, 3 > u_l( "u_load", *dom_l, own_l );
        load_temperature_checkpoint( u_l, T_l, snapshot_timestep, snapshot_model_time, *dom_l, cs_l, cr_l, prm );
        auto       Ts  = T_l.grid_data();
        auto       us  = u_l.grid_data();
        auto       Tt  = T.grid_data();
        auto       ut  = snapshot.block_1().grid_data();
        auto       cst = coords_shell[velocity_level];
        const bool up  = gn_load_level < fine; // target finer than source
        // agent HW: TERRA_HW_LOAD_FW=1: full-weighting restriction of T (weights 2^-(|dx|+|dy|+|dr|) over the 3x3x3
        // source neighbourhood; directions in which the node lies on a subdomain/shell boundary are not averaged, so
        // duplicated interface nodes get the same value on every subdomain) instead of injection.
        const bool hw_fw = !std::getenv( "TERRA_HW_LOAD_FW" ) || std::atoi( std::getenv( "TERRA_HW_LOAD_FW" ) ) > 0; // GN: default on (ONE_SOLVER v1)
        if ( hw_fw && !up )
            logroot << "HW: full-weighting restriction of T (TERRA_HW_LOAD_FW)" << std::endl;
        if ( Ts.extent( 0 ) != Tt.extent( 0 ) )
            Kokkos::abort( "GN transfer: different number of local subdomains" );
        double cdiff = 0;
        Kokkos::parallel_reduce(
            "gn_level_transfer",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { Tt.extent( 0 ), Tt.extent( 1 ), Tt.extent( 2 ), Tt.extent( 3 ) } ),
            KOKKOS_LAMBDA( int id, int x, int y, int r, double& md ) {
                if ( !up )
                {
                    Tt( id, x, y, r ) = Ts( id, 2 * x, 2 * y, 2 * r );
                    if ( hw_fw )
                    {
                        const int nxs = Ts.extent( 1 ), nys = Ts.extent( 2 ), nrs = Ts.extent( 3 );
                        const int X = 2 * x, Yy = 2 * y, R = 2 * r;
                        const int ax = ( X == 0 || X == nxs - 1 ) ? 0 : 1, ay = ( Yy == 0 || Yy == nys - 1 ) ? 0 : 1,
                                  ar = ( R == 0 || R == nrs - 1 ) ? 0 : 1;
                        double sw = 0, sv = 0;
                        for ( int a = -ax; a <= ax; a++ )
                            for ( int b = -ay; b <= ay; b++ )
                                for ( int c = -ar; c <= ar; c++ )
                                {
                                    const double w = 1.0 / double( 1 << ( ( a != 0 ) + ( b != 0 ) + ( c != 0 ) ) );
                                    sw += w;
                                    sv += w * double( Ts( id, X + a, Yy + b, R + c ) );
                                }
                        Tt( id, x, y, r ) = ScalarType( sv / sw );
                    }
                    for ( int d = 0; d < 3; d++ )
                        ut( id, x, y, r, d ) = us( id, 2 * x, 2 * y, 2 * r, d );
                    for ( int d = 0; d < 3; d++ )
                    {
                        const double e = Kokkos::abs( double( cst( id, x, y, d ) - cs_l( id, 2 * x, 2 * y, d ) ) );
                        md             = e > md ? e : md;
                    }
                    return;
                }
                const int x0 = x / 2, x1 = ( x + 1 ) / 2, y0 = y / 2, y1 = ( y + 1 ) / 2, r0 = r / 2, r1 = ( r + 1 ) / 2;
                double    tv = 0, uv[3] = { 0, 0, 0 };
                for ( int a = 0; a < 2; a++ )
                    for ( int b = 0; b < 2; b++ )
                        for ( int c = 0; c < 2; c++ )
                        {
                            const int xi = a ? x1 : x0, yi = b ? y1 : y0, ri = c ? r1 : r0;
                            tv += 0.125 * Ts( id, xi, yi, ri );
                            for ( int d = 0; d < 3; d++ )
                                uv[d] += 0.125 * us( id, xi, yi, ri, d );
                        }
                Tt( id, x, y, r ) = ScalarType( tv );
                for ( int d = 0; d < 3; d++ )
                    ut( id, x, y, r, d ) = ScalarType( uv[d] );
                if ( x % 2 == 0 && y % 2 == 0 )
                    for ( int d = 0; d < 3; d++ )
                    {
                        const double e = Kokkos::abs( double( cst( id, x, y, d ) - cs_l( id, x / 2, y / 2, d ) ) );
                        md             = e > md ? e : md;
                    }
            },
            Kokkos::Max< double >( cdiff ) );
        MPI_Allreduce( MPI_IN_PLACE, &cdiff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        logroot << "GN: checkpoint loaded on level " << gn_load_level << " and transferred to level " << fine
                << " (max coordinate mismatch of nested nodes " << cdiff << ")" << std::endl;
        if ( cdiff > 1e-6 )
            Kokkos::abort( "GN transfer: subdomain layouts differ" );
    }

    // Pressure of the snapshot (optional, only used for the snapshot start vector and its residual).
    bool              have_snapshot_pressure = false;
    const std::string xdmf_dir               = prm.io_parameters.checkpoint_dir + "/xdmf";
    const std::string pressure_dir           = prm.io_parameters.checkpoint_dir + "/xdmf_p";
    if ( !gn_transfer && io::read_xdmf_checkpoint_metadata( pressure_dir ).is_ok() )
    {
        const auto metadata_p = io::read_xdmf_checkpoint_metadata( pressure_dir ).unwrap();
        auto       success_p  = io::read_xdmf_checkpoint_grid(
            pressure_dir,
            std::string( "u_p" ),
            prm.io_parameters.checkpoint_step,
            *domains[pressure_level],
            snapshot.block_2().grid_data() );
        if ( success_p.is_ok() )
        {
            have_snapshot_pressure = true;
            if ( metadata_p.is_dimensional == 1 )
            {
                kernels::common::scale(
                    snapshot.block_2().grid_data(),
                    ScalarType( 1 ) / ( prm.physics_parameters.viscosity_parameters.reference_viscosity *
                                        prm.physics_parameters.characteristic_velocity /
                                        prm.mesh_parameters.mantle_thickness_m ) );
            }
            logroot << "Loaded the snapshot pressure from " << pressure_dir << std::endl;
        }
        else
        {
            linalg::assign( snapshot.block_2(), ScalarType( 0 ) );
            logroot << "No snapshot pressure: " << success_p.error() << std::endl;
        }
    }
    else
    {
        logroot << "No snapshot pressure directory " << pressure_dir << std::endl;
    }

    // Agent GN (stress tests, opt-in via environment, inert by default).
    //   TERRA_GN_GUESS_STEP=s : with --sweep-initial-guess snapshot, the start vector (u, p) is the snapshot of
    //                           step s of the same run (warm start from an earlier state); the lagged velocity
    //                           stays the one of the solved step, so the discrete problem is unchanged.
    //   TERRA_GN_TSHARP=k     : sharpen the temperature, T <- 0.5 + 0.5 tanh(k (T - 0.5)) / tanh(k / 2)
    //                           (fixes T = 0, 0.5, 1; thinner boundary layers / plume and slab walls).
    VectorW1IsoW2W1< ScalarType > gn_guess(
        "gn_guess",
        *domains[velocity_level],
        *domains[pressure_level],
        ownership_mask_data[velocity_level],
        ownership_mask_data[pressure_level] );
    bool gn_have_guess = false;
    if ( const char* gs = gn_transfer ? nullptr : std::getenv( "TERRA_GN_GUESS_STEP" ) )
    {
        Parameters prm2                    = prm;
        prm2.io_parameters.checkpoint_step = std::atoi( gs );
        VectorW1Scalar< ScalarType > T2( "T2", ( *domains[velocity_level] ), ownership_mask_data[velocity_level] );
        int        ts2 = 0;
        ScalarType mt2 = 0;
        linalg::assign( gn_guess, ScalarType( 0 ) );
        load_temperature_checkpoint(
            gn_guess.block_1(),
            T2,
            ts2,
            mt2,
            ( *domains[velocity_level] ),
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            prm2 );
        if ( io::read_xdmf_checkpoint_metadata( pressure_dir ).is_ok() )
        {
            const auto metadata_p = io::read_xdmf_checkpoint_metadata( pressure_dir ).unwrap();
            if ( io::read_xdmf_checkpoint_grid(
                     pressure_dir,
                     std::string( "u_p" ),
                     prm2.io_parameters.checkpoint_step,
                     *domains[pressure_level],
                     gn_guess.block_2().grid_data() )
                     .is_ok() &&
                 metadata_p.is_dimensional == 1 )
                kernels::common::scale(
                    gn_guess.block_2().grid_data(),
                    ScalarType( 1 ) / ( prm.physics_parameters.viscosity_parameters.reference_viscosity *
                                        prm.physics_parameters.characteristic_velocity /
                                        prm.mesh_parameters.mantle_thickness_m ) );
        }
        gn_have_guess = true;
        logroot << "GN: start vector from snapshot step " << prm2.io_parameters.checkpoint_step << " (model time "
                << mt2 << ")" << std::endl;
    }
    if ( const char* ks = std::getenv( "TERRA_GN_TSHARP" ) )
    {
        const double k  = std::atof( ks );
        const double th = std::tanh( 0.5 * k );
        auto         Tg = T.grid_data();
        Kokkos::parallel_for(
            "gn_tsharp",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { Tg.extent( 0 ), Tg.extent( 1 ), Tg.extent( 2 ), Tg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int a, int b, int c, int d ) {
                Tg( a, b, c, d ) = ScalarType( 0.5 + 0.5 * Kokkos::tanh( k * ( double( Tg( a, b, c, d ) ) - 0.5 ) ) / th );
            } );
        Kokkos::fence();
        logroot << "GN: temperature sharpened, k = " << k << std::endl;
    }

    logroot << "Snapshot temperature (nondimensional): max |T| = " << linalg::norm_inf( T ) << std::endl;

    subtract_radial_profile( Tdev, T, T_ref, *domains[velocity_level] );

    if ( prm.physics_parameters.viscosity_parameters.law != ViscosityLaw::CONSTANT )
    {
        logroot << "Computing the temperature-dependent viscosity ..." << std::endl;
        if ( prm.physics_parameters.viscosity_parameters.law == ViscosityLaw::FK_TYPE3 )
            stokes.update_viscosity( Tdev );
        else
            stokes.update_viscosity( T );
    }

    // agent HB (G3 refresh test): TERRA_HB_ETA_LOAD=<prefix> replaces the fine viscosity by <prefix>_r<rank>.bin
    // (raw dump of --sweep-g3-dump-at, same decomposition) before the first solve: a fresh setup with that viscosity.
    if ( const char* pf = std::getenv( "TERRA_HB_ETA_LOAD" ) )
    {
        VectorW1Scalar< ScalarType > el( "hb_eta_load", *domains[velocity_level], ownership_mask_data[velocity_level] );
        auto          h = Kokkos::create_mirror_view( Kokkos::HostSpace(), el.grid_data() );
        std::ifstream in( std::string( pf ) + "_r" + std::to_string( mpi::rank() ) + ".bin", std::ios::binary );
        in.read( reinterpret_cast< char* >( h.data() ), sizeof( ScalarType ) * h.size() );
        if ( !in )
            return { std::string( "TERRA_HB_ETA_LOAD: could not read " ) + pf };
        Kokkos::deep_copy( el.grid_data(), h );
        stokes.g3_set_fine_viscosity( el );
        logroot << "HB: fine viscosity loaded from " << pf << " (fresh setup)" << std::endl;
    }

    // Cross-check of the setup: the viscosity computed here against the viscosity stored in the snapshot.
    {
        const auto metadata = io::read_xdmf_checkpoint_metadata( xdmf_dir ).unwrap();
        const bool has_eta  = std::any_of(
            metadata.grid_data_files.begin(), metadata.grid_data_files.end(), []( const auto& f ) {
                return f.grid_name_string == "eta";
            } );
        if ( has_eta && !gn_transfer )
        {
            VectorW1Scalar< ScalarType > eta_snapshot(
                "eta_snapshot", ( *domains[velocity_level] ), ownership_mask_data[velocity_level] );
            auto success_eta = io::read_xdmf_checkpoint_grid(
                xdmf_dir,
                std::string( "eta" ),
                prm.io_parameters.checkpoint_step,
                *domains[velocity_level],
                eta_snapshot.grid_data() );
            if ( success_eta.is_ok() )
            {
                if ( metadata.is_dimensional == 1 )
                    kernels::common::scale(
                        eta_snapshot.grid_data(),
                        ScalarType( 1 ) / prm.physics_parameters.viscosity_parameters.reference_viscosity );
                const ScalarType eta_snapshot_norm = linalg::norm_2( eta_snapshot );
                const ScalarType eta_snapshot_max  = linalg::norm_inf( eta_snapshot );
                linalg::lincomb( eta_snapshot, { 1.0, -1.0 }, { eta_snapshot, stokes.eta_fine() } );
                logroot << "Viscosity check: max eta here " << linalg::norm_inf( stokes.eta_fine() )
                        << ", max eta snapshot " << eta_snapshot_max << ", relative l2 difference "
                        << linalg::norm_2( eta_snapshot ) / eta_snapshot_norm << ", max difference "
                        << linalg::norm_inf( eta_snapshot ) << std::endl;
            }
            else
            {
                logroot << "Viscosity check skipped: " << success_eta.error() << std::endl;
            }
        }
    }

    // ---- Plate velocities at the age of the snapshot ----

    const ScalarType plate_age_Ma =
        ( sweep.plate_age_Ma >= 0 ) ?
            static_cast< ScalarType >( sweep.plate_age_Ma ) :
            static_cast< ScalarType >( prm.boundary_parameters.plate_parameters.initial_plate_age );

    std::shared_ptr< plates::PlateVelocityProvider > oracle;
    std::optional< VectorW1IsoW2W1< ScalarType > >   plate_velocities;

    if ( prm.boundary_parameters.plate_parameters.apply_plate_velocities )
    {
        const ScalarType plate_velocity_nondim_scale =
            ScalarType( 1 ) / ( prm.physics_parameters.characteristic_velocity *
                                prm.boundary_parameters.plate_parameters.plate_velocity_scaling );

        plate_velocities.emplace(
            "plate_velocities",
            *domains[velocity_level],
            *domains[pressure_level],
            ownership_mask_data[velocity_level],
            ownership_mask_data[pressure_level] );

        if ( sweep.surface_from_snapshot )
        {
            // The snapshot velocity carries the plate velocities the run applied on the surface.
            // The boundary data vector must vanish away from the surface.
            linalg::assign( *plate_velocities, ScalarType( 0 ) );
            kernels::common::assign_masked_else_keep_old(
                plate_velocities->block_1().grid_data(),
                snapshot.block_1().grid_data(),
                boundary_mask_data[velocity_level],
                SURFACE );
            logroot << "Surface velocity boundary values taken from the snapshot, max |u_i| "
                    << linalg::norm_inf( plate_velocities->block_1() ) * prm.physics_parameters.calc_cm_per_year
                    << " cm/a" << std::endl;
        }
        else
        {
            oracle = initialise_plates(
                prm.boundary_parameters.plate_parameters.plates_topologies_path,
                prm.boundary_parameters.plate_parameters.plates_reconstructions_path );

            extract_plate_velocities(
                plate_age_Ma,
                plate_velocities->block_1().grid_data(),
                *oracle,
                coords_shell[velocity_level],
                coords_radii[velocity_level],
                prm.boundary_parameters.plate_parameters.interpolate_plates_in_time,
                plate_velocity_nondim_scale,
                *domains[velocity_level] );
        }
    }

    // ---- Output ----

    // u - reference velocity (written with --sweep-write-xdmf).
    VectorW1Vec< ScalarType, 3 > err_ref( "u_minus_reference", *domains[velocity_level], ownership_mask_data[velocity_level] );

    std::optional< io::XDMFOutput< ScalarType > > xdmf_output;
    if ( sweep.write_xdmf )
    {
        xdmf_output.emplace(
            prm.io_parameters.outdir + "/" + prm.io_parameters.xdmf_dir,
            ( *domains[velocity_level] ),
            coords_shell[velocity_level],
            coords_radii[velocity_level],
            prm.mesh_parameters.mantle_thickness_m / prm.mesh_parameters.radius_surface_m );
        xdmf_output->add( T.grid_data() );
        xdmf_output->add( u.block_1().grid_data() );
        xdmf_output->add( stokes.eta_fine().grid_data() );
        xdmf_output->add( err_ref.grid_data() ); // float32: the difference itself, so 7 digits of it
    }

    const int max_iterations = ( sweep.max_iterations > 0 ) ? sweep.max_iterations :
                                                              prm.stokes_solver_parameters.krylov_max_iterations;

    VectorW1IsoW2W1< ScalarType > reference(
        "reference",
        *domains[velocity_level],
        *domains[pressure_level],
        ownership_mask_data[velocity_level],
        ownership_mask_data[pressure_level] );
    VectorW1IsoW2W1< ScalarType > baseline(
        "hg_baseline",
        *domains[velocity_level],
        *domains[pressure_level],
        ownership_mask_data[velocity_level],
        ownership_mask_data[pressure_level] );
    bool                          have_baseline = false;
    VectorW1IsoW2W1< ScalarType > difference(
        "difference",
        *domains[velocity_level],
        *domains[pressure_level],
        ownership_mask_data[velocity_level],
        ownership_mask_data[pressure_level] );

    const auto v_rms = [&]( const VectorW1Vec< ScalarType, 3 >& velocity ) {
        return compute_v_rms(
            *domains[velocity_level], velocity, coords_shell[velocity_level], coords_radii[velocity_level] );
    };

    // Relative l2 / max difference of two velocity (block 1) or pressure (block 2) fields.
    const auto rel_diff_u = [&]( const VectorW1IsoW2W1< ScalarType >& a, const VectorW1IsoW2W1< ScalarType >& b ) {
        linalg::lincomb( difference.block_1(), { 1.0, -1.0 }, { a.block_1(), b.block_1() } );
        const ScalarType nb = linalg::norm_2( b.block_1() );
        return std::pair< ScalarType, ScalarType >{
            linalg::norm_2( difference.block_1() ) / ( nb > 0 ? nb : 1 ), linalg::norm_inf( difference.block_1() ) };
    };
    const auto rel_diff_p = [&]( const VectorW1IsoW2W1< ScalarType >& a, const VectorW1IsoW2W1< ScalarType >& b ) {
        linalg::lincomb( difference.block_2(), { 1.0, -1.0 }, { a.block_2(), b.block_2() } );
        const ScalarType nb = linalg::norm_2( b.block_2() );
        return linalg::norm_2( difference.block_2() ) / ( nb > 0 ? nb : 1 );
    };

    const ScalarType cm_per_year  = prm.physics_parameters.calc_cm_per_year;
    const ScalarType v_rms_snap   = v_rms( snapshot.block_1() );
    const ScalarType u_max_snap   = linalg::norm_inf( snapshot.block_1() );

    logroot << "\n--------- Stokes tolerance sweep ---------" << std::endl;
    logroot << "Snapshot            : " << prm.io_parameters.checkpoint_dir << ", step "
            << prm.io_parameters.checkpoint_step << std::endl;
    // (agent HS, G6) TERRA_HS_FORCING=nobuoy: zero buoyancy (viscosity unchanged, plate-driven only);
    //                 TERRA_HS_FORCING=noplates: plates at rest (surface Dirichlet velocity 0, buoyancy only).
    if ( const char* hf = std::getenv( "TERRA_HS_FORCING" ) )
    {
        const std::string f( hf );
        if ( f == "nobuoy" )
        {
            linalg::assign( Tdev, ScalarType( 0 ) );
            logroot << "[HS forcing] buoyancy set to zero (Tdev = 0), viscosity unchanged" << std::endl;
        }
        else if ( f == "noplates" && plate_velocities )
        {
            linalg::assign( *plate_velocities, ScalarType( 0 ) );
            logroot << "[HS forcing] plates at rest: surface Dirichlet velocity set to zero" << std::endl;
        }
        else
            logroot << "[HS forcing] unknown or inapplicable TERRA_HS_FORCING=" << f << std::endl;
    }
    if ( !prm.boundary_parameters.plate_parameters.apply_plate_velocities )
        logroot << "Surface velocity    : boundary condition of the configuration (no plates)" << std::endl;
    else if ( sweep.surface_from_snapshot )
        logroot << "Surface velocity    : from the snapshot" << std::endl;
    else
        logroot << "Surface velocity    : plate reconstruction at " << plate_age_Ma << " Ma" << std::endl;
    logroot << "Start vector        : " << ( sweep.guess_from_snapshot ? "snapshot" : "zero" ) << std::endl;
    logroot << "Lagged velocity     : " << ( sweep.lagged_from_snapshot ? "snapshot" : "zero" ) << std::endl;
    logroot << "Iteration budget    : " << max_iterations << " (restart "
            << prm.stokes_solver_parameters.krylov_restart << ")" << std::endl;
    logroot << "Snapshot V_rms      : " << v_rms_snap << " (" << v_rms_snap * cm_per_year << " cm/a), max |u_i| "
            << u_max_snap * cm_per_year << " cm/a" << std::endl;

    std::ofstream csv, csv_hist;
    if ( mpi::rank() == 0 )
    {
        csv.open( prm.io_parameters.outdir + "/stokes_sweep.csv" );
        csv << "tolerance,converged,iterations,final_relative_residual_fgmres,initial_residual,rhs_norm,"
               "true_residual,true_residual_over_rhs,solve_time_s,v_rms,v_rms_cm_per_year,u_max_cm_per_year,"
               "u_rel_l2_diff_to_reference,u_max_diff_to_reference_cm_per_year,p_rel_l2_diff_to_reference,"
               "u_rel_l2_diff_to_snapshot,u_max_diff_to_snapshot_cm_per_year\n";
        csv << std::setprecision( 10 );
        csv_hist.open( prm.io_parameters.outdir + "/stokes_sweep_history.csv" );
        csv_hist << "tolerance,iteration,relative_residual,absolute_residual\n";
        csv_hist << std::setprecision( 10 );
    }

    // agent BF-C: reference solution of the UNSTABILISED operator (hourglass C = 0), same state and options.
    if ( sweep.hg_baseline_tol > 0 && fe::wedge::operators::shell::g_edd_hg_c > 0 )
    {
        const double c_hg                           = fe::wedge::operators::shell::g_edd_hg_c;
        fe::wedge::operators::shell::g_edd_hg_c = 0.0;
        logroot << "\n=== HG baseline: hourglass C = 0, relative tolerance " << sweep.hg_baseline_tol << " ===" << std::endl;
        if ( sweep.guess_from_snapshot )
            linalg::assign( u, snapshot );
        else
            linalg::assign( u, ScalarType( 0 ) );
        if ( sweep.lagged_from_snapshot )
            stokes.set_lagged_velocity( snapshot.block_1() );
        else
        {
            linalg::assign( difference.block_1(), ScalarType( 0 ) );
            stokes.set_lagged_velocity( difference.block_1() );
        }
        stokes.set_krylov_stopping_criteria( sweep.hg_baseline_tol, ScalarType( 0 ), 4 * max_iterations );
        Kokkos::fence();
        const double tb0 = MPI_Wtime();
        stokes.solve_tala_or_incompressible(
            Tdev, rho_profile, alpha_profile, plate_velocities, prm.physics_parameters.compressible, true );
        Kokkos::fence();
        const auto hb = stokes.last_residual_history();
        logroot << "HG baseline: " << ( hb.empty() ? 0 : hb.back().iteration ) << " iterations, relative residual "
                << ( hb.empty() ? 0.0 : double( hb.back().relative_residual ) ) << ", true |f - K u| / |f| "
                << stokes.residual_norm() / stokes.rhs_norm() << ", " << MPI_Wtime() - tb0 << " s" << std::endl;
        linalg::assign( baseline, u );
        have_baseline                           = true;
        fe::wedge::operators::shell::g_edd_hg_c = c_hg;
    }

    for ( size_t i = 0; i < sweep.tolerances.size(); i++ )
    {
        const double tol = sweep.tolerances[i];

        logroot << "\n=== Sweep " << i << ": relative tolerance " << tol << " ===" << std::endl;

        // Same state for every solve.
        if ( sweep.guess_from_snapshot && gn_have_guess )
            linalg::assign( u, gn_guess );
        else if ( sweep.guess_from_snapshot )
            linalg::assign( u, snapshot );
        else
            linalg::assign( u, ScalarType( 0 ) );

        if ( sweep.lagged_from_snapshot )
        {
            stokes.set_lagged_velocity( snapshot.block_1() );
        }
        else
        {
            linalg::assign( difference.block_1(), ScalarType( 0 ) );
            stokes.set_lagged_velocity( difference.block_1() );
        }

        stokes.set_krylov_stopping_criteria( tol, ScalarType( 0 ), max_iterations );
        dp_deflation_off_flag() = sweep.deflproof_off_from >= 0 && static_cast< int >( i ) >= sweep.deflproof_off_from;
        logroot << "[dp] sweep " << i << ": velocity deflation " << ( dp_deflation_off_flag() ? "OFF" : "as configured" )
                << std::endl;

        Kokkos::fence();
        const double t0 = MPI_Wtime();
        stokes.solve_tala_or_incompressible(
            Tdev, rho_profile, alpha_profile, plate_velocities, prm.physics_parameters.compressible, true );
        Kokkos::fence();
        const double solve_time = MPI_Wtime() - t0;

        const auto history = stokes.last_residual_history();
        if ( sweep.diagnose )
            stokes.diagnose_residual();

        stokes.print_weighted_residual();
        const ScalarType rhs_norm      = stokes.rhs_norm();
        const ScalarType true_residual = stokes.residual_norm();
        const ScalarType initial_res   = history.empty() ? ScalarType( 0 ) : history.front().absolute_residual;
        const ScalarType final_rel     = history.empty() ? ScalarType( 0 ) : history.back().relative_residual;
        const int        iterations    = history.empty() ? 0 : history.back().iteration;
        const bool       converged     = !history.empty() && final_rel <= tol;

        if ( i == 0 )
            linalg::assign( reference, u );
        if ( i == 0 && sweep.deflproof )
        {
            const std::string dpdir = prm.io_parameters.outdir + "/deflproof";
            if ( mpi::rank() == 0 )
                std::filesystem::create_directories( dpdir );
            MPI_Barrier( MPI_COMM_WORLD );
            if ( sweep.deflproof & ~1 )
                stokes.dp_analysis( dpdir, sweep.deflproof );
            if ( sweep.deflproof & 1 )
                stokes.dp_enable_tracking( reference, dpdir );
        }
        linalg::lincomb( err_ref, { 1.0, -1.0 }, { u.block_1(), reference.block_1() } );

        const auto [du_ref_l2, du_ref_max]   = rel_diff_u( u, reference );
        const auto dp_ref_l2                 = rel_diff_p( u, reference );
        const auto [du_snap_l2, du_snap_max] = rel_diff_u( u, snapshot );
        const ScalarType v_rms_i             = v_rms( u.block_1() );
        const ScalarType u_max_i             = linalg::norm_inf( u.block_1() );

        logroot << "tolerance " << tol << ": " << ( converged ? "converged" : "NOT converged" ) << " after "
                << iterations << " iterations, " << solve_time << " s" << std::endl;
        logroot << "  residual: FGMRES relative " << final_rel << ", true |f - K u| " << true_residual
                << ", over |f| " << true_residual / rhs_norm << std::endl;
        logroot << "  V_rms " << v_rms_i << " (" << v_rms_i * cm_per_year << " cm/a), max |u_i| "
                << u_max_i * cm_per_year << " cm/a" << std::endl;
        logroot << "  velocity vs reference (tolerance " << sweep.tolerances[0] << "): relative l2 " << du_ref_l2
                << ", max " << du_ref_max * cm_per_year << " cm/a; pressure relative l2 " << dp_ref_l2 << std::endl;
        logroot << "  velocity vs snapshot: relative l2 " << du_snap_l2 << ", max " << du_snap_max * cm_per_year
                << " cm/a" << std::endl;
        if ( have_baseline )
        {
            const auto [du_b_l2, du_b_max] = rel_diff_u( u, baseline );
            const auto dp_b_l2             = rel_diff_p( u, baseline );
            const auto vb                  = v_rms( baseline.block_1() );
            logroot << "  HG vs unstabilised (C = 0): velocity relative l2 " << du_b_l2 << ", max " << du_b_max * cm_per_year
                    << " cm/a; pressure relative l2 " << dp_b_l2 << "; V_rms " << v_rms_i * cm_per_year << " vs "
                    << vb * cm_per_year << " cm/a" << std::endl;
        }

        if ( mpi::rank() == 0 )
        {
            csv << tol << "," << ( converged ? 1 : 0 ) << "," << iterations << "," << final_rel << "," << initial_res
                << "," << rhs_norm << "," << true_residual << "," << true_residual / rhs_norm << "," << solve_time
                << "," << v_rms_i << "," << v_rms_i * cm_per_year << "," << u_max_i * cm_per_year << "," << du_ref_l2
                << "," << du_ref_max * cm_per_year << "," << dp_ref_l2 << "," << du_snap_l2 << ","
                << du_snap_max * cm_per_year << std::endl;
            for ( const auto& h : history )
                csv_hist << tol << "," << h.iteration << "," << h.relative_residual << "," << h.absolute_residual
                         << "\n";
            csv_hist.flush();
        }

        if ( sweep.write_xdmf )
        {
            if ( prm.devel_parameters.output_dimensional )
                kernels::common::scale( u.block_1().grid_data(), cm_per_year );
            xdmf_output->write( static_cast< int >( i ) );
            if ( prm.devel_parameters.output_dimensional )
                kernels::common::scale( u.block_1().grid_data(), ScalarType( 1 ) / cm_per_year );
        }
    }


    // ---- agent HB, TARGET-GEN G3: nonlinear rheology, Picard solves with eta(strain rate of the current velocity) ----
    if ( sweep.g3_mode > 0 && sweep.g3_picard > 0 )
    {
        const int  vl  = velocity_level;
        const auto mk  = [&]( const char* n ) { return VectorW1Scalar< ScalarType >( n, *domains[vl], ownership_mask_data[vl] ); };
        auto       etaT = mk( "g3_etaT" ), ones = mk( "g3_ones" ), bsh = mk( "g3_b" ), mlump = mk( "g3_m" ), enew = mk( "g3_eta" );
        linalg::assign( etaT, stokes.eta_fine() );
        linalg::assign( ones, ScalarType( 1 ) );
        fe::wedge::operators::shell::KMass< ScalarType > mass(
            *domains[vl], coords_shell[vl], coords_radii[vl], ones.grid_data(), false, true );
        linalg::apply( mass, ones, mlump );
        fe::wedge::linearforms::shell::ShearHeatingTerm< ScalarType, G3UnitCoefficient > shear(
            *domains[vl], coords_shell[vl], coords_radii[vl], ones, u.block_1(), G3UnitCoefficient{} );
        const auto pol  = grid::shell::local_domain_md_range_policy_nodes( *domains[vl] );
        const auto own  = ownership_mask_data[vl];
        const auto rad  = coords_radii[vl];
        double     rmin = 1e300, rmax = 0;
        Kokkos::parallel_reduce(
            "g3_rmin", pol, KOKKOS_LAMBDA( int id, int, int, int r, double& m ) { m = Kokkos::fmin( m, double( rad( id, r ) ) ); },
            Kokkos::Min< double >( rmin ) );
        Kokkos::parallel_reduce(
            "g3_rmax", pol, KOKKOS_LAMBDA( int id, int, int, int r, double& m ) { m = Kokkos::fmax( m, double( rad( id, r ) ) ); },
            Kokkos::Max< double >( rmax ) );
        MPI_Allreduce( MPI_IN_PLACE, &rmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &rmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        const double rlid = rmax - sweep.g3_lid * ( rmax - rmin );
        const double W    = sweep.g3_weaken;
        const double ex   = ( 1.0 - sweep.g3_n ) / sweep.g3_n;
        std::ofstream g3csv;
        if ( mpi::rank() == 0 )
        {
            g3csv.open( prm.io_parameters.outdir + "/g3_picard.csv" );
            g3csv << "picard,mode,converged,iterations,solve_time_s,initial_residual_over_rhs,final_relative_residual,"
                     "true_residual_over_rhs,eta_min,eta_max,contrast,frac_weakened_10x,u_rel_change\n"
                  << std::setprecision( 10 );
        }
        VectorW1IsoW2W1< ScalarType > uprev(
            "g3_uprev", *domains[velocity_level], *domains[pressure_level], ownership_mask_data[velocity_level],
            ownership_mask_data[pressure_level] );
        const double tol = sweep.tolerances[0];
        double       tau_fixed = -1, eref_fixed = -1; // yield stress / reference strain rate, set at the first Picard step
        logroot << "\n=== G3 nonlinear rheology: " << ( sweep.g3_mode == 1 ? "pseudo-plastic yielding" : "power law" )
                << ", " << sweep.g3_picard << " Picard solves, weaken " << W << ", n " << sweep.g3_n << ", tolerance " << tol
                << " ===" << std::endl;
        for ( int k = 1; k <= sweep.g3_picard; ++k )
        {
            // strain-rate invariant eps_II = sqrt(eps':eps' / 2) at the nodes: (int 2 eps':eps' phi_i) / (4 int phi_i)
            shear.apply_impl( bsh );
            const auto b = bsh.grid_data(), m = mlump.grid_data(), eT = etaT.grid_data(), en = enew.grid_data();
            Kokkos::parallel_for(
                "g3_eII", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                    const double bb = b( id, x, y, r ), mm = m( id, x, y, r );
                    b( id, x, y, r ) = ScalarType( ( bb > 0 && mm > 0 ) ? Kokkos::sqrt( bb / ( 4.0 * mm ) ) : 0.0 );
                } );
            Kokkos::fence();
            double par = 0, cnt = 0;
            if ( sweep.g3_mode == 1 )
            {
                if ( tau_fixed < 0 )
                {
                    // quantile of the lid stress 2 eta_T eps_II (log10 histogram, 1000 bins)
                    double lo = 1e300, hi = 0;
                    Kokkos::parallel_reduce(
                        "g3_tmin", pol,
                        KOKKOS_LAMBDA( int id, int x, int y, int r, double& mn ) {
                            const double t = 2.0 * double( eT( id, x, y, r ) ) * double( b( id, x, y, r ) );
                            if ( util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) && rad( id, r ) >= rlid && t > 0 )
                                mn = Kokkos::fmin( mn, t );
                        },
                        Kokkos::Min< double >( lo ) );
                    Kokkos::parallel_reduce(
                        "g3_tmax", pol,
                        KOKKOS_LAMBDA( int id, int x, int y, int r, double& mx ) {
                            if ( !util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) || rad( id, r ) < rlid )
                                return;
                            mx = Kokkos::fmax( mx, 2.0 * double( eT( id, x, y, r ) ) * double( b( id, x, y, r ) ) );
                        },
                        Kokkos::Max< double >( hi ) );
                    MPI_Allreduce( MPI_IN_PLACE, &lo, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
                    MPI_Allreduce( MPI_IN_PLACE, &hi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                    constexpr int        NB = 1000;
                    Kokkos::View< double* > hist( "g3_hist", NB );
                    const double         l0 = std::log10( lo ), dl = ( std::log10( hi ) - l0 ) / NB + 1e-30;
                    Kokkos::parallel_for(
                        "g3_hist", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                            const double t = 2.0 * double( eT( id, x, y, r ) ) * double( b( id, x, y, r ) );
                            if ( !util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) || rad( id, r ) < rlid || !( t > 0 ) )
                                return;
                            int ib = static_cast< int >( ( Kokkos::log10( t ) - l0 ) / dl );
                            ib     = ib < 0 ? 0 : ( ib >= NB ? NB - 1 : ib );
                            Kokkos::atomic_add( &hist( ib ), 1.0 );
                        } );
                    Kokkos::fence();
                    auto hh = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), hist );
                    std::vector< double > hv( NB );
                    for ( int i = 0; i < NB; ++i )
                        hv[i] = hh( i );
                    MPI_Allreduce( MPI_IN_PLACE, hv.data(), NB, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                    double tot = 0;
                    for ( const double v : hv )
                        tot += v;
                    double acc = 0;
                    int    iq  = NB - 1;
                    for ( int i = 0; i < NB; ++i )
                    {
                        acc += hv[i];
                        if ( acc >= sweep.g3_quantile * tot )
                        {
                            iq = i;
                            break;
                        }
                    }
                    tau_fixed = std::pow( 10.0, l0 + ( iq + 1 ) * dl );
                    par       = hi;
                    logroot << "G3: lid stress min/max " << lo << " / " << hi << ", quantile " << sweep.g3_quantile << " -> yield stress "
                            << tau_fixed << " (max weakening at the lid maximum " << hi / tau_fixed << ", floor eta_T / " << W << ")"
                            << std::endl;
                }
                const double tau_y = tau_fixed;
                Kokkos::parallel_for(
                    "g3_yield", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                        const double e0 = eT( id, x, y, r ), e = b( id, x, y, r );
                        double       ev = e > 0 ? Kokkos::fmin( e0, tau_y / ( 2.0 * e ) ) : e0;
                        en( id, x, y, r ) = ScalarType( Kokkos::fmax( ev, e0 / W ) );
                    } );
                logroot << "G3 picard " << k << ": yield stress " << tau_y << std::endl;
            }
            else
            {
                double sl[2] = { 0, 0 };
                Kokkos::parallel_reduce(
                    "g3_logmean", pol,
                    KOKKOS_LAMBDA( int id, int x, int y, int r, double& s ) {
                        if ( util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) && b( id, x, y, r ) > 0 )
                            s += Kokkos::log( double( b( id, x, y, r ) ) );
                    },
                    sl[0] );
                Kokkos::parallel_reduce(
                    "g3_cnt", pol,
                    KOKKOS_LAMBDA( int id, int x, int y, int r, double& s ) {
                        if ( util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) && b( id, x, y, r ) > 0 )
                            s += 1;
                    },
                    sl[1] );
                MPI_Allreduce( MPI_IN_PLACE, sl, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                if ( eref_fixed < 0 )
                    eref_fixed = std::exp( sl[0] / std::max( sl[1], 1.0 ) );
                const double eref = eref_fixed;
                par               = eref;
                const bool pure = sweep.g3_mode == 3;
                Kokkos::parallel_for(
                    "g3_power", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                        const double e0 = eT( id, x, y, r ), e = Kokkos::fmax( double( b( id, x, y, r ) ), 1e-12 * eref );
                        // power (2): composite diffusion + dislocation creep, 1/eta = 1/eta_T + 1/(eta_T (e/eref)^((1-n)/n)),
                        // weakening only (floor eta_T / W); powerpure (3): eta_T (e/eref)^((1-n)/n) clamped to [1/W, W] eta_T
                        double f = Kokkos::pow( e / eref, ex );
                        if ( pure )
                            f = Kokkos::fmin( Kokkos::fmax( f, 1.0 / W ), W );
                        else
                            f = Kokkos::fmax( 1.0 / ( 1.0 + 1.0 / f ), 1.0 / W );
                        en( id, x, y, r ) = ScalarType( e0 * f );
                    } );
                logroot << "G3 picard " << k << ": reference strain rate (geometric mean) " << eref << std::endl;
            }
            Kokkos::fence();
            double wk = 0, nn = 0;
            Kokkos::parallel_reduce(
                "g3_weak", pol,
                KOKKOS_LAMBDA( int id, int x, int y, int r, double& s ) {
                    if ( util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) && en( id, x, y, r ) < 0.1 * eT( id, x, y, r ) )
                        s += 1;
                },
                wk );
            Kokkos::parallel_reduce(
                "g3_n", pol,
                KOKKOS_LAMBDA( int id, int x, int y, int r, double& s ) {
                    if ( util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                        s += 1;
                },
                nn );
            MPI_Allreduce( MPI_IN_PLACE, &wk, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &nn, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            if ( k == sweep.g3_dump_at )
            {
                auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), enew.grid_data() );
                std::ofstream o( prm.io_parameters.outdir + "/g3_eta_k" + std::to_string( k ) + "_r" + std::to_string( mpi::rank() ) + ".bin",
                                 std::ios::binary );
                o.write( reinterpret_cast< const char* >( h.data() ), sizeof( ScalarType ) * h.size() );
                logroot << "G3: Picard " << k << " viscosity written (" << h.size() << " values per rank)" << std::endl;
            }
            stokes.g3_set_fine_viscosity( enew );
            const double emn = stokes.g3_eta_min(), emx = stokes.g3_eta_max();
            linalg::assign( uprev, u );
            const bool g3_fsfs =
                prm.boundary_parameters.velocity_bc_cmb == BoundaryConditionsParameters::VelocityBC::FREE_SLIP &&
                prm.boundary_parameters.velocity_bc_surface == BoundaryConditionsParameters::VelocityBC::FREE_SLIP;
            const bool g3_cold_k = sweep.g3_cold == 1 || ( sweep.g3_cold < 0 && !g3_fsfs );
            if ( k == 1 || g3_cold_k )
                linalg::assign( u, ScalarType( 0 ) ); // first Picard solve from zero (cold), later ones warm-started
            // tolerance relative to |f| (FGMRES stops relative to the start residual: rescale for warm starts)
            double tol_k = tol;
            if ( k > 1 && !g3_cold_k )
            {
                const double r0 = stokes.residual_norm(), f0 = stokes.rhs_norm();
                if ( r0 > 0 && f0 > 0 )
                    tol_k = std::min( 0.1, tol * f0 / r0 );
                logroot << "G3 picard " << k << ": warm start |f - K u| / |f| " << r0 / f0 << " -> FGMRES relative tolerance " << tol_k
                        << std::endl;
            }
            stokes.set_krylov_stopping_criteria( tol_k, ScalarType( 0 ), max_iterations );
            Kokkos::fence();
            const double t0 = MPI_Wtime();
            stokes.solve_tala_or_incompressible(
                Tdev, rho_profile, alpha_profile, plate_velocities, prm.physics_parameters.compressible, true );
            Kokkos::fence();
            const double st         = MPI_Wtime() - t0;
            const auto   history    = stokes.last_residual_history();
            const double rhs_norm   = stokes.rhs_norm();
            const double true_res   = stokes.residual_norm();
            const double init_res   = history.empty() ? 0.0 : double( history.front().absolute_residual );
            const double final_rel  = history.empty() ? 0.0 : double( history.back().relative_residual );
            const int    iterations = history.empty() ? 0 : history.back().iteration;
            const bool   converged  = !history.empty() && final_rel <= tol_k;
            const auto [du_l2, du_max] = rel_diff_u( u, uprev );
            logroot << "G3 picard " << k << ": " << ( converged ? "converged" : "NOT converged" ) << " after " << iterations
                    << " iterations, " << st << " s; start residual / |f| " << init_res / rhs_norm << ", true |f - K u| / |f| "
                    << true_res / rhs_norm << "; eta " << emn << " .. " << emx << " (contrast " << emx / emn << "), "
                    << 100.0 * wk / nn << " % of nodes weakened > 10x; |u_k - u_k-1| / |u_k-1| " << du_l2 << std::endl;
            if ( mpi::rank() == 0 )
                g3csv << k << "," << sweep.g3_mode << "," << ( converged ? 1 : 0 ) << "," << iterations << "," << st << ","
                      << init_res / rhs_norm << "," << final_rel << "," << true_res / rhs_norm << "," << emn << "," << emx << ","
                      << emx / emn << "," << wk / nn << "," << du_l2 << std::endl;
        }
    }

    // How well does the snapshot state itself satisfy the discrete Stokes system?
    // Only meaningful with the snapshot pressure. The snapshot is stored in single precision.
    if ( have_snapshot_pressure )
    {
        linalg::assign( u, snapshot );
        const ScalarType rhs_norm = stokes.rhs_norm();
        const ScalarType res      = stokes.residual_norm();
        logroot << "\nSnapshot state (u, p): |f - K u| = " << res << ", over |f| = " << res / rhs_norm << std::endl;
        if ( mpi::rank() == 0 )
        {
            std::ofstream out( prm.io_parameters.outdir + "/stokes_sweep_snapshot_residual.csv" );
            out << "rhs_norm,snapshot_residual,snapshot_residual_over_rhs\n"
                << std::setprecision( 10 ) << rhs_norm << "," << res << "," << res / rhs_norm << "\n";
        }
    }

    write_timer_tree( prm.io_parameters, 0 );

    return { Ok{} };
}
} // namespace terra::mantlecirculation

int main( int argc, char** argv )
{
    util::terra_initialize( &argc, &argv );

    std::vector< char* > args( argv, argv + argc );

    const auto sweep = mantlecirculation::extract_sweep_parameters( args );
    if ( sweep.is_err() )
    {
        logroot << sweep.error() << std::endl;
        return EXIT_FAILURE;
    }

    const auto parameters = mantlecirculation::parse_parameters( static_cast< int >( args.size() ), args.data() );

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

    if ( auto run_result = mantlecirculation::run( actual_parameters, sweep.unwrap() ); run_result.is_err() )
    {
        logroot << run_result.error() << std::endl;
        return EXIT_FAILURE;
    }
}

