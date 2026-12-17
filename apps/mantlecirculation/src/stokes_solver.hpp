#include "util/s20_config.hpp"
#include <set>
#pragma once
#include <cstdlib>
#include <chrono>
#include <random>
#include <cmath>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "build_radii.hpp"
#include "communication/shell/redistribute.hpp"
#include "communication/shell/communication.hpp"
#include "fe/solver_utils.hpp"
#include "fe/strong_algebraic_dirichlet_enforcement.hpp"
#include "fe/strong_algebraic_freeslip_enforcement.hpp"
#include "fe/wedge/linearforms/shell/inv_rho_drho_dt.hpp"
#include "fe/wedge/linearforms/shell/inv_rho_grad_rho_dot_u.hpp"
#include "fe/wedge/operators/shell/div_k_grad.hpp"
#include "fe/wedge/operators/shell/epsilon_divdiv_stokes.hpp"
#include "fe/wedge/operators/shell/kmass.hpp"
#include "fe/wedge/operators/shell/prolongation_constant.hpp"
#include "fe/wedge/operators/shell/restriction_constant.hpp"
#include "fe/wedge/operators/shell/stokes.hpp"
#include "fe/wedge/operators/shell/vector_mass.hpp"
#include "geophysics/viscosity/viscosity_interpolation.hpp"
#include "grid/grid_types.hpp"
#include "grid/shell/agglomerated_distribution.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "hbm_probe.hpp"
#include "interpolators.hpp"
#include "kernels/common/grid_operations.hpp"
#include "linalg/diagonally_scaled_operator.hpp"
#include "linalg/solvers/block_preconditioner_2x2.hpp"
#include "linalg/solvers/chebyshev.hpp"
#include "linalg/solvers/diagonal_solver.hpp"
#include "linalg/solvers/fgmres.hpp"
#include "linalg/solvers/fgmres_lowmem.hpp"
#include "linalg/solvers/gca/gca.hpp"
#include "linalg/solvers/multigrid.hpp"
#include "linalg/solvers/pcg.hpp"
#include "linalg/solvers/power_iteration.hpp"
#include "linalg/solvers/velocity_prec_handle.hpp"
#include "linalg/vector_w1.hpp"
#include "linalg/vector_w1_iso_w2_w1.hpp"
#include "low_prec_vcycle.hpp"
#include "mpi/level_comms.hpp"
#include "mpi/mpi.hpp"
#include "parameters.hpp"
#include "pda_utils.hpp"
#include "shell/spherical_harmonics.hpp"
#include "monolithic_stokes_multigrid.hpp"
#include "mono_float.hpp"
#include "rigid_rotations.hpp"
#include "stokes_coarse_space.hpp"
#include "coarse_visc_q0.hpp"
#include "stokes_block_preconditioner.hpp"
#include "util/logging.hpp"
#include "util/table.hpp"
#include "util/timer.hpp"

namespace terra::mantlecirculation {

/// MG-level communicator + subdomain-to-rank ladder, derived once from the
/// agglomeration factors.  Built before any DistributedDomain because the
/// domain loop needs the per-level comm + subdomain distribution to put each
/// level on the correct sub-communicator.  StokesContext consumes the same
/// object so all per-level state (eta, A_c, smoothers, inverse_diagonals,
/// tmp_mg_*, coarse_grid_solver, redistribute_down) lives on the matching
/// comm without any knowledge of the ladder.
class MGAgglomeration
{
  public:
    explicit MGAgglomeration( const Parameters& prm, MPI_Comm world = MPI_COMM_WORLD )
    : num_mg_levels_(
          prm.mesh_parameters.refinement_level_mesh_max - prm.mesh_parameters.refinement_level_mesh_min + 1 )
    , factors_( prm.stokes_solver_parameters.viscous_pc_agglom_factors )
    , world_comm_( world )
    {
        // When the user didn't specify factors, leave factors_ empty so the
        // StokesContext skips the agglomeration code path entirely and uses
        // the classical multigrid (no Redistribute, no upper-comm meshes).
        // (This is a debugging short-circuit while we hunt the GPU memory
        // fault that appears when the all-1s agglom path runs.)
        if ( factors_.empty() )
            return;

        if ( static_cast< int >( factors_.size() ) != num_mg_levels_ - 1 )
        {
            throw std::runtime_error(
                "viscous_pc_agglom_factors length (" + std::to_string( factors_.size() ) +
                ") must equal num_mg_levels - 1 (" + std::to_string( num_mg_levels_ - 1 ) + ")" );
        }

        level_comms_ = mpi::build_level_comms( world, factors_ );
        cum_factors_.push_back( 1 );
        for ( int f : factors_ )
            cum_factors_.push_back( cum_factors_.back() * f );

        util::logroot << "MG agglomeration factors = {";
        for ( size_t i = 0; i < factors_.size(); ++i )
            util::logroot << ( i ? ", " : "" ) << factors_[i];
        util::logroot << "}" << std::endl;
    }

    int                       num_mg_levels() const { return num_mg_levels_; }
    const std::vector< int >& factors() const { return factors_; }

    /// Sub-comm for MG level L (0 = coarsest, num_mg_levels-1 = finest).
    /// Returns the world communicator when no agglomeration factors are set.
    MPI_Comm comm( int L ) const
    {
        if ( factors_.empty() )
            return world_comm_;
        return level_comms_[( num_mg_levels_ - 1 ) - L];
    }

    /// Cumulative agglomeration factor at level L (= world / comm-size at L).
    int cum_factor( int L ) const
    {
        if ( factors_.empty() )
            return 1;
        return cum_factors_[( num_mg_levels_ - 1 ) - L];
    }

    /// Subdomain → rank distribution function at level L, accounting for the
    /// cumulative agglomeration factor.
    grid::shell::SubdomainToRankDistributionFunction subdomain_fn( int L ) const
    {
        if ( factors_.empty() )
            return grid::shell::subdomain_to_rank_iterate_diamond_subdomains;

        const int cf = cum_factor( L );
        if ( cf == 1 )
            return grid::shell::subdomain_to_rank_iterate_diamond_subdomains;
        return grid::shell::agglomerated_subdomain_to_rank(
            grid::shell::subdomain_to_rank_iterate_diamond_subdomains, cf );
    }

  private:
    int                     num_mg_levels_;
    std::vector< int >      factors_;
    MPI_Comm                world_comm_;
    std::vector< MPI_Comm > level_comms_;
    std::vector< int >      cum_factors_;
};

/// Jacobi preconditioner that can be switched off (then the identity).
template < linalg::OperatorLike OperatorT >
class OptionalJacobi
{
  public:
    using OperatorType       = OperatorT;
    using SolutionVectorType = linalg::SrcOf< OperatorType >;
    using RHSVectorType      = linalg::DstOf< OperatorType >;
    OptionalJacobi() = default;
    OptionalJacobi( const SolutionVectorType& inverse_diagonal, const bool on )
    : inverse_diagonal_( inverse_diagonal )
    , on_( on )
    {}
    void solve_impl( OperatorType& A, SolutionVectorType& x, const RHSVectorType& b )
    {
        (void) A;
        linalg::assign( x, b );
        if ( on_ )
            linalg::scale_in_place( x, *inverse_diagonal_ );
    }

  private:
    std::optional< SolutionVectorType > inverse_diagonal_;
    bool                                on_ = false;
};

/// All Stokes-system state: viscosity hierarchy, GCA elements, fine-/coarse-
/// level operators, multigrid V-cycle (with optional comm-aware
/// agglomeration), Schur preconditioner, and the outer FGMRES.  Owns the
/// Stokes block vectors `u`, `f`, and a temporary used during RHS assembly.
///
/// The constructor takes the same shared_ptr<domain> + const-ref deps style
/// as the energy solvers; the MG ladder helpers come in as `std::function`s
/// so this class doesn't need to know how mc.cpp built them.
template < typename ScalarType >
class StokesContext
{
    using Stokes           = fe::wedge::operators::shell::EpsDivDivStokes< ScalarType >;
    using Viscous          = typename Stokes::Block11Type;
    using Gradient         = typename Stokes::Block12Type;
    using ViscousMass      = fe::wedge::operators::shell::VectorMass< ScalarType >;
    using Prolongation     = fe::wedge::operators::shell::ProlongationVecConstant< ScalarType >;
    using Restriction      = fe::wedge::operators::shell::RestrictionVecConstant< ScalarType >;
    using PressureMass     = fe::wedge::operators::shell::KMass< ScalarType >;
    using Smoother         = linalg::solvers::Chebyshev< Viscous >;
    using CoarseGridSolver = linalg::solvers::PCG< Viscous >;
    using VelGridData      = grid::Grid4DDataVec< ScalarType, 3 >;
    using Redistribute     = communication::shell::Redistribute< VelGridData >;
    using PrecVisc =
        linalg::solvers::Multigrid< Viscous, Prolongation, Restriction, Smoother, CoarseGridSolver, Redistribute >;
    using PrecSchur = SchurChebyshevPreconditioner< PressureMass >;
    using WBfbt     = WeightedBFBT< Viscous, Gradient, typename Stokes::Block21Type, linalg::VectorW1Scalar< ScalarType > >;
    using Mono      = MonolithicStokesMultigrid<
             ScalarType,
             Viscous,
             Gradient,
             typename Stokes::Block21Type,
             Smoother,
             Prolongation,
             Restriction,
             PressureMass >;
    // The (1,1) velocity preconditioner is type-erased so its internal precision
    // (the MG V-cycle precision) can be chosen at runtime via --stokes-mg-precision.
    using VelPrecHandle = linalg::solvers::VelocityPrecHandle< Viscous >;
    using PrecStokes    = linalg::solvers::
        BlockTriangularPreconditioner2x2< Stokes, Viscous, PressureMass, Gradient, VelPrecHandle, PrecSchur >;
    // Outer solver: either the standard double FGMRES or the low-memory variant
    // that stores the Krylov basis in single precision (operator/preconditioner/
    // orthogonalization stay in ScalarType). Selected at runtime via
    // --stokes-float-krylov-basis.
    // FP16 Krylov-basis storage: native __half on HIP (Kokkos 4.6+), genuine 2 B/dof
    // (4x vs double). Validated to match the double residual curve to ~4 sig figs
    // with 0 NaN. The basis is store-only + convert (never operated on directly), so
    // no half arithmetic is instantiated; entries (~6e-5) are covered by FP16 denorms.
    // (BF16 would need Kokkos >= 5.1.0 and gives no benefit here -- fewer mantissa
    //  bits, and FP16's range proved sufficient.)
    using BasisVectorType = linalg::VectorW1IsoW2W1< Kokkos::Experimental::bhalf_t, 3 >;
    using FGMRESDouble    = linalg::solvers::FGMRES< Stokes, PrecStokes >;
    using FGMRESFloat     = linalg::solvers::FGMRESLowMem< Stokes, BasisVectorType, PrecStokes >;

  public:
    StokesContext(
        const std::vector< std::shared_ptr< grid::shell::DistributedDomain > >&        domains,
        const std::vector< grid::Grid3DDataVec< ScalarType, 3 > >&                     coords_shell,
        const std::vector< grid::Grid2DDataScalar< ScalarType > >&                     coords_radii,
        const std::vector< grid::Grid4DDataScalar< grid::NodeOwnershipFlag > >&        ownership_mask,
        const std::vector< grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag > >& boundary_mask,
        grid::shell::BoundaryConditions&                                               bcs,
        const MGAgglomeration&                                                         agglom,
        const Parameters&                                                              prm,
        std::shared_ptr< util::Table >                                                 table )
    : domains_( domains )
    , coords_shell_( coords_shell )
    , coords_radii_( coords_radii )
    , ownership_mask_( ownership_mask )
    , boundary_mask_( boundary_mask )
    , prm_( prm )
    , table_( std::move( table ) )
    , num_levels_( static_cast< int >( domains.size() ) )
    , velocity_level_( num_levels_ - 1 )
    , pressure_level_( num_levels_ - 2 )
    {
        // Element-wise copy of the BCs C-array (reference assignment is forbidden).
        bcs_[0]                    = bcs[0];
        bcs_[1]                    = bcs[1];
        fe::wedge::operators::shell::g_edd_hg_c = prm.stokes_solver_parameters.hourglass_c; // agent BF-C
        if ( prm.stokes_solver_parameters.hourglass_c > 0 )
            util::logroot << "EpsDivDiv hourglass control C = " << prm.stokes_solver_parameters.hourglass_c
                          << " (all EpsDivDiv instances, all levels)" << std::endl;
        const int   lat_sdr        = ( prm.mesh_parameters.lat_sdr >= 0 ) ? prm.mesh_parameters.lat_sdr :
                                                                            prm.mesh_parameters.refinement_level_subdomains;
        const int   rad_sdr        = ( prm.mesh_parameters.rad_sdr >= 0 ) ? prm.mesh_parameters.rad_sdr :
                                                                            prm.mesh_parameters.refinement_level_subdomains;
        const auto& agglom_factors = agglom.factors();
        using grid::shell::DistributedDomain;
        using linalg::VectorW1IsoW2W1;
        using linalg::VectorW1Scalar;
        using linalg::VectorW1Vec;
        using util::logroot;

        kernels::common::g_vec_nofence = prm.stokes_solver_parameters.async_vector_kernels ? 1 : 0;

        num_dofs_pressure_ =
            kernels::common::count_masked< long >( ownership_mask_[pressure_level_], grid::NodeOwnershipFlag::OWNED );

        // ---------------- Stokes block vectors ----------------
        // "tmp" was a dedicated full Stokes vector used only as RHS-assembly
        // scratch; we reuse the block preconditioner's triangular_prec_tmp_
        // (idle until the solve) instead, saving one velocity-sized vector.
        std::vector< std::string > stok_vec_names = { "u", "f", "u_prev" };
        for ( const auto& name : stok_vec_names )
        {
            stok_vecs_[name] = VectorW1IsoW2W1< ScalarType >(
                name,
                *domains_[velocity_level_],
                *domains_[pressure_level_],
                ownership_mask_[velocity_level_],
                ownership_mask_[pressure_level_] );
        }

        // ---------------- Viscosity ----------------
        // Radial profile (constant or CSV-driven), then projected into W1 on every level.
        std::vector< grid::Grid2DDataScalar< ScalarType > > radial_viscosity_profile;
        radial_viscosity_profile.reserve( num_levels_ );
        if ( prm_.physics_parameters.viscosity_parameters.viscosity_profile_csv_path.empty() )
        {
            logroot << "Using constant viscosity profile." << std::endl;
            for ( int level = 0; level < num_levels_; level++ )
            {
                radial_viscosity_profile.push_back(
                    shell::interpolate_constant_radial_profile( coords_radii_[level], ScalarType( 1 ) ) );
            }
        }
        else
        {
            logroot << "Using radially varying viscosity profile." << std::endl;
            for ( int level = 0; level < num_levels_; level++ )
            {
                radial_viscosity_profile.push_back( shell::interpolate_radial_profile_into_subdomains_from_csv(
                    prm_.physics_parameters.viscosity_parameters.viscosity_profile_csv_path,
                    prm_.physics_parameters.radial_profiles_radii_key,
                    prm_.physics_parameters.viscosity_parameters.viscosity_profile_value_key,
                    coords_radii_[level],
                    ScalarType( 1 ) / prm_.mesh_parameters.mantle_thickness_m,
                    ScalarType( 1 ) / prm_.physics_parameters.viscosity_parameters.reference_viscosity ).unwrap() );
            }
        }

        eta_.reserve( num_levels_ );
        for ( int level = 0; level < num_levels_; level++ )
        {
            const std::string name = ( level == num_levels_ - 1 ) ?
                                         std::string( "eta" ) :
                                         std::string( "eta_level_" ) + std::to_string( level );
            eta_.emplace_back( name, *domains_[level], ownership_mask_[level] );
        }
        for ( int level = 0; level < num_levels_; level++ )
        {
            // GCA still needs an approximation of viscosity on coarse grids
            // for the weighting of the mass matrix.
            geophysics::viscosity::RadialProfileViscosityInterpolator viscosity_interpolator(
                radial_viscosity_profile[level],
                ScalarType( 1 ),
                prm_.physics_parameters.viscosity_parameters.min_viscosity,
                prm_.physics_parameters.viscosity_parameters.max_viscosity );
            viscosity_interpolator.interpolate( eta_[level].grid_data() );
        }

        // Assign radial_viscosity_profile at highest level to class member eta_profile_, since we need the reference profile for viscosity laws
        eta_profile_ = radial_viscosity_profile[velocity_level_];

        // ---------------- GCA element selection ----------------
        GCAElements_  = VectorW1Scalar< ScalarType >( "GCAElements", *domains_[0], ownership_mask_[0] );
        const int gca = prm_.stokes_solver_parameters.gca;
        if ( gca > 0 && std::any_of( agglom_factors.begin(), agglom_factors.end(), []( int f ) { return f > 1; } ) )
        {
            throw std::runtime_error(
                "MG agglomeration (--stokes-viscous-pc-agglom-factors) is not yet compatible with GCA (gca > 0). "
                "TwoGridGCA's element-matrix transfer between consecutive MG levels currently assumes both levels "
                "share a communicator, which is violated when the coarse level has been agglomerated onto a sub-comm. "
                "Either disable agglomeration or keep gca = 0 until the GCA assembly is extended to bridge "
                "sub-comms via Redistribute." );
        }
        if ( gca == 2 )
        {
            linalg::assign( GCAElements_, 0 );
            logroot << "Adaptive GCA: determining GCA elements on level " << velocity_level_ << std::endl;
            terra::linalg::solvers::GCAElementsCollector< ScalarType >(
                *domains_[velocity_level_],
                eta_[velocity_level_].grid_data(),
                velocity_level_,
                GCAElements_.grid_data() );
        }
        else if ( gca == 1 )
        {
            logroot << "GCA on all elements " << std::endl;
            assign( GCAElements_, 1 );
        }

        // FGMRES workspace selector. The workspace (Krylov basis + scratch) is the
        // single largest allocation, so we DEFER allocating it until just before the
        // FGMRES objects are built (after the MG hierarchy + the Chebyshev eigenvalue
        // estimate). Otherwise its ~20+ GB coincides with the estimate's transient
        // power-iteration temps and inflates the setup-time HBM peak.
        use_float_basis_ = prm_.stokes_solver_parameters.float_krylov_basis;

        // ---------------- Multigrid tmp vectors ----------------
        for ( int level = 0; level < num_levels_; level++ )
        {
            tmp_mg_.emplace_back( "tmp_mg_" + std::to_string( level ), *domains_[level], ownership_mask_[level] );
            tmp_mg_2_.emplace_back( "tmp_mg_2_" + std::to_string( level ), *domains_[level], ownership_mask_[level] );
            if ( level < num_levels_ - 1 )
            {
                tmp_mg_r_.emplace_back(
                    "tmp_mg_r_" + std::to_string( level ), *domains_[level], ownership_mask_[level] );
                tmp_mg_e_.emplace_back(
                    "tmp_mg_e_" + std::to_string( level ), *domains_[level], ownership_mask_[level] );
            }
        }

        // ---------------- Stokes operators ----------------
        grid::shell::BoundaryConditions bcs_neumann = {
            { grid::shell::ShellBoundaryFlag::CMB, grid::shell::BoundaryConditionFlag::NEUMANN },
            { grid::shell::ShellBoundaryFlag::SURFACE, grid::shell::BoundaryConditionFlag::NEUMANN },
        };

        K_ = std::make_unique< Stokes >(
            *domains_[velocity_level_],
            *domains_[pressure_level_],
            coords_shell_[velocity_level_],
            coords_radii_[velocity_level_],
            boundary_mask_[velocity_level_],
            eta_[velocity_level_].grid_data(),
            bcs_,
            false );

        K_neumann_ = std::make_unique< Stokes >(
            *domains_[velocity_level_],
            *domains_[pressure_level_],
            coords_shell_[velocity_level_],
            coords_radii_[velocity_level_],
            boundary_mask_[velocity_level_],
            eta_[velocity_level_].grid_data(),
            bcs_neumann,
            false );

        K_neumann_diag_ = std::make_unique< Stokes >(
            *domains_[velocity_level_],
            *domains_[pressure_level_],
            coords_shell_[velocity_level_],
            coords_radii_[velocity_level_],
            boundary_mask_[velocity_level_],
            eta_[velocity_level_].grid_data(),
            bcs_neumann,
            true );

        // Consistent (Bᵀ·1) free-slip normals on the fine level, see consistent_freeslip_normals().
        // Must precede everything that copies K_'s blocks (MG, smoothers, block preconditioner).
        // Only with a free-slip boundary (the custom-normals path costs extra shared memory in the
        // epsilon fast path even when no boundary uses it) and unless disabled; otherwise r̂.
        const bool has_freeslip =
            grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                grid::shell::BoundaryConditionFlag::FREESLIP ||
            grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                grid::shell::BoundaryConditionFlag::FREESLIP;
        if ( has_freeslip && prm_.devel_parameters.consistent_freeslip_normals )
        {
            std::tie( freeslip_normals_cmb_, freeslip_normals_surface_ ) =
                fe::consistent_freeslip_normals< ScalarType >(
                    *K_neumann_,
                    *domains_[velocity_level_],
                    *domains_[pressure_level_],
                    ownership_mask_[velocity_level_],
                    ownership_mask_[pressure_level_],
                    coords_shell_[velocity_level_],
                    boundary_mask_[velocity_level_],
                    bcs_ );
            K_->set_freeslip_normals( freeslip_normals_cmb_, freeslip_normals_surface_ );
        }
        else
        {
            freeslip_normals_cmb_     = coords_shell_[velocity_level_];
            freeslip_normals_surface_ = coords_shell_[velocity_level_];
        }

        // Free-slip at both boundaries: the rigid rotations are the null space of the viscous block.
        // They are projected out of the right-hand side, the velocity preconditioner output and the
        // solution; the operators carry the penalty (full strength on the coarsest level).
        fsfs_ = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                    grid::shell::BoundaryConditionFlag::FREESLIP &&
                grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                    grid::shell::BoundaryConditionFlag::FREESLIP;
        if ( fsfs_ )
        {
            K_->block_11().set_penalty_epsilon( prm_.stokes_solver_parameters.penalty_epsilon );
            if ( prm_.stokes_solver_parameters.precond_no_penalty > 0 )
            {
                A_prec_.emplace( K_->block_11() );
                A_prec_->disable_penalty();
                logroot << "Preconditioner operators without the fs/fs rotation penalty (mode "
                        << prm_.stokes_solver_parameters.precond_no_penalty << ")" << std::endl;
            }
            rotations_ = std::make_shared< RigidRotations< ScalarType > >(
                *domains_[velocity_level_],
                ownership_mask_[velocity_level_],
                coords_shell_[velocity_level_],
                coords_radii_[velocity_level_],
                boundary_mask_[velocity_level_],
                freeslip_normals_cmb_,
                freeslip_normals_surface_ );
            if ( prm_.stokes_solver_parameters.rotation_free_operator )
                K_->set_velocity_output_projection(
                    [rot = rotations_]( linalg::VectorW1Vec< ScalarType >& v ) { rot->project( v ); } );
            logroot << "Free-slip/free-slip: rigid rotations projected out of rhs, preconditioner and solution; "
                       "penalty eps = "
                    << prm_.stokes_solver_parameters.penalty_epsilon
                    << " (coarsest level " << prm_.stokes_solver_parameters.penalty_epsilon_coarse << ")" << std::endl;
        }

        M_ = std::make_unique< ViscousMass >(
            *domains_[velocity_level_], coords_shell_[velocity_level_], coords_radii_[velocity_level_], false );

        // The double-precision velocity multigrid (coarse operators, GCA, smoothers,
        // coarse solver, prec_11_) is only built when --stokes-mg-precision=double.
        // For float, LowPrecVCycle builds its own hierarchy, so this is skipped and
        // its memory is never allocated.
        // agent MP: the w-BFBT K solves and weights need the double hierarchy, also with a float velocity V-cycle.
        const bool build_double_mg = ( prm_.stokes_solver_parameters.mg_precision == MGPrecision::DOUBLE ) ||
                                     prm_.stokes_solver_parameters.schur_bfbt_iterations > 0;
        if ( build_double_mg )
        {
            // ---------------- Coarse grid operators / transfer ----------------
            logroot << "Setting up Stokes solver and preconditioners ..." << std::endl;

            for ( int level = 0; level < num_levels_ - 1; level++ )
            {
                A_c_.emplace_back(
                    *domains_[level],
                    coords_shell_[level],
                    coords_radii_[level],
                    boundary_mask_[level],
                    eta_[level].grid_data(),
                    bcs_,
                    false );
                if ( fsfs_ )
                    A_c_.back().set_penalty_epsilon(
                        level == 0 ? prm_.stokes_solver_parameters.penalty_epsilon_coarse :
                                     prm_.stokes_solver_parameters.penalty_epsilon );
                // agent MP: --stokes-precond-no-penalty 1 (levels >= 1) / 2 (all): rotation penalty off in the
                // preconditioner operators (rotations are projected / deflated there anyway).
                if ( fsfs_ && ( prm_.stokes_solver_parameters.precond_no_penalty >= 2 ||
                                ( prm_.stokes_solver_parameters.precond_no_penalty == 1 && level > 0 ) ) )
                    A_c_.back().disable_penalty();
                const bool gca_here = gca_on_level_( level );
                if ( gca == 2 && gca_here )
                {
                    A_c_.back().set_stored_matrix_mode(
                        linalg::OperatorStoredMatrixMode::Selective, level, GCAElements_.grid_data() );
                }
                else if ( gca == 1 && gca_here )
                {
                    A_c_.back().set_stored_matrix_mode(
                        linalg::OperatorStoredMatrixMode::Full, level, GCAElements_.grid_data() );
                }
                P_.emplace_back( linalg::OperatorApplyMode::Add );
                R_.emplace_back( *domains_[level] );
                if ( prm_.stokes_solver_parameters.gc_scaled_transfer )
                    fe::wedge::shell::g_gc_lat_scale.push_back( fe::wedge::shell::gc_compute_lateral_scale( coords_shell_[level + 1] ) );
            }

            // GCA assembly (top-down)
            if ( gca > 0 )
                assemble_gca_();

            // ---------------- Inverse diagonals ----------------
            for ( int level = 0; level < num_levels_; level++ )
            {
                inverse_diagonals_.emplace_back(
                    "inverse_diagonal_" + std::to_string( level ), *domains_[level], ownership_mask_[level] );

                if ( domains_[level]->comm() == MPI_COMM_NULL )
                    continue;

                VectorW1Vec< ScalarType > tmp(
                    "inverse_diagonal_tmp" + std::to_string( level ), *domains_[level], ownership_mask_[level] );
                linalg::assign( tmp, ScalarType( 1 ) );
                if ( level == num_levels_ - 1 )
                {
                    K_->block_11().set_diagonal( true );
                    linalg::apply( K_->block_11(), tmp, inverse_diagonals_.back() );
                    K_->block_11().set_diagonal( false );
                }
                else
                {
                    A_c_[level].set_diagonal( true );
                    linalg::apply( A_c_[level], tmp, inverse_diagonals_.back() );
                    A_c_[level].set_diagonal( false );
                }
                linalg::invert_entries( inverse_diagonals_.back() );
            }

            // ---------------- Smoothers (Chebyshev) ----------------
            logroot << "Setting up multigrid smoother ..." << std::endl;
            smoothers_.reserve( num_levels_ );
            for ( int level = 0; level < num_levels_; level++ )
            {
                std::vector< VectorW1Vec< ScalarType > > smoother_tmps;
                smoother_tmps.push_back( tmp_mg_[level] );
                smoother_tmps.push_back( tmp_mg_2_[level] );

                smoothers_.emplace_back(
                    prm_.stokes_solver_parameters.viscous_pc_chebyshev_order,
                    inverse_diagonals_[level],
                    smoother_tmps,
                    prm_.stokes_solver_parameters.viscous_pc_num_smoothing_steps_prepost,
                    prm_.stokes_solver_parameters.viscous_pc_num_power_iterations );
                const auto& spm = prm_.stokes_solver_parameters;
                smoothers_.back().set_bounds_factors( spm.viscous_pc_cheby_lmin, spm.viscous_pc_cheby_lmax );
                if ( level == num_levels_ - 1 )
                {
                    if ( spm.viscous_pc_cheby_fine_order > 0 )
                        smoothers_.back().set_order( spm.viscous_pc_cheby_fine_order );
                    if ( spm.viscous_pc_fine_steps > 0 )
                        smoothers_.back().set_iterations( spm.viscous_pc_fine_steps );
                }
            }

            vline_install_(); // search2 CLEAN-H m17 (S2_VLINE)

            // Diagnostic: estimate Chebyshev spectrum per level (mirrors the
            // estimate Chebyshev does internally on first solve).
            if ( prm_.devel_parameters.extended_diagnostics )
            {
                for ( int level = 0; level < num_levels_; level++ )
                {
                    if ( domains_[level]->comm() == MPI_COMM_NULL )
                        continue;

                    VectorW1Vec< ScalarType > tmp_pi_it( "cheby_est_tmpIt", *domains_[level], ownership_mask_[level] );
                    VectorW1Vec< ScalarType > tmp_pi_aux(
                        "cheby_est_tmpAux", *domains_[level], ownership_mask_[level] );
                    const auto log_level = prm_.mesh_parameters.refinement_level_mesh_min + level;
                    auto&      A_lvl     = ( level == num_levels_ - 1 ) ? K_->block_11() : A_c_[level];
                    linalg::DiagonallyScaledOperator< Viscous > inv_diag_A( A_lvl, inverse_diagonals_[level] );
                    const double                                lmax_est = linalg::solvers::power_iteration(
                        inv_diag_A,
                        tmp_pi_it,
                        tmp_pi_aux,
                        prm_.stokes_solver_parameters.viscous_pc_num_power_iterations );
                    logroot << "[Cheby estimate] level " << log_level << ": lambda_max(D^-1 A_viscous) ~ " << lmax_est
                            << "  => lambda_max_cheby = " << 1.5 * lmax_est << ", lambda_min_cheby = " << 0.1 * lmax_est
                            << std::endl;
                }
            }

            // ---------------- Coarse grid solver ----------------
            logroot << "Setting up multigrid coarse grid solver ..." << std::endl;
            coarse_grid_tmps_.reserve( 4 );
            for ( int i = 0; i < 4; i++ )
            {
                coarse_grid_tmps_.emplace_back( "tmp_coarse_grid", *domains_[0], ownership_mask_[0] );
            }
            coarse_grid_solver_ = std::make_unique< CoarseGridSolver >(
                linalg::solvers::IterativeSolverParameters{
                    prm_.stokes_solver_parameters.coarse_max_iterations, 1e-6, 1e-16 },
                table_,
                coarse_grid_tmps_ );
            coarse_grid_solver_->set_tag( "coarse_grid_pcg" );

            // ---------------- Multigrid preconditioner (with optional agglomeration) ----------------
            logroot << "Setting up multigrid preconditioner ..." << std::endl;

            const int num_mg_levels = num_levels_;

            std::vector< Redistribute >              redistribute_down;
            std::vector< VectorW1Vec< ScalarType > > tmp_mg_r_fine;
            std::vector< VectorW1Vec< ScalarType > > tmp_mg_e_fine;

            if ( !agglom_factors.empty() )
            {
                redistribute_down.reserve( num_mg_levels - 1 );
                tmp_mg_r_fine.reserve( num_mg_levels - 1 );
                tmp_mg_e_fine.reserve( num_mg_levels - 1 );
                domains_upper_.reserve( num_mg_levels - 1 );
                mask_upper_.reserve( num_mg_levels - 1 );

                const auto orig_subdomain_to_rank = grid::shell::subdomain_to_rank_iterate_diamond_subdomains;

                for ( int L = 0; L < num_mg_levels - 1; ++L )
                {
                    const int lat_level = prm_.mesh_parameters.refinement_level_mesh_min + L;
                    const int rad_level = lat_level + prm_.mesh_parameters.radial_extra_levels;

                    const MPI_Comm upper_comm    = agglom.comm( L + 1 );
                    const int      upper_cf      = agglom.cum_factor( L + 1 );
                    const bool     same_as_lower = ( upper_comm == agglom.comm( L ) );

                    if ( same_as_lower )
                    {
                        domains_upper_.push_back( domains_[L] );
                        mask_upper_.push_back( ownership_mask_[L] );
                    }
                    else
                    {
                        DistributedDomain dom_up = DistributedDomain::create_uniform_on_comm(
                            upper_comm,
                            lat_level,
                            build_shell_radii< double >( prm_.mesh_parameters, ( 1 << rad_level ) + 1 ),
                            lat_sdr,
                            rad_sdr,
                            ( upper_cf == 1 ) ?
                                orig_subdomain_to_rank :
                                grid::shell::agglomerated_subdomain_to_rank( orig_subdomain_to_rank, upper_cf ) );
                        mask_upper_.push_back( grid::setup_node_ownership_mask_data( dom_up ) );
                        domains_upper_.push_back( std::make_shared< DistributedDomain >( std::move( dom_up ) ) );
                    }

                    tmp_mg_r_fine.emplace_back(
                        "tmp_r_fine_L" + std::to_string( L ), *domains_upper_.back(), mask_upper_.back() );
                    tmp_mg_e_fine.emplace_back(
                        "tmp_e_fine_L" + std::to_string( L ), *domains_upper_.back(), mask_upper_.back() );

                    redistribute_down.emplace_back(
                        *domains_upper_.back(),
                        *domains_[L],
                        ( upper_cf == 1 ) ?
                            orig_subdomain_to_rank :
                            grid::shell::agglomerated_subdomain_to_rank( orig_subdomain_to_rank, upper_cf ),
                        agglom.subdomain_fn( L ) );
                }

                // Restrictions are halo'd on the upper comm under agglomeration.
                R_.clear();
                R_.reserve( num_mg_levels - 1 );
                for ( int L = 0; L < num_mg_levels - 1; ++L )
                    R_.emplace_back( *domains_upper_[L] );
            }

            // Zero the restricted residual on Dirichlet velocity boundary shells so
            // the viscous v-cycle preserves the imposed boundary value exactly:
            // restriction otherwise smears interior residual into the eliminated
            // coarse boundary rows, the smoother updates them unopposed, and
            // prolongation leaks a solver-tolerance-sized velocity back onto the
            // fine boundary. Selection is by the CMB / SURFACE flag, correct under
            // lateral and radial subdomain decomposition.
            {
                const bool zero_cmb =
                    grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                    grid::shell::BoundaryConditionFlag::DIRICHLET;
                const bool zero_surface =
                    grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                    grid::shell::BoundaryConditionFlag::DIRICHLET;
                for ( auto& restriction : R_ )
                    restriction.set_dirichlet_boundary_zeroing( zero_cmb, zero_surface );
            }

            prec_11_ = std::make_unique< PrecVisc >(
                P_,
                R_,
                A_c_,
                tmp_mg_r_,
                tmp_mg_e_,
                tmp_mg_,
                smoothers_,
                smoothers_post_v_.empty() ? smoothers_ : smoothers_post_v_,
                *coarse_grid_solver_,
                prm_.stokes_solver_parameters.viscous_pc_num_vcycles,
                1e-6,
                std::move( redistribute_down ),
                std::move( tmp_mg_r_fine ),
                std::move( tmp_mg_e_fine ) );

            if ( aonly_env_( "S2_WCYC", 1 ) > 1 ) // search2 CLEAN-H m17
            {
                prec_11_->set_gamma( int( aonly_env_( "S2_WCYC", 1 ) ), int( aonly_env_( "S2_WCYC_LEV", 99 ) ) );
                logroot << "S2_WCYC " << aonly_env_( "S2_WCYC", 1 ) << " on the finest " << aonly_env_( "S2_WCYC_LEV", 99 ) << " levels" << std::endl;
            }
            if ( prm_.stokes_solver_parameters.schur_chebyshev_steps > 0 )
            {
                // Cheaper copy of the V-cycle for the velocity solves inside the Schur iteration:
                // same hierarchy, own smoothers with fewer smoothing steps.
                std::vector< Smoother > smoothers_inner;
                for ( int level = 0; level < num_levels_; level++ )
                {
                    std::vector< VectorW1Vec< ScalarType > > smoother_tmps;
                    smoother_tmps.push_back( tmp_mg_[level] );
                    smoother_tmps.push_back( tmp_mg_2_[level] );
                    smoothers_inner.emplace_back(
                        prm_.stokes_solver_parameters.viscous_pc_chebyshev_order,
                        inverse_diagonals_[level],
                        smoother_tmps,
                        prm_.stokes_solver_parameters.schur_inner_smoothing_steps,
                        prm_.stokes_solver_parameters.viscous_pc_num_power_iterations );
                }
                prec_11_inner_ = std::make_unique< PrecVisc >( *prec_11_ );
                prec_11_inner_->set_smoothers( smoothers_inner, smoothers_inner );
                prec_11_inner_->set_num_cycles( 1 );
                // Called with x = 0 only (see SchurChebyshevPreconditioner).
                prec_11_inner_->set_zero_initial_guess( true );
            }
        } // end if ( build_double_mg )

        // ---------------- Schur preconditioner ----------------
        logroot << "Setting up Schur complement preconditioner ..." << std::endl;
        k_pm_ = VectorW1Scalar< ScalarType >( "k_pm", *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        assign( k_pm_, eta_[pressure_level_] );
        linalg::invert_entries( k_pm_ );
        apply_schur_mass_mode_weight();

        pmass_ = std::make_unique< PressureMass >(
            *domains_[pressure_level_],
            coords_shell_[pressure_level_],
            coords_radii_[pressure_level_],
            k_pm_.grid_data(),
            false );
        pmass_->set_lumped_diagonal( true );

        lumped_diagonal_pmass_ = VectorW1Scalar< ScalarType >(
            "lumped_diagonal_pmass", *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        {
            VectorW1Scalar< ScalarType > tmp(
                "inverse_diagonal_tmp" + std::to_string( pressure_level_ ),
                *domains_[pressure_level_],
                ownership_mask_[pressure_level_] );
            linalg::assign( tmp, ScalarType( 1 ) );
            linalg::apply( *pmass_, tmp, lumped_diagonal_pmass_ );
        }
        schur_mass_from_fine( lumped_diagonal_pmass_ );
        apply_schur_mass_mode_diagonal();
        inv_lumped_pmass_ = std::make_unique< PrecSchur >( lumped_diagonal_pmass_ );
        setup_schur_iteration();
        if ( prm_.stokes_solver_parameters.schur_bfbt_iterations > 0 )
            setup_bfbt();

        // ---------------- Outer block-triangular preconditioner ----------------
        logroot << "Setting up outer block-preconditioner ..." << std::endl;
        triangular_prec_tmp_ = VectorW1IsoW2W1< ScalarType >(
            "triangular_prec_tmp",
            *domains_[velocity_level_],
            *domains_[pressure_level_],
            ownership_mask_[velocity_level_],
            ownership_mask_[pressure_level_] );

        // Select the velocity-preconditioner precision at runtime (--stokes-mg-precision).
        // double -> forward to the existing double multigrid; float/half -> a V-cycle
        // whose whole hierarchy runs in that precision (LowPrecVCycle).
        std::shared_ptr< typename VelPrecHandle::Impl > vel_impl;
        switch ( prm_.stokes_solver_parameters.mg_precision )
        {
        case MGPrecision::FLOAT:
            lowprec_ = std::make_shared< LowPrecVCycle< float, Viscous > >(
                domains_, coords_shell_, coords_radii_, boundary_mask_, ownership_mask_, eta_, bcs_, prm_, table_ );
            vel_impl = lowprec_;
            break;
        case MGPrecision::HALF:
            // The EpsDivDiv operator does not compile/run with half-precision geometry
            // (coordinate differencing in the Jacobian needs >= float). A half *V-cycle*
            // would require keeping the operator/coords >= float (vectors-only half),
            // which is a separate mixed-precision-within-the-operator change.
            logroot << "ERROR: --stokes-mg-precision half is not supported (the velocity "
                       "operator needs >= float geometry). Use 'float'."
                    << std::endl;
            Kokkos::abort( "stokes-mg-precision: half unsupported" );
            break;
        case MGPrecision::DOUBLE:
        default:
            vel_impl = std::make_shared< linalg::solvers::ForwardingPrecImpl< Viscous, PrecVisc > >( *prec_11_ );
            break;
        }
        // search2 CLEAN-H m16 (S2_PTP 1|2, default off): remove the radial (normal) component on free-slip boundary
        // nodes of the residual before restriction and of the prolongated correction in the velocity V-cycle (2: also
        // on the coarse side).
        if ( aonly_env_( "S2_PTP", 0 ) > 0 && prec_11_ )
        {
            const bool fs_c = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                              grid::shell::BoundaryConditionFlag::FREESLIP;
            const bool fs_s = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                              grid::shell::BoundaryConditionFlag::FREESLIP;
            const int lv_off = 0;
            prec_11_->set_transfer_projection(
                [this, fs_c, fs_s, lv_off]( linalg::VectorW1Vec< ScalarType >& v, int level ) {
                    const auto g    = v.grid_data();
                    const auto mask = boundary_mask_[level + lv_off];
                    const auto cs   = coords_shell_[level + lv_off];
                    Kokkos::parallel_for(
                        "s2_ptp",
                        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                            { 0, 0, 0, 0 }, { g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) } ),
                        KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                            const bool b = ( fs_c && util::has_flag( mask( s, i, j, k ), grid::shell::ShellBoundaryFlag::CMB ) ) ||
                                           ( fs_s && util::has_flag( mask( s, i, j, k ), grid::shell::ShellBoundaryFlag::SURFACE ) );
                            if ( !b )
                                return;
                            double n[3] = { double( cs( s, i, j, 0 ) ), double( cs( s, i, j, 1 ) ), double( cs( s, i, j, 2 ) ) };
                            const double nn = Kokkos::sqrt( n[0] * n[0] + n[1] * n[1] + n[2] * n[2] );
                            double d = 0;
                            for ( int c = 0; c < 3; ++c )
                                d += n[c] / nn * double( g( s, i, j, k, c ) );
                            for ( int c = 0; c < 3; ++c )
                                g( s, i, j, k, c ) -= ScalarType( d * n[c] / nn );
                        } );
                    Kokkos::fence();
                },
                aonly_env_( "S2_PTP", 0 ) >= 2 );
            util::logroot << "S2_PTP " << aonly_env_( "S2_PTP", 0 ) << ": free-slip tangential projection in the velocity "
                          << "V-cycle transfers (cmb " << fs_c << ", surface " << fs_s << ")" << std::endl;
        }
        aonly_vc_ = vel_impl; // S2_AONLY (CLEAN-H m16)
        if ( prm_.stokes_solver_parameters.velocity_exact_tolerance > 0 )
            vel_impl = make_exact_velocity_preconditioner(
                vel_impl, prm_.stokes_solver_parameters.velocity_exact_tolerance, "Exact velocity block" );
        else if ( prm_.stokes_solver_parameters.viscous_pc_gcr_steps > 0 )
            vel_impl = make_gcr_velocity_preconditioner( vel_impl );
        // agent MF: the block preconditioner passes x = 0 to the velocity solve (FGMRES zeroes z_j): skip the
        // first A x of the finest pre-smoother.
        if ( prm_.stokes_solver_parameters.viscous_pc_zero_guess && prec_11_ &&
             prm_.stokes_solver_parameters.mg_precision == MGPrecision::DOUBLE )
        {
            prec_11_->set_zero_initial_guess( true );
            logroot << "Velocity V-cycle: zero initial guess on the finest level" << std::endl;
        }
        if ( rotations_ )
            vel_impl = std::make_shared< RotationFreePrecImpl< Viscous, ScalarType > >( vel_impl, rotations_ );
        VelPrecHandle vel_prec( vel_impl );
        prec_stokes_ = std::make_unique< PrecStokes >(
            A_pc(), *pmass_, K_->block_12(), triangular_prec_tmp_, vel_prec, *inv_lumped_pmass_ );
        if ( prm_.stokes_solver_parameters.mono_multigrid && prm_.stokes_solver_parameters.mono_hybrid > 0 )
        {
            // Independent block-triangular preconditioner (own replacement hook) for the mono hybrids.
            hybrid_tri_tmp_ = linalg::VectorW1IsoW2W1< ScalarType >(
                "hybrid_tri_tmp",
                *domains_[velocity_level_],
                *domains_[pressure_level_],
                ownership_mask_[velocity_level_],
                ownership_mask_[pressure_level_] );
            prec_bt_ = std::make_unique< PrecStokes >(
                A_pc(), *pmass_, K_->block_12(), hybrid_tri_tmp_, vel_prec, *inv_lumped_pmass_ );
            vel_prec_hy_ = std::make_unique< VelPrecHandle >( vel_impl );
        }
        if ( prm_.stokes_solver_parameters.block_diagonal )
        {
            prec_stokes_->set_block_diagonal( true );
            logroot << "Outer preconditioner: block-diagonal" << std::endl;
        }
        if ( prm_.stokes_solver_parameters.schur_exact_iterations > 0 )
            setup_exact_schur();
        if ( prm_.stokes_solver_parameters.mono_multigrid )
            setup_monolithic_multigrid();
        if ( !prm_.stokes_solver_parameters.coarse_space_nodes.empty() )
            setup_coarse_space();

        // ---------------- Outer FGMRES ----------------
        logroot << "Setting up FGMRES ... (Krylov basis precision: " << ( use_float_basis_ ? "single" : "double" )
                << ")" << std::endl;

        // ---------------- FGMRES (Stokes) workspace (deferred — see note above) ----------------
        // Allocated here, AFTER the MG hierarchy + Chebyshev eigenvalue estimate, so the
        // estimate's transient temps do not coincide with this (the largest) allocation.
        //   double path: 2*restart+4 full-precision vectors.
        //   float-basis path: 3 full-precision scratch (r/w aliased, v, z) + 2*restart+1 basis.
        if ( prm_.devel_parameters.extended_diagnostics )
            log_hbm( "stokes: before FGMRES workspace" );
        if ( use_float_basis_ )
        {
            constexpr int kNumStokesWork = 3; // FGMRESLowMem aliases r/w
            stokes_work_fgmres_.reserve( kNumStokesWork );
            for ( int i = 0; i < kNumStokesWork; i++ )
            {
                stokes_work_fgmres_.emplace_back(
                    "stokes_work_fgmres",
                    *domains_[velocity_level_],
                    *domains_[pressure_level_],
                    ownership_mask_[velocity_level_],
                    ownership_mask_[pressure_level_] );
            }
            const int num_stokes_basis = 2 * prm_.stokes_solver_parameters.krylov_restart + 1;
            stokes_basis_fgmres_.reserve( num_stokes_basis );
            for ( int i = 0; i < num_stokes_basis; i++ )
            {
                stokes_basis_fgmres_.emplace_back(
                    "stokes_basis_fgmres",
                    *domains_[velocity_level_],
                    *domains_[pressure_level_],
                    ownership_mask_[velocity_level_],
                    ownership_mask_[pressure_level_] );
            }
        }
        else
        {
            // s14 S2_MDEFL_OUTER=N: room for up to N fixed outer augmentation columns
            const int num_stokes_fgmres_tmps =
                2 * ( prm_.stokes_solver_parameters.krylov_restart + std::max( 0, int( aonly_env_( "S2_MDEFL_OUTER", 0 ) ) ) ) + 4;
            stokes_tmp_fgmres_.reserve( num_stokes_fgmres_tmps );
            for ( int i = 0; i < num_stokes_fgmres_tmps; i++ )
            {
                stokes_tmp_fgmres_.emplace_back(
                    "stokes_tmp_fgmres",
                    *domains_[velocity_level_],
                    *domains_[pressure_level_],
                    ownership_mask_[velocity_level_],
                    ownership_mask_[pressure_level_] );
            }
        }
        if ( prm_.devel_parameters.extended_diagnostics )
            log_hbm( "stokes: after FGMRES workspace (delta = Krylov basis+scratch)" );

        const linalg::solvers::FGMRESOptions< ScalarType > stokes_fgmres_opts{
            .restart                     = prm_.stokes_solver_parameters.krylov_restart,
            .relative_residual_tolerance = prm_.stokes_solver_parameters.krylov_relative_tolerance,
            .absolute_residual_tolerance = prm_.stokes_solver_parameters.krylov_absolute_tolerance,
            .max_iterations              = prm_.stokes_solver_parameters.krylov_max_iterations };
        if ( use_float_basis_ )
        {
            stokes_fgmres_float_ = std::make_unique< FGMRESFloat >(
                stokes_work_fgmres_, stokes_basis_fgmres_, stokes_fgmres_opts, table_, *prec_stokes_ );
            stokes_fgmres_float_->set_tag( "stokes_fgmres" );
        }
        else
        {
            stokes_fgmres_double_ =
                std::make_unique< FGMRESDouble >( stokes_tmp_fgmres_, stokes_fgmres_opts, table_, *prec_stokes_ );
            stokes_fgmres_double_->set_tag( "stokes_fgmres" );
            if ( prm_.stokes_solver_parameters.krylov_augmentation > 0 )
            {
                std::vector< linalg::VectorW1IsoW2W1< ScalarType > > aug;
                for ( int i = 0; i < prm_.stokes_solver_parameters.krylov_augmentation; ++i )
                    aug.emplace_back(
                        "stokes_fgmres_augmentation",
                        *domains_[velocity_level_],
                        *domains_[pressure_level_],
                        ownership_mask_[velocity_level_],
                        ownership_mask_[pressure_level_] );
                stokes_fgmres_double_->set_augmentation( aug );
                logroot << "FGMRES: LGMRES augmentation with " << aug.size()
                        << " cycle corrections, kept across solves" << std::endl;
            }
        }

        if ( prm_.devel_parameters.extended_diagnostics )
            log_hbm( "stokes: ctor end (delta = MG hierarchy + operators + coarse + preconditioner)" );
    }

    // Public accessors needed by the rest of the app.

    linalg::VectorW1IsoW2W1< ScalarType >& solution() { return stok_vecs_["u"]; }

    linalg::VectorW1Scalar< ScalarType >&  eta_fine() { return eta_[velocity_level_]; }
    /// agent HB (G3): replace the fine viscosity, run the automatic switches and refresh the preconditioner.
    void g3_set_fine_viscosity( const linalg::VectorW1Scalar< ScalarType >& e )
    {
        util::Timer timer_visc_update( "viscosity_update" );
        linalg::assign( eta_[velocity_level_], e );
        gn_stress_modify_eta_();
        if ( prm_.stokes_solver_parameters.refresh_preconditioner_viscosity )
            refresh_preconditioner_viscosity();
    }
    double g3_eta_min() const { return gn_eta_min_; }
    double g3_eta_max() const { return gn_eta_min_ * gn_contrast_; }
    long                                   num_dofs_pressure() const { return num_dofs_pressure_; }
    const grid::shell::BoundaryConditions& boundary_conditions() const { return bcs_; }

    /// Update the fine-level viscosity from the current temperature using the
    /// configured viscosity law. No-op for ViscosityLaw::CONSTANT. With
    /// --stokes-refresh-preconditioner-viscosity (default) the preconditioner is
    /// brought in line with the new viscosity, see refresh_preconditioner_viscosity().
    void update_viscosity( const linalg::VectorW1Scalar< ScalarType >& T )
    {
        if ( prm_.physics_parameters.viscosity_parameters.law == ViscosityLaw::CONSTANT )
            return;

        util::Timer timer_visc_update( "viscosity_update" );
        Kokkos::parallel_for(
            "viscosity_from_temperature",
            grid::shell::local_domain_md_range_policy_nodes( *domains_[velocity_level_] ),
            ViscosityFromTemperature{
                prm_.physics_parameters.viscosity_parameters.law,
                eta_[velocity_level_].grid_data(),
                T.grid_data(),
                eta_profile_,
                coords_radii_[velocity_level_],
                prm_.physics_parameters.viscosity_parameters.activation_energy,
                prm_.physics_parameters.viscosity_parameters.activation_volume,
                prm_.mesh_parameters.radius_max,
                prm_.physics_parameters.viscosity_parameters.min_viscosity,
                prm_.physics_parameters.viscosity_parameters.max_viscosity } );
        Kokkos::fence();
        gn_stress_modify_eta_();
        if ( prm_.stokes_solver_parameters.refresh_preconditioner_viscosity )
            refresh_preconditioner_viscosity();
    }

    /// Agent GN (stress tests, opt-in via environment, inert by default):
    ///   TERRA_GN_ETA_POW=p          eta <- clamp(eta^p) (nondimensional eta, reference 1): stronger contrast
    ///   TERRA_GN_WEAK=C,w,d[,n]     multiply eta by a weak-zone factor 1 - (1 - 1/C) g h along n (<= 6, default 6)
    ///                               great circles: g = exp(-(theta/w)^2), theta = angular distance to the circle
    ///                               in rad, h = 1 above depth d (nondimensional, from the surface), smooth step
    ///                               to 0 at 1.5 d. Not clamped (weak zones may go below min-viscosity).
    /// Always logs "GN eta min/max" of the fine-level viscosity after the update.
    void gn_stress_modify_eta_()
    {
        auto       eta  = eta_[velocity_level_].grid_data();
        const auto cs   = coords_shell_[velocity_level_];
        const auto rad  = coords_radii_[velocity_level_];
        const auto pol  = grid::shell::local_domain_md_range_policy_nodes( *domains_[velocity_level_] );
        const double emin = prm_.physics_parameters.viscosity_parameters.min_viscosity;
        const double emax = prm_.physics_parameters.viscosity_parameters.max_viscosity;
        if ( const char* s = terra::s20_env( "TERRA_GN_ETA_POW" ) )
        {
            const double p = std::atof( s );
            Kokkos::parallel_for(
                "gn_eta_pow", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                    double e = Kokkos::pow( double( eta( id, x, y, r ) ), p );
                    e        = e < emin ? emin : ( e > emax ? emax : e );
                    eta( id, x, y, r ) = ScalarType( e );
                } );
            Kokkos::fence();
            util::logroot << "GN: eta <- eta^" << p << " (clamped)" << std::endl;
        }
        // agent GC (TARGET-GEN G1): TERRA_GN_RADIAL=J[,X[,depth_km[,width_km]]]: multiply eta by J below depth_km
        // (default 660 km, smooth step of width_km, default 20 km) and by X^(depth / mantle depth) (exponential
        // depth profile, X = bottom/top factor; 1 = off).
        if ( const char* s = terra::s20_env( "TERRA_GN_RADIAL" ) )
        {
            double v[4] = { 1.0, 1.0, 660.0, 20.0 };
            {
                std::stringstream ss( s );
                std::string       item;
                for ( int i = 0; i < 4 && std::getline( ss, item, ',' ); i++ )
                    v[i] = std::stod( item );
            }
            const double J = v[0], X = v[1];
            const double rmax = prm_.mesh_parameters.radius_max, rmin = prm_.mesh_parameters.radius_min;
            const double dj = v[2] / 2890.0, wj = v[3] / 2890.0; // nondimensional depth fractions of the mantle
            const double lx = std::log( X );
            Kokkos::parallel_for(
                "gn_radial", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                    const double depth = ( rmax - rad( id, r ) ) / ( rmax - rmin );
                    double       t     = ( depth - ( dj - 0.5 * wj ) ) / wj;
                    t                  = t < 0 ? 0 : ( t > 1 ? 1 : t );
                    const double h     = t * t * ( 3 - 2 * t );
                    const double f     = ( 1 + ( J - 1 ) * h ) * Kokkos::exp( lx * depth );
                    eta( id, x, y, r ) = ScalarType( eta( id, x, y, r ) * f );
                } );
            Kokkos::fence();
            util::logroot << "GC: radial structure jump x" << J << " at " << v[2] << " km (width " << v[3]
                          << " km), exp profile factor " << X << std::endl;
        }
        if ( const char* s = terra::s20_env( "TERRA_GN_WEAK" ) )
        {
            double v[4] = { 1e3, 0.006, 0.1, 6 };
            {
                std::stringstream ss( s );
                std::string       item;
                for ( int i = 0; i < 4 && std::getline( ss, item, ',' ); i++ )
                    v[i] = std::stod( item );
            }
            const double C = v[0], w = v[1], d = v[2];
            const int    n = std::min( 6, std::max( 1, int( v[3] ) ) );
            // Six fixed great circles (unit normals), irregular so they cut the diamonds obliquely.
            const double nr[6][3] = { { 0.0, 0.0, 1.0 },      { 0.8, 0.0, 0.6 },   { -0.3, 0.9, 0.316 },
                                      { 0.5, -0.5, 0.7071 }, { 0.6, 0.64, -0.48 }, { -0.7, -0.1, 0.7071 } };
            double nn[18];
            for ( int k = 0; k < 6; k++ )
            {
                const double l = std::sqrt( nr[k][0] * nr[k][0] + nr[k][1] * nr[k][1] + nr[k][2] * nr[k][2] );
                for ( int j = 0; j < 3; j++ )
                    nn[3 * k + j] = nr[k][j] / l;
            }
            Kokkos::Array< double, 18 > na;
            for ( int i = 0; i < 18; i++ )
                na[i] = nn[i];
            const double rmax = prm_.mesh_parameters.radius_max, rmin = prm_.mesh_parameters.radius_min;
            Kokkos::parallel_for(
                "gn_weak_zones", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                    const double px = cs( id, x, y, 0 ), py = cs( id, x, y, 1 ), pz = cs( id, x, y, 2 );
                    const double pl = Kokkos::sqrt( px * px + py * py + pz * pz );
                    double       g  = 0;
                    for ( int k = 0; k < n; k++ )
                    {
                        const double c  = ( na[3 * k] * px + na[3 * k + 1] * py + na[3 * k + 2] * pz ) / pl;
                        const double th = Kokkos::asin( c < 0 ? -c : c );
                        const double gk = Kokkos::exp( -( th / w ) * ( th / w ) );
                        g               = gk > g ? gk : g;
                    }
                    const double depth = ( rmax - rad( id, r ) ) / ( rmax - rmin );
                    double       t     = ( 1.5 * d - depth ) / ( 0.5 * d );
                    t                  = t < 0 ? 0 : ( t > 1 ? 1 : t );
                    const double h     = t * t * ( 3 - 2 * t );
                    eta( id, x, y, r ) = ScalarType( eta( id, x, y, r ) * ( 1 - ( 1 - 1 / C ) * g * h ) );
                } );
            Kokkos::fence();
            util::logroot << "GN: weak zones C=" << C << " w=" << w << " rad depth=" << d << " circles=" << n
                          << std::endl;
        }
        // agent HW (TARGET-GEN G2): geological structures with sharp, non-mesh-aligned edges.
        // TERRA_HW_GEO="kind:factor[,kind:factor...]" multiplies eta by factor inside the structure:
        //   craton  4 irregular caps (angular radius 0.45 (1 + 0.25 cos(3 phi + k)) rad), 0..225 km depth
        //   llsvp   2 near-antipodal domes on the CMB, height 0.25 x mantle depth sqrt(1 - (theta/theta_c)^2),
        //           theta_c = 0.5 (1 + 0.2 cos(2 phi)) rad
        //   slab    3 vertical sheets, 100 km thick, surface to CMB, each along a 1.2 rad long great-circle arc
        if ( const char* s = terra::s20_env( "TERRA_HW_GEO" ) )
        {
            const double rmax = prm_.mesh_parameters.radius_max, rmin = prm_.mesh_parameters.radius_min;
            std::stringstream ss( s );
            std::string       item;
            while ( std::getline( ss, item, ',' ) )
            {
                const auto   c    = item.find( ':' );
                const std::string kind = item.substr( 0, c );
                const double F    = c == std::string::npos ? 1e3 : std::stod( item.substr( c + 1 ) );
                int          kk   = kind == "craton" ? 0 : kind == "llsvp" ? 1 : kind == "slab" ? 2 : -1;
                if ( kk < 0 )
                    Kokkos::abort( "TERRA_HW_GEO: kind must be craton, llsvp or slab" );
                // centres / normals (unit), and a tangent reference per structure
                double cen[4][3] = { { 0.6, 0.3, 0.74 }, { -0.5, 0.7, 0.5 }, { 0.2, -0.8, 0.3 }, { -0.7, -0.4, -0.55 } };
                int    ns        = 4;
                if ( kk == 1 )
                {
                    const double c2[2][3] = { { 1.0, 0.15, 0.1 }, { -0.95, -0.1, -0.2 } };
                    for ( int i = 0; i < 2; i++ )
                        for ( int j = 0; j < 3; j++ )
                            cen[i][j] = c2[i][j];
                    ns = 2;
                }
                if ( kk == 2 )
                {
                    const double c3[3][3] = { { 0.3, 0.8, -0.52 }, { 0.9, -0.2, 0.38 }, { -0.4, 0.3, 0.866 } };
                    for ( int i = 0; i < 3; i++ )
                        for ( int j = 0; j < 3; j++ )
                            cen[i][j] = c3[i][j];
                    ns = 3;
                }
                Kokkos::Array< double, 36 > geo; // per structure: centre/normal (3), e1 (3), e2 (3)
                for ( int i = 0; i < ns; i++ )
                {
                    double n[3] = { cen[i][0], cen[i][1], cen[i][2] };
                    const double l = std::sqrt( n[0] * n[0] + n[1] * n[1] + n[2] * n[2] );
                    for ( int j = 0; j < 3; j++ )
                        n[j] /= l;
                    const double ref[3] = { 0.267, 0.534, 0.802 };
                    double e1[3] = { n[1] * ref[2] - n[2] * ref[1], n[2] * ref[0] - n[0] * ref[2], n[0] * ref[1] - n[1] * ref[0] };
                    const double l1 = std::sqrt( e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2] );
                    for ( int j = 0; j < 3; j++ )
                        e1[j] /= l1;
                    const double e2[3] = { n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0] };
                    for ( int j = 0; j < 3; j++ )
                    {
                        geo[9 * i + j]     = n[j];
                        geo[9 * i + 3 + j] = e1[j];
                        geo[9 * i + 6 + j] = e2[j];
                    }
                }
                const double H = rmax - rmin;
                Kokkos::parallel_for(
                    "hw_geo", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                        const double px = cs( id, x, y, 0 ), py = cs( id, x, y, 1 ), pz = cs( id, x, y, 2 );
                        const double pl = Kokkos::sqrt( px * px + py * py + pz * pz );
                        const double u[3] = { px / pl, py / pl, pz / pl };
                        const double rr = rad( id, r );
                        const double depth = ( rmax - rr ) / H, height = ( rr - rmin ) / H;
                        bool in = false;
                        for ( int i = 0; i < ns && !in; i++ )
                        {
                            const double cn = u[0] * geo[9 * i] + u[1] * geo[9 * i + 1] + u[2] * geo[9 * i + 2];
                            const double a1 = u[0] * geo[9 * i + 3] + u[1] * geo[9 * i + 4] + u[2] * geo[9 * i + 5];
                            const double a2 = u[0] * geo[9 * i + 6] + u[1] * geo[9 * i + 7] + u[2] * geo[9 * i + 8];
                            if ( kk == 2 )
                            {
                                // sheet: plane normal n; arc centred on e1 with half length 0.6 rad
                                const double dist = rr * Kokkos::abs( cn );
                                const double along = Kokkos::atan2( a2, a1 );
                                in = dist < 0.5 * ( 100.0 / 2890.0 ) * H && Kokkos::abs( along ) < 0.6;
                                continue;
                            }
                            const double th  = Kokkos::acos( cn > 1 ? 1.0 : ( cn < -1 ? -1.0 : cn ) );
                            const double phi = Kokkos::atan2( a2, a1 );
                            if ( kk == 0 )
                            {
                                const double tc = 0.45 * ( 1 + 0.25 * Kokkos::cos( 3 * phi + i ) );
                                in = th < tc && depth < 225.0 / 2890.0;
                            }
                            else
                            {
                                const double tc = 0.5 * ( 1 + 0.2 * Kokkos::cos( 2 * phi + i ) );
                                const double q  = 1 - ( th / tc ) * ( th / tc );
                                in = q > 0 && height < 0.25 * Kokkos::sqrt( q );
                            }
                        }
                        if ( in )
                            eta( id, x, y, r ) = ScalarType( eta( id, x, y, r ) * F );
                    } );
                Kokkos::fence();
                util::logroot << "HW geo: " << kind << " x" << F << std::endl;
            }
        }
        // (agent BF-C, TARGET-GEN G4) random viscosity fields on top of the snapshot viscosity (multiplicative):
        //   TERRA_G4_LOGN=sigma,alpha,kmax[,seed[,modes[,cap]]]  eta *= 10^(sigma F), F a unit-variance Gaussian random field:
        //       sum of M random plane waves cos(k.x + phi) in 3D (x = Cartesian position, outer radius 1), |k| log-uniform in
        //       [2, kmax], amplitude |k|^-alpha (alpha 2 smooth .. 0 rough); sigma F clamped to +-cap decades (default 2 sigma).
        //   TERRA_G4_VORONOI=n,jump[,seed]  eta *= 10^(u_c log10(jump)), u_c uniform in [-1/2, 1/2] per Voronoi cell of n random
        //       seeds in the shell (direction uniform on the sphere, radius uniform): sharp, non-mesh-aligned blocks, jumps
        //       between neighbouring blocks up to `jump`.
        if ( const char* s = terra::s20_env( "TERRA_G4_LOGN" ) )
        {
            double v[6] = { 1.0, 1.0, 50.0, 1.0, 400.0, -1.0 };
            {
                std::stringstream ss( s );
                std::string       item;
                for ( int i = 0; i < 6 && std::getline( ss, item, ',' ); i++ )
                    v[i] = std::stod( item );
            }
            const double sigma = v[0], alpha = v[1], kmax = std::max( 2.5, v[2] );
            const int    M     = std::max( 1, int( v[4] ) );
            const double cap   = v[5] > 0 ? v[5] : 2.0 * sigma;
            std::mt19937_64                          rng( static_cast< unsigned long long >( v[3] ) * 7919ULL + 17ULL );
            std::uniform_real_distribution< double > U( 0.0, 1.0 );
            Kokkos::View< double* > wk( "g4_wk", 5 * M ); // kx, ky, kz, phase, amplitude
            auto                    h = Kokkos::create_mirror_view( wk );
            double                  var = 0;
            for ( int m = 0; m < M; ++m )
            {
                const double kk  = 2.0 * std::exp( U( rng ) * std::log( kmax / 2.0 ) );
                const double cz  = 2.0 * U( rng ) - 1.0, ph = 2.0 * M_PI * U( rng );
                const double sz  = std::sqrt( std::max( 0.0, 1.0 - cz * cz ) );
                h( 5 * m )       = kk * sz * std::cos( ph );
                h( 5 * m + 1 )   = kk * sz * std::sin( ph );
                h( 5 * m + 2 )   = kk * cz;
                h( 5 * m + 3 )   = 2.0 * M_PI * U( rng );
                h( 5 * m + 4 )   = std::pow( kk, -alpha );
                var += 0.5 * h( 5 * m + 4 ) * h( 5 * m + 4 );
            }
            const double nrm = 1.0 / std::sqrt( var );
            for ( int m = 0; m < M; ++m )
                h( 5 * m + 4 ) *= nrm;
            Kokkos::deep_copy( wk, h );
            Kokkos::parallel_for(
                "g4_logn", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                    const double px = cs( id, x, y, 0 ), py = cs( id, x, y, 1 ), pz = cs( id, x, y, 2 );
                    const double sc = rad( id, r ) / Kokkos::sqrt( px * px + py * py + pz * pz );
                    double       f  = 0;
                    for ( int m = 0; m < M; ++m )
                        f += wk( 5 * m + 4 ) * Kokkos::cos( sc * ( wk( 5 * m ) * px + wk( 5 * m + 1 ) * py + wk( 5 * m + 2 ) * pz ) + wk( 5 * m + 3 ) );
                    double d = sigma * f;
                    d        = d < -cap ? -cap : ( d > cap ? cap : d );
                    eta( id, x, y, r ) = ScalarType( eta( id, x, y, r ) * Kokkos::pow( 10.0, d ) );
                } );
            Kokkos::fence();
            util::logroot << "G4: log-normal field sigma " << sigma << " decades, alpha " << alpha << ", |k| in [2, " << kmax
                          << "], " << M << " modes, seed " << v[3] << ", clamp +-" << cap << " decades" << std::endl;
        }
        if ( const char* s = terra::s20_env( "TERRA_G4_VORONOI" ) )
        {
            double v[3] = { 500.0, 1e4, 1.0 };
            {
                std::stringstream ss( s );
                std::string       item;
                for ( int i = 0; i < 3 && std::getline( ss, item, ',' ); i++ )
                    v[i] = std::stod( item );
            }
            const int    n    = std::max( 2, int( v[0] ) );
            const double lj   = std::log10( std::max( 1.0, v[1] ) );
            const double rmax = prm_.mesh_parameters.radius_max, rmin = prm_.mesh_parameters.radius_min;
            std::mt19937_64                          rng( static_cast< unsigned long long >( v[2] ) * 104729ULL + 5ULL );
            std::uniform_real_distribution< double > U( 0.0, 1.0 );
            Kokkos::View< double* > sd( "g4_vor", 4 * n );
            auto                    h = Kokkos::create_mirror_view( sd );
            for ( int i = 0; i < n; ++i )
            {
                const double cz = 2.0 * U( rng ) - 1.0, ph = 2.0 * M_PI * U( rng );
                const double sz = std::sqrt( std::max( 0.0, 1.0 - cz * cz ) );
                const double rr = rmin + ( rmax - rmin ) * U( rng );
                h( 4 * i )      = rr * sz * std::cos( ph );
                h( 4 * i + 1 )  = rr * sz * std::sin( ph );
                h( 4 * i + 2 )  = rr * cz;
                h( 4 * i + 3 )  = ( U( rng ) - 0.5 ) * lj;
            }
            Kokkos::deep_copy( sd, h );
            Kokkos::parallel_for(
                "g4_voronoi", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                    const double px = cs( id, x, y, 0 ), py = cs( id, x, y, 1 ), pz = cs( id, x, y, 2 );
                    const double sc = rad( id, r ) / Kokkos::sqrt( px * px + py * py + pz * pz );
                    const double X = sc * px, Y = sc * py, Z = sc * pz;
                    double       best = 1e300, d10 = 0;
                    for ( int i = 0; i < n; ++i )
                    {
                        const double dx = X - sd( 4 * i ), dy = Y - sd( 4 * i + 1 ), dz = Z - sd( 4 * i + 2 );
                        const double dd = dx * dx + dy * dy + dz * dz;
                        if ( dd < best )
                        {
                            best = dd;
                            d10  = sd( 4 * i + 3 );
                        }
                    }
                    eta( id, x, y, r ) = ScalarType( eta( id, x, y, r ) * Kokkos::pow( 10.0, d10 ) );
                } );
            Kokkos::fence();
            util::logroot << "G4: Voronoi blocks n " << n << ", jumps up to " << v[1] << ", seed " << v[2] << std::endl;
        }
        // G4: clamp to the configured [min, max] viscosity like the viscosity law itself (TERRA_G4_CLAMP=0: no clamp)
        if ( ( terra::s20_env( "TERRA_G4_LOGN" ) || terra::s20_env( "TERRA_G4_VORONOI" ) ) &&
             !( terra::s20_env( "TERRA_G4_CLAMP" ) && std::atoi( terra::s20_env( "TERRA_G4_CLAMP" ) ) == 0 ) )
        {
            Kokkos::parallel_for(
                "g4_clamp", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                    const double e     = eta( id, x, y, r );
                    eta( id, x, y, r ) = ScalarType( e < emin ? emin : ( e > emax ? emax : e ) );
                } );
            Kokkos::fence();
            util::logroot << "G4: clamped to [" << emin << ", " << emax << "]" << std::endl;
        }
        // agent GC (GEN): max radial ratio of the layer-mean (geometric) fine viscosity between adjacent radial
        // layers, excluding the top 300 km and the bottom 200 km (lid / CMB boundary layer); owned nodes only.
        {
            const auto   ownm = ownership_mask_[velocity_level_];
            const double rmx = prm_.mesh_parameters.radius_max, rmn = prm_.mesh_parameters.radius_min;
            constexpr int NB = 4096;
            Kokkos::View< double* > ls( "gc_lr_s", NB + 1 ), lc( "gc_lr_c", NB + 1 );
            Kokkos::parallel_for(
                "gc_layer_ratio", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                    if ( !util::has_flag( ownm( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                        return;
                    const double depth = ( rmx - rad( id, r ) ) / ( rmx - rmn );
                    const int    b     = int( depth * NB + 0.5 );
                    Kokkos::atomic_add( &ls( b ), Kokkos::log( double( eta( id, x, y, r ) ) ) );
                    Kokkos::atomic_add( &lc( b ), 1.0 );
                } );
            Kokkos::fence();
            auto hs = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), ls );
            auto hc = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), lc );
            std::vector< double > buf( 2 * ( NB + 1 ) );
            for ( int i = 0; i <= NB; ++i )
            {
                buf[i]          = hs( i );
                buf[NB + 1 + i] = hc( i );
            }
            MPI_Allreduce( MPI_IN_PLACE, buf.data(), 2 * ( NB + 1 ), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            const double d0 = 300.0 / 2890.0, d1 = 1.0 - 200.0 / 2890.0;
            double       prev = 0, best = 1, at = -1;
            bool         have = false;
            for ( int i = 0; i <= NB; ++i )
            {
                if ( buf[NB + 1 + i] <= 0 )
                    continue;
                const double dep = double( i ) / NB, lm = buf[i] / buf[NB + 1 + i];
                if ( dep < d0 || dep > d1 )
                {
                    have = false;
                    continue;
                }
                if ( have )
                {
                    const double q = std::exp( std::abs( lm - prev ) );
                    if ( q > best )
                    {
                        best = q;
                        at   = dep;
                    }
                }
                prev = lm;
                have = true;
            }
            gn_lrr_ = best;
            util::logroot << "GC layer-mean radial ratio (depth 300 km .. CMB-200 km): max " << best << " at depth " << at
                          << " (" << at * 2890.0 << " km)" << std::endl;
            // search2 CLEAN-X (cx1): stiff-inclusion measure: fraction of owned fine nodes whose viscosity exceeds
            // 10 / 100 / 1000 / s2_stiff_ratio x the geometric mean of their radial layer (all depths), and the max ratio.
            {
                Kokkos::View< double* > lmd( "cx_lm", NB + 1 ), cnt( "cx_cnt", 6 );
                cx_lmd_ = lmd;
                auto                    hlm = Kokkos::create_mirror_view( lmd );
                for ( int i = 0; i <= NB; ++i )
                    hlm( i ) = buf[NB + 1 + i] > 0 ? buf[i] / buf[NB + 1 + i] : 0.0;
                Kokkos::deep_copy( lmd, hlm );
                const double lr = Kokkos::log( prm_.stokes_solver_parameters.s2_stiff_ratio );
                const double l10 = Kokkos::log( 10.0 ), l100 = Kokkos::log( 100.0 ), l1000 = Kokkos::log( 1000.0 );
                Kokkos::parallel_for(
                    "cx_stiff", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                        if ( !util::has_flag( ownm( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                            return;
                        const double depth = ( rmx - rad( id, r ) ) / ( rmx - rmn );
                        const int    b     = int( depth * NB + 0.5 );
                        const double d     = Kokkos::log( double( eta( id, x, y, r ) ) ) - lmd( b );
                        Kokkos::atomic_add( &cnt( 0 ), 1.0 );
                        if ( d > l10 )
                            Kokkos::atomic_add( &cnt( 1 ), 1.0 );
                        if ( d > l100 )
                            Kokkos::atomic_add( &cnt( 2 ), 1.0 );
                        if ( d > l1000 )
                            Kokkos::atomic_add( &cnt( 3 ), 1.0 );
                        if ( d > lr )
                            Kokkos::atomic_add( &cnt( 4 ), 1.0 );
                        Kokkos::atomic_max( &cnt( 5 ), d );
                    } );
                Kokkos::fence();
                auto   hc2 = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), cnt );
                double cb[5] = { hc2( 0 ), hc2( 1 ), hc2( 2 ), hc2( 3 ), hc2( 4 ) };
                double cm    = hc2( 5 );
                MPI_Allreduce( MPI_IN_PLACE, cb, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                MPI_Allreduce( MPI_IN_PLACE, &cm, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                cx_stiff_frac_ = cb[4] / std::max( cb[0], 1.0 );
                cx_f10_        = cb[1] / std::max( cb[0], 1.0 );
                cx_maxratio_   = std::exp( cm );
                util::logroot << "CX stiff fraction (eta > k x layer geo-mean): k=10 " << cb[1] / cb[0] << " k=100 " << cb[2] / cb[0]
                              << " k=1000 " << cb[3] / cb[0] << " k=" << prm_.stokes_solver_parameters.s2_stiff_ratio << " "
                              << cx_stiff_frac_ << ", max ratio " << std::exp( cm ) << ", fsfs " << fsfs_ << std::endl;
                // search2 CLEAN-X (cx3): surface-to-volume ratio of the stiff set: stiff nodes with a non-stiff
                // neighbour (x/y/r +-1 inside the subdomain) / stiff nodes. Compact inclusions small, random patches large.
                {
                    Kokkos::View< double* > sc( "cx_sc", 2 );
                    const int nx = int( eta.extent( 1 ) ), ny = int( eta.extent( 2 ) ), nr = int( eta.extent( 3 ) );
                    Kokkos::parallel_for(
                        "cx_surf", pol, KOKKOS_LAMBDA( int id, int x, int y, int r ) {
                            if ( !util::has_flag( ownm( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                                return;
                            auto st = [&]( int xx, int yy, int rr ) {
                                const double dep = ( rmx - rad( id, rr ) ) / ( rmx - rmn );
                                int          b   = int( dep * NB + 0.5 );
                                b                = b < 0 ? 0 : ( b > NB ? NB : b );
                                return Kokkos::log( double( eta( id, xx, yy, rr ) ) ) - lmd( b ) > lr;
                            };
                            if ( !st( x, y, r ) )
                                return;
                            Kokkos::atomic_add( &sc( 0 ), 1.0 );
                            const int ox[6] = { 1, -1, 0, 0, 0, 0 }, oy[6] = { 0, 0, 1, -1, 0, 0 }, orr[6] = { 0, 0, 0, 0, 1, -1 };
                            bool      bd    = false;
                            for ( int k = 0; k < 6; ++k )
                            {
                                const int xx = x + ox[k], yy = y + oy[k], rr = r + orr[k];
                                if ( xx < 0 || yy < 0 || rr < 0 || xx >= nx || yy >= ny || rr >= nr )
                                    continue;
                                if ( !st( xx, yy, rr ) )
                                    bd = true;
                            }
                            if ( bd )
                                Kokkos::atomic_add( &sc( 1 ), 1.0 );
                        } );
                    Kokkos::fence();
                    auto   hs = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), sc );
                    double sb[2] = { hs( 0 ), hs( 1 ) };
                    MPI_Allreduce( MPI_IN_PLACE, sb, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                    cx_surf_ = sb[0] > 0 ? sb[1] / sb[0] : 1.0;
                    util::logroot << "CX stiff surface ratio (stiff nodes with a non-stiff neighbour / stiff nodes): " << cx_surf_
                                  << " (" << sb[1] << " / " << sb[0] << ")" << std::endl;
                }
            }
        }
        const auto own = ownership_mask_[velocity_level_];
        double     mn  = 1e300, mx = 0;
        Kokkos::parallel_reduce(
            "gn_eta_min", pol,
            KOKKOS_LAMBDA( int id, int x, int y, int r, double& m ) {
                if ( !util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                    return;
                const double e = eta( id, x, y, r );
                m              = e < m ? e : m;
            },
            Kokkos::Min< double >( mn ) );
        Kokkos::parallel_reduce(
            "gn_eta_max", pol,
            KOKKOS_LAMBDA( int id, int x, int y, int r, double& m ) {
                if ( !util::has_flag( own( id, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                    return;
                const double e = eta( id, x, y, r );
                m              = e > m ? e : m;
            },
            Kokkos::Max< double >( mx ) );
        MPI_Allreduce( MPI_IN_PLACE, &mn, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &mx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        util::logroot << "GN eta min/max " << mn << " " << mx << " contrast " << mx / mn << std::endl;
        gn_contrast_ = mx / mn;
        gn_eta_min_  = mn;
        // (GN, HC) max ratio of the fine nodal viscosity between grid neighbours (x, y, r inside each subdomain)
        {
            double nlat = 1.0, nrad = 1.0;
            const int nx = eta.extent( 1 ), ny = eta.extent( 2 ), nr = eta.extent( 3 );
            Kokkos::parallel_reduce(
                "hc_eta_nbr_lat", pol,
                KOKKOS_LAMBDA( int id, int x, int y, int r, double& m ) {
                    const double e = eta( id, x, y, r );
                    auto upd = [&]( const double o ) {
                        const double q = e > o ? e / o : o / e;
                        m              = q > m ? q : m;
                    };
                    if ( x + 1 < nx )
                        upd( eta( id, x + 1, y, r ) );
                    if ( y + 1 < ny )
                        upd( eta( id, x, y + 1, r ) );
                    if ( x + 1 < nx && y + 1 < ny )
                        upd( eta( id, x + 1, y + 1, r ) );
                },
                Kokkos::Max< double >( nlat ) );
            Kokkos::parallel_reduce(
                "hc_eta_nbr_rad", pol,
                KOKKOS_LAMBDA( int id, int x, int y, int r, double& m ) {
                    if ( r + 1 >= nr )
                        return;
                    const double e = eta( id, x, y, r ), o = eta( id, x, y, r + 1 );
                    const double q = e > o ? e / o : o / e;
                    m              = q > m ? q : m;
                },
                Kokkos::Max< double >( nrad ) );
            MPI_Allreduce( MPI_IN_PLACE, &nlat, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &nrad, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            const int    nm = prm_.stokes_solver_parameters.hc_nbr_mode; // 1 lateral, 2 global contrast (GN, GEN), else max(lat, rad)
            const double nb = nm == 1 ? nlat : nm == 2 ? gn_contrast_ : std::max( nlat, nrad );
            gn_nbr_ = nb;
            gn_nlat_ = nlat;
            // (search2 CLEAN-R r5) --stokes-s2-gates 1, gate A: free slip AND lateral viscosity contrast (max over subdomains and
            // radial layers of max/min eta within the layer) > 1e4 -> kd bound floor 1.05 on all levels, else the configured floor
            if ( prm_.stokes_solver_parameters.s2_gates > 0 )
            {
                double latc = 1.0;
                Kokkos::parallel_reduce(
                    "s2_lat_contrast",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 2 > >( { 0, 0 }, { static_cast< int >( eta.extent( 0 ) ), nr } ),
                    KOKKOS_LAMBDA( int id, int r, double& m ) {
                        double lo = 1e300, hi = 0;
                        for ( int x = 0; x < nx; ++x )
                            for ( int y = 0; y < ny; ++y )
                            {
                                const double e = eta( id, x, y, r );
                                lo             = e < lo ? e : lo;
                                hi             = e > hi ? e : hi;
                            }
                        const double q = lo > 0 ? hi / lo : 1.0;
                        m              = q > m ? q : m;
                    },
                    Kokkos::Max< double >( latc ) );
                MPI_Allreduce( MPI_IN_PLACE, &latc, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                static const char* e_th = terra::s20_env( "S2_GATE_A_LAT" ); // threshold sweep only (default 1e4)
                const double       thA  = e_th ? std::atof( e_th ) : 1e4;
                const bool gA = fsfs_ && latc > thA;
                s2_floor_override = gA ? 1.05 : -1.0; // all cycle instances (float cycle is not mono_)
                util::logroot << "S2 gate A: free slip " << fsfs_ << ", lateral contrast " << latc << " -> kd floor "
                              << ( gA ? "1.05 (all levels)" : "configured" ) << std::endl;
            }
            // (HS) TERRA_HS_KDFAST_LAT=x: free slip with lateral neighbour ratio < x -> approximate kd probing (interior probes
            // only, kd_fast 1): saves ~1.4 s setup at L8; exact probing kept for sharp lateral contrasts (B, thin-shell A: 37 -> 50 its)
            const char* hs_e = terra::s20_env( "TERRA_HS_KDFAST_LAT" );
            const double hs_t = hs_e ? std::atof( hs_e ) : prm_.stokes_solver_parameters.hc_kdfast_lat;
            {
                // (search2 CLEAN-S s1) S2_KD_SEAM_LAT=x: lateral neighbour ratio < x -> approximate diamond-seam kd entries
                static const char* e_sl = terra::s20_env( "S2_KD_SEAM_LAT" );
                const double       sl   = e_sl ? std::atof( e_sl ) : 0.0;
                if ( sl > 0 )
                {
                    s2_kd_seam_gate = nlat < sl ? 1 : -1;
                    util::logroot << "S2 kd seam gate: lateral ratio " << nlat << ( nlat < sl ? " < " : " >= " ) << sl
                                  << ( nlat < sl ? " -> approximate seam kd" : " -> exact seam probing" ) << std::endl;
                }
            }
            {
                // (search2 CLEAN-S s2) S2_KDEEP_GATE=cmax[,lmax[,fsonly]]: deep K levels (HS_KMIN) only where the measured
                // global viscosity contrast <= cmax, lateral neighbour ratio <= lmax and (fsonly) free slip; else plain cycle
                static const char* e_kg = terra::s20_env( "S2_KDEEP_GATE" );
                if ( e_kg && *e_kg )
                {
                    double v[3] = { 1e300, 1e300, 0 };
                    {
                        const char* q = e_kg;
                        for ( int i = 0; i < 3 && q && *q; ++i )
                        {
                            char* end = nullptr;
                            v[i]      = std::strtod( q, &end );
                            q         = ( end && *end == ',' ) ? end + 1 : nullptr;
                        }
                    }
                    const bool on = gn_contrast_ <= v[0] && nlat <= v[1] && ( v[2] <= 0 || fsfs_ );
                    s2_kdeep_gate = on ? -1 : 1;
                    util::logroot << "S2 kdeep gate: free slip " << fsfs_ << ", contrast " << gn_contrast_ << ", lateral ratio "
                                  << nlat << " -> deep K levels " << ( on ? "ON" : "off" ) << std::endl;
                }
            }
            {
                // (search2 CLEAN-S s6) S2_CGC_FINE=d_fs[,d_mixed[,d_dir[,cmin_fs[,cmax_mixed,lmin_mixed[,lmin_fs]]]]]: scale of the coarse correction added on the
                // finest level by BC class (fs = free slip on both shells, mixed = one shell free slip (plates), dir = no free
                // slip); free slip with measured global viscosity contrast < cmin_fs gets 1. S2_CGC_LOWER=d1[,dk]: fine-1 / deeper
                // levels, only where the fine scale is active. Default off (1).
                static const char* e_cf = terra::s20_env( "S2_CGC_FINE" );
                if ( e_cf && *e_cf )
                {
                    double v[7] = { 1, 1, 1, 0, 1e300, 1e300, 0 };
                    {
                        const char* q = e_cf;
                        for ( int i = 0; i < 7 && q && *q; ++i )
                        {
                            char* end = nullptr;
                            v[i]      = std::strtod( q, &end );
                            q         = ( end && *end == ',' ) ? end + 1 : nullptr;
                        }
                    }
                    const bool fs_c = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                                      grid::shell::BoundaryConditionFlag::FREESLIP;
                    const bool fs_s = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                                      grid::shell::BoundaryConditionFlag::FREESLIP;
                    const int  cls  = ( fs_c && fs_s ) ? 0 : ( fs_c || fs_s ) ? 1 : 2;
                    double     d    = v[cls];
                    if ( cls == 0 && gn_contrast_ < v[3] )
                        d = 1.0;
                    // (search2 CLEAN-S s7) free slip: only where lateral neighbour ratio >= lmin_fs (default 0 = no condition)
                    if ( cls == 0 && nlat < v[6] )
                        d = 1.0;
                    // mixed (plates): only where contrast < cmax_mixed or lateral neighbour ratio >= lmin_mixed
                    if ( cls == 1 && ( v[4] < 1e300 || v[5] < 1e300 ) && !( gn_contrast_ < v[4] || nlat >= v[5] ) )
                        d = 1.0;
                    s2_cgc_fine = d;
                    s2_cgc_lower1 = s2_cgc_lowerk = 1.0;
                    static const char* e_cl = terra::s20_env( "S2_CGC_LOWER" );
                    if ( d != 1.0 && e_cl && *e_cl )
                    {
                        char* end = nullptr;
                        s2_cgc_lower1 = std::strtod( e_cl, &end );
                        s2_cgc_lowerk = ( end && *end == ',' ) ? std::strtod( end + 1, nullptr ) : 1.0;
                    }
                    util::logroot << "S2 cgc fine gate: BC class " << cls << " (0 fs, 1 mixed, 2 dir), contrast " << gn_contrast_
                                  << ", lateral ratio " << nlat << " -> fine cgc scale " << d << ", fine-1 " << s2_cgc_lower1 << ", deeper " << s2_cgc_lowerk
                                  << std::endl;
                }
            }
            {
                // (search2 CLEAN-S s2) S2_FPRE_GATE=lmax,n: lateral neighbour ratio < lmax -> n finest-level pre-smoothing sweeps
                static const char* e_fp = terra::s20_env( "S2_FPRE_GATE" );
                if ( e_fp && *e_fp )
                {
                    char*        end = nullptr;
                    const double lm  = std::strtod( e_fp, &end );
                    char*        e2  = nullptr;
                    const int    n   = ( end && *end == ',' ) ? static_cast< int >( std::strtol( end + 1, &e2, 10 ) ) : 1;
                    // optional third value: global viscosity contrast bound (radially layered fields need both sweeps)
                    const double cm  = ( e2 && *e2 == ',' ) ? std::strtod( e2 + 1, nullptr ) : 1e300;
                    const bool   on  = nlat < lm && gn_contrast_ <= cm;
                    s2_fine_pre_override = on ? n : -1;
                    util::logroot << "S2 fine-pre gate: lateral ratio " << nlat << " (< " << lm << "), contrast " << gn_contrast_
                                  << " (<= " << cm << ") -> fine pre sweeps " << ( on ? std::to_string( n ) : std::string( "configured" ) ) << std::endl;
                }
            }
            {
                // (search2 CLEAN-S s9) geometry gates. Thin shell = radius ratio > 0.65, thick = < 0.45 (gate-B band).
                // S2_GEO=1: print the cell aspect ratio lateral/radial at the inner/outer boundary (level independent: both
                // axes halve per level). S2_GEO_CGC=d_thin,d_thick: fine coarse-correction scale on free slip / plates (0 = keep).
                // S2_GEO_FPRE / S2_GEO_FPOST=n_thin,n_thick: finest-level pre / post sweeps (-1 = keep). Default off.
                const double rmin = prm_.mesh_parameters.radius_min, rmax = prm_.mesh_parameters.radius_max;
                const double rr   = rmin / rmax;
                const int    gcl  = rr > 0.65 ? 0 : ( rr < 0.45 ? 1 : -1 );
                auto two = []( const char* e, double& a, double& b ) {
                    if ( !( e && *e ) )
                        return false;
                    char* end = nullptr;
                    a         = std::strtod( e, &end );
                    b         = ( end && *end == ',' ) ? std::strtod( end + 1, nullptr ) : a;
                    return true;
                };
                static const char* e_g = terra::s20_env( "S2_GEO" );
                if ( e_g && std::atoi( e_g ) > 0 )
                {
                    const int    Ll  = prm_.mesh_parameters.refinement_level_mesh_max;
                    const int    Lr  = Ll + prm_.mesh_parameters.radial_extra_levels;
                    const double hr  = ( rmax - rmin ) / double( 1 << Lr );
                    const double hl1 = 1.1071487 / double( 1 << Ll ); // icosahedron edge arc / 2^L (unit radius)
                    util::logroot << "S2 GEO: radius ratio " << rr << ", lateral level " << Ll << ", radial intervals " << ( 1 << Lr )
                                  << ", aspect lateral/radial inner " << rmin * hl1 / hr << " outer " << rmax * hl1 / hr
                                  << " (range x" << rmax / rmin << "), class " << ( gcl == 0 ? "thin" : gcl == 1 ? "thick" : "earth" )
                                  << std::endl;
                }
                s2_geo_fpre = s2_geo_fpost = -1;
                double a = 0, b = 0;
                if ( gcl >= 0 )
                {
                    const bool fs_c = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                                      grid::shell::BoundaryConditionFlag::FREESLIP;
                    const bool fs_s = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                                      grid::shell::BoundaryConditionFlag::FREESLIP;
                    // S2_GEO_CGC: free slip on both shells; S2_GEO_CGC_PL=d_thin,d_thick: one free-slip shell (plates)
                    if ( two( terra::s20_env( ( fs_c && fs_s ) ? "S2_GEO_CGC" : "S2_GEO_CGC_PL" ), a, b ) && ( fs_c || fs_s ) &&
                         ( gcl == 0 ? a : b ) > 0 )
                        s2_cgc_fine = gcl == 0 ? a : b;
                    if ( two( terra::s20_env( "S2_GEO_FPRE" ), a, b ) )
                        s2_geo_fpre = int( gcl == 0 ? a : b );
                    if ( two( terra::s20_env( "S2_GEO_FPOST" ), a, b ) )
                        s2_geo_fpost = int( gcl == 0 ? a : b );
                    util::logroot << "S2 geo gate: class " << ( gcl == 0 ? "thin" : "thick" ) << " -> fine cgc " << s2_cgc_fine
                                  << ", fine pre " << s2_geo_fpre << ", fine post " << s2_geo_fpost << std::endl;
                }
            }
            static const char* e_kab = terra::s20_env( "S2_KDLAT_ALLBC" ); // (search2 CLEAN-S s1) lateral-ratio rule for every BC set
            // (search2 CLEAN-S s2) S2_KDLAT_RAD=x: the all-BC extension only where the radial neighbour ratio < x
            static const char* e_kr = terra::s20_env( "S2_KDLAT_RAD" );
            const bool kab_rad_ok = !( e_kr && *e_kr ) || nrad < std::atof( e_kr );
            if ( e_kab && !fsfs_ )
                util::logroot << "S2 kdlat all-BC: radial ratio " << nrad << ( kab_rad_ok ? " -> rule applies" : " -> exact probing" ) << std::endl;
            if ( hs_t > 0 && ( fsfs_ || ( e_kab && std::atoi( e_kab ) > 0 && kab_rad_ok ) ) )
            {
                hs_kd_fast_override = nlat < hs_t ? 1 : -1;
                util::logroot << "HS kd probing: lateral ratio " << nlat << ( hs_kd_fast_override == 1 ? " < " : " >= " ) << hs_t
                              << " -> " << ( hs_kd_fast_override == 1 ? "interior-only (kd_fast 1)" : "configured" ) << std::endl;
            }
            // (search2 CLEAN-R r6) --stokes-s2-gates 1, gate B narrowed: radius ratio outside [0.45, 0.65] AND lateral
            // viscosity neighbour ratio > 2 (env S2_GATE_B_NLAT) -> fine line smoother; else plain Jacobi-Chebyshev
            if ( prm_.stokes_solver_parameters.s2_gates > 0 )
            {
                const double rr  = prm_.mesh_parameters.radius_min / prm_.mesh_parameters.radius_max;
                const char*  e_b = terra::s20_env( "S2_GATE_B_NLAT" );
                const double thB = e_b ? std::atof( e_b ) : 2.0;
                // (search2 CLEAN-S s9) S2_GATE_B_NLAT_MAX=x: line smoother only while lateral ratio <= x (default: no bound)
                static const char* e_bx = terra::s20_env( "S2_GATE_B_NLAT_MAX" );
                const double       thX  = ( e_bx && *e_bx ) ? std::atof( e_bx ) : 1e300;
                const bool   gB  = ( rr < 0.45 || rr > 0.65 ) && nlat > thB && nlat <= thX;
                s2_line_gate     = gB ? 1 : 0;
                util::logroot << "S2 gate B (narrowed): radius ratio " << rr << ", lateral neighbour ratio " << nlat << " (> " << thB
                              << ") -> fine line smoother " << ( gB ? "ON" : "off" ) << std::endl;
            }
            util::logroot << "HC eta max neighbour ratio " << std::max( nlat, nrad ) << " (lateral " << nlat << ", radial " << nrad
                          << "), criterion " << nb << std::endl;
            const auto& sp = prm_.stokes_solver_parameters;
            if ( sp.hc_auto_nbr > 0 && sp.hc_robust_gca_max_level >= 0 && sp.gca > 0 && !A_c_.empty() )
            {
                const bool on = nb > sp.hc_auto_nbr || ( sp.hc_auto_nbr_rad > 0 && nrad > sp.hc_auto_nbr_rad );
                // (GN, HC) --stokes-mono-kd-relative 1: robust GCA max level = fine mesh level - n (n = 1: all coarse levels)
                const int fine_mesh = prm_.mesh_parameters.refinement_level_mesh_min + num_levels_ - 1;
                const int G_rob     = sp.mono_kd_relative ? fine_mesh - sp.hc_robust_gca_max_level : sp.hc_robust_gca_max_level;
                int Gs = on ? G_rob : sp.gca_max_level;
                // (GN, GEN v4) free slip with a strong interior radial jump of the layer-mean viscosity (GC: J30E 14, J100E 31,
                // A/B/C 3.7-4.0): Galerkin levels up to fine - offset (J100E 120 -> 68 its with the double cycle)
                if ( sp.hc_lrr_gca > 0 && fsfs_ && gn_contrast_ > sp.hc_auto_contrast && gn_lrr_ > sp.hc_lrr_gca )
                {
                    Gs = std::max( Gs, fine_mesh - sp.hc_lrr_gca_offset );
                    util::logroot << "HC auto: layer-mean radial ratio " << gn_lrr_ << " > " << sp.hc_lrr_gca << " -> GCA max level >= "
                                  << fine_mesh - sp.hc_lrr_gca_offset << std::endl;
                }
                hc_switch_gca_( Gs );
            }
            // agent GC: third tier: extreme contrast -> Galerkin levels up to fine - offset (free slip / other BCs)
            if ( sp.hc_tier3_contrast > 0 && sp.gca > 0 && !A_c_.empty() && gn_contrast_ > sp.hc_tier3_contrast )
            {
                const int fine_lvl = num_levels_ - 1 + prm_.mesh_parameters.refinement_level_mesh_min;
                const int G        = fine_lvl - ( fsfs_ ? sp.hc_tier3_fs_offset : sp.hc_tier3_pl_offset );
                util::logroot << "HC tier3: contrast " << gn_contrast_ << " > " << sp.hc_tier3_contrast << " -> GCA max level "
                              << G << ( fsfs_ ? " (free slip)" : "" ) << std::endl;
                hc_switch_gca_( G );
            }
        }
        {
            // (search2 CLEAN-S s9) S2_GEO_GCA=off_thin,off_thick: Galerkin coarse operators up to level fine - off on thin
            // (radius ratio > 0.65) / thick (< 0.45) shells (0 = keep). Default off.
            static const char* e_gg = terra::s20_env( "S2_GEO_GCA" );
            const double       rr   = prm_.mesh_parameters.radius_min / prm_.mesh_parameters.radius_max;
            if ( e_gg && *e_gg && ( rr > 0.65 || rr < 0.45 ) && prm_.stokes_solver_parameters.gca > 0 && !A_c_.empty() )
            {
                char*     end = nullptr;
                const int ot  = int( std::strtol( e_gg, &end, 10 ) );
                const int ok  = ( end && *end == ',' ) ? int( std::strtol( end + 1, nullptr, 10 ) ) : ot;
                const int off = rr > 0.65 ? ot : ok;
                if ( off > 0 )
                {
                    const int fine_mesh = prm_.mesh_parameters.refinement_level_mesh_min + num_levels_ - 1;
                    util::logroot << "S2 geo GCA: radius ratio " << rr << " -> GCA max level " << fine_mesh - off << std::endl;
                    hc_switch_gca_( fine_mesh - off );
                }
            }
        }
        if ( ( mono_ || mono_lp_robust_ ) && prm_.stokes_solver_parameters.hc_auto_contrast > 0 )
        {
            const bool r = gn_contrast_ > prm_.stokes_solver_parameters.hc_auto_contrast;
            if ( mono_ )
                mono_->set_robust( r );
            if ( mono_lp_robust_ )
                mono_lp_robust_( r );
            gn_select_lp_precision_( r );
            if ( prm_.stokes_solver_parameters.hc_robust_coarse_space )
            {
                // (GN, GEN v2) not while the GCA switch has raised the Galerkin levels (weak zones / tier 3): the
                // correction then costs ~20 s per solve (W 1e3 Stotz 31 s -> 11 s without it) and gains nothing there
                const bool gca_raised = gca_max_eff_ > -1000 && gca_max_eff_ != prm_.stokes_solver_parameters.gca_max_level;
                hc_cs_on_             = r && !( gca_raised && fsfs_ ); // GC: plates T1 needs it under raised GCA (E23 plates)
                util::logroot << "HC auto: coarse space " << ( r ? "ON" : "off" ) << std::endl;
            }
            const double gate = prm_.stokes_solver_parameters.hc_lat_gate;
            if ( prm_.stokes_solver_parameters.hc_auto_theta > 0 || gate > 0 )
            {
                const double th = prm_.stokes_solver_parameters.hc_auto_theta;
                const bool   g  = ( th <= 0 || gn_contrast_ > th ) && ( gate <= 0 || gn_nlat_ > gate );
                if ( mono_ )
                    mono_->set_theta_levels_active( g );
                if ( mono_lp_theta_ )
                    mono_lp_theta_( g );
                util::logroot << "HC auto: kd theta levels " << ( g ? "ON" : "off" ) << std::endl;
            }
            util::logroot << "HC auto (eta update): contrast " << gn_contrast_ << " -> robust mode " << ( r ? "ON" : "off" ) << std::endl;
        }
    }

    /// Bring every viscosity-dependent part of the preconditioner in line with the current
    /// fine-level viscosity. Without this the coarse-level operators, the Jacobi diagonals and
    /// eigenvalue bounds of the Chebyshev smoothers and the Schur (inverse-viscosity pressure
    /// mass) preconditioner keep the radial viscosity profile of the constructor, however strongly
    /// the viscosity varies laterally.
    /// T10I / agent GC: GCA only on mesh levels <= --stokes-gca-max-level (absolute numbering).
    bool gca_on_level_( const int level ) const
    {
        const int gmax = gca_max_eff_ > -1000 ? gca_max_eff_ : prm_.stokes_solver_parameters.gca_max_level;
        const int L    = level + prm_.mesh_parameters.refinement_level_mesh_min;
        return L <= gmax && L >= prm_.stokes_solver_parameters.gc_gca_min_level;
    }

    /// (GN, HC) switch the Galerkin levels to mesh levels <= G (the next refresh assembles / bakes them; levels that
    /// leave GCA go back to the matrix-free operator).
    void hc_switch_gca_( const int G )
    {
        const int cur = gca_max_eff_ > -1000 ? gca_max_eff_ : prm_.stokes_solver_parameters.gca_max_level;
        if ( G == cur )
            return;
        const int lmin = prm_.mesh_parameters.refinement_level_mesh_min;
        const int gca  = prm_.stokes_solver_parameters.gca;
        for ( int level = 0; level < static_cast< int >( A_c_.size() ); ++level )
        {
            const int  gmin = prm_.stokes_solver_parameters.gc_gca_min_level;
            const bool was = level + lmin <= cur && level + lmin >= gmin, now = level + lmin <= G && level + lmin >= gmin;
            if ( was == now )
                continue;
            if ( now )
                A_c_[level].set_stored_matrix_mode(
                    gca == 2 ? linalg::OperatorStoredMatrixMode::Selective : linalg::OperatorStoredMatrixMode::Full, level,
                    GCAElements_.grid_data() );
            else
            {
                A_c_[level].set_stored_matrix_mode( linalg::OperatorStoredMatrixMode::Off, level, GCAElements_.grid_data() );
                A_c_[level].clear_baked();
            }
        }
        gca_max_eff_ = G;
        util::logroot << "HC auto: GCA max level " << cur << " -> " << G << std::endl;
    }
    /// GCA assembly top-down; agent GC: bake the boundary-treated hex matrices for the fast stored-matrix kernel
    /// (--stokes-gca-fast 1, default; Full storage only).
    void assemble_gca_()
    {
        util::Timer timer( "gca_assembly" );
        for ( int level = num_levels_ - 2; level >= 0; level-- )
        {
            if ( !gca_on_level_( level ) )
                continue;
            util::logroot << "Assembling GCA on level " << prm_.mesh_parameters.refinement_level_mesh_min + level
                          << std::endl;
            linalg::solvers::g_gc_gca_rfix = prm_.stokes_solver_parameters.gc_gca_rfix;
            linalg::solvers::TwoGridGCA< ScalarType, Viscous >(
                ( level == num_levels_ - 2 ) ? K_neumann_->block_11() : A_c_[level + 1],
                A_c_[level],
                level,
                GCAElements_.grid_data(),
                prm_.stokes_solver_parameters.gca_bc > 0,
                linalg::solvers::InterpolationMode::Constant,
                ( level == num_levels_ - 2 ) ? &K_->block_11() : &A_c_[level + 1] );
            if ( prm_.stokes_solver_parameters.gca == 1 && prm_.stokes_solver_parameters.gca_fast > 0 )
                A_c_[level].bake_stored_matrices();
        }
        Kokkos::fence();
    }

    /// agent HB: layer-mean (geometric) fine viscosity in 129 bins of the relative height, then the lowest eigenmode of
    /// the degree-1 toroidal 1D problem  -(eta r^4 w')' = lambda r^4 w  (w = angular velocity; Dirichlet w = 0 at a
    /// Dirichlet boundary, natural at a free-slip one). Profiles for the coarse-space kind 'c': r / r_max and r w / max.
    void hb_couette_profile_()
    {
        const int   NB  = 129;
        const auto  eh  = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), eta_[velocity_level_].grid_data() );
        const auto  rh  = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), coords_radii_[velocity_level_] );
        double      rmn = 1e300, rmx = -1e300;
        for ( size_t s = 0; s < rh.extent( 0 ); ++s )
            for ( size_t r = 0; r < rh.extent( 1 ); ++r )
            {
                rmn = std::min( rmn, double( rh( s, r ) ) );
                rmx = std::max( rmx, double( rh( s, r ) ) );
            }
        MPI_Allreduce( MPI_IN_PLACE, &rmn, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &rmx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        std::vector< double > sl( NB, 0.0 ), cnt( NB, 0.0 );
        for ( size_t s = 0; s < eh.extent( 0 ); ++s )
            for ( size_t x = 0; x < eh.extent( 1 ); ++x )
                for ( size_t y = 0; y < eh.extent( 2 ); ++y )
                    for ( size_t r = 0; r < eh.extent( 3 ); ++r )
                    {
                        const double f = ( double( rh( s, r ) ) - rmn ) / ( rmx - rmn );
                        const int    b = std::min( NB - 1, std::max( 0, int( std::lround( f * ( NB - 1 ) ) ) ) );
                        const double e = double( eh( s, x, y, r ) );
                        if ( e > 0 )
                        {
                            sl[b] += std::log( e );
                            cnt[b] += 1;
                        }
                    }
        MPI_Allreduce( MPI_IN_PLACE, sl.data(), NB, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, cnt.data(), NB, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        std::vector< double > le( NB, 0.0 );
        for ( int i = 0; i < NB; ++i )
            le[i] = cnt[i] > 0 ? sl[i] / cnt[i] : std::numeric_limits< double >::quiet_NaN();
        for ( int i = 0; i < NB; ++i ) // empty bins: nearest filled bin
            if ( !( le[i] == le[i] ) )
                for ( int d = 1; d < NB; ++d )
                {
                    if ( i - d >= 0 && le[i - d] == le[i - d] && cnt[i - d] > 0 ) { le[i] = le[i - d]; break; }
                    if ( i + d < NB && cnt[i + d] > 0 ) { le[i] = sl[i + d] / cnt[i + d]; break; }
                }
        const bool dir_cmb = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                             grid::shell::BoundaryConditionFlag::DIRICHLET;
        const bool dir_srf = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                             grid::shell::BoundaryConditionFlag::DIRICHLET;
        const double h = 1.0 / ( NB - 1 );
        std::vector< double > rr( NB ), m( NB ), ke( NB - 1 );
        for ( int i = 0; i < NB; ++i )
        {
            rr[i] = ( rmn + i * h * ( rmx - rmn ) ) / rmx;
            m[i]  = std::pow( rr[i], 4 ) * h * ( ( i == 0 || i == NB - 1 ) ? 0.5 : 1.0 );
        }
        for ( int e = 0; e < NB - 1; ++e )
        {
            const double rm = 0.5 * ( rr[e] + rr[e + 1] );
            ke[e]           = std::exp( 0.5 * ( le[e] + le[e + 1] ) ) * std::pow( rm, 4 ) / h;
        }
        // inverse iteration K w = M w_old (tridiagonal, Dirichlet rows fixed to 0)
        std::vector< double > w( NB, 1.0 ), a( NB ), bb( NB ), c( NB ), rhs( NB );
        for ( int it = 0; it < 200; ++it )
        {
            for ( int i = 0; i < NB; ++i )
            {
                a[i]   = i > 0 ? -ke[i - 1] : 0;
                c[i]   = i < NB - 1 ? -ke[i] : 0;
                bb[i]  = ( i > 0 ? ke[i - 1] : 0 ) + ( i < NB - 1 ? ke[i] : 0 ) + 1e-14 * m[i];
                rhs[i] = m[i] * w[i];
            }
            if ( dir_cmb ) { a[0] = 0; c[0] = 0; bb[0] = 1; rhs[0] = 0; a[1] = 0; }
            if ( dir_srf ) { a[NB - 1] = 0; c[NB - 1] = 0; bb[NB - 1] = 1; rhs[NB - 1] = 0; c[NB - 2] = 0; }
            for ( int i = 1; i < NB; ++i ) // Thomas
            {
                const double q = a[i] / bb[i - 1];
                bb[i] -= q * c[i - 1];
                rhs[i] -= q * rhs[i - 1];
            }
            w[NB - 1] = rhs[NB - 1] / bb[NB - 1];
            for ( int i = NB - 2; i >= 0; --i )
                w[i] = ( rhs[i] - c[i] * w[i + 1] ) / bb[i];
            double nm = 0;
            for ( int i = 0; i < NB; ++i )
                nm = std::max( nm, std::abs( w[i] ) );
            for ( int i = 0; i < NB; ++i )
                w[i] /= nm;
        }
        auto& P = coarse_space_detail::g_hb_profile;
        P[0].assign( NB, 0.0 );
        P[1].assign( NB, 0.0 );
        double mx = 0;
        for ( int i = 0; i < NB; ++i )
        {
            P[0][i] = rr[i];
            P[1][i] = rr[i] * w[i];
            mx      = std::max( mx, std::abs( P[1][i] ) );
        }
        for ( int i = 0; i < NB; ++i )
            P[1][i] /= ( mx > 0 ? mx : 1.0 );
        std::ostringstream os;
        for ( int i = 0; i < NB; i += 16 )
            os << " f" << i * h << ":" << P[1][i] << "(log10eta " << le[i] / std::log( 10.0 ) << ")";
        util::logroot << "HB couette profile (cmb " << ( dir_cmb ? "Dirichlet" : "free" ) << ", surface "
                      << ( dir_srf ? "Dirichlet" : "free" ) << "):" << os.str() << std::endl;
    }

    void refresh_preconditioner_viscosity()
    {
        util::Timer timer( "preconditioner_viscosity_refresh" );
        // 1. Coarse-level viscosity: full-weighting arithmetic mean over the 27 fine neighbours
        //    (inside the subdomain), level by level. --stokes-coarse-viscosity-mean 1 = geometric (weighted mean
        //    of log eta), 2 = harmonic (weighted mean of 1/eta).
        const auto& spv     = prm_.stokes_solver_parameters;
        const bool  geo_on  = spv.hc_auto_geo > 0 && gn_contrast_ > spv.hc_auto_geo;
        bool        cx_gate = spv.s2_stiff_gate > 0 && fsfs_ && cx_stiff_frac_ > spv.s2_stiff_gate;
        // s20 S2_GATE_LOW=fmin,rmax: the stiff gate also fires for fmin < stiff fraction <= s2_stiff_gate when the
        // max viscosity ratio (eta / layer geo-mean) < rmax (moderate-contrast thin stiff structures, e.g. slabs)
        if ( const char* gl = terra::s20_env( "S2_GATE_LOW" ); gl && !cx_gate && spv.s2_stiff_gate > 0 && fsfs_ )
        {
            double fmin = 0, rmax = 0;
            if ( std::sscanf( gl, "%lf,%lf", &fmin, &rmax ) == 2 && cx_stiff_frac_ > fmin && cx_maxratio_ < rmax )
            {
                cx_gate = true;
                util::logroot << "S20 low gate: stiff fraction " << cx_stiff_frac_ << " > " << fmin << ", max ratio " << cx_maxratio_
                              << " < " << rmax << " -> stiff gate on" << std::endl;
            }
        }
        const int mean_kind = cx_gate ? ( terra::s20_env( "S2_CX_MEAN" ) ? std::atoi( terra::s20_env( "S2_CX_MEAN" ) ) : 0 ) : ( geo_on ? spv.hc_robust_coarse_mean : spv.coarse_viscosity_mean );
        if ( spv.s2_stiff_gate > 0 )
            util::logroot << "CX gate: free slip " << fsfs_ << ", stiff fraction " << cx_stiff_frac_ << ( cx_gate ? " > " : " <= " )
                          << spv.s2_stiff_gate << " -> coarse viscosity mean " << mean_kind << std::endl;
        const double rh_ratio = spv.coarse_visc_radial_harmonic;
        if ( spv.hc_auto_geo > 0 )
            util::logroot << "HC auto: contrast " << gn_contrast_ << " -> coarse viscosity mean " << mean_kind << std::endl;
        // search2 CLEAN-R (cr2): S2_CVM_GEO_MAX_LEVEL L: the geometric mean only on coarse levels <= L (arithmetic
        // above); S2_CVM_GEO_W w in (0,1): log-blend exp(w log geo + (1-w) log arith). Both default off.
        const char* e_gml = terra::s20_env( "S2_CVM_GEO_MAX_LEVEL" );
        const char* e_gw  = terra::s20_env( "S2_CVM_GEO_W" );
        const int    geo_max_level = e_gml ? std::atoi( e_gml ) : 1000;
        const double geo_w         = e_gw ? std::atof( e_gw ) : 1.0;
        // search2 CLEAN-H (ch1): S2_CVM_GEO_CAP c > 0: geometric coarse viscosity bounded below by arithmetic / c per
        // coarse node (the arithmetic mean bounds the effective stiffness from above; a geometric mean far below it
        // makes the rediscretised coarse operator too soft and the coarse correction overshoots). Default off.
        const char*  e_gcap  = terra::s20_env( "S2_CVM_GEO_CAP" );
        const double geo_cap = e_gcap ? std::atof( e_gcap ) : 0.0;
        if ( mean_kind == 1 && geo_cap > 0 )
            util::logroot << "S2 coarse viscosity: geometric mean capped at arithmetic / " << geo_cap << std::endl;
        if ( mean_kind == 1 && ( e_gml || e_gw ) )
            util::logroot << "S2 coarse viscosity: geometric on levels <= " << geo_max_level << ", log-blend weight " << geo_w
                          << std::endl;
        // search2 CLEAN-H (ch3): S2_CVM_LEVELS=k0,k1,..: mean kind per coarse viscosity level index (0 arithmetic,
        // 1 geometric, 2 harmonic; -1 or missing entries keep the rule above). Default off.
        std::vector< int > cvm_lv;
        if ( const char* e_cl = terra::s20_env( "S2_CVM_LEVELS" ) )
        {
            std::string       sl( e_cl );
            std::stringstream ss( sl );
            std::string       tok;
            while ( std::getline( ss, tok, ',' ) )
                cvm_lv.push_back( std::atoi( tok.c_str() ) );
        }
        for ( int level = num_levels_ - 2; level >= 0; level-- )
        {
            if ( domains_[level]->comm() == MPI_COMM_NULL )
                continue;
            const int    mk_rule = ( mean_kind == 1 && level > geo_max_level ) ? 0 : mean_kind;
            const int    mk_lev  = ( level < static_cast< int >( cvm_lv.size() ) && cvm_lv[level] >= 0 ) ? cvm_lv[level] : mk_rule;
            if ( !cvm_lv.empty() )
                util::logroot << "S2 coarse viscosity level " << level << ": mean kind " << mk_lev << std::endl;
            const int    npass  = ( mk_lev == 1 && ( geo_w < 1.0 || geo_cap > 0 ) ) ? 2 : 1;
            const double gcap   = geo_cap;
            const double gw     = geo_w;
            auto fine   = eta_[level + 1].grid_data();
            auto coarse = eta_[level].grid_data();
            if ( fine.extent( 0 ) != coarse.extent( 0 ) || fine.extent( 1 ) != 2 * ( coarse.extent( 1 ) - 1 ) + 1 ||
                 fine.extent( 2 ) != 2 * ( coarse.extent( 2 ) - 1 ) + 1 ||
                 fine.extent( 3 ) != 2 * ( coarse.extent( 3 ) - 1 ) + 1 )
            {
                Kokkos::abort( "refresh_preconditioner_viscosity: levels are not nested per subdomain "
                               "(not supported with MG agglomeration)." );
            }
            Kokkos::parallel_for(
                "eta_coarsening",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 },
                    { static_cast< long >( coarse.extent( 0 ) ),
                      static_cast< long >( coarse.extent( 1 ) ),
                      static_cast< long >( coarse.extent( 2 ) ),
                      static_cast< long >( coarse.extent( 3 ) ) } ),
                KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                    const long nx = fine.extent( 1 ), ny = fine.extent( 2 ), nr = fine.extent( 3 );
                    double pval[2] = { 0, 0 };
                    for ( int pass = 0; pass < npass; ++pass )
                    {
                    const int mean_kind = pass == 0 ? mk_lev : 0;
                    // agent GC (GEN): lateral mean (mean_kind) per radial fine layer dr, then the radial combination:
                    // same kind, or harmonic if the layer means differ by more than rh_ratio (radial jump: the
                    // series/harmonic mean keeps the stiff side from smearing into the weak one).
                    double lm[3] = { 0, 0, 0 }, lw[3] = { 0, 0, 0 };
                    for ( long dx = -1; dx <= 1; dx++ )
                        for ( long dy = -1; dy <= 1; dy++ )
                            for ( long dr = -1; dr <= 1; dr++ )
                            {
                                const long fx = 2 * x + dx, fy = 2 * y + dy, fr = 2 * r + dr;
                                if ( fx < 0 || fy < 0 || fr < 0 || fx >= nx || fy >= ny || fr >= nr )
                                    continue;
                                const double w = ( dx == 0 ? 1.0 : 0.5 ) * ( dy == 0 ? 1.0 : 0.5 );
                                const double e = fine( s, fx, fy, fr );
                                lm[dr + 1] += w * ( mean_kind == 1 ? Kokkos::log( e ) : mean_kind == 2 ? 1.0 / e : e );
                                lw[dr + 1] += w;
                            }
                    double lmin = 1e300, lmax = 0, lv[3];
                    for ( int k = 0; k < 3; k++ )
                        if ( lw[k] > 0 )
                        {
                            const double m = lm[k] / lw[k];
                            lv[k]          = mean_kind == 1 ? Kokkos::exp( m ) : mean_kind == 2 ? 1.0 / m : m;
                            lmin           = lv[k] < lmin ? lv[k] : lmin;
                            lmax           = lv[k] > lmax ? lv[k] : lmax;
                        }
                    const bool harm = rh_ratio > 0 && lmax > rh_ratio * lmin;
                    double     sum = 0, wsum = 0;
                    for ( int k = 0; k < 3; k++ )
                        if ( lw[k] > 0 )
                        {
                            const double w = ( k == 1 ? 1.0 : 0.5 ) * lw[k];
                            sum += w * ( harm ? 1.0 / lv[k] : ( mean_kind == 1 ? Kokkos::log( lv[k] ) : mean_kind == 2 ? 1.0 / lv[k] : lv[k] ) );
                            wsum += w;
                        }
                    const double mval     = sum / wsum;
                    pval[pass] =
                        harm ? 1.0 / mval : ( mean_kind == 1 ? Kokkos::exp( mval ) : mean_kind == 2 ? 1.0 / mval : mval );
                    }
                    double cv = npass == 2 ? Kokkos::exp( gw * Kokkos::log( pval[0] ) + ( 1.0 - gw ) * Kokkos::log( pval[1] ) )
                                           : pval[0];
                    if ( npass == 2 && gcap > 0 && cv < pval[1] / gcap )
                        cv = pval[1] / gcap;
                    coarse( s, x, y, r ) = cv;
                } );
        }
        Kokkos::fence();
        // 1b. agent GC: cell-local (Q0) coarse viscosity for the coarse viscous operators.
        if ( prm_.stokes_solver_parameters.coarse_visc_q0 > 0 )
        {
            util::Timer timer_q0( "coarse_visc_q0" );
            build_q0_viscosity(
                eta_[velocity_level_], coords_radii_, velocity_level_, prm_.stokes_solver_parameters.coarse_visc_q0, q0_visc_ );
            for ( int level = 0; level < static_cast< int >( A_c_.size() ) && level < velocity_level_; ++level )
                if ( level + prm_.mesh_parameters.refinement_level_mesh_min <=
                     prm_.stokes_solver_parameters.coarse_visc_q0_max_level )
                    A_c_[level].set_q0_coefficient_field( q0_visc_[level] );
        }
        // 2. Galerkin coarse operators, if used (agent GC: also without prec_11_, the mono cycles use A_c_).
        if ( prm_.stokes_solver_parameters.gca > 0 && !A_c_.empty() )
            assemble_gca_();
        if ( prec_11_ )
        {
            // 3. Jacobi diagonals of the smoothers (the smoothers share these views).
            for ( int level = 0; level < num_levels_; level++ )
            {
                if ( domains_[level]->comm() == MPI_COMM_NULL )
                    continue;
                linalg::VectorW1Vec< ScalarType > tmp(
                    "inverse_diagonal_tmp" + std::to_string( level ), *domains_[level], ownership_mask_[level] );
                linalg::assign( tmp, ScalarType( 1 ) );
                auto& A_lvl = ( level == num_levels_ - 1 ) ? K_->block_11() : A_c_[level];
                A_lvl.set_diagonal( true );
                linalg::apply( A_lvl, tmp, inverse_diagonals_[level] );
                A_lvl.set_diagonal( false );
                linalg::invert_entries( inverse_diagonals_[level] );
            }
            // search2 CLEAN-H m19 S2_LVDIAG: per level coarse viscosity and velocity diagonal range.
            if ( aonly_env_( "S2_LVDIAG", 0 ) > 0 )
                for ( int level = 0; level < num_levels_; level++ )
                {
                    if ( domains_[level]->comm() == MPI_COMM_NULL )
                        continue;
                    logroot << "S2_LVDIAG level " << level << " eta [" << double( linalg::min_entry( eta_[level] ) ) << ", "
                            << double( linalg::max_entry( eta_[level] ) ) << "] nonfinite " << linalg::has_nan_or_inf( eta_[level] )
                            << " invdiag nonfinite "
                            << linalg::has_nan_or_inf( inverse_diagonals_[level] ) << std::endl;
                }
            // 4. Chebyshev eigenvalue bounds are re-estimated in the next solve.
            prec_11_->refresh_smoother_eigenvalue_estimates();
            if ( prec_11_inner_ )
                prec_11_inner_->refresh_smoother_eigenvalue_estimates();
        }
        // 5. Schur preconditioner: lumped inverse-viscosity pressure mass (the preconditioner
        //    holds the inverse in lumped_diagonal_pmass_).
        assign( k_pm_, eta_[pressure_level_] );
        linalg::invert_entries( k_pm_ );
        apply_schur_mass_mode_weight();
        {
            linalg::VectorW1Scalar< ScalarType > tmp(
                "lumped_pmass_tmp", *domains_[pressure_level_], ownership_mask_[pressure_level_] );
            linalg::assign( tmp, ScalarType( 1 ) );
            linalg::apply( *pmass_, tmp, lumped_diagonal_pmass_ );
            schur_mass_from_fine( lumped_diagonal_pmass_ );
            apply_schur_mass_mode_diagonal();
            linalg::invert_entries( lumped_diagonal_pmass_ );
        }
        inv_lumped_pmass_->reset_laplacian_weight();
        inv_lumped_pmass_->reset_chebyshev_estimate();
        //    Weighted BFBT: weights, diagonal K preconditioners and K V-cycles from the new viscosity.
        rebuild_bfbt_scaling();
        // 6. The velocity deflation space is rebuilt in the next preconditioner call.
        if ( prm_.stokes_solver_parameters.coarse_space_kinds.find( 'c' ) != std::string::npos )
            hb_couette_profile_();
        ++viscosity_epoch_;
        // 7. Monolithic multigrid: its 1/eta pressure masses and smoother bounds.
        if ( ( mono_ || mono_lp_robust_ ) && prm_.stokes_solver_parameters.hc_auto_contrast > 0 )
            {
                const bool r = gn_contrast_ > prm_.stokes_solver_parameters.hc_auto_contrast;
                if ( mono_ )
                    mono_->set_robust( r );
                if ( mono_lp_robust_ )
                    mono_lp_robust_( r );
                gn_select_lp_precision_( r );
                util::logroot << "HC auto: contrast " << gn_contrast_ << " threshold " << prm_.stokes_solver_parameters.hc_auto_contrast
                              << " -> robust mode " << ( r ? "ON" : "off" ) << std::endl;
            }
        if ( mono_ )
            mono_->refresh_viscosity();
        if ( mono_lp_refresh_ )
            mono_lp_refresh_( eta_ );
        if ( lowprec_ )
            lowprec_->refresh_viscosity( eta_ );
        cx2_setup_( cx_gate );
    }

    /// Change the stopping criteria of the outer FGMRES for subsequent solve() calls.
    void set_krylov_stopping_criteria(
        const ScalarType relative_tolerance,
        const ScalarType absolute_tolerance,
        const int        max_iterations )
    {
        if ( use_float_basis_ )
            stokes_fgmres_float_->set_stopping_criteria( relative_tolerance, absolute_tolerance, max_iterations );
        else
            stokes_fgmres_double_->set_stopping_criteria( relative_tolerance, absolute_tolerance, max_iterations );
    }

    /// One row of the outer FGMRES residual history.
    struct ResidualEntry
    {
        int    iteration;
        double relative_residual;
        double absolute_residual;
    };

    /// Residual history of the most recent solve() (iteration 0 = initial residual).
    const std::vector< ResidualEntry >& last_residual_history() const { return last_residual_history_; }

    /// Set the lagged velocity that enters the compressible (TALA) mass-equation right-hand side of the
    /// next solve_tala_or_incompressible() call (by default that is the current content of solution()).
    void set_lagged_velocity( const linalg::VectorW1Vec< ScalarType, 3 >& u_lagged )
    {
        linalg::assign( stok_vecs_["u_prev"].block_1(), u_lagged );
        lagged_velocity_set_ = true;
    }

    /// Euclidean norm of the right-hand side assembled by the most recent solve().
    ScalarType rhs_norm() { return linalg::norm_2( stok_vecs_["f"] ); }

    /// Euclidean norm of f - K u, with f from the most recent solve() and u the current content of solution().
    ScalarType residual_norm()
    {
        linalg::apply( *K_, stok_vecs_["u"], triangular_prec_tmp_ );
        linalg::lincomb( triangular_prec_tmp_, { 1.0, -1.0 }, { stok_vecs_["f"], triangular_prec_tmp_ } );
        return linalg::norm_2( triangular_prec_tmp_ );
    }

    /// Search-infrastructure report (outside any timed region): plain and diagonally weighted relative residual of the
    /// current solution, double precision on the outer vectors, one residual evaluation. Weighted norm:
    /// sqrt(r_u^T D_A^-1 r_u + r_p^T M_{1/eta}^-1 r_p), relative to the same norm of f.
    void print_weighted_residual()
    {
        const double nf = rhs_norm();
        const double nr = residual_norm(); // triangular_prec_tmp_ = f - K u
        auto&        r  = triangular_prec_tmp_;
        const int    vl = velocity_level_, pl = pressure_level_;
        auto vm = []( const auto& g ) { auto h = grid::create_mirror( g ); grid::deep_copy( h, g ); return h; };
        auto hru = vm( r.block_1().grid_data() );
        auto hfu = vm( stok_vecs_["f"].block_1().grid_data() );
        auto hdu = vm( inverse_diagonals_[vl].grid_data() );
        auto hrp = vm( r.block_2().grid_data() );
        auto hfp = vm( stok_vecs_["f"].block_2().grid_data() );
        auto hmp = vm( lumped_diagonal_pmass_.grid_data() );
        auto hov = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[vl] );
        auto hop = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[pl] );
        double b[4] = { 0, 0, 0, 0 }; // r_u, f_u, r_p, f_p (weighted squares)
        for ( size_t s = 0; s < hru.extent( 0 ); ++s )
            for ( size_t x = 0; x < hru.extent( 1 ); ++x )
                for ( size_t y = 0; y < hru.extent( 2 ); ++y )
                    for ( size_t k = 0; k < hru.extent( 3 ); ++k )
                    {
                        if ( !util::has_flag( hov( s, x, y, k ), grid::NodeOwnershipFlag::OWNED ) )
                            continue;
                        for ( int i = 0; i < 3; ++i )
                        {
                            const double d = std::abs( double( hdu( s, x, y, k, i ) ) );
                            b[0] += double( hru( s, x, y, k, i ) ) * double( hru( s, x, y, k, i ) ) * d;
                            b[1] += double( hfu( s, x, y, k, i ) ) * double( hfu( s, x, y, k, i ) ) * d;
                        }
                    }
        for ( size_t s = 0; s < hrp.extent( 0 ); ++s )
            for ( size_t x = 0; x < hrp.extent( 1 ); ++x )
                for ( size_t y = 0; y < hrp.extent( 2 ); ++y )
                    for ( size_t k = 0; k < hrp.extent( 3 ); ++k )
                    {
                        if ( !util::has_flag( hop( s, x, y, k ), grid::NodeOwnershipFlag::OWNED ) )
                            continue;
                        const double m = std::abs( double( hmp( s, x, y, k ) ) );
                        b[2] += double( hrp( s, x, y, k ) ) * double( hrp( s, x, y, k ) ) * m;
                        b[3] += double( hfp( s, x, y, k ) ) * double( hfp( s, x, y, k ) ) * m;
                    }
        MPI_Allreduce( MPI_IN_PLACE, b, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        logroot << "[wres] rel_plain=" << nr / nf << " rel_w=" << std::sqrt( ( b[0] + b[2] ) / ( b[1] + b[3] ) )
                << " rel_w_u=" << std::sqrt( b[0] / b[1] ) << " rel_w_p=" << std::sqrt( b[2] / b[3] ) << std::endl;
    }

    /// Diagnostics of the residual f - K u of the current solution (stokes_snapshot --sweep-diagnose): its
    /// components along the rigid rotations and the constant pressure, its distribution over CMB / surface /
    /// subdomain-boundary / interior nodes, and (fs/fs) how null the nodal rotations are for the operator.
    void diagnose_residual()
    {
        using linalg::dot;
        using linalg::norm_2;
        const double nf = rhs_norm();
        const double nr = residual_norm(); // triangular_prec_tmp_ = f - K u
        auto&        r  = triangular_prec_tmp_;
        logroot << "[diag] |f| " << nf << ", |r| " << nr << " (" << nr / nf << " |f|), |r_u| " << norm_2( r.block_1() )
                << ", |r_p| " << norm_2( r.block_2() ) << std::endl;
        {
            // Round-off of K u: repeat the residual (atomic scatter, different summation order) and compare.
            linalg::VectorW1IsoW2W1< ScalarType > r1(
                "diag_r1", *domains_[velocity_level_], *domains_[pressure_level_], ownership_mask_[velocity_level_],
                ownership_mask_[pressure_level_] );
            linalg::assign( r1, r );
            double dmax = 0.0;
            for ( int rep = 0; rep < 5; ++rep )
            {
                residual_norm();
                linalg::lincomb( r1, { 1.0, -1.0 }, { r1, r } );
                dmax = std::max( dmax, double( norm_2( r1 ) ) );
                linalg::assign( r1, r );
            }
            linalg::apply( *K_, stok_vecs_["u"], r1 );
            logroot << "[diag] round-off: max |r_i - r_j| over 5 repeats " << dmax << ", |K u| " << norm_2( r1 )
                    << ", |K u| * 1e-16 " << 1e-16 * double( norm_2( r1 ) ) << std::endl;
            residual_norm();
        }
        {
            linalg::VectorW1Scalar< ScalarType > ones(
                "diag_ones", *domains_[pressure_level_], ownership_mask_[pressure_level_] );
            linalg::assign( ones, ScalarType( 1 ) );
            const double c = dot( r.block_2(), ones ) / std::sqrt( double( dot( ones, ones ) ) );
            const double cf = dot( stok_vecs_["f"].block_2(), ones ) / std::sqrt( double( dot( ones, ones ) ) );
            logroot << "[diag] constant-pressure component: of r_p " << c << ", of g " << cf << std::endl;
        }
        if ( rotations_ )
        {
            double ar[3], af[3], ss = 0.0;
            for ( int k = 0; k < 3; ++k )
            {
                ar[k] = dot( rotations_->mode( k ), r.block_1() );
                af[k] = dot( rotations_->mode( k ), stok_vecs_["f"].block_1() );
                ss += ar[k] * ar[k];
            }
            logroot << "[diag] rotation components of r_u: " << ar[0] << " " << ar[1] << " " << ar[2]
                    << " (norm " << std::sqrt( ss ) << "); of f_u (after projection): " << af[0] << " " << af[1]
                    << " " << af[2] << std::endl;
            // Null-space test with the penalty off: |A m_k| for unit m_k, |B m_k|; scale |A u|/|u|.
            const ScalarType eps = prm_.stokes_solver_parameters.penalty_epsilon;
            K_->block_11().set_penalty_epsilon( 0 );
            linalg::VectorW1Vec< ScalarType > Am( "diag_Am", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
            linalg::VectorW1Scalar< ScalarType > Bm(
                "diag_Bm", *domains_[pressure_level_], ownership_mask_[pressure_level_] );
            for ( int k = 0; k < 3; ++k )
            {
                linalg::apply( K_->block_11(), rotations_->mode( k ), Am );
                linalg::apply( K_->block_21(), rotations_->mode( k ), Bm );
                double c[3];
                for ( int j = 0; j < 3; ++j )
                    c[j] = dot( rotations_->mode( j ), Am );
                logroot << "[diag] mode " << k << ": |A m| " << norm_2( Am ) << ", m.A m " << c[k] << ", m_j.A m "
                        << c[0] << " " << c[1] << " " << c[2] << ", |B m| " << norm_2( Bm ) << std::endl;
            }
            const double nu = norm_2( stok_vecs_["u"].block_1() );
            linalg::apply( K_->block_11(), stok_vecs_["u"].block_1(), Am );
            logroot << "[diag] scale: |A u|/|u| " << norm_2( Am ) / nu << " (|u| " << nu << ")" << std::endl;
            K_->block_11().set_penalty_epsilon( eps );
        }
        // Where is |r_u|^2? owned nodes: CMB, surface, other subdomain-boundary nodes, interior.
        {
            const auto rg = r.block_1().grid_data();
            const auto bm = boundary_mask_[velocity_level_];
            const auto om = ownership_mask_[velocity_level_];
            const auto nS = freeslip_normals_surface_;
            const auto nC = freeslip_normals_cmb_;
            const int  nx = rg.extent( 1 ), ny = rg.extent( 2 ), nrad = rg.extent( 3 );
            double     sums[6] = { 0, 0, 0, 0, 0, 0 };
            Kokkos::parallel_reduce(
                "diag_residual_split",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { long( rg.extent( 0 ) ), long( nx ), long( ny ), long( nrad ) } ),
                KOKKOS_LAMBDA(
                    int s, int x, int y, int k, double& a, double& an, double& b, double& bn, double& c, double& d ) {
                    if ( !util::has_flag( om( s, x, y, k ), grid::NodeOwnershipFlag::OWNED ) )
                        return;
                    const double v0 = rg( s, x, y, k, 0 ), v1 = rg( s, x, y, k, 1 ), v2 = rg( s, x, y, k, 2 );
                    const double v  = v0 * v0 + v1 * v1 + v2 * v2;
                    const auto   f  = bm( s, x, y, k );
                    const bool   cm = util::has_flag( f, grid::shell::ShellBoundaryFlag::CMB );
                    const bool   sf = util::has_flag( f, grid::shell::ShellBoundaryFlag::SURFACE );
                    if ( cm || sf )
                    {
                        double n0 = cm ? nC( s, x, y, 0 ) : nS( s, x, y, 0 ), n1 = cm ? nC( s, x, y, 1 ) : nS( s, x, y, 1 ),
                               n2 = cm ? nC( s, x, y, 2 ) : nS( s, x, y, 2 );
                        const double nn = n0 * n0 + n1 * n1 + n2 * n2;
                        const double rn = ( v0 * n0 + v1 * n1 + v2 * n2 );
                        const double vn = rn * rn / nn;
                        if ( cm )
                        {
                            a += v;
                            an += vn;
                        }
                        else
                        {
                            b += v;
                            bn += vn;
                        }
                    }
                    else if ( x == 0 || y == 0 || x == nx - 1 || y == ny - 1 || k == 0 || k == nrad - 1 )
                        c += v;
                    else
                        d += v;
                },
                Kokkos::Sum< double >( sums[0] ),
                Kokkos::Sum< double >( sums[1] ),
                Kokkos::Sum< double >( sums[2] ),
                Kokkos::Sum< double >( sums[3] ),
                Kokkos::Sum< double >( sums[4] ),
                Kokkos::Sum< double >( sums[5] ) );
            MPI_Allreduce( MPI_IN_PLACE, sums, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            logroot << "[diag] |r_u| by location: CMB " << std::sqrt( sums[0] ) << " (normal " << std::sqrt( sums[1] )
                    << "), surface " << std::sqrt( sums[2] ) << " (normal " << std::sqrt( sums[3] )
                    << "), subdomain boundary " << std::sqrt( sums[4] ) << ", interior " << std::sqrt( sums[5] )
                    << std::endl;
        }
    }

    /// agent SC (analytic assess problem): solve K u = (M f, 0) for a given nodal body force f with
    /// homogeneous velocity boundary conditions (no-slip: u = 0, free-slip: u.n = 0). Incompressible.
    void solve_with_body_force( const linalg::VectorW1Vec< ScalarType, 3 >& force, bool log_convergence )
    {
        util::Timer timer_stokes( "stokes" );
        linalg::apply( *M_, force, stok_vecs_["f"].block_1() );
        linalg::assign( stok_vecs_["f"].block_2(), ScalarType( 0 ) );
        assemble_dirichlet_BCs( std::nullopt );
        project_out_pressure_average( stok_vecs_["f"].block_2() );
        solve_common( log_convergence );
    }

    /// Solve  K · u = f(T_for_buoyancy, rho, alpha) using the ALA/TALA buoyancy formulation:
    /// f_u = Ra * rho_bar(r) * alpha_bar(r) * dT * r^
    /// Solve uses the configured FGMRES + MG/Schur preconditioner.
    /// When `log_convergence` is true, the per-step Stokes and coarse-grid PCG tables are printed;
    /// in either case the table is cleared at the end of the call.
    void solve_tala_or_incompressible(
        const linalg::VectorW1Scalar< ScalarType >&                   T_for_buoyancy,
        const grid::Grid2DDataScalar< ScalarType >&                   rho_profile,
        const grid::Grid2DDataScalar< ScalarType >&                   alpha_profile,
        const std::optional< linalg::VectorW1IsoW2W1< ScalarType > >& u_dirichlet,
        bool                                                          compressible,
        bool                                                          log_convergence )
    {
        util::Timer timer_stokes( "stokes" );

        if ( compressible )
        {
            util::logroot << "Setting up Stokes rhs (TALA) ..." << std::endl;

            // Assign u from the last timestep / picard iteration to u_prev.
            // Only needed for compressible (frozen-velocity) case...
            // (unless set_lagged_velocity() provided it for this solve).
            if ( !lagged_velocity_set_ )
                linalg::assign( stok_vecs_["u_prev"], stok_vecs_["u"] );
            lagged_velocity_set_ = false;
        }
        else
            util::logroot << "Setting up Stokes rhs (incompressible) ..." << std::endl;

        // Momentum equation rhs
        Kokkos::parallel_for(
            "Stokes rhs interpolation",
            grid::shell::local_domain_md_range_policy_nodes( *domains_[velocity_level_] ),
            BuoyancyForceAssembly(
                coords_shell_[velocity_level_],
                coords_radii_[velocity_level_],
                triangular_prec_tmp_.block_1().grid_data(),
                T_for_buoyancy.grid_data(),
                rho_profile,
                alpha_profile,
                prm_.physics_parameters.rayleigh_number / prm_.physics_parameters.peclet_number ) );

        linalg::apply( *M_, triangular_prec_tmp_.block_1(), stok_vecs_["f"].block_1() );

        // Mass equation rhs
        // Apply TALA RHS to mass equation if needed...
        if ( compressible )
        {
            using MassRHS =
                fe::wedge::linearforms::shell::InvRhoGradRhoDotU< ScalarType, grid::Grid2DDataScalar< ScalarType > >;

            MassRHS mass_rhs(
                *domains_[pressure_level_],
                *domains_[velocity_level_],
                coords_shell_[pressure_level_],
                coords_shell_[velocity_level_],
                coords_radii_[pressure_level_],
                coords_radii_[velocity_level_],
                rho_profile,
                stok_vecs_["u_prev"].block_1() );

            linalg::apply( mass_rhs, stok_vecs_["f"].block_2() );
        }

        if ( compressible )
            inv_lumped_pmass_->calibrate_laplacian_weight( stok_vecs_["f"].block_2() );
        assemble_dirichlet_BCs( u_dirichlet );

        // Project out pressure average
        project_out_pressure_average( stok_vecs_["f"].block_2() );

        solve_common( log_convergence );
    }

    /// Solve K · u = f(rho, drho_dt) using the PDA buoyancy formulation:
    /// f_u = Ra * rho * r^.
    /// 'rho' must be the full 3-D density field.
    void solve_pda(
        const linalg::VectorW1Scalar< ScalarType >&                   rho,
        const linalg::VectorW1Scalar< ScalarType >&                   drho_dt,
        const grid::Grid2DDataScalar< ScalarType >&                   rho_ref,
        const std::optional< linalg::VectorW1IsoW2W1< ScalarType > >& u_dirichlet,
        bool                                                          log_convergence )
    {
        util::Timer timer_stokes( "stokes" );

        util::logroot << "Setting up Stokes rhs (PDA) ..." << std::endl;

        // Assign u from the last timestep / picard iteration to u_prev.
        linalg::assign( stok_vecs_["u_prev"], stok_vecs_["u"] );

        // Momentum equation rhs
        Kokkos::parallel_for(
            "Stokes rhs interpolation (PDA)",
            grid::shell::local_domain_md_range_policy_nodes( *domains_[velocity_level_] ),
            BuoyancyForceAssemblyPDA(
                coords_shell_[velocity_level_],
                coords_radii_[velocity_level_],
                triangular_prec_tmp_.block_1().grid_data(),
                rho.grid_data(),
                rho_ref,
                prm_.physics_parameters.pda_parameters.rayleigh_number_pda / prm_.physics_parameters.peclet_number ) );

        linalg::apply( *M_, triangular_prec_tmp_.block_1(), stok_vecs_["f"].block_1() );

        // Mass equation rhs
        // Apply both PDA rhs terms to mass equation ... PDA is compressible by default.
        using MassRHSGradRho =
            fe::wedge::linearforms::shell::InvRhoGradRhoDotU< ScalarType, linalg::VectorW1Scalar< ScalarType > >;

        MassRHSGradRho mass_rhs_1(
            *domains_[pressure_level_],
            *domains_[velocity_level_],
            coords_shell_[pressure_level_],
            coords_shell_[velocity_level_],
            coords_radii_[pressure_level_],
            coords_radii_[velocity_level_],
            rho,
            stok_vecs_["u_prev"].block_1() );

        linalg::apply( mass_rhs_1, stok_vecs_["f"].block_2() );

        // density time derivative term
        using MassRHSDrhoDt = fe::wedge::linearforms::shell::InvRhoDrhoDt< ScalarType >;

        MassRHSDrhoDt mass_rhs_2(
            *domains_[pressure_level_],
            *domains_[velocity_level_],
            coords_shell_[pressure_level_],
            coords_shell_[velocity_level_],
            coords_radii_[pressure_level_],
            coords_radii_[velocity_level_],
            rho,
            drho_dt,
            linalg::OperatorApplyMode::Add );

        linalg::apply( mass_rhs_2, stok_vecs_["f"].block_2() );

        inv_lumped_pmass_->calibrate_laplacian_weight( stok_vecs_["f"].block_2() );
        assemble_dirichlet_BCs( u_dirichlet );

        // Project out pressure average
        project_out_pressure_average( stok_vecs_["f"].block_2() );

        solve_common( log_convergence );
    }

#include "deflation_proof.inc"

  private:
    /// Shared tail of both solve() variants (tala/incompressible and pda):
    /// FMGRES solve, pressure normalization, u_prev update.
    void solve_common( bool log_convergence )
    {
        bfbt_selftest();
        schur_ritz_diag();
        util::logroot << "Solving Stokes ..." << std::endl;

        if ( rotations_ )
        {
            const double f_rot = rotations_->project( stok_vecs_["f"].block_1() );
            const double u_rot = rotations_->project( stok_vecs_["u"].block_1() );
            util::logroot << "Rigid rotations removed: rhs " << f_rot << ", initial guess " << u_rot << std::endl;
        }
        if ( aonly_env_( "S2_AONLY", 0 ) > 0 && aonly_vc_ )
        {
            aonly_run_();
            util::logroot << "[AONLY] done, Stokes solve skipped" << std::endl;
            return;
        }

        if ( prm_.stokes_solver_parameters.krylov_rhs_relative_tolerance > 0 )
        {
            // Absolute stop at a fraction of |f| (in addition to the |r0|-relative one): either criterion ends the solve.
            const double abs_tol = std::max(
                double( prm_.stokes_solver_parameters.krylov_absolute_tolerance ),
                prm_.stokes_solver_parameters.krylov_rhs_relative_tolerance * double( linalg::norm_2( stok_vecs_["f"] ) ) );
            set_krylov_stopping_criteria(
                prm_.stokes_solver_parameters.krylov_relative_tolerance,
                abs_tol,
                prm_.stokes_solver_parameters.krylov_max_iterations );
        }

        // search2 CLEAN-H m20: S2_FB=1 fallback. Start with the configured (monolithic) preconditioner; when the
        // FGMRES residual estimate drops by less than S2_FB_F over the last S2_FB_W iterations (from iteration
        // S2_FB_MIN on), or is still above S2_FB_ER at iteration S2_FB_E (early rule, 0 = off), restart FGMRES from
        // the current iterate with the block-triangular preconditioner (velocity V-cycle + pressure mass Schur).
        const bool fb_on = aonly_env_( "S2_FB", 0 ) > 0 && !use_float_basis_ && stokes_fgmres_double_;
        if ( fb_on )
        {
            const int    W   = int( aonly_env_( "S2_FB_W", 30 ) );
            const double F   = aonly_env_( "S2_FB_F", 2.0 );
            const int    MN  = int( aonly_env_( "S2_FB_MIN", 50 ) );
            const int    E   = int( aonly_env_( "S2_FB_E", 0 ) );
            const double ER  = aonly_env_( "S2_FB_ER", 0.1 );
            auto         hist = std::make_shared< std::vector< double > >();
            stokes_fgmres_double_->set_switch(
                [=]( int it, double rel ) {
                    if ( int( hist->size() ) <= it )
                        hist->resize( it + 1, -1.0 );
                    ( *hist )[it] = rel;
                    if ( E > 0 && it == E && rel > ER )
                    {
                        util::logroot << "[fb] early rule: rel " << rel << " > " << ER << " at it " << it << std::endl;
                        return true;
                    }
                    if ( it >= MN && it >= W && ( *hist )[it - W] > 0 && ( *hist )[it - W] / rel < F )
                    {
                        util::logroot << "[fb] window rule: reduction " << ( *hist )[it - W] / rel << " < " << F
                                      << " over " << W << " its at it " << it << " (rel " << rel << ")" << std::endl;
                        return true;
                    }
                    return false;
                },
                [this]() {
                    prec_stokes_->set_replacement_schedule( 1, 0 ); // k % 1 < 0 never: block preconditioner always
                    util::logroot << "[fb] switched to the block-triangular preconditioner, FGMRES restarted" << std::endl;
                } );
            util::logroot << "[fb] fallback armed: W " << W << " F " << F << " min " << MN << " early " << E << "/" << ER
                          << std::endl;
        }
        if ( !use_float_basis_ && stokes_fgmres_double_ && aonly_env_( "S2_MDEFL_OUTER", 0 ) > 0 )
            s14_outer_setup_();
        if ( use_float_basis_ )
            ::terra::linalg::solvers::solve( *stokes_fgmres_float_, *K_, stok_vecs_["u"], stok_vecs_["f"] );
        else
            ::terra::linalg::solvers::solve( *stokes_fgmres_double_, *K_, stok_vecs_["u"], stok_vecs_["f"] );
        if ( fb_on )
        {
            stokes_fgmres_double_->set_switch( nullptr, nullptr );
            const auto& sp = prm_.stokes_solver_parameters;
            if ( sp.hybrid_mono_period > 0 )
                prec_stokes_->set_replacement_schedule( sp.hybrid_mono_period, sp.hybrid_mono_count );
            else
                prec_stokes_->set_replacement_schedule( 0, 1 );
        }

        // Zero net rotation of the solution (fs/fs).
        if ( rotations_ )
        {
            const double nu0 = terra::s20_env( "S2_BLK" ) ? double( linalg::norm_2( stok_vecs_["u"].block_1() ) ) : 0.0;
            const double ur  = rotations_->project( stok_vecs_["u"].block_1() );
            if ( terra::s20_env( "S2_BLK" ) )
                util::logroot << "[x7-rot] net rotation removed after the solve: " << ur << " (|u| " << nu0 << ")" << std::endl;
        }

        // Keep the residual history, the table is cleared below.
        last_residual_history_.clear();
        const auto fgmres_rows = table_->query_rows_equals( "tag", "stokes_fgmres" );
        for ( const auto& row : fgmres_rows.rows() )
        {
            const auto num = []( const util::Table::Value& v ) -> double {
                if ( std::holds_alternative< double >( v ) )
                    return std::get< double >( v );
                if ( std::holds_alternative< float >( v ) )
                    return std::get< float >( v );
                if ( std::holds_alternative< int >( v ) )
                    return std::get< int >( v );
                if ( std::holds_alternative< long >( v ) )
                    return static_cast< double >( std::get< long >( v ) );
                return 0.0;
            };
            if ( row.count( "iteration" ) && row.count( "relative_residual" ) && row.count( "absolute_residual" ) )
                last_residual_history_.push_back(
                    { static_cast< int >( num( row.at( "iteration" ) ) ),
                      num( row.at( "relative_residual" ) ),
                      num( row.at( "absolute_residual" ) ) } );
        }
        std::sort(
            last_residual_history_.begin(),
            last_residual_history_.end(),
            []( const ResidualEntry& a, const ResidualEntry& b ) { return a.iteration < b.iteration; } );

        if ( log_convergence )
        {
            table_->query_rows_equals( "tag", "stokes_fgmres" ).print_pretty();
        }
        table_->clear();

        // Project out pressure average
        project_out_pressure_average( stok_vecs_["u"].block_2() );
    }

    // "Normalize" pressure (subtract average).
    void project_out_pressure_average( linalg::VectorW1Scalar< ScalarType >& p )
    {
        const ScalarType avg_pressure_approx =
            kernels::common::masked_sum( p.grid_data(), p.mask_data(), grid::NodeOwnershipFlag::OWNED ) /
            static_cast< ScalarType >( num_dofs_pressure_ );

        linalg::lincomb( p, { ScalarType( 1 ) }, { p }, -avg_pressure_approx );
    }

    /// Strong enforcement of the velocity BCs on the RHS, applied per boundary.
    /// NOTE: get_shell_boundary_flag( bcs_, FLAG ) only returns the FIRST boundary
    /// carrying FLAG, so when both boundaries share a BC type (e.g. no-slip/no-slip
    /// => both DIRICHLET, or free-slip/free-slip => both FREESLIP) the second boundary
    /// would be left completely unenforced. Loop over both boundaries and dispatch on
    /// each one's own flag instead.
    void assemble_dirichlet_BCs( const std::optional< linalg::VectorW1IsoW2W1< ScalarType > >& u_dirichlet )
    {
        for ( const auto sbf : { grid::shell::ShellBoundaryFlag::CMB, grid::shell::ShellBoundaryFlag::SURFACE } )
        {
            const auto bcf = grid::shell::get_boundary_condition_flag( bcs_, sbf );

            if ( bcf == grid::shell::BoundaryConditionFlag::DIRICHLET )
            {
                if ( sbf == grid::shell::ShellBoundaryFlag::SURFACE && u_dirichlet.has_value() )
                {
                    fe::strong_algebraic_velocity_dirichlet_enforcement_stokes_like(
                        *K_neumann_,
                        *K_neumann_diag_,
                        *u_dirichlet,
                        triangular_prec_tmp_ /*tmp_vec*/,
                        stok_vecs_["f"],
                        boundary_mask_[velocity_level_],
                        sbf );
                }
                else
                {
                    fe::strong_algebraic_homogeneous_velocity_dirichlet_enforcement_stokes_like(
                        stok_vecs_["f"], boundary_mask_[velocity_level_], sbf );
                }
            }
            else if ( bcf == grid::shell::BoundaryConditionFlag::FREESLIP )
            {
                fe::strong_algebraic_freeslip_enforcement_in_place(
                    stok_vecs_["f"],
                    sbf == grid::shell::ShellBoundaryFlag::CMB ? freeslip_normals_cmb_ : freeslip_normals_surface_,
                    boundary_mask_[velocity_level_],
                    sbf );
            }
        }
    }

    /// Schur preconditioner with the Chebyshev iteration and/or the pressure Laplacian term
    /// (--stokes-schur-chebyshev-steps, --stokes-schur-laplacian-iterations).
    void setup_schur_iteration()
    {
        using linalg::VectorW1Scalar;
        using linalg::VectorW1Vec;
        const auto& sp   = prm_.stokes_solver_parameters;
        const auto  pvec = [&]( const std::string& name, const int level ) {
            return VectorW1Scalar< ScalarType >( name, *domains_[level], ownership_mask_[level] );
        };
        if ( sp.schur_laplacian_iterations > 0 )
        {
            const int depth = std::max( 1, sp.schur_laplacian_depth );
            const int lc    = pressure_level_ - depth;
            if ( lc < 0 || domains_[lc]->comm() == MPI_COMM_NULL )
                Kokkos::abort( "--stokes-schur-laplacian-depth: coarse pressure level not available on this communicator" );
            const int lv = lc + 1;
            using Lap    = CoarsePressureLaplacian< ScalarType, Gradient, typename Stokes::Block21Type >;
            auto c       = std::make_shared< Lap >(
                Gradient( *domains_[lv], *domains_[lc], coords_shell_[lv], coords_radii_[lv], boundary_mask_[lv], bcs_ ),
                typename Stokes::Block21Type(
                    *domains_[lv], *domains_[lc], coords_shell_[lv], coords_radii_[lv], boundary_mask_[lv], bcs_ ),
                VectorW1Vec< ScalarType >( "schur_lap_tu", *domains_[lv], ownership_mask_[lv] ),
                VectorW1Vec< ScalarType >( "schur_lap_inv_mass", *domains_[lv], ownership_mask_[lv] ) );
            {
                ViscousMass mass( *domains_[lv], coords_shell_[lv], coords_radii_[lv], false );
                linalg::assign( c->tu, ScalarType( 1 ) );
                linalg::apply( mass, c->tu, c->inv_mass );
                linalg::invert_entries( c->inv_mass );
            }
            for ( int k = 0; k < depth; ++k )
            {
                const int l = pressure_level_ - 1 - k;
                c->R.emplace_back( *domains_[l] );
                c->bl.push_back( pvec( "schur_lap_b" + std::to_string( l ), l ) );
                c->xl.push_back( pvec( "schur_lap_x" + std::to_string( l ), l ) );
            }
            c->r          = pvec( "schur_lap_r", lc );
            c->p          = pvec( "schur_lap_p", lc );
            c->ap         = pvec( "schur_lap_ap", lc );
            c->ones       = pvec( "schur_lap_ones", lc );
            c->iterations = sp.schur_laplacian_iterations;
            linalg::assign( c->ones, ScalarType( 1 ) );
            auto l    = std::make_shared< typename PrecSchur::Laplacian >();
            l->weight = sp.schur_laplacian_weight;
            l->t      = pvec( "schur_lap_t", pressure_level_ );
            l->solve  = [c]( VectorW1Scalar< ScalarType >& x, const VectorW1Scalar< ScalarType >& b ) { c->solve( x, b ); };
            inv_lumped_pmass_->set_laplacian( l );
            util::logroot << "Schur preconditioner: M^-1 + alpha L^-1, L = B M_u^-1 G on level " << lc << ", "
                          << c->iterations << " CG steps, alpha = " << l->weight << " x b^T M^-1 b / b^T L^-1 b"
                          << std::endl;
        }
        if ( sp.schur_chebyshev_steps > 0 )
        {
            if ( !prec_11_inner_ )
                Kokkos::abort( "--stokes-schur-chebyshev-steps needs --stokes-mg-precision double" );
            auto c        = std::make_shared< typename PrecSchur::Chebyshev >();
            c->steps      = sp.schur_chebyshev_steps;
            c->lambda_max = sp.schur_chebyshev_lambda_max;
            c->ratio      = sp.schur_chebyshev_ratio;
            c->power_iterations = sp.schur_chebyshev_power_iterations;
            c->use_estimate     = sp.schur_chebyshev_power_iterations > 0 && !( sp.schur_chebyshev_lambda_max > 0 );
            c->ritz_steps       = sp.schur_chebyshev_ritz_steps;
            c->ritz_bound       = sp.schur_chebyshev_ritz_bound;
            c->ritz_factor      = sp.schur_chebyshev_ritz_factor;
            if ( !( c->lambda_max > 0 ) )
            {
                if ( !c->use_estimate && !( c->ritz_bound && c->ritz_steps > 0 ) )
                    Kokkos::abort( "--stokes-schur-chebyshev-lambda-max <= 0 needs --stokes-schur-chebyshev-power-iterations > 0" );
                c->lambda_max = 1; // replaced by the estimate before the first use
            }
            for ( auto* v : { &c->ones, &c->r, &c->z, &c->d, &c->w } )
                *v = pvec( "schur_cheb", pressure_level_ );
            linalg::assign( c->ones, ScalarType( 1 ) );
            struct Work
            {
                Gradient                     G;
                typename Stokes::Block21Type B;
                VectorW1Vec< ScalarType >    tu, tv;
                Viscous                      A;
                PrecVisc*                    vcycle;
            };
            auto w = std::shared_ptr< Work >( new Work{
                K_->block_12(),
                K_->block_21(),
                VectorW1Vec< ScalarType >( "schur_cheb_tu", *domains_[velocity_level_], ownership_mask_[velocity_level_] ),
                VectorW1Vec< ScalarType >( "schur_cheb_tv", *domains_[velocity_level_], ownership_mask_[velocity_level_] ),
                K_->block_11(),
                prec_11_inner_.get() } );
            // agent S: --stokes-schur-inner-project-rotations 1 (fs/fs): project the rigid rotations out of the inner
            // V-cycle output, as the outer velocity preconditioner does.
            const auto rot_inner = ( rotations_ && sp.schur_inner_project_rotations ) ? rotations_ : nullptr;
            c->apply_S = [w, rot_inner]( const VectorW1Scalar< ScalarType >& in, VectorW1Scalar< ScalarType >& out ) {
                linalg::apply( w->G, in, w->tu );
                linalg::assign( w->tv, ScalarType( 0 ) );
                linalg::solvers::solve( *w->vcycle, w->A, w->tv, w->tu );
                if ( rot_inner )
                    rot_inner->project( w->tv );
                linalg::apply( w->B, w->tv, out );
            };
            inv_lumped_pmass_->set_chebyshev( c );
            util::logroot << "Schur preconditioner: " << c->steps << " Chebyshev steps on B A~^-1 G, lambda in ["
                          << c->lambda_max / c->ratio << ", " << c->lambda_max << "], inner V-cycle with "
                          << sp.schur_inner_smoothing_steps << " smoothing steps" << std::endl;
        }
    }

    /// Rotation x radial-hat deflation space of the velocity (--stokes-velocity-deflation-nodes),
    /// rebuilt after every viscosity refresh.
    std::unique_ptr< VelocityDeflation< Viscous > > make_velocity_deflation()
    {
        const auto& sp = prm_.stokes_solver_parameters;
        std::vector< double > nodes;
        {
            std::stringstream ss( sp.velocity_deflation_nodes );
            std::string       item;
            while ( std::getline( ss, item, ',' ) )
                if ( !item.empty() )
                    nodes.push_back( std::stod( item ) );
        }
        if ( nodes.empty() || nodes.size() > 16 )
            Kokkos::abort( "--stokes-velocity-deflation-nodes: 1 to 16 nodes" );
        const auto radii = coords_radii_[velocity_level_];
        double     rmin = 0, rmax = 0;
        Kokkos::parallel_reduce(
            "deflation_rmin",
            Kokkos::MDRangePolicy< Kokkos::Rank< 2 > >( { 0, 0 }, { radii.extent( 0 ), radii.extent( 1 ) } ),
            KOKKOS_LAMBDA( int a, int b, double& m ) { m = radii( a, b ) < m ? radii( a, b ) : m; },
            Kokkos::Min< double >( rmin ) );
        Kokkos::parallel_reduce(
            "deflation_rmax",
            Kokkos::MDRangePolicy< Kokkos::Rank< 2 > >( { 0, 0 }, { radii.extent( 0 ), radii.extent( 1 ) } ),
            KOKKOS_LAMBDA( int a, int b, double& m ) { m = radii( a, b ) > m ? radii( a, b ) : m; },
            Kokkos::Max< double >( rmax ) );
        MPI_Allreduce( MPI_IN_PLACE, &rmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &rmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        const auto cs = coords_shell_[velocity_level_];
        const auto rot = ( rotations_ && sp.deflate_rigid_rotations ) ? rotations_ : nullptr;
        const int  nh  = 3 * static_cast< int >( nodes.size() );
        const int  nr  = rot ? 3 : 0;
        const int  nl  = sp.low_degree_deflation ? 34 : 0;
        const int  nx  = dp_env( "DP_EXTRA_DEFL", 0 ); // diagnostics: extra fields (Ritz vectors, see deflation_proof.inc)
        util::logroot << "Velocity deflation: 3 rotations x " << nodes.size() << " radial functions"
                      << ( rot ? " + 3 global rigid rotations" : "" )
                      << ( nl ? " + 34 low-degree fields (degree 1-2 poloidal, degree 2 toroidal)" : "" ) << std::endl;
        auto defl = std::make_unique< VelocityDeflation< Viscous > >(
            nh + nr + nl,
            [nodes, cs, radii, rmin, rmax, rot, nh, nr]( int idx, linalg::VectorW1Vec< ScalarType >& z ) {
                if ( idx >= nh + nr )
                    low_degree_deflation_field< ScalarType >( idx - nh - nr, cs, radii, rmin, rmax, z );
                else if ( idx >= nh )
                    linalg::assign( z, rot->mode( idx - nh ) );
                else
                    rotation_deflation_field< ScalarType >( idx, nodes, cs, radii, rmin, rmax, z );
            },
            [this]() { return viscosity_epoch_; },
            [this]( const std::string& name ) {
                return linalg::VectorW1Vec< ScalarType >( name, *domains_[velocity_level_], ownership_mask_[velocity_level_] );
            } );
        defl->set_cheap( sp.deflation_skip_residual, sp.deflation_float_z );
        return defl;
    }

    /// --stokes-coarse-space-nodes: low-degree Galerkin coarse space around the outer preconditioner.
    void setup_coarse_space()
    {
        const auto& sp = prm_.stokes_solver_parameters;
        // agent GC: non-free-slip boundaries get zero normals, which zero the coarse fields there (Dirichlet).
        auto       nC = freeslip_normals_cmb_, nS = freeslip_normals_surface_;
        const auto dir_normals = [this]() {
            const auto& cs = coords_shell_[velocity_level_];
            return grid::Grid3DDataVec< ScalarType, 3 >(
                "coarse_space_dirichlet_normals", cs.extent( 0 ), cs.extent( 1 ), cs.extent( 2 ), cs.extent( 3 ) );
        };
        if ( grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) !=
             grid::shell::BoundaryConditionFlag::FREESLIP )
            nC = dir_normals();
        if ( grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) !=
             grid::shell::BoundaryConditionFlag::FREESLIP )
            nS = dir_normals();
        std::vector< double > nodes;
        {
            std::stringstream ss( sp.coarse_space_nodes );
            std::string       item;
            while ( std::getline( ss, item, ',' ) )
                if ( !item.empty() )
                    nodes.push_back( std::stod( item ) );
        }
        const auto radii = coords_radii_[velocity_level_];
        double     rmin = 1e300, rmax = -1e300;
        Kokkos::parallel_reduce(
            "coarse_space_rmin",
            Kokkos::MDRangePolicy< Kokkos::Rank< 2 > >( { 0, 0 }, { radii.extent( 0 ), radii.extent( 1 ) } ),
            KOKKOS_LAMBDA( int a, int b, double& m ) { m = radii( a, b ) < m ? radii( a, b ) : m; },
            Kokkos::Min< double >( rmin ) );
        Kokkos::parallel_reduce(
            "coarse_space_rmax",
            Kokkos::MDRangePolicy< Kokkos::Rank< 2 > >( { 0, 0 }, { radii.extent( 0 ), radii.extent( 1 ) } ),
            KOKKOS_LAMBDA( int a, int b, double& m ) { m = radii( a, b ) > m ? radii( a, b ) : m; },
            Kokkos::Max< double >( rmax ) );
        MPI_Allreduce( MPI_IN_PLACE, &rmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &rmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        const auto mk = [this]( const char* name ) {
            return linalg::VectorW1IsoW2W1< ScalarType >(
                name,
                *domains_[velocity_level_],
                *domains_[pressure_level_],
                ownership_mask_[velocity_level_],
                ownership_mask_[pressure_level_] );
        };
        coarse_ = std::make_shared< Coarse >(
            K_.get(),
            mk( "coarse_space_t1" ),
            mk( "coarse_space_t2" ),
            mk( "coarse_space_t3" ),
            typename Coarse::Level{ coords_shell_[velocity_level_], coords_radii_[velocity_level_] },
            typename Coarse::Level{ coords_shell_[pressure_level_], coords_radii_[pressure_level_] },
            boundary_mask_[velocity_level_],
            nC,
            nS,
            rmin,
            rmax,
            nodes,
            sp.coarse_space_lmax,
            sp.coarse_space_kinds,
            sp.coarse_space_mode,
            sp.coarse_space_type,
            sp.coarse_space_rebuild,
            [this]() { return viscosity_epoch_; } );
        prec_stokes_->set_wrapper( [this, c = coarse_]( auto& x, const auto& b, const auto& inner ) {
            if ( hc_cs_on_ ) // (GN, HC) --stokes-hc-robust-coarse-space: only in robust mode
                c->apply( x, b, inner );
            else
                inner( x, b );
        } );
    }

    /// --stokes-mono-hybrid: mono cycle M and block preconditioner T / its blocks, multiplicatively.
    void hybrid_apply( linalg::VectorW1IsoW2W1< ScalarType >& x, const linalg::VectorW1IsoW2W1< ScalarType >& b )
    {
        util::Timer  timer( "mono_hybrid" );
        const auto&  sp   = prm_.stokes_solver_parameters;
        const int    mode = sp.mono_hybrid;
        const double w    = sp.mono_hybrid_damping;
        const bool   log  = hy_count_ < sp.mono_hybrid_log;
        ++hy_count_;
        double bu = 1, bp = 1;
        if ( log )
        {
            bu = linalg::norm_2( b.block_1() );
            bp = linalg::norm_2( b.block_2() );
        }
        const auto M = [&]( linalg::VectorW1IsoW2W1< ScalarType >& y, const linalg::VectorW1IsoW2W1< ScalarType >& c ) {
            util::Timer t( "hy_M" );
            mono_->apply( y, c );
            if ( rotations_ )
                rotations_->project( y.block_1() );
        };
        const auto T = [&]( linalg::VectorW1IsoW2W1< ScalarType >& y, const linalg::VectorW1IsoW2W1< ScalarType >& c ) {
            util::Timer t( "hy_T" );
            prec_bt_->solve_impl( *K_, y, c );
        };
        const auto resid = [&]( const linalg::VectorW1IsoW2W1< ScalarType >& y ) {
            util::Timer t( "hy_resid" );
            linalg::apply( *K_, y, hy_r_ );
            linalg::lincomb( hy_r_, { 1.0, -1.0 }, { b, hy_r_ } );
        };
        const auto report = [&]( const char* stage ) {
            if ( !log )
                return;
            const double nu = linalg::norm_2( hy_r_.block_1() ), np = linalg::norm_2( hy_r_.block_2() );
            logroot << "mono_hybrid " << hy_count_ << " " << stage << ": |r_u|/|b_u| " << nu / bu << " |r_p|/|b_p| "
                    << np / bp << " (|b_u| " << bu << " |b_p| " << bp << ")" << std::endl;
        };
        // x += w hy_x_; w < 0: w = argmin | r - w K hy_x_ | (hy_r_ = b - K x on entry), w clipped to |w| <= 2
        const auto add = [&]() {
            double ww = w;
            if ( w < 0 )
            {
                util::Timer t( "hy_ls" );
                linalg::apply( *K_, hy_x_, hy_t_ );
                const double qq = linalg::dot( hy_t_, hy_t_ ), rq = linalg::dot( hy_r_, hy_t_ );
                ww = ( qq > 0 && std::isfinite( rq / qq ) ) ? rq / qq : 0.0;
                ww = std::max( -2.0, std::min( 2.0, ww ) );
                if ( log )
                    logroot << "mono_hybrid " << hy_count_ << " ls weight " << ww << std::endl;
            }
            linalg::lincomb( x, { 1.0, ww }, { x, hy_x_ } );
        };
        // dp = P22( B u* - r_p ) into hy_x_.block_2() (u* in hy_t_.block_1() if with_u)
        const auto pressure = [&]( const bool with_u ) {
            util::Timer t( "hy_P22" );
            if ( with_u )
            {
                linalg::apply( K_->block_21(), hy_t_.block_1(), hy_t_.block_2() );
                linalg::lincomb( hy_t_.block_2(), { 1.0, -1.0 }, { hy_t_.block_2(), hy_r_.block_2() } );
            }
            else
                linalg::lincomb( hy_t_.block_2(), { -1.0 }, { hy_r_.block_2() } );
            inv_lumped_pmass_->solve_impl( *pmass_, hy_x_.block_2(), hy_t_.block_2() );
        };
        // hy_t_.block_1() = r_u - G dp
        const auto vel_rhs = [&]() {
            linalg::apply( K_->block_12(), hy_x_.block_2(), hy_t_.block_1() );
            linalg::lincomb( hy_t_.block_1(), { 1.0, -1.0 }, { hy_r_.block_1(), hy_t_.block_1() } );
        };
        switch ( mode )
        {
        case 1:
            M( x, b );
            resid( x );
            report( "M" );
            T( hy_x_, hy_r_ );
            add();
            break;
        case 2:
            T( x, b );
            resid( x );
            report( "T" );
            M( hy_x_, hy_r_ );
            add();
            break;
        case 3:
        case 4:
            M( x, b );
            resid( x );
            report( "M" );
            pressure( false );
            if ( mode == 3 )
            {
                vel_rhs();
                mono_->fine_smooth( hy_x_.block_1(), hy_t_.block_1() );
            }
            else
                linalg::assign( hy_x_.block_1(), ScalarType( 0 ) );
            add();
            break;
        case 5:
            M( x, b );
            resid( x );
            report( "M" );
            {
                util::Timer t( "hy_P11" );
                vel_prec_hy_->solve_impl( A_pc(), hy_t_.block_1(), hy_r_.block_1() );
            }
            pressure( true );
            vel_rhs();
            {
                util::Timer t( "hy_P11" );
                vel_prec_hy_->solve_impl( A_pc(), hy_x_.block_1(), hy_t_.block_1() );
            }
            add();
            break;
        case 6:
            M( x, b );
            resid( x );
            report( "M" );
            T( hy_x_, hy_r_ );
            add();
            resid( x );
            report( "MT" );
            M( hy_x_, hy_r_ );
            add();
            break;
        case 7:
        case 8:
            // velocity-only correction: 7 P11 (velocity V-cycle), 8 finest mono smoother
            M( x, b );
            resid( x );
            report( "M" );
            if ( mode == 7 )
            {
                util::Timer t( "hy_P11" );
                vel_prec_hy_->solve_impl( A_pc(), hy_x_.block_1(), hy_r_.block_1() );
            }
            else
                mono_->fine_smooth( hy_x_.block_1(), hy_r_.block_1() );
            linalg::assign( hy_x_.block_2(), ScalarType( 0 ) );
            add();
            break;
        case 9:
            // M, then M on the residual (two cycles per application: control for mode 6)
            M( x, b );
            resid( x );
            report( "M" );
            M( hy_x_, hy_r_ );
            add();
            break;
        case 10:
        case 11:
            // T, then one (10) or a symmetric pair (11) of finest-level Uzawa sweeps on the residual
            T( x, b );
            resid( x );
            report( "T" );
            {
                util::Timer t( "hy_U" );
                mono_->fine_uzawa( hy_x_, hy_r_, mode == 11 );
            }
            add();
            break;
        case 12:
            // finest Uzawa sweep, T, finest Uzawa sweep (T as the "coarse" correction)
            {
                util::Timer t( "hy_U" );
                mono_->fine_uzawa( x, b, false );
            }
            resid( x );
            report( "U" );
            T( hy_x_, hy_r_ );
            add();
            resid( x );
            report( "UT" );
            {
                util::Timer t( "hy_U" );
                mono_->fine_uzawa( hy_x_, hy_r_, false );
            }
            add();
            break;
        case 13:
            // alternate M and T between outer iterations (flexible FGMRES)
            if ( hy_count_ % 2 == 1 )
                M( x, b );
            else
                T( x, b );
            break;
        default: Kokkos::abort( "--stokes-mono-hybrid: unknown mode" );
        }
        if ( rotations_ )
            rotations_->project( x.block_1() );
        if ( log )
        {
            resid( x );
            report( "final" );
        }
    }

    /// --stokes-monolithic-multigrid: the outer preconditioner becomes one monolithic multigrid cycle.
    void setup_monolithic_multigrid()
    {
        const auto& sp = prm_.stokes_solver_parameters;
        if ( sp.mg_precision != MGPrecision::DOUBLE || A_c_.size() + 1 != static_cast< size_t >( num_levels_ ) ||
             !domains_upper_.empty() )
            Kokkos::abort( "--stokes-monolithic-multigrid needs --stokes-mg-precision double and no MG agglomeration" );
        typename Mono::Settings settings;
        settings.coarse_sweeps             = sp.mono_coarse_sweeps;
        settings.kcycle_steps              = sp.mono_kcycle_steps;
        settings.pressure_chebyshev_steps  = sp.mono_pressure_chebyshev_steps;
        settings.pressure_lambda_max       = sp.mono_pressure_lambda_max;
        settings.pressure_chebyshev_ratio  = sp.mono_pressure_chebyshev_ratio;
        if ( !sp.mono_pressure_lambda_levels.empty() )
        {
            std::stringstream ss( sp.mono_pressure_lambda_levels );
            std::string       item;
            while ( std::getline( ss, item, ',' ) )
                settings.pressure_lambda_levels.push_back( std::stod( item ) );
            logroot << "Mono pressure lambda_max per level:";
            for ( const double l : settings.pressure_lambda_levels )
                logroot << " " << l;
            logroot << std::endl;
        }
        {
            const auto parse = []( const std::string& str, std::vector< double >& out ) {
                std::stringstream ss( str );
                std::string       item;
                while ( std::getline( ss, item, ',' ) )
                    out.push_back( std::stod( item ) );
            };
            parse( sp.mono_smoother_lmin_levels, settings.smoother_lmin_levels );
            parse( sp.mono_smoother_lmax_levels, settings.smoother_lmax_levels );
            settings.plam_est           = sp.mono_plam_est;
            settings.plam_est_its       = sp.mono_plam_est_its;
            settings.plam_est_min_level = sp.mono_plam_est_min_level;
            settings.plam_est_floor     = sp.mono_plam_est_floor;
            settings.auto_contrast      = sp.hc_auto_contrast;
            settings.robust_pstep_ahat  = sp.hc_robust_pstep_ahat;
            settings.robust_fine_pre    = sp.hc_robust_fine_pre;
            settings.robust_fine_post   = sp.hc_robust_fine_post;
            settings.robust_fine_steps  = sp.hc_robust_fine_steps;
            settings.robust_low_pre     = sp.hc_robust_low_pre;
            settings.robust_low_post    = sp.hc_robust_low_post;
            settings.pmass_mean         = sp.mono_pmass_mean;
            settings.line_mode          = sp.mono_line_mode;
            settings.line_levels        = sp.mono_line_levels;
            // (search2 CLEAN-R r5) --stokes-s2-gates 1, gate B: radius ratio r_min/r_max outside [0.45, 0.65] (stretched cells of
            // thick/thin shells) -> radial-line velocity smoother on the finest level (line-mode 1, levels 1); Earth ratio unchanged
            if ( sp.s2_gates > 0 && settings.line_mode == 0 )
            {
                const double rr = prm_.mesh_parameters.radius_min / prm_.mesh_parameters.radius_max;
                const bool   gB = rr < 0.45 || rr > 0.65;
                if ( gB )
                {
                    settings.line_mode   = 1;
                    static const char* e_bl = terra::s20_env( "S2_GATE_B_LEVELS" ); // (r6) line levels under gate B, default 1
                    settings.line_levels = e_bl ? std::atoi( e_bl ) : 1;
                    // (search2 CLEAN-S s9) S2_GEO_LINE=lv_thin,lv_thick: line levels per shell class (overrides S2_GATE_B_LEVELS)
                    static const char* e_gl = terra::s20_env( "S2_GEO_LINE" );
                    if ( e_gl && *e_gl )
                    {
                        char*     end = nullptr;
                        const int lt  = int( std::strtol( e_gl, &end, 10 ) );
                        const int lk  = ( end && *end == ',' ) ? int( std::strtol( end + 1, nullptr, 10 ) ) : lt;
                        settings.line_levels = rr > 0.65 ? lt : lk;
                    }
                }
                util::logroot << "S2 gate B: radius ratio " << rr << ( gB ? " outside" : " inside" ) << " [0.45, 0.65] -> fine line smoother "
                              << ( gB ? "ON" : "off" ) << std::endl;
            }
            settings.line_seg           = sp.mono_line_seg;
            settings.pstep_ahat         = sp.mono_pstep_ahat;
            settings.hg_mode = sp.mono_hg_mode;
            settings.hg_dirs = sp.mono_hg_dirs;
            settings.hg_min_level = sp.mono_hg_min_level;
            settings.hg_steps = sp.mono_hg_steps;
            settings.hg_envlevel = sp.mono_hg_envlevel;
            settings.hg_pstep = sp.mono_hg_pstep;
            settings.hg_damp = sp.mono_hg_damp;
            settings.defl_pre = sp.mono_defl_pre;
            settings.pstep_ahat_levels  = sp.mono_pstep_ahat_levels;
            settings.pstep_ahat_scale   = sp.mono_pstep_ahat_scale;
            settings.pre_mode           = sp.mono_pre_mode;
            settings.post_mode          = sp.mono_post_mode;
            settings.fine_pre_sweeps    = sp.mono_fine_pre_sweeps;
            settings.fine_post_sweeps   = sp.mono_fine_post_sweeps;
        }
        settings.smoother_order = sp.mono_smoother_order > 0 ? sp.mono_smoother_order : sp.viscous_pc_chebyshev_order;
        settings.smoother_steps =
            sp.mono_smoother_steps > 0 ? sp.mono_smoother_steps : sp.viscous_pc_num_smoothing_steps_prepost;
        settings.smoother_power_iterations = sp.viscous_pc_num_power_iterations;
        settings.smoother_lmin             = sp.mono_smoother_lmin;
        settings.smoother_lmax             = sp.mono_smoother_lmax;
        settings.exact_its = sp.mono_exact_its;
        settings.exact_min_level = sp.mono_exact_min_level;
        settings.exact_max_level = sp.mono_exact_max_level;
        settings.ls_min_level    = sp.mono_ls_min_level;
        settings.ls_max_level    = sp.mono_ls_max_level;
        settings.ls_mode         = sp.mono_ls_mode;
        settings.ls_scale        = sp.mono_ls_scale;
        settings.exact_rtol = sp.mono_exact_rtol;
        settings.exact_omega = sp.mono_exact_omega;
        settings.adaptive = sp.mono_adaptive;
        settings.adaptive_min_level = sp.mono_adaptive_min_level;
        settings.adaptive_damping = sp.mono_adaptive_damping;
        settings.log_calls = sp.mono_log_calls;
        settings.bs_min_level = sp.mono_bs_min_level;
        settings.bs_c = sp.mono_bs_c;
        settings.bs_power = sp.mono_bs_power;
        settings.sweeps = sp.mono_sweeps;
        settings.diag = sp.mono_diag;
        settings.kmg = sp.mono_kmg;
        settings.kmg_min_level = sp.mono_kmg_min_level;
        settings.kmg_fixed = sp.mono_kmg_fixed;
        settings.kmg_omega = sp.mono_kmg_omega;
        settings.kmg_wscale = sp.mono_kmg_wscale;
        settings.kmg_order = sp.mono_kmg_order;
        settings.kmg_steps = sp.mono_kmg_steps;
        settings.kmg_ratio = sp.mono_kmg_ratio;
        settings.kmg_margin = sp.mono_kmg_margin;
        settings.kmg_coarse_its = sp.mono_kmg_coarse_its;
        settings.kmg_coarse_rtol = sp.mono_kmg_coarse_rtol;
        settings.kmg_cpow = sp.mono_kmg_cpow;
        settings.cb_max_level = sp.mono_cb_max_level;
        settings.cb_min_level = sp.mono_cb_min_level;
        settings.cb_cpow = sp.mono_cb_cpow;
        settings.cb_factor = sp.mono_cb_factor;
        settings.cb_ratio = sp.mono_cb_ratio;
        settings.cb_power = sp.mono_cb_power;
        settings.cb_coarse_its = sp.mono_cb_coarse_its;
        settings.cb_coarse_rtol = sp.mono_cb_coarse_rtol;
        settings.cb_kcycles = sp.mono_cb_kcycles;
        settings.cb_fit = sp.mono_cb_fit;
        settings.cb_damping = sp.mono_cb_damping;
        settings.kd_min_level = sp.mono_kd_min_level;
        settings.coarsest_level = sp.mono_coarsest_level;
        settings.low_pre_sweeps = sp.mono_low_pre_sweeps;
        settings.low_post_sweeps = sp.mono_low_post_sweeps;
        settings.low_max_level   = sp.mono_low_max_level;
        settings.kd_max_level = sp.mono_kd_max_level;
        settings.kd_theta = sp.mono_kd_theta;
        if ( !sp.mono_kd_theta_levels.empty() )
        {
            std::stringstream ss( sp.mono_kd_theta_levels );
            std::string       item;
            while ( std::getline( ss, item, ',' ) )
                settings.kd_theta_levels.push_back( std::stod( item ) );
        }
        if ( sp.mono_kd_relative )
        {
            // (GN, HC) --stokes-mono-kd-relative 1: levels relative to the fine velocity level, so a config holds at every level
            const int fine   = velocity_level_;
            settings.kd_min_level = fine - sp.mono_kd_min_level;
            settings.kd_max_level = sp.mono_kd_max_level >= 1000 ? 1000 : fine - sp.mono_kd_max_level;
            if ( !settings.kd_theta_levels.empty() )
            {
                std::vector< double > abs( std::max( fine, 0 ), -1.0 ); // [vl - 1]
                for ( int i = 0; i < static_cast< int >( settings.kd_theta_levels.size() ); ++i )
                    if ( fine - i >= 1 )
                        abs[fine - i - 1] = settings.kd_theta_levels[i];
                settings.kd_theta_levels = abs;
            }
            util::logroot << "HC kd-relative: fine vl " << fine << ", kd on vl " << settings.kd_min_level << " .. "
                          << settings.kd_max_level << ", theta-levels";
            for ( double t : settings.kd_theta_levels )
                util::logroot << " " << t;
            util::logroot << std::endl;
        }
        settings.kd_fast  = sp.mono_kd_fast;
        settings.kd_layers = sp.mono_kd_layers;
        settings.kd_lambda = sp.mono_kd_lambda;
        settings.kd_lambda_floor = sp.mono_kd_lambda_floor;
        settings.kd_lambda_floor_s = sp.mono_kd_lambda_floor_s;
        settings.coarse_smoother_order = sp.mono_coarse_smoother_order;
        settings.fused_residual = sp.mono_fused_residual;
        settings.coarse_smoother_steps = sp.mono_coarse_smoother_steps;
        settings.fine_smoother_order = sp.mono_fine_smoother_order;
        settings.fine_smoother_steps = sp.mono_fine_smoother_steps;
        const typename Mono::Hierarchy h{ domains_,
                                          coords_shell_,
                                          coords_radii_,
                                          ownership_mask_,
                                          boundary_mask_,
                                          bcs_,
                                          eta_,
                                          inverse_diagonals_,
                                          tmp_mg_,
                                          tmp_mg_2_,
                                          A_c_,
                                          P_,
                                          R_,
                                          A_pc(),
                                          K_->block_12(),
                                          K_->block_21(),
                                          velocity_level_ };
        if ( sp.mono_float > 0 )
        {
            // T10K: single-precision cycle, deflation and rotation projection in double around it.
            if ( sp.mono_fine_bfbt > 0 || sp.mono_hybrid > 0 || sp.hybrid_mono_period > 0 )
                Kokkos::abort( "--stokes-mono-float supports the plain mono preconditioner only" );
            const bool any_freeslip =
                grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                    grid::shell::BoundaryConditionFlag::FREESLIP ||
                grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                    grid::shell::BoundaryConditionFlag::FREESLIP;
            std::optional< std::pair< grid::Grid3DDataVec< ScalarType, 3 >, grid::Grid3DDataVec< ScalarType, 3 > > > nrm;
            if ( any_freeslip && prm_.devel_parameters.consistent_freeslip_normals )
                nrm.emplace( freeslip_normals_cmb_, freeslip_normals_surface_ );
            typename MonoLowPrec< float >::Config cfg;
            cfg.fsfs                   = fsfs_;
            cfg.precond_no_penalty     = sp.precond_no_penalty;
            cfg.penalty_epsilon        = sp.penalty_epsilon;
            cfg.penalty_epsilon_coarse = sp.penalty_epsilon_coarse;
            if ( sp.mono_float == 2 ) // debug: the same separate hierarchy in double
            {
                auto m = std::make_shared< MonoLowPrec< double > >(
                    domains_, coords_shell_, coords_radii_, ownership_mask_, boundary_mask_, bcs_, eta_, nrm, velocity_level_,
                    typename MonoLowPrec< double >::Config{ cfg.fsfs, cfg.precond_no_penalty, cfg.penalty_epsilon, cfg.penalty_epsilon_coarse },
                    settings );
                if ( sp.coarse_visc_q0 > 0 )
                    m->set_q0_source( &q0_visc_, sp.coarse_visc_q0_max_level - prm_.mesh_parameters.refinement_level_mesh_min,
                                      sp.coarse_visc_q0_pmass > 0 );
                if ( sp.gca == 1 && sp.gca_fast > 0 )
                    m->set_baked_source( &A_c_, sp.gca_pmass > 0 );
                mono_lp_apply_   = [m]( auto& x, const auto& b ) { m->apply( x, b ); };
                mono_lp_refresh_ = [m]( const auto& e ) { m->refresh_viscosity( e ); };
                mono_lp_robust_  = [m]( const bool r ) { m->set_robust( r ); };
                mono_lp_theta_   = [m]( const bool on ) { m->set_theta_levels_active( on ); };
            }
            else
            {
                auto m = std::make_shared< MonoLowPrec< float > >(
                    domains_, coords_shell_, coords_radii_, ownership_mask_, boundary_mask_, bcs_, eta_, nrm, velocity_level_,
                    cfg, settings );
                mono_lp_cx_ = [m]( int vl, const linalg::VectorW1Vec< float >& c, int s, double o, int l1 ) {
                    m->set_cx_local( vl, c, s, o, l1 );
                };
                mono_lp_kw_ = [m]( double a ) { m->set_cx_kw( a ); };
                if ( sp.coarse_visc_q0 > 0 )
                    m->set_q0_source( &q0_visc_, sp.coarse_visc_q0_max_level - prm_.mesh_parameters.refinement_level_mesh_min,
                                      sp.coarse_visc_q0_pmass > 0 );
                if ( sp.gca == 1 && sp.gca_fast > 0 )
                    m->set_baked_source( &A_c_, sp.gca_pmass > 0 );
                mono_lp_apply_   = [m]( auto& x, const auto& b ) { m->apply( x, b ); };
                mono_lp_refresh_ = [m]( const auto& e ) { m->refresh_viscosity( e ); };
                mono_lp_robust_  = [m]( const bool r ) { m->set_robust( r ); };
                mono_lp_theta_   = [m]( const bool on ) { m->set_theta_levels_active( on ); };
            }
            if ( sp.mono_float == 1 && sp.hc_auto_double != 0 )
            {
                // (GN, GEN v3) keep the float cycle, build the double one on first use, dispatch to the active one
                mono_lp_f_           = GnLp{ mono_lp_apply_, mono_lp_refresh_, mono_lp_robust_, mono_lp_theta_ };
                mono_lp_make_double_ = [this, nrm, cfg, settings, h]() {
                    const auto& sq = prm_.stokes_solver_parameters;
                    if ( sq.hc_auto_double_mono > 0 )
                    {
                        // the original double Mono (as --stokes-mono-float 0); deflation/rotation stay in the outer wrapper
                        mono_ = std::make_unique< Mono >( h, settings, nullptr );
                        if ( sq.coarse_visc_q0 > 0 && sq.coarse_visc_q0_pmass > 0 )
                            mono_->set_pmass_q0( &q0_visc_ );
                        Mono* m    = mono_.get();
                        mono_lp_d_ = GnLp{ [m]( auto& x, const auto& b ) { m->apply( x, b ); },
                                           [m]( const auto& ) { m->refresh_viscosity(); },
                                           [m]( const bool r ) { m->set_robust( r ); },
                                           [m]( const bool on ) { m->set_theta_levels_active( on ); } };
                        util::logroot << "HC auto: double cycle = Mono (mono_float 0 path)" << std::endl;
                        return;
                    }
                    auto        m  = std::make_shared< MonoLowPrec< double > >(
                        domains_, coords_shell_, coords_radii_, ownership_mask_, boundary_mask_, bcs_, eta_, nrm, velocity_level_,
                        typename MonoLowPrec< double >::Config{ cfg.fsfs, cfg.precond_no_penalty, cfg.penalty_epsilon,
                                                                cfg.penalty_epsilon_coarse },
                        settings );
                    if ( sq.coarse_visc_q0 > 0 )
                        m->set_q0_source( &q0_visc_, sq.coarse_visc_q0_max_level - prm_.mesh_parameters.refinement_level_mesh_min,
                                          sq.coarse_visc_q0_pmass > 0 );
                    if ( sq.gca == 1 && sq.gca_fast > 0 )
                        m->set_baked_source( &A_c_, sq.gca_pmass > 0 );
                    mono_lp_d_ = GnLp{ [m]( auto& x, const auto& b ) { m->apply( x, b ); },
                                       [m]( const auto& e ) { m->refresh_viscosity( e ); },
                                       [m]( const bool r ) { m->set_robust( r ); },
                                       [m]( const bool on ) { m->set_theta_levels_active( on ); } };
                };
                mono_lp_apply_ = [this]( auto& x, const auto& b ) {
                    if ( gn_lp_double_ )
                        mono_lp_d_.apply( x, b );
                    else
                        mono_lp_f_.apply( x, b );
                };
                mono_lp_refresh_ = [this]( const auto& e ) {
                    if ( gn_lp_double_ )
                    {
                        mono_lp_d_.refresh( e );
                        gn_lp_f_stale_ = true;
                    }
                    else
                    {
                        mono_lp_f_.refresh( e );
                        gn_lp_d_stale_ = true;
                    }
                };
                mono_lp_robust_ = [this]( const bool r ) {
                    gn_lp_r_ = r ? 1 : 0;
                    ( gn_lp_double_ ? mono_lp_d_ : mono_lp_f_ ).robust( r );
                };
                mono_lp_theta_ = [this]( const bool on ) {
                    gn_lp_g_ = on ? 1 : 0;
                    ( gn_lp_double_ ? mono_lp_d_ : mono_lp_f_ ).theta( on );
                };
            }
            if ( !sp.velocity_deflation_nodes.empty() )
            {
                mono_f_defl_ = make_velocity_deflation();
                mono_f_r_ = linalg::VectorW1Vec< ScalarType >(
                    "mono_f_rdef", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
                mono_f_t_ = linalg::VectorW1Vec< ScalarType >(
                    "mono_f_tdef", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
                // T10K: TERRA_DEFL_RF=1 -> deflation coefficients without the double residual (W = A Z, B Z).
                const char* rfe = terra::s20_env( "TERRA_DEFL_RF" );
                mono_f_rf_      = rfe && std::atoi( rfe ) > 0;
                mono_f_rf_mode_ = rfe ? std::atoi( rfe ) : 0;
                if ( mono_f_rf_ )
                    mono_f_defl_->enable_residual_free();
            }
            prec_stokes_->set_replacement(
                [this]( linalg::VectorW1IsoW2W1< ScalarType >& x, const linalg::VectorW1IsoW2W1< ScalarType >& b ) {
                    util::Timer timer( "mono_mg" );
                    // s15 S2_MDEFL_POS=1: coarse step BEFORE the cycle (x0 = Z E^-1 Z^T b, cycle on b - KZ y0, no post step);
                    // =2: before and after (symmetric multiplicative). Default 0: after only (s12-c2).
                    static const int s15pos = terra::s20_env( "S2_MDEFL_POS" ) ? std::atoi( terra::s20_env( "S2_MDEFL_POS" ) ) : 0;
                    if ( s15pos > 0 && m5_state_ == 0 )
                        m5_setup_();
                    const bool pre15 = s15pos > 0 && m5_state_ >= 0 && x.multi_gs_available();
                    Eigen::VectorXd y15;
                    if ( pre15 )
                    {
                        util::Timer t15( "m5_mdefl_pre" );
                        y15 = m5_einv_ * m5_dots_( m5_z_, b );
                        linalg::lincomb( m5_r_, { 1.0 }, { b } );
                        for ( int i = 0; i < int( m5_z_.size() ); ++i )
                            linalg::lincomb( m5_r_, { 1.0, -y15( i ) }, { m5_r_, m5_kz_[i] } );
                        mono_lp_apply_( x, m5_r_ );
                        for ( int i = 0; i < int( m5_z_.size() ); ++i )
                            linalg::lincomb( x, { 1.0, y15( i ) }, { x, m5_z_[i] } );
                    }
                    else
                        mono_lp_apply_( x, b );
                    if ( mono_f_defl_ && mono_f_rf_ )
                    {
                        util::Timer tdf( "mono_deflation_rf" );
                        mono_f_defl_->ensure_built( A_pc() );
                        const int m = mono_f_defl_->m_used();
                        if ( mono_f_rf_mode_ == 1 && mono_f_defl_->built_epoch() != mono_f_bz_epoch_ )
                            build_bz_( m );
                        if ( mono_f_rf_ )
                        {
                            std::vector< double > q( m, 0.0 );
                            if ( m > 0 && mono_f_rf_mode_ == 2 )
                            {
                                linalg::apply( K_->block_12(), x.block_2(), mono_f_t_ );
                                q = mono_f_defl_->zdot( mono_f_t_ );
                            }
                            if ( m > 0 && mono_f_rf_mode_ == 1 )
                            {
                                std::vector< const linalg::VectorW1Scalar< ScalarType >* > ps;
                                for ( int i = 0; i < m; i++ )
                                    ps.push_back( &mono_f_bz_[i] );
                                x.block_2().multi_dot_local( ps, q.data() );
                                MPI_Allreduce( MPI_IN_PLACE, q.data(), m, MPI_DOUBLE, MPI_SUM, x.block_2().comm() );
                                for ( auto& v : q )
                                    v *= mono_f_bz_sign_;
                            }
                            mono_f_defl_->correct_rf( A_pc(), x.block_1(), b.block_1(), q );
                            if ( rotations_ )
                                rotations_->project( x.block_1() );
                            return;
                        }
                    }
                    if ( mono_f_defl_ )
                    {
                        linalg::apply( A_pc(), x.block_1(), mono_f_r_ );
                        linalg::lincomb( mono_f_r_, { 1.0, -1.0 }, { b.block_1(), mono_f_r_ } );
                        linalg::apply( K_->block_12(), x.block_2(), mono_f_t_ );
                        linalg::lincomb( mono_f_r_, { 1.0, -1.0 }, { mono_f_r_, mono_f_t_ } );
                        mono_f_defl_->correct( A_pc(), x.block_1(), mono_f_r_ );
                    }
                    if ( m5_state_ >= 0 && ( !pre15 || s15pos == 2 ) )
                        m5_correct_( x, b );
                    if ( rotations_ )
                        rotations_->project( x.block_1() );
                } );
            return;
        }
        mono_ = std::make_unique< Mono >(
            h, settings, sp.velocity_deflation_nodes.empty() ? nullptr : make_velocity_deflation() );
        if ( sp.coarse_visc_q0 > 0 && sp.coarse_visc_q0_pmass > 0 )
            mono_->set_pmass_q0( &q0_visc_ );
        if ( sp.hc_auto_contrast > 0 )
        {
            const bool r = gn_contrast_ > sp.hc_auto_contrast;
            mono_->set_robust( r );
            util::logroot << "HC auto (setup): contrast " << gn_contrast_ << " threshold " << sp.hc_auto_contrast
                          << " -> robust mode " << ( r ? "ON" : "off" ) << std::endl;
        }
        if ( sp.mono_fine_bfbt > 0 )
        {
            if ( !bfbt_ )
                Kokkos::abort( "--stokes-mono-fine-bfbt needs --stokes-schur-bfbt-iterations > 0" );
            mono_->set_fine_pressure_preconditioner(
                [this]( linalg::VectorW1Scalar< ScalarType >& out, const linalg::VectorW1Scalar< ScalarType >& in ) {
                    inv_lumped_pmass_->solve_impl( *pmass_, out, in );
                },
                sp.mono_fine_bfbt_lambda,
                sp.mono_fine_bfbt_factor,
                sp.mono_fine_bfbt_power,
                sp.mono_fine_bfbt_sweeps );
            logroot << "Mono: finest-level pressure step with the block Schur preconditioner (w-BFBT), lambda "
                    << sp.mono_fine_bfbt_lambda << " factor " << sp.mono_fine_bfbt_factor << " sweeps "
                    << sp.mono_fine_bfbt_sweeps << std::endl;
        }
        if ( sp.mono_hybrid > 0 )
        {
            const auto mk = [&]( const std::string& n ) {
                return linalg::VectorW1IsoW2W1< ScalarType >(
                    n,
                    *domains_[velocity_level_],
                    *domains_[pressure_level_],
                    ownership_mask_[velocity_level_],
                    ownership_mask_[pressure_level_] );
            };
            hy_r_ = mk( "hy_r" );
            hy_x_ = mk( "hy_x" );
            hy_t_ = mk( "hy_t" );
            logroot << "Mono hybrid mode " << sp.mono_hybrid << " (damping " << sp.mono_hybrid_damping << ")" << std::endl;
            prec_stokes_->set_replacement(
                [this]( linalg::VectorW1IsoW2W1< ScalarType >& x, const linalg::VectorW1IsoW2W1< ScalarType >& b ) {
                    hybrid_apply( x, b );
                } );
            return;
        }
        prec_stokes_->set_replacement(
            [m = mono_.get(), rot = rotations_](
                linalg::VectorW1IsoW2W1< ScalarType >& x, const linalg::VectorW1IsoW2W1< ScalarType >& b ) {
                m->apply( x, b );
                if ( rot )
                    rot->project( x.block_1() );
            } );
        if ( sp.hybrid_mono_period > 0 )
        {
            prec_stokes_->set_replacement_schedule( sp.hybrid_mono_period, sp.hybrid_mono_count );
            logroot << "Hybrid outer preconditioner: mono cycle on " << sp.hybrid_mono_count << " of every "
                    << sp.hybrid_mono_period << " calls, block preconditioner otherwise" << std::endl;
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Weighted BFBT Schur approximation (--stokes-schur-bfbt-*), ported from the w-BFBT study tree.
    // ---------------------------------------------------------------------------------------------

    /// The BFBT operator K = B W^-1 G on one (pressure level, velocity level) pair.
    class BfbtKOperator
    {
      public:
        using SrcVectorType = linalg::VectorW1Scalar< ScalarType >;
        using DstVectorType = linalg::VectorW1Scalar< ScalarType >;
        BfbtKOperator(
            const Gradient&                          G,
            const typename Stokes::Block21Type&      B,
            const linalg::VectorW1Vec< ScalarType >& inverse_weight,
            const linalg::VectorW1Vec< ScalarType >& tmp )
        : G_( G )
        , B_( B )
        , inverse_weight_( inverse_weight )
        , tmp_( tmp )
        {}
        void apply_impl( const SrcVectorType& src, DstVectorType& dst )
        {
            linalg::apply( G_, src, tmp_ );
            linalg::scale_in_place( tmp_, inverse_weight_ );
            linalg::apply( B_, tmp_, dst );
        }

      private:
        Gradient                          G_;
        typename Stokes::Block21Type      B_;
        linalg::VectorW1Vec< ScalarType > inverse_weight_, tmp_;
    };

    /// V-cycle on the BFBT operators themselves: K_l = B_l W_l^-1 G_l rediscretised on every level pair
    /// (pressure level l, velocity level l + 1), Chebyshev(2)-Jacobi smoothing with the true operator.
    struct BfbtKMG
    {
        using Prol   = fe::wedge::operators::shell::ProlongationConstant< ScalarType >;
        using Restr  = fe::wedge::operators::shell::RestrictionConstant< ScalarType >;
        using Smooth = linalg::solvers::Chebyshev< BfbtKOperator >;
        using Coarse = linalg::solvers::PCG< BfbtKOperator, OptionalJacobi< BfbtKOperator > >;
        using MG     = linalg::solvers::Multigrid< BfbtKOperator, Prol, Restr, Smooth, Coarse >;
        std::unique_ptr< BfbtKOperator > A_fine;
        std::unique_ptr< MG >            mg;
    };

    void setup_bfbt()
    {
        using linalg::VectorW1Scalar;
        using linalg::VectorW1Vec;
        const auto& sp = prm_.stokes_solver_parameters;
        if ( !prec_11_ )
            Kokkos::abort( "--stokes-schur-bfbt-iterations needs --stokes-mg-precision double" );
        if ( sp.schur_bfbt_scaling < 0 || sp.schur_bfbt_scaling > 6 || sp.schur_bfbt_scaling_left > 6 )
            Kokkos::abort( "--stokes-schur-bfbt-scaling(-left): 0 to 6" );
        if ( sp.schur_bfbt_mg != 0 && sp.schur_bfbt_mg != 2 )
            Kokkos::abort( "--stokes-schur-bfbt-mg: 0 (diagonal) or 2 (V-cycle on K)" );
        if ( sp.schur_bfbt_scaling == 0 &&
             ( sp.schur_bfbt_boundary_left != 1.0 || sp.schur_bfbt_boundary_right != 1.0 || sp.schur_bfbt_mg != 0 ) )
            Kokkos::abort( "BFBT: boundary amplification and the K V-cycle need a mass-based scaling (1-4)." );
        if ( sp.schur_bfbt_mg != 0 && ( !sp.viscous_pc_agglom_factors.empty() || !domains_upper_.empty() ) )
            Kokkos::abort( "BFBT: the K V-cycle does not support multigrid agglomeration." );
        const auto vvec = [&]( const std::string& name ) {
            return VectorW1Vec< ScalarType >( name, *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        };
        const auto pvec = [&]( const std::string& name ) {
            return VectorW1Scalar< ScalarType >( name, *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        };
        auto b              = std::make_shared< WBfbt >( WBfbt{ K_->block_11(), K_->block_12(), K_->block_21() } );
        if ( sp.schur_bfbt_no_penalty )
            b->A.disable_penalty(); // agent S: the fs/fs rotation penalty (eps 1e-7) only costs time in B C^-1 A D^-1 G
        b->inverse_diagonal = inverse_diagonals_[velocity_level_]; // scaling 0 (shared with the smoother)
        b->tu               = vvec( "bfbt_tu" );
        b->tu2              = vvec( "bfbt_tu2" );
        for ( auto* v : { &b->ones, &b->r, &b->p, &b->ap, &b->z, &b->y } )
            *v = pvec( "bfbt_p" );
        linalg::assign( b->ones, ScalarType( 1 ) );
        b->iterations     = sp.schur_bfbt_iterations;
        b->kmode          = sp.schur_bfbt_kmode;
        b->rtol           = sp.schur_bfbt_rtol;
        b->inverse_lumped = lumped_diagonal_pmass_; // holds the inverse (see SchurChebyshevPreconditioner)
        if ( sp.schur_bfbt_scaling > 0 )
        {
            b->inverse_diagonal = vvec( "bfbt_scaling" );
            b->l_prec           = pvec( "bfbt_l_prec" );
            b->own_l_prec       = true;
            // C^-1 always allocated; own_left (C != D) is decided in rebuild_bfbt_scaling().
            b->inverse_left = vvec( "bfbt_scaling_left" );
            b->l_prec_left  = pvec( "bfbt_l_prec_left" );
        }
        bfbt_ = b;
        util::logroot << "Schur preconditioner base P: weighted BFBT, scaling " << sp.schur_bfbt_scaling
                      << " (0 diag(A), 1 mass, 2 mass*sqrt(eta) nodal, 3 mass*eta, 4 M_u(sqrt(eta)) integrated), "
                      << sp.schur_bfbt_iterations << " CG steps per K solve, rtol " << sp.schur_bfbt_rtol
                      << ", K preconditioner " << ( sp.schur_bfbt_mg == 2 ? "V-cycle on K" : "diagonal" )
                      << ", boundary amplification a_l = " << sp.schur_bfbt_boundary_left
                      << ", a_r = " << sp.schur_bfbt_boundary_right
                      << ( sp.schur_bfbt_boundary_freeslip ? " (Dirichlet and free-slip boundaries)" : " (Dirichlet boundaries)" )
                      << std::endl;
        rebuild_bfbt_scaling();
        auto base   = std::make_shared< typename PrecSchur::Base >();
        base->apply = [b]( VectorW1Scalar< ScalarType >& x, const VectorW1Scalar< ScalarType >& r ) { b->apply( x, r ); };
        inv_lumped_pmass_->set_base( base );
    }

    /// @param inverse_fine the weight W^-1 of the finest level (C^-1 or D^-1, shared view).
    /// mode/beta: scaling (and exponent for scaling 5) of this weight; coarse levels are rediscretised with it.
    std::shared_ptr< BfbtKMG >
        build_bfbt_kmg( const linalg::VectorW1Vec< ScalarType >& inverse_fine, const int mode, const double beta )
    {
        using Vec       = linalg::VectorW1Scalar< ScalarType >;
        using VVec      = linalg::VectorW1Vec< ScalarType >;
        using DivKGrad  = fe::wedge::operators::shell::DivKGrad< ScalarType >;
        const auto& sp  = prm_.stokes_solver_parameters;
        const int   l0   = std::max( 0, std::min( sp.schur_bfbt_mg_coarsest, pressure_level_ ) );
        auto        m    = std::make_shared< BfbtKMG >();
        const bool  dir_cmb = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                             grid::shell::BoundaryConditionFlag::DIRICHLET;
        const bool dir_surface = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                                 grid::shell::BoundaryConditionFlag::DIRICHLET;
        std::vector< BfbtKOperator >            A_c;
        std::vector< typename BfbtKMG::Prol >   P;
        std::vector< typename BfbtKMG::Restr >  R;
        std::vector< Vec >                      tmp_r, tmp_e, tmp;
        std::vector< typename BfbtKMG::Smooth > smoothers, smoothers_post;
        std::optional< Vec >                    inverse_diagonal_coarse;
        // --stokes-schur-bfbt-kcoarse-weight (agent K): coarse weights from the FINE viscosity, 1/sqrt(eta) averaged level by
        // level with the full-weighting restriction (1: arithmetic mean, 2: geometric mean; fchain holds c resp. log c).
        const int          cw = sp.schur_bfbt_kcoarse_weight;
        const double       cp = sp.schur_bfbt_kcoarse_power; // cw 3: power mean (avg c^p)^(1/p)
        std::vector< Vec > fchain( velocity_level_ + 1 );
        // agent HB: cw 3 stores (c / cmax)^p (cmax = global max of c): c^128 overflows for eta < ~1e-5 (E 18.4 gave inf/NaN K solves).
        double cmax = 1.0;
        if ( cw == 3 && mode == 4 )
        {
            const auto eta = eta_[velocity_level_].grid_data();
            double     emin = 1e300;
            Kokkos::parallel_reduce(
                "bfbt_kmg_emin",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { eta.extent( 0 ), eta.extent( 1 ), eta.extent( 2 ), eta.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s_, int i, int j, int k, double& m ) {
                    if ( eta( s_, i, j, k ) < m )
                        m = eta( s_, i, j, k );
                },
                Kokkos::Min< double >( emin ) );
            MPI_Allreduce( MPI_IN_PLACE, &emin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
            cmax = 1.0 / std::sqrt( emin );
        }
        if ( cw != 0 && mode == 4 )
        {
            fchain[velocity_level_] =
                Vec( "bfbt_kmg_f_" + std::to_string( velocity_level_ ), *domains_[velocity_level_], ownership_mask_[velocity_level_] );
            {
                const auto fd  = fchain[velocity_level_].grid_data();
                const auto eta = eta_[velocity_level_].grid_data();
                Kokkos::parallel_for(
                    "bfbt_kmg_f",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { fd.extent( 0 ), fd.extent( 1 ), fd.extent( 2 ), fd.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s_, int i, int j, int k ) {
                        const double c    = 1.0 / Kokkos::sqrt( eta( s_, i, j, k ) );
                        fd( s_, i, j, k ) = cw == 2 ? Kokkos::log( c ) : ( cw == 3 ? Kokkos::pow( c / cmax, cp ) : c );
                    } );
                Kokkos::fence();
            }
            for ( int vl = velocity_level_ - 1; vl >= l0 + 1; vl-- )
            {
                fchain[vl] = Vec( "bfbt_kmg_f_" + std::to_string( vl ), *domains_[vl], ownership_mask_[vl] );
                Vec ones_f( "bfbt_kmg_fo", *domains_[vl + 1], ownership_mask_[vl + 1] );
                Vec den( "bfbt_kmg_fd", *domains_[vl], ownership_mask_[vl] );
                linalg::assign( ones_f, ScalarType( 1 ) );
                typename BfbtKMG::Restr rv( *domains_[vl] );
                linalg::apply( rv, fchain[vl + 1], fchain[vl] );
                linalg::apply( rv, ones_f, den );
                const auto n = fchain[vl].grid_data();
                const auto d = den.grid_data();
                Kokkos::parallel_for(
                    "bfbt_kmg_fn",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { n.extent( 0 ), n.extent( 1 ), n.extent( 2 ), n.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s_, int i, int j, int k ) { n( s_, i, j, k ) = n( s_, i, j, k ) / d( s_, i, j, k ); } );
                Kokkos::fence();
            }
            util::logroot << "BFBT K multigrid: coarse weights from the fine viscosity, "
                          << ( cw == 2 ? "geometric" : "arithmetic" ) << " mean of 1/sqrt(eta)" << std::endl;
        }
        for ( int level = l0; level <= pressure_level_; level++ )
        {
            const int  vl  = level + 1;
            const auto vec = [&]( const std::string& name ) {
                return Vec( name + std::to_string( level ), *domains_[level], ownership_mask_[level] );
            };
            const auto vecv = [&]( const std::string& name ) {
                return Vec( name + std::to_string( level ), *domains_[vl], ownership_mask_[vl] );
            };
            // Unweighted lumped mass on the velocity level.
            Vec ones_v = vecv( "bfbt_kmg_ones_v_" );
            Vec m_v    = vecv( "bfbt_kmg_m_v_" );
            linalg::assign( ones_v, ScalarType( 1 ) );
            {
                PressureMass mass( *domains_[vl], coords_shell_[vl], coords_radii_[vl], ones_v.grid_data(), false );
                mass.set_lumped_diagonal( true );
                linalg::apply( mass, ones_v, m_v );
            }
            // Weight W^-1 of this level (coarse levels: the weight of the scaling, no boundary amplification).
            VVec inverse = inverse_fine;
            if ( level < pressure_level_ && mode >= 5 )
            {
                inverse = VVec( "bfbt_kmg_inverse_" + std::to_string( level ), *domains_[vl], ownership_mask_[vl] );
                bfbt_weight_inverse( vl, mode, beta, inverse );
            }
            else if ( level < pressure_level_ )
            {
                inverse       = VVec( "bfbt_kmg_inverse_" + std::to_string( level ), *domains_[vl], ownership_mask_[vl] );
                Vec        w  = vecv( "bfbt_kmg_w_" );
                Vec        lw = vecv( "bfbt_kmg_lw_" );
                const auto wd = w.grid_data();
                const auto eta = eta_[vl].grid_data();
                if ( cw != 0 && mode == 4 )
                {
                    const auto fd = fchain[vl].grid_data();
                    Kokkos::parallel_for(
                        "bfbt_kmg_wf",
                        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                            { 0, 0, 0, 0 }, { wd.extent( 0 ), wd.extent( 1 ), wd.extent( 2 ), wd.extent( 3 ) } ),
                        KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                            const double f   = fd( s, i, j, k );
                            wd( s, i, j, k ) =
                                cw == 2 ? Kokkos::exp( -f ) :
                                          ( cw == 3 ? 1.0 / ( cmax * Kokkos::pow( Kokkos::fmax( f, 1e-300 ), 1.0 / cp ) ) : 1.0 / f );
                        } );
                }
                else
                Kokkos::parallel_for(
                    "bfbt_kmg_w",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { wd.extent( 0 ), wd.extent( 1 ), wd.extent( 2 ), wd.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                        const double e   = eta( s, i, j, k );
                        wd( s, i, j, k ) = mode == 1 ? 1.0 : ( mode == 3 ? e : Kokkos::sqrt( e ) );
                    } );
                Kokkos::fence();
                PressureMass wmass( *domains_[vl], coords_shell_[vl], coords_radii_[vl], w.grid_data(), false );
                wmass.set_lumped_diagonal( true );
                linalg::apply( wmass, ones_v, lw );
                const auto lwd = lw.grid_data();
                for ( int d = 0; d < 3; d++ )
                {
                    const auto y = inverse.grid_data().comp_[d];
                    Kokkos::parallel_for(
                        "bfbt_kmg_inverse",
                        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                            { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
                        KOKKOS_LAMBDA( int s, int i, int j, int k ) { y( s, i, j, k ) = 1.0 / lwd( s, i, j, k ); } );
                }
                Kokkos::fence();
            }
            // Smoother diagonal: diag(K) ~ int k |grad psi_I|^2 with k = the mass-weighted average of
            // m W^-1 (zero at Dirichlet velocity nodes) over the support of the pressure basis function.
            Vec mk_v = vecv( "bfbt_kmg_mk_v_" );
            {
                const auto mk   = mk_v.grid_data();
                const auto mv   = m_v.grid_data();
                const auto inv0 = inverse.grid_data().comp_[0];
                const auto mask = boundary_mask_[vl];
                Kokkos::parallel_for(
                    "bfbt_kmg_mk",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { mk.extent( 0 ), mk.extent( 1 ), mk.extent( 2 ), mk.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                        const bool dirichlet =
                            ( dir_cmb && util::has_flag( mask( s, i, j, k ), grid::shell::ShellBoundaryFlag::CMB ) ) ||
                            ( dir_surface && util::has_flag( mask( s, i, j, k ), grid::shell::ShellBoundaryFlag::SURFACE ) );
                        const double mm  = mv( s, i, j, k );
                        mk( s, i, j, k ) = dirichlet ? 0.0 : mm * mm * inv0( s, i, j, k );
                    } );
                Kokkos::fence();
            }
            Vec num = vec( "bfbt_kmg_num_" );
            Vec den = vec( "bfbt_kmg_den_" );
            {
                typename BfbtKMG::Restr restrict_to_pressure( *domains_[level] );
                linalg::apply( restrict_to_pressure, mk_v, num );
                linalg::apply( restrict_to_pressure, m_v, den );
            }
            {
                const auto n = num.grid_data();
                const auto d = den.grid_data();
                Kokkos::parallel_for(
                    "bfbt_kmg_k",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { n.extent( 0 ), n.extent( 1 ), n.extent( 2 ), n.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k ) { n( s, i, j, k ) = n( s, i, j, k ) / d( s, i, j, k ); } );
                Kokkos::fence();
            }
            Vec ones             = vec( "bfbt_kmg_ones_" );
            Vec inverse_diagonal = vec( "bfbt_kmg_invdiag_" );
            linalg::assign( ones, ScalarType( 1 ) );
            {
                DivKGrad op(
                    *domains_[level], coords_shell_[level], coords_radii_[level], boundary_mask_[level], num.grid_data(), false, true );
                linalg::apply( op, ones, inverse_diagonal );
            }
            linalg::invert_entries( inverse_diagonal );

            std::vector< Vec > smoother_tmps;
            smoother_tmps.push_back( vec( "bfbt_kmg_stmp0_" ) );
            smoother_tmps.push_back( vec( "bfbt_kmg_stmp1_" ) );
            {
                const int order = ( level == pressure_level_ && sp.schur_bfbt_mg_fine_order > 0 ) ?
                                      sp.schur_bfbt_mg_fine_order :
                                      ( sp.schur_bfbt_mg_order > 0 ? sp.schur_bfbt_mg_order : 2 );
                const int nsmooth = ( level == pressure_level_ && sp.schur_bfbt_mg_fine_smoothing > 0 ) ?
                                        sp.schur_bfbt_mg_fine_smoothing :
                                        sp.schur_bfbt_mg_smoothing;
                smoothers.emplace_back( order, inverse_diagonal, smoother_tmps, nsmooth, sp.schur_bfbt_mg_power_its );
                smoothers.back().set_bounds_factors( sp.schur_bfbt_mg_lmin, sp.schur_bfbt_mg_lmax );
                smoothers_post.emplace_back( smoothers.back() );
                if ( sp.schur_bfbt_mg_zero_guess )
                    smoothers.back().set_zero_initial_guess( true );
            }
            tmp.push_back( vec( "bfbt_kmg_tmp_" ) );
            if ( level == l0 )
                inverse_diagonal_coarse = inverse_diagonal;
            if ( level < pressure_level_ )
            {
                Gradient G( *domains_[vl], *domains_[level], coords_shell_[vl], coords_radii_[vl], boundary_mask_[vl], bcs_ );
                typename Stokes::Block21Type B(
                    *domains_[vl], *domains_[level], coords_shell_[vl], coords_radii_[vl], boundary_mask_[vl], bcs_ );
                A_c.emplace_back(
                    G, B, inverse, VVec( "bfbt_kmg_tmpv_" + std::to_string( level ), *domains_[vl], ownership_mask_[vl] ) );
                P.emplace_back( linalg::OperatorApplyMode::Add );
                R.emplace_back( *domains_[level] );
                tmp_r.push_back( vec( "bfbt_kmg_r_" ) );
                tmp_e.push_back( vec( "bfbt_kmg_e_" ) );
            }
            else
            {
                m->A_fine = std::make_unique< BfbtKOperator >( K_->block_12(), K_->block_21(), inverse, bfbt_->tu );
            }
        }
        std::vector< Vec > coarse_tmps;
        for ( int i = 0; i < 4; i++ )
            coarse_tmps.emplace_back( "bfbt_kmg_coarse_tmp", *domains_[l0], ownership_mask_[l0] );
        typename BfbtKMG::Coarse coarse(
            linalg::solvers::IterativeSolverParameters{ sp.schur_bfbt_mg_coarse_its, sp.schur_bfbt_mg_coarse_rtol, 1e-30 },
            nullptr,
            coarse_tmps,
            OptionalJacobi< BfbtKOperator >( *inverse_diagonal_coarse, true ) );
        m->mg = std::make_unique< typename BfbtKMG::MG >(
            P, R, A_c, tmp_r, tmp_e, tmp, smoothers, smoothers_post, coarse, 1, ScalarType( 1e-30 ) );
        return m;
    }

    /// Which boundaries get the BFBT boundary amplification (factor a != 1): { CMB, surface }.
    std::pair< bool, bool > bfbt_amplified_boundaries( const double a )
    {
        using grid::shell::BoundaryConditionFlag;
        using grid::shell::ShellBoundaryFlag;
        const bool fs  = prm_.stokes_solver_parameters.schur_bfbt_boundary_freeslip != 0;
        const auto sel = [&]( const ShellBoundaryFlag sbf ) {
            const auto bc = grid::shell::get_boundary_condition_flag( bcs_, sbf );
            return a != 1.0 && ( bc == BoundaryConditionFlag::DIRICHLET || ( fs && bc == BoundaryConditionFlag::FREESLIP ) );
        };
        return { sel( ShellBoundaryFlag::CMB ), sel( ShellBoundaryFlag::SURFACE ) };
    }

    /// (agent W, ~/tng-bfbt-W d0ced34) inverse weight W^-1 on velocity level vl for scaling 5 (W_ii = m_i x mean of eta^beta
    /// over the support of phi_i, schur_bfbt_wsmooth averaging passes, mean kind schur_bfbt_wmean 0 arithmetic / 1 geometric /
    /// 2 harmonic; coarse levels from the fine viscosity with schur_bfbt_wcoarse 1) or 6 (diag(A) of that level).
    void bfbt_weight_inverse( const int vl, const int mode, const double beta, linalg::VectorW1Vec< ScalarType >& inverse )
    {
        using Vec = linalg::VectorW1Scalar< ScalarType >;
        if ( mode == 6 )
        {
            linalg::assign( inverse, inverse_diagonals_[vl] );
            return;
        }
        const auto& sp = prm_.stokes_solver_parameters;
        const int   wm = sp.schur_bfbt_wmean;
        Vec         ones( "bfbtw_ones", *domains_[vl], ownership_mask_[vl] );
        Vec         m( "bfbtw_m", *domains_[vl], ownership_mask_[vl] );
        Vec         w( "bfbtw_w", *domains_[vl], ownership_mask_[vl] );
        Vec         t( "bfbtw_t", *domains_[vl], ownership_mask_[vl] );
        linalg::assign( ones, ScalarType( 1 ) );
        PressureMass mass_l( *domains_[vl], coords_shell_[vl], coords_radii_[vl], ones.grid_data(), false );
        mass_l.set_lumped_diagonal( true );
        linalg::apply( mass_l, ones, m );
        PressureMass mass_c( *domains_[vl], coords_shell_[vl], coords_radii_[vl], ones.grid_data(), false );
        const auto   eta = eta_[vl].grid_data();
        const auto   wd  = w.grid_data();
        Kokkos::parallel_for(
            "bfbtw_w0",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { wd.extent( 0 ), wd.extent( 1 ), wd.extent( 2 ), wd.extent( 3 ) } ),
            KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                const double le  = beta * Kokkos::log( eta( s, i, j, k ) );
                wd( s, i, j, k ) = wm == 1 ? le : ( wm == 2 ? Kokkos::exp( -le ) : Kokkos::exp( le ) );
            } );
        Kokkos::fence();
        if ( vl < velocity_level_ && sp.schur_bfbt_wcoarse == 1 )
        {
            // coarse weight from the fine viscosity: arithmetic mean of c = eta_fine^-beta, restricted level by level
            Vec f( "bfbtw_f", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
            {
                const auto fd = f.grid_data();
                const auto ef = eta_[velocity_level_].grid_data();
                Kokkos::parallel_for(
                    "bfbtw_f0",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { fd.extent( 0 ), fd.extent( 1 ), fd.extent( 2 ), fd.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k ) { fd( s, i, j, k ) = Kokkos::exp( -beta * Kokkos::log( ef( s, i, j, k ) ) ); } );
                Kokkos::fence();
            }
            for ( int l = velocity_level_ - 1; l >= vl; l-- )
            {
                Vec fc( "bfbtw_fc", *domains_[l], ownership_mask_[l] );
                Vec den( "bfbtw_fd", *domains_[l], ownership_mask_[l] );
                Vec of( "bfbtw_fo", *domains_[l + 1], ownership_mask_[l + 1] );
                linalg::assign( of, ScalarType( 1 ) );
                fe::wedge::operators::shell::RestrictionConstant< ScalarType > rv( *domains_[l] );
                linalg::apply( rv, f, fc );
                linalg::apply( rv, of, den );
                const auto n = fc.grid_data();
                const auto d = den.grid_data();
                Kokkos::parallel_for(
                    "bfbtw_fn",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { n.extent( 0 ), n.extent( 1 ), n.extent( 2 ), n.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k ) { n( s, i, j, k ) = n( s, i, j, k ) / d( s, i, j, k ); } );
                Kokkos::fence();
                f = fc;
            }
            const auto fd = f.grid_data();
            Kokkos::parallel_for(
                "bfbtw_wc",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { wd.extent( 0 ), wd.extent( 1 ), wd.extent( 2 ), wd.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                    const double c   = fd( s, i, j, k ); // = 1/w
                    wd( s, i, j, k ) = wm == 1 ? -Kokkos::log( c ) : ( wm == 2 ? c : 1.0 / c );
                } );
            Kokkos::fence();
        }
        const auto md = m.grid_data();
        const auto td = t.grid_data();
        for ( int pass = 0; pass < sp.schur_bfbt_wsmooth; pass++ )
        {
            linalg::apply( mass_c, w, t );
            Kokkos::parallel_for(
                "bfbtw_avg",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { wd.extent( 0 ), wd.extent( 1 ), wd.extent( 2 ), wd.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int i, int j, int k ) { wd( s, i, j, k ) = td( s, i, j, k ) / md( s, i, j, k ); } );
            Kokkos::fence();
        }
        for ( int d = 0; d < 3; d++ )
        {
            const auto y = inverse.grid_data().comp_[d];
            Kokkos::parallel_for(
                "bfbtw_inv",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                    const double v  = wd( s, i, j, k );
                    const double ww = wm == 1 ? Kokkos::exp( v ) : ( wm == 2 ? 1.0 / v : v );
                    y( s, i, j, k ) = 1.0 / ( md( s, i, j, k ) * ww );
                } );
        }
        Kokkos::fence();
    }

    /// (Re)build the BFBT weights C^-1 (left) and D^-1 (right), the diagonal K preconditioners and the K
    /// V-cycles from the current viscosity (no-op without BFBT and for the diag(A) scaling, which shares the
    /// smoother diagonal).
    ///   scaling 1: lumped velocity mass;  2: (lumped mass)_i * sqrt(eta_i);  3: (lumped mass)_i * eta_i;
    ///   scaling 4: M~_u(sqrt(eta))_ii = int sqrt(eta)_h phi_i (Rudi et al.).
    /// Boundary amplification a (paper Section 5): weight a*w in the element layer touching the boundary;
    /// lumped, a boundary node gets the factor a and a node of the next layer (a + 1)/2.
    void rebuild_bfbt_scaling()
    {
        const auto& sp   = prm_.stokes_solver_parameters;
        const int   mode = sp.schur_bfbt_scaling;
        if ( !bfbt_ || mode == 0 )
            return;
        const int    mode_l = sp.schur_bfbt_scaling_left >= 0 ? sp.schur_bfbt_scaling_left : mode;
        const double beta_r = sp.schur_bfbt_beta;
        const double beta_l = sp.schur_bfbt_beta_left >= 0 ? sp.schur_bfbt_beta_left : beta_r;
        bfbt_->own_left     = sp.schur_bfbt_boundary_left != sp.schur_bfbt_boundary_right || mode_l != mode ||
                          ( mode >= 5 && beta_l != beta_r );
        using Vec = linalg::VectorW1Scalar< ScalarType >;
        linalg::VectorW1Vec< ScalarType > ones_u( "bfbt_ones_u", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        linalg::assign( ones_u, ScalarType( 1 ) );
        const auto eta_u  = eta_[velocity_level_].grid_data();
        const auto eta_p  = eta_[pressure_level_].grid_data();
        const auto mask_u = boundary_mask_[velocity_level_];
        const auto mask_p = boundary_mask_[pressure_level_];

        Vec lumped_w; // scaling 4: lumped sqrt(eta)-weighted scalar mass on the velocity level
        if ( mode == 4 || ( bfbt_->own_left && mode_l == 4 ) )
        {
            Vec w( "bfbt_w", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
            Vec ones_s( "bfbt_ones_s", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
            lumped_w      = Vec( "bfbt_lumped_w", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
            const auto wd = w.grid_data();
            Kokkos::parallel_for(
                "bfbt_w",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { wd.extent( 0 ), wd.extent( 1 ), wd.extent( 2 ), wd.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int i, int j, int k ) { wd( s, i, j, k ) = Kokkos::sqrt( eta_u( s, i, j, k ) ); } );
            Kokkos::fence();
            PressureMass wmass(
                *domains_[velocity_level_], coords_shell_[velocity_level_], coords_radii_[velocity_level_], w.grid_data(), false );
            wmass.set_lumped_diagonal( true );
            linalg::assign( ones_s, ScalarType( 1 ) );
            linalg::apply( wmass, ones_s, lumped_w );
        }

        const auto build = [&]( linalg::VectorW1Vec< ScalarType >& inverse, Vec& l_prec, const double a, const int mode,
                                const double beta ) {
            const auto [amp_cmb_, amp_surface_] = bfbt_amplified_boundaries( a );
            const bool   amp_cmb = amp_cmb_, amp_surface = amp_surface_;
            const double fb      = 0.5 * ( a + 1.0 );
            if ( mode >= 5 )
            {
                // scaling 5/6 (agent W): no boundary amplification.
                bfbt_weight_inverse( velocity_level_, mode, beta, inverse );
                const double bp = mode == 6 ? 1.0 : beta;
                const auto   lp = l_prec.grid_data();
                Kokkos::parallel_for(
                    "bfbt_l_prec5",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { lp.extent( 0 ), lp.extent( 1 ), lp.extent( 2 ), lp.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k ) { lp( s, i, j, k ) = Kokkos::pow( eta_p( s, i, j, k ), bp ); } );
                Kokkos::fence();
                return;
            }
            if ( mode != 4 )
                linalg::apply( *M_, ones_u, inverse ); // lumped velocity mass
            const auto lw = mode == 4 ? lumped_w.grid_data() : eta_u; // (eta_u: unused placeholder)
            for ( int d = 0; d < 3; d++ )
            {
                const auto y  = inverse.grid_data().comp_[d];
                const int  nk = static_cast< int >( y.extent( 3 ) );
                Kokkos::parallel_for(
                    "bfbt_scaling",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                        double m;
                        if ( mode == 4 )
                            m = lw( s, i, j, k );
                        else
                        {
                            const double e = eta_u( s, i, j, k );
                            m = y( s, i, j, k ) * ( mode == 1 ? 1.0 : ( mode == 2 ? Kokkos::sqrt( e ) : e ) );
                        }
                        double f = 1.0;
                        if ( amp_cmb )
                        {
                            const auto flag = grid::shell::ShellBoundaryFlag::CMB;
                            if ( util::has_flag( mask_u( s, i, j, k ), flag ) )
                                f = a;
                            else if ( ( k > 0 && util::has_flag( mask_u( s, i, j, k - 1 ), flag ) ) ||
                                      ( k + 1 < nk && util::has_flag( mask_u( s, i, j, k + 1 ), flag ) ) )
                                f = fb;
                        }
                        if ( amp_surface )
                        {
                            const auto flag = grid::shell::ShellBoundaryFlag::SURFACE;
                            if ( util::has_flag( mask_u( s, i, j, k ), flag ) )
                                f = a;
                            else if ( ( k > 0 && util::has_flag( mask_u( s, i, j, k - 1 ), flag ) ) ||
                                      ( k + 1 < nk && util::has_flag( mask_u( s, i, j, k + 1 ), flag ) ) )
                                f = fb;
                        }
                        y( s, i, j, k ) = 1.0 / ( m * f );
                    } );
            }
            const auto lp = l_prec.grid_data();
            Kokkos::parallel_for(
                "bfbt_l_prec",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { lp.extent( 0 ), lp.extent( 1 ), lp.extent( 2 ), lp.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                    const double e = eta_p( s, i, j, k );
                    double       w = mode == 1 ? 1.0 : ( mode == 3 ? e : Kokkos::sqrt( e ) );
                    if ( ( amp_cmb && util::has_flag( mask_p( s, i, j, k ), grid::shell::ShellBoundaryFlag::CMB ) ) ||
                         ( amp_surface && util::has_flag( mask_p( s, i, j, k ), grid::shell::ShellBoundaryFlag::SURFACE ) ) )
                        w *= fb;
                    lp( s, i, j, k ) = w;
                } );
            Kokkos::fence();
        };
        build( bfbt_->inverse_diagonal, bfbt_->l_prec, sp.schur_bfbt_boundary_right, mode, beta_r );
        if ( bfbt_->own_left )
            build( bfbt_->inverse_left, bfbt_->l_prec_left, sp.schur_bfbt_boundary_left, mode_l, beta_l );
        util::logroot << "BFBT weights rebuilt: scaling " << mode << " (left " << mode_l << "), beta " << beta_r << " (left "
                      << beta_l << "), l2 norm of D^-1 " << linalg::norm_2( bfbt_->inverse_diagonal );
        if ( bfbt_->own_left )
            util::logroot << ", of C^-1 " << linalg::norm_2( bfbt_->inverse_left );
        util::logroot << std::endl;

        if ( sp.schur_bfbt_mg == 2 )
        {
            std::shared_ptr< BfbtKMG > mg_right = build_bfbt_kmg( bfbt_->inverse_diagonal, mode, beta_r );
            std::shared_ptr< BfbtKMG > mg_left =
                bfbt_->own_left ? build_bfbt_kmg( bfbt_->inverse_left, mode_l, beta_l ) : nullptr;
            bfbt_->mg = [mg_right, mg_left]( Vec& z, const Vec& r, const int side ) {
                auto& m = ( side == 1 && mg_left ) ? *mg_left : *mg_right;
                linalg::assign( z, ScalarType( 0 ) );
                linalg::solvers::solve( *m.mg, *m.A_fine, z, r );
            };
            util::logroot << "BFBT: K V-cycle (true operators) built" << std::endl;
        }
    }

    /// --stokes-schur-bfbt-selftest N: apply the true Schur complement S = B A^-1 G (A solved with N V-cycles)
    /// to smooth pressure modes q, then the base Schur preconditioners (1/eta mass, and BFBT if on): an exact
    /// preconditioner returns q. With BFBT also the discrete-gradient check |D^-1 G q - grad q| for q = z
    /// (sensitive to the fine/coarse wedge pairing of the gradient).
    void bfbt_selftest()
    {
        const int n_v = prm_.stokes_solver_parameters.schur_bfbt_selftest;
        if ( n_v <= 0 || bfbt_selftest_done_ || !prec_11_ )
            return;
        bfbt_selftest_done_ = true;
        using Vec           = linalg::VectorW1Scalar< ScalarType >;
        using VVec          = linalg::VectorW1Vec< ScalarType >;
        const auto pv       = [&]( const std::string& name ) {
            return Vec( name, *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        };
        const auto vv = [&]( const std::string& name ) {
            return VVec( name, *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        };
        Vec  q = pv( "st_q" ), sq = pv( "st_sq" ), y = pv( "st_y" ), ones = pv( "st_ones" );
        VVec t = vv( "st_t" ), u = vv( "st_u" ), res = vv( "st_res" );
        linalg::assign( ones, ScalarType( 1 ) );
        const ScalarType n     = linalg::dot( ones, ones );
        const auto       xs    = coords_shell_[pressure_level_];
        const auto       rr    = coords_radii_[pressure_level_];
        const double     r_min = prm_.mesh_parameters.radius_min, r_max = prm_.mesh_parameters.radius_max;
        const char*      names[7] = { "z (degree 1, radially constant)", "radial linear", "x*y (degree 2)", "z*rho",
                                      "degree 8 sectoral", "cos(pi rho)", "degree 8 * cos(pi rho)" };
        auto       A = K_->block_11();
        auto       G = K_->block_12();
        auto       B = K_->block_21();
        const auto remove_mean = [&]( Vec& v ) {
            const ScalarType mean = linalg::dot( v, ones ) / n;
            linalg::lincomb( v, { 1.0, -mean }, { v, ones } );
        };
        // The V-cycle may be set up for x = 0 calls only (GCR); the repeated A solves below start from x != 0.
        prec_11_->set_zero_initial_guess( false );
        auto base = inv_lumped_pmass_->base();
        util::logroot << "BFBT selftest: S = B A^-1 G with " << n_v << " V-cycles per A solve" << std::endl;
        for ( int mode = 0; mode < 7; mode++ )
        {
            const auto qd = q.grid_data();
            Kokkos::parallel_for(
                "bfbt_selftest_q",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { qd.extent( 0 ), qd.extent( 1 ), qd.extent( 2 ), qd.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                    const double x = xs( s, i, j, 0 ), yy = xs( s, i, j, 1 ), z = xs( s, i, j, 2 );
                    const double rho = ( rr( s, k ) - r_min ) / ( r_max - r_min );
                    const double pi  = 3.14159265358979323846;
                    const double sec = Kokkos::cos( 8.0 * Kokkos::atan2( yy, x ) ) * Kokkos::pow( 1.0 - z * z, 4.0 );
                    double       v   = 0;
                    if ( mode == 0 )
                        v = z;
                    if ( mode == 1 )
                        v = rho;
                    if ( mode == 2 )
                        v = x * yy;
                    if ( mode == 3 )
                        v = z * rho;
                    if ( mode == 4 )
                        v = sec;
                    if ( mode == 5 )
                        v = Kokkos::cos( pi * rho );
                    if ( mode == 6 )
                        v = sec * Kokkos::cos( pi * rho );
                    qd( s, i, j, k ) = v;
                } );
            Kokkos::fence();
            remove_mean( q );
            linalg::apply( G, q, t );
            linalg::assign( u, ScalarType( 0 ) );
            for ( int it = 0; it < n_v; it++ )
                linalg::solvers::solve( *prec_11_, A, u, t );
            linalg::apply( A, u, res );
            linalg::lincomb( res, { 1.0, -1.0 }, { t, res } );
            const ScalarType a_res = linalg::norm_2( res ) / linalg::norm_2( t );
            linalg::apply( B, u, sq );
            const ScalarType qq     = linalg::dot( q, q );
            const auto       report = [&]( const char* what ) {
                remove_mean( y );
                const ScalarType rq = linalg::dot( q, y ) / qq;
                linalg::lincomb( y, { 1.0, -1.0 }, { y, q } );
                util::logroot << "BFBT selftest mode " << mode << " [" << names[mode] << "] " << what
                              << ": (q, P S q)/(q, q) = " << rq << ", |P S q - q|/|q| = " << std::sqrt( linalg::dot( y, y ) / qq )
                              << " (A residual " << a_res << ")" << std::endl;
            };
            if ( base )
                base->enabled = false;
            inv_lumped_pmass_->apply_base( y, sq );
            report( "lumped mass" );
            if ( base )
            {
                base->enabled = true;
                inv_lumped_pmass_->apply_base( y, sq );
                report( "BFBT" );
            }
            if ( mode == 0 && bfbt_ )
            {
                // Discrete gradient of q = z against the analytic one (tangential part of e_z over r).
                VVec       va = vv( "st_va" ), vh = vv( "st_vh" ), dd = vv( "st_dd" );
                const auto xv  = coords_shell_[velocity_level_];
                const auto rv2 = coords_radii_[velocity_level_];
                for ( int d = 0; d < 3; d++ )
                {
                    const auto dst = va.grid_data().comp_[d];
                    Kokkos::parallel_for(
                        "bfbt_selftest_va",
                        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                            { 0, 0, 0, 0 }, { dst.extent( 0 ), dst.extent( 1 ), dst.extent( 2 ), dst.extent( 3 ) } ),
                        KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                            const double z  = xv( s, i, j, 2 );
                            const double xd = xv( s, i, j, d );
                            dst( s, i, j, k ) = ( ( d == 2 ? 1.0 : 0.0 ) - z * xd ) / rv2( s, k );
                        } );
                }
                Kokkos::fence();
                // Plain q = z (not mean-free: the gradient of the constant part vanishes anyway).
                Kokkos::parallel_for(
                    "bfbt_selftest_qz",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { qd.extent( 0 ), qd.extent( 1 ), qd.extent( 2 ), qd.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k ) { qd( s, i, j, k ) = xs( s, i, j, 2 ); } );
                Kokkos::fence();
                linalg::apply( G, q, vh );
                // Lumped (unweighted) velocity mass: D^-1 G q ~ grad q in the interior.
                VVec minv = vv( "st_minv" );
                linalg::assign( res, ScalarType( 1 ) );
                linalg::apply( *M_, res, minv );
                linalg::invert_entries( minv );
                linalg::scale_in_place( vh, minv );
                linalg::lincomb( dd, { 1.0, -1.0 }, { vh, va } );
                // Interior nodes only (away from the Dirichlet-zeroed boundary rows).
                const auto   d0 = dd.grid_data().comp_[0], d1 = dd.grid_data().comp_[1], d2 = dd.grid_data().comp_[2];
                const auto   a0v = va.grid_data().comp_[0], a1v = va.grid_data().comp_[1], a2v = va.grid_data().comp_[2];
                const auto   own = ownership_mask_[velocity_level_];
                double       sums[2] = { 0, 0 };
                Kokkos::parallel_reduce(
                    "bfbt_selftest_gradcheck",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { d0.extent( 0 ), d0.extent( 1 ), d0.extent( 2 ), d0.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int s, int i, int j, int k, double& e, double& g ) {
                        if ( !util::has_flag( own( s, i, j, k ), grid::NodeOwnershipFlag::OWNED ) )
                            return;
                        const double rho = ( rv2( s, k ) - r_min ) / ( r_max - r_min );
                        if ( rho < 0.25 || rho > 0.75 )
                            return;
                        e += d0( s, i, j, k ) * d0( s, i, j, k ) + d1( s, i, j, k ) * d1( s, i, j, k ) +
                             d2( s, i, j, k ) * d2( s, i, j, k );
                        g += a0v( s, i, j, k ) * a0v( s, i, j, k ) + a1v( s, i, j, k ) * a1v( s, i, j, k ) +
                             a2v( s, i, j, k ) * a2v( s, i, j, k );
                    },
                    Kokkos::Sum< double >( sums[0] ),
                    Kokkos::Sum< double >( sums[1] ) );
                MPI_Allreduce( MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                util::logroot << "BFBT selftest gradient check (q = z, interior rho in [0.25, 0.75]): |M^-1 G q - grad q|^2 / "
                                 "|grad q|^2 = "
                              << sums[0] / sums[1] << " (geometric pairing: O(h^2); legacy centre pairing: O(1))" << std::endl;
            }
        }
        if ( base )
            base->enabled = true;
        prec_11_->set_zero_initial_guess(
            ( prm_.stokes_solver_parameters.viscous_pc_gcr_steps > 0 || prm_.stokes_solver_parameters.viscous_pc_zero_guess ) &&
            prm_.stokes_solver_parameters.mg_precision == MGPrecision::DOUBLE );
    }



    /// agent HB: --stokes-schur-mass-fine 1: lumped diagonal = R ( lumped M_p(1/eta_fine) on the velocity level ).
    void schur_mass_from_fine( linalg::VectorW1Scalar< ScalarType >& lumped )
    {
        if ( prm_.stokes_solver_parameters.schur_mass_fine <= 0 )
            return;
        using Vec = linalg::VectorW1Scalar< ScalarType >;
        Vec k( "hb_kf", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        Vec ones( "hb_of", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        Vec lm( "hb_lmf", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        linalg::assign( k, eta_[velocity_level_] );
        linalg::invert_entries( k );
        PressureMass mass( *domains_[velocity_level_], coords_shell_[velocity_level_], coords_radii_[velocity_level_], k.grid_data(), false );
        mass.set_lumped_diagonal( true );
        linalg::assign( ones, ScalarType( 1 ) );
        linalg::apply( mass, ones, lm );
        fe::wedge::operators::shell::RestrictionConstant< ScalarType > restriction( *domains_[pressure_level_] );
        linalg::apply( restriction, lm, lumped );
        util::logroot << "HB: Schur pressure mass from the fine 1/eta (velocity level, restricted)" << std::endl;
    }

    /// agent HB: --stokes-schur-ritz-diag N (see parameters.hpp).
    void schur_ritz_diag()
    {
        const auto& sp = prm_.stokes_solver_parameters;
        const int   N  = sp.schur_ritz_diag;
        if ( N <= 0 || schur_ritz_done_ || !prec_11_ )
            return;
        schur_ritz_done_ = true;
        using Vec        = linalg::VectorW1Scalar< ScalarType >;
        const auto pv    = [&]( const std::string& name ) {
            return Vec( name, *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        };
        Vec  b = pv( "rz_b" ), r = pv( "rz_r" ), z = pv( "rz_z" ), p = pv( "rz_p" ), q = pv( "rz_q" ), ones = pv( "rz_ones" );
        linalg::VectorW1Vec< ScalarType > tu( "rz_tu", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        linalg::VectorW1Vec< ScalarType > tv( "rz_tv", *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        linalg::assign( ones, ScalarType( 1 ) );
        const ScalarType n           = linalg::dot( ones, ones );
        const auto       remove_mean = [&]( Vec& v ) {
            const ScalarType m = linalg::dot( v, ones ) / n;
            linalg::lincomb( v, { 1.0, -m }, { v, ones } );
        };
        prec_11_->set_zero_initial_guess( false );
        auto vcycle = std::make_shared< linalg::solvers::ForwardingPrecImpl< Viscous, PrecVisc > >( *prec_11_ );
        auto ainv   = make_exact_velocity_preconditioner( vcycle, sp.schur_ritz_diag_atol, "Ritz diag A^-1" );
        auto A      = K_->block_11();
        auto G      = K_->block_12();
        auto B      = K_->block_21();
        long n_s    = 0;
        const auto apply_S = [&]( const Vec& in, Vec& out ) {
            linalg::apply( G, in, tu );
            ainv->solve_impl( A, tv, tu );
            linalg::apply( B, tv, out );
            ++n_s;
        };
        {
            const auto xs = coords_shell_[pressure_level_];
            const auto rr = coords_radii_[pressure_level_];
            const auto bd = b.grid_data();
            Kokkos::parallel_for(
                "rz_rand",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { bd.extent( 0 ), bd.extent( 1 ), bd.extent( 2 ), bd.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                    const double h = Kokkos::sin( 12.9898 * xs( s, i, j, 0 ) + 78.233 * xs( s, i, j, 1 ) + 37.719 * xs( s, i, j, 2 ) +
                                                  311.7 * rr( s, k ) ) *
                                     43758.5453;
                    bd( s, i, j, k ) = h - Kokkos::floor( h ) - 0.5;
                } );
            Kokkos::fence();
        }
        remove_mean( b );
        auto base = inv_lumped_pmass_->base();
        for ( int which = 0; which < ( base ? 2 : 1 ); which++ )
        {
            if ( base )
                base->enabled = ( which == 1 );
            const char* name = which == 0 ? "lumped 1/eta mass" : "base (w-BFBT)";
            const double t0  = MPI_Wtime();
            linalg::assign( r, b );
            const double r0 = std::sqrt( linalg::dot( r, r ) );
            inv_lumped_pmass_->apply_base( z, r );
            remove_mean( z );
            linalg::assign( p, z );
            double                rzv = linalg::dot( r, z );
            std::vector< double > alpha, beta;
            int                   nonpos = 0, it6 = -1, it3 = -1;
            std::string           hist;
            for ( int it = 0; it < N; ++it )
            {
                apply_S( p, q );
                const double pq = linalg::dot( p, q );
                if ( !( pq > 0 ) )
                    nonpos++;
                if ( !( std::abs( pq ) > 0 ) || !std::isfinite( pq ) )
                    break;
                const double a = rzv / pq;
                alpha.push_back( a );
                linalg::lincomb( r, { 1.0, -a }, { r, q } );
                remove_mean( r );
                const double rel = std::sqrt( linalg::dot( r, r ) ) / r0;
                if ( it3 < 0 && rel < 1e-3 )
                    it3 = it + 1;
                if ( it6 < 0 && rel < 1e-6 )
                    it6 = it + 1;
                if ( it % 5 == 4 )
                {
                    char buf[48];
                    std::snprintf( buf, sizeof( buf ), " %d:%.2e", it + 1, rel );
                    hist += buf;
                }
                inv_lumped_pmass_->apply_base( z, r );
                remove_mean( z );
                const double rz_new = linalg::dot( r, z );
                if ( !( rz_new > 0 ) )
                    nonpos++;
                const double bt = rz_new / rzv;
                beta.push_back( bt );
                rzv = rz_new;
                linalg::lincomb( p, { 1.0, bt }, { z, p } );
                if ( rel < 1e-10 )
                    break;
            }
            const int             k = static_cast< int >( alpha.size() );
            std::vector< double > d( k ), e( k > 0 ? k - 1 : 0 );
            for ( int j = 0; j < k; j++ )
            {
                d[j] = 1.0 / alpha[j] + ( j > 0 ? beta[j - 1] / alpha[j - 1] : 0.0 );
                if ( j + 1 < k )
                    e[j] = std::sqrt( std::abs( beta[j] ) ) / alpha[j];
            }
            const auto ev = PrecSchur::tridiagonal_eigenvalues( d, e );
            util::logroot << "HB Ritz diag [" << name << "] " << k << " PCG steps on S = B A^-1 G (A to " << sp.schur_ritz_diag_atol
                          << "), non-positive " << nonpos << ", steps to 1e-3 / 1e-6: " << it3 << " / " << it6 << ", "
                          << MPI_Wtime() - t0 << " s" << std::endl;
            util::logroot << "HB Ritz diag [" << name << "] residual history:" << hist << std::endl;
            util::logroot << "HB Ritz diag [" << name << "] Ritz values:";
            for ( int j = 0; j < k; j++ )
                if ( j < 10 || j >= k - 10 )
                    util::logroot << " " << ev[j];
                else if ( j == 10 )
                    util::logroot << " ...";
            if ( k > 0 )
                util::logroot << " | lambda_min " << ev[0] << " lambda_max " << ev[k - 1] << " condition " << ev[k - 1] / ev[0];
            util::logroot << std::endl;
        }
        if ( base )
            base->enabled = true;
        prec_11_->set_zero_initial_guess(
            ( prm_.stokes_solver_parameters.viscous_pc_gcr_steps > 0 || prm_.stokes_solver_parameters.viscous_pc_zero_guess ) &&
            prm_.stokes_solver_parameters.mg_precision == MGPrecision::DOUBLE );
    }

    /// --stokes-schur-mass-mode 1/2: constant weight mean(1/eta) instead of 1/eta in the pressure mass.
    void apply_schur_mass_mode_weight()
    {
        if ( prm_.stokes_solver_parameters.schur_mass_mode < 1 )
            return;
        linalg::VectorW1Scalar< ScalarType > ones( "schur_mode_ones", *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        linalg::assign( ones, ScalarType( 1 ) );
        const ScalarType mean = linalg::dot( k_pm_, ones ) / linalg::dot( ones, ones );
        linalg::assign( k_pm_, mean );
        util::logroot << "Schur mass mode " << prm_.stokes_solver_parameters.schur_mass_mode
                      << ": constant weight mean(1/eta) = " << mean << std::endl;
    }

    /// --stokes-schur-mass-mode 2: replace the lumped mass diagonal by its mean (scaled identity).
    void apply_schur_mass_mode_diagonal()
    {
        if ( prm_.stokes_solver_parameters.schur_mass_mode < 2 )
            return;
        linalg::VectorW1Scalar< ScalarType > ones( "schur_mode_ones", *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        linalg::assign( ones, ScalarType( 1 ) );
        const ScalarType mean = linalg::dot( lumped_diagonal_pmass_, ones ) / linalg::dot( ones, ones );
        linalg::assign( lumped_diagonal_pmass_, mean );
        util::logroot << "Schur mass mode 2: scaled identity, diagonal = " << mean << std::endl;
    }

    // ---- search2 CLEAN-H mission 16 (S2_AONLY 1): velocity-only measurement. PCG on A u = r_u (momentum part of the
    // initial Stokes residual, rotations projected out under fs/fs) preconditioned by ONE velocity V-cycle (prec_11_
    // hierarchy), to S2_AONLY_TOL (1e-6). Prints steps, seconds, the Lanczos extreme eigenvalues of the preconditioned
    // operator (kappa) and the smallest Ritz values; S2_AONLY_RITZ k (default 3): second identical pass assembles the k
    // smallest Ritz vectors (error modes) and prints cx_mode_stats_/h12_stats_ for them. S2_AONLY_LMAX 1: per level
    // power estimate of lambda_max(D^-1 A) with 10 vs 50 steps. S2_AONLY_NOPROJ 1: no rotation projection. The Stokes
    // solve is skipped. Default off.
    std::shared_ptr< typename VelPrecHandle::Impl > aonly_vc_;

    // ---- search2 CLEAN-H m17 (all default off) ------------------------------------------------------------------
    // S2_VLINE m (1 radial-line block-tridiagonal 3x3 solve per interior lateral node, 2 nodal 3x3 block Jacobi) as the
    // preconditioner of the velocity V-cycle Chebyshev smoothers (prec_11_) on the finest S2_VLINE_LEVELS levels;
    // S2_VLINE_SIDE 0 pre+post, 1 pre only, 2 post only (the other side keeps D^-1). Lateral subdomain-edge nodes and
    // radial subdomain interfaces keep D^-1 (copy of MonolithicStokesMultigrid::line_build/line_apply).
    // S2_WCYC g (S2_WCYC_LEV n): g coarse corrections on the finest n levels (W-cycle for g = 2).
    // S2_AONLY_DEFL bits (velocity bed only): 1 materialised S2_BLK rigid cluster vectors, 2 lid toroidal vectors
    // (S2_LID_LMAX, S2_LID_NR, S2_LID_RJ, S2_LID_T0); balanced two-level preconditioner
    // P = (I - QA) M (I - AQ) + Q, Q = Z (Z^T A Z)^+ Z^T, in the AONLY PCG.
    struct VLine
    {
        int                                                 lvl = 0, mode = 1;
        bool                                                ok  = false;
        Kokkos::View< double***** >                         F;
        Kokkos::View< int* >                                sd;
        std::optional< linalg::VectorW1Vec< ScalarType > > zero, mones;
    };
    std::vector< std::shared_ptr< VLine > > vline_;
    std::vector< Smoother >                  smoothers_post_v_;

    void vline_build_( VLine& L )
    {
        util::Timer t( "s2_vline_build" );
        const int   vl   = L.lvl;
        Viscous&    Aop  = ( vl == num_levels_ - 1 ) ? A_pc() : A_c_[vl];
        linalg::VectorW1Vec< ScalarType > q( "vline_q", *domains_[vl], ownership_mask_[vl] );
        linalg::VectorW1Vec< ScalarType > z( "vline_z", *domains_[vl], ownership_mask_[vl] );
        const auto q0 = q.grid_data().comp_[0];
        const int  n0 = q0.extent( 0 ), n1 = q0.extent( 1 ), n2 = q0.extent( 2 ), n3 = q0.extent( 3 );
        Kokkos::View< double***** > col( "vline_col", n0, n1, n2, n3, 27 );
        for ( int c = 0; c < 3; ++c )
            for ( int cx = 0; cx < 2; ++cx )
                for ( int cy = 0; cy < 2; ++cy )
                    for ( int cr = 0; cr < 3; ++cr )
                    {
                        for ( int d = 0; d < 3; ++d )
                        {
                            const auto qd = q.grid_data().comp_[d];
                            Kokkos::parallel_for(
                                "vline_probe",
                                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { n0, n1, n2, n3 } ),
                                KOKKOS_LAMBDA( int a, int i, int j, int k ) {
                                    qd( a, i, j, k ) = ( d == c && i % 2 == cx && j % 2 == cy && k % 3 == cr ) ? 1 : 0;
                                } );
                        }
                        Kokkos::fence();
                        linalg::apply( Aop, q, z );
                        const auto z0 = z.grid_data().comp_[0];
                        const auto z1 = z.grid_data().comp_[1];
                        const auto z2 = z.grid_data().comp_[2];
                        Kokkos::parallel_for(
                            "vline_read",
                            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { n0, n1, n2, n3 } ),
                            KOKKOS_LAMBDA( int a, int i, int j, int k ) {
                                if ( i % 2 != cx || j % 2 != cy || k % 3 != cr )
                                    return;
                                for ( int o = -1; o <= 1; ++o )
                                {
                                    const int  kk = k + o;
                                    const bool in = kk >= 0 && kk < n3;
                                    col( a, i, j, k, ( o + 1 ) * 9 + 0 * 3 + c ) = in ? double( z0( a, i, j, kk ) ) : 0.0;
                                    col( a, i, j, k, ( o + 1 ) * 9 + 1 * 3 + c ) = in ? double( z1( a, i, j, kk ) ) : 0.0;
                                    col( a, i, j, k, ( o + 1 ) * 9 + 2 * 3 + c ) = in ? double( z2( a, i, j, kk ) ) : 0.0;
                                }
                            } );
                        Kokkos::fence();
                    }
        // physical radial ends per subdomain from the boundary flags (no communication: coarse levels may be agglomerated)
        L.sd = Kokkos::View< int* >( "vline_sd", n0 );
        {
            const auto sd   = L.sd;
            const auto mask = boundary_mask_[vl];
            Kokkos::parallel_for(
                "vline_sd", n0, KOKKOS_LAMBDA( int a ) {
                    sd( a ) = ( util::has_flag( mask( a, 0, 0, 0 ), grid::shell::ShellBoundaryFlag::CMB ) ? 1 : 0 ) |
                              ( util::has_flag( mask( a, 0, 0, n3 - 1 ), grid::shell::ShellBoundaryFlag::SURFACE ) ? 2 : 0 );
                } );
            Kokkos::fence();
        }
        L.F            = Kokkos::View< double***** >( "vline_f", n0, n3, 27, n1, n2 );
        const auto F   = L.F;
        const auto sdf = L.sd;
        const int  mode = L.mode;
        Kokkos::parallel_for(
            "vline_factor",
            Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >( { 0, 0, 0 }, { n0, n1, n2 } ),
            KOKKOS_LAMBDA( int a, int i, int j ) {
                const bool interior = i > 0 && j > 0 && i < n1 - 1 && j < n2 - 1;
                const int  r0 = ( sdf( a ) & 1 ) ? 0 : 1, r1 = ( sdf( a ) & 2 ) ? n3 - 1 : n3 - 2;
                for ( int k = 0; k < n3; ++k )
                    F( a, k, 0, i, j ) = 0.0;
                if ( !interior )
                    return;
                double Cp[9] = { 0 };
                for ( int k = r0; k <= r1; ++k )
                {
                    double M[9], Lb[9];
                    for ( int e = 0; e < 9; ++e )
                    {
                        M[e]  = col( a, i, j, k, 9 + e );
                        Lb[e] = ( mode == 1 && k > r0 ) ? col( a, i, j, k - 1, 18 + e ) : 0.0;
                    }
                    for ( int r = 0; r < 3; ++r )
                        for ( int c = 0; c < 3; ++c )
                        {
                            double sacc = 0;
                            for ( int m = 0; m < 3; ++m )
                                sacc += Lb[r * 3 + m] * Cp[m * 3 + c];
                            M[r * 3 + c] -= sacc;
                        }
                    const double det = M[0] * ( M[4] * M[8] - M[5] * M[7] ) - M[1] * ( M[3] * M[8] - M[5] * M[6] ) +
                                       M[2] * ( M[3] * M[7] - M[4] * M[6] );
                    if ( !( det != 0 ) )
                    {
                        for ( int kk = 0; kk < n3; ++kk )
                            F( a, kk, 0, i, j ) = 0.0;
                        return;
                    }
                    double Mi[9];
                    Mi[0] = ( M[4] * M[8] - M[5] * M[7] ) / det;
                    Mi[1] = ( M[2] * M[7] - M[1] * M[8] ) / det;
                    Mi[2] = ( M[1] * M[5] - M[2] * M[4] ) / det;
                    Mi[3] = ( M[5] * M[6] - M[3] * M[8] ) / det;
                    Mi[4] = ( M[0] * M[8] - M[2] * M[6] ) / det;
                    Mi[5] = ( M[2] * M[3] - M[0] * M[5] ) / det;
                    Mi[6] = ( M[3] * M[7] - M[4] * M[6] ) / det;
                    Mi[7] = ( M[1] * M[6] - M[0] * M[7] ) / det;
                    Mi[8] = ( M[0] * M[4] - M[1] * M[3] ) / det;
                    double Cn[9] = { 0 };
                    if ( mode == 1 && k < r1 )
                        for ( int r = 0; r < 3; ++r )
                            for ( int c = 0; c < 3; ++c )
                            {
                                double sacc = 0;
                                for ( int m = 0; m < 3; ++m )
                                    sacc += Mi[r * 3 + m] * col( a, i, j, k + 1, 0 + m * 3 + c );
                                Cn[r * 3 + c] = sacc;
                            }
                    for ( int e = 0; e < 9; ++e )
                    {
                        F( a, k, e, i, j )      = Mi[e];
                        F( a, k, 9 + e, i, j )  = Cn[e];
                        F( a, k, 18 + e, i, j ) = Lb[e];
                        Cp[e]                   = Cn[e];
                    }
                    if ( F( a, k, 0, i, j ) == 0.0 )
                        F( a, k, 0, i, j ) = 1e-30;
                }
            } );
        Kokkos::fence();
        L.ok = true;
        util::logroot << "S2_VLINE level " << vl << " built (mode " << mode << ")" << std::endl;
    }

    /// z <- P z (bv == nullptr) or z <- P (b - z)
    void vline_apply_( VLine& L, linalg::VectorW1Vec< ScalarType >& zv, const linalg::VectorW1Vec< ScalarType >* bv )
    {
        if ( !L.ok )
            vline_build_( L );
        util::Timer t( "s2_vline_apply" );
        const int  vl  = L.lvl;
        const auto F   = L.F;
        const auto sdf = L.sd;
        const auto z0 = zv.grid_data().comp_[0], z1 = zv.grid_data().comp_[1], z2 = zv.grid_data().comp_[2];
        const auto d0 = inverse_diagonals_[vl].grid_data().comp_[0], d1 = inverse_diagonals_[vl].grid_data().comp_[1],
                   d2 = inverse_diagonals_[vl].grid_data().comp_[2];
        const int  n0 = z0.extent( 0 ), n1 = z0.extent( 1 ), n2 = z0.extent( 2 ), n3 = z0.extent( 3 );
        const bool has_b = bv != nullptr;
        const auto b0 = has_b ? bv->grid_data().comp_[0] : z0, b1 = has_b ? bv->grid_data().comp_[1] : z1,
                   b2 = has_b ? bv->grid_data().comp_[2] : z2;
        Kokkos::parallel_for(
            "vline_fallback",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { n0, n3, n1, n2 } ),
            KOKKOS_LAMBDA( int a, int k, int i, int j ) {
                const int  r0 = ( sdf( a ) & 1 ) ? 0 : 1, r1 = ( sdf( a ) & 2 ) ? n3 - 1 : n3 - 2;
                const bool line = F( a, r0, 0, i, j ) != 0;
                if ( !line || k < r0 || k > r1 )
                {
                    if ( has_b )
                    {
                        z0( a, i, j, k ) = d0( a, i, j, k ) * ( b0( a, i, j, k ) - z0( a, i, j, k ) );
                        z1( a, i, j, k ) = d1( a, i, j, k ) * ( b1( a, i, j, k ) - z1( a, i, j, k ) );
                        z2( a, i, j, k ) = d2( a, i, j, k ) * ( b2( a, i, j, k ) - z2( a, i, j, k ) );
                    }
                    else
                    {
                        z0( a, i, j, k ) *= d0( a, i, j, k );
                        z1( a, i, j, k ) *= d1( a, i, j, k );
                        z2( a, i, j, k ) *= d2( a, i, j, k );
                    }
                }
            } );
        Kokkos::parallel_for(
            "vline_apply",
            Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >( { 0, 0, 0 }, { n0, n1, n2 } ),
            KOKKOS_LAMBDA( int a, int i, int j ) {
                const int r0 = ( sdf( a ) & 1 ) ? 0 : 1, r1 = ( sdf( a ) & 2 ) ? n3 - 1 : n3 - 2;
                if ( F( a, r0, 0, i, j ) == 0 )
                    return;
                double yp[3] = { 0, 0, 0 };
                for ( int k = r0; k <= r1; ++k )
                {
                    double b[3] = { double( z0( a, i, j, k ) ), double( z1( a, i, j, k ) ), double( z2( a, i, j, k ) ) };
                    if ( has_b )
                    {
                        b[0] = double( b0( a, i, j, k ) ) - b[0];
                        b[1] = double( b1( a, i, j, k ) ) - b[1];
                        b[2] = double( b2( a, i, j, k ) ) - b[2];
                    }
                    for ( int r = 0; r < 3; ++r )
                        for ( int m = 0; m < 3; ++m )
                            b[r] -= F( a, k, 18 + r * 3 + m, i, j ) * yp[m];
                    double y[3];
                    for ( int r = 0; r < 3; ++r )
                        y[r] = F( a, k, r * 3, i, j ) * b[0] + F( a, k, r * 3 + 1, i, j ) * b[1] + F( a, k, r * 3 + 2, i, j ) * b[2];
                    z0( a, i, j, k ) = y[0];
                    z1( a, i, j, k ) = y[1];
                    z2( a, i, j, k ) = y[2];
                    yp[0] = y[0];
                    yp[1] = y[1];
                    yp[2] = y[2];
                }
                double xn[3] = { 0, 0, 0 };
                for ( int k = r1; k >= r0; --k )
                {
                    double x[3] = { double( z0( a, i, j, k ) ), double( z1( a, i, j, k ) ), double( z2( a, i, j, k ) ) };
                    for ( int r = 0; r < 3; ++r )
                        for ( int m = 0; m < 3; ++m )
                            x[r] -= F( a, k, 9 + r * 3 + m, i, j ) * xn[m];
                    z0( a, i, j, k ) = x[0];
                    z1( a, i, j, k ) = x[1];
                    z2( a, i, j, k ) = x[2];
                    xn[0] = x[0];
                    xn[1] = x[1];
                    xn[2] = x[2];
                }
            } );
        Kokkos::fence();
    }

    void vline_install_()
    {
        const int mode = int( aonly_env_( "S2_VLINE", 0 ) );
        if ( mode <= 0 )
            return;
        const int nl   = int( aonly_env_( "S2_VLINE_LEVELS", 1 ) );
        const int side = int( aonly_env_( "S2_VLINE_SIDE", 0 ) );
        smoothers_post_v_ = smoothers_;
        for ( int level = std::max( 1, num_levels_ - nl ); level < num_levels_; ++level )
        {
            if ( domains_[level]->comm() == MPI_COMM_NULL )
                continue;
            auto L  = std::make_shared< VLine >();
            L->lvl  = level;
            L->mode = mode;
            L->zero.emplace( "vline_zero", *domains_[level], ownership_mask_[level] );
            L->mones.emplace( "vline_mones", *domains_[level], ownership_mask_[level] );
            linalg::assign( *L->zero, ScalarType( 0 ) );
            linalg::assign( *L->mones, ScalarType( -1 ) );
            vline_.push_back( L );
            auto p  = [this, L]( linalg::VectorW1Vec< ScalarType >& z ) { vline_apply_( *L, z, nullptr ); };
            auto pr = [this, L]( linalg::VectorW1Vec< ScalarType >& z, const linalg::VectorW1Vec< ScalarType >& b ) {
                vline_apply_( *L, z, &b );
            };
            if ( side != 2 )
                smoothers_[level].set_preconditioner( p, pr, *L->zero, *L->mones );
            if ( side != 1 )
                smoothers_post_v_[level].set_preconditioner( p, pr, *L->zero, *L->mones );
        }
        util::logroot << "S2_VLINE " << mode << " on the finest " << nl << " levels, side " << side << std::endl;
    }

    // ---- deflation for the AONLY bed
    std::vector< linalg::VectorW1Vec< ScalarType > > dz_;
    Eigen::MatrixXd                                   dEinv_;
    std::optional< linalg::VectorW1Vec< ScalarType > > dz_t1_, dz_t2_, dz_t3_;

    Eigen::VectorXd dz_dots_( const linalg::VectorW1Vec< ScalarType >& v )
    {
        const int       n = int( dz_.size() );
        Eigen::VectorXd out = Eigen::VectorXd::Zero( n );
        for ( int o = 0; o < n; o += 16 )
        {
            std::vector< const linalg::VectorW1Vec< ScalarType >* > xs;
            for ( int i = o; i < std::min( n, o + 16 ); ++i )
                xs.push_back( &dz_[i] );
            v.multi_dot_local( xs, out.data() + o );
        }
        MPI_Allreduce( MPI_IN_PLACE, out.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return out;
    }
    void dz_axpy_( linalg::VectorW1Vec< ScalarType >& v, const Eigen::VectorXd& c )
    {
        const int n = int( dz_.size() );
        for ( int o = 0; o < n; o += 16 )
        {
            std::vector< const linalg::VectorW1Vec< ScalarType >* > xs;
            std::vector< double >                                   cs;
            for ( int i = o; i < std::min( n, o + 16 ); ++i )
            {
                xs.push_back( &dz_[i] );
                cs.push_back( c( i ) );
            }
            v.multi_axpy( cs, xs );
        }
    }

    /// lid toroidal vectors: x_hat x grad(monomial of degree 1..lmax)(x_hat) times radial P1 hats in the lid
    void lid_vectors_()
    {
        const int  vl   = velocity_level_;
        const int  lmax = int( aonly_env_( "S2_LID_LMAX", 4 ) );
        const int  nr   = std::max( 1, int( aonly_env_( "S2_LID_NR", 3 ) ) );
        const auto cr   = coords_radii_[vl];
        const auto cs   = coords_shell_[vl];
        auto       hr   = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), cr );
        auto       he   = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), eta_[vl].grid_data() );
        double     mm[2] = { 1e300, 1e300 };
        for ( size_t a = 0; a < hr.extent( 0 ); ++a )
            for ( size_t k = 0; k < hr.extent( 1 ); ++k )
            {
                mm[0] = std::min( mm[0], double( hr( a, k ) ) );
                mm[1] = std::min( mm[1], -double( hr( a, k ) ) );
            }
        MPI_Allreduce( MPI_IN_PLACE, mm, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
        const double rmin = mm[0], rmax = -mm[1];
        const int    NB   = 256;
        std::vector< double > acc( 2 * NB, 0.0 );
        for ( size_t a = 0; a < he.extent( 0 ); ++a )
            for ( size_t i = 0; i < he.extent( 1 ); ++i )
                for ( size_t j = 0; j < he.extent( 2 ); ++j )
                    for ( size_t k = 0; k < he.extent( 3 ); ++k )
                    {
                        const int b = std::min( NB - 1, std::max( 0, int( ( double( hr( a, k ) ) - rmin ) / ( rmax - rmin ) * NB ) ) );
                        acc[b] += std::log10( std::max( 1e-300, double( he( a, i, j, k ) ) ) );
                        acc[NB + b] += 1;
                    }
        MPI_Allreduce( MPI_IN_PLACE, acc.data(), 2 * NB, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        std::vector< std::pair< double, double > > prof; // (radius fraction, mean log10 eta)
        for ( int b = 0; b < NB; ++b )
            if ( acc[NB + b] > 0 )
                prof.push_back( { ( b + 0.5 ) / NB, acc[b] / acc[NB + b] } );
        double fj = -1, best = 0;
        for ( size_t m = 1; m < prof.size(); ++m )
            if ( prof[m].first > 0.5 && prof[m].second - prof[m - 1].second > best )
            {
                best = prof[m].second - prof[m - 1].second;
                fj   = 0.5 * ( prof[m].first + prof[m - 1].first );
            }
        if ( aonly_env_( "S2_LID_RJ", -1 ) > 0 )
            fj = aonly_env_( "S2_LID_RJ", -1 );
        if ( fj < 0 )
            fj = 0.97;
        const double rj  = rmin + fj * ( rmax - rmin );
        const double H   = rmax - rj;
        const double t0  = rj - aonly_env_( "S2_LID_T0", 0.5 ) * H;
        util::logroot << "S2 lid: radial log10 eta drop " << best << " at radius fraction " << fj << ", lid thickness "
                      << H / ( rmax - rmin ) << ", t0 " << ( t0 - rmin ) / ( rmax - rmin ) << ", hats " << nr << ", lmax " << lmax
                      << std::endl;
        // knots t_0 < t_1 = rj < ... < t_nr = rmax
        std::vector< double > kn( nr + 1 );
        kn[0] = t0;
        for ( int h = 1; h <= nr; ++h )
            kn[h] = nr == 1 ? rj :rj + ( rmax - rj ) * double( h - 1 ) / double( nr - 1 );
        const bool dir_c = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                           grid::shell::BoundaryConditionFlag::DIRICHLET;
        const bool dir_s = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                           grid::shell::BoundaryConditionFlag::DIRICHLET;
        const auto bmask = boundary_mask_[vl];
        int        added = 0;
        for ( int l = 1; l <= lmax; ++l )
            for ( int ea = l; ea >= 0; --ea )
                for ( int eb = l - ea; eb >= 0; --eb )
                {
                    const int ec = l - ea - eb;
                    for ( int h = 1; h <= nr; ++h )
                    {
                        const double ta = kn[h - 1], tb = kn[h], tc = h < nr ? kn[h + 1] : 1e300;
                        const bool   ramp1 = nr == 1;
                        dz_.emplace_back( "s2_lid", *domains_[vl], ownership_mask_[vl] );
                        auto       g  = dz_.back().grid_data();
                        const auto g0 = g.comp_[0], g1 = g.comp_[1], g2 = g.comp_[2];
                        Kokkos::parallel_for(
                            "s2_lid_vec",
                            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                                { 0, 0, 0, 0 }, { int( g0.extent( 0 ) ), int( g0.extent( 1 ) ), int( g0.extent( 2 ) ), int( g0.extent( 3 ) ) } ),
                            KOKKOS_LAMBDA( int s, int i, int j, int k ) {
                                const double r = double( cr( s, k ) );
                                double       w = 0;
                                if ( ramp1 )
                                    w = r <= ta ? 0.0 : ( r >= tb ? 1.0 : ( r - ta ) / ( tb - ta ) );
                                else if ( r > ta && r <= tb )
                                    w = ( r - ta ) / ( tb - ta );
                                else if ( r > tb && r < tc )
                                    w = ( tc - r ) / ( tc - tb );
                                if ( r >= tb && tc > 1e299 )
                                    w = 1.0;
                                const bool d = ( dir_c && util::has_flag( bmask( s, i, j, k ), grid::shell::ShellBoundaryFlag::CMB ) ) ||
                                               ( dir_s && util::has_flag( bmask( s, i, j, k ), grid::shell::ShellBoundaryFlag::SURFACE ) );
                                if ( d )
                                    w = 0;
                                double x[3] = { double( cs( s, i, j, 0 ) ), double( cs( s, i, j, 1 ) ), double( cs( s, i, j, 2 ) ) };
                                const double nn = Kokkos::sqrt( x[0] * x[0] + x[1] * x[1] + x[2] * x[2] );
                                for ( int c = 0; c < 3; ++c )
                                    x[c] /= nn;
                                auto ip = []( double v, int e ) { double p = 1; for ( int q = 0; q < e; ++q ) p *= v; return p; };
                                const double gp[3] = { ea > 0 ? ea * ip( x[0], ea - 1 ) * ip( x[1], eb ) * ip( x[2], ec ) : 0.0,
                                                       eb > 0 ? eb * ip( x[0], ea ) * ip( x[1], eb - 1 ) * ip( x[2], ec ) : 0.0,
                                                       ec > 0 ? ec * ip( x[0], ea ) * ip( x[1], eb ) * ip( x[2], ec - 1 ) : 0.0 };
                                g0( s, i, j, k ) = ScalarType( w * ( x[1] * gp[2] - x[2] * gp[1] ) );
                                g1( s, i, j, k ) = ScalarType( w * ( x[2] * gp[0] - x[0] * gp[2] ) );
                                g2( s, i, j, k ) = ScalarType( w * ( x[0] * gp[1] - x[1] * gp[0] ) );
                            } );
                        Kokkos::fence();
                        if ( rotations_ )
                            rotations_->project( dz_.back() );
                        ++added;
                    }
                }
        util::logroot << "S2 lid: " << added << " toroidal lid vectors" << std::endl;
    }

    void defl_setup_( Viscous& A )
    {
        const int defl = int( aonly_env_( "S2_AONLY_DEFL", 0 ) );
        dz_.clear();
        if ( defl <= 0 )
            return;
        const int vl = velocity_level_;
        if ( defl & 1 )
        {
            const int nb = blk_c_ ? blk_cnm_ : int( blk_Z_.size() );
            for ( int i = 0; i < nb; ++i )
            {
                dz_.emplace_back( "s2_dblk", *domains_[vl], ownership_mask_[vl] );
                linalg::assign( dz_.back(), ScalarType( 0 ) );
                Eigen::VectorXd e = Eigen::VectorXd::Zero( nb );
                e( i )            = 1.0;
                blk_axpy_( dz_.back(), e );
            }
            util::logroot << "S2_AONLY_DEFL: " << nb << " rigid cluster vectors" << std::endl;
        }
        if ( defl & 2 )
            lid_vectors_();
        const int n = int( dz_.size() );
        if ( n == 0 )
            return;
        dz_t1_.emplace( "dz_t1", *domains_[vl], ownership_mask_[vl] );
        dz_t2_.emplace( "dz_t2", *domains_[vl], ownership_mask_[vl] );
        dz_t3_.emplace( "dz_t3", *domains_[vl], ownership_mask_[vl] );
        Eigen::MatrixXd E( n, n );
        for ( int i = 0; i < n; ++i )
        {
            linalg::apply( A, dz_[i], *dz_t1_ );
            E.col( i ) = dz_dots_( *dz_t1_ );
        }
        int rk = 0;
        dEinv_ = blk_pinv_( 0.5 * ( E + E.transpose() ), aonly_env_( "S2_DEFL_RTOL", 1e-10 ), rk );
        Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( 0.5 * ( E + E.transpose() ) );
        util::logroot << "S2_AONLY_DEFL: " << n << " vectors, E rank " << rk << ", eig " << es.eigenvalues().minCoeff() << " .. "
                      << es.eigenvalues().maxCoeff() << std::endl;
    }

    /// z = P r (zero initial z): plain V-cycle, or the balanced two-level preconditioner with dz_
    void aonly_M_( Viscous& A, linalg::VectorW1Vec< ScalarType >& z, const linalg::VectorW1Vec< ScalarType >& r )
    {
        linalg::assign( z, ScalarType( 0 ) );
        if ( dz_.empty() )
        {
            aonly_vc_->solve_impl( A, z, r );
            return;
        }
        auto&                 t1 = *dz_t1_;
        auto&                 t2 = *dz_t2_;
        auto&                 t3 = *dz_t3_;
        const Eigen::VectorXd c  = dEinv_ * dz_dots_( r );
        linalg::assign( t1, ScalarType( 0 ) );
        dz_axpy_( t1, c );
        linalg::apply( A, t1, t2 );
        linalg::lincomb( t3, { 1.0, -1.0 }, { r, t2 } );
        if ( rotations_ )
            rotations_->project( t3 );
        aonly_vc_->solve_impl( A, z, t3 );
        linalg::apply( A, z, t2 );
        const Eigen::VectorXd d = dEinv_ * dz_dots_( t2 );
        dz_axpy_( z, c - d );
    }


    static void aonly_jacobi_( int n, std::vector< double >& a, std::vector< double >& v )
    {
        v.assign( size_t( n ) * n, 0.0 );
        for ( int i = 0; i < n; ++i )
            v[size_t( i ) * n + i] = 1.0;
        for ( int sweep = 0; sweep < 60; ++sweep )
        {
            double off = 0;
            for ( int p = 0; p < n; ++p )
                for ( int q = p + 1; q < n; ++q )
                    off += a[size_t( p ) * n + q] * a[size_t( p ) * n + q];
            if ( off < 1e-30 )
                break;
            for ( int p = 0; p < n; ++p )
                for ( int q = p + 1; q < n; ++q )
                {
                    const double apq = a[size_t( p ) * n + q];
                    if ( std::abs( apq ) < 1e-300 )
                        continue;
                    const double app = a[size_t( p ) * n + p], aqq = a[size_t( q ) * n + q];
                    const double th = 0.5 * ( aqq - app ) / apq;
                    const double t  = ( th >= 0 ? 1.0 : -1.0 ) / ( std::abs( th ) + std::sqrt( th * th + 1.0 ) );
                    const double c = 1.0 / std::sqrt( t * t + 1.0 ), s = t * c;
                    for ( int k = 0; k < n; ++k )
                    {
                        const double akp = a[size_t( k ) * n + p], akq = a[size_t( k ) * n + q];
                        a[size_t( k ) * n + p] = c * akp - s * akq;
                        a[size_t( k ) * n + q] = s * akp + c * akq;
                    }
                    for ( int k = 0; k < n; ++k )
                    {
                        const double apk = a[size_t( p ) * n + k], aqk = a[size_t( q ) * n + k];
                        a[size_t( p ) * n + k] = c * apk - s * aqk;
                        a[size_t( q ) * n + k] = s * apk + c * aqk;
                    }
                    for ( int k = 0; k < n; ++k )
                    {
                        const double vkp = v[size_t( k ) * n + p], vkq = v[size_t( k ) * n + q];
                        v[size_t( k ) * n + p] = c * vkp - s * vkq;
                        v[size_t( k ) * n + q] = s * vkp + c * vkq;
                    }
                }
        }
    }

    static double aonly_env_( const char* n, const double d ) { const char* e = terra::s20_env( n ); return e ? std::atof( e ) : d; }

    void aonly_run_()
    {
        const auto make = [this]( const std::string& name ) {
            return linalg::VectorW1Vec< ScalarType >( name, *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        };
        Viscous&   A      = A_pc();
        const bool proj   = rotations_ && aonly_env_( "S2_AONLY_NOPROJ", 0 ) == 0;
        const bool projz  = rotations_ && aonly_env_( "S2_AONLY_PROJZ", 0 ) > 0;
        const double tol  = aonly_env_( "S2_AONLY_TOL", 1e-6 );
        const int  maxit  = int( aonly_env_( "S2_AONLY_MAXIT", 400 ) );
        const int  nritz  = int( aonly_env_( "S2_AONLY_RITZ", 3 ) );
        auto       b = make( "ao_b" ), x = make( "ao_x" ), r = make( "ao_r" ), z = make( "ao_z" ), p = make( "ao_p" ),
             q = make( "ao_q" );
        // b = momentum part of f - K u
        linalg::apply( *K_, stok_vecs_["u"], triangular_prec_tmp_ );
        linalg::lincomb( b, { 1.0, -1.0 }, { stok_vecs_["f"].block_1(), triangular_prec_tmp_.block_1() } );
        if ( aonly_env_( "S2_AONLY_RHS", 0 ) == 1 )
            linalg::assign( b, stok_vecs_["f"].block_1() );
        if ( proj )
            rotations_->project( b );

        defl_setup_( A ); // search2 CLEAN-H m17 (S2_AONLY_DEFL)
        if ( aonly_env_( "S2_AONLY_LMAX", 0 ) > 0 )
            for ( int level = 0; level < num_levels_; level++ )
            {
                if ( domains_[level]->comm() == MPI_COMM_NULL )
                    continue;
                VectorW1Vec< ScalarType > t1( "ao_pi1", *domains_[level], ownership_mask_[level] );
                VectorW1Vec< ScalarType > t2( "ao_pi2", *domains_[level], ownership_mask_[level] );
                auto& A_lvl = ( level == num_levels_ - 1 ) ? A : A_c_[level];
                linalg::DiagonallyScaledOperator< Viscous > dA( A_lvl, inverse_diagonals_[level] );
                const double l10 = linalg::solvers::power_iteration( dA, t1, t2, 10 );
                const double l50 = linalg::solvers::power_iteration( dA, t1, t2, 50 );
                util::logroot << "[AONLY lmax] level " << level << ": lambda_max(D^-1 A) power10 " << l10 << " power50 "
                              << l50 << " ratio " << l50 / l10 << " (smoother uses factor "
                              << prm_.stokes_solver_parameters.viscous_pc_cheby_lmax << " x its own estimate)" << std::endl;
            }

        std::vector< double > al, be;
        std::vector< std::vector< double > > yk; // pass 2: Ritz coefficients
        std::vector< linalg::VectorW1Vec< ScalarType > > W;
        int steps = 0;
        double secs = 0, relres = 1;
        for ( int pass = 0; pass < ( nritz > 0 ? 2 : 1 ); ++pass )
        {
            Kokkos::fence();
            const auto t0 = std::chrono::steady_clock::now();
            linalg::assign( r, b );
            linalg::assign( x, ScalarType( 0 ) );
            const double r0 = std::sqrt( double( linalg::dot( r, r ) ) );
            aonly_M_( A, z, r );
            if ( projz )
                rotations_->project( z );
            linalg::assign( p, z );
            double rz  = linalg::dot( r, z );
            int    it  = 0;
            const int itmax = pass == 0 ? maxit : steps;
            for ( it = 1; it <= itmax; ++it )
            {
                if ( pass == 1 )
                    for ( size_t k = 0; k < W.size(); ++k )
                        linalg::lincomb( W[k], { 1.0, yk[k][it - 1] / std::sqrt( rz ) }, { W[k], z } );
                linalg::apply( A, p, q );
                const double s2_pq = double( linalg::dot( p, q ) );
                const double a = rz / s2_pq;
                if ( pass == 0 && aonly_env_( "S2_LVDIAG", 0 ) > 0 && ( !( s2_pq > 0 ) || !( rz > 0 ) || it % 50 == 0 ) )
                    util::logroot << "S2_LVDIAG pcg it " << it << " pAp " << s2_pq << " rz " << rz << " |r| " << std::sqrt( double( linalg::dot( r, r ) ) ) << std::endl;
                linalg::lincomb( x, { 1.0, a }, { x, p } );
                linalg::lincomb( r, { 1.0, -a }, { r, q } );
                if ( proj )
                    rotations_->project( r );
                relres = std::sqrt( double( linalg::dot( r, r ) ) ) / r0;
                if ( pass == 0 )
                    al.push_back( a );
                if ( pass == 0 && ( relres <= tol || it == itmax ) )
                    break;
                aonly_M_( A, z, r );
                if ( projz )
                    rotations_->project( z );
                const double rz_new = linalg::dot( r, z );
                if ( pass == 0 )
                    be.push_back( rz_new / rz );
                linalg::lincomb( p, { 1.0, rz_new / rz }, { z, p } );
                rz = rz_new;
            }
            Kokkos::fence();
            if ( pass == 0 )
            {
                steps = std::min( it, itmax );
                secs  = std::chrono::duration< double >( std::chrono::steady_clock::now() - t0 ).count();
                // Lanczos matrix of M^-1 A in the basis z_j / sqrt(r_j z_j)
                const int n = steps;
                std::vector< double > T( size_t( n ) * n, 0.0 ), V;
                for ( int j = 0; j < n; ++j )
                {
                    T[size_t( j ) * n + j] = 1.0 / al[j] + ( j > 0 ? be[j - 1] / al[j - 1] : 0.0 );
                    if ( j + 1 < n )
                        T[size_t( j ) * n + j + 1] = T[size_t( j + 1 ) * n + j] = -std::sqrt( be[j] ) / al[j];
                }
                aonly_jacobi_( n, T, V );
                std::vector< int > idx( n );
                for ( int i = 0; i < n; ++i )
                    idx[i] = i;
                std::sort( idx.begin(), idx.end(), [&]( int i, int j ) { return T[size_t( i ) * n + i] < T[size_t( j ) * n + j]; } );
                const double lmin = T[size_t( idx[0] ) * n + idx[0]], lmax = T[size_t( idx[n - 1] ) * n + idx[n - 1]];
                util::logroot << "[AONLY] steps " << steps << " relres " << relres << " seconds " << secs << " per step "
                              << secs / std::max( 1, steps ) << " | Ritz lambda_min " << lmin << " lambda_max " << lmax
                              << " kappa " << lmax / lmin << " | proj " << proj << " projz " << projz << std::endl;
                util::logroot << "[AONLY] smallest Ritz:";
                for ( int i = 0; i < std::min( n, 8 ); ++i )
                    util::logroot << " " << T[size_t( idx[i] ) * n + idx[i]];
                util::logroot << " | largest:";
                for ( int i = std::max( 0, n - 4 ); i < n; ++i )
                    util::logroot << " " << T[size_t( idx[i] ) * n + idx[i]];
                util::logroot << std::endl;
                for ( int k = 0; k < std::min( nritz, n ); ++k )
                {
                    yk.emplace_back( n );
                    for ( int j = 0; j < n; ++j )
                        yk.back()[j] = V[size_t( j ) * n + idx[k]];
                    W.push_back( make( "ao_w" + std::to_string( k ) ) );
                    linalg::assign( W.back(), ScalarType( 0 ) );
                }
            }
        }
        for ( size_t k = 0; k < W.size(); ++k )
        {
            linalg::apply( A, W[k], q );
            const double wAw = linalg::dot( W[k], q ), ww = linalg::dot( W[k], W[k] );
            util::logroot << "[AONLY ritz " << k << "] |w| " << std::sqrt( ww ) << " w'Aw/w'w " << wAw / ww << std::endl;
            linalg::assign( triangular_prec_tmp_.block_2(), ScalarType( 0 ) );
            linalg::assign( triangular_prec_tmp_.block_1(), W[k] );
            cx_mode_stats_( triangular_prec_tmp_, "aonly_ritz" + std::to_string( k ) );
            h12_stats_( triangular_prec_tmp_, "aonly_ritz" + std::to_string( k ) );
        }
    }

    /// PCG + V-cycle to a relative tolerance as the velocity preconditioner (exact A^-1).
    std::shared_ptr< typename VelPrecHandle::Impl > make_exact_velocity_preconditioner(
        std::shared_ptr< typename VelPrecHandle::Impl > vcycle,
        const ScalarType                                tolerance,
        const std::string&                              tag )
    {
        const auto make = [this]( const std::string& name ) {
            return linalg::VectorW1Vec< ScalarType >( name, *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        };
        std::function< void( linalg::VectorW1Vec< ScalarType >& ) > project;
        if ( rotations_ )
            project = [r = rotations_]( linalg::VectorW1Vec< ScalarType >& v ) { r->project( v ); };
        util::logroot << tag << ": PCG + V-cycle to relative tolerance " << tolerance << std::endl;
        return std::make_shared< ExactVelocityPrec< Viscous > >( vcycle, tolerance, 500, make, project, tag );
    }

    /// --stokes-schur-exact-iterations: CG on B A^-1 G with A^-1 by PCG + V-cycle (ideal Schur bound).
    void setup_exact_schur()
    {
        const auto& sp   = prm_.stokes_solver_parameters;
        const auto  pvec = [&]( const std::string& name ) {
            return linalg::VectorW1Scalar< ScalarType >( name, *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        };
        auto e            = std::make_shared< typename PrecSchur::Exact >();
        e->max_iterations = sp.schur_exact_iterations;
        e->tolerance      = sp.schur_exact_tolerance;
        for ( auto* v : { &e->ones, &e->r, &e->z, &e->p, &e->q } )
            *v = pvec( "schur_exact" );
        linalg::assign( e->ones, ScalarType( 1 ) );
        auto vcycle = std::make_shared< linalg::solvers::ForwardingPrecImpl< Viscous, PrecVisc > >( *prec_11_ );
        auto ainv   = make_exact_velocity_preconditioner( vcycle, sp.velocity_exact_inner_tolerance, "" );
        struct Work
        {
            Gradient                                        G;
            typename Stokes::Block21Type                    B;
            linalg::VectorW1Vec< ScalarType >               tu, tv;
            Viscous                                         A;
            std::shared_ptr< typename VelPrecHandle::Impl > ainv;
        };
        auto w = std::shared_ptr< Work >( new Work{
            K_->block_12(),
            K_->block_21(),
            linalg::VectorW1Vec< ScalarType >( "schur_exact_tu", *domains_[velocity_level_], ownership_mask_[velocity_level_] ),
            linalg::VectorW1Vec< ScalarType >( "schur_exact_tv", *domains_[velocity_level_], ownership_mask_[velocity_level_] ),
            K_->block_11(),
            ainv } );
        e->apply_S = [w]( const linalg::VectorW1Scalar< ScalarType >& in, linalg::VectorW1Scalar< ScalarType >& out ) {
            linalg::apply( w->G, in, w->tu );
            w->ainv->solve_impl( w->A, w->tv, w->tu );
            linalg::apply( w->B, w->tv, out );
        };
        inv_lumped_pmass_->set_exact( e );
        util::logroot << "Schur preconditioner: exact CG on B A^-1 G to " << e->tolerance << " (max " << e->max_iterations
                      << "), A^-1 to " << sp.velocity_exact_inner_tolerance << std::endl;
    }

    /// GCR steps around the velocity V-cycle, optionally with the rotation deflation
    /// (--stokes-viscous-pc-gcr-steps, --stokes-velocity-deflation-nodes).
    std::shared_ptr< typename VelPrecHandle::Impl >
        make_gcr_velocity_preconditioner( std::shared_ptr< typename VelPrecHandle::Impl > vcycle )
    {
        const auto& sp   = prm_.stokes_solver_parameters;
        const auto  make = [this]( const std::string& name ) {
            return linalg::VectorW1Vec< ScalarType >( name, *domains_[velocity_level_], ownership_mask_[velocity_level_] );
        };
        // GCR always passes x = 0 to the V-cycle.
        if ( prec_11_ && sp.mg_precision == MGPrecision::DOUBLE )
            prec_11_->set_zero_initial_guess( true );
        auto gcr = std::make_shared< GCRDeflatedVelocityPrec< Viscous > >( vcycle, sp.viscous_pc_gcr_steps, make );
        util::logroot << "Velocity preconditioner: " << sp.viscous_pc_gcr_steps << " GCR steps on A, preconditioned by the V-cycle"
                      << std::endl;
        if ( !sp.velocity_deflation_nodes.empty() )
            gcr->set_deflation( make_velocity_deflation() );
        return gcr;
    }

    // Inputs stored BY VALUE so this context owns its dependencies and isn't
    // tied to the lifetime/identity of the mc.cpp locals.  Vectors-of-views
    // are cheap to copy (Kokkos::View handles are refcounted), and the BC
    // C-array is two structs.
    std::vector< std::shared_ptr< grid::shell::DistributedDomain > >        domains_;
    std::vector< grid::Grid3DDataVec< ScalarType, 3 > >                     coords_shell_;
    std::vector< grid::Grid2DDataScalar< ScalarType > >                     coords_radii_;
    std::vector< grid::Grid4DDataScalar< grid::NodeOwnershipFlag > >        ownership_mask_;
    std::vector< grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag > > boundary_mask_;
    grid::Grid2DDataScalar< ScalarType >                                    eta_profile_;
    grid::shell::BoundaryConditions                                         bcs_{}; // velocity BC set (owned copy)
    grid::Grid3DDataVec< ScalarType, 3 > freeslip_normals_cmb_;     // fine level, see consistent_freeslip_normals()
    grid::Grid3DDataVec< ScalarType, 3 > freeslip_normals_surface_; // fine level, see consistent_freeslip_normals()
    const Parameters&                    prm_;
    std::shared_ptr< util::Table >       table_;

    int  num_levels_;
    int  velocity_level_;
    int  pressure_level_;
    long num_dofs_pressure_ = 0;

    // Owned per-level state. Order matters: data members declared earlier are
    // destroyed later, so things that other members hold by-reference (eta_,
    // stok_vecs_, *_tmp_*) must come first.
    std::vector< linalg::VectorW1Scalar< ScalarType > >            eta_;
    linalg::VectorW1Scalar< ScalarType >                           GCAElements_;
    std::map< std::string, linalg::VectorW1IsoW2W1< ScalarType > > stok_vecs_;
    std::vector< linalg::VectorW1IsoW2W1< ScalarType > >           stokes_tmp_fgmres_;   // double path
    std::vector< linalg::VectorW1IsoW2W1< ScalarType > >           stokes_work_fgmres_;  // float-basis path: scratch
    std::vector< BasisVectorType >                                 stokes_basis_fgmres_; // float-basis path: basis
    linalg::VectorW1Scalar< ScalarType >                           tala_rhs_tmp_;
    std::vector< linalg::VectorW1Vec< ScalarType > >               tmp_mg_;
    std::vector< linalg::VectorW1Vec< ScalarType > >               tmp_mg_2_;
    std::vector< linalg::VectorW1Vec< ScalarType > >               tmp_mg_r_;
    std::vector< linalg::VectorW1Vec< ScalarType > >               tmp_mg_e_;
    std::vector< linalg::VectorW1Vec< ScalarType > >               inverse_diagonals_;
    std::vector< linalg::VectorW1Vec< ScalarType > >               coarse_grid_tmps_;

    // Heavy operators / solvers held via unique_ptr so we can construct in
    // body order (rather than fighting member-init order).
    std::unique_ptr< Stokes >           K_;
    std::unique_ptr< Stokes >           K_neumann_;
    std::unique_ptr< Stokes >           K_neumann_diag_;
    std::unique_ptr< ViscousMass >      M_;
    std::vector< Viscous >              A_c_;
    std::vector< grid::Grid4DDataScalar< double > > q0_visc_; ///< agent GC: Q0 coarse viscosity per level
    std::vector< Prolongation >         P_;
    std::vector< Restriction >          R_;
    std::vector< Smoother >             smoothers_;
    std::unique_ptr< CoarseGridSolver > coarse_grid_solver_;

    // Comm-aware MG agglomeration (empty/no-op when agglom_factors is all 1s).
    std::vector< std::shared_ptr< grid::shell::DistributedDomain > > domains_upper_;
    std::vector< grid::Grid4DDataScalar< grid::NodeOwnershipFlag > > mask_upper_;

    std::unique_ptr< PrecVisc > prec_11_;
    std::unique_ptr< Mono >     mono_;
    double                      gn_contrast_ = 0;
    double                      cx_stiff_frac_ = 0;
    double                      cx_surf_       = 1;
    double                      cx_f10_        = 1;
    double                      cx_maxratio_   = 0; // s20: max eta / layer geo-mean
    bool                        cx_ritz_set_   = false;
    Kokkos::View< double* >     cx_lmd_; ///< cx2: layer geo-mean log viscosity per depth bin (4097 bins)
    // cx6 (CLEAN-X mission 5, S2_BLK): block-local rigid coarse space of the stiff blocks (see blk_setup_)
    std::vector< linalg::VectorW1Vec< ScalarType > >       blk_Z_;
    Eigen::MatrixXd                                        blk_Einv_, blk_Ginv_;
    bool                                                   blk_on_ = false, blk_wrap_set_ = false;
    int                                                    blk_mode_ = 1, blk_vonly_ = 0;
    std::optional< linalg::VectorW1IsoW2W1< ScalarType > > blk_t1_, blk_t2_;
    std::optional< linalg::VectorW1Vec< ScalarType > >     blk_tq_;
    std::optional< linalg::VectorW1IsoW2W1< ScalarType > > cx_ws_, cx_wsi_; ///< cx2: FGMRES row scaling and its inverse
    std::function< void( int, const linalg::VectorW1Vec< float >&, int, double, int ) > mono_lp_cx_; ///< cx2 (float mono)
    std::function< void( double ) > mono_lp_kw_; ///< cx3 K-cycle weights (float mono)

    /// search2 CLEAN-X (cx2), active only when the stiff gate fires. Env (all default off):
    ///  S2_CX_SWEEPS n, S2_CX_OMEGA w, S2_CX_LEVELS k (finest k levels), S2_CX_L1 0/1: masked local smoothing on the
    ///    stiff nodes (eta > s2_stiff_ratio x layer geo-mean, per level) and their one-ring (Mono::set_cx_local);
    ///  S2_CX_WK 1, S2_CX_WK_A a, S2_CX_WK_B b, S2_CX_WK_CHECK c: FGMRES on S K x = S b, S = blockdiag(|D_A^-1|^(a/2),
    ///    |M_p^-1|^(b/2)), plain residual tested every c iterations.
    /// search2 CLEAN-X (cx4, S2_RITZ): statistics of one Stokes-sized vector (harmonic Ritz vector Z y = slow error
    /// mode, or a residual). Owned nodes only, all ranks reduced. Energy weights: error -> u^T D_A u + p^T M_{1/eta} p,
    /// residual (label starting with 'r') -> the inverse weights. Stiff = eta > s2_stiff_ratio x layer geo-mean (per
    /// level), ring = not stiff with a stiff node among the 26 neighbours inside the subdomain.
    void cx_mode_stats_( const linalg::VectorW1IsoW2W1< ScalarType >& v, const std::string& label )
    {
        const int  vl = velocity_level_, pl = pressure_level_;
        const bool resid = !label.empty() && label[0] == 'r';
        auto vm = []( const auto& g ) { auto h = grid::create_mirror( g ); grid::deep_copy( h, g ); return h; };
        auto hu  = vm( v.block_1().grid_data() );
        auto hp  = vm( v.block_2().grid_data() );
        auto hdu = vm( inverse_diagonals_[vl].grid_data() );
        auto hmp = vm( lumped_diagonal_pmass_.grid_data() );
        auto hev = vm( eta_[vl].grid_data() );
        auto hep = vm( eta_[pl].grid_data() );
        auto hrv = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_radii_[vl] );
        auto hrp = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_radii_[pl] );
        auto hcs = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_shell_[vl] );
        auto hov = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[vl] );
        auto hop = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[pl] );
        const int NB = int( cx_lmd_.extent( 0 ) ) - 1;
        std::vector< double > lmd( std::max( NB + 1, 1 ), 0.0 );
        if ( NB >= 0 )
        {
            auto hl = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, cx_lmd_ );
            for ( int i = 0; i <= NB; ++i )
                lmd[i] = hl( i );
        }
        const double rmx = prm_.mesh_parameters.radius_max, rmn = prm_.mesh_parameters.radius_min;
        const double lr  = std::log( prm_.stokes_solver_parameters.s2_stiff_ratio );
        constexpr int NDB = 10;
        // buffer layout
        enum { EU, EP, L2U, L2P, US0, US1, US2, UL0, UL1, UL2, PS0, PS1, PS2, URAD, SEAML, SEAMR, PHYS, ROTN, RIGS, RIGSD, RIGR,
               RIGRD, DBU, DBP = DBU + NDB, NBUF = DBP + NDB };
        std::vector< double > b( NBUF, 0.0 );
        double                Grot[9] = { 0 }, brot[3] = { 0 };
        auto classify = [&]( const auto& he, const auto& hr, const auto& ho, std::vector< char >& cls ) {
            const int ns = int( he.extent( 0 ) ), nx = int( he.extent( 1 ) ), ny = int( he.extent( 2 ) ), nr = int( he.extent( 3 ) );
            auto id = [&]( int s, int x, int y, int r ) { return ( ( size_t( s ) * nx + x ) * ny + y ) * nr + r; };
            std::vector< char > st( size_t( ns ) * nx * ny * nr, 0 );
            for ( int s = 0; s < ns; ++s )
                for ( int x = 0; x < nx; ++x )
                    for ( int y = 0; y < ny; ++y )
                        for ( int r = 0; r < nr; ++r )
                        {
                            if ( NB < 0 )
                                continue;
                            const double dep = ( rmx - hr( s, r ) ) / ( rmx - rmn );
                            int          bb  = int( dep * NB + 0.5 );
                            bb               = bb < 0 ? 0 : ( bb > NB ? NB : bb );
                            st[id( s, x, y, r )] = std::log( double( he( s, x, y, r ) ) ) - lmd[bb] > lr;
                        }
            cls.assign( st.size(), 2 );
            for ( int s = 0; s < ns; ++s )
                for ( int x = 0; x < nx; ++x )
                    for ( int y = 0; y < ny; ++y )
                        for ( int r = 0; r < nr; ++r )
                        {
                            if ( st[id( s, x, y, r )] )
                            {
                                cls[id( s, x, y, r )] = 0;
                                continue;
                            }
                            bool ring = false;
                            for ( int dx = -1; dx <= 1 && !ring; ++dx )
                                for ( int dy = -1; dy <= 1 && !ring; ++dy )
                                    for ( int dr = -1; dr <= 1 && !ring; ++dr )
                                    {
                                        const int xx = x + dx, yy = y + dy, rr = r + dr;
                                        if ( xx < 0 || yy < 0 || rr < 0 || xx >= nx || yy >= ny || rr >= nr )
                                            continue;
                                        ring = st[id( s, xx, yy, rr )];
                                    }
                            if ( ring )
                                cls[id( s, x, y, r )] = 1;
                        }
            (void) ho;
        };
        std::vector< char > cu, cp;
        classify( hev, hrv, hov, cu );
        classify( hep, hrp, hop, cp );
        {
            const int ns = int( hu.extent( 0 ) ), nx = int( hu.extent( 1 ) ), ny = int( hu.extent( 2 ) ), nr = int( hu.extent( 3 ) );
            for ( int s = 0; s < ns; ++s )
            {
                // per-subdomain rigid fit (3 translations + 3 rotations) on stiff and on ring nodes (plain l2)
                Eigen::Matrix< double, 6, 6 > Gs = Eigen::Matrix< double, 6, 6 >::Zero(), Gr = Gs;
                Eigen::Matrix< double, 6, 1 > bs = Eigen::Matrix< double, 6, 1 >::Zero(), br = bs;
                for ( int x = 0; x < nx; ++x )
                    for ( int y = 0; y < ny; ++y )
                        for ( int r = 0; r < nr; ++r )
                        {
                            if ( !util::has_flag( hov( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                                continue;
                            const size_t i = ( ( size_t( s ) * nx + x ) * ny + y ) * nr + r;
                            const double R = hrv( s, r );
                            const double X[3] = { R * hcs( s, x, y, 0 ), R * hcs( s, x, y, 1 ), R * hcs( s, x, y, 2 ) };
                            const double nn[3] = { X[0] / R, X[1] / R, X[2] / R };
                            double       e = 0, l2 = 0, ur = 0, wm = 0, U[3];
                            for ( int k = 0; k < 3; ++k )
                            {
                                U[k]           = double( hu( s, x, y, r, k ) );
                                const double d = std::abs( double( hdu( s, x, y, r, k ) ) );
                                const double w = resid ? d : ( d > 0 ? 1.0 / d : 1.0 );
                                e += U[k] * U[k] * w;
                                l2 += U[k] * U[k];
                                ur += U[k] * nn[k];
                                wm += w / 3.0;
                            }
                            b[EU] += e;
                            b[L2U] += l2;
                            b[US0 + cu[i]] += e;
                            b[UL0 + cu[i]] += l2;
                            b[URAD] += ur * ur * wm;
                            if ( x == 0 || y == 0 || x == nx - 1 || y == ny - 1 )
                                b[SEAML] += e;
                            if ( r == 0 || r == nr - 1 )
                            {
                                if ( std::abs( R - rmx ) < 1e-9 * rmx || std::abs( R - rmn ) < 1e-9 * rmx )
                                    b[PHYS] += e;
                                else
                                    b[SEAMR] += e;
                            }
                            int db = int( ( rmx - R ) / ( rmx - rmn ) * NDB );
                            db     = db < 0 ? 0 : ( db >= NDB ? NDB - 1 : db );
                            b[DBU + db] += e;
                            // rotation fields e_a x X
                            double rf[3][3];
                            for ( int a = 0; a < 3; ++a )
                            {
                                double ea[3] = { 0, 0, 0 };
                                ea[a]        = 1;
                                rf[a][0]     = ea[1] * X[2] - ea[2] * X[1];
                                rf[a][1]     = ea[2] * X[0] - ea[0] * X[2];
                                rf[a][2]     = ea[0] * X[1] - ea[1] * X[0];
                            }
                            double phi[6][3];
                            for ( int a = 0; a < 3; ++a )
                                for ( int k = 0; k < 3; ++k )
                                {
                                    phi[a][k]     = ( a == k ) ? 1.0 : 0.0;
                                    phi[3 + a][k] = rf[a][k];
                                }
                            for ( int a = 0; a < 3; ++a )
                            {
                                brot[a] += rf[a][0] * U[0] + rf[a][1] * U[1] + rf[a][2] * U[2];
                                for ( int c = 0; c < 3; ++c )
                                    Grot[3 * a + c] += rf[a][0] * rf[c][0] + rf[a][1] * rf[c][1] + rf[a][2] * rf[c][2];
                            }
                            if ( cu[i] < 2 )
                            {
                                auto& G  = cu[i] == 0 ? Gs : Gr;
                                auto& bv = cu[i] == 0 ? bs : br;
                                for ( int a = 0; a < 6; ++a )
                                {
                                    bv( a ) += phi[a][0] * U[0] + phi[a][1] * U[1] + phi[a][2] * U[2];
                                    for ( int c = 0; c < 6; ++c )
                                        G( a, c ) += phi[a][0] * phi[c][0] + phi[a][1] * phi[c][1] + phi[a][2] * phi[c][2];
                                }
                                b[cu[i] == 0 ? RIGSD : RIGRD] += l2;
                            }
                        }
                auto proj = [&]( const Eigen::Matrix< double, 6, 6 >& G, const Eigen::Matrix< double, 6, 1 >& bv ) {
                    if ( G.trace() <= 0 )
                        return 0.0;
                    Eigen::Matrix< double, 6, 6 > Gn = G;
                    Eigen::Matrix< double, 6, 1 > sc;
                    for ( int a = 0; a < 6; ++a )
                        sc( a ) = G( a, a ) > 0 ? 1.0 / std::sqrt( G( a, a ) ) : 0.0;
                    Gn = sc.asDiagonal() * G * sc.asDiagonal();
                    const Eigen::Matrix< double, 6, 1 > bn = sc.asDiagonal() * bv;
                    const Eigen::Matrix< double, 6, 1 > c  = Gn.completeOrthogonalDecomposition().solve( bn );
                    return double( bn.dot( c ) );
                };
                b[RIGS] += proj( Gs, bs );
                b[RIGR] += proj( Gr, br );
            }
        }
        {
            for ( size_t s = 0; s < hp.extent( 0 ); ++s )
                for ( size_t x = 0; x < hp.extent( 1 ); ++x )
                    for ( size_t y = 0; y < hp.extent( 2 ); ++y )
                        for ( size_t r = 0; r < hp.extent( 3 ); ++r )
                        {
                            if ( !util::has_flag( hop( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                                continue;
                            const size_t i = ( ( s * hp.extent( 1 ) + x ) * hp.extent( 2 ) + y ) * hp.extent( 3 ) + r;
                            const double m = std::abs( double( hmp( s, x, y, r ) ) );
                            const double w = resid ? m : ( m > 0 ? 1.0 / m : 1.0 );
                            const double P = double( hp( s, x, y, r ) );
                            b[EP] += P * P * w;
                            b[L2P] += P * P;
                            b[PS0 + cp[i]] += P * P * w;
                            int db = int( ( rmx - hrp( s, r ) ) / ( rmx - rmn ) * NDB );
                            db     = db < 0 ? 0 : ( db >= NDB ? NDB - 1 : db );
                            b[DBP + db] += P * P * w;
                        }
        }
        MPI_Allreduce( MPI_IN_PLACE, b.data(), NBUF, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, Grot, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, brot, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        Eigen::Matrix3d G3;
        Eigen::Vector3d b3;
        for ( int a = 0; a < 3; ++a )
        {
            b3( a ) = brot[a];
            for ( int c = 0; c < 3; ++c )
                G3( a, c ) = Grot[3 * a + c];
        }
        const double rotf = b[L2U] > 0 ? b3.dot( G3.ldlt().solve( b3 ) ) / b[L2U] : 0;
        const double Et = std::max( b[EU] + b[EP], 1e-300 ), Eu = std::max( b[EU], 1e-300 ), Ep = std::max( b[EP], 1e-300 );
        const double Lu = std::max( b[L2U], 1e-300 );
        char buf[1024];
        std::snprintf( buf, sizeof buf,
                       "[mode] %s | E u/p %.3f/%.3f | u stiff/ring/else E %.3f/%.3f/%.3f l2 %.3f/%.3f/%.3f | p s/r/e %.3f/%.3f/%.3f | "
                       "u radial %.3f | seam lat %.3f rad %.3f phys %.3f | shell-rot %.3f | rigid stiff %.3f ring %.3f",
                       label.c_str(), b[EU] / Et, b[EP] / Et, b[US0] / Eu, b[US1] / Eu, b[US2] / Eu, b[UL0] / Lu, b[UL1] / Lu,
                       b[UL2] / Lu, b[PS0] / Ep, b[PS1] / Ep, b[PS2] / Ep, b[URAD] / Eu, b[SEAML] / Eu, b[SEAMR] / Eu,
                       b[PHYS] / Eu, rotf, b[RIGSD] > 0 ? b[RIGS] / b[RIGSD] : 0.0, b[RIGRD] > 0 ? b[RIGR] / b[RIGRD] : 0.0 );
        util::logroot << buf << std::endl;
        std::string su = "[mode-depth] " + label + " u:", sp = " p:";
        for ( int d = 0; d < NDB; ++d )
        {
            std::snprintf( buf, sizeof buf, " %.3f", b[DBU + d] / Eu );
            su += buf;
            std::snprintf( buf, sizeof buf, " %.3f", b[DBP + d] / Ep );
            sp += buf;
        }
        util::logroot << su << sp << std::endl;
    }

    static Eigen::MatrixXd blk_pinv_( const Eigen::MatrixXd& M, const double rtol, int& rank )
    {
        Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( 0.5 * ( M + M.transpose() ) );
        const auto& ev   = es.eigenvalues();
        const double emax = ev.size() ? ev.cwiseAbs().maxCoeff() : 0.0;
        Eigen::VectorXd d( ev.size() );
        rank = 0;
        for ( int i = 0; i < ev.size(); ++i )
        {
            d( i ) = std::abs( ev( i ) ) > rtol * emax ? 1.0 / ev( i ) : 0.0;
            rank += d( i ) != 0.0;
        }
        return es.eigenvectors() * d.asDiagonal() * es.eigenvectors().transpose();
    }

    // ---- x7 (CLEAN-X mission 7, S2_BLK 2): global rigid coarse space of the stiff blocks, compact storage ----
    bool                            blk_c_ = false;
    bool                            blk_rotp_ = false;
    bool                            blk_ext_  = false; // s20 S2_BLK_EXT entry
    int                             blk_cnm_ = 0;     // number of modes (blk_nm_ x selected blocks)
    int                             blk_nm_  = 6;     // s20: modes per block (6 rigid, 12 with S2_BLK_BEND)
    Eigen::MatrixXd                 blk_Einv_r_, blk_Ginv_r_, blk_pinv_full_; // s20: rigid-only pseudo-inverses (capture diagnostics)
    Kokkos::View< int* [4] >        blk_cn_;          // entry -> (s,x,y,r), sorted by block
    Kokkos::View< double* [12][3] > blk_cz_;          // entry -> mode vectors (first blk_nm_ used)
    Kokkos::View< int* >            blk_cb_;          // entry -> selected block
    Kokkos::View< double* >         blk_cw_;          // entry -> 1 owned / 0 copy (dot weight)
    Kokkos::View< int* >            blk_coff_;        // segment offsets (one segment per local block)
    Kokkos::View< int* >            blk_cseg_;        // segment -> block

    Eigen::VectorXd blk_cdots_( const linalg::VectorW1Vec< ScalarType >& v )
    {
        Eigen::VectorXd out = Eigen::VectorXd::Zero( blk_cnm_ );
        const int       nseg = int( blk_cseg_.extent( 0 ) );
        if ( nseg > 0 )
        {
            Kokkos::View< double* > o( "blk_co", blk_cnm_ );
            const auto vd = v.grid_data();
            const auto cn = blk_cn_;
            const auto cz = blk_cz_;
            const auto cw = blk_cw_;
            const auto off = blk_coff_;
            const auto seg = blk_cseg_;
            const int  nm  = blk_nm_;
            using TP       = Kokkos::TeamPolicy<>;
            Kokkos::parallel_for(
                "blk_cdots", TP( nseg, Kokkos::AUTO ), KOKKOS_LAMBDA( const TP::member_type& t ) {
                    const int g = t.league_rank();
                    for ( int m = 0; m < nm; ++m )
                    {
                        double sum = 0;
                        Kokkos::parallel_reduce(
                            Kokkos::TeamThreadRange( t, off( g ), off( g + 1 ) ),
                            [&]( const int e, double& acc ) {
                                const int s = cn( e, 0 ), x = cn( e, 1 ), y = cn( e, 2 ), r = cn( e, 3 );
                                double    a = 0;
                                for ( int d = 0; d < 3; ++d )
                                    a += cz( e, m, d ) * double( vd( s, x, y, r, d ) );
                                acc += cw( e ) * a;
                            },
                            sum );
                        Kokkos::single( Kokkos::PerTeam( t ), [&]() { Kokkos::atomic_add( &o( nm * seg( g ) + m ), sum ); } );
                    }
                } );
            Kokkos::fence();
            auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, o );
            for ( int i = 0; i < blk_cnm_; ++i )
                out( i ) = h( i );
        }
        MPI_Allreduce( MPI_IN_PLACE, out.data(), blk_cnm_, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return out;
    }

    void blk_caxpy_( linalg::VectorW1Vec< ScalarType >& v, const Eigen::VectorXd& c )
    {
        const int ne = int( blk_cn_.extent( 0 ) );
        if ( ne == 0 )
            return;
        Kokkos::View< double* > cd( "blk_cc", blk_cnm_ );
        {
            auto h = Kokkos::create_mirror_view( cd );
            for ( int i = 0; i < blk_cnm_; ++i )
                h( i ) = c( i );
            Kokkos::deep_copy( cd, h );
        }
        auto       vd = v.grid_data();
        const auto cn = blk_cn_;
        const auto cz = blk_cz_;
        const auto cb = blk_cb_;
        const int  nm = blk_nm_;
        Kokkos::parallel_for(
            "blk_caxpy", Kokkos::RangePolicy<>( 0, ne ), KOKKOS_LAMBDA( const int e ) {
                const int s = cn( e, 0 ), x = cn( e, 1 ), y = cn( e, 2 ), r = cn( e, 3 ), b = cb( e );
                for ( int d = 0; d < 3; ++d )
                {
                    double a = 0;
                    for ( int m = 0; m < nm; ++m )
                        a += cd( nm * b + m ) * cz( e, m, d );
                    vd( s, x, y, r, d ) += ScalarType( a );
                }
            } );
        Kokkos::fence();
    }

    /// S2_BLK 2 (under the stiff gate): blocks = GLOBAL connected components of the stiff fine velocity nodes
    /// (26-neighbour label propagation with MIN exchange across subdomains), >= S2_BLK_MIN owned nodes, the S2_BLK_MAX
    /// largest. Support = block + S2_BLK_RING rings (default 1; ring node -> label of the nearest block). Basis per
    /// block: 3 rotations about the Earth's centre + 3 about the block centroid, as an exact field of the node
    /// position (consistent on shared nodes), normal component removed on free-slip boundaries, zero on Dirichlet
    /// nodes, orthonormalised per block (global Gram, eigen-drop < 1e-8). No extension. E = Z^T A Z (one K apply per
    /// vector, compact dots: setup linear in the vector count). Logs |B z|/|A z| (l2) per vector (max/median).
    void blk2_setup_()
    {
        const auto env_d = []( const char* n, const double d ) { const char* e = terra::s20_env( n ); return e ? std::atof( e ) : d; };
        util::Timer  timer( "x7_blk2_setup" );
        const double t0   = MPI_Wtime();
        blk_on_           = false;
        blk_c_            = false;
        blk_Z_.clear();
        const int vl      = velocity_level_;
        const int minsz   = int( env_d( "S2_BLK_MIN", 200 ) );
        const int cap     = int( env_d( "S2_BLK_MAX", 32 ) );
        const int rings   = int( env_d( "S2_BLK_RING", 1 ) );
        blk_mode_         = int( env_d( "S2_BLK_MODE", 1 ) );
        blk_vonly_        = int( env_d( "S2_BLK_VONLY", 0 ) );
        blk_rotp_         = env_d( "S2_BLK_ROTP", 0 ) > 0;
        int rank = 0, nranks = 1;
        MPI_Comm_rank( MPI_COMM_WORLD, &rank );
        MPI_Comm_size( MPI_COMM_WORLD, &nranks );
        const auto   eta = eta_[vl].grid_data();
        const auto   rad = coords_radii_[vl];
        const auto   lmd = cx_lmd_;
        const int    NB  = int( cx_lmd_.extent( 0 ) ) - 1;
        // s20 S2_BLK_RATIO r: labelling ratio of the stiff core (default s2_stiff_ratio)
        const double lr  = std::log( env_d( "S2_BLK_RATIO", prm_.stokes_solver_parameters.s2_stiff_ratio ) );
        const double rmx = prm_.mesh_parameters.radius_max, rmn = prm_.mesh_parameters.radius_min;
        const long   S = eta.extent( 0 ), NX = eta.extent( 1 ), NY = eta.extent( 2 ), NR = eta.extent( 3 );
        const double BIG = 1e300;
        const double bend_t = env_d( "S2_BLK_BEND", 0.0 ); // s20: thinness threshold sqrt(l2/l3) for bending modes
        blk_nm_             = bend_t > 0 ? 12 : 6;
        grid::Grid4DDataScalar< double > L( "blk2_l", S, NX, NY, NR ), L2( "blk2_l2", S, NX, NY, NR );
        grid::Grid4DDataScalar< int >    C( "blk2_c", S, NX, NY, NR ); // 1 core, 0 else
        auto         pol   = Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { S, NX, NY, NR } );
        const double gbase = double( rank ) * 1099511627776.0; // 2^40
        Kokkos::parallel_for(
            "blk2_l0", pol, KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                const double depth = ( rmx - rad( s, r ) ) / ( rmx - rmn );
                int          b     = int( depth * NB + 0.5 );
                b                  = b < 0 ? 0 : ( b > NB ? NB : b );
                const bool core    = Kokkos::log( double( eta( s, x, y, r ) ) ) - lmd( b ) > lr;
                C( s, x, y, r )    = core ? 1 : 0;
                L( s, x, y, r )    = core ? gbase + double( ( ( s * NX + x ) * NY + y ) * NR + r ) : BIG;
            } );
        Kokkos::fence();
        communication::shell::send_recv( *domains_[vl], L, communication::CommunicationReduction::MIN );
        int       nprop = 0;
        const int conn  = int( env_d( "S2_BLK_CONN", 26 ) ); // 26 (default) or 6 = face neighbours only
        // h12 S2_BLK_BOX h > 0: cut the stiff components into pieces by a Cartesian box grid of edge h x shell thickness
        // (a percolating stiff network is not rigid; its pieces are): labels propagate only inside one box.
        const double bxh = env_d( "S2_BLK_BOX", 0.0 ) * ( rmx - rmn );
        const auto   bcs = coords_shell_[vl];
        auto         bkey = KOKKOS_LAMBDA( const long s, const long x, const long y, const long r )->long
        {
            if ( bxh <= 0 )
                return 0;
            const double R = rad( s, r );
            long k = 0;
            for ( int d = 0; d < 3; ++d )
                k = k * 4096 + long( Kokkos::floor( R * bcs( s, x, y, d ) / bxh ) ) + 2048;
            return k;
        };
        const int nloc = std::max( 1, int( env_d( "S2_BLK_LSWEEPS", 1 ) ) ); // x10: local sweeps per exchange
        for ( ; nprop < 5000; ++nprop )
        {
            int changed = 0;
            for ( int q = 1; q < nloc; ++q ) // x10: extra local-only sweeps (no exchange, no allreduce)
            {
                int lch = 0;
                Kokkos::parallel_reduce(
                    "blk2_propl", pol,
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, int& ch ) {
                        double     l   = L( s, x, y, r );
                        const long kme = bkey( s, x, y, r );
                        if ( C( s, x, y, r ) )
                            for ( int dx = -1; dx <= 1; ++dx )
                                for ( int dy = -1; dy <= 1; ++dy )
                                    for ( int dr = -1; dr <= 1; ++dr )
                                    {
                                        const long a = x + dx, bb = y + dy, c = r + dr;
                                        if ( conn == 6 && ( dx != 0 ) + ( dy != 0 ) + ( dr != 0 ) > 1 )
                                            continue;
                                        if ( a < 0 || bb < 0 || c < 0 || a >= NX || bb >= NY || c >= NR || !C( s, a, bb, c ) )
                                            continue;
                                        if ( bxh > 0 && bkey( s, a, bb, c ) != kme )
                                            continue;
                                        l = Kokkos::min( l, L( s, a, bb, c ) );
                                    }
                        if ( l < L( s, x, y, r ) )
                        {
                            ++ch;
                            L( s, x, y, r ) = l;
                        }
                    },
                    lch );
                if ( lch == 0 )
                    break;
            }
            Kokkos::parallel_reduce(
                "blk2_prop", pol,
                KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, int& ch ) {
                    double l = L( s, x, y, r );
                    const long kme = bkey( s, x, y, r );
                    if ( C( s, x, y, r ) )
                        for ( int dx = -1; dx <= 1; ++dx )
                            for ( int dy = -1; dy <= 1; ++dy )
                                for ( int dr = -1; dr <= 1; ++dr )
                                {
                                    const long a = x + dx, bb = y + dy, c = r + dr;
                                    if ( conn == 6 && ( dx != 0 ) + ( dy != 0 ) + ( dr != 0 ) > 1 )
                                        continue;
                                    if ( a < 0 || bb < 0 || c < 0 || a >= NX || bb >= NY || c >= NR || !C( s, a, bb, c ) )
                                        continue;
                                    if ( bxh > 0 && bkey( s, a, bb, c ) != kme )
                                        continue;
                                    l = Kokkos::min( l, L( s, a, bb, c ) );
                                }
                    if ( l < L( s, x, y, r ) )
                    {
                        ++ch;
                        L( s, x, y, r ) = l; // in place (monotone min: benign races, faster propagation)
                    }
                },
                changed );
            communication::shell::send_recv( *domains_[vl], L, communication::CommunicationReduction::MIN );
            MPI_Allreduce( MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
            if ( changed == 0 )
                break;
        }
        // rings: a non-core node takes the minimum label of its labelled neighbours (one ring per pass)
        for ( int k = 0; k < rings; ++k )
        {
            Kokkos::parallel_for(
                "blk2_ring", pol, KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                    double l = L( s, x, y, r );
                    if ( l >= BIG )
                        for ( int dx = -1; dx <= 1; ++dx )
                            for ( int dy = -1; dy <= 1; ++dy )
                                for ( int dr = -1; dr <= 1; ++dr )
                                {
                                    const long a = x + dx, bb = y + dy, c = r + dr;
                                    if ( a < 0 || bb < 0 || c < 0 || a >= NX || bb >= NY || c >= NR )
                                        continue;
                                    l = Kokkos::min( l, L( s, a, bb, c ) );
                                }
                    L2( s, x, y, r ) = l;
                } );
            Kokkos::fence();
            Kokkos::deep_copy( L, L2 );
            communication::shell::send_recv( *domains_[vl], L, communication::CommunicationReduction::MIN );
        }
        const double t_lab = MPI_Wtime() - t0;
        // host: per-label owned core counts and position sums
        auto hL  = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, L );
        auto hC  = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, C );
        auto hO  = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[vl] );
        auto hcs = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_shell_[vl] );
        auto hrv = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_radii_[vl] );
        auto hbm = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, boundary_mask_[vl] );
        auto owned = [&]( long s, long x, long y, long r ) { return ( uint8_t( hO( s, x, y, r ) ) & 1 ) != 0; };
        auto pos   = [&]( long s, long x, long y, long r, double* X ) {
            for ( int d = 0; d < 3; ++d )
                X[d] = double( hcs( s, x, y, d ) ) * double( hrv( s, r ) );
        };
        constexpr int NQ = 10; // count, sum X (3), sum X_i X_j (6)
        std::map< double, std::array< double, NQ > > loc;
        for ( long s = 0; s < S; ++s )
            for ( long x = 0; x < NX; ++x )
                for ( long y = 0; y < NY; ++y )
                    for ( long r = 0; r < NR; ++r )
                        if ( hC( s, x, y, r ) && owned( s, x, y, r ) )
                        {
                            auto&  a = loc[hL( s, x, y, r )];
                            double X[3];
                            pos( s, x, y, r, X );
                            a[0] += 1;
                            for ( int d = 0; d < 3; ++d )
                                a[1 + d] += X[d];
                            a[4] += X[0] * X[0]; a[5] += X[1] * X[1]; a[6] += X[2] * X[2];
                            a[7] += X[0] * X[1]; a[8] += X[0] * X[2]; a[9] += X[1] * X[2];
                        }
        std::vector< double > sendv;
        for ( auto& [l, a] : loc )
        {
            sendv.push_back( l );
            for ( int j = 0; j < NQ; ++j )
                sendv.push_back( a[j] );
        }
        int nsend = int( sendv.size() );
        std::vector< int > cnt( nranks ), displ( nranks, 0 );
        MPI_Allgather( &nsend, 1, MPI_INT, cnt.data(), 1, MPI_INT, MPI_COMM_WORLD );
        for ( int i = 1; i < nranks; ++i )
            displ[i] = displ[i - 1] + cnt[i - 1];
        std::vector< double > allv( std::max( 1, displ.back() + cnt.back() ) );
        MPI_Allgatherv( sendv.data(), nsend, MPI_DOUBLE, allv.data(), cnt.data(), displ.data(), MPI_DOUBLE, MPI_COMM_WORLD );
        std::map< double, std::array< double, NQ > > glob;
        const int ntotv = displ.back() + cnt.back();
        for ( int i = 0; i + NQ < ntotv; i += NQ + 1 )
        {
            auto& a = glob[allv[i]];
            for ( int j = 0; j < NQ; ++j )
                a[j] += allv[i + 1 + j];
        }
        std::vector< std::pair< double, double > > bysize; // (count, label)
        for ( auto& [l, a] : glob )
            if ( a[0] >= minsz )
                bysize.push_back( { a[0], l } );
        std::stable_sort( bysize.begin(), bysize.end(), []( auto& a, auto& b ) { return a.first > b.first; } );
        const bool ext  = blk_ext_; // s20: entered by S2_BLK_EXT (outside the CX gate): elongated blocks only
        if ( ext )
        {
            std::vector< std::pair< double, double > > keep;
            for ( auto& q : bysize )
            {
                const auto&    a = glob[q.second];
                Eigen::Matrix3d Cv;
                const double   c0 = a[1] / a[0], c1 = a[2] / a[0], c2 = a[3] / a[0];
                Cv << a[4] / a[0] - c0 * c0, a[7] / a[0] - c0 * c1, a[8] / a[0] - c0 * c2, 0, a[5] / a[0] - c1 * c1,
                    a[9] / a[0] - c1 * c2, 0, 0, a[6] / a[0] - c2 * c2;
                Cv = Cv.selfadjointView< Eigen::Upper >();
                Eigen::SelfAdjointEigenSolver< Eigen::Matrix3d > ev( Cv );
                if ( std::sqrt( std::max( ev.eigenvalues()( 1 ), 0.0 ) / std::max( ev.eigenvalues()( 0 ), 1e-300 ) ) >= bend_t )
                    keep.push_back( q );
            }
            bysize = keep;
        }
        const int nsel = std::min( cap, int( bysize.size() ) );
        std::map< double, int > sel;
        std::vector< std::array< double, 3 > > cen( nsel );
        std::vector< Eigen::Matrix3d >          pax( nsel );           // s20: principal axes (cols: n, d, s ascending)
        std::vector< Eigen::Vector3d >          psd( nsel );           // s20: principal std devs
        std::vector< int >                      bend( nsel, 0 );
        std::ostringstream sizes, pcs;
        for ( int i = 0; i < nsel; ++i )
        {
            sel[bysize[i].second] = i;
            const auto& a = glob[bysize[i].second];
            for ( int d = 0; d < 3; ++d )
                cen[i][d] = a[1 + d] / a[0];
            sizes << " " << long( bysize[i].first );
            Eigen::Matrix3d Cv;
            const double    c0 = cen[i][0], c1 = cen[i][1], c2 = cen[i][2];
            Cv << a[4] / a[0] - c0 * c0, a[7] / a[0] - c0 * c1, a[8] / a[0] - c0 * c2, 0, a[5] / a[0] - c1 * c1,
                a[9] / a[0] - c1 * c2, 0, 0, a[6] / a[0] - c2 * c2;
            Cv = Cv.selfadjointView< Eigen::Upper >();
            Eigen::SelfAdjointEigenSolver< Eigen::Matrix3d > ev( Cv );
            pax[i] = ev.eigenvectors();
            for ( int k = 0; k < 3; ++k )
                psd[i]( k ) = std::sqrt( std::max( ev.eigenvalues()( k ), 1e-300 ) );
            const double thin = psd[i]( 1 ) / psd[i]( 0 );
            bend[i]           = bend_t > 0 && thin >= bend_t;
            if ( bend_t > 0 && i < 12 )
                pcs << " [" << long( bysize[i].first ) << ": sd " << psd[i]( 2 ) << "/" << psd[i]( 1 ) << "/" << psd[i]( 0 )
                    << " thin " << thin << " elong " << psd[i]( 2 ) / psd[i]( 1 ) << ( bend[i] ? " BEND]" : "]" );
        }
        if ( bend_t > 0 )
            util::logroot << "S20 block PCA (threshold thin = sd_mid/sd_min >= " << bend_t << "):" << pcs.str() << std::endl;
        if ( nsel == 0 )
        {
            util::logroot << "X7 blocks: " << glob.size() << " stiff components, none >= " << minsz << " nodes -> off" << std::endl;
            return;
        }
        const bool surf_fs = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                             grid::shell::BoundaryConditionFlag::FREESLIP;
        const bool cmb_fs = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                            grid::shell::BoundaryConditionFlag::FREESLIP;
        // entries, grouped by block
        std::vector< std::vector< std::array< int, 4 > > > ent( nsel );
        for ( long s = 0; s < S; ++s )
            for ( long x = 0; x < NX; ++x )
                for ( long y = 0; y < NY; ++y )
                    for ( long r = 0; r < NR; ++r )
                    {
                        const double l = hL( s, x, y, r );
                        if ( l >= BIG )
                            continue;
                        const auto it = sel.find( l );
                        if ( it == sel.end() )
                            continue;
                        const bool onS = util::has_flag( hbm( s, x, y, r ), grid::shell::ShellBoundaryFlag::SURFACE );
                        const bool onC = util::has_flag( hbm( s, x, y, r ), grid::shell::ShellBoundaryFlag::CMB );
                        if ( ( onS && !surf_fs ) || ( onC && !cmb_fs ) )
                            continue; // Dirichlet
                        ent[it->second].push_back( { int( s ), int( x ), int( y ), int( r ) } );
                    }
        const int chunk = 4096; // segments of at most chunk entries (team parallelism for large blocks)
        int       ne = 0, nseg = 0;
        for ( auto& e : ent )
        {
            ne += int( e.size() );
            nseg += ( int( e.size() ) + chunk - 1 ) / chunk;
        }
        blk_cn_   = Kokkos::View< int* [4] >( "blk_cn", ne );
        blk_cz_   = Kokkos::View< double* [12][3] >( "blk_cz", ne );
        const int NM = blk_nm_;
        blk_cb_   = Kokkos::View< int* >( "blk_cb", ne );
        blk_cw_   = Kokkos::View< double* >( "blk_cw", ne );
        blk_coff_ = Kokkos::View< int* >( "blk_coff", nseg + 1 );
        blk_cseg_ = Kokkos::View< int* >( "blk_cseg", nseg );
        auto hn   = Kokkos::create_mirror_view( blk_cn_ );
        auto hz   = Kokkos::create_mirror_view( blk_cz_ );
        auto hb   = Kokkos::create_mirror_view( blk_cb_ );
        auto hw   = Kokkos::create_mirror_view( blk_cw_ );
        auto hoff = Kokkos::create_mirror_view( blk_coff_ );
        auto hseg = Kokkos::create_mirror_view( blk_cseg_ );
        std::vector< double > gram( size_t( NM * NM ) * nsel, 0.0 );
        int e = 0, g = 0;
        hoff( 0 ) = 0;
        for ( int i = 0; i < nsel; ++i )
        {
            if ( ent[i].empty() )
                continue;
            for ( const auto& q : ent[i] )
            {
                const long s = q[0], x = q[1], y = q[2], r = q[3];
                double     X[3], n[3];
                pos( s, x, y, r, X );
                const double nx = std::sqrt( X[0] * X[0] + X[1] * X[1] + X[2] * X[2] );
                for ( int d = 0; d < 3; ++d )
                    n[d] = X[d] / nx;
                const bool proj = util::has_flag( hbm( s, x, y, r ), grid::shell::ShellBoundaryFlag::SURFACE ) ||
                                  util::has_flag( hbm( s, x, y, r ), grid::shell::ShellBoundaryFlag::CMB );
                double ps = 0, pd = 0; // s20: normalised principal coordinates (long s, depth d)
                for ( int d = 0; d < 3; ++d )
                {
                    ps += ( X[d] - cen[i][d] ) * pax[i]( d, 2 );
                    pd += ( X[d] - cen[i][d] ) * pax[i]( d, 1 );
                }
                ps /= psd[i]( 2 );
                pd /= psd[i]( 1 );
                for ( int m = 0; m < NM; ++m )
                {
                    double w[3] = { 0, 0, 0 };
                    if ( m < 6 )
                    {
                        double Y[3];
                        for ( int d = 0; d < 3; ++d )
                            Y[d] = m < 3 ? X[d] : X[d] - cen[i][d];
                        const int a = m % 3, a1 = ( a + 1 ) % 3, a2 = ( a + 2 ) % 3;
                        w[a2]          = Y[a1];
                        w[a1]          = -Y[a2];
                    }
                    else if ( bend[i] )
                    {
                        // s20 bending / shear modes: n {s^2, s d, d^2, s^3, s^2 d}, symmetric shear s d + d s
                        const double sc = psd[i]( 2 );
                        double       fn = 0, fs = 0, fd = 0;
                        switch ( m )
                        {
                        case 6: fn = ps * ps; break;
                        case 7: fn = ps * pd; break;
                        case 8: fn = pd * pd; break;
                        case 9: fs = pd; fd = ps; break;
                        case 10: fn = ps * ps * ps; break;
                        default: fn = ps * ps * pd; break;
                        }
                        for ( int d = 0; d < 3; ++d )
                            w[d] = sc * ( fn * pax[i]( d, 0 ) + fs * pax[i]( d, 2 ) + fd * pax[i]( d, 1 ) );
                    }
                    if ( proj )
                    {
                        const double wn = w[0] * n[0] + w[1] * n[1] + w[2] * n[2];
                        for ( int d = 0; d < 3; ++d )
                            w[d] -= wn * n[d];
                    }
                    for ( int d = 0; d < 3; ++d )
                        hz( e, m, d ) = w[d];
                }
                for ( int d = 0; d < 4; ++d )
                    hn( e, d ) = q[d];
                hb( e ) = i;
                hw( e ) = owned( s, x, y, r ) ? 1.0 : 0.0;
                if ( e > hoff( g ) && ( e - hoff( g ) ) % chunk == 0 )
                {
                    hseg( g )     = i;
                    hoff( g + 1 ) = e;
                    ++g;
                }
                if ( hw( e ) > 0 )
                    for ( int m = 0; m < NM; ++m )
                        for ( int k = 0; k < NM; ++k )
                            for ( int d = 0; d < 3; ++d )
                                gram[NM * NM * i + NM * m + k] += hz( e, m, d ) * hz( e, k, d );
                ++e;
            }
            hseg( g )     = i;
            hoff( g + 1 ) = e;
            ++g;
        }
        MPI_Allreduce( MPI_IN_PLACE, gram.data(), int( gram.size() ), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        // per-block orthonormalisation: Z_b <- Z_b V diag(1/sqrt(lam)) (dropped directions = zero columns)
        std::vector< Eigen::MatrixXd > T( nsel );
        int nkept = 0;
        for ( int i = 0; i < nsel; ++i )
        {
            T[i] = Eigen::MatrixXd::Zero( NM, NM );
            for ( int g0 = 0; g0 < NM; g0 += 6 ) // s20: rigid group and bending group orthonormalised separately
            {
                Eigen::MatrixXd Gm( 6, 6 );
                for ( int m = 0; m < 6; ++m )
                    for ( int k = 0; k < 6; ++k )
                        Gm( m, k ) = gram[NM * NM * i + NM * ( g0 + m ) + g0 + k];
                if ( Gm.norm() == 0 )
                    continue;
                Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( Gm );
                const double lm = es.eigenvalues().maxCoeff();
                for ( int k = 0; k < 6; ++k )
                    if ( es.eigenvalues()( k ) > 1e-8 * lm )
                    {
                        T[i].block( g0, g0 + k, 6, 1 ) = es.eigenvectors().col( k ) / std::sqrt( es.eigenvalues()( k ) );
                        ++nkept;
                    }
            }
        }
        for ( int q = 0; q < ne; ++q )
        {
            const int b = hb( q );
            double    zz[12][3];
            for ( int k = 0; k < NM; ++k )
                for ( int d = 0; d < 3; ++d )
                {
                    double a = 0;
                    for ( int m = 0; m < NM; ++m )
                        a += hz( q, m, d ) * T[b]( m, k );
                    zz[k][d] = a;
                }
            for ( int k = 0; k < NM; ++k )
                for ( int d = 0; d < 3; ++d )
                    hz( q, k, d ) = zz[k][d];
        }
        Kokkos::deep_copy( blk_cn_, hn );
        Kokkos::deep_copy( blk_cz_, hz );
        Kokkos::deep_copy( blk_cb_, hb );
        Kokkos::deep_copy( blk_cw_, hw );
        Kokkos::deep_copy( blk_coff_, hoff );
        Kokkos::deep_copy( blk_cseg_, hseg );
        blk_cnm_ = NM * nsel;
        blk_c_   = true;
        const double t_ent = MPI_Wtime() - t0;
        if ( !blk_t1_ )
        {
            auto mk = [this]( const char* name ) {
                return linalg::VectorW1IsoW2W1< ScalarType >(
                    name, *domains_[velocity_level_], *domains_[pressure_level_], ownership_mask_[velocity_level_],
                    ownership_mask_[pressure_level_] );
            };
            blk_t1_.emplace( mk( "blk_t1" ) );
            blk_t2_.emplace( mk( "blk_t2" ) );
            blk_tq_.emplace( linalg::VectorW1Vec< ScalarType >( "blk_tq", *domains_[vl], ownership_mask_[vl] ) );
        }
        auto&           t1 = *blk_t1_;
        auto&           t2 = *blk_t2_;
        const int       n  = blk_cnm_;
        Eigen::MatrixXd E  = Eigen::MatrixXd::Zero( n, n ), G = Eigen::MatrixXd::Zero( n, n );
        std::vector< double > bra;
        for ( int i = 0; i < n; ++i )
        {
            if ( T[i / NM].col( i % NM ).norm() == 0 )
                continue;
            Eigen::VectorXd c = Eigen::VectorXd::Zero( n );
            c( i )            = 1;
            linalg::assign( t1, ScalarType( 0 ) );
            blk_caxpy_( t1.block_1(), c );
            linalg::apply( *K_, t1, t2 );
            E.col( i ) = blk_cdots_( t2.block_1() );
            G.col( i ) = blk_cdots_( t1.block_1() );
            const double an = std::sqrt( double( linalg::dot( t2.block_1(), t2.block_1() ) ) );
            const double bn = std::sqrt( double( linalg::dot( t2.block_2(), t2.block_2() ) ) );
            bra.push_back( an > 0 ? bn / an : 0 );
        }
        const double t_E = MPI_Wtime() - t0;
        int          rkE = 0, rkG = 0;
        blk_Einv_ = blk_pinv_( E, env_d( "S2_BLK_RTOL", 1e-10 ), rkE );
        blk_Ginv_ = blk_pinv_( G, 1e-10, rkG );
        if ( NM > 6 ) // s20: rigid-only inverses (bending rows/cols zeroed); S2_BLK_BEND_DIAG 1: correct with rigid only
        {
            Eigen::MatrixXd Er = E, Gr = G;
            for ( int i = 0; i < n; ++i )
                if ( i % NM >= 6 )
                {
                    Er.row( i ).setZero(); Er.col( i ).setZero();
                    Gr.row( i ).setZero(); Gr.col( i ).setZero();
                }
            int r1 = 0, r2 = 0;
            blk_pinv_full_ = blk_Einv_;
            blk_Einv_r_ = blk_pinv_( Er, env_d( "S2_BLK_RTOL", 1e-10 ), r1 );
            blk_Ginv_r_ = blk_pinv_( Gr, 1e-10, r2 );
            if ( env_d( "S2_BLK_BEND_DIAG", 0 ) > 0 )
                blk_Einv_ = blk_Einv_r_;
        }
        std::sort( bra.begin(), bra.end() );
        cx_set_wrapper_();
        blk_on_ = blk_wrap_set_;
        Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( 0.5 * ( E + E.transpose() ) );
        util::logroot << "X7 blocks: " << glob.size() << " global stiff components (label sweeps " << nprop << "), kept " << nsel
                      << " (owned core sizes" << sizes.str() << "), rings " << rings << ", entries(rank0) " << ne << ", modes kept "
                      << nkept << "/" << n << ", E rank " << rkE << " eig " << es.eigenvalues().minCoeff() << " .. "
                      << es.eigenvalues().maxCoeff() << ", G rank " << rkG << ", |Bz|/|Az| med "
                      << ( bra.empty() ? 0 : bra[bra.size() / 2] ) << " max " << ( bra.empty() ? 0 : bra.back() ) << ", mode "
                      << blk_mode_ << ", on " << blk_on_ << ", setup " << MPI_Wtime() - t0 << " s (labels " << t_lab
                      << ", entries " << t_ent << ", E " << t_E << "), vonly " << blk_vonly_ << std::endl;
    }

    Eigen::VectorXd blk_dots_( const linalg::VectorW1Vec< ScalarType >& v )
    {
        if ( blk_c_ )
            return blk_cdots_( v );
        const int n = int( blk_Z_.size() );
        std::vector< const linalg::VectorW1Vec< ScalarType >* > xs;
        for ( auto& z : blk_Z_ )
            xs.push_back( &z );
        Eigen::VectorXd out = Eigen::VectorXd::Zero( n );
        if ( n > 0 )
            v.multi_dot_local( xs, out.data() );
        MPI_Allreduce( MPI_IN_PLACE, out.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return out;
    }

    void blk_axpy_( linalg::VectorW1Vec< ScalarType >& v, const Eigen::VectorXd& c )
    {
        if ( blk_c_ )
        {
            blk_caxpy_( v, c );
            return;
        }
        std::vector< const linalg::VectorW1Vec< ScalarType >* > xs;
        for ( auto& z : blk_Z_ )
            xs.push_back( &z );
        v.multi_axpy( std::vector< double >( c.data(), c.data() + c.size() ), xs );
    }

    /// cx6 S2_RITZ add-on: fraction of a slow mode (velocity part) inside span(Z): l2-orthogonal and A-orthogonal.
    void blk_capture_( const linalg::VectorW1IsoW2W1< ScalarType >& v, const std::string& label )
    {
        if ( ( blk_Z_.empty() && !blk_c_ ) || ( !label.empty() && label[0] == 'r' ) )
            return;
        const auto&           u  = v.block_1();
        const Eigen::VectorXd g  = blk_dots_( u );
        const double          uu = double( linalg::dot( u, u ) );
        linalg::apply( K_->block_11(), u, *blk_tq_ );
        const Eigen::VectorXd h   = blk_dots_( *blk_tq_ );
        const double          uAu = double( linalg::dot( u, *blk_tq_ ) );
        char buf[512];
        const bool   bnd = blk_c_ && blk_nm_ > 6 && blk_Ginv_r_.rows() == g.size();
        const double l2r = bnd && uu > 0 ? g.dot( blk_Ginv_r_ * g ) / uu : -1.0;
        const double aer = bnd && uAu > 0 ? h.dot( blk_Einv_r_ * h ) / uAu : -1.0;
        Eigen::MatrixXd Efull = bnd ? blk_pinv_full_ : blk_Einv_; // full-space A capture even under BEND_DIAG
        std::snprintf( buf, sizeof buf, "[blk-capture] %s | l2 %.4f | A-energy %.4f | nZ %d | rigid-only l2 %.4f A %.4f", label.c_str(),
                       uu > 0 ? g.dot( blk_Ginv_ * g ) / uu : 0.0, uAu > 0 ? h.dot( Efull * h ) / uAu : 0.0,
                       blk_c_ ? blk_cnm_ : int( blk_Z_.size() ), l2r, aer );
        util::logroot << buf << std::endl;
    }

    /// search2 CLEAN-X cx6 (S2_BLK 1, only under the stiff gate): block-local coarse space. Blocks = connected
    /// components (26-neighbourhood, per local subdomain, lateral subdomain edges excluded) of the stiff fine velocity
    /// nodes (eta > s2_stiff_ratio x layer geo-mean), >= S2_BLK_MIN nodes, the S2_BLK_MAX largest globally. Basis per
    /// block: the 3 rotations e_a x X on its nodes, extended into the rest by S2_BLK_K Jacobi-PCG iterations of the
    /// velocity block with the block nodes held fixed (discrete A-harmonic extension); pressure zero. Correction
    /// with E = Z^T K Z around the whole preconditioner: S2_BLK_MODE 1 pre (x = Zc + M^-1(b - K Z c)), 2 post, 3 both,
    /// 0 setup + S2_RITZ capture print only.
    void blk_setup_()
    {
        const auto env_d = []( const char* n, const double d ) { const char* e = terra::s20_env( n ); return e ? std::atof( e ) : d; };
        if ( env_d( "S2_BLK", 0 ) >= 2 )
        {
            blk2_setup_();
            return;
        }
        util::Timer  timer( "cx6_blk_setup" );
        const double t0 = MPI_Wtime();
        blk_Z_.clear();
        blk_on_         = false;
        const int vl    = velocity_level_;
        const int kext  = int( env_d( "S2_BLK_K", 5 ) );
        const int minsz = int( env_d( "S2_BLK_MIN", 200 ) );
        const int cap   = int( env_d( "S2_BLK_MAX", 32 ) );
        blk_mode_       = int( env_d( "S2_BLK_MODE", 1 ) );
        blk_vonly_      = int( env_d( "S2_BLK_VONLY", 0 ) );
        const double lr  = std::log( prm_.stokes_solver_parameters.s2_stiff_ratio );
        const double rmx = prm_.mesh_parameters.radius_max, rmn = prm_.mesh_parameters.radius_min;
        auto vm  = []( const auto& g ) { auto h = grid::create_mirror( g ); grid::deep_copy( h, g ); return h; };
        auto hev = vm( eta_[vl].grid_data() );
        auto hrv = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_radii_[vl] );
        auto hbm = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, boundary_mask_[vl] );
        auto hl  = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, cx_lmd_ );
        const int  NB      = int( hl.extent( 0 ) ) - 1;
        const bool surf_fs = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                             grid::shell::BoundaryConditionFlag::FREESLIP;
        const bool cmb_fs = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                            grid::shell::BoundaryConditionFlag::FREESLIP;
        const int S = int( hev.extent( 0 ) ), NX = int( hev.extent( 1 ) ), NY = int( hev.extent( 2 ) ), NR = int( hev.extent( 3 ) );
        auto id = [&]( int s, int x, int y, int r ) { return ( ( long( s ) * NX + x ) * NY + y ) * NR + r; };
        std::vector< char > seed( size_t( S ) * NX * NY * NR, 0 );
        for ( int s = 0; s < S; ++s )
            for ( int x = 1; x + 1 < NX; ++x )
                for ( int y = 1; y + 1 < NY; ++y )
                    for ( int r = 0; r < NR; ++r )
                    {
                        const bool onS = util::has_flag( hbm( s, x, y, r ), grid::shell::ShellBoundaryFlag::SURFACE );
                        const bool onC = util::has_flag( hbm( s, x, y, r ), grid::shell::ShellBoundaryFlag::CMB );
                        if ( ( r == 0 || r == NR - 1 ) && !onS && !onC )
                            continue; // radial subdomain interface
                        if ( ( onS && !surf_fs ) || ( onC && !cmb_fs ) )
                            continue; // Dirichlet boundary
                        const double depth = ( rmx - hrv( s, r ) ) / ( rmx - rmn );
                        int          b     = int( depth * NB + 0.5 );
                        b                  = b < 0 ? 0 : ( b > NB ? NB : b );
                        if ( std::log( double( hev( s, x, y, r ) ) ) - hl( b ) > lr )
                            seed[id( s, x, y, r )] = 1;
                    }
        std::vector< std::vector< std::array< int, 4 > > > comps;
        long nall = 0;
        {
            std::vector< char > seen( seed.size(), 0 );
            std::vector< std::array< int, 4 > > stack;
            for ( int s = 0; s < S; ++s )
                for ( int x = 0; x < NX; ++x )
                    for ( int y = 0; y < NY; ++y )
                        for ( int r = 0; r < NR; ++r )
                        {
                            if ( !seed[id( s, x, y, r )] || seen[id( s, x, y, r )] )
                                continue;
                            std::vector< std::array< int, 4 > > c;
                            stack.assign( 1, { s, x, y, r } );
                            seen[id( s, x, y, r )] = 1;
                            while ( !stack.empty() )
                            {
                                const auto q = stack.back();
                                stack.pop_back();
                                c.push_back( q );
                                for ( int dx = -1; dx <= 1; ++dx )
                                    for ( int dy = -1; dy <= 1; ++dy )
                                        for ( int dr = -1; dr <= 1; ++dr )
                                        {
                                            const int a = q[1] + dx, bb = q[2] + dy, cc = q[3] + dr;
                                            if ( a < 0 || a >= NX || bb < 0 || bb >= NY || cc < 0 || cc >= NR )
                                                continue;
                                            const long k = id( s, a, bb, cc );
                                            if ( seed[k] && !seen[k] )
                                            {
                                                seen[k] = 1;
                                                stack.push_back( { s, a, bb, cc } );
                                            }
                                        }
                            }
                            ++nall;
                            if ( int( c.size() ) >= minsz )
                                comps.push_back( std::move( c ) );
                        }
        }
        // global selection: the cap largest components
        int rank = 0, nranks = 1;
        MPI_Comm_rank( MPI_COMM_WORLD, &rank );
        MPI_Comm_size( MPI_COMM_WORLD, &nranks );
        const int nloc = int( comps.size() );
        std::vector< int > cnt( nranks );
        MPI_Allgather( &nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, MPI_COMM_WORLD );
        std::vector< int > displ( nranks, 0 );
        for ( int i = 1; i < nranks; ++i )
            displ[i] = displ[i - 1] + cnt[i - 1];
        const int ntot = displ.back() + cnt.back();
        std::vector< int > lsz( nloc ), gsz( std::max( ntot, 1 ) );
        for ( int i = 0; i < nloc; ++i )
            lsz[i] = int( comps[i].size() );
        MPI_Allgatherv( lsz.data(), nloc, MPI_INT, gsz.data(), cnt.data(), displ.data(), MPI_INT, MPI_COMM_WORLD );
        long nall_g = nall;
        MPI_Allreduce( MPI_IN_PLACE, &nall_g, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD );
        std::vector< int > order( ntot );
        for ( int i = 0; i < ntot; ++i )
            order[i] = i;
        std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return gsz[a] > gsz[b]; } );
        const int nsel = std::min( cap, ntot );
        std::ostringstream sizes;
        for ( int i = 0; i < nsel; ++i )
            sizes << " " << gsz[order[i]];
        if ( nsel == 0 )
        {
            util::logroot << "CX6 blocks: " << nall_g << " stiff components, none >= " << minsz << " nodes -> off" << std::endl;
            return;
        }
        const double t_bfs = MPI_Wtime() - t0;
        auto&                              A    = K_->block_11();
        const auto&                        Dinv = inverse_diagonals_[vl];
        auto mkv = [&]( const char* n ) { return linalg::VectorW1Vec< ScalarType >( n, *domains_[vl], ownership_mask_[vl] ); };
        linalg::VectorW1Vec< ScalarType > f = mkv( "blk_f" ), rr = mkv( "blk_r" ), ss = mkv( "blk_s" ), pp = mkv( "blk_p" ),
                                          qq = mkv( "blk_q" );
        double ext_red = 0;
        for ( int i = 0; i < nsel; ++i )
        {
            const int  g     = order[i];
            const bool mine  = g >= displ[rank] && g < displ[rank] + cnt[rank];
            const int  nn    = mine ? int( comps[g - displ[rank]].size() ) : 0;
            Kokkos::View< int* [4] > nodes( "blk_nodes", nn );
            if ( mine )
            {
                auto hn = Kokkos::create_mirror_view( nodes );
                const auto& c = comps[g - displ[rank]];
                for ( int k = 0; k < nn; ++k )
                    for ( int j = 0; j < 4; ++j )
                        hn( k, j ) = c[k][j];
                Kokkos::deep_copy( nodes, hn );
            }
            for ( int a = 0; a < 3; ++a )
            {
                linalg::VectorW1Vec< ScalarType > z = mkv( "blk_z" );
                linalg::assign( z, ScalarType( 0 ) );
                linalg::assign( f, ScalarType( 1 ) );
                {
                    auto       zd = z.grid_data();
                    auto       fd = f.grid_data();
                    const auto cs = coords_shell_[vl];
                    const auto rd = coords_radii_[vl];
                    Kokkos::parallel_for(
                        "blk_seed", Kokkos::RangePolicy<>( 0, nn ), KOKKOS_LAMBDA( const int k ) {
                            const int s = nodes( k, 0 ), x = nodes( k, 1 ), y = nodes( k, 2 ), r = nodes( k, 3 );
                            double X[3];
                            for ( int d = 0; d < 3; ++d )
                                X[d] = double( cs( s, x, y, d ) ) * double( rd( s, r ) );
                            // e_a x X
                            const int a1 = ( a + 1 ) % 3, a2 = ( a + 2 ) % 3;
                            double w[3] = { 0, 0, 0 };
                            w[a2] = X[a1];
                            w[a1] = -X[a2];
                            for ( int d = 0; d < 3; ++d )
                            {
                                zd( s, x, y, r, d ) = ScalarType( w[d] );
                                fd( s, x, y, r, d ) = ScalarType( 0 );
                            }
                        } );
                    Kokkos::fence();
                }
                // masked Jacobi-PCG: A_ff e = -(A z0)_f
                linalg::apply( A, z, qq );
                linalg::lincomb( rr, { ScalarType( -1 ) }, { qq } );
                linalg::scale_in_place( rr, f );
                const double r0n = std::sqrt( double( linalg::dot( rr, rr ) ) );
                linalg::assign( ss, rr );
                linalg::scale_in_place( ss, Dinv );
                linalg::assign( pp, ss );
                double rs = double( linalg::dot( rr, ss ) );
                for ( int it = 0; it < kext && rs > 0; ++it )
                {
                    linalg::apply( A, pp, qq );
                    linalg::scale_in_place( qq, f );
                    const double pq = double( linalg::dot( pp, qq ) );
                    if ( !( pq > 0 ) )
                        break;
                    const double al = rs / pq;
                    linalg::lincomb( z, { ScalarType( 1 ), ScalarType( al ) }, { z, pp } );
                    linalg::lincomb( rr, { ScalarType( 1 ), ScalarType( -al ) }, { rr, qq } );
                    linalg::assign( ss, rr );
                    linalg::scale_in_place( ss, Dinv );
                    const double rs2 = double( linalg::dot( rr, ss ) );
                    linalg::lincomb( pp, { ScalarType( 1 ), ScalarType( rs2 / rs ) }, { ss, pp } );
                    rs = rs2;
                }
                const double r1n = std::sqrt( double( linalg::dot( rr, rr ) ) );
                ext_red = std::max( ext_red, r0n > 0 ? r1n / r0n : 0.0 );
                const double zn = std::sqrt( double( linalg::dot( z, z ) ) );
                if ( zn > 0 )
                    linalg::lincomb( z, { ScalarType( 1.0 / zn ) }, { z } );
                blk_Z_.push_back( std::move( z ) );
            }
        }
        const double t_ext = MPI_Wtime() - t0;
        const int n = int( blk_Z_.size() );
        Eigen::MatrixXd E( n, n ), G( n, n );
        for ( int i = 0; i < n; ++i )
        {
            linalg::apply( A, blk_Z_[i], qq );
            E.col( i ) = blk_dots_( qq );
            G.col( i ) = blk_dots_( blk_Z_[i] );
        }
        int rkE = 0, rkG = 0;
        const double t_E = MPI_Wtime() - t0;
        blk_Einv_ = blk_pinv_( E, env_d( "S2_BLK_RTOL", 1e-12 ), rkE );
        blk_Ginv_ = blk_pinv_( G, 1e-12, rkG );
        if ( !blk_t1_ )
        {
            auto mk = [this]( const char* name ) {
                return linalg::VectorW1IsoW2W1< ScalarType >(
                    name, *domains_[velocity_level_], *domains_[pressure_level_], ownership_mask_[velocity_level_],
                    ownership_mask_[pressure_level_] );
            };
            blk_t1_.emplace( mk( "blk_t1" ) );
            blk_t2_.emplace( mk( "blk_t2" ) );
            blk_tq_.emplace( mkv( "blk_tq" ) );
        }
        cx_set_wrapper_();
        blk_on_ = blk_wrap_set_;
        Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( 0.5 * ( E + E.transpose() ) );
        util::logroot << "CX6 blocks: " << nall_g << " stiff components, " << ntot << " >= " << minsz << " nodes, kept " << nsel
                      << " (sizes" << sizes.str() << "), basis " << n << ", ext k " << kext << " (worst residual reduction "
                      << ext_red << "), E rank " << rkE << " eig " << es.eigenvalues().minCoeff() << " .. "
                      << es.eigenvalues().maxCoeff() << ", G rank " << rkG << ", mode " << blk_mode_ << ", on " << blk_on_
                      << ", setup " << MPI_Wtime() - t0 << " s (bfs " << t_bfs << ", ext " << t_ext << ", E " << t_E << "), vonly " << blk_vonly_ << std::endl;
    }

    /// cx6 block coarse space (blk_*) and cx8 patch solves (pat_*) share one preconditioner wrapper:
    /// x = [patch pre] -> [blk pre] -> inner -> [blk post] -> [patch post].
    void cx_set_wrapper_()
    {
        if ( blk_wrap_set_ || coarse_ )
            return;
        {
            prec_stokes_->set_wrapper( [this]( auto& x, const auto& b, const auto& inner ) {
              auto core = [&]( auto& x, const auto& b ) {
                if ( !blk_on_ || blk_mode_ == 0 )
                {
                    inner( x, b );
                    return;
                }
                util::Timer timer( "cx6_blk_apply" );
                auto&       t1 = *blk_t1_;
                auto&       t2 = *blk_t2_;
                if ( blk_mode_ & 1 )
                {
                    const Eigen::VectorXd c = blk_Einv_ * blk_dots_( b.block_1() );
                    linalg::assign( t1, ScalarType( 0 ) );
                    blk_axpy_( t1.block_1(), c );
                    if ( blk_rotp_ && rotations_ ) // S2_BLK_ROTP: no net rotation in the coarse correction
                        rotations_->project( t1.block_1() );
                    linalg::apply( *K_, t1, t2 );
                    linalg::lincomb( t2, { ScalarType( 1 ), ScalarType( -1 ) }, { b, t2 } );
                    if ( blk_vonly_ ) // S2_BLK_VONLY: do not pass the divergence of the coarse velocity to M
                        linalg::assign( t2.block_2(), b.block_2() );
                    inner( x, t2 );
                    linalg::lincomb( x, { ScalarType( 1 ), ScalarType( 1 ) }, { x, t1 } );
                }
                else
                    inner( x, b );
                if ( blk_mode_ & 2 )
                {
                    linalg::apply( *K_, x, t2 );
                    linalg::lincomb( t2, { ScalarType( 1 ), ScalarType( -1 ) }, { b, t2 } );
                    const Eigen::VectorXd c = blk_Einv_ * blk_dots_( t2.block_1() );
                    if ( blk_rotp_ && rotations_ )
                    {
                        linalg::assign( *blk_tq_, ScalarType( 0 ) );
                        blk_axpy_( *blk_tq_, c );
                        rotations_->project( *blk_tq_ );
                        linalg::lincomb( x.block_1(), { ScalarType( 1 ), ScalarType( 1 ) }, { x.block_1(), *blk_tq_ } );
                    }
                    else
                        blk_axpy_( x.block_1(), c );
                }
              };
              if ( !pat_on_ || pat_mode_ == 0 )
              {
                  core( x, b );
                  return;
              }
              util::Timer timer( "cx8_pat_apply" );
              auto&       t1 = *pat_t1_;
              auto&       t2 = *pat_t2_;
              if ( pat_mode_ & 1 )
              {
                  pat_solve_( b.block_1(), t1.block_1() );
                  linalg::assign( t1.block_2(), ScalarType( 0 ) );
                  linalg::apply( *K_, t1, t2 );
                  linalg::lincomb( t2, { ScalarType( 1 ), ScalarType( -1 ) }, { b, t2 } );
                  if ( pat_vonly_ ) // S2_PAT_VONLY: do not pass the divergence of the patch velocity to the cycle
                      linalg::assign( t2.block_2(), b.block_2() );
                  core( x, t2 );
                  linalg::lincomb( x, { ScalarType( 1 ), ScalarType( 1 ) }, { x, t1 } );
              }
              else
                  core( x, b );
              if ( pat_mode_ & 2 )
              {
                  linalg::apply( *K_, x, t2 );
                  linalg::lincomb( t2, { ScalarType( 1 ), ScalarType( -1 ) }, { b, t2 } );
                  pat_solve_( t2.block_1(), *pat_e_ );
                  linalg::lincomb( x.block_1(), { ScalarType( 1 ), ScalarType( 1 ) }, { x.block_1(), *pat_e_ } );
              }
            } );
            blk_wrap_set_ = true;
        }
    }

    // ---- cx8 (CLEAN-X mission 6): mode pin-down (S2_PIN) and stiff-block patch solves (S2_PAT) ----
    grid::Grid4DDataScalar< double >                       pat_dist_;
    bool                                                   pat_dist_set_ = false, pat_on_ = false;
    int                                                    pat_mode_ = 1, pat_m_ = 10, pat_vonly_ = 0;
    std::optional< linalg::VectorW1Vec< ScalarType > >     pat_f_, pat_r_, pat_s_, pat_p_, pat_q_, pat_e_;
    std::optional< linalg::VectorW1IsoW2W1< ScalarType > > pat_t1_, pat_t2_;

    void pat_alloc_()
    {
        if ( pat_t1_ )
            return;
        const int vl  = velocity_level_;
        auto      mkv = [&]( const char* n ) { return linalg::VectorW1Vec< ScalarType >( n, *domains_[vl], ownership_mask_[vl] ); };
        auto      mk  = [this]( const char* name ) {
            return linalg::VectorW1IsoW2W1< ScalarType >( name, *domains_[velocity_level_], *domains_[pressure_level_],
                                                          ownership_mask_[velocity_level_], ownership_mask_[pressure_level_] );
        };
        pat_f_.emplace( mkv( "pat_f" ) );
        pat_r_.emplace( mkv( "pat_r" ) );
        pat_s_.emplace( mkv( "pat_s" ) );
        pat_p_.emplace( mkv( "pat_p" ) );
        pat_q_.emplace( mkv( "pat_q" ) );
        pat_e_.emplace( mkv( "pat_e" ) );
        pat_t1_.emplace( mk( "pat_t1" ) );
        pat_t2_.emplace( mk( "pat_t2" ) );
    }

    /// node distance (26-neighbour rings, across subdomains via MIN exchange) to the nearest stiff fine velocity node
    /// (eta > s2_stiff_ratio x layer geo-mean); 0 = stiff, capped at 9 (= far).
    void pat_dist_compute_()
    {
        if ( pat_dist_set_ || cx_lmd_.extent( 0 ) == 0 )
            return;
        const int    vl  = velocity_level_;
        const auto   eta = eta_[vl].grid_data();
        const auto   rad = coords_radii_[vl];
        const auto   lmd = cx_lmd_;
        const int    NB  = int( cx_lmd_.extent( 0 ) ) - 1;
        const double lr  = std::log( prm_.stokes_solver_parameters.s2_stiff_ratio );
        const double rmx = prm_.mesh_parameters.radius_max, rmn = prm_.mesh_parameters.radius_min;
        const long   S = eta.extent( 0 ), NX = eta.extent( 1 ), NY = eta.extent( 2 ), NR = eta.extent( 3 );
        grid::Grid4DDataScalar< double > D( "pat_d", S, NX, NY, NR ), D2( "pat_d2", S, NX, NY, NR );
        auto pol = Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { S, NX, NY, NR } );
        Kokkos::parallel_for(
            "pat_d0", pol, KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                const double depth = ( rmx - rad( s, r ) ) / ( rmx - rmn );
                int          b     = int( depth * NB + 0.5 );
                b                  = b < 0 ? 0 : ( b > NB ? NB : b );
                D( s, x, y, r )    = Kokkos::log( double( eta( s, x, y, r ) ) ) - lmd( b ) > lr ? 0.0 : 9.0;
            } );
        Kokkos::fence();
        for ( int k = 0; k < 8; ++k )
        {
            Kokkos::parallel_for(
                "pat_dil", pol, KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                    double d = D( s, x, y, r );
                    for ( int dx = -1; dx <= 1; ++dx )
                        for ( int dy = -1; dy <= 1; ++dy )
                            for ( int dr = -1; dr <= 1; ++dr )
                            {
                                const long a = x + dx, bb = y + dy, c = r + dr;
                                if ( a < 0 || bb < 0 || c < 0 || a >= NX || bb >= NY || c >= NR )
                                    continue;
                                d = Kokkos::min( d, D( s, a, bb, c ) + 1.0 );
                            }
                    D2( s, x, y, r ) = d;
                } );
            Kokkos::fence();
            Kokkos::deep_copy( D, D2 );
            communication::shell::send_recv( *domains_[vl], D, communication::CommunicationReduction::MIN );
        }
        pat_dist_     = D;
        pat_dist_set_ = true;
    }

    /// S2_PAT w (>0, under the stiff gate): patch = nodes within w rings of a stiff node (all blocks at once, disjoint
    /// or merged), Dirichlet outside. S2_PAT_M m Jacobi-PCG iterations on A_patch e = r_patch (one full A apply each,
    /// masked afterwards), S2_PAT_MODE 1 before the cycle (residual update incl. pressure), 2 after, 3 both.
    void pat_setup_()
    {
        const auto env_d = []( const char* n, const double d ) { const char* e = terra::s20_env( n ); return e ? std::atof( e ) : d; };
        const int  w     = int( env_d( "S2_PAT", 0 ) );
        pat_m_           = int( env_d( "S2_PAT_M", 10 ) );
        pat_mode_        = int( env_d( "S2_PAT_MODE", 1 ) );
        pat_vonly_       = int( env_d( "S2_PAT_VONLY", 0 ) );
        pat_alloc_();
        pat_dist_compute_();
        if ( !pat_dist_set_ )
            return;
        const int  vl      = velocity_level_;
        const bool surf_fs = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                             grid::shell::BoundaryConditionFlag::FREESLIP;
        const bool cmb_fs = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                            grid::shell::BoundaryConditionFlag::FREESLIP;
        auto       fd = pat_f_->grid_data();
        const auto D  = pat_dist_;
        const auto bm = boundary_mask_[vl];
        const double wd = w;
        Kokkos::parallel_for(
            "pat_f",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { long( fd.extent( 0 ) ), long( fd.extent( 1 ) ), long( fd.extent( 2 ) ), long( fd.extent( 3 ) ) } ),
            KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                const bool onS = util::has_flag( bm( s, x, y, r ), grid::shell::ShellBoundaryFlag::SURFACE );
                const bool onC = util::has_flag( bm( s, x, y, r ), grid::shell::ShellBoundaryFlag::CMB );
                const bool dir = ( onS && !surf_fs ) || ( onC && !cmb_fs );
                const double v = ( D( s, x, y, r ) <= wd && !dir ) ? 1.0 : 0.0;
                for ( int k = 0; k < 3; ++k )
                    fd( s, x, y, r, k ) = ScalarType( v );
            } );
        Kokkos::fence();
        const double np = double( linalg::dot( *pat_f_, *pat_f_ ) );
        linalg::assign( *pat_r_, ScalarType( 1 ) );
        const double nt = double( linalg::dot( *pat_r_, *pat_r_ ) );
        pat_on_         = pat_mode_ > 0;
        cx_set_wrapper_();
        util::logroot << "CX8 patches: w " << w << " m " << pat_m_ << " mode " << pat_mode_ << ", patch fraction " << np / nt
                      << ", on " << pat_on_ << std::endl;
    }

    /// masked Jacobi-PCG from zero: e = (A_pp)^-1 r_p approximately, pat_m_ iterations.
    void pat_solve_( const linalg::VectorW1Vec< ScalarType >& r, linalg::VectorW1Vec< ScalarType >& e )
    {
        util::Timer timer( "cx8_pat_cg" );
        auto&       A    = K_->block_11();
        const auto& Dinv = inverse_diagonals_[velocity_level_];
        auto &      f = *pat_f_, &rr = *pat_r_, &ss = *pat_s_, &pp = *pat_p_, &qq = *pat_q_;
        linalg::assign( e, ScalarType( 0 ) );
        linalg::assign( rr, r );
        linalg::scale_in_place( rr, f );
        linalg::assign( ss, rr );
        linalg::scale_in_place( ss, Dinv );
        linalg::assign( pp, ss );
        double rs = double( linalg::dot( rr, ss ) );
        for ( int it = 0; it < pat_m_ && rs > 0; ++it )
        {
            linalg::apply( A, pp, qq );
            linalg::scale_in_place( qq, f );
            const double pq = double( linalg::dot( pp, qq ) );
            if ( !( pq > 0 ) )
                break;
            const double al = rs / pq;
            linalg::lincomb( e, { ScalarType( 1 ), ScalarType( al ) }, { e, pp } );
            linalg::lincomb( rr, { ScalarType( 1 ), ScalarType( -al ) }, { rr, qq } );
            linalg::assign( ss, rr );
            linalg::scale_in_place( ss, Dinv );
            const double rs2 = double( linalg::dot( rr, ss ) );
            linalg::lincomb( pp, { ScalarType( 1 ), ScalarType( rs2 / rs ) }, { ss, pp } );
            rs = rs2;
        }
    }

    /// S2_PIN 1 (Ritz callback, slowest two Ritz vectors): rigid fit per stiff connected block (per subdomain piece,
    /// 3 translations + 3 rotations about the block centroid) on block + h rings (h = 0,1,2,4); strain energy u_i (A u)_i
    /// split stiff / ring 1..4 / ring 5-8 / far; how many blocks carry the energy; divergence |Bu|_{M^-1} / |Au|_{D}.
    void pin_stats_( const linalg::VectorW1IsoW2W1< ScalarType >& v, const std::string& label )
    {
        if ( label.empty() || label[0] == 'r' )
            return;
        if ( label.find( " ritz0 " ) == std::string::npos && label.find( " ritz1 " ) == std::string::npos )
            return;
        pat_alloc_();
        pat_dist_compute_();
        if ( !pat_dist_set_ )
            return;
        const int vl = velocity_level_, pl = pressure_level_;
        auto&     t1 = *pat_t1_;
        auto&     t2 = *pat_t2_;
        linalg::assign( t1, ScalarType( 0 ) );
        linalg::assign( t1.block_1(), v.block_1() );
        linalg::apply( *K_, t1, t2 );
        auto vm  = []( const auto& g ) { auto h = grid::create_mirror( g ); grid::deep_copy( h, g ); return h; };
        auto hu  = vm( v.block_1().grid_data() );
        auto hau = vm( t2.block_1().grid_data() );
        auto hbu = vm( t2.block_2().grid_data() );
        auto hdu = vm( inverse_diagonals_[vl].grid_data() );
        auto hmp = vm( lumped_diagonal_pmass_.grid_data() );
        auto hD  = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, pat_dist_ );
        auto hrv = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_radii_[vl] );
        auto hcs = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_shell_[vl] );
        auto hov = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[vl] );
        auto hop = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[pl] );
        const char* em    = terra::s20_env( "S2_PIN_MIN" );
        const int   minsz = em ? std::atoi( em ) : 50;
        const int S = int( hu.extent( 0 ) ), NX = int( hu.extent( 1 ) ), NY = int( hu.extent( 2 ) ), NR = int( hu.extent( 3 ) );
        auto id = [&]( int s, int x, int y, int r ) { return ( ( long( s ) * NX + x ) * NY + y ) * NR + r; };
        auto dd = [&]( int s, int x, int y, int r ) { return int( hD( s, x, y, r ) + 0.5 ); };
        constexpr int NH = 4;
        const int     hs[NH] = { 0, 1, 2, 4 };
        // buffer: E classes 0..4, 5 (5-8), 6 far; EALL; L2ALL; per h: fit, l2(big blocks); l2 in D<=h (all); B2, A2
        enum { EC = 0, EALL = 7, LALL, FIT, LH = FIT + NH, LD = LH + NH, B2 = LD + NH, A2, NBUF };
        std::vector< double > buf( NBUF, 0.0 ), cen;
        std::vector< double > cE; // per big block energy (D<=2 assigned)
        std::vector< int >    comp( size_t( S ) * NX * NY * NR, -1 );
        for ( int s = 0; s < S; ++s )
        {
            // components of stiff nodes in this subdomain
            std::vector< std::vector< std::array< int, 3 > > > comps;
            std::vector< std::array< int, 3 > >                stack;
            for ( int x = 0; x < NX; ++x )
                for ( int y = 0; y < NY; ++y )
                    for ( int r = 0; r < NR; ++r )
                    {
                        if ( dd( s, x, y, r ) != 0 || comp[id( s, x, y, r )] >= 0 )
                            continue;
                        const int ci = int( comps.size() );
                        comps.emplace_back();
                        stack.assign( 1, { x, y, r } );
                        comp[id( s, x, y, r )] = ci;
                        while ( !stack.empty() )
                        {
                            const auto q = stack.back();
                            stack.pop_back();
                            comps[ci].push_back( q );
                            for ( int dx = -1; dx <= 1; ++dx )
                                for ( int dy = -1; dy <= 1; ++dy )
                                    for ( int dr = -1; dr <= 1; ++dr )
                                    {
                                        const int a = q[0] + dx, b = q[1] + dy, c = q[2] + dr;
                                        if ( a < 0 || b < 0 || c < 0 || a >= NX || b >= NY || c >= NR )
                                            continue;
                                        if ( dd( s, a, b, c ) == 0 && comp[id( s, a, b, c )] < 0 )
                                        {
                                            comp[id( s, a, b, c )] = ci;
                                            stack.push_back( { a, b, c } );
                                        }
                                    }
                        }
                    }
            // rings: assign to the component of a neighbour one ring closer
            for ( int d = 1; d <= 8; ++d )
                for ( int x = 0; x < NX; ++x )
                    for ( int y = 0; y < NY; ++y )
                        for ( int r = 0; r < NR; ++r )
                        {
                            if ( dd( s, x, y, r ) != d )
                                continue;
                            for ( int dx = -1; dx <= 1 && comp[id( s, x, y, r )] < 0; ++dx )
                                for ( int dy = -1; dy <= 1 && comp[id( s, x, y, r )] < 0; ++dy )
                                    for ( int dr = -1; dr <= 1 && comp[id( s, x, y, r )] < 0; ++dr )
                                    {
                                        const int a = x + dx, b = y + dy, c = r + dr;
                                        if ( a < 0 || b < 0 || c < 0 || a >= NX || b >= NY || c >= NR )
                                            continue;
                                        if ( dd( s, a, b, c ) == d - 1 && comp[id( s, a, b, c )] >= 0 )
                                            comp[id( s, x, y, r )] = comp[id( s, a, b, c )];
                                    }
                        }
            const int nc = int( comps.size() );
            std::vector< std::array< double, 3 > > ctr( nc, { 0, 0, 0 } );
            auto X = [&]( int x, int y, int r, double* o ) {
                for ( int k = 0; k < 3; ++k )
                    o[k] = hrv( s, r ) * hcs( s, x, y, k );
            };
            for ( int c = 0; c < nc; ++c )
            {
                for ( auto& q : comps[c] )
                {
                    double p[3];
                    X( q[0], q[1], q[2], p );
                    for ( int k = 0; k < 3; ++k )
                        ctr[c][k] += p[k] / comps[c].size();
                }
            }
            std::vector< Eigen::Matrix< double, 6, 6 > > G( size_t( nc ) * NH, Eigen::Matrix< double, 6, 6 >::Zero() );
            std::vector< Eigen::Matrix< double, 6, 1 > > bv( size_t( nc ) * NH, Eigen::Matrix< double, 6, 1 >::Zero() );
            std::vector< double >                        ce( nc, 0.0 );
            for ( int x = 0; x < NX; ++x )
                for ( int y = 0; y < NY; ++y )
                    for ( int r = 0; r < NR; ++r )
                    {
                        if ( !util::has_flag( hov( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                            continue;
                        double U[3], e = 0, l2 = 0, a2 = 0;
                        for ( int k = 0; k < 3; ++k )
                        {
                            U[k]           = double( hu( s, x, y, r, k ) );
                            const double A = double( hau( s, x, y, r, k ) );
                            e += U[k] * A;
                            l2 += U[k] * U[k];
                            a2 += A * A * std::abs( double( hdu( s, x, y, r, k ) ) );
                        }
                        const int d = dd( s, x, y, r );
                        buf[EC + ( d <= 4 ? d : ( d <= 8 ? 5 : 6 ) )] += e;
                        buf[EALL] += e;
                        buf[LALL] += l2;
                        buf[A2] += a2;
                        for ( int h = 0; h < NH; ++h )
                            if ( d <= hs[h] )
                                buf[LD + h] += l2;
                        const int c = comp[id( s, x, y, r )];
                        if ( c < 0 || d > 8 )
                            continue;
                        if ( d <= 2 )
                            ce[c] += e;
                        if ( int( comps[c].size() ) < minsz )
                            continue;
                        double p[3];
                        X( x, y, r, p );
                        for ( int k = 0; k < 3; ++k )
                            p[k] -= ctr[c][k];
                        double phi[6][3];
                        for ( int a = 0; a < 3; ++a )
                        {
                            const int a1 = ( a + 1 ) % 3, a2i = ( a + 2 ) % 3;
                            for ( int k = 0; k < 3; ++k )
                                phi[a][k] = ( a == k ) ? 1.0 : 0.0;
                            phi[3 + a][a]   = 0;
                            phi[3 + a][a2i] = p[a1];
                            phi[3 + a][a1]  = -p[a2i];
                        }
                        for ( int h = 0; h < NH; ++h )
                        {
                            if ( d > hs[h] )
                                continue;
                            buf[LH + h] += l2;
                            auto& Gm = G[size_t( c ) * NH + h];
                            auto& bm = bv[size_t( c ) * NH + h];
                            for ( int a = 0; a < 6; ++a )
                            {
                                bm( a ) += phi[a][0] * U[0] + phi[a][1] * U[1] + phi[a][2] * U[2];
                                for ( int q = 0; q < 6; ++q )
                                    Gm( a, q ) += phi[a][0] * phi[q][0] + phi[a][1] * phi[q][1] + phi[a][2] * phi[q][2];
                            }
                        }
                    }
            for ( int c = 0; c < nc; ++c )
            {
                if ( int( comps[c].size() ) < minsz )
                    continue;
                cE.push_back( ce[c] );
                for ( int h = 0; h < NH; ++h )
                {
                    const auto& Gm = G[size_t( c ) * NH + h];
                    const auto& bm = bv[size_t( c ) * NH + h];
                    if ( Gm.trace() <= 0 )
                        continue;
                    Eigen::Matrix< double, 6, 1 > sc;
                    for ( int a = 0; a < 6; ++a )
                        sc( a ) = Gm( a, a ) > 0 ? 1.0 / std::sqrt( Gm( a, a ) ) : 0.0;
                    const Eigen::Matrix< double, 6, 6 > Gn = sc.asDiagonal() * Gm * sc.asDiagonal();
                    const Eigen::Matrix< double, 6, 1 > bn = sc.asDiagonal() * bm;
                    buf[FIT + h] += double( bn.dot( Gn.completeOrthogonalDecomposition().solve( bn ) ) );
                }
            }
        }
        for ( size_t s = 0; s < hbu.extent( 0 ); ++s )
            for ( size_t x = 0; x < hbu.extent( 1 ); ++x )
                for ( size_t y = 0; y < hbu.extent( 2 ); ++y )
                    for ( size_t r = 0; r < hbu.extent( 3 ); ++r )
                    {
                        if ( !util::has_flag( hop( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                            continue;
                        const double m = std::abs( double( hmp( s, x, y, r ) ) );
                        const double B = double( hbu( s, x, y, r ) );
                        buf[B2] += m > 0 ? B * B / m : 0.0;
                    }
        MPI_Allreduce( MPI_IN_PLACE, buf.data(), NBUF, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        int rank = 0, nr = 1;
        MPI_Comm_rank( MPI_COMM_WORLD, &rank );
        MPI_Comm_size( MPI_COMM_WORLD, &nr );
        const int          nl = int( cE.size() );
        std::vector< int > cnt( nr ), dsp( nr, 0 );
        MPI_Allgather( &nl, 1, MPI_INT, cnt.data(), 1, MPI_INT, MPI_COMM_WORLD );
        for ( int i = 1; i < nr; ++i )
            dsp[i] = dsp[i - 1] + cnt[i - 1];
        const int             nt = dsp.back() + cnt.back();
        std::vector< double > all( std::max( nt, 1 ), 0.0 );
        MPI_Allgatherv( cE.data(), nl, MPI_DOUBLE, all.data(), cnt.data(), dsp.data(), MPI_DOUBLE, MPI_COMM_WORLD );
        all.resize( nt );
        std::sort( all.begin(), all.end(), std::greater< double >() );
        double tot = 0;
        for ( double e : all )
            tot += std::max( e, 0.0 );
        int n50 = 0, n90 = 0;
        {
            double acc = 0;
            for ( int i = 0; i < nt; ++i )
            {
                acc += std::max( all[i], 0.0 );
                if ( !n50 && acc >= 0.5 * tot )
                    n50 = i + 1;
                if ( !n90 && acc >= 0.9 * tot )
                    n90 = i + 1;
            }
        }
        const double E = std::max( buf[EALL], 1e-300 ), L = std::max( buf[LALL], 1e-300 );
        char o[1024];
        std::snprintf( o, sizeof o,
                       "[pin] %s | div %.3e | fit(l2, blocks>=%d) h0 %.3f h1 %.3f h2 %.3f h4 %.3f | share h0 %.3f h1 %.3f h2 %.3f h4 "
                       "%.3f (all %.3f %.3f %.3f %.3f) | E stiff %.4f r1 %.4f r2 %.4f r3 %.4f r4 %.4f r5-8 %.4f far %.4f | blocks %d "
                       "E(D<=2) %.3f n50 %d n90 %d top %.3f %.3f %.3f",
                       label.c_str(), std::sqrt( buf[B2] / std::max( buf[A2], 1e-300 ) ), minsz,
                       buf[LH] > 0 ? buf[FIT] / buf[LH] : 0., buf[LH + 1] > 0 ? buf[FIT + 1] / buf[LH + 1] : 0.,
                       buf[LH + 2] > 0 ? buf[FIT + 2] / buf[LH + 2] : 0., buf[LH + 3] > 0 ? buf[FIT + 3] / buf[LH + 3] : 0.,
                       buf[LH] / L, buf[LH + 1] / L, buf[LH + 2] / L, buf[LH + 3] / L, buf[LD] / L, buf[LD + 1] / L,
                       buf[LD + 2] / L, buf[LD + 3] / L, buf[EC] / E, buf[EC + 1] / E, buf[EC + 2] / E, buf[EC + 3] / E,
                       buf[EC + 4] / E, buf[EC + 5] / E, buf[EC + 6] / E, nt, tot / E, n50, n90, nt > 0 ? all[0] / E : 0.,
                       nt > 1 ? all[1] / E : 0., nt > 2 ? all[2] / E : 0. );
        util::logroot << o << std::endl;
    }

    /// search2 CLEAN-H mission 12 (S2_H12 1, with S2_RITZ): extra slow-mode statistics for the random-field family:
    /// velocity energy (u^T D_A u) and l2 fractions in WEAK nodes (eta < layer geo-mean / 10 and / 100), energy-weighted
    /// mean log10(eta / layer geo-mean), divergence |B u|_{M^-1} / |A u|_{D_A^-1}, and the coarse-interpolant defect
    /// || u - I_s u ||_2 / || u ||_2 for strides s = 2, 4, 8 (nodal injection on every s-th node, piecewise linear
    /// interpolation inside the subdomain; both lateral diagonals, the smaller defect is printed).
    void h12_stats_( const linalg::VectorW1IsoW2W1< ScalarType >& v, const std::string& label )
    {
        if ( label.find( "ritz" ) == std::string::npos )
            return;
        const int vl = velocity_level_;
        pat_alloc_();
        auto& t1 = *pat_t1_;
        auto& t2 = *pat_t2_;
        linalg::assign( t1, ScalarType( 0 ) );
        linalg::assign( t1.block_1(), v.block_1() );
        linalg::apply( *K_, t1, t2 );
        auto vm  = []( const auto& g ) { auto h = grid::create_mirror( g ); grid::deep_copy( h, g ); return h; };
        auto hu  = vm( v.block_1().grid_data() );
        auto hau = vm( t2.block_1().grid_data() );
        auto hbu = vm( t2.block_2().grid_data() );
        auto hdu = vm( inverse_diagonals_[vl].grid_data() );
        auto hmp = vm( lumped_diagonal_pmass_.grid_data() );
        auto hev = vm( eta_[vl].grid_data() );
        auto hrv = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, coords_radii_[vl] );
        auto hov = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[vl] );
        auto hop = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, ownership_mask_[pressure_level_] );
        const int NB = int( cx_lmd_.extent( 0 ) ) - 1;
        std::vector< double > lmd( std::max( NB + 1, 1 ), 0.0 );
        if ( NB >= 0 )
        {
            auto hl = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, cx_lmd_ );
            for ( int i = 0; i <= NB; ++i )
                lmd[i] = hl( i );
        }
        const double rmx = prm_.mesh_parameters.radius_max, rmn = prm_.mesh_parameters.radius_min;
        const double l10 = std::log( 10.0 );
        enum { E, L, EW10, LW10, EW100, LW100, ES, LS, ELD, LLD, A2, B2, D2a, D4a, D8a, D2b, D4b, D8b, W2a, W4a, W8a, W2b, W4b, W8b, CNT, NBUF };
        std::vector< double > b( NBUF, 0.0 );
        const int ns = int( hu.extent( 0 ) ), nx = int( hu.extent( 1 ) ), ny = int( hu.extent( 2 ) ), nr = int( hu.extent( 3 ) );
        const double lr = std::log( prm_.stokes_solver_parameters.s2_stiff_ratio );
        for ( int s = 0; s < ns; ++s )
            for ( int x = 0; x < nx; ++x )
                for ( int y = 0; y < ny; ++y )
                    for ( int r = 0; r < nr; ++r )
                    {
                        if ( !util::has_flag( hov( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                            continue;
                        double ld = 0;
                        if ( NB >= 0 )
                        {
                            const double dep = ( rmx - hrv( s, r ) ) / ( rmx - rmn );
                            int          bb  = int( dep * NB + 0.5 );
                            bb               = bb < 0 ? 0 : ( bb > NB ? NB : bb );
                            ld               = std::log( double( hev( s, x, y, r ) ) ) - lmd[bb];
                        }
                        double e = 0, l2 = 0, a2 = 0;
                        for ( int k = 0; k < 3; ++k )
                        {
                            const double U = double( hu( s, x, y, r, k ) ), A = double( hau( s, x, y, r, k ) );
                            const double d = std::abs( double( hdu( s, x, y, r, k ) ) );
                            e += U * U * ( d > 0 ? 1.0 / d : 1.0 );
                            l2 += U * U;
                            a2 += A * A * d;
                        }
                        b[E] += e;
                        b[L] += l2;
                        b[A2] += a2;
                        b[ELD] += e * ld / l10;
                        b[LLD] += l2 * ld / l10;
                        if ( ld < -l10 )
                        {
                            b[EW10] += e;
                            b[LW10] += l2;
                        }
                        if ( ld < -2 * l10 )
                        {
                            b[EW100] += e;
                            b[LW100] += l2;
                        }
                        if ( ld > lr )
                        {
                            b[ES] += e;
                            b[LS] += l2;
                        }
                    }
        for ( size_t s = 0; s < hbu.extent( 0 ); ++s )
            for ( size_t x = 0; x < hbu.extent( 1 ); ++x )
                for ( size_t y = 0; y < hbu.extent( 2 ); ++y )
                    for ( size_t r = 0; r < hbu.extent( 3 ); ++r )
                    {
                        if ( !util::has_flag( hop( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                            continue;
                        const double m = std::abs( double( hmp( s, x, y, r ) ) ), B = double( hbu( s, x, y, r ) );
                        b[B2] += m > 0 ? B * B / m : 0.0;
                    }
        // coarse-interpolant defect per stride (requires (n-1) % st == 0 laterally and radially)
        bool okst[3] = { true, true, true };
        for ( int q = 0; q < 3; ++q )
        {
            const int st = 2 << q;
            if ( ( nx - 1 ) % st || ( ny - 1 ) % st || ( nr - 1 ) % st )
            {
                okst[q] = false;
                continue;
            }
            for ( int s = 0; s < ns; ++s )
                for ( int x = 0; x < nx; ++x )
                    for ( int y = 0; y < ny; ++y )
                        for ( int r = 0; r < nr; ++r )
                        {
                            if ( !util::has_flag( hov( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                                continue;
                            const int    x0 = ( x / st ) * st, y0 = ( y / st ) * st, r0 = ( r / st ) * st;
                            const int    x1 = std::min( x0 + st, nx - 1 ), y1 = std::min( y0 + st, ny - 1 ), r1 = std::min( r0 + st, nr - 1 );
                            const double a = double( x - x0 ) / st, bq = double( y - y0 ) / st, c = double( r - r0 ) / st;
                            double wA[4], wB[4]; // weights for f00 f10 f01 f11
                            if ( a >= bq ) { wA[0] = 1 - a; wA[1] = a - bq; wA[2] = 0; wA[3] = bq; }
                            else { wA[0] = 1 - bq; wA[1] = 0; wA[2] = bq - a; wA[3] = a; }
                            if ( a + bq <= 1 ) { wB[0] = 1 - a - bq; wB[1] = a; wB[2] = bq; wB[3] = 0; }
                            else { wB[0] = 0; wB[1] = 1 - bq; wB[2] = 1 - a; wB[3] = a + bq - 1; }
                            const int xs[4] = { x0, x1, x0, x1 }, ys[4] = { y0, y0, y1, y1 };
                            double dA = 0, dB = 0, wA2 = 0, wB2 = 0;
                            for ( int k = 0; k < 3; ++k )
                            {
                                double iA = 0, iB = 0;
                                for ( int j = 0; j < 4; ++j )
                                {
                                    const double f = ( 1 - c ) * double( hu( s, xs[j], ys[j], r0, k ) ) + c * double( hu( s, xs[j], ys[j], r1, k ) );
                                    iA += wA[j] * f;
                                    iB += wB[j] * f;
                                }
                                const double U = double( hu( s, x, y, r, k ) );
                                dA += ( U - iA ) * ( U - iA );
                                dB += ( U - iB ) * ( U - iB );
                                const double dd = std::abs( double( hdu( s, x, y, r, k ) ) ), w = dd > 0 ? 1.0 / dd : 1.0;
                                wA2 += w * ( U - iA ) * ( U - iA );
                                wB2 += w * ( U - iB ) * ( U - iB );
                            }
                            b[W2a + q] += wA2;
                            b[W2b + q] += wB2;
                            b[D2a + q] += dA;
                            b[D2b + q] += dB;
                        }
        }
        MPI_Allreduce( MPI_IN_PLACE, b.data(), NBUF, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        const double Eu = std::max( b[E], 1e-300 ), Lu = std::max( b[L], 1e-300 );
        double dfc[3];
        for ( int q = 0; q < 3; ++q )
            dfc[q] = okst[q] ? std::sqrt( std::min( b[D2a + q], b[D2b + q] ) / Lu ) : -1.0;
        double dfw[3];
        for ( int q = 0; q < 3; ++q )
            dfw[q] = okst[q] ? std::sqrt( std::min( b[W2a + q], b[W2b + q] ) / Eu ) : -1.0;
        char buf[1024];
        std::snprintf( buf, sizeof buf,
                       "[h12] %s | weak10 E %.3f l2 %.3f | weak100 E %.3f l2 %.3f | stiff E %.3f l2 %.3f | <log10 eta/gm> E %.2f l2 %.2f | "
                       "div %.3e | interp defect s2 %.3f s4 %.3f s8 %.3f | D_A-weighted s2 %.3f s4 %.3f s8 %.3f",
                       label.c_str(), b[EW10] / Eu, b[LW10] / Lu, b[EW100] / Eu, b[LW100] / Lu, b[ES] / Eu, b[LS] / Lu, b[ELD] / Eu,
                       b[LLD] / Lu, std::sqrt( b[B2] / std::max( b[A2], 1e-300 ) ), dfc[0], dfc[1], dfc[2], dfw[0], dfw[1], dfw[2] );
        util::logroot << buf << std::endl;
    }

    // ===== search2 CLEAN-S m5: monolithic Galerkin post-correction with stored vectors (validation of the coarse-space path)
    //   S2_RITZ_SAVE=dir : the first capture of each harmonic Ritz vector k (S2_RITZ, S2_RITZ_AT) is written per rank to dir
    //   S2_MDEFL=dir,n   : the vectors ritz0..ritz(n-1) are read back as Z; after every preconditioner application
    //                      x += Z (Z^T K Z)^-1 Z^T (b - K x) (explicit residual, one extra K apply; S2_MDEFL_RES=0: symmetric
    //                      shortcut Z^T b - (K Z)^T x without the apply). Default off.
    std::vector< linalg::VectorW1IsoW2W1< ScalarType > > m5_z_, m5_kz_;
    // s15 S2_MDEFL_SAFE=M: safe in-cycle coefficients. K(KZ) stored, G = (KZ)^T KZ; per apply g = (KZ)^T r from 2m dots.
    // M=1 l2 residual-minimising y; 2 Galerkin if it lowers |r|, else LS; 3 Galerkin if it lowers |r|, else skip;
    // 4 Galerkin direction with step alpha = argmin |r - alpha KZ yG| clamped to [0,1]. S2_MDEFL_SAFELOG=N: log first N.
    std::vector< linalg::VectorW1IsoW2W1< ScalarType > > s15_kkz_;
    Eigen::MatrixXd s15_g_, s15_ginv_;
    int s15_mode_ = 0, s15_log_ = 0, s15_c_ = 0;
    // s15 S2_MDEFL_AGATE=a,n: after the first n applications, switch the in-cycle step off for the rest of the run if the
    // mean |alpha| (l2 line-search step along the Galerkin correction) exceeds a (the step is then l2-consistent).
    double s15_ga_ = 0, s15_asum_ = 0;
    int    s15_gn_ = 0;
    long s15_nacc_ = 0, s15_nrej_ = 0;
    linalg::VectorW1IsoW2W1< ScalarType >                m5_r_;
    Eigen::MatrixXd                                      m5_einv_;
    int                                                  m5_state_ = 0, m5_res_ = 1;
    linalg::VectorW1IsoW2W1< ScalarType > m5_mk_( const char* n )
    {
        return linalg::VectorW1IsoW2W1< ScalarType >(
            n, *domains_[velocity_level_], *domains_[pressure_level_], ownership_mask_[velocity_level_], ownership_mask_[pressure_level_] );
    }
    /// s11: out_i = zs[i] . v with fused multi-dots (chunks of 16, one allreduce per chunk)
    Eigen::VectorXd m5_dots_( const std::vector< linalg::VectorW1IsoW2W1< ScalarType > >& zs,
                              const linalg::VectorW1IsoW2W1< ScalarType >&                v )
    {
        const int       n   = int( zs.size() );
        Eigen::VectorXd out = Eigen::VectorXd::Zero( n );
        for ( int o = 0; o < n; o += 16 )
        {
            std::vector< const linalg::VectorW1IsoW2W1< ScalarType >* > xs;
            for ( int i = o; i < std::min( n, o + 16 ); ++i )
                xs.push_back( &zs[i] );
            v.multi_dot( xs, out.data() + o );
        }
        return out;
    }
    void m5_ritz_save_( const linalg::VectorW1IsoW2W1< ScalarType >& v, const std::string& l )
    {
        const char* d = terra::s20_env( "S2_RITZ_SAVE" );
        if ( !d || l.rfind( "it", 0 ) != 0 )
            return;
        const auto sp = l.find( " ritz" );
        if ( sp == std::string::npos )
            return;
        const int             k = std::atoi( l.c_str() + sp + 5 );
        static std::set< int > done;
        if ( done.count( k ) )
            return;
        done.insert( k );
        int rank = 0;
        MPI_Comm_rank( MPI_COMM_WORLD, &rank );
        const std::string fn = std::string( d ) + "/ritz" + std::to_string( k ) + "_r" + std::to_string( rank ) + ".bin";
        auto hu = grid::create_mirror( v.block_1().grid_data() );
        grid::deep_copy( hu, v.block_1().grid_data() );
        auto hp = grid::create_mirror( v.block_2().grid_data() );
        grid::deep_copy( hp, v.block_2().grid_data() );
        FILE* f = std::fopen( fn.c_str(), "wb" );
        if ( !f )
            Kokkos::abort( "S2_RITZ_SAVE: cannot write" );
        const long nu = long( hu.comp_[0].size() ) * 3, np = long( hp.size() );
        std::fwrite( &nu, sizeof nu, 1, f );
        std::fwrite( &np, sizeof np, 1, f );
        for ( int d = 0; d < 3; ++d )
            std::fwrite( hu.comp_[d].data(), sizeof( *hu.comp_[d].data() ), hu.comp_[d].size(), f );
        std::fwrite( hp.data(), sizeof( *hp.data() ), hp.size(), f );
        std::fclose( f );
        util::logroot << "[m5] saved ritz" << k << " (" << l << ") to " << d << std::endl;
    }
    void m5_setup_()
    {
        Kokkos::fence();
        const auto  t12_0 = std::chrono::steady_clock::now(); // s12: setup wall time (printed with the E line)
        const char* e = terra::s20_env( "S2_MDEFL" );
        const char* er = terra::s20_env( "S2_MDEFL_ROT" );
        const char* ev_ = terra::s20_env( "S2_MDEFL_VSH" );
        m5_state_     = -1;
        if ( ( !e || !*e ) && ( !er || !*er ) && ( !ev_ || !*ev_ ) )
            return;
        {
            // s11 S2_MDEFL_GATE=fs: only with free slip on both shells; =t,R: additionally radius ratio r_min/r_max >= R
            const char* eg = terra::s20_env( "S2_MDEFL_GATE" );
            if ( eg && *eg )
            {
                const bool fs_c = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                                  grid::shell::BoundaryConditionFlag::FREESLIP;
                const bool fs_s = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                                  grid::shell::BoundaryConditionFlag::FREESLIP;
                const double rr  = prm_.mesh_parameters.radius_min / prm_.mesh_parameters.radius_max;
                const double rlo = eg[0] == 't' && std::strchr( eg, ',' ) ? std::atof( std::strchr( eg, ',' ) + 1 ) : 0.0;
                const bool   on  = fs_c && fs_s && rr >= rlo;
                util::logroot << "[s11] MDEFL gate " << eg << ": free slip " << fs_c << fs_s << ", radius ratio " << rr << " -> "
                              << ( on ? "ON" : "off" ) << std::endl;
                if ( !on )
                    return;
            }
        }
        std::vector< std::tuple< std::string, int, int > > grp;
        std::string s( e ? e : "" ), dir = s;
        int         n = s.empty() ? 0 : 1;
        if ( s.find( ',' ) != std::string::npos )
        {
            dir = s.substr( 0, s.find( ',' ) );
            n   = std::atoi( s.c_str() + s.find( ',' ) + 1 );
        }
        if ( terra::s20_env( "S2_MDEFL_RES" ) )
            m5_res_ = std::atoi( terra::s20_env( "S2_MDEFL_RES" ) );
        int rank = 0;
        MPI_Comm_rank( MPI_COMM_WORLD, &rank );
        for ( int k = 0; k < n; ++k )
        {
            m5_z_.push_back( m5_mk_( "m5z" ) );
            m5_kz_.push_back( m5_mk_( "m5kz" ) );
            auto&             z  = m5_z_.back();
            const std::string fn = dir + "/ritz" + std::to_string( k ) + "_r" + std::to_string( rank ) + ".bin";
            auto              hu = grid::create_mirror( z.block_1().grid_data() );
            auto              hp = grid::create_mirror( z.block_2().grid_data() );
            FILE*             f  = std::fopen( fn.c_str(), "rb" );
            long              nu = 0, np = 0;
            if ( !f || std::fread( &nu, sizeof nu, 1, f ) != 1 || std::fread( &np, sizeof np, 1, f ) != 1 || nu != long( hu.comp_[0].size() ) * 3 ||
                 np != long( hp.size() ) )
                Kokkos::abort( "S2_MDEFL: missing or mismatched vector file" );
            for ( int d = 0; d < 3; ++d )
                if ( std::fread( hu.comp_[d].data(), sizeof( *hu.comp_[d].data() ), hu.comp_[d].size(), f ) != hu.comp_[d].size() )
                    Kokkos::abort( "S2_MDEFL: short read" );
            if ( std::fread( hp.data(), sizeof( *hp.data() ), hp.size(), f ) != hp.size() )
                Kokkos::abort( "S2_MDEFL: short read" );
            std::fclose( f );
            {
                auto gu = z.block_1().grid_data();
                auto gp = z.block_2().grid_data();
                grid::deep_copy( gu, hu );
                grid::deep_copy( gp, hp );
                Kokkos::fence();
            }
            linalg::apply( *K_, z, m5_kz_.back() );
        }
        const int nr0 = n;
        if ( er && *er )
        {
            // search2 CLEAN-S m5 analytic space: rotations e_k x X times radial hats (rotation_deflation_field), velocity only
            std::vector< double > nodes;
            {
                std::stringstream ss( er );
                std::string       item;
                while ( std::getline( ss, item, ',' ) )
                    if ( !item.empty() )
                        nodes.push_back( std::stod( item ) );
            }
            const auto radii = coords_radii_[velocity_level_];
            double     rmin = 1e300, rmax = -1e300;
            auto       hr   = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, radii );
            for ( size_t a = 0; a < hr.extent( 0 ); ++a )
                for ( size_t c = 0; c < hr.extent( 1 ); ++c )
                {
                    rmin = std::min( rmin, double( hr( a, c ) ) );
                    rmax = std::max( rmax, double( hr( a, c ) ) );
                }
            MPI_Allreduce( MPI_IN_PLACE, &rmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &rmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            const int nh = 3 * int( nodes.size() );
            for ( int idx = 0; idx < nh; ++idx )
            {
                m5_z_.push_back( m5_mk_( "m5z" ) );
                m5_kz_.push_back( m5_mk_( "m5kz" ) );
                auto& z = m5_z_.back();
                linalg::assign( z, ScalarType( 0 ) );
                rotation_deflation_field< ScalarType >( idx, nodes, coords_shell_[velocity_level_], radii, rmin, rmax, z.block_1() );
                if ( rotations_ )
                    rotations_->project( z.block_1() );
                linalg::apply( *K_, z, m5_kz_.back() );
            }
            n += nh;
            grp.push_back( { std::string( "rot" ), n - nh, n } );
        }
        // search2 CLEAN-S s11: S2_MDEFL_VSH=types (subset of "T1,T2,C1,C2"), S2_MDEFL_VNODES=t0,t1,.. (radial hat peaks,
        // relative height), S2_MDEFL_TOP=1: last hat keeps the surface value. Tangential VSH fields x hats (vsh_deflation_field).
        // s12 S2_MDEFL_THIN=h,TYPES: thin shells ((r_max - r_min) / r_max <= h) use TYPES and S2_MDEFL_THIN_VNODES instead
        const char* en_thin = nullptr;
        if ( ev_ && *ev_ && terra::s20_env( "S2_MDEFL_THIN" ) && std::strchr( terra::s20_env( "S2_MDEFL_THIN" ), ',' ) )
        {
            const char*  et = terra::s20_env( "S2_MDEFL_THIN" );
            const double th = ( prm_.mesh_parameters.radius_max - prm_.mesh_parameters.radius_min ) / prm_.mesh_parameters.radius_max;
            const bool   on = th <= std::atof( et );
            util::logroot << "[s12] MDEFL thin gate: thickness ratio " << th << " bound " << std::atof( et ) << " -> " << on << std::endl;
            if ( on )
            {
                ev_     = std::strchr( et, ',' ) + 1;
                en_thin = terra::s20_env( "S2_MDEFL_THIN_VNODES" ) ? terra::s20_env( "S2_MDEFL_THIN_VNODES" ) : "1,2,3,4,5";
            }
        }
        if ( ev_ && *ev_ )
        {
            std::vector< double > nodes;
            {
                const char*       en = en_thin ? en_thin : terra::s20_env( "S2_MDEFL_VNODES" );
                std::stringstream ss( en && *en ? en : "0.1,0.3,0.5,0.7,0.9" );
                std::string       item;
                while ( std::getline( ss, item, ',' ) )
                    if ( !item.empty() )
                        nodes.push_back( std::stod( item ) );
            }
            const int  top   = terra::s20_env( "S2_MDEFL_TOP" ) ? std::atoi( terra::s20_env( "S2_MDEFL_TOP" ) ) : 1;
            const auto radii = coords_radii_[velocity_level_];
            double     rmin = 1e300, rmax = -1e300;
            auto       hr   = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, radii );
            for ( size_t a = 0; a < hr.extent( 0 ); ++a )
                for ( size_t c = 0; c < hr.extent( 1 ); ++c )
                {
                    rmin = std::min( rmin, double( hr( a, c ) ) );
                    rmax = std::max( rmax, double( hr( a, c ) ) );
                }
            MPI_Allreduce( MPI_IN_PLACE, &rmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &rmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            const std::string ts( ev_ );
            // s12: Q1 = divergence-free poloidal degree 1 x sin((j+1) pi f) radial profiles (j over the VNODES count)
            const char*       names[8] = { "T1", "T2", "C1", "C2", "P1", "P2", "Q1", "Q2" };
            const int         nm[8]    = { 3, 5, 3, 5, 3, 5, 3, 5 };
            for ( int t = 0; t < 8; ++t )
            {
                if ( ts.find( names[t] ) == std::string::npos )
                    continue;
                const int n0 = n;
                for ( int j = 0; j < int( nodes.size() ); ++j )
                    for ( int mm = 0; mm < nm[t]; ++mm )
                    {
                        m5_z_.push_back( m5_mk_( "m5z" ) );
                        m5_kz_.push_back( m5_mk_( "m5kz" ) );
                        auto& z = m5_z_.back();
                        linalg::assign( z, ScalarType( 0 ) );
                        if ( t >= 6 )
                            vsh_deflation_field< ScalarType >( t - 2, mm, j, nodes, top, coords_shell_[velocity_level_], radii, rmin,
                                                               rmax, z.block_1() );
                        else if ( t >= 4 ) // pressure fields (S2_MDEFL_VSH P1 / P2): Y_l x hat on the pressure level, mean removed
                        {
                            ysh_deflation_field< ScalarType >( t - 3, mm, j, nodes, top, coords_shell_[pressure_level_],
                                                               coords_radii_[pressure_level_], rmin, rmax, z.block_2() );
                        }
                        else
                            vsh_deflation_field< ScalarType >( t, mm, j, nodes, top, coords_shell_[velocity_level_], radii, rmin,
                                                               rmax, z.block_1() );
                        if ( rotations_ )
                            rotations_->project( z.block_1() );
                        linalg::apply( *K_, z, m5_kz_.back() );
                        ++n;
                    }
                grp.push_back( { std::string( names[t] ), n0, n } );
            }
        }
        Eigen::MatrixXd E( n, n );
        if ( n > 0 && m5_z_[0].multi_gs_available() )
            for ( int j = 0; j < n; ++j )
                E.col( j ) = m5_dots_( m5_z_, m5_kz_[j] );
        else
            for ( int i = 0; i < n; ++i )
                for ( int j = 0; j < n; ++j )
                    E( i, j ) = double( linalg::dot( m5_z_[i], m5_kz_[j] ) );
        if ( nr0 > 0 && !grp.empty() )
        {
            // s11 diagnosis: fraction of each loaded Ritz vector captured by each analytic group, in the K form
            // (c^T E_gg^+ c / E_kk, c_i = z_i^T K r_k) and in l2; also per radial hat (all types of that hat together)
            auto pinv = []( const Eigen::MatrixXd& M ) {
                Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( 0.5 * ( M + M.transpose() ) );
                const Eigen::VectorXd                            ev = es.eigenvalues();
                const double                                     mx = std::max( ev.cwiseAbs().maxCoeff(), 1e-300 );
                Eigen::VectorXd                                  iv( ev.size() );
                for ( int i = 0; i < int( ev.size() ); ++i )
                    iv( i ) = std::abs( ev( i ) ) > 1e-8 * mx ? 1.0 / ev( i ) : 0.0;
                return Eigen::MatrixXd( es.eigenvectors() * iv.asDiagonal() * es.eigenvectors().transpose() );
            };
            Eigen::MatrixXd G( n, n );
            for ( int i = 0; i < n; ++i )
                for ( int j = 0; j <= i; ++j )
                    G( i, j ) = G( j, i ) = double( linalg::dot( m5_z_[i], m5_z_[j] ) );
            auto frac = [&]( const std::vector< int >& idx, const int k ) {
                const int       m = int( idx.size() );
                Eigen::MatrixXd Eg( m, m ), Gg( m, m );
                Eigen::VectorXd c( m ), d( m );
                for ( int a = 0; a < m; ++a )
                {
                    c( a ) = 0.5 * ( E( idx[a], k ) + E( k, idx[a] ) );
                    d( a ) = G( idx[a], k );
                    for ( int b2 = 0; b2 < m; ++b2 )
                    {
                        Eg( a, b2 ) = E( idx[a], idx[b2] );
                        Gg( a, b2 ) = G( idx[a], idx[b2] );
                    }
                }
                return std::pair< double, double >( c.dot( pinv( Eg ) * c ) / E( k, k ), d.dot( pinv( Gg ) * d ) / G( k, k ) );
            };
            for ( int k = 0; k < nr0; ++k )
            {
                std::stringstream os;
                os << "[s11] ritz" << k << " r^T K r " << E( k, k ) << " captured K/l2:";
                std::vector< int > all;
                for ( const auto& g : grp )
                {
                    std::vector< int > idx;
                    for ( int i = std::get< 1 >( g ); i < std::get< 2 >( g ); ++i )
                        idx.push_back( i );
                    all.insert( all.end(), idx.begin(), idx.end() );
                    const auto p = frac( idx, k );
                    os << " " << std::get< 0 >( g ) << " " << p.first << "/" << p.second;
                    const std::string& gn = std::get< 0 >( g );
                    const int          nmg = gn == "rot" || gn == "T1" || gn == "C1" ? 3 : 5;
                    if ( p.second > 0.05 && int( idx.size() ) > nmg )
                    {
                        os << " [hats l2";
                        for ( int j = 0; j * nmg < int( idx.size() ); ++j )
                        {
                            std::vector< int > hj( idx.begin() + j * nmg, idx.begin() + ( j + 1 ) * nmg );
                            os << " " << frac( hj, k ).second;
                        }
                        os << "]";
                    }
                }
                const auto p = frac( all, k );
                os << " | all " << p.first << "/" << p.second;
                util::logroot << os.str() << std::endl;
            }
            if ( terra::s20_env( "S2_MDEFL_DIAG" ) )
            {
                util::logroot << "[s11] S2_MDEFL_DIAG: diagnosis only, no correction" << std::endl;
                m5_state_ = -1;
                return;
            }
        }
        s15_mode_ = terra::s20_env( "S2_MDEFL_SAFE" ) ? std::atoi( terra::s20_env( "S2_MDEFL_SAFE" ) ) : 0;
        s15_log_  = terra::s20_env( "S2_MDEFL_SAFELOG" ) ? std::atoi( terra::s20_env( "S2_MDEFL_SAFELOG" ) ) : 0;
        if ( const char* ea = terra::s20_env( "S2_MDEFL_AGATE" ) )
        {
            s15_ga_ = std::atof( ea );
            s15_gn_ = std::strchr( ea, ',' ) ? std::atoi( std::strchr( ea, ',' ) + 1 ) : 2;
        }
        if ( ( s15_mode_ > 0 || s15_log_ > 0 || s15_gn_ > 0 ) && n > 0 && m5_z_[0].multi_gs_available() )
        {
            s15_kkz_.clear();
            for ( int j = 0; j < n; ++j )
            {
                s15_kkz_.push_back( m5_mk_( "s15kkz" ) );
                linalg::apply( *K_, m5_kz_[j], s15_kkz_.back() );
            }
            s15_g_.resize( n, n );
            for ( int j = 0; j < n; ++j )
                s15_g_.col( j ) = m5_dots_( m5_kz_, m5_kz_[j] );
            s15_g_ = 0.5 * ( s15_g_ + s15_g_.transpose() );
            Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( s15_g_ );
            const Eigen::VectorXd ev = es.eigenvalues();
            Eigen::VectorXd       iv( n );
            for ( int i = 0; i < n; ++i )
                iv( i ) = ev( i ) > 1e-10 * ev( n - 1 ) ? 1.0 / ev( i ) : 0.0;
            s15_ginv_ = es.eigenvectors() * iv.asDiagonal() * es.eigenvectors().transpose();
            util::logroot << "[s15] safe mode " << s15_mode_ << ", |KZ|^2 eig " << ev.minCoeff() << " / " << ev.maxCoeff() << std::endl;
        }
        else
            s15_mode_ = 0, s15_log_ = 0, s15_gn_ = 0;
        {
            // pseudo-inverse (rotation-like combinations are near the free-slip null space)
            const double rt = terra::s20_env( "S2_MDEFL_RTOL" ) ? std::atof( terra::s20_env( "S2_MDEFL_RTOL" ) ) : 1e-8;
            Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( 0.5 * ( E + E.transpose() ) );
            const Eigen::VectorXd ev = es.eigenvalues();
            const double          mx = ev.cwiseAbs().maxCoeff();
            Eigen::VectorXd       iv( n );
            int                   rk = 0;
            for ( int i = 0; i < n; ++i )
            {
                iv( i ) = std::abs( ev( i ) ) > rt * mx ? 1.0 / ev( i ) : 0.0;
                rk += iv( i ) != 0.0;
            }
            m5_einv_ = terra::s20_env( "S2_MDEFL_LU" ) ? Eigen::MatrixXd( E.fullPivLu().inverse() )
                                                    : Eigen::MatrixXd( es.eigenvectors() * iv.asDiagonal() * es.eigenvectors().transpose() );
            util::logroot << "[m5] E rank " << rk << " of " << n << ", eig min/max " << ev.minCoeff() << " / " << ev.maxCoeff() << std::endl;
        }
        m5_r_    = m5_mk_( "m5r" );
        m5_state_ = 1;
        Kokkos::fence();
        util::logroot << "[s12] MDEFL setup wall " << std::chrono::duration< double >( std::chrono::steady_clock::now() - t12_0 ).count()
                      << " s" << std::endl;
        util::logroot << "[m5] S2_MDEFL " << n << " vectors from " << dir << ", res " << m5_res_ << ", E(0,0) " << E( 0, 0 )
                      << ", |E - E^T| " << ( E - E.transpose() ).norm() << std::endl;
    }
    // s14 S2_MDEFL_OUTER=N: the MDEFL coarse vectors (S2_MDEFL_VSH etc., same gates) are moved out of the cycle into the
    // outer FGMRES as fixed augmentation columns. Setup once: Z' = Z C with C = U L^-1/2 from K Z^T K Z = U L U^T
    // (eigenvalues below S2_MDEFL_OUTER_RTOL * max dropped), so K Z' is orthonormal; at most N columns kept.
    std::vector< linalg::VectorW1IsoW2W1< ScalarType > > s14_z_, s14_kz_;
    bool                                                 s14_done_ = false;
    void s14_outer_setup_()
    {
        if ( s14_done_ )
            return;
        s14_done_ = true;
        if ( m5_state_ == 0 )
            m5_setup_();
        if ( m5_state_ < 0 || m5_z_.empty() )
        {
            util::logroot << "[s14] outer augmentation: no coarse vectors (gate off)" << std::endl;
            return;
        }
        m5_state_ = -1; // no in-cycle correction
        Kokkos::fence();
        const auto      t0 = std::chrono::steady_clock::now();
        const int       n  = int( m5_z_.size() );
        Eigen::MatrixXd Gm( n, n );
        for ( int j = 0; j < n; ++j )
            Gm.col( j ) = m5_dots_( m5_kz_, m5_kz_[j] );
        Gm = 0.5 * ( Gm + Gm.transpose() );
        Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( Gm );
        const Eigen::VectorXd ev = es.eigenvalues();
        const double rt = aonly_env_( "S2_MDEFL_OUTER_RTOL", 1e-10 );
        const int    mx = std::max( 0, int( aonly_env_( "S2_MDEFL_OUTER", 0 ) ) );
        for ( int k = n - 1; k >= 0 && int( s14_z_.size() ) < mx; --k ) // largest first
        {
            if ( !( ev( k ) > rt * ev( n - 1 ) ) )
                break;
            const Eigen::VectorXd c = es.eigenvectors().col( k ) / std::sqrt( ev( k ) );
            s14_z_.push_back( m5_mk_( "s14z" ) );
            s14_kz_.push_back( m5_mk_( "s14kz" ) );
            linalg::assign( s14_z_.back(), 0 );
            linalg::assign( s14_kz_.back(), 0 );
            for ( int i = 0; i < n; ++i )
            {
                linalg::lincomb( s14_z_.back(), { 1.0, c( i ) }, { s14_z_.back(), m5_z_[i] } );
                linalg::lincomb( s14_kz_.back(), { 1.0, c( i ) }, { s14_kz_.back(), m5_kz_[i] } );
            }
        }
        const int mode = int( aonly_env_( "S2_MDEFL_OUTER_MODE", 1 ) );
        stokes_fgmres_double_->set_fixed_augmentation( &s14_z_, &s14_kz_, mode );
        stokes_fgmres_double_->fix_log_ = int( aonly_env_( "S2_MDEFL_OUTER_LOG", 0 ) );
        util::logroot << "[s14] mode " << mode << std::endl;
        Kokkos::fence();
        util::logroot << "[s14] outer augmentation: " << s14_z_.size() << " of " << n << " columns, |KZ|^2 eig "
                      << ev.minCoeff() << " / " << ev.maxCoeff() << ", setup "
                      << std::chrono::duration< double >( std::chrono::steady_clock::now() - t0 ).count() << " s" << std::endl;
    }
    void m5_correct_( linalg::VectorW1IsoW2W1< ScalarType >& x, const linalg::VectorW1IsoW2W1< ScalarType >& b )
    {
        if ( m5_state_ == 0 )
            m5_setup_();
        if ( m5_state_ < 0 )
            return;
        util::Timer     t( "m5_mdefl" );
        const int       n = int( m5_z_.size() );
        Eigen::VectorXd c( n );
        const bool fast = x.multi_gs_available();
        if ( m5_res_ )
        {
            linalg::apply( *K_, x, m5_r_ );
            linalg::lincomb( m5_r_, { 1.0, -1.0 }, { b, m5_r_ } );
            if ( fast )
                c = m5_dots_( m5_z_, m5_r_ );
            else
                for ( int i = 0; i < n; ++i )
                    c( i ) = double( linalg::dot( m5_z_[i], m5_r_ ) );
        }
        else if ( fast )
            c = m5_dots_( m5_z_, b ) - m5_dots_( m5_kz_, x );
        else
            for ( int i = 0; i < n; ++i )
                c( i ) = double( linalg::dot( m5_z_[i], b ) ) - double( linalg::dot( m5_kz_[i], x ) );
        Eigen::VectorXd y = m5_einv_ * c;
        if ( ( s15_mode_ > 0 || s15_log_ > 0 || s15_c_ < s15_gn_ ) && fast && !m5_res_ )
        {
            // g = (KZ)^T (b - K x) = (KZ)^T b - (K KZ)^T x (K symmetric); d|r|^2(y) = -2 y.g + y^T G y
            const Eigen::VectorXd g   = m5_dots_( m5_kz_, b ) - m5_dots_( s15_kkz_, x );
            const Eigen::VectorXd yl  = s15_ginv_ * g;
            const double          dG  = -2.0 * y.dot( g ) + y.dot( s15_g_ * y );
            const double          dL  = -yl.dot( g );
            const double          yGy = y.dot( s15_g_ * y );
            const double          al  = yGy > 0 ? y.dot( g ) / yGy : 0.0;
            if ( s15_c_ < s15_log_ )
            {
                linalg::apply( *K_, x, m5_r_ );
                linalg::lincomb( m5_r_, { 1.0, -1.0 }, { b, m5_r_ } );
                const double          r2 = double( linalg::dot( m5_r_, m5_r_ ) );
                const Eigen::VectorXd gt = m5_dots_( m5_kz_, m5_r_ );
                const double cosgl = y.norm() > 0 && yl.norm() > 0 ? y.dot( yl ) / ( y.norm() * yl.norm() ) : 0.0;
                util::logroot << "[s15log] " << s15_c_ << " |r| " << std::sqrt( r2 ) << " G->" << std::sqrt( std::max( 0.0, 1.0 + dG / r2 ) )
                              << " LS->" << std::sqrt( std::max( 0.0, 1.0 + dL / r2 ) ) << " alpha " << al << " |yG| " << y.norm() << " |yL| "
                              << yl.norm() << " cos " << cosgl << " gerr " << ( gt - g ).norm() / std::max( 1e-300, gt.norm() ) << std::endl;
            }
            ++s15_c_;
            if ( s15_c_ <= s15_gn_ )
            {
                s15_asum_ += std::abs( al );
                if ( s15_c_ == s15_gn_ )
                {
                    const bool off = s15_asum_ / s15_gn_ > s15_ga_;
                    util::logroot << "[s15] alpha gate: mean |alpha| over " << s15_gn_ << " applications " << s15_asum_ / s15_gn_
                                  << " bound " << s15_ga_ << " -> in-cycle step " << ( off ? "OFF" : "kept" ) << std::endl;
                    if ( off )
                        m5_state_ = -1;
                }
            }
            const bool acc = dG < 0;
            ( acc ? s15_nacc_ : s15_nrej_ )++;
            if ( s15_mode_ == 1 || ( s15_mode_ == 2 && !acc ) )
                y = yl;
            else if ( s15_mode_ == 3 && !acc )
                y.setZero();
            else if ( s15_mode_ == 4 )
                y *= std::min( 1.0, std::max( 0.0, al ) );
            if ( s15_log_ > 0 && ( s15_c_ % 200 ) == 0 )
                util::logroot << "[s15] applications " << s15_c_ << " Galerkin lowers |r| in " << s15_nacc_ << ", raises in " << s15_nrej_ << std::endl;
        }
        // s12 S2_MDEFL_SPLIT=N: for the first N corrections print |r_u|, |r_p| before and after (one extra K apply each)
        static int nsplit = terra::s20_env( "S2_MDEFL_SPLIT" ) ? std::atoi( terra::s20_env( "S2_MDEFL_SPLIT" ) ) : 0;
        static int csplit = 0;
        const bool split  = m5_res_ && csplit < nsplit;
        double     su0 = 0, sp0 = 0;
        if ( split )
        {
            su0 = std::sqrt( double( linalg::dot( m5_r_.block_1(), m5_r_.block_1() ) ) );
            sp0 = std::sqrt( double( linalg::dot( m5_r_.block_2(), m5_r_.block_2() ) ) );
        }
        if ( fast )
            for ( int o = 0; o < n; o += 16 )
            {
                std::vector< double >                                        cc;
                std::vector< const linalg::VectorW1IsoW2W1< ScalarType >* > xs;
                for ( int i = o; i < std::min( n, o + 16 ); ++i )
                {
                    cc.push_back( y( i ) );
                    xs.push_back( &m5_z_[i] );
                }
                x.multi_axpy( cc, xs );
            }
        else
            for ( int i = 0; i < n; ++i )
                linalg::lincomb( x, { 1.0, y( i ) }, { x, m5_z_[i] } );
        if ( split )
        {
            linalg::apply( *K_, x, m5_r_ );
            linalg::lincomb( m5_r_, { 1.0, -1.0 }, { b, m5_r_ } );
            const double su1 = std::sqrt( double( linalg::dot( m5_r_.block_1(), m5_r_.block_1() ) ) );
            const double sp1 = std::sqrt( double( linalg::dot( m5_r_.block_2(), m5_r_.block_2() ) ) );
            const double bu  = std::sqrt( double( linalg::dot( b.block_1(), b.block_1() ) ) );
            const double bp  = std::sqrt( double( linalg::dot( b.block_2(), b.block_2() ) ) );
            util::logroot << "[s12split] " << csplit << " |b_u| " << bu << " |b_p| " << bp << " |r_u| " << su0 << " -> " << su1
                          << " |r_p| " << sp0 << " -> " << sp1 << " |y| " << y.norm() << std::endl;
            ++csplit;
        }
    }

    void cx2_setup_( const bool gate )
    {
        const auto env_d = []( const char* n, const double d ) { const char* e = terra::s20_env( n ); return e ? std::atof( e ) : d; };
        if ( env_d( "S2_RITZ", 0 ) > 0 && stokes_fgmres_double_ )
        {
            stokes_fgmres_double_->set_ritz_callback(
                [this]( const linalg::VectorW1IsoW2W1< ScalarType >& v, const std::string& l ) { m5_ritz_save_( v, l ); cx_mode_stats_( v, l ); blk_capture_( v, l ); if ( terra::s20_env( "S2_PIN" ) ) pin_stats_( v, l ); if ( terra::s20_env( "S2_H12" ) ) h12_stats_( v, l ); },
                int( env_d( "S2_RITZ", 4 ) ), int( env_d( "S2_RITZ_AT", 0 ) ) );
            util::logroot << "CX4 Ritz diagnostics: " << int( env_d( "S2_RITZ", 4 ) ) << " vectors, also at inner it "
                          << int( env_d( "S2_RITZ_AT", 0 ) ) << std::endl;
        }
        blk_on_ = false;
        blk_ext_ = false;
        // s20 S2_BLK_EXT fmin (needs S2_BLK 2 and S2_BLK_BEND t): outside the CX gate, when the stiff fraction is in
        // [fmin, S2_BLK_FMAX]: blocks with thin = sd_mid/sd_min >= t only (rigid + bending modes), nothing else changes.
        if ( !gate && env_d( "S2_BLK", 0 ) >= 2 && env_d( "S2_BLK_BEND", 0 ) > 0 && env_d( "S2_BLK_EXT", 0 ) > 0 &&
             cx_stiff_frac_ >= env_d( "S2_BLK_EXT", 0 ) && cx_stiff_frac_ <= env_d( "S2_BLK_FMAX", 1.0 ) )
        {
            blk_ext_ = true;
            util::logroot << "S20 ext blocks: stiff fraction " << cx_stiff_frac_ << " >= S2_BLK_EXT -> elongated blocks" << std::endl;
            blk2_setup_();
            blk_ext_ = false;
            return;
        }
        if ( !gate )
            return;
        if ( env_d( "S2_BLK", 0 ) > 0 && cx_stiff_frac_ <= env_d( "S2_BLK_FMAX", 1.0 ) ) // S2_BLK_FMAX: compact inclusions only
            blk_setup_();
        else if ( env_d( "S2_BLK", 0 ) > 0 )
            util::logroot << "X7 blocks: stiff fraction " << cx_stiff_frac_ << " > S2_BLK_FMAX -> off" << std::endl;
        if ( env_d( "S2_PAT", 0 ) > 0 )
            pat_setup_();
        const int sweeps = int( env_d( "S2_CX_SWEEPS", 0 ) );
        // cx3 surface gate: S2_CX_SURF_MAX s > 0: the weighted Krylov settings (WK, KW) only when the stiff surface
        // ratio < s (compact inclusions); default 0 = no condition.
        const double smax  = env_d( "S2_CX_SURF_MAX", 0 );
        // cx3 moderate-stiffness gate: S2_CX_F10_MAX m > 0: weighted Krylov only when the fraction of nodes with
        // eta > 10 x layer geo-mean is < m (embedded inclusions: few moderately stiff nodes; random fields: broad).
        const double f10max = env_d( "S2_CX_F10_MAX", 0 );
        const bool   wk_on  = ( !( smax > 0 ) || cx_surf_ < smax ) && ( !( f10max > 0 ) || cx_f10_ < f10max );
        util::logroot << "CX3 Krylov gate: surface ratio " << cx_surf_ << " max " << smax << ", f10 " << cx_f10_ << " max " << f10max
                      << " -> weighted Krylov " << wk_on << std::endl;
        const double kwa = env_d( "S2_CX_KW_A", 0 );
        if ( wk_on && kwa > 0 )
        {
            if ( mono_ )
                mono_->set_cx_kw( kwa );
            else if ( mono_lp_kw_ )
                mono_lp_kw_( kwa );
            util::logroot << "CX3 K-cycle weights |D_A^-1|^" << kwa << " (mono " << bool( mono_ ) << ")" << std::endl;
        }
        util::logroot << "CX2 setup: sweeps " << sweeps << " mono " << bool( mono_ ) << " lp " << bool( mono_lp_cx_ ) << " lmd "
                      << cx_lmd_.extent( 0 ) << std::endl;
        if ( sweeps > 0 && ( mono_ || mono_lp_cx_ ) && cx_lmd_.extent( 0 ) > 0 )
        {
            const int    nlev = int( env_d( "S2_CX_LEVELS", 2 ) );
            const double lr   = std::log( prm_.stokes_solver_parameters.s2_stiff_ratio );
            const double rmx = prm_.mesh_parameters.radius_max, rmn = prm_.mesh_parameters.radius_min;
            const int    NB  = int( cx_lmd_.extent( 0 ) ) - 1;
            for ( int vl = velocity_level_; vl > velocity_level_ - nlev && vl >= 1; --vl )
            {
                linalg::VectorW1Vec< ScalarType > chi( "cx_chi", *domains_[vl], ownership_mask_[vl] );
                auto       cd  = chi.grid_data();
                const auto eta = eta_[vl].grid_data();
                const auto rad = coords_radii_[vl];
                const auto lmd = cx_lmd_;
                Kokkos::parallel_for(
                    "cx_chi",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 },
                        { long( cd.extent( 0 ) ), long( cd.extent( 1 ) ), long( cd.extent( 2 ) ), long( cd.extent( 3 ) ) } ),
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                        const double depth = ( rmx - rad( s, r ) ) / ( rmx - rmn );
                        int          b     = int( depth * NB + 0.5 );
                        b                  = b < 0 ? 0 : ( b > NB ? NB : b );
                        const double v = Kokkos::log( double( eta( s, x, y, r ) ) ) - lmd( b ) > lr ? 1.0 : 0.0;
                        for ( int k = 0; k < 3; ++k )
                            cd( s, x, y, r, k ) = ScalarType( v );
                    } );
                Kokkos::fence();
                if ( mono_ )
                    mono_->set_cx_local( vl, chi, sweeps, env_d( "S2_CX_OMEGA", 1.0 ), int( env_d( "S2_CX_L1", 0 ) ) );
                else
                {
                    linalg::VectorW1Vec< float > chif( "cx_chi_f", *domains_[vl], ownership_mask_[vl] );
                    linalg::convert( chi, chif );
                    mono_lp_cx_( vl, chif, sweeps, env_d( "S2_CX_OMEGA", 1.0 ), int( env_d( "S2_CX_L1", 0 ) ) );
                }
            }
        }
        if ( wk_on && env_d( "S2_CX_WK", 0 ) > 0 && stokes_fgmres_double_ )
        {
            const double a = env_d( "S2_CX_WK_A", 1.0 ), bb = env_d( "S2_CX_WK_B", 1.0 );
            if ( !cx_ws_ )
            {
                cx_ws_.emplace( "cx_ws", *domains_[velocity_level_], *domains_[pressure_level_], ownership_mask_[velocity_level_],
                                ownership_mask_[pressure_level_] );
                cx_wsi_.emplace( "cx_wsi", *domains_[velocity_level_], *domains_[pressure_level_], ownership_mask_[velocity_level_],
                                 ownership_mask_[pressure_level_] );
            }
            auto       wu = cx_ws_->block_1().grid_data();
            auto       wp = cx_ws_->block_2().grid_data();
            const auto du = inverse_diagonals_[velocity_level_].grid_data();
            const auto mp = lumped_diagonal_pmass_.grid_data();
            Kokkos::parallel_for(
                "cx_ws_u",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { long( wu.extent( 0 ) ), long( wu.extent( 1 ) ), long( wu.extent( 2 ) ), long( wu.extent( 3 ) ) } ),
                KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                    for ( int k = 0; k < 3; ++k )
                    {
                        const double d     = Kokkos::abs( double( du( s, x, y, r, k ) ) );
                        wu( s, x, y, r, k ) = d > 0 ? Kokkos::pow( d, 0.5 * a ) : 1.0;
                    }
                } );
            Kokkos::parallel_for(
                "cx_ws_p",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { long( wp.extent( 0 ) ), long( wp.extent( 1 ) ), long( wp.extent( 2 ) ), long( wp.extent( 3 ) ) } ),
                KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                    const double m     = Kokkos::abs( double( mp( s, x, y, r ) ) );
                    wp( s, x, y, r ) = m > 0 ? Kokkos::pow( m, 0.5 * bb ) : 1.0;
                } );
            Kokkos::fence();
            linalg::assign( *cx_wsi_, *cx_ws_ );
            linalg::invert_entries( *cx_wsi_ );
            stokes_fgmres_double_->set_row_scale( &*cx_ws_, &*cx_wsi_, int( env_d( "S2_CX_WK_CHECK", 5 ) ) );
            // cx5: S2_RITZ_AUG k (+ S2_RITZ_AUG_RESTART m): GMRES-E only under the weighted-Krylov gate: k harmonic
            // Ritz vectors (smallest |theta|) of each cycle seed the next cycle; restart m. Default off.
            const int rk = int( env_d( "S2_RITZ_AUG", 0 ) );
            if ( rk > 0 && !cx_ritz_set_ )
            {
                std::vector< linalg::VectorW1IsoW2W1< ScalarType > > aug;
                for ( int i = 0; i < rk; ++i )
                    aug.emplace_back( "cx_ritz_aug", *domains_[velocity_level_], *domains_[pressure_level_],
                                      ownership_mask_[velocity_level_], ownership_mask_[pressure_level_] );
                stokes_fgmres_double_->set_augmentation( aug );
                const int rm = int( env_d( "S2_RITZ_AUG_RESTART", 0 ) );
                if ( rm > 0 )
                    stokes_fgmres_double_->set_restart( std::min( rm, prm_.stokes_solver_parameters.krylov_restart ) );
                cx_ritz_set_ = true;
                util::logroot << "CX5 GMRES-E: " << rk << " Ritz vectors per cycle, restart " << rm << std::endl;
            }
            util::logroot << "CX weighted Krylov: a " << a << " b " << bb << ", plain check every "
                          << int( env_d( "S2_CX_WK_CHECK", 5 ) ) << std::endl;
        }
    }
    double                      gn_eta_min_  = 0;
    double                      gn_nbr_      = 0;
    double                      gn_nlat_     = 0;
    double                      gn_lrr_      = 1; ///< (GC/GN) max layer-mean radial viscosity ratio
    bool                        hc_cs_on_    = true;
    int                         gca_max_eff_ = -1000;
    // T10K --stokes-mono-float: the separate-precision mono cycle (type-erased)
    std::function< void( linalg::VectorW1IsoW2W1< ScalarType >&, const linalg::VectorW1IsoW2W1< ScalarType >& ) > mono_lp_apply_;
    std::function< void( const std::vector< linalg::VectorW1Scalar< ScalarType > >& ) >                           mono_lp_refresh_;
    std::function< void( bool ) >                                                                                  mono_lp_robust_;
    std::function< void( bool ) >                                                                                  mono_lp_theta_;
    // (GN, GEN v3) automatic float -> double switch of the separate-precision cycle (--stokes-hc-auto-double)
    struct GnLp
    {
        decltype( mono_lp_apply_ )   apply;
        decltype( mono_lp_refresh_ ) refresh;
        decltype( mono_lp_robust_ )  robust;
        decltype( mono_lp_theta_ )   theta;
    };
    GnLp                    mono_lp_f_, mono_lp_d_;
    std::function< void() > mono_lp_make_double_;
    bool                    gn_lp_double_  = false;
    bool                    gn_lp_f_stale_ = false;
    bool                    gn_lp_d_stale_ = false;
    int                     gn_lp_r_       = -1;
    int                     gn_lp_g_       = -1;
    void gn_select_lp_precision_( const bool r )
    {
        const double t = prm_.stokes_solver_parameters.hc_auto_double;
        if ( ( t == 0 && prm_.stokes_solver_parameters.hc_auto_double_lrr <= 0 ) || !mono_lp_make_double_ )
            return;
        bool       want = t < 0 ? r : ( t > 0 && gn_contrast_ > t );
        // (GN, GEN v4 arm) also double when the layer-mean radial viscosity ratio exceeds a threshold (robust mode only)
        const double tl = prm_.stokes_solver_parameters.hc_auto_double_lrr;
        if ( tl > 0 && r && gn_lrr_ > tl )
            want = true;
        if ( prm_.stokes_solver_parameters.hc_auto_double_gca_gate > 0 && gca_max_eff_ > -1000 &&
             gca_max_eff_ != prm_.stokes_solver_parameters.gca_max_level )
            want = false;
        if ( want == gn_lp_double_ )
            return;
        if ( want && !mono_lp_d_.apply )
        {
            mono_lp_make_double_();
            gn_lp_d_stale_ = false;
        }
        gn_lp_double_ = want;
        GnLp& a       = want ? mono_lp_d_ : mono_lp_f_;
        bool& stale   = want ? gn_lp_d_stale_ : gn_lp_f_stale_;
        if ( stale )
        {
            a.refresh( eta_ );
            stale = false;
        }
        if ( gn_lp_r_ >= 0 )
            a.robust( gn_lp_r_ > 0 );
        if ( gn_lp_g_ >= 0 )
            a.theta( gn_lp_g_ > 0 );
        util::logroot << "HC auto: multigrid cycle in " << ( want ? "DOUBLE" : "float" ) << " (contrast " << gn_contrast_
                      << ", rule " << t << ")" << std::endl;
    }
    std::unique_ptr< VelocityDeflation< Viscous > >   mono_f_defl_;
    bool                                              mono_f_rf_       = false;
    int                                               mono_f_rf_mode_  = 0;
    int                                               mono_f_bz_epoch_ = -2;
    double                                            mono_f_bz_sign_  = 1.0;
    std::vector< linalg::VectorW1Scalar< ScalarType > > mono_f_bz_;
    /// B z_i for the residual-free deflation, with a check that z_i^T G p = sign (B z_i)^T p (else rf off).
    void build_bz_( const int m )
    {
        util::Timer t( "mono_deflation_bz_setup" );
        mono_f_bz_epoch_ = mono_f_defl_->built_epoch();
        const auto mk    = [&]( const std::string& n ) {
            return linalg::VectorW1Scalar< ScalarType >( n, *domains_[pressure_level_], ownership_mask_[pressure_level_] );
        };
        while ( static_cast< int >( mono_f_bz_.size() ) < m )
            mono_f_bz_.push_back( mk( "mono_f_bz" ) );
        auto ptest = mk( "mono_f_ptest" );
        linalg::randomize( ptest );
        linalg::apply( K_->block_12(), ptest, mono_f_t_ );
        std::vector< double > a( m ), bb( m );
        double                amax = 0;
        for ( int i = 0; i < m; i++ )
        {
            mono_f_defl_->z_vector( i, mono_f_r_ );
            linalg::apply( K_->block_21(), mono_f_r_, mono_f_bz_[i] );
            a[i]  = linalg::dot( mono_f_r_, mono_f_t_ );
            bb[i] = linalg::dot( mono_f_bz_[i], ptest );
            amax  = std::max( amax, std::abs( a[i] ) );
        }
        double sab = 0;
        for ( int i = 0; i < m; i++ )
            sab += a[i] * bb[i];
        mono_f_bz_sign_ = sab < 0 ? -1.0 : 1.0;
        for ( int i = 0; i < std::min( m, 6 ); i++ )
            logroot << "  rf check i=" << i << " zGp=" << a[i] << " Bz.p=" << bb[i] << std::endl;
        double err      = 0;
        for ( int i = 0; i < m; i++ )
            err = std::max( err, std::abs( a[i] - mono_f_bz_sign_ * bb[i] ) );
        const bool ok = m == 0 || err <= 1e-8 * amax;
        logroot << "Residual-free deflation: z^T G p vs (B z)^T p, sign " << mono_f_bz_sign_ << ", max err " << err
                << " / " << amax << ( ok ? " ok" : " MISMATCH -> residual path" ) << std::endl;
        if ( !ok )
            mono_f_rf_ = false;
    }
    linalg::VectorW1Vec< ScalarType >                 mono_f_r_, mono_f_t_;
    std::shared_ptr< LowPrecVCycle< float, Viscous > > lowprec_;
    std::optional< Viscous >    A_prec_; ///< fine velocity operator of the preconditioners (--stokes-precond-no-penalty)
    Viscous&                    A_pc() { return A_prec_ ? *A_prec_ : K_->block_11(); }
    std::unique_ptr< PrecVisc > prec_11_inner_; ///< cheaper V-cycle of the Schur iteration
    int                         viscosity_epoch_ = 0;
    bool                                                 fsfs_ = false;
    std::shared_ptr< RigidRotations< ScalarType > >      rotations_;
    using Coarse = StokesCoarseSpace< ScalarType, Stokes, linalg::VectorW1IsoW2W1< ScalarType > >;
    std::shared_ptr< Coarse > coarse_;
    bool                        lagged_velocity_set_ = false;

    // Schur preconditioner pieces.
    linalg::VectorW1Scalar< ScalarType > k_pm_;
    std::unique_ptr< PressureMass >      pmass_;
    linalg::VectorW1Scalar< ScalarType > lumped_diagonal_pmass_;
    std::unique_ptr< PrecSchur >         inv_lumped_pmass_;
    std::shared_ptr< WBfbt >             bfbt_;
    bool                                 bfbt_selftest_done_ = false;
    bool                                 schur_ritz_done_    = false;

    // Outer Stokes preconditioner / solver. Exactly one of the two FGMRES variants
    // is allocated, selected by use_float_basis_ (--stokes-float-krylov-basis).
    linalg::VectorW1IsoW2W1< ScalarType > triangular_prec_tmp_;
    std::unique_ptr< PrecStokes >         prec_stokes_;
    // Mono hybrids (--stokes-mono-hybrid).
    linalg::VectorW1IsoW2W1< ScalarType > hybrid_tri_tmp_, hy_r_, hy_x_, hy_t_;
    std::unique_ptr< PrecStokes >         prec_bt_;
    std::unique_ptr< VelPrecHandle >      vel_prec_hy_;
    int                                   hy_count_ = 0;
    bool                                  use_float_basis_ = false;
    std::unique_ptr< FGMRESDouble >       stokes_fgmres_double_;
    std::unique_ptr< FGMRESFloat >        stokes_fgmres_float_;
    std::vector< ResidualEntry >          last_residual_history_;
};

} // namespace terra::mantlecirculation
