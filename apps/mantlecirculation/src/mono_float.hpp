#pragma once

#include "util/s20_config.hpp"
#include <cmath>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "fe/wedge/operators/shell/divergence_kerngen.hpp"
#include "fe/wedge/operators/shell/epsilon_divdiv_kerngen.hpp"
#include "fe/wedge/operators/shell/gradient_kerngen.hpp"
#include "fe/wedge/operators/shell/kmass.hpp"
#include "fe/wedge/operators/shell/prolongation_constant.hpp"
#include "fe/wedge/operators/shell/restriction_constant.hpp"
#include "kernels/common/grid_operations.hpp"
#include "linalg/solvers/chebyshev.hpp"
#include "linalg/vector_w1.hpp"

#include "monolithic_stokes_multigrid.hpp"

namespace terra::mantlecirculation {

/// T10K: the monolithic Stokes multigrid cycle in single precision (--stokes-mono-precision float).
///
/// The whole hierarchy (viscous / gradient / divergence operators, Chebyshev smoothers, transfers, pressure masses,
/// coarsest-level sweeps, level vectors) is stored and worked in float. The viscous operators keep the stored node
/// coordinates in double (EpsilonDivDivKerngen< float, 3, double >, as LowPrecVCycle) so the Jacobian stays accurate;
/// gradient and divergence read float copies of the coordinates and free-slip normals. The double outer FGMRES
/// residual and operator are untouched: the double preconditioner input is converted down, the float cycle runs, the
/// correction is converted up. The velocity deflation (if any) is applied by the caller in double afterwards.
template < typename F >
class MonoLowPrec
{
  public:
    using ViscousF  = fe::wedge::operators::shell::EpsilonDivDivKerngen< F, 3, double >;
    using GradF     = fe::wedge::operators::shell::GradientKerngen< F >;
    using DivF      = fe::wedge::operators::shell::DivergenceKerngen< F >;
    using SmootherF = linalg::solvers::Chebyshev< ViscousF >;
    using ProlF     = fe::wedge::operators::shell::ProlongationVecConstant< F >;
    using RestrF    = fe::wedge::operators::shell::RestrictionVecConstant< F >;
    using PMassF    = fe::wedge::operators::shell::KMass< F >;
    using MonoF     = MonolithicStokesMultigrid< F, ViscousF, GradF, DivF, SmootherF, ProlF, RestrF, PMassF >;
    using Settings  = MonoSettings;
    using SVecD     = linalg::VectorW1IsoW2W1< double >;
    using SVecF     = linalg::VectorW1IsoW2W1< F >;
    using VVecF     = linalg::VectorW1Vec< F >;
    using PVecF     = linalg::VectorW1Scalar< F >;

    struct Config
    {
        bool   fsfs               = false;
        int    precond_no_penalty = 0;
        double penalty_epsilon    = 0;
        double penalty_epsilon_coarse = 0;
    };

    MonoLowPrec(
        const std::vector< std::shared_ptr< grid::shell::DistributedDomain > >&           domains,
        const std::vector< grid::Grid3DDataVec< double, 3 > >&                             coords_shell,
        const std::vector< grid::Grid2DDataScalar< double > >&                             coords_radii,
        const std::vector< grid::Grid4DDataScalar< grid::NodeOwnershipFlag > >&            ownership_mask,
        const std::vector< grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag > >&     boundary_mask,
        grid::shell::BoundaryConditions&                                                   bcs,
        const std::vector< linalg::VectorW1Scalar< double > >&                             eta,
        const std::optional< std::pair< grid::Grid3DDataVec< double, 3 >, grid::Grid3DDataVec< double, 3 > > >&
                        freeslip_normals,
        const int       velocity_level,
        const Config&   cfg,
        const Settings& settings )
    : num_levels_( static_cast< int >( domains.size() ) )
    , velocity_level_( velocity_level )
    , cfg_( cfg )
    {
        util::logroot << "Mono: monolithic multigrid cycle in a separate " << sizeof( F ) << "-byte hierarchy (double outer FGMRES)" << std::endl;
        const int fine = velocity_level_;
        if ( fine != num_levels_ - 1 )
            Kokkos::abort( "MonoLowPrec: the velocity level must be the finest level" );

        for ( int l = 0; l < num_levels_; ++l )
        {
            coords_shell_f_.emplace_back(
                "mono_f_coords_" + std::to_string( l ),
                coords_shell[l].extent( 0 ),
                coords_shell[l].extent( 1 ),
                coords_shell[l].extent( 2 ) );
            kernels::common::copy_convert( coords_shell[l], coords_shell_f_.back() );
            coords_radii_f_.emplace_back(
                "mono_f_radii_" + std::to_string( l ), coords_radii[l].extent( 0 ), coords_radii[l].extent( 1 ) );
            kernels::common::copy_convert( coords_radii[l], coords_radii_f_.back() );
            eta_f_.emplace_back( "mono_f_eta_" + std::to_string( l ), *domains[l], ownership_mask[l] );
            inv_diag_f_.emplace_back( "mono_f_invdiag_" + std::to_string( l ), *domains[l], ownership_mask[l] );
            tmp_f_.emplace_back( "mono_f_tmp_" + std::to_string( l ), *domains[l], ownership_mask[l] );
            tmp2_f_.emplace_back( "mono_f_tmp2_" + std::to_string( l ), *domains[l], ownership_mask[l] );
            eta_eff_.emplace_back( "mono_f_etaeff_" + std::to_string( l ), *domains[l], ownership_mask[l] );
        }

        ones_d_ = linalg::VectorW1Scalar< double >( "mono_f_ones", *domains[fine], ownership_mask[fine] );
        linalg::assign( ones_d_, 1.0 );
        convert_eta_( eta );

        // Coarse viscous operators (levels 0 .. fine - 1), double coordinates.
        A_c_f_.reserve( num_levels_ - 1 );
        for ( int l = 0; l < num_levels_ - 1; ++l )
        {
            A_c_f_.emplace_back(
                *domains[l], coords_shell[l], coords_radii[l], boundary_mask[l], eta_f_[l].grid_data(), bcs, false );
            if ( cfg.fsfs )
            {
                A_c_f_.back().set_penalty_epsilon( F( ( l == 0 ? cfg.penalty_epsilon_coarse : cfg.penalty_epsilon ) / s_ ) );
                if ( cfg.precond_no_penalty >= 2 || ( cfg.precond_no_penalty == 1 && l > 0 ) )
                    A_c_f_.back().disable_penalty();
            }
            P_f_.emplace_back( linalg::OperatorApplyMode::Add );
            R_f_.emplace_back( *domains[l] );
        }
        {
            const bool zero_cmb = grid::shell::get_boundary_condition_flag( bcs, grid::shell::ShellBoundaryFlag::CMB ) ==
                                  grid::shell::BoundaryConditionFlag::DIRICHLET;
            const bool zero_surface =
                grid::shell::get_boundary_condition_flag( bcs, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                grid::shell::BoundaryConditionFlag::DIRICHLET;
            for ( auto& r : R_f_ )
                r.set_dirichlet_boundary_zeroing( zero_cmb, zero_surface );
        }

        // Finest level: viscous (the preconditioner operator: penalty only without --stokes-precond-no-penalty),
        // gradient and divergence.
        A_f_.emplace(
            *domains[fine], coords_shell[fine], coords_radii[fine], boundary_mask[fine], eta_f_[fine].grid_data(), bcs, false );
        if ( cfg.fsfs && cfg.precond_no_penalty == 0 )
            A_f_->set_penalty_epsilon( F( cfg.penalty_epsilon / s_ ) );
        else
            A_f_->disable_penalty(); // as A_prec_ (a fresh operator would run the penalty path)
        G_f_.emplace( *domains[fine], *domains[fine - 1], coords_shell_f_[fine], coords_radii_f_[fine], boundary_mask[fine], bcs );
        B_f_.emplace( *domains[fine], *domains[fine - 1], coords_shell_f_[fine], coords_radii_f_[fine], boundary_mask[fine], bcs );
        if ( freeslip_normals )
        {
            const auto& [nc, ns] = *freeslip_normals;
            A_f_->set_freeslip_normals( nc, ns );
            normals_cmb_f_     = grid::Grid3DDataVec< F, 3 >( "mono_f_ncmb", nc.extent( 0 ), nc.extent( 1 ), nc.extent( 2 ) );
            normals_surface_f_ = grid::Grid3DDataVec< F, 3 >( "mono_f_nsurf", ns.extent( 0 ), ns.extent( 1 ), ns.extent( 2 ) );
            kernels::common::copy_convert( nc, normals_cmb_f_ );
            kernels::common::copy_convert( ns, normals_surface_f_ );
            G_f_->set_freeslip_normals( normals_cmb_f_, normals_surface_f_ );
            B_f_->set_freeslip_normals( normals_cmb_f_, normals_surface_f_ );
        }

        compute_inverse_diagonals_();

        if ( const char* e = terra::s20_env( "TERRA_MONOF_CHECK" ); e && std::atoi( e ) > 0 )
            check_operators_( domains, coords_shell, coords_radii, ownership_mask, boundary_mask, bcs, eta, freeslip_normals );

        const typename MonoF::Hierarchy h{ domains,
                                           coords_shell_f_,
                                           coords_radii_f_,
                                           ownership_mask,
                                           boundary_mask,
                                           bcs,
                                           eta_f_,
                                           inv_diag_f_,
                                           tmp_f_,
                                           tmp2_f_,
                                           A_c_f_,
                                           P_f_,
                                           R_f_,
                                           *A_f_,
                                           *G_f_,
                                           *B_f_,
                                           velocity_level_ };
        mono_ = std::make_unique< MonoF >( h, settings, nullptr );

        xf_ = SVecF( "mono_f_x", *domains[fine], *domains[fine - 1], ownership_mask[fine], ownership_mask[fine - 1] );
        bf_ = SVecF( "mono_f_b", *domains[fine], *domains[fine - 1], ownership_mask[fine], ownership_mask[fine - 1] );
    }

    /// agent GC: take the coarse viscous operators' coefficient from these Q0 (per hex) fields (double, unscaled) on
    /// the levels l <= max_l (filled by the caller before each refresh_viscosity).
    void set_q0_source( const std::vector< grid::Grid4DDataScalar< double > >* src, const int max_l, const bool pmass = false )
    {
        q0_src_   = src;
        q0_max_l_ = max_l;
        if ( pmass )
            mono_->set_pmass_q0( &q0_f_ );
    }

    /// agent GC: coarse operators that carry baked (GCA) matrices in this double hierarchy get them copied (scaled by
    /// 1 / s) in every refresh_viscosity.
    template < typename DoubleViscousVec >
    void set_baked_source( DoubleViscousVec* A_c, const bool galerkin_pmass = false )
    {
        galerkin_pmass_ = galerkin_pmass;
        copy_baked_ = [this, A_c]() {
            for ( int l = 0; l < num_levels_ - 1 && l < static_cast< int >( A_c->size() ); ++l )
                if ( ( *A_c )[l].has_baked() )
                {
                    A_c_f_[l].copy_baked_from( ( *A_c )[l], 1.0 / s_ );
                    util::logroot << "Mono (" << sizeof( F ) << "-byte): GCA matrices on level index " << l << std::endl;
                }
                else
                    A_c_f_[l].clear_baked(); // (GN, HC) level switched out of GCA
        };
    }

    void set_robust( const bool r ) { mono_->set_robust( r ); }
    /// search2 CLEAN-X (cx3): see MonolithicStokesMultigrid::set_cx_kw
    void set_cx_kw( const double a ) { mono_->set_cx_kw( a ); }
    /// search2 CLEAN-X (cx2): see MonolithicStokesMultigrid::set_cx_local
    void set_cx_local( const int vl, const VVecF& chi, const int sweeps, const double omega, const int l1 )
    {
        mono_->set_cx_local( vl, chi, sweeps, omega, l1 );
    }
    void set_theta_levels_active( const bool on ) { mono_->set_theta_levels_active( on ); } ///< (GN, HC) auto contrast switch
    void refresh_viscosity( const std::vector< linalg::VectorW1Scalar< double > >& eta )
    {
        convert_eta_( eta );
        convert_q0_();
        if ( copy_baked_ )
            copy_baked_();
        set_penalties_();
        compute_inverse_diagonals_();
        if ( galerkin_pmass_ )
            galerkin_pmass_eta_();
        mono_->refresh_viscosity();
    }

    /// agent GC (--stokes-gca-pmass 1): on GCA levels the coarse 1/eta pressure mass takes the viscosity the Galerkin
    /// operator implies: eta_eff = eta * sum_k diag(A_gca)_k / sum_k diag(A_direct(eta))_k per node.
    void galerkin_pmass_eta_()
    {
        if ( static_cast< int >( eta_eff_on_.size() ) != num_levels_ )
        {
            eta_eff_on_.assign( num_levels_, 0 );
            mono_->set_pmass_eta( &eta_eff_, &eta_eff_on_ );
        }
        for ( int l = 0; l < num_levels_ - 1; ++l )
        {
            eta_eff_on_[l] = 0;
            if ( !A_c_f_[l].has_baked() )
                continue;
            auto& A = A_c_f_[l];
            A.baked_valid_ = false;
            linalg::assign( tmp2_f_[l], F( 1 ) );
            A.set_diagonal( true );
            linalg::apply( A, tmp2_f_[l], tmp_f_[l] ); // direct diagonal
            A.set_diagonal( false );
            A.baked_valid_ = true;
            auto       dd = tmp_f_[l].grid_data();
            auto       ig = inv_diag_f_[l].grid_data();
            auto       e  = eta_f_[l].grid_data();
            auto       ee = eta_eff_[l].grid_data();
            Kokkos::parallel_for(
                "mono_f_eta_eff",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 },
                    { static_cast< long >( e.extent( 0 ) ), static_cast< long >( e.extent( 1 ) ), static_cast< long >( e.extent( 2 ) ),
                      static_cast< long >( e.extent( 3 ) ) } ),
                KOKKOS_LAMBDA( const long a, const long x, const long y, const long r ) {
                    double g = 0, d = 0;
                    for ( int k = 0; k < 3; ++k )
                    {
                        g += ig( a, x, y, r, k ) != 0 ? 1.0 / ig( a, x, y, r, k ) : 0.0;
                        d += dd( a, x, y, r, k );
                    }
                    ee( a, x, y, r ) = static_cast< F >( d > 0 && g > 0 ? e( a, x, y, r ) * g / d : e( a, x, y, r ) );
                } );
            Kokkos::fence();
            eta_eff_on_[l] = 1;
        }
        util::logroot << "Mono (" << sizeof( F ) << "-byte): Galerkin-diagonal viscosity in the coarse pressure masses" << std::endl;
    }

    /// x ~ K^-1 b: convert down, float cycle, convert up (no deflation here).
    void apply( SVecD& x, const SVecD& b )
    {
        // Scaled system: K = diag( s I, I ) K_s diag( I, s I )^-1 with K_s built on eta / s, so
        // K^-1 b = diag( I, s I ) K_s^-1 ( b_u / s, b_p ); in addition the right-hand side is normalised by c.
        // Keeps every intermediate of the float cycle (Chebyshev, pressure mass, dots) far from float overflow.
        const double nu = linalg::norm_2( b.block_1() ) / s_;
        const double np = linalg::norm_2( b.block_2() );
        const double c  = std::sqrt( nu * nu + np * np );
        if ( !( c > 0 ) )
        {
            linalg::assign( x.block_1(), 0.0 );
            linalg::assign( x.block_2(), 0.0 );
            return;
        }
        static const bool fused = [] {
            const char* e = terra::s20_env( "TERRA_MONOF_FUSED" );
            return !e || std::atoi( e ) != 0;
        }();
        if ( fused )
        {
            for ( int d = 0; d < 3; ++d )
                convert_scale_( b.block_1().grid_data().comp_[d], bf_.block_1().grid_data().comp_[d], 1.0 / ( s_ * c ) );
            convert_scale_( b.block_2().grid_data(), bf_.block_2().grid_data(), 1.0 / c );
            mono_->apply( xf_, bf_ );
            for ( int d = 0; d < 3; ++d )
                convert_scale_( xf_.block_1().grid_data().comp_[d], x.block_1().grid_data().comp_[d], c );
            convert_scale_( xf_.block_2().grid_data(), x.block_2().grid_data(), s_ * c );
            kernels::common::vec_fence();
            return;
        }
        kernels::common::copy_convert( b.block_1().grid_data(), bf_.block_1().grid_data() );
        kernels::common::copy_convert( b.block_2().grid_data(), bf_.block_2().grid_data() );
        lincomb_( bf_.block_1(), 1.0 / ( s_ * c ) );
        lincomb_( bf_.block_2(), 1.0 / c );
        mono_->apply( xf_, bf_ );
        kernels::common::copy_convert( xf_.block_1().grid_data(), x.block_1().grid_data() );
        kernels::common::copy_convert( xf_.block_2().grid_data(), x.block_2().grid_data() );
        linalg::lincomb( x.block_1(), { c }, { x.block_1() } );
        linalg::lincomb( x.block_2(), { s_ * c }, { x.block_2() } );
    }

    /// dst = DT( src * a ), elementwise on a 4D view (one kernel instead of convert + scale).
    template < typename SV, typename DV >
    static void convert_scale_( const SV& src, const DV& dst, const double a )
    {
        using DT = typename DV::non_const_value_type;
        Kokkos::parallel_for(
            "mono_lp_convert_scale",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { src.extent( 0 ), src.extent( 1 ), src.extent( 2 ), src.extent( 3 ) } ),
            KOKKOS_LAMBDA( int i0, int i1, int i2, int i3 ) {
                dst( i0, i1, i2, i3 ) = DT( double( src( i0, i1, i2, i3 ) ) * a );
            } );
    }

  private:
    /// Debug: the float operators against double operators of the same discretisation on a random vector.
    void check_operators_(
        const std::vector< std::shared_ptr< grid::shell::DistributedDomain > >&       domains,
        const std::vector< grid::Grid3DDataVec< double, 3 > >&                         coords_shell,
        const std::vector< grid::Grid2DDataScalar< double > >&                         coords_radii,
        const std::vector< grid::Grid4DDataScalar< grid::NodeOwnershipFlag > >&        ownership_mask,
        const std::vector< grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag > >& boundary_mask,
        grid::shell::BoundaryConditions&                                               bcs,
        const std::vector< linalg::VectorW1Scalar< double > >&                         eta,
        const std::optional< std::pair< grid::Grid3DDataVec< double, 3 >, grid::Grid3DDataVec< double, 3 > > >& nrm )
    {
        using namespace fe::wedge::operators::shell;
        const int fine = velocity_level_;
        linalg::VectorW1Scalar< double > eta_s( "chk_eta", *domains[fine], ownership_mask[fine] );
        linalg::assign( eta_s, eta[fine] );
        linalg::lincomb( eta_s, { 1.0 / s_ }, { eta_s } );
        EpsilonDivDivKerngen< double, 3, double > Ad(
            *domains[fine], coords_shell[fine], coords_radii[fine], boundary_mask[fine], eta_s.grid_data(), bcs, false );
        GradientKerngen< double >   Gd( *domains[fine], *domains[fine - 1], coords_shell[fine], coords_radii[fine], boundary_mask[fine], bcs );
        DivergenceKerngen< double > Bd( *domains[fine], *domains[fine - 1], coords_shell[fine], coords_radii[fine], boundary_mask[fine], bcs );
        if ( nrm )
        {
            Ad.set_freeslip_normals( nrm->first, nrm->second );
            Gd.set_freeslip_normals( nrm->first, nrm->second );
            Bd.set_freeslip_normals( nrm->first, nrm->second );
        }
        linalg::VectorW1Vec< double >    ud( "chk_ud", *domains[fine], ownership_mask[fine] ), yd( "chk_yd", *domains[fine], ownership_mask[fine] ),
            yd2( "chk_yd2", *domains[fine], ownership_mask[fine] );
        linalg::VectorW1Scalar< double > pd( "chk_pd", *domains[fine - 1], ownership_mask[fine - 1] ),
            qd( "chk_qd", *domains[fine - 1], ownership_mask[fine - 1] ), qd2( "chk_qd2", *domains[fine - 1], ownership_mask[fine - 1] );
        VVecF uf( "chk_uf", *domains[fine], ownership_mask[fine] ), yf( "chk_yf", *domains[fine], ownership_mask[fine] );
        PVecF pf( "chk_pf", *domains[fine - 1], ownership_mask[fine - 1] ), qf( "chk_qf", *domains[fine - 1], ownership_mask[fine - 1] );
        linalg::randomize( ud );
        linalg::randomize( pd );
        kernels::common::copy_convert( ud.grid_data(), uf.grid_data() );
        kernels::common::copy_convert( pd.grid_data(), pf.grid_data() );
        const auto rel_v = [&]( const linalg::VectorW1Vec< double >& ref, const VVecF& got ) {
            kernels::common::copy_convert( got.grid_data(), yd2.grid_data() );
            const double nr = linalg::norm_2( ref );
            linalg::lincomb( yd2, { 1.0, -1.0 }, { yd2, ref } );
            return std::pair{ nr, linalg::norm_2( yd2 ) / nr };
        };
        const auto rel_p = [&]( const linalg::VectorW1Scalar< double >& ref, const PVecF& got ) {
            kernels::common::copy_convert( got.grid_data(), qd2.grid_data() );
            const double nr = linalg::norm_2( ref );
            linalg::lincomb( qd2, { 1.0, -1.0 }, { qd2, ref } );
            return std::pair{ nr, linalg::norm_2( qd2 ) / nr };
        };
        linalg::apply( Ad, ud, yd );
        linalg::apply( *A_f_, uf, yf );
        const auto a = rel_v( yd, yf );
        linalg::apply( Gd, pd, yd );
        linalg::apply( *G_f_, pf, yf );
        const auto g = rel_v( yd, yf );
        linalg::apply( Bd, ud, qd );
        linalg::apply( *B_f_, uf, qf );
        const auto b = rel_p( qd, qf );
        util::logroot << "MONOF_CHECK fine A |y| " << a.first << " rel " << a.second << "  G |y| " << g.first << " rel "
                      << g.second << "  B |y| " << b.first << " rel " << b.second << std::endl;
        // diag
        kernels::common::copy_convert( inv_diag_f_[fine].grid_data(), yd2.grid_data() );
        util::logroot << "MONOF_CHECK |invdiag_f| " << linalg::norm_2( yd2 ) << " |uf| " << linalg::norm_2( uf ) << std::endl;
    }

    template < typename V >
    static void lincomb_( V& y, const double a )
    {
        linalg::lincomb( y, { static_cast< linalg::ScalarOf< V > >( a ) }, { y } );
    }

    /// eta_f = eta / s with s the RMS viscosity of the finest level (computed in double).
    void convert_eta_( const std::vector< linalg::VectorW1Scalar< double > >& eta )
    {
        const int fine = velocity_level_;
        s_             = std::sqrt( linalg::dot( eta[fine], eta[fine] ) / linalg::dot( ones_d_, ones_d_ ) );
        if ( !( s_ > 0 ) )
            s_ = 1.0;
        for ( int l = 0; l < num_levels_; ++l )
        {
            kernels::common::copy_convert( eta[l].grid_data(), eta_f_[l].grid_data() );
            lincomb_( eta_f_[l], 1.0 / s_ );
        }
        util::logroot << "Mono (" << sizeof( F ) << "-byte): viscosity scale s = " << s_ << std::endl;
    }

    void convert_q0_()
    {
        if ( !q0_src_ )
            return;
        q0_f_.resize( num_levels_ );
        for ( int l = 0; l < num_levels_ - 1 && l < static_cast< int >( q0_src_->size() ); ++l )
        {
            if ( l > q0_max_l_ )
                continue;
            const auto src = ( *q0_src_ )[l];
            if ( src.extent( 0 ) == 0 )
                continue;
            if ( q0_f_[l].extent( 0 ) != src.extent( 0 ) || q0_f_[l].extent( 1 ) != src.extent( 1 ) ||
                 q0_f_[l].extent( 3 ) != src.extent( 3 ) )
                q0_f_[l] = grid::Grid4DDataScalar< F >(
                    "mono_f_q0_" + std::to_string( l ), src.extent( 0 ), src.extent( 1 ), src.extent( 2 ), src.extent( 3 ) );
            auto         dst = q0_f_[l];
            const double is  = 1.0 / s_;
            Kokkos::parallel_for(
                "mono_f_q0_convert",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 },
                    { static_cast< long >( src.extent( 0 ) ),
                      static_cast< long >( src.extent( 1 ) ),
                      static_cast< long >( src.extent( 2 ) ),
                      static_cast< long >( src.extent( 3 ) ) } ),
                KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                    dst( s, x, y, r ) = static_cast< F >( src( s, x, y, r ) * is );
                } );
            A_c_f_[l].set_q0_coefficient_field( q0_f_[l] );
        }
        Kokkos::fence();
        util::logroot << "Mono (" << sizeof( F ) << "-byte): Q0 coarse viscosity on levels <= " << q0_max_l_ << std::endl;
    }

    void set_penalties_()
    {
        if ( !cfg_.fsfs )
            return;
        for ( int l = 0; l < num_levels_ - 1; ++l )
            A_c_f_[l].set_penalty_epsilon( F( ( l == 0 ? cfg_.penalty_epsilon_coarse : cfg_.penalty_epsilon ) / s_ ) );
        if ( cfg_.precond_no_penalty == 0 )
            A_f_->set_penalty_epsilon( F( cfg_.penalty_epsilon / s_ ) );
    }

    void compute_inverse_diagonals_()
    {
        for ( int l = 0; l < num_levels_; ++l )
        {
            auto& A = ( l == num_levels_ - 1 ) ? *A_f_ : A_c_f_[l];
            linalg::assign( tmp2_f_[l], F( 1 ) );
            A.set_diagonal( true );
            linalg::apply( A, tmp2_f_[l], inv_diag_f_[l] );
            A.set_diagonal( false );
            linalg::invert_entries( inv_diag_f_[l] );
        }
    }

    std::function< void() >                                copy_baked_;
    bool                                                   galerkin_pmass_ = false;
    std::vector< PVecF >                                   eta_eff_;
    std::vector< int >                                     eta_eff_on_;
    const std::vector< grid::Grid4DDataScalar< double > >* q0_src_   = nullptr;
    int                                                    q0_max_l_ = -1;
    std::vector< grid::Grid4DDataScalar< F > >             q0_f_;

    int    num_levels_;
    int    velocity_level_;
    Config cfg_;
    double s_ = 1.0;
    linalg::VectorW1Scalar< double > ones_d_;

    std::vector< grid::Grid3DDataVec< F, 3 > > coords_shell_f_;
    std::vector< grid::Grid2DDataScalar< F > > coords_radii_f_;
    grid::Grid3DDataVec< F, 3 >                normals_cmb_f_, normals_surface_f_;
    std::vector< PVecF >                       eta_f_;
    std::vector< VVecF >                       inv_diag_f_, tmp_f_, tmp2_f_;
    std::vector< ViscousF >                    A_c_f_;
    std::vector< ProlF >                       P_f_;
    std::vector< RestrF >                      R_f_;
    std::optional< ViscousF >                  A_f_;
    std::optional< GradF >                     G_f_;
    std::optional< DivF >                      B_f_;
    std::unique_ptr< MonoF >                   mono_;
    SVecF                                      xf_, bf_;
};

using MonoFloat = MonoLowPrec< float >;

} // namespace terra::mantlecirculation
