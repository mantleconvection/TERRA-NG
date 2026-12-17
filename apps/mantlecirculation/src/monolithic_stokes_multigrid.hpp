#pragma once
#include "util/s20_config.hpp"
#include <iomanip>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <mpi.h>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <initializer_list>
#include <vector>
#include <map>
#include <sstream>

#include "fe/wedge/operators/shell/prolongation_constant.hpp"
#include "fe/wedge/operators/shell/restriction_constant.hpp"
#include "linalg/diagonally_scaled_operator.hpp"
#include "linalg/solvers/power_iteration.hpp"
#include "stokes_block_preconditioner.hpp"

/// (HS) run-time kd probing mode override (-1: the settings value); set by the solver from the lateral viscosity ratio
inline int hs_kd_fast_override = -1;
// (search2 CLEAN-S s1) 1: approximate diamond-seam kd entries (set by the S2_KD_SEAM_LAT lateral-ratio gate), -1 off
inline int s2_kd_seam_gate = -1;

// search2 CLEAN-S s18 (default off): comma list from an env variable, entry k = depth k below the finest level
// (last entry repeats; <= 0 keeps the default)
inline double s2_depth_value( const char* name, const int depth )
{
    const char* e = terra::s20_env( name );
    if ( !e || depth < 0 )
        return 0.0;
    std::vector< double > v;
    const char*           c = e;
    while ( *c )
    {
        char* end = nullptr;
        v.push_back( std::strtod( c, &end ) );
        if ( end == c )
            break;
        c = end;
        while ( *c == ',' || *c == ' ' )
            ++c;
    }
    if ( v.empty() )
        return 0.0;
    return v[std::min< std::size_t >( depth, v.size() - 1 )];
}

namespace terra::mantlecirculation {
/// (search2 CLEAN-R r5, gate A of --stokes-s2-gates) > 0: kd bound floor scale on all levels of every monolithic cycle
/// instance (double, float, auto-double); set by StokesSolver::refresh_preconditioner_viscosity
inline double s2_floor_override = -1.0;
/// (search2 CLEAN-R r6, gate B of --stokes-s2-gates) -1: as configured; 0: line smoother installed at setup switched off
/// (plain D^-1); 1: switched on. Set by StokesSolver::refresh_preconditioner_viscosity, read by every cycle instance.
inline int s2_line_gate = -1;
/// (search2 CLEAN-S s2) 1: deep K levels (HS_KMIN, below fine-1) run the plain cycle; set by the S2_KDEEP_GATE property
/// gate (BC type, global viscosity contrast, lateral neighbour ratio) in StokesSolver; read by every cycle instance.
inline int s2_kdeep_gate = -1;
/// (search2 CLEAN-S s2) >= 0: finest-level pre-smoothing sweeps (S2_FPRE_GATE lateral-ratio gate), -1: as configured
inline int s2_fine_pre_override = -1;
/// (search2 CLEAN-S s9) S2_GEO_FPRE / S2_GEO_FPOST: finest-level sweeps on thin / thick shells (-1 = keep)
inline int s2_geo_fpre = -1, s2_geo_fpost = -1;
/// (search2 CLEAN-S s6) scale of the coarse correction added on the FINEST level of every cycle instance (relative level
/// index), set by the S2_CGC_FINE BC-class / contrast gate in StokesSolver; 1 = off. s2_cgc_lower1 / s2_cgc_lowerk: the same
/// on fine-1 and below fine-1 (S2_CGC_LOWER), applied only where the fine gate is on.
inline double s2_cgc_fine = 1.0, s2_cgc_lower1 = 1.0, s2_cgc_lowerk = 1.0;

/// All-at-once (monolithic) multigrid preconditioner for the Stokes system [A G; B 0] (u, p) = (f, g).
///
/// Hierarchy: velocity level vl with the pressure on level vl - 1, vl = 1 .. finest. On every level one
/// inexact-Uzawa sweep before and after the coarse-grid correction (backward sweep after):
///   velocity: u <- u + A_hat^-1 ( f - A u - G p ), A_hat^-1 = the Chebyshev smoother of the velocity V-cycle,
///   pressure: k Chebyshev steps on S~ = B A_hat^-1 G, preconditioned by the lumped 1/eta pressure mass M
///             (eigenvalue bounds of M^-1 S~ fixed: [lambda_max / ratio, lambda_max]), p += dp, u -= A_hat^-1 G dp.
/// The level below the finest is solved by a few GCR steps on its Stokes system preconditioned by the coarser
/// cycle (K-cycle); the coarsest level by a fixed number of Uzawa sweeps. After the cycle the velocity gets a
/// Galerkin correction in the rotation x radial hat space (VelocityDeflation).
///
/// The constant pressure component of g is removed before the cycle: it is not in the range of B (the
/// compressible TALA mass right-hand side has one), and the pressure step is singular on it -- the cycle
/// otherwise turns it into a velocity error that stalls the outer iteration (400 Ma snapshot: 7.9e-8).
///
/// The coarse operators, transfers, Jacobi diagonals and work vectors are those of the velocity V-cycle of the
/// StokesContext (no MG agglomeration).
/// Settings of MonolithicStokesMultigrid (independent of the scalar type).
    struct MonoSettings
    {
        int    coarse_sweeps              = 7;
        int    coarsest_level             = 1;  ///< agent GC: the V-cycle stops here (coarse sweeps on this level)
        int    low_pre_sweeps             = -1; ///< agent GC: Uzawa pre sweeps on vl <= fine - 2 (-1: sweeps)
        int    low_post_sweeps            = -1;
        int    low_max_level              = 1000; ///< (GN/HS, GEN) low sweeps only on vl <= min(fine - 2, this)
        int    kcycle_steps               = 3;
        int    pressure_chebyshev_steps   = 1;
        double pressure_lambda_max        = 0.5;
        double pressure_chebyshev_ratio   = 10;
        int    smoother_order             = 2;
        int    smoother_steps             = 2;
        int    smoother_power_iterations  = 10;
        std::vector< double > pressure_lambda_levels; ///< [vl - 1], <= 0 or missing: pressure_lambda_max
        double smoother_lmin              = 0.1; ///< (agent MF) Chebyshev interval factors
        double smoother_lmax              = 1.5;
        // (agent T10I) per-level velocity Chebyshev factors ([vl], <= 0 or missing: global), per-level estimated
        // pressure bound (plam_est > 0: lambda_max(vl) = plam_est x power estimate of lambda_max(M^-1 S~) on level vl,
        // plam_est_its power iterations, plam_est_min_level: coarser levels keep the fixed bound), and a separate
        // viscosity coarsening for the 1/eta pressure mass (pmass_mean 0: velocity eta, 1 geometric, 2 harmonic, 3 arithmetic, 5 max).
        std::vector< double > smoother_lmin_levels, smoother_lmax_levels;
        double plam_est           = 0;
        int    plam_est_its       = 10;
        int    plam_est_min_level = 1;
        int    plam_est_floor     = 0; ///< (GN, HC) 1: bound = max(fixed bound, plam_est x estimate) (bounds only raised)
        int    robust_fine_pre    = -1; ///< (GN, HC) >= 0: fine pre/post Uzawa sweeps and fine smoother steps in robust mode
        int    robust_fine_post   = -1;
        int    robust_fine_steps  = -1;
        int    robust_low_pre     = -1; ///< (GN, HC) >= 0: Uzawa sweeps below the K-cycle level in robust mode
        int    robust_low_post    = -1;
        int    robust_pstep_ahat  = -1; ///< (GN, HC) >= 0: pstep_ahat used in robust mode (auto_contrast > 0 only)
        double auto_contrast      = 0; ///< (GN, HC) > 0: kd and plam_est only active while set_robust(true) (contrast switch)
        int    pmass_mean         = 0;
        // (agent T10I) velocity smoother preconditioner: line_mode 1 = radial-line block-tridiagonal (3x3 blocks) solve per
        // lateral node, 2 = 3x3 nodal block Jacobi; on the line_levels finest levels. Shared subdomain-boundary nodes keep D^-1.
        int    line_mode   = 0;
        int    line_levels = 1;
        int    hg_mode    = 0; ///< (T10I) hourglass coarse correction on the finest level: bit 1 after the coarse correction, bit 2 after post-smoothing
        int    hg_dirs    = 1; ///< 1: one line-search direction (both patterns), 2: 2x2 Galerkin (patterns separately)
        int    hg_min_level = 1; ///< coarsest level of the velocity V-cycle for the envelope problem
        int    hg_steps   = 1; ///< smoother solves per level and side in the envelope V-cycle
        int    hg_envlevel = 0;
        int    defl_pre = 0; ///< (T10I) deflation before the cycle (needs the stored A Z: deflation-skip-residual false)
        int    hg_pstep = 0; ///< pressure step after the hourglass update
        double hg_damp = 1.0; ///< 0: envelope on finest-1; > 0: restrict the demodulated residual further down to this level
        int    pstep_ahat        = 0;   ///< (T10I) A_hat^-1 in the pressure step: 0 smoother, 1 w D^-1, 2 w P_line
        int    pstep_ahat_levels = 1;   ///< on the n finest levels
        double pstep_ahat_scale  = 1.0; ///< w = scale / lambda_max(D^-1 A or P A)
        int    line_seg    = 0; ///< > 0: independent radial segments of this many nodes (parallel, block-Jacobi between segments)
        // (agent T10I) sweep structure: pre_mode 0 velocity first (default), 1 pressure first, 2 symmetric (forward + backward);
        // post_mode 0 pressure first (default), 1 velocity first, 2 symmetric; fine_pre / fine_post sweeps (-1: sweeps), finest level.
        int    pre_mode        = 0;
        int    post_mode       = 0;
        int    fine_pre_sweeps  = -1;
        int    fine_post_sweeps = -1;
        // (agent MB) ceiling / bound-free pressure steps, levels vl >= *_min_level (vl = velocity level):
        // exact: dp = omega x, x = PCG(S~ = B A_hat^-1 G, mass preconditioner) on r = B u - g, exact_its steps or rtol;
        // adaptive: dp = damping * w * P r with w from a 1-D fit (1: min ||r - w S~ P r||, 2: (r,Pr)/(Pr,S~Pr)).
        int    exact_its        = 0;
        int    exact_min_level  = 1000;
        int    exact_max_level  = 1000; ///< (agent HB) exact PCG only on levels exact_min_level..exact_max_level
        // (agent HB) local-Schur / SIMPLE pressure step on levels ls_min_level..ls_max_level: A_hat^-1 in S~ = B A_hat^-1 G
        // and in u -= A_hat^-1 G dp is w D^-1 (ls_mode 1), w (3x3 nodal blocks)^-1 (2) or w (radial line blocks)^-1 (3),
        // w = ls_scale / lambda_max(P A). Combine with exact_its (PCG, kd/mass preconditioner) on the same levels.
        int    ls_min_level     = 1000;
        int    ls_max_level     = -1;
        int    ls_mode          = 2;
        double ls_scale         = 1.0;
        double exact_rtol       = 1e-3;
        double exact_omega      = 0.7;
        int    adaptive         = 0;
        int    adaptive_min_level = 1000;
        double adaptive_damping = 0.7;
        int    log_calls        = 0; ///< log the first N pressure steps per level (omega, PCG reduction)
        // Braess-Sarazin control (levels vl >= bs_min_level): velocity smoother A_hat = c D, c = bs_c x lambda_max(D^-1 A)
        // (power estimate, bs_power its), i.e. damped Jacobi; with exact_* on the same levels the pressure step is PCG on
        // S_D = B (c D)^-1 G. sweeps = Uzawa sweeps before and after the coarse correction.
        int    bs_min_level = 1000;
        double bs_c         = 1.0;
        int    bs_power     = 30;
        int    sweeps       = 1;
        int    diag         = 0; ///< log adjointness of B / G, symmetry and positivity of S~ per level (first apply)
        // K V-cycle on K(vl) = B (D / kw_vl)^-1 G, kw_vl = (bs level ? 1 / bs_c : kmg_wscale) / lambda_max(D^-1 A)
        // (= S_D of the Braess-Sarazin smoother). kmg 1: precondition the exact-step PCG with one V-cycle (levels >= kmg_min_level);
        // kmg_fixed n > 0 (exact_its == 0): pressure step dp = omega_k * (n stationary V-cycles from zero), levels >= kmg_min_level.
        int    kmg            = 0;
        int    kmg_min_level  = 2;
        int    kmg_fixed      = 0;
        double kmg_omega      = 1.0;
        double kmg_wscale     = 1.0;
        int    kmg_order      = 2;   ///< Chebyshev order of the K smoother (mass-preconditioned)
        int    kmg_steps      = 1;   ///< pre/post smoothing steps
        double kmg_ratio      = 10;  ///< Chebyshev interval [lmax/ratio, lmax]
        double kmg_margin     = 1.2; ///< lmax = margin x power estimate of lambda_max(M^-1 K)
        int    kmg_coarse_its = 50;  ///< coarsest-level PCG (mass preconditioner)
        double kmg_coarse_rtol = 1e-3;
        int    fused_residual        = 0;  ///< (agent MB) A u + G p with one halo exchange (restrict, K-cycle)
        int    coarse_smoother_order = -1; ///< (agent MB) velocity smoother order / steps on levels < finest (-1: same)
        int    coarse_smoother_steps = -1;
        int    fine_smoother_order   = -1; ///< finest level (-1: smoother_order / smoother_steps)
        int    fine_smoother_steps   = -1;
        double kmg_cpow        = 0;  ///< > 0: coarse K weights x eta_c / eta_eff, eta_eff = (avg eta^-p)^(-1/p) from the finest eta
        // (agent BF-C) w-BFBT pressure preconditioner on the coarse levels cb_min_level <= vl <= cb_max_level (0: off):
        // P = K^-1 B W^-1 A W^-1 G K^-1, W = lumped velocity mass with weight 1/c, K = B W^-1 G (one V-cycle over the levels
        // vl .. 1, Chebyshev smoother preconditioned by the inverse lumped c-mass, PCG on level 1). c = 1/sqrt(eta_w):
        // cb_cpow > 0: power mean (avg c_fine^p)^(1/p) of the FINEST viscosity restricted level by level; else the level's eta.
        // Chebyshev bound of the pressure step: cb_factor x power estimate (cb_power its) of lambda_max(P S~), ratio cb_ratio.
        int    cb_max_level    = 0;
        int    cb_min_level    = 1;
        double cb_cpow         = 128;
        double cb_factor       = 1.5;
        double cb_ratio        = 10;
        int    cb_power        = 10;
        int    cb_coarse_its   = 30;
        double cb_coarse_rtol  = 1e-2;
        int    cb_kcycles      = 1;  ///< stationary K V-cycles per K solve
        int    cb_fit          = 0;  ///< 1: pressure step dp = cb_damping x (r,Pr)/(Pr,S~Pr) x P r instead of Chebyshev
        double cb_damping      = 0.7;
        // (agent BF-C) pressure-step preconditioner from the exact diagonal of K_D = B D^-1 G (probing, once per viscosity)
        // on levels kd_min_level <= vl <= kd_max_level: P = M^-1 x (r / gm)^kd_theta with r = diag(K_D)^-1 / M^-1 per node,
        // gm = its global geometric mean (keeps the tuned lambda bound); kd_layers n > 0: only the n pressure layers at
        // the CMB and at the surface (mass elsewhere). kd_lambda > 0 overrides the pressure lambda_max on these levels.
        int    kd_min_level = 1000;
        int    kd_max_level = 1000;
        double kd_theta     = 1.0;
        std::vector< double > kd_theta_levels; ///< (agent HB) [vl - 1], < 0 or missing: kd_theta
        int    kd_fast      = 0; ///< agent HB: 1 = interior-only probing, band nodes take the nearest interior ratio;
                                   ///< agent BF-C: 2 = exact, band rounds per subdomain COLOUR (greedy colouring of the node-sharing graph);
                                   ///< 3 = exact, diamond-global mod-3 colours, band rounds only for diamond seams (agent HW)
        int    kd_layers    = 0;
        double kd_lambda    = 0;
        double kd_lambda_floor_s = 1.0; ///< (agent HB) floor = max(s, estimate ratio) x fixed
        int    kd_lambda_floor = 0; ///< (GC) 1: with kd_lambda < 0 the bound is max(fixed, |kd_lambda| x estimate ratio x fixed)
    };

template <
    typename ScalarType,
    typename ViscousT,
    typename GradientT,
    typename DivergenceT,
    typename SmootherT,
    typename ProlongationT,
    typename RestrictionT,
    typename PressureMassT >
class MonolithicStokesMultigrid
{
  public:
    using VVec = linalg::VectorW1Vec< ScalarType >;
    using PVec = linalg::VectorW1Scalar< ScalarType >;
    using SVec = linalg::VectorW1IsoW2W1< ScalarType >;

    using Settings = MonoSettings; // T10K: namespace scope, shared by the double and float cycles

    /// T10K: lincomb with double coefficients for any vector scalar type (the float cycle).
    template < typename V >
    static void lincomb_( V& y, std::initializer_list< double > c, const std::vector< V >& x )
    {
        std::vector< linalg::ScalarOf< V > > cc;
        for ( const double v : c )
            cc.push_back( static_cast< linalg::ScalarOf< V > >( v ) );
        linalg::lincomb( y, cc, x );
    }
    template < typename V >
    static void lincomb_( V& y, std::initializer_list< double > c, const std::vector< V >& x, const double c0 )
    {
        std::vector< linalg::ScalarOf< V > > cc;
        for ( const double v : c )
            cc.push_back( static_cast< linalg::ScalarOf< V > >( v ) );
        linalg::lincomb( y, cc, x, static_cast< linalg::ScalarOf< V > >( c0 ) );
    }

    /// References into the StokesContext (all outlive this object).
    struct Hierarchy
    {
        const std::vector< std::shared_ptr< grid::shell::DistributedDomain > >&     domains;
        const std::vector< grid::Grid3DDataVec< ScalarType, 3 > >&                 coords_shell;
        const std::vector< grid::Grid2DDataScalar< ScalarType > >&                 coords_radii;
        const std::vector< grid::Grid4DDataScalar< grid::NodeOwnershipFlag > >&    ownership_mask;
        const std::vector< grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag > >& boundary_mask;
        grid::shell::BoundaryConditions&                                            bcs;
        const std::vector< PVec >&                                                  eta;
        std::vector< VVec >&                                                        inverse_diagonals;
        std::vector< VVec >&                                                        tmp_mg;
        std::vector< VVec >&                                                        tmp_mg_2;
        std::vector< ViscousT >&                                                    A_c; ///< [l]: level l < finest
        std::vector< ProlongationT >&                                               P;   ///< [l]: l -> l + 1, additive
        std::vector< RestrictionT >&                                                R;   ///< [l]: l + 1 -> l
        ViscousT&                                                                   A;   ///< finest level
        GradientT&                                                                  G;
        DivergenceT&                                                                B;
        int                                                                         velocity_level;
    };

    MonolithicStokesMultigrid( const Hierarchy& h, const Settings& s, std::unique_ptr< VelocityDeflation< ViscousT > > deflation )
    : h_( h )
    , s_( s )
    , deflation_( std::move( deflation ) )
    , levels_( h.velocity_level + 1 )
    {
        const int fine = h_.velocity_level;
        hs_parse_env_();
        for ( int vl = 1; vl <= fine; ++vl )
        {
            const int  pl = vl - 1;
            auto&      L  = levels_[vl];
            const auto ps = [&]( const std::string& n ) {
                return PVec( n + std::to_string( vl ), *h_.domains[pl], h_.ownership_mask[pl] );
            };
            const auto vs = [&]( const std::string& n ) {
                return VVec( n + std::to_string( vl ), *h_.domains[vl], h_.ownership_mask[vl] );
            };
            L.inv_mass = ps( "mono_inv_mass_" );
            L.r        = vs( "mono_r_" );
            L.rp       = ps( "mono_rp_" );
            L.c_r      = ps( "mono_c_r_" );
            L.c_d      = ps( "mono_c_d_" );
            L.c_x      = ps( "mono_c_x_" );
            L.c_t      = ps( "mono_c_t_" );
            L.c_y      = vs( "mono_c_y_" );
            L.c_w      = vs( "mono_c_w_" );
            L.c_g      = vs( "mono_c_g_" );
            if ( ( vl >= s_.exact_min_level && vl <= s_.exact_max_level && s_.exact_its > 0 ) || s_.diag > 0 )
            {
                L.c_z = ps( "mono_c_z_" );
                L.c_q = ps( "mono_c_q_" );
            }
            L.ones = ps( "mono_onesl_" );
            if ( s_.kmg > 0 || s_.kmg_fixed > 0 )
            {
                L.kv_x = ps( "mono_kvx_" );
                L.kv_b = ps( "mono_kvb_" );
                L.kv_r = ps( "mono_kvr_" );
                L.kv_t = ps( "mono_kvt_" );
                L.kv_d = ps( "mono_kvd_" );
                L.kv_v = vs( "mono_kvv_" );
            }
            linalg::assign( L.ones, ScalarType( 1 ) );
            if ( s_.cb_max_level > 0 && vl <= s_.cb_max_level )
            {
                for ( auto* v : { &L.cb_minv, &L.cb_x, &L.cb_b, &L.cb_r, &L.cb_t, &L.cb_d, &L.cb_y, &L.cb_q, &L.cb_e1, &L.cb_e2,
                                  &L.cb_e3, &L.cb_x2 } )
                    *v = ps( "mono_cb_" );
                L.cb_wi = vs( "mono_cb_wi_" );
                L.cb_v  = vs( "mono_cb_v_" );
                L.cb_v2 = vs( "mono_cb_v2_" );
            }
            if ( vl < fine )
            {
                L.u = vs( "mono_u_" );
                L.f = vs( "mono_f_" );
                L.p = ps( "mono_p_" );
                L.g = ps( "mono_g_" );
                L.G.emplace( *h_.domains[vl], *h_.domains[pl], h_.coords_shell[vl], h_.coords_radii[vl], h_.boundary_mask[vl], h_.bcs );
                L.B.emplace( *h_.domains[vl], *h_.domains[pl], h_.coords_shell[vl], h_.coords_radii[vl], h_.boundary_mask[vl], h_.bcs );
            }
            if ( vl > 1 )
                L.Rp.emplace( *h_.domains[pl - 1] );
            std::vector< VVec > smoother_tmps{ h_.tmp_mg[vl], h_.tmp_mg_2[vl] };
            int sm_order = s_.smoother_order, sm_steps = s_.smoother_steps;
            if ( vl < fine && s_.coarse_smoother_order > 0 )
                sm_order = s_.coarse_smoother_order;
            if ( vl < fine && s_.coarse_smoother_steps > 0 )
                sm_steps = s_.coarse_smoother_steps;
            if ( vl == fine && s_.fine_smoother_order > 0 )
                sm_order = s_.fine_smoother_order;
            if ( vl == fine && s_.fine_smoother_steps > 0 )
                sm_steps = s_.fine_smoother_steps;
            const double s2_vpow = s2_depth_value( "S2_VPOW_D", fine - vl );
            L.smoother.emplace( sm_order, h_.inverse_diagonals[vl], smoother_tmps, sm_steps,
                                s2_vpow > 0 ? static_cast< int >( s2_vpow ) : s_.smoother_power_iterations );
            if ( vl == fine )
                base_fine_steps_ = sm_steps;
            {
                double lo = s_.smoother_lmin, hi = s_.smoother_lmax;
                if ( vl < static_cast< int >( s_.smoother_lmin_levels.size() ) && s_.smoother_lmin_levels[vl] > 0 )
                    lo = s_.smoother_lmin_levels[vl];
                if ( vl < static_cast< int >( s_.smoother_lmax_levels.size() ) && s_.smoother_lmax_levels[vl] > 0 )
                    hi = s_.smoother_lmax_levels[vl];
                const double s2_lo = s2_depth_value( "S2_VLMIN_D", fine - vl ), s2_hi = s2_depth_value( "S2_VLMAX_D", fine - vl );
                if ( s2_lo > 0 )
                    lo = s2_lo;
                if ( s2_hi > 0 )
                    hi = s2_hi;
                L.smoother->set_bounds_factors( lo, hi );
            }
            if ( s_.line_mode > 0 && vl > fine - s_.line_levels )
            {
                L.line_zero  = vs( "mono_line_zero_" );
                L.line_mones = vs( "mono_line_mones_" );
                linalg::assign( L.line_zero, ScalarType( 0 ) );
                linalg::assign( L.line_mones, ScalarType( -1 ) );
                install_line_( vl );
                line_vls_.push_back( vl );
                line_mode_cfg_ = s_.line_mode;
            }
            if ( vl > 1 && s_.kcycle_steps > 0 && ( vl == fine - 1 || ( hs_kmin_ > 0 && vl >= hs_kmin_ && vl < fine ) ) )
            {
                const int nk = vl == fine - 1 ? s_.kcycle_steps : hs_ksteps_;
                for ( int i = 0; i < nk; ++i )
                {
                    L.k_zu.push_back( vs( "mono_kzu_" ) );
                    L.k_qu.push_back( vs( "mono_kqu_" ) );
                    L.k_zp.push_back( ps( "mono_kzp_" ) );
                    L.k_qp.push_back( ps( "mono_kqp_" ) );
                }
                L.k_ru = vs( "mono_kru_" );
                L.k_tu = vs( "mono_ktu_" );
                L.k_rp = ps( "mono_krp_" );
                L.k_tp = ps( "mono_ktp_" );
            }
            // search2 CLEAN-H h13: S2_CKRY=m: GCR(m) on the coarsest level 1, preconditioned by the coarse sweeps
            if ( vl == 1 && L.k_zu.empty() )
            {
                const char* ek = terra::s20_env( "S2_CKRY" );
                const int   nk = ek ? std::atoi( ek ) : 0;
                for ( int i = 0; i < nk; ++i )
                {
                    L.k_zu.push_back( vs( "mono_kzu_" ) );
                    L.k_qu.push_back( vs( "mono_kqu_" ) );
                    L.k_zp.push_back( ps( "mono_kzp_" ) );
                    L.k_qp.push_back( ps( "mono_kqp_" ) );
                }
                if ( nk > 0 )
                {
                    L.k_ru = vs( "mono_kru_" );
                    L.k_tu = vs( "mono_ktu_" );
                    L.k_rp = ps( "mono_krp_" );
                    L.k_tp = ps( "mono_ktp_" );
                }
                const char* et = terra::s20_env( "S2_CKRY_TOL" );
                ck_tol_        = et ? std::atof( et ) : 0.0;
                const char* eg = terra::s20_env( "S2_CKRY_GATE" );
                ck_gate_       = eg ? std::atof( eg ) : 0.0;
                const char* el = terra::s20_env( "S2_CKRY_LOG" );
                ck_log_        = el ? std::atoi( el ) : 10;
                util::logroot << "[h13] coarsest GCR: steps " << nk << ", rel tol " << ck_tol_ << ", gate (4-sweep reduction >) "
                              << ck_gate_ << std::endl;
            }
        }
        r_def_    = VVec( "mono_defl_r", *h_.domains[fine], h_.ownership_mask[fine] );
        t_def_    = VVec( "mono_defl_t", *h_.domains[fine], h_.ownership_mask[fine] );
        ones_p_   = PVec( "mono_ones_p", *h_.domains[fine - 1], h_.ownership_mask[fine - 1] );
        g_mean0_  = PVec( "mono_g0", *h_.domains[fine - 1], h_.ownership_mask[fine - 1] );
        linalg::assign( ones_p_, ScalarType( 1 ) );
        refresh_viscosity();
        util::logroot << "Monolithic Stokes multigrid: velocity levels 1 .. " << fine << ", Uzawa sweeps 1+1, "
                      << s_.pressure_chebyshev_steps << " pressure Chebyshev step(s) (lambda_max " << s_.pressure_lambda_max
                      << "), K-cycle " << s_.kcycle_steps << " steps on level " << fine - 1 << ", " << s_.coarse_sweeps
                      << " coarsest-level sweeps" << std::endl;
    }

    /// Viscosity-dependent parts: inverse lumped 1/eta pressure mass of every level (integrated with the
    /// velocity-level viscosity, restricted to the pressure level) and the smoothers' eigenvalue bounds.
    /// The Jacobi diagonals are shared with the velocity V-cycle and refreshed there.
    /// (GN, HC) automatic robust mode: with auto_contrast > 0 the kd pressure scaling and plam_est are used only when robust.
    void set_robust( const bool r )
    {
        if ( base_pstep_ahat_ < 0 )
            base_pstep_ahat_ = s_.pstep_ahat;
        robust_ = r;
        if ( s_.robust_pstep_ahat >= 0 )
            s_.pstep_ahat = r ? s_.robust_pstep_ahat : base_pstep_ahat_;
        if ( !base_fine_set_ )
        {
            base_fine_pre_  = s_.fine_pre_sweeps;
            base_fine_post_ = s_.fine_post_sweeps;
            base_low_pre_   = s_.low_pre_sweeps;
            base_low_post_  = s_.low_post_sweeps;
            base_fine_set_  = true;
        }
        if ( s_.robust_fine_pre >= 0 )
            s_.fine_pre_sweeps = r ? s_.robust_fine_pre : base_fine_pre_;
        if ( s_.robust_fine_post >= 0 )
            s_.fine_post_sweeps = r ? s_.robust_fine_post : base_fine_post_;
        if ( s_.robust_low_pre >= 0 )
            s_.low_pre_sweeps = r ? s_.robust_low_pre : base_low_pre_;
        if ( s_.robust_low_post >= 0 )
            s_.low_post_sweeps = r ? s_.robust_low_post : base_low_post_;
        if ( s_.robust_fine_steps > 0 && levels_[h_.velocity_level].smoother )
            levels_[h_.velocity_level].smoother->set_iterations( r ? s_.robust_fine_steps : base_fine_steps_ );
    }
    /// (GN, HC) per-level kd exponents only in the strong robust mode (auto geo); default on.
    void set_theta_levels_active( const bool on ) { theta_lv_on_ = on; }
    /// (search2 CLEAN-R r5, gate A) > 0: kd bound floor scale on all levels (overrides floor_s and S2_KD_FLOOR_*)
    static void set_floor_override( const double f ) { s2_floor_override = f; }

    /// search2 CLEAN-X (cx2): local smoothing on the stiff set. chi = 1 on stiff nodes (all components); the masked
    /// set is chi or (A chi != 0) (stiff nodes + their one-ring), weight D^-1 (l1 = 0) or 1 / (D + |A chi|) (l1 = 1:
    /// block-boundary-aware l1-type diagonal). Each uzawa velocity step on level vl is followed by `sweeps` masked
    /// Jacobi steps u += omega / lambda_max(D^-1 A) W (f - G p - A u). Default off (never called).
    /// search2 CLEAN-X (cx3): velocity inner products of the K-cycle in the row-scaled norm sum |D_A^-1|^a x y on every
    /// level where the K-cycle runs (a = 0: plain).
    void set_cx_kw( const double a )
    {
        if ( static_cast< int >( kw_.size() ) <= h_.velocity_level )
        {
            kw_.resize( h_.velocity_level + 1 );
            kwt_.resize( h_.velocity_level + 1 );
        }
        for ( int vl = 1; vl < static_cast< int >( levels_.size() ); ++vl )
        {
            if ( levels_[vl].k_zu.empty() )
                continue;
            if ( !kw_[vl] )
            {
                kw_[vl].emplace( "cx_kw", *h_.domains[vl], h_.ownership_mask[vl] );
                kwt_[vl].emplace( "cx_kwt", *h_.domains[vl], h_.ownership_mask[vl] );
            }
            auto       wd = kw_[vl]->grid_data();
            const auto dd = h_.inverse_diagonals[vl].grid_data();
            Kokkos::parallel_for(
                "cx_kw",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 },
                    { static_cast< long >( wd.extent( 0 ) ), static_cast< long >( wd.extent( 1 ) ),
                      static_cast< long >( wd.extent( 2 ) ), static_cast< long >( wd.extent( 3 ) ) } ),
                KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                    for ( int k = 0; k < 3; ++k )
                    {
                        const double d       = Kokkos::abs( double( dd( s, x, y, r, k ) ) );
                        wd( s, x, y, r, k ) = ScalarType( d > 0 ? Kokkos::pow( d, a ) : 1.0 );
                    }
                } );
            Kokkos::fence();
        }
        kw_on_ = a > 0;
    }

    ScalarType kwdot_( const int c, const VVec& x, const VVec& y )
    {
        if ( !kw_on_ || c >= static_cast< int >( kw_.size() ) || !kw_[c] )
            return linalg::dot( x, y );
        linalg::assign( *kwt_[c], x );
        linalg::scale_in_place( *kwt_[c], *kw_[c] );
        return linalg::dot( *kwt_[c], y );
    }

    void set_cx_local( const int vl, const VVec& chi, const int sweeps, const double omega, const int l1 )
    {
        if ( static_cast< int >( cx_m_.size() ) <= h_.velocity_level )
            cx_m_.resize( h_.velocity_level + 1 );
        cx_sweeps_ = sweeps;
        cx_omega_  = omega;
        VVec g( "cx_g", *h_.domains[vl], h_.ownership_mask[vl] );
        linalg::apply( A_of( vl ), chi, g );
        if ( !cx_m_[vl] )
            cx_m_[vl].emplace( "cx_m", *h_.domains[vl], h_.ownership_mask[vl] );
        auto       md = cx_m_[vl]->grid_data();
        const auto gd = g.grid_data();
        const auto cd = chi.grid_data();
        const auto dd = h_.inverse_diagonals[vl].grid_data();
        double     cnt = 0;
        Kokkos::parallel_reduce(
            "cx_mask",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 },
                { static_cast< long >( md.extent( 0 ) ), static_cast< long >( md.extent( 1 ) ),
                  static_cast< long >( md.extent( 2 ) ), static_cast< long >( md.extent( 3 ) ) } ),
            KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, double& c ) {
                bool on = false;
                for ( int k = 0; k < 3; ++k )
                {
                    const double di = Kokkos::abs( double( dd( s, x, y, r, k ) ) );
                    const double D  = di > 0 ? 1.0 / di : 0.0;
                    if ( cd( s, x, y, r, k ) > 0.5 || Kokkos::abs( double( gd( s, x, y, r, k ) ) ) > 1e-8 * D )
                        on = true;
                }
                for ( int k = 0; k < 3; ++k )
                {
                    const double di = Kokkos::abs( double( dd( s, x, y, r, k ) ) );
                    const double D  = di > 0 ? 1.0 / di : 0.0;
                    double       w  = 0;
                    if ( on && di > 0 )
                        w = l1 ? 1.0 / ( D + Kokkos::abs( double( gd( s, x, y, r, k ) ) ) ) : di;
                    md( s, x, y, r, k ) = ScalarType( w );
                }
                c += on ? 1.0 : 0.0;
            },
            cnt );
        util::logroot << "CX local: level " << vl << " masked nodes (local, incl. halo) " << cnt << " of "
                      << double( md.extent( 0 ) * md.extent( 1 ) * md.extent( 2 ) * md.extent( 3 ) ) << ", sweeps " << sweeps
                      << ", omega " << omega << ", l1 " << l1 << std::endl;
    }
    bool robust_active() const { return s_.auto_contrast <= 0 || robust_; }
    void refresh_viscosity()
    {
        mfg_refresh_();
        for ( int vl = 1; vl <= h_.velocity_level; ++vl )
        {
            const int pl = vl - 1;
            auto&     L  = levels_[vl];
            PVec      k( "mono_k", *h_.domains[vl], h_.ownership_mask[vl] );
            PVec      ones( "mono_ones", *h_.domains[vl], h_.ownership_mask[vl] );
            PVec      lm( "mono_lm", *h_.domains[vl], h_.ownership_mask[vl] );
            if ( pm_eta_ && vl < h_.velocity_level && ( *pm_eta_on_ )[vl] )
            {
                linalg::assign( k, ( *pm_eta_ )[vl] );
                linalg::invert_entries( k );
            }
            else if ( pm_q0_ && vl < h_.velocity_level && vl < static_cast< int >( pm_q0_->size() ) &&
                 ( *pm_q0_ )[vl].extent( 0 ) > 0 )
            {
                // agent GC: 1/eta at the velocity-level nodes from the Q0 cell viscosity of this level (mean of 1/q0
                // over the cells touching the node), consistent with the Q0 coarse viscous operator.
                auto       q  = ( *pm_q0_ )[vl];
                auto       kd = k.grid_data();
                const long cx = q.extent( 1 ), cr = q.extent( 3 );
                Kokkos::parallel_for(
                    "mono_pm_q0",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 },
                        { static_cast< long >( kd.extent( 0 ) ),
                          static_cast< long >( kd.extent( 1 ) ),
                          static_cast< long >( kd.extent( 2 ) ),
                          static_cast< long >( kd.extent( 3 ) ) } ),
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                        double sum = 0;
                        int    n   = 0;
                        for ( long a = x - 1; a <= x; ++a )
                            for ( long b = y - 1; b <= y; ++b )
                                for ( long c = r - 1; c <= r; ++c )
                                    if ( a >= 0 && b >= 0 && c >= 0 && a < cx && b < cx && c < cr )
                                    {
                                        sum += 1.0 / static_cast< double >( q( s, a, b, c ) );
                                        ++n;
                                    }
                        kd( s, x, y, r ) = static_cast< ScalarType >( sum / n );
                    } );
                Kokkos::fence();
            }
            else
            {
                if ( s_.pmass_mean > 0 )
                    linalg::assign( k, pmass_eta( vl ) );
                else
                    linalg::assign( k, h_.eta[vl] );
                linalg::invert_entries( k );
            }
            PressureMassT mass( *h_.domains[vl], h_.coords_shell[vl], h_.coords_radii[vl], k.grid_data(), false );
            mass.set_lumped_diagonal( true );
            linalg::assign( ones, ScalarType( 1 ) );
            linalg::apply( mass, ones, lm );
            fe::wedge::operators::shell::RestrictionConstant< ScalarType > restriction( *h_.domains[pl] );
            linalg::apply( restriction, lm, L.inv_mass );
            linalg::invert_entries( L.inv_mass );
            L.smoother->refresh_max_eigenvalue_estimate_in_next_solve();
            L.bs_lmax = -1;
            L.k_lmax  = -1;
            L.k_lmax_c = -1;
            L.kinv_c_ok = false;
            L.cb_klmax  = -1;
            L.kd_ok     = false;
            L.cb_est    = -1;
            L.p_est     = -1;
            L.line_ok   = false;
            L.pl_lmax   = -1;
        }
        cb_ok_           = false;
        fine_est_needed_ = true;
        etam_ok_         = false;
    }

    /// agent GC: take the 1/eta of the coarse-level pressure masses from these Q0 cell viscosities (levels with a
    /// non-empty field; same scaling as h_.eta). Applied in the next refresh_viscosity().
    void set_pmass_q0( const std::vector< grid::Grid4DDataScalar< ScalarType > >* q0 ) { pm_q0_ = q0; }
    /// agent GC: nodal viscosity override for the coarse pressure masses (levels with on[vl] != 0).
    void set_pmass_eta( const std::vector< PVec >* e, const std::vector< int >* on )
    {
        pm_eta_    = e;
        pm_eta_on_ = on;
    }

    /// Finest-level pressure preconditioner P (e.g. w-BFBT) replacing the 1/eta mass in the Uzawa pressure step.
    /// lambda > 0: fixed bound of lambda_max(P S~); else factor x a power estimate (power iterations) after each refresh.
    /// sweeps: 0 = pre and post sweep of the finest level, 1 = pre only, 2 = post only.
    void set_fine_pressure_preconditioner(
        std::function< void( PVec&, const PVec& ) > f, const double lambda, const double factor, const int power, const int sweeps )
    {
        fine_prec_         = std::move( f );
        fine_lambda_       = lambda;
        fine_factor_       = factor;
        fine_power_        = power;
        fine_sweeps_       = sweeps;
        fine_est_needed_   = true;
        const int fine     = h_.velocity_level;
        fine_ev_           = PVec( "mono_fine_ev", *h_.domains[fine - 1], h_.ownership_mask[fine - 1] );
        fine_es_           = PVec( "mono_fine_es", *h_.domains[fine - 1], h_.ownership_mask[fine - 1] );
        fine_ew_           = PVec( "mono_fine_ew", *h_.domains[fine - 1], h_.ownership_mask[fine - 1] );
    }

    /// x ~ K^-1 b (x is overwritten).
    void install_line_( const int vl )
    {
        auto& L = levels_[vl];
        L.smoother->set_preconditioner(
            [this, vl]( VVec& z ) { line_apply( vl, z, nullptr ); },
            [this, vl]( VVec& z, const VVec& b ) { line_apply( vl, z, &b ); },
            L.line_zero,
            L.line_mones );
    }
    /// (search2 CLEAN-R r6) follow s2_line_gate: switch the setup-installed line smoother off / on (lazy, per instance)
    void sync_line_gate_()
    {
        if ( s2_line_gate < 0 || line_vls_.empty() )
            return;
        const bool want = s2_line_gate == 1;
        // (r6) S2_GATE_B_FPRE / S2_GATE_B_FPOST: fine pre/post sweeps while the gate-B line smoother is on
        {
            static const char* e_pre  = terra::s20_env( "S2_GATE_B_FPRE" );
            static const char* e_post = terra::s20_env( "S2_GATE_B_FPOST" );
            if ( gb_pre0_ < 0 )
            {
                gb_pre0_  = s_.fine_pre_sweeps;
                gb_post0_ = s_.fine_post_sweeps;
            }
            if ( e_pre )
                s_.fine_pre_sweeps = want ? std::atoi( e_pre ) : gb_pre0_;
            if ( e_post )
                s_.fine_post_sweeps = want ? std::atoi( e_post ) : gb_post0_;
        }
        if ( want == line_on_ )
            return;
        for ( const int vl : line_vls_ )
        {
            if ( want )
                install_line_( vl );
            else
                levels_[vl].smoother->clear_preconditioner();
            levels_[vl].line_ok = false;
        }
        s_.line_mode = want ? line_mode_cfg_ : 0;
        line_on_     = want;
    }
    void apply( SVec& x, const SVec& b )
    {
        sync_line_gate_();
        util::Timer timer( "mono_mg" );
        const int   fine = h_.velocity_level;
        if ( s_.diag > 0 && !diag_done_ )
        {
            diag_done_ = true;
            diagnose();
            if ( s_.diag == 2 )
                diagnose_galerkin();
            if ( s_.diag == 3 || s_.diag == 5 )
                diagnose_twogrid();
            if ( s_.diag >= 4 )
                diagnose_hs();
        }
        // Compatible pressure right-hand side: remove the constant component.
        const double mean = linalg::dot( b.block_2(), ones_p_ ) / linalg::dot( ones_p_, ones_p_ );
        lincomb_( g_mean0_, { 1.0, -mean }, { b.block_2(), ones_p_ } );
        linalg::assign( x.block_1(), ScalarType( 0 ) );
        linalg::assign( x.block_2(), ScalarType( 0 ) );
        if ( deflation_ && s_.defl_pre > 0 )
        {
            // (T10I) deflation before the cycle: t = Z c, r = b - A Z c (stored A Z), c = (Z^T A Z)^-1 Z^T b; no residual apply.
            linalg::assign( r_def_, b.block_1() );
            linalg::assign( t_def_, ScalarType( 0 ) );
            deflation_->correct( h_.A, t_def_, r_def_ );
            cycle( fine, x.block_1(), x.block_2(), r_def_, g_mean0_, true );
            lincomb_( x.block_1(), { 1.0, 1.0 }, { x.block_1(), t_def_ } );
            return;
        }
        cycle( fine, x.block_1(), x.block_2(), b.block_1(), g_mean0_, true );
        if ( s_.hg_mode & 4 )
        {
            g_hg_ = &g_mean0_;
            hg_correct( fine, x.block_1(), x.block_2(), b.block_1() );
        }
        if ( deflation_ )
        {
            // r = f - A u - G p, then the Galerkin correction of u.
            linalg::apply( h_.A, x.block_1(), r_def_ );
            lincomb_( r_def_, { 1.0, -1.0 }, { b.block_1(), r_def_ } );
            linalg::apply( h_.G, x.block_2(), t_def_ );
            lincomb_( r_def_, { 1.0, -1.0 }, { r_def_, t_def_ } );
            deflation_->correct( h_.A, x.block_1(), r_def_ );
        }
    }

    /// y = A_hat^-1 v with the finest-level smoother (from zero).
    void fine_smooth( VVec& y, const VVec& v )
    {
        sync_line_gate_();
        smooth_from_zero( h_.velocity_level, y, v );
    }

    /// x = finest-level inexact-Uzawa sweep(s) from zero on b (forward, plus backward if symmetric).
    void fine_uzawa( SVec& x, const SVec& b, const bool symmetric )
    {
        sync_line_gate_();
        const int    fine = h_.velocity_level;
        const double mean = linalg::dot( b.block_2(), ones_p_ ) / linalg::dot( ones_p_, ones_p_ );
        lincomb_( g_mean0_, { 1.0, -mean }, { b.block_2(), ones_p_ } );
        linalg::assign( x.block_1(), ScalarType( 0 ) );
        linalg::assign( x.block_2(), ScalarType( 0 ) );
        uzawa( fine, x.block_1(), x.block_2(), b.block_1(), g_mean0_, true, true );
        if ( symmetric )
            uzawa( fine, x.block_1(), x.block_2(), b.block_1(), g_mean0_, false );
    }

  private:
    const std::vector< grid::Grid4DDataScalar< ScalarType > >* pm_q0_ = nullptr;
    const std::vector< PVec >*                                 pm_eta_    = nullptr;
    const std::vector< int >*                                  pm_eta_on_ = nullptr;
    struct Level
    {
        std::optional< GradientT >                                                     G;
        std::optional< DivergenceT >                                                   B;
        std::optional< SmootherT >                                                     smoother;
        std::optional< fe::wedge::operators::shell::RestrictionConstant< ScalarType > > Rp; ///< pressure: pl -> pl - 1
        PVec                                                                           inv_mass, p, g, rp, c_r, c_d, c_x, c_t, c_z, c_q, ones;
        int                                                                            n_calls = 0;
        double                                                                         bs_lmax = -1; ///< lambda_max(D^-1 A), < 0: estimate
        double                                                                         k_lmax  = -1; ///< lambda_max(M^-1 K), < 0: estimate
        double                                                                         k_lmax_c = -1; ///< same for the coarse-weight K
        VVec                                                                           kinv_c; ///< coarse-use K weight (with the eta correction)
        bool                                                                           kinv_c_ok = false;
        double                                                                         p_est     = -1; ///< (T10I) lambda_max(M^-1 S~) estimate
        Kokkos::View< ScalarType***** >                                                line_f;   ///< (sd, r, 27, x, y): Minv, C', L (coalesced over x, y)
        Kokkos::View< int* >                                                           line_sd;  ///< bit 1: r=0 physical, bit 2: r=nr-1 physical
        bool                                                                           line_ok = false;
        VVec                                                                           line_zero, line_mones;
        double                                                                         pl_lmax = -1;
        PVec                                                                           kv_x, kv_b, kv_r, kv_t, kv_d;
        VVec                                                                           kv_v;
        // (agent BF-C) coarse w-BFBT: W^-1 (velocity), inverse lumped c-mass (pressure), work vectors, estimates
        VVec   cb_wi, cb_v, cb_v2;
        PVec   cb_minv, cb_x, cb_b, cb_r, cb_t, cb_d, cb_y, cb_q, cb_e1, cb_e2, cb_e3, cb_x2;
        double cb_klmax = -1, cb_est = -1;
        PVec   kd_inv;
        bool   kd_ok = false;
        double kd_lscale = 1;
        bool   kd_estimated = false; ///< search2 CLEAN-R r4: the kd ratio was estimated on this level
        VVec                                                                           u, f, r, c_y, c_w, c_g;
        // K-cycle work vectors (this level as the coarse level of a Krylov-accelerated correction)
        std::vector< VVec > k_zu, k_qu;
        std::vector< PVec > k_zp, k_qp;
        VVec                k_ru, k_tu;
        PVec                k_rp, k_tp;
        using VPlanT = fe::wedge::operators::shell::RestrictionPlanHolder< grid::Grid4DDataVec< ScalarType, 3 > >;
        std::shared_ptr< VPlanT > vplan; ///< (agent MB) velocity exchange of the fused A u + G p
        std::shared_ptr< communication::shell::SubdomainNeighborhoodSendRecvBuffer< ScalarType, 3 > > vrecv;
    };

    ViscousT&    A_of( const int vl ) { return vl == h_.velocity_level ? h_.A : h_.A_c[vl]; }
    GradientT&   G_of( const int vl ) { return vl == h_.velocity_level ? h_.G : *levels_[vl].G; }
    DivergenceT& B_of( const int vl ) { return vl == h_.velocity_level ? h_.B : *levels_[vl].B; }

    /// y = A_hat^-1 v (velocity smoother from zero).
    bool is_bs( const int vl ) const { return vl >= s_.bs_min_level; }

    /// 1 / (c lambda_max(D^-1 A)) of the Braess-Sarazin Jacobi smoother on level vl.
    double bs_scale( const int vl )
    {
        auto& L = levels_[vl];
        if ( L.bs_lmax < 0 )
        {
            linalg::DiagonallyScaledOperator< ViscousT > op( A_of( vl ), h_.inverse_diagonals[vl] );
            L.bs_lmax = linalg::solvers::power_iteration( op, h_.tmp_mg[vl], h_.tmp_mg_2[vl], s_.bs_power );
            util::logroot << "mono Braess-Sarazin vl " << vl << ": lambda_max(D^-1 A) estimate " << L.bs_lmax
                          << ", A_hat = " << s_.bs_c * L.bs_lmax << " D" << std::endl;
        }
        return 1.0 / ( s_.bs_c * L.bs_lmax );
    }

    void smooth_from_zero( const int vl, VVec& y, const VVec& v )
    {
        auto& L = levels_[vl];
        if ( vl >= s_.ls_min_level && vl <= s_.ls_max_level )
        {
            linalg::assign( y, v );
            if ( s_.ls_mode >= 2 )
            {
                const double w = s_.ls_scale / lmax_P( vl );
                line_apply( vl, y, nullptr );
                lincomb_( y, { w }, { y } );
            }
            else
            {
                linalg::scale_in_place( y, h_.inverse_diagonals[vl] );
                lincomb_( y, { s_.ls_scale / lmax_D( vl ) }, { y } );
            }
            return;
        }
        if ( s_.pstep_ahat > 0 && vl > h_.velocity_level - s_.pstep_ahat_levels )
        {
            if ( s_.pstep_ahat == 2 && s_.line_mode > 0 )
            {
                const double w = s_.pstep_ahat_scale / lmax_P( vl );
                linalg::assign( y, v );
                line_apply( vl, y, nullptr );
                lincomb_( y, { w }, { y } );
                return;
            }
            linalg::assign( y, v );
            linalg::scale_in_place( y, h_.inverse_diagonals[vl] );
            lincomb_( y, { s_.pstep_ahat_scale / lmax_D( vl ) }, { y } );
            return;
        }
        if ( is_bs( vl ) )
        {
            linalg::assign( y, v );
            linalg::scale_in_place( y, h_.inverse_diagonals[vl] );
            lincomb_( y, { bs_scale( vl ) }, { y } );
            return;
        }
        linalg::assign( y, ScalarType( 0 ) );
        L.smoother->set_zero_initial_guess_once();
        L.smoother->solve_impl( A_of( vl ), y, v );
    }

    double lmax_D( const int vl )
    {
        auto& L = levels_[vl];
        if ( L.bs_lmax < 0 )
            bs_scale( vl );
        return L.bs_lmax;
    }
    /// out = K(vl) in = B (kw D^-1) G in.
    double k_kw( const int vl ) { return ( is_bs( vl ) ? 1.0 / s_.bs_c : s_.kmg_wscale ) / lmax_D( vl ); }
    /// Coarse-use weights kw D^-1 eta_c / eta_eff on every level (computed once per viscosity).
    void build_kinv_c()
    {
        const int fine = h_.velocity_level;
        if ( levels_[1].kinv_c_ok )
            return;
        const double         p = s_.kmg_cpow;
        std::vector< PVec >  chain( fine + 1 );
        chain[fine] = PVec( "mono_kchain", *h_.domains[fine], h_.ownership_mask[fine] );
        {
            const auto c = chain[fine].grid_data();
            const auto e = h_.eta[fine].grid_data();
            Kokkos::parallel_for(
                "mono_kchain_f",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { c.extent( 0 ), c.extent( 1 ), c.extent( 2 ), c.extent( 3 ) } ),
                KOKKOS_LAMBDA( int a, int i, int j, int k ) { c( a, i, j, k ) = Kokkos::pow( e( a, i, j, k ), -p ); } ); // NOTE: overflows for large p (v4 bug)
            Kokkos::fence();
        }
        for ( int vl = fine - 1; vl >= 1; --vl )
        {
            chain[vl] = PVec( "mono_kchain", *h_.domains[vl], h_.ownership_mask[vl] );
            PVec onesf( "mono_kchain_o", *h_.domains[vl + 1], h_.ownership_mask[vl + 1] );
            PVec den( "mono_kchain_d", *h_.domains[vl], h_.ownership_mask[vl] );
            linalg::assign( onesf, ScalarType( 1 ) );
            fe::wedge::operators::shell::RestrictionConstant< ScalarType > rv( *h_.domains[vl] );
            linalg::apply( rv, chain[vl + 1], chain[vl] );
            linalg::apply( rv, onesf, den );
            const auto c = chain[vl].grid_data();
            const auto d = den.grid_data();
            Kokkos::parallel_for(
                "mono_kchain_n",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { c.extent( 0 ), c.extent( 1 ), c.extent( 2 ), c.extent( 3 ) } ),
                KOKKOS_LAMBDA( int a, int i, int j, int k ) { c( a, i, j, k ) = c( a, i, j, k ) / d( a, i, j, k ); } );
            Kokkos::fence();
        }
        for ( int vl = 1; vl <= fine; ++vl )
        {
            auto& L = levels_[vl];
            L.kinv_c = VVec( "mono_kinv_c", *h_.domains[vl], h_.ownership_mask[vl] );
            linalg::assign( L.kinv_c, h_.inverse_diagonals[vl] );
            lincomb_( L.kinv_c, { k_kw( vl ) }, { L.kinv_c } );
            if ( p > 0 && vl < fine )
            {
                const auto c = chain[vl].grid_data();
                const auto e = h_.eta[vl].grid_data();
                double     cmax = 0;
                for ( int d = 0; d < 3; ++d )
                {
                    const auto y = L.kinv_c.grid_data().comp_[d];
                    Kokkos::parallel_for(
                        "mono_kinv_c",
                        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                            { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
                        KOKKOS_LAMBDA( int a, int i, int j, int k ) {
                            y( a, i, j, k ) *= e( a, i, j, k ) * Kokkos::pow( c( a, i, j, k ), 1.0 / p );
                        } );
                }
                Kokkos::fence();
                (void) cmax;
            }
            L.kinv_c_ok = true;
        }
        util::logroot << "mono K: coarse weights with eta_c / eta_eff (power " << p << ")" << std::endl;
    }
    /// out = K(vl) in = B W^-1 G in; top: W^-1 = kw D^-1 (= S_D of the level), else the coarse-use weight.
    void k_apply( const int vl, PVec& out, const PVec& in, const bool top = true )
    {
        auto& L = levels_[vl];
        linalg::apply( G_of( vl ), in, L.kv_v );
        if ( top || s_.kmg_cpow <= 0 )
        {
            linalg::scale_in_place( L.kv_v, h_.inverse_diagonals[vl] );
            lincomb_( L.kv_v, { k_kw( vl ) }, { L.kv_v } );
        }
        else
        {
            build_kinv_c();
            linalg::scale_in_place( L.kv_v, L.kinv_c );
        }
        linalg::apply( B_of( vl ), L.kv_v, out );
    }
    double k_lmax( const int vl, const bool top = true )
    {
        auto&   L   = levels_[vl];
        double& est = top || s_.kmg_cpow <= 0 ? L.k_lmax : L.k_lmax_c;
        if ( est < 0 )
        {
            // power iteration on M^-1 K from a consistent start vector
            linalg::randomize( L.kv_v );
            linalg::apply( B_of( vl ), L.kv_v, L.kv_t );
            double lam = 1, nv = std::sqrt( linalg::dot( L.kv_t, L.kv_t ) );
            for ( int i = 0; i < 25 && nv > 0; ++i )
            {
                lincomb_( L.kv_t, { 1.0 / nv }, { L.kv_t } );
                k_apply( vl, L.kv_d, L.kv_t, top );
                linalg::scale_in_place( L.kv_d, L.inv_mass );
                lam = linalg::dot( L.kv_d, L.kv_t ) / linalg::dot( L.kv_t, L.kv_t );
                linalg::assign( L.kv_t, L.kv_d );
                nv = std::sqrt( linalg::dot( L.kv_t, L.kv_t ) );
            }
            est = lam;
            util::logroot << "mono K vl " << vl << ( top ? " top" : " coarse" ) << ": lambda_max(M^-1 K) power estimate " << lam
                          << std::endl;
        }
        return s_.kmg_margin * est;
    }
    /// x <- x + Chebyshev steps on K(vl) x = b (mass preconditioned); zero: x == 0 on entry.
    void k_smooth( const int vl, PVec& x, const PVec& b, const bool zero, const bool top )
    {
        auto&        L     = levels_[vl];
        const double bmax  = k_lmax( vl, top ), amin = bmax / s_.kmg_ratio;
        const double theta = 0.5 * ( bmax + amin ), delta = 0.5 * ( bmax - amin ), sigma = theta / delta;
        for ( int st = 0; st < s_.kmg_steps; ++st )
        {
            double rho = 1.0 / sigma;
            for ( int k = 0; k < s_.kmg_order; ++k )
            {
                if ( zero && st == 0 && k == 0 )
                    linalg::assign( L.kv_t, b );
                else
                {
                    k_apply( vl, L.kv_t, x, top );
                    lincomb_( L.kv_t, { 1.0, -1.0 }, { b, L.kv_t } );
                }
                linalg::scale_in_place( L.kv_t, L.inv_mass );
                if ( k == 0 )
                    lincomb_( L.kv_d, { 1.0 / theta }, { L.kv_t } );
                else
                {
                    const double rho_new = 1.0 / ( 2.0 * sigma - rho );
                    lincomb_( L.kv_d, { rho_new * rho, 2.0 * rho_new / delta }, { L.kv_d, L.kv_t } );
                    rho = rho_new;
                }
                if ( zero && st == 0 && k == 0 )
                    linalg::assign( x, L.kv_d );
                else
                    lincomb_( x, { 1.0, 1.0 }, { x, L.kv_d } );
            }
        }
    }
    /// x = V-cycle(K(vl)) b from zero (x, b level vectors; may alias L.kv_x / L.kv_b of this level).
    void k_vcycle( const int vl, PVec& x, const PVec& b, const bool top = true )
    {
        auto& L = levels_[vl];
        if ( vl == 1 || vl <= s_.kmg_min_level - 1 )
        {
            // coarsest: PCG with the mass
            linalg::assign( x, ScalarType( 0 ) );
            const double bm = linalg::dot( b, L.ones ) / linalg::dot( L.ones, L.ones );
            lincomb_( L.kv_r, { 1.0, -bm }, { b, L.ones } );
            linalg::assign( L.kv_t, L.kv_r );
            linalg::scale_in_place( L.kv_t, L.inv_mass );
            linalg::assign( L.kv_d, L.kv_t );
            double       rz = linalg::dot( L.kv_r, L.kv_t );
            const double rz0 = rz;
            for ( int it = 0; it < s_.kmg_coarse_its && rz > s_.kmg_coarse_rtol * s_.kmg_coarse_rtol * rz0; ++it )
            {
                k_apply( vl, L.kv_b, L.kv_d, top ); // kv_b as q (b is not read after this point)
                const double dq = linalg::dot( L.kv_d, L.kv_b );
                if ( !( dq > 0 ) )
                    break;
                const double a = rz / dq;
                lincomb_( x, { 1.0, a }, { x, L.kv_d } );
                lincomb_( L.kv_r, { 1.0, -a }, { L.kv_r, L.kv_b } );
                linalg::assign( L.kv_t, L.kv_r );
                linalg::scale_in_place( L.kv_t, L.inv_mass );
                const double rzn = linalg::dot( L.kv_r, L.kv_t );
                lincomb_( L.kv_d, { 1.0, rzn / rz }, { L.kv_t, L.kv_d } );
                rz = rzn;
            }
            return;
        }
        auto& C = levels_[vl - 1];
        k_smooth( vl, x, b, true, top );
        k_apply( vl, L.kv_r, x, top );
        lincomb_( L.kv_r, { 1.0, -1.0 }, { b, L.kv_r } );
        linalg::apply( *L.Rp, L.kv_r, C.kv_b );
        k_vcycle( vl - 1, C.kv_x, C.kv_b, false );
        linalg::apply( Pp_, C.kv_x, x ); // additive
        k_smooth( vl, x, b, false, top );
    }

    // ---------------- (agent BF-C) coarse-level w-BFBT ----------------
    /// Weights of the coarse w-BFBT on the levels 1 .. cb_max_level (once per viscosity).
    void build_cb()
    {
        if ( cb_ok_ )
            return;
        util::Timer  timer( "mono_cb_setup" );
        const int    fine = h_.velocity_level;
        const int    top  = std::min( s_.cb_max_level, fine );
        const double p    = s_.cb_cpow;
        using DVec        = linalg::VectorW1Scalar< double >;
        std::vector< DVec > chain( fine + 1 );
        double              wmax = 1;
        if ( p > 0 )
        {
            // global min of the finest eta -> wmax = 1 / sqrt(eta_min); chain = (c / wmax)^p in double (no overflow)
            const auto e  = h_.eta[fine].grid_data();
            double     emin = std::numeric_limits< double >::max();
            Kokkos::parallel_reduce(
                "mono_cb_emin",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { e.extent( 0 ), e.extent( 1 ), e.extent( 2 ), e.extent( 3 ) } ),
                KOKKOS_LAMBDA( int a, int i, int j, int k, double& m ) {
                    const double v = e( a, i, j, k );
                    if ( v > 0 && v < m )
                        m = v;
                },
                Kokkos::Min< double >( emin ) );
            MPI_Allreduce( MPI_IN_PLACE, &emin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
            wmax        = 1.0 / std::sqrt( emin );
            chain[fine] = DVec( "mono_cb_chain", *h_.domains[fine], h_.ownership_mask[fine] );
            {
                const auto c = chain[fine].grid_data();
                Kokkos::parallel_for(
                    "mono_cb_chain_f",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { c.extent( 0 ), c.extent( 1 ), c.extent( 2 ), c.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int a, int i, int j, int k ) {
                        const double v = e( a, i, j, k );
                        c( a, i, j, k ) = v > 0 ? Kokkos::pow( emin / v, 0.5 * p ) : 0.0;
                    } );
                Kokkos::fence();
            }
            for ( int vl = fine - 1; vl >= 1; --vl )
            {
                chain[vl] = DVec( "mono_cb_chain", *h_.domains[vl], h_.ownership_mask[vl] );
                DVec onesf( "mono_cb_chain_o", *h_.domains[vl + 1], h_.ownership_mask[vl + 1] );
                DVec den( "mono_cb_chain_d", *h_.domains[vl], h_.ownership_mask[vl] );
                linalg::assign( onesf, 1.0 );
                fe::wedge::operators::shell::RestrictionConstant< double > rv( *h_.domains[vl] );
                linalg::apply( rv, chain[vl + 1], chain[vl] );
                linalg::apply( rv, onesf, den );
                const auto c = chain[vl].grid_data();
                const auto d = den.grid_data();
                Kokkos::parallel_for(
                    "mono_cb_chain_n",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { c.extent( 0 ), c.extent( 1 ), c.extent( 2 ), c.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int a, int i, int j, int k ) { c( a, i, j, k ) = d( a, i, j, k ) > 0 ? c( a, i, j, k ) / d( a, i, j, k ) : 0.0; } );
                Kokkos::fence();
            }
        }
        for ( int vl = 1; vl <= top; ++vl )
        {
            auto&     L = levels_[vl];
            PVec      cw( "mono_cb_c", *h_.domains[vl], h_.ownership_mask[vl] );
            PVec      ic( "mono_cb_ic", *h_.domains[vl], h_.ownership_mask[vl] );
            PVec      ones( "mono_cb_ones", *h_.domains[vl], h_.ownership_mask[vl] );
            PVec      lm( "mono_cb_lm", *h_.domains[vl], h_.ownership_mask[vl] );
            const auto cd  = cw.grid_data();
            const auto icd = ic.grid_data();
            const auto e   = h_.eta[vl].grid_data();
            const bool use_chain = p > 0 && vl < fine;
            const grid::Grid4DDataScalar< double > ch = use_chain ? chain[vl].grid_data() : grid::Grid4DDataScalar< double >();
            Kokkos::parallel_for(
                "mono_cb_c",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { cd.extent( 0 ), cd.extent( 1 ), cd.extent( 2 ), cd.extent( 3 ) } ),
                KOKKOS_LAMBDA( int a, int i, int j, int k ) {
                    const double own = 1.0 / Kokkos::sqrt( static_cast< double >( e( a, i, j, k ) ) );
                    double       c   = own;
                    if ( use_chain )
                    {
                        const double v = ch( a, i, j, k );
                        if ( v > 1e-300 )
                            c = wmax * Kokkos::pow( v, 1.0 / p );
                    }
                    cd( a, i, j, k )  = static_cast< ScalarType >( c );
                    icd( a, i, j, k ) = static_cast< ScalarType >( 1.0 / c );
                } );
            Kokkos::fence();
            linalg::assign( ones, ScalarType( 1 ) );
            // W^-1 = 1 / lumped velocity mass with weight 1/c = sqrt(eta_w)
            {
                PressureMassT wmass( *h_.domains[vl], h_.coords_shell[vl], h_.coords_radii[vl], ic.grid_data(), false );
                wmass.set_lumped_diagonal( true );
                linalg::apply( wmass, ones, lm );
                const auto lmd = lm.grid_data();
                for ( int d = 0; d < 3; ++d )
                {
                    const auto y = L.cb_wi.grid_data().comp_[d];
                    Kokkos::parallel_for(
                        "mono_cb_wi",
                        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
                        KOKKOS_LAMBDA( int a, int i, int j, int k ) { y( a, i, j, k ) = ScalarType( 1 ) / lmd( a, i, j, k ); } );
                }
                Kokkos::fence();
            }
            // K smoother preconditioner: inverse lumped c-mass on the pressure level (diag(K) ~ c h, c-mass ~ c h^3)
            {
                PressureMassT cmass( *h_.domains[vl], h_.coords_shell[vl], h_.coords_radii[vl], cw.grid_data(), false );
                cmass.set_lumped_diagonal( true );
                linalg::apply( cmass, ones, lm );
                fe::wedge::operators::shell::RestrictionConstant< ScalarType > restriction( *h_.domains[vl - 1] );
                linalg::apply( restriction, lm, L.cb_minv );
                linalg::invert_entries( L.cb_minv );
            }
            L.cb_klmax = -1;
            L.cb_est   = -1;
        }
        cb_ok_ = true;
        util::logroot << "mono coarse w-BFBT: velocity levels " << s_.cb_min_level << " .. " << top << ", weights "
                      << ( p > 0 ? "power mean of the finest 1/sqrt(eta), p = " + std::to_string( p ) : std::string( "level eta" ) )
                      << ", eta_min " << 1.0 / ( wmax * wmax ) << std::endl;
    }
    void cb_kapply( const int vl, PVec& out, const PVec& in )
    {
        auto& L = levels_[vl];
        linalg::apply( G_of( vl ), in, L.cb_v );
        linalg::scale_in_place( L.cb_v, L.cb_wi );
        linalg::apply( B_of( vl ), L.cb_v, out );
    }
    double cb_klmax( const int vl )
    {
        auto& L = levels_[vl];
        if ( L.cb_klmax < 0 )
        {
            linalg::randomize( L.cb_v2 );
            linalg::apply( B_of( vl ), L.cb_v2, L.cb_t );
            double lam = 1, nv = std::sqrt( linalg::dot( L.cb_t, L.cb_t ) );
            for ( int i = 0; i < 25 && nv > 0; ++i )
            {
                lincomb_( L.cb_t, { 1.0 / nv }, { L.cb_t } );
                cb_kapply( vl, L.cb_d, L.cb_t );
                linalg::scale_in_place( L.cb_d, L.cb_minv );
                lam = linalg::dot( L.cb_d, L.cb_t ) / linalg::dot( L.cb_t, L.cb_t );
                linalg::assign( L.cb_t, L.cb_d );
                nv = std::sqrt( linalg::dot( L.cb_t, L.cb_t ) );
            }
            L.cb_klmax = lam;
            util::logroot << "mono cb K vl " << vl << ": lambda_max(M_c^-1 K) power estimate " << lam << std::endl;
        }
        return s_.kmg_margin * L.cb_klmax;
    }
    void cb_ksmooth( const int vl, PVec& x, const PVec& b, const bool zero )
    {
        auto&        L     = levels_[vl];
        const double bmax  = cb_klmax( vl ), amin = bmax / s_.kmg_ratio;
        const double theta = 0.5 * ( bmax + amin ), delta = 0.5 * ( bmax - amin ), sigma = theta / delta;
        for ( int st = 0; st < s_.kmg_steps; ++st )
        {
            double rho = 1.0 / sigma;
            for ( int k = 0; k < s_.kmg_order; ++k )
            {
                const bool first = zero && st == 0 && k == 0;
                if ( first )
                    linalg::assign( L.cb_t, b );
                else
                {
                    cb_kapply( vl, L.cb_t, x );
                    lincomb_( L.cb_t, { 1.0, -1.0 }, { b, L.cb_t } );
                }
                linalg::scale_in_place( L.cb_t, L.cb_minv );
                if ( k == 0 )
                    lincomb_( L.cb_d, { 1.0 / theta }, { L.cb_t } );
                else
                {
                    const double rho_new = 1.0 / ( 2.0 * sigma - rho );
                    lincomb_( L.cb_d, { rho_new * rho, 2.0 * rho_new / delta }, { L.cb_d, L.cb_t } );
                    rho = rho_new;
                }
                if ( first )
                    linalg::assign( x, L.cb_d );
                else
                    lincomb_( x, { 1.0, 1.0 }, { x, L.cb_d } );
            }
        }
    }
    /// x = V-cycle on K_cb(vl) b from zero (x, b must not be cb_r / cb_t / cb_d / cb_q of this level).
    void cb_kvcycle( const int vl, PVec& x, const PVec& b )
    {
        auto& L = levels_[vl];
        if ( vl == 1 )
        {
            linalg::assign( x, ScalarType( 0 ) );
            const double bm = linalg::dot( b, L.ones ) / linalg::dot( L.ones, L.ones );
            lincomb_( L.cb_r, { 1.0, -bm }, { b, L.ones } );
            linalg::assign( L.cb_t, L.cb_r );
            linalg::scale_in_place( L.cb_t, L.cb_minv );
            linalg::assign( L.cb_d, L.cb_t );
            double       rz  = linalg::dot( L.cb_r, L.cb_t );
            const double rz0 = rz;
            for ( int it = 0; it < s_.cb_coarse_its && rz > s_.cb_coarse_rtol * s_.cb_coarse_rtol * rz0; ++it )
            {
                cb_kapply( vl, L.cb_q, L.cb_d );
                const double dq = linalg::dot( L.cb_d, L.cb_q );
                if ( !( dq > 0 ) )
                    break;
                const double a = rz / dq;
                lincomb_( x, { 1.0, a }, { x, L.cb_d } );
                lincomb_( L.cb_r, { 1.0, -a }, { L.cb_r, L.cb_q } );
                linalg::assign( L.cb_t, L.cb_r );
                linalg::scale_in_place( L.cb_t, L.cb_minv );
                const double rzn = linalg::dot( L.cb_r, L.cb_t );
                lincomb_( L.cb_d, { 1.0, rzn / rz }, { L.cb_t, L.cb_d } );
                rz = rzn;
            }
            return;
        }
        auto& C = levels_[vl - 1];
        cb_ksmooth( vl, x, b, true );
        cb_kapply( vl, L.cb_r, x );
        lincomb_( L.cb_r, { 1.0, -1.0 }, { b, L.cb_r } );
        linalg::apply( *L.Rp, L.cb_r, C.cb_b );
        cb_kvcycle( vl - 1, C.cb_x, C.cb_b );
        linalg::apply( Pp_, C.cb_x, x ); // additive
        cb_ksmooth( vl, x, b, false );
    }
    /// x ~ K_cb(vl)^-1 b by cb_kcycles stationary V-cycles (x = L.cb_x, b = L.cb_b).
    void cb_ksolve( const int vl )
    {
        auto& L = levels_[vl];
        cb_kvcycle( vl, L.cb_x, L.cb_b );
        for ( int i = 1; i < s_.cb_kcycles; ++i )
        {
            cb_kapply( vl, L.cb_y, L.cb_x );
            lincomb_( L.cb_y, { 1.0, -1.0 }, { L.cb_b, L.cb_y } );
            cb_kvcycle( vl, L.cb_x2, L.cb_y );
            lincomb_( L.cb_x, { 1.0, 1.0 }, { L.cb_x, L.cb_x2 } );
        }
    }
    /// out = P in, P = K^-1 B W^-1 A W^-1 G K^-1 on level vl.
    void cb_apply( const int vl, PVec& out, const PVec& in )
    {
        build_cb();
        auto& L = levels_[vl];
        linalg::assign( L.cb_b, in );
        cb_ksolve( vl );
        linalg::apply( G_of( vl ), L.cb_x, L.cb_v );
        linalg::scale_in_place( L.cb_v, L.cb_wi );
        linalg::apply( A_of( vl ), L.cb_v, L.cb_v2 );
        linalg::scale_in_place( L.cb_v2, L.cb_wi );
        linalg::apply( B_of( vl ), L.cb_v2, L.cb_b );
        cb_ksolve( vl );
        linalg::assign( out, L.cb_x );
    }
    /// Power estimate of lambda_max(P S~) on level vl from the current pressure residual c_r.
    void cb_estimate( const int vl )
    {
        util::Timer t( "mono_cb_estimate" );
        auto&       L = levels_[vl];
        linalg::assign( L.cb_e1, L.c_r );
        double nv = std::sqrt( linalg::dot( L.cb_e1, L.cb_e1 ) );
        if ( !( nv > 0 ) )
        {
            linalg::randomize( L.cb_v2 );
            linalg::apply( B_of( vl ), L.cb_v2, L.cb_e1 );
            nv = std::sqrt( linalg::dot( L.cb_e1, L.cb_e1 ) );
        }
        double lam = 1;
        for ( int i = 0; i < s_.cb_power && nv > 0; ++i )
        {
            lincomb_( L.cb_e1, { 1.0 / nv }, { L.cb_e1 } );
            linalg::apply( G_of( vl ), L.cb_e1, L.c_g );
            smooth_from_zero( vl, L.c_y, L.c_g );
            linalg::apply( B_of( vl ), L.c_y, L.cb_e2 ); // S~ v
            cb_apply( vl, L.cb_e3, L.cb_e2 );            // P S~ v
            const double sv = linalg::dot( L.cb_e2, L.cb_e1 );
            lam             = sv != 0 ? linalg::dot( L.cb_e2, L.cb_e3 ) / sv : 0;
            linalg::assign( L.cb_e1, L.cb_e3 );
            nv = std::sqrt( linalg::dot( L.cb_e1, L.cb_e1 ) );
        }
        L.cb_est = lam;
        util::logroot << "mono cb vl " << vl << ": lambda_max(P S~) estimate " << lam << ", bound " << s_.cb_factor * lam
                      << std::endl;
    }

    /// (agent BF-C) exact diag(K_D), K_D = B D^-1 G on level vl, by probing: 27 colours (x, y, r mod 3) on the nodes at
    /// least 2 cells away from every subdomain interface (their K_D couplings stay inside the subdomain), then for every
    /// subdomain separately 27 colours on its interface band (probe made consistent on the copies by an additive
    /// exchange; only the active subdomain's copy is read). Same-colour nodes are >= 3 cells apart, K_D couples <= 2.
    void build_kd( const int vl )
    {
        auto& L = levels_[vl];
        if ( L.kd_ok )
            return;
        util::Timer  timer( "mono_kd_setup" );
        Kokkos::fence();
        const double t_kd0 = MPI_Wtime();
        const int    pl  = vl - 1;
        const auto&  dom = *h_.domains[pl];
        PVec         e( "mono_kd_e", dom, h_.ownership_mask[pl] );
        PVec         out( "mono_kd_o", dom, h_.ownership_mask[pl] );
        PVec         dg( "mono_kd_d", dom, h_.ownership_mask[pl] );
        VVec         v( "mono_kd_v", *h_.domains[vl], h_.ownership_mask[vl] );
        if ( !L.kd_inv.grid_data().is_allocated() )
            L.kd_inv = PVec( "mono_kd_inv", dom, h_.ownership_mask[pl] );
        terra::communication::shell::ShellBoundaryCommPlan< grid::Grid4DDataScalar< ScalarType > > plan( dom );
        communication::shell::SubdomainNeighborhoodSendRecvBuffer< ScalarType >                    buf( dom );
        const auto& info  = dom.domain_info();
        const int   nlat  = info.num_subdomains_per_diamond_side();
        const int   nrad  = info.num_subdomains_in_radial_direction();
        const bool  rband = nrad > 1;
        linalg::assign( dg, ScalarType( 0 ) );
        const auto ed = e.grid_data();
        const auto od = out.grid_data();
        const auto dd = dg.grid_data();
        const int  N  = static_cast< int >( ed.extent( 1 ) ) - 1;
        const int  Nr = static_cast< int >( ed.extent( 3 ) ) - 1;
        const auto policy =
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { ed.extent( 0 ), ed.extent( 1 ), ed.extent( 2 ), ed.extent( 3 ) } );
        Kokkos::View< int* > sr_of( "mono_kd_sr", ed.extent( 0 ) );
        {
            auto h = Kokkos::create_mirror_view( sr_of );
            for ( const auto& [sinfo, tup] : dom.subdomains() )
                h( std::get< 0 >( tup ) ) = sinfo.subdomain_r();
            Kokkos::deep_copy( sr_of, h );
        }
        const int NrG = nrad * Nr; // global radial index rg = sr * Nr + r, 0 .. NrG
        // rounds: active = -2 interior, else the local index of the band subdomain (-1: not on this rank)
        std::vector< int > rounds{ -2 };
        // agent HB (kd_fast): interior probes only when the subdomain has an interior (N >= 4, and Nr >= 4 if banded)
        const bool fast = ( hs_kd_fast_override >= 0 ? hs_kd_fast_override : s_.kd_fast ) == 1 && N >= 4 && ( !rband || Nr >= 4 );
        // agent BF-C (kd_fast 2): exact; the band rounds probe all subdomains of one colour at once. Subdomains of one
        // colour share no node, so their band probes (stencil reach 2 < subdomain width) cannot interfere.
        const bool coloured = ( hs_kd_fast_override >= 0 ? hs_kd_fast_override : s_.kd_fast ) == 2;
        // agent BF-C (kd_fast 3, idea of agent HW): exact; the x, y, r mod 3 colours use the DIAMOND-global indices
        // (gx = sx N + x, gy = sy N + y, gr = sr Nr + r), consistent on all copies of a node inside a diamond, so the
        // interior round covers everything except the nodes within 1 cell of a diamond seam; those are probed in one
        // round per DIAMOND colour (diamonds of one colour share no node). Copies are made consistent by an additive
        // exchange followed by e = (e > 0). No radial band at all.
        const bool dglob = ( hs_kd_fast_override >= 0 ? hs_kd_fast_override : s_.kd_fast ) == 3;
        const int  NG    = nlat * N;
        Kokkos::View< int* > col_of( "mono_kd_col", ed.extent( 0 ) );
        Kokkos::View< int* > sx_of( "mono_kd_sx", ed.extent( 0 ) ), sy_of( "mono_kd_sy", ed.extent( 0 ) );
        {
            auto hx = Kokkos::create_mirror_view( sx_of );
            auto hy = Kokkos::create_mirror_view( sy_of );
            for ( const auto& [sinfo, tup] : dom.subdomains() )
            {
                hx( std::get< 0 >( tup ) ) = sinfo.subdomain_x();
                hy( std::get< 0 >( tup ) ) = sinfo.subdomain_y();
            }
            Kokkos::deep_copy( sx_of, hx );
            Kokkos::deep_copy( sy_of, hy );
        }
        int ncol = 0;
        if ( dglob )
        {
            std::vector< int > dia_h( ed.extent( 0 ), 0 );
            for ( const auto& [sinfo, tup] : dom.subdomains() )
                dia_h[std::get< 0 >( tup )] = sinfo.diamond_id();
            Kokkos::View< int* > dia( "mono_kd_dia", ed.extent( 0 ) );
            {
                auto h = Kokkos::create_mirror_view( dia );
                for ( size_t a = 0; a < dia_h.size(); ++a )
                    h( a ) = dia_h[a];
                Kokkos::deep_copy( dia, h );
            }
            Kokkos::parallel_for(
                "mono_kd_dadj_fill", policy,
                KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                    // one canonical copy per diamond (the additive exchange must not sum copies of one diamond)
                    const bool canon = ( x > 0 || sx_of( a ) == 0 ) && ( y > 0 || sy_of( a ) == 0 ) && ( r > 0 || sr_of( a ) == 0 );
                    ed( a, x, y, r ) = canon ? ScalarType( double( 1 << dia( a ) ) ) : ScalarType( 0 );
                } );
            Kokkos::fence();
            terra::communication::shell::send_recv_with_plan( plan, ed, buf );
            std::uint64_t dadj[10] = { 0 };
            for ( size_t a = 0; a < dia_h.size(); ++a )
            {
                std::uint64_t bits = 0;
                const int     aa   = static_cast< int >( a );
                Kokkos::parallel_reduce(
                    "mono_kd_dadj_or",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >( { 0, 0, 0 }, { ed.extent( 1 ), ed.extent( 2 ), ed.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int x, int y, int r, std::uint64_t& b ) {
                        b |= static_cast< std::uint64_t >( double( ed( aa, x, y, r ) ) + 0.5 );
                    },
                    Kokkos::BOr< std::uint64_t >( bits ) );
                dadj[dia_h[a]] |= bits;
            }
            MPI_Allreduce( MPI_IN_PLACE, dadj, 10, MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD );
            for ( int d = 0; d < 10; ++d )
                for ( int g = 0; g < 10; ++g )
                    if ( ( dadj[d] >> g ) & 1u )
                        dadj[g] |= std::uint64_t( 1 ) << d;
            if ( NG < 4 ) // coarse: same-colour diamonds must also be >= 3 cells apart -> 2-hop graph
            {
                std::uint64_t d2[10];
                for ( int d = 0; d < 10; ++d )
                {
                    d2[d] = dadj[d];
                    for ( int g = 0; g < 10; ++g )
                        if ( ( dadj[d] >> g ) & 1u )
                            d2[d] |= dadj[g];
                }
                for ( int d = 0; d < 10; ++d )
                    dadj[d] = d2[d];
            }
            int dcol[10];
            for ( int d = 0; d < 10; ++d )
            {
                bool used[11] = { false };
                for ( int g = 0; g < d; ++g )
                    if ( g != d && ( ( dadj[d] >> g ) & 1u ) )
                        used[dcol[g]] = true;
                int c = 0;
                while ( used[c] )
                    ++c;
                dcol[d] = c;
                ncol    = std::max( ncol, c + 1 );
            }
            auto h = Kokkos::create_mirror_view( col_of );
            for ( size_t a = 0; a < dia_h.size(); ++a )
                h( a ) = dcol[dia_h[a]];
            Kokkos::deep_copy( col_of, h );
        }
        if ( coloured )
        {
            const int nsd = 10 * nlat * nlat * nrad;
            std::vector< int > gid_h( ed.extent( 0 ), 0 );
            for ( const auto& [sinfo, tup] : dom.subdomains() )
                gid_h[std::get< 0 >( tup )] =
                    ( ( sinfo.diamond_id() * nlat + sinfo.subdomain_x() ) * nlat + sinfo.subdomain_y() ) * nrad + sinfo.subdomain_r();
            Kokkos::View< int* > gid( "mono_kd_gid", ed.extent( 0 ) );
            {
                auto h = Kokkos::create_mirror_view( gid );
                for ( size_t a = 0; a < gid_h.size(); ++a )
                    h( a ) = gid_h[a];
                Kokkos::deep_copy( gid, h );
            }
            // adjacency by node sharing: chunks of 20 subdomains, each writes 2^(gid - chunk) on all its nodes; after the
            // additive exchange every node holds the bit set of all subdomains that own a copy of it
            std::vector< std::uint64_t > adj( size_t( nsd ) * 4, 0 ); // up to 4 x 64 bits per subdomain
            for ( int q = 0; q * 20 < nsd; ++q )
            {
                Kokkos::parallel_for(
                    "mono_kd_adj_fill", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                        const int g = gid( a ) - 20 * q;
                        ed( a, x, y, r ) = ( g >= 0 && g < 20 ) ? ScalarType( double( 1 << g ) ) : ScalarType( 0 );
                    } );
                Kokkos::fence();
                terra::communication::shell::send_recv_with_plan( plan, ed, buf );
                for ( size_t a = 0; a < gid_h.size(); ++a )
                {
                    std::uint64_t bits = 0;
                    const int     aa   = static_cast< int >( a );
                    Kokkos::parallel_reduce(
                        "mono_kd_adj_or",
                        Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >( { 0, 0, 0 }, { ed.extent( 1 ), ed.extent( 2 ), ed.extent( 3 ) } ),
                        KOKKOS_LAMBDA( int x, int y, int r, std::uint64_t& b ) {
                            b |= static_cast< std::uint64_t >( double( ed( aa, x, y, r ) ) + 0.5 );
                        },
                        Kokkos::BOr< std::uint64_t >( bits ) );
                    for ( int k = 0; k < 20; ++k )
                        if ( ( bits >> k ) & 1u )
                        {
                            const int nb = 20 * q + k;
                            adj[size_t( gid_h[a] ) * 4 + nb / 64] |= ( std::uint64_t( 1 ) << ( nb % 64 ) );
                        }
                }
            }
            MPI_Allreduce( MPI_IN_PLACE, adj.data(), static_cast< int >( adj.size() ), MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD );
            if ( N < 3 || ( rband && Nr < 3 ) ) // thin subdomains: same colour must be >= 3 cells apart -> 2-hop graph
            {
                std::vector< std::uint64_t > a2( adj );
                for ( int g = 0; g < nsd; ++g )
                    for ( int h = 0; h < nsd; ++h )
                        if ( ( adj[size_t( g ) * 4 + h / 64] >> ( h % 64 ) ) & 1u )
                            for ( int w = 0; w < 4; ++w )
                                a2[size_t( g ) * 4 + w] |= adj[size_t( h ) * 4 + w];
                adj.swap( a2 );
            }
            std::vector< int > colour( nsd, -1 );
            for ( int g = 0; g < nsd; ++g )
            {
                std::vector< bool > used( nsd + 1, false );
                for ( int h = 0; h < nsd; ++h )
                    if ( h != g && colour[h] >= 0 &&
                         ( ( ( adj[size_t( g ) * 4 + h / 64] >> ( h % 64 ) ) & 1u ) || ( ( adj[size_t( h ) * 4 + g / 64] >> ( g % 64 ) ) & 1u ) ) )
                        used[colour[h]] = true;
                int c = 0;
                while ( used[c] )
                    ++c;
                colour[g] = c;
                ncol      = std::max( ncol, c + 1 );
            }
            auto h = Kokkos::create_mirror_view( col_of );
            for ( size_t a = 0; a < gid_h.size(); ++a )
                h( a ) = colour[gid_h[a]];
            Kokkos::deep_copy( col_of, h );
        }
        // (search2 CLEAN-S s1) S2_KD_SEAM=1: with kd_fast 3, skip the diamond-seam colour rounds (27 probes each) and give
        // the nodes within 1 cell of a diamond seam the ratio of the nearest diamond-interior node (averaged over copies).
        // Only on levels with NG >= S2_KD_SEAM_NG (default 6); coarser levels keep the exact seam rounds.
        static const char* e_seam    = terra::s20_env( "S2_KD_SEAM" );
        static const char* e_seam_ng = terra::s20_env( "S2_KD_SEAM_NG" );
        const bool seamx = dglob && ( ( e_seam && std::atoi( e_seam ) > 0 ) || s2_kd_seam_gate == 1 ) && NG >= ( e_seam_ng ? std::atoi( e_seam_ng ) : 6 ) && N >= 2;
        for ( int c = 0; c < ( seamx ? 0 : ncol ); ++c )
            rounds.push_back( -100 - c ); // colour round c
        for ( int d = 0; d < ( ( fast || coloured || dglob ) ? 0 : 10 ); ++d )
            for ( int sx = 0; sx < nlat; ++sx )
                for ( int sy = 0; sy < nlat; ++sy )
                    for ( int sr = 0; sr < nrad; ++sr )
                    {
                        int loc = -1;
                        for ( const auto& [sinfo, tup] : dom.subdomains() )
                            if ( sinfo.diamond_id() == d && sinfo.subdomain_x() == sx && sinfo.subdomain_y() == sy &&
                                 sinfo.subdomain_r() == sr )
                                loc = std::get< 0 >( tup );
                        rounds.push_back( loc );
                    }
        int kd_skipped = 0;
        // (search2 CLEAN-S s8) S2_KDX: exact, cheaper probing (kd_fast 3 only).
        //  1 = readout without the divergence: the probed nodes of one probe have disjoint velocity supports, so
        //      (B D^-1 G e)_i = sum_{j in supp(i)} (G e)_j^2 D^-1_j (B = G^T). Summed per subdomain over the local closed
        //      coarse hexagon (fine triangle distance <= 2, |dr| <= 2) with the subdomain multiplicity of the pair (i, j)
        //      divided out, accumulated over the round and made complete by ONE additive exchange per round.
        //  2 = 1 + lateral colouring (gx + 3 gy) mod 7 (perfect distance-3 code of the triangular lattice, wedge
        //      diagonal (1,-1)): 21 instead of 27 probes per round.   3 = old readout (G, D^-1, B) + 7-colouring.
        // S2_KDX_CHECK=1: also run the old probing (27 colours, G D^-1 B) and print the max relative difference.
        static const char* e_kdx  = terra::s20_env( "S2_KDX" );
        static const char* e_kdxc = terra::s20_env( "S2_KDX_CHECK" );
        const int  kdx_mode = ( e_kdx && dglob ) ? std::atoi( e_kdx ) : 0;
        const bool kdx_chk  = e_kdxc && std::atoi( e_kdxc ) > 0 && kdx_mode > 0;
        double     kdx_t[5] = { 0, 0, 0, 0, 0 }; // fill+count, e exchange+norm, G, readout (D^-1 B acc | ball), round exchange
        int        kdx_np   = 0;
        PVec       mcp, tsum;
        if ( kdx_mode == 1 || kdx_mode == 2 )
        {
            mcp        = PVec( "mono_kdx_m", dom, h_.ownership_mask[pl] );
            tsum       = PVec( "mono_kdx_t", dom, h_.ownership_mask[pl] );
            linalg::assign( mcp, ScalarType( 1 ) );
            Kokkos::fence();
            terra::communication::shell::send_recv_with_plan( plan, mcp.grid_data(), buf );
        }
        auto run_probes = [&]( const bool ballr, const bool seven, PVec& target ) {
            const auto dd  = target.grid_data();
            const int  nc  = seven ? 21 : 27;
            const auto vd  = v.grid_data();
            const auto idg = h_.inverse_diagonals[vl].grid_data();
            const int  Nv  = static_cast< int >( vd.extent( 1 ) ) - 1;
            const int  Nrv = static_cast< int >( vd.extent( 3 ) ) - 1;
            const auto mc  = ballr ? mcp.grid_data() : dd;
            const auto td  = ballr ? tsum.grid_data() : dd;
            for ( const int active : rounds )
            {
                const bool band = active != -2;
                if ( ballr )
                    linalg::assign( tsum, ScalarType( 0 ) );
                for ( int c = 0; c < nc; ++c )
                {
                    double t0 = MPI_Wtime();
                    Kokkos::parallel_for(
                        "mono_kd_fill", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                            const int  gx     = dglob ? sx_of( a ) * N + x : x;
                            const int  gy     = dglob ? sy_of( a ) * N + y : y;
                            const int  gr     = dglob ? sr_of( a ) * Nr + r : r;
                            const bool isband = dglob ? ( gx <= 1 || gx >= NG - 1 || gy <= 1 || gy >= NG - 1 )
                                                      : ( x <= 1 || x >= N - 1 || y <= 1 || y >= N - 1 ||
                                                          ( rband && ( ( r <= 1 && ( !fast || sr_of( a ) > 0 ) ) ||
                                                                       ( r >= Nr - 1 && ( !fast || sr_of( a ) < nrad - 1 ) ) ) ) );
                            const int  cc     = seven ? ( gx + 3 * gy ) % 7 + 7 * ( gr % 3 ) : gx % 3 + 3 * ( gy % 3 ) + 9 * ( gr % 3 );
                            const bool act    = active <= -100 ? ( col_of( a ) == -100 - active ) : ( a == active );
                            ed( a, x, y, r )  = ( cc == c && ( band ? ( act && isband ) : !isband ) ) ? ScalarType( 1 ) : ScalarType( 0 );
                        } );
                    Kokkos::fence();
                    {
                        // agent GC: skip probes without any active node on any rank (seam rounds on coarse levels, residues
                        // that do not occur in the 2-node seam bands); the result is unchanged
                        double nact = 0;
                        Kokkos::parallel_reduce(
                            "mono_kd_cnt_act", policy,
                            KOKKOS_LAMBDA( int a, int x, int y, int r, double& s ) { s += double( ed( a, x, y, r ) ); }, nact );
                        MPI_Allreduce( MPI_IN_PLACE, &nact, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                        if ( nact == 0 )
                        {
                            ++kd_skipped;
                            kdx_t[0] += MPI_Wtime() - t0;
                            continue;
                        }
                    }
                    ++kdx_np;
                    double t1 = MPI_Wtime();
                    kdx_t[0] += t1 - t0;
                    if ( band )
                        terra::communication::shell::send_recv_with_plan( plan, ed, buf );
                    if ( band && dglob ) // several copies inside the active diamond may have contributed
                    {
                        Kokkos::parallel_for(
                            "mono_kd_norm", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                                ed( a, x, y, r ) = double( ed( a, x, y, r ) ) > 0.5 ? ScalarType( 1 ) : ScalarType( 0 );
                            } );
                        Kokkos::fence();
                    }
                    t0 = MPI_Wtime();
                    kdx_t[1] += t0 - t1;
                    linalg::apply( G_of( vl ), e, v );
                    Kokkos::fence();
                    t1 = MPI_Wtime();
                    kdx_t[2] += t1 - t0;
                    if ( ballr )
                    {
                        Kokkos::parallel_for(
                            "mono_kdx_ball", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                                if ( double( ed( a, x, y, r ) ) < 0.5 )
                                    return;
                                const bool   rface = ( r == 0 && sr_of( a ) > 0 ) || ( r == Nr && sr_of( a ) < nrad - 1 );
                                const double mlat  = double( mc( a, x, y, r ) ) / ( rface ? 2.0 : 1.0 );
                                const bool   xf = x == 0 || x == N, yf = y == 0 || y == N;
                                double       s  = 0;
                                for ( int dx = -2; dx <= 2; ++dx )
                                    for ( int dy = -2; dy <= 2; ++dy )
                                    {
                                        const int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy, as = dx + dy < 0 ? -dx - dy : dx + dy;
                                        if ( adx + ady + as > 4 )
                                            continue;
                                        const int X = 2 * x + dx, Y = 2 * y + dy;
                                        if ( X < 0 || X > Nv || Y < 0 || Y > Nv )
                                            continue;
                                        const double Lm = ( dx == 0 && dy == 0 ) ? mlat
                                                                                 : ( ( dx == 0 && xf ) ? 2.0 : 1.0 ) * ( ( dy == 0 && yf ) ? 2.0 : 1.0 );
                                        for ( int dr = -2; dr <= 2; ++dr )
                                        {
                                            const int R = 2 * r + dr;
                                            if ( R < 0 || R > Nrv )
                                                continue;
                                            double q = 0;
                                            for ( int k = 0; k < 3; ++k )
                                            {
                                                const double g = double( vd( a, X, Y, R, k ) );
                                                q += g * g * double( idg( a, X, Y, R, k ) );
                                            }
                                            s += q / ( Lm * ( ( dr == 0 && rface ) ? 2.0 : 1.0 ) );
                                        }
                                    }
                                td( a, x, y, r ) = ScalarType( double( td( a, x, y, r ) ) + s );
                            } );
                    }
                    else
                    {
                        linalg::scale_in_place( v, h_.inverse_diagonals[vl] );
                        linalg::apply( B_of( vl ), v, out );
                        Kokkos::parallel_for(
                            "mono_kd_acc", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                                const int  gx     = dglob ? sx_of( a ) * N + x : x;
                                const int  gy     = dglob ? sy_of( a ) * N + y : y;
                                const int  gr     = dglob ? sr_of( a ) * Nr + r : r;
                                const bool isband = dglob ? ( gx <= 1 || gx >= NG - 1 || gy <= 1 || gy >= NG - 1 )
                                                          : ( x <= 1 || x >= N - 1 || y <= 1 || y >= N - 1 ||
                                                              ( rband && ( ( r <= 1 && ( !fast || sr_of( a ) > 0 ) ) ||
                                                                           ( r >= Nr - 1 && ( !fast || sr_of( a ) < nrad - 1 ) ) ) ) );
                                const int  cc     = seven ? ( gx + 3 * gy ) % 7 + 7 * ( gr % 3 ) : gx % 3 + 3 * ( gy % 3 ) + 9 * ( gr % 3 );
                                const bool act    = active <= -100 ? ( col_of( a ) == -100 - active ) : ( a == active );
                                if ( cc == c && ( band ? ( act && isband ) : !isband ) )
                                    dd( a, x, y, r ) = od( a, x, y, r );
                            } );
                    }
                    Kokkos::fence();
                    kdx_t[3] += MPI_Wtime() - t1;
                }
                if ( ballr )
                {
                    const double t0 = MPI_Wtime();
                    terra::communication::shell::send_recv_with_plan( plan, td, buf );
                    Kokkos::parallel_for(
                        "mono_kdx_acc", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                            const int  gx     = sx_of( a ) * N + x;
                            const int  gy     = sy_of( a ) * N + y;
                            const bool isband = gx <= 1 || gx >= NG - 1 || gy <= 1 || gy >= NG - 1;
                            const bool act    = active <= -100 ? ( col_of( a ) == -100 - active ) : ( a == active );
                            if ( band ? ( act && isband ) : !isband )
                                dd( a, x, y, r ) = td( a, x, y, r );
                        } );
                    Kokkos::fence();
                    kdx_t[4] += MPI_Wtime() - t0;
                }
            }
        };
        if ( kdx_chk )
        {
            // reference: the old probing (27 colours, readout through D^-1 and B) into dref
            PVec   dref( "mono_kdx_ref", dom, h_.ownership_mask[pl] );
            linalg::assign( dref, ScalarType( 0 ) );
            Kokkos::fence();
            const double tr0 = MPI_Wtime();
            run_probes( false, false, dref );
            const double tref = MPI_Wtime() - tr0;
            const int    skr  = kd_skipped;
            for ( auto& t : kdx_t )
                t = 0;
            kdx_np     = 0;
            kd_skipped = 0;
            static const char* e_skipc = terra::s20_env( "S2_KDX_SKIP" );
            if constexpr ( requires( GradientT& g ) { g.set_skip_zero_tiles( true ); } )
                G_of( vl ).set_skip_zero_tiles( e_skipc && std::atoi( e_skipc ) > 0 );
            const double tn0 = MPI_Wtime();
            run_probes( kdx_mode != 3, kdx_mode >= 2, dg );
            if constexpr ( requires( GradientT& g ) { g.set_skip_zero_tiles( false ); } )
                G_of( vl ).set_skip_zero_tiles( false );
            const double tnew = MPI_Wtime() - tn0;
            const auto   rd   = dref.grid_data();
            double       mx = 0, mxa = 0, nz = 0;
            Kokkos::parallel_reduce(
                "mono_kdx_cmp", policy,
                KOKKOS_LAMBDA( int a, int x, int y, int r, double& m ) {
                    const double ref = double( rd( a, x, y, r ) ), nw = double( dd( a, x, y, r ) );
                    const double d   = Kokkos::abs( nw - ref ) / ( Kokkos::abs( ref ) > 0 ? Kokkos::abs( ref ) : 1.0 );
                    if ( d > m )
                        m = d;
                },
                Kokkos::Max< double >( mx ) );
            Kokkos::parallel_reduce(
                "mono_kdx_cmpa", policy,
                KOKKOS_LAMBDA( int a, int x, int y, int r, double& m ) {
                    const double d = Kokkos::abs( double( rd( a, x, y, r ) ) );
                    if ( d > m )
                        m = d;
                },
                Kokkos::Max< double >( mxa ) );
            Kokkos::parallel_reduce(
                "mono_kdx_cmpz", policy,
                KOKKOS_LAMBDA( int a, int x, int y, int r, double& m ) {
                    if ( Kokkos::abs( double( dd( a, x, y, r ) ) - double( rd( a, x, y, r ) ) ) > 1e-5 * Kokkos::abs( double( rd( a, x, y, r ) ) ) )
                        m += 1;
                },
                nz );
            double red3[3] = { mx, mxa, nz };
            MPI_Allreduce( MPI_IN_PLACE, red3, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, red3 + 2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            util::logroot << "S2_KDX check vl " << vl << ": mode " << kdx_mode << " max rel diff vs probed " << red3[0] << ", entries > 1e-5 rel "
                          << red3[2] << ", max |ref| " << red3[1] << "; time ref " << tref << " s (" << skr << " skipped), new " << tnew << " s"
                          << std::endl;
        }
        else
        {
            // (search2 s10) S2_KDX_SKIP=1: probe G applies skip tiles whose coarse probe values are all zero (exact;
            // the seam rounds touch only a thin band). Default off.
            static const char* e_skip = terra::s20_env( "S2_KDX_SKIP" );
            const bool         kskip  = e_skip && std::atoi( e_skip ) > 0;
            if constexpr ( requires( GradientT& g ) { g.set_skip_zero_tiles( true ); } )
                G_of( vl ).set_skip_zero_tiles( kskip );
            run_probes( kdx_mode == 1 || kdx_mode == 2, kdx_mode >= 2, dg );
            if constexpr ( requires( GradientT& g ) { g.set_skip_zero_tiles( false ); } )
                G_of( vl ).set_skip_zero_tiles( false );
        }
        util::logroot << "S2_KDX vl " << vl << ": mode " << kdx_mode << ", " << kdx_np << " probes; fill+count " << kdx_t[0] << " s, e exchange "
                      << kdx_t[1] << " s, G " << kdx_t[2] << " s, readout " << kdx_t[3] << " s, round exchange " << kdx_t[4] << " s" << std::endl;
        // ratio rho = diag^-1 / M^-1, its global geometric mean gm, and the final preconditioner
        const auto md = L.inv_mass.grid_data();
        if ( seamx )
        {
            PVec       cnt( "mono_kd_cnt", dom, h_.ownership_mask[pl] );
            const auto cd = cnt.grid_data();
            Kokkos::parallel_for(
                "mono_kd_seam", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                    const int  gx     = sx_of( a ) * N + x;
                    const int  gy     = sy_of( a ) * N + y;
                    const bool isband = gx <= 1 || gx >= NG - 1 || gy <= 1 || gy >= NG - 1;
                    cd( a, x, y, r )  = 1;
                    if ( !isband )
                        return;
                    const int gxc = gx < 2 ? 2 : ( gx > NG - 2 ? NG - 2 : gx );
                    const int gyc = gy < 2 ? 2 : ( gy > NG - 2 ? NG - 2 : gy );
                    int       xc  = gxc - sx_of( a ) * N;
                    int       yc  = gyc - sy_of( a ) * N;
                    xc            = xc < 0 ? 0 : ( xc > N ? N : xc );
                    yc            = yc < 0 ? 0 : ( yc > N ? N : yc );
                    const double m = md( a, x, y, r );
                    dd( a, x, y, r ) = m > 0 ? dd( a, xc, yc, r ) * md( a, xc, yc, r ) / m : 0;
                } );
            Kokkos::fence();
            terra::communication::shell::send_recv_with_plan( plan, dd, buf );
            terra::communication::shell::send_recv_with_plan( plan, cd, buf );
            Kokkos::parallel_for(
                "mono_kd_savg", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) { dd( a, x, y, r ) /= cd( a, x, y, r ); } );
            Kokkos::fence();
        }
        if ( fast )
        {
            // band nodes: rho of the nearest interior node (x, y in [2, N-2], r in [2, Nr-2] if banded), i.e.
            // d = d(c) m(c) / m; then the copies of shared nodes are averaged (sum over copies / number of copies).
            PVec cnt( "mono_kd_cnt", dom, h_.ownership_mask[pl] );
            const auto cd = cnt.grid_data();
            Kokkos::parallel_for(
                "mono_kd_band", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                    // global CMB / surface faces are probed exactly (not shared radially); only internal faces are band
                    const bool rlo    = rband && r <= 1 && sr_of( a ) > 0;
                    const bool rhi    = rband && r >= Nr - 1 && sr_of( a ) < nrad - 1;
                    const bool isband = x <= 1 || x >= N - 1 || y <= 1 || y >= N - 1 || rlo || rhi;
                    cd( a, x, y, r ) = 1;
                    if ( !isband )
                        return;
                    const int xc = x < 2 ? 2 : ( x > N - 2 ? N - 2 : x );
                    const int yc = y < 2 ? 2 : ( y > N - 2 ? N - 2 : y );
                    const int rc = rlo ? 2 : ( rhi ? Nr - 2 : r );
                    const double m = md( a, x, y, r );
                    dd( a, x, y, r ) = m > 0 ? dd( a, xc, yc, rc ) * md( a, xc, yc, rc ) / m : 0;
                } );
            Kokkos::fence();
            terra::communication::shell::send_recv_with_plan( plan, dd, buf );
            terra::communication::shell::send_recv_with_plan( plan, cd, buf );
            Kokkos::parallel_for(
                "mono_kd_avg", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) { dd( a, x, y, r ) /= cd( a, x, y, r ); } );
            Kokkos::fence();
        }
        double     slog = 0, cnt = 0, nbad = 0;
        Kokkos::parallel_reduce(
            "mono_kd_gm1", policy,
            KOKKOS_LAMBDA( int a, int x, int y, int r, double& sl ) {
                const double d = dd( a, x, y, r ), m = md( a, x, y, r );
                if ( d > 0 && m > 0 )
                    sl += Kokkos::log( 1.0 / ( d * m ) );
            },
            slog );
        Kokkos::parallel_reduce(
            "mono_kd_gm2", policy,
            KOKKOS_LAMBDA( int a, int x, int y, int r, double& cn ) {
                if ( dd( a, x, y, r ) > 0 && md( a, x, y, r ) > 0 )
                    cn += 1;
            },
            cnt );
        nbad = static_cast< double >( dd.extent( 0 ) * dd.extent( 1 ) * dd.extent( 2 ) * dd.extent( 3 ) ) - cnt;
        double red[3] = { slog, cnt, nbad };
        MPI_Allreduce( MPI_IN_PLACE, red, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        const double gm = std::exp( red[0] / std::max( red[1], 1.0 ) );
        const double th = ( theta_lv_on_ && vl - 1 < static_cast< int >( s_.kd_theta_levels.size() ) && s_.kd_theta_levels[vl - 1] >= 0 )
                              ? s_.kd_theta_levels[vl - 1]
                              : s_.kd_theta;
        const int    nl = s_.kd_layers;
        const auto   kd = L.kd_inv.grid_data();
        Kokkos::parallel_for(
            "mono_kd_inv", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                const double d = dd( a, x, y, r ), m = md( a, x, y, r );
                double       rho = ( d > 0 && m > 0 ) ? 1.0 / ( d * m ) / gm : 1.0;
                const int rg = sr_of( a ) * Nr + r;
                if ( nl > 0 && rg >= nl && rg <= NrG - nl )
                    rho = 1.0;
                kd( a, x, y, r ) = static_cast< ScalarType >( m * Kokkos::pow( rho, th ) );
            } );
        Kokkos::fence();
        // statistics of rho / gm per radial layer class: bottom (r = 0), r = 1, interior, r = Nr - 1, top (r = Nr)
        double st[15];
        for ( int cls = 0; cls < 5; ++cls )
        {
            double mn = 1e300, mx = 0, sm = 0, nn = 0;
            const auto cls_of = [=] KOKKOS_FUNCTION( int a, int r ) {
                const int rg = sr_of( a ) * Nr + r;
                return rg == 0 ? 0 : ( rg == 1 ? 1 : ( rg == NrG ? 4 : ( rg == NrG - 1 ? 3 : 2 ) ) );
            };
            Kokkos::parallel_reduce(
                "mono_kd_st1", policy,
                KOKKOS_LAMBDA( int a, int x, int y, int r, double& v ) {
                    const double d = dd( a, x, y, r ), m = md( a, x, y, r );
                    if ( cls_of( a, r ) == cls && d > 0 && m > 0 && 1.0 / ( d * m ) / gm < v )
                        v = 1.0 / ( d * m ) / gm;
                },
                Kokkos::Min< double >( mn ) );
            Kokkos::parallel_reduce(
                "mono_kd_st2", policy,
                KOKKOS_LAMBDA( int a, int x, int y, int r, double& v ) {
                    const double d = dd( a, x, y, r ), m = md( a, x, y, r );
                    if ( cls_of( a, r ) == cls && d > 0 && m > 0 && 1.0 / ( d * m ) / gm > v )
                        v = 1.0 / ( d * m ) / gm;
                },
                Kokkos::Max< double >( mx ) );
            Kokkos::parallel_reduce(
                "mono_kd_st3", policy,
                KOKKOS_LAMBDA( int a, int x, int y, int r, double& v ) {
                    const double d = dd( a, x, y, r ), m = md( a, x, y, r );
                    if ( cls_of( a, r ) == cls && d > 0 && m > 0 )
                        v += Kokkos::log( 1.0 / ( d * m ) / gm );
                },
                sm );
            Kokkos::parallel_reduce(
                "mono_kd_st4", policy,
                KOKKOS_LAMBDA( int a, int x, int y, int r, double& v ) {
                    if ( cls_of( a, r ) == cls && dd( a, x, y, r ) > 0 && md( a, x, y, r ) > 0 )
                        v += 1;
                },
                nn );
            MPI_Allreduce( MPI_IN_PLACE, &mn, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, &mx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            double sn[2] = { sm, nn };
            MPI_Allreduce( MPI_IN_PLACE, sn, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            st[3 * cls] = mn; st[3 * cls + 1] = std::exp( sn[0] / std::max( sn[1], 1.0 ) ); st[3 * cls + 2] = mx;
        }
        // search2 CLEAN-S s16 (diagnostic, default off): S2_KD_DEPTH=1 prints the geometric mean of the normalised ratio
        // diag(K_D)^-1 / M^-1 per radial bin (8 bins, CMB first)
        static const bool s2_kd_depth = terra::s20_env( "S2_KD_DEPTH" ) && std::atoi( terra::s20_env( "S2_KD_DEPTH" ) ) > 0;
        if ( s2_kd_depth )
        {
            const int nb = 8;
            Kokkos::View< double* > bs( "s2_kdd_s", 2 * nb );
            Kokkos::parallel_for(
                "s2_kd_depth", policy, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                    const double d = dd( a, x, y, r ), m = md( a, x, y, r );
                    if ( d > 0 && m > 0 )
                    {
                        const int rg = sr_of( a ) * Nr + r;
                        const int b  = Kokkos::min( nb - 1, rg * nb / ( NrG + 1 ) );
                        Kokkos::atomic_add( &bs( b ), Kokkos::log( 1.0 / ( d * m ) / gm ) );
                        Kokkos::atomic_add( &bs( nb + b ), 1.0 );
                    }
                } );
            auto hb = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bs );
            std::vector< double > hv( hb.data(), hb.data() + 2 * nb );
            MPI_Allreduce( MPI_IN_PLACE, hv.data(), 2 * nb, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            util::logroot << "S2_KD_DEPTH vl " << vl << " ratio/gm per depth bin (CMB->surface):";
            for ( int b = 0; b < nb; ++b )
                util::logroot << " " << std::exp( hv[b] / std::max( hv[nb + b], 1.0 ) );
            util::logroot << std::endl;
        }
        timer.stop();
        util::logroot << "mono kd vl " << vl << ": diag(B D^-1 G) by " << kdx_np << " probes (" << kd_skipped << " empty skipped)"
                      << ( coloured ? " (" + std::to_string( ncol ) + " subdomain colours)"
                                     : ( dglob ? " (" + std::to_string( ncol ) + " diamond colours, diamond-global)" : std::string() ) ) << ", setup "
                      << MPI_Wtime() - t_kd0 << " s, " << red[2]
                      << " non-positive entries; ratio diag^-1 / M^-1 geometric mean " << gm
                      << "; normalised min/gmean/max: CMB " << st[0] << "/" << st[1] << "/" << st[2] << ", CMB+1 " << st[3] << "/"
                      << st[4] << "/" << st[5] << ", interior " << st[6] << "/" << st[7] << "/" << st[8] << ", surface-1 "
                      << st[9] << "/" << st[10] << "/" << st[11] << ", surface " << st[12] << "/" << st[13] << "/" << st[14]
                      << "; theta " << th << ", layers " << nl << std::endl;
        // lambda_max(P S~) for P = kd_inv and P = M^-1 (15 power its from the same consistent random start);
        // agent HB: only needed for kd_lambda < 0 (skipped with kd_fast otherwise)
        // search2 CLEAN-R (cr2): S2_KD_EST_LEVELS n: estimate only on the n finest velocity levels (ratio 1 below);
        // S2_KD_POWER_ITS k: power iterations per estimate (default 15)
        const char* e_kel = terra::s20_env( "S2_KD_EST_LEVELS" );
        const char* e_kpi = terra::s20_env( "S2_KD_POWER_ITS" );
        const bool  kd_est_level0 = !e_kel || vl > h_.velocity_level - std::atoi( e_kel );
        // search2 CLEAN-S s16 (diagnostic, default off): S2_KD_DIAG=k estimates on every level with k power its and prints
        // lk, lm, the per-depth-bin share of the top eigenvector; the bound only changes on levels estimated without it
        static const int s2_kd_diag = terra::s20_env( "S2_KD_DIAG" ) ? std::atoi( terra::s20_env( "S2_KD_DIAG" ) ) : 0;
        const bool  kd_est_level = kd_est_level0 || s2_kd_diag > 0;
        const int   kd_pits      = ( s2_kd_diag > 0 && !kd_est_level0 ) || ( s2_kd_diag > 0 ) ? s2_kd_diag : ( e_kpi ? std::atoi( e_kpi ) : 15 );
        if ( kd_est_level && !( ( hs_kd_fast_override >= 0 ? hs_kd_fast_override : s_.kd_fast ) > 0 && s_.kd_lambda >= 0 ) )
        {
            PVec e1( "mono_kd_e1", dom, h_.ownership_mask[pl] ), e2( "mono_kd_e2", dom, h_.ownership_mask[pl] );
            const auto est = [&]( const PVec& pre ) {
                linalg::randomize( v );
                linalg::apply( B_of( vl ), v, e1 );
                double nv = std::sqrt( linalg::dot( e1, e1 ) ), lam = 0;
                for ( int i = 0; i < kd_pits && nv > 0; ++i )
                {
                    lincomb_( e1, { 1.0 / nv }, { e1 } );
                    linalg::apply( G_of( vl ), e1, L.c_g );
                    smooth_from_zero( vl, L.c_y, L.c_g );
                    linalg::apply( B_of( vl ), L.c_y, e2 ); // S~ v
                    const double sv = linalg::dot( e2, e1 );
                    linalg::assign( e1, e2 );                 // s = S~ v
                    linalg::scale_in_place( e2, pre );        // w = P S~ v
                    lam = sv != 0 ? linalg::dot( e1, e2 ) / sv : 0;
                    linalg::assign( e1, e2 );
                    nv = std::sqrt( linalg::dot( e1, e1 ) );
                }
                return lam;
            };
            const double lk = est( L.kd_inv );
            if ( s2_kd_diag > 0 )
            {
                const int nb = 8;
                const auto ev = e1.grid_data();
                const auto pol2 = policy;
                Kokkos::View< double* > bs( "s2_kde_s", nb );
                Kokkos::parallel_for(
                    "s2_kd_evec", pol2, KOKKOS_LAMBDA( int a, int x, int y, int r ) {
                        const int rg = sr_of( a ) * Nr + r;
                        const int b  = Kokkos::min( nb - 1, rg * nb / ( NrG + 1 ) );
                        Kokkos::atomic_add( &bs( b ), static_cast< double >( ev( a, x, y, r ) ) * ev( a, x, y, r ) );
                    } );
                auto hb = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bs );
                std::vector< double > hv( hb.data(), hb.data() + nb );
                MPI_Allreduce( MPI_IN_PLACE, hv.data(), nb, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                double tot = 0;
                for ( double q : hv ) tot += q;
                util::logroot << "S2_KD_DIAG vl " << vl << " top kd-eigvec energy share per depth bin:";
                for ( int b = 0; b < nb; ++b ) util::logroot << " " << hv[b] / std::max( tot, 1e-300 );
                util::logroot << std::endl;
            }
            const double lm = est( L.inv_mass );
            if ( kd_est_level0 || s2_kd_diag <= 0 )
            {
                L.kd_lscale    = lm > 0 ? lk / lm : 1.0;
                L.kd_estimated = true;
            }
            util::logroot << "mono kd vl " << vl << ": lambda_max(P S~) estimate kd " << lk << ", mass " << lm << ", ratio "
                          << L.kd_lscale << std::endl;
        }
        L.kd_ok = true;
    }

    /// Pressure step: dp ~ S~^-1 ( B u - g ) by Chebyshev steps (preconditioner M^-1), p += dp, u -= A_hat^-1 G dp.
    void pressure_step( const int vl, VVec& u, PVec& p, const PVec& g )
    {
        auto&        L     = levels_[vl];
        double lmax = s_.pressure_lambda_max;
        {
            // search2 CLEAN-H ch4: S2_PLAM_C=f multiplies the pressure bound on all levels below the finest (f = 2 halves
            // the pressure step there); default off
            static const double plc = terra::s20_env( "S2_PLAM_C" ) ? std::atof( terra::s20_env( "S2_PLAM_C" ) ) : 0.0;
            const double plcl = vl < h_.velocity_level ? s2_depth_value( "S2_PLAM_CL", h_.velocity_level - vl - 1 ) : 0.0;
            if ( plcl > 0 )
                lmax *= plcl;
            else if ( plc > 0 && vl < h_.velocity_level )
                lmax *= plc;
        }
        if ( vl - 1 < static_cast< int >( s_.pressure_lambda_levels.size() ) && s_.pressure_lambda_levels[vl - 1] > 0 &&
             robust_active() )
            lmax = s_.pressure_lambda_levels[vl - 1];
        if ( s_.plam_est > 0 && vl >= s_.plam_est_min_level && robust_active() )
        {
            if ( L.p_est < 0 )
                L.p_est = estimate_p( vl );
            lmax = s_.plam_est_floor ? std::max( lmax, s_.plam_est * L.p_est ) : s_.plam_est * L.p_est;
        }
        if ( hs_plam_lz_ != 0 && vl >= hs_plam_lz_min_ && vl <= hs_plam_lz_max_ )
        {
            if ( L.p_est < 0 )
            {
                // (agent HS) lambda_max(M^-1 S~) by Lanczos (gc_work_ vectors; no level work vectors touched)
                auto&  w = gc_work_( vl );
                double a0, b0, c0;
                hs_lanczos_(
                    vl, hs_plam_lz_its_,
                    [&]( PVec& out, const PVec& in ) {
                        linalg::apply( G_of( vl ), in, w.r );
                        smooth_from_zero( vl, w.x, w.r );
                        linalg::apply( B_of( vl ), w.x, out );
                    },
                    a0, b0, c0 );
                L.p_est = b0;
                util::logroot << "HS pressure bound vl " << vl << ": Lanczos lambda(M^-1 S~) [" << a0 << ", " << b0
                              << "], bound " << std::abs( hs_plam_lz_ ) * b0 << ( hs_plam_lz_ < 0 ? " (safeguard: max with fixed " : " (fixed " )
                              << lmax << ")" << std::endl;
            }
            // f > 0: bound = f x lambda_max; f < 0 (safeguard): only raise the fixed bound to |f| x lambda_max
            lmax = hs_plam_lz_ > 0 ? hs_plam_lz_ * L.p_est : std::max( lmax, -hs_plam_lz_ * L.p_est );
        }
        const bool use_fp = vl == h_.velocity_level && fine_prec_ &&
                            ( fine_sweeps_ == 0 || ( fine_sweeps_ == 1 && in_pre_ ) || ( fine_sweeps_ == 2 && !in_pre_ ) );
        const bool use_cb = !use_fp && s_.cb_max_level > 0 && vl <= s_.cb_max_level && vl >= s_.cb_min_level;
        const bool use_kd = !use_fp && !use_cb && vl >= s_.kd_min_level && vl <= s_.kd_max_level && robust_active();
        if ( use_kd )
        {
            build_kd( vl );
            if ( s_.kd_lambda > 0 )
                lmax = s_.kd_lambda;
            else if ( s_.kd_lambda < 0 ) // (GC) kd_lambda_floor: only raise the fixed bound
            {
                // search2 CLEAN-R r4 (default off): S2_KD_FLOOR_EST / S2_KD_FLOOR_UNEST = floor scale on levels with /
                // without an estimated ratio (default floor_s); S2_KD_FLOOR_MARGIN m > 0: on estimated levels the floor
                // is taken only if ratio < floor - m (an estimate close to the floor is trusted as it is)
                static const char* e_fe = terra::s20_env( "S2_KD_FLOOR_EST" );
                static const char* e_fu = terra::s20_env( "S2_KD_FLOOR_UNEST" );
                static const char* e_fm = terra::s20_env( "S2_KD_FLOOR_MARGIN" );
                const double fl = s2_floor_override > 0 ? s2_floor_override : L.kd_estimated ? ( e_fe ? std::atof( e_fe ) : s_.kd_lambda_floor_s )
                                                 : ( e_fu ? std::atof( e_fu ) : s_.kd_lambda_floor_s );
                const double rr = -s_.kd_lambda * L.kd_lscale;
                const double fm = e_fm ? std::atof( e_fm ) : 0.0;
                const bool   take = s2_floor_override > 0 || !( L.kd_estimated && fm > 0 && rr >= fl - fm );
                lmax *= s_.kd_lambda_floor ? ( take ? std::max( fl, rr ) : rr ) : rr;
            }
        }
        {
            static const bool s2pb = terra::s20_env( "S2_KD_DIAG" ) != nullptr;
            static std::vector< int > s2pb_done( 64, 0 );
            if ( s2pb && vl < 64 && s2pb_done[vl] < 2 )
            {
                ++s2pb_done[vl];
                util::logroot << "S2_KD_DIAG vl " << vl << " pressure bound used " << lmax << " kd " << use_kd << " fp " << use_fp
                              << " cb " << use_cb << " lscale " << L.kd_lscale << " est " << L.kd_estimated << std::endl;
            }
        }
        const auto precond = [&]( PVec& out, const PVec& in ) {
            if ( use_fp )
            {
                util::Timer t( "mono_fine_bfbt" );
                fine_prec_( out, in );
            }
            else if ( use_cb )
            {
                util::Timer t( "mono_coarse_bfbt" );
                cb_apply( vl, out, in );
            }
            else if ( use_kd )
            {
                linalg::assign( out, in );
                linalg::scale_in_place( out, L.kd_inv );
            }
            else if ( s_.kmg > 0 && vl >= s_.kmg_min_level )
            {
                util::Timer t( "mono_kvcycle" );
                linalg::assign( L.kv_b, in );
                k_vcycle( vl, L.kv_x, L.kv_b );
                linalg::assign( out, L.kv_x );
            }
            else
            {
                linalg::assign( out, in );
                linalg::scale_in_place( out, L.inv_mass );
            }
        };
        linalg::apply( B_of( vl ), u, L.c_r );
        lincomb_( L.c_r, { 1.0, -1.0 }, { L.c_r, g } ); // r = B u - g
        const bool do_log = L.n_calls < s_.log_calls;
        ++L.n_calls;
        if ( s_.exact_its > 0 && vl >= s_.exact_min_level && vl <= s_.exact_max_level )
        {
            // PCG on S~ x = r (S~ symmetric: the smoother from zero is a fixed symmetric polynomial), mass preconditioner.
            util::Timer t( "mono_exact_pressure" );
            linalg::assign( L.c_x, ScalarType( 0 ) );
            // residual, projected onto the range of S~ (Euclidean mean-free; constants are its kernel)
            const double rmean = linalg::dot( L.c_r, L.ones ) / linalg::dot( L.ones, L.ones );
            const double rn_in = std::sqrt( linalg::dot( L.c_r, L.c_r ) );
            lincomb_( L.c_t, { 1.0, -rmean }, { L.c_r, L.ones } );
            const double rn0 = std::sqrt( linalg::dot( L.c_t, L.c_t ) );
            precond( L.c_z, L.c_t );
            linalg::assign( L.c_d, L.c_z );
            double       rz  = linalg::dot( L.c_t, L.c_z );
            const double rz0 = rz;
            int          it  = 0;
            for ( ; it < s_.exact_its && rz > 0; ++it )
            {
                linalg::apply( G_of( vl ), L.c_d, L.c_g );
                smooth_from_zero( vl, L.c_y, L.c_g );
                linalg::apply( B_of( vl ), L.c_y, L.c_q );
                const double dq = linalg::dot( L.c_d, L.c_q );
                if ( !( dq > 0 ) )
                    break;
                const double alpha = rz / dq;
                lincomb_( L.c_x, { 1.0, alpha }, { L.c_x, L.c_d } );
                lincomb_( L.c_t, { 1.0, -alpha }, { L.c_t, L.c_q } );
                precond( L.c_z, L.c_t );
                const double rz_new = linalg::dot( L.c_t, L.c_z );
                if ( rz_new < s_.exact_rtol * s_.exact_rtol * rz0 )
                {
                    rz = rz_new;
                    ++it;
                    break;
                }
                lincomb_( L.c_d, { 1.0, rz_new / rz }, { L.c_z, L.c_d } );
                rz = rz_new;
            }
            if ( do_log )
                util::logroot << "mono exact pressure vl " << vl << ( in_pre_ ? " pre" : " post" ) << ": " << it
                              << " PCG its, M-norm reduction " << std::sqrt( rz / rz0 ) << ", 2-norm reduction "
                              << std::sqrt( linalg::dot( L.c_t, L.c_t ) ) / rn0 << ", mean part of r "
                              << std::abs( rmean ) * std::sqrt( linalg::dot( L.ones, L.ones ) ) / rn_in << std::endl;
            lincomb_( L.c_x, { s_.exact_omega }, { L.c_x } );
            linalg::apply( G_of( vl ), L.c_x, L.c_g );
            smooth_from_zero( vl, L.c_y, L.c_g );
            lincomb_( p, { 1.0, 1.0 }, { p, L.c_x } );
            lincomb_( u, { 1.0, -1.0 }, { u, L.c_y } );
            return;
        }
        if ( s_.kmg_fixed > 0 && vl >= s_.kmg_min_level && !( s_.exact_its > 0 && vl >= s_.exact_min_level && vl <= s_.exact_max_level ) )
        {
            util::Timer t( "mono_kfixed" );
            // x = n stationary V-cycles on K x = r from zero
            linalg::assign( L.c_x, ScalarType( 0 ) );
            linalg::assign( L.c_t, L.c_r );
            for ( int i = 0; i < s_.kmg_fixed; ++i )
            {
                if ( i > 0 )
                {
                    k_apply( vl, L.c_t, L.c_x );
                    lincomb_( L.c_t, { 1.0, -1.0 }, { L.c_r, L.c_t } );
                }
                linalg::assign( L.kv_b, L.c_t );
                k_vcycle( vl, L.kv_x, L.kv_b );
                lincomb_( L.c_x, { 1.0, 1.0 }, { L.c_x, L.kv_x } );
            }
            double w = s_.kmg_omega;
            if ( w <= 0 )
            {
                // 1-D energy fit on S~: w = (r, x) / (x, S~ x), times |kmg_omega|
                linalg::apply( G_of( vl ), L.c_x, L.c_g );
                smooth_from_zero( vl, L.c_y, L.c_g );
                linalg::apply( B_of( vl ), L.c_y, L.c_t );
                const double xs = linalg::dot( L.c_x, L.c_t );
                w = ( xs > 0 ? linalg::dot( L.c_r, L.c_x ) / xs : 0 ) * ( w < 0 ? -w : 1.0 );
                if ( do_log )
                    util::logroot << "mono kfixed vl " << vl << " fitted omega " << w << std::endl;
                lincomb_( p, { 1.0, w }, { p, L.c_x } );
                lincomb_( u, { 1.0, -w }, { u, L.c_y } );
                return;
            }
            lincomb_( L.c_x, { w }, { L.c_x } );
            linalg::apply( G_of( vl ), L.c_x, L.c_g );
            smooth_from_zero( vl, L.c_y, L.c_g );
            lincomb_( p, { 1.0, 1.0 }, { p, L.c_x } );
            lincomb_( u, { 1.0, -1.0 }, { u, L.c_y } );
            return;
        }
        if ( use_cb && s_.cb_fit > 0 )
        {
            util::Timer t( "mono_cb_fit" );
            precond( L.c_d, L.c_r );
            linalg::apply( G_of( vl ), L.c_d, L.c_g );
            smooth_from_zero( vl, L.c_y, L.c_g );
            linalg::apply( B_of( vl ), L.c_y, L.c_t ); // t = S~ P r
            const double dt = linalg::dot( L.c_d, L.c_t );
            double       w  = dt > 0 ? linalg::dot( L.c_r, L.c_d ) / dt : 0;
            if ( do_log )
                util::logroot << "mono cb fit vl " << vl << ( in_pre_ ? " pre" : " post" ) << ": omega " << w << std::endl;
            w *= s_.cb_damping;
            lincomb_( p, { 1.0, w }, { p, L.c_d } );
            lincomb_( u, { 1.0, -w }, { u, L.c_y } );
            return;
        }
        if ( s_.adaptive > 0 && vl >= s_.adaptive_min_level && !( use_fp && fine_lambda_ > 0 ) )
        {
            util::Timer t( "mono_adaptive_pressure" );
            precond( L.c_d, L.c_r );
            linalg::apply( G_of( vl ), L.c_d, L.c_g );
            smooth_from_zero( vl, L.c_y, L.c_g );
            linalg::apply( B_of( vl ), L.c_y, L.c_t ); // t = S~ P r
            double w = 0;
            if ( s_.adaptive == 1 )
            {
                const double tt = linalg::dot( L.c_t, L.c_t );
                w               = tt > 0 ? linalg::dot( L.c_r, L.c_t ) / tt : 0;
            }
            else
            {
                const double dt = linalg::dot( L.c_d, L.c_t );
                w               = dt > 0 ? linalg::dot( L.c_r, L.c_d ) / dt : 0;
            }
            if ( do_log )
                util::logroot << "mono adaptive pressure vl " << vl << ( in_pre_ ? " pre" : " post" ) << ": omega " << w
                              << " (fixed-bound step " << 1.0 / ( 0.5 * ( lmax + lmax / s_.pressure_chebyshev_ratio ) )
                              << ")" << std::endl;
            w *= s_.adaptive_damping;
            lincomb_( p, { 1.0, w }, { p, L.c_d } );
            lincomb_( u, { 1.0, -w }, { u, L.c_y } );
            return;
        }
        if ( use_fp )
        {
            if ( fine_lambda_ > 0 )
                lmax = fine_lambda_;
            else
            {
                if ( fine_est_needed_ )
                    estimate_fine( vl );
                lmax = fine_factor_ * fine_est_;
            }
        }
        double ratio = s_.pressure_chebyshev_ratio;
        if ( use_cb )
        {
            if ( L.cb_est < 0 )
                cb_estimate( vl );
            lmax  = s_.cb_factor * L.cb_est;
            ratio = s_.cb_ratio;
        }
        const double b = lmax, a = b / ratio;
        const double theta = 0.5 * ( a + b ), delta = 0.5 * ( b - a ), sigma = theta / delta;
        double       rho   = 1.0 / sigma;
        precond( L.c_d, L.c_r );
        lincomb_( L.c_d, { 1.0 / theta }, { L.c_d } );
        linalg::assign( L.c_x, L.c_d );
        linalg::assign( L.c_w, ScalarType( 0 ) );
        for ( int k = 1; k <= s_.pressure_chebyshev_steps; ++k )
        {
            // y = A_hat^-1 G d ; w += y ; r -= B y
            linalg::apply( G_of( vl ), L.c_d, L.c_g );
            smooth_from_zero( vl, L.c_y, L.c_g );
            lincomb_( L.c_w, { 1.0, 1.0 }, { L.c_w, L.c_y } );
            if ( k == s_.pressure_chebyshev_steps )
                break;
            linalg::apply( B_of( vl ), L.c_y, L.c_t );
            lincomb_( L.c_r, { 1.0, -1.0 }, { L.c_r, L.c_t } );
            const double rho_new = 1.0 / ( 2.0 * sigma - rho );
            precond( L.c_t, L.c_r );
            lincomb_( L.c_d, { rho_new * rho, 2.0 * rho_new / delta }, { L.c_d, L.c_t } );
            lincomb_( L.c_x, { 1.0, 1.0 }, { L.c_x, L.c_d } );
            rho = rho_new;
        }
        lincomb_( p, { 1.0, 1.0 }, { p, L.c_x } );
        lincomb_( u, { 1.0, -1.0 }, { u, L.c_w } );
    }

    void estimate_fine( const int vl )
    {
        util::Timer t( "mono_fine_estimate" );
        auto&       L = levels_[vl];
        linalg::assign( fine_ev_, L.c_r );
        double nv = std::sqrt( linalg::dot( fine_ev_, fine_ev_ ) );
        double lam = 0;
        for ( int i = 0; i < fine_power_ && nv > 0; ++i )
        {
            lincomb_( fine_ev_, { 1.0 / nv }, { fine_ev_ } );
            linalg::apply( G_of( vl ), fine_ev_, L.c_g );
            smooth_from_zero( vl, L.c_y, L.c_g );
            linalg::apply( B_of( vl ), L.c_y, fine_es_ ); // s = S~ v
            fine_prec_( fine_ew_, fine_es_ );             // w = P S~ v
            const double sv = linalg::dot( fine_es_, fine_ev_ );
            lam             = sv != 0 ? linalg::dot( fine_es_, fine_ew_ ) / sv : 0;
            linalg::assign( fine_ev_, fine_ew_ );
            nv = std::sqrt( linalg::dot( fine_ev_, fine_ev_ ) );
            util::logroot << "mono fine BFBT power " << i << ": " << lam << std::endl;
        }
        fine_est_        = lam;
        fine_est_needed_ = false;
        util::logroot << "mono fine BFBT lambda_max(P S~) estimate " << lam << ", bound " << fine_factor_ * lam << std::endl;
    }

    /// One inexact-Uzawa sweep (forward: velocity then pressure; backward: the reverse).
    /// zero: u == 0 and p == 0 on entry (forward sweeps only).
    int hs_fuse_vg_ = []() {
        const char* e = terra::s20_env( "TERRA_HS_FUSE_VG" );
        return e ? std::atoi( e ) : 1; // v4r2: default on (HS 575052: identical its, -2 %)
    }();
    void uzawa( const int vl, VVec& u, PVec& p, const VVec& f, const PVec& g, const bool forward, const bool zero = false )
    {
        auto&      L        = levels_[vl];
        const auto velocity = [&]() {
            if ( is_bs( vl ) )
            {
                // u += (c D)^-1 ( f - A u - G p )
                linalg::apply( G_of( vl ), p, L.r );
                lincomb_( L.r, { 1.0, -1.0 }, { f, L.r } );
                linalg::apply( A_of( vl ), u, L.c_w );
                lincomb_( L.r, { 1.0, -1.0 }, { L.r, L.c_w } );
                smooth_from_zero( vl, L.c_w, L.r );
                lincomb_( u, { 1.0, 1.0 }, { u, L.c_w } );
                return;
            }
            if ( hs_fuse_vg_ > 0 && !( zero && forward ) && s_.fused_residual > 0 )
            {
                // (HS) TERRA_HS_FUSE_VG=1: r = f - A u - G p with ONE halo exchange (apply_AG), then the smoother on the
                // correction from zero (its first A apply skipped): same Chebyshev iterates, one exchange less per call
                apply_AG( vl, L.r, u, p );
                lincomb_( L.r, { 1.0, -1.0 }, { f, L.r } );
                linalg::assign( L.c_w, ScalarType( 0 ) );
                L.smoother->set_zero_initial_guess_once();
                L.smoother->solve_impl( A_of( vl ), L.c_w, L.r );
                lincomb_( u, { 1.0, 1.0 }, { u, L.c_w } );
                return;
            }
            if ( zero && forward )
            {
                linalg::assign( L.r, f );
                L.smoother->set_zero_initial_guess_once();
            }
            else
            {
                linalg::apply( G_of( vl ), p, L.r );
                lincomb_( L.r, { 1.0, -1.0 }, { f, L.r } );
            }
            L.smoother->solve_impl( A_of( vl ), u, L.r );
        };
        const auto cx_local = [&]() {
            if ( cx_sweeps_ <= 0 || vl >= static_cast< int >( cx_m_.size() ) || !cx_m_[vl] )
                return;
            const double w = cx_omega_ / lmax_D( vl );
            for ( int k = 0; k < cx_sweeps_; ++k )
            {
                linalg::apply( G_of( vl ), p, L.r );
                lincomb_( L.r, { 1.0, -1.0 }, { f, L.r } );
                linalg::apply( A_of( vl ), u, L.c_w );
                lincomb_( L.r, { 1.0, -1.0 }, { L.r, L.c_w } );
                linalg::scale_in_place( L.r, *cx_m_[vl] );
                lincomb_( u, { 1.0, w }, { u, L.r } );
            }
        };
        in_pre_ = forward;
        if ( forward )
        {
            velocity();
            cx_local();
            pressure_step( vl, u, p, g );
        }
        else
        {
            pressure_step( vl, u, p, g );
            velocity();
            cx_local();
        }
    }

    /// out = A u + G p on level vl. fused_residual: both applies skip their halo exchange, one exchange of the sum.
    void apply_AG( const int vl, VVec& out, const VVec& u, const PVec& p )
    {
        auto& A = A_of( vl );
        auto& G = G_of( vl );
        if ( s_.fused_residual <= 0 || A.has_apply_hook() )
        {
            linalg::apply( A, u, out );
            linalg::apply( G, p, h_.tmp_mg[vl] );
            lincomb_( out, { 1.0, 1.0 }, { out, h_.tmp_mg[vl] } );
            return;
        }
        auto& L = levels_[vl];
        if ( !L.vplan )
        {
            L.vplan = std::make_shared< typename Level::VPlanT >( *h_.domains[vl] );
            L.vrecv = std::make_shared< communication::shell::SubdomainNeighborhoodSendRecvBuffer< ScalarType, 3 > >(
                *h_.domains[vl] );
        }
        A.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::SkipCommunication );
        linalg::apply( A, u, out );
        A.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::CommunicateAdditively );
        G.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Add, linalg::OperatorCommunicationMode::SkipCommunication );
        linalg::apply( G, p, out );
        G.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::CommunicateAdditively );
        util::Timer t( "mono_fused_exchange" );
        L.vplan->plan.exchange_and_reduce( out.grid_data(), *L.vrecv );
    }

    void cycle( const int vl, VVec& u, PVec& p, const VVec& f, const PVec& g, const bool zero )
    {
        if ( vl <= std::max( 1, s_.coarsest_level ) )
        {
            util::Timer timer( "mono_coarse" );
            s2_cdiag_( vl, f, g );
            for ( int i = 0; i < s_.coarse_sweeps; ++i )
                uzawa( vl, u, p, f, g, true, zero && i == 0 );
            return;
        }
        auto& L = levels_[vl];
        auto& C = levels_[vl - 1];
        const bool fine_lvl = vl == h_.velocity_level;
        gd_init_();
        const bool gd_diag  = gd_diag_ > 0 && vl < static_cast< int >( gd_cnt_.size() ) && gd_cnt_[vl] < gd_diag_;
        const bool gd_guard = gd_mode_ > 0 && vl >= gd_minl_ && vl <= h_.velocity_level - gd_skipfine_;
        double     gd_n0u = 0, gd_n0p = 0;
        if ( gd_diag )
        {
            gd_alloc_();
            if ( zero )
            {
                gd_n0u = gd_dot_( f, f );
                gd_n0p = gd_dotp_( g, g );
            }
            else
            {
                gd_resid_( vl, u, p, f, g );
                gd_n0u = gd_dot_( gd_ru_[vl], gd_ru_[vl] );
                gd_n0p = gd_dotp_( gd_rp_[vl], gd_rp_[vl] );
            }
        }
        const bool gd_sg = gd_smooth_ > 0 && vl >= gd_minl_ && vl <= h_.velocity_level - gd_skipfine_;
        double     gd_x[6];
        if ( gd_sg && ( gd_smooth_ & 2 ) )
        {
            gd_alloc_();
            if ( zero )
            {
                linalg::assign( gd_ru_[vl], f );
                linalg::assign( gd_rp_[vl], g );
                linalg::assign( gd_su_[vl], ScalarType( 0 ) );
                linalg::assign( gd_sp_[vl], ScalarType( 0 ) );
            }
            else
            {
                gd_resid_( vl, u, p, f, g );
                linalg::assign( gd_su_[vl], u );
                linalg::assign( gd_sp_[vl], p );
            }
        }
        int        npre     = ( fine_lvl && s_.fine_pre_sweeps >= 0 ) ? s_.fine_pre_sweeps : s_.sweeps;
        int        npost    = ( fine_lvl && s_.fine_post_sweeps >= 0 ) ? s_.fine_post_sweeps : s_.sweeps;
        if ( vl < static_cast< int >( hs_sweeps_.size() ) && hs_sweeps_[vl] > 0 )
            npre = npost = static_cast< int >( hs_sweeps_[vl] );
        if ( fine_lvl && s2_fine_pre_override >= 0 )
            npre = s2_fine_pre_override;
        if ( fine_lvl && s2_geo_fpre >= 0 )
            npre = s2_geo_fpre;
        if ( fine_lvl && s2_geo_fpost >= 0 )
            npost = s2_geo_fpost;
        // agent GC: sweeps on the levels below the K-cycle level (vl <= fine - 2), -1: sweeps
        if ( vl <= std::min( h_.velocity_level - 2, s_.low_max_level ) && s_.low_pre_sweeps >= 0 )
            npre = s_.low_pre_sweeps;
        if ( vl <= std::min( h_.velocity_level - 2, s_.low_max_level ) && s_.low_post_sweeps >= 0 )
            npost = s_.low_post_sweeps;
        for ( int s = 0; s < npre; ++s )
        {
            if ( s_.pre_mode == 1 )
                uzawa( vl, u, p, f, g, false );
            else
            {
                uzawa( vl, u, p, f, g, true, zero && s == 0 );
                if ( s_.pre_mode == 2 )
                    uzawa( vl, u, p, f, g, false );
            }
        }
        if ( gd_sg && ( gd_smooth_ & 2 ) && npre > 0 )
        {
            gd_correct_( vl, u, p, true, gd_x[0], gd_x[1], gd_x[2], gd_x[3], gd_x[4], gd_x[5], &gd_ru_[vl], &gd_rp_[vl] );
        }
        const bool cm_on = cm_mask_ > 0 && vl >= gd_minl_;
        {
            // r_u = f - A u - G p, r_p = g - B u, restricted
            util::Timer timer( "mono_residual_restrict" );
            apply_AG( vl, L.r, u, p );
            lincomb_( L.r, { 1.0, -1.0 }, { f, L.r } );
            linalg::apply( B_of( vl ), u, L.rp );
            lincomb_( L.rp, { 1.0, -1.0 }, { g, L.rp } );
            linalg::apply( h_.R[vl - 1], L.r, C.f );
            linalg::apply( *L.Rp, L.rp, C.g );
            // search2 CLEAN-H ch4: S2_CGC_MASK bits on levels >= S2_GUARD_MINL: 1 zero coarse pressure residual, 2 zero
            // coarse velocity residual, 4 do not prolongate the pressure correction, 8 not the velocity correction
            if ( cm_on )
            {
                if ( cm_mask_ & 1 )
                    linalg::assign( C.g, ScalarType( 0 ) );
                if ( cm_mask_ & 2 )
                    linalg::assign( C.f, ScalarType( 0 ) );
            }
            linalg::assign( C.u, ScalarType( 0 ) );
            linalg::assign( C.p, ScalarType( 0 ) );
        }
        if ( !C.k_zu.empty() && ( vl - 1 > 1 || s2_ckry_use_( vl - 1 ) ) )
            kcycle( vl - 1 );
        else
            cycle( vl - 1, C.u, C.p, C.f, C.g, true );
        // search2 CLEAN-H ch3: smoothed prolongation of the velocity correction (S2_SPROL=1: S2_SPROL_N velocity smoother
        // calls on the corrected u with rhs f - G p_new = smoothing the correction e_u against the pre-correction residual;
        // S2_SPROL=2: homogeneous smoothing e_u <- S(A, e_u, 0) (aggregation-style smoothed prolongator); levels
        // S2_SPROL_MINL..fine - S2_SPROL_SKIPFINE). Applied before the guard, so the guard sees the smoothed correction.
        const bool sp_on = sp_mode_ > 0 && vl >= sp_minl_ && vl <= h_.velocity_level - sp_skipfine_;
        if ( gd_diag || gd_guard || sp_on )
        {
            gd_alloc_();
            linalg::assign( gd_su_[vl], u );
            linalg::assign( gd_sp_[vl], p );
        }
        {
            util::Timer timer( "mono_prolongate" );
            if ( vl < static_cast< int >( hs_damp_.size() ) && hs_damp_[vl] > 0 && hs_damp_[vl] != 1.0 )
            {
                lincomb_( C.u, { hs_damp_[vl] }, { C.u } );
                lincomb_( C.p, { hs_damp_[vl] }, { C.p } );
            }
            {
                const int    fl = h_.velocity_level;
                const double sc = vl == fl ? s2_cgc_fine : vl == fl - 1 ? s2_cgc_lower1 : s2_cgc_lowerk;
                if ( sc > 0 && sc != 1.0 )
                {
                    if ( !s2_cgc_logged_ )
                    {
                        util::logroot << "S2 cgc rel scale " << sc << " on vl " << vl << " (fine " << fl << ")" << std::endl;
                        s2_cgc_logged_ = true;
                    }
                    lincomb_( C.u, { sc }, { C.u } );
                    lincomb_( C.p, { sc }, { C.p } );
                }
            }
            if ( !( cm_on && ( cm_mask_ & 8 ) ) )
                linalg::apply( h_.P[vl - 1], C.u, u );
            if ( !( cm_on && ( cm_mask_ & 4 ) ) )
                linalg::apply( Pp_, C.p, p );
        }
        if ( sp_on )
        {
            util::Timer timer( "mono_sprol" );
            if ( sp_mode_ == 1 )
            {
                for ( int k = 0; k < sp_n_; ++k )
                {
                    linalg::apply( G_of( vl ), p, gd_tu_[vl] );
                    lincomb_( gd_tu_[vl], { 1.0, -1.0 }, { f, gd_tu_[vl] } );
                    L.smoother->solve_impl( A_of( vl ), u, gd_tu_[vl] );
                }
            }
            else
            {
                lincomb_( gd_qu_[vl], { 1.0, -1.0 }, { u, gd_su_[vl] } );
                linalg::assign( gd_tu_[vl], ScalarType( 0 ) );
                for ( int k = 0; k < sp_n_; ++k )
                    L.smoother->solve_impl( A_of( vl ), gd_qu_[vl], gd_tu_[vl] );
                lincomb_( u, { 1.0, 1.0 }, { gd_su_[vl], gd_qu_[vl] } );
            }
        }
        double gd_r1u = 0, gd_r1p = 0, gd_c1u = 0, gd_c1p = 0, gd_a = 1, gd_b = 1;
        if ( gd_diag || gd_guard )
            gd_correct_( vl, u, p, gd_guard, gd_r1u, gd_r1p, gd_c1u, gd_c1p, gd_a, gd_b );
        g_hg_ = &g;
        if ( fine_lvl && ( s_.hg_mode & 1 ) )
            hg_correct( vl, u, p, f );
        if ( gd_sg && ( gd_smooth_ & 1 ) && npost > 0 )
        {
            gd_alloc_();
            gd_resid_( vl, u, p, f, g );
            linalg::assign( gd_su_[vl], u );
            linalg::assign( gd_sp_[vl], p );
        }
        for ( int s = 0; s < npost; ++s )
        {
            if ( s_.post_mode == 1 )
                uzawa( vl, u, p, f, g, true );
            else
            {
                if ( s_.post_mode == 2 )
                    uzawa( vl, u, p, f, g, true );
                uzawa( vl, u, p, f, g, false );
            }
        }
        if ( gd_sg && ( gd_smooth_ & 1 ) && npost > 0 )
            gd_correct_( vl, u, p, true, gd_x[0], gd_x[1], gd_x[2], gd_x[3], gd_x[4], gd_x[5], &gd_ru_[vl], &gd_rp_[vl] );
        if ( fine_lvl && ( s_.hg_mode & 2 ) )
            hg_correct( vl, u, p, f );
        if ( gd_diag )
        {
            gd_resid_( vl, u, p, f, g );
            const double n2u = gd_dot_( gd_ru_[vl], gd_ru_[vl] ), n2p = gd_dotp_( gd_rp_[vl], gd_rp_[vl] );
            const auto   q   = []( double a, double b ) { return b > 0 ? std::sqrt( a / b ) : 0.0; };
            util::logroot << std::setprecision( 3 ) << "[rdiag] vl " << vl << " #" << gd_cnt_[vl] << " |r0| u "
                          << std::sqrt( gd_n0u ) << " p " << std::sqrt( gd_n0p ) << " | pre u " << q( gd_r1u, gd_n0u )
                          << " p " << q( gd_r1p, gd_n0p ) << " tot " << q( gd_r1u + gd_r1p, gd_n0u + gd_n0p )
                          << " | cgc(a=1) u " << q( gd_c1u, gd_r1u ) << " p " << q( gd_c1p, gd_r1p ) << " tot "
                          << q( gd_c1u + gd_c1p, gd_r1u + gd_r1p ) << " | alpha " << gd_a << " " << gd_b << " | aE " << gd_ae_ << " aE0 " << gd_ae0_
                          << " cgc(guard) tot " << q( gd_g2_, gd_r1u + gd_r1p ) << " | post u " << q( n2u, gd_g2u_ )
                          << " p " << q( n2p, gd_g2p_ ) << " tot " << q( n2u + n2p, gd_g2_ ) << " | cycle "
                          << q( n2u + n2p, gd_n0u + gd_n0p ) << std::endl;
            ++gd_cnt_[vl];
        }
    }

    // ---- search2 CLEAN-H ch2: residual-ratio diagnostic (S2_RDIAG=n cycles per level) and guarded coarse correction
    // (S2_GUARD=1 one step length, 2 separate velocity/pressure step lengths; S2_GUARD_SKIPFINE=1 not on the finest
    // level; S2_GUARD_MINL lowest guarded level; S2_GUARD_AMAX cap on |alpha|). Default off.
    void gd_init_()
    {
        if ( gd_inited_ )
            return;
        gd_inited_     = true;
        const auto gi  = []( const char* n, int d ) { const char* e = terra::s20_env( n ); return e ? std::atoi( e ) : d; };
        gd_diag_       = gi( "S2_RDIAG", 0 );
        gd_mode_       = gi( "S2_GUARD", 0 );
        gd_skipfine_   = gi( "S2_GUARD_SKIPFINE", 0 );
        gd_minl_       = gi( "S2_GUARD_MINL", 2 );
        gd_smooth_     = gi( "S2_GUARD_SMOOTH", 0 );
        gd_w_          = gi( "S2_GUARD_W", 0 );
        const char* ea = terra::s20_env( "S2_GUARD_AMAX" );
        gd_amax_       = ea ? std::atof( ea ) : 0.0;
        sp_mode_       = gi( "S2_SPROL", 0 );
        sp_minl_       = gi( "S2_SPROL_MINL", 2 );
        sp_skipfine_   = gi( "S2_SPROL_SKIPFINE", 0 );
        sp_n_          = gi( "S2_SPROL_N", 1 );
        cm_mask_       = gi( "S2_CGC_MASK", 0 );
        if ( cm_mask_ > 0 )
            util::logroot << "[s2cgc] mask " << cm_mask_ << " minl " << gd_minl_ << std::endl;
        if ( sp_mode_ > 0 )
            util::logroot << "[s2sprol] mode " << sp_mode_ << " minl " << sp_minl_ << " skipfine " << sp_skipfine_
                          << " n " << sp_n_ << std::endl;
        gd_cnt_.assign( h_.velocity_level + 1, 0 );
        if ( gd_diag_ > 0 || gd_mode_ > 0 )
            util::logroot << "[s2guard] rdiag " << gd_diag_ << " guard " << gd_mode_ << " skipfine " << gd_skipfine_
                          << " minl " << gd_minl_ << " amax " << gd_amax_ << std::endl;
    }
    void gd_alloc_()
    {
        if ( gd_alloc_done_ )
            return;
        gd_alloc_done_ = true;
        const int fine = h_.velocity_level;
        gd_ru_.resize( fine + 1 );
        gd_tu_.resize( fine + 1 );
        gd_rp_.resize( fine + 1 );
        gd_su_.resize( fine + 1 );
        gd_sp_.resize( fine + 1 );
        gd_qu_.resize( fine + 1 );
        gd_qp_.resize( fine + 1 );
        gd_wu_.resize( fine + 1 );
        gd_wp_.resize( fine + 1 );
        for ( int vl = 2; vl <= fine; ++vl )
        {
            const auto v = [&]( const char* n ) {
                return VVec( std::string( n ) + std::to_string( vl ), *h_.domains[vl], h_.ownership_mask[vl] );
            };
            const auto q = [&]( const char* n ) {
                return PVec( std::string( n ) + std::to_string( vl ), *h_.domains[vl - 1], h_.ownership_mask[vl - 1] );
            };
            gd_ru_[vl] = v( "gd_ru" );
            gd_tu_[vl] = v( "gd_tu" );
            gd_rp_[vl] = q( "gd_rp" );
            gd_su_[vl] = v( "gd_su" );
            gd_sp_[vl] = q( "gd_sp" );
            gd_qu_[vl] = v( "gd_qu" );
            gd_qp_[vl] = q( "gd_qp" );
            gd_wu_[vl] = v( "gd_wu" );
            gd_wp_[vl] = q( "gd_wp" );
        }
    }
    static double gd_dot_( const VVec& a, const VVec& b ) { return static_cast< double >( linalg::dot( a, b ) ); }
    static double gd_dotp_( const PVec& a, const PVec& b ) { return static_cast< double >( linalg::dot( a, b ) ); }
    void          gd_resid_( const int vl, const VVec& u, const PVec& p, const VVec& f, const PVec& g )
    {
        apply_AG( vl, gd_ru_[vl], u, p );
        lincomb_( gd_ru_[vl], { 1.0, -1.0 }, { f, gd_ru_[vl] } );
        linalg::apply( B_of( vl ), u, gd_rp_[vl] );
        lincomb_( gd_rp_[vl], { 1.0, -1.0 }, { g, gd_rp_[vl] } );
    }
    /// e = (u,p) - (su,sp) (the prolongated coarse correction); L.r/L.rp = residual before it. Least-squares step length(s)
    /// on |r - K e|; if apply: (u,p) = (su,sp) + alpha e (mode 1) or (su + a eu, sp + b ep) (mode 2).
    void gd_correct_( const int vl, VVec& u, PVec& p, const bool apply, double& r1u, double& r1p, double& c1u,
                      double& c1p, double& a, double& b, const VVec* Rup = nullptr,
                      const PVec* Rpp = nullptr )
    {
        util::Timer timer( "mono_guard" );
        auto&       L  = levels_[vl];
        const VVec& Ru = Rup ? *Rup : L.r;
        const PVec& Rq = Rpp ? *Rpp : L.rp;
        const int   md = gd_mode_ > 0 ? gd_mode_ : 2;
        auto&       eu = gd_wu_[vl];
        auto&       ep = gd_wp_[vl];
        lincomb_( eu, { 1.0, -1.0 }, { u, gd_su_[vl] } );
        lincomb_( ep, { 1.0, -1.0 }, { p, gd_sp_[vl] } );
        r1u = gd_dot_( Ru, Ru );
        r1p = gd_dotp_( Rq, Rq );
        // S2_GUARD_W=1: block-balanced norm (each block relative to its residual before the step)
        const double wu_ = gd_w_ > 0 && r1u > 0 ? 1.0 / r1u : 1.0;
        const double wp_ = gd_w_ > 0 && r1p > 0 ? 1.0 / r1p : 1.0;
        a = b = 1;
        // search2 CLEAN-H ch4: velocity energy step with the full pressure step: ae = <eu, Ru - G ep> / <eu, A eu>;
        // ae0 = <eu, Ru> / <eu, A eu> (pressure part ignored). S2_GUARD=3: u = su + ae eu, p = sp + ep. Logged by S2_RDIAG.
        if ( md == 3 || gd_diag_ > 0 )
        {
            linalg::apply( A_of( vl ), eu, gd_qu_[vl] );
            linalg::apply( G_of( vl ), ep, gd_tu_[vl] );
            const double eae = gd_dot_( eu, gd_qu_[vl] ), er = gd_dot_( eu, Ru ), eg = gd_dot_( eu, gd_tu_[vl] );
            gd_ae_  = eae > 0 ? ( er - eg ) / eae : 1.0;
            gd_ae0_ = eae > 0 ? er / eae : 1.0;
        }
        if ( md == 3 && apply )
        {
            a = gd_ae_;
            b = 1;
            if ( gd_amax_ > 0 )
                a = std::max( -gd_amax_, std::min( gd_amax_, a ) );
            gd_g2_ = gd_g2u_ = gd_g2p_ = 0;
            c1u = c1p = 0;
            r1u = gd_dot_( Ru, Ru );
            r1p = gd_dotp_( Rq, Rq );
            lincomb_( u, { 1.0, a }, { gd_su_[vl], eu } );
            lincomb_( p, { 1.0, b }, { gd_sp_[vl], ep } );
            return;
        }
        if ( md == 2 && apply )
        {
            // qa = (A eu, B eu) in (gd_qu, gd_qp); qb = (G ep, 0) in gd_ru
            linalg::apply( A_of( vl ), eu, gd_qu_[vl] );
            linalg::apply( B_of( vl ), eu, gd_qp_[vl] );
            linalg::apply( G_of( vl ), ep, gd_tu_[vl] );
            const double aa = wu_ * gd_dot_( gd_qu_[vl], gd_qu_[vl] ) + wp_ * gd_dotp_( gd_qp_[vl], gd_qp_[vl] );
            const double bb = wu_ * gd_dot_( gd_tu_[vl], gd_tu_[vl] );
            const double ab = wu_ * gd_dot_( gd_qu_[vl], gd_tu_[vl] );
            const double ra = wu_ * gd_dot_( Ru, gd_qu_[vl] ) + wp_ * gd_dotp_( Rq, gd_qp_[vl] );
            const double rb = wu_ * gd_dot_( Ru, gd_tu_[vl] );
            const double det = aa * bb - ab * ab;
            // full step residual (a = b = 1): q = qa + qb
            const double qq = aa + bb + 2 * ab, rq = ra + rb;
            const double cu = r1u - 2 * ( wu_ * gd_dot_( Ru, gd_qu_[vl] ) + rb ) + wu_ * gd_dot_( gd_qu_[vl], gd_qu_[vl] ) + bb + 2 * ab;
            c1u = std::max( 0.0, cu );
            c1p = std::max( 0.0, r1u + r1p - 2 * rq + qq - cu );
            if ( det > 1e-10 * aa * bb && aa > 0 && bb > 0 )
            {
                a = ( ra * bb - rb * ab ) / det;
                b = ( rb * aa - ra * ab ) / det;
            }
            else if ( qq > 0 )
                a = b = rq / qq;
            if ( gd_amax_ > 0 )
            {
                a = std::max( -gd_amax_, std::min( gd_amax_, a ) );
                b = std::max( -gd_amax_, std::min( gd_amax_, b ) );
            }
            gd_g2_ = r1u + r1p - 2 * ( a * ra + b * rb ) + a * a * aa + b * b * bb + 2 * a * b * ab;
            gd_g2u_ = gd_g2_; gd_g2p_ = 0;
        }
        else
        {
            apply_AG( vl, gd_qu_[vl], eu, ep );
            linalg::apply( B_of( vl ), eu, gd_qp_[vl] );
            const double quu = wu_ * gd_dot_( gd_qu_[vl], gd_qu_[vl] ), qpp = wp_ * gd_dotp_( gd_qp_[vl], gd_qp_[vl] );
            const double ru  = wu_ * gd_dot_( Ru, gd_qu_[vl] ), rp = wp_ * gd_dotp_( Rq, gd_qp_[vl] );
            c1u = std::max( 0.0, r1u - 2 * ru + quu );
            c1p = std::max( 0.0, r1p - 2 * rp + qpp );
            if ( quu + qpp > 0 )
                a = b = ( ru + rp ) / ( quu + qpp );
            if ( gd_amax_ > 0 )
                a = b = std::max( -gd_amax_, std::min( gd_amax_, a ) );
            gd_g2u_ = std::max( 0.0, r1u - 2 * a * ru + a * a * quu );
            gd_g2p_ = std::max( 0.0, r1p - 2 * a * rp + a * a * qpp );
            gd_g2_  = gd_g2u_ + gd_g2p_;
        }
        if ( !apply )
        {
            a = b = 1;
            gd_g2u_ = c1u;
            gd_g2p_ = c1p;
            gd_g2_  = c1u + c1p;
            return;
        }
        lincomb_( u, { 1.0, a }, { gd_su_[vl], eu } );
        lincomb_( p, { 1.0, b }, { gd_sp_[vl], ep } );
    }

    /// Consistency checks per level (logged once): <B v, q> vs <v, G q>, <q2, S~ q1> vs <q1, S~ q2>, <q, S~ q> > 0.
    /// agent GC: boundary handling of a velocity test vector on level vl: mode 0 zero every boundary node,
    /// mode 1 remove the radial (normal) component at boundary nodes (free-slip admissible).
    void gc_boundary_( const int vl, VVec& v, const int mode )
    {
        auto       d  = v.grid_data();
        auto       bm = h_.boundary_mask[vl];
        auto       cs = h_.coords_shell[vl];
        const auto pol = Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 },
            { static_cast< long >( bm.extent( 0 ) ), static_cast< long >( bm.extent( 1 ) ), static_cast< long >( bm.extent( 2 ) ),
              static_cast< long >( bm.extent( 3 ) ) } );
        Kokkos::parallel_for(
            "gc_boundary", pol, KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                const auto f = bm( s, x, y, r );
                if ( !( util::has_flag( f, grid::shell::ShellBoundaryFlag::CMB ) ||
                        util::has_flag( f, grid::shell::ShellBoundaryFlag::SURFACE ) ) )
                    return;
                if ( mode == 0 )
                {
                    for ( int k = 0; k < 3; ++k )
                        d( s, x, y, r, k ) = 0;
                    return;
                }
                double n[3], nn = 0, vn = 0;
                for ( int k = 0; k < 3; ++k )
                {
                    n[k] = cs( s, x, y, k );
                    nn += n[k] * n[k];
                }
                nn = Kokkos::sqrt( nn );
                for ( int k = 0; k < 3; ++k )
                {
                    n[k] /= nn;
                    vn += n[k] * d( s, x, y, r, k );
                }
                for ( int k = 0; k < 3; ++k )
                    d( s, x, y, r, k ) -= static_cast< ScalarType >( vn * n[k] );
            } );
        Kokkos::fence();
    }

    void gc_hourglass_( const int vl, VVec& v, const double lid )
    {
        auto       d  = v.grid_data();
        auto       cs = h_.coords_shell[vl];
        const long nr = h_.boundary_mask[vl].extent( 3 );
        const auto pol = Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 },
            { static_cast< long >( h_.boundary_mask[vl].extent( 0 ) ), static_cast< long >( h_.boundary_mask[vl].extent( 1 ) ),
              static_cast< long >( h_.boundary_mask[vl].extent( 2 ) ), nr } );
        Kokkos::parallel_for(
            "gc_hourglass", pol, KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                const double col = ( ( x + 2 * y ) % 3 == 0 ) ? 2.0 / 3.0 : -1.0 / 3.0;
                const double sg  = ( r % 2 == 0 ) ? 1.0 : -1.0;
                const double env = ( r >= ( 1.0 - lid ) * ( nr - 1 ) ) ? 1.0 : 0.0;
                const double n0 = cs( s, x, y, 0 ), n1 = cs( s, x, y, 1 );
                // t = e_z x n = (-n1, n0, 0)
                const double a = col * sg * env;
                d( s, x, y, r, 0 ) = static_cast< ScalarType >( -a * n1 );
                d( s, x, y, r, 1 ) = static_cast< ScalarType >( a * n0 );
                d( s, x, y, r, 2 ) = 0;
            } );
        Kokkos::fence();
    }

    /// search2 CLEAN-H ch5 (S2_MFG=n, default 0 = off): the n velocity levels below the finest apply the matrix-free
    /// Galerkin operator A_c x = Pt R Pt A_f Pt P Pt x (+ the re-discretised normal rows at free-slip boundary nodes),
    /// A_f = the next finer level's operator (true fine viscosity; recursive for n = 2). Diagonal: re-discretised.
    /// gate (S2_MFG_GATE=g, default 0): only on fs/fs and when the roughness indicator (geometric mean over coarse nodes
    /// of arithmetic / harmonic mean of the fine nodal viscosity in the 3x3x3 fine block) is > g. Indicator logged.
    struct MfgCtx;
    static void mfg_tramp_( void* c, const VVec& x, VVec& y, bool add )
    {
        auto* m = static_cast< MfgCtx* >( c );
        m->self->mfg_apply_( *m, x, y, add );
    }
    void mfg_apply_( MfgCtx& W, const VVec& x, VVec& y, const bool add )
    {
        const int vl = W.vl;
        static const int fuse = terra::s20_env( "S2_MFG_FUSE" ) ? std::atoi( terra::s20_env( "S2_MFG_FUSE" ) ) : 0;
        if ( fuse > 0 )
        {
            mfg_apply_fused_( W, x, y, add );
            if ( fuse == 1 || W.ncheck >= 3 )
                return;
            // S2_MFG_FUSE=2: compare against the reference path for the first 3 applies (result kept from the fused path)
            ++W.ncheck;
            linalg::assign( W.chk, y );
            mfg_apply_ref_( W, x, W.chk2, false );
            if ( add )
                return;
            lincomb_( W.chk, { 1.0, -1.0 }, { W.chk, W.chk2 } );
            const double d = std::sqrt( linalg::dot( W.chk, W.chk ) ), r = std::sqrt( linalg::dot( W.chk2, W.chk2 ) );
            util::logroot << "S2_MFG_FUSE check vl " << vl << " |fused-ref|/|ref| " << ( r > 0 ? d / r : d ) << std::endl;
            return;
        }
        mfg_apply_ref_( W, x, y, add );
    }
    /// search2 CLEAN-H ch6 (S2_MFG_FUSE=1): same operator with ONE halo exchange: P is local (consistent coarse input),
    /// A_f and the re-discretised normal rows are applied without communication (unassembled partials), R restricts the
    /// unassembled fine partials over ALL copies (all-owned mask) into the coarse vector pre-filled with the unassembled
    /// normal rows, and its additive exchange assembles both. All projections in between are pointwise and linear.
    void mfg_apply_fused_( MfgCtx& W, const VVec& x, VVec& y, const bool add )
    {
        const int vl = W.vl;
        auto&     Af = A_of( vl + 1 );
        auto&     Ac = A_of( vl );
        linalg::assign( W.ct, x );
        gc_boundary_( vl, W.ct, 1 );
        lincomb_( W.cn, { 1.0, -1.0 }, { x, W.ct } );
        linalg::assign( W.fw, ScalarType( 0 ) );
        linalg::apply( h_.P[vl], W.ct, W.fw );
        gc_boundary_( vl + 1, W.fw, 1 );
        const auto am = Af.s2_apply_mode();
        const auto cm = Af.s2_comm_mode();
        Af.set_operator_apply_and_communication_modes( linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::SkipCommunication );
        linalg::apply( Af, W.fw, W.fu );
        Af.set_operator_apply_and_communication_modes( am, cm );
        gc_boundary_( vl + 1, W.fu, 1 );
        const auto am2 = Ac.s2_apply_mode();
        const auto cm2 = Ac.s2_comm_mode();
        Ac.set_operator_apply_and_communication_modes( linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::SkipCommunication );
        linalg::apply( Ac, W.cn, W.yn ); // in_hook_: re-discretised kernel, unassembled
        Ac.set_operator_apply_and_communication_modes( am2, cm2 );
        linalg::assign( W.ct, W.yn );
        gc_boundary_( vl, W.ct, 1 );
        lincomb_( W.yg, { 1.0, -1.0 }, { W.yn, W.ct } ); // unassembled normal rows
        if ( mfg_unasm_ )
            h_.R[vl].s2_set_skip_comm( true );
        h_.R[vl].set_operator_apply_mode( linalg::OperatorApplyMode::Add );
        linalg::apply( h_.R[vl], W.fu, W.yg ); // + R A_f P, one additive exchange
        h_.R[vl].s2_set_skip_comm( false );
        h_.R[vl].set_operator_apply_mode( linalg::OperatorApplyMode::Replace );
        if ( add )
            lincomb_( y, { 1.0, 1.0 }, { y, W.yg } );
        else
            linalg::assign( y, W.yg );
    }
    void mfg_apply_ref_( MfgCtx& W, const VVec& x, VVec& y, const bool add )
    {
        const int vl = W.vl;
        linalg::assign( W.ct, x );
        gc_boundary_( vl, W.ct, 1 );
        lincomb_( W.cn, { 1.0, -1.0 }, { x, W.ct } );
        linalg::assign( W.fw, ScalarType( 0 ) );
        linalg::apply( h_.P[vl], W.ct, W.fw );
        gc_boundary_( vl + 1, W.fw, 1 );
        linalg::apply( A_of( vl + 1 ), W.fw, W.fy );
        gc_boundary_( vl + 1, W.fy, 1 );
        linalg::apply( h_.R[vl], W.fy, W.yg );
        gc_boundary_( vl, W.yg, 1 );
        static const int nd = terra::s20_env( "S2_MFG_N" ) ? std::atoi( terra::s20_env( "S2_MFG_N" ) ) : 0;
        if ( nd > 0 )
        { // normal rows from the re-discretised Jacobi diagonal (no extra apply / exchange)
            auto yn = W.yn.grid_data(), cn = W.cn.grid_data(), id = h_.inverse_diagonals[vl].grid_data();
            Kokkos::parallel_for(
                "s2_mfg_ndiag",
                Kokkos::MDRangePolicy< Kokkos::Rank< 5 > >(
                    { 0, 0, 0, 0, 0 },
                    { static_cast< long >( yn.extent( 0 ) ), static_cast< long >( yn.extent( 1 ) ), static_cast< long >( yn.extent( 2 ) ),
                      static_cast< long >( yn.extent( 3 ) ), 3L } ),
                KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, const long k ) {
                    const auto d       = id( s, x, y, r, k );
                    yn( s, x, y, r, k ) = d != 0 ? cn( s, x, y, r, k ) / d : 0;
                } );
        }
        else
            linalg::apply( A_of( vl ), W.cn, W.yn ); // in_hook_: re-discretised kernel
        linalg::assign( W.ct, W.yn );
        gc_boundary_( vl, W.ct, 1 );
        lincomb_( W.yn, { 1.0, -1.0 }, { W.yn, W.ct } ); // normal rows only
        if ( add )
            lincomb_( y, { 1.0, 1.0, 1.0 }, { y, W.yg, W.yn } );
        else
            lincomb_( y, { 1.0, 1.0 }, { W.yg, W.yn } );
    }
    void mfg_refresh_()
    {
        const auto gi = []( const char* n, double d ) { const char* e = terra::s20_env( n ); return e ? std::atof( e ) : d; };
        const int    n    = static_cast< int >( gi( "S2_MFG", 0 ) );
        const double gate = gi( "S2_MFG_GATE", 0 );
        const int    fine = h_.velocity_level;
        for ( auto& m : mfg_ )
            if ( m )
                h_.A_c[m->vl].set_apply_hook( nullptr, nullptr );
        for ( auto& g : gal_ )
            if ( g )
                h_.A_c[g->vl].set_apply_hook( nullptr, nullptr );
        if ( n <= 0 )
            return;
        const bool fsfs = grid::shell::get_boundary_condition_flag( h_.bcs, grid::shell::ShellBoundaryFlag::CMB ) ==
                              grid::shell::BoundaryConditionFlag::FREESLIP &&
                          grid::shell::get_boundary_condition_flag( h_.bcs, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                              grid::shell::BoundaryConditionFlag::FREESLIP;
        // roughness indicator on the finest nodal viscosity
        double sl = 0, cnt = 0, mx = 1, fr = 0;
        // search2 CLEAN-H ch6: S2_MFG_IND = 0 geo-mean (default), 1 max, 2 fraction of blocks with q > S2_MFG_QT (default 2)
        const int    ind = static_cast< int >( gi( "S2_MFG_IND", 0 ) );
        const double qt  = gi( "S2_MFG_QT", 2.0 );
        if ( static_cast< int >( h_.eta.size() ) > fine )
        {
            auto       e   = h_.eta[fine].grid_data();
            const long nx = e.extent( 1 ), ny = e.extent( 2 ), nr = e.extent( 3 );
            const auto pol = Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { static_cast< long >( e.extent( 0 ) ), ( nx + 1 ) / 2, ( ny + 1 ) / 2, ( nr + 1 ) / 2 } );
            const auto q_of = KOKKOS_LAMBDA( const long s, const long cx, const long cy, const long cr )->double {
                double ar = 0, hr = 0;
                int    k  = 0;
                for ( long x = 2 * cx - 1; x <= 2 * cx + 1; ++x )
                    for ( long y = 2 * cy - 1; y <= 2 * cy + 1; ++y )
                        for ( long r = 2 * cr - 1; r <= 2 * cr + 1; ++r )
                            if ( x >= 0 && y >= 0 && r >= 0 && x < nx && y < ny && r < nr )
                            {
                                const double v = e( s, x, y, r );
                                if ( v > 0 )
                                {
                                    ar += v;
                                    hr += 1.0 / v;
                                    ++k;
                                }
                            }
                return k > 0 ? ( ar / k ) * ( hr / k ) : 1.0;
            };
            Kokkos::parallel_reduce(
                "s2_mfg_rough", pol,
                KOKKOS_LAMBDA( const long s, const long cx, const long cy, const long cr, double& a ) {
                    a += Kokkos::log( q_of( s, cx, cy, cr ) );
                },
                sl );
            Kokkos::parallel_reduce(
                "s2_mfg_rough_max", pol,
                KOKKOS_LAMBDA( const long s, const long cx, const long cy, const long cr, double& a ) {
                    const double q = q_of( s, cx, cy, cr );
                    a = q > a ? q : a;
                },
                Kokkos::Max< double >( mx ) );
            Kokkos::parallel_reduce(
                "s2_mfg_rough_frac", pol,
                KOKKOS_LAMBDA( const long s, const long cx, const long cy, const long cr, double& a ) {
                    a += q_of( s, cx, cy, cr ) > qt ? 1.0 : 0.0;
                },
                fr );
            cnt = double( e.extent( 0 ) ) * double( ( nx + 1 ) / 2 ) * double( ( ny + 1 ) / 2 ) * double( ( nr + 1 ) / 2 );
        }
        MPI_Allreduce( MPI_IN_PLACE, &fr, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &sl, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &cnt, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &mx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        mfg_rough_     = cnt > 0 ? std::exp( sl / cnt ) : 1.0;
        mfg_rough_max_ = mx;
        const double rfrac = cnt > 0 ? fr / cnt : 0.0;
        const double indv  = ind == 1 ? mfg_rough_max_ : ind == 2 ? rfrac : mfg_rough_;
        const bool   on    = fsfs && indv > gate;
        util::logroot << "S2_MFG indicator " << ind << " value " << indv << " rough fraction (q > " << qt << ") " << rfrac << std::endl;
        util::logroot << "S2_MFG roughness (arith/harm, 3x3x3 fine block) geo-mean " << mfg_rough_ << " max " << mfg_rough_max_
                      << " fsfs " << fsfs << " gate " << gate << " -> " << ( on ? "ON" : "off" ) << " levels " << n << std::endl;
        if ( !on )
            return;
        if ( mfg_.size() < static_cast< size_t >( fine + 1 ) )
            mfg_.resize( fine + 1 );
        for ( int vl = fine - 1; vl >= std::max( 1, fine - n ); --vl )
        {
            if ( !mfg_[vl] )
            {
                auto m  = std::make_unique< MfgCtx >();
                m->self = this;
                m->vl   = vl;
                const auto vc = [&]( const std::string& nm, int l ) {
                    return VVec( nm + std::to_string( vl ), *h_.domains[l], h_.ownership_mask[l] );
                };
                m->ct = vc( "mfg_ct", vl );
                m->cn = vc( "mfg_cn", vl );
                m->yg = vc( "mfg_yg", vl );
                m->yn = vc( "mfg_yn", vl );
                m->fw = vc( "mfg_fw", vl + 1 );
                m->fy = vc( "mfg_fy", vl + 1 );
                {   // all-owned mask: R sums the unassembled partials of every copy (S2_MFG_FUSE)
                    const auto& om = h_.ownership_mask[vl + 1];
                    grid::Grid4DDataScalar< grid::NodeOwnershipFlag > all(
                        "mfg_allown", om.extent( 0 ), om.extent( 1 ), om.extent( 2 ), om.extent( 3 ) );
                    Kokkos::deep_copy( all, grid::NodeOwnershipFlag::OWNED );
                    m->fu = VVec( "mfg_fu" + std::to_string( vl ), *h_.domains[vl + 1], all );
                }
                m->chk  = vc( "mfg_chk", vl );
                m->chk2 = vc( "mfg_chk2", vl );
                m->dacc = vc( "mfg_dacc", vl );
                mfg_[vl] = std::move( m );
            }
            h_.A_c[vl].set_apply_hook( &MonolithicStokesMultigrid::mfg_tramp_, mfg_[vl].get() );
            if ( gi( "S2_MFG_DIAG", 0 ) > 0 )
                mfg_probe_diag_( *mfg_[vl], static_cast< int >( gi( "S2_MFG_DIAG", 0 ) ) );
        }
        if ( gi( "S2_GAL", 0 ) > 0 )
            gal_build_();
    }
    /// search2 CLEAN-H ch8 (S2_GAL=1, needs S2_MFG=1 and S2_MFG_FUSE=1; default off): consistent Galerkin chain below
    /// the matrix-free hooked level fine-1. Levels fine-2 .. max(1, S2_GAL_MIN) get a STORED nodal 3x3-block 27-point
    /// stencil of A_l = Pt R Pt A_{l+1} Pt P Pt + (I-Pt) A_l^rd (I-Pt) (A_{l+1} = the hook on fine-1, the stored stencil
    /// below), probed per subdomain copy (unassembled chain, no exchange) with 27 colours x 3 components = 81 applies.
    /// Applied as per-copy stencil + one additive exchange; inverse diagonal = stencil diagonal.
    /// S2_GAL_CHECK=1: |A_st x - chain x| / |chain x| per level on a random vector (logged).
    /// S2_GAL_KEEP7=0: drop the matrix-free hook on fine-1 after the setup (hook used only to build the chain).
    struct GalCtx
    {
        MonolithicStokesMultigrid*  self = nullptr;
        int                         vl   = 0;
        Kokkos::View< double***** > st;
        VVec                        t, u, v, w, p, q, c, fw, fa;
    };
    std::vector< std::unique_ptr< GalCtx > > gal_;
    static void gal_tramp_( void* c, const VVec& x, VVec& y, bool add )
    {
        auto* g = static_cast< GalCtx* >( c );
        g->self->gal_apply_( *g, x, y, add );
    }
    /// per-copy stencil apply, no exchange
    static void gal_local_( GalCtx& G, const VVec& x, VVec& y )
    {
        auto       st = G.st;
        auto       xi = x.grid_data();
        auto       yo = y.grid_data();
        const long e0 = yo.extent( 0 ), e1 = yo.extent( 1 ), e2 = yo.extent( 2 ), e3 = yo.extent( 3 );
        Kokkos::parallel_for(
            "s2_gal_apply", Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { e0, e1, e2, e3 } ),
            KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                double a0 = 0, a1 = 0, a2 = 0;
                for ( int nb = 0; nb < 27; ++nb )
                {
                    const long xx = x + nb % 3 - 1, yy = y + ( nb / 3 ) % 3 - 1, rr = r + nb / 9 - 1;
                    if ( xx < 0 || yy < 0 || rr < 0 || xx >= e1 || yy >= e2 || rr >= e3 )
                        continue;
                    const double v0 = xi( s, xx, yy, rr, 0 ), v1 = xi( s, xx, yy, rr, 1 ), v2 = xi( s, xx, yy, rr, 2 );
                    const int    b  = nb * 3;
                    a0 += st( s, x, y, r, b ) * v0 + st( s, x, y, r, b + 1 ) * v1 + st( s, x, y, r, b + 2 ) * v2;
                    a1 += st( s, x, y, r, 81 + b ) * v0 + st( s, x, y, r, 82 + b ) * v1 + st( s, x, y, r, 83 + b ) * v2;
                    a2 += st( s, x, y, r, 162 + b ) * v0 + st( s, x, y, r, 163 + b ) * v1 + st( s, x, y, r, 164 + b ) * v2;
                }
                yo( s, x, y, r, 0 ) = a0;
                yo( s, x, y, r, 1 ) = a1;
                yo( s, x, y, r, 2 ) = a2;
            } );
        Kokkos::fence();
    }
    void gal_apply_( GalCtx& G, const VVec& x, VVec& y, const bool add )
    {
        util::Timer timer( "s2_gal_apply" );
        gal_local_( G, x, G.t );
        h_.R[G.vl].s2_exchange_only( G.t );
        if ( add )
            lincomb_( y, { 1.0, 1.0 }, { y, G.t } );
        else
            linalg::assign( y, G.t );
    }
    /// unassembled (per-copy) chain operator of level vl: out = Pt R Pt A_{vl+1}^part Pt P Pt x + (I-Pt) A_rd^part (I-Pt) x
    void gal_chain_( GalCtx& G, const VVec& x, VVec& out )
    {
        const int vl   = G.vl;
        const int fine = h_.velocity_level;
        linalg::assign( G.u, x );
        gc_boundary_( vl, G.u, 1 );
        lincomb_( G.v, { 1.0, -1.0 }, { x, G.u } );
        linalg::assign( G.fw, ScalarType( 0 ) );
        linalg::apply( h_.P[vl], G.u, G.fw );
        gc_boundary_( vl + 1, G.fw, 1 );
        if ( vl + 1 == fine - 1 )
        {
            mfg_unasm_ = true; // through the hook: fused path, R without exchange
            linalg::apply( A_of( vl + 1 ), G.fw, G.fa );
            mfg_unasm_ = false;
        }
        else
            gal_local_( *gal_[vl + 1], G.fw, G.fa );
        gc_boundary_( vl + 1, G.fa, 1 );
        auto&      Ac = A_of( vl ); // not hooked while its own chain is evaluated
        const auto am = Ac.s2_apply_mode();
        const auto cm = Ac.s2_comm_mode();
        Ac.set_operator_apply_and_communication_modes( linalg::OperatorApplyMode::Replace,
                                                       linalg::OperatorCommunicationMode::SkipCommunication );
        linalg::apply( Ac, G.v, G.w );
        Ac.set_operator_apply_and_communication_modes( am, cm );
        linalg::assign( G.t, G.w );
        gc_boundary_( vl, G.t, 1 );
        lincomb_( out, { 1.0, -1.0 }, { G.w, G.t } );
        linalg::assign( G.t, ScalarType( 0 ) );
        h_.R[vl].s2_set_skip_comm( true );
        linalg::apply( h_.R[vl], G.fa, G.t );
        h_.R[vl].s2_set_skip_comm( false );
        gc_boundary_( vl, G.t, 1 );
        lincomb_( out, { 1.0, 1.0 }, { out, G.t } );
        Kokkos::fence();
    }
    void gal_probe_( GalCtx& G )
    {
        auto       st  = G.st;
        auto       pv  = G.p.grid_data();
        auto       out = G.q.grid_data();
        const long e0 = pv.extent( 0 ), e1 = pv.extent( 1 ), e2 = pv.extent( 2 ), e3 = pv.extent( 3 );
        for ( int col = 0; col < 27; ++col )
            for ( int k = 0; k < 3; ++k )
            {
                const int ca = col % 3, cb = ( col / 3 ) % 3, cc = col / 9;
                Kokkos::parallel_for(
                    "s2_gal_probe_set", Kokkos::MDRangePolicy< Kokkos::Rank< 5 > >( { 0, 0, 0, 0, 0 }, { e0, e1, e2, e3, 3L } ),
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, const long c ) {
                        pv( s, x, y, r, c ) =
                            ( c == k && x % 3 == ca && y % 3 == cb && r % 3 == cc ) ? ScalarType( 1 ) : ScalarType( 0 );
                    } );
                Kokkos::fence();
                gal_chain_( G, G.p, G.q );
                Kokkos::parallel_for(
                    "s2_gal_probe_get", Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { e0, e1, e2, e3 } ),
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                        const long mx = ( ( ca - x ) % 3 + 3 ) % 3, my = ( ( cb - y ) % 3 + 3 ) % 3, mr = ( ( cc - r ) % 3 + 3 ) % 3;
                        const long dx = mx == 2 ? -1 : mx, dy = my == 2 ? -1 : my, dr = mr == 2 ? -1 : mr;
                        const int  nb = static_cast< int >( ( dx + 1 ) + 3 * ( dy + 1 ) + 9 * ( dr + 1 ) );
                        for ( int kr = 0; kr < 3; ++kr )
                            st( s, x, y, r, kr * 81 + nb * 3 + k ) = out( s, x, y, r, kr );
                    } );
                Kokkos::fence();
            }
    }
    void gal_build_()
    {
        const auto gi   = []( const char* n, double d ) { const char* e = terra::s20_env( n ); return e ? std::atof( e ) : d; };
        const int  fine = h_.velocity_level;
        const int  fuse = static_cast< int >( gi( "S2_MFG_FUSE", 0 ) );
        const int  lmin = std::max( 1, static_cast< int >( gi( "S2_GAL_MIN", 1 ) ) );
        const int  chk  = static_cast< int >( gi( "S2_GAL_CHECK", 0 ) );
        if ( fuse <= 0 || static_cast< int >( mfg_.size() ) < fine || !mfg_[fine - 1] || !h_.A_c[fine - 1].has_apply_hook() )
        {
            util::logroot << "S2_GAL needs the S2_MFG hook on fine-1 and S2_MFG_FUSE=1: skipped" << std::endl;
            return;
        }
        util::Timer   timer( "s2_gal_build" );
        Kokkos::fence();
        MPI_Barrier( MPI_COMM_WORLD );
        Kokkos::Timer clock;
        if ( gal_.size() < static_cast< size_t >( fine + 1 ) )
            gal_.resize( fine + 1 );
        for ( int vl = fine - 2; vl >= lmin; --vl )
        {
            if ( !gal_[vl] )
            {
                auto g  = std::make_unique< GalCtx >();
                g->self = this;
                g->vl   = vl;
                const auto vc = [&]( const std::string& nm, int l ) {
                    return VVec( nm + std::to_string( vl ), *h_.domains[l], h_.ownership_mask[l] );
                };
                g->t  = vc( "gal_t", vl );
                g->u  = vc( "gal_u", vl );
                g->v  = vc( "gal_v", vl );
                g->w  = vc( "gal_w", vl );
                g->p  = vc( "gal_p", vl );
                g->q  = vc( "gal_q", vl );
                g->c  = vc( "gal_c", vl );
                g->fw = vc( "gal_fw", vl + 1 );
                {
                    const auto& om = h_.ownership_mask[vl + 1];
                    grid::Grid4DDataScalar< grid::NodeOwnershipFlag > all(
                        "gal_allown", om.extent( 0 ), om.extent( 1 ), om.extent( 2 ), om.extent( 3 ) );
                    Kokkos::deep_copy( all, grid::NodeOwnershipFlag::OWNED );
                    g->fa = VVec( "gal_fa" + std::to_string( vl ), *h_.domains[vl + 1], all );
                }
                const auto d = g->p.grid_data();
                g->st = Kokkos::View< double***** >( "s2_gal_st", d.extent( 0 ), d.extent( 1 ), d.extent( 2 ), d.extent( 3 ), 243 );
                gal_[vl] = std::move( g );
            }
            GalCtx& G = *gal_[vl];
            Kokkos::Timer lt;
            gal_probe_( G );
            if ( chk > 0 )
            {
                linalg::randomize( G.p );
                gal_chain_( G, G.p, G.q );
                h_.R[vl].s2_exchange_only( G.q );
                gal_local_( G, G.p, G.c );
                h_.R[vl].s2_exchange_only( G.c );
                lincomb_( G.c, { 1.0, -1.0 }, { G.c, G.q } );
                const double dn = std::sqrt( linalg::dot( G.c, G.c ) ), rn = std::sqrt( linalg::dot( G.q, G.q ) );
                util::logroot << "S2_GAL_CHECK vl " << vl << " |A_stencil x - chain x| / |chain x| = " << ( rn > 0 ? dn / rn : dn )
                              << " (|chain x| " << rn << ")" << std::endl;
            }
            // diagonal of the stored stencil (assembled) -> inverse diagonal
            {
                auto st = G.st;
                auto dd = G.t.grid_data();
                Kokkos::parallel_for(
                    "s2_gal_diag", Kokkos::MDRangePolicy< Kokkos::Rank< 5 > >( { 0, 0, 0, 0, 0 },
                                                                               { (long) dd.extent( 0 ), (long) dd.extent( 1 ),
                                                                                 (long) dd.extent( 2 ), (long) dd.extent( 3 ), 3L } ),
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, const long k ) {
                        dd( s, x, y, r, k ) = st( s, x, y, r, k * 81 + 13 * 3 + k );
                    } );
                Kokkos::fence();
                h_.R[vl].s2_exchange_only( G.t );
                auto   id  = h_.inverse_diagonals[vl].grid_data();
                double lmn = 1e300, lmx = -1e300, lsum = 0, cnt = 0, nneg = 0;
                Kokkos::parallel_reduce(
                    "s2_gal_diag_set", Kokkos::MDRangePolicy< Kokkos::Rank< 5 > >( { 0, 0, 0, 0, 0 },
                                                                                   { (long) dd.extent( 0 ), (long) dd.extent( 1 ),
                                                                                     (long) dd.extent( 2 ), (long) dd.extent( 3 ), 3L } ),
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, const long k, double& mn, double& mx,
                                   double& sm, double& n, double& ng ) {
                        const double d = dd( s, x, y, r, k ), o = id( s, x, y, r, k );
                        if ( d > 0 )
                        {
                            if ( o > 0 )
                            {
                                const double qq = Kokkos::log( d * o );
                                mn = qq < mn ? qq : mn;
                                mx = qq > mx ? qq : mx;
                                sm += qq;
                                n += 1;
                            }
                            id( s, x, y, r, k ) = ScalarType( 1.0 / d );
                        }
                        else
                            ng += 1;
                    },
                    Kokkos::Min< double >( lmn ), Kokkos::Max< double >( lmx ), lsum, cnt, nneg );
                Kokkos::fence();
                MPI_Allreduce( MPI_IN_PLACE, &lmn, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
                MPI_Allreduce( MPI_IN_PLACE, &lmx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
                MPI_Allreduce( MPI_IN_PLACE, &lsum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                MPI_Allreduce( MPI_IN_PLACE, &cnt, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                MPI_Allreduce( MPI_IN_PLACE, &nneg, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
                util::logroot << "S2_GAL vl " << vl << ": probed in " << lt.seconds() << " s; diag(chain) / diag(old) min "
                              << std::exp( lmn ) << " geo-mean " << std::exp( cnt > 0 ? lsum / cnt : 0.0 ) << " max "
                              << std::exp( lmx ) << " | non-positive " << nneg << std::endl;
            }
            h_.A_c[vl].set_apply_hook( &MonolithicStokesMultigrid::gal_tramp_, &G );
            if ( levels_[vl].smoother )
                levels_[vl].smoother->refresh_max_eigenvalue_estimate_in_next_solve();
        }
        Kokkos::fence();
        MPI_Barrier( MPI_COMM_WORLD );
        util::logroot << "S2_GAL chain levels " << fine - 2 << ".." << lmin << " built in " << clock.seconds() << " s" << std::endl;
        if ( gi( "S2_GAL_KEEP7", 1 ) <= 0 )
        {
            h_.A_c[fine - 1].set_apply_hook( nullptr, nullptr );
            util::logroot << "S2_GAL_KEEP7=0: matrix-free hook on vl " << fine - 1 << " dropped (setup only)" << std::endl;
        }
    }
    /// search2 CLEAN-H ch7 (S2_MFG_DIAG=1, needs S2_MFG_FUSE=1): exact diagonal of the hooked Galerkin operator by
    /// coloured probing (27 colours (x,y,r mod 3 in local subdomain indices) x 3 components = 81 hook applies, the
    /// Galerkin stencil spans +-1 coarse index): per-copy unassembled results (R without exchange) are read only at the
    /// copy's own probe colour, then summed over copies by one additive exchange. Replaces the smoother's (and every
    /// diag(A) user's) inverse diagonal on the hooked level; the Chebyshev bound is re-estimated in the next solve.
    /// =2: log the ratio only (diagonal unchanged).
    void mfg_probe_diag_( MfgCtx& W, const int mode )
    {
        static const int fuse = terra::s20_env( "S2_MFG_FUSE" ) ? std::atoi( terra::s20_env( "S2_MFG_FUSE" ) ) : 0;
        if ( fuse <= 0 )
        {
            util::logroot << "S2_MFG_DIAG needs S2_MFG_FUSE=1: skipped" << std::endl;
            return;
        }
        util::Timer timer( "s2_mfg_probe_diag" );
        const int vl  = W.vl;
        auto&     Ac  = A_of( vl );
        auto      acc = W.dacc.grid_data();
        auto      pv  = W.chk.grid_data();
        auto      out = W.chk2.grid_data();
        const long e0 = acc.extent( 0 ), e1 = acc.extent( 1 ), e2 = acc.extent( 2 ), e3 = acc.extent( 3 );
        linalg::assign( W.dacc, ScalarType( 0 ) );
        mfg_unasm_ = true;
        for ( int col = 0; col < 27; ++col )
            for ( int k = 0; k < 3; ++k )
            {
                const int ca = col % 3, cb = ( col / 3 ) % 3, cc = col / 9;
                Kokkos::parallel_for(
                    "s2_mfg_probe_set",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 5 > >( { 0, 0, 0, 0, 0 }, { e0, e1, e2, e3, 3L } ),
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, const long c ) {
                        pv( s, x, y, r, c ) =
                            ( c == k && x % 3 == ca && y % 3 == cb && r % 3 == cc ) ? ScalarType( 1 ) : ScalarType( 0 );
                    } );
                Kokkos::fence();
                linalg::apply( Ac, W.chk, W.chk2 );
                Kokkos::parallel_for(
                    "s2_mfg_probe_get",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { e0, e1, e2, e3 } ),
                    KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                        if ( x % 3 == ca && y % 3 == cb && r % 3 == cc )
                            acc( s, x, y, r, k ) += out( s, x, y, r, k );
                    } );
                Kokkos::fence();
            }
        mfg_unasm_ = false;
        // one additive exchange: R (Add) of a zero fine vector into the per-copy partials
        linalg::assign( W.fu, ScalarType( 0 ) );
        h_.R[vl].set_operator_apply_mode( linalg::OperatorApplyMode::Add );
        linalg::apply( h_.R[vl], W.fu, W.dacc );
        h_.R[vl].set_operator_apply_mode( linalg::OperatorApplyMode::Replace );
        auto       id  = h_.inverse_diagonals[vl].grid_data();
        double     lmn = 1e300, lmx = -1e300, lsum = 0, cnt = 0, nneg = 0;
        const bool rep = mode == 1;
        Kokkos::parallel_reduce(
            "s2_mfg_probe_ratio",
            Kokkos::MDRangePolicy< Kokkos::Rank< 5 > >( { 0, 0, 0, 0, 0 }, { e0, e1, e2, e3, 3L } ),
            KOKKOS_LAMBDA( const long s, const long x, const long y, const long r, const long c, double& mn, double& mx,
                           double& sm, double& n, double& ng ) {
                const double d = acc( s, x, y, r, c ), o = id( s, x, y, r, c );
                if ( o > 0 && d > 0 )
                {
                    const double q = Kokkos::log( d * o ); // log( d_galerkin / d_rediscretised )
                    mn = q < mn ? q : mn;
                    mx = q > mx ? q : mx;
                    sm += q;
                    n += 1;
                    if ( rep )
                        id( s, x, y, r, c ) = ScalarType( 1.0 / d );
                }
                else if ( o > 0 )
                    ng += 1;
            },
            Kokkos::Min< double >( lmn ), Kokkos::Max< double >( lmx ), lsum, cnt, nneg );
        Kokkos::fence();
        MPI_Allreduce( MPI_IN_PLACE, &lmn, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &lmx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &lsum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &cnt, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &nneg, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        util::logroot << "S2_MFG_DIAG vl " << vl << " mode " << mode << ": diag(R A_f P) / diag(rediscretised) min "
                      << std::exp( lmn ) << " geo-mean " << std::exp( cnt > 0 ? lsum / cnt : 0.0 ) << " max "
                      << std::exp( lmx ) << " | non-positive probed " << nneg << " of " << cnt + nneg
                      << ( rep ? " -> inverse diagonal replaced" : " (log only)" ) << std::endl;
    }

    /// agent GC (--stokes-mono-diag 2): Galerkin consistency of every coarse level against the next finer one
    /// (A_c x vs R A_f P x, B_c u vs Rp B_f P u, G_c p vs R G_f Pp p, interior and free-slip admissible test vectors),
    /// and power estimates of lambda_max(D^-1 A) and lambda_max(M^-1 S~) per level vs the bounds the cycle uses.
    void diagnose_galerkin()
    {
        const int fine = h_.velocity_level;
        for ( int vl = 1; vl < fine; ++vl )
        {
            auto& L = levels_[vl];
            auto& F = levels_[vl + 1];
            for ( int mode = 0; mode < 2; ++mode )
            {
                // A
                linalg::randomize( L.c_w );
                gc_boundary_( vl, L.c_w, mode );
                linalg::apply( A_of( vl ), L.c_w, L.c_y );
                linalg::assign( F.c_w, ScalarType( 0 ) );
                linalg::apply( h_.P[vl], L.c_w, F.c_w );
                linalg::apply( A_of( vl + 1 ), F.c_w, F.c_y );
                linalg::apply( h_.R[vl], F.c_y, L.c_g );
                const double eA_c = linalg::dot( L.c_w, L.c_y ), eA_f = linalg::dot( F.c_w, F.c_y );
                const double adj1 = linalg::dot( L.c_g, L.c_w );
                gc_boundary_( vl, L.c_y, mode );
                gc_boundary_( vl, L.c_g, mode );
                const double nA = std::sqrt( linalg::dot( L.c_g, L.c_g ) );
                lincomb_( L.c_y, { 1.0, -1.0 }, { L.c_y, L.c_g } );
                const double dA = std::sqrt( linalg::dot( L.c_y, L.c_y ) );
                // B: velocity vl -> pressure vl-1 vs Rp B_f P
                linalg::randomize( L.c_w );
                gc_boundary_( vl, L.c_w, mode );
                linalg::apply( B_of( vl ), L.c_w, L.c_r );
                linalg::assign( F.c_w, ScalarType( 0 ) );
                linalg::apply( h_.P[vl], L.c_w, F.c_w );
                linalg::apply( B_of( vl + 1 ), F.c_w, F.c_r );
                linalg::apply( *F.Rp, F.c_r, L.c_d );
                const double nB = std::sqrt( linalg::dot( L.c_d, L.c_d ) );
                lincomb_( L.c_d, { 1.0, -1.0 }, { L.c_r, L.c_d } );
                const double dB = std::sqrt( linalg::dot( L.c_d, L.c_d ) );
                // G: pressure vl-1 -> velocity vl vs R G_f Pp
                linalg::randomize( L.c_x );
                linalg::apply( G_of( vl ), L.c_x, L.c_y );
                linalg::assign( F.c_x, ScalarType( 0 ) );
                linalg::apply( Pp_, L.c_x, F.c_x );
                linalg::apply( G_of( vl + 1 ), F.c_x, F.c_g );
                linalg::apply( h_.R[vl], F.c_g, L.c_g );
                gc_boundary_( vl, L.c_y, mode );
                gc_boundary_( vl, L.c_g, mode );
                const double nG = std::sqrt( linalg::dot( L.c_g, L.c_g ) );
                lincomb_( L.c_y, { 1.0, -1.0 }, { L.c_y, L.c_g } );
                const double dG = std::sqrt( linalg::dot( L.c_y, L.c_y ) );
                util::logroot << "GC galerkin vl " << vl << ( mode == 0 ? " interior " : " tangential " ) << "| A_c x - R A_f P x | rel "
                              << dA / nA << " energy x.A_c x / (Px).A_f(Px) " << eA_c / eA_f << " <R A P x,x>/(Px.A_f Px) "
                              << adj1 / eA_f << " | B rel " << dB / nB << " | G rel " << dG / nG << std::endl;
            }
        }
        // hourglass pattern (1-point wedge: (xi - 1/3) zeta = period-3 lateral colouring x radial alternation),
        // tangential (e_z x n), in the top lid_frac of the shell: D^-1 A quotient on each level, E_c / E_f to the next
        // level and to the finest level (prolongation chain).
        for ( int vl = 1; vl <= fine; ++vl )
        {
            for ( const double lid : { 0.2, 1.0 } )
            {
                auto& L = levels_[vl];
                gc_hourglass_( vl, L.c_w, lid );
                gc_boundary_( vl, L.c_w, 1 );
                linalg::apply( A_of( vl ), L.c_w, L.c_y );
                const double Ec = linalg::dot( L.c_w, L.c_y );
                // z.D z with D = 1 / inverse diagonal
                {
                    auto z = L.c_w.grid_data(), w = L.c_g.grid_data(), id = h_.inverse_diagonals[vl].grid_data();
                    const auto pol = Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 },
                        { static_cast< long >( h_.boundary_mask[vl].extent( 0 ) ), static_cast< long >( h_.boundary_mask[vl].extent( 1 ) ),
                          static_cast< long >( h_.boundary_mask[vl].extent( 2 ) ), static_cast< long >( h_.boundary_mask[vl].extent( 3 ) ) } );
                    Kokkos::parallel_for(
                        "gc_zd", pol, KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                            for ( int k = 0; k < 3; ++k )
                                w( s, x, y, r, k ) = id( s, x, y, r, k ) != 0 ? z( s, x, y, r, k ) / id( s, x, y, r, k ) : 0;
                        } );
                    Kokkos::fence();
                }
                const double Dq = linalg::dot( L.c_w, L.c_g );
                double       Enext = 0, Efine = 0;
                if ( vl < fine )
                {
                    for ( int m = vl; m < fine; ++m )
                    {
                        auto& Nx = levels_[m + 1];
                        linalg::assign( Nx.c_w, ScalarType( 0 ) );
                        linalg::apply( h_.P[m], levels_[m].c_w, Nx.c_w );
                        if ( m == vl || m + 1 == fine )
                        {
                            linalg::apply( A_of( m + 1 ), Nx.c_w, Nx.c_y );
                            const double e = linalg::dot( Nx.c_w, Nx.c_y );
                            if ( m == vl )
                                Enext = e;
                            if ( m + 1 == fine )
                                Efine = e;
                        }
                    }
                }
                util::logroot << "GC hourglass vl " << vl << " lid " << lid << ": zAz/zDz " << Ec / Dq << " | E_c/E_next "
                              << ( vl < fine ? Ec / Enext : 1.0 ) << " E_c/E_fine " << ( vl < fine ? Ec / Efine : 1.0 ) << std::endl;
            }
        }
        for ( int vl = 1; vl <= fine; ++vl )
        {
            auto& L = levels_[vl];
            linalg::DiagonallyScaledOperator< ViscousT > op( A_of( vl ), h_.inverse_diagonals[vl] );
            const double la = linalg::solvers::power_iteration( op, h_.tmp_mg[vl], h_.tmp_mg_2[vl], 50 );
            // lambda_max(M^-1 S~), S~ = B A_hat^-1 G (the cycle's smoother from zero), M^-1 = inv_mass
            PVec mass( "gc_mass", *h_.domains[vl - 1], h_.ownership_mask[vl - 1] );
            linalg::assign( mass, L.inv_mass );
            linalg::invert_entries( mass );
            linalg::randomize( L.c_d );
            double lam = 0, lam_rq = 0;
            for ( int it = 0; it < 30; ++it )
            {
                const double nq = std::sqrt( linalg::dot( L.c_d, L.c_d ) );
                lincomb_( L.c_d, { 1.0 / nq }, { L.c_d } );
                linalg::apply( G_of( vl ), L.c_d, L.c_g );
                smooth_from_zero( vl, L.c_y, L.c_g );
                linalg::apply( B_of( vl ), L.c_y, L.c_t );  // S~ q
                linalg::assign( L.c_z, L.c_d );
                linalg::scale_in_place( L.c_z, mass );       // M q
                lam_rq = linalg::dot( L.c_d, L.c_t ) / linalg::dot( L.c_d, L.c_z );
                linalg::assign( L.c_d, L.c_t );
                linalg::scale_in_place( L.c_d, L.inv_mass ); // M^-1 S~ q
                // remove the constant (kernel of S~)
                const double mean = linalg::dot( L.c_d, L.ones ) / linalg::dot( L.ones, L.ones );
                lincomb_( L.c_d, { 1.0, -mean }, { L.c_d, L.ones } );
                lam = lam_rq;
            }
            double lused = s_.pressure_lambda_max;
            if ( vl - 1 < static_cast< int >( s_.pressure_lambda_levels.size() ) && s_.pressure_lambda_levels[vl - 1] > 0 )
                lused = s_.pressure_lambda_levels[vl - 1];
            util::logroot << "GC bounds vl " << vl << ": lambda_max(D^-1 A) 50-it power " << la << " (Chebyshev uses lmax factor "
                          << s_.smoother_lmax << ", lmin factor " << s_.smoother_lmin << " x its own " << s_.smoother_power_iterations
                          << "-it estimate) | lambda_max(M^-1 S~) 30-it Rayleigh " << lam << " (used " << lused << ")" << std::endl;
        }
    }

    // ===================== agent GC: two-grid, smoother and coarse-Schur diagnostics (--stokes-mono-diag 3) ==========
    struct GcWork
    {
        VVec e, t, f0, r, z, d, q, x, rot[3];
        PVec p, g0, pt, pr, px, dm, dinv;
        bool rot_ok = false;
        std::vector< VVec > zu, qu;
        std::vector< PVec > zp, qp;
    };
    std::map< int, GcWork > gc_w_;
    GcWork& gc_work_( const int vl )
    {
        auto it = gc_w_.find( vl );
        if ( it != gc_w_.end() )
            return it->second;
        GcWork     w;
        const auto vs = [&]( const char* n ) {
            return VVec( std::string( "gc_" ) + n + std::to_string( vl ), *h_.domains[vl], h_.ownership_mask[vl] );
        };
        const auto ps = [&]( const char* n ) {
            return PVec( std::string( "gc_" ) + n + std::to_string( vl ), *h_.domains[vl - 1], h_.ownership_mask[vl - 1] );
        };
        w.e  = vs( "e" );
        w.t  = vs( "t" );
        w.f0 = vs( "f0" );
        w.r  = vs( "r" );
        w.z  = vs( "z" );
        w.d  = vs( "d" );
        w.q  = vs( "q" );
        w.x  = vs( "x" );
        for ( int k = 0; k < 3; ++k )
            w.rot[k] = vs( "rot" );
        w.p    = ps( "p" );
        w.g0   = ps( "g0" );
        w.pt   = ps( "pt" );
        w.pr   = ps( "pr" );
        w.px   = ps( "px" );
        w.dm   = ps( "dm" );
        w.dinv = ps( "dinv" );
        linalg::assign( w.f0, ScalarType( 0 ) );
        linalg::assign( w.g0, ScalarType( 0 ) );
        // rigid rotations (fs/fs null space without the penalty), Euclidean-orthonormalised
        const bool fsfs =
            grid::shell::get_boundary_condition_flag( h_.bcs, grid::shell::ShellBoundaryFlag::CMB ) ==
                grid::shell::BoundaryConditionFlag::FREESLIP &&
            grid::shell::get_boundary_condition_flag( h_.bcs, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                grid::shell::BoundaryConditionFlag::FREESLIP;
        if ( fsfs )
        {
            for ( int k = 0; k < 3; ++k )
            {
                auto       d  = w.rot[k].grid_data();
                auto       cs = h_.coords_shell[vl];
                auto       cr = h_.coords_radii[vl];
                const auto pol = Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 },
                    { static_cast< long >( h_.boundary_mask[vl].extent( 0 ) ), static_cast< long >( h_.boundary_mask[vl].extent( 1 ) ),
                      static_cast< long >( h_.boundary_mask[vl].extent( 2 ) ), static_cast< long >( h_.boundary_mask[vl].extent( 3 ) ) } );
                Kokkos::parallel_for(
                    "gc_rot", pol, KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                        double X[3];
                        for ( int c = 0; c < 3; ++c )
                            X[c] = cs( s, x, y, c ) * cr( s, r );
                        // e_k x X
                        const int    a = ( k + 1 ) % 3, b = ( k + 2 ) % 3;
                        double       v[3] = { 0, 0, 0 };
                        v[a]              = -X[b];
                        v[b]              = X[a];
                        for ( int c = 0; c < 3; ++c )
                            d( s, x, y, r, c ) = static_cast< ScalarType >( v[c] );
                    } );
                Kokkos::fence();
                for ( int j = 0; j < k; ++j )
                {
                    const double c = linalg::dot( w.rot[k], w.rot[j] );
                    lincomb_( w.rot[k], { 1.0, -c }, { w.rot[k], w.rot[j] } );
                }
                const double n = std::sqrt( linalg::dot( w.rot[k], w.rot[k] ) );
                lincomb_( w.rot[k], { 1.0 / n }, { w.rot[k] } );
            }
            w.rot_ok = true;
        }
        // D = sqrt(inv_mass) and D^-1 (pressure preconditioner scaling for the Schur Lanczos)
        {
            auto im = levels_[vl].inv_mass.grid_data();
            auto dm = w.dm.grid_data();
            auto di = w.dinv.grid_data();
            Kokkos::parallel_for(
                "gc_dm",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 },
                    { static_cast< long >( im.extent( 0 ) ), static_cast< long >( im.extent( 1 ) ), static_cast< long >( im.extent( 2 ) ),
                      static_cast< long >( im.extent( 3 ) ) } ),
                KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                    const double v = static_cast< double >( im( s, x, y, r ) );
                    dm( s, x, y, r ) = static_cast< ScalarType >( v > 0 ? Kokkos::sqrt( v ) : 0.0 );
                    di( s, x, y, r ) = static_cast< ScalarType >( v > 0 ? 1.0 / Kokkos::sqrt( v ) : 0.0 );
                } );
            Kokkos::fence();
        }
        return gc_w_.emplace( vl, std::move( w ) ).first->second;
    }
    void gc_proj_rot_( GcWork& w, VVec& v )
    {
        if ( !w.rot_ok )
            return;
        for ( int k = 0; k < 3; ++k )
        {
            const double c = linalg::dot( v, w.rot[k] );
            lincomb_( v, { 1.0, -c }, { v, w.rot[k] } );
        }
    }
    void gc_proj_mean_( const int vl, PVec& p, const PVec* n = nullptr )
    {
        const PVec&  o = n ? *n : levels_[vl].ones;
        const double c = linalg::dot( p, o ) / linalg::dot( o, o );
        lincomb_( p, { 1.0, -c }, { p, o } );
    }
    double gc_anorm_( const int vl, const VVec& v, VVec& tmp )
    {
        linalg::apply( A_of( vl ), v, tmp );
        return std::sqrt( std::max( 0.0, static_cast< double >( linalg::dot( v, tmp ) ) ) );
    }
    /// x = A^-1 b on level vl by CG preconditioned with the level's velocity smoother (from zero); returns its.
    int gc_pcg_( const int vl, VVec& x, const VVec& b, const double tol, const int maxit, double* relres = nullptr )
    {
        auto& w = gc_work_( vl );
        linalg::assign( x, ScalarType( 0 ) );
        linalg::assign( w.r, b );
        gc_proj_rot_( w, w.r );
        const double b0 = std::sqrt( linalg::dot( w.r, w.r ) );
        if ( !( b0 > 0 ) )
            return 0;
        smooth_from_zero( vl, w.z, w.r );
        gc_proj_rot_( w, w.z );
        linalg::assign( w.d, w.z );
        double rz = linalg::dot( w.r, w.z );
        int    it = 0;
        double rr = 1;
        for ( it = 1; it <= maxit; ++it )
        {
            linalg::apply( A_of( vl ), w.d, w.q );
            const double dq = linalg::dot( w.d, w.q );
            if ( !( dq > 0 ) )
                break;
            const double a = rz / dq;
            lincomb_( x, { 1.0, a }, { x, w.d } );
            lincomb_( w.r, { 1.0, -a }, { w.r, w.q } );
            rr = std::sqrt( linalg::dot( w.r, w.r ) ) / b0;
            if ( rr < tol )
                break;
            smooth_from_zero( vl, w.z, w.r );
            gc_proj_rot_( w, w.z );
            const double rzn = linalg::dot( w.r, w.z );
            lincomb_( w.d, { 1.0, rzn / rz }, { w.z, w.d } );
            rz = rzn;
        }
        gc_proj_rot_( w, x );
        if ( relres )
            *relres = rr;
        return it;
    }
    /// velocity smoothing step with zero right-hand side: e <- S e
    void gc_vsmooth_( const int vl, VVec& e )
    {
        auto& L = levels_[vl];
        auto& w = gc_work_( vl );
        if ( is_bs( vl ) )
        {
            linalg::apply( A_of( vl ), e, w.t );
            smooth_from_zero( vl, w.q, w.t );
            lincomb_( e, { 1.0, -1.0 }, { e, w.q } );
            return;
        }
        L.smoother->solve_impl( A_of( vl ), e, w.f0 );
    }
    /// Stokes residual 2-norm of (u, p) with zero right-hand side on level vl
    double gc_kres_( const int vl, const VVec& u, const PVec& p )
    {
        auto& w = gc_work_( vl );
        apply_AG( vl, w.t, u, p );
        linalg::apply( B_of( vl ), u, w.pt );
        return std::sqrt( linalg::dot( w.t, w.t ) + linalg::dot( w.pt, w.pt ) );
    }
    /// (u, p) = K^-1 (f, g) on level vl by GCR(m) preconditioned by the cycle on vl; returns the relative residual.
    double gc_gcr_( const int vl, VVec& u, PVec& p, const VVec& f, const PVec& g, const int m )
    {
        auto& w = gc_work_( vl );
        if ( static_cast< int >( w.zu.size() ) < m )
        {
            for ( int i = static_cast< int >( w.zu.size() ); i < m; ++i )
            {
                w.zu.emplace_back( "gc_zu" + std::to_string( i ), *h_.domains[vl], h_.ownership_mask[vl] );
                w.qu.emplace_back( "gc_qu" + std::to_string( i ), *h_.domains[vl], h_.ownership_mask[vl] );
                w.zp.emplace_back( "gc_zp" + std::to_string( i ), *h_.domains[vl - 1], h_.ownership_mask[vl - 1] );
                w.qp.emplace_back( "gc_qp" + std::to_string( i ), *h_.domains[vl - 1], h_.ownership_mask[vl - 1] );
            }
        }
        linalg::assign( u, ScalarType( 0 ) );
        linalg::assign( p, ScalarType( 0 ) );
        linalg::assign( w.t, f );
        linalg::assign( w.pt, g );
        gc_proj_mean_( vl, w.pt );
        const double r0 = std::sqrt( linalg::dot( w.t, w.t ) + linalg::dot( w.pt, w.pt ) );
        double       rr = 1;
        for ( int i = 0; i < m; ++i )
        {
            linalg::assign( w.zu[i], ScalarType( 0 ) );
            linalg::assign( w.zp[i], ScalarType( 0 ) );
            cycle( vl, w.zu[i], w.zp[i], w.t, w.pt, true );
            gc_proj_mean_( vl, w.zp[i] );
            apply_AG( vl, w.qu[i], w.zu[i], w.zp[i] );
            linalg::apply( B_of( vl ), w.zu[i], w.qp[i] );
            for ( int j = 0; j < i; ++j )
            {
                const double h = linalg::dot( w.qu[i], w.qu[j] ) + linalg::dot( w.qp[i], w.qp[j] );
                lincomb_( w.qu[i], { 1.0, -h }, { w.qu[i], w.qu[j] } );
                lincomb_( w.qp[i], { 1.0, -h }, { w.qp[i], w.qp[j] } );
                lincomb_( w.zu[i], { 1.0, -h }, { w.zu[i], w.zu[j] } );
                lincomb_( w.zp[i], { 1.0, -h }, { w.zp[i], w.zp[j] } );
            }
            const double nq = std::sqrt( linalg::dot( w.qu[i], w.qu[i] ) + linalg::dot( w.qp[i], w.qp[i] ) );
            if ( !( nq > 0 ) || !std::isfinite( nq ) )
                break;
            lincomb_( w.qu[i], { 1.0 / nq }, { w.qu[i] } );
            lincomb_( w.qp[i], { 1.0 / nq }, { w.qp[i] } );
            lincomb_( w.zu[i], { 1.0 / nq }, { w.zu[i] } );
            lincomb_( w.zp[i], { 1.0 / nq }, { w.zp[i] } );
            const double a = linalg::dot( w.t, w.qu[i] ) + linalg::dot( w.pt, w.qp[i] );
            lincomb_( u, { 1.0, a }, { u, w.zu[i] } );
            lincomb_( p, { 1.0, a }, { p, w.zp[i] } );
            lincomb_( w.t, { 1.0, -a }, { w.t, w.qu[i] } );
            lincomb_( w.pt, { 1.0, -a }, { w.pt, w.qp[i] } );
            rr = std::sqrt( linalg::dot( w.t, w.t ) + linalg::dot( w.pt, w.pt ) ) / r0;
            if ( rr < 1e-6 )
                break;
        }
        return rr;
    }
    /// Sturm count of eigenvalues < x of the symmetric tridiagonal (a, b)
    static int gc_sturm_( const std::vector< double >& a, const std::vector< double >& b, const double x )
    {
        int    c = 0;
        double q = 1;
        for ( size_t i = 0; i < a.size(); ++i )
        {
            q = a[i] - x - ( i > 0 ? b[i - 1] * b[i - 1] / ( q != 0 ? q : 1e-300 ) : 0.0 );
            if ( q < 0 )
                ++c;
        }
        return c;
    }
    static double gc_tri_eig_( const std::vector< double >& a, const std::vector< double >& b, const int k )
    {
        double lo = 1e300, hi = -1e300;
        for ( size_t i = 0; i < a.size(); ++i )
        {
            const double r = ( i > 0 ? std::abs( b[i - 1] ) : 0.0 ) + ( i + 1 < a.size() ? std::abs( b[i] ) : 0.0 );
            lo = std::min( lo, a[i] - r );
            hi = std::max( hi, a[i] + r );
        }
        for ( int it = 0; it < 200; ++it )
        {
            const double m = 0.5 * ( lo + hi );
            if ( gc_sturm_( a, b, m ) > k )
                hi = m;
            else
                lo = m;
        }
        return 0.5 * ( lo + hi );
    }
    /// subdomain-consistent random vectors (randomize gives independent values on duplicated interface nodes)
    void gc_rand_v_( const int vl, VVec& v )
    {
        auto& w = gc_work_( vl );
        linalg::randomize( w.q );
        linalg::apply( A_of( vl ), w.q, v );
        linalg::scale_in_place( v, h_.inverse_diagonals[vl] );
    }
    void gc_rand_p_( const int vl, PVec& p )
    {
        auto& w = gc_work_( vl );
        linalg::randomize( w.q );
        linalg::apply( B_of( vl ), w.q, p );
    }
    void diagnose_twogrid()
    {
        const int fine = h_.velocity_level;
        const int NIT  = 12;
        // ---- consistency with subdomain-consistent test vectors: R vs P^T, A_c vs P^T A_f P ----
        for ( int c = std::max( 1, fine - 4 ); c < fine; ++c )
        {
            const int f  = c + 1;
            auto&     wf = gc_work_( f );
            auto&     wc = gc_work_( c );
            gc_rand_v_( c, wc.x );
            gc_rand_v_( f, wf.x );
            // <R r, x> vs <r, P x>, r = wf.x
            linalg::apply( h_.R[c], wf.x, wc.e );
            const double rx = linalg::dot( wc.e, wc.x );
            linalg::assign( wf.e, ScalarType( 0 ) );
            linalg::apply( h_.P[c], wc.x, wf.e );
            const double rpx = linalg::dot( wf.x, wf.e );
            // energies and A_c x vs R A_f P x
            linalg::apply( A_of( c ), wc.x, wc.e );
            const double ec = linalg::dot( wc.x, wc.e );
            linalg::apply( A_of( f ), wf.e, wf.t );
            const double ef = linalg::dot( wf.e, wf.t );
            linalg::apply( h_.R[c], wf.t, wc.t );
            lincomb_( wc.t, { 1.0, -1.0 }, { wc.t, wc.e } );
            const double rel = std::sqrt( linalg::dot( wc.t, wc.t ) / linalg::dot( wc.e, wc.e ) );
            util::logroot << "GC consistent vl " << c << ": <R r,x>/<r,P x> " << rx / rpx << " | x.A_c x / Px.A_f Px " << ec / ef
                          << " | |A_c x - R A_f P x| / |A_c x| " << rel << std::endl;
        }
        // ---- (a) two-grid convergence factors f -> f-1 in isolation (exact-ish coarse solves) ----
        for ( int f = fine - 1; f >= std::max( 2, fine - 2 ); --f )
        {
            const int c  = f - 1;
            auto&     wf = gc_work_( f );
            auto&     wc = gc_work_( c );
            auto&     Lf = levels_[f];
            // velocity block: e <- S (I - P A_c^-1 R A) S e, and the variants without pre / with only CGC
            for ( int variant = 0; variant < 3; ++variant )
            {
                gc_rand_v_( f, wf.e );
                gc_boundary_( f, wf.e, 1 );
                gc_proj_rot_( wf, wf.e );
                double rho = 0, rho_prev = 0, pcg_res = 0;
                int    pcg_its = 0;
                for ( int it = 0; it < NIT; ++it )
                {
                    const double n0 = gc_anorm_( f, wf.e, wf.t );
                    lincomb_( wf.e, { 1.0 / n0 }, { wf.e } );
                    if ( variant != 1 )
                        gc_vsmooth_( f, wf.e );
                    // coarse correction
                    linalg::apply( A_of( f ), wf.e, wf.t );
                    lincomb_( wf.t, { -1.0 }, { wf.t } );
                    linalg::apply( h_.R[c], wf.t, wc.f0 ); // borrow coarse f0 as the coarse rhs
                    pcg_its = gc_pcg_( c, wc.x, wc.f0, 1e-5, 600, &pcg_res );
                    linalg::assign( wc.f0, ScalarType( 0 ) );
                    linalg::apply( h_.P[c], wc.x, wf.e );
                    if ( variant != 2 )
                        gc_vsmooth_( f, wf.e );
                    gc_proj_rot_( wf, wf.e );
                    rho_prev = rho;
                    rho      = gc_anorm_( f, wf.e, wf.t );
                }
                util::logroot << "GC twogrid vel vl " << f << "->" << c << " "
                              << ( variant == 0 ? "S-CGC-S" : variant == 1 ? "CGC-S  " : "S-CGC  " ) << ": A-norm factor "
                              << rho << " (prev " << rho_prev << "), coarse PCG " << pcg_its << " its rel res " << pcg_res
                              << std::endl;
            }
            // velocity smoothing rate on random (rough) error, A-norm, one step
            {
                gc_rand_v_( f, wf.e );
                gc_boundary_( f, wf.e, 1 );
                gc_proj_rot_( wf, wf.e );
                const double n0 = gc_anorm_( f, wf.e, wf.t );
                gc_vsmooth_( f, wf.e );
                const double n1 = gc_anorm_( f, wf.e, wf.t );
                util::logroot << "GC smooth vel vl " << f << ": random error A-norm reduction per step " << n1 / n0 << std::endl;
            }
            // full Stokes: (u, p) <- Uzawa_post (I - P_s K_c^-1 R_s K) Uzawa_pre (u, p), K_c^-1 = 30 cycles on c
            for ( int variant = 0; variant < 2; ++variant )
            {
                gc_rand_v_( f, wf.e );
                gc_boundary_( f, wf.e, 1 );
                gc_proj_rot_( wf, wf.e );
                gc_rand_p_( f, wf.p );
                gc_proj_mean_( f, wf.p );
                double rho = 0, rho_prev = 0, cres = 0;
                for ( int it = 0; it < NIT; ++it )
                {
                    const double n0 = gc_kres_( f, wf.e, wf.p );
                    lincomb_( wf.e, { 1.0 / n0 }, { wf.e } );
                    lincomb_( wf.p, { 1.0 / n0 }, { wf.p } );
                    if ( variant == 0 )
                        for ( int s = 0; s < s_.sweeps; ++s )
                            uzawa( f, wf.e, wf.p, wf.f0, wf.g0, true );
                    // residual, restricted
                    apply_AG( f, wf.r, wf.e, wf.p );
                    lincomb_( wf.r, { -1.0 }, { wf.r } );
                    linalg::apply( B_of( f ), wf.e, wf.pr );
                    lincomb_( wf.pr, { -1.0 }, { wf.pr } );
                    linalg::apply( h_.R[c], wf.r, wc.r );
                    linalg::apply( *Lf.Rp, wf.pr, wc.pr );
                    gc_proj_mean_( c, wc.pr );
                    // coarse solve: GCR(30) on K_c preconditioned by the cycle on c (from zero)
                    cres = gc_gcr_( c, wc.x, wc.px, wc.r, wc.pr, 30 );
                    linalg::apply( h_.P[c], wc.x, wf.e );
                    linalg::apply( Pp_, wc.px, wf.p );
                    for ( int s = 0; s < s_.sweeps; ++s )
                        uzawa( f, wf.e, wf.p, wf.f0, wf.g0, false );
                    gc_proj_rot_( wf, wf.e );
                    gc_proj_mean_( f, wf.p );
                    rho_prev = rho;
                    rho      = gc_kres_( f, wf.e, wf.p );
                }
                util::logroot << "GC twogrid stokes vl " << f << "->" << c << " " << ( variant == 0 ? "U-CGC-U" : "CGC-U  " )
                              << ": residual factor " << rho << " (prev " << rho_prev << "), coarse GCR(30) rel res " << cres
                              << std::endl;
            }
            // Uzawa smoothing rate on random (rough) error, Stokes residual norm, one forward + one backward sweep
            {
                gc_rand_v_( f, wf.e );
                gc_boundary_( f, wf.e, 1 );
                gc_proj_rot_( wf, wf.e );
                gc_rand_p_( f, wf.p );
                gc_proj_mean_( f, wf.p );
                const double n0 = gc_kres_( f, wf.e, wf.p );
                uzawa( f, wf.e, wf.p, wf.f0, wf.g0, true );
                const double n1 = gc_kres_( f, wf.e, wf.p );
                uzawa( f, wf.e, wf.p, wf.f0, wf.g0, false );
                const double n2 = gc_kres_( f, wf.e, wf.p );
                util::logroot << "GC smooth stokes vl " << f << ": random error residual reduction fwd " << n1 / n0
                              << " fwd+bwd " << n2 / n0 << std::endl;
            }
        }
        // ---- (c) coarse Schur spectrum: eig( D B A^-1 G D ), D = (lumped 1/eta pressure mass)^-1/2 ----
        for ( int vl = fine - 2; vl >= std::max( 1, fine - 3 ); --vl )
        {
            auto&               w = gc_work_( vl );
            const int           m = 20;
            std::vector< double > al, be;
            // q0 random, orthogonal to the null vector n = D^-1 1
            gc_rand_p_( vl, w.p );
            gc_proj_mean_( vl, w.p, &w.dinv );
            double nq = std::sqrt( linalg::dot( w.p, w.p ) );
            lincomb_( w.p, { 1.0 / nq }, { w.p } );
            linalg::assign( w.px, ScalarType( 0 ) ); // q_{j-1}
            double beta = 0;
            int    pits = 0, pmax = 0;
            for ( int j = 0; j < m; ++j )
            {
                // pt = D B A^-1 G D q
                linalg::assign( w.pt, w.p );
                linalg::scale_in_place( w.pt, w.dm );
                linalg::apply( G_of( vl ), w.pt, w.r );
                linalg::assign( w.e, w.r );
                const int its = gc_pcg_( vl, w.x, w.e, 1e-6, 3000 );
                pits += its;
                pmax = std::max( pmax, its );
                linalg::apply( B_of( vl ), w.x, w.pt );
                linalg::scale_in_place( w.pt, w.dm );
                gc_proj_mean_( vl, w.pt, &w.dinv );
                const double a = linalg::dot( w.pt, w.p );
                lincomb_( w.pt, { 1.0, -a, -beta }, { w.pt, w.p, w.px } );
                // full reorthogonalisation is not kept (m small); one local re-orthogonalisation
                const double a2 = linalg::dot( w.pt, w.p );
                lincomb_( w.pt, { 1.0, -a2 }, { w.pt, w.p } );
                al.push_back( a + a2 );
                beta = std::sqrt( linalg::dot( w.pt, w.pt ) );
                if ( !( beta > 0 ) || j == m - 1 )
                    break;
                be.push_back( beta );
                linalg::assign( w.px, w.p );
                lincomb_( w.p, { 1.0 / beta }, { w.pt } );
            }
            be.resize( al.size() > 0 ? al.size() - 1 : 0 );
            const int    n    = static_cast< int >( al.size() );
            const double emin = gc_tri_eig_( al, be, 0 ), emin2 = gc_tri_eig_( al, be, std::min( 1, n - 1 ) );
            const double emax = gc_tri_eig_( al, be, n - 1 );
            util::logroot << "GC schur vl " << vl << ": Lanczos " << n << " steps on M^-1 B A^-1 G: lambda_min " << emin
                          << " (2nd " << emin2 << ") lambda_max " << emax << " cond " << emax / emin << " | inner PCG avg "
                          << pits / std::max( 1, n ) << " max " << pmax << " its" << std::endl;
        }
    }

    /// (agent HS) symmetric Lanczos (m steps) on dm Op dm, dm = sqrt(inverse lumped 1/eta pressure mass) of level vl, i.e.
    /// on M^-1 Op in the M inner product; Op(out, in) on pressure vectors; constants (dinv in scaled form) projected out.
    void hs_lanczos_( const int vl, const int m, const std::function< void( PVec&, const PVec& ) >& op, double& emin,
                      double& emax, double& emin2 )
    {
        auto&                 w = gc_work_( vl );
        std::vector< double > al, be;
        gc_rand_p_( vl, w.p );
        gc_proj_mean_( vl, w.p, &w.dinv );
        double nq = std::sqrt( static_cast< double >( linalg::dot( w.p, w.p ) ) );
        lincomb_( w.p, { 1.0 / nq }, { w.p } );
        linalg::assign( w.px, ScalarType( 0 ) );
        double beta = 0;
        for ( int j = 0; j < m; ++j )
        {
            linalg::assign( w.pr, w.p );
            linalg::scale_in_place( w.pr, w.dm );
            op( w.pt, w.pr );
            linalg::scale_in_place( w.pt, w.dm );
            gc_proj_mean_( vl, w.pt, &w.dinv );
            const double a = linalg::dot( w.pt, w.p );
            lincomb_( w.pt, { 1.0, -a, -beta }, { w.pt, w.p, w.px } );
            const double a2 = linalg::dot( w.pt, w.p );
            lincomb_( w.pt, { 1.0, -a2 }, { w.pt, w.p } );
            al.push_back( a + a2 );
            beta = std::sqrt( static_cast< double >( linalg::dot( w.pt, w.pt ) ) );
            if ( !( beta > 0 ) || j == m - 1 )
                break;
            be.push_back( beta );
            linalg::assign( w.px, w.p );
            lincomb_( w.p, { 1.0 / beta }, { w.pt } );
        }
        be.resize( al.size() > 0 ? al.size() - 1 : 0 );
        const int n = static_cast< int >( al.size() );
        emin        = gc_tri_eig_( al, be, 0 );
        emin2       = gc_tri_eig_( al, be, std::min( 1, n - 1 ) );
        emax        = gc_tri_eig_( al, be, n - 1 );
    }
    /// (agent HS, --stokes-mono-diag 4 / 5) per level: lambda_max(D^-1 A) (power), velocity smoothing rate, Lanczos
    /// spectrum of M^-1 S~ (S~ = B A_hat^-1 G as used in the Uzawa pressure step) and of M^-1 B D^-1 G / lambda_max(D^-1 A),
    /// the implied Richardson factor of the fixed pressure Chebyshev interval, and the stationary convergence factor of the
    /// monolithic cycle started on each level (residual norm, random consistent right-hand side).
    void diagnose_hs()
    {
        const int   fine = h_.velocity_level;
        const char* e    = terra::s20_env( "HS_DIAG_CYCLE_ITS" );
        const int   ncyc = e ? std::atoi( e ) : 12;
        const char* el   = terra::s20_env( "HS_DIAG_LANCZOS" );
        const int   nlan = el ? std::atoi( el ) : 30;
        for ( int vl = 1; vl <= fine; ++vl )
        {
            auto&  L  = levels_[vl];
            auto&  w  = gc_work_( vl );
            double lD = lmax_D( vl );
            // velocity smoothing: A-norm reduction of a random consistent error by one smoother application
            gc_rand_v_( vl, w.e );
            gc_boundary_( vl, w.e, 1 );
            gc_proj_rot_( w, w.e );
            const double n0 = gc_anorm_( vl, w.e, w.t );
            gc_vsmooth_( vl, w.e );
            const double n1 = gc_anorm_( vl, w.e, w.t );
            gc_vsmooth_( vl, w.e );
            const double n2 = gc_anorm_( vl, w.e, w.t );
            double lmax = s_.pressure_lambda_max;
            if ( vl - 1 < static_cast< int >( s_.pressure_lambda_levels.size() ) && s_.pressure_lambda_levels[vl - 1] > 0 )
                lmax = s_.pressure_lambda_levels[vl - 1];
            const double theta = 0.5 * ( lmax + lmax / s_.pressure_chebyshev_ratio );
            double       a0, b0, c0, a1, b1, c1;
            hs_lanczos_(
                vl, nlan,
                [&]( PVec& out, const PVec& in ) {
                    linalg::apply( G_of( vl ), in, w.r );
                    smooth_from_zero( vl, w.x, w.r );
                    linalg::apply( B_of( vl ), w.x, out );
                },
                a0, b0, c0 );
            hs_lanczos_(
                vl, nlan,
                [&]( PVec& out, const PVec& in ) {
                    linalg::apply( G_of( vl ), in, w.r );
                    linalg::scale_in_place( w.r, h_.inverse_diagonals[vl] );
                    lincomb_( w.r, { 1.0 / lD }, { w.r } );
                    linalg::apply( B_of( vl ), w.r, out );
                },
                a1, b1, c1 );
            const double rich = std::max( std::abs( 1 - a0 / theta ), std::abs( 1 - b0 / theta ) );
            util::logroot << "HS level vl " << vl << ": lambda_max(D^-1 A) " << lD << " | vel smooth A-norm per step "
                          << n1 / n0 << " , " << n2 / n1 << " | M^-1 S~ [" << a0 << " (2nd " << c0 << "), " << b0
                          << "] cond " << b0 / a0 << " | pressure Richardson theta " << theta << " factor " << rich
                          << " | M^-1 B D^-1 G / lmaxD [" << a1 << " (2nd " << c1 << "), " << b1 << "] cond " << b1 / a1
                          << std::endl;
            (void) L;
        }
        // smoother alone: stationary Uzawa (forward + backward sweep) on a random consistent error, zero rhs; the asymptotic
        // factor (> 1: the smoother itself is unstable on this level) and the Stokes residual reduction after 1 / 5 / 20 pairs
        for ( int vl = 1; vl <= fine; ++vl )
        {
            auto& w = gc_work_( vl );
            gc_rand_v_( vl, w.e );
            gc_boundary_( vl, w.e, 1 );
            gc_proj_rot_( w, w.e );
            gc_rand_p_( vl, w.p );
            gc_proj_mean_( vl, w.p );
            std::vector< double > res{ gc_kres_( vl, w.e, w.p ) };
            for ( int it = 0; it < 20 && std::isfinite( res.back() ); ++it )
            {
                uzawa( vl, w.e, w.p, w.f0, w.g0, true );
                uzawa( vl, w.e, w.p, w.f0, w.g0, false );
                gc_proj_rot_( w, w.e );
                gc_proj_mean_( vl, w.p );
                res.push_back( gc_kres_( vl, w.e, w.p ) );
            }
            const size_t n = res.size() - 1;
            util::logroot << "HS uzawa-only vl " << vl << ": residual after 1/5/20 pairs " << res[1] / res[0] << " "
                          << res[std::min< size_t >( 5, n )] / res[0] << " " << res[n] / res[0] << " | last-10 factor "
                          << ( n > 10 ? std::pow( res[n] / res[n - 10], 0.1 ) : 0.0 ) << std::endl;
        }
        // two-grid component analysis (HS_TG=vl1,vl2,..): error (e_u, e_p) with zero rhs; per stage (pre Uzawa, CGC with
        // GCR(30) on vl-1, post Uzawa) the growth of |r_u|, |r_p|, |e_u|_A, |e_p|_M (lumped 1/eta mass) and |B e_u|
        for ( const double tgd : hs_list_( "HS_TG" ) )
        {
            const int f = static_cast< int >( tgd );
            if ( f < 2 || f > fine )
                continue;
            const int c  = f - 1;
            auto&     wf = gc_work_( f );
            auto&     wc = gc_work_( c );
            auto&     Lf = levels_[f];
            PVec      bu( "hs_tg_bu", *h_.domains[f - 1], h_.ownership_mask[f - 1] ), pm( "hs_tg_pm", *h_.domains[f - 1], h_.ownership_mask[f - 1] );
            const auto comps = [&]( double* o ) {
                apply_AG( f, wf.t, wf.e, wf.p );
                linalg::apply( B_of( f ), wf.e, bu );
                o[0] = std::sqrt( static_cast< double >( linalg::dot( wf.t, wf.t ) ) );
                o[1] = std::sqrt( static_cast< double >( linalg::dot( bu, bu ) ) );
                o[2] = gc_anorm_( f, wf.e, wf.t );
                linalg::assign( pm, wf.p );
                linalg::scale_in_place( pm, wf.dinv );
                o[3] = std::sqrt( static_cast< double >( linalg::dot( pm, pm ) ) );
            };
            gc_rand_v_( f, wf.e );
            gc_boundary_( f, wf.e, 1 );
            gc_proj_rot_( wf, wf.e );
            gc_rand_p_( f, wf.p );
            gc_proj_mean_( f, wf.p );
            const char* nm[4] = { "|r_u|", "|r_p|=|B e_u|", "|e_u|_A", "|e_p|_M" };
            double      acc[3][4] = { { 0 } };
            int         nacc      = 0;
            for ( int it = 0; it < 8; ++it )
            {
                double a[4], b[4], cc[4], d[4];
                comps( a );
                const double n0 = std::sqrt( a[0] * a[0] + a[1] * a[1] );
                lincomb_( wf.e, { 1.0 / n0 }, { wf.e } );
                lincomb_( wf.p, { 1.0 / n0 }, { wf.p } );
                comps( a );
                for ( int s = 0; s < s_.sweeps; ++s )
                    uzawa( f, wf.e, wf.p, wf.f0, wf.g0, true );
                comps( b );
                apply_AG( f, wf.r, wf.e, wf.p );
                lincomb_( wf.r, { -1.0 }, { wf.r } );
                linalg::apply( B_of( f ), wf.e, wf.pr );
                lincomb_( wf.pr, { -1.0 }, { wf.pr } );
                linalg::apply( h_.R[c], wf.r, wc.r );
                linalg::apply( *Lf.Rp, wf.pr, wc.pr );
                gc_proj_mean_( c, wc.pr );
                gc_gcr_( c, wc.x, wc.px, wc.r, wc.pr, 30 );
                linalg::apply( h_.P[c], wc.x, wf.e );
                linalg::apply( Pp_, wc.px, wf.p );
                gc_proj_mean_( f, wf.p );
                comps( cc );
                for ( int s = 0; s < s_.sweeps; ++s )
                    uzawa( f, wf.e, wf.p, wf.f0, wf.g0, false );
                gc_proj_rot_( wf, wf.e );
                gc_proj_mean_( f, wf.p );
                comps( d );
                if ( it >= 3 )
                {
                    for ( int k = 0; k < 4; ++k )
                    {
                        acc[0][k] += std::log( b[k] / a[k] );
                        acc[1][k] += std::log( cc[k] / b[k] );
                        acc[2][k] += std::log( d[k] / cc[k] );
                    }
                    ++nacc;
                }
                if ( it == 7 )
                    util::logroot << "HS tg vl " << f << " last its: pre->" << b[0] << "," << b[1] << "," << b[2] << "," << b[3]
                                  << " cgc->" << cc[0] << "," << cc[1] << "," << cc[2] << "," << cc[3] << " post->" << d[0] << ","
                                  << d[1] << "," << d[2] << "," << d[3] << " (start " << a[0] << "," << a[1] << "," << a[2] << ","
                                  << a[3] << ")" << std::endl;
            }
            const char* st[3] = { "pre Uzawa", "CGC", "post Uzawa" };
            for ( int g = 0; g < 3; ++g )
            {
                util::logroot << "HS tg vl " << f << "->" << c << " " << st[g] << " growth:";
                for ( int k = 0; k < 4; ++k )
                    util::logroot << " " << nm[k] << " " << std::exp( acc[g][k] / std::max( 1, nacc ) );
                util::logroot << std::endl;
            }
        }
        if ( terra::s20_env( "HS_TG_ONLY" ) )
            return;
        // stationary cycle iteration on every level: x += cycle(b - K x)
        for ( int vl = 2; vl <= fine; ++vl )
        {
            auto& w = gc_work_( vl );
            VVec  u( "hs_u", *h_.domains[vl], h_.ownership_mask[vl] ), du( "hs_du", *h_.domains[vl], h_.ownership_mask[vl] ),
                f( "hs_f", *h_.domains[vl], h_.ownership_mask[vl] ), r( "hs_r", *h_.domains[vl], h_.ownership_mask[vl] );
            PVec p( "hs_p", *h_.domains[vl - 1], h_.ownership_mask[vl - 1] ),
                dp( "hs_dp", *h_.domains[vl - 1], h_.ownership_mask[vl - 1] ),
                g( "hs_g", *h_.domains[vl - 1], h_.ownership_mask[vl - 1] ),
                rp( "hs_rp", *h_.domains[vl - 1], h_.ownership_mask[vl - 1] );
            gc_rand_v_( vl, f );
            gc_boundary_( vl, f, 1 );
            gc_proj_rot_( w, f );
            gc_rand_p_( vl, g );
            gc_proj_mean_( vl, g );
            // balance the two blocks
            const double nf = std::sqrt( static_cast< double >( linalg::dot( f, f ) ) );
            const double ng = std::sqrt( static_cast< double >( linalg::dot( g, g ) ) );
            lincomb_( g, { nf / ng }, { g } );
            linalg::assign( u, ScalarType( 0 ) );
            linalg::assign( p, ScalarType( 0 ) );
            std::vector< double > res;
            for ( int it = 0; it <= ncyc; ++it )
            {
                apply_AG( vl, r, u, p );
                lincomb_( r, { 1.0, -1.0 }, { f, r } );
                gc_proj_rot_( w, r );
                linalg::apply( B_of( vl ), u, rp );
                lincomb_( rp, { 1.0, -1.0 }, { g, rp } );
                gc_proj_mean_( vl, rp );
                const double ru = std::sqrt( static_cast< double >( linalg::dot( r, r ) ) );
                const double rq = std::sqrt( static_cast< double >( linalg::dot( rp, rp ) ) );
                res.push_back( std::sqrt( ru * ru + rq * rq ) );
                if ( it == ncyc || !std::isfinite( res.back() ) )
                {
                    util::logroot << "HS cycle vl " << vl << " final |r_u| " << ru << " |r_p| " << rq << std::endl;
                    break;
                }
                linalg::assign( du, ScalarType( 0 ) );
                linalg::assign( dp, ScalarType( 0 ) );
                cycle( vl, du, dp, r, rp, true );
                lincomb_( u, { 1.0, 1.0 }, { u, du } );
                lincomb_( p, { 1.0, 1.0 }, { p, dp } );
                gc_proj_mean_( vl, p );
            }
            util::logroot << "HS cycle vl " << vl << ": residual factors";
            for ( size_t i = 1; i < res.size(); ++i )
                util::logroot << " " << res[i] / res[i - 1];
            const int    k0  = std::min( 4, static_cast< int >( res.size() ) - 1 );
            const double avg = res.size() > static_cast< size_t >( k0 + 1 )
                                   ? std::pow( res.back() / res[k0], 1.0 / ( res.size() - 1 - k0 ) )
                                   : 0.0;
            util::logroot << " | asymptotic " << avg << std::endl;
            const double gres = gc_gcr_( vl, u, p, f, g, 20 );
            util::logroot << "HS cycle vl " << vl << ": GCR(20) with the cycle, rel residual " << gres << std::endl;
        }
    }

    void diagnose()
    {
        for ( int vl = 1; vl <= h_.velocity_level; ++vl )
        {
            auto& L = levels_[vl];
            // consistent test vectors: q = B (random v), v = G (random q)
            linalg::randomize( L.c_w );
            linalg::apply( B_of( vl ), L.c_w, L.c_z );
            linalg::randomize( L.c_y );
            linalg::apply( B_of( vl ), L.c_y, L.c_q );
            linalg::randomize( L.c_t );
            linalg::apply( G_of( vl ), L.c_t, L.c_g ); // v
            // adjointness
            linalg::apply( B_of( vl ), L.c_g, L.c_d );
            const double bvq = linalg::dot( L.c_d, L.c_z );
            linalg::apply( G_of( vl ), L.c_z, L.c_w );
            const double vgq = linalg::dot( L.c_g, L.c_w );
            // S~ symmetry: S~ q1 (q1 = c_z), S~ q2 (q2 = c_q)
            const auto Sapply = [&]( PVec& out, const PVec& in ) {
                linalg::apply( G_of( vl ), in, L.c_g );
                smooth_from_zero( vl, L.c_y, L.c_g );
                linalg::apply( B_of( vl ), L.c_y, out );
            };
            Sapply( L.c_d, L.c_z );
            Sapply( L.c_x, L.c_q );
            const double s12 = linalg::dot( L.c_q, L.c_d ), s21 = linalg::dot( L.c_z, L.c_x );
            const double q11 = linalg::dot( L.c_z, L.c_d ), q22 = linalg::dot( L.c_q, L.c_x );
            util::logroot << "mono diag vl " << vl << ": <Bv,q> " << bvq << " <v,Gq> " << vgq << " rel diff "
                          << std::abs( bvq - vgq ) / std::max( std::abs( bvq ), 1e-300 ) << " | S~ sym rel diff "
                          << std::abs( s12 - s21 ) / std::max( std::abs( s12 ), 1e-300 ) << " | (q,S~q) " << q11 << " "
                          << q22 << std::endl;
        }
    }
    bool diag_done_ = false;
    bool s2_cgc_logged_ = false;

    // (agent HS) env knobs (opt-in, inert when unset):
    //   HS_SWEEPS=s1,s2,..   Uzawa sweeps before / after the coarse correction on level vl (list index = vl, 0 unused; <= 0: default)
    //   HS_CGC_DAMP=d1,d2,.. scale of the coarse correction prolongated into level vl (list index = vl)
    //   HS_PLAM_LZ=f[,its[,min[,max]]]  pressure bound = f x Lanczos lambda_max(M^-1 S~) on levels min..max (per viscosity)
    //   HS_KMIN=n[,steps]    K-cycle (GCR, steps) also on the coarse levels n .. fine-2
    std::vector< double > hs_sweeps_, hs_damp_;
    double                hs_plam_lz_ = 0;
    int                   hs_plam_lz_its_ = 30, hs_plam_lz_min_ = 1, hs_plam_lz_max_ = 1000;
    int                   hs_kmin_ = 0, hs_ksteps_ = 2;
    static std::vector< double > hs_list_( const char* name )
    {
        std::vector< double > out;
        const char*           e = terra::s20_env( name );
        if ( !e )
            return out;
        std::string s( e ), item;
        std::stringstream ss( s );
        while ( std::getline( ss, item, ',' ) )
            out.push_back( item.empty() ? 0.0 : std::stod( item ) );
        return out;
    }
    void hs_parse_env_()
    {
        hs_sweeps_ = hs_list_( "HS_SWEEPS" );
        hs_damp_   = hs_list_( "HS_CGC_DAMP" );
        const auto pl = hs_list_( "HS_PLAM_LZ" );
        if ( pl.size() > 0 )
            hs_plam_lz_ = pl[0];
        if ( pl.size() > 1 )
            hs_plam_lz_its_ = static_cast< int >( pl[1] );
        if ( pl.size() > 2 )
            hs_plam_lz_min_ = static_cast< int >( pl[2] );
        if ( pl.size() > 3 )
            hs_plam_lz_max_ = static_cast< int >( pl[3] );
        const auto km = hs_list_( "HS_KMIN" );
        if ( km.size() > 0 )
            hs_kmin_ = static_cast< int >( km[0] );
        if ( km.size() > 1 )
            hs_ksteps_ = static_cast< int >( km[1] );
        ks_parse_env_();
        util::logroot << "HS knobs: sweeps " << hs_sweeps_.size() << " entries, cgc damp " << hs_damp_.size()
                      << " entries, plam_lz " << hs_plam_lz_ << " (its " << hs_plam_lz_its_ << ", levels " << hs_plam_lz_min_
                      << ".." << hs_plam_lz_max_ << "), kmin " << hs_kmin_ << " (steps " << hs_ksteps_ << ")" << std::endl;
    }

    /// Coarse correction on level c: GCR on its Stokes system ( C.u, C.p ) = K_c^-1 ( C.f, C.g ) from zero,
    /// preconditioned by the cycle on level c.
    void kcycle( const int c )
    {
        auto&     C = levels_[c];
        const int k = static_cast< int >( C.k_zu.size() );
        linalg::assign( C.k_ru, C.f );
        linalg::assign( C.k_rp, C.g );
        linalg::assign( C.u, ScalarType( 0 ) );
        linalg::assign( C.p, ScalarType( 0 ) );
        // search2 CLEAN-H h18: safeguard / W variant / gate for the K levels below fine-1 (HS_KMIN levels).
        //   S2_KSAFE=mode[,t[,amax]]: mode 1 = safeguarded GCR: reject the first step (use the plain V correction)
        //   when its step length is <= 0 or > amax; stop after the first step when ||r1|| <= t ||r0|| (Notay);
        //   mode 2 = W: two plain coarse corrections u = z0 + S2_KW_DAMP z1 (no Krylov). Default off.
        //   S2_KGATE=n,x: if more than x of the first n deep calls are rejected, deep K levels run the plain cycle.
        const bool deep = ks_mode_ > 0 && c < h_.velocity_level - 1;
        if ( deep && ( ks_off_ || s2_kdeep_gate == 1 ) )
        {
            cycle( c, C.u, C.p, C.f, C.g, true );
            return;
        }
        if ( deep && ks_mode_ == 2 )
        {
            cycle( c, C.u, C.p, C.f, C.g, true );
            apply_AG( c, C.k_qu[0], C.u, C.p );
            linalg::apply( B_of( c ), C.u, C.k_qp[0] );
            lincomb_( C.k_ru, { 1.0, -1.0 }, { C.f, C.k_qu[0] } );
            lincomb_( C.k_rp, { 1.0, -1.0 }, { C.g, C.k_qp[0] } );
            linalg::assign( C.k_zu[0], ScalarType( 0 ) );
            linalg::assign( C.k_zp[0], ScalarType( 0 ) );
            cycle( c, C.k_zu[0], C.k_zp[0], C.k_ru, C.k_rp, true );
            lincomb_( C.u, { 1.0, ks_damp_ }, { C.u, C.k_zu[0] } );
            lincomb_( C.p, { 1.0, ks_damp_ }, { C.p, C.k_zp[0] } );
            return;
        }
        const double ks_r0 = deep ? std::sqrt( std::max( 0.0, static_cast< double >( kwdot_( c, C.k_ru, C.k_ru ) + linalg::dot( C.k_rp, C.k_rp ) ) ) ) : 0.0;
        if ( deep )
            ++ks_calls_;
        const bool   ck  = c == 1;
        const double ck0 = ck ? std::sqrt( static_cast< double >( kwdot_( c, C.k_ru, C.k_ru ) + linalg::dot( C.k_rp, C.k_rp ) ) ) : 0.0;
        double       ckn = ck0;
        int          cki = 0;
        for ( int i = 0; i < k; ++i )
        {
            if ( ck && ck_tol_ > 0 && ckn <= ck_tol_ * ck0 )
                break;
            cki = i + 1;
            linalg::assign( C.k_zu[i], ScalarType( 0 ) );
            linalg::assign( C.k_zp[i], ScalarType( 0 ) );
            cycle( c, C.k_zu[i], C.k_zp[i], C.k_ru, C.k_rp, true );
            // q = K z
            apply_AG( c, C.k_qu[i], C.k_zu[i], C.k_zp[i] );
            linalg::apply( B_of( c ), C.k_zu[i], C.k_qp[i] );
            for ( int j = 0; j < i; ++j )
            {
                const ScalarType hq = kwdot_( c, C.k_qu[i], C.k_qu[j] ) + linalg::dot( C.k_qp[i], C.k_qp[j] );
                lincomb_( C.k_qu[i], { 1.0, -hq }, { C.k_qu[i], C.k_qu[j] } );
                lincomb_( C.k_qp[i], { 1.0, -hq }, { C.k_qp[i], C.k_qp[j] } );
                lincomb_( C.k_zu[i], { 1.0, -hq }, { C.k_zu[i], C.k_zu[j] } );
                lincomb_( C.k_zp[i], { 1.0, -hq }, { C.k_zp[i], C.k_zp[j] } );
            }
            const ScalarType nq = std::sqrt( kwdot_( c, C.k_qu[i], C.k_qu[i] ) + linalg::dot( C.k_qp[i], C.k_qp[i] ) );
            if ( !( nq > std::numeric_limits< ScalarType >::min() ) || !std::isfinite( nq ) )
                break;
            const ScalarType a = ( kwdot_( c, C.k_ru, C.k_qu[i] ) + linalg::dot( C.k_rp, C.k_qp[i] ) ) / ( nq * nq );
            if ( deep && i == 0 && ( !( a > 0 ) || ( ks_amax_ > 0 && a > ks_amax_ ) || ( ks_mode_ == 3 && a < ks_t_ ) || !std::isfinite( double( a ) ) ) )
            {
                ++ks_rej_;
                if ( ks_log_-- > 0 )
                    util::logroot << "[h18-ks] level " << c << " call " << ks_calls_ << " reject alpha " << a << std::endl;
                linalg::assign( C.u, C.k_zu[0] );
                linalg::assign( C.p, C.k_zp[0] );
                ks_gate_check_();
                return;
            }
            lincomb_( C.u, { 1.0, a }, { C.u, C.k_zu[i] } );
            lincomb_( C.p, { 1.0, a }, { C.p, C.k_zp[i] } );
            lincomb_( C.k_ru, { 1.0, -a }, { C.k_ru, C.k_qu[i] } );
            lincomb_( C.k_rp, { 1.0, -a }, { C.k_rp, C.k_qp[i] } );
            if ( ck )
                ckn = std::sqrt( std::max( 0.0, static_cast< double >( kwdot_( c, C.k_ru, C.k_ru ) + linalg::dot( C.k_rp, C.k_rp ) ) ) );
            if ( deep && ks_mode_ == 1 && i == 0 && i + 1 < k && ks_t_ > 0 )
            {
                const double r1 = std::sqrt( std::max( 0.0, static_cast< double >( kwdot_( c, C.k_ru, C.k_ru ) + linalg::dot( C.k_rp, C.k_rp ) ) ) );
                if ( r1 <= ks_t_ * ks_r0 )
                {
                    ++ks_skip_;
                    ks_gate_check_();
                    return;
                }
            }
            // keep the basis normalised for the later projections
            lincomb_( C.k_qu[i], { 1.0 / nq }, { C.k_qu[i] } );
            lincomb_( C.k_qp[i], { 1.0 / nq }, { C.k_qp[i] } );
            lincomb_( C.k_zu[i], { 1.0 / nq }, { C.k_zu[i] } );
            lincomb_( C.k_zp[i], { 1.0 / nq }, { C.k_zp[i] } );
        }
        if ( deep && ks_rho_ > 0 && ks_r0 > 0 )
        {
            const double rr = std::sqrt( std::max( 0.0, static_cast< double >( kwdot_( c, C.k_ru, C.k_ru ) + linalg::dot( C.k_rp, C.k_rp ) ) ) );
            if ( !( rr <= ks_rho_ * ks_r0 ) )
                ++ks_rej_;
        }
        if ( deep )
            ks_gate_check_();
        if ( ck )
        {
            ++ck_calls_;
            ck_its_ += cki;
            if ( ck_calls_ <= ck_log_ || ck_calls_ % 500 == 0 )
                util::logroot << "[h13-ck] call " << ck_calls_ << ": its " << cki << " res " << ( ck0 > 0 ? ckn / ck0 : 0.0 )
                              << " (mean its " << double( ck_its_ ) / ck_calls_ << ")" << std::endl;
        }
    }

    // ===== search2 CLEAN-H h18: deep K-level safeguard state (S2_KSAFE, S2_KGATE) =====
    int    ks_mode_ = 0, ks_calls_ = 0, ks_rej_ = 0, ks_skip_ = 0, ks_gate_n_ = 0, ks_gate_x_ = 0, ks_log_ = 20;
    double ks_t_ = 0, ks_amax_ = 0, ks_damp_ = 1.0, ks_rho_ = 0;
    bool   ks_off_ = false, ks_reported_ = false;
    void   ks_parse_env_()
    {
        const auto v = hs_list_( "S2_KSAFE" );
        if ( v.size() > 0 )
            ks_mode_ = static_cast< int >( v[0] );
        if ( v.size() > 1 )
            ks_t_ = v[1];
        if ( v.size() > 2 )
            ks_amax_ = v[2];
        const auto d = hs_list_( "S2_KW_DAMP" );
        if ( d.size() > 0 )
            ks_damp_ = d[0];
        const auto rh = hs_list_( "S2_KRHO" );
        if ( rh.size() > 0 )
            ks_rho_ = rh[0];
        const auto g = hs_list_( "S2_KGATE" );
        if ( g.size() > 0 )
            ks_gate_n_ = static_cast< int >( g[0] );
        if ( g.size() > 1 )
            ks_gate_x_ = static_cast< int >( g[1] );
        if ( ks_mode_ > 0 )
            util::logroot << "[h18-ks] mode " << ks_mode_ << " t " << ks_t_ << " amax " << ks_amax_ << " damp " << ks_damp_
                          << " gate " << ks_gate_n_ << "," << ks_gate_x_ << std::endl;
    }
    void ks_gate_check_()
    {
        if ( ks_gate_n_ > 0 && !ks_off_ && ks_calls_ <= ks_gate_n_ && ks_rej_ > ks_gate_x_ )
        {
            ks_off_ = true;
            util::logroot << "[h18-ks] gate: " << ks_rej_ << " rejects in " << ks_calls_ << " deep calls -> deep K levels off" << std::endl;
        }
        if ( !ks_reported_ && ( ks_calls_ == ks_gate_n_ || ks_calls_ == 200 ) )
        {
            ks_reported_ = true;
            util::logroot << "[h18-ks] after " << ks_calls_ << " deep calls: rejects " << ks_rej_ << " one-step stops " << ks_skip_ << std::endl;
        }
    }

    // ===== search2 CLEAN-H h13: coarsest-level convergence diagnostics (S2_CDIAG=n calls) and the coarsest GCR gate =====
    double                ck_tol_ = 0, ck_gate_ = 0;
    int                   ck_log_ = 10, ck_calls_ = 0, ck_gate_state_ = -1;
    long                  ck_its_ = 0;
    int                   cd_n_ = -1, cd_calls_ = 0, cd_sweeps_ = 40;
    std::optional< VVec > cd_u_, cd_ru_;
    std::optional< PVec > cd_p_, cd_rp_;
    void s2_cd_alloc_( const int vl )
    {
        if ( cd_u_ )
            return;
        cd_u_.emplace( "s2_cd_u", *h_.domains[vl], h_.ownership_mask[vl] );
        cd_ru_.emplace( "s2_cd_ru", *h_.domains[vl], h_.ownership_mask[vl] );
        cd_p_.emplace( "s2_cd_p", *h_.domains[vl - 1], h_.ownership_mask[vl - 1] );
        cd_rp_.emplace( "s2_cd_rp", *h_.domains[vl - 1], h_.ownership_mask[vl - 1] );
    }
    void s2_cd_res_( const int vl, const VVec& u, const PVec& p, const VVec& f, const PVec& g, double& nu, double& np )
    {
        apply_AG( vl, *cd_ru_, u, p );
        lincomb_( *cd_ru_, { 1.0, -1.0 }, { f, *cd_ru_ } );
        linalg::apply( B_of( vl ), u, *cd_rp_ );
        lincomb_( *cd_rp_, { 1.0, -1.0 }, { g, *cd_rp_ } );
        nu = std::sqrt( gd_dot_( *cd_ru_, *cd_ru_ ) );
        np = std::sqrt( gd_dotp_( *cd_rp_, *cd_rp_ ) );
    }
    /// residual history of the stationary coarsest iteration for the actual right-hand side of the first n calls
    void s2_cdiag_( const int vl, const VVec& f, const PVec& g )
    {
        if ( cd_n_ < 0 )
        {
            const char* e = terra::s20_env( "S2_CDIAG" );
            cd_n_         = e ? std::atoi( e ) : 0;
            const char* e2 = terra::s20_env( "S2_CDIAG_SWEEPS" );
            if ( e2 )
                cd_sweeps_ = std::atoi( e2 );
        }
        if ( cd_calls_ >= cd_n_ )
            return;
        ++cd_calls_;
        s2_cd_alloc_( vl );
        if ( cd_calls_ == 1 )
        {
            linalg::assign( *cd_u_, ScalarType( 1 ) );
            linalg::assign( *cd_p_, ScalarType( 1 ) );
            util::logroot << "[h13-cd] coarsest vl " << vl << ": velocity nodes (global, owned) " << gd_dot_( *cd_u_, *cd_u_ ) / 3.0
                          << " -> " << gd_dot_( *cd_u_, *cd_u_ ) << " velocity + " << gd_dotp_( *cd_p_, *cd_p_ )
                          << " pressure unknowns; sweeps " << s_.coarse_sweeps << std::endl;
        }
        linalg::assign( *cd_u_, ScalarType( 0 ) );
        linalg::assign( *cd_p_, ScalarType( 0 ) );
        const double       fu = std::sqrt( gd_dot_( f, f ) ), fp = std::sqrt( gd_dotp_( g, g ) );
        const double       n0 = std::sqrt( fu * fu + fp * fp );
        std::ostringstream os;
        os << std::scientific << std::setprecision( 2 );
        os << "[h13-cd] call " << cd_calls_ << " vl " << vl << " |f| " << fu << " |g| " << fp << " ; sweep: r_u/r0 r_p/r0 :";
        for ( int i = 0; i < cd_sweeps_; ++i )
        {
            uzawa( vl, *cd_u_, *cd_p_, f, g, true, i == 0 );
            double nu, np;
            s2_cd_res_( vl, *cd_u_, *cd_p_, f, g, nu, np );
            os << " " << i + 1 << ":" << nu / n0 << "," << np / n0;
        }
        util::logroot << os.str() << std::endl;
    }
    /// gate: on the first coarsest call, the stationary reduction after coarse_sweeps sweeps; GCR if worse than the gate
    bool s2_ckry_use_( const int c )
    {
        if ( ck_gate_ <= 0 )
            return true;
        if ( ck_gate_state_ < 0 )
        {
            auto& C = levels_[c];
            s2_cd_alloc_( c );
            const double n0 = std::sqrt( gd_dot_( C.f, C.f ) + gd_dotp_( C.g, C.g ) );
            linalg::assign( *cd_u_, ScalarType( 0 ) );
            linalg::assign( *cd_p_, ScalarType( 0 ) );
            for ( int i = 0; i < s_.coarse_sweeps; ++i )
                uzawa( c, *cd_u_, *cd_p_, C.f, C.g, true, i == 0 );
            double nu, np;
            s2_cd_res_( c, *cd_u_, *cd_p_, C.f, C.g, nu, np );
            const double rho = n0 > 0 ? std::sqrt( nu * nu + np * np ) / n0 : 0.0;
            ck_gate_state_   = rho > ck_gate_ ? 1 : 0;
            util::logroot << "[h13-gate] coarsest stationary reduction after " << s_.coarse_sweeps << " sweeps " << rho
                          << " -> coarsest GCR " << ( ck_gate_state_ ? "ON" : "off" ) << std::endl;
        }
        return ck_gate_state_ == 1;
    }

    Hierarchy                                                         h_;
    Settings                                                          s_;
    bool                                                              robust_ = true;
    int                                                               base_pstep_ahat_ = -1;
    bool                                                              theta_lv_on_ = true;
    std::vector< int > line_vls_;
    int                line_mode_cfg_ = 0;
    int                gb_pre0_ = -1, gb_post0_ = -1;
    bool               line_on_       = true;
    std::vector< std::optional< VVec > >                              cx_m_; ///< cx2 masked weights per level
    std::vector< std::optional< VVec > > kw_, kwt_; ///< cx3 K-cycle weights per level
    bool kw_on_ = false;
    int                                                               cx_sweeps_ = 0;
    double                                                            cx_omega_  = 1.0;
    int base_fine_pre_ = -1, base_fine_post_ = -1, base_fine_steps_ = 1, base_low_pre_ = -1, base_low_post_ = -1;
    bool base_fine_set_ = false;
    std::unique_ptr< VelocityDeflation< ViscousT > >                  deflation_;
    std::vector< Level >                                              levels_; ///< [vl], vl = 1 .. finest
    fe::wedge::operators::shell::ProlongationConstant< ScalarType >   Pp_{ linalg::OperatorApplyMode::Add };
    VVec                                                              r_def_, t_def_;
    PVec                                                              ones_p_, g_mean0_;
    std::function< void( PVec&, const PVec& ) >                       fine_prec_;
    PVec                                                              fine_ev_, fine_es_, fine_ew_;
    double fine_lambda_ = 0, fine_factor_ = 1.2, fine_est_ = 1;
    int    fine_power_ = 10, fine_sweeps_ = 0;
    bool   fine_est_needed_ = true, in_pre_ = true;
    bool   cb_ok_ = false;
    std::vector< PVec > etam_;
    bool                etam_ok_ = false;
    // (T10I) hourglass coarse correction
    std::vector< VVec > hgx_, hgb_, hgr_; ///< [vl] envelope V-cycle vectors
    VVec                hg_t_, hg_d_[2], hg_ad_[2];
    bool                hg_alloc_ = false;
    long                hg_calls_ = 0;
    const PVec*         g_hg_     = nullptr;
    // search2 CLEAN-H ch2 guard/diagnostic state
    bool                gd_inited_ = false, gd_alloc_done_ = false;
    int                 gd_w_ = 0, gd_smooth_ = 0, gd_diag_ = 0, gd_mode_ = 0, gd_skipfine_ = 0, gd_minl_ = 2;
    int                 sp_mode_ = 0, sp_minl_ = 2, sp_skipfine_ = 0, sp_n_ = 1;
    double              gd_amax_ = 0, gd_g2_ = 0, gd_g2u_ = 0, gd_g2p_ = 0, gd_ae_ = 0, gd_ae0_ = 0;
    int                 cm_mask_ = 0;
    // search2 CLEAN-H ch5: matrix-free Galerkin coarse operator (S2_MFG)
    struct MfgCtx
    {
        MonolithicStokesMultigrid* self = nullptr;
        int                        vl   = 0;
        VVec                       ct, cn, yg, yn, fw, fy, fu, chk, chk2, dacc;
        int                        ncheck = 0;
    };
    std::vector< std::unique_ptr< MfgCtx > > mfg_;
    bool                                     mfg_unasm_ = false; ///< ch7: R without exchange inside the fused hook
    double                                   mfg_rough_ = 0, mfg_rough_max_ = 0;
    std::vector< int >  gd_cnt_;
    std::vector< VVec > gd_tu_, gd_ru_, gd_su_, gd_qu_, gd_wu_;
    std::vector< PVec > gd_rp_, gd_sp_, gd_qp_, gd_wp_;

    /// h_q (q = 0, 1): period-3 lateral colouring (2,-1,-1)/3 of (x - y) mod 3 times (-1)^r, zero on all subdomain-boundary nodes.
    /// out = h_q .* in (out may alias in); add: out += h_q .* in.
    static void hg_modulate( const int q, VVec& out, const VVec& in, const bool add )
    {
        const int n0 = in.grid_data().comp_[0].extent( 0 ), n1 = in.grid_data().comp_[0].extent( 1 ),
                  n2 = in.grid_data().comp_[0].extent( 2 ), n3 = in.grid_data().comp_[0].extent( 3 );
        for ( int c = 0; c < 3; ++c )
        {
            const auto o = out.grid_data().comp_[c];
            const auto v = in.grid_data().comp_[c];
            Kokkos::parallel_for(
                "mono_hg_modulate",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { n0, n1, n2, n3 } ),
                KOKKOS_LAMBDA( int a, int i, int j, int k ) {
                    double h = 0;
                    if ( i > 0 && j > 0 && k > 0 && i < n1 - 1 && j < n2 - 1 && k < n3 - 1 )
                    {
                        const int col = ( ( i - j ) % 3 + 3 ) % 3;
                        h             = ( col == q ? 2.0 / 3.0 : -1.0 / 3.0 ) * ( ( k & 1 ) ? -1.0 : 1.0 );
                    }
                    const double val = h * double( v( a, i, j, k ) );
                    if ( add )
                        o( a, i, j, k ) += val;
                    else
                        o( a, i, j, k ) = val;
                } );
        }
    }

    /// x = V-cycle(A_vl)^-1 b (velocity only, from zero).
    void hg_vcycle( const int vl, VVec& x, const VVec& b )
    {
        auto& L = levels_[vl];
        linalg::assign( x, ScalarType( 0 ) );
        const int steps = vl == s_.hg_min_level ? std::max( 1, s_.coarse_sweeps ) : s_.hg_steps;
        for ( int i = 0; i < steps; ++i )
        {
            if ( i == 0 )
                L.smoother->set_zero_initial_guess_once();
            L.smoother->solve_impl( A_of( vl ), x, b );
        }
        if ( vl == s_.hg_min_level )
            return;
        auto& r = hgr_[vl];
        linalg::apply( A_of( vl ), x, r );
        lincomb_( r, { 1.0, -1.0 }, { b, r } );
        linalg::apply( h_.R[vl - 1], r, hgb_[vl - 1] );
        hg_vcycle( vl - 1, hgx_[vl - 1], hgb_[vl - 1] );
        linalg::apply( h_.P[vl - 1], hgx_[vl - 1], x );
        for ( int i = 0; i < s_.hg_steps; ++i )
            L.smoother->solve_impl( A_of( vl ), x, b );
    }

    /// u += hourglass correction on the finest level: r = f - A u - G p, demodulate, restrict, envelope V-cycle,
    /// prolongate, modulate, energy line search (one direction or 2x2 Galerkin over the two patterns).
    void hg_correct( const int vl, VVec& u, const PVec& p, const VVec& f )
    {
        util::Timer timer( "mono_hg" );
        auto&       L = levels_[vl];
        if ( !hg_alloc_ )
        {
            hg_alloc_ = true;
            hgx_.resize( vl );
            hgb_.resize( vl );
            hgr_.resize( vl );
            for ( int l = 1; l < vl; ++l )
            {
                hgx_[l] = VVec( "mono_hgx" + std::to_string( l ), *h_.domains[l], h_.ownership_mask[l] );
                hgb_[l] = VVec( "mono_hgb" + std::to_string( l ), *h_.domains[l], h_.ownership_mask[l] );
                hgr_[l] = VVec( "mono_hgr" + std::to_string( l ), *h_.domains[l], h_.ownership_mask[l] );
            }
            hg_t_ = VVec( "mono_hgt", *h_.domains[vl], h_.ownership_mask[vl] );
            for ( int q = 0; q < 2; ++q )
            {
                hg_d_[q]  = VVec( "mono_hgd" + std::to_string( q ), *h_.domains[vl], h_.ownership_mask[vl] );
                hg_ad_[q] = VVec( "mono_hgad" + std::to_string( q ), *h_.domains[vl], h_.ownership_mask[vl] );
            }
        }
        apply_AG( vl, L.r, u, p );
        lincomb_( L.r, { 1.0, -1.0 }, { f, L.r } );
        const int env = s_.hg_envlevel > 0 ? std::min( s_.hg_envlevel, vl - 1 ) : vl - 1;
        for ( int q = 0; q < 2; ++q )
        {
            hg_modulate( q, hg_t_, L.r, false );
            linalg::apply( h_.R[vl - 1], hg_t_, hgb_[vl - 1] );
            for ( int l = vl - 1; l > env; --l )
                linalg::apply( h_.R[l - 1], hgb_[l], hgb_[l - 1] );
            hg_vcycle( env, hgx_[env], hgb_[env] );
            for ( int l = env; l < vl - 1; ++l )
            {
                linalg::assign( hgx_[l + 1], ScalarType( 0 ) );
                linalg::apply( h_.P[l], hgx_[l], hgx_[l + 1] );
            }
            linalg::assign( hg_t_, ScalarType( 0 ) );
            linalg::apply( h_.P[vl - 1], hgx_[vl - 1], hg_t_ );
            if ( s_.hg_dirs == 2 || q == 0 )
                hg_modulate( q, hg_d_[q], hg_t_, false );
            else
                hg_modulate( q, hg_d_[0], hg_t_, true );
        }
        const int nd = s_.hg_dirs == 2 ? 2 : 1;
        double    M[2][2], rhs[2];
        for ( int a = 0; a < nd; ++a )
        {
            linalg::apply( A_of( vl ), hg_d_[a], hg_ad_[a] );
            rhs[a] = double( linalg::dot( L.r, hg_d_[a] ) );
        }
        for ( int a = 0; a < nd; ++a )
            for ( int b = 0; b < nd; ++b )
                M[a][b] = double( linalg::dot( hg_d_[a], hg_ad_[b] ) );
        double al[2] = { 0, 0 };
        if ( nd == 1 )
            al[0] = M[0][0] > 0 ? rhs[0] / M[0][0] : 0;
        else
        {
            const double det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
            if ( det > 0 )
            {
                al[0] = ( M[1][1] * rhs[0] - M[0][1] * rhs[1] ) / det;
                al[1] = ( M[0][0] * rhs[1] - M[1][0] * rhs[0] ) / det;
            }
        }
        const double rr = double( linalg::dot( L.r, L.r ) );
        double       bd = 0, bu = 0, dd = 0;
        if ( hg_calls_ < 6 )
        {
            linalg::apply( B_of( vl ), hg_d_[0], L.rp );
            bd = double( linalg::dot( L.rp, L.rp ) );
            dd = double( linalg::dot( hg_d_[0], hg_d_[0] ) );
            linalg::apply( B_of( vl ), L.r, L.rp );
            bu = double( linalg::dot( L.rp, L.rp ) ) / std::max( rr, 1e-300 );
        }
        for ( int a = 0; a < nd; ++a )
            lincomb_( u, { 1.0, al[a] * s_.hg_damp }, { u, hg_d_[a] } );
        if ( g_hg_ && s_.hg_pstep > 0 )
            pressure_step( vl, u, const_cast< PVec& >( p ), *g_hg_ );
        if ( hg_calls_++ < 6 )
        {
            // energy-norm residual reduction estimate: (r,d)^2 / (d,Ad) relative to |r|^2 (logged on the first calls)
            util::logroot << "mono hg call " << hg_calls_ << ": |r|^2 " << rr << " alpha " << al[0] << " " << al[1]
                          << " gain (r,d)al " << rhs[0] * al[0] + ( nd == 2 ? rhs[1] * al[1] : 0.0 ) << " M00 " << M[0][0]
                          << " |Bd|^2/|d|^2 " << bd / std::max( dd, 1e-300 ) << " (|Br|^2/|r|^2 " << bu << ") |d|^2 " << dd
                          << std::endl;
        }
    }

    /// (T10I) eta for the pressure mass of level vl: finest eta coarsened with s_.pmass_mean (27-point full weighting).
    const PVec& pmass_eta( const int vl )
    {
        const int fine = h_.velocity_level;
        if ( !etam_ok_ )
        {
            if ( etam_.empty() )
                for ( int l = 0; l <= fine; ++l )
                    etam_.emplace_back( "mono_etam_" + std::to_string( l ), *h_.domains[l], h_.ownership_mask[l] );
            linalg::assign( etam_[fine], h_.eta[fine] );
            const int kind = s_.pmass_mean;
            for ( int l = fine - 1; l >= 1; --l )
            {
                const auto f = etam_[l + 1].grid_data();
                const auto c = etam_[l].grid_data();
                Kokkos::parallel_for(
                    "mono_etam",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { (long) c.extent( 0 ), (long) c.extent( 1 ), (long) c.extent( 2 ), (long) c.extent( 3 ) } ),
                    KOKKOS_LAMBDA( const long a, const long x, const long y, const long r ) {
                        const long nx = f.extent( 1 ), ny = f.extent( 2 ), nr = f.extent( 3 );
                        double     sum = 0, ws = 0, mx = 0;
                        for ( long dx = -1; dx <= 1; dx++ )
                            for ( long dy = -1; dy <= 1; dy++ )
                                for ( long dr = -1; dr <= 1; dr++ )
                                {
                                    const long fx = 2 * x + dx, fy = 2 * y + dy, fr = 2 * r + dr;
                                    if ( fx < 0 || fy < 0 || fr < 0 || fx >= nx || fy >= ny || fr >= nr )
                                        continue;
                                    const double w = ( dx == 0 ? 1.0 : 0.5 ) * ( dy == 0 ? 1.0 : 0.5 ) * ( dr == 0 ? 1.0 : 0.5 );
                                    const double e = f( a, fx, fy, fr );
                                    mx             = e > mx ? e : mx;
                                    sum += w * ( kind == 1 ? Kokkos::log( e ) : kind == 2 ? 1.0 / e : e );
                                    ws += w;
                                }
                        const double m = sum / ws;
                        c( a, x, y, r ) = kind == 5 ? mx : kind == 1 ? Kokkos::exp( m ) : kind == 2 ? 1.0 / m : m;
                    } );
            }
            Kokkos::fence();
            etam_ok_ = true;
        }
        return etam_[vl];
    }

    /// (T10I) power estimate of lambda_max(P_line A) on level vl (cached until the next viscosity refresh).
    double lmax_P( const int vl )
    {
        auto& L = levels_[vl];
        if ( L.pl_lmax > 0 )
            return L.pl_lmax;
        auto& v = h_.tmp_mg[vl];
        auto& w = h_.tmp_mg_2[vl];
        linalg::randomize( v );
        double lam = 1;
        for ( int i = 0; i < 20; ++i )
        {
            const double nv = std::sqrt( double( linalg::dot( v, v ) ) );
            lincomb_( v, { 1.0 / nv }, { v } );
            linalg::apply( A_of( vl ), v, w );
            line_apply( vl, w, nullptr );
            lam = std::sqrt( double( linalg::dot( w, w ) ) );
            linalg::assign( v, w );
        }
        L.pl_lmax = lam;
        util::logroot << "mono lambda_max(P_line A) vl " << vl << ": " << lam << std::endl;
        return lam;
    }

    /// (T10I) radial-line block-tridiagonal factorisation of A on level vl, assembled by probing
    /// (component c, lateral colour (x%2, y%2), radial colour r%3: 36 applies).
    void line_build( const int vl )
    {
        util::Timer t( "mono_line_build" );
        auto&       L = levels_[vl];
        VVec        q( "mono_line_q", *h_.domains[vl], h_.ownership_mask[vl] );
        VVec        z( "mono_line_z", *h_.domains[vl], h_.ownership_mask[vl] );
        const auto  q0 = q.grid_data().comp_[0];
        const int   n0 = q0.extent( 0 ), n1 = q0.extent( 1 ), n2 = q0.extent( 2 ), n3 = q0.extent( 3 );
        // Col(a, x, y, r, (o + 1) * 9 + row * 3 + c) = A[(r + o, row), (r, c)]
        Kokkos::View< double***** > col( "mono_line_col", n0, n1, n2, n3, 27 );
        for ( int c = 0; c < 3; ++c )
            for ( int cx = 0; cx < 2; ++cx )
                for ( int cy = 0; cy < 2; ++cy )
                    for ( int cr = 0; cr < 3; ++cr )
                    {
                        for ( int d = 0; d < 3; ++d )
                        {
                            const auto qd = q.grid_data().comp_[d];
                            Kokkos::parallel_for(
                                "mono_line_probe",
                                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { n0, n1, n2, n3 } ),
                                KOKKOS_LAMBDA( int a, int i, int j, int k ) {
                                    qd( a, i, j, k ) = ( d == c && i % 2 == cx && j % 2 == cy && k % 3 == cr ) ? 1 : 0;
                                } );
                        }
                        Kokkos::fence();
                        linalg::apply( A_of( vl ), q, z );
                        const auto z0 = z.grid_data().comp_[0];
                        const auto z1 = z.grid_data().comp_[1];
                        const auto z2 = z.grid_data().comp_[2];
                        Kokkos::parallel_for(
                            "mono_line_read",
                            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { n0, n1, n2, n3 } ),
                            KOKKOS_LAMBDA( int a, int i, int j, int k ) {
                                if ( i % 2 != cx || j % 2 != cy || k % 3 != cr )
                                    return;
                                for ( int o = -1; o <= 1; ++o )
                                {
                                    const int kk = k + o;
                                    const bool in = kk >= 0 && kk < n3;
                                    col( a, i, j, k, ( o + 1 ) * 9 + 0 * 3 + c ) = in ? double( z0( a, i, j, kk ) ) : 0.0;
                                    col( a, i, j, k, ( o + 1 ) * 9 + 1 * 3 + c ) = in ? double( z1( a, i, j, kk ) ) : 0.0;
                                    col( a, i, j, k, ( o + 1 ) * 9 + 2 * 3 + c ) = in ? double( z2( a, i, j, kk ) ) : 0.0;
                                }
                            } );
                        Kokkos::fence();
                    }
        // physical radial ends per subdomain (r = 0 at r_min, r = nr-1 at r_max); others are shared interfaces
        {
            const auto rr   = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), h_.coords_radii[vl] );
            const int  nr   = rr.extent( 1 );
            double     mm[2] = { 1e300, 1e300 };
            for ( size_t a = 0; a < rr.extent( 0 ); ++a )
            {
                mm[0] = std::min( mm[0], double( rr( a, 0 ) ) );
                mm[1] = std::min( mm[1], -double( rr( a, nr - 1 ) ) );
            }
            MPI_Allreduce( MPI_IN_PLACE, mm, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
            Kokkos::View< int*, Kokkos::HostSpace > hs( "line_sd_h", rr.extent( 0 ) );
            for ( size_t a = 0; a < rr.extent( 0 ); ++a )
                hs( a ) = ( std::abs( double( rr( a, 0 ) ) - mm[0] ) < 1e-9 * mm[0] ? 1 : 0 ) |
                          ( std::abs( double( rr( a, nr - 1 ) ) + mm[1] ) < 1e-9 * std::abs( mm[1] ) ? 2 : 0 );
            L.line_sd = Kokkos::View< int* >( "line_sd", rr.extent( 0 ) );
            Kokkos::deep_copy( L.line_sd, hs );
        }
        L.line_f       = Kokkos::View< ScalarType***** >( "mono_line_f", n0, n3, 27, n1, n2 );
        const auto F   = L.line_f;
        const auto sdf = L.line_sd;
        const int  mode = s_.line_mode > 0 ? s_.line_mode : ( s_.ls_mode == 3 ? 1 : 2 );
        const int  seg  = s_.line_seg;
        Kokkos::parallel_for(
            "mono_line_factor",
            Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >( { 0, 0, 0 }, { n0, n1, n2 } ),
            KOKKOS_LAMBDA( int a, int i, int j ) {
                const bool interior = i > 0 && j > 0 && i < n1 - 1 && j < n2 - 1;
                const int  r0 = ( sdf( a ) & 1 ) ? 0 : 1, r1 = ( sdf( a ) & 2 ) ? n3 - 1 : n3 - 2;
                for ( int k = 0; k < n3; ++k )
                    F( a, k, 0, i, j ) = 0.0; // marker: Minv(0,0) == 0 -> fallback D^-1
                if ( !interior )
                    return;
                double Cp[9] = { 0 };
                for ( int k = r0; k <= r1; ++k )
                {
                    double M[9], Lb[9];
                    for ( int e = 0; e < 9; ++e )
                    {
                        M[e]  = col( a, i, j, k, 9 + e );                                       // A[k, k]
                        Lb[e] = ( mode == 1 && k > r0 && ( seg <= 0 || ( k - r0 ) % seg != 0 ) ) ? col( a, i, j, k - 1, 18 + e ) : 0.0; // A[k, k-1]
                    }
                    // M -= L C'_{k-1}
                    for ( int r = 0; r < 3; ++r )
                        for ( int c = 0; c < 3; ++c )
                        {
                            double sacc = 0;
                            for ( int m = 0; m < 3; ++m )
                                sacc += Lb[r * 3 + m] * Cp[m * 3 + c];
                            M[r * 3 + c] -= sacc;
                        }
                    // invert 3x3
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
                    // C'_k = Mi U_k, U_k = A[k, k+1] = Col(k+1, -1)
                    double Cn[9] = { 0 };
                    if ( mode == 1 && k < r1 && ( seg <= 0 || ( k - r0 ) % seg != seg - 1 ) )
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
                        F( a, k, e, i, j )      = ScalarType( Mi[e] );
                        F( a, k, 9 + e, i, j )  = ScalarType( Cn[e] );
                        F( a, k, 18 + e, i, j ) = ScalarType( Lb[e] );
                        Cp[e]                   = Cn[e];
                    }
                    if ( F( a, k, 0, i, j ) == 0.0 )
                        F( a, k, 0, i, j ) = ScalarType( 1e-30 );
                }
            } );
        Kokkos::fence();
        L.line_ok = true;
        util::logroot << "mono line smoother vl " << vl << " built (mode " << mode << ")" << std::endl;
    }

    /// z <- P z: line / nodal block solves on interior columns, D^-1 elsewhere.
    void line_apply( const int vl, VVec& zv, const VVec* bv )
    {
        auto& L = levels_[vl];
        if ( !L.line_ok )
            line_build( vl );
        util::Timer t( "mono_line_apply" );
        const auto F   = L.line_f;
        const auto sdf = L.line_sd;
        const auto z0 = zv.grid_data().comp_[0], z1 = zv.grid_data().comp_[1], z2 = zv.grid_data().comp_[2];
        const auto d0 = h_.inverse_diagonals[vl].grid_data().comp_[0], d1 = h_.inverse_diagonals[vl].grid_data().comp_[1],
                   d2 = h_.inverse_diagonals[vl].grid_data().comp_[2];
        const int n0 = z0.extent( 0 ), n1 = z0.extent( 1 ), n2 = z0.extent( 2 ), n3 = z0.extent( 3 );
        const bool has_b = bv != nullptr;
        const auto b0 = has_b ? bv->grid_data().comp_[0] : z0, b1 = has_b ? bv->grid_data().comp_[1] : z1,
                   b2 = has_b ? bv->grid_data().comp_[2] : z2;
        const int seg  = s_.line_seg > 0 ? s_.line_seg : n3;
        const int nseg = ( n3 + seg - 1 ) / seg;
        Kokkos::parallel_for(
            "mono_line_fallback",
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
            "mono_line_apply",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { n0, nseg, n1, n2 } ),
            KOKKOS_LAMBDA( int a, int sg, int i, int j ) {
                const int r0 = ( sdf( a ) & 1 ) ? 0 : 1, r1 = ( sdf( a ) & 2 ) ? n3 - 1 : n3 - 2;
                if ( F( a, r0, 0, i, j ) == 0 )
                    return;
                const int ka = r0 + sg * seg;
                const int kb = ( r0 + ( sg + 1 ) * seg - 1 < r1 ) ? r0 + ( sg + 1 ) * seg - 1 : r1;
                if ( ka > r1 )
                    return;
                double yp[3] = { 0, 0, 0 };
                for ( int k = ka; k <= kb; ++k )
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
                for ( int k = kb; k >= ka; --k )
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

    /// (T10I) power estimate of lambda_max(M^-1 S~) on level vl, S~ = B A_hat^-1 G.
    double estimate_p( const int vl )
    {
        util::Timer t( "mono_plam_estimate" );
        auto&       L  = levels_[vl];
        const auto  v0 = L.c_d.grid_data();
        Kokkos::parallel_for(
            "mono_plam_init",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { (long) v0.extent( 0 ), (long) v0.extent( 1 ), (long) v0.extent( 2 ), (long) v0.extent( 3 ) } ),
            KOKKOS_LAMBDA( const long a, const long x, const long y, const long r ) {
                unsigned h = unsigned( a * 73856093u ) ^ unsigned( x * 19349663u ) ^ unsigned( y * 83492791u ) ^ unsigned( r * 2654435761u );
                h ^= h >> 13;
                h *= 0x5bd1e995u;
                h ^= h >> 15;
                v0( a, x, y, r ) = ScalarType( double( h & 0xffff ) / 65535.0 - 0.5 );
            } );
        Kokkos::fence();
        double lam = 0;
        for ( int i = 0; i < s_.plam_est_its; ++i )
        {
            const double nv = std::sqrt( double( linalg::dot( L.c_d, L.c_d ) ) );
            if ( !( nv > 0 ) )
                break;
            linalg::lincomb( L.c_d, { ScalarType( 1.0 / nv ) }, { L.c_d } );
            linalg::apply( G_of( vl ), L.c_d, L.c_g );
            smooth_from_zero( vl, L.c_y, L.c_g );
            linalg::apply( B_of( vl ), L.c_y, L.c_t ); // t = S~ v
            linalg::assign( L.c_x, L.c_t );
            linalg::scale_in_place( L.c_x, L.inv_mass ); // x = M^-1 S~ v
            const double sv = linalg::dot( L.c_t, L.c_d );
            lam             = sv != 0 ? double( linalg::dot( L.c_t, L.c_x ) ) / sv : 0;
            linalg::assign( L.c_d, L.c_x );
        }
        util::logroot << "mono pressure lambda_max(M^-1 S~) estimate vl " << vl << ": " << lam << ", bound "
                      << s_.plam_est * lam << std::endl;
        return lam;
    }
};

} // namespace terra::mantlecirculation
