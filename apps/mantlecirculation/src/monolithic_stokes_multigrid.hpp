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

            L.ones = ps( "mono_onesl_" );

            linalg::assign( L.ones, ScalarType( 1 ) );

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

            
            const double s2_vpow = s2_depth_value( "S2_VPOW_D", fine - vl );
            L.smoother.emplace( sm_order, h_.inverse_diagonals[vl], smoother_tmps, sm_steps,
                                s2_vpow > 0 ? static_cast< int >( s2_vpow ) : s_.smoother_power_iterations );
            if ( vl == fine )
                base_fine_steps_ = sm_steps;
            {
                double lo = s_.smoother_lmin, hi = s_.smoother_lmax;

                
                const double s2_lo = s2_depth_value( "S2_VLMIN_D", fine - vl ), s2_hi = s2_depth_value( "S2_VLMAX_D", fine - vl );

                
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
            {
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

        }
        if ( want == line_on_ )
            return;
        for ( const int vl : line_vls_ )
        {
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

        // Compatible pressure right-hand side: remove the constant component.
        const double mean = linalg::dot( b.block_2(), ones_p_ ) / linalg::dot( ones_p_, ones_p_ );
        lincomb_( g_mean0_, { 1.0, -mean }, { b.block_2(), ones_p_ } );
        linalg::assign( x.block_1(), ScalarType( 0 ) );
        linalg::assign( x.block_2(), ScalarType( 0 ) );

        cycle( fine, x.block_1(), x.block_2(), b.block_1(), g_mean0_, true );

        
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

        if ( s_.pstep_ahat > 0 && vl > h_.velocity_level - s_.pstep_ahat_levels )
        {

            linalg::assign( y, v );
            linalg::scale_in_place( y, h_.inverse_diagonals[vl] );
            lincomb_( y, { s_.pstep_ahat_scale / lmax_D( vl ) }, { y } );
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
            if ( plc > 0 && vl < h_.velocity_level )
                lmax *= plc;
        }

        

        const bool use_fp = vl == h_.velocity_level && fine_prec_ &&
                            ( fine_sweeps_ == 0 || ( fine_sweeps_ == 1 && in_pre_ ) || ( fine_sweeps_ == 2 && !in_pre_ ) );
        const bool use_cb = !use_fp && s_.cb_max_level > 0 && vl <= s_.cb_max_level && vl >= s_.cb_min_level;
        const bool use_kd = !use_fp && !use_cb && vl >= s_.kd_min_level && vl <= s_.kd_max_level && robust_active();
        if ( use_kd )
        {
            build_kd( vl );
            if ( s_.kd_lambda < 0 ) // (GC) kd_lambda_floor: only raise the fixed bound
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

        }
        const auto precond = [&]( PVec& out, const PVec& in ) {
            if ( use_kd )
            {
                linalg::assign( out, in );
                linalg::scale_in_place( out, L.kd_inv );
            }
            else {
                linalg::assign( out, in );
                linalg::scale_in_place( out, L.inv_mass );
            }
        };
        linalg::apply( B_of( vl ), u, L.c_r );
        lincomb_( L.c_r, { 1.0, -1.0 }, { L.c_r, g } ); // r = B u - g
        const bool do_log = L.n_calls < s_.log_calls;
        ++L.n_calls;

        

        

        double ratio = s_.pressure_chebyshev_ratio;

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

        const bool gd_sg = gd_smooth_ > 0 && vl >= gd_minl_ && vl <= h_.velocity_level - gd_skipfine_;
        double     gd_x[6];

        int        npre     = ( fine_lvl && s_.fine_pre_sweeps >= 0 ) ? s_.fine_pre_sweeps : s_.sweeps;
        int        npost    = ( fine_lvl && s_.fine_post_sweeps >= 0 ) ? s_.fine_post_sweeps : s_.sweeps;

        if ( fine_lvl && s2_fine_pre_override >= 0 )
            npre = s2_fine_pre_override;

        
        // agent GC: sweeps on the levels below the K-cycle level (vl <= fine - 2), -1: sweeps
        if ( vl <= std::min( h_.velocity_level - 2, s_.low_max_level ) && s_.low_pre_sweeps >= 0 )
            npre = s_.low_pre_sweeps;
        if ( vl <= std::min( h_.velocity_level - 2, s_.low_max_level ) && s_.low_post_sweeps >= 0 )
            npost = s_.low_post_sweeps;
        for ( int s = 0; s < npre; ++s )
        {
            {
                uzawa( vl, u, p, f, g, true, zero && s == 0 );

            }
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

        {
            util::Timer timer( "mono_prolongate" );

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

        double gd_r1u = 0, gd_r1p = 0, gd_c1u = 0, gd_c1p = 0, gd_a = 1, gd_b = 1;

        g_hg_ = &g;

        
        for ( int s = 0; s < npost; ++s )
        {
            {

                uzawa( vl, u, p, f, g, false );
            }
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

        
        gd_cnt_.assign( h_.velocity_level + 1, 0 );

    }

    static double gd_dot_( const VVec& a, const VVec& b ) { return static_cast< double >( linalg::dot( a, b ) ); }
    static double gd_dotp_( const PVec& a, const PVec& b ) { return static_cast< double >( linalg::dot( a, b ) ); }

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

        for ( auto& g : gal_ )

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

        

        
        const auto km = hs_list_( "HS_KMIN" );
        if ( km.size() > 0 )
            hs_kmin_ = static_cast< int >( km[0] );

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

        const double ks_r0 = deep ? std::sqrt( std::max( 0.0, static_cast< double >( kwdot_( c, C.k_ru, C.k_ru ) + linalg::dot( C.k_rp, C.k_rp ) ) ) ) : 0.0;
        if ( deep )
            ++ks_calls_;
        const bool   ck  = c == 1;
        const double ck0 = ck ? std::sqrt( static_cast< double >( kwdot_( c, C.k_ru, C.k_ru ) + linalg::dot( C.k_rp, C.k_rp ) ) ) : 0.0;
        double       ckn = ck0;
        int          cki = 0;
        for ( int i = 0; i < k; ++i )
        {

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

        }
        if ( cd_calls_ >= cd_n_ )
            return;
        ++cd_calls_;
        s2_cd_alloc_( vl );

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

};

} // namespace terra::mantlecirculation
