#pragma once

/// Pieces of the block-triangular Stokes preconditioner for strongly varying viscosity:
///
/// - SchurChebyshevPreconditioner: the Schur complement preconditioner. Either the lumped
///   inverse-viscosity pressure mass M^-1 alone, or a fixed number of Chebyshev steps on the
///   approximate Schur complement S~ = B A~^-1 G (A~^-1 = one cheap velocity V-cycle),
///   preconditioned by P = M^-1 + alpha L^-1. L = B M_u^-1 G is a viscosity-free pressure
///   Laplacian, solved by a few CG steps on a coarser level; alpha is set from the first
///   right-hand side after every viscosity refresh.
///
/// - WeightedBFBT: w-BFBT Schur approximation (Rudi, Stadler, Ghattas 2017); replaces P above when enabled.
///
/// - GCRDeflatedVelocityPrec: the velocity block preconditioner. A few steps of GCR on A,
///   preconditioned by the V-cycle, followed by a Galerkin correction in a small space of
///   rigid rotations below the lithosphere (see rotation_deflation_field()). The rigid rotation
///   of the mantle below a stiff lid over a free-slip core-mantle boundary is the one velocity
///   mode the multigrid hierarchy cannot represent with averaged coarse viscosities.

#include <Kokkos_Core.hpp>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "fe/wedge/operators/shell/prolongation_constant.hpp"
#include "fe/wedge/operators/shell/restriction_constant.hpp"
#include "grid/grid_types.hpp"
#include "linalg/solvers/velocity_prec_handle.hpp"
#include "linalg/vector.hpp"
#include "mpi/mpi.hpp"
#include "util/logging.hpp"
#include "util/timer.hpp"

namespace terra::mantlecirculation {

template < typename PressureMassT >
class SchurChebyshevPreconditioner
{
  public:
    using OperatorType       = PressureMassT;
    using SolutionVectorType = linalg::SrcOf< OperatorType >;
    using RHSVectorType      = linalg::DstOf< OperatorType >;
    using ScalarType         = typename SolutionVectorType::ScalarType;

    /// Pressure Laplacian term alpha L^-1 of the base preconditioner. `solve` returns x ~ L^-1 b.
    struct Laplacian
    {
        std::function< void( SolutionVectorType&, const SolutionVectorType& ) > solve;
        ScalarType                                                               weight = 0.2;
        ScalarType alpha = 0; ///< weight * b^T M^-1 b / b^T L^-1 b of the first right-hand side; 0 = not yet set.
        SolutionVectorType t;
    };

    /// Chebyshev iteration on S~ = B A~^-1 G.
    struct Chebyshev
    {
        int        steps      = 0;
        ScalarType lambda_max = 2.6; ///< upper eigenvalue bound of P S~ (fixed: power iterations underestimate it)
        ScalarType ratio      = 10;  ///< lambda_max / lambda_min
        std::function< void( const SolutionVectorType&, SolutionVectorType& ) > apply_S;
        SolutionVectorType                                                     ones, r, z, d, w;
        int        power_iterations = 0;     ///< > 0: estimate lambda_max(P S~) after every viscosity refresh
        bool       use_estimate     = false; ///< lambda_max = 1.1 x the estimate
        bool       estimated        = false;
        int        ritz_steps       = 0;     ///< agent S: > 0: Lanczos (PCG on S~ with P) Ritz values of P S~ after each refresh
        int        ritz_bound       = 0;     ///< agent S: 1: lambda_max = ritz_factor x the largest Ritz value (overrides power)
        ScalarType ritz_factor      = 1.1;
    };

    /// Replacement of the base preconditioner P (e.g. weighted BFBT): x = P b. Used everywhere P is used
    /// (alone, inside the Chebyshev iteration, inside the exact Schur CG) while `enabled`.
    struct Base
    {
        std::function< void( SolutionVectorType&, const SolutionVectorType& ) > apply;
        bool                                                                     enabled = true;
    };
    void set_base( const std::shared_ptr< Base >& b ) { base_ = b; }
    const std::shared_ptr< Base >& base() const { return base_; }

    /// x = P b (the base preconditioner without the Chebyshev / exact iteration), for diagnostics.
    void apply_base( SolutionVectorType& x, const SolutionVectorType& b ) { solve_base( x, b ); }

    /// The viscosity changed: estimate the Chebyshev bound again in the next call (if requested).
    void reset_chebyshev_estimate()
    {
        if ( chebyshev_ )
            chebyshev_->estimated = false;
    }

    /// Takes the lumped diagonal and inverts it in place (as DiagonalSolver does): later changes of the
    /// diagonal must store the inverse in the same vector.
    explicit SchurChebyshevPreconditioner( SolutionVectorType& lumped_diagonal )
    : inverse_lumped_( lumped_diagonal )
    {
        linalg::invert_entries( inverse_lumped_ );
    }

    /// CG on S~ = B A^-1 G (A^-1 accurate), preconditioned by the base preconditioner: an ideal Schur solve.
    struct Exact
    {
        int        max_iterations = 50;
        ScalarType tolerance      = 1e-6;
        std::function< void( const SolutionVectorType&, SolutionVectorType& ) > apply_S;
        SolutionVectorType                                                     ones, r, z, p, q;
        long total_iterations = 0, calls = 0;
    };
    void set_exact( const std::shared_ptr< Exact >& e ) { exact_ = e; }

    void set_laplacian( const std::shared_ptr< Laplacian >& l ) { laplacian_ = l; }
    void set_chebyshev( const std::shared_ptr< Chebyshev >& c ) { chebyshev_ = c; }

    /// The viscosity changed: recompute alpha from the next right-hand side.
    void reset_laplacian_weight()
    {
        if ( laplacian_ )
            laplacian_->alpha = 0;
    }

    /// Set alpha (if not yet set) from g, the continuity right-hand side before the velocity boundary values
    /// are lifted into it: the lifting term B u_D is concentrated at the surface and would make alpha up to
    /// ~100x too large if alpha were taken from the first preconditioner input. Needs the Chebyshev work vectors;
    /// g with no non-constant part leaves alpha to the first preconditioner input.
    void calibrate_laplacian_weight( const SolutionVectorType& g )
    {
        if ( !laplacian_ || laplacian_->alpha != 0 || !chebyshev_ )
            return;
        auto&            l    = *laplacian_;
        auto&            c    = *chebyshev_;
        const ScalarType mean = linalg::dot( g, c.ones ) / linalg::dot( c.ones, c.ones );
        linalg::lincomb( c.r, { 1.0, -mean }, { g, c.ones } );
        linalg::assign( l.t, c.r );
        linalg::scale_in_place( l.t, inverse_lumped_ );
        l.solve( c.z, c.r );
        const ScalarType bm = linalg::dot( c.r, l.t );
        const ScalarType bl = linalg::dot( c.r, c.z );
        if ( !( bm > 0 && bl > 0 ) || !std::isfinite( bm / bl ) )
            return;
        l.alpha = l.weight * bm / bl;
        util::logroot << "Schur preconditioner: b^T M^-1 b / b^T L^-1 b = " << bm / bl << " (continuity right-hand side), alpha = "
                      << l.alpha << std::endl;
    }

    void solve_impl( OperatorType& M, SolutionVectorType& x, const RHSVectorType& b )
    {
        (void) M;
        if ( exact_ )
            solve_exact( x, b );
        else if ( chebyshev_ && chebyshev_->steps > 0 )
            solve_chebyshev( x, b );
        else
            solve_base( x, b );
    }

  private:
    /// x = P b = M^-1 b (+ alpha L^-1 b).
    void solve_base( SolutionVectorType& x, const RHSVectorType& b )
    {
        if ( base_ && base_->enabled )
        {
            base_->apply( x, b );
            return;
        }
        if ( !laplacian_ )
        {
            linalg::assign( x, b );
            linalg::scale_in_place( x, inverse_lumped_ );
            return;
        }
        auto& l = *laplacian_;
        linalg::assign( l.t, b );
        linalg::scale_in_place( l.t, inverse_lumped_ );
        l.solve( x, b );
        if ( l.alpha == 0 )
        {
            const ScalarType bm = linalg::dot( b, l.t );
            const ScalarType bl = linalg::dot( b, x );
            l.alpha             = l.weight * bm / bl;
            util::logroot << "Schur preconditioner: b^T M^-1 b / b^T L^-1 b = " << bm / bl << ", alpha = " << l.alpha
                          << std::endl;
        }
        linalg::lincomb( x, { ScalarType( 1 ), l.alpha }, { l.t, x } );
    }

    /// `steps` Chebyshev steps on S~ x = b from x = 0 (steps - 1 applications of S~), eigenvalue
    /// interval of P S~ taken as [lambda_max / ratio, lambda_max]. S~ is singular (constant
    /// pressure): the right-hand side is made orthogonal to constants.
    void solve_chebyshev( SolutionVectorType& x, const RHSVectorType& b )
    {
        auto& c = *chebyshev_;
        if ( ( c.power_iterations > 0 || c.ritz_steps > 0 ) && !c.estimated )
        {
            if ( c.power_iterations > 0 )
                estimate_lambda_max( b );
            if ( c.ritz_steps > 0 )
                estimate_ritz( b );
            c.estimated = true;
        }
        const ScalarType n     = linalg::dot( c.ones, c.ones );
        const ScalarType mean  = linalg::dot( b, c.ones ) / n;
        const ScalarType lmax  = c.lambda_max;
        const ScalarType lmin  = lmax / c.ratio;
        const ScalarType theta = 0.5 * ( lmax + lmin ), delta = 0.5 * ( lmax - lmin );
        const ScalarType sigma = theta / delta;
        ScalarType       rho   = 1.0 / sigma;
        linalg::lincomb( c.r, { 1.0, -mean }, { b, c.ones } );
        linalg::assign( x, ScalarType( 0 ) );
        solve_base( c.z, c.r );
        linalg::lincomb( c.d, { 1.0 / theta }, { c.z } );
        for ( int i = 0; i < c.steps; ++i )
        {
            linalg::lincomb( x, { 1.0, 1.0 }, { x, c.d } );
            if ( i + 1 == c.steps )
                break;
            c.apply_S( c.d, c.w );
            linalg::lincomb( c.r, { 1.0, -1.0 }, { c.r, c.w } );
            solve_base( c.z, c.r );
            const ScalarType rho_new = 1.0 / ( 2.0 * sigma - rho );
            linalg::lincomb( c.d, { rho_new * rho, 2.0 * rho_new / delta }, { c.d, c.z } );
            rho = rho_new;
        }
    }

    /// lambda_max(P S~) by power iterations, started from the (mean-free) right-hand side b.
    void estimate_lambda_max( const RHSVectorType& b )
    {
        auto&            c          = *chebyshev_;
        const ScalarType n          = linalg::dot( c.ones, c.ones );
        const auto       remove_mean = [&]( SolutionVectorType& v ) {
            const ScalarType m = linalg::dot( v, c.ones ) / n;
            linalg::lincomb( v, { 1.0, -m }, { v, c.ones } );
        };
        linalg::assign( c.d, b );
        remove_mean( c.d );
        const ScalarType nd  = std::sqrt( linalg::dot( c.d, c.d ) );
        ScalarType       lam = 0;
        if ( nd > 0 )
        {
            linalg::lincomb( c.d, { ScalarType( 1 ) / nd }, { c.d } );
            for ( int k = 0; k < c.power_iterations; ++k )
            {
                c.apply_S( c.d, c.w );
                remove_mean( c.w );
                solve_base( c.z, c.w );
                remove_mean( c.z );
                lam = std::sqrt( linalg::dot( c.z, c.z ) );
                if ( !( lam > 0 ) || !std::isfinite( lam ) )
                    break;
                linalg::lincomb( c.d, { ScalarType( 1 ) / lam }, { c.z } );
            }
        }
        c.estimated = true;
        util::logroot << "Schur Chebyshev: lambda_max(P S~) ~ " << lam << " (" << c.power_iterations
                      << " power iterations)";
        if ( c.use_estimate && lam > 0 && std::isfinite( lam ) )
        {
            c.lambda_max = 1.1 * lam;
            util::logroot << ", Chebyshev interval [" << c.lambda_max / c.ratio << ", " << c.lambda_max << "]";
        }
        util::logroot << std::endl;
    }

  public:
    /// agent S: eigenvalues of a symmetric tridiagonal matrix (diagonal d, off-diagonal e[0..n-2]), implicit QL.
    static std::vector< double > tridiagonal_eigenvalues( std::vector< double > d, std::vector< double > e )
    {
        const int n = static_cast< int >( d.size() );
        e.resize( n, 0.0 );
        for ( int l = 0; l < n; l++ )
        {
            int iter = 0, m;
            do
            {
                for ( m = l; m < n - 1; m++ )
                {
                    const double dd = std::abs( d[m] ) + std::abs( d[m + 1] );
                    if ( std::abs( e[m] ) <= 1e-15 * dd )
                        break;
                }
                if ( m != l )
                {
                    if ( iter++ == 60 )
                        break;
                    double g = ( d[l + 1] - d[l] ) / ( 2.0 * e[l] );
                    double r = std::hypot( g, 1.0 );
                    g        = d[m] - d[l] + e[l] / ( g + ( g >= 0 ? std::abs( r ) : -std::abs( r ) ) );
                    double s = 1.0, c = 1.0, p = 0.0;
                    int    i;
                    for ( i = m - 1; i >= l; i-- )
                    {
                        double f = s * e[i], bb = c * e[i];
                        e[i + 1] = ( r = std::hypot( f, g ) );
                        if ( r == 0.0 )
                        {
                            d[i + 1] -= p;
                            e[m] = 0.0;
                            break;
                        }
                        s        = f / r;
                        c        = g / r;
                        g        = d[i + 1] - p;
                        r        = ( d[i] - g ) * s + 2.0 * c * bb;
                        d[i + 1] = g + ( p = s * r );
                        g        = c * r - bb;
                    }
                    if ( r == 0.0 && i >= l )
                        continue;
                    d[l] -= p;
                    e[l] = g;
                    e[m] = 0.0;
                }
            } while ( m != l );
        }
        std::sort( d.begin(), d.end() );
        return d;
    }

    /// agent S: `ritz_steps` PCG steps on S~ x = b (mean-free) preconditioned by P; logs the Ritz values of P S~ from
    /// the Lanczos tridiagonal (valid when P and S~ are symmetric and P is a fixed linear operator) and any
    /// non-positive r^T P r or p^T S~ p (indefinite P or S~).
    void estimate_ritz( const RHSVectorType& b )
    {
        auto&            c    = *chebyshev_;
        const ScalarType n    = linalg::dot( c.ones, c.ones );
        const auto       remove_mean = [&]( SolutionVectorType& v ) {
            const ScalarType m = linalg::dot( v, c.ones ) / n;
            linalg::lincomb( v, { 1.0, -m }, { v, c.ones } );
        };
        SolutionVectorType& r = c.r;
        SolutionVectorType& z = c.z;
        SolutionVectorType& p = c.d;
        SolutionVectorType& q = c.w;
        linalg::assign( r, b );
        remove_mean( r );
        const double r0 = std::sqrt( linalg::dot( r, r ) );
        solve_base( z, r );
        linalg::assign( p, z );
        double                rz = linalg::dot( r, z );
        std::vector< double > alpha, beta;
        int                   nonpos = 0;
        if ( !( rz > 0 ) )
            nonpos++;
        double rel = 1;
        for ( int it = 0; it < c.ritz_steps; ++it )
        {
            c.apply_S( p, q );
            const double pq = linalg::dot( p, q );
            if ( !( pq > 0 ) )
                nonpos++;
            if ( !( std::abs( pq ) > 0 ) || !std::isfinite( pq ) )
                break;
            const double a = rz / pq;
            alpha.push_back( a );
            linalg::lincomb( r, { 1.0, -a }, { r, q } );
            remove_mean( r );
            rel = std::sqrt( linalg::dot( r, r ) ) / r0;
            solve_base( z, r );
            const double rz_new = linalg::dot( r, z );
            if ( !( rz_new > 0 ) )
                nonpos++;
            const double bt = rz_new / rz;
            beta.push_back( bt );
            rz = rz_new;
            linalg::lincomb( p, { 1.0, bt }, { z, p } );
        }
        const int             k = static_cast< int >( alpha.size() );
        std::vector< double > d( k ), e( k > 0 ? k - 1 : 0 );
        for ( int j = 0; j < k; j++ )
        {
            d[j] = 1.0 / alpha[j] + ( j > 0 ? beta[j - 1] / alpha[j - 1] : 0.0 );
            if ( j + 1 < k )
                e[j] = std::sqrt( std::abs( beta[j] ) ) / alpha[j];
        }
        const auto ev = tridiagonal_eigenvalues( d, e );
        util::logroot << "Schur Ritz (" << k << " PCG steps on S~ with P, residual " << rel << ", non-positive r^T P r / p^T S~ p: "
                      << nonpos << "): ";
        for ( int j = 0; j < k; j++ )
            if ( j < 6 || j >= k - 6 )
                util::logroot << ev[j] << " ";
            else if ( j == 6 )
                util::logroot << "... ";
        if ( k > 0 )
            util::logroot << " condition " << ev[k - 1] / ev[0];
        if ( c.ritz_bound && k > 0 && ev[k - 1] > 0 )
        {
            c.lambda_max = c.ritz_factor * ev[k - 1];
            util::logroot << ", Chebyshev interval [" << c.lambda_max / c.ratio << ", " << c.lambda_max << "]";
        }
        util::logroot << std::endl;
    }

    void solve_exact( SolutionVectorType& x, const RHSVectorType& b )
    {
        auto&            e    = *exact_;
        const ScalarType n    = linalg::dot( e.ones, e.ones );
        const ScalarType mean = linalg::dot( b, e.ones ) / n;
        linalg::lincomb( e.r, { 1.0, -mean }, { b, e.ones } );
        linalg::assign( x, ScalarType( 0 ) );
        const ScalarType r0 = std::sqrt( linalg::dot( e.r, e.r ) );
        int              it = 0;
        if ( r0 > 0 )
        {
            solve_base( e.z, e.r );
            linalg::assign( e.p, e.z );
            ScalarType rz = linalg::dot( e.r, e.z );
            for ( it = 1; it <= e.max_iterations; ++it )
            {
                e.apply_S( e.p, e.q );
                const ScalarType a = rz / linalg::dot( e.p, e.q );
                linalg::lincomb( x, { 1.0, a }, { x, e.p } );
                linalg::lincomb( e.r, { 1.0, -a }, { e.r, e.q } );
                const ScalarType m2 = linalg::dot( e.r, e.ones ) / n;
                linalg::lincomb( e.r, { 1.0, -m2 }, { e.r, e.ones } );
                if ( std::sqrt( linalg::dot( e.r, e.r ) ) <= e.tolerance * r0 )
                    break;
                solve_base( e.z, e.r );
                const ScalarType rz_new = linalg::dot( e.r, e.z );
                linalg::lincomb( e.p, { 1.0, rz_new / rz }, { e.z, e.p } );
                rz = rz_new;
            }
        }
        e.total_iterations += std::min( it, e.max_iterations );
        e.calls++;
        util::logroot << "Exact Schur solve: " << std::min( it, e.max_iterations ) << " CG steps (mean "
                      << double( e.total_iterations ) / e.calls << ")" << std::endl;
    }

    std::shared_ptr< Exact >     exact_;
    std::shared_ptr< Base >      base_;
    SolutionVectorType           inverse_lumped_;
    std::shared_ptr< Laplacian > laplacian_;
    std::shared_ptr< Chebyshev > chebyshev_;
};

/// Weighted BFBT Schur complement approximation (Rudi, Stadler, Ghattas, SISC 2017, eq. (8)):
///   S^-1 ~ K_l^-1 ( B C^-1 A D^-1 G ) K_r^-1,   K_l = B C^-1 G,   K_r = B D^-1 G,
/// D the right and C the left diagonal weight (C = D unless own_left). The K solves are CG from zero with
/// a fixed number of steps (optionally stopped at a relative residual), preconditioned by the hook `mg`
/// (a V-cycle on K, see StokesContext::build_bfbt_kmg) or a diagonal.
template < typename ViscousT, typename GradientT, typename DivergenceT, typename PVec >
struct WeightedBFBT
{
    using VVec       = linalg::SrcOf< ViscousT >;
    using ScalarType = typename PVec::ScalarType;

    ViscousT    A;
    GradientT   G;
    DivergenceT B;
    VVec        inverse_diagonal, tu, tu2; ///< inverse_diagonal = D^-1 (right weight)
    PVec        ones, r, p, ap, z, y;
    int         iterations = 1;
    PVec        inverse_lumped;            ///< diagonal K preconditioner if !own_l_prec (shared with the mass preconditioner)
    PVec        l_prec;                    ///< diagonal K_r preconditioner (if own_l_prec)
    bool        own_l_prec = false;
    VVec        inverse_left;              ///< C^-1 (if own_left)
    PVec        l_prec_left;
    bool        own_left = false;
    ScalarType  rtol     = 0;
    /// z = M^-1 r for the K solve of side 0 (right, D) or 1 (left, C); empty: diagonal.
    std::function< void( PVec&, const PVec&, int ) > mg;
    bool   logged = false;
    long   solves = 0, cg_iterations = 0, nonpositive = 0;
    double seconds = 0;
    int        kmode    = 0; ///< agent K: 0 = CG, 1 = stationary iteration with the preconditioner (no inner products)
    ScalarType ones_dot = 0;

    void apply( PVec& x, const PVec& b )
    {
        solve_K( y, b, 0 ); // K_r^-1
        linalg::apply( G, y, tu );
        linalg::scale_in_place( tu, inverse_diagonal ); // D^-1
        linalg::apply( A, tu, tu2 );
        linalg::scale_in_place( tu2, own_left ? inverse_left : inverse_diagonal ); // C^-1
        linalg::apply( B, tu2, z );
        linalg::assign( y, z );
        solve_K( x, y, 1 ); // K_l^-1
    }

    void apply_K( const PVec& in, PVec& out, const int side )
    {
        linalg::apply( G, in, tu );
        linalg::scale_in_place( tu, ( side == 1 && own_left ) ? inverse_left : inverse_diagonal );
        linalg::apply( B, tu, out );
    }

    void precondition_K( PVec& zz, const PVec& rr, const int side )
    {
        if ( mg )
        {
            mg( zz, rr, side );
            return;
        }
        linalg::assign( zz, rr );
        if ( side == 1 && own_left )
            linalg::scale_in_place( zz, l_prec_left );
        else
            linalg::scale_in_place( zz, own_l_prec ? l_prec : inverse_lumped );
    }

    /// x ~ K^-1 b (side 0: K_r, side 1: K_l), preconditioned CG from x = 0. K is singular (constant pressure):
    /// the right-hand side is made orthogonal to constants.
    void solve_K( PVec& x, const PVec& b_in, const int side )
    {
        const double     t_start = MPI_Wtime();
        if ( !( ones_dot > 0 ) )
            ones_dot = linalg::dot( ones, ones );
        const ScalarType n       = ones_dot;
        const ScalarType mean    = linalg::dot( b_in, ones ) / n;
        linalg::lincomb( r, { 1.0, -mean }, { b_in, ones } );
        if ( kmode == 1 )
        {
            // Stationary iteration x <- x + M^-1 (r - K x) from x = 0 (iterations = 1: one plain V-cycle).
            const bool log_this = solves < 4 || solves % 50 < 2;
            precondition_K( x, r, side );
            for ( int it = 1; it < iterations; ++it )
            {
                apply_K( x, ap, side );
                linalg::lincomb( ap, { 1.0, -1.0 }, { r, ap } );
                precondition_K( z, ap, side );
                linalg::lincomb( x, { 1.0, 1.0 }, { x, z } );
            }
            cg_iterations += iterations;
            Kokkos::fence();
            seconds += MPI_Wtime() - t_start;
            if ( log_this )
            {
                const ScalarType r0 = std::sqrt( linalg::dot( r, r ) );
                apply_K( x, ap, side );
                linalg::lincomb( ap, { 1.0, -1.0 }, { r, ap } );
                util::logroot << "BFBT: K solve " << solves << " (" << ( side == 0 ? "right" : "left" ) << ", stationary, "
                              << iterations << " steps): residual reduced by " << std::sqrt( linalg::dot( ap, ap ) ) / r0
                              << ", time in K solves " << seconds << " s" << std::endl;
            }
            logged = true;
            ++solves;
            return;
        }
        linalg::assign( x, ScalarType( 0 ) );
        precondition_K( z, r, side );
        linalg::assign( p, z );
        ScalarType       rz       = linalg::dot( r, z );
        const ScalarType r0       = std::sqrt( linalg::dot( r, r ) );
        const bool       log_this = solves < 4 || solves % 50 < 2;
        ScalarType       rnorm    = r0;
        int              it       = 0;
        for ( ; it < iterations; ++it )
        {
            apply_K( p, ap, side );
            const ScalarType pap = linalg::dot( p, ap );
            if ( !( std::abs( pap ) > std::numeric_limits< ScalarType >::min() ) || !( std::abs( rz ) > 0 ) )
                break;
            if ( !( pap > 0 ) || !( rz > 0 ) )
            {
                if ( nonpositive++ < 5 )
                    util::logroot << "BFBT WARNING: K solve " << solves << " (side " << side << ") iteration " << it
                                  << ": p^T K p = " << pap << ", r^T z = " << rz << " (both must be positive)" << std::endl;
            }
            const ScalarType alpha = rz / pap;
            linalg::lincomb( x, { 1.0, alpha }, { x, p } );
            linalg::lincomb( r, { 1.0, -alpha }, { r, ap } );
            if ( rtol > 0 || ( log_this && it + 1 == iterations ) )
            {
                rnorm = std::sqrt( linalg::dot( r, r ) );
                if ( rtol > 0 && rnorm <= rtol * r0 )
                {
                    ++it;
                    break;
                }
            }
            if ( it + 1 == iterations )
            {
                ++it;
                break; // the next search direction is not needed
            }
            precondition_K( z, r, side );
            const ScalarType rz_new = linalg::dot( r, z );
            const ScalarType beta   = rz_new / rz;
            rz                      = rz_new;
            linalg::lincomb( p, { 1.0, beta }, { z, p } );
        }
        cg_iterations += it;
        Kokkos::fence();
        seconds += MPI_Wtime() - t_start;
        if ( log_this )
        {
            if ( !( rtol > 0 ) )
                rnorm = std::sqrt( linalg::dot( r, r ) );
            util::logroot << "BFBT: K solve " << solves << " (" << ( side == 0 ? "right" : "left" )
                          << "): residual reduced by " << rnorm / r0 << " in " << it << " CG iterations ("
                          << ( mg ? "V-cycle" : "diagonal" ) << " preconditioner); total CG iterations " << cg_iterations
                          << ", time in K solves " << seconds << " s" << std::endl;
        }
        logged = true;
        ++solves;
    }
};

/// x ~ L^-1 b for L = B M_u^-1 G on the pressure level minus `depth`: the right-hand side is restricted level
/// by level, made orthogonal to constants, solved by a fixed number of unpreconditioned CG steps, and the
/// solution is prolongated back. G and B act between that level and the velocity level one above it.
template < typename ScalarType, typename GradientT, typename DivergenceT >
struct CoarsePressureLaplacian
{
    using PVec = linalg::VectorW1Scalar< ScalarType >;
    using VVec = linalg::VectorW1Vec< ScalarType >;

    GradientT                                                                       G;
    DivergenceT                                                                     B;
    VVec                                                                            tu, inv_mass;
    std::vector< fe::wedge::operators::shell::RestrictionConstant< ScalarType > > R;
    fe::wedge::operators::shell::ProlongationConstant< ScalarType >                P;
    std::vector< PVec >                                                             bl, xl; ///< [k]: pressure level - 1 - k
    PVec                                                                            r, p, ap, ones;
    int                                                                             iterations = 10;

    CoarsePressureLaplacian( GradientT g, DivergenceT b, VVec t, VVec m )
    : G( std::move( g ) )
    , B( std::move( b ) )
    , tu( std::move( t ) )
    , inv_mass( std::move( m ) )
    , P( linalg::OperatorApplyMode::Replace )
    {}

    void apply_L( const PVec& in, PVec& out )
    {
        linalg::apply( G, in, tu );
        linalg::scale_in_place( tu, inv_mass );
        linalg::apply( B, tu, out );
    }

    void solve( PVec& x, const PVec& b )
    {
        const int depth = static_cast< int >( R.size() );
        for ( int k = 0; k < depth; ++k )
            linalg::apply( R[k], k == 0 ? b : bl[k - 1], bl[k] );
        auto&            bc   = bl[depth - 1];
        auto&            xc   = xl[depth - 1];
        const ScalarType mean = linalg::dot( bc, ones ) / linalg::dot( ones, ones );
        linalg::lincomb( r, { 1.0, -mean }, { bc, ones } );
        linalg::assign( xc, ScalarType( 0 ) );
        linalg::assign( p, r );
        ScalarType rr = linalg::dot( r, r );
        for ( int it = 0; it < iterations; ++it )
        {
            apply_L( p, ap );
            const ScalarType pap = linalg::dot( p, ap );
            if ( !( pap > 0 ) || !( rr > 0 ) )
                break;
            const ScalarType a = rr / pap;
            linalg::lincomb( xc, { 1.0, a }, { xc, p } );
            linalg::lincomb( r, { 1.0, -a }, { r, ap } );
            const ScalarType rr_new = linalg::dot( r, r );
            linalg::lincomb( p, { 1.0, rr_new / rr }, { r, p } );
            rr = rr_new;
        }
        for ( int k = depth - 1; k >= 1; --k )
            linalg::apply( P, xl[k], xl[k - 1] );
        linalg::apply( P, xl[0], x );
    }
};

/// Rotation deflation field number idx: rigid rotation e_k x x (k = idx % 3) times the radial hat function
/// j = idx / 3 of the relative height f = (r - r_min) / (r_max - r_min) with nodes t_0 < ... < t_{n-1} < 1:
/// psi_0 = 1 below t_0 and decreases linearly to 0 at t_1; psi_j is the hat with peak t_j that vanishes at
/// t_{j-1} and t_{j+1} (t_n = 1, so every field vanishes at the surface and keeps no-slip values). A
/// rotation has no radial component, so free-slip conditions hold as well.
template < typename ScalarType >
void rotation_deflation_field(
    const int                                    idx,
    const std::vector< double >&                 nodes,
    const grid::Grid3DDataVec< ScalarType, 3 >&  coords_shell,
    const grid::Grid2DDataScalar< ScalarType >&  coords_radii,
    const double                                 r_min,
    const double                                 r_max,
    linalg::VectorW1Vec< ScalarType >&           z )
{
    struct Nodes
    {
        double t[16];
        int    n = 0;
    } nd;
    for ( const double t : nodes )
        if ( nd.n < 16 )
            nd.t[nd.n++] = t;
    const int  j     = idx / 3;
    const int  k     = idx % 3;
    auto       zg    = z.grid_data();
    const auto radii = coords_radii;
    const auto cs    = coords_shell;
    Kokkos::parallel_for(
        "rotation_deflation_field",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 }, { zg.extent( 0 ), zg.extent( 1 ), zg.extent( 2 ), zg.extent( 3 ) } ),
        KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
            const double R   = radii( sd, r );
            const double f   = ( R - r_min ) / ( r_max - r_min );
            const double pk  = nd.t[j];
            const double lo  = j > 0 ? nd.t[j - 1] : -1.0;
            const double hi  = j + 1 < nd.n ? nd.t[j + 1] : 1.0;
            double       psi = 0.0;
            if ( j == 0 && f <= pk )
                psi = 1.0;
            else if ( f > lo && f <= pk )
                psi = ( f - lo ) / ( pk - lo );
            else if ( f > pk && f < hi )
                psi = ( hi - f ) / ( hi - pk );
            const double x0 = R * cs( sd, x, y, 0 ), x1 = R * cs( sd, x, y, 1 ), x2 = R * cs( sd, x, y, 2 );
            double       v0 = 0, v1 = 0, v2 = 0;
            if ( k == 0 )
            {
                v1 = -x2;
                v2 = x1;
            }
            else if ( k == 1 )
            {
                v0 = x2;
                v2 = -x0;
            }
            else
            {
                v0 = -x1;
                v1 = x0;
            }
            zg( sd, x, y, r, 0 ) = psi * v0;
            zg( sd, x, y, r, 1 ) = psi * v1;
            zg( sd, x, y, r, 2 ) = psi * v2;
        } );
    Kokkos::fence();
}

/// search2 CLEAN-S s11: scalar (pressure) field Y(n) times a radial hat: degree 1 (l = 1): n_m, m < 3; degree 2: the five
/// quadratic forms n^T S_m n used by vsh_deflation_field (same hats and top rule).
template < typename ScalarType >
void ysh_deflation_field(
    const int                                   l,
    const int                                   m,
    const int                                   j,
    const std::vector< double >&                nodes,
    const int                                   top,
    const grid::Grid3DDataVec< ScalarType, 3 >& coords_shell,
    const grid::Grid2DDataScalar< ScalarType >& coords_radii,
    const double                                r_min,
    const double                                r_max,
    linalg::VectorW1Scalar< ScalarType >&       z )
{
    struct Nodes
    {
        double t[16];
        int    n = 0;
    } nd;
    for ( const double t : nodes )
        if ( nd.n < 16 )
            nd.t[nd.n++] = t;
    auto       zg    = z.grid_data();
    const auto radii = coords_radii;
    const auto cs    = coords_shell;
    Kokkos::parallel_for(
        "ysh_deflation_field",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 }, { zg.extent( 0 ), zg.extent( 1 ), zg.extent( 2 ), zg.extent( 3 ) } ),
        KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
            const double R   = radii( sd, r );
            const double f   = ( R - r_min ) / ( r_max - r_min );
            const double pk  = nd.t[j];
            const double lo  = j > 0 ? nd.t[j - 1] : -1.0;
            const double hi  = j + 1 < nd.n ? nd.t[j + 1] : 1.0;
            double       psi = 0.0;
            if ( j == 0 && f <= pk )
                psi = 1.0;
            else if ( f > lo && f <= pk )
                psi = ( f - lo ) / ( pk - lo );
            else if ( top && j + 1 == nd.n && f > pk )
                psi = 1.0;
            else if ( f > pk && f < hi )
                psi = ( hi - f ) / ( hi - pk );
            double n[3] = { double( cs( sd, x, y, 0 ) ), double( cs( sd, x, y, 1 ) ), double( cs( sd, x, y, 2 ) ) };
            const double nn = Kokkos::sqrt( n[0] * n[0] + n[1] * n[1] + n[2] * n[2] );
            for ( int d = 0; d < 3; ++d )
                n[d] /= nn;
            double Y = 0.0;
            if ( l == 1 )
                Y = n[m];
            else if ( m == 0 )
                Y = n[0] * n[0] - n[1] * n[1];
            else if ( m == 1 )
                Y = n[0] * n[0] + n[1] * n[1] - 2.0 * n[2] * n[2];
            else if ( m == 2 )
                Y = 2.0 * n[0] * n[1];
            else if ( m == 3 )
                Y = 2.0 * n[0] * n[2];
            else
                Y = 2.0 * n[1] * n[2];
            zg( sd, x, y, r ) = psi * Y;
        } );
    Kokkos::fence();
}

/// search2 CLEAN-S s11: tangential low-degree vector spherical harmonic field times a radial hat (same hats as
/// rotation_deflation_field; top != 0: the last hat stays 1 above its peak, so the field keeps a surface value,
/// which free slip allows). type 0 = toroidal degree 1 (e_m x n, m < 3), 1 = toroidal degree 2 (n x S_m n, m < 5),
/// 2 = consoidal degree 1 (grad_s of n_m), 3 = consoidal degree 2 (grad_s of n^T S_m n); n = unit position.
/// All fields are tangential (free-slip admissible).
template < typename ScalarType >
void vsh_deflation_field(
    const int                                   type,
    const int                                   m,
    const int                                   j,
    const std::vector< double >&                nodes,
    const int                                   top,
    const grid::Grid3DDataVec< ScalarType, 3 >& coords_shell,
    const grid::Grid2DDataScalar< ScalarType >& coords_radii,
    const double                                r_min,
    const double                                r_max,
    linalg::VectorW1Vec< ScalarType >&          z )
{
    struct Nodes
    {
        double t[16];
        int    n = 0;
    } nd;
    for ( const double t : nodes )
        if ( nd.n < 16 )
            nd.t[nd.n++] = t;
    auto       zg    = z.grid_data();
    const auto radii = coords_radii;
    const auto cs    = coords_shell;
    Kokkos::parallel_for(
        "vsh_deflation_field",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 }, { zg.extent( 0 ), zg.extent( 1 ), zg.extent( 2 ), zg.extent( 3 ) } ),
        KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
            const double R   = radii( sd, r );
            const double f   = ( R - r_min ) / ( r_max - r_min );
            const double pk  = nd.t[j];
            const double lo  = j > 0 ? nd.t[j - 1] : -1.0;
            const double hi  = j + 1 < nd.n ? nd.t[j + 1] : 1.0;
            double       psi = 0.0;
            if ( j == 0 && f <= pk )
                psi = 1.0;
            else if ( f > lo && f <= pk )
                psi = ( f - lo ) / ( pk - lo );
            else if ( top && j + 1 == nd.n && f > pk )
                psi = 1.0;
            else if ( f > pk && f < hi )
                psi = ( hi - f ) / ( hi - pk );
            double n[3] = { double( cs( sd, x, y, 0 ) ), double( cs( sd, x, y, 1 ) ), double( cs( sd, x, y, 2 ) ) };
            const double nn = Kokkos::sqrt( n[0] * n[0] + n[1] * n[1] + n[2] * n[2] );
            for ( int d = 0; d < 3; ++d )
                n[d] /= nn;
            double w[3] = { 0, 0, 0 }; // e_m (degree 1) or S_m n (degree 2)
            if ( type == 0 || type == 2 )
                w[m] = 1.0;
            else if ( m == 0 )
            {
                w[0] = n[0];
                w[1] = -n[1];
            }
            else if ( m == 1 )
            {
                w[0] = n[0];
                w[1] = n[1];
                w[2] = -2.0 * n[2];
            }
            else if ( m == 2 )
            {
                w[0] = n[1];
                w[1] = n[0];
            }
            else if ( m == 3 )
            {
                w[0] = n[2];
                w[2] = n[0];
            }
            else
            {
                w[1] = n[2];
                w[2] = n[1];
            }
            double v[3];
            if ( type == 4 ) // s12: divergence-free poloidal degree 1, radial profile g = sin((j+1) pi f):
            {                //      u = 2 g / R n_m n + ( g / R + g' ) grad_1 n_m  (div u = 0, u.n = 0 on both shells)
                const double kk = ( j + 1 ) * 3.14159265358979323846;
                const double g  = Kokkos::sin( kk * f ), gp = kk * Kokkos::cos( kk * f ) / ( r_max - r_min );
                const double nm = n[m];
                for ( int d = 0; d < 3; ++d )
                    v[d] = 2.0 * g / R * nm * n[d] + ( g / R + gp ) * ( ( d == m ? 1.0 : 0.0 ) - nm * n[d] );
                psi = 1.0;
            }
            else if ( type == 5 ) // s12: divergence-free poloidal degree 2 (Y = n.w, grad_1 Y = 2 (w - Y n), l(l+1) = 6)
            {
                const double kk = ( j + 1 ) * 3.14159265358979323846;
                const double g  = Kokkos::sin( kk * f ), gp = kk * Kokkos::cos( kk * f ) / ( r_max - r_min );
                const double Y  = n[0] * w[0] + n[1] * w[1] + n[2] * w[2];
                for ( int d = 0; d < 3; ++d )
                    v[d] = 6.0 * g / R * Y * n[d] + ( g / R + gp ) * 2.0 * ( w[d] - Y * n[d] );
                psi = 1.0;
            }
            else if ( type <= 1 ) // toroidal: n x w
            {
                v[0] = n[1] * w[2] - n[2] * w[1];
                v[1] = n[2] * w[0] - n[0] * w[2];
                v[2] = n[0] * w[1] - n[1] * w[0];
            }
            else // consoidal: w - (n.w) n
            {
                const double nw = n[0] * w[0] + n[1] * w[1] + n[2] * w[2];
                for ( int d = 0; d < 3; ++d )
                    v[d] = w[d] - nw * n[d];
            }
            zg( sd, x, y, r, 0 ) = psi * v[0];
            zg( sd, x, y, r, 1 ) = psi * v[1];
            zg( sd, x, y, r, 2 ) = psi * v[2];
        } );
    Kokkos::fence();
}

/// Galerkin correction of a velocity iterate in the space spanned by m deflation fields Z:
/// c = (Z^T A Z)^-1 Z^T r, x += Z c, r -= A Z c. Z and W = A Z are stored component-wise in two 5-D arrays;
/// one fused multi-dot kernel (one MPI_Allreduce) and one update kernel per correction. The space is rebuilt
/// when epoch() changes (viscosity refresh).
/// Low-degree velocity fields for the deflation space (--stokes-low-degree-deflation), idx in [0, 34):
///   0..7   radial      sin(pi f) Y n                       (Y = x, y, z, xy, yz, xz, x^2-y^2, 2z^2-x^2-y^2 on the unit sphere)
///   8..23  poloidal    psi_j(f) grad_h Y                   (psi_0 = 1 - f, psi_1 = f)
///   24..33 toroidal    psi_j(f) n x grad_h Y, degree 2 only
/// f = (R - r_min) / (r_max - r_min). Free-slip: the radial fields vanish at both boundaries, the others are tangential.
template < typename ScalarType >
void low_degree_deflation_field(
    const int                                   idx,
    const grid::Grid3DDataVec< ScalarType, 3 >& coords_shell,
    const grid::Grid2DDataScalar< ScalarType >& coords_radii,
    const double                                r_min,
    const double                                r_max,
    linalg::VectorW1Vec< ScalarType >&          z )
{
    auto       zg    = z.grid_data();
    const auto radii = coords_radii;
    const auto cs    = coords_shell;
    Kokkos::parallel_for(
        "low_degree_deflation_field",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 }, { zg.extent( 0 ), zg.extent( 1 ), zg.extent( 2 ), zg.extent( 3 ) } ),
        KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
            const double f = ( radii( sd, r ) - r_min ) / ( r_max - r_min );
            const double n0 = cs( sd, x, y, 0 ), n1 = cs( sd, x, y, 1 ), n2 = cs( sd, x, y, 2 );
            int          kind, j, yi;
            if ( idx < 8 )
            {
                kind = 0;
                j    = 0;
                yi   = idx;
            }
            else if ( idx < 24 )
            {
                kind = 1;
                j    = ( idx - 8 ) / 8;
                yi   = ( idx - 8 ) % 8;
            }
            else
            {
                kind = 2;
                j    = ( idx - 24 ) / 5;
                yi   = 3 + ( idx - 24 ) % 5;
            }
            double Y = 0, g0 = 0, g1 = 0, g2 = 0;
            switch ( yi )
            {
            case 0: Y = n0; g0 = 1; break;
            case 1: Y = n1; g1 = 1; break;
            case 2: Y = n2; g2 = 1; break;
            case 3: Y = n0 * n1; g0 = n1; g1 = n0; break;
            case 4: Y = n1 * n2; g1 = n2; g2 = n1; break;
            case 5: Y = n0 * n2; g0 = n2; g2 = n0; break;
            case 6: Y = n0 * n0 - n1 * n1; g0 = 2 * n0; g1 = -2 * n1; break;
            default: Y = 2 * n2 * n2 - n0 * n0 - n1 * n1; g0 = -2 * n0; g1 = -2 * n1; g2 = 4 * n2; break;
            }
            const double gn = g0 * n0 + g1 * n1 + g2 * n2; // tangential gradient
            g0 -= gn * n0;
            g1 -= gn * n1;
            g2 -= gn * n2;
            double v0, v1, v2;
            if ( kind == 0 )
            {
                const double a = Kokkos::sin( 3.14159265358979323846 * f ) * Y;
                v0 = a * n0;
                v1 = a * n1;
                v2 = a * n2;
            }
            else
            {
                const double psi = ( j == 0 ) ? 1.0 - f : f;
                if ( kind == 1 )
                {
                    v0 = psi * g0;
                    v1 = psi * g1;
                    v2 = psi * g2;
                }
                else
                {
                    v0 = psi * ( n1 * g2 - n2 * g1 );
                    v1 = psi * ( n2 * g0 - n0 * g2 );
                    v2 = psi * ( n0 * g1 - n1 * g0 );
                }
            }
            zg( sd, x, y, r, 0 ) = v0;
            zg( sd, x, y, r, 1 ) = v1;
            zg( sd, x, y, r, 2 ) = v2;
        } );
    Kokkos::fence();
}

/// Diagnostics switch (stokes_snapshot --sweep-deflproof-off-from): VelocityDeflation::correct does nothing while set.
inline bool& dp_deflation_off_flag()
{
    static bool off = false;
    return off;
}

template < typename ViscousT >
class VelocityDeflation
{
  public:
    using VectorType = linalg::SrcOf< ViscousT >;
    using ScalarType = typename VectorType::ScalarType;
    using MakeVector = std::function< VectorType( const std::string& ) >;

    VelocityDeflation(
        const int                                 m,
        std::function< void( int, VectorType& ) > gen,
        std::function< int() >                    epoch,
        const MakeVector&                         make )
    : m_( m )
    , gen_( std::move( gen ) )
    , epoch_( std::move( epoch ) )
    , make_( make )
    {}

    /// agent MC: skip the residual update r -= A Z c and/or store Z in single precision (port by agent MF).
    void set_cheap( const bool skip_residual, const bool float_z )
    {
        skip_residual_ = skip_residual;
        float_z_       = float_z;
    }

    /// T10K: residual-free correction. build() additionally stores W = A Z in float; correct_rf() takes
    /// Z^T r = Z^T b - W^T x - q with q_i = z_i^T G p supplied by the caller (no operator apply per call).
    void enable_residual_free() { rf_ = true; }
    void ensure_built( ViscousT& A )
    {
        if ( built_epoch_ != epoch_() )
            build( A );
    }
    int built_epoch() const { return built_epoch_; }
    /// Z^T v (all-reduced) for the m_used() deflation fields.
    std::vector< double > zdot( const VectorType& v ) const { return m_used_ > 0 ? multidot( v, m_used_ ) : std::vector< double >(); }
    int m_used() const { return m_used_; }
    /// out = z_i.
    void z_vector( const int i, VectorType& out ) const
    {
        const auto g  = out.grid_data();
        auto       Zb = Zb_;
        auto       Zf = Zf_;
        const bool fz = float_z_;
        Kokkos::parallel_for(
            "deflation_z_vector",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                for ( int c = 0; c < 3; c++ )
                    g( sd, x, y, r, c ) = fz ? double( Zf( 3 * i + c, sd, x, y, r ) ) : double( Zb( 3 * i + c, sd, x, y, r ) );
            } );
        Kokkos::fence();
    }
    void correct_rf( ViscousT& A, VectorType& x, const VectorType& b, const std::vector< double >& q )
    {
        ensure_built( A );
        const int m = m_used_;
        if ( m == 0 )
            return;
        std::vector< double > c = multidot_bw_( b, x, m );
        for ( int i = 0; i < m; i++ )
            c[i] -= q[i];
        for ( int i = 0; i < m; i++ )
        {
            for ( int k = 0; k < i; k++ )
                c[i] -= L_[i * m + k] * c[k];
            c[i] /= L_[i * m + i];
        }
        for ( int i = m - 1; i >= 0; i-- )
        {
            for ( int k = i + 1; k < m; k++ )
                c[i] -= L_[k * m + i] * c[k];
            c[i] /= L_[i * m + i];
        }
        Kokkos::View< double*, Kokkos::HostSpace > ch( c.data(), m );
        Kokkos::View< double* >                    cd( "deflation_c", m );
        Kokkos::deep_copy( cd, ch );
        const auto xg = x.grid_data();
        auto       Zb = Zb_;
        auto       Zf = Zf_;
        const bool fz = float_z_;
        Kokkos::parallel_for(
            "deflation_update_rf",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { xg.extent( 0 ), xg.extent( 1 ), xg.extent( 2 ), xg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int xx, int y, int rr ) {
                for ( int cc = 0; cc < 3; cc++ )
                {
                    double ax = 0;
                    for ( int i = 0; i < m; i++ )
                        ax += cd( i ) * ( fz ? double( Zf( 3 * i + cc, sd, xx, y, rr ) ) : double( Zb( 3 * i + cc, sd, xx, y, rr ) ) );
                    xg( sd, xx, y, rr, cc ) += ax;
                }
            } );
        kernels::common::vec_fence();
    }
    /// x += Z c, r -= A Z c with c = (Z^T A Z)^-1 Z^T r.
    void correct( ViscousT& A, VectorType& x, VectorType& r )
    {
        if ( dp_deflation_off_flag() )
            return;
        if ( built_epoch_ != epoch_() )
            build( A );
        const int m = m_used_;
        if ( m == 0 )
            return;
        std::vector< double > c = multidot( r, m );
        for ( int i = 0; i < m; i++ ) // L y = Z^T r
        {
            for ( int k = 0; k < i; k++ )
                c[i] -= L_[i * m + k] * c[k];
            c[i] /= L_[i * m + i];
        }
        for ( int i = m - 1; i >= 0; i-- ) // L^T c = y
        {
            for ( int k = i + 1; k < m; k++ )
                c[i] -= L_[k * m + i] * c[k];
            c[i] /= L_[i * m + i];
        }
        Kokkos::View< double*, Kokkos::HostSpace > ch( c.data(), m );
        Kokkos::View< double* >                    cd( "deflation_c", m );
        Kokkos::deep_copy( cd, ch );
        const auto xg = x.grid_data();
        const auto rg = r.grid_data();
        auto       Zb = Zb_;
        auto       Wb = Wb_;
        if ( float_z_ || skip_residual_ )
        {
            auto       Zf   = Zf_;
            const bool fz   = float_z_;
            const bool skip = skip_residual_;
            Kokkos::parallel_for(
                "deflation_update_cheap",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { xg.extent( 0 ), xg.extent( 1 ), xg.extent( 2 ), xg.extent( 3 ) } ),
                KOKKOS_LAMBDA( int sd, int xx, int y, int rr ) {
                    for ( int cc = 0; cc < 3; cc++ )
                    {
                        double ax = 0, ar = 0;
                        for ( int i = 0; i < m; i++ )
                        {
                            ax += cd( i ) * ( fz ? double( Zf( 3 * i + cc, sd, xx, y, rr ) ) : double( Zb( 3 * i + cc, sd, xx, y, rr ) ) );
                            if ( !skip )
                                ar += cd( i ) * Wb( 3 * i + cc, sd, xx, y, rr );
                        }
                        xg( sd, xx, y, rr, cc ) += ax;
                        if ( !skip )
                            rg( sd, xx, y, rr, cc ) -= ar;
                    }
                } );
            Kokkos::fence();
            return;
        }
        Kokkos::parallel_for(
            "deflation_update",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { xg.extent( 0 ), xg.extent( 1 ), xg.extent( 2 ), xg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int xx, int y, int rr ) {
                for ( int cc = 0; cc < 3; cc++ )
                {
                    double ax = 0, ar = 0;
                    for ( int i = 0; i < m; i++ )
                    {
                        ax += cd( i ) * Zb( 3 * i + cc, sd, xx, y, rr );
                        ar += cd( i ) * Wb( 3 * i + cc, sd, xx, y, rr );
                    }
                    xg( sd, xx, y, rr, cc ) += ax;
                    rg( sd, xx, y, rr, cc ) -= ar;
                }
            } );
        Kokkos::fence();
    }

  private:
    using Big   = Kokkos::View< ScalarType***** >;
    using BigF  = Kokkos::View< float***** >;
    using VGrid = std::remove_cv_t< std::remove_reference_t< decltype( std::declval< const VectorType& >().grid_data() ) > >;
    using MGrid = grid::Grid4DDataScalar< grid::NodeOwnershipFlag >;

    /// sum[i] = v . z_i over the owned nodes, for i < value_count.
    struct MultiDot
    {
        using value_type = double[];
        using size_type  = unsigned;
        unsigned value_count;
        VGrid    v;
        Big      Z;
        BigF     Zf;
        bool     fz = false;
        MGrid    mask;
        int      nx, ny, nr;
        KOKKOS_INLINE_FUNCTION void operator()( const long idx, value_type sum ) const
        {
            const int r = static_cast< int >( idx % nr );
            long      t = idx / nr;
            const int y = static_cast< int >( t % ny );
            t /= ny;
            const int x  = static_cast< int >( t % nx );
            const int sd = static_cast< int >( t / nx );
            if ( !util::has_flag( mask( sd, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                return;
            const double v0 = v( sd, x, y, r, 0 ), v1 = v( sd, x, y, r, 1 ), v2 = v( sd, x, y, r, 2 );
            if ( fz )
                for ( unsigned i = 0; i < value_count; i++ )
                    sum[i] += v0 * double( Zf( 3 * i, sd, x, y, r ) ) + v1 * double( Zf( 3 * i + 1, sd, x, y, r ) ) +
                              v2 * double( Zf( 3 * i + 2, sd, x, y, r ) );
            else
                for ( unsigned i = 0; i < value_count; i++ )
                    sum[i] += v0 * Z( 3 * i, sd, x, y, r ) + v1 * Z( 3 * i + 1, sd, x, y, r ) + v2 * Z( 3 * i + 2, sd, x, y, r );
        }
        KOKKOS_INLINE_FUNCTION void init( value_type s ) const
        {
            for ( unsigned i = 0; i < value_count; i++ )
                s[i] = 0;
        }
        KOKKOS_INLINE_FUNCTION void join( value_type d, const value_type s ) const
        {
            for ( unsigned i = 0; i < value_count; i++ )
                d[i] += s[i];
        }
    };

    /// sum[i] = b . z_i - x . w_i over the owned nodes (w = A z stored in float).
    struct MultiDotBW
    {
        using value_type = double[];
        using size_type  = unsigned;
        unsigned value_count;
        VGrid    b, xv;
        Big      Z;
        BigF     Zf, Wf;
        bool     fz = false;
        MGrid    mask;
        int      nx, ny, nr;
        KOKKOS_INLINE_FUNCTION void operator()( const long idx, value_type sum ) const
        {
            const int r = static_cast< int >( idx % nr );
            long      t = idx / nr;
            const int y = static_cast< int >( t % ny );
            t /= ny;
            const int x  = static_cast< int >( t % nx );
            const int sd = static_cast< int >( t / nx );
            if ( !util::has_flag( mask( sd, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                return;
            const double b0 = b( sd, x, y, r, 0 ), b1 = b( sd, x, y, r, 1 ), b2 = b( sd, x, y, r, 2 );
            const double x0 = xv( sd, x, y, r, 0 ), x1 = xv( sd, x, y, r, 1 ), x2 = xv( sd, x, y, r, 2 );
            for ( unsigned i = 0; i < value_count; i++ )
            {
                const double z0 = fz ? double( Zf( 3 * i, sd, x, y, r ) ) : double( Z( 3 * i, sd, x, y, r ) );
                const double z1 = fz ? double( Zf( 3 * i + 1, sd, x, y, r ) ) : double( Z( 3 * i + 1, sd, x, y, r ) );
                const double z2 = fz ? double( Zf( 3 * i + 2, sd, x, y, r ) ) : double( Z( 3 * i + 2, sd, x, y, r ) );
                sum[i] += b0 * z0 + b1 * z1 + b2 * z2 - x0 * double( Wf( 3 * i, sd, x, y, r ) ) -
                          x1 * double( Wf( 3 * i + 1, sd, x, y, r ) ) - x2 * double( Wf( 3 * i + 2, sd, x, y, r ) );
            }
        }
        KOKKOS_INLINE_FUNCTION void init( value_type s ) const
        {
            for ( unsigned i = 0; i < value_count; i++ )
                s[i] = 0;
        }
        KOKKOS_INLINE_FUNCTION void join( value_type d, const value_type s ) const
        {
            for ( unsigned i = 0; i < value_count; i++ )
                d[i] += s[i];
        }
    };
    std::vector< double > multidot_bw_( const VectorType& b, const VectorType& x, const int m ) const
    {
        const auto  g = b.grid_data();
        MultiDotBW  f;
        f.value_count = static_cast< unsigned >( m );
        f.b           = g;
        f.xv          = x.grid_data();
        f.Z           = Zb_;
        f.Zf          = Zf_;
        f.Wf          = Wf_;
        f.fz          = float_z_;
        f.mask        = b.mask_data();
        f.nx          = static_cast< int >( g.extent( 1 ) );
        f.ny          = static_cast< int >( g.extent( 2 ) );
        f.nr          = static_cast< int >( g.extent( 3 ) );
        const long N  = static_cast< long >( g.extent( 0 ) ) * f.nx * f.ny * f.nr;
        Kokkos::View< double*, Kokkos::HostSpace > res( "deflation_multidot_bw", m );
        Kokkos::parallel_reduce( "deflation_multidot_bw", Kokkos::RangePolicy< long >( 0, N ), f, res );
        Kokkos::fence();
        std::vector< double > out( res.data(), res.data() + m );
        MPI_Allreduce( MPI_IN_PLACE, out.data(), m, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return out;
    }
    std::vector< double > multidot( const VectorType& v, const int m ) const
    {
        const auto g = v.grid_data();
        MultiDot   f;
        f.value_count = static_cast< unsigned >( m );
        f.v           = g;
        f.Z           = Zb_;
        f.Zf          = Zf_;
        f.fz          = float_z_;
        f.mask        = v.mask_data();
        f.nx          = static_cast< int >( g.extent( 1 ) );
        f.ny          = static_cast< int >( g.extent( 2 ) );
        f.nr          = static_cast< int >( g.extent( 3 ) );
        const long N  = static_cast< long >( g.extent( 0 ) ) * f.nx * f.ny * f.nr;
        Kokkos::View< double*, Kokkos::HostSpace > res( "deflation_multidot", m );
        Kokkos::parallel_reduce( "deflation_multidot", Kokkos::RangePolicy< long >( 0, N ), f, res );
        Kokkos::fence();
        std::vector< double > out( res.data(), res.data() + m );
        MPI_Allreduce( MPI_IN_PLACE, out.data(), m, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return out;
    }

    /// Z, W = A Z and the Cholesky factor of G = Z^T A Z.
    void build( ViscousT& A )
    {
        util::Timer timer( "velocity_deflation_setup" );
        VectorType  tz = make_( "deflation_tz" ), tw = make_( "deflation_tw" );
        const auto  g  = tz.grid_data();
        const int   m  = m_;
        if ( float_z_ && Zf_.extent( 0 ) != static_cast< size_t >( 3 * m ) )
            Zf_ = BigF( "deflation_Zf", 3 * m, g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) );
        if ( !float_z_ && Zb_.extent( 0 ) != static_cast< size_t >( 3 * m ) )
            Zb_ = Big( "deflation_Z", 3 * m, g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) );
        if ( !skip_residual_ && Wb_.extent( 0 ) != static_cast< size_t >( 3 * m ) )
            Wb_ = Big( "deflation_W", 3 * m, g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) );
        if ( rf_ && Wf_.extent( 0 ) != static_cast< size_t >( 3 * m ) )
            Wf_ = BigF( "deflation_Wf", 3 * m, g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) );
        std::vector< double > G( m * m, 0.0 );
        for ( int j = 0; j < m; j++ )
        {
            gen_( j, tz );
            const auto zg = tz.grid_data();
            if ( float_z_ )
            {
                Kokkos::parallel_for(
                    "deflation_round",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                        for ( int c = 0; c < 3; c++ )
                            zg( sd, x, y, r, c ) = double( float( zg( sd, x, y, r, c ) ) );
                    } );
                Kokkos::fence();
            }
            linalg::apply( A, tz, tw );
            const auto wg   = tw.grid_data();
            auto       Zb   = Zb_;
            auto       Zf   = Zf_;
            auto       Wb   = Wb_;
            const bool fz   = float_z_;
            const bool skip = skip_residual_;
            auto       Wf   = Wf_;
            const bool rf   = rf_;
            Kokkos::parallel_for(
                "deflation_store",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) } ),
                KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                    for ( int c = 0; c < 3; c++ )
                    {
                        if ( fz )
                            Zf( 3 * j + c, sd, x, y, r ) = float( zg( sd, x, y, r, c ) );
                        else
                            Zb( 3 * j + c, sd, x, y, r ) = zg( sd, x, y, r, c );
                        if ( !skip )
                            Wb( 3 * j + c, sd, x, y, r ) = wg( sd, x, y, r, c );
                        if ( rf )
                            Wf( 3 * j + c, sd, x, y, r ) = float( wg( sd, x, y, r, c ) );
                    }
                } );
            Kokkos::fence();
            const auto d = multidot( tw, j + 1 ); // z_i^T A z_j, i <= j
            for ( int i = 0; i <= j; i++ )
                G[i * m + j] = G[j * m + i] = d[i];
        }
        double dmax = 0;
        for ( int i = 0; i < m; i++ )
            dmax = std::max( dmax, std::abs( G[i * m + i] ) );
        L_.assign( m * m, 0.0 );
        bool ok = true;
        for ( int i = 0; i < m && ok; i++ )
            for ( int j = 0; j <= i; j++ )
            {
                double sum = G[i * m + j];
                for ( int k = 0; k < j; k++ )
                    sum -= L_[i * m + k] * L_[j * m + k];
                if ( i == j )
                {
                    if ( !( sum > 1e-14 * dmax ) )
                    {
                        ok = false;
                        break;
                    }
                    L_[i * m + i] = std::sqrt( sum );
                }
                else
                    L_[i * m + j] = sum / L_[j * m + j];
            }
        m_used_      = ok ? m : 0;
        built_epoch_ = epoch_();
        util::logroot << "Velocity deflation: " << m << " fields, Cholesky of Z^T A Z "
                      << ( ok ? "ok" : "FAILED (deflation off)" ) << std::endl;
    }

    int                                       m_;
    std::function< void( int, VectorType& ) > gen_;
    std::function< int() >                    epoch_;
    MakeVector                                make_;
    int                                       m_used_      = 0;
    int                                       built_epoch_ = -1;
    Big                                       Zb_, Wb_;
    BigF                                      Zf_, Wf_;
    bool                                      skip_residual_ = false, float_z_ = false, rf_ = false;
    std::vector< double >                     L_; ///< Cholesky factor of Z^T A Z, row-major m x m
};

/// Velocity preconditioner: `steps` steps of GCR (flexible, full orthogonalisation) on A x = b from x = 0,
/// each preconditioned by the base preconditioner (one V-cycle), then optionally a VelocityDeflation correction.
template < typename ViscousT >
class GCRDeflatedVelocityPrec : public linalg::solvers::VelocityPrecHandle< ViscousT >::Impl
{
  public:
    using Base       = typename linalg::solvers::VelocityPrecHandle< ViscousT >::Impl;
    using VectorType = linalg::SrcOf< ViscousT >;
    using ScalarType = typename VectorType::ScalarType;
    using MakeVector = std::function< VectorType( const std::string& ) >;

    GCRDeflatedVelocityPrec( std::shared_ptr< Base > base, const int steps, const MakeVector& make )
    : base_( std::move( base ) )
    , steps_( steps )
    , make_( make )
    , r_( make( "vel_gcr_r" ) )
    {
        for ( int i = 0; i < steps; i++ )
        {
            Z_.push_back( make( "vel_gcr_Z" ) );
            Q_.push_back( make( "vel_gcr_Q" ) );
        }
    }

    void set_deflation( std::unique_ptr< VelocityDeflation< ViscousT > > deflation ) { deflation_ = std::move( deflation ); }

    void solve_impl( ViscousT& A, VectorType& x, const VectorType& b ) override
    {
        linalg::assign( r_, b );
        linalg::assign( x, ScalarType( 0 ) );
        for ( int i = 0; i < steps_; ++i )
        {
            linalg::assign( Z_[i], ScalarType( 0 ) );
            base_->solve_impl( A, Z_[i], r_ );
            linalg::apply( A, Z_[i], Q_[i] );
            for ( int j = 0; j < i; ++j )
            {
                const ScalarType h = linalg::dot( Q_[i], Q_[j] );
                linalg::lincomb( Q_[i], { 1.0, -h }, { Q_[i], Q_[j] } );
                linalg::lincomb( Z_[i], { 1.0, -h }, { Z_[i], Z_[j] } );
            }
            const ScalarType nq = std::sqrt( linalg::dot( Q_[i], Q_[i] ) );
            if ( !( nq > std::numeric_limits< ScalarType >::min() ) || !std::isfinite( nq ) )
                break;
            linalg::lincomb( Q_[i], { 1.0 / nq }, { Q_[i] } );
            linalg::lincomb( Z_[i], { 1.0 / nq }, { Z_[i] } );
            const ScalarType a = linalg::dot( r_, Q_[i] );
            linalg::lincomb( x, { 1.0, a }, { x, Z_[i] } );
            linalg::lincomb( r_, { 1.0, -a }, { r_, Q_[i] } );
        }
        if ( deflation_ )
            deflation_->correct( A, x, r_ );
    }

  private:
    std::shared_ptr< Base >                          base_;
    int                                              steps_;
    MakeVector                                       make_;
    VectorType                                       r_;
    std::vector< VectorType >                        Z_, Q_;
    std::unique_ptr< VelocityDeflation< ViscousT > > deflation_;
};

/// Velocity preconditioner A^-1 by PCG preconditioned by the base preconditioner (one V-cycle from zero) to a
/// relative tolerance: an (almost) exact velocity block. `project` (may be empty) removes near-null modes.
template < typename ViscousT >
class ExactVelocityPrec : public linalg::solvers::VelocityPrecHandle< ViscousT >::Impl
{
  public:
    using Base       = typename linalg::solvers::VelocityPrecHandle< ViscousT >::Impl;
    using VectorType = linalg::SrcOf< ViscousT >;
    using ScalarType = typename VectorType::ScalarType;
    using MakeVector = std::function< VectorType( const std::string& ) >;

    ExactVelocityPrec(
        std::shared_ptr< Base >                   base,
        const ScalarType                          tolerance,
        const int                                 max_iterations,
        const MakeVector&                         make,
        std::function< void( VectorType& ) >      project,
        const std::string&                        tag )
    : base_( std::move( base ) )
    , tol_( tolerance )
    , max_its_( max_iterations )
    , project_( std::move( project ) )
    , tag_( tag )
    , r_( make( "vel_exact_r" ) )
    , z_( make( "vel_exact_z" ) )
    , p_( make( "vel_exact_p" ) )
    , q_( make( "vel_exact_q" ) )
    {}

    void solve_impl( ViscousT& A, VectorType& x, const VectorType& b ) override
    {
        linalg::assign( r_, b );
        if ( project_ )
            project_( r_ );
        linalg::assign( x, ScalarType( 0 ) );
        const ScalarType r0 = std::sqrt( linalg::dot( r_, r_ ) );
        int              it = 0;
        if ( r0 > 0 )
        {
            linalg::assign( z_, ScalarType( 0 ) );
            base_->solve_impl( A, z_, r_ );
            linalg::assign( p_, z_ );
            ScalarType rz = linalg::dot( r_, z_ );
            for ( it = 1; it <= max_its_; ++it )
            {
                linalg::apply( A, p_, q_ );
                const ScalarType a = rz / linalg::dot( p_, q_ );
                linalg::lincomb( x, { 1.0, a }, { x, p_ } );
                linalg::lincomb( r_, { 1.0, -a }, { r_, q_ } );
                if ( project_ )
                    project_( r_ );
                if ( std::sqrt( linalg::dot( r_, r_ ) ) <= tol_ * r0 )
                    break;
                linalg::assign( z_, ScalarType( 0 ) );
                base_->solve_impl( A, z_, r_ );
                const ScalarType rz_new = linalg::dot( r_, z_ );
                linalg::lincomb( p_, { 1.0, rz_new / rz }, { z_, p_ } );
                rz = rz_new;
            }
        }
        total_ += std::min( it, max_its_ );
        calls_++;
        if ( !tag_.empty() )
            util::logroot << tag_ << ": " << std::min( it, max_its_ ) << " PCG steps (mean " << double( total_ ) / calls_
                          << ")" << std::endl;
    }

  private:
    std::shared_ptr< Base >              base_;
    ScalarType                           tol_;
    int                                  max_its_;
    std::function< void( VectorType& ) > project_;
    std::string                          tag_;
    VectorType                           r_, z_, p_, q_;
    long                                 total_ = 0, calls_ = 0;
};

} // namespace terra::mantlecirculation
