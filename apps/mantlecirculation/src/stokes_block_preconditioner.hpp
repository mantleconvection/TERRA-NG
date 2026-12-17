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

    const std::shared_ptr< Base >& base() const { return base_; }

    /// x = P b (the base preconditioner without the Chebyshev / exact iteration), for diagnostics.
    void apply_base( SolutionVectorType& x, const SolutionVectorType& b ) { solve_base( x, b ); }

    /// The viscosity changed: estimate the Chebyshev bound again in the next call (if requested).
    void reset_chebyshev_estimate()
    {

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

    /// The viscosity changed: recompute alpha from the next right-hand side.
    void reset_laplacian_weight()
    {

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

        l.alpha = l.weight * bm / bl;
        util::logroot << "Schur preconditioner: b^T M^-1 b / b^T L^-1 b = " << bm / bl << " (continuity right-hand side), alpha = "
                      << l.alpha << std::endl;
    }

    void solve_impl( OperatorType& M, SolutionVectorType& x, const RHSVectorType& b )
    {
        (void) M;
        solve_base( x, b );
    }

  private:
    /// x = P b = M^-1 b (+ alpha L^-1 b).
    void solve_base( SolutionVectorType& x, const RHSVectorType& b )
    {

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

        linalg::lincomb( x, { ScalarType( 1 ), l.alpha }, { l.t, x } );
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

    /// x += Z c, r -= A Z c with c = (Z^T A Z)^-1 Z^T r.
    void correct( ViscousT& A, VectorType& x, VectorType& r )
    {

        if ( built_epoch_ != epoch_() )
            build( A );
        const int m = m_used_;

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
