#pragma once

/// Low-degree Galerkin coarse space for the free-slip Stokes system (--stokes-coarse-space-*).
///
/// With free slip at both boundaries the slowest error of the block and monolithic preconditioners is
/// whole-mantle flow of spherical-harmonic degree 1-2 together with its pressure. The coarse space Z holds
/// analytic fields psi_j(r) x (real harmonic of degree <= lmax):
///   t  tangential poloidal velocity  psi_j grad_h Y
///   r  radial velocity               psi_j Y n          (hats that vanish at both boundaries)
///   o  toroidal velocity             psi_j n x grad_h Y (degree >= 2)
///   1  degree-1 toroidal velocity    as o, without the lowest hat (keeps the rigid rotations out of the span)
///   p  pressure                      psi_j Y
///   q  degree-1 toroidal velocity    all hats (agent GC; for a Dirichlet boundary, see eval_u)
/// psi_j are the piecewise linear hats of the relative height f = (r - r_min) / (r_max - r_min) on the given
/// nodes. Velocity fields lose their component along the operator's free-slip normals on the boundaries.
/// Every field is scaled to unit Euclidean norm. E = Z^T K Z is assembled with one Stokes operator application
/// per field and factorised by LU with complete pivoting (E is a saddle point matrix, unsymmetric with TALA).
///
/// Fields are never stored: the kernels evaluate them from the coordinates, so the space costs no memory.
/// apply( x, b, inner ) is the two-level preconditioner
///   pre  (mode 1): x_c = Z E^-1 Z^T b, x = x_c + inner( b - K x_c )
///   post (mode 2): x = inner( b ), x += Z E^-1 Z^T ( b - K x )
/// with one extra operator application per stage.

#include "util/s20_config.hpp"
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "grid/grid_types.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "linalg/vector.hpp"
#include "mpi/mpi.hpp"
#include "util/bit_masking.hpp"
#include "util/logging.hpp"
#include "util/timer.hpp"

namespace terra::mantlecirculation {

namespace coarse_space_detail {

struct Hats
{
    double t[32];
    int    n = 0;
    // agent HB: tabulated radial profiles (hat index j < 0 -> profile -j-1) on pn uniform points in f = 0..1
    double pv[2][129];
    int    pn = 0;
};

/// agent HB: radial profiles set by the solver before a (re)build: [0] rigid rotation r / r_max,
/// [1] lowest toroidal degree-1 mode of the 1D layer-mean viscosity (Couette eigenproblem). Uniform in f.
inline std::vector< double > g_hb_profile[2];

/// Hat j of the nodes t_0 = 0 < ... < t_{n-1} = 1 at f.
KOKKOS_INLINE_FUNCTION double hat( const Hats& h, const int j, const double f )
{
    if ( j < 0 )
    {
        if ( h.pn < 2 )
            return 0.0;
        const double* p = h.pv[-j - 1];
        double        u = f * ( h.pn - 1 );
        u               = u < 0 ? 0 : ( u > h.pn - 1 ? h.pn - 1 : u );
        int i           = static_cast< int >( u );
        if ( i >= h.pn - 1 )
            i = h.pn - 2;
        const double a = u - i;
        return ( 1 - a ) * p[i] + a * p[i + 1];
    }
    const double tj = h.t[j];
    if ( f < tj )
    {
        if ( j == 0 )
            return 1.0;
        const double tl = h.t[j - 1];
        return f <= tl ? 0.0 : ( f - tl ) / ( tj - tl );
    }
    if ( j == h.n - 1 )
        return 1.0;
    const double tr = h.t[j + 1];
    return f >= tr ? 0.0 : ( tr - f ) / ( tr - tj );
}

/// Real harmonic number k (degree 1: 0..2, degree 2: 3..7, degree 3: 8..14) as a homogeneous harmonic
/// polynomial at the unit vector n, and its tangential gradient on the unit sphere.
KOKKOS_INLINE_FUNCTION void harmonic( const int k, const double x, const double y, const double z, double& Y, double g[3] )
{
    int l = 1;
    switch ( k )
    {
    case 0: Y = x; g[0] = 1; g[1] = 0; g[2] = 0; break;
    case 1: Y = y; g[0] = 0; g[1] = 1; g[2] = 0; break;
    case 2: Y = z; g[0] = 0; g[1] = 0; g[2] = 1; break;
    case 3: l = 2; Y = x * y; g[0] = y; g[1] = x; g[2] = 0; break;
    case 4: l = 2; Y = y * z; g[0] = 0; g[1] = z; g[2] = y; break;
    case 5: l = 2; Y = x * z; g[0] = z; g[1] = 0; g[2] = x; break;
    case 6: l = 2; Y = x * x - y * y; g[0] = 2 * x; g[1] = -2 * y; g[2] = 0; break;
    case 7: l = 2; Y = 2 * z * z - x * x - y * y; g[0] = -2 * x; g[1] = -2 * y; g[2] = 4 * z; break;
    case 8: l = 3; Y = x * ( x * x - 3 * y * y ); g[0] = 3 * x * x - 3 * y * y; g[1] = -6 * x * y; g[2] = 0; break;
    case 9: l = 3; Y = y * ( 3 * x * x - y * y ); g[0] = 6 * x * y; g[1] = 3 * x * x - 3 * y * y; g[2] = 0; break;
    case 10: l = 3; Y = z * ( x * x - y * y ); g[0] = 2 * x * z; g[1] = -2 * y * z; g[2] = x * x - y * y; break;
    case 11: l = 3; Y = x * y * z; g[0] = y * z; g[1] = x * z; g[2] = x * y; break;
    case 12:
        l = 3;
        Y = x * ( 4 * z * z - x * x - y * y );
        g[0] = 4 * z * z - 3 * x * x - y * y; g[1] = -2 * x * y; g[2] = 8 * x * z;
        break;
    case 13:
        l = 3;
        Y = y * ( 4 * z * z - x * x - y * y );
        g[0] = -2 * x * y; g[1] = 4 * z * z - x * x - 3 * y * y; g[2] = 8 * y * z;
        break;
    default:
        l = 3;
        Y = z * ( 2 * z * z - 3 * x * x - 3 * y * y );
        g[0] = -6 * x * z; g[1] = -6 * y * z; g[2] = 6 * z * z - 3 * x * x - 3 * y * y;
        break;
    }
    // Euler: grad Y . n = l Y for a homogeneous polynomial of degree l (|n| = 1).
    const double gn = l * Y;
    g[0] -= gn * x;
    g[1] -= gn * y;
    g[2] -= gn * z;
}

/// Velocity field (kind 0 t, 1 r, 2 o/1) of hat j and harmonic k at unit vector n and relative height f.
KOKKOS_INLINE_FUNCTION void velocity_field(
    const Hats& h, const int kind, const int j, const int k, const double n[3], const double f, double v[3] )
{
    const double psi = hat( h, j, f );
    v[0] = v[1] = v[2] = 0.0;
    if ( psi == 0.0 )
        return;
    double Y, g[3];
    harmonic( k, n[0], n[1], n[2], Y, g );
    if ( kind == 0 )
    {
        v[0] = psi * g[0];
        v[1] = psi * g[1];
        v[2] = psi * g[2];
    }
    else if ( kind == 1 )
    {
        v[0] = psi * Y * n[0];
        v[1] = psi * Y * n[1];
        v[2] = psi * Y * n[2];
    }
    else
    {
        v[0] = psi * ( n[1] * g[2] - n[2] * g[1] );
        v[1] = psi * ( n[2] * g[0] - n[0] * g[2] );
        v[2] = psi * ( n[0] * g[1] - n[1] * g[0] );
    }
}

KOKKOS_INLINE_FUNCTION double pressure_field( const Hats& h, const int j, const int k, const double n[3], const double f )
{
    const double psi = hat( h, j, f );
    if ( psi == 0.0 )
        return 0.0;
    double Y, g[3];
    harmonic( k, n[0], n[1], n[2], Y, g );
    return psi * Y;
}

} // namespace coarse_space_detail

template < typename ScalarType, typename StokesT, typename SVec >
class StokesCoarseSpace
{
  public:
    using BMask      = grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag >;
    using Coords     = grid::Grid3DDataVec< ScalarType, 3 >;
    using Radii      = grid::Grid2DDataScalar< ScalarType >;
    using InnerSolve = std::function< void( SVec&, const SVec& ) >;

    struct Level
    {
        Coords cs;
        Radii  radii;
    };

    StokesCoarseSpace(
        StokesT*                   K,
        SVec                       t1,
        SVec                       t2,
        SVec                       t3,
        const Level&               vel,
        const Level&               pre,
        const BMask&               bmask,
        const Coords&              normals_cmb,
        const Coords&              normals_surface,
        const double               r_min,
        const double               r_max,
        const std::vector< double >& nodes,
        const int                  lmax,
        const std::string&         kinds,
        const int                  mode,
        const int                  type,
        const int                  rebuild,
        std::function< int() >     epoch )
    : K_( K )
    , t1_( std::move( t1 ) )
    , t2_( std::move( t2 ) )
    , t3_( std::move( t3 ) )
    , vel_( vel )
    , pre_( pre )
    , bmask_( bmask )
    , nc_( normals_cmb )
    , ns_( normals_surface )
    , r_min_( r_min )
    , r_max_( r_max )
    , mode_( mode )
    , ls_( type == 1 )
    , rebuild_( rebuild < 1 ? 1 : rebuild )
    , epoch_( std::move( epoch ) )
    {
        if ( nodes.size() < 2 || nodes.size() > 32 || lmax < 1 || lmax > 3 )
            Kokkos::abort( "--stokes-coarse-space: 2 to 32 nodes (first 0, last 1), lmax 1..3" );
        for ( const double t : nodes )
            hats_.t[hats_.n++] = t;
        const int nk = lmax * ( lmax + 2 );
        const int n  = hats_.n;
        auto has = [&]( char c ) { return kinds.find( c ) != std::string::npos; };
        std::vector< int > spec;
        auto add = [&]( int kind, int j, int k ) { spec.insert( spec.end(), { kind, j, k } ); };
        if ( has( 't' ) )
            for ( int j = 0; j < n; ++j )
                for ( int k = 0; k < nk; ++k )
                    add( 0, j, k );
        if ( has( 'r' ) )
            for ( int j = 1; j + 1 < n; ++j )
                for ( int k = 0; k < nk; ++k )
                    add( 1, j, k );
        // agent HW: TERRA_HW_CS_TOP=f drops the toroidal hats whose node lies at relative height >= f
        double hw_top = 2.0;
        if ( const char* e = terra::s20_env( "TERRA_HW_CS_TOP" ) )
            hw_top = std::atof( e );
        if ( has( 'o' ) )
            for ( int j = 0; j < n; ++j )
                if ( hats_.t[j] < hw_top )
                    for ( int k = 3; k < nk; ++k )
                        add( 2, j, k );
        if ( has( '1' ) )
            for ( int j = 1; j < n; ++j )
                for ( int k = 0; k < 3; ++k )
                    add( 2, j, k );
        if ( has( 'q' ) ) // agent GC: degree-1 toroidal on all hats (Dirichlet boundary: rotation is not a null mode)
            for ( int j = 0; j < n; ++j )
                for ( int k = 0; k < 3; ++k )
                    add( 2, j, k );
        if ( has( 'c' ) ) // agent HB: degree-1 toroidal with the rigid-rotation and the 1D Couette-mode radial profiles
            for ( int j = -1; j >= -2; --j )
                for ( int k = 0; k < 3; ++k )
                    add( 2, j, k );
        mv_ = static_cast< int >( spec.size() / 3 );
        if ( has( 'p' ) )
            for ( int j = 0; j < n; ++j )
                for ( int k = 0; k < nk; ++k )
                    add( 3, j, k );
        m_ = static_cast< int >( spec.size() / 3 );
        spec_   = Kokkos::View< int** >( "coarse_spec", m_, 3 );
        spec_h_ = Kokkos::create_mirror_view( spec_ );
        for ( int i = 0; i < m_; ++i )
            for ( int c = 0; c < 3; ++c )
                spec_h_( i, c ) = spec[3 * i + c];
        Kokkos::deep_copy( spec_, spec_h_ );
        scale_   = Kokkos::View< double* >( "coarse_scale", m_ );
        coef_    = Kokkos::View< double* >( "coarse_coef", m_ );
        scale_h_ = Kokkos::create_mirror_view( scale_ );
        util::logroot << "Stokes coarse space: " << m_ << " fields (" << mv_ << " velocity, " << m_ - mv_
                      << " pressure), " << n << " radial hats, degree <= " << lmax << ", kinds " << kinds << ", mode "
                      << mode_ << ", rebuilt every " << rebuild_ << " viscosity refreshes" << std::endl;
    }

    int size() const { return m_; }

    void apply( SVec& x, const SVec& b, const InnerSolve& inner )
    {
        const int ep = epoch_();
        if ( built_epoch_ < 0 || ep - built_epoch_ >= rebuild_ )
            build( ep );
        util::Timer timer( "stokes_coarse_space_apply" );
        const bool log = calls_++ < 3;
        if ( mode_ & 1 )
        {
            std::vector< double > c = project( b );
            solve_E( c );
            linalg::assign( t1_, ScalarType( 0 ) );
            combine( c, t1_ );
            linalg::apply( *K_, t1_, t2_ );
            linalg::lincomb( t2_, { 1.0, -1.0 }, { b, t2_ } );
            if ( log )
                util::logroot << "Stokes coarse space (pre): |b| " << linalg::norm_2( b ) << " -> |b - K x_c| "
                              << linalg::norm_2( t2_ ) << ", |x_c| " << linalg::norm_2( t1_ ) << std::endl;
            inner( x, t2_ );
            linalg::lincomb( x, { 1.0, 1.0 }, { x, t1_ } );
        }
        else
            inner( x, b );
        if ( mode_ & 2 )
        {
            linalg::apply( *K_, x, t2_ );
            linalg::lincomb( t2_, { 1.0, -1.0 }, { b, t2_ } );
            const double r_before = log ? double( linalg::norm_2( t2_ ) ) : 0.0;
            std::vector< double > c = project( t2_ );
            solve_E( c );
            combine( c, x );
            if ( log )
            {
                linalg::apply( *K_, x, t2_ );
                linalg::lincomb( t2_, { 1.0, -1.0 }, { b, t2_ } );
                util::logroot << "Stokes coarse space (post): |b - K x| " << r_before << " -> " << linalg::norm_2( t2_ )
                              << std::endl;
            }
        }
    }

  private:
    static constexpr int kGroup = 32;

    /// Right-hand side of the coarse problem: Z^T v (Galerkin) or (K Z)^T v = Z^T K v (least squares, K symmetric).
    std::vector< double > project( const SVec& v )
    {
        if ( !ls_ )
            return multidot( v );
        linalg::apply( *K_, v, t3_ );
        return multidot( t3_ );
    }

    /// Fill field i (unscaled) into z (the other block zero).
    void generate( const int i, SVec& z )
    {
        linalg::assign( z, ScalarType( 0 ) );
        const int kind = spec_h_( i, 0 ), j = spec_h_( i, 1 ), k = spec_h_( i, 2 );
        const auto h = hats_;
        const double r0 = r_min_, dr = r_max_ - r_min_;
        if ( kind < 3 )
        {
            auto       v  = z.block_1().grid_data();
            const auto cs = vel_.cs;
            const auto rr = vel_.radii;
            const auto bm = bmask_;
            const auto nc = nc_;
            const auto ns = ns_;
            Kokkos::parallel_for(
                "coarse_space_generate_u",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { v.extent( 0 ), v.extent( 1 ), v.extent( 2 ), v.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int x, int y, int r ) {
                    double w[3];
                    eval_u( h, kind, j, k, cs, rr, bm, nc, ns, r0, dr, s, x, y, r, w );
                    for ( int d = 0; d < 3; ++d )
                        v( s, x, y, r, d ) = ScalarType( w[d] );
                } );
        }
        else
        {
            auto       p  = z.block_2().grid_data();
            const auto cs = pre_.cs;
            const auto rr = pre_.radii;
            Kokkos::parallel_for(
                "coarse_space_generate_p",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { p.extent( 0 ), p.extent( 1 ), p.extent( 2 ), p.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int x, int y, int r ) {
                    const double n[3] = { double( cs( s, x, y, 0 ) ), double( cs( s, x, y, 1 ) ), double( cs( s, x, y, 2 ) ) };
                    p( s, x, y, r ) = ScalarType( coarse_space_detail::pressure_field( h, j, k, n, ( rr( s, r ) - r0 ) / dr ) );
                } );
        }
        Kokkos::fence();
    }

    template < typename CS, typename RR, typename BM, typename NN >
    KOKKOS_INLINE_FUNCTION static void eval_u(
        const coarse_space_detail::Hats& h,
        const int                        kind,
        const int                        j,
        const int                        k,
        const CS&                        cs,
        const RR&                        rr,
        const BM&                        bm,
        const NN&                        nc,
        const NN&                        ns,
        const double                     r0,
        const double                     dr,
        const int                        s,
        const int                        x,
        const int                        y,
        const int                        r,
        double                           w[3] )
    {
        const double n[3] = { double( cs( s, x, y, 0 ) ), double( cs( s, x, y, 1 ) ), double( cs( s, x, y, 2 ) ) };
        coarse_space_detail::velocity_field( h, kind, j, k, n, ( rr( s, r ) - r0 ) / dr, w );
        const auto fl  = bm( s, x, y, r );
        const bool cmb = util::has_flag( fl, grid::shell::ShellBoundaryFlag::CMB );
        const bool srf = util::has_flag( fl, grid::shell::ShellBoundaryFlag::SURFACE );
        if ( cmb || srf )
        {
            double nn[3], q = 0.0;
            for ( int d = 0; d < 3; ++d )
            {
                nn[d] = cmb ? double( nc( s, x, y, d ) ) : double( ns( s, x, y, d ) );
                q += nn[d] * nn[d];
            }
            // agent GC: a zero normal marks a Dirichlet boundary (no-slip / plates): the field vanishes there
            if ( q == 0.0 )
            {
                w[0] = w[1] = w[2] = 0.0;
                return;
            }
            const double wn = ( w[0] * nn[0] + w[1] * nn[1] + w[2] * nn[2] ) / q;
            for ( int d = 0; d < 3; ++d )
                w[d] -= wn * nn[d];
        }
    }

    /// out[i] = s_i z_i . v over the owned nodes (velocity fields against block 1, pressure fields against block 2).
    std::vector< double > multidot( const SVec& vec )
    {
        std::vector< double > out( m_, 0.0 );
        const auto            h  = hats_;
        const double          r0 = r_min_, dr = r_max_ - r_min_;
        const auto            spec = spec_;
        for ( int i0 = 0; i0 < m_; i0 += kGroup )
        {
            const int i1 = std::min( m_, i0 + kGroup );
            const int g  = i1 - i0;
            Kokkos::View< double*, Kokkos::HostSpace > res( "coarse_multidot", g ); // reduction target only
            if ( i0 < mv_ )
            {
                const auto v    = vec.block_1().grid_data();
                const auto mask = vec.block_1().mask_data();
                const auto cs   = vel_.cs;
                const auto rr   = vel_.radii;
                const auto bm   = bmask_;
                const auto nc   = nc_;
                const auto ns   = ns_;
                const int  nx = v.extent( 1 ), ny = v.extent( 2 ), nr = v.extent( 3 );
                const long N  = long( v.extent( 0 ) ) * nx * ny * nr;
                Kokkos::parallel_reduce(
                    "coarse_multidot_u",
                    Kokkos::RangePolicy< long >( 0, N ),
                    ArrayReduce( g, KOKKOS_LAMBDA( const long idx, double* sum ) {
                        const int r = int( idx % nr );
                        long      t = idx / nr;
                        const int y = int( t % ny );
                        t /= ny;
                        const int x = int( t % nx );
                        const int s = int( t / nx );
                        if ( !util::has_flag( mask( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                            return;
                        const double a0 = v( s, x, y, r, 0 ), a1 = v( s, x, y, r, 1 ), a2 = v( s, x, y, r, 2 );
                        for ( int i = i0; i < i1; ++i )
                        {
                            if ( spec( i, 0 ) == 3 )
                                continue;
                            double w[3];
                            eval_u( h, spec( i, 0 ), spec( i, 1 ), spec( i, 2 ), cs, rr, bm, nc, ns, r0, dr, s, x, y, r, w );
                            sum[i - i0] += a0 * w[0] + a1 * w[1] + a2 * w[2];
                        }
                    } ),
                    res );
                for ( int i = i0; i < i1; ++i )
                    out[i] += res( i - i0 );
            }
            if ( i1 > mv_ )
            {
                const auto p    = vec.block_2().grid_data();
                const auto mask = vec.block_2().mask_data();
                const auto cs   = pre_.cs;
                const auto rr   = pre_.radii;
                const int  nx = p.extent( 1 ), ny = p.extent( 2 ), nr = p.extent( 3 );
                const long N  = long( p.extent( 0 ) ) * nx * ny * nr;
                Kokkos::parallel_reduce(
                    "coarse_multidot_p",
                    Kokkos::RangePolicy< long >( 0, N ),
                    ArrayReduce( g, KOKKOS_LAMBDA( const long idx, double* sum ) {
                        const int r = int( idx % nr );
                        long      t = idx / nr;
                        const int y = int( t % ny );
                        t /= ny;
                        const int x = int( t % nx );
                        const int s = int( t / nx );
                        if ( !util::has_flag( mask( s, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                            return;
                        const double a = p( s, x, y, r );
                        const double n[3] = { double( cs( s, x, y, 0 ) ), double( cs( s, x, y, 1 ) ), double( cs( s, x, y, 2 ) ) };
                        const double f    = ( rr( s, r ) - r0 ) / dr;
                        for ( int i = i0; i < i1; ++i )
                        {
                            if ( spec( i, 0 ) != 3 )
                                continue;
                            sum[i - i0] += a * coarse_space_detail::pressure_field( h, spec( i, 1 ), spec( i, 2 ), n, f );
                        }
                    } ),
                    res );
                for ( int i = i0; i < i1; ++i )
                    out[i] += res( i - i0 );
            }
        }
        MPI_Allreduce( MPI_IN_PLACE, out.data(), m_, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        for ( int i = 0; i < m_; ++i )
            out[i] *= scale_h_( i );
        return out;
    }

    /// Kokkos array reduction around a lambda f( idx, sum ).
    template < typename F >
    struct ArrayReduceT
    {
        using value_type = double[];
        using size_type  = unsigned;
        unsigned value_count;
        F        f;
        KOKKOS_INLINE_FUNCTION void operator()( const long idx, value_type sum ) const { f( idx, sum ); }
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
    template < typename F >
    static ArrayReduceT< F > ArrayReduce( const int g, F f )
    {
        return ArrayReduceT< F >{ static_cast< unsigned >( g ), f };
    }

    /// x += sum_i c_i s_i z_i.
    void combine( const std::vector< double >& c, SVec& x )
    {
        auto ch = Kokkos::create_mirror_view( coef_ );
        for ( int i = 0; i < m_; ++i )
            ch( i ) = c[i] * scale_h_( i );
        Kokkos::deep_copy( coef_, ch );
        const auto   h    = hats_;
        const double r0   = r_min_, dr = r_max_ - r_min_;
        const auto   spec = spec_;
        const auto   coef = coef_;
        const int    mv = mv_, m = m_;
        if ( mv > 0 )
        {
            auto       v  = x.block_1().grid_data();
            const auto cs = vel_.cs;
            const auto rr = vel_.radii;
            const auto bm = bmask_;
            const auto nc = nc_;
            const auto ns = ns_;
            Kokkos::parallel_for(
                "coarse_space_combine_u",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { v.extent( 0 ), v.extent( 1 ), v.extent( 2 ), v.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int xx, int y, int r ) {
                    double a[3] = { 0, 0, 0 };
                    for ( int i = 0; i < mv; ++i )
                    {
                        double w[3];
                        eval_u( h, spec( i, 0 ), spec( i, 1 ), spec( i, 2 ), cs, rr, bm, nc, ns, r0, dr, s, xx, y, r, w );
                        for ( int d = 0; d < 3; ++d )
                            a[d] += coef( i ) * w[d];
                    }
                    for ( int d = 0; d < 3; ++d )
                        v( s, xx, y, r, d ) += ScalarType( a[d] );
                } );
        }
        if ( m > mv )
        {
            auto       p  = x.block_2().grid_data();
            const auto cs = pre_.cs;
            const auto rr = pre_.radii;
            Kokkos::parallel_for(
                "coarse_space_combine_p",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { p.extent( 0 ), p.extent( 1 ), p.extent( 2 ), p.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int xx, int y, int r ) {
                    const double n[3] = { double( cs( s, xx, y, 0 ) ), double( cs( s, xx, y, 1 ) ), double( cs( s, xx, y, 2 ) ) };
                    const double f    = ( rr( s, r ) - r0 ) / dr;
                    double       a    = 0;
                    for ( int i = mv; i < m; ++i )
                        a += coef( i ) * coarse_space_detail::pressure_field( h, spec( i, 1 ), spec( i, 2 ), n, f );
                    p( s, xx, y, r ) += ScalarType( a );
                } );
        }
        Kokkos::fence();
    }

    void build( const int ep )
    {
        util::Timer timer( "stokes_coarse_space_setup" );
        const double t0 = MPI_Wtime();
        {
            const auto& P = coarse_space_detail::g_hb_profile;
            if ( P[0].size() >= 2 && P[0].size() <= 129 && P[1].size() == P[0].size() )
            {
                hats_.pn = static_cast< int >( P[0].size() );
                for ( int q = 0; q < 2; ++q )
                    for ( int i = 0; i < hats_.pn; ++i )
                        hats_.pv[q][i] = P[q][i];
            }
        }
        // Unit-norm scaling (owned nodes).
        for ( int i = 0; i < m_; ++i )
        {
            generate( i, t1_ );
            const double nn = static_cast< double >( linalg::dot( t1_, t1_ ) );
            scale_h_( i )   = nn > 0 ? 1.0 / std::sqrt( nn ) : 0.0;
        }
        Kokkos::deep_copy( scale_, scale_h_ );
        // E(:, i) = Z^T K z_i.
        std::vector< double > E( size_t( m_ ) * m_, 0.0 );
        for ( int i = 0; i < m_; ++i )
        {
            generate( i, t1_ );
            linalg::lincomb( t1_, { ScalarType( scale_h_( i ) ) }, { t1_ } );
            linalg::apply( *K_, t1_, t2_ );
            if ( ls_ )
                linalg::apply( *K_, t2_, t3_ );
            const auto col = multidot( ls_ ? t3_ : t2_ );
            for ( int r = 0; r < m_; ++r )
                E[size_t( r ) * m_ + i] = col[r];
        }
        // LU with complete pivoting: P E Q = L U.
        lu_ = E;
        piv_r_.resize( m_ );
        piv_c_.resize( m_ );
        double pmax = 0, pmin = std::numeric_limits< double >::max();
        for ( int i = 0; i < m_; ++i )
        {
            piv_r_[i] = i;
            piv_c_[i] = i;
        }
        rank_ = m_;
        for ( int k = 0; k < m_; ++k )
        {
            int    br = k, bc = k;
            double bv = 0;
            for ( int r = k; r < m_; ++r )
                for ( int c = k; c < m_; ++c )
                    if ( std::abs( lu_[size_t( r ) * m_ + c] ) > bv )
                    {
                        bv = std::abs( lu_[size_t( r ) * m_ + c] );
                        br = r;
                        bc = c;
                    }
            if ( k == 0 )
                pmax = bv;
            static const double hw_rcut = terra::s20_env( "TERRA_HW_CS_RCUT" ) ? std::atof( terra::s20_env( "TERRA_HW_CS_RCUT" ) ) : 0.0;
            if ( bv <= ( hw_rcut > 0 ? hw_rcut : ( ls_ ? 1e-15 : 1e-13 ) ) * pmax )
            {
                rank_ = k;
                break;
            }
            pmin = std::min( pmin, bv );
            if ( br != k )
            {
                for ( int c = 0; c < m_; ++c )
                    std::swap( lu_[size_t( k ) * m_ + c], lu_[size_t( br ) * m_ + c] );
                std::swap( piv_r_[k], piv_r_[br] );
            }
            if ( bc != k )
            {
                for ( int r = 0; r < m_; ++r )
                    std::swap( lu_[size_t( r ) * m_ + k], lu_[size_t( r ) * m_ + bc] );
                std::swap( piv_c_[k], piv_c_[bc] );
            }
            const double d = lu_[size_t( k ) * m_ + k];
            for ( int r = k + 1; r < m_; ++r )
            {
                const double l = lu_[size_t( r ) * m_ + k] /= d;
                if ( l != 0 )
                    for ( int c = k + 1; c < m_; ++c )
                        lu_[size_t( r ) * m_ + c] -= l * lu_[size_t( k ) * m_ + c];
            }
        }
        double asym = 0, emax = 0;
        for ( int r = 0; r < m_; ++r )
            for ( int c = 0; c < m_; ++c )
            {
                asym = std::max( asym, std::abs( E[size_t( r ) * m_ + c] - E[size_t( c ) * m_ + r] ) );
                emax = std::max( emax, std::abs( E[size_t( r ) * m_ + c] ) );
            }
        built_epoch_ = ep;
        util::logroot << "Stokes coarse space: built " << m_ << " x " << m_ << " in " << MPI_Wtime() - t0
                      << " s, rank " << rank_ << ", pivots " << pmax << " .. " << pmin << ", max |E - E^T| / max |E| "
                      << asym / ( emax > 0 ? emax : 1 ) << std::endl;
    }

    /// c <- E^-1 c (pseudo-inverse on the numerical rank).
    void solve_E( std::vector< double >& c ) const
    {
        std::vector< double > y( m_, 0.0 );
        for ( int i = 0; i < m_; ++i )
            y[i] = c[piv_r_[i]];
        for ( int i = 0; i < rank_; ++i )
            for ( int k = 0; k < i; ++k )
                y[i] -= lu_[size_t( i ) * m_ + k] * y[k];
        for ( int i = rank_; i < m_; ++i )
            y[i] = 0;
        for ( int i = rank_ - 1; i >= 0; --i )
        {
            for ( int k = i + 1; k < rank_; ++k )
                y[i] -= lu_[size_t( i ) * m_ + k] * y[k];
            y[i] /= lu_[size_t( i ) * m_ + i];
        }
        for ( int i = 0; i < m_; ++i )
            c[piv_c_[i]] = y[i];
    }

    StokesT*                                   K_;
    SVec                                       t1_, t2_, t3_;
    bool                                       ls_    = false;
    int                                        calls_ = 0;
    Level                                      vel_, pre_;
    BMask                                      bmask_;
    Coords                                     nc_, ns_;
    double                                     r_min_, r_max_;
    int                                        mode_, rebuild_;
    std::function< int() >                     epoch_;
    coarse_space_detail::Hats                  hats_;
    int                                        m_ = 0, mv_ = 0, rank_ = 0, built_epoch_ = -1;
    Kokkos::View< int** >                      spec_;
    typename Kokkos::View< int** >::host_mirror_type spec_h_;
    Kokkos::View< double* >                    scale_, coef_;
    typename Kokkos::View< double* >::host_mirror_type scale_h_;
    std::vector< double >                      lu_;
    std::vector< int >                         piv_r_, piv_c_;
};

} // namespace terra::mantlecirculation
