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

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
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
KOKKOS_INLINE_FUNCTION void
    harmonic( const int k, const double x, const double y, const double z, double& Y, double g[3] )
{
    int l = 1;
    switch ( k )
    {
    case 0:
        Y    = x;
        g[0] = 1;
        g[1] = 0;
        g[2] = 0;
        break;
    case 1:
        Y    = y;
        g[0] = 0;
        g[1] = 1;
        g[2] = 0;
        break;
    case 2:
        Y    = z;
        g[0] = 0;
        g[1] = 0;
        g[2] = 1;
        break;
    case 3:
        l    = 2;
        Y    = x * y;
        g[0] = y;
        g[1] = x;
        g[2] = 0;
        break;
    case 4:
        l    = 2;
        Y    = y * z;
        g[0] = 0;
        g[1] = z;
        g[2] = y;
        break;
    case 5:
        l    = 2;
        Y    = x * z;
        g[0] = z;
        g[1] = 0;
        g[2] = x;
        break;
    case 6:
        l    = 2;
        Y    = x * x - y * y;
        g[0] = 2 * x;
        g[1] = -2 * y;
        g[2] = 0;
        break;
    case 7:
        l    = 2;
        Y    = 2 * z * z - x * x - y * y;
        g[0] = -2 * x;
        g[1] = -2 * y;
        g[2] = 4 * z;
        break;
    case 8:
        l    = 3;
        Y    = x * ( x * x - 3 * y * y );
        g[0] = 3 * x * x - 3 * y * y;
        g[1] = -6 * x * y;
        g[2] = 0;
        break;
    case 9:
        l    = 3;
        Y    = y * ( 3 * x * x - y * y );
        g[0] = 6 * x * y;
        g[1] = 3 * x * x - 3 * y * y;
        g[2] = 0;
        break;
    case 10:
        l    = 3;
        Y    = z * ( x * x - y * y );
        g[0] = 2 * x * z;
        g[1] = -2 * y * z;
        g[2] = x * x - y * y;
        break;
    case 11:
        l    = 3;
        Y    = x * y * z;
        g[0] = y * z;
        g[1] = x * z;
        g[2] = x * y;
        break;
    case 12:
        l    = 3;
        Y    = x * ( 4 * z * z - x * x - y * y );
        g[0] = 4 * z * z - 3 * x * x - y * y;
        g[1] = -2 * x * y;
        g[2] = 8 * x * z;
        break;
    case 13:
        l    = 3;
        Y    = y * ( 4 * z * z - x * x - y * y );
        g[0] = -2 * x * y;
        g[1] = 4 * z * z - x * x - 3 * y * y;
        g[2] = 8 * y * z;
        break;
    default:
        l    = 3;
        Y    = z * ( 2 * z * z - 3 * x * x - 3 * y * y );
        g[0] = -6 * x * z;
        g[1] = -6 * y * z;
        g[2] = 6 * z * z - 3 * x * x - 3 * y * y;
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
    const Hats&  h,
    const int    kind,
    const int    j,
    const int    k,
    const double n[3],
    const double f,
    double       v[3] )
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

KOKKOS_INLINE_FUNCTION double
    pressure_field( const Hats& h, const int j, const int k, const double n[3], const double f )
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

  private:
    static constexpr int kGroup = 32;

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

    /// Kokkos array reduction around a lambda f( idx, sum ).
    template < typename F >
    struct ArrayReduceT
    {
        using value_type = double[];
        using size_type  = unsigned;
        unsigned                    value_count;
        F                           f;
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

    StokesT*                                           K_;
    SVec                                               t1_, t2_, t3_;
    bool                                               ls_    = false;
    int                                                calls_ = 0;
    Level                                              vel_, pre_;
    BMask                                              bmask_;
    Coords                                             nc_, ns_;
    double                                             r_min_, r_max_;
    int                                                mode_, rebuild_;
    std::function< int() >                             epoch_;
    coarse_space_detail::Hats                          hats_;
    int                                                m_ = 0, mv_ = 0, rank_ = 0, built_epoch_ = -1;
    Kokkos::View< int** >                              spec_;
    typename Kokkos::View< int** >::host_mirror_type   spec_h_;
    Kokkos::View< double* >                            scale_, coef_;
    typename Kokkos::View< double* >::host_mirror_type scale_h_;
    std::vector< double >                              lu_;
    std::vector< int >                                 piv_r_, piv_c_;
};

} // namespace terra::mantlecirculation
