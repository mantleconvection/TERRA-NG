
#pragma once
#include <vector>
#include "dense/vec.hpp"
#include "grid/shell/spherical_shell.hpp"

namespace terra::fe::wedge::shell {
/// agent GC: lateral-midpoint scaling of the constant (index-averaging) vector transfer.
/// A fine node on a coarse edge gets the coarse values times S = 1 / |(n_a + n_b) / 2| (n = unit shell coords of the two
/// coarse parents), so that P reproduces homogeneous linear fields (rigid rotations) exactly. Registry of S per level
/// (matched by extents); empty = off.
inline std::vector< Kokkos::View< double*** > > g_gc_lat_scale;
KOKKOS_INLINE_FUNCTION void gc_lateral_parents( const int xf, const int yf, int& xa, int& ya, int& xb, int& yb )
{
    if ( xf % 2 == 0 )
    { // vertical edge
        xa = xf; ya = yf - 1; xb = xf; yb = yf + 1;
    }
    else if ( yf % 2 == 0 )
    { // horizontal edge
        xa = xf - 1; ya = yf; xb = xf + 1; yb = yf;
    }
    else
    { // diagonal edge
        xa = xf + 1; ya = yf - 1; xb = xf - 1; yb = yf + 1;
    }
}
template < typename CoordView >
inline Kokkos::View< double*** > gc_compute_lateral_scale( const CoordView& c )
{
    Kokkos::View< double*** > S( "gc_lat_scale", c.extent( 0 ), c.extent( 1 ), c.extent( 2 ) );
    Kokkos::parallel_for(
        "gc_lat_scale",
        Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >(
            { 0, 0, 0 }, { (long) c.extent( 0 ), (long) c.extent( 1 ), (long) c.extent( 2 ) } ),
        KOKKOS_LAMBDA( const long s, const long x, const long y ) {
            if ( x % 2 == 0 && y % 2 == 0 )
            {
                S( s, x, y ) = 1.0;
                return;
            }
            int xa, ya, xb, yb;
            gc_lateral_parents( (int) x, (int) y, xa, ya, xb, yb );
            double m = 0;
            for ( int d = 0; d < 3; ++d )
            {
                const double v = 0.5 * ( double( c( s, xa, ya, d ) ) + double( c( s, xb, yb, d ) ) );
                m += v * v;
            }
            double nf = 0;
            for ( int d = 0; d < 3; ++d )
                nf += double( c( s, x, y, d ) ) * double( c( s, x, y, d ) );
            S( s, x, y ) = Kokkos::sqrt( nf / m );
        } );
    Kokkos::fence();
    return S;
}
/// registry lookup by extents (subdomains, nodes x, nodes y); empty view if off / not found
inline Kokkos::View< double*** > gc_find_lateral_scale( const long ns, const long nx, const long ny )
{
    for ( const auto& v : g_gc_lat_scale )
        if ( v.extent( 0 ) == (size_t) ns && v.extent( 1 ) == (size_t) nx && v.extent( 2 ) == (size_t) ny )
            return v;
    return {};
}


KOKKOS_INLINE_FUNCTION
constexpr void prolongation_constant_fine_grid_stencil_offsets_at_coarse_vertex( dense::Vec< int, 3 > ( &offsets )[21] )
{
    for ( int r = -1; r <= 1; ++r )
    {
        const auto index_offset   = ( r + 1 ) * 7;
        offsets[index_offset + 0] = { -1, 0, r };
        offsets[index_offset + 1] = { -1, 1, r };
        offsets[index_offset + 2] = { 0, 1, r };
        offsets[index_offset + 3] = { 1, 0, r };
        offsets[index_offset + 4] = { 1, -1, r };
        offsets[index_offset + 5] = { 0, -1, r };
        offsets[index_offset + 6] = { 0, 0, r };
    }
}

template < typename ScalarType >
KOKKOS_INLINE_FUNCTION constexpr ScalarType prolongation_constant_weight(
    const int x_fine,
    const int y_fine,
    const int r_fine,
    const int x_coarse,
    const int y_coarse,
    const int r_coarse )
{
    if ( r_fine == 2 * r_coarse )
    {
        if ( x_fine == 2 * x_coarse && y_fine == 2 * y_coarse )
        {
            return 1.0;
        }

        if ( y_fine == 2 * y_coarse && ( x_fine - 2 * x_coarse == 1 || x_fine - 2 * x_coarse == -1 ) )
        {
            return 0.5;
        }

        if ( x_fine == 2 * x_coarse && ( y_fine - 2 * y_coarse == 1 || y_fine - 2 * y_coarse == -1 ) )
        {
            return 0.5;
        }

        if ( x_fine - 2 * x_coarse == -1 && y_fine - 2 * y_coarse == 1 )
        {
            return 0.5;
        }

        if ( x_fine - 2 * x_coarse == 1 && y_fine - 2 * y_coarse == -1 )
        {
            return 0.5;
        }
    }

    if ( r_fine - 2 * r_coarse == -1 || r_fine - 2 * r_coarse == 1 )
    {
        if ( x_fine == 2 * x_coarse && y_fine == 2 * y_coarse )
        {
            return 0.5;
        }

        if ( y_fine == 2 * y_coarse && ( x_fine - 2 * x_coarse == 1 || x_fine - 2 * x_coarse == -1 ) )
        {
            return 0.25;
        }

        if ( x_fine == 2 * x_coarse && ( y_fine - 2 * y_coarse == 1 || y_fine - 2 * y_coarse == -1 ) )
        {
            return 0.25;
        }

        if ( x_fine - 2 * x_coarse == -1 && y_fine - 2 * y_coarse == 1 )
        {
            return 0.25;
        }

        if ( x_fine - 2 * x_coarse == 1 && y_fine - 2 * y_coarse == -1 )
        {
            return 0.25;
        }
    }

    return 0.0;
}

} // namespace terra::fe::wedge::shell