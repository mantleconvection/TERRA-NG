#pragma once

#include <string>
#include <vector>

#include "grid/grid_types.hpp"
#include "linalg/vector_w1.hpp"

namespace terra::mantlecirculation {

/// agent GC: cell-local (Q0) coarse viscosity for the coarse viscous operators.
///
/// The nodal full-weighting restriction of eta spreads the stiff neighbours of a thin weak layer one fine cell
/// further per level, so the weak channel disappears from the coarse operators (L5 and below on HB5). For a
/// prolongated coarse field the strain is (nearly) constant in a coarse cell, so the Galerkin energy of that cell is
/// the volume-weighted ARITHMETIC mean of the fine one-point-quadrature viscosities (the mean of the 6 nodal values of
/// each fine wedge) inside the cell, without any contribution of the neighbours. This builds exactly that per hex
/// cell, level by level (children weighted by their radial shell volume r2^3 - r1^3), and hands it to the operators as
/// a Q0 coefficient (EpsilonDivDivKerngen::set_q0_coefficient_field, both wedges of a hex share the value).
///
/// kind: 1 arithmetic (energy-consistent for piecewise linear coarse fields), 2 geometric, 3 harmonic (experiments).
/// q0[l] is allocated for l < fine; q0[fine] stays empty. Levels whose cell value is built from the finest level use
/// the fine wedge values directly.
inline void build_q0_viscosity(
    const linalg::VectorW1Scalar< double >&                    eta_fine,
    const std::vector< grid::Grid2DDataScalar< double > >&     radii,
    const int                                                  fine,
    const int                                                  kind,
    std::vector< grid::Grid4DDataScalar< double > >&           q0 )
{
    if ( static_cast< int >( q0.size() ) != fine + 1 )
        q0.resize( fine + 1 );
    auto       ef = eta_fine.grid_data();
    const long ns = ef.extent( 0 ), nl = ef.extent( 1 ), nr = ef.extent( 3 );
    // per-hex value on the finest level (transformed: value, log, or inverse)
    grid::Grid4DDataScalar< double > cur( "q0_fine_hex", ns, nl - 1, nl - 1, nr - 1 );
    Kokkos::parallel_for(
        "q0_fine_hex",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { ns, nl - 1, nl - 1, nr - 1 } ),
        KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
            double acc = 0;
            for ( int dr = 0; dr <= 1; ++dr )
            {
                const double k00 = ef( s, x, y, r + dr ), k10 = ef( s, x + 1, y, r + dr ), k01 = ef( s, x, y + 1, r + dr ),
                             k11 = ef( s, x + 1, y + 1, r + dr );
                // wedge 0 = {00, 10, 01}, wedge 1 = {11, 01, 10}; each wedge value = mean of its 6 nodes
                const double w0 = ( k00 + k10 + k01 ), w1 = ( k11 + k01 + k10 );
                acc += w0 + w1;
            }
            // mean over 2 wedges x 6 nodes each = acc / 12 is the arithmetic mean of the two wedge values
            const double a = acc / 12.0;
            (void) a;
            // geometric / harmonic: of the two wedge values (each the arithmetic node mean, as the kernel)
            double wv[2] = { 0, 0 };
            for ( int dr = 0; dr <= 1; ++dr )
            {
                const double k00 = ef( s, x, y, r + dr ), k10 = ef( s, x + 1, y, r + dr ), k01 = ef( s, x, y + 1, r + dr ),
                             k11 = ef( s, x + 1, y + 1, r + dr );
                wv[0] += ( k00 + k10 + k01 ) / 6.0;
                wv[1] += ( k11 + k01 + k10 ) / 6.0;
            }
            cur( s, x, y, r ) = kind == 2 ? 0.5 * ( Kokkos::log( wv[0] ) + Kokkos::log( wv[1] ) ) :
                                kind == 3 ? 0.5 * ( 1.0 / wv[0] + 1.0 / wv[1] ) :
                                            a;
        } );
    for ( int l = fine - 1; l >= 0; --l )
    {
        const long cl = ( nl - 1 ) >> ( fine - l ), cr = ( nr - 1 ) >> ( fine - l );
        if ( q0[l].extent( 0 ) != static_cast< size_t >( ns ) || q0[l].extent( 1 ) != static_cast< size_t >( cl ) ||
             q0[l].extent( 3 ) != static_cast< size_t >( cr ) )
            q0[l] = grid::Grid4DDataScalar< double >( "q0_visc_" + std::to_string( l ), ns, cl, cl, cr );
        grid::Grid4DDataScalar< double > nxt( "q0_tmp_" + std::to_string( l ), ns, cl, cl, cr );
        auto       rf = radii[l + 1];
        auto       src = cur;
        Kokkos::parallel_for(
            "q0_coarsen",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { ns, cl, cl, cr } ),
            KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                double sum = 0, wsum = 0;
                for ( int dr = 0; dr <= 1; ++dr )
                {
                    const double r1 = rf( s, 2 * r + dr ), r2 = rf( s, 2 * r + dr + 1 );
                    const double w  = Kokkos::fabs( r2 * r2 * r2 - r1 * r1 * r1 );
                    for ( int dx = 0; dx <= 1; ++dx )
                        for ( int dy = 0; dy <= 1; ++dy )
                        {
                            sum += w * src( s, 2 * x + dx, 2 * y + dy, 2 * r + dr );
                            wsum += w;
                        }
                }
                nxt( s, x, y, r ) = sum / wsum;
            } );
        auto dst = q0[l];
        Kokkos::parallel_for(
            "q0_store",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >( { 0, 0, 0, 0 }, { ns, cl, cl, cr } ),
            KOKKOS_LAMBDA( const long s, const long x, const long y, const long r ) {
                const double v = nxt( s, x, y, r );
                dst( s, x, y, r ) = kind == 2 ? Kokkos::exp( v ) : kind == 3 ? 1.0 / v : v;
            } );
        cur = nxt;
    }
    Kokkos::fence();
}

} // namespace terra::mantlecirculation
