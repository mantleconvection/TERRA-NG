#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include <array>
#include <vector>

#include "grid/grid_types.hpp"
#include "mpi/mpi.hpp"
#include "terra/grid/bit_masks.hpp"
#include "terra/util/bit_masking.hpp"

namespace terra::kernels::common {

// Asynchronous vector kernels (opt-in, --stokes-async-vector-kernels): no host fence after pure parallel_for
// vector kernels (the default CUDA/HIP/SYCL execution space instance is an in-order queue; reductions,
// deep_copy to the host and the halo exchange (fence before MPI_Isend) still synchronise). The Grid4DDataVec
// lincombs and the Chebyshev update then run as one flat kernel per component, and the masked vector dot
// product as one reduction and one MPI_Allreduce instead of one per component.
inline int  g_vec_nofence = 0;
inline void vec_fence()
{
    if ( !g_vec_nofence )
        Kokkos::fence();
}

template < typename ScalarType >
void set_constant( const grid::Grid2DDataScalar< ScalarType >& x, ScalarType value )
{
    Kokkos::deep_copy( x, value );
}

template < typename ScalarType >
void set_constant( const grid::Grid3DDataScalar< ScalarType >& x, ScalarType value )
{
    Kokkos::deep_copy( x, value );
}

template < typename ScalarType >
void set_constant( const grid::Grid4DDataScalar< ScalarType >& x, ScalarType value )
{
    if ( g_vec_nofence )
        Kokkos::deep_copy( Kokkos::DefaultExecutionSpace(), x, value );
    else
        Kokkos::deep_copy( x, value );
}

template < typename ScalarType, int VecDim >
void set_constant( const grid::Grid4DDataVec< ScalarType, VecDim >& x, ScalarType value )
{
    for ( int d = 0; d < VecDim; ++d )
        set_constant( x.comp_[d], value );
}

template < typename ScalarType >
void set_constant( const grid::Grid5DDataScalar< ScalarType >& x, ScalarType value )
{
    Kokkos::deep_copy( x, value );
}

template < typename ScalarType >
void scale( const grid::Grid4DDataScalar< ScalarType >& x, ScalarType value )
{
    Kokkos::parallel_for(
        "scale (Grid3DDataScalar)",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) { x( local_subdomain, i, j, k ) *= value; } );

    vec_fence();
}

template < typename ScalarType, int VecDim >
void scale( const grid::Grid4DDataVec< ScalarType, VecDim >& x, ScalarType value )
{
    for ( int d = 0; d < VecDim; ++d )
        scale( x.comp_[d], value );
}

template < typename ScalarType, util::FlagLike FlagType >
void assign_masked_else_keep_old(
    const grid::Grid4DDataScalar< ScalarType >& dst,
    const ScalarType&                           value,
    const grid::Grid4DDataScalar< FlagType >&   mask_grid,
    const FlagType                              mask_value )
{
    Kokkos::parallel_for(
        "assign_masked",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { dst.extent( 0 ), dst.extent( 1 ), dst.extent( 2 ), dst.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            const ScalarType mask_val = util::has_flag( mask_grid( local_subdomain, i, j, k ), mask_value ) ? 1.0 : 0.0;
            dst( local_subdomain, i, j, k ) = mask_val * value + ( 1.0 - mask_val ) * dst( local_subdomain, i, j, k );
        } );

    vec_fence();
}

template < typename ScalarType, util::FlagLike FlagType >
void assign_masked_else_keep_old(
    const grid::Grid4DDataScalar< ScalarType >& dst,
    const grid::Grid4DDataScalar< ScalarType >& src,
    const grid::Grid4DDataScalar< FlagType >&   mask_grid,
    const FlagType                              mask_value )
{
    Kokkos::parallel_for(
        "assign_masked",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { dst.extent( 0 ), dst.extent( 1 ), dst.extent( 2 ), dst.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            const ScalarType mask_val = util::has_flag( mask_grid( local_subdomain, i, j, k ), mask_value ) ? 1.0 : 0.0;
            dst( local_subdomain, i, j, k ) =
                mask_val * src( local_subdomain, i, j, k ) + ( 1.0 - mask_val ) * dst( local_subdomain, i, j, k );
        } );

    vec_fence();
}

template < typename ScalarType, int VecDim, util::FlagLike FlagType >
void assign_masked_else_keep_old(
    const grid::Grid4DDataVec< ScalarType, VecDim >& dst,
    const ScalarType&                                value,
    const grid::Grid4DDataScalar< FlagType >&        mask_grid,
    const FlagType                                   mask_value )
{
    for ( int d = 0; d < VecDim; ++d )
        assign_masked_else_keep_old( dst.comp_[d], value, mask_grid, mask_value );
}

template < typename ScalarType, int VecDim, util::FlagLike FlagType >
void assign_masked_else_keep_old(
    const grid::Grid4DDataVec< ScalarType, VecDim >& dst,
    const grid::Grid4DDataVec< ScalarType, VecDim >& src,
    const grid::Grid4DDataScalar< FlagType >&        mask_grid,
    const FlagType                                   mask_value )
{
    for ( int d = 0; d < VecDim; ++d )
        assign_masked_else_keep_old( dst.comp_[d], src.comp_[d], mask_grid, mask_value );
}

template < typename ScalarType, int VecDim, util::FlagLike FlagType >
void assign_masked_else_keep_old(
    const grid::Grid4DDataVec< ScalarType, VecDim >& dst,
    const ScalarType&                                value,
    const grid::Grid4DDataScalar< FlagType >&        mask_grid,
    const FlagType                                   mask_value,
    const int                                        vector_component )
{
    Kokkos::parallel_for(
        "assign_masked",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { dst.extent( 0 ), dst.extent( 1 ), dst.extent( 2 ), dst.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            const ScalarType mask_val = util::has_flag( mask_grid( local_subdomain, i, j, k ), mask_value ) ? 1.0 : 0.0;
            dst( local_subdomain, i, j, k, vector_component ) =
                mask_val * value + ( 1.0 - mask_val ) * dst( local_subdomain, i, j, k, vector_component );
        } );

    vec_fence();
}

template < typename ScalarType >
void lincomb(
    const grid::Grid4DDataScalar< ScalarType >& y,
    ScalarType                                  c_0,
    ScalarType                                  c_1,
    const grid::Grid4DDataScalar< ScalarType >& x_1 )
{
    Kokkos::parallel_for(
        "lincomb 1 arg (Grid4DDataScalar)",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            y( local_subdomain, i, j, k ) = c_0 + c_1 * x_1( local_subdomain, i, j, k );
        } );

    vec_fence();
}

template < typename ScalarType >
void lincomb(
    const grid::Grid4DDataScalar< ScalarType >& y,
    ScalarType                                  c_0,
    ScalarType                                  c_1,
    const grid::Grid4DDataScalar< ScalarType >& x_1,
    ScalarType                                  c_2,
    const grid::Grid4DDataScalar< ScalarType >& x_2 )
{
    Kokkos::parallel_for(
        "lincomb 2 args (Grid4DDataScalar)",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            y( local_subdomain, i, j, k ) =
                c_0 + c_1 * x_1( local_subdomain, i, j, k ) + c_2 * x_2( local_subdomain, i, j, k );
        } );

    vec_fence();
}

template < typename ScalarType >
void lincomb(
    const grid::Grid4DDataScalar< ScalarType >& y,
    ScalarType                                  c_0,
    ScalarType                                  c_1,
    const grid::Grid4DDataScalar< ScalarType >& x_1,
    ScalarType                                  c_2,
    const grid::Grid4DDataScalar< ScalarType >& x_2,
    ScalarType                                  c_3,
    const grid::Grid4DDataScalar< ScalarType >& x_3 )
{
    Kokkos::parallel_for(
        "lincomb 3 args (Grid4DDataScalar)",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            y( local_subdomain, i, j, k ) = c_0 + c_1 * x_1( local_subdomain, i, j, k ) +
                                            c_2 * x_2( local_subdomain, i, j, k ) +
                                            c_3 * x_3( local_subdomain, i, j, k );
        } );

    vec_fence();
}

template < typename ScalarType, int VecDim >
void lincomb(
    const grid::Grid4DDataVec< ScalarType, VecDim >& y,
    ScalarType                                       c_0,
    ScalarType                                       c_1,
    const grid::Grid4DDataVec< ScalarType, VecDim >& x_1 )
{
    if ( g_vec_nofence && y.comp_[0].span_is_contiguous() )
    {
        const size_t n = y.comp_[0].span();
        for ( int c = 0; c < VecDim; ++c )
        {
            auto* yy = y.comp_[c].data();
            auto* x1 = x_1.comp_[c].data();
            Kokkos::parallel_for(
                "lincomb_flat", Kokkos::RangePolicy<>( 0, n ), KOKKOS_LAMBDA( const size_t i ) {
                    yy[i] = c_0 + c_1 * x1[i];
                } );
        }
        return;
    }
    for ( int d = 0; d < VecDim; ++d )
        lincomb( y.comp_[d], c_0, c_1, x_1.comp_[d] );
}

template < typename ScalarType, int VecDim >
void lincomb(
    const grid::Grid4DDataVec< ScalarType, VecDim >& y,
    ScalarType                                       c_0,
    ScalarType                                       c_1,
    const grid::Grid4DDataVec< ScalarType, VecDim >& x_1,
    ScalarType                                       c_2,
    const grid::Grid4DDataVec< ScalarType, VecDim >& x_2 )
{
    if ( g_vec_nofence && y.comp_[0].span_is_contiguous() )
    {
        const size_t n = y.comp_[0].span();
        for ( int c = 0; c < VecDim; ++c )
        {
            auto* yy = y.comp_[c].data();
            auto* x1 = x_1.comp_[c].data();
            auto* x2 = x_2.comp_[c].data();
            Kokkos::parallel_for(
                "lincomb_flat", Kokkos::RangePolicy<>( 0, n ), KOKKOS_LAMBDA( const size_t i ) {
                    yy[i] = c_0 + c_1 * x1[i] + c_2 * x2[i];
                } );
        }
        return;
    }
    for ( int d = 0; d < VecDim; ++d )
        lincomb( y.comp_[d], c_0, c_1, x_1.comp_[d], c_2, x_2.comp_[d] );
}

template < typename ScalarType, int VecDim >
void lincomb(
    const grid::Grid4DDataVec< ScalarType, VecDim >& y,
    ScalarType                                       c_0,
    ScalarType                                       c_1,
    const grid::Grid4DDataVec< ScalarType, VecDim >& x_1,
    ScalarType                                       c_2,
    const grid::Grid4DDataVec< ScalarType, VecDim >& x_2,
    ScalarType                                       c_3,
    const grid::Grid4DDataVec< ScalarType, VecDim >& x_3 )
{
    if ( g_vec_nofence && y.comp_[0].span_is_contiguous() )
    {
        const size_t n = y.comp_[0].span();
        for ( int c = 0; c < VecDim; ++c )
        {
            auto* yy = y.comp_[c].data();
            auto* x1 = x_1.comp_[c].data();
            auto* x2 = x_2.comp_[c].data();
            auto* x3 = x_3.comp_[c].data();
            Kokkos::parallel_for(
                "lincomb_flat", Kokkos::RangePolicy<>( 0, n ), KOKKOS_LAMBDA( const size_t i ) {
                    yy[i] = c_0 + c_1 * x1[i] + c_2 * x2[i] + c_3 * x3[i];
                } );
        }
        return;
    }
    for ( int d = 0; d < VecDim; ++d )
        lincomb( y.comp_[d], c_0, c_1, x_1.comp_[d], c_2, x_2.comp_[d], c_3, x_3.comp_[d] );
}

/// @brief Fused Chebyshev-smoother update (one kernel for the whole vector tail).
///
/// Replaces the per-degree sequence
///   z = b - z;   z = D^-1 z;   d = alpha*z + beta*d;   x = x + d
/// (which on a VecDim vector is 4 ops x VecDim component-kernels x a fence each,
/// i.e. 12 launches + 12 fences for VecDim=3) by a single kernel per component
/// with one fence. @p z holds A*x on entry and is treated read-only (not written
/// back). When @p beta == 0 the old @p d is not read (first Chebyshev direction).
template < typename ScalarType >
void chebyshev_fused_update_component(
    const grid::Grid4DDataScalar< ScalarType >& x,
    const grid::Grid4DDataScalar< ScalarType >& d,
    const grid::Grid4DDataScalar< ScalarType >& z,
    const grid::Grid4DDataScalar< ScalarType >& b,
    const grid::Grid4DDataScalar< ScalarType >& inv_diag,
    ScalarType                                  alpha,
    ScalarType                                  beta )
{
    Kokkos::parallel_for(
        "chebyshev_fused_update",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            const ScalarType zc = inv_diag( local_subdomain, i, j, k ) *
                                  ( b( local_subdomain, i, j, k ) - z( local_subdomain, i, j, k ) );
            const ScalarType dc =
                ( beta == ScalarType( 0 ) ) ? alpha * zc : alpha * zc + beta * d( local_subdomain, i, j, k );
            d( local_subdomain, i, j, k ) = dc;
            x( local_subdomain, i, j, k ) += dc;
        } );
}

template < typename ScalarType, int VecDim >
void chebyshev_fused_update(
    const grid::Grid4DDataVec< ScalarType, VecDim >& x,
    const grid::Grid4DDataVec< ScalarType, VecDim >& d,
    const grid::Grid4DDataVec< ScalarType, VecDim >& z,
    const grid::Grid4DDataVec< ScalarType, VecDim >& b,
    const grid::Grid4DDataVec< ScalarType, VecDim >& inv_diag,
    ScalarType                                       alpha,
    ScalarType                                       beta )
{
    if ( g_vec_nofence && x.comp_[0].span_is_contiguous() )
    {
        const size_t n = x.comp_[0].span();
        for ( int c = 0; c < VecDim; ++c )
        {
            auto* xx = x.comp_[c].data();
            auto* dd = d.comp_[c].data();
            auto* zz = z.comp_[c].data();
            auto* bb = b.comp_[c].data();
            auto* ii = inv_diag.comp_[c].data();
            if ( beta == ScalarType( 0 ) )
                Kokkos::parallel_for(
                    "cheby_flat0", Kokkos::RangePolicy<>( 0, n ), KOKKOS_LAMBDA( const size_t i ) {
                        const ScalarType dc = alpha * ii[i] * ( bb[i] - zz[i] );
                        dd[i]               = dc;
                        xx[i] += dc;
                    } );
            else
                Kokkos::parallel_for(
                    "cheby_flat", Kokkos::RangePolicy<>( 0, n ), KOKKOS_LAMBDA( const size_t i ) {
                        const ScalarType dc = alpha * ii[i] * ( bb[i] - zz[i] ) + beta * dd[i];
                        dd[i]               = dc;
                        xx[i] += dc;
                    } );
        }
        return;
    }
    for ( int comp = 0; comp < VecDim; ++comp )
        chebyshev_fused_update_component(
            x.comp_[comp], d.comp_[comp], z.comp_[comp], b.comp_[comp], inv_diag.comp_[comp], alpha, beta );
    vec_fence();
}

template < typename ScalarType >
void invert_inplace( const grid::Grid4DDataScalar< ScalarType >& y )
{
    Kokkos::parallel_for(
        "invert",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            y( local_subdomain, i, j, k ) = 1.0 / y( local_subdomain, i, j, k );
        } );

    Kokkos::fence();
}

template < typename ScalarType, int VecDim >
void invert_inplace( const grid::Grid4DDataVec< ScalarType, VecDim >& y )
{
    for ( int d = 0; d < VecDim; ++d )
        invert_inplace( y.comp_[d] );
}

/// @brief Elementwise copy with scalar-type conversion: dst <- (DstScalar) src.
/// Used for mixed-precision storage (e.g. a float Krylov basis with a double solver).
template < typename DstScalar, typename SrcScalar >
void copy_convert( const grid::Grid4DDataScalar< SrcScalar >& src, const grid::Grid4DDataScalar< DstScalar >& dst )
{
    Kokkos::parallel_for(
        "copy_convert",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { src.extent( 0 ), src.extent( 1 ), src.extent( 2 ), src.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            dst( local_subdomain, i, j, k ) = static_cast< DstScalar >( src( local_subdomain, i, j, k ) );
        } );

    Kokkos::fence();
}

/// @brief Convert a 2D scalar grid (e.g. radial coordinates) to another precision.
template < typename DstScalar, typename SrcScalar >
void copy_convert( const grid::Grid2DDataScalar< SrcScalar >& src, const grid::Grid2DDataScalar< DstScalar >& dst )
{
    Kokkos::parallel_for(
        "copy_convert_2d",
        Kokkos::MDRangePolicy< Kokkos::Rank< 2, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0 }, { src.extent( 0 ), src.extent( 1 ) } ),
        KOKKOS_LAMBDA( int i, int j ) { dst( i, j ) = static_cast< DstScalar >( src( i, j ) ); } );
    Kokkos::fence();
}

/// @brief Convert a 3D vector grid (e.g. shell coordinates) to another precision.
template < typename DstScalar, typename SrcScalar, int VecDim >
void copy_convert(
    const grid::Grid3DDataVec< SrcScalar, VecDim >& src,
    const grid::Grid3DDataVec< DstScalar, VecDim >& dst )
{
    Kokkos::parallel_for(
        "copy_convert_3dvec",
        Kokkos::MDRangePolicy< Kokkos::Rank< 3, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0 }, { src.extent( 0 ), src.extent( 1 ), src.extent( 2 ) } ),
        KOKKOS_LAMBDA( int i, int j, int k ) {
            for ( int d = 0; d < VecDim; ++d )
                dst( i, j, k, d ) = static_cast< DstScalar >( src( i, j, k, d ) );
        } );
    Kokkos::fence();
}

template < typename DstScalar, typename SrcScalar, int VecDim >
void copy_convert(
    const grid::Grid4DDataVec< SrcScalar, VecDim >& src,
    const grid::Grid4DDataVec< DstScalar, VecDim >& dst )
{
    for ( int d = 0; d < VecDim; ++d )
        copy_convert( src.comp_[d], dst.comp_[d] );
}

template < typename ScalarType >
void mult_elementwise_inplace(
    const grid::Grid4DDataScalar< ScalarType >& y,
    const grid::Grid4DDataScalar< ScalarType >& x )
{
    Kokkos::parallel_for(
        "mult_elementwise_inplace",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { y.extent( 0 ), y.extent( 1 ), y.extent( 2 ), y.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            y( local_subdomain, i, j, k ) *= x( local_subdomain, i, j, k );
        } );

    vec_fence();
}

template < typename ScalarType, int VecDim >
void mult_elementwise_inplace(
    const grid::Grid4DDataVec< ScalarType, VecDim >& y,
    const grid::Grid4DDataVec< ScalarType, VecDim >& x )
{
    for ( int d = 0; d < VecDim; ++d )
        mult_elementwise_inplace( y.comp_[d], x.comp_[d] );
}

template < typename ScalarType >
ScalarType min_entry( const grid::Grid4DDataScalar< ScalarType >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    ScalarType min_mag = std::numeric_limits< ScalarType >::max();
    Kokkos::parallel_reduce(
        "min_entry",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_min ) {
            ScalarType val = x( local_subdomain, i, j, k );
            local_min      = Kokkos::min( local_min, val );
        },
        Kokkos::Min< ScalarType >( min_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &min_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MIN, comm );

    return min_mag;
}

template < typename ScalarType >
ScalarType min_abs_entry( const grid::Grid4DDataScalar< ScalarType >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    ScalarType min_mag = std::numeric_limits< ScalarType >::max();
    Kokkos::parallel_reduce(
        "min_abs_entry",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_min ) {
            ScalarType val = Kokkos::abs( x( local_subdomain, i, j, k ) );
            local_min      = Kokkos::min( local_min, val );
        },
        Kokkos::Min< ScalarType >( min_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &min_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MIN, comm );

    return min_mag;
}

template < typename ScalarType >
ScalarType min_entry_subset(
    const grid::Grid4DDataScalar< ScalarType >& x,
    dense::Vec< int, 4 >                        start,
    dense::Vec< int, 4 >                        end_excl,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType min_mag = std::numeric_limits< ScalarType >::max();
    Kokkos::parallel_reduce(
        "min_entry",
        Kokkos::MDRangePolicy(
            { start( 0 ), start( 1 ), start( 2 ), start( 3 ) },
            { end_excl( 0 ), end_excl( 1 ), end_excl( 2 ), end_excl( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_min ) {
            ScalarType val = x( local_subdomain, i, j, k );
            local_min      = Kokkos::min( local_min, val );
        },
        Kokkos::Min< ScalarType >( min_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &min_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MIN, comm );

    return min_mag;
}

template < typename ScalarType >
ScalarType min_abs_entry_subset(
    const grid::Grid4DDataScalar< ScalarType >& x,
    dense::Vec< int, 4 >                        start,
    dense::Vec< int, 4 >                        end_excl,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType min_mag = std::numeric_limits< ScalarType >::max();
    Kokkos::parallel_reduce(
        "min_abs_entry",
        Kokkos::MDRangePolicy(
            { start( 0 ), start( 1 ), start( 2 ), start( 3 ) },
            { end_excl( 0 ), end_excl( 1 ), end_excl( 2 ), end_excl( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_min ) {
            ScalarType val = Kokkos::abs( x( local_subdomain, i, j, k ) );
            local_min      = Kokkos::min( local_min, val );
        },
        Kokkos::Min< ScalarType >( min_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &min_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MIN, comm );

    return min_mag;
}

template < typename ScalarType >
ScalarType max_entry( const grid::Grid4DDataScalar< ScalarType >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = std::numeric_limits< ScalarType >::lowest();
    Kokkos::parallel_reduce(
        "max_entry",
        Kokkos::MDRangePolicy( { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_max ) {
            ScalarType val = x( local_subdomain, i, j, k );
            local_max      = Kokkos::max( local_max, val );
        },
        Kokkos::Max< ScalarType >( max_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &max_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MAX, comm );

    return max_mag;
}

template < typename ScalarType, int VecDim >
ScalarType max_entry( const grid::Grid4DDataVec< ScalarType, VecDim >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = std::numeric_limits< ScalarType >::lowest();
    for ( int d = 0; d < VecDim; ++d )
    {
        // max_entry for scalar internally does MPI_Allreduce,
        // so we call per-component and take the max on the host.
        ScalarType comp_max = max_entry( x.comp_[d], comm );
        max_mag             = std::max( max_mag, comp_max );
    }
    return max_mag;
}

template < typename ScalarType, util::FlagLike FlagType >
ScalarType max_entry(
    const grid::Grid4DDataScalar< ScalarType >& x,
    const grid::Grid4DDataScalar< FlagType >&   mask,
    const FlagType&                             mask_value,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = std::numeric_limits< ScalarType >::lowest();
    Kokkos::parallel_reduce(
        "max_entry",
        Kokkos::MDRangePolicy( { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_max ) {
            if ( util::has_flag( mask( local_subdomain, i, j, k ), mask_value ) )
            {
                ScalarType val = x( local_subdomain, i, j, k );
                local_max      = Kokkos::max( local_max, val );
            }
        },
        Kokkos::Max< ScalarType >( max_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &max_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MAX, comm );

    return max_mag;
}

template < typename ScalarType >
ScalarType max_abs_entry( const grid::Grid4DDataScalar< ScalarType >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = 0.0;
    Kokkos::parallel_reduce(
        "max_abs_entry",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_max ) {
            ScalarType val = Kokkos::abs( x( local_subdomain, i, j, k ) );
            local_max      = Kokkos::max( local_max, val );
        },
        Kokkos::Max< ScalarType >( max_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &max_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MAX, comm );

    return max_mag;
}

template < typename ScalarType, int VecDim >
ScalarType max_abs_entry( const grid::Grid4DDataVec< ScalarType, VecDim >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = 0.0;
    for ( int d = 0; d < VecDim; ++d )
    {
        // max_abs_entry for scalar internally does MPI_Allreduce,
        // so we call per-component and take the max on the host.
        ScalarType comp_max = max_abs_entry( x.comp_[d], comm );
        max_mag             = std::max( max_mag, comp_max );
    }
    return max_mag;
}

template < typename ScalarType, util::FlagLike FlagType >
ScalarType max_abs_entry(
    const grid::Grid4DDataScalar< ScalarType >& x,
    const grid::Grid4DDataScalar< FlagType >&   mask,
    const FlagType&                             mask_value,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = 0.0;
    Kokkos::parallel_reduce(
        "max_abs_entry",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_max ) {
            if ( util::has_flag( mask( local_subdomain, i, j, k ), mask_value ) )
            {
                ScalarType val = Kokkos::abs( x( local_subdomain, i, j, k ) );
                local_max      = Kokkos::max( local_max, val );
            }
        },
        Kokkos::Max< ScalarType >( max_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &max_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MAX, comm );

    return max_mag;
}

template < typename ScalarType >
ScalarType max_entry_subset(
    const grid::Grid4DDataScalar< ScalarType >& x,
    dense::Vec< int, 4 >                        start,
    dense::Vec< int, 4 >                        end_excl,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = std::numeric_limits< ScalarType >::lowest();
    Kokkos::parallel_reduce(
        "max_entry",
        Kokkos::MDRangePolicy(
            { start( 0 ), start( 1 ), start( 2 ), start( 3 ) },
            { end_excl( 0 ), end_excl( 1 ), end_excl( 2 ), end_excl( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_max ) {
            ScalarType val = x( local_subdomain, i, j, k );
            local_max      = Kokkos::max( local_max, val );
        },
        Kokkos::Max< ScalarType >( max_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &max_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MAX, comm );

    return max_mag;
}

template < typename ScalarType >
ScalarType max_abs_entry_subset(
    const grid::Grid4DDataScalar< ScalarType >& x,
    dense::Vec< int, 4 >                        start,
    dense::Vec< int, 4 >                        end_excl,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = 0.0;
    Kokkos::parallel_reduce(
        "max_abs_entry",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { start( 0 ), start( 1 ), start( 2 ), start( 3 ) },
            { end_excl( 0 ), end_excl( 1 ), end_excl( 2 ), end_excl( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_max ) {
            ScalarType val = Kokkos::abs( x( local_subdomain, i, j, k ) );
            local_max      = Kokkos::max( local_max, val );
        },
        Kokkos::Max< ScalarType >( max_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &max_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MAX, comm );

    return max_mag;
}

template < typename ScalarType, int VecDim >
ScalarType max_vector_magnitude( const grid::Grid4DDataVec< ScalarType, VecDim >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    ScalarType max_mag = 0.0;
    Kokkos::parallel_reduce(
        "max_vector_magnitude",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_max ) {
            ScalarType val = 0;
            for ( int d = 0; d < VecDim; ++d )
            {
                val += x( local_subdomain, i, j, k, d ) * x( local_subdomain, i, j, k, d );
            }
            val       = Kokkos::sqrt( val );
            local_max = Kokkos::max( local_max, val );
        },
        Kokkos::Max< ScalarType >( max_mag ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &max_mag, 1, mpi::mpi_datatype< ScalarType >(), MPI_MAX, comm );

    return max_mag;
}

template < typename ScalarType, int VecDim >
void vector_magnitude(
    grid::Grid4DDataScalar< ScalarType >&            magnitude_out,
    const grid::Grid4DDataVec< ScalarType, VecDim >& vectorial_data_in )
{
    Kokkos::parallel_for(
        "vector_magnitude",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 },
            { vectorial_data_in.extent( 0 ),
              vectorial_data_in.extent( 1 ),
              vectorial_data_in.extent( 2 ),
              vectorial_data_in.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            ScalarType val = 0;
            for ( int d = 0; d < VecDim; ++d )
            {
                val +=
                    vectorial_data_in( local_subdomain, i, j, k, d ) * vectorial_data_in( local_subdomain, i, j, k, d );
            }
            magnitude_out( local_subdomain, i, j, k ) = Kokkos::sqrt( val );
        } );

    vec_fence();
}

template < typename ScalarType, int VecDim >
void extract_vector_component(
    grid::Grid4DDataScalar< ScalarType >&            component_out,
    const grid::Grid4DDataVec< ScalarType, VecDim >& vectorial_data_in,
    const int                                        component )
{
    if ( component < 0 || component >= VecDim )
    {
        Kokkos::abort( "Vector component invalid." );
    }

    Kokkos::parallel_for(
        "extract_vector_component",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 },
            { vectorial_data_in.extent( 0 ),
              vectorial_data_in.extent( 1 ),
              vectorial_data_in.extent( 2 ),
              vectorial_data_in.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            component_out( local_subdomain, i, j, k ) = vectorial_data_in( local_subdomain, i, j, k, component );
        } );

    vec_fence();
}

template < typename ScalarType, int VecDim >
void set_vector_component(
    grid::Grid4DDataVec< ScalarType, VecDim >& vectorial_data,
    const int                                  component,
    const ScalarType                           constant )
{
    if ( component < 0 || component >= VecDim )
    {
        Kokkos::abort( "Vector component invalid." );
    }

    Kokkos::parallel_for(
        "set_vector_component",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 },
            { vectorial_data.extent( 0 ),
              vectorial_data.extent( 1 ),
              vectorial_data.extent( 2 ),
              vectorial_data.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            vectorial_data( local_subdomain, i, j, k, component ) = constant;
        } );

    vec_fence();
}

template < typename ScalarType >
ScalarType sum_of_absolutes( const grid::Grid4DDataScalar< ScalarType >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    ScalarType sum_abs = 0.0;
    Kokkos::parallel_reduce(
        "sum_of_absolutes",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_sum_abs ) {
            ScalarType val = Kokkos::abs( x( local_subdomain, i, j, k ) );
            local_sum_abs  = local_sum_abs + val;
        },
        Kokkos::Sum< ScalarType >( sum_abs ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &sum_abs, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, comm );

    return sum_abs;
}

template < typename ScalarType, util::FlagLike FlagType >
ScalarType count_masked(
    const grid::Grid4DDataScalar< FlagType >& mask,
    const FlagType&                           mask_value,
    MPI_Comm                                  comm = MPI_COMM_WORLD )
{
    auto count = static_cast< ScalarType >( 0 );

    Kokkos::parallel_reduce(
        "masked_sum",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { mask.extent( 0 ), mask.extent( 1 ), mask.extent( 2 ), mask.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_sum ) {
            const ScalarType mask_val = util::has_flag( mask( local_subdomain, i, j, k ), mask_value ) ?
                                            static_cast< ScalarType >( 1 ) :
                                            static_cast< ScalarType >( 0 );
            local_sum                 = local_sum + mask_val;
        },
        Kokkos::Sum< ScalarType >( count ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &count, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, comm );

    return count;
}

template < typename ScalarType, util::FlagLike FlagType >
ScalarType masked_sum(
    const grid::Grid4DDataScalar< ScalarType >& x,
    const grid::Grid4DDataScalar< FlagType >&   mask,
    const FlagType&                             mask_value,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType sum = 0.0;

    Kokkos::parallel_reduce(
        "masked_sum",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_sum ) {
            const ScalarType mask_val = util::has_flag( mask( local_subdomain, i, j, k ), mask_value ) ? 1.0 : 0.0;
            ScalarType       val      = x( local_subdomain, i, j, k ) * mask_val;
            local_sum                 = local_sum + val;
        },
        Kokkos::Sum< ScalarType >( sum ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &sum, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, comm );

    return sum;
}

template < typename ScalarType, util::FlagLike FlagType0, util::FlagLike FlagType1 >
ScalarType masked_sum(
    const grid::Grid4DDataScalar< ScalarType >& x,
    const grid::Grid4DDataScalar< FlagType0 >&  mask0,
    const grid::Grid4DDataScalar< FlagType1 >&  mask1,
    const FlagType0&                            mask0_value,
    const FlagType1&                            mask1_value,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType sum = 0.0;

    Kokkos::parallel_reduce(
        "masked_sum",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_sum ) {
            ScalarType mask_val = 1.0;
            mask_val *= util::has_flag( mask0( local_subdomain, i, j, k ), mask0_value ) ? 1.0 : 0.0;
            mask_val *= util::has_flag( mask1( local_subdomain, i, j, k ), mask1_value ) ? 1.0 : 0.0;
            ScalarType val = x( local_subdomain, i, j, k ) * mask_val;
            local_sum      = local_sum + val;
        },
        Kokkos::Sum< ScalarType >( sum ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &sum, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, comm );

    return sum;
}

template < typename ScalarType >
ScalarType dot_product(
    const grid::Grid4DDataScalar< ScalarType >& x,
    const grid::Grid4DDataScalar< ScalarType >& y,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType dot_prod = 0.0;

    Kokkos::parallel_reduce(
        "dot_product",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_dot_prod ) {
            ScalarType val = x( local_subdomain, i, j, k ) * y( local_subdomain, i, j, k );
            local_dot_prod = local_dot_prod + val;
        },
        Kokkos::Sum< ScalarType >( dot_prod ) );

    Kokkos::fence( "dot_product" );

    MPI_Allreduce( MPI_IN_PLACE, &dot_prod, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, comm );

    return dot_prod;
}

template < typename ScalarType, util::FlagLike FlagType >
ScalarType masked_dot_product(
    const grid::Grid4DDataScalar< ScalarType >& x,
    const grid::Grid4DDataScalar< ScalarType >& y,
    const grid::Grid4DDataScalar< FlagType >&   mask,
    const FlagType&                             mask_value,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType dot_prod = 0.0;

    Kokkos::parallel_reduce(
        "masked_dot_product",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_dot_prod ) {
            const ScalarType mask_val = util::has_flag( mask( local_subdomain, i, j, k ), mask_value ) ? 1.0 : 0.0;
            ScalarType       val      = x( local_subdomain, i, j, k ) * y( local_subdomain, i, j, k ) * mask_val;
            local_dot_prod            = local_dot_prod + val;
        },
        Kokkos::Sum< ScalarType >( dot_prod ) );

    Kokkos::fence( "masked_dot_product" );

    MPI_Allreduce( MPI_IN_PLACE, &dot_prod, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, comm );

    return dot_prod;
}

template < typename ScalarType, util::FlagLike FlagType, int VecDim >
ScalarType masked_dot_product(
    const grid::Grid4DDataVec< ScalarType, VecDim >& x,
    const grid::Grid4DDataVec< ScalarType, VecDim >& y,
    const grid::Grid4DDataScalar< FlagType >&        mask,
    const FlagType&                                  mask_value,
    MPI_Comm                                         comm = MPI_COMM_WORLD )
{
    if ( g_vec_nofence && x.comp_[0].span_is_contiguous() && mask.span_is_contiguous() &&
         mask.span() == x.comp_[0].span() && VecDim == 3 )
    {
        const size_t n  = x.comp_[0].span();
        const auto*  x0 = x.comp_[0].data();
        const auto*  x1 = x.comp_[VecDim > 1 ? 1 : 0].data();
        const auto*  x2 = x.comp_[VecDim > 2 ? 2 : 0].data();
        const auto*  y0 = y.comp_[0].data();
        const auto*  y1 = y.comp_[VecDim > 1 ? 1 : 0].data();
        const auto*  y2 = y.comp_[VecDim > 2 ? 2 : 0].data();
        const auto*  mk = mask.data();
        ScalarType   r  = 0;
        Kokkos::parallel_reduce(
            "masked_dot_flat3",
            Kokkos::RangePolicy<>( 0, n ),
            KOKKOS_LAMBDA( const size_t i, ScalarType& acc ) {
                if ( util::has_flag( mk[i], mask_value ) )
                    acc += x0[i] * y0[i] + x1[i] * y1[i] + x2[i] * y2[i];
            },
            Kokkos::Sum< ScalarType >( r ) );
        MPI_Allreduce( MPI_IN_PLACE, &r, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, comm );
        return r;
    }
    ScalarType dot_prod = 0.0;
    for ( int d = 0; d < VecDim; ++d )
    {
        // masked_dot_product for scalar internally does MPI_Allreduce,
        // so we accumulate the per-component results.
        dot_prod += masked_dot_product( x.comp_[d], y.comp_[d], mask, mask_value, comm );
    }
    return dot_prod;
}

template < typename ScalarType >
ScalarType dot_product_subset(
    const grid::Grid4DDataScalar< ScalarType >& x,
    const grid::Grid4DDataScalar< ScalarType >& y,
    dense::Vec< int, 4 >                        start,
    dense::Vec< int, 4 >                        end_excl,
    MPI_Comm                                    comm = MPI_COMM_WORLD )
{
    ScalarType dot_prod = 0.0;

    Kokkos::parallel_reduce(
        "masked_dot_product",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { start( 0 ), start( 1 ), start( 2 ), start( 3 ) },
            { end_excl( 0 ), end_excl( 1 ), end_excl( 2 ), end_excl( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, ScalarType& local_dot_prod ) {
            ScalarType val = x( local_subdomain, i, j, k ) * y( local_subdomain, i, j, k );
            local_dot_prod = local_dot_prod + val;
        },
        Kokkos::Sum< ScalarType >( dot_prod ) );

    Kokkos::fence( "masked_dot_product" );

    MPI_Allreduce( MPI_IN_PLACE, &dot_prod, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, comm );

    return dot_prod;
}

template < typename ScalarType >
bool has_negative( const grid::Grid4DDataScalar< ScalarType >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    bool has_negative = false;

    Kokkos::parallel_reduce(
        "has_negative",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, bool& local_has_negative ) {
            local_has_negative = local_has_negative || ( x( local_subdomain, i, j, k ) < ScalarType( 0 ) );
        },
        Kokkos::LOr< bool >( has_negative ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &has_negative, 1, mpi::mpi_datatype< bool >(), MPI_LOR, comm );

    return has_negative;
}

template < typename ScalarType >
bool has_nan_or_inf( const grid::Grid4DDataScalar< ScalarType >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    bool has_nan_or_inf = false;

    Kokkos::parallel_reduce(
        "has_nan_or_inf",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { x.extent( 0 ), x.extent( 1 ), x.extent( 2 ), x.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k, bool& local_has_nan_or_inf ) {
            local_has_nan_or_inf = local_has_nan_or_inf || ( Kokkos::isnan( x( local_subdomain, i, j, k ) ) ||
                                                             Kokkos::isinf( x( local_subdomain, i, j, k ) ) );
        },
        Kokkos::LOr< bool >( has_nan_or_inf ) );

    Kokkos::fence();

    MPI_Allreduce( MPI_IN_PLACE, &has_nan_or_inf, 1, mpi::mpi_datatype< bool >(), MPI_LOR, comm );

    return has_nan_or_inf;
}

template < typename ScalarType, int VecDim >
bool has_nan_or_inf( const grid::Grid4DDataVec< ScalarType, VecDim >& x, MPI_Comm comm = MPI_COMM_WORLD )
{
    for ( int d = 0; d < VecDim; ++d )
    {
        if ( has_nan_or_inf( x.comp_[d], comm ) )
            return true;
    }
    return false;
}

template < typename ScalarTypeDst, typename ScalarTypeSrc >
void cast( const grid::Grid4DDataScalar< ScalarTypeDst >& dst, const grid::Grid4DDataScalar< ScalarTypeSrc >& src )
{
    Kokkos::parallel_for(
        "cast",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { dst.extent( 0 ), dst.extent( 1 ), dst.extent( 2 ), dst.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            dst( local_subdomain, i, j, k ) = static_cast< ScalarTypeDst >( src( local_subdomain, i, j, k ) );
        } );

    Kokkos::fence();
}

template < typename ScalarTypeDst >
void rand( const grid::Grid4DDataScalar< ScalarTypeDst >& dst )
{
    static_assert(
        std::is_same_v< ScalarTypeDst, double > || std::is_same_v< ScalarTypeDst, float >,
        "Random integers not implemented. But can be done easily below." );

    Kokkos::Random_XorShift64_Pool<> random_pool( /*seed=*/12345 );
    Kokkos::parallel_for(
        "rand",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4, Kokkos::Iterate::Right, Kokkos::Iterate::Right > >(
            { 0, 0, 0, 0 }, { dst.extent( 0 ), dst.extent( 1 ), dst.extent( 2 ), dst.extent( 3 ) } ),
        KOKKOS_LAMBDA( int local_subdomain, int i, int j, int k ) {
            auto generator                  = random_pool.get_state();
            dst( local_subdomain, i, j, k ) = static_cast< ScalarTypeDst >( generator.drand() );
            random_pool.free_state( generator );
        } );

    Kokkos::fence();
}

template < typename ScalarTypeDst, int VecDim >
void rand( const grid::Grid4DDataVec< ScalarTypeDst, VecDim >& dst )
{
    for ( int d = 0; d < VecDim; ++d )
        rand( dst.comp_[d] );
}

// Fused classical Gram-Schmidt helpers (TERRA_FGMRES_GS, see fgmres.hpp). Flat, contiguous component
// arrays; pointer tables live in a device buffer that is filled with a synchronous deep_copy.
struct MultiDot8Val
{ double v[8]; };

inline Kokkos::View< uintptr_t* >& gs_device_ptr_buffer( size_t need )
{
    static auto* b = new Kokkos::View< uintptr_t* >(); // leaked on purpose (no destruction after finalize)
    if ( b->extent( 0 ) < need )
        *b = Kokkos::View< uintptr_t* >( "gs_ptrs", 2 * need );
    return *b;
}

inline Kokkos::View< double* >& gs_device_coeff_buffer( size_t need )
{
    static auto* b = new Kokkos::View< double* >();
    if ( b->extent( 0 ) < need )
        *b = Kokkos::View< double* >( "gs_coeffs", 2 * need );
    return *b;
}

template < typename T, typename F, int NC >
struct MaskedMultiDotChunk
{
    using value_type = MultiDot8Val;
    const uintptr_t*            p;
    const F*                    mk;
    F                           mv;
    int                         v0;
    int                         nv;
    KOKKOS_INLINE_FUNCTION void init( value_type& a ) const
    {
        for ( int k = 0; k < 8; ++k )
            a.v[k] = 0.0;
    }
    KOKKOS_INLINE_FUNCTION void join( value_type& a, const value_type& b ) const
    {
        for ( int k = 0; k < 8; ++k )
            a.v[k] += b.v[k];
    }
    KOKKOS_INLINE_FUNCTION void operator()( const size_t i, value_type& a ) const
    {
        if ( !util::has_flag( mk[i], mv ) )
            return;
        T x[NC];
        for ( int c = 0; c < NC; ++c )
            x[c] = reinterpret_cast< const T* >( p[c] )[i];
        for ( int k = 0; k < 8; ++k )
        {
            if ( k < nv )
            {
                double s = 0.0;
                for ( int c = 0; c < NC; ++c )
                    s += double( x[c] ) * double( reinterpret_cast< const T* >( p[NC + ( v0 + k ) * NC + c] )[i] );
                a.v[k] += s;
            }
        }
    }
};

/// out[v] = local (not reduced) sum over nodes with mask flag mv of <x, ys[v]>.
template < typename T, typename F, int NC >
void masked_multi_dot_local(
    const std::array< const T*, NC >&                x,
    const std::vector< std::array< const T*, NC > >& ys,
    const F*                                         mk,
    F                                                mv,
    size_t                                           n,
    double*                                          out )
{
    const int nv   = static_cast< int >( ys.size() );
    auto&     dbuf = gs_device_ptr_buffer( NC * ( nv + 1 ) );
    auto      h    = Kokkos::create_mirror_view( Kokkos::HostSpace(), dbuf );
    for ( int c = 0; c < NC; ++c )
        h( c ) = reinterpret_cast< uintptr_t >( x[c] );
    for ( int v = 0; v < nv; ++v )
        for ( int c = 0; c < NC; ++c )
            h( NC + v * NC + c ) = reinterpret_cast< uintptr_t >( ys[v][c] );
    Kokkos::deep_copy( dbuf, h );
    for ( int v0 = 0; v0 < nv; v0 += 8 )
    {
        MaskedMultiDotChunk< T, F, NC > f{ dbuf.data(), mk, mv, v0, std::min( 8, nv - v0 ) };
        MultiDot8Val                    r;
        Kokkos::parallel_reduce( "masked_multi_dot", Kokkos::RangePolicy<>( 0, n ), f, r );
        for ( int k = 0; k < f.nv; ++k )
            out[v0 + k] = r.v[k];
    }
}

/// w += sum_v c[v] * ys[v] (all nodes), one kernel.
template < typename T, int NC >
void multi_axpy(
    const std::array< T*, NC >&                      w,
    const std::vector< std::array< const T*, NC > >& ys,
    const std::vector< double >&                     coeffs,
    size_t                                           n )
{
    const int nv   = static_cast< int >( ys.size() );
    auto&     dbuf = gs_device_ptr_buffer( NC * ( nv + 1 ) );
    auto&     cbuf = gs_device_coeff_buffer( nv );
    auto      h    = Kokkos::create_mirror_view( Kokkos::HostSpace(), dbuf );
    auto      hc   = Kokkos::create_mirror_view( Kokkos::HostSpace(), cbuf );
    for ( int c = 0; c < NC; ++c )
        h( c ) = reinterpret_cast< uintptr_t >( w[c] );
    for ( int v = 0; v < nv; ++v )
    {
        hc( v ) = coeffs[v];
        for ( int c = 0; c < NC; ++c )
            h( NC + v * NC + c ) = reinterpret_cast< uintptr_t >( ys[v][c] );
    }
    Kokkos::deep_copy( dbuf, h );
    Kokkos::deep_copy( cbuf, hc );
    const uintptr_t* p  = dbuf.data();
    const double*    cf = cbuf.data();
    Kokkos::parallel_for(
        "multi_axpy", Kokkos::RangePolicy<>( 0, n ), KOKKOS_LAMBDA( const size_t i ) {
            for ( int c = 0; c < NC; ++c )
            {
                T*     wc  = reinterpret_cast< T* >( p[c] );
                double acc = wc[i];
                for ( int v = 0; v < nv; ++v )
                    acc += cf[v] * double( reinterpret_cast< const T* >( p[NC + v * NC + c] )[i] );
                wc[i] = T( acc );
            }
        } );
    vec_fence();
}

} // namespace terra::kernels::common
