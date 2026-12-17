#pragma once

#include <Kokkos_Core.hpp>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "grid/grid_types.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "linalg/solvers/velocity_prec_handle.hpp"
#include "linalg/vector.hpp"
#include "linalg/vector_w1.hpp"
#include "util/bit_masking.hpp"

namespace terra::mantlecirculation {

/// The rigid rotations e_k x X of the velocity level, the null space of the viscous block with
/// free-slip at both the CMB and the surface. The modes are made tangential with the normals the
/// operator enforces free-slip with (consistent normals, if used) and orthonormalised in the
/// owned-node Euclidean inner product, so project() is the orthogonal projector onto their complement.
template < typename ScalarType >
class RigidRotations
{
  public:
    using Vec = linalg::VectorW1Vec< ScalarType >;

    RigidRotations( const grid::shell::DistributedDomain&                         dom,
                    const grid::Grid4DDataScalar< grid::NodeOwnershipFlag >&        owned,
                    const grid::Grid3DDataVec< ScalarType, 3 >&                     coords,
                    const grid::Grid2DDataScalar< ScalarType >&                     radii,
                    const grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag >& bmask,
                    const grid::Grid3DDataVec< ScalarType, 3 >&                     normals_cmb,
                    const grid::Grid3DDataVec< ScalarType, 3 >&                     normals_surface )
    {
        for ( int k = 0; k < 3; ++k )
        {
            modes_.emplace_back( "rigid_rotation_" + std::to_string( k ), dom, owned );
            auto       v   = modes_.back().grid_data();
            const auto cs  = coords;
            const auto rr  = radii;
            const auto bm  = bmask;
            const auto nc  = normals_cmb;
            const auto ns  = normals_surface;
            const int  a1  = ( k + 1 ) % 3;
            const int  a2  = ( k + 2 ) % 3;
            Kokkos::parallel_for(
                "rigid_rotation_fill",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { v.extent( 0 ), v.extent( 1 ), v.extent( 2 ), v.extent( 3 ) } ),
                KOKKOS_LAMBDA( int s, int x, int y, int r ) {
                    const auto c = grid::shell::coords( s, x, y, r, cs, rr );
                    double     w[3] = { 0.0, 0.0, 0.0 };
                    w[a1]           = c( a2 );
                    w[a2]           = -c( a1 );
                    // Remove the normal component where free-slip is enforced (rotations are tangential
                    // to the sphere; this only matters for consistent normals).
                    const auto f   = bm( s, x, y, r );
                    const bool cmb = util::has_flag( f, grid::shell::ShellBoundaryFlag::CMB );
                    const bool srf = util::has_flag( f, grid::shell::ShellBoundaryFlag::SURFACE );
                    if ( cmb || srf )
                    {
                        double n[3], nn = 0.0;
                        for ( int d = 0; d < 3; ++d )
                        {
                            n[d] = cmb ? double( nc( s, x, y, d ) ) : double( ns( s, x, y, d ) );
                            nn += n[d] * n[d];
                        }
                        const double wn = ( w[0] * n[0] + w[1] * n[1] + w[2] * n[2] ) / nn;
                        for ( int d = 0; d < 3; ++d )
                            w[d] -= wn * n[d];
                    }
                    for ( int d = 0; d < 3; ++d )
                        v( s, x, y, r, d ) = ScalarType( w[d] );
                } );
            Kokkos::fence();
            for ( int j = 0; j < k; ++j )
            {
                const double c = static_cast< double >( linalg::dot( modes_[j], modes_[k] ) );
                linalg::lincomb( modes_[k], { ScalarType( 1 ), ScalarType( -c ) }, { modes_[k], modes_[j] } );
            }
            const double n = std::sqrt( static_cast< double >( linalg::dot( modes_[k], modes_[k] ) ) );
            linalg::lincomb( modes_[k], { ScalarType( 1.0 / n ) }, { modes_[k] } );
        }
    }

    const Vec& mode( const int k ) const { return modes_[k]; }

    /// v -= sum_k (m_k . v) m_k; returns the Euclidean norm of the removed part.
    double project( Vec& v ) const
    {
        double a[3], sq = 0.0;
        for ( int k = 0; k < 3; ++k )
        {
            a[k] = static_cast< double >( linalg::dot( modes_[k], v ) );
            sq += a[k] * a[k];
        }
        linalg::lincomb(
            v, { ScalarType( 1 ), ScalarType( -a[0] ), ScalarType( -a[1] ) }, { v, modes_[0], modes_[1] } );
        linalg::lincomb( v, { ScalarType( 1 ), ScalarType( -a[2] ) }, { v, modes_[2] } );
        return std::sqrt( sq );
    }

  private:
    std::vector< Vec > modes_;
};

/// Wraps a velocity preconditioner and removes the rigid rotations from its output: a cycle on the
/// (nearly) singular fs/fs viscous block emits rotation components the outer Krylov method cannot see.
template < typename ViscT, typename ScalarType >
class RotationFreePrecImpl : public linalg::solvers::VelocityPrecHandle< ViscT >::Impl
{
  public:
    using Base = typename linalg::solvers::VelocityPrecHandle< ViscT >::Impl;
    RotationFreePrecImpl( std::shared_ptr< Base > inner, std::shared_ptr< RigidRotations< ScalarType > > rot )
    : inner_( std::move( inner ) )
    , rot_( std::move( rot ) )
    {}
    void solve_impl( ViscT& A, linalg::SrcOf< ViscT >& x, const linalg::DstOf< ViscT >& b ) override
    {
        inner_->solve_impl( A, x, b );
        rot_->project( x );
    }

  private:
    std::shared_ptr< Base >                         inner_;
    std::shared_ptr< RigidRotations< ScalarType > > rot_;
};

} // namespace terra::mantlecirculation
