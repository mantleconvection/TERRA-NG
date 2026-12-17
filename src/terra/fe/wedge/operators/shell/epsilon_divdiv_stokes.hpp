
#pragma once

#include <functional>

#include "communication/shell/communication.hpp"
#include "divergence_kerngen.hpp"
#include "epsilon_divdiv.hpp"
#include "epsilon_divdiv_kerngen.hpp"
#include "gradient_kerngen.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "linalg/operator.hpp"
#include "linalg/vector_w1_iso_w2_w1.hpp"
#include "util/timer.hpp"
#include "zero.hpp"

using terra::grid::shell::BoundaryConditions;
namespace terra::fe::wedge::operators::shell {

template < typename ScalarT, int VecDim = 3 >
class EpsDivDivStokes
{
  public:
    using SrcVectorType = linalg::VectorW1IsoW2W1< ScalarT, VecDim >;
    using DstVectorType = linalg::VectorW1IsoW2W1< ScalarT, VecDim >;
    using ScalarType    = ScalarT;

    using Block11Type = EpsilonDivDivKerngen< ScalarType, VecDim >;
    using Block12Type = GradientKerngen< ScalarType >;
    using Block21Type = DivergenceKerngen< ScalarType >;
    using Block22Type = Zero< ScalarType >;

  private:
    Block11Type              A_;
    GradientKerngen< ScalarType >   B_T_;
    DivergenceKerngen< ScalarType > B_;
    Zero< ScalarType >       O_;

    bool diagonal_;

    // Optional projection of the velocity part of the output (e.g. rigid rotations for fs/fs).
    std::function< void( linalg::VectorW1Vec< ScalarT, VecDim >& ) > velocity_output_projection_;

  public:
    /// Apply f to the (communicated) velocity block of every output: K~ = P K for a projector P.
    void set_velocity_output_projection( std::function< void( linalg::VectorW1Vec< ScalarT, VecDim >& ) > f )
    {
        velocity_output_projection_ = std::move( f );
    }

    EpsDivDivStokes(
        const grid::shell::DistributedDomain&                           domain_fine,
        const grid::shell::DistributedDomain&                           domain_coarse,
        const grid::Grid3DDataVec< ScalarType, 3 >&                     grid,
        const grid::Grid2DDataScalar< ScalarType >&                     radii,
        const grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag >& mask,
        const grid::Grid4DDataScalar< ScalarType >&                     k,
        BoundaryConditions                                              bcs,
        bool                                                            diagonal )
    : A_( domain_fine, grid, radii, mask, k, bcs, diagonal )
    , B_T_( domain_fine, domain_coarse, grid, radii, mask, bcs )
    , B_( domain_fine, domain_coarse, grid, radii, mask, bcs )
    , diagonal_( diagonal )
    {}

    void apply_impl( const SrcVectorType& src, DstVectorType& dst )
    {
        util::Timer timer_apply( "stokes_apply" );

        if ( !diagonal_ )
        {
            A_.set_operator_apply_and_communication_modes(
                linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::SkipCommunication );
        }

        B_T_.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Add, linalg::OperatorCommunicationMode::CommunicateAdditively );
        B_.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::CommunicateAdditively );

        apply( A_, src.block_1(), dst.block_1() );

        if ( !diagonal_ )
        {
            apply( B_T_, src.block_2(), dst.block_1() );
            apply( B_, src.block_1(), dst.block_2() );
            if ( velocity_output_projection_ )
                velocity_output_projection_( dst.block_1() );
        }

        A_.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::CommunicateAdditively );
        B_T_.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::CommunicateAdditively );
        B_.set_operator_apply_and_communication_modes(
            linalg::OperatorApplyMode::Replace, linalg::OperatorCommunicationMode::CommunicateAdditively );
    }

    /// Use the given free-slip normals (lateral fields) in all three blocks, so that A, Bᵀ and B
    /// enforce the same tangential constraint. Default: unit-sphere coords (r̂).
    void set_freeslip_normals(
        const grid::Grid3DDataVec< ScalarType, 3 >& normals_cmb,
        const grid::Grid3DDataVec< ScalarType, 3 >& normals_surface )
    {
        A_.set_freeslip_normals( normals_cmb, normals_surface );
        B_T_.set_freeslip_normals( normals_cmb, normals_surface );
        B_.set_freeslip_normals( normals_cmb, normals_surface );
    }

    const Block11Type& block_11() const { return A_; }

    const Block12Type& block_12() const
    {
        if ( diagonal_ )
        {
            throw std::runtime_error( "block_12() is not implemented for diagonal Stokes operator" );
        }

        return B_T_;
    }

    const Block21Type& block_21() const
    {
        if ( diagonal_ )
        {
            throw std::runtime_error( "block_21() is not implemented for diagonal Stokes operator" );
        }

        return B_;
    }

    const Block22Type& block_22() const { return O_; }

    Block11Type& block_11() { return A_; }
    Block12Type& block_12()
    {
        if ( diagonal_ )
        {
            throw std::runtime_error( "block_12() is not implemented for diagonal Stokes operator" );
        }

        return B_T_;
    }
    Block21Type& block_21()
    {
        if ( diagonal_ )
        {
            throw std::runtime_error( "block_21() is not implemented for diagonal Stokes operator" );
        }

        return B_;
    }
    Block22Type& block_22() { return O_; }
};

static_assert( linalg::Block2x2OperatorLike< EpsDivDivStokes< double, 3 > > );

} // namespace terra::fe::wedge::operators::shell