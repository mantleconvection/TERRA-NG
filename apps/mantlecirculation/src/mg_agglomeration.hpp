#pragma once

#include "mpi/level_comms.hpp"
#include "mpi/mpi.hpp"
#include "parameters.hpp"

namespace terra::mantlecirculation {

/// MG-level communicator + subdomain-to-rank ladder, derived once from the
/// agglomeration factors.  Built before any DistributedDomain because the
/// domain loop needs the per-level comm + subdomain distribution to put each
/// level on the correct sub-communicator.  StokesContext consumes the same
/// object so all per-level state (eta, A_c, smoothers, inverse_diagonals,
/// tmp_mg_*, coarse_grid_solver, redistribute_down) lives on the matching
/// comm without any knowledge of the ladder.
class MGAgglomeration
{
  public:
    explicit MGAgglomeration( const Parameters& prm, MPI_Comm world = MPI_COMM_WORLD )
    : num_mg_levels_(
          prm.mesh_parameters.refinement_level_mesh_max - prm.mesh_parameters.refinement_level_mesh_min + 1 )
    , factors_( prm.stokes_solver_parameters.viscous_pc_agglom_factors )
    , world_comm_( world )
    {
        // When the user didn't specify factors, leave factors_ empty so the
        // StokesContext skips the agglomeration code path entirely and uses
        // the classical multigrid (no Redistribute, no upper-comm meshes).
        // (This is a debugging short-circuit while we hunt the GPU memory
        // fault that appears when the all-1s agglom path runs.)
        if ( factors_.empty() )
            return;

        if ( static_cast< int >( factors_.size() ) != num_mg_levels_ - 1 )
        {
            throw std::runtime_error(
                "viscous_pc_agglom_factors length (" + std::to_string( factors_.size() ) +
                ") must equal num_mg_levels - 1 (" + std::to_string( num_mg_levels_ - 1 ) + ")" );
        }

        level_comms_ = mpi::build_level_comms( world, factors_ );
        cum_factors_.push_back( 1 );
        for ( int f : factors_ )
            cum_factors_.push_back( cum_factors_.back() * f );

        util::logroot << "MG agglomeration factors = {";
        for ( size_t i = 0; i < factors_.size(); ++i )
            util::logroot << ( i ? ", " : "" ) << factors_[i];
        util::logroot << "}" << std::endl;
    }

    int                       num_mg_levels() const { return num_mg_levels_; }
    const std::vector< int >& factors() const { return factors_; }

    /// Sub-comm for MG level L (0 = coarsest, num_mg_levels-1 = finest).
    /// Returns the world communicator when no agglomeration factors are set.
    MPI_Comm comm( int L ) const
    {
        if ( factors_.empty() )
            return world_comm_;
        return level_comms_[( num_mg_levels_ - 1 ) - L];
    }

    /// Cumulative agglomeration factor at level L (= world / comm-size at L).
    int cum_factor( int L ) const
    {
        if ( factors_.empty() )
            return 1;
        return cum_factors_[( num_mg_levels_ - 1 ) - L];
    }

    /// Subdomain → rank distribution function at level L, accounting for the
    /// cumulative agglomeration factor.
    grid::shell::SubdomainToRankDistributionFunction subdomain_fn( int L ) const
    {
        if ( factors_.empty() )
            return grid::shell::subdomain_to_rank_iterate_diamond_subdomains;

        const int cf = cum_factor( L );
        if ( cf == 1 )
            return grid::shell::subdomain_to_rank_iterate_diamond_subdomains;
        return grid::shell::agglomerated_subdomain_to_rank(
            grid::shell::subdomain_to_rank_iterate_diamond_subdomains, cf );
    }

  private:
    int                     num_mg_levels_;
    std::vector< int >      factors_;
    MPI_Comm                world_comm_;
    std::vector< MPI_Comm > level_comms_;
    std::vector< int >      cum_factors_;
};

} // namespace terra::mantlecirculation