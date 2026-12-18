#pragma once

#include <memory>
#include <string>
#include <vector>

#include "grid/bit_masks.hpp"
#include "grid/grid_types.hpp"
#include "grid/shell/agglomerated_distribution.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "mg_agglomeration.hpp"
#include "mpi/level_comms.hpp"
#include "mpi/mpi.hpp"
#include "parameters.hpp"

namespace terra::mantlecirculation {

/// @brief Provides a lightweight view to the data associated with a specific grid level.
///
/// Holds a shared pointer to the level's distributed domain and references to
/// the corresponding geometric coordinates and boundary/ownership masks.
/// The referenced data is owned by the GridHierarchy and is not copied.
///
/// The domain can be accessed either through the shared pointer or via
/// get_domain(), which returns a reference to the underlying domain.
template < typename CoordsScalarType >
struct GridLevel
{
    std::shared_ptr< grid::shell::DistributedDomain > domain;

    const grid::Grid3DDataVec< CoordsScalarType, 3 >& coords_shell;
    const grid::Grid2DDataScalar< CoordsScalarType >& coords_radii;

    const grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag >& boundary_mask;
    const grid::Grid4DDataScalar< grid::NodeOwnershipFlag >&        ownership_mask;

    const grid::shell::DistributedDomain& get_domain() const
    {
        assert( domain );
        return *domain;
    }

    grid::shell::DistributedDomain& get_domain()
    {
        assert( domain );
        return *domain;
    }
};

/// @brief Class for storing grid hierarchy information
///
/// Sets up domains, coordinates and masks (node ownership and boundary) for all levels.
///
/// Builds on a multigrid agglomeration strategy defined by the class MGAgglomeration
///
/// What do the various level indices mean?
///
/// The refinement levels from the parameter file determine the global number of micro-elements, regardless
/// of the number of subdomains. Then subdomain refinement is applied. In order to refine the domain into
/// subdomains, the global refinement level must be greater or equal to the subdomain refinement level
/// (since we cannot split micro elements).
///
/// Since we store various members in std::vectors, the indexing therein always starts with 0.
/// That may not be equal to the coarsest refinement level. So the index in the std::vectors must be set to
///
///   idx = refinement_level - min_refinement_level
///
/// Better not mix that up.
///
/// The subscript operator [] can be used to return a lighweight GridLevel object, referencing
/// grid information for a specific level.
template < typename CoordsScalarType >
class GridHierarchy
{
  public:
    using DistributedDomain = grid::shell::DistributedDomain;
    using Level             = GridLevel< CoordsScalarType >;

    explicit GridHierarchy( const Parameters& prm );

    // Do not allow copying
    GridHierarchy( const GridHierarchy& )            = delete;
    GridHierarchy& operator=( const GridHierarchy& ) = delete;

    // Do not allow move operations
    GridHierarchy( GridHierarchy&& )            = delete;
    GridHierarchy& operator=( GridHierarchy&& ) = delete;

    // Access a level by its zero-based vector index.
    Level level( std::size_t idx ) const;

    // Access a level by its actual refinement level instead of index.
    Level refinement_level( int level ) const;

    int num_levels() const { return static_cast< int >( domains_.size() ); }

    int velocity_level() const { return num_levels() - 1; }

    int pressure_level() const
    {
        if ( num_levels() < 2 )
        {
            throw std::runtime_error( "Pressure level requires at least two grid levels" );
        }

        return num_levels() - 2;
    }

    // Access a level by index, return GridLevel instance
    Level operator[]( std::size_t idx ) const { return level( idx ); }

    // Access vector of shared pointers for the domains
    const std::vector< std::shared_ptr< DistributedDomain > >& domains() const { return domains_; }

    // Access dereferenced domain pointer of the finest grid level
    const DistributedDomain& get_finest_domain() const { return *domains_.back(); }

    /// @brief Access spherical single shell coordinates on unit sphere from subdomain
    ///
    /// Created by:
    /// @see grid::shell::subdomain_unit_sphere_single_shell_coords()
    const std::vector< grid::Grid3DDataVec< CoordsScalarType, 3 > >& coords_shell() const { return coords_shell_; }

    /// @brief Access spherical shell radii of nodes in subdomain
    ///
    /// Created by:
    /// @see grid::shell::subdomain_shell_radii()
    const std::vector< grid::Grid2DDataScalar< CoordsScalarType > >& coords_radii() const { return coords_radii_; }

    /// @brief Access ownership mask data in subdomain
    ///
    /// Created by:
    /// @see grid::setup_node_ownership_mask_data()
    const std::vector< grid::Grid4DDataScalar< grid::NodeOwnershipFlag > >& ownership_masks() const
    {
        return ownership_mask_data_;
    }

    /// @brief Access boundary mask data in subdomain
    ///
    /// Created by:
    /// @see grid::setup_boundary_mask_data()
    const std::vector< grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag > >& boundary_masks() const
    {
        return boundary_mask_data_;
    }

    MGAgglomeration& agglom() { return agglom_; }

    const MGAgglomeration& agglom() const { return agglom_; }

    int min_refinement_level() const { return min_refinement_level_; }

    int max_refinement_level() const { return max_refinement_level_; }

    /// Obtain information on the subdomain distribution
    std::string subdomain_distribution_info() const
    {
        const auto distr = grid::shell::subdomain_distribution( get_finest_domain() );

        std::ostringstream oss;
        oss << "Subdomain distribution (subdomains per MPI process):\n"
            << " - total: " << distr.total << '\n'
            << " - min:   " << distr.min << '\n'
            << " - avg:   " << distr.avg << '\n'
            << " - max:   " << distr.max << "\n\n";

        return oss.str();
    }

  private:
    void initialize_grid_levels( const Parameters& prm );

    // MG-level communicator + subdomain-to-rank ladder for the (optional) MG
    // preconditioner agglomeration.  Every DistributedDomain built is
    // created on its level's sub-comm, so all downstream Stokes objects (eta,
    // A_c, smoothers, inverse_diagonals, coarse_grid_solver, tmp_mg_*)
    // automatically live on the correct communicator.  StokesContext consumes
    // the same `agglom` for its upper-comm meshes and Redistribute plans.
    MGAgglomeration agglom_;

    int min_refinement_level_;
    int max_refinement_level_;

    std::vector< std::shared_ptr< DistributedDomain > > domains_;

    std::vector< grid::Grid3DDataVec< CoordsScalarType, 3 > > coords_shell_;
    std::vector< grid::Grid2DDataScalar< CoordsScalarType > > coords_radii_;

    std::vector< grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag > > boundary_mask_data_;
    std::vector< grid::Grid4DDataScalar< grid::NodeOwnershipFlag > >        ownership_mask_data_;
};

/// Constructor for instance of the terra grid via a mulitgrid hierachy
/// Initializes an underlying MGAgglomeration first
template < typename CoordsScalarType >
GridHierarchy< CoordsScalarType >::GridHierarchy( const Parameters& prm )
: agglom_( prm )
, min_refinement_level_( prm.mesh_parameters.refinement_level_mesh_min )
, max_refinement_level_( prm.mesh_parameters.refinement_level_mesh_max )
{
    initialize_grid_levels( prm );
}

/// Initialize grid hierarchy
template < typename CoordsScalarType >
void GridHierarchy< CoordsScalarType >::initialize_grid_levels( const Parameters& prm )
{
    const int lat_sdr = prm.mesh_parameters.lat_sdr >= 0 ? prm.mesh_parameters.lat_sdr :
                                                           prm.mesh_parameters.refinement_level_subdomains;

    const int rad_sdr = prm.mesh_parameters.rad_sdr >= 0 ? prm.mesh_parameters.rad_sdr :
                                                           prm.mesh_parameters.refinement_level_subdomains;

    for ( int level = min_refinement_level_; level <= max_refinement_level_; ++level )
    {
        const int idx       = level - min_refinement_level_;
        const int rad_level = level + prm.mesh_parameters.radial_extra_levels;

        domains_.push_back( std::make_shared< DistributedDomain >( DistributedDomain::create_uniform_on_comm(
            agglom_.comm( idx ),
            level,
            build_shell_radii< double >( prm.mesh_parameters, ( 1 << rad_level ) + 1 ),
            lat_sdr,
            rad_sdr,
            agglom_.subdomain_fn( idx ) ) ) );

        coords_shell_.push_back(
            grid::shell::subdomain_unit_sphere_single_shell_coords< CoordsScalarType >( *domains_.back() ) );
        coords_radii_.push_back( grid::shell::subdomain_shell_radii< CoordsScalarType >( *domains_.back() ) );

        ownership_mask_data_.push_back( grid::setup_node_ownership_mask_data( *domains_.back() ) );
        boundary_mask_data_.push_back( grid::shell::setup_boundary_mask_data( *domains_.back() ) );
    }
}

/// Access grid information of a specific level based on index (0 for coarsest level)
/// Copies the shared_ptr from domains, uses references for coordinates and mask data
template < typename CoordsScalarType >
auto GridHierarchy< CoordsScalarType >::level( std::size_t idx ) const -> Level
{
    return {
        domains_.at( idx ),
        coords_shell_.at( idx ),
        coords_radii_.at( idx ),
        boundary_mask_data_.at( idx ),
        ownership_mask_data_.at( idx ) };
}

/// Access grid information of a specific refinement level
template < typename CoordsScalarType >
auto GridHierarchy< CoordsScalarType >::refinement_level( int level ) const -> Level
{
    if ( level < min_refinement_level_ || level > max_refinement_level_ )
    {
        throw std::out_of_range( "Invalid refinement level" );
    }

    return this->level( static_cast< std::size_t >( level - min_refinement_level_ ) );
}

} // namespace terra::mantlecirculation
