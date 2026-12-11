
#pragma once

#include <fstream>
#include <vector>

#include "grid/grid_types.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "io/xdmf.hpp"
#include "linalg/vector_w1_iso_w2_w1.hpp"
#include "parameters.hpp"
#include "shell/radial_profiles.hpp"
#include "util/filesystem.hpp"
#include "util/init.hpp"
#include "util/logging.hpp"
#include "util/result.hpp"
#include "util/table.hpp"
#include "util/timer.hpp"

using namespace terra;

using grid::Grid2DDataScalar;
using grid::Grid3DDataScalar;
using grid::Grid3DDataVec;
using grid::Grid4DDataScalar;
using grid::Grid4DDataVec;
using grid::shell::DistributedDomain;
using grid::shell::DomainInfo;
using grid::shell::SubdomainInfo;
using linalg::VectorW1IsoW2W1;
using linalg::VectorW1Scalar;
using linalg::VectorW1Vec;
using util::logroot;
using util::Ok;
using util::Result;

using terra::kernels::common::scale;

using ScalarType = double;

/// @brief Field types accepted by OutputWriter::add().
///
/// Only lightweight views (Kokkos::View handles) are allowed here. Every backend must support all alternatives
/// (checked at compile time when an OutputWriter is constructed from a backend).
using OutputFieldType = std::variant<
    grid::Grid4DDataScalar< double >,
    grid::Grid4DDataScalar< float >,
    grid::Grid4DDataVec< double, 3 >,
    grid::Grid4DDataVec< float, 3 > >;

namespace terra::mantlecirculation {

// Concept for detecting available overloads of add()
template < typename Writer, typename Data >
concept SupportsField = requires( Writer& writer, const Data& data ) { writer.add( data ); };

/// @brief Creates a writer object
///
/// Depending on initialisation can handle different output backends using external polymorphism
class OutputWriter
{
  private:
    // Abstract interface
    struct OutputConcept
    {
        virtual ~OutputConcept() = default;

        virtual void add( const OutputFieldType& field )         = 0;
        virtual void write( int timestep )                       = 0;
        virtual void set_pad_width( int width )                  = 0;
        virtual void set_is_dimensional( bool value )            = 0;
        virtual void print_writer_info( std::ostream& os ) const = 0;
    };

    // Generic adapter
    template < typename Writer >
    struct OutputModel final : OutputConcept
    {
        template < typename... Args >
        explicit OutputModel( Args&&... args )
        : writer_( std::forward< Args >( args )... )
        {}

        // Register a field for writing step
        // Checks supported overloads
        void add( const OutputFieldType& field ) override
        {
            std::visit(
                [this]( const auto& data ) {
                    using Data = std::decay_t< decltype( data ) >;

                    if constexpr ( SupportsField< Writer, Data > )
                    {
                        writer_.add( data );
                    }
                    else
                    {
                        throw std::runtime_error(
                            std::string( "Output backend does not support this field type: " ) +
                            typeid( Data ).name() );
                    }
                },
                field );
        }

        void write( int timestep ) override { writer_.write( timestep ); }

        void set_pad_width( int width ) override { writer_.set_pad_width( width ); }

        void set_is_dimensional( bool value ) override { writer_.set_is_dimensional( value ); }

        void print_writer_info( std::ostream& os ) const override
        {
            if constexpr ( requires( const Writer& writer ) {
                               { os << writer } -> std::same_as< std::ostream& >;
                           } )
            {
                os << writer_;
            }
            else
            {
                os << "Unknown output backend";
            }
        }

      private:
        Writer writer_;
    };

    std::unique_ptr< OutputConcept > impl_;

    OutputConcept& impl() const
    {
        assert( impl_ && "OutputWriter: use of a moved-from object" );
        return *impl_;
    }

  public:
    // Construct from an existing writer
    // Constrained so that it never competes with the copy/move constructors of OutputWriter itself
    template<typename Writer>
            requires( !std::same_as< std::remove_cvref_t< Writer >, OutputWriter > &&
                  !std::same_as< std::remove_cvref_t< Writer >, std::in_place_t > )
    explicit OutputWriter(Writer&& writer)
        : impl_(
            std::make_unique<OutputModel<std::decay_t<Writer>>>(
                std::forward<Writer>(writer)))
    {}

    // Specialized constructor
    template < typename Writer, typename InputGridScalarType >
    explicit OutputWriter(
        std::in_place_type_t< Writer >,
        const std::string&                                   output_path,
        const grid::shell::DistributedDomain&                domain,
        const grid::Grid3DDataVec< InputGridScalarType, 3 >& coords_shell,
        const grid::Grid2DDataScalar< InputGridScalarType >& coords_radii,
        const InputGridScalarType                            coords_scale_factor )
    : impl_( std::make_unique< OutputModel< Writer > >(
          output_path,
          domain,
          coords_shell,
          coords_radii,
          coords_scale_factor ) )
    {}
    
    // Construct from an existing writer
    // Constrained so that it never competes with the copy/move constructors of OutputWriter itself
    // template < typename Writer >
    //     requires( !std::same_as< std::remove_cvref_t< Writer >, OutputWriter > &&
    //               !std::same_as< std::remove_cvref_t< Writer >, std::in_place_t > )
    // explicit OutputWriter( Writer&& writer )
    // : impl_( std::make_unique< OutputModel< std::remove_cvref_t< Writer > > >(
    //       std::in_place,
    //       std::forward< Writer >( writer ) ) )
    // {}
 
    // // Construct the backend in place
    // // All arguments after the tag are forwarded to the constructor of the backend
    // template < typename Writer, typename... Args >
    // explicit OutputWriter( std::in_place_type_t< Writer >, Args&&... args )
    // : impl_( std::make_unique< OutputModel< Writer > >( std::in_place, std::forward< Args >( args )... ) )
    // {}

    // Move-only semantics
    OutputWriter( const OutputWriter& )            = delete;
    OutputWriter& operator=( const OutputWriter& ) = delete;

    OutputWriter( OutputWriter&& ) noexcept            = default;
    OutputWriter& operator=( OutputWriter&& ) noexcept = default;

    ///
    // Public API
    ///

    /// @brief Adds a new scalar data grid to be written out.
    ///
    /// Does not write any data to file yet - call write() for writing the next time step.
    template < typename Data >
    void add( const Data& data )
    {
        impl_->add( OutputFieldType{ data } );
    }

    /// @brief Writes a "time step".
    ///
    /// Will write one time step with the current counter.
    ///
    /// The first write() call after construction will also write the mesh data as well as checkpoint metadata.
    ///
    /// Exact behaviour depeends one the chosen output backend.
    ///
    /// The data is copied to the host if required.
    /// The write() calls will allocate temporary storage on the host if host and device memory are not shared.
    /// Currently, for data grids, some host-side temporary buffers are kept after this method returns (the sizes depend
    /// on the type of data added) to avoid frequent reallocation.
    void write( int timestep ) { impl_->write( timestep ); }

    /// @brief Set the write counter and according zero-padding width manually.
    ///
    /// This will only affect the step number attached to the file names. The geometry is still written once during the
    /// first write() call.
    void set_pad_width( int width ) { impl_->set_pad_width( width ); }

    /// @brief Sets metadata flag whether output is dimensional or not
    void set_is_dimensional( bool value ) { impl_->set_is_dimensional( value ); }

    friend std::ostream& operator<<( std::ostream& os, const OutputWriter& writer )
    {
        writer.impl_->print_writer_info( os );
        return os;
    }
};

// Output bundle
template < typename FieldType >
struct ScalableField
{
    FieldType* data;
    ScalarType scale_factor;
    bool       restore;

    ScalableField( FieldType& data_, ScalarType scale_factor_, bool restore_ = true )
    : data( &data_ )
    , scale_factor( scale_factor_ )
    , restore( restore_ )
    {}
};

using ScalarOutputField = ScalableField< Grid4DDataScalar< ScalarType > >;
using VectorOutputField = ScalableField< Grid4DDataVec< ScalarType, 3 > >;

struct AllOutputFields
{
    std::vector< ScalarOutputField >   scalar_fields;
    std::vector< VectorOutputField >   vector_fields;
    std::optional< ScalarOutputField > pressure_field;
};

/// @brief Creates output directories according to I/O parameters
///
/// Collective: must be called by every rank in MPI_COMM_WORLD, however directory checks
/// and creation are only performed on MPI rank 0
inline Result<> create_output_directories( const IOParameters& io_parameters )
{
    std::array< std::string, 4 > directory_names;
    directory_names[0] = io_parameters.outdir;
    directory_names[1] = io_parameters.outdir + "/" + io_parameters.xdmf_dir;
    directory_names[2] = io_parameters.outdir + "/" + io_parameters.radial_profiles_out_dir;
    directory_names[3] = io_parameters.outdir + "/" + io_parameters.timer_trees_dir;

    bool        success = true;
    std::string error_message;

    // Make directories
    for ( const std::string& dir_name : directory_names )
    {
        auto [status_operation, status_message] =
            util::prepare_empty_directory( dir_name, true, io_parameters.outfiles_overwrite );
        if ( status_operation == false )
        {
            error_message += status_message + '\n';
        }
        success &= status_operation;
    }

    // make all MPI ranks aware of status of directory creation on rank 0
    MPI_Bcast( &success, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD );

    return success ? Result< Ok >( Ok{} ) : Result<>( error_message );
}

inline Result<> write_simulation_output(
    std::optional< OutputWriter >&            terra_output,
    std::optional< OutputWriter >&            terra_output_pressure,
    const int                                 timestep,
    const bool                                output_dimensional,
    const std::vector< ScalarOutputField >&   scalar_fields,
    const std::vector< VectorOutputField >&   vector_fields,
    const std::optional< ScalarOutputField >& pressure_field )
{
    logroot << "Writing output ..." << std::endl;

    if ( output_dimensional )
    {
        // Redimensionalise ...
        for ( auto& f : scalar_fields )
            scale( *f.data, f.scale_factor );
        for ( auto& f : vector_fields )
            scale( *f.data, f.scale_factor );

        terra_output->write( timestep );

        // ... and nondimensionalise again, if required
        for ( auto& f : scalar_fields )
            if ( f.restore )
                scale( *f.data, ScalarType( 1 ) / f.scale_factor );
        for ( auto& f : vector_fields )
            if ( f.restore )
                scale( *f.data, ScalarType( 1 ) / f.scale_factor );

        // Redim, write and nondim pressure
        if ( pressure_field )
        {
            scale( *pressure_field->data, pressure_field->scale_factor );

            terra_output_pressure->write( timestep );

            if ( pressure_field->restore )
                scale( *pressure_field->data, ScalarType( 1 ) / pressure_field->scale_factor );
        }
    }
    else
    {
        terra_output->write( timestep );
        if ( pressure_field )
            terra_output_pressure->write( timestep );
    }
    return { Ok{} };
}

inline Result<> compute_and_write_radial_profiles(
    const VectorW1Scalar< ScalarType >& scalar_function,
    const Grid2DDataScalar< int >&      subdomain_shell_idx,
    const std::vector< double >&        radial_coords,
    const Parameters&                   prm,
    const int                           timestep,
    const ScalarType                    field_scale  = ScalarType( 1 ),
    const std::string&                  radial_label = "radius" )
{
    const auto profiles = shell::radial_profiles_to_table< ScalarType >(
        shell::radial_profiles( scalar_function, subdomain_shell_idx, static_cast< int >( radial_coords.size() ) ),
        radial_coords,
        field_scale,
        radial_label );

    // Zero padding
    std::ostringstream sst;
    sst << std::setfill( '0' )
        << std::setw(
               std::to_string(
                   prm.time_stepping_parameters.timestep_initial + prm.time_stepping_parameters.max_timesteps - 1 )
                   .size() )
        << timestep;

    if ( mpi::rank() == 0 )
    {
        std::ofstream out(
            prm.io_parameters.outdir + "/" + prm.io_parameters.radial_profiles_out_dir + "/radial_profiles_" +
            scalar_function.grid_data().label() + "_" + sst.str() + ".csv" );
        profiles.print_csv( out );
    }

    return { Ok{} };
}

/// Decompose a W1 velocity field into its radial (signed) and tangential (magnitude)
/// components and write radial profiles for both, reusing
/// `compute_and_write_radial_profiles`. Output files are named
/// `radial_profiles_u_r_<step>.csv` and `radial_profiles_u_t_<step>.csv`.
inline Result<> compute_and_write_velocity_radial_profiles(
    const linalg::VectorW1Vec< ScalarType, 3 >&              velocity,
    const grid::Grid3DDataVec< ScalarType, 3 >&              coords_shell,
    const grid::Grid2DDataScalar< int >&                     subdomain_shell_idx,
    const DistributedDomain&                                 domain,
    const std::vector< double >&                             radial_coords,
    const grid::Grid4DDataScalar< grid::NodeOwnershipFlag >& mask,
    const Parameters&                                        prm,
    const int                                                timestep,
    const ScalarType                                         field_scale  = ScalarType( 1 ),
    const std::string&                                       radial_label = "radius" )
{
    VectorW1Scalar< ScalarType > u_r( "u_r", domain, mask );
    VectorW1Scalar< ScalarType > u_t( "u_t", domain, mask );

    const auto u_grid   = velocity.grid_data();
    auto       u_r_grid = u_r.grid_data();
    auto       u_t_grid = u_t.grid_data();

    Kokkos::parallel_for(
        "decompose velocity into radial and tangential",
        Kokkos::MDRangePolicy(
            { 0, 0, 0, 0 }, { u_grid.extent( 0 ), u_grid.extent( 1 ), u_grid.extent( 2 ), u_grid.extent( 3 ) } ),
        KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
            const ScalarType ux      = u_grid( sd, x, y, r, 0 );
            const ScalarType uy      = u_grid( sd, x, y, r, 1 );
            const ScalarType uz      = u_grid( sd, x, y, r, 2 );
            const ScalarType rx      = coords_shell( sd, x, y, 0 );
            const ScalarType ry      = coords_shell( sd, x, y, 1 );
            const ScalarType rz      = coords_shell( sd, x, y, 2 );
            const ScalarType ur_node = ux * rx + uy * ry + uz * rz;
            const ScalarType umag2   = ux * ux + uy * uy + uz * uz;
            const ScalarType ut2     = umag2 - ur_node * ur_node;
            u_r_grid( sd, x, y, r )  = ur_node;
            u_t_grid( sd, x, y, r )  = ( ut2 > ScalarType( 0 ) ) ? Kokkos::sqrt( ut2 ) : ScalarType( 0 );
        } );
    Kokkos::fence();

    auto res1 = compute_and_write_radial_profiles(
        u_r, subdomain_shell_idx, radial_coords, prm, timestep, field_scale, radial_label );
    if ( res1.is_err() )
    {
        return res1;
    }
    return compute_and_write_radial_profiles(
        u_t, subdomain_shell_idx, radial_coords, prm, timestep, field_scale, radial_label );
}

inline Result<> write_timer_tree( const IOParameters& io_parameters, const int timestep )
{
    util::TimerTree::instance().aggregate_mpi();
    if ( mpi::rank() == 0 )
    {
        const auto timer_tree_file = io_parameters.outdir + "/" + io_parameters.timer_trees_dir + "/timer_tree_" +
                                     std::to_string( timestep ) + ".json";
        logroot << "Writing timer tree to " << timer_tree_file << std::endl;
        std::ofstream out( timer_tree_file );
        out << util::TimerTree::instance().json_aggregate();
        out.close();
    }

    return { Ok{} };
}

inline void log_heatflow(
    const ScalarType heatflow_surface,
    const ScalarType heatflow_cmb,
    const bool       dimensional = false,
    const ScalarType dim_factor  = 1 )
{
    util::logroot << std::endl;

    if ( dimensional )
    {
        util::logroot << "Surface heatflow: " << heatflow_surface * dim_factor << " TW" << std::endl;
        util::logroot << "CMB heatflow: " << heatflow_cmb * dim_factor << " TW" << std::endl;
    }
    else
    {
        util::logroot << "Surface heatflow (nondimensional): " << heatflow_surface << std::endl;
        util::logroot << "CMB heatflow (nondimensional): " << heatflow_cmb << std::endl;
    }

    util::logroot << std::endl;
}

} // namespace terra::mantlecirculation
