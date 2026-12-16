#pragma once

#include <variant>

#include "grid/grid_types.hpp"
#include "io/output_types.hpp"

namespace terra::io {

/// @brief Field types accepted by OutputWriter::add().
///
/// Only lightweight views (Kokkos::View handles) are allowed here.
using OutputFieldType = std::variant<
    grid::Grid4DDataScalar< double >,
    grid::Grid4DDataScalar< float >,
    grid::Grid4DDataVec< double, 3 >,
    grid::Grid4DDataVec< float, 3 > >;

// Exactly one of the OutputFieldType alternatives
// An exact match avoids (possibly ambiguous) conversions through the converting constructors of Kokkos::View.
template < typename Data >
concept OutputField = []< typename... Fields >( std::variant< Fields... >* ) {
    return ( std::same_as< std::remove_cvref_t< Data >, Fields > || ... );
}( static_cast< OutputFieldType* >( nullptr ) );

// Concept for detecting available overloads of add()
template < typename Writer, typename Data >
concept SupportsField =
    requires( Writer& writer, const Data& data, OutputTypeFloat output_type ) { writer.add( data, output_type ); };

/// Concept for output backends
///
/// Mandatory for every writer backend:
///   - add( field ) for at least one OutputFieldType alternative
///     (unsupported alternatives are reported at runtime, see OutputModel::add())
///   - write( int timestep )
///   - set_is_dimensional( bool )
///
/// Optional (forwarded if present, otherwise ignored):
///   - set_pad_width( int )
///   - std::ostream& operator<<( std::ostream&, const Writer& )
template < typename Writer >
concept OutputBackend =
    // add() for at least one OutputFieldType alternative
    []< typename... Fields >( std::variant< Fields... >* ) {
        return ( SupportsField< Writer, Fields > || ... );
    }( static_cast< OutputFieldType* >( nullptr ) ) &&
    requires( Writer& writer, int timestep, bool value ) {
        writer.write( timestep );
        writer.set_is_dimensional( value );
    };

/// @brief Creates a writer object for TERRA-NG simulation output
///
/// Depending on initialisation can handle different output backends using external polymorphism
class OutputWriter
{
  private:
    // Abstract interface
    struct OutputConcept
    {
        virtual ~OutputConcept() = default;

        virtual void add( const OutputFieldType& field, OutputTypeFloat output_type ) = 0;
        virtual void write( int timestep )                                            = 0;
        virtual void set_pad_width( int width )                                       = 0;
        virtual void set_is_dimensional( bool value )                                 = 0;
        virtual void print_writer_info( std::ostream& os ) const                      = 0;
    };

    // Generic adapter
    template < typename Writer >
    struct OutputModel final : OutputConcept
    {
        static_assert(
            OutputBackend< Writer >,
            "Output backend must provide write(int, OutputTypeFloat), set_is_dimensional(bool) and add() for at least one "
            "OutputFieldType alternative." );

        template < typename... Args >
        explicit OutputModel( Args&&... args )
        : writer_( std::forward< Args >( args )... )
        {}

        // Register a field for writing step
        // Checks supported overloads
        void add( const OutputFieldType& field, OutputTypeFloat output_type ) override
        {
            std::visit(
                [this, output_type]( const auto& data ) {
                    using Data = std::decay_t< decltype( data ) >;

                    if constexpr ( SupportsField< Writer, Data > )
                    {
                        writer_.add( data, output_type );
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

        void set_pad_width( int width ) override
        {
            if constexpr ( requires( Writer& writer, int w ) { writer.set_pad_width( w ); } )
            {
                writer_.set_pad_width( width );
            }
        }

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
    template < typename Writer >
        requires( !std::same_as< std::remove_cvref_t< Writer >, OutputWriter > )
    explicit OutputWriter( Writer&& writer )
    : impl_( std::make_unique< OutputModel< std::remove_cvref_t< Writer > > >( std::forward< Writer >( writer ) ) )
    {}

    // Construct the backend in place
    // All arguments after the tag are forwarded to the constructor of the backend
    template < typename Writer, typename... Args >
    explicit OutputWriter( std::in_place_type_t< Writer >, Args&&... args )
    : impl_( std::make_unique< OutputModel< Writer > >( std::forward< Args >( args )... ) )
    {}

    // Move-only semantics
    OutputWriter( const OutputWriter& )            = delete;
    OutputWriter& operator=( const OutputWriter& ) = delete;

    OutputWriter( OutputWriter&& ) noexcept            = default;
    OutputWriter& operator=( OutputWriter&& ) noexcept = default;

    ///
    // Public API
    ///

    /// @brief Adds a new scalar or vector-valued data grid to be written out.
    ///
    /// Does not write any data to file yet - call write() for writing the next time step.
    template < OutputField Data >
    void add( const Data& data, const OutputTypeFloat output_type = OutputTypeFloat::Float32 )
    {
        impl().add( OutputFieldType{ std::in_place_type< std::remove_cvref_t< Data > >, data }, output_type );
    }

    /// @brief Writes a "time step".
    ///
    /// Will write one time step with the current counter.
    ///
    /// The first write() call after construction will also write the mesh data as well as checkpoint metadata.
    ///
    /// Exact behaviour depeends one the chosen output backend. Note that:
    ///     - data might be copied to the host
    ///     - temporary host memory might get allocated
    void write( int timestep ) { impl().write( timestep ); }

    /// @brief Set the write counter and according zero-padding width manually.
    ///
    /// This will only affect the step number attached to the file names. The geometry is still written once during the
    /// first write() call.
    void set_pad_width( int width ) { impl().set_pad_width( width ); }

    /// @brief Sets metadata flag whether output is dimensional or not
    void set_is_dimensional( bool value ) { impl().set_is_dimensional( value ); }

    friend std::ostream& operator<<( std::ostream& os, const OutputWriter& writer )
    {
        writer.impl().print_writer_info( os );
        return os;
    }
};

} // namespace terra::io