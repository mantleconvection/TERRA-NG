#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

#include "util/init.hpp"
#include "util/cli11_wrapper.hpp"
#include "util/cli11_helper.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "fe/wedge/linearforms/shell/sph_test.hpp"

// Default settings, used unless overridden by TOML or command-line options.
// The idea is taken from /TERRA-NG/apps/benchmarks/physics/benchmark_convection_shell_isovisc_ns_ns.cpp, line 702
struct Parameters
{
    int lateral_level = 5;
    int radial_level = 4;

    int degree_min = 0;
    int degree_max = 10;

    double error_threshold = 1e-11;
};

int main( int argc, char** argv )
{
    terra::util::terra_initialize( &argc, &argv );

    Parameters prm;
    std::string output_config;

    CLI::App app{
        "Spherical-harmonic comparison at mesh nodes"
    };

    // Enable reading a configuration file through --config.
    app.set_config( "--config" );

    using terra::util::add_option_with_default;

    // Register settings and connect them to the Parameters fields.
    add_option_with_default(
        app, "--lateral-level", prm.lateral_level,
        "Lateral mesh refinement level." )
        ->check( CLI::NonNegativeNumber );

    add_option_with_default(
        app, "--radial-level", prm.radial_level,
        "Radial mesh refinement level." )
        ->check( CLI::NonNegativeNumber );

    add_option_with_default(
        app, "--degree-min", prm.degree_min,
        "First degree to test, inclusive." )
        ->check( CLI::Range( 0, 120 ) );

    add_option_with_default(
        app, "--degree-max", prm.degree_max,
        "Last degree to test, inclusive." )
        ->check( CLI::Range( 0, 120 ) );

    add_option_with_default(
        app, "--error-threshold", prm.error_threshold,
        "Absolute threshold for BOTH RMS and maximum error." ); // A description shown in --help

    // This controls file generation; it is not a setting in the TOML file.
    app.add_option(
        "--write-config-and-exit", // e.g. ./sph_test_driver --write-config-and-exit my_config.toml
        output_config,             // String receiving the file path.
        "Write the current settings to a TOML file and exit." )
        ->configurable( false );  // Can't be configured through the TOML-file.

    // Read arguments and any requested configuration file.
    //
    // app — contains the options you registered with add_option().
    // argc — the number of command-line arguments, including the program’s name.
    // argv — the array of argument strings.
    CLI11_PARSE( app, argc, argv );

    // Check relationships that individual option checks cannot enforce.
    if ( prm.degree_min > prm.degree_max )
    {
        std::cerr << "degree-min must not exceed degree-max.\n";
        return 1;
    }

    if ( prm.error_threshold <= 0.0 )
    {
        std::cerr
            << "error-threshold must be positive.\n";
        return 1;
    }

    if ( !output_config.empty() ) // Check whether a filename was supplied
    {
        std::ofstream file( output_config );

        if ( !file ) // Check whether opening succeeded
        {
            std::cerr << "Cannot open config file: "
                      << output_config << '\n';
            return 1;
        }

        file << "# Spherical harmonic verification test\n"
        "# For each degree from degree-min to degree-max, this test checks\n"
        "# all orders from -l to +l. It compares TERRA-NG's values at mesh\n"
        "# nodes with a reference calculated using the C++ standard library's\n"
        "# std::sph_legendre function\n\n";

        // Take the settings registered in app (both default and specified) and write them into a toml-file.
        file << "# NOTE: Please keep in mind this rule of thumb when selecting a maximum degree\n"
        "# for a given lateral level:\n"
        "#     7680 / 2^(lateral-level) <= 22600 / (degree-max + 1)\n"
        "\n";
        
        file << app.config_to_str( true, true );
        file.close();

        if ( !file )
        {
            std::cerr << "Failed to write config file.\n";
            return 1;
        }

        return 0;
    }

    // Create the mesh once for the entire degree range.
    const auto domain =
        terra::grid::shell::DistributedDomain::
            create_uniform_single_subdomain_per_diamond(
                prm.lateral_level,
                prm.radial_level,
                1.22,
                2.22 );

    // Create the unit-sphere coordinates of the mesh nodes and stores the returned array            
    const auto coords_shell =
        terra::grid::shell::
            subdomain_unit_sphere_single_shell_coords< double >(
                domain );

    int tested = 0;
    int failed = 0;

    // Test every requested degree and all of its orders.
    for ( int l = prm.degree_min; l <= prm.degree_max; ++l )
    {
        for ( int m = -l; m <= l; ++m )
        {
            const bool passed =
                terra::fe::wedge::linearforms::shell::
                    compare_spherical_harmonics_at_nodes(
                        coords_shell,
                        l,
                        m,
                        prm.error_threshold );

            ++tested;

            if ( !passed )
                ++failed;
        }
    }

    std::cout << "Modes tested: " << tested
              << ", failed: " << failed << '\n';

    return failed == 0 ? 0 : 1;
}