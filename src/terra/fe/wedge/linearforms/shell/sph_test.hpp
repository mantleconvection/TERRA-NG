#pragma once

#include "shell/spherical_harmonics.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <cstddef>
#include <iostream>
#include <stdexcept>



namespace terra::fe::wedge::linearforms::shell {


inline double sph_test_for_terra( // inline used not to cause a multiple-definition error
    int degree_l,
    int order_m,
    double x,
    double y,
    double z )
{
    
    const int k = std::abs( order_m ); //because TERRA-NG's convention uses negative order for the cosine

    const double pi = std::numbers::pi;

    // C++ library takes colatitude and longitude. Need to convert from the Cartesian coordinates
    const double theta = std::atan2( std::hypot( x, y ), z );

    double phi = std::atan2( y, x ); // do this in order for phi to lie within [0;2pi). Initial answer lies withtin [-pi,+pi]
    if ( phi < 0.0 )
        phi += 2.0 * pi;

    // Normalized associated Legendre function, including its phase.
    const double legendre_part = std::sph_legendre( degree_l, k, theta ); // Doesn't include longtitudal dependance 

    // TERRA-NG uses positive order for sine, otherwise cosine.
    // Use a nonnegative order when calling C++'s sph_legendre.
    const double longtitude_part =
        order_m > 0
            ? std::sin( k * phi )
            : std::cos( k * phi ); // if order is positive, use sine, otherwise - cosine

    // Remove the Condon–Shortley phase.
    const double phase = ( k % 2 == 0 ) ? 1.0 : -1.0; //  \f$ (-1)^m \f$.. Example: if k is even, then multiply by 1. Otherwise by -1 to remove the phase

    // Convert to TERRA-NG's real, 4*pi-normalized basis.
    const double scale =
        std::sqrt( ( k == 0 ? 4.0 : 8.0 ) * pi ); // N_TERRA / N_BOOST = {sqrt(2-delta(0,k))*sqrt((2l+1)*(l-k)!/(l+k)!)} / {sqrt((2l+1)/4pi)*(l-k)!/(l+k)!)} =
// = sqrt((2-delta(0,k)*4pi)), i.e. if k = 0, scale = 4pi, otherwise scale = 8pi
    return phase * scale * legendre_part * longtitude_part;
}

// Compare TERRA-NG and standard-library harmonics at mesh nodes.
// Re-use most of the spherical_harmonics_coefficients_grid() located at /TERRA-NG/src/terra/shell/spherical_harmonics.hpp from line 305
template < typename ScalarT >
inline bool compare_spherical_harmonics_at_nodes(
    const grid::Grid3DDataVec< ScalarT, 3 >& coords_shell,
    int degree_l,
    int order_m,
    double threshold )
{
    if ( degree_l < 0 ||
         order_m < -degree_l ||
         order_m > degree_l )
    {
        throw std::invalid_argument(
            "Require l >= 0 and -l <= m <= l." );
    }

    // TERRA-NG's spherical-harmonic values at mesh nodes.
    const auto terra_nodal_values =
        terra::shell::spherical_harmonics_coefficients_grid< double >(
            degree_l, order_m, coords_shell );

    // CPU-accessible coordinates of the unit-sphere mesh nodes.
    auto unit_sphere_coords_host =
        Kokkos::create_mirror_view(
            Kokkos::HostSpace{}, coords_shell );

    Kokkos::deep_copy( unit_sphere_coords_host, coords_shell );

    // CPU-accessible copy of TERRA-NG's nodal harmonic values.
    auto terra_nodal_values_host =
        Kokkos::create_mirror_view(
            Kokkos::HostSpace{}, terra_nodal_values );

    Kokkos::deep_copy( terra_nodal_values_host, terra_nodal_values );

    double max_abs_error = 0.0;
    double squared_error_sum = 0.0;
    std::size_t sample_count = 0;

    // Loop over subdomains and their nodes
    for ( int sd = 0; sd < coords_shell.extent( 0 ); ++sd )
    {
        for ( int i = 0; i < coords_shell.extent( 1 ); ++i )
        {
            for ( int j = 0; j < coords_shell.extent( 2 ); ++j )
            {
                const double terra_value =
                    terra_nodal_values_host( sd, i, j );

                const double standard_value =
                    sph_test_for_terra(
                        degree_l,
                        order_m,
                        unit_sphere_coords_host( sd, i, j, 0 ),
                        unit_sphere_coords_host( sd, i, j, 1 ),
                        unit_sphere_coords_host( sd, i, j, 2 ) );

                const double error =
                    terra_value - standard_value;

                max_abs_error = std::max(
                    max_abs_error, std::abs( error ) );

                squared_error_sum += error * error;
                ++sample_count;
            }
        }
    }

    if ( sample_count > 0 )
    {
        const double rms_error = std::sqrt(
            squared_error_sum /
            static_cast< double >( sample_count ) );

        std::cout << "Local nodal SH comparison: l=" << degree_l
                  << ", m=" << order_m
                  << ", samples=" << sample_count
                  << ", max absolute error=" << max_abs_error
                  << ", RMS error=" << rms_error
                  << '\n';

        const bool passed =
            rms_error <= threshold &&
            max_abs_error <= threshold;

        std::cout << "SH comparison: "
                  << ( passed ? "PASSED" : "FAILED" )
                  << " (RMS and maximum threshold: "
                  << threshold << ")\n";

        return passed;
    }

    // An empty comparison should not count as a successful test.
    return false;
}

}// namespace terra::fe::wedge::linearforms::shell

