#pragma once

#include "util/s20_config.hpp"
#include "linalg/diagonally_scaled_operator.hpp"
#include "linalg/operator.hpp"
#include "power_iteration.hpp"
#include "solver.hpp"

#include <cmath>
#include <cstdlib>
#include "util/logging.hpp"
#include <functional>
#include <optional>

namespace terra::linalg::solvers {

/*! @brief Chebyshev accelerated Jacobi iterative solver for linear systems.
   
    Computes (given an order \f$p \geq 1, \ p \in \mathbb{N}\f$)
    \f[
      x^{k+1} = x^k + \alpha_k \, D^{-1}(b - A x^k) + \beta_k \, d^k, \quad
      d^0 = 0
    \f]
    for \f$k = 0\f$ up to \f$k+1 = p\f$, where \f$D = \mathrm{diag}(A)\f$, and the coefficients \f$ \alpha_k \f$ and
    \f$ \beta_k \f$ are computed recursively from
    \f[
      \begin{aligned}
      \rho_0 &= \frac{\delta}{\theta}, \quad \\
      \rho_{k+1} &= (2(\theta/\delta) - \rho_k)^{-1}, \quad  \\
      \alpha_0 &= \theta^{-1}, \\
      \alpha_k &= \frac{2 \, \rho_{k+1}}{\delta}, \quad  \\
      \beta_0 &= 0, \\
      \beta_k &= \rho_{k+1} \rho_k, \\
      d_0 &= 0, \\
      d_k &= x^{k+1} - x^{k} = \alpha_k D^{-1}(b - A x^k) + \beta_k d_{k-1}
      \end{aligned}
    \f]
    with \f$ \theta = (\lambda_{\max} + \lambda_{\min})/2 \f$ and \f$ \delta = (\lambda_{\max} - \lambda_{\min})/2\f$ ,
    and \f$ \lambda_{\min}, \lambda_{\max} \f$ the eigenvalue bounds of \f$ D^{-1}A \f$.
   
    The max eigenvalue \f$\lambda_{\max}\f$ is estimated before the first solve (or if requested via
    `refresh_max_eigenvalue_estimate_in_next_solve()`) applying a specified number of power iterations. A safety margin
    is added to hopefully ensure that the estimate is not too far off. The minimum eigenvalue is the obtained by scaling
    the maximum eigenvalue.
   
    Each iteration executes \f$p\f$ matrix-vector products (plus some vector-vector operations).
    Setting the order \f$p = 1\f$ recovers the standard weighted Jacobi relaxation.
    If unsure, try low-order settings with \f$p = 2\f$ or \f$p = 3\f$.
   
    The number of iterations repeats the entire process. For instance, setting the iterations \f$\text{it} = 10\f$ will
    perform \f$\text{it} \times p\f$ updates.
   
    Satisfies the SolverLike concept (see solver.hpp).
   
    @tparam OperatorT Operator type (must satisfy OperatorLike).
*/
template < OperatorLike OperatorT >
class Chebyshev
{
  public:
    /// @brief Operator type to be solved.
    using OperatorType = OperatorT;
    /// @brief Solution vector type.
    using SolutionVectorType = SrcOf< OperatorType >;
    /// @brief Right-hand side vector type.
    using RHSVectorType = DstOf< OperatorType >;

    /// @brief Scalar type for computations.
    using ScalarType = SolutionVectorType::ScalarType;

    /// @brief Construct a Chebyshev accelerated Jacobi solver.
    /// @param order Chebyshev order \f$p >= 1\f$. Equivalent to weighted Jacobi for \f$p = 1\f$.
    /// @param inverse_diagonal Inverse of the diagonal of the operator (D^-1).
    /// @param tmps Temporary vectors for workspace. We need 2 here.
    /// @param iterations Number of Chebyshev iterations to perform.
    /// @param max_ev_power_iterations Number of power iterations executed to estimate the max eigenvalue of ((D^-1)A).
    ///                                An additional safety margin is added internally during the setup of the Chebyshev
    ///                                solver.
    Chebyshev(
        const int                                order,
        const SolutionVectorType&                inverse_diagonal,
        const std::vector< SolutionVectorType >& tmps,
        const int                                iterations              = 1,
        const int                                max_ev_power_iterations = 50 )
    : order_( order )
    , inverse_diagonal_( inverse_diagonal )
    , iterations_( iterations )
    , tmps_( tmps )
    , max_ev_power_iterations_( max_ev_power_iterations )
    , need_max_ev_estimation_( true )
    {
        if ( order_ < 1 )
        {
            Kokkos::abort( "Chebyshev order must be at least 1." );
        }

        if ( tmps_.size() < 2 )
        {
            Kokkos::abort( "Chebyshev requires at least 2 tmp vectors." );
        }
    }

    /// @brief Solve the linear system using the Chebyshev iteration.
    /// Applies the update rule for the specified number of iterations.
    /// @param A Operator (matrix).
    /// @param x Solution vector (output).
    /// @param b Right-hand side vector (input).
    void solve_impl( OperatorType& A, SolutionVectorType& x, const RHSVectorType& b )
    {
        if ( need_max_ev_estimation_ )
        {
            estimate_max_eigenvalues( A );
            need_max_ev_estimation_ = false;
        }

        auto& d = tmps_[0];
        auto& z = tmps_[1];

        // Guard against degenerate eigenvalue estimates (e.g. from near-singular operators).
        if ( !std::isfinite( max_ev_estimate_ ) || max_ev_estimate_ <= ScalarType( 0 ) )
        {
            max_ev_estimate_ = ScalarType( 1 );
        }

        const auto lambda_max = lmax_factor_ * max_ev_estimate_;
        const auto lambda_min = lmin_factor_ * max_ev_estimate_;

        const auto theta = 0.5 * ( lambda_max + lambda_min );
        const auto delta = 0.5 * ( lambda_max - lambda_min );

        const auto sigma = theta / delta;
        auto       rho   = 1.0 / sigma;

        const bool zero_guess = zero_initial_guess_once_ || zero_initial_guess_always_;
        zero_initial_guess_once_ = false;

        for ( int iteration = 0; iteration < iterations_; ++iteration )
        {
            // r = b - A(x);
            // z = M_inv(r);

            // With x == 0 the first operator application is A 0 = 0.
            if ( zero_guess && iteration == 0 )
                assign( z, 0 );
            else
                apply( A, x, z );
            // Fused tail (z holds A*x): z = D^-1(b - A x); d = (1/theta) z; x = x + d.
            // First Chebyshev direction => beta = 0 (old d not read).
            if ( precond_ )
            {
                // (agent T10I) z = P (b - A x) with a general preconditioner (line / nodal block solves)
                precond_res_( z, b ); // z = P (b - A x)
                chebyshev_fused_update( x, d, z, *pc_zero_, *pc_mones_, ScalarType( 1.0 / theta ), ScalarType( 0 ) );
            }
            else
                chebyshev_fused_update( x, d, z, b, inverse_diagonal_, ScalarType( 1.0 / theta ), ScalarType( 0 ) );

            // cheby recurrence

            for ( int i = 2; i <= order_; ++i )
            {
                const auto rho_new = 1.0 / ( 2.0 * sigma - rho );

                const auto beta  = rho_new * rho;
                const auto alpha = 2.0 * rho_new / delta;

                apply( A, x, z );
                // Fused tail (z holds A*x): z = D^-1(b - A x); d = alpha z + beta d; x = x + d.
                if ( precond_ )
                {
                    precond_res_( z, b );
                    chebyshev_fused_update( x, d, z, *pc_zero_, *pc_mones_, ScalarType( alpha ), ScalarType( beta ) );
                }
                else
                    chebyshev_fused_update( x, d, z, b, inverse_diagonal_, ScalarType( alpha ), ScalarType( beta ) );

                rho = rho_new;
            }
        }
    }

    SolutionVectorType& get_inverse_diagonal() { return inverse_diagonal_; }

    void refresh_max_eigenvalue_estimate_in_next_solve() { need_max_ev_estimation_ = true; }

    /// The caller guarantees x == 0 in the next solve call (saves one operator application).
    void set_zero_initial_guess_once() { zero_initial_guess_once_ = true; }
    /// The caller guarantees x == 0 in every solve call (agent K: pre-smoothers of the BFBT K V-cycle).
    void set_zero_initial_guess( const bool on ) { zero_initial_guess_always_ = on; }
    /// Chebyshev interval [lmin, lmax] x power estimate (default [0.1, 1.5]); order / sweeps (agent MF).
    void set_bounds_factors( const double lmin, const double lmax )
    {
        lmin_factor_ = lmin;
        lmax_factor_ = lmax;
    }
    void set_order( const int order ) { order_ = order < 1 ? 1 : order; }
    /// (agent T10I) replace D^-1 by a general preconditioner P (in place on its argument); the power estimate is then of P A.
    /// p(z): z <- P z; pr(z, b): z <- P (b - z) (fused residual); zero / mones: a zero vector and a vector of -1
    /// (the fused Chebyshev update then reproduces z unchanged: -1 * (0 - z)).
    void set_preconditioner(
        std::function< void( SolutionVectorType& ) >                            p,
        std::function< void( SolutionVectorType&, const SolutionVectorType& ) > pr,
        const SolutionVectorType&                                               zero,
        const SolutionVectorType&                                               mones )
    {
        precond_                = std::move( p );
        precond_res_            = std::move( pr );
        pc_zero_                = zero;
        pc_mones_               = mones;
        need_max_ev_estimation_ = true;
    }
    /// (search2 CLEAN-R r6) back to plain D^-1 (power estimate redone in the next solve)
    void clear_preconditioner()
    {
        precond_                = nullptr;
        precond_res_            = nullptr;
        need_max_ev_estimation_ = true;
    }
    void set_iterations( const int it ) { iterations_ = it < 1 ? 1 : it; }

  private:
    void estimate_max_eigenvalues( OperatorType& A )
    {
        if ( precond_ )
        {
            auto& v = tmps_[0];
            auto& w = tmps_[1];
            randomize( v );
            double lam = 0;
            for ( int i = 0; i < max_ev_power_iterations_; ++i )
            {
                const double nv = std::sqrt( double( dot( v, v ) ) );
                if ( !( nv > 0 ) )
                    break;
                lincomb( v, { ScalarType( 1.0 / nv ) }, { v } );
                apply( A, v, w );
                precond_( w );
                lam = std::sqrt( double( dot( w, w ) ) );
                assign( v, w );
            }
            max_ev_estimate_ = ScalarType( lam );
            return;
        }
        DiagonallyScaledOperator< OperatorType > inv_diag_A( A, inverse_diagonal_ );
        max_ev_estimate_ = solvers::power_iteration( inv_diag_A, tmps_[0], tmps_[1], max_ev_power_iterations_ );
        if ( terra::s20_env( "S2_LVDIAG" ) && std::atoi( terra::s20_env( "S2_LVDIAG" ) ) > 0 ) // search2 CLEAN-H m19
            util::logroot << "S2_LVDIAG cheb lmax_est " << double( max_ev_estimate_ ) << " invdiag nonfinite " << has_nan_or_inf( inverse_diagonal_ )
                          << " its " << max_ev_power_iterations_ << std::endl;
    }

    int                               order_;            ///< Order of the Chebyshev smoother.
    SolutionVectorType                inverse_diagonal_; ///< Inverse diagonal vector.
    int                               iterations_;       ///< Number of iterations.
    std::vector< SolutionVectorType > tmps_;             ///< Temporary workspace vectors.
    int        max_ev_power_iterations_;                 ///< Number of power iterations to estimate the max eigenvalue.
    bool       zero_initial_guess_once_ = false;
    bool       zero_initial_guess_always_ = false;
    double     lmin_factor_               = 0.1;
    double     lmax_factor_               = 1.5;
    bool       need_max_ev_estimation_;                  ///< If true, max eigenvalue is estimated in next solve call.
    ScalarType max_ev_estimate_;
    std::function< void( SolutionVectorType& ) > precond_;
    std::function< void( SolutionVectorType&, const SolutionVectorType& ) > precond_res_;
    std::optional< SolutionVectorType > pc_zero_, pc_mones_;                         ///< Estimate of the max eigenvalue of ((D^-1)A).
};

/// @brief Static assertion: Chebyshev satisfies SolverLike concept.
static_assert( SolverLike< Chebyshev< linalg::detail::DummyConcreteOperator > > );

} // namespace terra::linalg::solvers
