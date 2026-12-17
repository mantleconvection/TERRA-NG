#pragma once

#include "util/s20_config.hpp"
#include <cstdlib>
#include <type_traits>
#include <vector>

#include "eigen/eigen_wrapper.hpp"
#include "identity_solver.hpp"
#include "terra/linalg/operator.hpp"
#include "terra/linalg/solvers/iterative_solver_info.hpp"
#include "terra/linalg/solvers/solver.hpp"
#include "terra/linalg/vector.hpp"
#include "util/table.hpp"
#include "util/timer.hpp"

#include <algorithm>
#include <functional>
#include <sstream>
#include <string>

namespace terra::linalg::solvers {

template < typename ScalarType >
struct FGMRESOptions
{
    /// @brief Number of inner iterations before restart (FGMRES(m)).
    int restart = 30;

    /// @brief Relative residual tolerance for convergence.
    ScalarType relative_residual_tolerance = 1e-6;

    /// @brief Absolute residual tolerance for convergence.
    ScalarType absolute_residual_tolerance = 1e-6;

    /// @brief Maximum number of total iterations (across all restarts).
    int max_iterations = 100;
};

/// @brief Flexible GMRES (FGMRES) iterative solver for nonsymmetric linear systems.
///
/// FGMRES allows for varying (flexible) preconditioning at each iteration,
/// making it suitable for use with inexact or variable preconditioners.
///
/// Reference:
/// @code
/// Saad, Y. (1993).
/// A flexible inner-outer preconditioned GMRES algorithm.
/// SIAM Journal on Scientific Computing, 14(2), 461-469.
/// @endcode
///
/// Satisfies the SolverLike concept (see solver.hpp).
/// Supports optional right preconditioning via the flexible framework.
///
/// @tparam OperatorT Operator type (must satisfy OperatorLike).
/// @tparam PreconditionerT Preconditioner type (must satisfy SolverLike, defaults to IdentitySolver).
template < OperatorLike OperatorT, SolverLike PreconditionerT = IdentitySolver< OperatorT > >
class FGMRES
{
  public:
    /// @brief Operator type to be solved.
    using OperatorType = OperatorT;

    /// @brief Solution vector type.
    using SolutionVectorType = SrcOf< OperatorType >;

    /// @brief Right-hand side vector type.
    using RHSVectorType = DstOf< OperatorType >;

    /// @brief Scalar type for computations.
    using ScalarType = typename SolutionVectorType::ScalarType;

    /// @brief Construct an FGMRES solver with a custom preconditioner.
    ///
    /// @param tmp Temporary vectors for workspace. Must contain at least 2*restart + 4 vectors:
    ///            - tmp[0]: residual vector r
    ///            - tmp[1 .. restart+1]: Arnoldi basis vectors V_0..V_restart
    ///            - tmp[restart+2 .. 2*restart+1]: preconditioned directions Z_0..Z_{restart-1}
    ///            - tmp[2*restart+2]: work vector w for A*z
    ///            - tmp[2*restart+3]: accumulator vector for solution update
    /// @param options FGMRES solver parameters (restart, tolerances, max iterations).
    /// @param statistics Shared pointer to statistics table for logging iteration progress (optional).
    /// @param preconditioner Preconditioner solver (defaults to identity).
    FGMRES(
        const std::vector< SolutionVectorType >& tmp,
        const FGMRESOptions< ScalarType >&       options        = {},
        const std::shared_ptr< util::Table >&    statistics     = nullptr,
        const PreconditionerT                    preconditioner = IdentitySolver< OperatorT >() )
    : tag_( "fgmres_solver" )
    , tmp_( tmp )
    , options_( options )
    , statistics_( statistics )
    , preconditioner_( preconditioner )
    , skip_preconditioner_in_case_of_nan_or_infs_( true )
    {}

    /// @brief Set a tag string for statistics output identification.
    /// @param tag Tag string to identify this solver instance in statistics.
    void set_tag( const std::string& tag ) { tag_ = tag; }

    /// @brief Iterations the most recent \ref solve_impl took, across all restarts.
    ///
    /// The count is otherwise only visible in the statistics table, which makes it awkward to compare the cost
    /// of two schemes that differ in what they hand the solver.
    [[nodiscard]] int last_iterations() const { return last_iterations_; }
    [[nodiscard]] bool last_breakdown_stop() const { return last_breakdown_stop_; }

    /// @brief LGMRES-type augmentation (Baker, Jessup, Manteuffel 2005), kept across solves (recycling).
    ///
    /// The correction x_end - x_start of every restart cycle is stored (unit norm) in a ring of storage.size()
    /// vectors. Each cycle starts with the stored corrections (most recent first) as its first search directions
    /// z_j instead of preconditioned Arnoldi vectors: one operator application each, no preconditioner. The ring
    /// survives between solves, so the slow error directions of earlier (time step) solves seed the next solve.
    void set_augmentation( const std::vector< SolutionVectorType >& storage )
    {
        aug_       = storage;
        aug_count_ = 0;
        aug_next_  = 0;
    }

    /// search2 CLEAN-S s14: fixed outer augmentation. Every restart cycle starts with the columns z_j = Z_j (no
    /// preconditioner) and w_j = A Z_j taken from kz (precomputed, no operator apply); the restart length grows by
    /// Z.size(), and these columns do not count as iterations. FGMRES minimises the residual over span(Z, z_precond),
    /// so the residual of each cycle is <= the one without Z for the same preconditioned directions. Default off.
    /// mode 2 (strict): the Krylov directions are exactly those of plain FGMRES; the residual of every iteration is
    /// minimised over span(z_0..z_j) + span(Z) by a small dense least-squares problem (m dots per iteration with the
    /// new Arnoldi vector, m^2 dots per cycle), so it is <= plain FGMRES at every iteration of the first cycle.
    void set_fixed_augmentation( const std::vector< SolutionVectorType >* z, const std::vector< SolutionVectorType >* kz,
                                 int mode = 1 )
    {
        fix_z_    = z;
        fix_kz_   = kz;
        fix_mode_ = mode;
    }

    /// @brief Set the number of inner iterations before restart (FGMRES(m)).
    /// @param m Restart parameter (must be at least 1).
    void set_restart( int m ) { options_.restart = std::max( 1, m ); }

    /// search2 CLEAN-X (cx2): row scaling S (pointwise): FGMRES minimises || S ( b - A x ) || while the stop tests the
    /// plain residual, computed explicitly every `check` iterations (one operator apply). nullptr = off (default).
    void set_row_scale( const SolutionVectorType* s, const SolutionVectorType* s_inv, const int check )
    {
        row_scale_     = s;
        row_scale_inv_ = s_inv;
        plain_check_ = std::max( 1, check );
    }

    /// search2 CLEAN-X (cx4): harmonic Ritz diagnostics. At the end of every restart cycle (and at inner iteration
    /// `at` > 0) the n harmonic Ritz pairs of the preconditioned operator with the smallest |theta| are computed from
    /// the unrotated Hessenberg matrix; cb gets Z y (solution space) with a label, and the plain residual after the
    /// cycle (label starting with 'r'). Empty function = off (default).
    void set_ritz_callback( std::function< void( const SolutionVectorType&, const std::string& ) > cb, const int n, const int at )
    {
        ritz_cb_ = std::move( cb );
        ritz_n_  = n;
        ritz_at_ = at;
    }

    /// @brief Diagnostics: called after every iteration with the current iterate x_k (formed explicitly in the
    /// spare accumulator slot) and the relative residual estimate. Empty function = off.
    void set_iterate_callback( std::function< void( int, const SolutionVectorType&, double ) > cb )
    {
        iterate_callback_ = std::move( cb );
    }

    /// search2 CLEAN-H m20 (fallback): pred( it, rel_res ) is called after every iteration; when it returns true the
    /// cycle ends early (solution update + true residual as at a restart), hook() is called once (e.g. to swap the
    /// preconditioner) and FGMRES restarts from the current iterate. Empty pred = off.
    void set_switch( std::function< bool( int, double ) > pred, std::function< void() > hook )
    {
        switch_pred_ = std::move( pred );
        switch_hook_ = std::move( hook );
    }

    /// @brief Change the stopping criteria of subsequent solves.
    void set_stopping_criteria(
        const ScalarType relative_residual_tolerance,
        const ScalarType absolute_residual_tolerance,
        const int        max_iterations )
    {
        options_.relative_residual_tolerance = relative_residual_tolerance;
        options_.absolute_residual_tolerance = absolute_residual_tolerance;
        options_.max_iterations              = std::max( 1, max_iterations );
    }

    /// @brief Solve the linear system \f$ Ax = b \f$ using flexible GMRES with restarts.
    ///
    /// Uses right preconditioning: solves \f$ A M^{-1} y = b \f$ where \f$ x = M^{-1} y \f$.
    /// The preconditioner M can vary at each iteration (flexibility).
    ///
    /// The method builds an Arnoldi basis via modified Gram-Schmidt orthogonalization,
    /// applies Givens rotations to minimize the least-squares residual in the Krylov subspace,
    /// and updates the solution. If convergence is not achieved within the restart window,
    /// the process restarts with the updated solution until max_iterations is reached or
    /// convergence criteria are satisfied.
    ///
    /// @param A Operator (matrix) to solve with.
    /// @param x Solution vector (input: initial guess, output: final solution).
    /// @param b Right-hand side vector (input).
    void solve_impl( OperatorType& A, SolutionVectorType& x, const RHSVectorType& b )
    {
        util::Timer timer_fgmres_solve( "fgmres_solve" );

        // Compute initial residual r = b - A*x
        auto& r = tmp_[0];
        {
            util::Timer t_mv( "fgmres_matvec" );
            apply( A, x, r );
        }
        lincomb( r, { 1.0, -1.0 }, { b, r } );

        const ScalarType plain0 = std::sqrt( dot( r, r ) );
        if ( row_scale_ )
            scale_in_place( r, *row_scale_ );
        ScalarType       beta0            = std::sqrt( dot( r, r ) );
        const ScalarType initial_residual = beta0;
        bool             plain_done       = false;

        if ( statistics_ )
        {
            statistics_->add_row(
                { { "tag", tag_ }, { "iteration", 0 }, { "relative_residual", 1.0 }, { "absolute_residual", beta0 } } );
        }

        if ( beta0 <= options_.absolute_residual_tolerance )
        {
            return;
        }

        // Validate workspace size.
        // Required: 1 (r) + (m+1) (V) + m (Z) + 1 (w) + 1 (acc) = 2m + 4
        const int nTmp   = static_cast< int >( tmp_.size() );
        const int nfix0  = ( fix_z_ && fix_kz_ ) ? static_cast< int >( std::min( fix_z_->size(), fix_kz_->size() ) ) : 0;
        const int nfix   = fix_mode_ == 1 ? nfix0 : 0;           // mode 1: leading columns
        const int naug   = fix_mode_ == 2 ? nfix0 : 0;           // mode 2: strict least-squares augmentation
        const int ndef   = fix_mode_ == 3 ? nfix0 : 0;           // mode 3: deflated (GCRO-type) augmentation
        const int m_req  = options_.restart + nfix;
        const int needed = 2 * m_req + 4;
        if ( nTmp < needed )
        {
            std::cerr << "FGMRES: insufficient tmp vectors. Provided " << nTmp
                      << ", required at least (2*restart + 4) = " << needed << " for restart m = " << m_req
                      << std::endl;
            Kokkos::abort( "FGMRES: insufficient tmp vectors" );
        }

        // Workspace layout offsets:
        const int offV   = 1;                    // V_0 .. V_m stored in tmp[1 .. m+1]
        const int offZ   = offV + ( m_req + 1 ); // Z_0 .. Z_{m-1} stored in tmp[offV + m+1 .. offV + 2m]
        const int idxW   = offZ + m_req;         // w = A*z_j
        [[maybe_unused]] const int idxAcc = idxW + 1; // accumulator slot (unused: fused update writes x directly)

        // Allocate small dense arrays for Hessenberg matrix and Givens rotations.
        Eigen::Matrix< ScalarType, Eigen::Dynamic, Eigen::Dynamic > H( m_req + 1, m_req );
        Eigen::Matrix< ScalarType, Eigen::Dynamic, 1 >              g( m_req + 1 );
        std::vector< ScalarType >                                   cs( m_req + 1, 0 ), sn( m_req + 1, 0 );
        Eigen::Matrix< ScalarType, Eigen::Dynamic, Eigen::Dynamic > H0( m_req + 1, m_req ); // cx4: unrotated copy
        // s14 mode 2: KZs = S K Z (row scale) in spare tmp slots, B = V^T KZs, Gk = KZs^T KZs, aug LS solution
        const int       offKZ = 2 * m_req + 4;
        Eigen::MatrixXd Baug  = Eigen::MatrixXd::Zero( m_req + 1, std::max( 1, naug ) );
        Eigen::MatrixXd Gk    = Eigen::MatrixXd::Zero( std::max( 1, naug ), std::max( 1, naug ) );
        Eigen::VectorXd ysol, csol; // last augmented LS solution (y: Krylov part, c: Z part)
        bool            aug_valid = false;
        // s14 mode 3: Q = S K Z C orthonormal (tmp offKZ..), r0 and every w are projected off range(Q);
        // E(:, j) = Q^T w_j, a = Q^T r0; x += Z C (a - E y) at the end of the cycle. Residual = the Givens one.
        Eigen::MatrixXd Cdef = Eigen::MatrixXd::Zero( std::max( 1, ndef ), std::max( 1, ndef ) );
        Eigen::MatrixXd Edef = Eigen::MatrixXd::Zero( std::max( 1, ndef ), m_req );
        Eigen::VectorXd adef = Eigen::VectorXd::Zero( std::max( 1, ndef ) );
        int             qdef = 0; // number of Q columns kept
        auto def_project = [&]( SolutionVectorType& v, double* coef ) {
            for ( int i = 0; i < qdef; ++i )
                coef[i] = double( dot( tmp_[offKZ + i], v ) );
            for ( int i = 0; i < qdef; ++i )
                lincomb( v, { 1.0, ScalarType( -coef[i] ) }, { v, tmp_[offKZ + i] } );
        };
        auto def_xadd = [&]( SolutionVectorType& xx, const Eigen::VectorXd& yy, const int nk ) {
            Eigen::VectorXd c = adef.head( qdef );
            if ( nk > 0 )
                c -= Edef.topLeftCorner( qdef, nk ) * yy.head( nk );
            const Eigen::VectorXd cz = Cdef.leftCols( qdef ) * c;
            for ( int i = 0; i < ndef; ++i )
                lincomb( xx, { 1.0, ScalarType( cz( i ) ) }, { xx, ( *fix_z_ )[i] } );
        };
        if ( ndef > 0 && nTmp < offKZ + ndef )
            Kokkos::abort( "FGMRES: s14 mode 3 needs ndef spare tmp vectors" );
        if ( naug > 0 && nTmp < offKZ + naug )
            Kokkos::abort( "FGMRES: s14 mode 2 needs naug spare tmp vectors" );
        auto aug_dots = [&]( const SolutionVectorType& v, const int row ) {
            for ( int i = 0; i < naug; ++i )
                Baug( row, i ) = double( dot( tmp_[offKZ + i], v ) );
        };
        // min over [y;c] of || beta e1 - H0 y - B c ||^2 + c^T (Gk - B^T B) c, columns 0..j
        auto aug_solve = [&]( const int j, const ScalarType beta ) -> double {
            const int       nr = j + 2, nk = j + 1;
            Eigen::MatrixXd Bj = Baug.topRows( nr );
            Eigen::MatrixXd Sc = Gk - Bj.transpose() * Bj;
            Sc                 = 0.5 * ( Sc + Sc.transpose() );
            Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( Sc );
            Eigen::VectorXd ev = es.eigenvalues().cwiseMax( 0.0 );
            Eigen::MatrixXd L  = ev.cwiseSqrt().asDiagonal() * es.eigenvectors().transpose(); // L^T L = Sc
            Eigen::MatrixXd M  = Eigen::MatrixXd::Zero( nr + naug, nk + naug );
            M.topLeftCorner( nr, nk ) = H0.topLeftCorner( nr, nk ).template cast< double >();
            M.topRightCorner( nr, naug ) = Bj;
            M.bottomRightCorner( naug, naug ) = L;
            Eigen::VectorXd rhs = Eigen::VectorXd::Zero( nr + naug );
            rhs( 0 )            = double( beta );
            Eigen::ColPivHouseholderQR< Eigen::MatrixXd > qr( M );
            const Eigen::VectorXd sol = qr.solve( rhs );
            ysol      = sol.head( nk );
            csol      = sol.tail( naug );
            aug_valid = true;
            return ( rhs - M * sol ).norm();
        };
        // cx5 (S2_RITZ_AUG k): GMRES-E: the k harmonic Ritz vectors Z y with the smallest |theta| of every cycle become
        // the first (unpreconditioned) search directions of the next cycle (stored in the augmentation ring).
        static const int ritz_aug = [] { const char* e = terra::s20_env( "S2_RITZ_AUG" ); return e ? std::atoi( e ) : 0; }();
        const int        ritz_store = std::min( ritz_aug, static_cast< int >( aug_.size() ) );
        if ( ritz_aug > 0 && ritz_store < ritz_aug )
            util::logroot << "FGMRES: S2_RITZ_AUG " << ritz_aug << " but only " << aug_.size() << " augmentation vectors" << std::endl;
        auto ritz_report = [&]( const int m, const int its, const bool store ) {
            if ( ( !ritz_cb_ && !store ) || m < 4 )
                return;
            using MatD          = Eigen::MatrixXd;
            const MatD    Hm    = H0.topLeftCorner( m, m ).template cast< double >();
            const double  hm    = double( H0( m, m - 1 ) );
            Eigen::VectorXd em  = Eigen::VectorXd::Zero( m );
            em( m - 1 )         = 1;
            const Eigen::VectorXd fv = Hm.transpose().fullPivLu().solve( em );
            MatD                  Gm = Hm;
            Gm.col( m - 1 ) += hm * hm * fv;
            Eigen::EigenSolver< MatD > es( Gm );
            const auto                 ev = es.eigenvalues();
            const auto                 EV = es.eigenvectors();
            std::vector< int >         idx( m );
            for ( int i = 0; i < m; ++i )
                idx[i] = i;
            std::sort( idx.begin(), idx.end(), [&]( int a, int c ) { return std::abs( ev( a ) ) < std::abs( ev( c ) ); } );
            if ( store )
            {
                int ns = 0;
                for ( int q = 0; q < m && ns < ritz_store; ++q )
                {
                    const int k = idx[q];
                    if ( ev( k ).imag() < 0 )
                        continue;
                    for ( int part = 0; part < ( ev( k ).imag() != 0 ? 2 : 1 ) && ns < ritz_store; ++part )
                    {
                        const Eigen::VectorXd y = part == 0 ? Eigen::VectorXd( EV.col( k ).real() ) : Eigen::VectorXd( EV.col( k ).imag() );
                        auto&                 d = aug_[ns];
                        assign( d, 0 );
                        for ( int i = 0; i < m; ++i )
                            lincomb( d, { 1.0, y( i ) }, { d, tmp_[offZ + i] } );
                        const ScalarType nd = std::sqrt( dot( d, d ) );
                        if ( !( nd > 0 ) || !std::isfinite( nd ) )
                            continue;
                        lincomb( d, { 1.0 / nd }, { d } );
                        ++ns;
                    }
                }
                aug_count_ = ns;
                aug_next_  = ns % std::max( 1, static_cast< int >( aug_.size() ) );
                util::logroot << "[ritz-aug] it " << its << ": " << ns << " Ritz vectors, smallest |theta| " << std::abs( ev( idx[0] ) )
                              << ", " << ritz_store << "th " << std::abs( ev( idx[std::min( m - 1, ritz_store - 1 )] ) ) << std::endl;
            }
            if ( !ritz_cb_ )
                return;
            {
                std::ostringstream os;
                os << "[ritz] it " << its << " m " << m << " smallest |theta|:";
                for ( int i = 0; i < std::min( m, 10 ); ++i )
                    { os << " " << ev( idx[i] ).real(); if ( ev( idx[i] ).imag() != 0 ) os << "%" << ev( idx[i] ).imag() << "i"; }
                os << " | largest " << std::abs( ev( idx[m - 1] ) );
                util::logroot << os.str() << std::endl;
            }
            int shown = 0;
            for ( int q = 0; q < m && shown < ritz_n_; ++q )
            {
                const int k = idx[q];
                if ( ev( k ).imag() < 0 )
                    continue;
                Eigen::VectorXd y = EV.col( k ).real();
                if ( y.norm() == 0 )
                    y = EV.col( k ).imag();
                y /= y.norm();
                auto& xk = tmp_[idxAcc];
                assign( xk, 0 );
                for ( int i = 0; i < m; ++i )
                    lincomb( xk, { 1.0, y( i ) }, { xk, tmp_[offZ + i] } );
                std::ostringstream os;
                os << "it" << its << " ritz" << shown << " theta " << ev( k ).real() << ( ev( k ).imag() != 0 ? "+i" : "" )
                   << ( ev( k ).imag() != 0 ? std::to_string( ev( k ).imag() ) : "" );
                ritz_cb_( xk, os.str() );
                ++shown;
            }
        };

        int total_iters = 0;
        int bd_consec   = 0; // consecutive restart cycles ended by a breakdown / stagnation (s10 guard)
        last_breakdown_stop_ = false;

        // Outer restart loop
        while ( total_iters < options_.max_iterations )
        {
            bool             cycle_bd    = false;
            if ( ndef > 0 )
            {
                // Q = KZs C, C = U L^-1/2 from KZs^T KZs (rank-revealing), r -= Q Q^T r, beta0 = |r|
                for ( int i = 0; i < ndef; ++i )
                {
                    assign( tmp_[offKZ + i], ( *fix_kz_ )[i] );
                    if ( row_scale_ )
                        scale_in_place( tmp_[offKZ + i], *row_scale_ );
                }
                Eigen::MatrixXd Gq( ndef, ndef );
                for ( int i = 0; i < ndef; ++i )
                    for ( int k = 0; k <= i; ++k )
                        Gq( i, k ) = Gq( k, i ) = double( dot( tmp_[offKZ + i], tmp_[offKZ + k] ) );
                Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( Gq );
                const Eigen::VectorXd ev = es.eigenvalues();
                qdef                     = 0;
                for ( int k = ndef - 1; k >= 0; --k )
                    if ( ev( k ) > 1e-12 * ev( ndef - 1 ) )
                        Cdef.col( qdef++ ) = es.eigenvectors().col( k ) / std::sqrt( ev( k ) );
                // in-place Q = KZs C needs a copy: build into the slots from a temporary combination via V slots
                for ( int k = 0; k < qdef; ++k )
                {
                    auto& t = tmp_[offV + 1 + k]; // V_1.. are free at cycle start
                    assign( t, 0 );
                    for ( int i = 0; i < ndef; ++i )
                        lincomb( t, { 1.0, ScalarType( Cdef( i, k ) ) }, { t, tmp_[offKZ + i] } );
                }
                for ( int k = 0; k < qdef; ++k )
                    assign( tmp_[offKZ + k], tmp_[offV + 1 + k] );
                Edef.setZero();
                adef.setZero();
                def_project( r, adef.data() );
                beta0 = std::sqrt( dot( r, r ) );
            }
            const ScalarType beta_cycle0 = beta0;
            // Initialize Arnoldi: V_0 = r / ||r||
            auto& V0 = tmp_[offV + 0];
            lincomb( V0, { 1.0 / beta0 }, { r } );

            // Reset dense workspace for this restart cycle
            H.setZero();
            H0.setZero();
            g.setZero();
            std::fill( cs.begin(), cs.end(), ScalarType( 0 ) );
            std::fill( sn.begin(), sn.end(), ScalarType( 0 ) );
            g( 0 ) = beta0;
            aug_valid = false;
            if ( naug > 0 )
            {
                for ( int i = 0; i < naug; ++i )
                {
                    assign( tmp_[offKZ + i], ( *fix_kz_ )[i] );
                    if ( row_scale_ )
                        scale_in_place( tmp_[offKZ + i], *row_scale_ );
                }
                for ( int i = 0; i < naug; ++i )
                    for ( int k = 0; k <= i; ++k )
                        Gk( i, k ) = Gk( k, i ) = double( dot( tmp_[offKZ + i], tmp_[offKZ + k] ) );
                Baug.setZero();
                aug_dots( V0, 0 );
            }

            int inner_its = 0;

            // Inner Arnoldi iteration (build Krylov subspace up to dimension m_req)
            for ( int j = 0; j < m_req && total_iters < options_.max_iterations; ++j, ++total_iters )
            {
                // Apply preconditioner: z_j = M^{-1} v_j
                auto& vj = tmp_[offV + j];
                auto& zj = tmp_[offZ + j];
                const int na = static_cast< int >( aug_.size() );
                const bool fixed_col = j < nfix && j + 1 < m_req;
                if ( fixed_col )
                {
                    assign( zj, ( *fix_z_ )[j] );
                    --total_iters; // s14: no preconditioner apply, not an iteration (the loop increment restores it)
                }
                else if ( j < aug_count_ && j + 1 < m_req )
                {
                    assign( zj, aug_[( aug_next_ - 1 - j + 2 * na ) % na] );
                }
                else
                {
                    assign( zj, 0 );
                    util::Timer t_pc( "fgmres_precondition" );
                    if ( row_scale_ )
                    {
                        // right preconditioner of S K is P S^-1 (P ~ K^-1): z = P ( S^-1 v )
                        assign( tmp_[0], vj );
                        scale_in_place( tmp_[0], *row_scale_inv_ );
                        solve( preconditioner_, A, zj, tmp_[0] );
                    }
                    else
                        solve( preconditioner_, A, zj, vj );
                }

                const bool preconditioner_result_contains_nan_or_inf = has_nan_or_inf( zj );

                if ( skip_preconditioner_in_case_of_nan_or_infs_ && preconditioner_result_contains_nan_or_inf )
                {
                    util::logroot
                        << "FGMRES: The preconditioner appears to have produced a vector that has NaN or Inf entries.\n"
                           "        This may be a result of the preconditioner or of the input provided by FGMRES.\n"
                           "        To at least provide a fix for the first case, we keep the input to the preconditioner\n"
                           "        and write it to the output (equivalent of skipping the preconditioner in this iteration).\n"
                           "        (Details: total_iters = "
                        << total_iters << ", j = " << j << ")" << std::endl;

                    assign( zj, vj );
                }

                // Apply operator: w = A * z_j
                auto& w = tmp_[idxW];
                {
                    util::Timer t_mv( "fgmres_matvec" );
                    if ( fixed_col )
                        assign( w, ( *fix_kz_ )[j] );
                    else
                        apply( A, zj, w );
                }
                if ( row_scale_ )
                    scale_in_place( w, *row_scale_ );
                if ( ndef > 0 )
                {
                    std::vector< double > ec( std::max( 1, qdef ) );
                    def_project( w, ec.data() );
                    for ( int i = 0; i < qdef; ++i )
                        Edef( i, j ) = ec[i];
                }

                ScalarType h_jp1j;
                {
                    util::Timer t_gs( "fgmres_gram_schmidt" );
                    // TERRA_FGMRES_GS=1: fused classical Gram-Schmidt (one multi-dot + one multi-axpy, one
                    // MPI_Allreduce per pass); =2: the same with one reorthogonalisation pass (CGS2).
                    static const int gs_mode = [] {
                        const char* e = terra::s20_env( "TERRA_FGMRES_GS" );
                        return e ? std::atoi( e ) : 0;
                    }();
                    bool fused_done = false;
                    using WVecT     = std::remove_cvref_t< decltype( w ) >;
                    if constexpr ( requires(
                                       WVecT& a, const std::vector< const WVecT* >& v, double* o,
                                       const std::vector< double >& c ) {
                                       a.multi_dot( v, o );
                                       a.multi_axpy( c, v );
                                       a.multi_gs_available();
                                   } )
                    {
                        if ( gs_mode > 0 && w.multi_gs_available() )
                        {
                            std::vector< const WVecT* > vs( j + 1 );
                            for ( int i = 0; i <= j; ++i )
                                vs[i] = &tmp_[offV + i];
                            std::vector< double > hh( j + 1 ), cc( j + 1 );
                            for ( int pass = 0; pass < gs_mode; ++pass )
                            {
                                w.multi_dot( vs, hh.data() );
                                for ( int i = 0; i <= j; ++i )
                                {
                                    H( i, j ) += hh[i];
                                    cc[i] = -hh[i];
                                }
                                w.multi_axpy( cc, vs );
                            }
                            fused_done = true;
                        }
                    }
                    // Modified Gram-Schmidt orthogonalization against V_0..V_j
                    for ( int i = 0; i <= j && !fused_done; ++i )
                    {
                        auto&            vi  = tmp_[offV + i];
                        const ScalarType hij = dot( w, vi );
                        H( i, j )            = hij;
                        lincomb( w, { 1.0, -hij }, { w, vi } );
                    }
                    // Compute h_{j+1,j} and normalize to get v_{j+1}
                    h_jp1j = std::sqrt( dot( w, w ) );
                }

                // SAFE BREAK 1: Arnoldi Breakdown
                // (s10) the column is still rotated below (h = 0), so the back-solve uses a triangular R;
                // the cycle ends after this column, see the breakdown guard after the restart.
                if ( h_jp1j < std::numeric_limits< ScalarType >::epsilon() * initial_residual )
                {
                    if ( bd_consec == 0 )
                        util::logroot << "FGMRES: Arnoldi breakdown (h = " << h_jp1j << "). Restarting.\n"
                                         "        (Details: total_iters = "
                                      << total_iters << ", j = " << j << ")" << std::endl;
                    cycle_bd = true;
                    h_jp1j   = 0;
                }

                H( j + 1, j ) = h_jp1j;
                if ( ritz_cb_ || ritz_store > 0 || naug > 0 )
                    H0.col( j ) = H.col( j );

                if ( h_jp1j > ScalarType( 0 ) )
                {
                    util::Timer t_gs( "fgmres_gram_schmidt" );
                    auto& vjp1 = tmp_[offV + j + 1];
                    lincomb( vjp1, { 1.0 / h_jp1j }, { w } );
                    if ( naug > 0 )
                        aug_dots( vjp1, j + 1 );
                }

                util::Timer t_hess( "fgmres_hessenberg" );

                // Apply previous Givens rotations to column j of H
                for ( int i = 0; i < j; ++i )
                {
                    const ScalarType temp = cs[i] * H( i, j ) + sn[i] * H( i + 1, j );
                    H( i + 1, j )         = -sn[i] * H( i, j ) + cs[i] * H( i + 1, j );
                    H( i, j )             = temp;
                }

                // Compute new Givens rotation to zero H(j+1, j)
                {
                    const ScalarType a    = H( j, j );
                    const ScalarType b    = H( j + 1, j );
                    const ScalarType r_ab = std::hypot( a, b );
                    cs[j]                 = ( r_ab == ScalarType( 0 ) ) ? ScalarType( 1 ) : a / r_ab;
                    sn[j]                 = ( r_ab == ScalarType( 0 ) ) ? ScalarType( 0 ) : b / r_ab;
                    H( j, j )             = r_ab;
                    H( j + 1, j )         = 0;

                    // SAFE BREAK 2: Stagnation / Singularity
                    if ( std::abs( H( j, j ) ) < std::numeric_limits< ScalarType >::epsilon() )
                    {
                        inner_its = j; // Don't include this column in the back-solve

                        util::logroot << "FGMRES: Stagnation after Givens rotation. Restarting.\n"
                                         "        (Details: total_iters = "
                                      << total_iters << ", j = " << j << ")" << std::endl;

                        break;
                    }

                    // Apply new Givens rotation to g
                    const ScalarType gj  = g( j );
                    const ScalarType gj1 = g( j + 1 );
                    g( j )               = cs[j] * gj + sn[j] * gj1;
                    g( j + 1 )           = -sn[j] * gj + cs[j] * gj1;
                }

                // Estimate residual norm from least-squares problem (s14 mode 2: augmented, <= plain)
                ScalarType abs_res = std::abs( g( j + 1 ) );
                if ( naug > 0 )
                {
                    const double ar = aug_solve( j, beta_cycle0 );
                    if ( fix_log_ > 0 && total_iters < fix_log_ )
                        util::logroot << "[s14] it " << total_iters + 1 << " plain-krylov " << double( abs_res ) / double( initial_residual )
                                      << " augmented " << ar / double( initial_residual ) << std::endl;
                    if ( std::isfinite( ar ) && ar < double( abs_res ) )
                        abs_res = ScalarType( ar );
                    else
                        aug_valid = false;
                }
                const ScalarType rel_res = abs_res / initial_residual;

                if ( statistics_ )
                {
                    statistics_->add_row(
                        { { "tag", tag_ },
                          { "iteration", total_iters + 1 },
                          { "relative_residual", rel_res },
                          { "absolute_residual", abs_res } } );
                }

                // SAFE BREAK 3: NaN detected in residual estimate.
                // Discard this iteration and return the current best solution.
                if ( !std::isfinite( abs_res ) )
                {
                    util::logroot
                        << "FGMRES: NaN or Inf detected in residual estimate. "
                           "Returning current solution without this iteration's update.\n"
                           "        (Details: total_iters = "
                        << total_iters << ", j = " << j << ")" << std::endl;

                    inner_its = j; // exclude the corrupted iteration from the back-solve
                    ++total_iters;
                    break;
                }

                inner_its = j + 1;
                if ( switch_pred_ && switch_pred_( total_iters + 1, double( rel_res ) ) )
                {
                    switch_fired_ = true;
                    ++total_iters;
                    break;
                }
                if ( ritz_cb_ && ritz_at_ > 0 && inner_its == ritz_at_ )
                    ritz_report( inner_its, total_iters + 1, false );

                if ( iterate_callback_ )
                {
                    Eigen::Matrix< ScalarType, Eigen::Dynamic, 1 > yk( j + 1 );
                    for ( int row = j; row >= 0; --row )
                    {
                        ScalarType sum = g( row );
                        for ( int col = row + 1; col <= j; ++col )
                            sum -= H( row, col ) * yk( col );
                        yk( row ) = sum / H( row, row );
                    }
                    auto& xk = tmp_[idxAcc];
                    assign( xk, x );
                    for ( int i = 0; i <= j; ++i )
                        lincomb( xk, { 1.0, yk( i ) }, { xk, tmp_[offZ + i] } );
                    iterate_callback_( total_iters + 1, xk, double( rel_res ) );
                }

                // Check for convergence
                if ( row_scale_ )
                {
                    if ( ( !fixed_col && ( j + 1 - nfix ) % plain_check_ == 0 ) || rel_res <= options_.relative_residual_tolerance )
                    {
                        Eigen::Matrix< ScalarType, Eigen::Dynamic, 1 > yk( j + 1 );
                        for ( int row = j; row >= 0; --row )
                        {
                            ScalarType sum = g( row );
                            for ( int col = row + 1; col <= j; ++col )
                                sum -= H( row, col ) * yk( col );
                            yk( row ) = sum / H( row, row );
                        }
                        auto& xk = tmp_[idxAcc];
                        assign( xk, x );
                        if ( aug_valid )
                        {
                            for ( int i = 0; i <= j; ++i )
                                yk( i ) = ScalarType( ysol( i ) );
                            for ( int i = 0; i < naug; ++i )
                                lincomb( xk, { 1.0, ScalarType( csol( i ) ) }, { xk, ( *fix_z_ )[i] } );
                        }
                        for ( int i = 0; i <= j; ++i )
                            lincomb( xk, { 1.0, yk( i ) }, { xk, tmp_[offZ + i] } );
                        if ( ndef > 0 )
                        {
                            Eigen::VectorXd yd( j + 1 );
                            for ( int i = 0; i <= j; ++i )
                                yd( i ) = double( yk( i ) );
                            def_xadd( xk, yd, j + 1 );
                        }
                        apply( A, xk, r );
                        lincomb( r, { 1.0, -1.0 }, { b, r } );
                        const ScalarType pa = std::sqrt( dot( r, r ) );
                        util::logroot << "[cx-wk] it " << total_iters + 1 << " weighted " << rel_res << " plain " << pa / plain0
                                      << std::endl;
                        if ( pa / plain0 <= options_.relative_residual_tolerance || pa < options_.absolute_residual_tolerance )
                        {
                            plain_done = true;
                            break;
                        }
                    }
                }
                else if ( rel_res <= options_.relative_residual_tolerance || abs_res < options_.absolute_residual_tolerance )
                {
                    break;
                }
                if ( cycle_bd )
                {
                    ++total_iters;
                    break;
                }
            }

            ritz_report( inner_its, total_iters, ritz_store > 0 && total_iters < options_.max_iterations && !plain_done );
            // Solve upper-triangular system R*y = g(0..inner_its-1) via back-substitution
            Eigen::Matrix< ScalarType, Eigen::Dynamic, 1 > y( inner_its );
            y.setZero();
            {
                util::Timer t_bs( "fgmres_hessenberg" );
                for ( int row = inner_its - 1; row >= 0; --row )
                {
                    ScalarType sum = g( row );
                    for ( int col = row + 1; col < inner_its; ++col )
                        sum -= H( row, col ) * y( col );
                    y( row ) = sum / H( row, row );
                }
            }

            if ( naug > 0 && inner_its > 0 )
            {
                // s14 mode 2: augmented LS for the columns actually kept (recomputed: breaks may have shortened them)
                const double ar = aug_solve( inner_its - 1, beta_cycle0 );
                const double pr = double( std::abs( g( inner_its ) ) );
                if ( std::isfinite( ar ) && ar < pr )
                {
                    for ( int i = 0; i < inner_its; ++i )
                        y( i ) = ScalarType( ysol( i ) );
                    for ( int i = 0; i < naug; ++i )
                        lincomb( x, { 1.0, ScalarType( csol( i ) ) }, { x, ( *fix_z_ )[i] } );
                }
            }
            if ( ndef > 0 )
            {
                Eigen::VectorXd yd( std::max( 1, inner_its ) );
                for ( int i = 0; i < inner_its; ++i )
                    yd( i ) = double( y( i ) );
                def_xadd( x, yd, inner_its );
            }
            // Update solution: x += sum_{i=0}^{inner_its-1} y_i * z_i.
            // Fused: accumulate two directions per kernel directly into x (3-input lincomb
            // x = 1*x + y_i z_i + y_{i+1} z_{i+1}), avoiding the separate accumulator and its
            // per-direction launches/fences. (idxAcc workspace slot is left unused.)
            if ( !aug_.empty() && inner_its > 0 && ritz_store == 0 )
            {
                // Cycle correction d = sum y_i z_i into the ring, x += d, then store d / |d|.
                util::Timer t_upd( "fgmres_restart_update" );
                auto&       d = aug_[aug_next_];
                lincomb( d, { y( 0 ) }, { tmp_[offZ + 0] } );
                for ( int i = 1; i < inner_its; ++i )
                    lincomb( d, { 1.0, y( i ) }, { d, tmp_[offZ + i] } );
                lincomb( x, { 1.0, 1.0 }, { x, d } );
                const ScalarType nd = std::sqrt( dot( d, d ) );
                if ( nd > 0 && std::isfinite( nd ) )
                {
                    lincomb( d, { 1.0 / nd }, { d } );
                    aug_next_  = ( aug_next_ + 1 ) % static_cast< int >( aug_.size() );
                    aug_count_ = std::min( aug_count_ + 1, static_cast< int >( aug_.size() ) );
                }
            }
            else
            {
                util::Timer t_upd( "fgmres_restart_update" );
                int i = 0;
                for ( ; i + 1 < inner_its; i += 2 )
                    lincomb(
                        x, { 1.0, y( i ), y( i + 1 ) }, { x, tmp_[offZ + i], tmp_[offZ + i + 1] } );
                if ( i < inner_its )
                    lincomb( x, { 1.0, y( i ) }, { x, tmp_[offZ + i] } );
            }

            // Recompute residual r = b - A*x for next restart
            {
                util::Timer t_mv( "fgmres_matvec" );
                apply( A, x, r );
            }
            lincomb( r, { 1.0, -1.0 }, { b, r } );
            if ( ritz_cb_ )
                ritz_cb_( r, "r-plain it" + std::to_string( total_iters ) );
            beta0 = std::sqrt( dot( r, r ) );
            if ( row_scale_ )
            {
                const ScalarType pa = beta0;
                if ( statistics_ ) // the stop and the reported residual are the plain ones (last row of every cycle)
                    statistics_->add_row( { { "tag", tag_ },
                                            { "iteration", total_iters },
                                            { "relative_residual", pa / plain0 },
                                            { "absolute_residual", pa } } );
                if ( plain_done || pa <= options_.absolute_residual_tolerance ||
                     pa / plain0 <= options_.relative_residual_tolerance )
                {
                    last_iterations_ = total_iters;
                    return;
                }
                scale_in_place( r, *row_scale_ );
                beta0 = std::sqrt( dot( r, r ) );
            }

            if ( switch_fired_ )
            {
                switch_fired_ = false;
                switch_pred_  = nullptr;
                if ( switch_hook_ )
                    switch_hook_();
            }

            // Check for final convergence or abort on NaN
            if ( !std::isfinite( beta0 ) )
            {
                util::logroot << "FGMRES: Residual is NaN/Inf after restart. Aborting solve.\n"
                                 "        (Details: beta0 = "
                              << beta0 << ", total_iters = " << total_iters << ")" << std::endl;
                last_iterations_ = total_iters;
                return;
            }
            // (s10) with a row scaling the stop is the plain residual (checked above); the weighted beta0 must not stop
            // the solve (it returned "converged" at a restart with weighted < tol but plain > tol)
            if ( !row_scale_ && ( beta0 <= options_.absolute_residual_tolerance ||
                                  beta0 / initial_residual <= options_.relative_residual_tolerance ) )
            {
                last_iterations_ = total_iters;
                return;
            }
            // (s10) breakdown guard: a cycle ended by a breakdown (or a stagnation at its first column) is
            // restarted at most once more; no residual decrease in such a cycle or a second one in a row stops.
            if ( cycle_bd || inner_its == 0 )
            {
                ++bd_consec;
                const bool no_progress = !( beta0 < beta_cycle0 );
                if ( no_progress || bd_consec >= 2 )
                {
                    util::logroot << "FGMRES: stopping after " << bd_consec << " breakdown restart(s) ("
                                  << ( no_progress ? "no residual decrease in the cycle" : "consecutive breakdowns" )
                                  << "), residual " << beta0 / initial_residual << ", total_iters = " << total_iters
                                  << std::endl;
                    last_breakdown_stop_ = true;
                    last_iterations_     = total_iters;
                    return;
                }
            }
            else
                bd_consec = 0;
        }

        last_iterations_ = total_iters; // budget exhausted rather than converged
    }

  private:
    const SolutionVectorType*         row_scale_   = nullptr; ///< cx2: see set_row_scale()
    const SolutionVectorType*         row_scale_inv_ = nullptr;
    int                               plain_check_ = 5;
    std::function< void( const SolutionVectorType&, const std::string& ) > ritz_cb_; ///< cx4: see set_ritz_callback()
    int                                                                    ritz_n_  = 0;
    int                                                                    ritz_at_ = 0;
    const std::vector< SolutionVectorType >* fix_z_  = nullptr; ///< s14 fixed outer augmentation Z
    const std::vector< SolutionVectorType >* fix_kz_ = nullptr; ///< s14 A Z (precomputed)
    int fix_mode_ = 1;
  public:
    int fix_log_ = 0; ///< s14: print plain vs augmented residual for the first fix_log_ iterations
  private:
    std::vector< SolutionVectorType > aug_;          ///< LGMRES ring of cycle corrections (unit norm)
    int                               aug_count_ = 0; ///< valid entries
    int                               aug_next_  = 0; ///< slot the next correction goes to
    int last_iterations_ = 0;
    bool last_breakdown_stop_ = false; ///< (s10) the last solve stopped on the breakdown guard (failure) ///< Iterations of the most recent solve; see last_iterations().
    std::function< void( int, const SolutionVectorType&, double ) > iterate_callback_; ///< see set_iterate_callback()
    std::function< bool( int, double ) > switch_pred_; ///< see set_switch()
    std::function< void() >              switch_hook_;
    bool                                 switch_fired_ = false;

    std::string tag_; ///< Tag for statistics output identification.

    std::vector< SolutionVectorType > tmp_; ///< Temporary workspace vectors.

    FGMRESOptions< ScalarType > options_; ///< Solver parameters (restart, tolerances, max_iterations).

    std::shared_ptr< util::Table > statistics_; ///< Statistics table for iteration logging (optional).

    PreconditionerT preconditioner_; ///< Preconditioner solver.

    bool skip_preconditioner_in_case_of_nan_or_infs_;
};

/// @brief Static assertion: FGMRES satisfies SolverLike concept.
static_assert(
    SolverLike<
        FGMRES< linalg::detail::
                    DummyOperator< linalg::detail::DummyVector< double >, linalg::detail::DummyVector< double > > > > );

} // namespace terra::linalg::solvers