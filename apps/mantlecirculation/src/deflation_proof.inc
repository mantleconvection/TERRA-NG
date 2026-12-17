// Deflation-proof instrumentation (stokes_snapshot --sweep-deflproof N), textually included in the public
// section of StokesContext. Measures, on the velocity block A = K_->block_11() of the snapshot:
//   fields.csv    per test field z: z.Az, eta = 1 energy, analytic eta = 1 energy, nodal quadrature of the
//                 continuous energy with the snapshot eta, z.Dz (D = diag A), lumped L2 and eta-weighted L2 norms,
//                 A-norm reduction ||(I - V A) z||_A / ||z||_A of one V-cycle V, coarse/fine energy ratios, BC
//                 violations of the raw field
//   profiles.csv  viscosity per radial layer (min, max, arithmetic and geometric mean) on every MG level
//   ritz_AD.csv   LOBPCG for the lowest eigenpairs of A x = theta D x, overlaps with the test spaces
//   ritz_VA.csv   LOBPCG for the lowest eigenpairs of V A (pencil (A V A, A)), overlaps with the test spaces
//   track.csv     outer FGMRES iterates of the following solves: velocity error vs the reference in the A-norm
//                 and the A-norm fraction of the error in each test space
  public:
    using DPVec = linalg::VectorW1Vec< ScalarType >;

    struct DPNodes
    {
        double t[32];
        int    n = 0;
    };

    struct DPField
    {
        std::string           set;
        int                   family; // 0 rotation e_k x X, 1 toroidal degree 2 X x grad(Y_k), 2 tangential degree-1 poloidal
        int                   k;      // axis / harmonic index
        int                   j;      // radial function index
        std::vector< double > nodes;  // radial hat nodes (relative height), production convention
    };

    static KOKKOS_INLINE_FUNCTION double dp_psi( const DPNodes& nd, const int j, const double f )
    {
        const double pk = nd.t[j];
        const double lo = j > 0 ? nd.t[j - 1] : -1.0;
        const double hi = j + 1 < nd.n ? nd.t[j + 1] : 1.0;
        if ( j == 0 && f <= pk )
            return 1.0;
        if ( f > lo && f <= pk )
            return ( f - lo ) / ( pk - lo );
        if ( f > pk && f < hi )
            return ( hi - f ) / ( hi - pk );
        return 0.0;
    }

    /// d psi / d f on the open intervals (0 at the kinks' own value is never used: callers average f -+ delta).
    static KOKKOS_INLINE_FUNCTION double dp_dpsi( const DPNodes& nd, const int j, const double f )
    {
        const double pk = nd.t[j];
        const double lo = j > 0 ? nd.t[j - 1] : -1.0;
        const double hi = j + 1 < nd.n ? nd.t[j + 1] : 1.0;
        if ( j == 0 && f < pk )
            return 0.0;
        if ( f > lo && f < pk )
            return 1.0 / ( pk - lo );
        if ( f > pk && f < hi )
            return -1.0 / ( hi - pk );
        return 0.0;
    }

    static DPNodes dp_nodes( const std::vector< double >& v )
    {
        DPNodes nd;
        for ( const double t : v )
            if ( nd.n < 32 )
                nd.t[nd.n++] = t;
        return nd;
    }

    double dp_rmin_ = 0, dp_rmax_ = 0;
    bool   dp_ready_ = false;
    DPVec  dp_lm_;                     ///< lumped velocity mass (fine level, component 0)
    std::vector< DPVec > dp_t_;        ///< fine work vectors
    std::vector< DPVec > dp_lt_a_, dp_lt_b_; ///< per-level work vectors
    struct DPSpace
    {
        std::string            name;
        std::vector< DPVec >   Z;
        Eigen::MatrixXd        Ginv; ///< pseudo-inverse of Z^T A Z
    };
    std::vector< DPSpace > dp_spaces_;
    std::vector< DPVec >   dp_extra_vecs_; ///< extra velocity deflation fields (Ritz vectors), see make_velocity_deflation
    struct DPPSpace
    {
        std::vector< linalg::VectorW1Scalar< ScalarType > > Z;
        Eigen::MatrixXd                                     Ginv; ///< pseudo-inverse of the Euclidean Gram matrix
    };
    std::unique_ptr< DPPSpace > dp_pspace_;
    static int dp_env( const char* name, int def )
    {
        const char* v = terra::s20_env( name );
        return v ? std::atoi( v ) : def;
    }
    std::unique_ptr< linalg::VectorW1IsoW2W1< ScalarType > > dp_ref_;
    double                  dp_ref_unorm_A_ = 0, dp_ref_pnorm_ = 0;
    std::ofstream           dp_track_csv_;
    std::string             dp_outdir_;
    int                     dp_track_solve_ = 0;

    static std::vector< double > dp_defl_nodes() { return { 0.75, 0.8125, 0.875, 0.90625, 0.9375, 0.96875 }; }
    static std::vector< double > dp_scan_nodes()
    {
        std::vector< double > v;
        for ( int i = 1; i <= 19; i++ )
            v.push_back( 0.05 * i );
        v.push_back( 0.975 );
        return v;
    }
    static std::vector< double > dp_step_positions()
    {
        std::vector< double > v;
        for ( int i = 1; i <= 17; i++ )
            v.push_back( 0.05 * i );
        for ( const double a : { 0.86, 0.875, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96 } )
            v.push_back( a );
        return v;
    }
    static std::vector< double > dp_rscan_nodes() { return { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975 }; }

    DPVec dp_vec( const int level, const std::string& name )
    {
        return DPVec( name, *domains_[level], ownership_mask_[level] );
    }

    void dp_setup()
    {
        if ( dp_ready_ )
            return;
        const int  vl    = velocity_level_;
        const auto radii = coords_radii_[vl];
        double     rmin = 1e300, rmax = -1e300;
        Kokkos::parallel_reduce(
            "dp_rmin",
            Kokkos::MDRangePolicy< Kokkos::Rank< 2 > >( { 0, 0 }, { radii.extent( 0 ), radii.extent( 1 ) } ),
            KOKKOS_LAMBDA( int a, int b, double& m ) { m = radii( a, b ) < m ? radii( a, b ) : m; },
            Kokkos::Min< double >( rmin ) );
        Kokkos::parallel_reduce(
            "dp_rmax",
            Kokkos::MDRangePolicy< Kokkos::Rank< 2 > >( { 0, 0 }, { radii.extent( 0 ), radii.extent( 1 ) } ),
            KOKKOS_LAMBDA( int a, int b, double& m ) { m = radii( a, b ) > m ? radii( a, b ) : m; },
            Kokkos::Max< double >( rmax ) );
        MPI_Allreduce( MPI_IN_PLACE, &rmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
        MPI_Allreduce( MPI_IN_PLACE, &rmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        dp_rmin_ = rmin;
        dp_rmax_ = rmax;
        for ( int i = 0; i < 6; i++ )
            dp_t_.push_back( dp_vec( vl, "dp_t" + std::to_string( i ) ) );
        for ( int l = 0; l < num_levels_; l++ )
        {
            dp_lt_a_.push_back( dp_vec( l, "dp_lta" + std::to_string( l ) ) );
            dp_lt_b_.push_back( dp_vec( l, "dp_ltb" + std::to_string( l ) ) );
        }
        dp_lm_ = dp_vec( vl, "dp_lm" );
        linalg::assign( dp_t_[0], ScalarType( 1 ) );
        linalg::apply( *M_, dp_t_[0], dp_lm_ );
        dp_ready_ = true;
        logroot << "[dp] r_min " << rmin << ", r_max " << rmax << ", levels " << num_levels_ << std::endl;
    }

    /// Test field on MG level `level`.
    void dp_field( const DPField& F, const int level, DPVec& z )
    {
        const DPNodes nd    = dp_nodes( F.nodes );
        const int     fam0  = F.family, fam = F.family % 3, k = F.k, j = F.j; // families 3-5: psi -> 1 - psi (upper part)
        auto          zg    = z.grid_data();
        const auto    radii = coords_radii_[level];
        const auto    cs    = coords_shell_[level];
        const double  rmin = dp_rmin_, rmax = dp_rmax_;
        Kokkos::parallel_for(
            "dp_field",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { zg.extent( 0 ), zg.extent( 1 ), zg.extent( 2 ), zg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                const double R   = radii( sd, r );
                const double f   = ( R - rmin ) / ( rmax - rmin );
                const double psi = fam0 >= 3 ? 1.0 - dp_psi( nd, j, f ) : dp_psi( nd, j, f );
                const double n[3] = { cs( sd, x, y, 0 ), cs( sd, x, y, 1 ), cs( sd, x, y, 2 ) };
                const double X[3] = { R * n[0], R * n[1], R * n[2] };
                double       v[3] = { 0, 0, 0 };
                if ( fam == 0 )
                {
                    if ( k == 0 )
                    {
                        v[1] = -X[2];
                        v[2] = X[1];
                    }
                    else if ( k == 1 )
                    {
                        v[0] = X[2];
                        v[2] = -X[0];
                    }
                    else
                    {
                        v[0] = -X[1];
                        v[1] = X[0];
                    }
                }
                else if ( fam == 1 )
                {
                    // grad Y for Y = X1 X2, X2 X0, X0 X1; v = X x grad Y / r_max
                    double g[3] = { 0, 0, 0 };
                    if ( k == 0 )
                    {
                        g[1] = X[2];
                        g[2] = X[1];
                    }
                    else if ( k == 1 )
                    {
                        g[0] = X[2];
                        g[2] = X[0];
                    }
                    else
                    {
                        g[0] = X[1];
                        g[1] = X[0];
                    }
                    v[0] = ( X[1] * g[2] - X[2] * g[1] ) / rmax;
                    v[1] = ( X[2] * g[0] - X[0] * g[2] ) / rmax;
                    v[2] = ( X[0] * g[1] - X[1] * g[0] ) / rmax;
                }
                else
                {
                    for ( int c = 0; c < 3; c++ )
                        v[c] = R * ( ( c == k ? 1.0 : 0.0 ) - n[k] * n[c] );
                }
                for ( int c = 0; c < 3; c++ )
                    zg( sd, x, y, r, c ) = psi * v[c];
            } );
        Kokkos::fence();
    }

    /// Fine level: max |z.n| over free-slip nodes and max |z| over Dirichlet nodes of the raw field (both relative to
    /// max |z|); with `project`, removes the normal component (free slip) and zeroes Dirichlet nodes.
    std::array< double, 2 > dp_bc( DPVec& z, const bool project )
    {
        const int  vl      = velocity_level_;
        auto       zg      = z.grid_data();
        const auto bm      = boundary_mask_[vl];
        const auto nS      = freeslip_normals_surface_;
        const auto nC      = freeslip_normals_cmb_;
        const bool cmb_fs  = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                            grid::shell::BoundaryConditionFlag::FREESLIP;
        const bool sur_fs  = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                            grid::shell::BoundaryConditionFlag::FREESLIP;
        const bool cmb_dir = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::CMB ) ==
                             grid::shell::BoundaryConditionFlag::DIRICHLET;
        const bool sur_dir = grid::shell::get_boundary_condition_flag( bcs_, grid::shell::ShellBoundaryFlag::SURFACE ) ==
                             grid::shell::BoundaryConditionFlag::DIRICHLET;
        double     mx[3] = { 0, 0, 0 };
        Kokkos::parallel_reduce(
            "dp_bc",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { zg.extent( 0 ), zg.extent( 1 ), zg.extent( 2 ), zg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int s, int x, int y, int r, double& a, double& b, double& c ) {
                const double v0 = zg( s, x, y, r, 0 ), v1 = zg( s, x, y, r, 1 ), v2 = zg( s, x, y, r, 2 );
                const double vv = Kokkos::sqrt( v0 * v0 + v1 * v1 + v2 * v2 );
                c               = vv > c ? vv : c;
                const auto fl   = bm( s, x, y, r );
                const bool cm   = util::has_flag( fl, grid::shell::ShellBoundaryFlag::CMB );
                const bool sf   = util::has_flag( fl, grid::shell::ShellBoundaryFlag::SURFACE );
                if ( ( cm && cmb_dir ) || ( sf && sur_dir ) )
                {
                    b = vv > b ? vv : b;
                    if ( project )
                        for ( int d = 0; d < 3; d++ )
                            zg( s, x, y, r, d ) = 0;
                }
                else if ( ( cm && cmb_fs ) || ( sf && sur_fs ) )
                {
                    const double n0 = cm ? nC( s, x, y, 0 ) : nS( s, x, y, 0 );
                    const double n1 = cm ? nC( s, x, y, 1 ) : nS( s, x, y, 1 );
                    const double n2 = cm ? nC( s, x, y, 2 ) : nS( s, x, y, 2 );
                    const double nn = n0 * n0 + n1 * n1 + n2 * n2;
                    const double vn = ( v0 * n0 + v1 * n1 + v2 * n2 ) / Kokkos::sqrt( nn );
                    a               = Kokkos::abs( vn ) > a ? Kokkos::abs( vn ) : a;
                    if ( project )
                    {
                        const double q = ( v0 * n0 + v1 * n1 + v2 * n2 ) / nn;
                        zg( s, x, y, r, 0 ) -= q * n0;
                        zg( s, x, y, r, 1 ) -= q * n1;
                        zg( s, x, y, r, 2 ) -= q * n2;
                    }
                }
            },
            Kokkos::Max< double >( mx[0] ),
            Kokkos::Max< double >( mx[1] ),
            Kokkos::Max< double >( mx[2] ) );
        Kokkos::fence();
        MPI_Allreduce( MPI_IN_PLACE, mx, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
        const double zm = mx[2] > 0 ? mx[2] : 1.0;
        return { mx[0] / zm, mx[1] / zm };
    }

    /// Owned-node sums over the fine level: [0] z.D z, [1] sum m |z|^2, [2] sum m eta |z|^2.
    std::array< double, 3 > dp_norms( const DPVec& z )
    {
        const int  vl   = velocity_level_;
        const auto zg   = z.grid_data();
        const auto id   = inverse_diagonals_[vl].grid_data();
        const auto lm   = dp_lm_.grid_data();
        const auto eta  = eta_[vl].grid_data();
        const auto om   = ownership_mask_[vl];
        double     s[3] = { 0, 0, 0 };
        Kokkos::parallel_reduce(
            "dp_norms",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { zg.extent( 0 ), zg.extent( 1 ), zg.extent( 2 ), zg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r, double& a, double& b, double& c ) {
                if ( !util::has_flag( om( sd, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                    return;
                double zz = 0;
                for ( int d = 0; d < 3; d++ )
                {
                    const double v = zg( sd, x, y, r, d );
                    zz += v * v;
                    a += v * v / id( sd, x, y, r, d );
                }
                b += lm( sd, x, y, r, 0 ) * zz;
                c += lm( sd, x, y, r, 0 ) * eta( sd, x, y, r ) * zz;
            },
            Kokkos::Sum< double >( s[0] ),
            Kokkos::Sum< double >( s[1] ),
            Kokkos::Sum< double >( s[2] ) );
        Kokkos::fence();
        MPI_Allreduce( MPI_IN_PLACE, s, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return { s[0], s[1], s[2] };
    }

    /// Nodal quadrature of int eta psi'(r)^2 |e_k x X|^2 dX with the snapshot viscosity (rotation fields), psi'^2
    /// averaged over both sides of a node; with unit = true eta = 1.
    double dp_quad_energy( const DPField& F, const bool unit )
    {
        const int     vl    = velocity_level_;
        const DPNodes nd    = dp_nodes( F.nodes );
        const int     j = F.j, k = F.k;
        const auto    radii = coords_radii_[vl];
        const auto    cs    = coords_shell_[vl];
        const auto    lm    = dp_lm_.grid_data();
        const auto    eta   = eta_[vl].grid_data();
        const auto    om    = ownership_mask_[vl];
        const double  rmin = dp_rmin_, rmax = dp_rmax_;
        double        s = 0;
        Kokkos::parallel_reduce(
            "dp_quad",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { lm.extent( 0 ), lm.extent( 1 ), lm.extent( 2 ), lm.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r, double& a ) {
                if ( !util::has_flag( om( sd, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                    return;
                const double R  = radii( sd, r );
                const double f  = ( R - rmin ) / ( rmax - rmin );
                const double d1 = dp_dpsi( nd, j, f - 1e-9 ), d2 = dp_dpsi( nd, j, f + 1e-9 );
                const double dp2 = 0.5 * ( d1 * d1 + d2 * d2 ) / ( ( rmax - rmin ) * ( rmax - rmin ) );
                const double nk  = cs( sd, x, y, k );
                const double w2  = R * R * ( 1.0 - nk * nk ); // |e_k x X|^2
                a += lm( sd, x, y, r, 0 ) * ( unit ? 1.0 : eta( sd, x, y, r ) ) * dp2 * w2;
            },
            Kokkos::Sum< double >( s ) );
        Kokkos::fence();
        MPI_Allreduce( MPI_IN_PLACE, &s, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return s;
    }

    /// Analytic eta = 1 energy (8 pi / 3) int psi'(r)^2 r^4 dr of a rotation field.
    double dp_analytic_energy( const DPField& F ) const
    {
        const auto&  t = F.nodes;
        const int    j = F.j, n = static_cast< int >( t.size() );
        const double d = dp_rmax_ - dp_rmin_;
        const auto   seg = [&]( double fa, double fb, double slope ) {
            const double ra = dp_rmin_ + fa * d, rb = dp_rmin_ + fb * d;
            return slope * slope / ( d * d ) * ( std::pow( rb, 5 ) - std::pow( ra, 5 ) ) / 5.0;
        };
        double       e  = 0;
        const double pk = t[j], hi = j + 1 < n ? t[j + 1] : 1.0;
        if ( j > 0 )
            e += seg( t[j - 1], pk, 1.0 / ( pk - t[j - 1] ) );
        e += seg( pk, hi, 1.0 / ( hi - pk ) );
        return 8.0 * M_PI / 3.0 * e;
    }

    double dp_energy( Viscous& A, const DPVec& z, DPVec& t )
    {
        linalg::apply( A, z, t );
        return linalg::dot( z, t );
    }

    /// y = V b (one V-cycle from zero), fs/fs: rigid rotations removed from the output.
    void dp_vcycle( DPVec& y, const DPVec& b )
    {
        linalg::assign( y, ScalarType( 0 ) );
        linalg::solvers::solve( *prec_11_, K_->block_11(), y, b );
        if ( rotations_ )
            rotations_->project( y );
    }

    /// ||(I - V A) z||_A / ||z||_A
    double dp_vcycle_factor( const DPVec& z )
    {
        auto& A  = K_->block_11();
        auto& t1 = dp_t_[0];
        auto& t2 = dp_t_[1];
        linalg::apply( A, z, t1 );
        const double ez = linalg::dot( z, t1 );
        dp_vcycle( t2, t1 );
        linalg::lincomb( t2, { 1.0, -1.0 }, { z, t2 } );
        linalg::apply( A, t2, t1 );
        return std::sqrt( std::max( 0.0, double( linalg::dot( t2, t1 ) ) ) / ez );
    }

    /// Field generated on level l, energy with A_l, prolongated to the fine level, energy with A.
    std::pair< double, double > dp_coarse_fine( const DPField& F, const int l )
    {
        auto& z = dp_lt_a_[l];
        dp_field( F, l, z );
        auto&        Al = A_c_[l];
        const double El = dp_energy( Al, z, dp_lt_b_[l] );
        for ( int m = l; m < num_levels_ - 1; m++ )
        {
            auto& nxt = dp_lt_a_[m + 1];
            linalg::assign( nxt, ScalarType( 0 ) );
            linalg::apply( P_[m], dp_lt_a_[m], nxt );
        }
        const double Ef = dp_energy( K_->block_11(), dp_lt_a_[num_levels_ - 1], dp_t_[0] );
        return { El, Ef };
    }

    void dp_finish_space( DPSpace S )
    {
        auto&      A    = K_->block_11();
        const auto name = S.name;
        const int       m = static_cast< int >( S.Z.size() );
        Eigen::MatrixXd G( m, m );
        for ( int b = 0; b < m; b++ )
        {
            linalg::apply( A, S.Z[b], dp_t_[0] );
            for ( int a = 0; a <= b; a++ )
                G( a, b ) = G( b, a ) = linalg::dot( S.Z[a], dp_t_[0] );
        }
        Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( G );
        const auto      ev   = es.eigenvalues();
        const double    emax = ev.maxCoeff();
        Eigen::VectorXd inv( m );
        int             kept = 0;
        for ( int i = 0; i < m; i++ )
        {
            inv( i ) = ev( i ) > 1e-12 * emax ? 1.0 / ev( i ) : 0.0;
            kept += ev( i ) > 1e-12 * emax;
        }
        S.Ginv = es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose();
        logroot << "[dp] space " << name << ": " << m << " fields, rank " << kept << ", cond(Z^T A Z) "
                << emax / std::max( ev.minCoeff(), 1e-300 ) << std::endl;
        dp_spaces_.push_back( std::move( S ) );
    }

    void dp_build_spaces()
    {
        if ( !dp_spaces_.empty() )
            return;
        dp_setup();
        const auto mk = [&]( const std::string& name, int fam, const std::vector< double >& nodes ) {
            DPSpace S;
            S.name = name;
            for ( int j = 0; j < static_cast< int >( nodes.size() ); j++ )
                for ( int k = 0; k < 3; k++ )
                {
                    S.Z.push_back( dp_vec( velocity_level_, "dp_Z_" + name ) );
                    dp_field( DPField{ name, fam, k, j, nodes }, velocity_level_, S.Z.back() );
                    dp_bc( S.Z.back(), true );
                }
            dp_finish_space( std::move( S ) );
        };
        mk( "defl", 0, dp_defl_nodes() );
        mk( "tor2", 1, dp_defl_nodes() );
        mk( "pol1", 2, dp_defl_nodes() );
        {
            DPSpace S;
            S.name = "lowdeg";
            for ( int i = 0; i < 34; i++ )
            {
                S.Z.push_back( dp_vec( velocity_level_, "dp_Z_lowdeg" ) );
                low_degree_deflation_field< ScalarType >(
                    i, coords_shell_[velocity_level_], coords_radii_[velocity_level_], dp_rmin_, dp_rmax_, S.Z.back() );
                dp_bc( S.Z.back(), true );
            }
            dp_finish_space( std::move( S ) );
        }
        for ( int fam = 3; fam < 6; fam++ )
        {
            DPSpace S;
            S.name = fam == 3 ? "litrot" : fam == 4 ? "littor2" : "litpol1";
            for ( int k = 0; k < 3; k++ )
            {
                S.Z.push_back( dp_vec( velocity_level_, "dp_Z_" + S.name ) );
                dp_field( DPField{ S.name, fam, k, 0, { 0.9, 0.94 } }, velocity_level_, S.Z.back() );
                dp_bc( S.Z.back(), true );
                if ( rotations_ )
                    rotations_->project( S.Z.back() );
            }
            dp_finish_space( std::move( S ) );
        }
        {
            DPSpace S;
            S.name = "chanrot";
            for ( int k = 0; k < 3; k++ )
            {
                S.Z.push_back( dp_vec( velocity_level_, "dp_Z_chanrot" ) );
                dp_field( DPField{ "chanrot", 0, k, 0, { 0.90625, 0.9375 } }, velocity_level_, S.Z.back() );
                dp_bc( S.Z.back(), true );
            }
            dp_finish_space( std::move( S ) );
        }
    }

    /// A-norm fraction of v in each space; Av = A v given. Returns one value per space.
    std::vector< double > dp_fractions( const DPVec& Av, const double vAv )
    {
        std::vector< double > out;
        for ( auto& S : dp_spaces_ )
        {
            const int       m = static_cast< int >( S.Z.size() );
            Eigen::VectorXd c( m );
            for ( int i = 0; i < m; i++ )
                c( i ) = linalg::dot( S.Z[i], Av );
            out.push_back( c.dot( S.Ginv * c ) / vAv );
        }
        return out;
    }

    /// Viscosity per radial layer on every level.
    void dp_profiles( std::ofstream& out )
    {
        out << "level,f,count,eta_min,eta_max,eta_mean,eta_geomean\n" << std::setprecision( 10 );
        const int NB = 4096;
        for ( int l = 0; l < num_levels_; l++ )
        {
            if ( domains_[l]->comm() == MPI_COMM_NULL )
                continue;
            Kokkos::View< double* > bmin( "dp_bmin", NB ), bmax( "dp_bmax", NB ), bsum( "dp_bsum", NB ),
                blog( "dp_blog", NB ), bcnt( "dp_bcnt", NB );
            Kokkos::deep_copy( bmin, 1e300 );
            Kokkos::deep_copy( bmax, -1e300 );
            const auto   eta   = eta_[l].grid_data();
            const auto   radii = coords_radii_[l];
            const auto   om    = ownership_mask_[l];
            const double rmin = dp_rmin_, rmax = dp_rmax_;
            Kokkos::parallel_for(
                "dp_profile",
                Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                    { 0, 0, 0, 0 }, { eta.extent( 0 ), eta.extent( 1 ), eta.extent( 2 ), eta.extent( 3 ) } ),
                KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                    if ( !util::has_flag( om( sd, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                        return;
                    const double f = ( radii( sd, r ) - rmin ) / ( rmax - rmin );
                    int          b = static_cast< int >( Kokkos::round( f * ( NB - 1 ) ) );
                    b              = b < 0 ? 0 : ( b >= NB ? NB - 1 : b );
                    const double e = eta( sd, x, y, r );
                    Kokkos::atomic_min( &bmin( b ), e );
                    Kokkos::atomic_max( &bmax( b ), e );
                    Kokkos::atomic_add( &bsum( b ), e );
                    Kokkos::atomic_add( &blog( b ), Kokkos::log( e ) );
                    Kokkos::atomic_add( &bcnt( b ), 1.0 );
                } );
            Kokkos::fence();
            auto hmin = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bmin );
            auto hmax = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bmax );
            auto hsum = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bsum );
            auto hlog = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), blog );
            auto hcnt = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bcnt );
            MPI_Allreduce( MPI_IN_PLACE, hmin.data(), NB, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, hmax.data(), NB, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, hsum.data(), NB, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, hlog.data(), NB, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            MPI_Allreduce( MPI_IN_PLACE, hcnt.data(), NB, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            if ( mpi::rank() == 0 )
                for ( int b = 0; b < NB; b++ )
                    if ( hcnt( b ) > 0 )
                        out << prm_.mesh_parameters.refinement_level_mesh_min + l << "," << double( b ) / ( NB - 1 ) << ","
                            << hcnt( b ) << "," << hmin( b ) << "," << hmax( b ) << "," << hsum( b ) / hcnt( b ) << ","
                            << std::exp( hlog( b ) / hcnt( b ) ) << "\n";
        }
    }

    /// Smooth pseudo-random start vector (consistent at shared nodes: a function of the position only).
    void dp_random( DPVec& z, const int seed )
    {
        auto       zg    = z.grid_data();
        const auto radii = coords_radii_[velocity_level_];
        const auto cs    = coords_shell_[velocity_level_];
        double     kv[3][4][4];
        unsigned   s = 12345u + 7919u * static_cast< unsigned >( seed );
        const auto rnd = [&]() {
            s = s * 1664525u + 1013904223u;
            return ( s >> 8 ) / double( 1u << 24 );
        };
        for ( int c = 0; c < 3; c++ )
            for ( int q = 0; q < 4; q++ )
                for ( int i = 0; i < 4; i++ )
                    kv[c][q][i] = ( i < 3 ? 8.0 * ( rnd() - 0.5 ) : 6.283185307 * rnd() );
        struct K
        {
            double v[3][4][4];
        } kk;
        for ( int c = 0; c < 3; c++ )
            for ( int q = 0; q < 4; q++ )
                for ( int i = 0; i < 4; i++ )
                    kk.v[c][q][i] = kv[c][q][i];
        Kokkos::parallel_for(
            "dp_random",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { zg.extent( 0 ), zg.extent( 1 ), zg.extent( 2 ), zg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                const double R    = radii( sd, r );
                const double X[3] = { R * cs( sd, x, y, 0 ), R * cs( sd, x, y, 1 ), R * cs( sd, x, y, 2 ) };
                for ( int c = 0; c < 3; c++ )
                {
                    double v = 0;
                    for ( int q = 0; q < 4; q++ )
                        v += Kokkos::sin( kk.v[c][q][0] * X[0] + kk.v[c][q][1] * X[1] + kk.v[c][q][2] * X[2] + kk.v[c][q][3] );
                    zg( sd, x, y, r, c ) = v;
                }
            } );
        Kokkos::fence();
        dp_bc( z, true );
        if ( rotations_ )
            rotations_->project( z );
    }

    /// D-weighted dot: sum a_i b_i / invdiag_i over owned nodes.
    double dp_ddot( const DPVec& a, const DPVec& b )
    {
        const int  vl = velocity_level_;
        const auto ag = a.grid_data();
        const auto bg = b.grid_data();
        const auto id = inverse_diagonals_[vl].grid_data();
        const auto om = ownership_mask_[vl];
        double     s  = 0;
        Kokkos::parallel_reduce(
            "dp_ddot",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { ag.extent( 0 ), ag.extent( 1 ), ag.extent( 2 ), ag.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r, double& acc ) {
                if ( !util::has_flag( om( sd, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                    return;
                for ( int d = 0; d < 3; d++ )
                    acc += ag( sd, x, y, r, d ) * bg( sd, x, y, r, d ) / id( sd, x, y, r, d );
            },
            Kokkos::Sum< double >( s ) );
        Kokkos::fence();
        MPI_Allreduce( MPI_IN_PLACE, &s, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return s;
    }

    /// out = D v
    void dp_dapply( const DPVec& v, DPVec& out )
    {
        const auto vg = v.grid_data();
        auto       og = out.grid_data();
        const auto id = inverse_diagonals_[velocity_level_].grid_data();
        Kokkos::parallel_for(
            "dp_dapply",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { vg.extent( 0 ), vg.extent( 1 ), vg.extent( 2 ), vg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                for ( int d = 0; d < 3; d++ )
                    og( sd, x, y, r, d ) = vg( sd, x, y, r, d ) / id( sd, x, y, r, d );
            } );
        Kokkos::fence();
    }

    /// LOBPCG for the m lowest eigenpairs. pencil 0: A x = theta D x (preconditioner V);
    /// pencil 1: A V A x = mu A x, i.e. the eigenvalues mu of V A (direction V A x - mu x).
    void dp_lobpcg( const int pencil, const int m, const int iters, std::ofstream& out )
    {
        const int vl = velocity_level_;
        auto&     A  = K_->block_11();
        auto&     t0 = dp_t_[2];
        auto&     t1 = dp_t_[3];
        auto&     t2 = dp_t_[4];
        std::vector< DPVec > X, W, P, Xn, Pn;
        for ( int i = 0; i < m; i++ )
        {
            X.push_back( dp_vec( vl, "dp_X" ) );
            W.push_back( dp_vec( vl, "dp_W" ) );
            P.push_back( dp_vec( vl, "dp_P" ) );
            Xn.push_back( dp_vec( vl, "dp_Xn" ) );
            Pn.push_back( dp_vec( vl, "dp_Pn" ) );
            dp_random( X[i], 100 * pencil + i );
        }
        // numerator / denominator bilinear forms
        const auto num_apply = [&]( const DPVec& s, DPVec& out_v ) { // out = Num s
            if ( pencil == 0 )
                linalg::apply( A, s, out_v );
            else
            {
                linalg::apply( A, s, t2 );
                dp_vcycle( t1, t2 );
                linalg::apply( A, t1, out_v );
            }
        };
        const auto den_apply = [&]( const DPVec& s, DPVec& out_v ) {
            if ( pencil == 0 )
                dp_dapply( s, out_v );
            else
                linalg::apply( A, s, out_v );
        };
        const auto den_dot = [&]( const DPVec& a, const DPVec& b ) {
            if ( pencil == 0 )
                return dp_ddot( a, b );
            linalg::apply( A, b, t2 );
            return double( linalg::dot( a, t2 ) );
        };
        std::vector< double > theta( m, 0.0 );
        bool                  haveP = false;
        out << std::setprecision( 10 );
        for ( int it = 0; it <= iters; it++ )
        {
            // normalise X, residual directions W (skipped at it == 0 of the Rayleigh-Ritz on X alone)
            std::vector< DPVec* > S;
            for ( int i = 0; i < m; i++ )
            {
                const double nb = std::sqrt( std::max( den_dot( X[i], X[i] ), 1e-300 ) );
                linalg::lincomb( X[i], { 1.0 / nb }, { X[i] } );
                S.push_back( &X[i] );
            }
            double res_max = 0;
            if ( it > 0 )
            {
                for ( int i = 0; i < m; i++ )
                {
                    num_apply( X[i], t0 );
                    den_apply( X[i], t1 );
                    linalg::lincomb( t0, { 1.0, -theta[i] }, { t0, t1 } ); // residual r = Num x - theta Den x
                    const double rn = std::sqrt( std::max( 0.0, double( linalg::dot( t0, t0 ) ) ) );
                    res_max         = std::max( res_max, rn );
                    if ( pencil == 0 )
                        dp_vcycle( W[i], t0 );
                    else
                    {
                        // A^-1 r = V A x - theta x exactly (r = A (V A x - theta x))
                        linalg::apply( A, X[i], t2 );
                        dp_vcycle( W[i], t2 );
                        linalg::lincomb( W[i], { 1.0, -theta[i] }, { W[i], X[i] } );
                    }
                    dp_bc( W[i], true );
                    if ( rotations_ )
                        rotations_->project( W[i] );
                    const double nb = std::sqrt( std::max( den_dot( W[i], W[i] ), 1e-300 ) );
                    linalg::lincomb( W[i], { 1.0 / nb }, { W[i] } );
                    S.push_back( &W[i] );
                }
                if ( haveP )
                    for ( int i = 0; i < m; i++ )
                    {
                        const double nb = std::sqrt( std::max( den_dot( P[i], P[i] ), 1e-300 ) );
                        linalg::lincomb( P[i], { 1.0 / nb }, { P[i] } );
                        S.push_back( &P[i] );
                    }
            }
            const int       ns = static_cast< int >( S.size() );
            Eigen::MatrixXd GA( ns, ns ), GB( ns, ns );
            for ( int b = 0; b < ns; b++ )
            {
                num_apply( *S[b], t0 );
                den_apply( *S[b], t1 );
                for ( int a = 0; a <= b; a++ )
                {
                    GA( a, b ) = GA( b, a ) = linalg::dot( *S[a], t0 );
                    GB( a, b ) = GB( b, a ) = linalg::dot( *S[a], t1 );
                }
            }
            GA = 0.5 * ( GA + GA.transpose() ).eval();
            Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > eb( GB );
            const double                                     bmax = eb.eigenvalues().maxCoeff();
            std::vector< int >                               keep;
            for ( int i = 0; i < ns; i++ )
                if ( eb.eigenvalues()( i ) > 1e-10 * bmax )
                    keep.push_back( i );
            const int       nk = static_cast< int >( keep.size() );
            Eigen::MatrixXd T( ns, nk );
            for ( int c = 0; c < nk; c++ )
                T.col( c ) = eb.eigenvectors().col( keep[c] ) / std::sqrt( eb.eigenvalues()( keep[c] ) );
            Eigen::MatrixXd                                  H = T.transpose() * GA * T;
            Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > eh( 0.5 * ( H + H.transpose() ) );
            const int                                        mm = std::min( m, nk );
            Eigen::MatrixXd                                  C  = T * eh.eigenvectors().leftCols( mm );
            for ( int i = 0; i < mm; i++ )
            {
                theta[i] = eh.eigenvalues()( i );
                linalg::assign( Xn[i], ScalarType( 0 ) );
                linalg::assign( Pn[i], ScalarType( 0 ) );
                for ( int a = 0; a < ns; a++ )
                {
                    linalg::lincomb( Xn[i], { 1.0, C( a, i ) }, { Xn[i], *S[a] } );
                    if ( a >= m )
                        linalg::lincomb( Pn[i], { 1.0, C( a, i ) }, { Pn[i], *S[a] } );
                }
            }
            for ( int i = 0; i < mm; i++ )
            {
                linalg::assign( X[i], Xn[i] );
                if ( it > 0 )
                    linalg::assign( P[i], Pn[i] );
            }
            haveP = it > 0;
            logroot << "[dp] lobpcg pencil " << pencil << " it " << it << " basis " << nk << "/" << ns << " max|r| "
                    << res_max << " theta:";
            for ( int i = 0; i < mm; i++ )
                logroot << " " << theta[i];
            logroot << std::endl;
            if ( mpi::rank() == 0 )
                for ( int i = 0; i < mm; i++ )
                    out << pencil << "," << it << "," << i << "," << theta[i] << "," << res_max << ",\n";
        }
        // overlaps of the final Ritz vectors (A-norm fractions in each space)
        for ( int i = 0; i < m; i++ )
        {
            linalg::apply( A, X[i], t0 );
            const double vAv = linalg::dot( X[i], t0 );
            const auto   fr  = dp_fractions( t0, vAv );
            const auto   nn  = dp_norms( X[i] );
            const double dv  = dp_divratio( X[i], vAv );
            if ( mpi::rank() == 0 )
            {
                out << pencil << ",final," << i << "," << theta[i] << "," << vAv / nn[0] << "," << dv;
                for ( const double f : fr )
                    out << "," << f;
                out << "\n";
            }
            if ( i < 8 )
            {
                std::ofstream lp;
                if ( mpi::rank() == 0 )
                    lp.open( dp_outdir_ + "/ritz_profile_p" + std::to_string( pencil ) + "_" + std::to_string( i ) + ".csv" );
                if ( mpi::rank() == 0 )
                    lp << "tag,f,a0,a1,a2,rotfrac,l2\n" << std::setprecision( 8 );
                dp_layer_profile( X[i], "p" + std::to_string( pencil ) + "_" + std::to_string( i ), lp );
            }
            logroot << "[dp] ritz " << pencil << " " << i << " theta " << theta[i] << " RQ_D " << vAv / nn[0] << " div " << dv
                    << " frac defl/tor2/pol1/rscan";
            for ( const double f : fr )
                logroot << " " << f;
            logroot << std::endl;
        }
        {
            DPSpace S;
            S.name = pencil == 0 ? "ritzAD" : "ritzVA";
            for ( int i = 0; i < m; i++ )
            {
                S.Z.push_back( dp_vec( vl, "dp_Z_" + S.name ) );
                linalg::assign( S.Z.back(), X[i] );
            }
            dp_finish_space( std::move( S ) );
        }
        const int nx = dp_env( "DP_EXTRA_DEFL", 0 );
        if ( nx > 0 && pencil == dp_env( "DP_EXTRA_SRC", 0 ) )
        {
            dp_extra_vecs_.clear();
            for ( int i = 0; i < std::min( nx, m ); i++ )
            {
                dp_extra_vecs_.push_back( dp_vec( vl, "dp_extra" ) );
                linalg::assign( dp_extra_vecs_.back(), X[i] );
            }
            ++viscosity_epoch_; // the velocity deflation is rebuilt with these fields at its next use
            logroot << "[dp] " << dp_extra_vecs_.size() << " Ritz vectors of pencil " << pencil
                    << " added to the velocity deflation space" << std::endl;
        }
        out.flush();
    }


    /// Per radial layer of a fine vector v: rigid-rotation amplitudes a_k = sum m (e_k x X).v / sum m |e_k x X|^2 and the
    /// fraction of the layer's lumped L2 norm that is rigid rotation. Rows "tag,f,a0,a1,a2,rotfrac,l2".
    void dp_layer_profile( const DPVec& v, const std::string& tag, std::ofstream& out )
    {
        const int  NB    = 4096;
        const int  vl    = velocity_level_;
        const auto vg    = v.grid_data();
        const auto radii = coords_radii_[vl];
        const auto cs    = coords_shell_[vl];
        const auto lm    = dp_lm_.grid_data();
        const auto om    = ownership_mask_[vl];
        const double rmin = dp_rmin_, rmax = dp_rmax_;
        Kokkos::View< double** > acc( "dp_lp", NB, 7 );
        Kokkos::parallel_for(
            "dp_layer_profile",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { vg.extent( 0 ), vg.extent( 1 ), vg.extent( 2 ), vg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                if ( !util::has_flag( om( sd, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                    return;
                const double R = radii( sd, r );
                const double f = ( R - rmin ) / ( rmax - rmin );
                int          b = static_cast< int >( Kokkos::round( f * ( NB - 1 ) ) );
                b              = b < 0 ? 0 : ( b >= NB ? NB - 1 : b );
                const double X[3] = { R * cs( sd, x, y, 0 ), R * cs( sd, x, y, 1 ), R * cs( sd, x, y, 2 ) };
                const double u[3] = { vg( sd, x, y, r, 0 ), vg( sd, x, y, r, 1 ), vg( sd, x, y, r, 2 ) };
                const double m    = lm( sd, x, y, r, 0 );
                const double w[3][3] = { { 0, -X[2], X[1] }, { X[2], 0, -X[0] }, { -X[1], X[0], 0 } };
                for ( int k = 0; k < 3; k++ )
                {
                    Kokkos::atomic_add( &acc( b, k ), m * ( w[k][0] * u[0] + w[k][1] * u[1] + w[k][2] * u[2] ) );
                    Kokkos::atomic_add( &acc( b, 3 + k ), m * ( w[k][0] * w[k][0] + w[k][1] * w[k][1] + w[k][2] * w[k][2] ) );
                }
                Kokkos::atomic_add( &acc( b, 6 ), m * ( u[0] * u[0] + u[1] * u[1] + u[2] * u[2] ) );
            } );
        Kokkos::fence();
        auto h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), acc );
        std::vector< double > buf( NB * 7 );
        for ( int b = 0; b < NB; b++ )
            for ( int c = 0; c < 7; c++ )
                buf[b * 7 + c] = h( b, c );
        MPI_Allreduce( MPI_IN_PLACE, buf.data(), NB * 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        if ( mpi::rank() != 0 )
            return;
        for ( int b = 0; b < NB; b++ )
        {
            const double* q = &buf[b * 7];
            if ( !( q[6] > 0 ) && !( q[3] > 0 ) )
                continue;
            double a[3], rot = 0;
            for ( int k = 0; k < 3; k++ )
            {
                a[k] = q[3 + k] > 0 ? q[k] / q[3 + k] : 0.0;
                rot += q[3 + k] > 0 ? q[k] * q[k] / q[3 + k] : 0.0;
            }
            out << tag << "," << double( b ) / ( NB - 1 ) << "," << a[0] << "," << a[1] << "," << a[2] << ","
                << ( q[6] > 0 ? rot / q[6] : 0.0 ) << "," << q[6] << "\n";
        }
    }


    /// ||B z||^2 in the inverse lumped 1/eta pressure mass (the Schur preconditioner's weight) over z.A z: how much the
    /// divergence constraint stiffens z relative to its viscous energy.
    double dp_divratio( const DPVec& z, const double zAz )
    {
        const int                            pl = pressure_level_;
        linalg::VectorW1Scalar< ScalarType > bz( "dp_bz", *domains_[pl], ownership_mask_[pl] );
        linalg::apply( K_->block_21(), z, bz );
        const auto bg  = bz.grid_data();
        const auto inv = lumped_diagonal_pmass_.grid_data();
        const auto om  = ownership_mask_[pl];
        double     s   = 0;
        Kokkos::parallel_reduce(
            "dp_divratio",
            Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                { 0, 0, 0, 0 }, { bg.extent( 0 ), bg.extent( 1 ), bg.extent( 2 ), bg.extent( 3 ) } ),
            KOKKOS_LAMBDA( int sd, int x, int y, int r, double& a ) {
                if ( !util::has_flag( om( sd, x, y, r ), grid::NodeOwnershipFlag::OWNED ) )
                    return;
                a += bg( sd, x, y, r ) * bg( sd, x, y, r ) * inv( sd, x, y, r );
            },
            Kokkos::Sum< double >( s ) );
        Kokkos::fence();
        MPI_Allreduce( MPI_IN_PLACE, &s, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        return s / zAz;
    }

    void dp_analysis( const std::string& outdir, const int mask )
    {
        dp_outdir_ = outdir;
        dp_setup();
        dp_build_spaces();
        const int  vl     = velocity_level_;
        auto&      A      = K_->block_11();
        const bool is_rank0 = mpi::rank() == 0;
        double     t_start = MPI_Wtime();
        if ( mask & 4 )
        {
            std::ofstream prof;
            if ( is_rank0 )
                prof.open( outdir + "/profiles.csv" );
            dp_profiles( prof );
            logroot << "[dp] profiles done " << MPI_Wtime() - t_start << " s" << std::endl;
        }
        if ( mask & 8 )
        {
            // eta = 1 operator for the analytic check
            linalg::VectorW1Scalar< ScalarType > one( "dp_eta1", *domains_[vl], ownership_mask_[vl] );
            linalg::assign( one, ScalarType( 1 ) );
            Viscous A1( *domains_[vl], coords_shell_[vl], coords_radii_[vl], boundary_mask_[vl], one.grid_data(), bcs_, false );
            if ( fsfs_ )
                A1.set_penalty_epsilon( 0 );
            if ( K_->block_11().has_custom_freeslip_normals() )
                A1.set_freeslip_normals( freeslip_normals_cmb_, freeslip_normals_surface_ );
            std::ofstream fc;
            if ( is_rank0 )
            {
                fc.open( outdir + "/fields.csv" );
                fc << std::setprecision( 10 );
                fc << "set,family,k,j,lo,pk,hi,E,E_raw,E_nopen,E_eta1,E_eta1_analytic,E_quad,E_quad_eta1,zDz,zMz,zMetaz,zz,"
                      "rhoV,bc_normal,bc_dirichlet,divratio";
                for ( int l = 0; l < num_levels_ - 1; l++ )
                    fc << ",Ec_L" << prm_.mesh_parameters.refinement_level_mesh_min + l << ",Ef_L"
                       << prm_.mesh_parameters.refinement_level_mesh_min + l;
                for ( int l = 0; l < num_levels_ - 1; l++ )
                    fc << ",Ecn_L" << prm_.mesh_parameters.refinement_level_mesh_min + l << ",Efn_L"
                       << prm_.mesh_parameters.refinement_level_mesh_min + l;
                fc << "\n";
            }
            const ScalarType eps = prm_.stokes_solver_parameters.penalty_epsilon;
            std::vector< std::pair< std::string, std::vector< double > > > sets = { { "defl", dp_defl_nodes() } };
            for ( const double a : dp_step_positions() )
                sets.push_back( { "step", { a, a + 0.03125 } } );
            DPVec z  = dp_vec( vl, "dp_z" );
            DPVec zr = dp_vec( vl, "dp_zr" );
            for ( const auto& [sname, nodes] : sets )
                for ( int fam = 0; fam < 3; fam++ )
                    for ( int j = 0; j < ( sname == "step" ? 1 : static_cast< int >( nodes.size() ) ); j++ )
                        for ( int k = 0; k < 3; k++ )
                        {
                            const DPField F{ sname, fam, k, j, nodes };
                            dp_field( F, vl, z );
                            const double E_raw = dp_energy( A, z, dp_t_[0] );
                            const auto   bc    = dp_bc( z, true );
                            const double E     = dp_energy( A, z, dp_t_[0] );
                            double       E_nopen = E;
                            if ( fsfs_ )
                            {
                                A.set_penalty_epsilon( 0 );
                                E_nopen = dp_energy( A, z, dp_t_[0] );
                                A.set_penalty_epsilon( eps );
                            }
                            const double E1   = dp_energy( A1, z, dp_t_[0] );
                            const double Ean  = fam == 0 ? dp_analytic_energy( F ) : 0.0;
                            const double Eq   = fam == 0 ? dp_quad_energy( F, false ) : 0.0;
                            const double Eq1  = fam == 0 ? dp_quad_energy( F, true ) : 0.0;
                            const auto   nn   = dp_norms( z );
                            const double zz   = linalg::dot( z, z );
                            linalg::assign( zr, z );
                            if ( rotations_ )
                                rotations_->project( zr );
                            const double rho = dp_vcycle_factor( zr );
                            const double dv  = dp_divratio( z, E );
                            std::vector< std::pair< double, double > > cf, cfn;
                            for ( int l = 0; l < num_levels_ - 1; l++ )
                                cf.push_back( dp_coarse_fine( F, l ) );
                            if ( fsfs_ )
                            {
                                A.set_penalty_epsilon( 0 );
                                for ( auto& Ac : A_c_ )
                                    Ac.set_penalty_epsilon( 0 );
                                for ( int l = 0; l < num_levels_ - 1; l++ )
                                    cfn.push_back( dp_coarse_fine( F, l ) );
                                A.set_penalty_epsilon( eps );
                                for ( int l = 0; l < num_levels_ - 1; l++ )
                                    A_c_[l].set_penalty_epsilon(
                                        l == 0 ? prm_.stokes_solver_parameters.penalty_epsilon_coarse : eps );
                            }
                            else
                                cfn = cf;
                            const int    n  = static_cast< int >( nodes.size() );
                            const double lo = j > 0 ? nodes[j - 1] : 0.0, hi = j + 1 < n ? nodes[j + 1] : 1.0;
                            if ( is_rank0 )
                            {
                                fc << sname << "," << fam << "," << k << "," << j << "," << lo << "," << nodes[j] << "," << hi
                                   << "," << E << "," << E_raw << "," << E_nopen << "," << E1 << "," << Ean << "," << Eq << ","
                                   << Eq1 << "," << nn[0] << "," << nn[1] << "," << nn[2] << "," << zz << "," << rho << ","
                                   << bc[0] << "," << bc[1] << "," << dv;
                                for ( const auto& p : cf )
                                    fc << "," << p.first << "," << p.second;
                                for ( const auto& p : cfn )
                                    fc << "," << p.first << "," << p.second;
                                fc << "\n";
                                fc.flush();
                            }
                        }
            logroot << "[dp] fields done " << MPI_Wtime() - t_start << " s" << std::endl;
        }
        const auto envi = []( const char* name, int def ) {
            const char* v = terra::s20_env( name );
            return v ? std::atoi( v ) : def;
        };
        if ( mask & 16 )
        {
            std::ofstream o;
            if ( is_rank0 )
            {
                o.open( outdir + "/ritz_AD.csv" );
                {
                    o << "pencil,iteration,i,theta,res_or_RQD,divratio";
                    for ( const auto& S : dp_spaces_ )
                        o << ",frac_" << S.name;
                    o << "\n";
                }
            }
            dp_lobpcg( 0, envi( "DP_M1", 16 ), envi( "DP_IT1", 12 ), o );
            logroot << "[dp] lobpcg AD done " << MPI_Wtime() - t_start << " s" << std::endl;
        }
        if ( mask & 32 )
        {
            std::ofstream o;
            if ( is_rank0 )
            {
                o.open( outdir + "/ritz_VA.csv" );
                {
                    o << "pencil,iteration,i,theta,res_or_RQD,divratio";
                    for ( const auto& S : dp_spaces_ )
                        o << ",frac_" << S.name;
                    o << "\n";
                }
            }
            dp_lobpcg( 1, envi( "DP_M2", 12 ), envi( "DP_IT2", 10 ), o );
            logroot << "[dp] lobpcg VA done " << MPI_Wtime() - t_start << " s" << std::endl;
        }
    }


    void dp_build_pspace()
    {
        if ( dp_pspace_ )
            return;
        dp_pspace_                = std::make_unique< DPPSpace >();
        const int                 pl    = pressure_level_;
        const std::vector< double > nodes = { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95 };
        const DPNodes             nd    = dp_nodes( nodes );
        const auto                radii = coords_radii_[pl];
        const auto                cs    = coords_shell_[pl];
        const double              rmin = dp_rmin_, rmax = dp_rmax_;
        for ( int j = 0; j < static_cast< int >( nodes.size() ); j++ )
            for ( int c = 0; c < 4; c++ )
            {
                dp_pspace_->Z.emplace_back( "dp_pz", *domains_[pl], ownership_mask_[pl] );
                auto g = dp_pspace_->Z.back().grid_data();
                Kokkos::parallel_for(
                    "dp_pfield",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
                        { 0, 0, 0, 0 }, { g.extent( 0 ), g.extent( 1 ), g.extent( 2 ), g.extent( 3 ) } ),
                    KOKKOS_LAMBDA( int sd, int x, int y, int r ) {
                        const double f   = ( radii( sd, r ) - rmin ) / ( rmax - rmin );
                        const double psi = dp_psi( nd, j, f );
                        g( sd, x, y, r ) = psi * ( c == 0 ? 1.0 : cs( sd, x, y, c - 1 ) );
                    } );
                Kokkos::fence();
            }
        const int       m = static_cast< int >( dp_pspace_->Z.size() );
        Eigen::MatrixXd G( m, m );
        for ( int a = 0; a < m; a++ )
            for ( int b = 0; b <= a; b++ )
                G( a, b ) = G( b, a ) = linalg::dot( dp_pspace_->Z[a], dp_pspace_->Z[b] );
        Eigen::SelfAdjointEigenSolver< Eigen::MatrixXd > es( G );
        const double    emax = es.eigenvalues().maxCoeff();
        Eigen::VectorXd inv( m );
        for ( int i = 0; i < m; i++ )
            inv( i ) = es.eigenvalues()( i ) > 1e-12 * emax ? 1.0 / es.eigenvalues()( i ) : 0.0;
        dp_pspace_->Ginv = es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose();
    }

    double dp_pfraction( const linalg::VectorW1Scalar< ScalarType >& e )
    {
        const int       m = static_cast< int >( dp_pspace_->Z.size() );
        Eigen::VectorXd c( m );
        for ( int i = 0; i < m; i++ )
            c( i ) = linalg::dot( dp_pspace_->Z[i], e );
        return c.dot( dp_pspace_->Ginv * c ) / std::max( 1e-300, double( linalg::dot( e, e ) ) );
    }

    void dp_enable_tracking( const linalg::VectorW1IsoW2W1< ScalarType >& ref, const std::string& outdir )
    {
        dp_setup();
        dp_build_spaces();
        dp_build_pspace();
        const int vl = velocity_level_, pl = pressure_level_;
        dp_ref_ = std::make_unique< linalg::VectorW1IsoW2W1< ScalarType > >(
            "dp_ref", *domains_[vl], *domains_[pl], ownership_mask_[vl], ownership_mask_[pl] );
        linalg::assign( *dp_ref_, ref );
        if ( rotations_ )
            rotations_->project( dp_ref_->block_1() );
        auto& A = K_->block_11();
        linalg::apply( A, dp_ref_->block_1(), dp_t_[0] );
        dp_ref_unorm_A_ = std::sqrt( double( linalg::dot( dp_ref_->block_1(), dp_t_[0] ) ) );
        linalg::VectorW1Scalar< ScalarType > ones( "dp_ones", *domains_[pl], ownership_mask_[pl] );
        linalg::assign( ones, ScalarType( 1 ) );
        const double pm = linalg::dot( dp_ref_->block_2(), ones ) / linalg::dot( ones, ones );
        linalg::lincomb( dp_ref_->block_2(), { 1.0, -pm }, { dp_ref_->block_2(), ones } );
        dp_ref_pnorm_ = std::sqrt( double( linalg::dot( dp_ref_->block_2(), dp_ref_->block_2() ) ) );
        // fractions of the reference solution itself
        {
            const auto fr = dp_fractions( dp_t_[0], dp_ref_unorm_A_ * dp_ref_unorm_A_ );
            logroot << "[dp] reference velocity: A-norm " << dp_ref_unorm_A_ << ", fraction defl/tor2/pol1/rscan";
            for ( const double f : fr )
                logroot << " " << f;
            logroot << std::endl;
        }
        if ( mpi::rank() == 0 )
        {
            dp_track_csv_.open( outdir + "/track.csv" );
            dp_track_csv_ << std::setprecision( 10 ) << "solve,iteration,rel_res,err_u_A_rel,err_p_rel,pfrac_deg01";
            for ( const auto& S : dp_spaces_ )
                dp_track_csv_ << ",frac_" << S.name;
            dp_track_csv_ << "\n";
        }
        if ( use_float_basis_ )
        {
            logroot << "[dp] tracking needs the double FGMRES, not enabled" << std::endl;
            return;
        }
        stokes_fgmres_double_->set_iterate_callback(
            [this]( const int it, const linalg::VectorW1IsoW2W1< ScalarType >& xk, const double rel ) {
                dp_track( it, xk, rel );
            } );
    }

    void dp_track( const int it, const linalg::VectorW1IsoW2W1< ScalarType >& xk, const double rel )
    {
        if ( it == 1 )
            dp_track_solve_++;
        const int pl = pressure_level_;
        auto&     A  = K_->block_11();
        auto&     e  = dp_t_[4];
        auto&     Ae = dp_t_[5];
        linalg::lincomb( e, { 1.0, -1.0 }, { xk.block_1(), dp_ref_->block_1() } );
        if ( rotations_ )
            rotations_->project( e );
        linalg::apply( A, e, Ae );
        const double eA = linalg::dot( e, Ae );
        const auto   fr = dp_fractions( Ae, eA );
        linalg::VectorW1Scalar< ScalarType > ep( "dp_ep", *domains_[pl], ownership_mask_[pl] );
        linalg::VectorW1Scalar< ScalarType > ones( "dp_ones", *domains_[pl], ownership_mask_[pl] );
        linalg::assign( ones, ScalarType( 1 ) );
        linalg::lincomb( ep, { 1.0, -1.0 }, { xk.block_2(), dp_ref_->block_2() } );
        const double pm = linalg::dot( ep, ones ) / linalg::dot( ones, ones );
        linalg::lincomb( ep, { 1.0, -pm }, { ep, ones } );
        const double epn = std::sqrt( double( linalg::dot( ep, ep ) ) );
        const double pf  = dp_pfraction( ep );
        if ( mpi::rank() == 0 )
        {
            dp_track_csv_ << dp_track_solve_ << "," << it << "," << rel << "," << std::sqrt( std::max( eA, 0.0 ) ) / dp_ref_unorm_A_
                          << "," << epn / dp_ref_pnorm_ << "," << pf;
            for ( const double f : fr )
                dp_track_csv_ << "," << f;
            dp_track_csv_ << "\n";
            dp_track_csv_.flush();
        }
    }
