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

