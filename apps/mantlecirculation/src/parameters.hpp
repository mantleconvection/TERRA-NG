#pragma once
#include "util/s20_config.hpp"
#include <cmath>

#include <string>
#include <variant>

#include "util/cli11_config.hpp" // Custom formatter
#include "util/cli11_helper.hpp"
#include "util/info.hpp"
#include "util/result.hpp"
namespace terra::mantlecirculation {

using ScalarType          = double;
constexpr float epsilon_f = std::numeric_limits< float >::epsilon();

struct MeshParameters
{
    int refinement_level_mesh_min   = 1;
    int refinement_level_mesh_max   = 4;
    int refinement_level_subdomains = 0;

    // Nondimensional radii
    double radius_min = 0.5;
    double radius_max = 1.0;
    // Dimensional radii in meter
    double radius_surface_m   = 6371000.0;
    double radius_cmb_m       = 3480000.0;
    double mantle_thickness_m = 2891000.0;

    // Anisotropic mesh refinement
    // Radial diamond level is set to (refinement_level_mesh_* + radial_extra_levels)
    // at every MG level, so the full hierarchy stays consistent
    // (both axes halve per step).
    // lat_sdr/rad_sdr >= 0 overrides refinement_level_subdomains per axis.
    int radial_extra_levels = -1;
    int lat_sdr             = -1;
    int rad_sdr             = -1;

    /// Selector for the radial-shell distribution.  All non-uniform variants
    /// use a tanh map (see grid::shell::make_tanh_*_cluster) parameterised by
    /// `radial_cluster_k`; `radial_cluster_k <= 0` collapses each variant to
    /// the uniform distribution.
    enum class RadialDistribution
    {
        UNIFORM,      ///< equispaced shells (default).
        TANH_BOTH,    ///< both-side clustering at CMB and surface.
        TANH_CMB,     ///< one-side clustering at the inner boundary (CMB).
        TANH_SURFACE, ///< one-side clustering at the outer boundary (surface).
    };

    RadialDistribution radial_distribution = RadialDistribution::UNIFORM;
    double             radial_cluster_k    = 1.0;
};

struct PlateParameters
{
    bool apply_plate_velocities     = false;
    bool interpolate_plates_in_time = true;
    int  initial_plate_age          = 400;
    int  final_plate_age            = 0;

    std::string plates_topologies_path = "../../../TERRA-NG/data/plates/Chen2025-tomopac/topologies_0-410Ma.geojson";
    std::string plates_reconstructions_path = "../../../TERRA-NG/data/plates/Chen2025-tomopac/TomoPAC2.rot";

    double plate_velocity_scaling = 1.0;
};
struct BoundaryConditionsParameters
{
    enum class VelocityBC
    {
        NO_SLIP,
        FREE_SLIP,
    };

    VelocityBC velocity_bc_cmb     = VelocityBC::NO_SLIP;
    VelocityBC velocity_bc_surface = VelocityBC::NO_SLIP;

    // Nondimensional temperatures
    double temperature_min = 0.0;
    double temperature_max = 1.0;
    // Dimensional temperatures in Kelvin
    double temperature_cmb_K     = 3800.0;
    double temperature_surface_K = 300.0;
    double delta_T_K             = temperature_cmb_K - temperature_surface_K;

    PlateParameters plate_parameters{};
};

/// Choice of viscosity law for the temperature-dependent viscosity field.
///   CONSTANT          : eta(T) = const (taken from `reference_viscosity`, optionally
///                       multiplied by a radial profile if `radial_profile_enabled`).
///   FRANK_KAMENETSKII : eta(T) = rmu^(0.5 - T)  (Zhong et al. 2008).  T in [0,1].
///                       Total cold/hot viscosity contrast = rmu (rmu = 1 → constant
///                       viscosity).  See `ViscosityParameters::rmu`.
enum class ViscosityLaw
{
    CONSTANT,
    FK_BENCHMARK,
    FK_TYPE1,
    FK_TYPE2,
    FK_TYPE3,
    ARRHENIUS
};

struct ViscosityParameters
{
    /// Viscosity law selector — see ViscosityLaw class above.
    ViscosityLaw law = ViscosityLaw::CONSTANT;

    /// Parameters for temperature- and depth-dependence of viscosity.
    /// Frank-Kamenetskii (FK) type laws -> eta = eta_ref * exp( -E_a ( T - x ) + V_a * depth ), with x either 0 (type 1), 0.5 (type 2) or T_mean(d) (type 3).
    /// For benchmarking, another FK-like law is available (Zhong et al. 2008): eta = rmu^( 0.5 - T ), with parameter activation_energy being used in place of rmu.
    /// Ignored when `law == CONSTANT`.
    /// Total viscosity contrast is O( e^activation_energy ) or O( activation_energy ) for FK_BENCHMARK.
    double activation_energy = 4.605;
    double activation_volume = 1.5;

    /// Path to the CSV file containing the radial viscosity profile.
    /// If empty, radially constant viscosity is assumed.
    std::string viscosity_profile_csv_path = "";

    /// CSV column name for the viscosity values
    std::string viscosity_profile_value_key = "Viscosity (Pa s)";

    double reference_viscosity = 1e23;
    double max_viscosity       = 1e25;
    double min_viscosity       = 1e19;
};

/// Initial temperature distribution.
///   POWER_LAW  : T_init from a radial power-law profile (legacy default).
///   CONDUCTIVE : T_init = analytic conduction profile (r_min*r_max/r - r_min) / D.
///                Use this in combination with a spherical harmonic perturbation for the standard mantle
///                convection benchmarks (Zhong et al. 2008 A/C cases).
///   FROM_FILE  : Custom T_init read from csv file with path set in 'Tref_profile_csv_path'.
enum class InitialTemperatureProfile
{
    POWER_LAW,
    CONDUCTIVE,
    FROM_FILE
};

/// Initial temperature perturbation.
/// Choice between random noise and a spherical harmonic perturbation pattern, defined with parameters 'sph_degree_l' and 'sph_order_m'.
/// SPHERICAL_HARMONICS_SUPERPOSITION: random superposition of all Y_l^m with 1 <= l <= 'sph_degree_l' and |m| <= min(l, 'sph_order_m').
/// Amplitudes for all cases are set with the parameter 'perturbation_amplitude', in fraction of global temperature difference.
enum class InitialPerturbation
{
    NOISE,
    SPHERICAL_HARMONICS,
    SPHERICAL_HARMONICS_SUPERPOSITION
};

struct InitialTemperatureParameters
{
    /// Selectors for the initial temperature distribution — see InitialTemperatureProfile and InitialPerturbation.
    InitialTemperatureProfile profile      = InitialTemperatureProfile::FROM_FILE;
    InitialPerturbation       perturbation = InitialPerturbation::SPHERICAL_HARMONICS_SUPERPOSITION;

    // Reference temperature from file
    std::string Tref_profile_csv_path  = "../../../TERRA-NG/data/radialprofiles/TemperatureProfile_3800K.csv";
    std::string Tref_profile_value_key = "Temperature (K)";

    double perturbation_amplitude = 5e-2;

    /// Spherical-harmonic perturbation degree l and order m (l >= 0, |m| <= l). Set l to 0 to
    /// disable the SH perturbation entirely (then perturbation_amplitude is ignored).
    int sph_degree_l = 16;
    int sph_order_m  = 16;

    /// Optional second spherical harmonic for combined modes (e.g. cubic symmetry
    /// T_perturb = Y_4^0 + (5/7) * Y_4^4).  Set sph_degree_l_2 > 0 to enable.
    /// The total perturbation is perturbation_amplitude * (Y_l1^m1 + sph_factor_2 * Y_l2^m2).
    int    sph_degree_l_2 = 0;
    int    sph_order_m_2  = 0;
    double sph_factor_2   = 0.0;
};

// PDA parameters
struct PDAParameters
{
    // Mineralogical lookup-table to derive thermodynamic quantities
    // (density, expansivity, specific heat capacity) directly from (T,p).
    // Used for PDA compressibility, currently only density is extracted.
    std::string mintable_path = "";

    double rayleigh_number_pda = 1.0;

    std::string pressure_profile_csv_path  = "";
    std::string pressure_profile_value_key = "Pressure (Pa)";

    // Lookup-table dimensions
    // Pressure should be in col 0, temperature in col 1.
    // It is also assumed that the table varies fastest in temperature.
    int    table_density_col = 2;     // density column #
    int    table_nP          = 1401;  // number of pressure steps
    int    table_nT          = 1001;  // number of temperature steps
    double table_min_P       = 0.0;   // minimum pressure
    double table_min_T       = 300.0; // minimum temperature
    double table_dP          = 1e8;   // pressure increment
    double table_dT          = 4.0;   // temperature increment
};

// Work in progress
enum class CompressibleForm
{
    TALA,
    PDA,
    PDA_ENTROPY
};

struct PhysicsParameters
{
    double gravity = 9.81;

    // Non-dimensional numbers
    double rayleigh_number    = 1e5;
    double peclet_number      = 1.0;
    double dissipation_number = 1.0;
    double h_number           = 1.0;

    double thermal_diffusivity_dim    = 1.0;
    double thermal_diffusivity_nondim = 1.0;
    double characteristic_velocity    = 1e-10; // diffusive velocity

    double reference_density      = 4500;
    double surface_density_dim    = 3300;
    double surface_density_nondim = 1.0;

    double thermal_expansivity    = 2.5e-5;
    double thermal_conductivity   = 3.0;
    double specific_heat_capacity = 1230;
    double grueneisen_parameter   = 1.1;

    bool   internal_heating      = false;
    double internal_heating_rate = 3e-12;

    bool   shear_heating               = false;
    double shear_heating_limiter_depth = 100.0;

    bool             compressible      = false;
    CompressibleForm compressible_form = CompressibleForm::TALA;

    double calc_cm_per_year = 3e-4; // from non-dim velocity to cm/a
    double calc_time_Ma     = 1e6;  // from non-dim time to Ma
    double calc_heatflow_TW = 1;    // from non-dim heatflow to TW

    // Parameter radial profiles
    std::string density_profile_csv_path = "";
    std::string alpha_profile_csv_path   = "";
    std::string cp_profile_csv_path      = "";

    std::string radial_profiles_radii_key = "Radius (m)";
    std::string density_profile_value_key = "rho (kg/m^3)";
    std::string alpha_profile_value_key   = "alpha (1/K)";
    std::string cp_profile_value_key      = "Cp (J/kg K)";

    ViscosityParameters          viscosity_parameters{};
    InitialTemperatureParameters initial_temperature{};
    PDAParameters                pda_parameters{};
};

/// Storage/working precision of the velocity-block multigrid V-cycle preconditioner.
/// The outer Stokes FGMRES, block preconditioner and operators stay double; only the
/// MG hierarchy (operators, smoothers, transfers, coarse solve, level vectors) runs in
/// this precision, with convert at the preconditioner boundary. Lower precision trims
/// the MG memory; the outer double Krylov solve absorbs the preconditioner inexactness.
enum class MGPrecision
{
    DOUBLE,
    FLOAT,
    HALF,
};

struct StokesSolverParameters
{
    /// If > 0, a solve also stops once |r| <= krylov_rhs_relative_tolerance * |f|. This keeps warm-started solves
    /// (whose |r0| shrinks as the time step settles) from chasing |r0|-relative targets into the slowly converging
    /// part of the spectrum, ~3e-10 |f| at the MT256 production state.
    double krylov_rhs_relative_tolerance = 0.0;
    int    krylov_restart            = 100;
    int    krylov_max_iterations     = 10;
    double krylov_relative_tolerance = 1e-6;
    double krylov_absolute_tolerance = 1e-12;

    int viscous_pc_num_vcycles                 = 1;
    int viscous_pc_chebyshev_order             = 2;
    int viscous_pc_num_smoothing_steps_prepost = 2;
    int viscous_pc_num_power_iterations        = 10;
    /// (agent MF) velocity V-cycle smoother of the block preconditioner: Chebyshev interval factors x power estimate,
    /// order / sweeps on the finest level only (-1: as on all levels).
    double viscous_pc_cheby_lmin       = 0.1;
    double viscous_pc_cheby_lmax       = 1.5;
    int    viscous_pc_cheby_fine_order = -1;
    int    viscous_pc_fine_steps       = -1;
    bool   viscous_pc_zero_guess       = false; ///< velocity V-cycle called with x = 0 (block preconditioner)

    /// Iteration cap of the coarse-grid CG of the velocity multigrid.
    int coarse_max_iterations = 50;

    /// Bring the whole preconditioner (coarse-level viscosity by arithmetic averaging, smoother
    /// diagonals and eigenvalue bounds, Schur pressure mass, deflation space) in line with the
    /// fine-level viscosity every time it is updated. Off: the preconditioner keeps the radial
    /// viscosity profile it was built with.
    bool refresh_preconditioner_viscosity = true;

    /// > 0: the velocity preconditioner is this many GCR steps on A, each preconditioned by the V-cycle.
    int viscous_pc_gcr_steps = 0;
    /// Rotation deflation of the velocity preconditioner (needs viscous_pc_gcr_steps > 0): relative
    /// heights in (0, 1) of the radial hat functions that multiply the three rigid rotations, e.g.
    /// "0.75,0.8125,0.875,0.90625,0.9375,0.96875" (18 fields). Empty: off.
    std::string velocity_deflation_nodes = "";

    /// > 0: the Schur preconditioner is this many Chebyshev steps on B A~^-1 G (A~^-1 = one V-cycle with
    /// schur_inner_smoothing_steps smoothing steps), preconditioned by M^-1 (+ alpha L^-1, see below).
    /// 0: the lumped inverse-viscosity pressure mass M^-1 alone.
    int    schur_chebyshev_steps       = 0;
    double schur_chebyshev_lambda_max  = 2.6;
    double schur_chebyshev_ratio       = 10.0;
    int    schur_inner_smoothing_steps = 1;
    /// > 0: add alpha L^-1 to M^-1, L = B M_u^-1 G (viscosity-free pressure Laplacian) on the pressure
    /// level minus schur_laplacian_depth, solved by this many CG steps. alpha = schur_laplacian_weight
    /// * b^T M^-1 b / b^T L^-1 b of the first right-hand side after each viscosity update.
    int    schur_laplacian_iterations = 0;
    int    schur_laplacian_depth      = 2;
    double schur_laplacian_weight     = 0.2;

    /// Component study options (all off by default).
    /// Schur mass weighting: 0 = lumped 1/eta mass (default), 1 = lumped mass with the constant weight mean(1/eta),
    /// 2 = scaled identity (constant diagonal = mean of the mode-1 lumped mass).
    int    schur_mass_mode = 0;
    /// > 0: the Schur preconditioner is a CG solve of B A^-1 G p = b (to schur_exact_tolerance, at most this many
    /// steps), preconditioned by the mass preconditioner, with A^-1 by PCG + V-cycle to velocity_exact_inner_tolerance.
    int    schur_exact_iterations = 0;
    double schur_exact_tolerance  = 1e-6;
    /// > 0: the velocity block is A^-1 by PCG + V-cycle to this relative tolerance (replaces V-cycle / GCR).
    double velocity_exact_tolerance       = 0;
    double velocity_exact_inner_tolerance = 1e-10;
    /// Block-diagonal instead of block-triangular outer preconditioner.
    bool   block_diagonal = false;

    /// Weighted BFBT Schur approximation (Rudi, Stadler, Ghattas 2017), all off by default.
    /// N > 0: the base Schur preconditioner P (the 1/eta mass, also inside the Schur Chebyshev iteration and the
    /// exact Schur CG) is replaced by S^-1 ~ K_l^-1 (B C^-1 A D^-1 G) K_r^-1, K_r = B D^-1 G, K_l = B C^-1 G,
    /// each K solve by N CG steps.
    int    schur_bfbt_iterations = 0;
    /// Weight D (= C unless the boundary factors differ): 0 = diag(A), 1 = lumped velocity mass, 2 = lumped mass
    /// x nodal sqrt(eta), 3 = lumped mass x eta, 4 = w-BFBT: M~_u(sqrt(eta))_ii = int sqrt(eta)_h phi_i.
    int    schur_bfbt_scaling = 0;
    /// Boundary amplification a_l (C) / a_r (D) of the weight in the element layer at Dirichlet boundaries
    /// (paper Section 5); schur_bfbt_boundary_freeslip = 1: at free-slip boundaries too.
    double schur_bfbt_boundary_left     = 1.0;
    double schur_bfbt_boundary_right    = 1.0;
    int    schur_bfbt_boundary_freeslip = 0;
    /// > 0: the CG of a K solve stops at this relative residual (schur_bfbt_iterations is then the maximum).
    double schur_bfbt_rtol = 0.0;
    /// K-solve preconditioner: 0 = diagonal, 2 = V-cycle on the BFBT operators K_l = B_l W_l^-1 G_l
    /// rediscretised on every level pair (Chebyshev(2) smoothing with schur_bfbt_mg_smoothing steps).
    int    schur_bfbt_mg           = 0;
    int    schur_bfbt_mg_smoothing = 1;
    int    schur_bfbt_mg_coarsest  = 0; ///< coarsest pressure level index of that V-cycle
    /// Coarse-level weights of that V-cycle (scaling 4): 0 = sqrt of the coarsened viscosity, 1 = 1 / arithmetic mean,
    /// 2 = 1 / geometric mean of the fine 1/sqrt(eta), averaged level by level (agent K's fix: with 0 the cycle diverges
    /// as a stationary iteration). Coarsest-level PCG: at most schur_bfbt_mg_coarse_its steps to schur_bfbt_mg_coarse_rtol.
    int    schur_bfbt_kcoarse_weight  = 0;
    /// (agent W) scaling 5: W_ii = m_i x mean of eta^beta over the support of phi_i (wsmooth averaging passes, mean kind wmean
    /// 0 arithmetic / 1 geometric / 2 harmonic); scaling 6: W = diag(A). Separate left weight C: scaling_left / beta_left
    /// (-1 = as the right weight D). wcoarse 1: coarse K-level weights from the fine viscosity (scaling 5).
    double schur_bfbt_beta          = 0.5;
    int    schur_bfbt_wsmooth       = 1;
    int    schur_bfbt_wmean         = 0;
    int    schur_bfbt_scaling_left  = -1;
    double schur_bfbt_beta_left     = -1.0;
    int    schur_bfbt_wcoarse       = 0;
    double schur_bfbt_kcoarse_power   = 2.0; ///< kcoarse-weight 3: power p of the mean (avg c^p)^(1/p)
    int    schur_bfbt_kmode           = 0;   ///< 0 = CG K solves, 1 = stationary (iterations 1: one plain V-cycle)
    int    schur_bfbt_mg_fine_order   = -1;  ///< Chebyshev order on the finest K level (-1: 2)
    int    schur_bfbt_mg_zero_guess   = 0;   ///< 1: pre-smoothers skip A x (x = 0)
    int    schur_bfbt_mg_coarse_its   = 30;
    int    schur_bfbt_mg_fine_smoothing = -1; ///< agent F: smoothing steps on the finest K level (-1: mg_smoothing)
    /// (agent MF) K V-cycle smoother: Chebyshev interval factors, order on non-finest levels, power iterations
    double schur_bfbt_mg_lmin      = 0.1;
    double schur_bfbt_mg_lmax      = 1.5;
    int    schur_bfbt_mg_order     = -1;
    int    schur_bfbt_mg_power_its = 20;
    double schur_bfbt_mg_coarse_rtol  = 1e-3;
    /// N > 0: before the first solve, compare the mass and BFBT preconditioners with S = B A^-1 G
    /// (A solved with N V-cycles) on seven smooth pressure modes, plus a discrete-gradient check.
    int    schur_bfbt_selftest = 0;
    /// agent HB: N > 0: before the first solve, N-step PCG-Lanczos on the TRUE Schur complement S = B A^-1 G
    /// (A^-1 by PCG + V-cycle to schur_ritz_diag_atol) from a pseudo-random pressure, preconditioned by the
    /// lumped 1/eta pressure mass and (if configured) the base Schur preconditioner (w-BFBT): logs the extreme
    /// Ritz values of P S and the PCG residual history.
    int    schur_ritz_diag      = 0;
    double schur_ritz_diag_atol = 1e-7;
    /// agent HB: 1 = lumped 1/eta pressure mass of the block Schur preconditioner integrated on the VELOCITY level
    /// (fine 1/eta, then restricted, as the mono cycle does) instead of 1/eta of the arithmetically coarsened viscosity.
    int    schur_mass_fine = 0;
    /// N > 0: estimate lambda_max(P S~) of the Schur Chebyshev iteration by N power iterations after every
    /// viscosity refresh and log it; with schur_chebyshev_lambda_max <= 0 the bound is 1.1 x that estimate.
    int    schur_chebyshev_power_iterations = 0;
    /// agent S: N > 0: log the Ritz values of P S~ from N PCG steps on S~ after every refresh; ritz_bound 1: Chebyshev
    /// lambda_max = ritz_factor x the largest Ritz value.
    int    schur_chebyshev_ritz_steps  = 0;
    int    schur_bfbt_no_penalty = 0; ///< agent S: BFBT middle operator A without the fs/fs rotation penalty
    int    schur_inner_project_rotations = 0; ///< agent S: project rigid rotations out of the S~ V-cycle output (fs/fs)
    int    schur_chebyshev_ritz_bound  = 0;
    double schur_chebyshev_ritz_factor = 1.1;

    /// Replace the block preconditioner by one all-at-once multigrid cycle on the Stokes system
    /// (inexact-Uzawa smoothing, K-cycle on the level below the finest, see monolithic_stokes_multigrid.hpp),
    /// followed by the velocity deflation of velocity_deflation_nodes. Needs mg_precision double and no
    /// MG agglomeration. The smoother is the velocity V-cycle's Chebyshev smoother.
    bool   mono_multigrid                = true;
    int    mono_coarse_sweeps            = 4;   ///< Uzawa sweeps on the coarsest level
    /// (agent MF) hybrid: with the block preconditioner AND mono set up, outer call k uses the mono cycle if
    /// k % hybrid_mono_period < hybrid_mono_count, else the block solve (period 0: always mono).
    bool   deflation_skip_residual       = false; ///< agent MC (ported): deflation does not update the residual
    bool   deflation_float_z             = false; ///< agent MC (ported): deflation basis in single precision
    int    hybrid_mono_period            = 0;
    int    hybrid_mono_count             = 1;
    int    mono_smoother_order           = -1;  ///< -1: viscous_pc_chebyshev_order
    int    mono_smoother_steps           = -1;  ///< -1: viscous_pc_num_smoothing_steps_prepost
    double mono_smoother_lmin            = 0.1;
    double mono_smoother_lmax            = 1.5;
    int    mono_kcycle_steps             = 3;   ///< GCR steps of the K-cycle (0: plain V-cycle)
    int    mono_pressure_chebyshev_steps = 1;   ///< Chebyshev steps of the pressure update per sweep
    double mono_pressure_lambda_max      = 0.5; ///< fixed upper bound of the spectrum of M^-1 B A~^-1 G
    double mono_pressure_chebyshev_ratio = 10.0;
    /// Comma-separated per-level pressure lambda_max of the mono smoother, velocity level 1 (coarsest) first;
    /// missing / non-positive entries fall back to mono_pressure_lambda_max.
    std::string mono_pressure_lambda_levels = "";
    std::string mono_smoother_lmin_levels = "";
    std::string mono_smoother_lmax_levels = "";
    double      mono_plam_est             = 0;
    int         mono_plam_est_its         = 10;
    int         mono_plam_est_min_level   = 1;
    int         mono_plam_est_floor       = 0;
    double      hc_auto_contrast          = 0;
    int         hc_auto_double_mono       = 0; ///< (GN) 1: the auto-double cycle is the original double Mono (mono_float 0 path), not MonoLowPrec<double>
    int         hc_auto_double_gca_gate   = 0; ///< (GN) 1: no auto-double while the GCA switch has raised the Galerkin levels
    double      hc_lrr_gca                = 0; ///< (GN) free slip: raise GCA when the layer-mean radial viscosity ratio exceeds this (0 off)
    int         hc_lrr_gca_offset         = 2; ///< ... to fine - offset
    double      hc_auto_double_lrr        = 0; ///< (GN) also double when the layer-mean radial ratio exceeds this (0 off)
    int         s2_gates                  = 1; ///< (search2 CLEAN-R r5) measured-property gates A+B, see stokes_solver.hpp (0 off)
    double      hc_kdfast_lat             = 10; ///< (HS) free slip: interior-only kd probing while the lateral neighbour ratio < this (0 off)
    double      hc_auto_double            = 0; ///< (GN, GEN v3) float mono cycle -> double cycle: 0 off, >0 contrast threshold, -1 whenever robust mode is on
    double      hc_auto_nbr               = 0;  ///< (GN, HC) > 0: GCA up to hc_robust_gca_max_level while max neighbour eta ratio > this
    int         hc_robust_gca_max_level   = -1;
    double      hc_auto_nbr_rad           = 0;
    double      hc_tier3_contrast         = 0;  ///< agent GC: > 0: GCA up to fine - offset while the viscosity contrast > this
    int         hc_tier3_fs_offset        = 1;
    int         hc_tier3_pl_offset        = 2;
    int         gc_gca_min_level          = 0;  ///< agent GC: Galerkin only on mesh levels >= this  ///< (GN, HC) > 0: GCA switch also when the radial neighbour ratio > this
    int         hc_nbr_mode               = 0;  ///< (GN, HC) 0: max(lateral, radial) neighbour ratio, 1: lateral only
    double      hc_auto_theta             = 0;  ///< (GN, HC) > 0: kd-theta-levels only while contrast > this (else with kd)
    double      hc_auto_geo               = 0;  ///< (GN, HC) > 0: coarse viscosity mean hc_robust_coarse_mean while contrast > this
    int         hc_robust_coarse_mean     = 1;
    int         hc_robust_pstep_ahat      = -1;
    int         hc_robust_fine_pre        = -1;
    int         hc_robust_fine_post       = -1;
    int         hc_robust_fine_steps      = -1;
    int         hc_robust_low_pre         = -1;
    int         hc_robust_low_post        = -1;
    int         hc_robust_coarse_space    = 0;  ///< (GN, HC) 1: --stokes-coarse-space-* correction only in robust mode
    int         mono_pmass_mean           = 0;
    int         mono_line_mode            = 0;
    int         mono_line_levels          = 1;
    int         mono_line_seg             = 0;
    int         mono_pstep_ahat           = 0;
    int         mono_hg_mode = 0, mono_hg_dirs = 1, mono_hg_min_level = 1, mono_hg_steps = 1, mono_hg_envlevel = 0, mono_hg_pstep = 0, mono_defl_pre = 0;
    double      mono_hg_damp = 1.0;
    int         mono_pstep_ahat_levels    = 1;
    double      mono_pstep_ahat_scale     = 1.0;
    int         mono_pre_mode             = 0;
    int         mono_post_mode            = 0;
    int         mono_fine_pre_sweeps      = -1;
    int         mono_fine_post_sweeps     = -1;
    int         gca_max_level             = 1000;
    /// Hybrid of the mono cycle M and the block-triangular preconditioner T (whatever the block options
    /// configure, e.g. w-BFBT), applied multiplicatively within one outer iteration (r = b - K x between stages):
    /// 0 off (M only); 1 M then T; 2 T then M; 3 M then a pressure-only P22 correction plus velocity update
    /// with the finest mono smoother; 4 M then pressure-only P22 correction (no velocity update);
    /// 5 M then a lower-upper block correction (P11, P22, P11); 6 M then T then M (symmetric).
    int    mono_hybrid                   = 0;
    /// Finest-level Uzawa pressure step of the mono cycle preconditioned by the block Schur preconditioner (w-BFBT)
    /// instead of the 1/eta mass: bound lambda (>0 fixed) or factor x power estimate; sweeps 0 both, 1 pre, 2 post.
    double hourglass_c            = 0.3; ///< agent BF-C: 1-point wedge hourglass control C in EpsDivDiv (0 off, preprint value 0.3)
    int    precond_no_penalty     = 1; ///< agent MP: fs/fs rotation penalty off in preconditioner operators (1: not on the coarsest level, 2: all)
    int    mono_fine_bfbt         = 0;
    // agent MB: ceiling (exact S~ pressure step by PCG) and bound-free (1-D fitted) pressure steps of the mono smoother
    int    mono_exact_its           = 0;
    int    mono_exact_min_level     = 1000;
    int    mono_exact_max_level     = 1000;
    int    mono_ls_min_level        = 1000;
    int    mono_ls_max_level        = -1;
    int    mono_ls_mode             = 2;
    double mono_ls_scale            = 1.0;
    double mono_exact_rtol          = 1e-3;
    double mono_exact_omega         = 0.7;
    int    mono_adaptive            = 0;
    int    mono_adaptive_min_level  = 1000;
    double mono_adaptive_damping    = 0.7;
    int    mono_log_calls           = 0;
    int    mono_bs_min_level        = 1000; ///< Braess-Sarazin control: Jacobi velocity smoother c D on levels >= this
    double mono_bs_c                = 1.0;
    int    mono_bs_power            = 30;
    int    mono_sweeps              = 1;
    int    mono_diag                = 0;
    int    gc_scaled_transfer       = 0;   ///< agent GC: lateral-midpoint scaled velocity transfer (exact rigid rotations)   ///< agent GC: project rigid rotations out of every coarse rhs / correction (fs/fs)
    int    gc_gca_rfix              = 1;   ///< agent GC: GCA element P radial coarse-index fix   ///< agent GC: lateral-midpoint scaled velocity transfer (exact rigid rotations)   ///< agent GC: project rigid rotations out of every coarse rhs / correction (fs/fs)
    int mono_kmg = 0;
    int mono_kmg_min_level = 2;
    int mono_kmg_fixed = 0;
    double mono_kmg_omega = 1.0;
    double mono_kmg_wscale = 1.0;
    int mono_kmg_order = 2;
    int mono_kmg_steps = 1;
    double mono_kmg_ratio = 10;
    double mono_kmg_margin = 1.2;
    int mono_kmg_coarse_its = 50;
    double mono_kmg_coarse_rtol = 1e-3;
    double mono_kmg_cpow = 0;
    // agent BF-C: coarse-level w-BFBT pressure step of the mono cycle (see MonoSettings::cb_*)
    int mono_cb_max_level = 0;
    int mono_cb_min_level = 1;
    double mono_cb_cpow = 128;
    double mono_cb_factor = 1.5;
    double mono_cb_ratio = 10;
    int mono_cb_power = 10;
    int mono_cb_coarse_its = 30;
    double mono_cb_coarse_rtol = 1e-2;
    int mono_cb_kcycles = 1;
    int mono_cb_fit = 0;
    double mono_cb_damping = 0.7;
    int mono_coarsest_level = 1;
    int mono_low_pre_sweeps = 2;
    int mono_low_post_sweeps = 2;
    int mono_low_max_level = 4; ///< (GN/HS) low sweeps only on vl <= min(fine-2, this)
    int mono_kd_min_level = 1;
    int mono_kd_max_level = 1000;
    double mono_kd_theta = 0.5;
    std::string mono_kd_theta_levels = "1";
    double hc_lat_gate = 0; ///< (GN, GEN, SC rule) > 0: fine kd theta levels only while the lateral neighbour ratio > this
    int one_fs_robust = 0; ///< (GN, GEN) one-solver: 1 = robust mode always on for free slip at both boundaries
    int one_solver = 2; ///< (GN, GEN) 1: the TARGET-GEN solver: robust-mode auto switches, relative levels, BC-dependent free-slip set
    int mono_kd_relative = 1; ///< (GN, HC) 1: kd-min/max-level are offsets below the fine velocity level (fine - n; max >= 1000: no cap), kd-theta-levels lists fine, fine-1, ...; also --stokes-hc-robust-gca-max-level n = fine mesh level - n
    int    mono_kd_fast  = 3; ///< agent HB: 1 = probe only subdomain-interior nodes (27 probes), band nodes copy the ratio of the nearest interior node
    int mono_kd_layers = 0;
    double mono_kd_lambda = -1;
    double mono_kd_lambda_floor_s = 1.2; ///< agent HB: floor scale s, bound = max(s, estimate ratio) x fixed
    int    mono_kd_lambda_floor = 1; ///< (GC) 1: estimated kd bound only raises the fixed one
    int mono_coarse_smoother_order = 2;
    int mono_fused_residual = 1;
    int mono_float = 1; ///< T10K: 1 = monolithic multigrid cycle in single precision (outer FGMRES stays double)
    int mono_coarse_smoother_steps = 1;
    int mono_fine_smoother_order = -1;
    int mono_fine_smoother_steps = -1;
    double mono_fine_bfbt_lambda  = 0;
    double mono_fine_bfbt_factor  = 1.2;
    int    mono_fine_bfbt_power   = 10;
    int    mono_fine_bfbt_sweeps  = 0;
    double mono_hybrid_damping           = 1.0; ///< scale of the second-stage correction
    int    mono_hybrid_log               = 0;   ///< log |r_u|, |r_p| after every stage of the first N applications

    /// Run the vector kernels and grid transfers without a host fence after each kernel and fuse the
    /// per-component vector kernels (see kernels::common::vec_fence()). Needs an in-order device queue.
    bool async_vector_kernels = true;

    /// Free-slip/free-slip only: weight of the rigid-rotation penalty eps * sum_k (m_k . u) m_k added to the
    /// viscous block on the fine and intermediate levels, and on the coarsest level (solved by PCG, where a full
    /// penalty keeps the system non-singular without polluting any smoother bound).
    double penalty_epsilon        = 1e-7;
    double penalty_epsilon_coarse = 1.0;
    /// fs/fs: append the three global rigid rotations to the velocity deflation space.
    bool deflate_rigid_rotations = false;
    /// fs/fs: also project the rigid rotations out of the velocity block of the Stokes operator output,
    /// i.e. solve P K P u = P f (zero net rotation as a constraint).
    bool rotation_free_operator = false;
    /// Append 34 low-degree velocity fields (degree 1-2 poloidal, degree 2 toroidal) to the deflation space.
    bool low_degree_deflation = false;
    /// fs/fs: Galerkin coarse space of low-degree fields for the whole Stokes system, applied around the outer
    /// preconditioner (block or monolithic): psi_j(r) times real spherical harmonics of degree 1..coarse_space_lmax,
    /// psi_j = radial hats on coarse_space_nodes (relative height, first 0, last 1; empty = off). Kinds (letters):
    /// t = tangential poloidal psi grad_h Y, r = radial psi Y n (interior hats), o = toroidal psi n x grad_h Y
    /// (degree >= 2), 1 = degree-1 toroidal without the lowest hat, p = pressure psi Y.
    /// Mode 1 = correction before the preconditioner, 2 = after, 3 = both. Rebuilt every coarse_space_rebuild
    /// viscosity refreshes.
    std::string coarse_space_nodes;
    int         coarse_space_lmax    = 2;
    std::string coarse_space_kinds   = "trop";
    int         coarse_space_mode    = 1;
    int         coarse_space_rebuild = 1;
    int         coarse_space_type    = 0; ///< 0 Galerkin Z^T K Z, 1 least squares (K Z)^T (K Z) (K symmetric)
    /// Coarse-level viscosity from the finer level: 0 arithmetic, 1 geometric, 2 harmonic full-weighting mean.
    int coarse_viscosity_mean = 1;
    /// search2 CLEAN-X (cx1): gate on free slip: fraction of fine nodes stiffer than s2_stiff_ratio x their radial-layer
    /// geometric mean above this value -> arithmetic coarse viscosity mean (0 off).
    double s2_stiff_gate = 5e-3;
    double s2_stiff_ratio = 100;
    double coarse_visc_radial_harmonic = 0; ///< (GC, GEN) > 0: coarse eta harmonic across radial fine layers whose lateral means differ by more than this ratio
    /// agent GC: cell-local (Q0) coarse viscosity for the coarse viscous operators: 0 off (nodal full weighting),
    /// 1 arithmetic (Galerkin energy of piecewise linear coarse fields), 2 geometric, 3 harmonic.
    int coarse_visc_q0 = 0;
    /// agent GC: Q0 coarse viscosity only on mesh levels <= this (absolute numbering).
    int coarse_visc_q0_max_level = 1000;
    /// agent GC: 1 = coarse mono pressure masses take 1/eta from the Q0 cells as well.
    int coarse_visc_q0_pmass = 0;
    /// agent GC: 1 = GCA levels run the fast stored-matrix kernel (baked hex matrices), 0 = slow generic path.
    int gca_fast = 1;
    int gca_pmass = 0;
    int gca_bc = 0;
    /// Outer FGMRES: LGMRES augmentation with this many previous cycle corrections (kept across solves).
    int krylov_augmentation = 0;

    /// Galerkin coarse-grid approximation mode for the multigrid preconditioner of the
    /// viscous Stokes block.
    ///   0 : disabled — coarse operators are re-discretised on every level (cheap setup,
    ///       but coarse smoothers see a different operator than the fine one).  Default.
    ///   1 : full GCA — store and assemble the full coarse-grid Galerkin matrices for
    ///       every coarse level.  Most robust setup; usually faster overall at high
    ///       viscosity contrast / variable viscosity.
    ///   2 : adaptive GCA — only store/assemble the coarse-grid matrices for elements
    ///       flagged by `GCAElementsCollector`, leaving the rest re-discretised.
    ///       Uses less memory than mode 1 but slightly less robust.
    int gca = 1;

    /// Per-descent agglomeration factors for the viscous MG preconditioner.
    /// Length must equal num_mg_levels - 1 (one factor per coarse descent step).
    /// Empty = classical MG, all levels on MPI_COMM_WORLD.
    /// Factor f > 1 at descent i means the comm shrinks by f ranks going from
    /// MG level max-i-1 to level max-i-2. Factor 1 = identity (no shrink).
    std::vector< int > viscous_pc_agglom_factors = {};

    // Low-memory mode: FP16 Krylov basis for the Stokes and energy solves, Stokes and
    // energy restart lowered -> 5, and a single pre/post velocity-MG smoothing step
    // (vs 2). These minimise the FGMRES workspace, the dominant memory term at high
    // dofs/GCD.
    bool low_mem = false;

    /// Store the outer FGMRES Krylov basis in single precision while the operator,
    /// preconditioner and orthogonalization stay double. Roughly halves the FGMRES
    /// workspace memory; convergence is unaffected (the operator never sees float).
    bool float_krylov_basis = false;

    /// Precision of the velocity-block multigrid V-cycle preconditioner (see MGPrecision).
    MGPrecision mg_precision = MGPrecision::DOUBLE;
};

/// Time-discretization scheme for the energy (temperature) equation.
///   SUPG : implicit SUPG-stabilised Galerkin advection-diffusion on the W1 mesh,
///          solved by FGMRES.  Unconditionally stable (dt only bounded by the
///          *advection* CFL for accuracy), so allows much larger dt at moderate Pe.
///          Linear-solver convergence degrades at high Pe (Ra >> 1e6).
enum class EnergySolverType
{
    SUPG,
    ENTROPY_VISCOSITY,
    MMOC,
};

/// How the MMOC foot-point reconstruction is bounded by the node range of its cell.
enum class MMOCCellLimiter
{
    CLIP,        ///< clip into the cell's node range
    Q1_FALLBACK, ///< replace an out-of-range value by the (clipped) Q1 value
    NONE,        ///< unbounded
};

struct EnergySolverParameters
{
    int    krylov_restart            = 5;
    int    krylov_max_iterations     = 100;
    double krylov_relative_tolerance = 1e-6;
    double krylov_absolute_tolerance = 1e-12;
    int    energy_substeps           = 1;

    /// Store the energy FGMRES Krylov basis in single precision (operator stays
    /// double). The energy advection-diffusion solve is well-conditioned and runs
    /// fine in reduced precision; this trims the energy FGMRES workspace.
    bool float_krylov_basis = false;

    /// Entropy-viscosity stabilization parameters (only used when
    /// `energy_solver == ENTROPY_VISCOSITY`).  Defaults match ASPECT.
    double ev_alpha_max = 0.078; ///< First-order upwind cap on ν_h (= 0.026·d in 3D).
    double ev_alpha_E   = 1.0;   ///< Residual-branch scale.

    /// If true, log global min/max/mean of the per-wedge ν_h field once per
    /// output_frequency to <outdir>/nu_h_stats.csv (timestep, min, max, mean).
    bool ev_dump_nu_h = false;

    /// MMOC parameters (only used when `energy_solver == MMOC`).
    int             mmoc_interpolation_width          = 6; ///< temperature stencil: 2 = Q1, 4 = cubic, 6 = quintic
    int             mmoc_velocity_interpolation_width = 2; ///< velocity stencil, same encoding
    MMOCCellLimiter mmoc_cell_limiter                 = MMOCCellLimiter::CLIP;

    EnergySolverType energy_solver = EnergySolverType::ENTROPY_VISCOSITY;
};

struct TimeSteppingParameters
{
    double cfl_number = 0.5;
    double t_end_Ma   = 100.0;
    double t_end      = 1.0;
    double dt_max_Ma  = 5.0;
    double dt_min_Ma  = 0.001;
    double dt_max     = 1.0;
    double dt_min     = 1.0;

    int max_timesteps         = 10;
    int initial_dt_ramp_steps = 20;

    int picard_iterations = 1;
};

struct IOParameters
{
    std::string outdir             = "output";
    bool        outfiles_overwrite = false;
    bool        output_pressure    = true;

    std::string xdmf_dir                = "xdmf";
    std::string radial_profiles_out_dir = "radial_profiles";
    std::string timer_trees_dir         = "timer_trees";

    bool        load_checkpoint = false;
    std::string checkpoint_dir;
    int         checkpoint_step     = -1;
    bool        continue_simulation = true;

    int  output_frequency = 1;
    bool output_per_Ma    = true;

    bool no_xdmf            = false;
    bool no_radial_profiles = false;
};

// This struct holds options that might be useful for debugging, benchmarking, etc., but are not intended to appear at the surface for 'standard' use.
struct DeveloperOptions
{
    bool nondimensional_input = false;
    bool output_dimensional   = true;

    // Some logging and parameter options
    bool extended_parameters = false; // If false, hide some of the parameters that are not relevant for 'standard' use.
    bool extended_diagnostics         = true; // Extended logging of solver diagnostics, memory footprint, etc.
    bool print_parameter_descriptions = true;

    // Free-slip normals consistent with the discrete gradient (Bᵀ·1); false: r̂.
    bool consistent_freeslip_normals = true;

    /// Abort threshold for the negative-temperature guard, in units of the nondimensional
    /// temperature. MMOC is semi-Lagrangian with a quintic reconstruction and therefore not
    /// monotone, so a small undershoot below T_min is expected and harmless; a strict
    /// "any negative value" test aborts healthy runs on it. The run stops once the minimum
    /// temperature falls below -negative_temperature_tolerance; the actual minimum is logged
    /// whenever it sets a new (negative) record, so a genuine blow-up stays visible.
    /// Set to 0 to restore the strict behaviour.
    double negative_temperature_tolerance = 1e-3;
};

struct Parameters
{
    MeshParameters               mesh_parameters;
    BoundaryConditionsParameters boundary_parameters;
    StokesSolverParameters       stokes_solver_parameters;
    EnergySolverParameters       energy_solver_parameters;
    PhysicsParameters            physics_parameters;
    TimeSteppingParameters       time_stepping_parameters;
    IOParameters                 io_parameters;
    DeveloperOptions             devel_parameters;

    std::string output_config_file;
};

struct CLIHelp
{};

inline void nondimensionalise( Parameters& prm )
{
    auto& phys     = prm.physics_parameters;
    auto& mesh     = prm.mesh_parameters;
    auto& boundary = prm.boundary_parameters;
    auto& devel    = prm.devel_parameters;
    auto& time     = prm.time_stepping_parameters;

    // Nondimensionalise, if not specified otherwise
    if ( !devel.nondimensional_input )
    {
        // --- Domain ---

        // Nondimensionalise radii with mantle thickness -- rescaled to unit sphere for output
        mesh.mantle_thickness_m = mesh.radius_surface_m - mesh.radius_cmb_m;
        mesh.radius_max         = mesh.radius_surface_m / mesh.mantle_thickness_m;
        mesh.radius_min         = mesh.radius_cmb_m / mesh.mantle_thickness_m;

        // --- Boundary conditions ---

        boundary.temperature_min = boundary.temperature_surface_K / boundary.delta_T_K;
        boundary.temperature_max = boundary.temperature_cmb_K / boundary.delta_T_K;

        // Surface density
        phys.surface_density_nondim = phys.surface_density_dim / phys.reference_density;

        // Viscosity limits
        phys.viscosity_parameters.reference_viscosity = std::clamp(
            phys.viscosity_parameters.reference_viscosity,
            phys.viscosity_parameters.min_viscosity,
            phys.viscosity_parameters.max_viscosity );
        phys.viscosity_parameters.max_viscosity /= phys.viscosity_parameters.reference_viscosity;
        phys.viscosity_parameters.min_viscosity /= phys.viscosity_parameters.reference_viscosity;

        // Shear heating limit
        phys.shear_heating_limiter_depth = phys.shear_heating_limiter_depth * 1000 / mesh.mantle_thickness_m;

        // Compute characteristic velocity and thermal diffusivity
        phys.characteristic_velocity =
            phys.thermal_conductivity /
            ( phys.reference_density * phys.specific_heat_capacity * mesh.mantle_thickness_m );

        phys.thermal_diffusivity_dim =
            phys.thermal_conductivity / ( phys.reference_density * phys.specific_heat_capacity );

        // Precompute conversion factors from non-dim to dimensional quantities
        phys.calc_cm_per_year = phys.characteristic_velocity * 60 * 60 * 24 * 365 * 100; // Velocity in cm/a

        phys.calc_time_Ma = mesh.mantle_thickness_m / ( phys.calc_cm_per_year * 1e4 ); // Time in Ma

        phys.calc_heatflow_TW =
            mesh.mantle_thickness_m * boundary.delta_T_K * phys.thermal_conductivity * 1e-12; // Heatflow in TW

        // Acount for plate velocity scaling
        if ( boundary.plate_parameters.apply_plate_velocities )
        {
            phys.calc_time_Ma /= boundary.plate_parameters.plate_velocity_scaling;
        }

        // Nondimensionalise time
        time.t_end  = time.t_end_Ma / phys.calc_time_Ma;
        time.dt_max = time.dt_max_Ma / phys.calc_time_Ma;
        time.dt_min = time.dt_min_Ma / phys.calc_time_Ma;

        // Compute nondimensional numbers
        // Rayleigh number = ( rho * alpha * g * L^3 * dT ) / ( eta * kappa )
        phys.rayleigh_number = ( phys.reference_density * phys.gravity * phys.thermal_expansivity *
                                 std::pow( mesh.mantle_thickness_m, 3 ) * boundary.delta_T_K ) /
                               ( phys.viscosity_parameters.reference_viscosity * phys.thermal_diffusivity_dim );

        // PDA Rayleigh number = ( rho_h * g * L^3 ) / ( eta * kappa )
        phys.pda_parameters.rayleigh_number_pda =
            ( phys.reference_density * phys.gravity * std::pow( mesh.mantle_thickness_m, 3 ) ) /
            ( phys.viscosity_parameters.reference_viscosity * phys.thermal_diffusivity_dim );

        // Peclet number = ( U * L ) / kappa -> should be 1
        phys.peclet_number = ( phys.characteristic_velocity * mesh.mantle_thickness_m ) / phys.thermal_diffusivity_dim;

        // Dissipation number = ( alpha * g * L ) / Cp
        phys.dissipation_number =
            ( phys.thermal_expansivity * phys.gravity * mesh.mantle_thickness_m ) / phys.specific_heat_capacity;

        // H-number = ( H * L ) / ( Cp * U * dT )
        phys.h_number = ( phys.internal_heating_rate * mesh.mantle_thickness_m ) /
                        ( phys.specific_heat_capacity * phys.characteristic_velocity * boundary.delta_T_K );
    }

    // else, take values directly from parameter file
    else
    {
        mesh.radius_max          = mesh.radius_surface_m;
        mesh.radius_min          = mesh.radius_cmb_m;
        boundary.temperature_min = boundary.temperature_surface_K;
        boundary.temperature_max = boundary.temperature_cmb_K;
        phys.h_number            = phys.internal_heating_rate;
        time.t_end               = time.t_end_Ma;
        time.dt_max              = time.dt_max_Ma;
        time.dt_min              = time.dt_min_Ma;

        phys.viscosity_parameters.reference_viscosity = std::clamp(
            phys.viscosity_parameters.reference_viscosity,
            phys.viscosity_parameters.min_viscosity,
            phys.viscosity_parameters.max_viscosity );

        phys.thermal_expansivity  = 1.0;
        phys.thermal_conductivity = 1.0;
        phys.reference_density    = 1.0;

        // Pe, Di, diffusivity should already be set to 1.
        // Ra is set through parameter file in this case.
    }
}

inline util::Result< std::variant< CLIHelp, Parameters > > parse_parameters( int argc, char** argv )
{
    Parameters parameters{};

    using util::add_flag_with_default;
    using util::add_option_with_default;

    // Minimal pre-parse to learn about --extended-parameters and --low-mem
    CLI::App pre{ "pre-parse" };
    add_flag_with_default( pre, "--extended-parameters", parameters.devel_parameters.extended_parameters )->group( "" );
    add_flag_with_default( pre, "--low-mem", parameters.stokes_solver_parameters.low_mem )->group( "" );
    pre.set_config( "--config" );
    pre.set_help_flag( "" );  //disable help-flag, so real app handles --help
    pre.allow_extras( true ); // ignore unrecognized command-line args

    try
    {
        pre.parse( argc, argv );
    }
    catch ( const CLI::ParseError& e )
    {
        return { "CLI parse error" };
    }

    // Set new defaults for low-memory mode
    if ( parameters.stokes_solver_parameters.low_mem )
    {
        parameters.stokes_solver_parameters.krylov_restart                         = 5;
        parameters.energy_solver_parameters.krylov_restart                         = 5;
        parameters.stokes_solver_parameters.viscous_pc_num_smoothing_steps_prepost = 1;
        //float_krylov_basis parameter is set in regular parse, does not appear in parameter file.
    }

    // Regular parse
    CLI::App app{ "Mantle circulation simulation" };

    app.config_formatter( std::make_shared< ConfigGroupedNoDescriptions >() );

    // Allow config files
    app.set_config( "--config" );

    ///////////////
    /// General ///
    ///////////////

    add_option_with_default(
        app,
        "--write-config-and-exit",
        parameters.output_config_file,
        "Writes a config file with the passed (or default arguments) to the desired"
        "location to be then modified and passed."
        "E.g., '--write-config-and-exit my-config.toml'.\n" );

    ///////////////////////
    /// Domain and mesh ///
    ///////////////////////

    add_option_with_default( app, "--refinement-level-mesh-min", parameters.mesh_parameters.refinement_level_mesh_min )
        ->group( "Domain" );
    add_option_with_default( app, "--refinement-level-mesh-max", parameters.mesh_parameters.refinement_level_mesh_max )
        ->group( "Domain" );

    add_option_with_default(
        app, "--refinement-level-subdomains", parameters.mesh_parameters.refinement_level_subdomains )
        ->group( "Domain" );

    add_option_with_default( app, "--radius-surface", parameters.mesh_parameters.radius_surface_m )->group( "Domain" );
    add_option_with_default( app, "--radius-cmb", parameters.mesh_parameters.radius_cmb_m )->group( "Domain" );

    if ( parameters.devel_parameters.extended_parameters )
    {
        add_option_with_default( app, "--radial-extra-levels", parameters.mesh_parameters.radial_extra_levels )
            ->group( "Anisotropic mesh refinement" )
            ->description( "Per-MG-level offset added to the radial diamond refinement level relative to the "
                           "lateral one. Radial level at each MG level L becomes L + radial_extra_levels, so the "
                           "hierarchy coarsens uniformly in both axes. Default -1." );
        add_option_with_default( app, "--lat-sdr", parameters.mesh_parameters.lat_sdr )
            ->group( "Anisotropic mesh refinement" )
            ->description(
                "Override the lateral subdomain refinement level (otherwise --refinement-level-subdomains is used)." );
        add_option_with_default( app, "--rad-sdr", parameters.mesh_parameters.rad_sdr )
            ->group( "Anisotropic mesh refinement" )
            ->description(
                "Override the radial subdomain refinement level (otherwise --refinement-level-subdomains is used)." );

        std::map< std::string, MeshParameters::RadialDistribution > radial_distribution_map{
            { "uniform", MeshParameters::RadialDistribution::UNIFORM },
            { "tanh-both", MeshParameters::RadialDistribution::TANH_BOTH },
            { "tanh-cmb", MeshParameters::RadialDistribution::TANH_CMB },
            { "tanh-surface", MeshParameters::RadialDistribution::TANH_SURFACE },
        };
        add_option_with_default( app, "--radial-distribution", parameters.mesh_parameters.radial_distribution )
            ->transform( CLI::CheckedTransformer( radial_distribution_map, CLI::ignore_case ) )
            ->default_val( "uniform" )
            ->group( "Anisotropic mesh refinement" )
            ->description( "Radial shell distribution: 'uniform' (equispaced, default), 'tanh-both' "
                           "(cluster at both CMB and surface), 'tanh-cmb' (cluster at CMB only), "
                           "'tanh-surface' (cluster at surface only).  Cluster strength is set by "
                           "--radial-cluster-k." );
        add_option_with_default( app, "--radial-cluster-k", parameters.mesh_parameters.radial_cluster_k )
            ->group( "Anisotropic mesh refinement" )
            ->description( "Cluster-strength k for the tanh-based radial distributions.  k <= 0 "
                           "collapses to uniform; k ~ 1 mild clustering, k ~ 2 strong clustering." );
    }

    ///////////////////////////
    /// Boundary conditions ///
    ///////////////////////////

    std::map< std::string, BoundaryConditionsParameters::VelocityBC > velocity_bc_cmb_map{
        { "noslip", BoundaryConditionsParameters::VelocityBC::NO_SLIP },
        { "freeslip", BoundaryConditionsParameters::VelocityBC::FREE_SLIP },
    };

    std::map< std::string, BoundaryConditionsParameters::VelocityBC > velocity_bc_surface_map{
        { "noslip", BoundaryConditionsParameters::VelocityBC::NO_SLIP },
        { "freeslip", BoundaryConditionsParameters::VelocityBC::FREE_SLIP },
    };

    add_option_with_default( app, "--velocity-bc-surface", parameters.boundary_parameters.velocity_bc_surface )
        ->transform( CLI::CheckedTransformer( velocity_bc_surface_map, CLI::ignore_case ) )
        ->default_val( "noslip" )
        ->group( "Boundary Conditions" );

    add_option_with_default( app, "--velocity-bc-cmb", parameters.boundary_parameters.velocity_bc_cmb )
        ->transform( CLI::CheckedTransformer( velocity_bc_cmb_map, CLI::ignore_case ) )
        ->default_val( "noslip" )
        ->group( "Boundary Conditions" );

    add_option_with_default( app, "--temperature-surface", parameters.boundary_parameters.temperature_surface_K )
        ->group( "Boundary Conditions" );

    add_option_with_default( app, "--temperature-cmb", parameters.boundary_parameters.temperature_cmb_K )
        ->group( "Boundary Conditions" );

    // Plate parameters
    add_flag_with_default(
        app, "--apply-plate-velocities", parameters.boundary_parameters.plate_parameters.apply_plate_velocities )
        ->group( "Plate Parameters" )
        ->description(
            "Assimilate plate velocities as surface boundary conditions. Enforces a no-slip condition at the surface." );

    add_option_with_default(
        app, "--initial-plate-age-Ma", parameters.boundary_parameters.plate_parameters.initial_plate_age )
        ->group( "Plate Parameters" )
        ->description(
            "Initial and final ages (in Ma) of the provided plate data to be assimilated. "
            "DO NOT CHANGE initial-plate-age when continuing from a checkpoint with the continue-simulation flag on, "
            "new starting plate age will be determined automatically." );

    add_option_with_default(
        app, "--final-plate-age-Ma", parameters.boundary_parameters.plate_parameters.final_plate_age )
        ->group( "Plate Parameters" );

    add_flag_with_default(
        app,
        "--interpolate-plates-in-time",
        parameters.boundary_parameters.plate_parameters.interpolate_plates_in_time )
        ->group( "Plate Parameters" )
        ->description( "Interpolate between plate stages defined in the plate data (usually every 1 Ma)." );

    add_option_with_default(
        app, "--plates-topologies-path", parameters.boundary_parameters.plate_parameters.plates_topologies_path )
        ->group( "Plate Parameters" )
        ->description( "Paths to plate data." );

    add_option_with_default(
        app,
        "--plates-reconstructions-path",
        parameters.boundary_parameters.plate_parameters.plates_reconstructions_path )
        ->group( "Plate Parameters" );

    add_option_with_default(
        app, "--plate-velocity-scaling", parameters.boundary_parameters.plate_parameters.plate_velocity_scaling )
        ->group( "Plate Parameters" );

    //////////////////////////////
    /// Geophysical parameters ///
    //////////////////////////////
    add_flag_with_default( app, "--compressible", parameters.physics_parameters.compressible )
        ->group( "Physical Parameters" );

    std::map< std::string, CompressibleForm > compressible_form_map{
        { "tala", CompressibleForm::TALA },
        { "pda", CompressibleForm::PDA },
        { "pda-entropy", CompressibleForm::PDA_ENTROPY },
    };
    add_option_with_default( app, "--compressibility-formulation", parameters.physics_parameters.compressible_form )
        ->transform( CLI::CheckedTransformer( compressible_form_map, CLI::ignore_case ) )
        ->default_val( "tala" )
        ->group( "Physical Parameters" )
        ->description(
            "Formulation of compressibility, if active: Choose between 'tala', 'pda' and 'pda-entropy' (not yet supported). See Gassmöller et al. (2020)." );

    add_flag_with_default( app, "--internal-heating", parameters.physics_parameters.internal_heating )
        ->group( "Physical Parameters" );
    add_option_with_default( app, "--internal-heating-rate", parameters.physics_parameters.internal_heating_rate )
        ->group( "Physical Parameters" );
    add_flag_with_default( app, "--shear-heating", parameters.physics_parameters.shear_heating )
        ->group( "Physical Parameters" );
    add_option_with_default(
        app, "--shear-heating-limiter-depth", parameters.physics_parameters.shear_heating_limiter_depth )
        ->group( "Physical Parameters" )
        ->description(
            "Depth (in km) above which the shear heating contribution gets artificially scaled. Set to 0 above half of the given depth, followed by a smooth transition to full shear heating below the given depth." );
    add_option_with_default( app, "--reference-density", parameters.physics_parameters.reference_density )
        ->group( "Physical Parameters" );
    add_option_with_default( app, "--thermal-expansivity", parameters.physics_parameters.thermal_expansivity )
        ->group( "Physical Parameters" );
    add_option_with_default( app, "--thermal-conductivity", parameters.physics_parameters.thermal_conductivity )
        ->group( "Physical Parameters" );
    add_option_with_default( app, "--specific-heat-capacity", parameters.physics_parameters.specific_heat_capacity )
        ->group( "Physical Parameters" );

    // Radial input profiles
    add_option_with_default( app, "--density-profile-path", parameters.physics_parameters.density_profile_csv_path )
        ->group( "Radial input profiles" )
        ->description(
            "File paths for custom radial input profiles. Leave empty for radially constant parameters / predefined solutions." );
    add_option_with_default( app, "--alpha-profile-path", parameters.physics_parameters.alpha_profile_csv_path )
        ->group( "Radial input profiles" );
    add_option_with_default( app, "--cp-profile-path", parameters.physics_parameters.cp_profile_csv_path )
        ->group( "Radial input profiles" );

    add_option_with_default( app, "--pda-mintable-path", parameters.physics_parameters.pda_parameters.mintable_path )
        ->group( "PDA Parameters" )
        ->description( "Path to mineralogical lookup-table." );
    add_option_with_default(
        app, "--pda-pressure-profile-csv-path", parameters.physics_parameters.pda_parameters.pressure_profile_csv_path )
        ->group( "PDA Parameters" )
        ->description( "Hydrostatic pressure profile for PDA." );

    // Viscosity parameters
    add_option_with_default(
        app, "--reference-viscosity", parameters.physics_parameters.viscosity_parameters.reference_viscosity )
        ->group( "Viscosity" );
    add_option_with_default(
        app,
        "--viscosity-profile-csv-path",
        parameters.physics_parameters.viscosity_parameters.viscosity_profile_csv_path )
        ->group( "Viscosity" );

    std::map< std::string, ViscosityLaw > viscosity_law_map{
        { "constant", ViscosityLaw::CONSTANT },
        { "fk-benchmark", ViscosityLaw::FK_BENCHMARK },
        { "fk-type1", ViscosityLaw::FK_TYPE1 },
        { "fk-type2", ViscosityLaw::FK_TYPE2 },
        { "fk-type3", ViscosityLaw::FK_TYPE3 },
        { "fk1", ViscosityLaw::FK_TYPE1 },
        { "fk2", ViscosityLaw::FK_TYPE2 },
        { "fk3", ViscosityLaw::FK_TYPE3 },
        { "arrhenius", ViscosityLaw::ARRHENIUS },
    };

    add_option_with_default( app, "--viscosity-law", parameters.physics_parameters.viscosity_parameters.law )
        ->transform( CLI::CheckedTransformer( viscosity_law_map, CLI::ignore_case ) )
        ->default_val( "constant" )
        ->group( "Viscosity" )
        ->description(
            "Viscosity law to use. 'constant' uses a constant or radial profile. Use 'fk-type{i}'/'fk{i}' with i between 1 and 3 for different variants of FRANK KAMENETSKII type laws that tie to a radial reference profile. 'fk-benchmark' computes eta = rmu^(0.5 - T) (Zhong et al. 2008), with parameter activation_energy in place of rmu." );

    add_option_with_default(
        app, "--activation-energy", parameters.physics_parameters.viscosity_parameters.activation_energy )
        ->group( "Viscosity" )
        ->description(
            "E_a controls magnitude of temp-dependence. Full viscosity contrast is O(e^E_a) for FK types 1 to 3 and O(E_a) for fk-benchmark." );
    add_option_with_default(
        app, "--activation-volume", parameters.physics_parameters.viscosity_parameters.activation_volume )
        ->group( "Viscosity" )
        ->description(
            "V_a > 0 adds a further depth-dependence  as exp( E_a * T + V_a * d ). Counteracts the natural decrease of viscosity with depth from pure (absolute) temp-dependence." );
    add_option_with_default( app, "--max-viscosity", parameters.physics_parameters.viscosity_parameters.max_viscosity )
        ->group( "Viscosity" )
        ->description( "Maximum and minimum limits to viscosity" );
    add_option_with_default( app, "--min-viscosity", parameters.physics_parameters.viscosity_parameters.min_viscosity )
        ->group( "Viscosity" );

    ///////////////////////////////
    /// Initial temperature      ///
    ///////////////////////////////

    std::map< std::string, InitialTemperatureProfile > init_temp_profile_map{
        { "power-law", InitialTemperatureProfile::POWER_LAW },
        { "conductive", InitialTemperatureProfile::CONDUCTIVE },
        { "from-file", InitialTemperatureProfile::FROM_FILE } };

    add_option_with_default(
        app, "--initial-temperature-profile", parameters.physics_parameters.initial_temperature.profile )
        ->transform( CLI::CheckedTransformer( init_temp_profile_map, CLI::ignore_case ) )
        ->default_val( "from-file" )
        ->group( "Initial Temperature" )
        ->description( "'power-law': T = ((r_max-r)/(r_max-r_min))^5 (default). "
                       "'from-file': read custom temperature profile from file."
                       "'conductive': T_ref = (r_min*r_max/r - r_min)/(r_max - r_min)." );

    add_option_with_default(
        app, "--temperature-profile-path", parameters.physics_parameters.initial_temperature.Tref_profile_csv_path )
        ->group( "Initial Temperature" )
        ->description( "Path to file for '--initial-temperature-profile == from-file'." );

    std::map< std::string, InitialPerturbation > init_temp_perturbation_map{
        { "noise", InitialPerturbation::NOISE },
        { "spherical-harmonics", InitialPerturbation::SPHERICAL_HARMONICS },
        { "sph", InitialPerturbation::SPHERICAL_HARMONICS },
        { "sph-superposition", InitialPerturbation::SPHERICAL_HARMONICS_SUPERPOSITION },
        { "spherical-harmonics-superposition", InitialPerturbation::SPHERICAL_HARMONICS_SUPERPOSITION } };

    add_option_with_default(
        app, "--initial-temperature-perturbation", parameters.physics_parameters.initial_temperature.perturbation )
        ->transform( CLI::CheckedTransformer( init_temp_perturbation_map, CLI::ignore_case ) )
        ->default_val( "spherical-harmonics-superposition" )
        ->group( "Initial Temperature" )
        ->description(
            "'noise', 'spherical-harmonics' / 'sph' or 'spherical-harmonics-superposition' / 'sph-superposition' perturbation." );

    add_option_with_default(
        app, "--perturbation-amplitude", parameters.physics_parameters.initial_temperature.perturbation_amplitude )
        ->group( "Initial Temperature" )
        ->description( "Fractional amplitude of added noise/spherical harmonic perturbation." );

    add_option_with_default(
        app, "--initial-temperature-sph-degree", parameters.physics_parameters.initial_temperature.sph_degree_l )
        ->group( "Initial Temperature" )
        ->description( "Spherical harmonic degree l for initial temperature perturbation (0 = none). "
                       "Maximum degree for 'sph-superposition' / 'spherical-harmonics-superposition'." );

    add_option_with_default(
        app, "--initial-temperature-sph-order", parameters.physics_parameters.initial_temperature.sph_order_m )
        ->group( "Initial Temperature" )
        ->description( "Spherical harmonic order m for initial temperature perturbation. "
                       "Maximum |m| for 'sph-superposition' / 'spherical-harmonics-superposition'." );

    if ( parameters.devel_parameters.extended_parameters )
    {
        add_option_with_default(
            app,
            "--initial-temperature-sph-degree-2",
            parameters.physics_parameters.initial_temperature.sph_degree_l_2 )
            ->group( "Initial Temperature" )
            ->description( "Optional second spherical harmonic degree l2 (0 = none). For combined modes." );

        add_option_with_default(
            app, "--initial-temperature-sph-order-2", parameters.physics_parameters.initial_temperature.sph_order_m_2 )
            ->group( "Initial Temperature" )
            ->description( "Optional second spherical harmonic order m2." );

        add_option_with_default(
            app, "--initial-temperature-sph-factor-2", parameters.physics_parameters.initial_temperature.sph_factor_2 )
            ->group( "Initial Temperature" )
            ->description(
                "Weight factor for second spherical harmonic: T += eps * envelope * (Y_l1^m1 + factor_2 * Y_l2^m2)." );
    }
    ///////////////////////////
    /// Time discretization ///
    ///////////////////////////

    add_option_with_default( app, "--cfl-number", parameters.time_stepping_parameters.cfl_number )
        ->description(
            "Courant number C used to compute the timestep dt = C * h_min / v_max. It is chosen for accuracy "
            "(and, for EV, stability of the explicit viscosity term), not for advective stability. "
            "Typical values are <= 0.5 (SUPG, EV). For MMOC it also sizes the ghost layer: a departure point may "
            "travel at most 0.9 x the layer width, so the layer is made wide enough for this C." )
        ->group( "Time Discretization" );
    add_option_with_default( app, "--t-end", parameters.time_stepping_parameters.t_end_Ma )
        ->group( "Time Discretization" )
        ->description( "Final time in Ma." );
    add_option_with_default( app, "--dt-max", parameters.time_stepping_parameters.dt_max_Ma )
        ->group( "Time Discretization" )
        ->description( "Maximum/minimum time step size in Ma" );
    add_option_with_default( app, "--dt-min", parameters.time_stepping_parameters.dt_min_Ma )
        ->group( "Time Discretization" );
    add_option_with_default( app, "--max-timesteps", parameters.time_stepping_parameters.max_timesteps )
        ->group( "Time Discretization" )
        ->description(
            "Simulation aborts when this time step index is reached. "
            "If a checkpoint is loaded, the simulation will start at the next step after the loaded checkpoint. "
            "This means the number of time steps executed might be smaller than what is passed in here." );
    add_option_with_default( app, "--initial-ramp-steps", parameters.time_stepping_parameters.initial_dt_ramp_steps )
        ->group( "Time Discretization" )
        ->description( "Amount of ramp-up timesteps at the beginning of the run." );
    add_option_with_default( app, "--picard-iterations", parameters.time_stepping_parameters.picard_iterations )
        ->group( "Time Discretization" )
        ->description( "Number of Picard (fixed-point) iterations per timestep. "
                       "Each iteration re-solves Stokes and energy from the same starting temperature. "
                       "Default: 1 (no iteration, current behavior)." );

    /////////////////////
    /// Stokes solver ///
    /////////////////////

    add_flag_with_default( app, "--low-mem", parameters.stokes_solver_parameters.low_mem )
        ->group( "Stokes Solver" )
        ->description(
            "Low-memory mode. Use when the memory requirements of your target simulation exceed machine limits." );
    add_option_with_default( app, "--stokes-krylov-restart", parameters.stokes_solver_parameters.krylov_restart )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-krylov-max-iterations", parameters.stokes_solver_parameters.krylov_max_iterations )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-krylov-relative-tolerance", parameters.stokes_solver_parameters.krylov_relative_tolerance )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-krylov-absolute-tolerance", parameters.stokes_solver_parameters.krylov_absolute_tolerance )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app,
        "--stokes-krylov-rhs-relative-tolerance",
        parameters.stokes_solver_parameters.krylov_rhs_relative_tolerance )
        ->group( "Stokes Solver" );
    static const std::map< std::string, MGPrecision > mg_precision_map{
        { "double", MGPrecision::DOUBLE },
        { "float", MGPrecision::FLOAT },
        { "single", MGPrecision::FLOAT },
        { "half", MGPrecision::HALF },
        { "fp16", MGPrecision::HALF },
    };
    add_option_with_default( app, "--stokes-mg-precision", parameters.stokes_solver_parameters.mg_precision )
        ->transform( CLI::CheckedTransformer( mg_precision_map, CLI::ignore_case ) )
        ->default_val( "double" )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-viscous-pc-num-vcycles", parameters.stokes_solver_parameters.viscous_pc_num_vcycles )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-viscous-pc-cheby-order", parameters.stokes_solver_parameters.viscous_pc_chebyshev_order )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app,
        "--stokes-viscous-pc-num-smoothing-steps-prepost",
        parameters.stokes_solver_parameters.viscous_pc_num_smoothing_steps_prepost )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app,
        "--stokes-viscous-pc-num-power-iterations",
        parameters.stokes_solver_parameters.viscous_pc_num_power_iterations )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-viscous-pc-cheby-lmin", parameters.stokes_solver_parameters.viscous_pc_cheby_lmin )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-viscous-pc-cheby-lmax", parameters.stokes_solver_parameters.viscous_pc_cheby_lmax )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-viscous-pc-cheby-fine-order", parameters.stokes_solver_parameters.viscous_pc_cheby_fine_order )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-viscous-pc-fine-steps", parameters.stokes_solver_parameters.viscous_pc_fine_steps )
        ->group( "Stokes Solver" );
    add_option_with_default(
        app, "--stokes-viscous-pc-zero-guess", parameters.stokes_solver_parameters.viscous_pc_zero_guess )
        ->group( "Stokes Solver" );
    {
        auto& sp = parameters.stokes_solver_parameters;
        add_option_with_default( app, "--stokes-coarse-max-iterations", sp.coarse_max_iterations )
            ->group( "Stokes Solver" );
        add_option_with_default(
            app, "--stokes-refresh-preconditioner-viscosity", sp.refresh_preconditioner_viscosity )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-viscous-pc-gcr-steps", sp.viscous_pc_gcr_steps )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-velocity-deflation-nodes", sp.velocity_deflation_nodes )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-chebyshev-steps", sp.schur_chebyshev_steps )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-chebyshev-lambda-max", sp.schur_chebyshev_lambda_max )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-chebyshev-ratio", sp.schur_chebyshev_ratio )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-inner-smoothing-steps", sp.schur_inner_smoothing_steps )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-laplacian-iterations", sp.schur_laplacian_iterations )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-monolithic-multigrid", sp.mono_multigrid )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-coarse-sweeps", sp.mono_coarse_sweeps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hybrid-mono-period", sp.hybrid_mono_period )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-deflation-skip-residual", sp.deflation_skip_residual )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-deflation-float-z", sp.deflation_float_z )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-lmin", sp.schur_bfbt_mg_lmin )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-lmax", sp.schur_bfbt_mg_lmax )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-order", sp.schur_bfbt_mg_order )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-power-its", sp.schur_bfbt_mg_power_its )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hybrid-mono-count", sp.hybrid_mono_count )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-smoother-order", sp.mono_smoother_order )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-smoother-steps", sp.mono_smoother_steps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-smoother-lmin", sp.mono_smoother_lmin )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-smoother-lmax", sp.mono_smoother_lmax )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kcycle-steps", sp.mono_kcycle_steps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pressure-chebyshev-steps", sp.mono_pressure_chebyshev_steps )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pressure-lambda-max", sp.mono_pressure_lambda_max )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pressure-chebyshev-ratio", sp.mono_pressure_chebyshev_ratio )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pressure-lambda-levels", sp.mono_pressure_lambda_levels )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hybrid", sp.mono_hybrid )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-precond-no-penalty", sp.precond_no_penalty )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hourglass-c", sp.hourglass_c )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-bfbt", sp.mono_fine_bfbt )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-exact-its", sp.mono_exact_its )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-exact-min-level", sp.mono_exact_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-exact-max-level", sp.mono_exact_max_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-ls-min-level", sp.mono_ls_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-ls-max-level", sp.mono_ls_max_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-ls-mode", sp.mono_ls_mode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-ls-scale", sp.mono_ls_scale )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-exact-rtol", sp.mono_exact_rtol )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-exact-omega", sp.mono_exact_omega )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-adaptive", sp.mono_adaptive )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-smoother-lmin-levels", sp.mono_smoother_lmin_levels )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-smoother-lmax-levels", sp.mono_smoother_lmax_levels )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-plam-est", sp.mono_plam_est )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-plam-est-its", sp.mono_plam_est_its )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-plam-est-min-level", sp.mono_plam_est_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-plam-est-floor", sp.mono_plam_est_floor )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-contrast", sp.hc_auto_contrast )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-double", sp.hc_auto_double )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-double-mono", sp.hc_auto_double_mono )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-double-gca-gate", sp.hc_auto_double_gca_gate )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-lrr-gca", sp.hc_lrr_gca )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-double-lrr", sp.hc_auto_double_lrr )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-kdfast-lat", sp.hc_kdfast_lat )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-s2-gates", sp.s2_gates )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-lrr-gca-offset", sp.hc_lrr_gca_offset )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-nbr", sp.hc_auto_nbr )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-nbr-mode", sp.hc_nbr_mode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-nbr-rad", sp.hc_auto_nbr_rad )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-tier3-contrast", sp.hc_tier3_contrast )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-tier3-fs-offset", sp.hc_tier3_fs_offset )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-tier3-pl-offset", sp.hc_tier3_pl_offset )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-gc-gca-min-level", sp.gc_gca_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-geo", sp.hc_auto_geo )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-auto-theta", sp.hc_auto_theta )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-coarse-mean", sp.hc_robust_coarse_mean )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-gca-max-level", sp.hc_robust_gca_max_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-pstep-ahat", sp.hc_robust_pstep_ahat )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-fine-pre", sp.hc_robust_fine_pre )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-fine-post", sp.hc_robust_fine_post )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-fine-steps", sp.hc_robust_fine_steps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-low-pre", sp.hc_robust_low_pre )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-low-post", sp.hc_robust_low_post )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-robust-coarse-space", sp.hc_robust_coarse_space )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pmass-mean", sp.mono_pmass_mean )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-line-mode", sp.mono_line_mode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-line-levels", sp.mono_line_levels )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-line-seg", sp.mono_line_seg )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pstep-ahat", sp.mono_pstep_ahat )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hg-mode", sp.mono_hg_mode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hg-dirs", sp.mono_hg_dirs )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hg-min-level", sp.mono_hg_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hg-steps", sp.mono_hg_steps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hg-envlevel", sp.mono_hg_envlevel )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hg-pstep", sp.mono_hg_pstep )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hg-damp", sp.mono_hg_damp )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-defl-pre", sp.mono_defl_pre )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pstep-ahat-levels", sp.mono_pstep_ahat_levels )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pstep-ahat-scale", sp.mono_pstep_ahat_scale )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-pre-mode", sp.mono_pre_mode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-post-mode", sp.mono_post_mode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-pre-sweeps", sp.mono_fine_pre_sweeps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-post-sweeps", sp.mono_fine_post_sweeps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-gca-max-level", sp.gca_max_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-adaptive-min-level", sp.mono_adaptive_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-adaptive-damping", sp.mono_adaptive_damping )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-log-calls", sp.mono_log_calls )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-bs-min-level", sp.mono_bs_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-bs-c", sp.mono_bs_c )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-bs-power", sp.mono_bs_power )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-sweeps", sp.mono_sweeps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-diag", sp.mono_diag )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-gc-scaled-transfer", sp.gc_scaled_transfer )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-gc-gca-rfix", sp.gc_gca_rfix )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg", sp.mono_kmg )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-min-level", sp.mono_kmg_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-fixed", sp.mono_kmg_fixed )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-omega", sp.mono_kmg_omega )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-wscale", sp.mono_kmg_wscale )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-order", sp.mono_kmg_order )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-steps", sp.mono_kmg_steps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-ratio", sp.mono_kmg_ratio )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-margin", sp.mono_kmg_margin )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-coarse-its", sp.mono_kmg_coarse_its )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-coarse-rtol", sp.mono_kmg_coarse_rtol )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kmg-cpow", sp.mono_kmg_cpow )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-max-level", sp.mono_cb_max_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-min-level", sp.mono_cb_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-cpow", sp.mono_cb_cpow )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-factor", sp.mono_cb_factor )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-ratio", sp.mono_cb_ratio )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-power", sp.mono_cb_power )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-coarse-its", sp.mono_cb_coarse_its )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-coarse-rtol", sp.mono_cb_coarse_rtol )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-kcycles", sp.mono_cb_kcycles )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-fit", sp.mono_cb_fit )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-cb-damping", sp.mono_cb_damping )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-min-level", sp.mono_kd_min_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-coarsest-level", sp.mono_coarsest_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-low-pre-sweeps", sp.mono_low_pre_sweeps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-low-post-sweeps", sp.mono_low_post_sweeps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-low-max-level", sp.mono_low_max_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-max-level", sp.mono_kd_max_level )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-theta", sp.mono_kd_theta )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-theta-levels", sp.mono_kd_theta_levels )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-relative", sp.mono_kd_relative )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-one-solver", sp.one_solver )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-hc-lat-gate", sp.hc_lat_gate )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-one-fs-robust", sp.one_fs_robust )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-fast", sp.mono_kd_fast )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-layers", sp.mono_kd_layers )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-lambda", sp.mono_kd_lambda )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-lambda-floor", sp.mono_kd_lambda_floor )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-kd-lambda-floor-s", sp.mono_kd_lambda_floor_s )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-coarse-smoother-order", sp.mono_coarse_smoother_order )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fused-residual", sp.mono_fused_residual )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-float", sp.mono_float )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-coarse-smoother-steps", sp.mono_coarse_smoother_steps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-smoother-order", sp.mono_fine_smoother_order )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-smoother-steps", sp.mono_fine_smoother_steps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-bfbt-lambda", sp.mono_fine_bfbt_lambda )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-bfbt-factor", sp.mono_fine_bfbt_factor )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-bfbt-power", sp.mono_fine_bfbt_power )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-fine-bfbt-sweeps", sp.mono_fine_bfbt_sweeps )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hybrid-damping", sp.mono_hybrid_damping )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-mono-hybrid-log", sp.mono_hybrid_log )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-laplacian-depth", sp.schur_laplacian_depth )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-laplacian-weight", sp.schur_laplacian_weight )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-mass-mode", sp.schur_mass_mode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-exact-iterations", sp.schur_exact_iterations )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-exact-tolerance", sp.schur_exact_tolerance )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-velocity-exact-tolerance", sp.velocity_exact_tolerance )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-velocity-exact-inner-tolerance", sp.velocity_exact_inner_tolerance )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-block-diagonal", sp.block_diagonal )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-iterations", sp.schur_bfbt_iterations )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-scaling", sp.schur_bfbt_scaling )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-boundary-left", sp.schur_bfbt_boundary_left )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-boundary-right", sp.schur_bfbt_boundary_right )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-boundary-freeslip", sp.schur_bfbt_boundary_freeslip )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-rtol", sp.schur_bfbt_rtol )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg", sp.schur_bfbt_mg )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-smoothing", sp.schur_bfbt_mg_smoothing )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-coarsest", sp.schur_bfbt_mg_coarsest )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-selftest", sp.schur_bfbt_selftest )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-ritz-diag", sp.schur_ritz_diag )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-ritz-diag-atol", sp.schur_ritz_diag_atol )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-mass-fine", sp.schur_mass_fine )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-kcoarse-weight", sp.schur_bfbt_kcoarse_weight )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-beta", sp.schur_bfbt_beta )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-wsmooth", sp.schur_bfbt_wsmooth )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-wmean", sp.schur_bfbt_wmean )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-scaling-left", sp.schur_bfbt_scaling_left )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-beta-left", sp.schur_bfbt_beta_left )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-wcoarse", sp.schur_bfbt_wcoarse )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-kcoarse-power", sp.schur_bfbt_kcoarse_power )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-kmode", sp.schur_bfbt_kmode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-fine-order", sp.schur_bfbt_mg_fine_order )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-zero-guess", sp.schur_bfbt_mg_zero_guess )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-coarse-its", sp.schur_bfbt_mg_coarse_its )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-fine-smoothing", sp.schur_bfbt_mg_fine_smoothing )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-mg-coarse-rtol", sp.schur_bfbt_mg_coarse_rtol )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-chebyshev-power-iterations", sp.schur_chebyshev_power_iterations )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-chebyshev-ritz-steps", sp.schur_chebyshev_ritz_steps )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-inner-project-rotations", sp.schur_inner_project_rotations )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-bfbt-no-penalty", sp.schur_bfbt_no_penalty )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-chebyshev-ritz-bound", sp.schur_chebyshev_ritz_bound )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-schur-chebyshev-ritz-factor", sp.schur_chebyshev_ritz_factor )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-async-vector-kernels", sp.async_vector_kernels )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-penalty-eps", sp.penalty_epsilon )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-penalty-eps-coarse", sp.penalty_epsilon_coarse )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-deflate-rigid-rotations", sp.deflate_rigid_rotations )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-rotation-free-operator", sp.rotation_free_operator )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-low-degree-deflation", sp.low_degree_deflation )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-space-nodes", sp.coarse_space_nodes )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-space-lmax", sp.coarse_space_lmax )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-space-kinds", sp.coarse_space_kinds )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-space-mode", sp.coarse_space_mode )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-space-type", sp.coarse_space_type )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-space-rebuild", sp.coarse_space_rebuild )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-viscosity-mean", sp.coarse_viscosity_mean )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-s2-stiff-gate", sp.s2_stiff_gate )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-s2-stiff-ratio", sp.s2_stiff_ratio )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-visc-radial-harmonic", sp.coarse_visc_radial_harmonic )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-visc-q0", sp.coarse_visc_q0 )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-visc-q0-pmass", sp.coarse_visc_q0_pmass )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-gca-fast", sp.gca_fast )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-gca-pmass", sp.gca_pmass )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-gca-bc", sp.gca_bc )->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-coarse-visc-q0-max-level", sp.coarse_visc_q0_max_level )
            ->group( "Stokes Solver" );
        add_option_with_default( app, "--stokes-krylov-augmentation", sp.krylov_augmentation )
            ->group( "Stokes Solver" );
    }

    if ( parameters.devel_parameters.extended_parameters )
    {
        add_option_with_default( app, "--stokes-gca", parameters.stokes_solver_parameters.gca )
            ->group( "Stokes Solver" )
            ->description( "Galerkin coarse-grid approximation mode for the viscous-block multigrid "
                           "preconditioner. 0 = disabled (default; coarse operators rediscretised), "
                           "1 = full GCA (more robust at variable viscosity), "
                           "2 = adaptive GCA (memory-saving, slightly less robust)." );
        app.add_option(
               "--stokes-viscous-pc-agglom-factors",
               parameters.stokes_solver_parameters.viscous_pc_agglom_factors,
               "Per-descent agglomeration factors for the viscous MG preconditioner. "
               "Space-separated list of length num_mg_levels-1. Example: \"2 2 1 1\". "
               "Empty (default) = classical MG with all levels on MPI_COMM_WORLD." )
            ->group( "Stokes Solver" )
            ->expected( 0, -1 )
            ->default_val( parameters.stokes_solver_parameters.viscous_pc_agglom_factors );
    }

    /////////////////////
    /// Energy solver ///
    /////////////////////

    std::map< std::string, EnergySolverType > energy_solver_map{
        { "supg", EnergySolverType::SUPG },
        { "entropy_viscosity", EnergySolverType::ENTROPY_VISCOSITY },
        { "ev", EnergySolverType::ENTROPY_VISCOSITY },
        { "mmoc", EnergySolverType::MMOC },
    };

    add_option_with_default( app, "--energy-solver", parameters.energy_solver_parameters.energy_solver )
        ->transform( CLI::CheckedTransformer( energy_solver_map, CLI::ignore_case ) )
        ->default_val( "ev" )
        ->group( "Energy Solver" )
        ->description(
            "'ev': Implicit Galerkin advection-diffusion with entropy-viscosity stabilization (Guermond et. al, 2011, Kronbichler et. al, 2012) (default). "
            "'supg': Implicit SUPG advection-diffusion with FGMRES solver. "
            "'mmoc': Semi-Lagrangian (modified method of characteristics) transport with split implicit diffusion." );

    add_option_with_default( app, "--energy-krylov-restart", parameters.energy_solver_parameters.krylov_restart )
        ->group( "Energy Solver" );
    add_option_with_default(
        app, "--energy-krylov-max-iterations", parameters.energy_solver_parameters.krylov_max_iterations )
        ->group( "Energy Solver" );
    add_option_with_default(
        app, "--energy-krylov-relative-tolerance", parameters.energy_solver_parameters.krylov_relative_tolerance )
        ->group( "Energy Solver" );
    add_option_with_default(
        app, "--energy-krylov-absolute-tolerance", parameters.energy_solver_parameters.krylov_absolute_tolerance )
        ->group( "Energy Solver" );
    add_option_with_default( app, "--energy-substeps", parameters.energy_solver_parameters.energy_substeps )
        ->group( "Energy Solver" );
    add_option_with_default( app, "--ev-alpha-max", parameters.energy_solver_parameters.ev_alpha_max )
        ->group( "Energy Solver" );
    add_option_with_default( app, "--ev-alpha-E", parameters.energy_solver_parameters.ev_alpha_E )
        ->group( "Energy Solver" );
    add_option_with_default( app, "--ev-dump-nu-h", parameters.energy_solver_parameters.ev_dump_nu_h )
        ->group( "Energy Solver" );

    add_option_with_default(
        app, "--mmoc-interpolation-width", parameters.energy_solver_parameters.mmoc_interpolation_width )
        ->check( CLI::IsMember( { 2, 4, 6 } ) )
        ->group( "Energy Solver" )
        ->description( "MMOC temperature reconstruction at the departure point: 2 = Q1, 4 = cubic, 6 = quintic." );
    add_option_with_default(
        app,
        "--mmoc-velocity-interpolation-width",
        parameters.energy_solver_parameters.mmoc_velocity_interpolation_width )
        ->check( CLI::IsMember( { 2, 4, 6 } ) )
        ->group( "Energy Solver" )
        ->description( "MMOC velocity reconstruction along the characteristics: 2 = Q1, 4 = cubic, 6 = quintic." );

    std::map< std::string, MMOCCellLimiter > mmoc_cell_limiter_map{
        { "clip", MMOCCellLimiter::CLIP },
        { "q1", MMOCCellLimiter::Q1_FALLBACK },
        { "none", MMOCCellLimiter::NONE },
    };
    add_option_with_default( app, "--mmoc-cell-limiter", parameters.energy_solver_parameters.mmoc_cell_limiter )
        ->transform( CLI::CheckedTransformer( mmoc_cell_limiter_map, CLI::ignore_case ) )
        ->group( "Energy Solver" )
        ->description(
            "Bounding of the MMOC departure-point value by its cell's node range. 'clip': clamp into the range. "
            "'q1': where the high-order value leaves the range, use the Q1 value instead. 'none': unbounded." );

    //////////////////////
    /// Input / output ///
    //////////////////////

    add_option_with_default( app, "--outdir", parameters.io_parameters.outdir )->group( "I/O" );
    add_flag_with_default( app, "--outfiles-overwrite", parameters.io_parameters.outfiles_overwrite )->group( "I/O" );
    add_flag_with_default( app, "--output-pressure", parameters.io_parameters.output_pressure )->group( "I/O" );

    // Checkpoint loading
    add_flag_with_default( app, "--load-checkpoint", parameters.io_parameters.load_checkpoint )
        ->group( "I/O" )
        ->description( "Starting from checkpoint" );
    add_option_with_default( app, "--checkpoint-dir", parameters.io_parameters.checkpoint_dir )->group( "I/O" );
    add_option_with_default( app, "--checkpoint-step", parameters.io_parameters.checkpoint_step )->group( "I/O" );
    add_flag_with_default( app, "--continue-simulation", parameters.io_parameters.continue_simulation )
        ->group( "I/O" )
        ->description(
            "Preserve timestep counter and model time through checkpoint restart (true) or restart from 0 (false)." );

    add_option_with_default( app, "--output-frequency", parameters.io_parameters.output_frequency )
        ->group( "I/O" )
        ->description( "Write XDMF and radial profile output every N timesteps. Default: 1 (every timestep)." );
    add_flag_with_default( app, "--output-per-Ma", parameters.io_parameters.output_per_Ma )
        ->group( "I/O" )
        ->description( "If true, write output every [output-frequency] Ma instead of timesteps." );

    add_flag_with_default( app, "--no-xdmf", parameters.io_parameters.no_xdmf )
        ->group( "I/O" )
        ->description( "Disable XDMF output." );

    add_flag_with_default( app, "--no-radial-profiles", parameters.io_parameters.no_radial_profiles )
        ->group( "I/O" )
        ->description( "Disable radial profile output." );

    //////////////////////////
    /// Developer settings ///
    //////////////////////////

    add_flag_with_default( app, "--extended-parameters", parameters.devel_parameters.extended_parameters )
        ->group( "Developer settings" )
        ->description( "Show hidden parameters. Not needed for 'standard' use." );
    add_flag_with_default(
        app,
        "--print-descriptions,!--print-descriptions-off",
        parameters.devel_parameters.print_parameter_descriptions )
        ->group( "Developer settings" )
        ->description( "Print parameter descriptions in config file. Use --print-descriptions-off to disable" );
    if ( parameters.devel_parameters.extended_parameters )
    {
        add_flag_with_default( app, "--nondim-input", parameters.devel_parameters.nondimensional_input )
            ->group( "Developer settings" )
            ->description(
                "Skip internal nondimensionalisation of provided parameters and take values unchanged from parameter file. Expects fully nondimensionalised input then. Intended for benchmarking purposes." );
        add_option_with_default( app, "--Rayleigh-number", parameters.physics_parameters.rayleigh_number )
            ->group( "Developer settings" )
            ->description(
                "Set Rayleigh number directly (would normally be computed from input params). Only works in combination with --nondim-input." );
        add_flag_with_default( app, "--output-dimensional", parameters.devel_parameters.output_dimensional )
            ->group( "Developer settings" )
            ->description( "Redimensionalise all output before writing." );
        add_flag_with_default( app, "--extended-diagnostics", parameters.devel_parameters.extended_diagnostics )
            ->group( "Developer settings" )
            ->description( "Log detailed diagnostics on solver setup, memory footprint, etc." );
        add_option_with_default(
            app, "--negative-temperature-tolerance", parameters.devel_parameters.negative_temperature_tolerance )
            ->group( "Developer settings" )
            ->description(
                "Abort once the minimum temperature falls below minus this value. MMOC is not monotone, so a "
                "small undershoot is expected; 0 restores the strict any-negative-value test." );
        add_flag_with_default(
            app,
            "--consistent-freeslip-normals,!--consistent-freeslip-normals-off",
            parameters.devel_parameters.consistent_freeslip_normals )
            ->group( "Developer settings" )
            ->description( "Use free-slip normals consistent with the discrete gradient (Bᵀ·1) on the fine-level "
                           "Stokes operator. Use --consistent-freeslip-normals-off for r̂." );
    }

    // GN (GEN): a scalar option given twice takes the LAST value (instead of a CLI error), so experiment arms can append
    // overrides to a fixed option string (e.g. ONE_SOLVER + "--stokes-mono-float 0"). Vector options keep their policy.
    for ( auto* o : app.get_options() )
    {
        if ( o->get_items_expected_max() == 1 )
            o->multi_option_policy( CLI::MultiOptionPolicy::TakeLast );
    }
    try
    {
        app.parse( argc, argv );
    }
    catch ( const CLI::ParseError& e )
    {
        app.exit( e );
        if ( e.get_exit_code() == static_cast< int >( CLI::ExitCodes::Success ) )
        {
            return { CLIHelp{} };
        }
        return { "CLI parse error" };
    }

    // Cross-flag validation for anisotropic refinement.  The radial diamond
    // level at MG level L is (L + radial_extra_levels); we need that level to
    // be non-negative (otherwise (1 << rad_level) is UB) and to be at least the
    // radial subdomain refinement level so each subdomain holds >= 1 cell.
    {
        const auto& mp            = parameters.mesh_parameters;
        const int   mesh_min      = mp.refinement_level_mesh_min;
        const int   extra         = mp.radial_extra_levels;
        const int   lat_sdr_eff   = ( mp.lat_sdr >= 0 ) ? mp.lat_sdr : mp.refinement_level_subdomains;
        const int   rad_sdr_eff   = ( mp.rad_sdr >= 0 ) ? mp.rad_sdr : mp.refinement_level_subdomains;
        const int   rad_level_min = mesh_min + extra;

        if ( rad_level_min < 0 )
        {
            return {
                "Invalid refinement: refinement_level_mesh_min (" + std::to_string( mesh_min ) +
                ") + radial_extra_levels (" + std::to_string( extra ) + ") = " + std::to_string( rad_level_min ) +
                " is negative.  Radial mesh refinement level must be >= 0 at the coarsest "
                "MG level." };
        }
        if ( mesh_min < lat_sdr_eff )
        {
            return {
                "Invalid refinement: refinement_level_mesh_min (" + std::to_string( mesh_min ) +
                ") is less than the effective lateral subdomain refinement level (" + std::to_string( lat_sdr_eff ) +
                ").  Each lateral subdomain needs at least one cell at the coarsest MG level." };
        }
        if ( rad_level_min < rad_sdr_eff )
        {
            return {
                "Invalid refinement: refinement_level_mesh_min + radial_extra_levels (" +
                std::to_string( rad_level_min ) + ") is less than the effective radial subdomain refinement level (" +
                std::to_string( rad_sdr_eff ) +
                ").  Each radial subdomain needs at least one cell at the coarsest MG level. "
                "Consider lowering --rad-sdr or raising --radial-extra-levels." };
        }
    }

    // Nondimensionalise all relevant input parameters
    nondimensionalise( parameters );

    util::logroot << "=========================================\n";
    util::logroot << "     Starting mantle circulation app     \n";
    util::logroot << "     Run with -h or --help for help      \n";
    util::logroot << "=========================================\n";

    util::print_general_info( argc, argv, util::logroot );
    util::print_cli_summary( app, util::logroot );

    // Matching nondimensional input with nondimensional output
    if ( parameters.devel_parameters.nondimensional_input )
    {
        parameters.devel_parameters.output_dimensional = false;

        util::logroot << "\n#############################################\n";
        util::logroot << "Nondimensional input chosen. Make sure all input parameters are set accordingly:\n";
        util::logroot << "--> T_surface, T_cmb, viscosity, Ra, internal_heating_rate, t_end, dt_max, dt_min.\n";
        util::logroot << "Output set to nondimensional.\n";
        util::logroot << "#############################################" << std::endl;
    }

    // Plate velocities require no-slip boundary at the surface
    if ( parameters.boundary_parameters.plate_parameters.apply_plate_velocities &&
         parameters.boundary_parameters.velocity_bc_surface != BoundaryConditionsParameters::VelocityBC::NO_SLIP )
    {
        util::logroot << "\n## Plate velocities require NO-SLIP boundary at the surface. Setting accordingly..."
                      << std::endl;
        parameters.boundary_parameters.velocity_bc_surface = BoundaryConditionsParameters::VelocityBC::NO_SLIP;
    }

    // (GN, TARGET-GEN) --stokes-one-solver 1: everything that used to be per-case / per-BC on the command line.
    // Overrides the options it sets. Robust parts are switched inside the solver by the measured fine viscosity.
    // (INFRA, search2 root B0) --stokes-one-solver 2: the plain production solver = TARGET10 final configuration selected by
    // the BCs, without any robust-mode machinery (no kd blend, no auto switches, no coarse spaces, no line smoother).
    if ( parameters.stokes_solver_parameters.one_solver == 2 )
    {
        auto&      sp   = parameters.stokes_solver_parameters;
        const auto FS   = BoundaryConditionsParameters::VelocityBC::FREE_SLIP;
        const bool fsfs = parameters.boundary_parameters.velocity_bc_cmb == FS &&
                          parameters.boundary_parameters.velocity_bc_surface == FS;
        if ( app.count( "--stokes-gca-max-level" ) == 0 )
            sp.gca_max_level = parameters.mesh_parameters.refinement_level_mesh_max - 3; // 5 at L8 (TARGET10)
        if ( fsfs )
        {
            if ( app.count( "--stokes-rotation-free-operator" ) == 0 ) sp.rotation_free_operator = true;
            if ( app.count( "--stokes-velocity-deflation-nodes" ) == 0 ) sp.velocity_deflation_nodes = "0.75,0.8125,0.875,0.90625,0.9375,0.96875";
            if ( app.count( "--stokes-deflation-skip-residual" ) == 0 ) sp.deflation_skip_residual = true;
            if ( app.count( "--stokes-deflation-float-z" ) == 0 ) sp.deflation_float_z = true;
            if ( app.count( "--stokes-mono-fine-pre-sweeps" ) == 0 ) sp.mono_fine_pre_sweeps = 2;
            if ( app.count( "--stokes-mono-fine-post-sweeps" ) == 0 ) sp.mono_fine_post_sweeps = 2;
            if ( app.count( "--stokes-mono-pstep-ahat" ) == 0 ) sp.mono_pstep_ahat = 1;
            if ( app.count( "--stokes-mono-pstep-ahat-scale" ) == 0 ) sp.mono_pstep_ahat_scale = 1.5;
        }
        util::logroot << "\nONE-SOLVER: plain TARGET10 set (B0, no robust switches), BC set "
                      << ( fsfs ? "free slip" : "no-slip / plates" ) << std::endl;
    }
    else if ( parameters.stokes_solver_parameters.one_solver )
    {
        auto&      sp   = parameters.stokes_solver_parameters;
        const auto FS   = BoundaryConditionsParameters::VelocityBC::FREE_SLIP;
        const bool fsfs = parameters.boundary_parameters.velocity_bc_cmb == FS &&
                          parameters.boundary_parameters.velocity_bc_surface == FS;
        // robust mode (contrast > 1.5e5): exact kd scaling on vl >= fine-2, theta 0.5, fine level theta 1;
        // > 1e7 geometric coarse mean; lateral neighbour ratio > 1e3: GCA on all coarse levels; rfix always
        if ( app.count( "--stokes-mono-kd-relative" ) == 0 ) sp.mono_kd_relative = 1;
        if ( app.count( "--stokes-mono-kd-min-level" ) == 0 ) sp.mono_kd_min_level = 2;
        if ( app.count( "--stokes-mono-kd-max-level" ) == 0 ) sp.mono_kd_max_level = 1000;
        if ( app.count( "--stokes-mono-kd-theta" ) == 0 ) sp.mono_kd_theta = 0.5;
        if ( app.count( "--stokes-mono-kd-fast" ) == 0 ) sp.mono_kd_fast = 3;
        if ( app.count( "--stokes-mono-kd-theta-levels" ) == 0 ) sp.mono_kd_theta_levels = "1";
        if ( app.count( "--stokes-gc-gca-rfix" ) == 0 ) sp.gc_gca_rfix = 1;
        if ( app.count( "--stokes-hc-auto-contrast" ) == 0 ) sp.hc_auto_contrast = 1.5e5;
        if ( app.count( "--stokes-hc-auto-geo" ) == 0 ) sp.hc_auto_geo = 1e7;
        if ( app.count( "--stokes-hc-auto-nbr" ) == 0 ) sp.hc_auto_nbr = 1e3;
        if ( app.count( "--stokes-hc-nbr-mode" ) == 0 ) sp.hc_nbr_mode = 1;
        if ( app.count( "--stokes-hc-robust-gca-max-level" ) == 0 ) sp.hc_robust_gca_max_level = 1;
        // base GCA levels relative to the fine level (SC: absolute 5 = fine-3 at L8, fine-4 at L9, fine-2 at L7);
        // GN_GCA_BASE_OFFSET env for the fine-2 test arm (default 3 keeps L8 identical)
        if ( app.count( "--stokes-gca-max-level" ) == 0 )
        {
            const char* e = terra::s20_env( "GN_GCA_BASE_OFFSET" );
            sp.gca_max_level = parameters.mesh_parameters.refinement_level_mesh_max - ( e ? std::atoi( e ) : 3 );
        }
        // v1 (user: robust before fast): free slip at both boundaries -> robust mode always on (fine theta 1 and geo kept);
        // otherwise fine theta 1 only above lateral neighbour ratio 10 (geo stays on contrast > 1e7; SC 574804) (SC: radial-only
        // contrast on no-slip, d L8 1e4 125 -> 18 its).
        if ( app.count( "--stokes-one-fs-robust" ) == 0 )
            sp.one_fs_robust = 1;
        // v2: estimated kd bound on free slip only (GC G1: J30E 147 -> 54 its; on plates it stalls J100 plates, GC round 2)
        // v3: free slip back to the fixed bound (SC/GN: estimate stalls G5 0.35 A, 0 gives 110 its; the factor sweep 1.25/1.5/2
        // finds no common value); plates/no-slip keep the estimate with the max rule
        if ( app.count( "--stokes-mono-kd-lambda" ) == 0 )
            sp.mono_kd_lambda = fsfs ? 0 : -1;
        // v3: robust mode switches the multigrid cycle to the original double Mono unless GCA is raised (HB G3 28/28,
        // HW craton fs, HS L9 B plates were fixed by the mono_float 0 path; HS: double under raised GCA costs 2-4x)
        // v4: free slip double only above contrast 1e7 or layer-mean radial ratio 8 (A, thick shells stay float: A Stotz 14.4 s,
        // G5 0.35 A converges); plates keep double whenever robust (v3: G2 plates, HB P4, B plates)
        if ( app.count( "--stokes-hc-auto-double" ) == 0 )
            sp.hc_auto_double = fsfs ? 0 : -1; // v4r2: free slip double only via the layer ratio (X23 fs 30 -> 43 s with 1e7, C/W +40 %)
        if ( app.count( "--stokes-hc-auto-double-lrr" ) == 0 )
            sp.hc_auto_double_lrr = fsfs ? 8 : 0;
        if ( app.count( "--stokes-hc-auto-double-mono" ) == 0 )
            sp.hc_auto_double_mono = 1;
        // v4: the gate is off (GN 574965: Mono double under raised GCA keeps C/W within target, +30-50 %)
        // v4: GCA gate off on free slip only (C/W fs double under GCA 7 within target); plates keep it (gate off: G2 craton
        // plates 16 -> 97 its, G2 all plates stall, GN pl4/v4s085)
        if ( app.count( "--stokes-hc-auto-double-gca-gate" ) == 0 )
            sp.hc_auto_double_gca_gate = fsfs ? 0 : 1;
        // v4: free slip, layer-mean radial ratio > 8 -> GCA fine-2 (GC 574972; always-on diverges G2 all fs, GN 574984)
        if ( app.count( "--stokes-hc-lrr-gca" ) == 0 )
            sp.hc_lrr_gca = 8;
        // v4 (HS 15a38524): free slip, lateral ratio < 10 -> interior-only kd probing (P fs 7.4-8.4 -> 5.9-6.9 s, its unchanged)
        if ( app.count( "--stokes-hc-kdfast-lat" ) == 0 )
            sp.hc_kdfast_lat = 10;
        // plates / no-slip: the estimate may only raise the fixed bound (GC 574861: EXP100 plates stall fixed, J100 plates
        // stall with the plain estimate; max rule passes all); free slip needs the plain estimate (J30E 138 vs 54 its)
        if ( !fsfs && app.count( "--stokes-mono-kd-lambda-floor" ) == 0 )
            sp.mono_kd_lambda_floor = 1;
        // v4 (HB 574997): soft floor max(0.85, estimate ratio) x fixed: J100 30, J100E 48, G2 all 47 its (s = 1 stalls the last two)
        if ( !fsfs && app.count( "--stokes-mono-kd-lambda-floor-s" ) == 0 )
            sp.mono_kd_lambda_floor_s = 0.85;
        if ( fsfs && sp.one_fs_robust && app.count( "--stokes-hc-auto-contrast" ) == 0 )
            sp.hc_auto_contrast = 1.0; // robust whenever the viscosity is not constant
        if ( !fsfs && app.count( "--stokes-hc-lat-gate" ) == 0 )
            sp.hc_lat_gate = 10;
        // (HW G2 proposal "plates: GCA on all coarse levels in robust mode" reverted in v2: A plates 34 -> 49 its at 1e-6,
        //  plates tails at 1e-8 stall a decade higher (HS G6). Plates keep the lateral-ratio GCA switch.)
        // (GC) third tier: contrast > 3e8 -> GCA to fine-1 (free slip) / fine-2 (other BCs); a negative value disables
        if ( sp.hc_tier3_contrast == 0 )
            sp.hc_tier3_contrast = 3e8;
        if ( fsfs )
        {
            // target10 free-slip set
            if ( app.count( "--stokes-rotation-free-operator" ) == 0 ) sp.rotation_free_operator = true;
            if ( app.count( "--stokes-velocity-deflation-nodes" ) == 0 ) sp.velocity_deflation_nodes = "0.75,0.8125,0.875,0.90625,0.9375,0.96875";
            if ( app.count( "--stokes-deflation-skip-residual" ) == 0 ) sp.deflation_skip_residual = true;
            if ( app.count( "--stokes-deflation-float-z" ) == 0 ) sp.deflation_float_z = true;
            if ( app.count( "--stokes-mono-fine-pre-sweeps" ) == 0 ) sp.mono_fine_pre_sweeps = 2;
            if ( app.count( "--stokes-mono-fine-post-sweeps" ) == 0 ) sp.mono_fine_post_sweeps = 2;
            if ( app.count( "--stokes-mono-pstep-ahat" ) == 0 ) sp.mono_pstep_ahat = 1;
            if ( app.count( "--stokes-mono-pstep-ahat-scale" ) == 0 ) sp.mono_pstep_ahat_scale = 1.5;
            // robust mode only: fine 3/1 + fine smoother steps 1, low 2/2 (GC, HS), T2 x 4 hats coarse space (HW)
            if ( app.count( "--stokes-hc-robust-fine-pre" ) == 0 ) sp.hc_robust_fine_pre = 3;
            if ( app.count( "--stokes-hc-robust-fine-post" ) == 0 ) sp.hc_robust_fine_post = 1;
            if ( app.count( "--stokes-hc-robust-fine-steps" ) == 0 ) sp.hc_robust_fine_steps = 1;
            if ( app.count( "--stokes-hc-robust-low-pre" ) == 0 ) sp.hc_robust_low_pre = 2;
            if ( app.count( "--stokes-hc-robust-low-post" ) == 0 ) sp.hc_robust_low_post = 2;
            // (HS, L9 B Stotz breakdown) low sweeps on vl <= min(fine-2, 4): L8 bit-identical, L9 B Stotz 78-81 its
            if ( app.count( "--stokes-mono-low-max-level" ) == 0 ) sp.mono_low_max_level = 4;
            if ( app.count( "--stokes-coarse-space-kinds" ) == 0 ) sp.coarse_space_kinds = "o";
            if ( app.count( "--stokes-coarse-space-lmax" ) == 0 ) sp.coarse_space_lmax = 2;
            if ( app.count( "--stokes-coarse-space-mode" ) == 0 ) sp.coarse_space_mode = 2;
            if ( app.count( "--stokes-coarse-space-nodes" ) == 0 ) sp.coarse_space_nodes = "0,0.5,0.9,1";
            if ( app.count( "--stokes-hc-robust-coarse-space" ) == 0 ) sp.hc_robust_coarse_space = 1;
            // (BF-C) thin shells: radial-line smoother on the finest level when the cell aspect ratio (lateral spacing
            // ~1.107 r / 2^L over radial spacing (r_surf - r_cmb) / 2^(L + radial_extra_levels)) exceeds 2: radius ratio
            // 0.8 -> 2.8 (P Stotz 30 55 -> 33 its), Earth 0.55 -> 1.2 (off: no gain there, +1.3 s). Free slip only
            // (thin-shell plates stall with it), never on coarser levels (2 levels stall).
            const auto&  mp     = parameters.mesh_parameters;
            const double aspect = 1.107 * std::pow( 2.0, mp.radial_extra_levels ) /
                                  ( 1.0 - mp.radius_cmb_m / mp.radius_surface_m );
            if ( aspect > 2.0 )
            {
                sp.mono_line_mode   = 1;
                sp.mono_line_levels = 1;
            }
            util::logroot << "\nONE-SOLVER: cell aspect ratio " << aspect << " -> radial-line smoother on the finest level "
                          << ( aspect > 2.0 ? "ON" : "off" ) << std::endl;
        }
        else
        {
            // (GC) robust mode only: degree-1 toroidal x 4 hats coarse space (E23 plates plateau = 99 % T1 under the lid)
            // agent HB: explicit options override (experiments only)
            if ( app.count( "--stokes-coarse-space-kinds" ) == 0 ) sp.coarse_space_kinds = "c"; // v4r2 (HB kind c: plates 20/20, GN pl4/v4c)
            if ( app.count( "--stokes-coarse-space-lmax" ) == 0 ) sp.coarse_space_lmax = 1;
            if ( app.count( "--stokes-coarse-space-mode" ) == 0 ) sp.coarse_space_mode = 2;
            if ( app.count( "--stokes-coarse-space-nodes" ) == 0 ) sp.coarse_space_nodes = "0,0.5,0.9,1";
            if ( app.count( "--stokes-hc-robust-coarse-space" ) == 0 ) sp.hc_robust_coarse_space = 1;
        }
        util::logroot << "\nONE-SOLVER: robust auto switches on, BC set " << ( fsfs ? "free slip" : "no-slip / plates" )
                      << std::endl;
    }
    // Setting parameters for low-memory mode
    if ( parameters.stokes_solver_parameters.low_mem )
    {
        parameters.stokes_solver_parameters.float_krylov_basis = true;
        parameters.energy_solver_parameters.float_krylov_basis = true;
        parameters.stokes_solver_parameters.krylov_restart =
            std::min< int >( parameters.stokes_solver_parameters.krylov_restart, 5 );
        parameters.energy_solver_parameters.krylov_restart =
            std::min< int >( parameters.energy_solver_parameters.krylov_restart, 5 );
        parameters.stokes_solver_parameters.viscous_pc_num_smoothing_steps_prepost =
            std::min< int >( parameters.stokes_solver_parameters.viscous_pc_num_smoothing_steps_prepost, 1 );

        util::logroot
            << "\nWARNING: Low-memory mode set. Limiting --stokes-krylov-restart and --energy-krylov-restart to a maximum of 5 and --stokes-viscous-pc-num-smoothing-steps-prepost to 1."
            << std::endl;
        util::logroot << "Krylov basis functions are single precision." << std::endl;
    }
    util::logroot << std::endl;

    if ( !parameters.output_config_file.empty() )
    {
        util::logroot << "Writing config file to " << parameters.output_config_file << " and exiting." << std::endl;
        std::ofstream config_file( parameters.output_config_file );
        config_file << app.config_to_str( true, parameters.devel_parameters.print_parameter_descriptions );
    }

    return { parameters };
}

}; // namespace terra::mantlecirculation
