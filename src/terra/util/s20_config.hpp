#pragma once
// Fixed configuration of the Stokes solver "s20-c1" (champion of the recorded search 2, 2026-12-11).
// The solver code used to read these values from environment variables; they are constants here.
// Only the test-problem hooks of the snapshot driver (list below) are still read from the environment.
#include <cstdlib>
#include <cstring>

namespace terra {

inline const char* s20_env( const char* name )
{
    struct KV { const char* k; const char* v; };
    static const KV fixed[] = {
        { "S2_KD_EST_LEVELS", "1" },
        { "S2_KD_POWER_ITS", "5" },
        { "S2_KD_FLOOR_UNEST", "1.05" },
        { "S2_GATE_B_FPRE", "1" },
        { "S2_CX_WK", "1" },
        { "S2_CX_WK_A", "0.5" },
        { "S2_CX_WK_B", "1" },
        { "S2_CX_WK_CHECK", "5" },
        { "S2_CX_F10_MAX", "0.08" },
        { "S2_H12", "1" },
        { "S2_PIN", "1" },
        { "HS_KMIN", "4" },
        { "S2_KSAFE", "1,0,1" },
        { "S2_KRHO", "0.2" },
        { "S2_KGATE", "20,4" },
        { "S2_KDEEP_GATE", "3e5,1e300,1" },
        { "S2_FPRE_GATE", "10,1" },
        { "S2_KDLAT_ALLBC", "1" },
        { "S2_FB", "1" },
        { "S2_FB_W", "30" },
        { "S2_FB_F", "2" },
        { "S2_FB_MIN", "50" },
        { "S2_MAXITS", "2000" },
        { "S2_CGC_FINE", "0.7,1,1,0,1e300,1e300,10" },
        { "S2_KDX", "2" },
        { "S2_BLK", "2" },
        { "S2_BLK_RING", "1" },
        { "S2_BLK_MODE", "1" },
        { "S2_BLK_ROTP", "1" },
        { "S2_BLK_FMAX", "0.05" },
        { "S2_BLK_LSWEEPS", "16" },
        { "S2_GEO", "1" },
        { "S2_GATE_B_NLAT_MAX", "10" },
        { "S2_GEO_CGC_PL", "0.55,0" },
        { "S2_PLAM_C", "0.8" },
        { "S2_GATE_LOW", "5e-4,3000" },
        { "TERRA_FGMRES_GS", "1" },
    };
    static const char* problem_hooks[] = {
        "TERRA_GN_WEAK",
        "TERRA_G4_LOGN",
        "TERRA_G4_VORONOI",
        "TERRA_G4_CLAMP",
        "TERRA_GN_GUESS_STEP",
        "TERRA_GN_RADIAL",
        "TERRA_HS_FORCING",
        "TERRA_HW_GEO",
        "TERRA_GN_ETA_POW",
        "TERRA_GN_LOAD_LEVEL",
        "TERRA_GN_TSHARP",
        "TERRA_HB_ETA_LOAD",
        "TERRA_HW_LOAD_FW",
    };
    for ( const auto& e : fixed )
        if ( std::strcmp( name, e.k ) == 0 )
            return e.v;
    for ( const char* p : problem_hooks )
        if ( std::strcmp( name, p ) == 0 )
            return std::getenv( name );
    return nullptr;
}

} // namespace terra
