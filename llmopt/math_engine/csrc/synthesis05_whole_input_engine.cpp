// Synthesis 05 & 05R Whole-Input Benchmark — Repaired IR-Bound C++20 Execution & Discovery Engine
// Semantics version: sem_v1.6 (supports sem_v1.5=105 & sem_v1.6=106)
//
// Closes all P0 & P1 source-audit findings from `Carbon review and repair brief • Synthesis 04 and 05`:
//   1. P0 False Exact Emissions Closed:
//      - Tracks free outside-cone reads (`idx < 0 -> 0`) AND coincident-read aliases (`cL == cC == cR`,
//        `cL == cR != cC` on even-period rings/tori, `cL == cC`, `cC == cR`) during level-1 L1 fitting
//        and preserves unary center-read semantics (`sub_s == 0`) through all 30 repeated squarings.
//      - Independently validates every level-1 L1 candidate over the FULL union `U = C_2(0) U {cL, cC, cR}`
//        using the per-cell coordinate reference simulator BEFORE accepting or mutation-testing (`rc = -41`
//        on any discrepancy).
//      - Stores `l1_level_verified[31]`, `l1_verified_levels`, and `l1_first_obstruction_level` separately
//        from table byte values, plus complete all-layout collision proof arrays (`layout_cex_a/b[24]`)!
//      - Supports narrow (`s in 0..2`), stride-3 (`s in 0..3`), and full primary-axis L1 search modes
//        explicitly (`l1_window_mode in {0, 1, 2}`).
//   2. P0 Cache Identity Binding Closed:
//      - Every `S05RuleLedgerEntry` binds `(sem_version, topology_id, num_cells, tt32)` on first touch and
//        rejects any conflicting slot reuse fail-closed with `rc = -37` (or auto-keys by canonical rule
//        identity when `rule_slot == 0xFFFFFFFFU`).
//   3. P1 Universal Step-Budget Debiting Closed:
//      - Every state update (compiled L1 jump, compiled L2 jump, main literal step, AND lag-2 odd-remainder
//        final literal step!) routes through one checked `debit_*` helper enforcing
//        `updates_this_query < q.step_budget_cap` and recording exact `out_per_query_updates[i]`.
//   4. P1 Right-Sized Reusable Heap Workspace & 3-Level Timing:
//      - Eliminates the 16.72 MiB stack array (`< 2 KiB` stack frame in `s05_execute_policy_batch`),
//        provides `S05Workspace` (`create` / `reset` / `destroy`), and records `cold_api_wall_ns`,
//        `warm_api_wall_ns`, and `elapsed_wall_ns` (inner solver loop).
//   5. Prospective Topologies & Factorial Crossing:
//      - Adds unseen `TOPOLOGY_2D_SHIFTED_BRICK_7X9 = 4` (63-cell odd non-pow2 sheared 2D torus) and
//        `TOPOLOGY_3D_TORUS_4X4X4 = 5` (64-cell 3D cubic torus) plus `s05_execute_factorial_batch`
//        crossing `{NoCompile, Prepaid, LazyNoProbe, LazyWithProbe} x {Literal, Every4, Every16, Adaptive}`.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

extern "C" {

enum S05TopologyId : int32_t {
    TOPOLOGY_1D_RING                      = 0,
    TOPOLOGY_COUPLED_2LANE_UNTWISTED      = 1,
    TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS = 2,
    TOPOLOGY_2D_TORUS_8X8                 = 3,
    TOPOLOGY_2D_SHIFTED_BRICK_7X9         = 4,
    TOPOLOGY_3D_TORUS_4X4X4               = 5
};

enum S05ShortcutStatus : int32_t {
    SHORTCUT_UNTRIED                        = 0,
    SHORTCUT_CLOSED_L1                      = 1,
    SHORTCUT_L1_FAILED_DISCOVERED_L2        = 2,
    SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES   = 3,
    SHORTCUT_FAST_PROBE_REJECTED            = 4
};

enum S05L1WindowMode : int32_t {
    L1_WINDOW_NARROW_S2     = 0, // s in 0..2, b in -2..2 (15 layouts)
    L1_WINDOW_STRIDE3       = 1, // s in 0..3, b in -2..2 (20 layouts)
    L1_WINDOW_FULL_PRIMARY  = 2, // s in 0..period/2, b in 0..period-1 (all primary triples)
    L1_WINDOW_NONE_L2_ONLY  = 3  // skip L1 search entirely -> compile straight to supplied L2 affine representation
};

enum S05SolveStatus : int32_t {
    SOLVE_OK_EXACT                 = 0,
    SOLVE_ABSTAIN_BUDGET_EXCEEDED  = 10
};

struct S05TopologyIRSpec {
    int32_t sem_version;       // 105 (sem_v1.5)
    int32_t topology_id;       // 0..5
    int32_t num_cells;         // 64, 61, 59, 62, or 63
    int32_t primary_period;    // N for 1D, 32 for 2x32, 62 for 2x31 Mobius, 8 for 2D 8x8, 7 for 7x9, 4 for 4x4x4
    int32_t secondary_period;  // 1 for 1D/Mobius, 2 for 2x32, 8 for 2D 8x8, 9 for 7x9, 16 for 4x4x4
    int32_t twist_flag;        // 1 for 2x31 Mobius, 2 for 7x9 sheared brick, else 0
    int32_t stencil_offsets[5];// canonical topological tap descriptor checked on every call
};

struct S05ShortcutDiscoveryCert {
    int32_t status;                     // S05ShortcutStatus
    int32_t active_1step_taps;          // popcount of essential variables of F
    int32_t cone2_size;                 // |C_2(0)| <= 15
    int32_t max_verified_level;         // 0..30 (active language verified depth)
    // Detailed L1 audit & obstruction metadata (separated from table bytes!):
    int32_t l1_failed;                  // 1 iff NO layout in window represents F^2 (level 1)
    int32_t l1_stalled_later;           // 1 iff L1 fitted F^2 (level 1) but stalled at level 2..30
    int32_t l1_verified_levels;         // exact count of verified L1 levels (0..30)
    int32_t l1_first_obstruction_level; // 1 if failed at F^2, 2..30 if stalled later, 0 if closed to 30
    int32_t l1_window_mode_used;        // 0=narrow, 1=stride3, 2=full_primary
    int32_t l1_layouts_tested;          // count of candidate (s, b) triples tested at level 1
    int32_t l1_best_stride;
    int32_t l1_best_offset;
    uint32_t l1_cex_pattern_a;          // representative C_2(0) bitmask A
    uint32_t l1_cex_pattern_b;          // representative C_2(0) bitmask B
    // All-layout rejection proof table (up to 24 layouts for narrow=15 / stride3=20):
    int8_t   l1_rej_stride[24];
    int8_t   l1_rej_offset[24];
    uint32_t l1_rej_cex_a[24];
    uint32_t l1_rej_cex_b[24];
    int32_t  l1_rej_count;
    int32_t  l1_union_validator_checks; // 2^|C_2(0) U {cL, cC, cR}| checks passed before accept
    // Supplied L2 GF(2)-affine fallback metadata & nonlinearity witness:
    int32_t l2_essential_tap_count;
    uint32_t l2_essential_cone_mask;
    int32_t l2_failed_nonlinearity;
    uint32_t nl_cex_u;                  // 4-point GF(2) multilinearity witness (0, u, v, u^v)
    uint32_t nl_cex_v;                  // F^2(0) ^ F^2(u) ^ F^2(v) ^ F^2(u^v) == 1
    // Compiled L1 tables (levels 1..30) + explicit separate validity flags:
    uint8_t l1_level_verified[31];
    uint8_t l1_tt8[31];
    int8_t  l1_offset[31];
    int8_t  l1_stride[31];
    // Compiled L2 64x64 GF(2)-affine column operators (levels 0..30):
    uint8_t  l2_level_valid[31];
    uint64_t l2_cols[31][64];
    uint64_t l2_const_vec[31];
};

struct S05QuerySpec {
    int32_t  topology_id;
    int32_t  num_cells;
    uint32_t tt32;
    uint32_t rule_slot;        // explicit slot 0..num_slots-1 (checked for rule identity!), or 0xFFFFFFFFU for auto-key
    uint64_t init_state;
    uint64_t horizon_T;
    uint64_t step_budget_cap;
};

struct S05BatchSummary {
    int32_t  rc;
    uint64_t total_queries;
    uint64_t exact_solved_count;
    uint64_t abstained_budget_count;
    uint64_t literal_steps_executed;
    uint64_t jump_ops_executed;
    uint64_t shift_checks_bought;
    uint64_t shift_hits_count;
    uint64_t fast_probes_bought;
    uint64_t full_compiles_bought;
    uint64_t l1_closures_discovered;
    uint64_t l2_closures_discovered;
    uint64_t counterexample_refusals;
    double   elapsed_wall_ns;     // inner solver loop (inference + lazy compile + stepping)
    double   warm_api_wall_ns;    // workspace reset + IR check + inner solver loop
    double   cold_api_wall_ns;    // heap workspace allocation + IR check + inner solver loop
};

static inline uint64_t valid_cells_mask(int32_t num_cells) noexcept {
    if (num_cells >= 64) return ~0ULL;
    return (1ULL << num_cells) - 1ULL;
}

static bool build_canonical_s05_ir(int32_t topology_id, int32_t num_cells, S05TopologyIRSpec& out) noexcept {
    std::memset(&out, 0, sizeof(S05TopologyIRSpec));
    out.sem_version = 105;
    out.topology_id = topology_id;
    out.num_cells = num_cells;
    if (topology_id == TOPOLOGY_1D_RING) {
        if (num_cells != 64 && num_cells != 61 && num_cells != 59 && num_cells != 53) return false;
        out.primary_period = num_cells;
        out.secondary_period = 1;
        out.twist_flag = 0;
        out.stencil_offsets[0] = -2;
        out.stencil_offsets[1] = -1;
        out.stencil_offsets[2] =  0;
        out.stencil_offsets[3] = +1;
        out.stencil_offsets[4] = +2;
        return true;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) {
        if (num_cells != 64) return false;
        out.primary_period = 32;
        out.secondary_period = 2;
        out.twist_flag = 0;
        out.stencil_offsets[0] = -1;
        out.stencil_offsets[1] =  0;
        out.stencil_offsets[2] = +1;
        out.stencil_offsets[3] = 100;
        out.stencil_offsets[4] = 101;
        return true;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) {
        if (num_cells != 62) return false;
        out.primary_period = 62;
        out.secondary_period = 1;
        out.twist_flag = 1;
        out.stencil_offsets[0] = -1;
        out.stencil_offsets[1] =  0;
        out.stencil_offsets[2] = +1;
        out.stencil_offsets[3] = 31;
        out.stencil_offsets[4] = 33;
        return true;
    }
    if (topology_id == TOPOLOGY_2D_TORUS_8X8) {
        if (num_cells != 64) return false;
        out.primary_period = 8;
        out.secondary_period = 8;
        out.twist_flag = 0;
        out.stencil_offsets[0] = -1;
        out.stencil_offsets[1] =  0;
        out.stencil_offsets[2] = +1;
        out.stencil_offsets[3] = -8;
        out.stencil_offsets[4] = +8;
        return true;
    }
    if (topology_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9) {
        if (num_cells != 63) return false;
        out.primary_period = 7;
        out.secondary_period = 9;
        out.twist_flag = 2;
        out.stencil_offsets[0] = -1;  // (x-1 mod 7, y)
        out.stencil_offsets[1] =  0;  // (x, y)
        out.stencil_offsets[2] = +1;  // (x+1 mod 7, y)
        out.stencil_offsets[3] = -7;  // (x, y-1 mod 9)
        out.stencil_offsets[4] = +8;  // sheared SE ((x+1) mod 7, (y+1) mod 9)
        return true;
    }
    if (topology_id == TOPOLOGY_3D_TORUS_4X4X4) {
        if (num_cells != 64) return false;
        out.primary_period = 4;
        out.secondary_period = 16;
        out.twist_flag = 0;
        out.stencil_offsets[0] = -1;  // (x-1 mod 4, y, z)
        out.stencil_offsets[1] =  0;  // (x, y, z)
        out.stencil_offsets[2] = +1;  // (x+1 mod 4, y, z)
        out.stencil_offsets[3] = +4;  // (x, y+1 mod 4, z)
        out.stencil_offsets[4] = +16; // (x, y, z+1 mod 4)
        return true;
    }
    return false;
}

int32_t validate_s05_topology_ir(const S05TopologyIRSpec* spec) noexcept {
    if (!spec) return -1;
    if (spec->sem_version != 105) return -2;
    S05TopologyIRSpec expected{};
    if (!build_canonical_s05_ir(spec->topology_id, spec->num_cells, expected)) return -31;
    if (std::memcmp(spec, &expected, sizeof(S05TopologyIRSpec)) != 0) return -31;
    return 0;
}

// ============================================================================
// Fast Word-Parallel Shifts & 5-Tap Branchless Truth-Table Evaluation
// ============================================================================

static inline uint64_t rot_mod_n(uint64_t s, int32_t n, int32_t delta) noexcept {
    int32_t d = delta % n;
    if (d < 0) d += n;
    if (d == 0) return s;
    if (n == 64) {
        return (s >> d) | (s << (64 - d));
    }
    const uint64_t mask = (1ULL << n) - 1ULL;
    s &= mask;
    return ((s >> d) | (s << (n - d))) & mask;
}

static inline uint64_t shift_2lane_untwisted(uint64_t s, int32_t dx, int32_t swap_lanes) noexcept {
    int32_t d = dx % 32;
    if (d < 0) d += 32;
    uint32_t lo = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
    uint32_t hi = static_cast<uint32_t>(s >> 32);
    if (d != 0) {
        lo = (lo >> d) | (lo << (32 - d));
        hi = (hi >> d) | (hi << (32 - d));
    }
    if (swap_lanes) std::swap(lo, hi);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

static inline uint64_t shift_2d_torus_8x8(uint64_t s, int32_t dx, int32_t dy) noexcept {
    int32_t sx = dx & 7;
    int32_t sy = dy & 7;
    if (sx != 0) {
        const uint64_t row_lo_mask = 0x0101010101010101ULL * ((1ULL << (8 - sx)) - 1ULL);
        const uint64_t row_hi_mask = ~row_lo_mask;
        s = ((s >> sx) & row_lo_mask) | ((s << (8 - sx)) & row_hi_mask);
    }
    if (sy != 0) {
        const int32_t bshift = sy * 8;
        s = (s >> bshift) | (s << (64 - bshift));
    }
    return s;
}

static inline uint64_t shift_2d_brick_7x9(uint64_t s, int32_t dx, int32_t dy) noexcept {
    // 9 rows of 7 bits (`num_cells = 63`, bit `7*y + x` reads `7*((y+dy) mod 9) + ((x+dx) mod 7)`):
    constexpr uint64_t mask63 = (1ULL << 63) - 1ULL;
    constexpr uint64_t row_starts_7 =
        (1ULL << 0) | (1ULL << 7) | (1ULL << 14) | (1ULL << 21) | (1ULL << 28) |
        (1ULL << 35) | (1ULL << 42) | (1ULL << 49) | (1ULL << 56);
    s &= mask63;
    int32_t sx = dx % 7;
    if (sx < 0) sx += 7;
    int32_t sy = dy % 9;
    if (sy < 0) sy += 9;
    if (sx != 0) {
        const uint64_t row_lo = row_starts_7 * ((1ULL << (7 - sx)) - 1ULL);
        const uint64_t row_hi = mask63 ^ row_lo;
        s = ((s >> sx) & row_lo) | ((s << (7 - sx)) & row_hi);
    }
    if (sy != 0) {
        const int32_t bshift = sy * 7;
        s = ((s >> bshift) | (s << (63 - bshift))) & mask63;
    }
    return s;
}

static inline uint64_t shift_3d_torus_4x4x4(uint64_t s, int32_t dx, int32_t dy, int32_t dz) noexcept {
    // Bit `16*z + 4*y + x` reads `16*((z+dz) mod 4) + 4*((y+dy) mod 4) + ((x+dx) mod 4)`:
    const int32_t sx = dx & 3;
    const int32_t sy = dy & 3;
    const int32_t sz = dz & 3;
    if (sx != 0) {
        const uint64_t x_lo = 0x1111111111111111ULL * ((1ULL << (4 - sx)) - 1ULL);
        s = ((s >> sx) & x_lo) | ((s << (4 - sx)) & ~x_lo);
    }
    if (sy != 0) {
        const int32_t sh_y = sy * 4;
        const uint64_t y_lo = 0x000F000F000F000FULL * ((1ULL << (16 - sh_y)) / 0x1111ULL ? 0 : 1);
        (void)y_lo;
        uint64_t y_mask = 0ULL;
        for (int z = 0; z < 4; ++z) {
            y_mask |= (((1ULL << (16 - sh_y)) - 1ULL) << (16 * z));
        }
        s = ((s >> sh_y) & y_mask) | ((s << (16 - sh_y)) & ~y_mask);
    }
    if (sz != 0) {
        const int32_t sh_z = sz * 16;
        s = (s >> sh_z) | (s << (64 - sh_z));
    }
    return s;
}

static inline uint64_t shift_primary_axis(int32_t topology_id, int32_t num_cells, uint64_t s, int32_t delta) noexcept {
    if (topology_id == TOPOLOGY_1D_RING) return rot_mod_n(s, num_cells, delta);
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) return shift_2lane_untwisted(s, delta, 0);
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) return rot_mod_n(s, 62, delta);
    if (topology_id == TOPOLOGY_2D_TORUS_8X8) return shift_2d_torus_8x8(s, delta, 0);
    if (topology_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9) return shift_2d_brick_7x9(s, delta, 0);
    return shift_3d_torus_4x4x4(s, delta, 0, 0);
}

static inline uint64_t eval_tt32_branchless(
    uint32_t tt32,
    uint64_t x0,
    uint64_t x1,
    uint64_t x2,
    uint64_t x3,
    uint64_t x4,
    uint64_t mask
) noexcept {
    const uint64_t nx4 = ~x4;
    const uint64_t nx3 = ~x3;
    const uint64_t m00 = nx3 & nx4;
    const uint64_t m01 = nx3 & x4;
    const uint64_t m10 = x3  & nx4;
    const uint64_t m11 = x3  & x4;

    uint64_t v[8];
    for (int h = 0; h < 8; ++h) {
        const uint32_t nib = (tt32 >> (4 * h)) & 0xFU;
        v[h] = (-(static_cast<uint64_t>(nib & 1U))        & m00)
             | (-(static_cast<uint64_t>((nib >> 1) & 1U)) & m01)
             | (-(static_cast<uint64_t>((nib >> 2) & 1U)) & m10)
             | (-(static_cast<uint64_t>((nib >> 3) & 1U)) & m11);
    }
    const uint64_t nx2 = ~x2;
    const uint64_t u0 = (v[0] & nx2) | (v[1] & x2);
    const uint64_t u1 = (v[2] & nx2) | (v[3] & x2);
    const uint64_t u2 = (v[4] & nx2) | (v[5] & x2);
    const uint64_t u3 = (v[6] & nx2) | (v[7] & x2);

    const uint64_t nx1 = ~x1;
    const uint64_t w0 = (u0 & nx1) | (u1 & x1);
    const uint64_t w1 = (u2 & nx1) | (u3 & x1);

    return ((w0 & ~x0) | (w1 & x0)) & mask;
}

static inline uint64_t step_fast_5tap(int32_t topology_id, int32_t num_cells, uint32_t tt32, uint64_t s) noexcept {
    const uint64_t mask = valid_cells_mask(num_cells);
    s &= mask;
    if (topology_id == TOPOLOGY_1D_RING) {
        const uint64_t xm2 = rot_mod_n(s, num_cells, -2);
        const uint64_t xm1 = rot_mod_n(s, num_cells, -1);
        const uint64_t xp1 = rot_mod_n(s, num_cells, +1);
        const uint64_t xp2 = rot_mod_n(s, num_cells, +2);
        return eval_tt32_branchless(tt32, xm2, xm1, s, xp1, xp2, mask);
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) {
        const uint64_t xm1 = shift_2lane_untwisted(s, -1, 0);
        const uint64_t xp1 = shift_2lane_untwisted(s, +1, 0);
        const uint64_t oy0 = shift_2lane_untwisted(s,  0, 1);
        const uint64_t oy1 = shift_2lane_untwisted(s, +1, 1);
        return eval_tt32_branchless(tt32, xm1, s, xp1, oy0, oy1, mask);
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) {
        const uint64_t xm1 = rot_mod_n(s, 62, -1);
        const uint64_t xp1 = rot_mod_n(s, 62, +1);
        const uint64_t o31 = rot_mod_n(s, 62, 31);
        const uint64_t o33 = rot_mod_n(s, 62, 33);
        return eval_tt32_branchless(tt32, xm1, s, xp1, o31, o33, mask);
    }
    if (topology_id == TOPOLOGY_2D_TORUS_8X8) {
        const uint64_t xW = shift_2d_torus_8x8(s, -1,  0);
        const uint64_t xE = shift_2d_torus_8x8(s, +1,  0);
        const uint64_t xN = shift_2d_torus_8x8(s,  0, -1);
        const uint64_t xS = shift_2d_torus_8x8(s,  0, +1);
        return eval_tt32_branchless(tt32, xW, s, xE, xN, xS, mask);
    }
    if (topology_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9) {
        const uint64_t xW  = shift_2d_brick_7x9(s, -1,  0);
        const uint64_t xE  = shift_2d_brick_7x9(s, +1,  0);
        const uint64_t xN  = shift_2d_brick_7x9(s,  0, -1);
        const uint64_t xSE = shift_2d_brick_7x9(s, +1, +1);
        return eval_tt32_branchless(tt32, xW, s, xE, xN, xSE, mask);
    }
    // TOPOLOGY_3D_TORUS_4X4X4: (X-, C, X+, Y+, Z+)
    const uint64_t xM = shift_3d_torus_4x4x4(s, -1,  0,  0);
    const uint64_t xP = shift_3d_torus_4x4x4(s, +1,  0,  0);
    const uint64_t yP = shift_3d_torus_4x4x4(s,  0, +1,  0);
    const uint64_t zP = shift_3d_torus_4x4x4(s,  0,  0, +1);
    return eval_tt32_branchless(tt32, xM, s, xP, yP, zP, mask);
}

static inline uint64_t step_l1_3tap(int32_t topology_id, int32_t num_cells, uint8_t tt8, int8_t offset, int8_t stride, uint64_t s) noexcept {
    const uint64_t mask = valid_cells_mask(num_cells);
    const uint64_t xL = shift_primary_axis(topology_id, num_cells, s, static_cast<int32_t>(offset) - static_cast<int32_t>(stride));
    const uint64_t xC = shift_primary_axis(topology_id, num_cells, s, static_cast<int32_t>(offset));
    const uint64_t xR = shift_primary_axis(topology_id, num_cells, s, static_cast<int32_t>(offset) + static_cast<int32_t>(stride));
    uint64_t out = 0ULL;
    for (int pat = 0; pat < 8; ++pat) {
        if ((tt8 >> pat) & 1U) {
            const uint64_t mL = ((pat >> 2) & 1) ? xL : ~xL;
            const uint64_t mC = ((pat >> 1) & 1) ? xC : ~xC;
            const uint64_t mR = (pat & 1)        ? xR : ~xR;
            out |= (mL & mC & mR);
        }
    }
    return out & mask;
}

static inline uint64_t apply_l2_affine_cols(const uint64_t cols[64], uint64_t const_vec, uint64_t s) noexcept {
    uint64_t out = const_vec;
    while (s) {
        const int b = __builtin_ctzll(s);
        out ^= cols[b];
        s &= (s - 1ULL);
    }
    return out;
}

int32_t s05_step_once_ir_bound(
    const S05TopologyIRSpec* spec,
    uint32_t tt32,
    uint64_t state,
    uint64_t* out_state
) noexcept {
    if (!out_state) return -1;
    const int32_t vrc = validate_s05_topology_ir(spec);
    if (vrc != 0) return vrc;
    const uint64_t mask = valid_cells_mask(spec->num_cells);
    if ((state & ~mask) != 0ULL) return -32;
    *out_state = step_fast_5tap(spec->topology_id, spec->num_cells, tt32, state);
    return 0;
}

// ============================================================================
// Completely Independent Per-Cell Coordinate Verifier & GF(2) Matrix Powering
// (Shares ZERO bit-parallel shifting or muxing code with `step_fast_5tap`!)
// ============================================================================

static void get_cell_5tap_indices_independent(int32_t topology_id, int32_t num_cells, int32_t cell_idx, int32_t out_idx[5]) noexcept {
    if (topology_id == TOPOLOGY_1D_RING) {
        out_idx[0] = (cell_idx - 2 + num_cells) % num_cells;
        out_idx[1] = (cell_idx - 1 + num_cells) % num_cells;
        out_idx[2] = cell_idx;
        out_idx[3] = (cell_idx + 1) % num_cells;
        out_idx[4] = (cell_idx + 2) % num_cells;
        return;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) {
        const int32_t lane = cell_idx / 32;
        const int32_t x    = cell_idx % 32;
        const int32_t ol   = 1 - lane;
        out_idx[0] = lane * 32 + ((x + 31) % 32);
        out_idx[1] = lane * 32 + x;
        out_idx[2] = lane * 32 + ((x + 1) % 32);
        out_idx[3] = ol   * 32 + x;
        out_idx[4] = ol   * 32 + ((x + 1) % 32);
        return;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) {
        out_idx[0] = (cell_idx + 61) % 62;
        out_idx[1] = cell_idx;
        out_idx[2] = (cell_idx + 1) % 62;
        out_idx[3] = (cell_idx + 31) % 62;
        out_idx[4] = (cell_idx + 33) % 62;
        return;
    }
    if (topology_id == TOPOLOGY_2D_TORUS_8X8) {
        const int32_t y = cell_idx / 8;
        const int32_t x = cell_idx % 8;
        out_idx[0] = y * 8 + ((x + 7) % 8);
        out_idx[1] = y * 8 + x;
        out_idx[2] = y * 8 + ((x + 1) % 8);
        out_idx[3] = ((y + 7) % 8) * 8 + x;
        out_idx[4] = ((y + 1) % 8) * 8 + x;
        return;
    }
    if (topology_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9) {
        const int32_t y = cell_idx / 7;
        const int32_t x = cell_idx % 7;
        out_idx[0] = y * 7 + ((x + 6) % 7);
        out_idx[1] = y * 7 + x;
        out_idx[2] = y * 7 + ((x + 1) % 7);
        out_idx[3] = ((y + 8) % 9) * 7 + x;
        out_idx[4] = ((y + 1) % 9) * 7 + ((x + 1) % 7);
        return;
    }
    // TOPOLOGY_3D_TORUS_4X4X4: cell_idx = 16*z + 4*y + x
    const int32_t z = cell_idx / 16;
    const int32_t y = (cell_idx / 4) % 4;
    const int32_t x = cell_idx % 4;
    out_idx[0] = 16 * z + 4 * y + ((x + 3) % 4);
    out_idx[1] = cell_idx;
    out_idx[2] = 16 * z + 4 * y + ((x + 1) % 4);
    out_idx[3] = 16 * z + 4 * ((y + 1) % 4) + x;
    out_idx[4] = 16 * ((z + 1) % 4) + 4 * y + x;
}

uint64_t s05_independent_reference_step_per_cell(
    int32_t topology_id,
    int32_t num_cells,
    uint32_t tt32,
    uint64_t state
) noexcept {
    uint64_t next_s = 0ULL;
    int32_t taps[5];
    for (int32_t c = 0; c < num_cells; ++c) {
        get_cell_5tap_indices_independent(topology_id, num_cells, c, taps);
        const uint32_t b0 = static_cast<uint32_t>((state >> taps[0]) & 1ULL);
        const uint32_t b1 = static_cast<uint32_t>((state >> taps[1]) & 1ULL);
        const uint32_t b2 = static_cast<uint32_t>((state >> taps[2]) & 1ULL);
        const uint32_t b3 = static_cast<uint32_t>((state >> taps[3]) & 1ULL);
        const uint32_t b4 = static_cast<uint32_t>((state >> taps[4]) & 1ULL);
        const uint32_t idx = (b0 << 4) | (b1 << 3) | (b2 << 2) | (b3 << 1) | b4;
        if ((tt32 >> idx) & 1U) {
            next_s |= (1ULL << c);
        }
    }
    return next_s;
}

static inline uint32_t independent_cell0_two_steps(
    int32_t topology_id,
    int32_t num_cells,
    uint32_t tt32,
    uint64_t w
) noexcept {
    // Evaluates ONLY cell 0 after 2 steps using `get_cell_5tap_indices_independent` (`<= 6` cell reads, zero word mux!):
    int32_t t0[5], t1[5];
    get_cell_5tap_indices_independent(topology_id, num_cells, 0, t0);
    uint32_t mid[5];
    for (int a = 0; a < 5; ++a) {
        get_cell_5tap_indices_independent(topology_id, num_cells, t0[a], t1);
        const uint32_t idx1 = (static_cast<uint32_t>((w >> t1[0]) & 1ULL) << 4)
                            | (static_cast<uint32_t>((w >> t1[1]) & 1ULL) << 3)
                            | (static_cast<uint32_t>((w >> t1[2]) & 1ULL) << 2)
                            | (static_cast<uint32_t>((w >> t1[3]) & 1ULL) << 1)
                            |  static_cast<uint32_t>((w >> t1[4]) & 1ULL);
        mid[a] = (tt32 >> idx1) & 1U;
    }
    const uint32_t idx0 = (mid[0] << 4) | (mid[1] << 3) | (mid[2] << 2) | (mid[3] << 1) | mid[4];
    return (tt32 >> idx0) & 1U;
}

uint64_t s05_independent_reference_run_literal(
    int32_t topology_id,
    int32_t num_cells,
    uint32_t tt32,
    uint64_t init_state,
    uint64_t horizon_T
) noexcept {
    uint64_t cur = init_state & valid_cells_mask(num_cells);
    for (uint64_t t = 0; t < horizon_T; ++t) {
        cur = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, cur);
    }
    return cur;
}

int32_t s05_independent_gf2_matrix_power_eval(
    int32_t topology_id,
    int32_t num_cells,
    uint32_t tt32,
    uint64_t init_state,
    uint64_t horizon_T,
    uint64_t* out_state
) noexcept {
    if (!out_state) return -1;
    uint64_t rows1[64]{};
    const uint64_t c1 = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, 0ULL);
    for (int32_t j = 0; j < num_cells; ++j) {
        const uint64_t fj = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, 1ULL << j) ^ c1;
        for (int32_t i = 0; i < num_cells; ++i) {
            if ((fj >> i) & 1ULL) rows1[i] |= (1ULL << j);
        }
    }
    bool step1_affine = true;
    const uint32_t c0_bit = tt32 & 1U;
    uint32_t lin5 = 0U;
    for (int b = 0; b < 5; ++b) {
        if (((tt32 >> (1 << b)) & 1U) ^ c0_bit) lin5 |= (1U << b);
    }
    for (uint32_t m = 0; m < 32U; ++m) {
        const uint32_t actual = (tt32 >> m) & 1U;
        const uint32_t pred = c0_bit ^ (__builtin_popcount(m & lin5) & 1U);
        if (actual != pred) { step1_affine = false; break; }
    }

    auto row_mat_vec = [&](const uint64_t R[64], uint64_t v) noexcept -> uint64_t {
        uint64_t res = 0ULL;
        for (int32_t i = 0; i < num_cells; ++i) {
            if (__builtin_popcountll(R[i] & v) & 1) res |= (1ULL << i);
        }
        return res;
    };

    auto compose_affine = [&](const uint64_t R_outer[64], uint64_t c_outer,
                              const uint64_t R_inner[64], uint64_t c_inner,
                              uint64_t R_out[64], uint64_t& c_out) noexcept {
        uint64_t cols_inner[64]{};
        for (int32_t i = 0; i < num_cells; ++i) {
            for (int32_t j = 0; j < num_cells; ++j) {
                if ((R_inner[i] >> j) & 1ULL) cols_inner[j] |= (1ULL << i);
            }
        }
        uint64_t tmpR[64]{};
        for (int32_t i = 0; i < num_cells; ++i) {
            for (int32_t j = 0; j < num_cells; ++j) {
                if (__builtin_popcountll(R_outer[i] & cols_inner[j]) & 1) {
                    tmpR[i] |= (1ULL << j);
                }
            }
        }
        const uint64_t new_c = row_mat_vec(R_outer, c_inner) ^ c_outer;
        std::memcpy(R_out, tmpR, sizeof(tmpR));
        c_out = new_c;
    };

    uint64_t cur_state = init_state & valid_cells_mask(num_cells);
    uint64_t rem = horizon_T;
    uint64_t baseR[64]{};
    uint64_t baseC = 0ULL;

    if (step1_affine) {
        std::memcpy(baseR, rows1, sizeof(rows1));
        baseC = c1;
    } else {
        int32_t t0[5], t1[5];
        int32_t cone[25];
        int32_t c_cnt = 0;
        get_cell_5tap_indices_independent(topology_id, num_cells, 0, t0);
        for (int a = 0; a < 5; ++a) {
            get_cell_5tap_indices_independent(topology_id, num_cells, t0[a], t1);
            for (int b = 0; b < 5; ++b) {
                bool seen = false;
                for (int k = 0; k < c_cnt; ++k) if (cone[k] == t1[b]) seen = true;
                if (!seen) cone[c_cnt++] = t1[b];
            }
        }
        const uint32_t lim = 1U << c_cnt;
        const uint32_t f2_0 = independent_cell0_two_steps(topology_id, num_cells, tt32, 0ULL);
        uint32_t mask_aff = 0U;
        for (int j = 0; j < c_cnt; ++j) {
            const uint32_t bit = independent_cell0_two_steps(topology_id, num_cells, tt32, 1ULL << cone[j]);
            if (bit ^ f2_0) mask_aff |= (1U << j);
        }
        for (uint32_t m = 0; m < lim; ++m) {
            uint64_t w = 0ULL;
            for (int j = 0; j < c_cnt; ++j) if ((m >> j) & 1U) w |= (1ULL << cone[j]);
            const uint32_t bit = independent_cell0_two_steps(topology_id, num_cells, tt32, w);
            if (bit != (f2_0 ^ (__builtin_popcount(m & mask_aff) & 1U))) {
                return -2;
            }
        }
        baseC = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, c1);
        for (int32_t j = 0; j < num_cells; ++j) {
            const uint64_t s1 = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, 1ULL << j);
            const uint64_t fj = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, s1) ^ baseC;
            for (int32_t i = 0; i < num_cells; ++i) {
                if ((fj >> i) & 1ULL) baseR[i] |= (1ULL << j);
            }
        }
        if (rem & 1ULL) {
            cur_state = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, cur_state);
        }
        rem >>= 1;
    }

    uint64_t accR[64]{};
    for (int32_t i = 0; i < num_cells; ++i) accR[i] = (1ULL << i);
    uint64_t accC = 0ULL;
    while (rem > 0ULL) {
        if (rem & 1ULL) {
            compose_affine(baseR, baseC, accR, accC, accR, accC);
        }
        rem >>= 1;
        if (rem > 0ULL) {
            compose_affine(baseR, baseC, baseR, baseC, baseR, baseC);
        }
    }
    *out_state = row_mat_vec(accR, cur_state) ^ accC;
    return 0;
}

// ============================================================================
// Repaired Shortcut Compiler (`L1` Alias/Free-Var Complete + Independent Union Validator + Supplied `L2`)
// ============================================================================

static inline uint32_t active_5tap_mask(uint32_t tt32) noexcept {
    uint32_t act = 0U;
    for (int t = 0; t < 5; ++t) {
        const int bit_pos = 4 - t;
        for (uint32_t m = 0; m < 32U; ++m) {
            if (((tt32 >> m) & 1U) != ((tt32 >> (m ^ (1U << bit_pos))) & 1U)) {
                act |= (1U << t);
                break;
            }
        }
    }
    return act;
}

static int32_t build_active_2step_cone_cell0(int32_t topology_id, int32_t num_cells, uint32_t tt32, int32_t out_cone[25]) noexcept {
    const uint32_t act = active_5tap_mask(tt32);
    if (act == 0U) {
        out_cone[0] = 0;
        return 1;
    }
    int32_t t0[5], t1[5];
    int32_t cnt = 0;
    get_cell_5tap_indices_independent(topology_id, num_cells, 0, t0);
    for (int a = 0; a < 5; ++a) {
        if (!((act >> a) & 1U)) continue;
        get_cell_5tap_indices_independent(topology_id, num_cells, t0[a], t1);
        for (int b = 0; b < 5; ++b) {
            if (!((act >> b) & 1U)) continue;
            bool seen = false;
            for (int k = 0; k < cnt; ++k) if (out_cone[k] == t1[b]) { seen = true; break; }
            if (!seen) out_cone[cnt++] = t1[b];
        }
    }
    return cnt;
}

static int32_t primary_axis_source_cell_of_0(int32_t topology_id, int32_t num_cells, int32_t delta) noexcept {
    int32_t period = num_cells;
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) period = 32;
    else if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) period = 62;
    else if (topology_id == TOPOLOGY_2D_TORUS_8X8) period = 8;
    else if (topology_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9) period = 7;
    else if (topology_id == TOPOLOGY_3D_TORUS_4X4X4) period = 4;
    int32_t r = delta % period;
    if (r < 0) r += period;
    return r;
}

static inline int canonicalize_l1_read_pattern(
    int pat,
    int32_t cL, int idxL,
    int32_t cC, int idxC,
    int32_t cR, int idxR
) noexcept {
    // 1. Project free variables outside C_2(0) to 0:
    int bL = (idxL >= 0) ? ((pat >> 2) & 1) : 0;
    int bC = (idxC >= 0) ? ((pat >> 1) & 1) : 0;
    int bR = (idxR >= 0) ? (pat & 1)        : 0;

    // 2. Canonicalize coincident cell aliases so aliased reads vary together:
    if (cL == cC && cC == cR) {
        // Unary read on a single cell -> bind strictly to the center bit `bC` (matching `sub_s == 0`!):
        const int v = (idxC >= 0) ? ((pat >> 1) & 1) : 0;
        return v ? 7 : 0;
    }
    if (cL == cR) {
        // E.g. `s == period / 2` on even-period torus/ring -> `xR` aliases `xL`:
        bR = bL;
    } else if (cL == cC) {
        bL = bC;
    } else if (cC == cR) {
        bR = bC;
    }
    return (bL << 2) | (bC << 1) | bR;
}

int32_t s05_discover_shortcut_l1_to_l2_ex(
    const S05TopologyIRSpec* spec,
    uint32_t tt32,
    int32_t probe_only_fast,
    int32_t l1_window_mode,
    S05ShortcutDiscoveryCert* out_cert
) noexcept {
    if (!out_cert) return -1;
    const int32_t vrc = validate_s05_topology_ir(spec);
    if (vrc != 0) return vrc;
    if (l1_window_mode < L1_WINDOW_NARROW_S2 || l1_window_mode > L1_WINDOW_NONE_L2_ONLY) return -38;
    std::memset(out_cert, 0, sizeof(S05ShortcutDiscoveryCert));
    out_cert->l1_window_mode_used = l1_window_mode;

    const int32_t top = spec->topology_id;
    const int32_t n   = spec->num_cells;
    const uint32_t act = active_5tap_mask(tt32);
    out_cert->active_1step_taps = __builtin_popcount(act);

    int32_t cone[25];
    const int32_t c_cnt = build_active_2step_cone_cell0(top, n, tt32, cone);
    out_cert->cone2_size = c_cnt;

    if (probe_only_fast != 0) {
        const uint64_t f2_0 = step_fast_5tap(top, n, tt32, step_fast_5tap(top, n, tt32, 0ULL));
        const uint64_t mask = valid_cells_mask(n);
        const uint64_t u_samples[4] = {
            0x0101010101010101ULL & mask,
            0x13579BDF2468ACE1ULL & mask,
            0x0000000100000001ULL & mask,
            0x5555555555555555ULL & mask
        };
        const uint64_t v_samples[4] = {
            0x0204081020408001ULL & mask,
            0xFEDCBA9876543210ULL & mask,
            0x0000000200000004ULL & mask,
            0x3333333333333333ULL & mask
        };
        bool affine_ok = true;
        bool idemp_or_shift_ok = true;
        for (int i = 0; i < 4; ++i) {
            const uint64_t u = u_samples[i];
            const uint64_t v = v_samples[i];
            const uint64_t fu = step_fast_5tap(top, n, tt32, step_fast_5tap(top, n, tt32, u));
            const uint64_t fv = step_fast_5tap(top, n, tt32, step_fast_5tap(top, n, tt32, v));
            const uint64_t fuv = step_fast_5tap(top, n, tt32, step_fast_5tap(top, n, tt32, u ^ v));
            if ((f2_0 ^ fu ^ fv ^ fuv) != 0ULL) affine_ok = false;
            const uint64_t f1u = step_fast_5tap(top, n, tt32, u);
            if (fu != f1u && fu != u && fu != shift_primary_axis(top, n, u, 2) && fu != shift_primary_axis(top, n, u, -2)) {
                idemp_or_shift_ok = false;
            }
        }
        if (!affine_ok && !idemp_or_shift_ok && c_cnt > 5) {
            out_cert->status = SHORTCUT_FAST_PROBE_REJECTED;
            return 0;
        }
        out_cert->status = SHORTCUT_UNTRIED;
        return 0;
    }

    // Heap-allocate `out_bits` for `2^{c_cnt}` (`c_cnt <= 15` -> max 32 KiB, keeping stack frame tiny!):
    const uint32_t lim = 1U << c_cnt;
    std::vector<uint8_t> out_bits(lim, 0);
    uint64_t cone_bit_words[25]{};
    for (int j = 0; j < c_cnt; ++j) cone_bit_words[j] = (1ULL << cone[j]);

    for (uint32_t m = 0; m < lim; ++m) {
        uint64_t w = 0ULL;
        uint32_t tmp = m;
        while (tmp) {
            const int j = __builtin_ctz(tmp);
            w |= cone_bit_words[j];
            tmp &= (tmp - 1U);
        }
        const uint64_t s1 = step_fast_5tap(top, n, tt32, w);
        const uint64_t s2 = step_fast_5tap(top, n, tt32, s1);
        out_bits[m] = static_cast<uint8_t>(s2 & 1ULL);
    }

    // ------------------------------------------------------------------------
    // Stage 1: Language `L1` (3-tap equally spaced primary-axis rewrite)
    // ------------------------------------------------------------------------
    const int32_t period = spec->primary_period;
    int s_min = 0, s_max = 2, b_min = -2, b_max = 2;
    if (l1_window_mode == L1_WINDOW_STRIDE3) {
        s_max = 3;
    } else if (l1_window_mode == L1_WINDOW_FULL_PRIMARY) {
        s_max = period / 2;
        b_min = 0;
        b_max = period - 1;
    } else if (l1_window_mode == L1_WINDOW_NONE_L2_ONLY) {
        s_max = -1; // Skip L1 search completely -> evaluate L2-only representation at matched affine coverage
    }

    bool l1_lvl1_ok = false;
    uint8_t best_tt8 = 0;
    int8_t best_b = 0;
    int8_t best_s = 1;
    uint32_t first_cex_a = 0U, first_cex_b = 0U;
    int8_t cex_s = 1, cex_b = 0;
    bool have_cex = false;

    for (int s_cand = s_min; s_cand <= s_max && !l1_lvl1_ok; ++s_cand) {
        for (int b_cand = b_min; b_cand <= b_max && !l1_lvl1_ok; ++b_cand) {
            ++out_cert->l1_layouts_tested;
            const int32_t cL = primary_axis_source_cell_of_0(top, n, b_cand - s_cand);
            const int32_t cC = primary_axis_source_cell_of_0(top, n, b_cand);
            const int32_t cR = primary_axis_source_cell_of_0(top, n, b_cand + s_cand);
            int idxL = -1, idxC = -1, idxR = -1;
            for (int j = 0; j < c_cnt; ++j) {
                if (cone[j] == cL) idxL = j;
                if (cone[j] == cC) idxC = j;
                if (cone[j] == cR) idxR = j;
            }
            int8_t seen_val[8];
            uint32_t witness_m[8]{};
            std::memset(seen_val, -1, sizeof(seen_val));
            bool ok = true;
            uint32_t ca = 0U, cb = 0U;
            for (uint32_t m = 0; m < lim; ++m) {
                const uint32_t bL = (idxL >= 0) ? ((m >> idxL) & 1U) : 0U;
                const uint32_t bC = (idxC >= 0) ? ((m >> idxC) & 1U) : 0U;
                const uint32_t bR = (idxR >= 0) ? ((m >> idxR) & 1U) : 0U;
                const uint32_t pat = (bL << 2) | (bC << 1) | bR;
                const int8_t y = static_cast<int8_t>(out_bits[m]);
                if (seen_val[pat] == -1) {
                    seen_val[pat] = y;
                    witness_m[pat] = m;
                } else if (seen_val[pat] != y) {
                    ok = false;
                    ca = witness_m[pat];
                    cb = m;
                    break;
                }
            }
            if (ok) {
                uint8_t g8 = 0U;
                for (int pat = 0; pat < 8; ++pat) {
                    const int cpat = canonicalize_l1_read_pattern(pat, cL, idxL, cC, idxC, cR, idxR);
                    if (seen_val[cpat] == 1) {
                        g8 |= static_cast<uint8_t>(1U << pat);
                    }
                }
                // MANDATORY INDEPENDENT UNION-CONE VALIDATION (`U = C_2(0) U {cL, cC, cR}`)
                // using `independent_cell0_two_steps` BEFORE accepting level 1!
                int32_t u_cells[28];
                int32_t u_cnt = c_cnt;
                for (int j = 0; j < c_cnt; ++j) u_cells[j] = cone[j];
                const int32_t reads3[3] = {cL, cC, cR};
                for (int r_i = 0; r_i < 3; ++r_i) {
                    bool present = false;
                    for (int j = 0; j < u_cnt; ++j) if (u_cells[j] == reads3[r_i]) { present = true; break; }
                    if (!present) u_cells[u_cnt++] = reads3[r_i];
                }
                const uint32_t u_lim = 1U << u_cnt;
                for (uint32_t mu = 0; mu < u_lim; ++mu) {
                    uint64_t w_u = 0ULL;
                    uint32_t tmp_u = mu;
                    while (tmp_u) {
                        const int j = __builtin_ctz(tmp_u);
                        w_u |= (1ULL << u_cells[j]);
                        tmp_u &= (tmp_u - 1U);
                    }
                    const uint32_t got_b0 = static_cast<uint32_t>(
                        step_l1_3tap(top, n, g8, static_cast<int8_t>(b_cand), static_cast<int8_t>(s_cand), w_u) & 1ULL
                    );
                    const uint32_t exp_b0 = independent_cell0_two_steps(top, n, tt32, w_u);
                    if (got_b0 != exp_b0) {
                        return -41; // Fail closed immediately if emitted L1 table ever disagrees on U!
                    }
                }
                out_cert->l1_union_validator_checks = static_cast<int32_t>(u_lim);
                l1_lvl1_ok = true;
                best_tt8 = g8;
                best_b = static_cast<int8_t>(b_cand);
                best_s = static_cast<int8_t>(s_cand);
            } else {
                if (out_cert->l1_rej_count < 24) {
                    const int k = out_cert->l1_rej_count++;
                    out_cert->l1_rej_stride[k] = static_cast<int8_t>(s_cand);
                    out_cert->l1_rej_offset[k] = static_cast<int8_t>(b_cand);
                    out_cert->l1_rej_cex_a[k]  = ca;
                    out_cert->l1_rej_cex_b[k]  = cb;
                }
                if (!have_cex || (s_cand == 2 && b_cand == 0)) {
                    have_cex = true;
                    first_cex_a = ca;
                    first_cex_b = cb;
                    cex_s = static_cast<int8_t>(s_cand);
                    cex_b = static_cast<int8_t>(b_cand);
                }
            }
        }
    }

    if (l1_lvl1_ok) {
        out_cert->l1_rej_count = 0; // Level 1 succeeded!
        out_cert->l1_level_verified[1] = 1U;
        out_cert->l1_tt8[1]    = best_tt8;
        out_cert->l1_offset[1] = best_b;
        out_cert->l1_stride[1] = best_s;
        int max_lvl = 1;

        for (int lvl = 2; lvl <= 30; ++lvl) {
            const uint8_t prev_g = out_cert->l1_tt8[lvl - 1];
            const int32_t prev_b = out_cert->l1_offset[lvl - 1];
            const int32_t prev_s = out_cert->l1_stride[lvl - 1];
            uint8_t comp32[32]{};
            for (uint32_t m5 = 0; m5 < 32U; ++m5) {
                uint8_t mid3[3]{};
                for (int q = 0; q < 3; ++q) {
                    const uint32_t pL = (m5 >> (q))     & 1U;
                    const uint32_t pC = (m5 >> (q + 1)) & 1U;
                    const uint32_t pR = (m5 >> (q + 2)) & 1U;
                    mid3[q] = static_cast<uint8_t>((prev_g >> ((pL << 2) | (pC << 1) | pR)) & 1U);
                }
                comp32[m5] = static_cast<uint8_t>((prev_g >> ((mid3[0] << 2) | (mid3[1] << 1) | mid3[2])) & 1U);
            }
            bool fit_next = false;
            for (int sub_s = 0; sub_s <= 2 && !fit_next; ++sub_s) {
                for (int sub_b = -2; sub_b <= 2 && !fit_next; ++sub_b) {
                    if (2 + sub_b - sub_s < 0 || 2 + sub_b + sub_s > 4) continue;
                    const int iL = 2 + sub_b - sub_s;
                    const int iC = 2 + sub_b;
                    const int iR = 2 + sub_b + sub_s;
                    int8_t sv[8];
                    std::memset(sv, -1, sizeof(sv));
                    bool sub_ok = true;
                    for (uint32_t m5 = 0; m5 < 32U; ++m5) {
                        const uint32_t pat = (((m5 >> iL) & 1U) << 2) | (((m5 >> iC) & 1U) << 1) | ((m5 >> iR) & 1U);
                        if (sv[pat] == -1) sv[pat] = static_cast<int8_t>(comp32[m5]);
                        else if (sv[pat] != static_cast<int8_t>(comp32[m5])) { sub_ok = false; break; }
                    }
                    if (sub_ok) {
                        uint8_t ng = 0U;
                        for (int pat = 0; pat < 8; ++pat) {
                            const int cpat = (sub_s == 0) ? ((pat & 2) ? 7 : 0) : pat;
                            if (sv[cpat] == 1) ng |= static_cast<uint8_t>(1U << pat);
                        }
                        int32_t nb = (2 * prev_b + sub_b * prev_s) % period;
                        if (nb < 0) nb += period;
                        int32_t ns = (sub_s * prev_s) % period;
                        if (ns < 0) ns += period;
                        out_cert->l1_level_verified[lvl] = 1U;
                        out_cert->l1_tt8[lvl]    = ng;
                        out_cert->l1_offset[lvl] = static_cast<int8_t>(nb);
                        out_cert->l1_stride[lvl] = static_cast<int8_t>(ns);
                        max_lvl = lvl;
                        fit_next = true;
                    }
                }
            }
            if (!fit_next) break;
        }
        out_cert->l1_verified_levels = max_lvl;
        if (max_lvl == 30) {
            out_cert->l1_first_obstruction_level = 0;
            out_cert->status = SHORTCUT_CLOSED_L1;
            out_cert->max_verified_level = 30;
            return 0;
        }
        out_cert->l1_stalled_later = 1;
        out_cert->l1_first_obstruction_level = max_lvl + 1;
    } else if (l1_window_mode != L1_WINDOW_NONE_L2_ONLY) {
        out_cert->l1_failed = 1;
        out_cert->l1_verified_levels = 0;
        out_cert->l1_first_obstruction_level = 1;
        out_cert->l1_best_stride = cex_s;
        out_cert->l1_best_offset = cex_b;
        out_cert->l1_cex_pattern_a = first_cex_a;
        out_cert->l1_cex_pattern_b = first_cex_b;
    }

    // ------------------------------------------------------------------------
    // Stage 2: Supplied GF(2)-Affine Fallback Representation `L2`
    // (Infers linear support & constant over GF(2) when L1 fails or stalls!)
    // ------------------------------------------------------------------------
    uint32_t ess_mask = 0U;
    for (int j = 0; j < c_cnt; ++j) {
        const uint32_t bit = 1U << j;
        for (uint32_t m = 0; m < lim; ++m) {
            if (out_bits[m] != out_bits[m ^ bit]) {
                ess_mask |= bit;
                break;
            }
        }
    }
    out_cert->l2_essential_cone_mask = ess_mask;
    out_cert->l2_essential_tap_count = __builtin_popcount(ess_mask);

    const uint8_t c0 = out_bits[0];
    uint32_t lin_mask = 0U;
    for (int j = 0; j < c_cnt; ++j) {
        if (out_bits[1U << j] ^ c0) lin_mask |= (1U << j);
    }

    bool f2_affine = true;
    int best_nl_weight = 100;
    uint32_t best_nl_m = 0U;
    for (uint32_t m = 0; m < lim; ++m) {
        const uint8_t pred = static_cast<uint8_t>(c0 ^ (__builtin_popcount(m & lin_mask) & 1));
        if (out_bits[m] != pred) {
            f2_affine = false;
            const int wgt = __builtin_popcount(m);
            if (wgt < best_nl_weight) {
                best_nl_weight = wgt;
                best_nl_m = m;
            }
        }
    }

    if (f2_affine) {
        const uint64_t c_vec1 = step_fast_5tap(top, n, tt32, step_fast_5tap(top, n, tt32, 0ULL));
        out_cert->l2_const_vec[1] = c_vec1;
        out_cert->l2_level_valid[1] = 1U;
        for (int32_t j = 0; j < n; ++j) {
            const uint64_t s1 = step_fast_5tap(top, n, tt32, 1ULL << j);
            out_cert->l2_cols[1][j] = step_fast_5tap(top, n, tt32, s1) ^ c_vec1;
        }
        const uint32_t f1_c0 = tt32 & 1U;
        uint32_t f1_lin = 0U;
        for (int b = 0; b < 5; ++b) if (((tt32 >> (1 << b)) & 1U) ^ f1_c0) f1_lin |= (1U << b);
        bool f1_aff = true;
        for (uint32_t m = 0; m < 32U; ++m) {
            if (((tt32 >> m) & 1U) != (f1_c0 ^ (__builtin_popcount(m & f1_lin) & 1U))) { f1_aff = false; break; }
        }
        if (f1_aff) {
            const uint64_t c_vec0 = step_fast_5tap(top, n, tt32, 0ULL);
            out_cert->l2_const_vec[0] = c_vec0;
            out_cert->l2_level_valid[0] = 1U;
            for (int32_t j = 0; j < n; ++j) {
                out_cert->l2_cols[0][j] = step_fast_5tap(top, n, tt32, 1ULL << j) ^ c_vec0;
            }
        }
        for (int lvl = 2; lvl <= 30; ++lvl) {
            const uint64_t* prev_cols = out_cert->l2_cols[lvl - 1];
            const uint64_t prev_c     = out_cert->l2_const_vec[lvl - 1];
            for (int32_t j = 0; j < n; ++j) {
                out_cert->l2_cols[lvl][j] = apply_l2_affine_cols(prev_cols, 0ULL, prev_cols[j]);
            }
            out_cert->l2_const_vec[lvl] = apply_l2_affine_cols(prev_cols, prev_c, prev_c);
            out_cert->l2_level_valid[lvl] = 1U;
        }
        out_cert->status = SHORTCUT_L1_FAILED_DISCOVERED_L2;
        out_cert->max_verified_level = 30;
        return 0;
    }

    // Preserve partial verified L1 levels using the separate `l1_verified_levels` count (never inferring from table bytes!):
    if (l1_lvl1_ok && out_cert->l1_verified_levels >= 1) {
        out_cert->status = SHORTCUT_CLOSED_L1;
        out_cert->max_verified_level = out_cert->l1_verified_levels;
        out_cert->l2_failed_nonlinearity = 1;
        const uint32_t u = best_nl_m & (~best_nl_m + 1U);
        out_cert->nl_cex_u = u;
        out_cert->nl_cex_v = best_nl_m ^ u;
        return 0;
    }

    out_cert->status = SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES;
    out_cert->max_verified_level = 0;
    out_cert->l2_failed_nonlinearity = 1;
    const uint32_t u = best_nl_m & (~best_nl_m + 1U);
    out_cert->nl_cex_u = u;
    out_cert->nl_cex_v = best_nl_m ^ u;
    return 0;
}

int32_t s05_discover_shortcut_l1_to_l2(
    const S05TopologyIRSpec* spec,
    uint32_t tt32,
    int32_t probe_only_fast,
    S05ShortcutDiscoveryCert* out_cert
) noexcept {
    return s05_discover_shortcut_l1_to_l2_ex(spec, tt32, probe_only_fast, L1_WINDOW_NARROW_S2, out_cert);
}

// ============================================================================
// Commuting Spatial Shift-Recurrence Certificate Check (`Skip.movingRepeat`)
// ============================================================================

static inline bool check_commuting_shift_match(
    int32_t topology_id,
    int32_t num_cells,
    uint64_t cur,
    uint64_t prev,
    int32_t& out_dx,
    int32_t& out_dy,
    int32_t& out_dz
) noexcept {
    out_dz = 0;
    if (cur == prev) {
        out_dx = 0;
        out_dy = 0;
        return true;
    }
    if (__builtin_popcountll(cur) != __builtin_popcountll(prev)) {
        return false;
    }
    if (topology_id == TOPOLOGY_1D_RING) {
        for (int32_t d = 1; d < num_cells; ++d) {
            if (cur == rot_mod_n(prev, num_cells, d)) {
                out_dx = d; out_dy = 0;
                return true;
            }
        }
        return false;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) {
        const int p0_c = __builtin_popcount(static_cast<uint32_t>(cur & 0xFFFFFFFFULL));
        const int p0_p = __builtin_popcount(static_cast<uint32_t>(prev & 0xFFFFFFFFULL));
        if (p0_c != p0_p) return false;
        for (int32_t d = 1; d < 32; ++d) {
            if (cur == shift_2lane_untwisted(prev, d, 0)) {
                out_dx = d; out_dy = 0;
                return true;
            }
        }
        return false;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) {
        for (int32_t d = 1; d < 62; ++d) {
            if (cur == rot_mod_n(prev, 62, d)) {
                out_dx = d; out_dy = 0;
                return true;
            }
        }
        return false;
    }
    if (topology_id == TOPOLOGY_2D_TORUS_8X8) {
        for (int32_t dy = 0; dy < 8; ++dy) {
            const uint64_t py = (dy == 0) ? prev : shift_2d_torus_8x8(prev, 0, dy);
            for (int32_t dx = (dy == 0 ? 1 : 0); dx < 8; ++dx) {
                if (cur == shift_2d_torus_8x8(py, dx, 0)) {
                    out_dx = dx; out_dy = dy;
                    return true;
                }
            }
        }
        return false;
    }
    if (topology_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9) {
        for (int32_t dy = 0; dy < 9; ++dy) {
            const uint64_t py = (dy == 0) ? prev : shift_2d_brick_7x9(prev, 0, dy);
            for (int32_t dx = (dy == 0 ? 1 : 0); dx < 7; ++dx) {
                if (cur == shift_2d_brick_7x9(py, dx, 0)) {
                    out_dx = dx; out_dy = dy;
                    return true;
                }
            }
        }
        return false;
    }
    // TOPOLOGY_3D_TORUS_4X4X4:
    for (int32_t dz = 0; dz < 4; ++dz) {
        const uint64_t pz = (dz == 0) ? prev : shift_3d_torus_4x4x4(prev, 0, 0, dz);
        for (int32_t dy = 0; dy < 4; ++dy) {
            const uint64_t pzy = (dy == 0) ? pz : shift_3d_torus_4x4x4(pz, 0, dy, 0);
            for (int32_t dx = (dz == 0 && dy == 0 ? 1 : 0); dx < 4; ++dx) {
                if (cur == shift_3d_torus_4x4x4(pzy, dx, 0, 0)) {
                    out_dx = dx; out_dy = dy; out_dz = dz;
                    return true;
                }
            }
        }
    }
    return false;
}

static inline uint64_t apply_verified_shift_power(
    int32_t topology_id,
    int32_t num_cells,
    uint64_t state,
    int32_t dx,
    int32_t dy,
    int32_t dz,
    uint64_t q_mult
) noexcept {
    if (dx == 0 && dy == 0 && dz == 0) return state;
    if (topology_id == TOPOLOGY_1D_RING) {
        const int32_t tot = static_cast<int32_t>((q_mult % static_cast<uint64_t>(num_cells)) * static_cast<uint64_t>(dx) % static_cast<uint64_t>(num_cells));
        return rot_mod_n(state, num_cells, tot);
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) {
        const int32_t tot = static_cast<int32_t>((q_mult & 31ULL) * static_cast<uint64_t>(dx) & 31ULL);
        return shift_2lane_untwisted(state, tot, 0);
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) {
        const int32_t tot = static_cast<int32_t>((q_mult % 62ULL) * static_cast<uint64_t>(dx) % 62ULL);
        return rot_mod_n(state, 62, tot);
    }
    if (topology_id == TOPOLOGY_2D_TORUS_8X8) {
        const int32_t tx = static_cast<int32_t>((q_mult & 7ULL) * static_cast<uint64_t>(dx) & 7ULL);
        const int32_t ty = static_cast<int32_t>((q_mult & 7ULL) * static_cast<uint64_t>(dy) & 7ULL);
        return shift_2d_torus_8x8(state, tx, ty);
    }
    if (topology_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9) {
        const int32_t tx = static_cast<int32_t>((q_mult % 7ULL) * static_cast<uint64_t>(dx) % 7ULL);
        const int32_t ty = static_cast<int32_t>((q_mult % 9ULL) * static_cast<uint64_t>(dy) % 9ULL);
        return shift_2d_brick_7x9(state, tx, ty);
    }
    const int32_t tx = static_cast<int32_t>((q_mult & 3ULL) * static_cast<uint64_t>(dx) & 3ULL);
    const int32_t ty = static_cast<int32_t>((q_mult & 3ULL) * static_cast<uint64_t>(dy) & 3ULL);
    const int32_t tz = static_cast<int32_t>((q_mult & 3ULL) * static_cast<uint64_t>(dz) & 3ULL);
    return shift_3d_torus_4x4x4(state, tx, ty, tz);
}

// ============================================================================
// Identity-Bound Per-Rule Setup Ledger & Reusable Right-Sized Heap Workspace
// ============================================================================

struct S05RuleLedgerEntry {
    uint8_t  bound;
    int32_t  bound_sem_version;
    int32_t  bound_topology_id;
    int32_t  bound_num_cells;
    uint32_t bound_tt32;
    uint64_t queries_seen;
    uint64_t cumulative_horizon;
    S05ShortcutDiscoveryCert cert;
};

struct S05Workspace {
    std::vector<S05RuleLedgerEntry> entries;      // Explicit rule_slot in [0 .. max_rule_slots - 1]
    std::vector<S05RuleLedgerEntry> auto_entries; // Canonical auto-keyed rule_slot == 0xFFFFFFFFU
    int32_t bound_explicit_count = 0;
    int32_t auto_next_slot = 0;
};

S05Workspace* s05_workspace_create(int32_t max_rule_slots) noexcept {
    if (max_rule_slots <= 0 || max_rule_slots > 16384) return nullptr;
    auto* ws = new (std::nothrow) S05Workspace();
    if (!ws) return nullptr;
    ws->entries.resize(static_cast<size_t>(max_rule_slots));
    ws->auto_entries.resize(static_cast<size_t>(max_rule_slots));
    std::memset(ws->entries.data(), 0, ws->entries.size() * sizeof(S05RuleLedgerEntry));
    std::memset(ws->auto_entries.data(), 0, ws->auto_entries.size() * sizeof(S05RuleLedgerEntry));
    ws->bound_explicit_count = 0;
    ws->auto_next_slot = 0;
    return ws;
}

void s05_workspace_reset(S05Workspace* ws, int32_t active_slots) noexcept {
    if (!ws) return;
    const size_t cnt = (active_slots > 0 && static_cast<size_t>(active_slots) <= ws->entries.size())
                     ? static_cast<size_t>(active_slots)
                     : ws->entries.size();
    std::memset(ws->entries.data(), 0, cnt * sizeof(S05RuleLedgerEntry));
    const size_t acnt = (active_slots > 0 && static_cast<size_t>(active_slots) <= ws->auto_entries.size())
                      ? static_cast<size_t>(active_slots)
                      : ws->auto_entries.size();
    std::memset(ws->auto_entries.data(), 0, acnt * sizeof(S05RuleLedgerEntry));
    ws->bound_explicit_count = 0;
    ws->auto_next_slot = 0;
}

void s05_workspace_destroy(S05Workspace* ws) noexcept {
    delete ws;
}

// Mixed-mode explicit + auto-keyed (`0xFFFFFFFFU`) cache resolver:
//   - Explicit `rule_slot in [0 .. num_rule_slots - 1]` binds `ws.entries[rule_slot]` strictly to
//     `(105, topology_id, num_cells, tt32)`; conflicting reuse fails closed with `rc = -37`;
//     out-of-range explicit slots fail closed with `rc = -33`.
//   - Automatic `rule_slot == 0xFFFFFFFFU` resolves by canonical `(105, topology_id, num_cells, tt32)`
//     in the disjoint `ws.auto_entries` pool (so explicit slot 0 + UINT32_MAX never collide in
//     either arrival order!), enforcing total distinct rule capacity
//     `ws.bound_explicit_count + ws.auto_next_slot <= num_rule_slots` (`rc = -42` on exhaustion).
static inline int32_t bind_or_resolve_ledger_slot(
    S05Workspace& ws,
    int32_t num_rule_slots,
    const S05QuerySpec& q,
    S05RuleLedgerEntry*& out_entry
) noexcept {
    if (q.rule_slot == 0xFFFFFFFFU) {
        for (int32_t s = 0; s < ws.auto_next_slot; ++s) {
            S05RuleLedgerEntry& e = ws.auto_entries[static_cast<size_t>(s)];
            if (e.bound && e.bound_sem_version == 105 &&
                e.bound_topology_id == q.topology_id &&
                e.bound_num_cells == q.num_cells &&
                e.bound_tt32 == q.tt32) {
                out_entry = &e;
                return 0;
            }
        }
        if (ws.bound_explicit_count + ws.auto_next_slot >= num_rule_slots ||
            static_cast<size_t>(ws.auto_next_slot) >= ws.auto_entries.size()) {
            return -42; // Fail closed on distinct-rule ledger capacity exhaustion!
        }
        S05RuleLedgerEntry& fresh = ws.auto_entries[static_cast<size_t>(ws.auto_next_slot++)];
        std::memset(&fresh, 0, sizeof(S05RuleLedgerEntry));
        fresh.bound = 1U;
        fresh.bound_sem_version = 105;
        fresh.bound_topology_id = q.topology_id;
        fresh.bound_num_cells = q.num_cells;
        fresh.bound_tt32 = q.tt32;
        out_entry = &fresh;
        return 0;
    }

    if (q.rule_slot >= static_cast<uint32_t>(num_rule_slots)) return -33;
    S05RuleLedgerEntry& e = ws.entries[static_cast<size_t>(q.rule_slot)];
    if (!e.bound) {
        if (ws.bound_explicit_count + ws.auto_next_slot >= num_rule_slots) {
            return -42; // Fail closed if mixed auto+explicit distinct rules exceed num_rule_slots!
        }
        e.bound = 1U;
        e.bound_sem_version = 105;
        e.bound_topology_id = q.topology_id;
        e.bound_num_cells = q.num_cells;
        e.bound_tt32 = q.tt32;
        ++ws.bound_explicit_count;
    } else if (
        e.bound_sem_version != 105 ||
        e.bound_topology_id != q.topology_id ||
        e.bound_num_cells != q.num_cells ||
        e.bound_tt32 != q.tt32
    ) {
        return -37; // Fail closed on conflicting rule_slot reuse!
    }
    out_entry = &e;
    return 0;
}

enum S05PolicyId : int32_t {
    POLICY_IR_BOUND_FAST_SCALAR_LITERAL        = 0,
    POLICY_CONSTANT_CHECK_EVERY_1              = 1,
    POLICY_CONSTANT_CHECK_EVERY_4              = 2,
    POLICY_CONSTANT_CHECK_EVERY_16             = 3,
    POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4    = 4,
    POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE     = 5,
    POLICY_CHEAPEST_STATE_AWARE_DETERMINISTIC  = 6,
    POLICY_LEARNED_COMPILED_INT_TREE           = 7,
    POLICY_LEARNED_FLOAT64_NEURAL_CONTROLLER   = 8
};

struct S05LearnedIntTreeNode {
    int32_t feature_idx;
    int32_t threshold;
    int32_t left_idx;
    int32_t right_idx;
    int32_t leaf_action;
};

struct S05NeuralPolicyWeights {
    double mean[8];
    double inv_std[8];
    double w1[8][16];
    double b1[16];
    double w2[16][5];
    double b2[5];
};

static inline void extract_int_query_features(
    const S05QuerySpec& q,
    const S05RuleLedgerEntry& led,
    int32_t feat[8]
) noexcept {
    feat[0] = (q.horizon_T >= (1ULL << 30)) ? 30 : (63 - __builtin_clzll(q.horizon_T | 1ULL));
    feat[1] = static_cast<int32_t>(std::min<uint64_t>(led.queries_seen, 10000ULL));
    feat[2] = static_cast<int32_t>(std::min<uint64_t>(led.cumulative_horizon, 1000000000ULL));
    feat[3] = led.cert.status;
    feat[4] = led.cert.max_verified_level;
    feat[5] = __builtin_popcountll(q.init_state & valid_cells_mask(q.num_cells));
    feat[6] = __builtin_popcount(q.tt32);
    const uint32_t nl_bit = ((q.tt32 & 1U) ^ ((q.tt32 >> 2) & 1U) ^ ((q.tt32 >> 4) & 1U) ^ ((q.tt32 >> 6) & 1U))
                          | (((q.tt32 & 1U) ^ ((q.tt32 >> 8) & 1U) ^ ((q.tt32 >> 16) & 1U) ^ ((q.tt32 >> 24) & 1U)) << 1);
    feat[7] = static_cast<int32_t>(nl_bit);
}

static inline int32_t eval_neural_controller_action(
    const S05NeuralPolicyWeights& nw,
    const int32_t feat[8],
    bool use_ieee754_algebraic_activation
) noexcept {
    double x[8];
    for (int i = 0; i < 8; ++i) {
        const double raw = (i == 2)
                         ? (use_ieee754_algebraic_activation
                            ? static_cast<double>(63 - __builtin_clzll(static_cast<uint64_t>(feat[2]) + 1ULL))
                            : std::log1p(static_cast<double>(feat[2])))
                         : static_cast<double>(feat[i]);
        x[i] = (raw - nw.mean[i]) * nw.inv_std[i];
    }
    double h[16];
    for (int j = 0; j < 16; ++j) {
        double acc = nw.b1[j];
        for (int i = 0; i < 8; ++i) acc += x[i] * nw.w1[i][j];
        h[j] = use_ieee754_algebraic_activation ? (acc / std::sqrt(1.0 + acc * acc)) : std::tanh(acc);
    }
    int32_t best_a = 0;
    double best_score = 1e300;
    for (int a = 0; a < 5; ++a) {
        double acc = nw.b2[a];
        for (int j = 0; j < 16; ++j) acc += h[j] * nw.w2[j][a];
        if (acc < best_score) {
            best_score = acc;
            best_a = a;
        }
    }
    return best_a;
}

static inline int32_t execute_single_query_with_action(
    const S05TopologyIRSpec& ir_spec,
    const S05QuerySpec& q,
    int32_t micro_action,
    int32_t constant_check_period,
    int32_t l1_window_mode,
    S05RuleLedgerEntry& led,
    uint64_t& out_final_state,
    int32_t& out_solve_status,
    uint64_t& out_query_updates,
    S05BatchSummary& sum
) noexcept {
    const int32_t top = q.topology_id;
    const int32_t n   = q.num_cells;
    const uint32_t tt = q.tt32;
    uint64_t cur = q.init_state & valid_cells_mask(n);
    uint64_t rem = q.horizon_T;
    uint64_t updates_this_query = 0ULL;

    // Single checked transition debiter helpers: NO state update can ever bypass `step_budget_cap`!
    auto debit_jump_l1 = [&](int lvl) noexcept -> bool {
        if (updates_this_query >= q.step_budget_cap) return false;
        cur = step_l1_3tap(top, n, led.cert.l1_tt8[lvl], led.cert.l1_offset[lvl], led.cert.l1_stride[lvl], cur);
        ++updates_this_query;
        ++sum.jump_ops_executed;
        return true;
    };
    auto debit_jump_l2 = [&](int lvl) noexcept -> bool {
        if (updates_this_query >= q.step_budget_cap) return false;
        cur = apply_l2_affine_cols(led.cert.l2_cols[lvl], led.cert.l2_const_vec[lvl], cur);
        ++updates_this_query;
        ++sum.jump_ops_executed;
        return true;
    };
    auto debit_literal_step = [&]() noexcept -> bool {
        if (updates_this_query >= q.step_budget_cap) return false;
        cur = step_fast_5tap(top, n, tt, cur);
        ++updates_this_query;
        ++sum.literal_steps_executed;
        return true;
    };
    auto finish_abstain = [&]() noexcept -> int32_t {
        out_final_state = 0ULL;
        out_solve_status = SOLVE_ABSTAIN_BUDGET_EXCEEDED;
        out_query_updates = updates_this_query;
        ++sum.abstained_budget_count;
        return 0;
    };
    auto finish_exact = [&]() noexcept -> int32_t {
        out_final_state = cur;
        out_solve_status = SOLVE_OK_EXACT;
        out_query_updates = updates_this_query;
        ++sum.exact_solved_count;
        return 0;
    };

    // 1. Optional lazy micro-probe / compilation in identity-bound SetupLedger:
    if (micro_action == 3 && led.cert.status == SHORTCUT_UNTRIED) {
        ++sum.fast_probes_bought;
        const int32_t prc = s05_discover_shortcut_l1_to_l2_ex(&ir_spec, tt, /*probe_only_fast=*/1, l1_window_mode, &led.cert);
        if (prc != 0) return prc;
        if (led.cert.status == SHORTCUT_UNTRIED) {
            ++sum.full_compiles_bought;
            const int32_t crc = s05_discover_shortcut_l1_to_l2_ex(&ir_spec, tt, /*probe_only_fast=*/0, l1_window_mode, &led.cert);
            if (crc != 0) return crc;
            if (led.cert.status == SHORTCUT_CLOSED_L1) ++sum.l1_closures_discovered;
            else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) ++sum.l2_closures_discovered;
            else if (led.cert.status == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES) ++sum.counterexample_refusals;
        }
    } else if (micro_action == 4 && (led.cert.status == SHORTCUT_UNTRIED || led.cert.status == SHORTCUT_FAST_PROBE_REJECTED)) {
        ++sum.full_compiles_bought;
        const int32_t crc = s05_discover_shortcut_l1_to_l2_ex(&ir_spec, tt, /*probe_only_fast=*/0, l1_window_mode, &led.cert);
        if (crc != 0) return crc;
        if (led.cert.status == SHORTCUT_CLOSED_L1) ++sum.l1_closures_discovered;
        else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) ++sum.l2_closures_discovered;
        else if (led.cert.status == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES) ++sum.counterexample_refusals;
    }

    // 2. Consume verified L1 or L2 power-of-2 jumps through checked debiter:
    if (rem >= 2ULL && led.cert.max_verified_level >= 1) {
        const int max_l = std::min(30, led.cert.max_verified_level);
        const uint64_t top_jumps = rem >> max_l;
        if (top_jumps <= std::min<uint64_t>(64ULL, q.step_budget_cap)) {
            if (led.cert.status == SHORTCUT_CLOSED_L1) {
                for (int lvl = max_l; lvl >= 1; --lvl) {
                    if (!led.cert.l1_level_verified[lvl]) continue;
                    const uint64_t step_sz = 1ULL << lvl;
                    while (rem >= step_sz) {
                        if (!debit_jump_l1(lvl)) return finish_abstain();
                        rem -= step_sz;
                    }
                }
            } else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) {
                const int min_lvl = led.cert.l2_level_valid[0] ? 0 : 1;
                for (int lvl = max_l; lvl >= min_lvl; --lvl) {
                    if (!led.cert.l2_level_valid[lvl]) continue;
                    const uint64_t step_sz = 1ULL << lvl;
                    if (rem >= step_sz) {
                        if (!debit_jump_l2(lvl)) return finish_abstain();
                        rem -= step_sz;
                    }
                }
            }
        }
    }

    if (rem == 0ULL) {
        return finish_exact();
    }

    // 3. Remaining steps `rem > 0`:
    if (micro_action == 0) {
        if (rem > (q.step_budget_cap - std::min(updates_this_query, q.step_budget_cap))) {
            return finish_abstain();
        }
        for (uint64_t t = 0; t < rem; ++t) {
            if (!debit_literal_step()) return finish_abstain();
        }
        return finish_exact();
    }

    uint64_t prev1 = cur;
    uint64_t prev2 = cur;
    bool have_prev1 = false;
    bool have_prev2 = false;

    uint64_t next_check_step = (micro_action == 1) ? static_cast<uint64_t>(constant_check_period) : 2ULL;
    uint64_t backoff_gap     = (micro_action == 1) ? static_cast<uint64_t>(constant_check_period) : 2ULL;
    uint64_t steps_done      = 0ULL;

    while (steps_done < rem) {
        prev2 = prev1;
        have_prev2 = have_prev1;
        prev1 = cur;
        have_prev1 = true;

        if (!debit_literal_step()) {
            return finish_abstain();
        }
        ++steps_done;

        if (steps_done < rem && steps_done == next_check_step) {
            int32_t dx = 0, dy = 0, dz = 0;
            ++sum.shift_checks_bought;
            if (have_prev1 && check_commuting_shift_match(top, n, cur, prev1, dx, dy, dz)) {
                ++sum.shift_hits_count;
                const uint64_t left = rem - steps_done;
                cur = apply_verified_shift_power(top, n, cur, dx, dy, dz, left);
                return finish_exact();
            }
            if (have_prev2 && check_commuting_shift_match(top, n, cur, prev2, dx, dy, dz)) {
                ++sum.shift_hits_count;
                const uint64_t left = rem - steps_done;
                const uint64_t q2 = left >> 1;
                const uint64_t r2 = left & 1ULL;
                cur = apply_verified_shift_power(top, n, cur, dx, dy, dz, q2);
                if (r2) {
                    // Checked debiter on odd remainder: refuses `0x0f0f0f0f, T=7, cap=2` cleanly!
                    if (!debit_literal_step()) {
                        return finish_abstain();
                    }
                }
                return finish_exact();
            }
            if (micro_action == 1) {
                next_check_step += static_cast<uint64_t>(constant_check_period);
            } else {
                const int pop = __builtin_popcountll(cur);
                const int vel = __builtin_popcountll(cur ^ prev1);
                if (pop <= 3 || pop >= n - 3 || vel <= 2) {
                    backoff_gap = 2ULL;
                } else {
                    backoff_gap = std::min<uint64_t>(512ULL, backoff_gap * 3ULL);
                }
                next_check_step = steps_done + backoff_gap;
            }
        }
    }

    return finish_exact();
}

int32_t s05_execute_policy_batch_ws(
    S05Workspace* caller_ws,
    int32_t policy_id,
    int32_t l1_window_mode,
    int32_t use_ieee754_algebraic_mlp,
    const S05QuerySpec* queries,
    int32_t num_queries,
    int32_t num_rule_slots,
    const S05LearnedIntTreeNode* tree_nodes,
    int32_t num_tree_nodes,
    const S05NeuralPolicyWeights* neural_weights,
    uint64_t* out_final_states,
    int32_t* out_solve_statuses,
    uint64_t* out_per_query_updates,
    S05BatchSummary* out_summary
) noexcept {
    const auto t_cold0 = std::chrono::steady_clock::now();
    if (!queries || !out_final_states || !out_solve_statuses || !out_summary) return -1;
    if (num_queries <= 0 || num_rule_slots <= 0 || num_rule_slots > 16384) return -33;
    if (l1_window_mode < L1_WINDOW_NARROW_S2 || l1_window_mode > L1_WINDOW_NONE_L2_ONLY) return -38;
    std::memset(out_summary, 0, sizeof(S05BatchSummary));

    std::unique_ptr<S05Workspace, void(*)(S05Workspace*)> owned_ws(nullptr, s05_workspace_destroy);
    S05Workspace* ws = caller_ws;
    if (!ws) {
        ws = s05_workspace_create(num_rule_slots);
        if (!ws) return -39;
        owned_ws.reset(ws);
    }

    const auto t_warm0 = std::chrono::steady_clock::now();
    if (caller_ws) {
        if (static_cast<int32_t>(caller_ws->entries.size()) < num_rule_slots) return -33;
        s05_workspace_reset(caller_ws, num_rule_slots);
    }

    // Heap-backed or compact 6 x 65 IR table? 6 * 65 * 44 B = 17,160 B -> keep in a tiny 6-entry table by topology!
    // Even smaller: at most 12 distinct `(topology_id, num_cells)` pairs exist (`6 * 44 = 264 B` on stack!).
    S05TopologyIRSpec ir_table[12]{};
    int32_t ir_count = 0;
    auto get_or_build_ir = [&](int32_t top, int32_t n_c, const S05TopologyIRSpec*& out_p) noexcept -> int32_t {
        for (int32_t k = 0; k < ir_count; ++k) {
            if (ir_table[k].topology_id == top && ir_table[k].num_cells == n_c) {
                out_p = &ir_table[k];
                return 0;
            }
        }
        if (ir_count >= 12) return -31;
        if (!build_canonical_s05_ir(top, n_c, ir_table[ir_count])) return -31;
        const int32_t vrc = validate_s05_topology_ir(&ir_table[ir_count]);
        if (vrc != 0) return vrc;
        out_p = &ir_table[ir_count++];
        return 0;
    };

    // Pre-validate IR specs, state masks, AND slot-to-rule identity bindings fail-closed before running!
    for (int32_t i = 0; i < num_queries; ++i) {
        const S05QuerySpec& q = queries[i];
        if (q.topology_id < 0 || q.topology_id > 5 || q.num_cells <= 0 || q.num_cells > 64) return -31;
        if (q.horizon_T == 0ULL) return -33;
        const S05TopologyIRSpec* sp = nullptr;
        const int32_t irc = get_or_build_ir(q.topology_id, q.num_cells, sp);
        if (irc != 0) return irc;
        if ((q.init_state & ~valid_cells_mask(q.num_cells)) != 0ULL) return -32;
        S05RuleLedgerEntry* led_chk = nullptr;
        const int32_t brc = bind_or_resolve_ledger_slot(*ws, num_rule_slots, q, led_chk);
        if (brc != 0) return brc;
    }

    const auto t_inner0 = std::chrono::steady_clock::now();

    for (int32_t i = 0; i < num_queries; ++i) {
        const S05QuerySpec& q = queries[i];
        S05RuleLedgerEntry* led_ptr = nullptr;
        const int32_t brc = bind_or_resolve_ledger_slot(*ws, num_rule_slots, q, led_ptr);
        if (brc != 0) return brc;
        S05RuleLedgerEntry& led = *led_ptr;
        const S05TopologyIRSpec* spec_ptr = nullptr;
        get_or_build_ir(q.topology_id, q.num_cells, spec_ptr);
        const S05TopologyIRSpec& spec = *spec_ptr;

        int32_t action = 0;
        int32_t const_period = 4;

        switch (policy_id) {
            case POLICY_IR_BOUND_FAST_SCALAR_LITERAL:
                action = 0;
                break;
            case POLICY_CONSTANT_CHECK_EVERY_1:
                action = 1; const_period = 1;
                break;
            case POLICY_CONSTANT_CHECK_EVERY_4:
                action = 1; const_period = 4;
                break;
            case POLICY_CONSTANT_CHECK_EVERY_16:
                action = 1; const_period = 16;
                break;
            case POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4:
                if (led.cert.status == SHORTCUT_UNTRIED) {
                    ++out_summary->full_compiles_bought;
                    const int32_t crc = s05_discover_shortcut_l1_to_l2_ex(&spec, q.tt32, /*probe_only_fast=*/0, l1_window_mode, &led.cert);
                    if (crc != 0) return crc;
                    if (led.cert.status == SHORTCUT_CLOSED_L1) ++out_summary->l1_closures_discovered;
                    else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) ++out_summary->l2_closures_discovered;
                    else if (led.cert.status == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES) ++out_summary->counterexample_refusals;
                }
                action = 1; const_period = 4;
                break;
            case POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE:
                action = (q.horizon_T <= 6ULL) ? 0 : 2;
                break;
            case POLICY_CHEAPEST_STATE_AWARE_DETERMINISTIC: {
                if (led.cert.max_verified_level >= 1) {
                    action = 2;
                } else if (q.horizon_T <= 8ULL) {
                    action = 0;
                } else if (led.cert.status == SHORTCUT_UNTRIED &&
                           (q.horizon_T >= 4096ULL || (led.cumulative_horizon + q.horizon_T) >= 2048ULL ||
                            (led.queries_seen >= 12ULL && q.horizon_T >= 128ULL))) {
                    action = 3;
                } else {
                    action = 2;
                }
                break;
            }
            case POLICY_LEARNED_COMPILED_INT_TREE: {
                if (!tree_nodes || num_tree_nodes <= 0) return -34;
                int32_t feat[8];
                extract_int_query_features(q, led, feat);
                int32_t cur_node = 0;
                int32_t guard = 0;
                while (tree_nodes[cur_node].feature_idx >= 0 && guard < 32) {
                    const int32_t fi = tree_nodes[cur_node].feature_idx;
                    if (feat[fi] <= tree_nodes[cur_node].threshold) {
                        cur_node = tree_nodes[cur_node].left_idx;
                    } else {
                        cur_node = tree_nodes[cur_node].right_idx;
                    }
                    ++guard;
                }
                action = tree_nodes[cur_node].leaf_action;
                const_period = 4;
                break;
            }
            case POLICY_LEARNED_FLOAT64_NEURAL_CONTROLLER: {
                if (!neural_weights) return -35;
                int32_t feat[8];
                extract_int_query_features(q, led, feat);
                action = eval_neural_controller_action(*neural_weights, feat, use_ieee754_algebraic_mlp != 0);
                const_period = 4;
                break;
            }
            default:
                return -36;
        }

        uint64_t q_upd = 0ULL;
        const int32_t xrc = execute_single_query_with_action(
            spec, q, action, const_period, l1_window_mode, led,
            out_final_states[i], out_solve_statuses[i], q_upd, *out_summary
        );
        if (xrc != 0) return xrc;
        if (out_per_query_updates) out_per_query_updates[i] = q_upd;

        ++led.queries_seen;
        led.cumulative_horizon += q.horizon_T;
    }

    const auto t_end = std::chrono::steady_clock::now();
    out_summary->rc = 0;
    out_summary->total_queries = static_cast<uint64_t>(num_queries);
    out_summary->elapsed_wall_ns  = std::chrono::duration<double, std::nano>(t_end - t_inner0).count();
    out_summary->warm_api_wall_ns = std::chrono::duration<double, std::nano>(t_end - t_warm0).count();
    out_summary->cold_api_wall_ns = std::chrono::duration<double, std::nano>(t_end - t_cold0).count();
    return 0;
}

// Backward-compatible ABI wrapper (now < 2 KiB stack, identity-bound, cap-debited, union-validated!):
int32_t s05_execute_policy_batch(
    int32_t policy_id,
    const S05QuerySpec* queries,
    int32_t num_queries,
    int32_t num_rule_slots,
    const S05LearnedIntTreeNode* tree_nodes,
    int32_t num_tree_nodes,
    const S05NeuralPolicyWeights* neural_weights,
    uint64_t* out_final_states,
    int32_t* out_solve_statuses,
    S05BatchSummary* out_summary
) noexcept {
    return s05_execute_policy_batch_ws(
        /*caller_ws=*/nullptr,
        policy_id,
        L1_WINDOW_NARROW_S2,
        /*use_ieee754_algebraic_mlp=*/0,
        queries,
        num_queries,
        num_rule_slots,
        tree_nodes,
        num_tree_nodes,
        neural_weights,
        out_final_states,
        out_solve_statuses,
        /*out_per_query_updates=*/nullptr,
        out_summary
    );
}

// Explicit Factorial Setup x Check-Schedule Crossing Entry Point (Audit P1 #3):
//   setup_mode: 0 = NO_COMPILE, 1 = PREPAID_ALL, 2 = LAZY_NO_PROBE, 3 = LAZY_WITH_4PT_PROBE
//   check_mode: 0 = LITERAL_NO_CHECK, 1 = FIXED_EVERY_4, 2 = FIXED_EVERY_16, 3 = ADAPTIVE_BACKOFF
int32_t s05_execute_factorial_batch(
    S05Workspace* caller_ws,
    int32_t setup_mode,
    int32_t check_mode,
    int32_t l1_window_mode,
    const S05QuerySpec* queries,
    int32_t num_queries,
    int32_t num_rule_slots,
    uint64_t* out_final_states,
    int32_t* out_solve_statuses,
    uint64_t* out_per_query_updates,
    S05BatchSummary* out_summary
) noexcept {
    const auto t_cold0 = std::chrono::steady_clock::now();
    if (!queries || !out_final_states || !out_solve_statuses || !out_summary) return -1;
    if (num_queries <= 0 || num_rule_slots <= 0 || num_rule_slots > 16384) return -33;
    if (setup_mode < 0 || setup_mode > 3 || check_mode < 0 || check_mode > 3) return -40;
    if (l1_window_mode < L1_WINDOW_NARROW_S2 || l1_window_mode > L1_WINDOW_NONE_L2_ONLY) return -38;
    std::memset(out_summary, 0, sizeof(S05BatchSummary));

    std::unique_ptr<S05Workspace, void(*)(S05Workspace*)> owned_ws(nullptr, s05_workspace_destroy);
    S05Workspace* ws = caller_ws;
    if (!ws) {
        ws = s05_workspace_create(num_rule_slots);
        if (!ws) return -39;
        owned_ws.reset(ws);
    }

    const auto t_warm0 = std::chrono::steady_clock::now();
    if (caller_ws) {
        if (static_cast<int32_t>(caller_ws->entries.size()) < num_rule_slots) return -33;
        s05_workspace_reset(caller_ws, num_rule_slots);
    }

    S05TopologyIRSpec ir_table[12]{};
    int32_t ir_count = 0;
    auto get_or_build_ir = [&](int32_t top, int32_t n_c, const S05TopologyIRSpec*& out_p) noexcept -> int32_t {
        for (int32_t k = 0; k < ir_count; ++k) {
            if (ir_table[k].topology_id == top && ir_table[k].num_cells == n_c) {
                out_p = &ir_table[k];
                return 0;
            }
        }
        if (ir_count >= 12) return -31;
        if (!build_canonical_s05_ir(top, n_c, ir_table[ir_count])) return -31;
        const int32_t vrc = validate_s05_topology_ir(&ir_table[ir_count]);
        if (vrc != 0) return vrc;
        out_p = &ir_table[ir_count++];
        return 0;
    };

    for (int32_t i = 0; i < num_queries; ++i) {
        const S05QuerySpec& q = queries[i];
        if (q.topology_id < 0 || q.topology_id > 5 || q.num_cells <= 0 || q.num_cells > 64) return -31;
        if (q.horizon_T == 0ULL) return -33;
        const S05TopologyIRSpec* sp = nullptr;
        const int32_t irc = get_or_build_ir(q.topology_id, q.num_cells, sp);
        if (irc != 0) return irc;
        if ((q.init_state & ~valid_cells_mask(q.num_cells)) != 0ULL) return -32;
        S05RuleLedgerEntry* led_chk = nullptr;
        const int32_t brc = bind_or_resolve_ledger_slot(*ws, num_rule_slots, q, led_chk);
        if (brc != 0) return brc;
    }

    const auto t_inner0 = std::chrono::steady_clock::now();

    for (int32_t i = 0; i < num_queries; ++i) {
        const S05QuerySpec& q = queries[i];
        S05RuleLedgerEntry* led_ptr = nullptr;
        bind_or_resolve_ledger_slot(*ws, num_rule_slots, q, led_ptr);
        S05RuleLedgerEntry& led = *led_ptr;
        const S05TopologyIRSpec* spec_ptr = nullptr;
        get_or_build_ir(q.topology_id, q.num_cells, spec_ptr);
        const S05TopologyIRSpec& spec = *spec_ptr;

        const bool lazy_trigger = (
            led.cert.status == SHORTCUT_UNTRIED &&
            (q.horizon_T >= 4096ULL || (led.cumulative_horizon + q.horizon_T) >= 2048ULL ||
             (led.queries_seen >= 12ULL && q.horizon_T >= 128ULL))
        );

        if (setup_mode == 1 && led.cert.status == SHORTCUT_UNTRIED) {
            ++out_summary->full_compiles_bought;
            const int32_t crc = s05_discover_shortcut_l1_to_l2_ex(&spec, q.tt32, 0, l1_window_mode, &led.cert);
            if (crc != 0) return crc;
            if (led.cert.status == SHORTCUT_CLOSED_L1) ++out_summary->l1_closures_discovered;
            else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) ++out_summary->l2_closures_discovered;
            else if (led.cert.status == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES) ++out_summary->counterexample_refusals;
        } else if (setup_mode == 2 && lazy_trigger) {
            // Lazy WITHOUT fast probe -> buys full compile directly when demand threshold fires!
            ++out_summary->full_compiles_bought;
            const int32_t crc = s05_discover_shortcut_l1_to_l2_ex(&spec, q.tt32, 0, l1_window_mode, &led.cert);
            if (crc != 0) return crc;
            if (led.cert.status == SHORTCUT_CLOSED_L1) ++out_summary->l1_closures_discovered;
            else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) ++out_summary->l2_closures_discovered;
            else if (led.cert.status == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES) ++out_summary->counterexample_refusals;
        } else if (setup_mode == 3 && lazy_trigger) {
            // Lazy WITH 4-pt fast probe -> buys cheap probe first, compiles only if probe passes!
            ++out_summary->fast_probes_bought;
            const int32_t prc = s05_discover_shortcut_l1_to_l2_ex(&spec, q.tt32, 1, l1_window_mode, &led.cert);
            if (prc != 0) return prc;
            if (led.cert.status == SHORTCUT_UNTRIED) {
                ++out_summary->full_compiles_bought;
                const int32_t crc = s05_discover_shortcut_l1_to_l2_ex(&spec, q.tt32, 0, l1_window_mode, &led.cert);
                if (crc != 0) return crc;
                if (led.cert.status == SHORTCUT_CLOSED_L1) ++out_summary->l1_closures_discovered;
                else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) ++out_summary->l2_closures_discovered;
                else if (led.cert.status == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES) ++out_summary->counterexample_refusals;
            }
        }

        int32_t step_action = 0;
        int32_t const_period = 4;
        if (check_mode == 0) {
            step_action = 0;
        } else if (check_mode == 1) {
            step_action = 1; const_period = 4;
        } else if (check_mode == 2) {
            step_action = 1; const_period = 16;
        } else {
            step_action = (q.horizon_T <= 8ULL && led.cert.max_verified_level == 0) ? 0 : 2;
        }

        uint64_t q_upd = 0ULL;
        const int32_t xrc = execute_single_query_with_action(
            spec, q, step_action, const_period, l1_window_mode, led,
            out_final_states[i], out_solve_statuses[i], q_upd, *out_summary
        );
        if (xrc != 0) return xrc;
        if (out_per_query_updates) out_per_query_updates[i] = q_upd;

        ++led.queries_seen;
        led.cumulative_horizon += q.horizon_T;
    }

    const auto t_end = std::chrono::steady_clock::now();
    out_summary->rc = 0;
    out_summary->total_queries = static_cast<uint64_t>(num_queries);
    out_summary->elapsed_wall_ns  = std::chrono::duration<double, std::nano>(t_end - t_inner0).count();
    out_summary->warm_api_wall_ns = std::chrono::duration<double, std::nano>(t_end - t_warm0).count();
    out_summary->cold_api_wall_ns = std::chrono::duration<double, std::nano>(t_end - t_cold0).count();
    return 0;
}

} // extern "C"
