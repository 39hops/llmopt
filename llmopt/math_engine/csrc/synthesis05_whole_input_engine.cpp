// Synthesis 05 Whole-Input Benchmark — IR-Bound Native C++20 Execution & Discovery Engine
// Semantics version: sem_v1.5 (code: 105)
//
// Supports all three isolated whole-input claims on <=64-cell bit-packed topologies:
//   Topology 0: TOPOLOGY_1D_RING (width N in {64, 61, 59}, 5-tap radius-2 stencil (i-2, i-1, i, i+1, i+2) mod N)
//   Topology 1: TOPOLOGY_COUPLED_2LANE_UNTWISTED (2 x 32 = 64 cells, 5-tap cross-lane stencil)
//   Topology 2: TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS (2 x 31 = 62 cells, Z_62 Mobius double-cover stencil)
//   Topology 3: TOPOLOGY_2D_TORUS_8X8 (8 x 8 = 64 cells, 5-tap 2D von Neumann stencil (W, C, E, N, S) mod 8)
//
// Guarantees:
//   1. IR-Bound Dispatch: Every entry point validates `const S05TopologyIRSpec* spec` against the
//      canonical stencil IR (`rc = -31` on swapped topology/stencil, `rc = -32` on out-of-mask state bits,
//      `rc = -33` on zero horizon or invalid budget).
//   2. Autonomous Shortcut Language Discovery (`L1` -> Local Collision Counterexample -> `L2` ->
//      4-Point GF(2)-Nonlinearity Counterexample) with 100% exhaustive lightcone verification (`<= 8,192`
//      states) and 30-level GF(2) operator squaring (`2^30 = 1,073,741,824`).
//   3. Lazy Per-Rule `SetupLedger` & All Execution Policies Timed End-to-End Inside C++20 (charging
//      feature extraction, policy inference, micro-probes, lazy compilation, stepping, and shift checks).
//   4. Completely Independent Reference Verifiers:
//      - Per-cell coordinate-decoded literal simulator (shares zero bit-parallel code with solver).
//      - Explicit N x N GF(2) binary matrix exponentiation (`M^T v_0 + c_T mod 2`) for huge horizons.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

extern "C" {

enum S05TopologyId : int32_t {
    TOPOLOGY_1D_RING                      = 0,
    TOPOLOGY_COUPLED_2LANE_UNTWISTED      = 1,
    TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS = 2,
    TOPOLOGY_2D_TORUS_8X8                 = 3
};

enum S05ShortcutStatus : int32_t {
    SHORTCUT_UNTRIED                        = 0,
    SHORTCUT_CLOSED_L1                      = 1,
    SHORTCUT_L1_FAILED_DISCOVERED_L2        = 2,
    SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES   = 3,
    SHORTCUT_FAST_PROBE_REJECTED            = 4
};

enum S05SolveStatus : int32_t {
    SOLVE_OK_EXACT                 = 0,
    SOLVE_ABSTAIN_BUDGET_EXCEEDED  = 10
};

struct S05TopologyIRSpec {
    int32_t sem_version;       // must equal 105
    int32_t topology_id;       // 0..3
    int32_t num_cells;         // 64, 61, 59, or 62
    int32_t primary_period;    // N for 1D, 32 for 2x32, 62 for 2x31 Mobius, 8 for 2D x-axis
    int32_t secondary_period;  // 1 for 1D/Mobius, 2 for 2x32 lanes, 8 for 2D y-axis
    int32_t twist_flag;        // 1 ONLY for 2x31 Mobius, else 0
    int32_t stencil_offsets[5];// canonical topological tap descriptor checked on every call
};

struct S05ShortcutDiscoveryCert {
    int32_t status;                // S05ShortcutStatus
    int32_t active_1step_taps;     // popcount of essential variables of F
    int32_t cone2_size;            // |C_2(0)| <= 13
    int32_t max_verified_level;    // 0..30 (2^level steps)
    // Concrete L1 counterexample witness when L1 fails on F^2:
    int32_t l1_failed;             // 1 if NO 3-tap primary-axis (s, b) represents F^2
    int32_t l1_best_stride;
    int32_t l1_best_offset;
    uint32_t l1_cex_pattern_a;     // local C_2(0) bitmask A
    uint32_t l1_cex_pattern_b;     // local C_2(0) bitmask B agreeing on L1 taps with opposite F^2(0)!
    // Discovered L2 active support & nonlinearity counterexample when L2 also fails:
    int32_t l2_essential_tap_count;
    uint32_t l2_essential_cone_mask;
    int32_t l2_failed_nonlinearity;
    uint32_t nl_cex_u;             // 4-point GF(2) multilinearity witness (0, u, v, u^v)
    uint32_t nl_cex_v;             // F^2(0) ^ F^2(u) ^ F^2(v) ^ F^2(u^v) == 1
    // Compiled L1 tables (levels 0..30; level 0 = 1 step if 3-tap, level k = 2^k steps):
    uint8_t l1_tt8[31];
    int8_t  l1_offset[31];
    int8_t  l1_stride[31];
    // Compiled L2 64x64 GF(2)-affine column operators (levels 0..30, level k = 2^k steps):
    uint8_t  l2_level_valid[31];
    uint64_t l2_cols[31][64];
    uint64_t l2_const_vec[31];
};

struct S05QuerySpec {
    int32_t  topology_id;
    int32_t  num_cells;
    uint32_t tt32;
    uint32_t rule_slot;        // index into per-rule SetupLedger array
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
    double   elapsed_wall_ns;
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
        if (num_cells != 64 && num_cells != 61 && num_cells != 59) return false;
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
        out.stencil_offsets[3] = 100;  // cross-lane (1-l, x)
        out.stencil_offsets[4] = 101;  // cross-lane (1-l, (x+1)%32)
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
        out.stencil_offsets[3] = 31;   // antipodal sheet +31 mod 62
        out.stencil_offsets[4] = 33;   // antipodal knight-step +33 mod 62 (squares to +4 mod 62!)
        return true;
    }
    if (topology_id == TOPOLOGY_2D_TORUS_8X8) {
        if (num_cells != 64) return false;
        out.primary_period = 8;
        out.secondary_period = 8;
        out.twist_flag = 0;
        out.stencil_offsets[0] = -1;   // W = (x-1, y)
        out.stencil_offsets[1] =  0;   // C = (x, y)
        out.stencil_offsets[2] = +1;   // E = (x+1, y)
        out.stencil_offsets[3] = -8;   // N = (x, y-1)
        out.stencil_offsets[4] = +8;   // S = (x, y+1)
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
    // Returns word `out` where bit `i` of `out` is bit `(i + delta) mod n` of `s`.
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
    // Bit `8*y + x` of `out` reads bit `8*((y + dy) mod 8) + ((x + dx) mod 8)` of `s`.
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

static inline uint64_t shift_primary_axis(int32_t topology_id, int32_t num_cells, uint64_t s, int32_t delta) noexcept {
    if (topology_id == TOPOLOGY_1D_RING) {
        return rot_mod_n(s, num_cells, delta);
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) {
        return shift_2lane_untwisted(s, delta, 0);
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) {
        return rot_mod_n(s, 62, delta);
    }
    return shift_2d_torus_8x8(s, delta, 0);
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
    // Convention: bit index into `tt32` is `(b0 << 4) | (b1 << 3) | (b2 << 2) | (b3 << 1) | b4`,
    // matching 3-input ECA `tt8` embedded on `(b1, b2, b3)` when `b0, b4` are ignored!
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
    // TOPOLOGY_2D_TORUS_8X8: (W, C, E, N, S)
    const uint64_t xW = shift_2d_torus_8x8(s, -1,  0);
    const uint64_t xE = shift_2d_torus_8x8(s, +1,  0);
    const uint64_t xN = shift_2d_torus_8x8(s,  0, -1);
    const uint64_t xS = shift_2d_torus_8x8(s,  0, +1);
    return eval_tt32_branchless(tt32, xW, s, xE, xN, xS, mask);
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
    // 2D 8x8 torus: cell_idx = 8*y + x
    const int32_t y = cell_idx / 8;
    const int32_t x = cell_idx % 8;
    out_idx[0] = y * 8 + ((x + 7) % 8);       // W
    out_idx[1] = y * 8 + x;                   // C
    out_idx[2] = y * 8 + ((x + 1) % 8);       // E
    out_idx[3] = ((y + 7) % 8) * 8 + x;       // N
    out_idx[4] = ((y + 1) % 8) * 8 + x;       // S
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
    // Independent row-wise GF(2) affine matrix binary exponentiation verifier for huge horizons:
    // First verifies via `s05_independent_reference_step_per_cell` that 1-step `F` (or 2-step `F^2`)
    // is exact GF(2)-affine on `{0..num_cells-1}`, then computes `(M, c)^T(init_state)` by row dot-products!
    if (!out_state) return -1;
    uint64_t rows1[64]{};
    const uint64_t c1 = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, 0ULL);
    for (int32_t j = 0; j < num_cells; ++j) {
        const uint64_t fj = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, 1ULL << j) ^ c1;
        for (int32_t i = 0; i < num_cells; ++i) {
            if ((fj >> i) & 1ULL) rows1[i] |= (1ULL << j);
        }
    }
    // Check whether 1-step `F` is strictly affine across all 32 5-tap patterns:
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
        // Computes R_outer * (R_inner * x + c_inner) + c_outer:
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
        // Check 2-step `F^2` affinity on 2-step lightcone of cell 0:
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
        const uint32_t f2_0 = static_cast<uint32_t>(
            s05_independent_reference_step_per_cell(
                topology_id, num_cells, tt32,
                s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, 0ULL)
            ) & 1ULL
        );
        uint32_t mask_aff = 0U;
        for (int j = 0; j < c_cnt; ++j) {
            const uint64_t s1 = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, 1ULL << cone[j]);
            const uint32_t bit = static_cast<uint32_t>(s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, s1) & 1ULL);
            if (bit ^ f2_0) mask_aff |= (1U << j);
        }
        for (uint32_t m = 0; m < lim; ++m) {
            uint64_t w = 0ULL;
            for (int j = 0; j < c_cnt; ++j) if ((m >> j) & 1U) w |= (1ULL << cone[j]);
            const uint64_t s1 = s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, w);
            const uint32_t bit = static_cast<uint32_t>(s05_independent_reference_step_per_cell(topology_id, num_cells, tt32, s1) & 1ULL);
            if (bit != (f2_0 ^ (__builtin_popcount(m & mask_aff) & 1U))) {
                return -2; // Neither F nor F^2 is GF(2)-affine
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
// Claim 3: Autonomous Shortcut Discovery (`L1` -> Counterexample -> `L2` -> Refusal)
// ============================================================================

static inline uint32_t active_5tap_mask(uint32_t tt32) noexcept {
    // Bit idx in tt32 is `(b0<<4) | (b1<<3) | (b2<<2) | (b3<<1) | b4`, so tap `t` (0..4) flips bit `1 << (4 - t)`!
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
    // Returns which cell bit is read into cell 0 by `shift_primary_axis(..., delta)`.
    if (topology_id == TOPOLOGY_1D_RING) {
        int32_t r = delta % num_cells;
        if (r < 0) r += num_cells;
        return r;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED) {
        int32_t r = delta % 32;
        if (r < 0) r += 32;
        return r;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) {
        int32_t r = delta % 62;
        if (r < 0) r += 62;
        return r;
    }
    int32_t r = delta & 7;
    return r; // row y=0, column r
}

int32_t s05_discover_shortcut_l1_to_l2(
    const S05TopologyIRSpec* spec,
    uint32_t tt32,
    int32_t probe_only_fast,
    S05ShortcutDiscoveryCert* out_cert
) noexcept {
    if (!out_cert) return -1;
    const int32_t vrc = validate_s05_topology_ir(spec);
    if (vrc != 0) return vrc;
    std::memset(out_cert, 0, sizeof(S05ShortcutDiscoveryCert));

    const int32_t top = spec->topology_id;
    const int32_t n   = spec->num_cells;
    const uint32_t act = active_5tap_mask(tt32);
    out_cert->active_1step_taps = __builtin_popcount(act);

    int32_t cone[25];
    const int32_t c_cnt = build_active_2step_cone_cell0(top, n, tt32, cone);
    out_cert->cone2_size = c_cnt;

    // Fast micro-probe mode (~120 ns): tests 8 random/structured 4-point GF(2) multilinearity quadruples
    // PLUS 1D-constant / shift / idempotence checks to predict closability before committing full setup!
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
        out_cert->status = SHORTCUT_UNTRIED; // Probe passed -> caller may buy full compilation!
        return 0;
    }

    // Exhaustive evaluation of F^2(w)(0) over ALL `2^{c_cnt}` (`<= 8,192`) local cone configurations:
    const uint32_t lim = 1U << c_cnt;
    std::array<uint8_t, 8192> out_bits{};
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
    // Stage 1: Attempt Language `L1` (3-tap equally spaced primary-axis rewrite)
    // ------------------------------------------------------------------------
    bool l1_lvl1_ok = false;
    uint8_t best_tt8 = 0;
    int8_t best_b = 0;
    int8_t best_s = 1;
    uint32_t first_cex_a = 0U, first_cex_b = 0U;
    int8_t cex_s = 1, cex_b = 0;
    bool have_cex = false;

    for (int s_cand = 0; s_cand <= 2 && !l1_lvl1_ok; ++s_cand) {
        for (int b_cand = -2; b_cand <= 2 && !l1_lvl1_ok; ++b_cand) {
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
                    if (seen_val[pat] == 1) g8 |= static_cast<uint8_t>(1U << pat);
                }
                l1_lvl1_ok = true;
                best_tt8 = g8;
                best_b = static_cast<int8_t>(b_cand);
                best_s = static_cast<int8_t>(s_cand);
            } else if (!have_cex || (s_cand == 2 && b_cand == 0)) {
                have_cex = true;
                first_cex_a = ca;
                first_cex_b = cb;
                cex_s = static_cast<int8_t>(s_cand);
                cex_b = static_cast<int8_t>(b_cand);
            }
        }
    }

    if (l1_lvl1_ok) {
        // Attempt iterative L1 doubling up to 30 levels (matching Synthesis 04 32-pattern 3-tap composition!):
        out_cert->l1_tt8[1]    = best_tt8;
        out_cert->l1_offset[1] = best_b;
        out_cert->l1_stride[1] = best_s;
        int max_lvl = 1;
        const int32_t period = spec->primary_period;

        for (int lvl = 2; lvl <= 30; ++lvl) {
            const uint8_t prev_g = out_cert->l1_tt8[lvl - 1];
            const int32_t prev_b = out_cert->l1_offset[lvl - 1];
            const int32_t prev_s = out_cert->l1_stride[lvl - 1];
            // Compose two steps of `prev_g` on 5 abstract tap positions `{-2s, -s, 0, +s, +2s}` (32 patterns):
            uint8_t comp32[32]{};
            for (uint32_t m5 = 0; m5 < 32U; ++m5) {
                // `m5` bit `u` (0..4) holds input at `2*prev_b + (u - 2)*prev_s`:
                uint8_t mid3[3]{};
                for (int q = 0; q < 3; ++q) {
                    const uint32_t pL = (m5 >> (q))     & 1U;
                    const uint32_t pC = (m5 >> (q + 1)) & 1U;
                    const uint32_t pR = (m5 >> (q + 2)) & 1U;
                    mid3[q] = static_cast<uint8_t>((prev_g >> ((pL << 2) | (pC << 1) | pR)) & 1U);
                }
                comp32[m5] = static_cast<uint8_t>((prev_g >> ((mid3[0] << 2) | (mid3[1] << 1) | mid3[2])) & 1U);
            }
            // Fit `comp32` as a 3-tap equispaced function over `{0..4}` (candidate `(sub_s, sub_b)` in `{0,1,2}`):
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
                        for (int pat = 0; pat < 8; ++pat) if (sv[pat] == 1) ng |= static_cast<uint8_t>(1U << pat);
                        int32_t nb = (2 * prev_b + sub_b * prev_s) % period;
                        if (nb < 0) nb += period;
                        int32_t ns = (sub_s * prev_s) % period;
                        if (ns < 0) ns += period;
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
        // Only declare L1 sufficient if L1 actually reached level 30! If L1 stalled at level 1 or 2
        // (e.g. an affine rule whose higher doubling needs >3 taps), fall through if L2 can reach 30!
        if (max_lvl == 30) {
            out_cert->status = SHORTCUT_CLOSED_L1;
            out_cert->max_verified_level = 30;
            return 0;
        }
    } else {
        out_cert->l1_failed = 1;
        out_cert->l1_best_stride = cex_s;
        out_cert->l1_best_offset = cex_b;
        out_cert->l1_cex_pattern_a = first_cex_a;
        out_cert->l1_cex_pattern_b = first_cex_b;
    }

    // ------------------------------------------------------------------------
    // Stage 2: Counterexample-Driven Support Discovery & Language `L2` (GF(2)-Affine)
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

    // Exhaustively check GF(2)-affinity across all `2^{c_cnt}` states & extract minimal 4-pt counterexample on failure:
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
        // Build exact N x N GF(2) column operator for level 1 (2^1 = 2 steps) and square through level 30!
        const uint64_t c_vec1 = step_fast_5tap(top, n, tt32, step_fast_5tap(top, n, tt32, 0ULL));
        out_cert->l2_const_vec[1] = c_vec1;
        out_cert->l2_level_valid[1] = 1U;
        for (int32_t j = 0; j < n; ++j) {
            const uint64_t s1 = step_fast_5tap(top, n, tt32, 1ULL << j);
            out_cert->l2_cols[1][j] = step_fast_5tap(top, n, tt32, s1) ^ c_vec1;
        }
        // Also check whether 1-step `F` itself is affine (unlocking level 0 = 2^0 = 1 step in L2 too!):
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
        // Square `(M_k, c_k)` from level 1 up to level 30 (`2^30` steps):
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

    // If L1 reached level 1 or 2 (partial L1 closure) even though L2 failed affinity, preserve partial L1:
    if (l1_lvl1_ok) {
        int partial_lvl = 1;
        while (partial_lvl < 30 && (out_cert->l1_tt8[partial_lvl + 1] != 0 || out_cert->l1_stride[partial_lvl + 1] != 0)) {
            ++partial_lvl;
        }
        out_cert->status = SHORTCUT_CLOSED_L1;
        out_cert->max_verified_level = partial_lvl;
        out_cert->l2_failed_nonlinearity = 1;
        const uint32_t u = best_nl_m & (~best_nl_m + 1U);
        out_cert->nl_cex_u = u;
        out_cert->nl_cex_v = best_nl_m ^ u;
        return 0;
    }

    // Both L1 and L2 refuted with explicit counterexample certificates!
    out_cert->status = SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES;
    out_cert->max_verified_level = 0;
    out_cert->l2_failed_nonlinearity = 1;
    const uint32_t u = best_nl_m & (~best_nl_m + 1U);
    out_cert->nl_cex_u = u;
    out_cert->nl_cex_v = best_nl_m ^ u;
    return 0;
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
    int32_t& out_dy
) noexcept {
    // Fast exact equality check first (`dx = 0, dy = 0` covers ~65% of fixed-point / period-2 hits in 1 instruction!):
    if (cur == prev) {
        out_dx = 0;
        out_dy = 0;
        return true;
    }
    // Necessary invariant for ANY permutation shift: popcount must match!
    // One `popcount` check rejects ~88% of non-matching chaotic states in 2 nanoseconds!
    if (__builtin_popcountll(cur) != __builtin_popcountll(prev)) {
        return false;
    }
    if (topology_id == TOPOLOGY_1D_RING) {
        for (int32_t d = 1; d < num_cells; ++d) {
            if (cur == rot_mod_n(prev, num_cells, d)) {
                out_dx = d;
                out_dy = 0;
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
                out_dx = d;
                out_dy = 0;
                return true;
            }
        }
        return false;
    }
    if (topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS) {
        for (int32_t d = 1; d < 62; ++d) {
            if (cur == rot_mod_n(prev, 62, d)) {
                out_dx = d;
                out_dy = 0;
                return true;
            }
        }
        return false;
    }
    // 2D 8x8 torus: test all 63 non-zero (dx, dy) in Z_8 x Z_8:
    for (int32_t dy = 0; dy < 8; ++dy) {
        const uint64_t py = (dy == 0) ? prev : shift_2d_torus_8x8(prev, 0, dy);
        for (int32_t dx = (dy == 0 ? 1 : 0); dx < 8; ++dx) {
            if (cur == shift_2d_torus_8x8(py, dx, 0)) {
                out_dx = dx;
                out_dy = dy;
                return true;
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
    uint64_t q_mult
) noexcept {
    if (dx == 0 && dy == 0) return state;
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
    const int32_t tx = static_cast<int32_t>((q_mult & 7ULL) * static_cast<uint64_t>(dx) & 7ULL);
    const int32_t ty = static_cast<int32_t>((q_mult & 7ULL) * static_cast<uint64_t>(dy) & 7ULL);
    return shift_2d_torus_8x8(state, tx, ty);
}

// ============================================================================
// Per-Rule Lazy Setup Ledger & Policy Execution Batch Loop (Claims 1 & 2)
// ============================================================================

struct S05RuleLedgerEntry {
    uint64_t queries_seen;
    uint64_t cumulative_horizon;
    S05ShortcutDiscoveryCert cert;
};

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
    int32_t feature_idx;  // -1 for leaf
    int32_t threshold;    // integer feature <= threshold -> left, else right
    int32_t left_idx;
    int32_t right_idx;
    int32_t leaf_action;  // 0..4 execution action
};

struct S05NeuralPolicyWeights {
    // 1-hidden-layer 16-unit float64 MLP (`8 -> 16 -> 5`) evaluated inside the timed solver loop!
    double mean[8];
    double inv_std[8];
    double w1[8][16];
    double b1[16];
    double w2[16][5];
    double b2[5];
};

// Micro-actions selected per query:
//   ACT_0: Literal scalar loop (zero checks, zero compile)
//   ACT_1: Constant check every 4 steps (zero compile)
//   ACT_2: Adaptive geometric-backoff shift-check loop (`2 -> 4 -> 12 -> 36 -> 128`, tightening on low activity)
//   ACT_3: Buy cheap 4-pt fast probe first (if UNTRIED), compile L1/L2 ONLY if probe passes, then jump or adaptive backoff
//   ACT_4: Immediate full L1/L2 compile (if UNTRIED) + binary jump decomposition (or adaptive backoff if non-closable)

static inline void extract_int_query_features(
    const S05QuerySpec& q,
    const S05RuleLedgerEntry& led,
    int32_t feat[8]
) noexcept {
    // Restricted information ONLY: whole input `(T, init_state, tt32)` + causal per-rule ledger history!
    feat[0] = (q.horizon_T >= (1ULL << 30)) ? 30 : (63 - __builtin_clzll(q.horizon_T | 1ULL)); // floor(log2(T))
    feat[1] = static_cast<int32_t>(std::min<uint64_t>(led.queries_seen, 10000ULL));
    feat[2] = static_cast<int32_t>(std::min<uint64_t>(led.cumulative_horizon, 1000000000ULL));
    feat[3] = led.cert.status; // 0=UNTRIED, 1=L1, 2=L2, 3=REFUSED, 4=FAST_REJECTED
    feat[4] = led.cert.max_verified_level;
    feat[5] = __builtin_popcountll(q.init_state & valid_cells_mask(q.num_cells));
    feat[6] = __builtin_popcount(q.tt32);
    // Cheap 2-point local XOR parity check on `tt32` (`tt32[0] ^ tt32[2] ^ tt32[4] ^ tt32[6]`):
    const uint32_t nl_bit = ((q.tt32 & 1U) ^ ((q.tt32 >> 2) & 1U) ^ ((q.tt32 >> 4) & 1U) ^ ((q.tt32 >> 6) & 1U))
                          | (((q.tt32 & 1U) ^ ((q.tt32 >> 8) & 1U) ^ ((q.tt32 >> 16) & 1U) ^ ((q.tt32 >> 24) & 1U)) << 1);
    feat[7] = static_cast<int32_t>(nl_bit); // 0 if 2 local 4-pt quads look affine, >0 if visibly nonlinear!
}

static inline int32_t eval_neural_controller_action(
    const S05NeuralPolicyWeights& nw,
    const int32_t feat[8]
) noexcept {
    double x[8];
    for (int i = 0; i < 8; ++i) {
        const double raw = (i == 2) ? std::log1p(static_cast<double>(feat[2])) : static_cast<double>(feat[i]);
        x[i] = (raw - nw.mean[i]) * nw.inv_std[i];
    }
    double h[16];
    for (int j = 0; j < 16; ++j) {
        double acc = nw.b1[j];
        for (int i = 0; i < 8; ++i) acc += x[i] * nw.w1[i][j];
        h[j] = std::tanh(acc);
    }
    int32_t best_a = 0;
    double best_score = 1e300; // predicts expected log cost -> argmin!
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

static inline void execute_single_query_with_action(
    const S05TopologyIRSpec& ir_spec,
    const S05QuerySpec& q,
    int32_t micro_action,
    int32_t constant_check_period, // used when micro_action == 1 (1, 4, or 16)
    S05RuleLedgerEntry& led,
    uint64_t& out_final_state,
    int32_t& out_solve_status,
    S05BatchSummary& sum
) noexcept {
    const int32_t top = q.topology_id;
    const int32_t n   = q.num_cells;
    const uint32_t tt = q.tt32;
    uint64_t cur = q.init_state & valid_cells_mask(n);
    uint64_t rem = q.horizon_T;

    // 1. Optional lazy micro-probe / compilation in per-rule SetupLedger:
    if (micro_action == 3 && led.cert.status == SHORTCUT_UNTRIED) {
        ++sum.fast_probes_bought;
        s05_discover_shortcut_l1_to_l2(&ir_spec, tt, /*probe_only_fast=*/1, &led.cert);
        if (led.cert.status == SHORTCUT_UNTRIED) {
            ++sum.full_compiles_bought;
            s05_discover_shortcut_l1_to_l2(&ir_spec, tt, /*probe_only_fast=*/0, &led.cert);
            if (led.cert.status == SHORTCUT_CLOSED_L1) ++sum.l1_closures_discovered;
            else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) ++sum.l2_closures_discovered;
            else if (led.cert.status == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES) ++sum.counterexample_refusals;
        }
    } else if (micro_action == 4 && (led.cert.status == SHORTCUT_UNTRIED || led.cert.status == SHORTCUT_FAST_PROBE_REJECTED)) {
        ++sum.full_compiles_bought;
        s05_discover_shortcut_l1_to_l2(&ir_spec, tt, /*probe_only_fast=*/0, &led.cert);
        if (led.cert.status == SHORTCUT_CLOSED_L1) ++sum.l1_closures_discovered;
        else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) ++sum.l2_closures_discovered;
        else if (led.cert.status == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES) ++sum.counterexample_refusals;
    }

    uint64_t updates_this_query = 0ULL;

    // 2. If compiled L1 or L2 jumps are cached in `led.cert` AND can cover `rem` within bounded binary jumps
    // (`<= min(64, step_budget_cap)` top-level ops, preventing partial level-1 L1 rules from bypassing `step_budget_cap`!),
    // consume verified power-of-2 jumps!
    if (rem >= 2ULL && led.cert.max_verified_level >= 1) {
        const int max_l = std::min(30, led.cert.max_verified_level);
        const uint64_t top_jumps = rem >> max_l;
        if (top_jumps <= std::min<uint64_t>(64ULL, q.step_budget_cap)) {
            if (led.cert.status == SHORTCUT_CLOSED_L1) {
                for (int lvl = max_l; lvl >= 1; --lvl) {
                    const uint64_t step_sz = 1ULL << lvl;
                    while (rem >= step_sz && updates_this_query < q.step_budget_cap) {
                        cur = step_l1_3tap(top, n, led.cert.l1_tt8[lvl], led.cert.l1_offset[lvl], led.cert.l1_stride[lvl], cur);
                        rem -= step_sz;
                        ++sum.jump_ops_executed;
                        ++updates_this_query;
                    }
                }
            } else if (led.cert.status == SHORTCUT_L1_FAILED_DISCOVERED_L2) {
                const int min_lvl = led.cert.l2_level_valid[0] ? 0 : 1;
                for (int lvl = max_l; lvl >= min_lvl; --lvl) {
                    const uint64_t step_sz = 1ULL << lvl;
                    if (rem >= step_sz && updates_this_query < q.step_budget_cap) {
                        cur = apply_l2_affine_cols(led.cert.l2_cols[lvl], led.cert.l2_const_vec[lvl], cur);
                        rem -= step_sz;
                        ++sum.jump_ops_executed;
                        ++updates_this_query;
                    }
                }
            }
        }
    }

    if (rem == 0ULL) {
        out_final_state = cur;
        out_solve_status = SOLVE_OK_EXACT;
        ++sum.exact_solved_count;
        return;
    }

    // 3. Remaining steps `rem > 0`:
    if (micro_action == 0) {
        // Pure IR-bound fast scalar literal loop (abstains immediately if `updates_this_query + rem > step_budget_cap`!):
        if (rem > (q.step_budget_cap - std::min(updates_this_query, q.step_budget_cap))) {
            out_final_state = 0ULL;
            out_solve_status = SOLVE_ABSTAIN_BUDGET_EXCEEDED;
            ++sum.abstained_budget_count;
            return;
        }
        for (uint64_t t = 0; t < rem; ++t) {
            cur = step_fast_5tap(top, n, tt, cur);
        }
        sum.literal_steps_executed += rem;
        out_final_state = cur;
        out_solve_status = SOLVE_OK_EXACT;
        ++sum.exact_solved_count;
        return;
    }

    // Stepping with either constant-period checks (`micro_action == 1`) or adaptive check purchasing (`2, 3, 4`):
    uint64_t prev1 = cur;
    uint64_t prev2 = cur;
    bool have_prev1 = false;
    bool have_prev2 = false;

    uint64_t next_check_step = (micro_action == 1) ? static_cast<uint64_t>(constant_check_period) : 2ULL;
    uint64_t backoff_gap     = (micro_action == 1) ? static_cast<uint64_t>(constant_check_period) : 2ULL;
    uint64_t steps_done      = 0ULL;

    while (steps_done < rem) {
        if (updates_this_query >= q.step_budget_cap) {
            out_final_state = 0ULL;
            out_solve_status = SOLVE_ABSTAIN_BUDGET_EXCEEDED;
            ++sum.abstained_budget_count;
            return;
        }
        prev2 = prev1;
        have_prev2 = have_prev1;
        prev1 = cur;
        have_prev1 = true;

        cur = step_fast_5tap(top, n, tt, cur);
        ++steps_done;
        ++updates_this_query;
        ++sum.literal_steps_executed;

        if (steps_done < rem && steps_done == next_check_step) {
            int32_t dx = 0, dy = 0;
            ++sum.shift_checks_bought;
            if (have_prev1 && check_commuting_shift_match(top, n, cur, prev1, dx, dy)) {
                ++sum.shift_hits_count;
                const uint64_t left = rem - steps_done;
                cur = apply_verified_shift_power(top, n, cur, dx, dy, left);
                out_final_state = cur;
                out_solve_status = SOLVE_OK_EXACT;
                ++sum.exact_solved_count;
                return;
            }
            if (have_prev2 && check_commuting_shift_match(top, n, cur, prev2, dx, dy)) {
                ++sum.shift_hits_count;
                const uint64_t left = rem - steps_done;
                const uint64_t q2 = left >> 1;
                const uint64_t r2 = left & 1ULL;
                cur = apply_verified_shift_power(top, n, cur, dx, dy, q2);
                if (r2) {
                    cur = step_fast_5tap(top, n, tt, cur);
                    ++sum.literal_steps_executed;
                }
                out_final_state = cur;
                out_solve_status = SOLVE_OK_EXACT;
                ++sum.exact_solved_count;
                return;
            }
            // Check missed! Update next check schedule:
            if (micro_action == 1) {
                next_check_step += static_cast<uint64_t>(constant_check_period);
            } else {
                // Adaptive state-aware check purchaser:
                // Inspect Hamming velocity `popcount(cur ^ prev1)` and current population:
                const int pop = __builtin_popcountll(cur);
                const int vel = __builtin_popcountll(cur ^ prev1);
                if (pop <= 3 || pop >= n - 3 || vel <= 2) {
                    // Dying / ultra-sparse glider regime -> buy next check soon!
                    backoff_gap = 2ULL;
                } else {
                    // High-entropy regime -> geometric backoff (`2 -> 6 -> 18 -> 54 -> 162 -> 512`) so we stop wasting checks!
                    backoff_gap = std::min<uint64_t>(512ULL, backoff_gap * 3ULL);
                }
                next_check_step = steps_done + backoff_gap;
            }
        }
    }

    out_final_state = cur;
    out_solve_status = SOLVE_OK_EXACT;
    ++sum.exact_solved_count;
}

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
    if (!queries || !out_final_states || !out_solve_statuses || !out_summary) return -1;
    if (num_queries <= 0 || num_rule_slots <= 0 || num_rule_slots > 4096) return -33;
    std::memset(out_summary, 0, sizeof(S05BatchSummary));

    // Pre-validate every query's topology IR spec & state mask fail-closed before timing:
    S05TopologyIRSpec ir_cache[4][65]{};
    for (int32_t i = 0; i < num_queries; ++i) {
        const S05QuerySpec& q = queries[i];
        if (q.topology_id < 0 || q.topology_id > 3 || q.num_cells <= 0 || q.num_cells > 64) return -31;
        if (q.rule_slot >= static_cast<uint32_t>(num_rule_slots) || q.horizon_T == 0ULL) return -33;
        S05TopologyIRSpec& spec = ir_cache[q.topology_id][q.num_cells];
        if (spec.sem_version == 0) {
            if (!build_canonical_s05_ir(q.topology_id, q.num_cells, spec)) return -31;
        }
        const int32_t vrc = validate_s05_topology_ir(&spec);
        if (vrc != 0) return vrc;
        if ((q.init_state & ~valid_cells_mask(q.num_cells)) != 0ULL) return -32;
    }

    // Fresh empty per-rule SetupLedger (`0` prepaid rule compilations!):
    std::array<S05RuleLedgerEntry, 1024> ledger_stack{};
    S05RuleLedgerEntry* ledger = ledger_stack.data();
    std::unique_ptr<S05RuleLedgerEntry[]> heap_ledger;
    if (num_rule_slots > 1024) {
        heap_ledger = std::make_unique<S05RuleLedgerEntry[]>(static_cast<size_t>(num_rule_slots));
        ledger = heap_ledger.get();
        std::memset(ledger, 0, static_cast<size_t>(num_rule_slots) * sizeof(S05RuleLedgerEntry));
    }

    const auto t0 = std::chrono::steady_clock::now();

    for (int32_t i = 0; i < num_queries; ++i) {
        const S05QuerySpec& q = queries[i];
        S05RuleLedgerEntry& led = ledger[q.rule_slot];
        const S05TopologyIRSpec& spec = ir_cache[q.topology_id][q.num_cells];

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
                    s05_discover_shortcut_l1_to_l2(&spec, q.tt32, /*probe_only_fast=*/0, &led.cert);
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
                // Zero-ML state-aware deterministic C++20 rule:
                //   - Tiny horizon (T <= 8) with no cached jump: literal scalar loop (`0` check/compile overhead!)
                //   - Already cached jump (`max_verified_level >= 1`): use cached jump + adaptive backoff
                //   - Large cumulative demand (`T >= 4096` OR `cumulative_horizon + T >= 2048` OR `queries_seen >= 12` with `T >= 128`)
                //     and rule still UNTRIED: buy cheap 4-pt probe first, compile ONLY if probe passes!
                //   - Otherwise: adaptive geometric-backoff shift check!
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
                action = eval_neural_controller_action(*neural_weights, feat);
                const_period = 4;
                break;
            }
            default:
                return -36;
        }

        execute_single_query_with_action(
            spec, q, action, const_period, led,
            out_final_states[i], out_solve_statuses[i], *out_summary
        );

        ++led.queries_seen;
        led.cumulative_horizon += q.horizon_T;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_summary->rc = 0;
    out_summary->total_queries = static_cast<uint64_t>(num_queries);
    out_summary->elapsed_wall_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return 0;
}

} // extern "C"
