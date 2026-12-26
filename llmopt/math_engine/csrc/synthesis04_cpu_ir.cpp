// Synthesis 04 Typed Verifiable Intermediate Program IR — IR-Bound Native Specialization (C++20)
// Semantics version: sem_v1.0
//
// Audit Repairs (Build 01 review · Synthesis 04 audit Fix #1):
//   1. Native specialized kernels (`eval_specialized_scalar_cpp`, `eval_specialized_neon_u64x2_cpp`,
//      `eval_specialized_neon_u32x4_cpp`) NEVER dispatch on a bare integer `kernel_kind` alone:
//      every call receives `const S04ProgramSpec* spec`, validates `validate_ir_spec(spec) == 0`,
//      and enforces exact structural & semantic equality (`verify_spec_matches_specialized_kernel`)
//      against the registered canonical IR (`rc = -31` on any swapped ID, mutated op, channel
//      reordering, init mismatch, or readout mismatch).
//   2. Enforces input domain range bounds (`p[c] <= cap` when `enforce_cap_range != 0`, `rc = -32`),
//      32-bit lane range safety (`max_possible <= UINT32_MAX` before `u32x4` dispatch, `rc = -33`),
//      and pre-addition `uint64` overflow checks (`rc = 1`).
//   3. Benchmarks apples-to-apples SPECIALIZED scalar C++20 vs SPECIALIZED ARM64 NEON (`u64x2` and
//      range-certified `u32x4`), alongside generic scalar/NEON DAG interpreters.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define S04_HAS_ARM_NEON 1
#else
#define S04_HAS_ARM_NEON 0
#endif

extern "C" {

enum S04OpCode : int32_t {
    OP_CONST_ZERO = 0,
    OP_CONST_ONE  = 1,
    OP_CONST_CAP  = 2,
    OP_REG        = 3,
    OP_CHAN       = 4,
    OP_ADD        = 5,
    OP_XOR        = 6,
    OP_AND        = 7,
    OP_OR         = 8,
    OP_GAP        = 9,
    OP_LO         = 10,
    OP_HI         = 11
};

enum S04InitCode : int32_t {
    INIT_ZERO = 0,
    INIT_ONE  = 1,
    INIT_CAP  = 2
};

struct S04ProgramSpec {
    int32_t sem_version;     // must equal 100 (sem_v1.0)
    int32_t num_regs;        // 1..4
    int32_t num_channels;    // 1..16 (4 for 2-track, 9 for 3-track)
    int32_t num_nodes;       // 1..64
    int32_t init_codes[4];   // INIT_ZERO / INIT_ONE / INIT_CAP per reg
    int32_t node_ops[64];    // S04OpCode
    int32_t node_arg0[64];   // reg idx, chan idx, or prior node idx
    int32_t node_arg1[64];   // prior node idx for binary ops
    int32_t next_reg_nodes[4];
    int32_t readout_op;      // 0 = single reg, 1 = LO2, 2 = HI2, 3 = LO3
    int32_t readout_arg0;
    int32_t readout_arg1;
    int32_t readout_arg2;
};

static inline uint64_t resolve_init(int32_t code, uint64_t cap) noexcept {
    if (code == INIT_ONE) return 1ULL;
    if (code == INIT_CAP) return cap;
    return 0ULL;
}

static inline uint64_t compute_readout(const S04ProgramSpec& spec, const uint64_t regs[4]) noexcept {
    if (spec.readout_op == 0) return regs[spec.readout_arg0];
    if (spec.readout_op == 1) return std::min(regs[spec.readout_arg0], regs[spec.readout_arg1]);
    if (spec.readout_op == 2) return std::max(regs[spec.readout_arg0], regs[spec.readout_arg1]);
    return std::min(regs[spec.readout_arg0], std::min(regs[spec.readout_arg1], regs[spec.readout_arg2]));
}

int32_t validate_ir_spec(const S04ProgramSpec* spec) noexcept {
    if (!spec) return -1;
    if (spec->sem_version != 100) return -2;
    if (spec->num_regs < 1 || spec->num_regs > 4) return -3;
    if (spec->num_channels < 1 || spec->num_channels > 16) return -4;
    if (spec->num_nodes < 1 || spec->num_nodes > 64) return -5;
    for (int r = 0; r < spec->num_regs; ++r) {
        if (spec->init_codes[r] < 0 || spec->init_codes[r] > 2) return -6;
        if (spec->next_reg_nodes[r] < 0 || spec->next_reg_nodes[r] >= spec->num_nodes) return -7;
    }
    for (int i = 0; i < spec->num_nodes; ++i) {
        const int32_t op = spec->node_ops[i];
        const int32_t a0 = spec->node_arg0[i];
        const int32_t a1 = spec->node_arg1[i];
        if (op < OP_CONST_ZERO || op > OP_HI) return -8;
        if (op == OP_REG && (a0 < 0 || a0 >= spec->num_regs)) return -9;
        if (op == OP_CHAN && (a0 < 0 || a0 >= spec->num_channels)) return -10;
        if (op >= OP_ADD) {
            if (a0 < 0 || a0 >= i || a1 < 0 || a1 >= i) return -11;
        }
    }
    if (spec->readout_op < 0 || spec->readout_op > 3) return -12;
    if (spec->readout_arg0 < 0 || spec->readout_arg0 >= spec->num_regs) return -13;
    if (spec->readout_op >= 1 && (spec->readout_arg1 < 0 || spec->readout_arg1 >= spec->num_regs)) return -14;
    if (spec->readout_op == 3 && (spec->readout_arg2 < 0 || spec->readout_arg2 >= spec->num_regs)) return -15;
    return 0;
}

static bool build_canonical_expected_spec(int32_t kernel_kind, S04ProgramSpec& out) noexcept {
    std::memset(&out, 0, sizeof(S04ProgramSpec));
    out.sem_version = 100;
    if (kernel_kind >= 0 && kernel_kind <= 2) {
        const int32_t edge_op  = (kernel_kind == 0) ? OP_HI : ((kernel_kind == 1) ? OP_LO : OP_ADD);
        const int32_t merge_op = (kernel_kind == 1) ? OP_HI : OP_LO;
        const int32_t init_c   = (kernel_kind == 1) ? INIT_CAP : INIT_ZERO;
        out.num_regs = 2;
        out.num_channels = 4;
        out.num_nodes = 12;
        out.init_codes[0] = init_c;
        out.init_codes[1] = init_c;
        const int32_t ops[12] = {OP_REG, OP_REG, OP_CHAN, OP_CHAN, OP_CHAN, OP_CHAN, edge_op, edge_op, merge_op, edge_op, edge_op, merge_op};
        const int32_t a0[12]  = {0, 1, 0, 1, 2, 3, 0, 1, 6, 0, 1, 9};
        const int32_t a1[12]  = {0, 0, 0, 0, 0, 0, 2, 4, 7, 3, 5, 10};
        for (int i = 0; i < 12; ++i) { out.node_ops[i] = ops[i]; out.node_arg0[i] = a0[i]; out.node_arg1[i] = a1[i]; }
        out.next_reg_nodes[0] = 8;
        out.next_reg_nodes[1] = 11;
        out.readout_op = (kernel_kind == 1) ? 2 : 1;
        out.readout_arg0 = 0;
        out.readout_arg1 = 1;
        return true;
    }
    if (kernel_kind == 3 || kernel_kind == 4) {
        const bool is_wide = (kernel_kind == 4);
        const int32_t edge_op  = is_wide ? OP_LO : OP_HI;
        const int32_t merge_op = is_wide ? OP_HI : OP_LO;
        out.num_regs = 3;
        out.num_channels = 9;
        out.num_nodes = 27;
        out.init_codes[0] = is_wide ? INIT_CAP : INIT_ZERO;
        out.init_codes[1] = INIT_ZERO;
        out.init_codes[2] = INIT_ZERO;
        int idx = 0;
        for (int r = 0; r < 3; ++r, ++idx) { out.node_ops[idx] = OP_REG; out.node_arg0[idx] = r; }
        for (int c = 0; c < 9; ++c, ++idx) { out.node_ops[idx] = OP_CHAN; out.node_arg0[idx] = c; }
        for (int dst = 0; dst < 3; ++dst) {
            const int e0 = idx++; out.node_ops[e0] = edge_op; out.node_arg0[e0] = 0; out.node_arg1[e0] = 3 + dst;
            const int e1 = idx++; out.node_ops[e1] = edge_op; out.node_arg0[e1] = 1; out.node_arg1[e1] = 6 + dst;
            const int e2 = idx++; out.node_ops[e2] = edge_op; out.node_arg0[e2] = 2; out.node_arg1[e2] = 9 + dst;
            const int m01 = idx++; out.node_ops[m01] = merge_op; out.node_arg0[m01] = e0; out.node_arg1[m01] = e1;
            const int m012 = idx++; out.node_ops[m012] = merge_op; out.node_arg0[m012] = m01; out.node_arg1[m012] = e2;
            out.next_reg_nodes[dst] = m012;
        }
        if (is_wide) {
            out.readout_op = 0; out.readout_arg0 = 2;
        } else {
            out.readout_op = 3; out.readout_arg0 = 0; out.readout_arg1 = 1; out.readout_arg2 = 2;
        }
        return true;
    }
    return false;
}

int32_t verify_spec_matches_specialized_kernel(const S04ProgramSpec* spec, int32_t kernel_kind) noexcept {
    const int32_t v_rc = validate_ir_spec(spec);
    if (v_rc != 0) return v_rc;
    S04ProgramSpec exp;
    if (!build_canonical_expected_spec(kernel_kind, exp)) return -30;
    if (spec->sem_version != exp.sem_version ||
        spec->num_regs != exp.num_regs ||
        spec->num_channels != exp.num_channels ||
        spec->num_nodes != exp.num_nodes ||
        spec->readout_op != exp.readout_op ||
        spec->readout_arg0 != exp.readout_arg0) {
        return -31;
    }
    if (exp.readout_op >= 1 && spec->readout_arg1 != exp.readout_arg1) return -31;
    if (exp.readout_op == 3 && spec->readout_arg2 != exp.readout_arg2) return -31;
    for (int r = 0; r < exp.num_regs; ++r) {
        if (spec->init_codes[r] != exp.init_codes[r] ||
            spec->next_reg_nodes[r] != exp.next_reg_nodes[r]) {
            return -31;
        }
    }
    for (int i = 0; i < exp.num_nodes; ++i) {
        if (spec->node_ops[i] != exp.node_ops[i] ||
            spec->node_arg0[i] != exp.node_arg0[i]) {
            return -31;
        }
        if (exp.node_ops[i] >= OP_ADD && spec->node_arg1[i] != exp.node_arg1[i]) {
            return -31;
        }
    }
    return 0;
}

static int32_t verify_panel_cap_bounds(
    const uint64_t* batch_panels,
    int32_t batch_size,
    int32_t route_len,
    int32_t num_channels,
    uint64_t cap,
    int32_t enforce_cap_range
) noexcept {
    if (!enforce_cap_range) return 0;
    const size_t total = static_cast<size_t>(batch_size) * static_cast<size_t>(route_len) * static_cast<size_t>(num_channels);
    for (size_t i = 0; i < total; ++i) {
        if (batch_panels[i] > cap) return -32;
    }
    return 0;
}

// 1. Strict unvectorized scalar DAG interpreter:
int32_t eval_ir_strict_scalar_novec(
    const S04ProgramSpec* spec,
    const uint64_t* batch_panels,
    int32_t batch_size,
    int32_t route_len,
    uint64_t cap,
    int32_t enforce_cap_range,
    uint64_t* out_answers
) noexcept {
    const int32_t v_rc = validate_ir_spec(spec);
    if (v_rc != 0) return v_rc;
    if (batch_size < 0 || route_len < 0 || !batch_panels || !out_answers) return -20;
    const int32_t b_rc = verify_panel_cap_bounds(batch_panels, batch_size, route_len, spec->num_channels, cap, enforce_cap_range);
    if (b_rc != 0) return b_rc;

    const int32_t n_regs = spec->num_regs;
    const int32_t n_ch   = spec->num_channels;
    const int32_t n_nod  = spec->num_nodes;

    for (int32_t b = 0; b < batch_size; ++b) {
        uint64_t regs[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        for (int32_t r = 0; r < n_regs; ++r) {
            regs[r] = resolve_init(spec->init_codes[r], cap);
        }
        const uint64_t* route_ptr = batch_panels + static_cast<size_t>(b) * route_len * n_ch;

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
        for (int32_t t = 0; t < route_len; ++t) {
            const uint64_t* panel = route_ptr + static_cast<size_t>(t) * n_ch;
            uint64_t vals[64];
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
            for (int32_t i = 0; i < n_nod; ++i) {
                const int32_t op = spec->node_ops[i];
                const int32_t a0 = spec->node_arg0[i];
                const int32_t a1 = spec->node_arg1[i];
                switch (op) {
                    case OP_CONST_ZERO: vals[i] = 0ULL; break;
                    case OP_CONST_ONE:  vals[i] = 1ULL; break;
                    case OP_CONST_CAP:  vals[i] = cap; break;
                    case OP_REG:        vals[i] = regs[a0]; break;
                    case OP_CHAN:       vals[i] = panel[a0]; break;
                    case OP_ADD: {
                        const uint64_t x = vals[a0];
                        const uint64_t y = vals[a1];
                        if (x > std::numeric_limits<uint64_t>::max() - y) return 1;
                        vals[i] = x + y;
                        break;
                    }
                    case OP_XOR: vals[i] = vals[a0] ^ vals[a1]; break;
                    case OP_AND: vals[i] = vals[a0] & vals[a1]; break;
                    case OP_OR:  vals[i] = vals[a0] | vals[a1]; break;
                    case OP_GAP: vals[i] = (vals[a0] >= vals[a1]) ? (vals[a0] - vals[a1]) : (vals[a1] - vals[a0]); break;
                    case OP_LO:  vals[i] = (vals[a0] < vals[a1]) ? vals[a0] : vals[a1]; break;
                    case OP_HI:  vals[i] = (vals[a0] > vals[a1]) ? vals[a0] : vals[a1]; break;
                    default: return -8;
                }
            }
            for (int32_t r = 0; r < n_regs; ++r) {
                regs[r] = vals[spec->next_reg_nodes[r]];
            }
        }
        out_answers[b] = compute_readout(*spec, regs);
    }
    return 0;
}

// 2. IR-Bound Specialized Scalar C++20 Fast Paths (verifies exact semantic match with `spec` FIRST!):
int32_t eval_specialized_scalar_cpp(
    const S04ProgramSpec* spec,
    int32_t kernel_kind,
    const uint64_t* batch_panels,
    int32_t batch_size,
    int32_t route_len,
    uint64_t cap,
    int32_t enforce_cap_range,
    uint64_t* out_answers
) noexcept {
    if (batch_size < 0 || route_len < 0 || !batch_panels || !out_answers) return -20;
    const int32_t m_rc = verify_spec_matches_specialized_kernel(spec, kernel_kind);
    if (m_rc != 0) return m_rc;
    const int32_t b_rc = verify_panel_cap_bounds(batch_panels, batch_size, route_len, spec->num_channels, cap, enforce_cap_range);
    if (b_rc != 0) return b_rc;

    if (kernel_kind == 0) {
        for (int32_t b = 0; b < batch_size; ++b) {
            uint64_t r0 = 0ULL, r1 = 0ULL;
            const uint64_t* p = batch_panels + static_cast<size_t>(b) * route_len * 4;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (int32_t t = 0; t < route_len; ++t, p += 4) {
                const uint64_t n0 = std::min(std::max(r0, p[0]), std::max(r1, p[2]));
                const uint64_t n1 = std::min(std::max(r0, p[1]), std::max(r1, p[3]));
                r0 = n0; r1 = n1;
            }
            out_answers[b] = std::min(r0, r1);
        }
        return 0;
    }
    if (kernel_kind == 1) {
        for (int32_t b = 0; b < batch_size; ++b) {
            uint64_t r0 = cap, r1 = cap;
            const uint64_t* p = batch_panels + static_cast<size_t>(b) * route_len * 4;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (int32_t t = 0; t < route_len; ++t, p += 4) {
                const uint64_t n0 = std::max(std::min(r0, p[0]), std::min(r1, p[2]));
                const uint64_t n1 = std::max(std::min(r0, p[1]), std::min(r1, p[3]));
                r0 = n0; r1 = n1;
            }
            out_answers[b] = std::max(r0, r1);
        }
        return 0;
    }
    if (kernel_kind == 2) {
        if (route_len > 0 && cap > (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(route_len))) {
            // Check per-element dynamically when worst-case `route_len * cap` exceeds uint64:
            for (int32_t b = 0; b < batch_size; ++b) {
                uint64_t r0 = 0ULL, r1 = 0ULL;
                const uint64_t* p = batch_panels + static_cast<size_t>(b) * route_len * 4;
                for (int32_t t = 0; t < route_len; ++t, p += 4) {
                    if (r0 > std::numeric_limits<uint64_t>::max() - std::max(p[0], p[1]) ||
                        r1 > std::numeric_limits<uint64_t>::max() - std::max(p[2], p[3])) {
                        return 1;
                    }
                    const uint64_t n0 = std::min(r0 + p[0], r1 + p[2]);
                    const uint64_t n1 = std::min(r0 + p[1], r1 + p[3]);
                    r0 = n0; r1 = n1;
                }
                out_answers[b] = std::min(r0, r1);
            }
            return 0;
        }
        for (int32_t b = 0; b < batch_size; ++b) {
            uint64_t r0 = 0ULL, r1 = 0ULL;
            const uint64_t* p = batch_panels + static_cast<size_t>(b) * route_len * 4;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (int32_t t = 0; t < route_len; ++t, p += 4) {
                const uint64_t n0 = std::min(r0 + p[0], r1 + p[2]);
                const uint64_t n1 = std::min(r0 + p[1], r1 + p[3]);
                r0 = n0; r1 = n1;
            }
            out_answers[b] = std::min(r0, r1);
        }
        return 0;
    }
    if (kernel_kind == 3) {
        for (int32_t b = 0; b < batch_size; ++b) {
            uint64_t r0 = 0ULL, r1 = 0ULL, r2 = 0ULL;
            const uint64_t* p = batch_panels + static_cast<size_t>(b) * route_len * 9;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (int32_t t = 0; t < route_len; ++t, p += 9) {
                const uint64_t n0 = std::min({std::max(r0, p[0]), std::max(r1, p[3]), std::max(r2, p[6])});
                const uint64_t n1 = std::min({std::max(r0, p[1]), std::max(r1, p[4]), std::max(r2, p[7])});
                const uint64_t n2 = std::min({std::max(r0, p[2]), std::max(r1, p[5]), std::max(r2, p[8])});
                r0 = n0; r1 = n1; r2 = n2;
            }
            out_answers[b] = std::min({r0, r1, r2});
        }
        return 0;
    }
    if (kernel_kind == 4) {
        for (int32_t b = 0; b < batch_size; ++b) {
            uint64_t r0 = cap, r1 = 0ULL, r2 = 0ULL;
            const uint64_t* p = batch_panels + static_cast<size_t>(b) * route_len * 9;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (int32_t t = 0; t < route_len; ++t, p += 9) {
                const uint64_t n0 = std::max({std::min(r0, p[0]), std::min(r1, p[3]), std::min(r2, p[6])});
                const uint64_t n1 = std::max({std::min(r0, p[1]), std::min(r1, p[4]), std::min(r2, p[7])});
                const uint64_t n2 = std::max({std::min(r0, p[2]), std::min(r1, p[5]), std::min(r2, p[8])});
                r0 = n0; r1 = n1; r2 = n2;
            }
            out_answers[b] = r2;
        }
        return 0;
    }
    return -30;
}

#if S04_HAS_ARM_NEON
static inline uint64x2_t neon_min_u64(uint64x2_t a, uint64x2_t b) noexcept {
    return vbslq_u64(vcltq_u64(a, b), a, b);
}
static inline uint64x2_t neon_max_u64(uint64x2_t a, uint64x2_t b) noexcept {
    return vbslq_u64(vcgtq_u64(a, b), a, b);
}
#endif

// 3. IR-Bound SPECIALIZED ARM64 NEON `uint64x2_t` Fast Paths (Apples-to-Apples vs Specialized Scalar!):
int32_t eval_specialized_neon_u64x2_cpp(
    const S04ProgramSpec* spec,
    int32_t kernel_kind,
    const uint64_t* batch_panels,
    int32_t batch_size,
    int32_t route_len,
    uint64_t cap,
    int32_t enforce_cap_range,
    uint64_t* out_answers
) noexcept {
    if (batch_size < 0 || route_len < 0 || !batch_panels || !out_answers) return -20;
    const int32_t m_rc = verify_spec_matches_specialized_kernel(spec, kernel_kind);
    if (m_rc != 0) return m_rc;
    const int32_t b_rc = verify_panel_cap_bounds(batch_panels, batch_size, route_len, spec->num_channels, cap, enforce_cap_range);
    if (b_rc != 0) return b_rc;

#if S04_HAS_ARM_NEON
    if (kernel_kind == 2 && route_len > 0 && cap > (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(route_len))) {
        return eval_specialized_scalar_cpp(spec, kernel_kind, batch_panels, batch_size, route_len, cap, 0, out_answers);
    }
    int32_t b = 0;
    if (kernel_kind == 0) {
        for (; b + 1 < batch_size; b += 2) {
            uint64x2_t r0 = vdupq_n_u64(0ULL), r1 = vdupq_n_u64(0ULL);
            const uint64_t* p0 = batch_panels + static_cast<size_t>(b) * route_len * 4;
            const uint64_t* p1 = batch_panels + static_cast<size_t>(b + 1) * route_len * 4;
            for (int32_t t = 0; t < route_len; ++t, p0 += 4, p1 += 4) {
                const uint64x2_t a_l = vld1q_u64(p0);     // {p0[0], p0[1]}
                const uint64x2_t b_l = vld1q_u64(p1);     // {p1[0], p1[1]}
                const uint64x2_t a_h = vld1q_u64(p0 + 2); // {p0[2], p0[3]}
                const uint64x2_t b_h = vld1q_u64(p1 + 2); // {p1[2], p1[3]}
                const uint64x2_t c0 = vuzp1q_u64(a_l, b_l);
                const uint64x2_t c1 = vuzp2q_u64(a_l, b_l);
                const uint64x2_t c2 = vuzp1q_u64(a_h, b_h);
                const uint64x2_t c3 = vuzp2q_u64(a_h, b_h);
                const uint64x2_t n0 = neon_min_u64(neon_max_u64(r0, c0), neon_max_u64(r1, c2));
                const uint64x2_t n1 = neon_min_u64(neon_max_u64(r0, c1), neon_max_u64(r1, c3));
                r0 = n0; r1 = n1;
            }
            vst1q_u64(out_answers + b, neon_min_u64(r0, r1));
        }
    } else if (kernel_kind == 1) {
        for (; b + 1 < batch_size; b += 2) {
            uint64x2_t r0 = vdupq_n_u64(cap), r1 = vdupq_n_u64(cap);
            const uint64_t* p0 = batch_panels + static_cast<size_t>(b) * route_len * 4;
            const uint64_t* p1 = batch_panels + static_cast<size_t>(b + 1) * route_len * 4;
            for (int32_t t = 0; t < route_len; ++t, p0 += 4, p1 += 4) {
                const uint64x2_t a_l = vld1q_u64(p0), b_l = vld1q_u64(p1);
                const uint64x2_t a_h = vld1q_u64(p0 + 2), b_h = vld1q_u64(p1 + 2);
                const uint64x2_t c0 = vuzp1q_u64(a_l, b_l), c1 = vuzp2q_u64(a_l, b_l);
                const uint64x2_t c2 = vuzp1q_u64(a_h, b_h), c3 = vuzp2q_u64(a_h, b_h);
                const uint64x2_t n0 = neon_max_u64(neon_min_u64(r0, c0), neon_min_u64(r1, c2));
                const uint64x2_t n1 = neon_max_u64(neon_min_u64(r0, c1), neon_min_u64(r1, c3));
                r0 = n0; r1 = n1;
            }
            vst1q_u64(out_answers + b, neon_max_u64(r0, r1));
        }
    } else if (kernel_kind == 2) {
        for (; b + 1 < batch_size; b += 2) {
            uint64x2_t r0 = vdupq_n_u64(0ULL), r1 = vdupq_n_u64(0ULL);
            const uint64_t* p0 = batch_panels + static_cast<size_t>(b) * route_len * 4;
            const uint64_t* p1 = batch_panels + static_cast<size_t>(b + 1) * route_len * 4;
            for (int32_t t = 0; t < route_len; ++t, p0 += 4, p1 += 4) {
                const uint64x2_t a_l = vld1q_u64(p0), b_l = vld1q_u64(p1);
                const uint64x2_t a_h = vld1q_u64(p0 + 2), b_h = vld1q_u64(p1 + 2);
                const uint64x2_t c0 = vuzp1q_u64(a_l, b_l), c1 = vuzp2q_u64(a_l, b_l);
                const uint64x2_t c2 = vuzp1q_u64(a_h, b_h), c3 = vuzp2q_u64(a_h, b_h);
                const uint64x2_t n0 = neon_min_u64(vaddq_u64(r0, c0), vaddq_u64(r1, c2));
                const uint64x2_t n1 = neon_min_u64(vaddq_u64(r0, c1), vaddq_u64(r1, c3));
                r0 = n0; r1 = n1;
            }
            vst1q_u64(out_answers + b, neon_min_u64(r0, r1));
        }
    } else if (kernel_kind == 3) {
        for (; b + 1 < batch_size; b += 2) {
            uint64x2_t r0 = vdupq_n_u64(0ULL), r1 = vdupq_n_u64(0ULL), r2 = vdupq_n_u64(0ULL);
            const uint64_t* p0 = batch_panels + static_cast<size_t>(b) * route_len * 9;
            const uint64_t* p1 = batch_panels + static_cast<size_t>(b + 1) * route_len * 9;
            for (int32_t t = 0; t < route_len; ++t, p0 += 9, p1 += 9) {
                auto load_ch = [&](int c) -> uint64x2_t {
                    uint64_t tmp[2] = {p0[c], p1[c]};
                    return vld1q_u64(tmp);
                };
                const uint64x2_t n0 = neon_min_u64(neon_max_u64(r0, load_ch(0)), neon_min_u64(neon_max_u64(r1, load_ch(3)), neon_max_u64(r2, load_ch(6))));
                const uint64x2_t n1 = neon_min_u64(neon_max_u64(r0, load_ch(1)), neon_min_u64(neon_max_u64(r1, load_ch(4)), neon_max_u64(r2, load_ch(7))));
                const uint64x2_t n2 = neon_min_u64(neon_max_u64(r0, load_ch(2)), neon_min_u64(neon_max_u64(r1, load_ch(5)), neon_max_u64(r2, load_ch(8))));
                r0 = n0; r1 = n1; r2 = n2;
            }
            vst1q_u64(out_answers + b, neon_min_u64(r0, neon_min_u64(r1, r2)));
        }
    } else if (kernel_kind == 4) {
        for (; b + 1 < batch_size; b += 2) {
            uint64x2_t r0 = vdupq_n_u64(cap), r1 = vdupq_n_u64(0ULL), r2 = vdupq_n_u64(0ULL);
            const uint64_t* p0 = batch_panels + static_cast<size_t>(b) * route_len * 9;
            const uint64_t* p1 = batch_panels + static_cast<size_t>(b + 1) * route_len * 9;
            for (int32_t t = 0; t < route_len; ++t, p0 += 9, p1 += 9) {
                auto load_ch = [&](int c) -> uint64x2_t {
                    uint64_t tmp[2] = {p0[c], p1[c]};
                    return vld1q_u64(tmp);
                };
                const uint64x2_t n0 = neon_max_u64(neon_min_u64(r0, load_ch(0)), neon_max_u64(neon_min_u64(r1, load_ch(3)), neon_min_u64(r2, load_ch(6))));
                const uint64x2_t n1 = neon_max_u64(neon_min_u64(r0, load_ch(1)), neon_max_u64(neon_min_u64(r1, load_ch(4)), neon_min_u64(r2, load_ch(7))));
                const uint64x2_t n2 = neon_max_u64(neon_min_u64(r0, load_ch(2)), neon_max_u64(neon_min_u64(r1, load_ch(5)), neon_min_u64(r2, load_ch(8))));
                r0 = n0; r1 = n1; r2 = n2;
            }
            vst1q_u64(out_answers + b, r2);
        }
    }
    if (b < batch_size) {
        return eval_specialized_scalar_cpp(
            spec, kernel_kind,
            batch_panels + static_cast<size_t>(b) * route_len * spec->num_channels,
            batch_size - b, route_len, cap, 0, out_answers + b
        );
    }
    return 0;
#else
    return eval_specialized_scalar_cpp(spec, kernel_kind, batch_panels, batch_size, route_len, cap, 0, out_answers);
#endif
}

// 4. IR-Bound SPECIALIZED ARM64 NEON `uint32x4_t` 4-Lane Fast Paths (requires proven 32-bit range!):
int32_t eval_specialized_neon_u32x4_cpp(
    const S04ProgramSpec* spec,
    int32_t kernel_kind,
    const uint64_t* batch_panels,
    int32_t batch_size,
    int32_t route_len,
    uint64_t cap,
    int32_t enforce_cap_range,
    uint64_t* out_answers
) noexcept {
    if (batch_size < 0 || route_len < 0 || !batch_panels || !out_answers) return -20;
    const int32_t m_rc = verify_spec_matches_specialized_kernel(spec, kernel_kind);
    if (m_rc != 0) return m_rc;
    const int32_t b_rc = verify_panel_cap_bounds(batch_panels, batch_size, route_len, spec->num_channels, cap, enforce_cap_range);
    if (b_rc != 0) return b_rc;
    // Refuse `u32x4` narrowing whenever arithmetic range is NOT proved <= UINT32_MAX (`rc = -33`!):
    if (!enforce_cap_range || cap > std::numeric_limits<uint32_t>::max()) return -33;
    if (kernel_kind == 2 && route_len > 0 && cap > (std::numeric_limits<uint32_t>::max() / static_cast<uint64_t>(route_len))) {
        return -33;
    }

#if S04_HAS_ARM_NEON
    int32_t b = 0;
    const int32_t n_ch = spec->num_channels;
    for (; b + 3 < batch_size; b += 4) {
        const uint64_t* p0 = batch_panels + static_cast<size_t>(b) * route_len * n_ch;
        const uint64_t* p1 = batch_panels + static_cast<size_t>(b + 1) * route_len * n_ch;
        const uint64_t* p2 = batch_panels + static_cast<size_t>(b + 2) * route_len * n_ch;
        const uint64_t* p3 = batch_panels + static_cast<size_t>(b + 3) * route_len * n_ch;
        auto load4 = [&](int c, int32_t off) -> uint32x4_t {
            uint32_t tmp[4] = {
                static_cast<uint32_t>(p0[off + c]),
                static_cast<uint32_t>(p1[off + c]),
                static_cast<uint32_t>(p2[off + c]),
                static_cast<uint32_t>(p3[off + c])
            };
            return vld1q_u32(tmp);
        };
        uint32_t ans4[4] = {0, 0, 0, 0};
        if (kernel_kind == 0) {
            uint32x4_t r0 = vdupq_n_u32(0), r1 = vdupq_n_u32(0);
            for (int32_t t = 0; t < route_len; ++t) {
                const int32_t off = t * 4;
                const uint32x4_t n0 = vminq_u32(vmaxq_u32(r0, load4(0, off)), vmaxq_u32(r1, load4(2, off)));
                const uint32x4_t n1 = vminq_u32(vmaxq_u32(r0, load4(1, off)), vmaxq_u32(r1, load4(3, off)));
                r0 = n0; r1 = n1;
            }
            vst1q_u32(ans4, vminq_u32(r0, r1));
        } else if (kernel_kind == 1) {
            const uint32_t cap32 = static_cast<uint32_t>(cap);
            uint32x4_t r0 = vdupq_n_u32(cap32), r1 = vdupq_n_u32(cap32);
            for (int32_t t = 0; t < route_len; ++t) {
                const int32_t off = t * 4;
                const uint32x4_t n0 = vmaxq_u32(vminq_u32(r0, load4(0, off)), vminq_u32(r1, load4(2, off)));
                const uint32x4_t n1 = vmaxq_u32(vminq_u32(r0, load4(1, off)), vminq_u32(r1, load4(3, off)));
                r0 = n0; r1 = n1;
            }
            vst1q_u32(ans4, vmaxq_u32(r0, r1));
        } else if (kernel_kind == 2) {
            uint32x4_t r0 = vdupq_n_u32(0), r1 = vdupq_n_u32(0);
            for (int32_t t = 0; t < route_len; ++t) {
                const int32_t off = t * 4;
                const uint32x4_t n0 = vminq_u32(vaddq_u32(r0, load4(0, off)), vaddq_u32(r1, load4(2, off)));
                const uint32x4_t n1 = vminq_u32(vaddq_u32(r0, load4(1, off)), vaddq_u32(r1, load4(3, off)));
                r0 = n0; r1 = n1;
            }
            vst1q_u32(ans4, vminq_u32(r0, r1));
        } else if (kernel_kind == 3) {
            uint32x4_t r0 = vdupq_n_u32(0), r1 = vdupq_n_u32(0), r2 = vdupq_n_u32(0);
            for (int32_t t = 0; t < route_len; ++t) {
                const int32_t off = t * 9;
                const uint32x4_t n0 = vminq_u32(vmaxq_u32(r0, load4(0, off)), vminq_u32(vmaxq_u32(r1, load4(3, off)), vmaxq_u32(r2, load4(6, off))));
                const uint32x4_t n1 = vminq_u32(vmaxq_u32(r0, load4(1, off)), vminq_u32(vmaxq_u32(r1, load4(4, off)), vmaxq_u32(r2, load4(7, off))));
                const uint32x4_t n2 = vminq_u32(vmaxq_u32(r0, load4(2, off)), vminq_u32(vmaxq_u32(r1, load4(5, off)), vmaxq_u32(r2, load4(8, off))));
                r0 = n0; r1 = n1; r2 = n2;
            }
            vst1q_u32(ans4, vminq_u32(r0, vminq_u32(r1, r2)));
        } else {
            const uint32_t cap32 = static_cast<uint32_t>(cap);
            uint32x4_t r0 = vdupq_n_u32(cap32), r1 = vdupq_n_u32(0), r2 = vdupq_n_u32(0);
            for (int32_t t = 0; t < route_len; ++t) {
                const int32_t off = t * 9;
                const uint32x4_t n0 = vmaxq_u32(vminq_u32(r0, load4(0, off)), vmaxq_u32(vminq_u32(r1, load4(3, off)), vminq_u32(r2, load4(6, off))));
                const uint32x4_t n1 = vmaxq_u32(vminq_u32(r0, load4(1, off)), vmaxq_u32(vminq_u32(r1, load4(4, off)), vminq_u32(r2, load4(7, off))));
                const uint32x4_t n2 = vmaxq_u32(vminq_u32(r0, load4(2, off)), vmaxq_u32(vminq_u32(r1, load4(5, off)), vminq_u32(r2, load4(8, off))));
                r0 = n0; r1 = n1; r2 = n2;
            }
            vst1q_u32(ans4, r2);
        }
        for (int lane = 0; lane < 4; ++lane) out_answers[b + lane] = static_cast<uint64_t>(ans4[lane]);
    }
    if (b < batch_size) {
        return eval_specialized_scalar_cpp(
            spec, kernel_kind,
            batch_panels + static_cast<size_t>(b) * route_len * n_ch,
            batch_size - b, route_len, cap, 0, out_answers + b
        );
    }
    return 0;
#else
    return eval_specialized_scalar_cpp(spec, kernel_kind, batch_panels, batch_size, route_len, cap, 0, out_answers);
#endif
}

// 5. Generic ARM64 NEON `uint64x2_t` DAG Interpreter:
int32_t eval_ir_neon_u64x2_batch(
    const S04ProgramSpec* spec,
    const uint64_t* batch_panels,
    int32_t batch_size,
    int32_t route_len,
    uint64_t cap,
    int32_t enforce_cap_range,
    uint64_t* out_answers
) noexcept {
    const int32_t v_rc = validate_ir_spec(spec);
    if (v_rc != 0) return v_rc;
    if (batch_size < 0 || route_len < 0 || !batch_panels || !out_answers) return -20;
    const int32_t b_rc = verify_panel_cap_bounds(batch_panels, batch_size, route_len, spec->num_channels, cap, enforce_cap_range);
    if (b_rc != 0) return b_rc;
#if S04_HAS_ARM_NEON
    for (int i = 0; i < spec->num_nodes; ++i) {
        if (spec->node_ops[i] == OP_ADD && route_len > 0 && cap > (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(route_len))) {
            return eval_ir_strict_scalar_novec(spec, batch_panels, batch_size, route_len, cap, 0, out_answers);
        }
    }
    const int32_t n_regs = spec->num_regs;
    const int32_t n_ch   = spec->num_channels;
    const int32_t n_nod  = spec->num_nodes;
    const uint64x2_t v_zero = vdupq_n_u64(0ULL);
    const uint64x2_t v_one  = vdupq_n_u64(1ULL);
    const uint64x2_t v_cap  = vdupq_n_u64(cap);

    int32_t b = 0;
    for (; b + 1 < batch_size; b += 2) {
        uint64x2_t regs[4] = {v_zero, v_zero, v_zero, v_zero};
        for (int32_t r = 0; r < n_regs; ++r) {
            regs[r] = vdupq_n_u64(resolve_init(spec->init_codes[r], cap));
        }
        const uint64_t* r0_ptr = batch_panels + static_cast<size_t>(b) * route_len * n_ch;
        const uint64_t* r1_ptr = batch_panels + static_cast<size_t>(b + 1) * route_len * n_ch;

        for (int32_t t = 0; t < route_len; ++t) {
            const uint64_t* p0 = r0_ptr + static_cast<size_t>(t) * n_ch;
            const uint64_t* p1 = r1_ptr + static_cast<size_t>(t) * n_ch;
            uint64x2_t vals[64];
            for (int32_t i = 0; i < n_nod; ++i) {
                const int32_t op = spec->node_ops[i];
                const int32_t a0 = spec->node_arg0[i];
                const int32_t a1 = spec->node_arg1[i];
                switch (op) {
                    case OP_CONST_ZERO: vals[i] = v_zero; break;
                    case OP_CONST_ONE:  vals[i] = v_one; break;
                    case OP_CONST_CAP:  vals[i] = v_cap; break;
                    case OP_REG:        vals[i] = regs[a0]; break;
                    case OP_CHAN: {
                        uint64_t pair_c[2] = {p0[a0], p1[a0]};
                        vals[i] = vld1q_u64(pair_c);
                        break;
                    }
                    case OP_ADD: vals[i] = vaddq_u64(vals[a0], vals[a1]); break;
                    case OP_XOR: vals[i] = veorq_u64(vals[a0], vals[a1]); break;
                    case OP_AND: vals[i] = vandq_u64(vals[a0], vals[a1]); break;
                    case OP_OR:  vals[i] = vorrq_u64(vals[a0], vals[a1]); break;
                    case OP_GAP: {
                        uint64x2_t gt = vcgtq_u64(vals[a0], vals[a1]);
                        vals[i] = vbslq_u64(gt, vsubq_u64(vals[a0], vals[a1]), vsubq_u64(vals[a1], vals[a0]));
                        break;
                    }
                    case OP_LO: vals[i] = neon_min_u64(vals[a0], vals[a1]); break;
                    case OP_HI: vals[i] = neon_max_u64(vals[a0], vals[a1]); break;
                    default: return -8;
                }
            }
            for (int32_t r = 0; r < n_regs; ++r) {
                regs[r] = vals[spec->next_reg_nodes[r]];
            }
        }
        uint64_t lane0[4] = {0, 0, 0, 0};
        uint64_t lane1[4] = {0, 0, 0, 0};
        for (int32_t r = 0; r < n_regs; ++r) {
            uint64_t tmp[2];
            vst1q_u64(tmp, regs[r]);
            lane0[r] = tmp[0];
            lane1[r] = tmp[1];
        }
        out_answers[b]     = compute_readout(*spec, lane0);
        out_answers[b + 1] = compute_readout(*spec, lane1);
    }
    if (b < batch_size) {
        return eval_ir_strict_scalar_novec(
            spec,
            batch_panels + static_cast<size_t>(b) * route_len * n_ch,
            batch_size - b,
            route_len,
            cap,
            0,
            out_answers + b
        );
    }
    return 0;
#else
    return eval_ir_strict_scalar_novec(spec, batch_panels, batch_size, route_len, cap, 0, out_answers);
#endif
}

} // extern "C"
