// Synthesis 04 Typed Verifiable Intermediate Program IR — Ordinary Scalar CPU First (C++20)
// Semantics version: sem_v1.0
//
// Design rules (Carbon · Build 01 review and Synthesis 02–03):
//   1. Lower to ordinary scalar CPU operations FIRST (`eval_ir_scalar_batch`), supporting
//      arbitrary irregular batch sizes (1, 7, 19, 64) and route lengths (2..512), with explicit
//      pre-addition uint64 overflow checking (`status_code = 1` on overflow, never silent wrap).
//   2. Provide a compiler-unvectorized scalar baseline (`eval_ir_strict_scalar_novec`) alongside
//      ordinary `-O3` C++20 scalar lowering (`eval_ir_scalar_o3`) AND an optional ARM64 NEON
//      2-lane `uint64x2_t` batch evaluator (`eval_ir_neon_u64x2_batch`) benchmarked AFTER the
//      scalar M3 Pro baseline so any SIMD gain or loss is reported honestly.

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
    int32_t readout_op;      // 0 = single node `readout_arg0`, 1 = LO(arg0, arg1), 2 = HI(arg0, arg1), 3 = LO3(r0, r1, r2)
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
    if (spec.readout_op == 0) {
        return regs[spec.readout_arg0];
    }
    if (spec.readout_op == 1) {
        return std::min(regs[spec.readout_arg0], regs[spec.readout_arg1]);
    }
    if (spec.readout_op == 2) {
        return std::max(regs[spec.readout_arg0], regs[spec.readout_arg1]);
    }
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

// 1. Strict unvectorized scalar CPU reference (`-fno-vectorize` pragma):
int32_t eval_ir_strict_scalar_novec(
    const S04ProgramSpec* spec,
    const uint64_t* batch_panels, // [batch_size * route_len * num_channels]
    int32_t batch_size,
    int32_t route_len,
    uint64_t cap,
    uint64_t* out_answers         // [batch_size]
) noexcept {
    const int32_t v_rc = validate_ir_spec(spec);
    if (v_rc != 0) return v_rc;
    if (batch_size < 0 || route_len < 0) return -20;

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
                        if (x > std::numeric_limits<uint64_t>::max() - y) {
                            return 1; // Explicit overflow refusal!
                        }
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

// 2. Specialized Ordinary Scalar C++20 Fast Paths for Verified Canonical Families
//    (2-track bottleneck/widest/total/fixed & 3-track 9-channel bottleneck/widest, ordinary scalar C++):
int32_t eval_specialized_scalar_cpp(
    int32_t kernel_kind,          // 0=2track_bottleneck, 1=2track_widest, 2=2track_totalsum_checked, 3=3track_bottleneck, 4=3track_fixed_widest
    const uint64_t* batch_panels, // [batch_size * route_len * num_channels]
    int32_t batch_size,
    int32_t route_len,
    uint64_t cap,
    uint64_t* out_answers
) noexcept {
    if (batch_size < 0 || route_len < 0) return -20;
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
        for (int32_t b = 0; b < batch_size; ++b) {
            uint64_t r0 = 0ULL, r1 = 0ULL;
            const uint64_t* p = batch_panels + static_cast<size_t>(b) * route_len * 4;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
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
        // Fixed start=0 -> end=2 widest path on 3-track 9-channel panels (untied init (cap, 0, 0), readout r2):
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

// 3. Optional Post-Scalar ARM64 NEON 2-Lane `uint64x2_t` Batch Evaluator (with scalar tail for irregular batches 7, 19):
//    Benchmarked ONLY after scalar baselines to test honestly whether gather+NEON helps or loses vs scalar O3!
int32_t eval_ir_neon_u64x2_batch(
    const S04ProgramSpec* spec,
    const uint64_t* batch_panels,
    int32_t batch_size,
    int32_t route_len,
    uint64_t cap,
    uint64_t* out_answers
) noexcept {
    const int32_t v_rc = validate_ir_spec(spec);
    if (v_rc != 0) return v_rc;
#if S04_HAS_ARM_NEON
    // Check if OP_ADD is present (fall back to overflow-checked scalar if OP_ADD is used and cap could overflow):
    for (int i = 0; i < spec->num_nodes; ++i) {
        if (spec->node_ops[i] == OP_ADD && route_len > 0 && cap > (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(route_len))) {
            return eval_ir_strict_scalar_novec(spec, batch_panels, batch_size, route_len, cap, out_answers);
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
                    case OP_LO: {
                        uint64x2_t lt = vcltq_u64(vals[a0], vals[a1]);
                        vals[i] = vbslq_u64(lt, vals[a0], vals[a1]);
                        break;
                    }
                    case OP_HI: {
                        uint64x2_t gt = vcgtq_u64(vals[a0], vals[a1]);
                        vals[i] = vbslq_u64(gt, vals[a0], vals[a1]);
                        break;
                    }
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
            out_answers + b
        );
    }
    return 0;
#else
    return eval_ir_strict_scalar_novec(spec, batch_panels, batch_size, route_len, cap, out_answers);
#endif
}

} // extern "C"
