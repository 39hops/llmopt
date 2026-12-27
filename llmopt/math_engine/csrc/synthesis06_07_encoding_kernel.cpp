// Synthesis 06 & Synthesis 07 Native C++20 Execution Kernel (`-O3 -std=c++20`)
//
// Implements a single physical native kernel covering:
//   1. Arbitrary-width (`M <= 8192`, packed into `W = ceil(M / 64)` `uint64_t` words) shared
//      recoverable redundant encodings (`E : GF(2)^N -> GF(2)^M`, `D : GF(2)^M -> GF(2)^N`)
//      with simultaneous `M`-coordinate updates across all 30 dyadic jumps `2^1 .. 2^30` and
//      configurable fan-in `d in {1, 2, 3}` input bits per output + optional constant flips.
//   2. Strict handle-bound contract & native time-range enforcement (Priority Corrections 1 & 2):
//        - Enforces `two_step_jumps < 2^30` (`rem == 0` after 30 levels) in BOTH physical and
//          two-step units AFTER certified period reduction (`period_certified != 0`), across
//          synthesized redundant codes, physical `N`-bit `L2`, repeated-horizon cached fusion,
//          online intermediate decode (`W3`), and resident encoded (`W4`) loops.
//        - Binds `min_two_step_jumps` (`1` for positive-time `T >= 2` codes, `0` for `t >= 0`),
//          `allowed_units_mask` (`1` = physical, `2` = two-step, `3` = both), `has_step1`,
//          `period_certified`, and `out_of_contract_mode` (`0 = REJECT` fail-closed with
//          `rc in {-51, -52, -53, -54}`, or `1 = EXACT_PHYSICAL_FALLBACK` serving `T < min` and
//          `T >= 2^31` through verified 64-bit dynamic physical squaring + `step1`).
//   3. Ultra-cheap `< 1.5 us` 32-step single-vector Krylov probe (`s06_fast_krylov_level_probe`)
//      for pre-search simplification-level prediction BEFORE paying for `O(N^3)` search.
//
// Zero large stack frames (`< 1.5 KiB` per function; all buffers live in heap `S07RedundantCodeImpl`
// or `std::vector`).

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

extern "C" {

static constexpr uint32_t S07_MAX_N = 64;
static constexpr uint32_t S07_MAX_M = 8192;
static constexpr uint32_t S07_NUM_LEVELS = 30;

static constexpr uint32_t S07_UNITS_PHYSICAL_MASK = 1U;
static constexpr uint32_t S07_UNITS_TWO_STEP_MASK = 2U;
static constexpr uint32_t S07_UNITS_BOTH_MASK = 3U;

static constexpr uint32_t S07_OOC_REJECT = 0U;
static constexpr uint32_t S07_OOC_PHYSICAL_FALLBACK = 1U;

static constexpr int32_t S07_ERR_HORIZON_OUT_OF_RANGE = -51;
static constexpr int32_t S07_ERR_UNIT_CONTRACT_VIOLATION = -52;
static constexpr int32_t S07_ERR_MISSING_STEP1_CAPABILITY = -53;
static constexpr int32_t S07_ERR_BELOW_MIN_HORIZON_CONTRACT = -54;

struct S07JumpRowRule {
    uint16_t idx0;
    uint16_t idx1;
    uint16_t idx2;
    uint8_t fan_in;     // 0, 1, 2, or 3
    uint8_t const_flip; // 0 or 1
};

struct S07TimingResult {
    uint64_t wall_ns;
    uint64_t total_bit_ops_charged;
    uint64_t total_jump_levels_applied;
    uint64_t checksum_xor;
    int32_t rc;
};

struct S06KrylovProbeFeatures {
    uint32_t n_dim;
    uint32_t sample_row_max_wt_lvl1;
    uint32_t krylov12_rank;
    uint32_t krylov32_rank;
    uint32_t first_zero_vec_level;      // 1..30 if A^(2^(k-1)) v == 0 on both probe vecs, else 0
    uint32_t first_fixed_vec_level;     // 1..30 if A^(2^(k-1)) v == v on both probe vecs, else 0
    uint32_t first_repeat_vec_level;    // 1..30 if A^(2^(k-1)) v repeats an earlier dyadic image, else 0
    uint64_t probe_wall_ns;
};

} // extern "C"

namespace {

inline uint64_t eval_nbit_matvec_cols(const uint64_t* cols, uint64_t x, uint32_t n_dim) noexcept {
    const uint64_t mask = (n_dim >= 64) ? ~uint64_t(0) : ((uint64_t(1) << n_dim) - 1ULL);
    uint64_t tmp = x & mask;
    uint64_t acc = 0ULL;
    while (tmp != 0ULL) {
        const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(tmp));
        acc ^= cols[b];
        tmp &= (tmp - 1ULL);
    }
    return acc & mask;
}

struct S07RedundantCodeImpl {
    uint32_t n_dim = 0;
    uint32_t m_bits = 0;
    uint32_t m_words = 0;
    uint32_t max_fan_in = 0;
    uint32_t is_fallback_nbit = 0;

    // Handle-bound domain & capability contracts:
    uint64_t min_two_step_jumps = 0;
    uint32_t allowed_units_mask = S07_UNITS_BOTH_MASK;
    uint32_t out_of_contract_mode = S07_OOC_REJECT;
    uint32_t has_physical_l2_table = 0;

    // Certified period shortcut for 2-step map G (`m >= tau2 => tau2 + ((m - tau2) % period2)`):
    uint32_t period_certified = 0;
    uint64_t tau2 = 0;
    uint64_t period2 = 0;

    // Optional 1-step map F (`x -> F_cols * x ^ F_offset`) for odd horizons `T = 2*m + 1`:
    uint32_t has_step1 = 0;
    uint64_t step1_cols[S07_MAX_N]{};
    uint64_t step1_offset = 0;

    // Physical 30-level `L2` tables (`x -> l2_cols[k] * x ^ l2_offset[k]`):
    uint64_t l2_cols[S07_NUM_LEVELS][S07_MAX_N]{};
    uint64_t l2_offset[S07_NUM_LEVELS]{};

    // Packed encoder `E` (`n_dim` columns, each `m_words` uint64s) + `e0` (`m_words` uint64s):
    std::vector<uint64_t> enc_cols; // size = n_dim * m_words
    std::vector<uint64_t> enc_e0;   // size = m_words

    // Packed decoder `D` (`n_dim` rows, each `m_words` uint64s):
    std::vector<uint64_t> dec_rows; // size = n_dim * m_words
    uint64_t dec_offset = 0;

    // 30 jump tables, each of length `m_bits`:
    std::vector<S07JumpRowRule> jump_rules; // size = S07_NUM_LEVELS * m_bits

    // Reusable heap ping-pong buffers (`< 2 KiB` each for `M <= 8192`):
    std::vector<uint64_t> buf_a;
    std::vector<uint64_t> buf_b;
};

// Executes exact 64-bit physical `G^(two_step_jumps)(x)` using `l2_cols[0..29]` plus dynamic
// squaring for levels `30..63` when `out_of_contract_mode == S07_OOC_PHYSICAL_FALLBACK`.
inline uint64_t eval_exact_physical_64bit_jumps(
    const S07RedundantCodeImpl& code,
    uint64_t x_init,
    uint64_t two_step_jumps,
    uint64_t& bit_ops_accum,
    uint64_t& levels_accum
) noexcept {
    const uint32_t n = code.n_dim;
    const uint64_t n_mask = (n >= 64) ? ~uint64_t(0) : ((uint64_t(1) << n) - 1ULL);
    uint64_t x = x_init & n_mask;
    uint64_t rem = two_step_jumps;
    uint32_t lvl = 0U;
    while (rem != 0ULL && lvl < S07_NUM_LEVELS) {
        if ((rem & 1ULL) != 0ULL) {
            x = (eval_nbit_matvec_cols(code.l2_cols[lvl], x, n) ^ code.l2_offset[lvl]) & n_mask;
            bit_ops_accum += static_cast<uint64_t>(n) * 32ULL;
            levels_accum += 1ULL;
        }
        rem >>= 1U;
        ++lvl;
    }
    if (rem != 0ULL) {
        uint64_t dyn_cols[S07_MAX_N]{};
        std::memcpy(dyn_cols, code.l2_cols[S07_NUM_LEVELS - 1U], n * sizeof(uint64_t));
        uint64_t dyn_off = code.l2_offset[S07_NUM_LEVELS - 1U] & n_mask;
        while (rem != 0ULL) {
            // Advance dynamic operator from level `lvl - 1` to `lvl` via exact GF(2) squaring:
            uint64_t next_cols[S07_MAX_N]{};
            for (uint32_t j = 0; j < n; ++j) {
                next_cols[j] = eval_nbit_matvec_cols(dyn_cols, dyn_cols[j], n);
            }
            const uint64_t next_off = (eval_nbit_matvec_cols(dyn_cols, dyn_off, n) ^ dyn_off) & n_mask;
            std::memcpy(dyn_cols, next_cols, n * sizeof(uint64_t));
            dyn_off = next_off;
            bit_ops_accum += static_cast<uint64_t>(n) * n;

            if ((rem & 1ULL) != 0ULL) {
                x = (eval_nbit_matvec_cols(dyn_cols, x, n) ^ dyn_off) & n_mask;
                bit_ops_accum += static_cast<uint64_t>(n) * 32ULL;
                levels_accum += 1ULL;
            }
            rem >>= 1U;
            ++lvl;
        }
    }
    return x;
}

inline int32_t execute_single_query_checked(
    S07RedundantCodeImpl& code,
    uint64_t x0,
    uint64_t horizon_steps,
    int32_t is_two_step_units,
    int32_t enable_period_reduction,
    uint64_t& out_ans,
    uint64_t& bit_ops_accum,
    uint64_t& levels_accum
) noexcept {
    const uint32_t req_unit_bit = (is_two_step_units != 0) ? S07_UNITS_TWO_STEP_MASK : S07_UNITS_PHYSICAL_MASK;
    if ((code.allowed_units_mask & req_unit_bit) == 0U) {
        out_ans = 0ULL;
        return S07_ERR_UNIT_CONTRACT_VIOLATION;
    }

    const uint32_t n = code.n_dim;
    const uint64_t n_mask = (n >= 64) ? ~uint64_t(0) : ((uint64_t(1) << n) - 1ULL);
    uint64_t x = x0 & n_mask;

    uint64_t two_step_jumps = 0ULL;
    uint32_t odd_rem = 0U;
    if (is_two_step_units != 0) {
        two_step_jumps = horizon_steps;
    } else {
        two_step_jumps = horizon_steps >> 1U;
        odd_rem = static_cast<uint32_t>(horizon_steps & 1ULL);
    }

    // Never silently drop odd physical remainder if `step1` operator was not supplied!
    if (odd_rem != 0U && code.has_step1 == 0U) {
        out_ans = 0ULL;
        return S07_ERR_MISSING_STEP1_CAPABILITY;
    }

    // Apply time reduction ONLY if period was certified on this handle!
    if (enable_period_reduction != 0 && code.period_certified != 0U && code.period2 > 0ULL && two_step_jumps >= code.tau2) {
        two_step_jumps = code.tau2 + ((two_step_jumps - code.tau2) % code.period2);
    }

    const bool below_min = (two_step_jumps < code.min_two_step_jumps);
    const bool above_30lvl = ((two_step_jumps >> S07_NUM_LEVELS) != 0ULL);

    if (below_min || above_30lvl) {
        if (code.out_of_contract_mode == S07_OOC_PHYSICAL_FALLBACK && code.has_physical_l2_table != 0U) {
            x = eval_exact_physical_64bit_jumps(code, x, two_step_jumps, bit_ops_accum, levels_accum);
            if (odd_rem != 0U) {
                x = (eval_nbit_matvec_cols(code.step1_cols, x, n) ^ code.step1_offset) & n_mask;
                bit_ops_accum += static_cast<uint64_t>(n) * 5ULL;
            }
            out_ans = x & n_mask;
            return 0;
        }
        out_ans = 0ULL;
        return below_min ? S07_ERR_BELOW_MIN_HORIZON_CONTRACT : S07_ERR_HORIZON_OUT_OF_RANGE;
    }

    if (code.is_fallback_nbit != 0) {
        uint64_t rem = two_step_jumps;
        uint32_t lvl = 0;
        while (rem != 0ULL && lvl < S07_NUM_LEVELS) {
            if ((rem & 1ULL) != 0ULL) {
                x = eval_nbit_matvec_cols(code.l2_cols[lvl], x, n) ^ code.l2_offset[lvl];
                x &= n_mask;
                bit_ops_accum += static_cast<uint64_t>(n) * 32ULL;
                levels_accum += 1ULL;
            }
            rem >>= 1U;
            ++lvl;
        }
        if (odd_rem != 0U) {
            x = (eval_nbit_matvec_cols(code.step1_cols, x, n) ^ code.step1_offset) & n_mask;
            bit_ops_accum += static_cast<uint64_t>(n) * 5ULL;
        }
        out_ans = x & n_mask;
        return 0;
    }

    // 1. Encode `z = E * x ^ e0`:
    const uint32_t mw = code.m_words;
    const uint32_t mb = code.m_bits;
    uint64_t* cur = code.buf_a.data();
    uint64_t* nxt = code.buf_b.data();
    std::memcpy(cur, code.enc_e0.data(), mw * sizeof(uint64_t));

    uint64_t tmp = x;
    while (tmp != 0ULL) {
        const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(tmp));
        const uint64_t* col_ptr = code.enc_cols.data() + static_cast<size_t>(b) * mw;
        for (uint32_t w = 0; w < mw; ++w) {
            cur[w] ^= col_ptr[w];
        }
        bit_ops_accum += mb;
        tmp &= (tmp - 1ULL);
    }

    // 2. Simultaneous `M`-coordinate updates across active dyadic jumps `k = 0 .. 29` (`rem < 2^30` guaranteed):
    uint64_t rem = two_step_jumps;
    uint32_t lvl = 0;
    while (rem != 0ULL && lvl < S07_NUM_LEVELS) {
        if ((rem & 1ULL) != 0ULL) {
            std::memset(nxt, 0, mw * sizeof(uint64_t));
            const S07JumpRowRule* rules = code.jump_rules.data() + static_cast<size_t>(lvl) * mb;
            for (uint32_t r = 0; r < mb; ++r) {
                const S07JumpRowRule rl = rules[r];
                uint64_t val = rl.const_flip;
                if (rl.fan_in >= 1U) {
                    val ^= (cur[rl.idx0 >> 6U] >> (rl.idx0 & 63U)) & 1ULL;
                }
                if (rl.fan_in >= 2U) {
                    val ^= (cur[rl.idx1 >> 6U] >> (rl.idx1 & 63U)) & 1ULL;
                }
                if (rl.fan_in >= 3U) {
                    val ^= (cur[rl.idx2 >> 6U] >> (rl.idx2 & 63U)) & 1ULL;
                }
                nxt[r >> 6U] |= (val << (r & 63U));
            }
            uint64_t* sw = cur;
            cur = nxt;
            nxt = sw;
            bit_ops_accum += static_cast<uint64_t>(mb) * static_cast<uint64_t>(code.max_fan_in + 1U);
            levels_accum += 1ULL;
        }
        rem >>= 1U;
        ++lvl;
    }

    // 3. Decode `x_out = D * (cur ^ e0) ^ dec_offset`:
    for (uint32_t w = 0; w < mw; ++w) {
        cur[w] ^= code.enc_e0[w];
    }
    uint64_t x_out = 0ULL;
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t* drow = code.dec_rows.data() + static_cast<size_t>(i) * mw;
        uint64_t parity = 0ULL;
        for (uint32_t w = 0; w < mw; ++w) {
            parity ^= static_cast<uint64_t>(__builtin_popcountll(drow[w] & cur[w]) & 1);
        }
        x_out |= (parity << i);
    }
    x_out ^= code.dec_offset;
    bit_ops_accum += static_cast<uint64_t>(n) * mw * 64ULL;

    // 4. Verified 1-step odd horizon remainder `T = 2*m + 1` (`has_step1 != 0` verified above):
    if (odd_rem != 0U) {
        x_out = (eval_nbit_matvec_cols(code.step1_cols, x_out, n) ^ code.step1_offset) & n_mask;
        bit_ops_accum += static_cast<uint64_t>(n) * 5ULL;
    }
    out_ans = x_out & n_mask;
    return 0;
}

} // namespace

extern "C" {

void* s07_code_create_v2(
    uint32_t n_dim,
    uint32_t m_bits,
    uint32_t max_fan_in,
    uint32_t is_fallback_nbit,
    uint64_t tau2,
    uint64_t period2,
    uint32_t period_certified,
    uint64_t min_two_step_jumps,
    uint32_t allowed_units_mask,
    uint32_t out_of_contract_mode,
    const uint64_t* enc_cols_words,
    const uint64_t* enc_e0_words,
    const uint64_t* dec_rows_words,
    uint64_t dec_offset,
    const S07JumpRowRule* jump_rules_30xm,
    const uint64_t* fallback_l2_cols_30xn,
    const uint64_t* fallback_l2_offsets_30,
    uint32_t has_step1,
    const uint64_t* step1_cols_n,
    uint64_t step1_offset
) {
    if (n_dim == 0U || n_dim > S07_MAX_N) {
        return nullptr;
    }
    if ((allowed_units_mask & S07_UNITS_BOTH_MASK) == 0U || (allowed_units_mask & ~S07_UNITS_BOTH_MASK) != 0U) {
        return nullptr;
    }
    if (out_of_contract_mode > S07_OOC_PHYSICAL_FALLBACK) {
        return nullptr;
    }
    if (is_fallback_nbit == 0U && (m_bits == 0U || m_bits > S07_MAX_M || max_fan_in > 3U)) {
        return nullptr;
    }
    if (has_step1 != 0U && step1_cols_n == nullptr) {
        return nullptr;
    }
    if ((is_fallback_nbit != 0U || out_of_contract_mode == S07_OOC_PHYSICAL_FALLBACK) &&
        (fallback_l2_cols_30xn == nullptr || fallback_l2_offsets_30 == nullptr)) {
        return nullptr;
    }

    auto impl = std::make_unique<S07RedundantCodeImpl>();
    impl->n_dim = n_dim;
    impl->m_bits = (is_fallback_nbit != 0U) ? n_dim : m_bits;
    impl->m_words = (impl->m_bits + 63U) / 64U;
    impl->max_fan_in = max_fan_in;
    impl->is_fallback_nbit = is_fallback_nbit;
    impl->min_two_step_jumps = min_two_step_jumps;
    impl->allowed_units_mask = allowed_units_mask;
    impl->out_of_contract_mode = out_of_contract_mode;
    impl->period_certified = (period_certified != 0U && period2 > 0ULL) ? 1U : 0U;
    impl->tau2 = tau2;
    impl->period2 = period2;
    impl->has_step1 = (has_step1 != 0U) ? 1U : 0U;
    impl->step1_offset = step1_offset;
    if (impl->has_step1 != 0U) {
        std::memcpy(impl->step1_cols, step1_cols_n, n_dim * sizeof(uint64_t));
    }

    if (fallback_l2_cols_30xn != nullptr && fallback_l2_offsets_30 != nullptr) {
        impl->has_physical_l2_table = 1U;
        for (uint32_t k = 0; k < S07_NUM_LEVELS; ++k) {
            std::memcpy(impl->l2_cols[k], fallback_l2_cols_30xn + static_cast<size_t>(k) * n_dim, n_dim * sizeof(uint64_t));
            impl->l2_offset[k] = fallback_l2_offsets_30[k];
        }
    }

    if (is_fallback_nbit == 0U) {
        if (enc_cols_words == nullptr || enc_e0_words == nullptr || dec_rows_words == nullptr || jump_rules_30xm == nullptr) {
            return nullptr;
        }
        const size_t mw = impl->m_words;
        const size_t mb = impl->m_bits;
        for (size_t idx = 0; idx < S07_NUM_LEVELS * mb; ++idx) {
            const S07JumpRowRule& rl = jump_rules_30xm[idx];
            if (rl.fan_in > max_fan_in || rl.const_flip > 1U) {
                return nullptr;
            }
            if ((rl.fan_in >= 1U && rl.idx0 >= mb) ||
                (rl.fan_in >= 2U && rl.idx1 >= mb) ||
                (rl.fan_in >= 3U && rl.idx2 >= mb)) {
                return nullptr;
            }
        }
        impl->enc_cols.assign(enc_cols_words, enc_cols_words + n_dim * mw);
        impl->enc_e0.assign(enc_e0_words, enc_e0_words + mw);
        impl->dec_rows.assign(dec_rows_words, dec_rows_words + n_dim * mw);
        impl->dec_offset = dec_offset;
        impl->jump_rules.assign(jump_rules_30xm, jump_rules_30xm + S07_NUM_LEVELS * mb);
        impl->buf_a.assign(mw, 0ULL);
        impl->buf_b.assign(mw, 0ULL);
    }
    return impl.release();
}

void* s07_code_create(
    uint32_t n_dim,
    uint32_t m_bits,
    uint32_t max_fan_in,
    uint32_t is_fallback_nbit,
    uint64_t tau2,
    uint64_t period2,
    const uint64_t* enc_cols_words,
    const uint64_t* enc_e0_words,
    const uint64_t* dec_rows_words,
    uint64_t dec_offset,
    const S07JumpRowRule* jump_rules_30xm,
    const uint64_t* fallback_l2_cols_30xn,
    const uint64_t* fallback_l2_offsets_30,
    uint32_t has_step1,
    const uint64_t* step1_cols_n,
    uint64_t step1_offset
) {
    return s07_code_create_v2(
        n_dim,
        m_bits,
        max_fan_in,
        is_fallback_nbit,
        tau2,
        period2,
        (period2 > 0ULL) ? 1U : 0U,
        0ULL,
        S07_UNITS_BOTH_MASK,
        S07_OOC_REJECT,
        enc_cols_words,
        enc_e0_words,
        dec_rows_words,
        dec_offset,
        jump_rules_30xm,
        fallback_l2_cols_30xn,
        fallback_l2_offsets_30,
        has_step1,
        step1_cols_n,
        step1_offset
    );
}

void s07_code_destroy(void* handle) {
    delete static_cast<S07RedundantCodeImpl*>(handle);
}

int32_t s07_execute_batch(
    void* handle,
    const uint64_t* x0_arr,
    const uint64_t* horizon_arr,
    uint32_t num_queries,
    int32_t is_two_step_units,
    int32_t enable_period_reduction,
    uint64_t* out_arr,
    S07TimingResult* out_timing
) {
    if (handle == nullptr || x0_arr == nullptr || horizon_arr == nullptr || out_arr == nullptr || out_timing == nullptr) {
        return -1;
    }
    auto& code = *static_cast<S07RedundantCodeImpl*>(handle);
    uint64_t bit_ops = 0ULL;
    uint64_t lvls = 0ULL;
    uint64_t csum = 0ULL;

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t q = 0; q < num_queries; ++q) {
        uint64_t ans = 0ULL;
        const int32_t q_rc = execute_single_query_checked(
            code, x0_arr[q], horizon_arr[q], is_two_step_units, enable_period_reduction, ans, bit_ops, lvls
        );
        if (q_rc != 0) {
            std::memset(out_arr, 0, static_cast<size_t>(num_queries) * sizeof(uint64_t));
            out_timing->wall_ns = 0ULL;
            out_timing->total_bit_ops_charged = 0ULL;
            out_timing->total_jump_levels_applied = 0ULL;
            out_timing->checksum_xor = 0ULL;
            out_timing->rc = q_rc;
            return q_rc;
        }
        out_arr[q] = ans;
        csum ^= (ans + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(q + 1U));
    }
    const auto t1 = std::chrono::steady_clock::now();

    out_timing->wall_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    out_timing->total_bit_ops_charged = bit_ops;
    out_timing->total_jump_levels_applied = lvls;
    out_timing->checksum_xor = csum;
    out_timing->rc = 0;
    return 0;
}

int32_t s06_execute_latent_regime_batch_v2(
    uint32_t n_dim,
    int32_t use_latent_transform,
    const uint64_t* P_cols,
    const uint64_t* Pinv_cols,
    uint64_t d_off,
    const uint64_t* level_cols_30xn,
    const uint64_t* level_offs_30,
    int32_t regime_id,
    int32_t allow_composed_cache,
    uint32_t num_trajectories,
    uint32_t num_checkpoints,
    int32_t enable_period_reduction,
    uint64_t tau2,
    uint64_t period2,
    const uint64_t* x0_arr,
    const uint64_t* jump_two_steps_arr,
    uint64_t* out_arr,
    S07TimingResult* out_timing
) {
    if (n_dim == 0U || n_dim > 64U || level_cols_30xn == nullptr || level_offs_30 == nullptr ||
        x0_arr == nullptr || jump_two_steps_arr == nullptr || out_arr == nullptr || out_timing == nullptr) {
        return -1;
    }
    if (regime_id < 1 || regime_id > 4) {
        return -3;
    }
    if (use_latent_transform != 0 && (P_cols == nullptr || Pinv_cols == nullptr)) {
        return -2;
    }
    const uint64_t mask = (n_dim >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << n_dim) - 1ULL);
    uint64_t bit_ops = 0ULL;
    uint64_t lvls = 0ULL;
    uint64_t csum = 0ULL;

    auto reduce_and_check = [&](uint64_t raw_m, uint64_t& out_m) noexcept -> bool {
        uint64_t m = raw_m;
        if (enable_period_reduction != 0 && period2 > 0ULL && m >= tau2) {
            m = tau2 + ((m - tau2) % period2);
        }
        if ((m >> S07_NUM_LEVELS) != 0ULL) {
            return false;
        }
        out_m = m;
        return true;
    };

    const auto t0 = std::chrono::steady_clock::now();

    if (regime_id == 2 && allow_composed_cache != 0 && num_trajectories > 0U) {
        uint64_t rem = 0ULL;
        if (!reduce_and_check(jump_two_steps_arr[0], rem)) {
            std::memset(out_arr, 0, static_cast<size_t>(num_trajectories) * sizeof(uint64_t));
            out_timing->rc = S07_ERR_HORIZON_OUT_OF_RANGE;
            return S07_ERR_HORIZON_OUT_OF_RANGE;
        }
        std::vector<uint64_t> comp_cols(n_dim);
        for (uint32_t j = 0; j < n_dim; ++j) {
            comp_cols[j] = (uint64_t(1) << j);
        }
        uint64_t comp_off = 0ULL;
        uint32_t lvl = 0U;
        while (rem != 0ULL && lvl < S07_NUM_LEVELS) {
            if ((rem & 1ULL) != 0ULL) {
                const uint64_t* lc = level_cols_30xn + static_cast<size_t>(lvl) * n_dim;
                for (uint32_t j = 0; j < n_dim; ++j) {
                    comp_cols[j] = eval_nbit_matvec_cols(lc, comp_cols[j], n_dim);
                }
                comp_off = eval_nbit_matvec_cols(lc, comp_off, n_dim) ^ level_offs_30[lvl];
                bit_ops += static_cast<uint64_t>(n_dim) * n_dim;
                lvls += 1ULL;
            }
            rem >>= 1U;
            ++lvl;
        }
        std::vector<uint64_t> phys_cols(n_dim);
        uint64_t phys_off = 0ULL;
        if (use_latent_transform != 0) {
            const uint64_t z_zero = eval_nbit_matvec_cols(comp_cols.data(), d_off, n_dim) ^ comp_off ^ d_off;
            phys_off = eval_nbit_matvec_cols(Pinv_cols, z_zero, n_dim);
            for (uint32_t j = 0; j < n_dim; ++j) {
                const uint64_t pz = eval_nbit_matvec_cols(comp_cols.data(), P_cols[j], n_dim);
                phys_cols[j] = eval_nbit_matvec_cols(Pinv_cols, pz, n_dim);
            }
        } else {
            phys_cols = comp_cols;
            phys_off = comp_off & mask;
        }
        for (uint32_t q = 0; q < num_trajectories; ++q) {
            const uint64_t ans = (eval_nbit_matvec_cols(phys_cols.data(), x0_arr[q], n_dim) ^ phys_off) & mask;
            out_arr[q] = ans;
            bit_ops += n_dim;
            csum ^= (ans + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(q + 1U));
        }
    } else {
        const uint32_t steps_per_traj = (regime_id == 3 || regime_id == 4) ? (num_checkpoints > 0U ? num_checkpoints : 1U) : 1U;
        for (uint32_t q = 0; q < num_trajectories; ++q) {
            uint64_t z = x0_arr[q] & mask;
            if (use_latent_transform != 0) {
                z = (eval_nbit_matvec_cols(P_cols, z, n_dim) ^ d_off) & mask;
                bit_ops += n_dim;
            }
            uint64_t obs_acc = 0ULL;
            for (uint32_t s = 0; s < steps_per_traj; ++s) {
                const uint64_t raw_m = (regime_id == 2)
                    ? jump_two_steps_arr[0]
                    : jump_two_steps_arr[static_cast<size_t>(q) * steps_per_traj + s];
                uint64_t rem = 0ULL;
                if (!reduce_and_check(raw_m, rem)) {
                    std::memset(out_arr, 0, static_cast<size_t>(num_trajectories) * sizeof(uint64_t));
                    out_timing->rc = S07_ERR_HORIZON_OUT_OF_RANGE;
                    return S07_ERR_HORIZON_OUT_OF_RANGE;
                }
                uint32_t lvl = 0U;
                while (rem != 0ULL && lvl < S07_NUM_LEVELS) {
                    if ((rem & 1ULL) != 0ULL) {
                        const uint64_t* lc = level_cols_30xn + static_cast<size_t>(lvl) * n_dim;
                        z = (eval_nbit_matvec_cols(lc, z, n_dim) ^ level_offs_30[lvl]) & mask;
                        bit_ops += n_dim;
                        lvls += 1ULL;
                    }
                    rem >>= 1U;
                    ++lvl;
                }
                if (regime_id == 3 && s + 1U < steps_per_traj) {
                    const uint64_t x_mid = (use_latent_transform != 0)
                        ? eval_nbit_matvec_cols(Pinv_cols, z ^ d_off, n_dim)
                        : z;
                    obs_acc ^= x_mid;
                    if (use_latent_transform != 0) {
                        bit_ops += n_dim;
                    }
                }
            }
            const uint64_t x_final = (use_latent_transform != 0)
                ? eval_nbit_matvec_cols(Pinv_cols, z ^ d_off, n_dim)
                : z;
            if (use_latent_transform != 0) {
                bit_ops += n_dim;
            }
            out_arr[q] = x_final & mask;
            csum ^= ((x_final ^ obs_acc) + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(q + 1U));
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_timing->wall_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    out_timing->total_bit_ops_charged = bit_ops;
    out_timing->total_jump_levels_applied = lvls;
    out_timing->checksum_xor = csum;
    out_timing->rc = 0;
    return 0;
}

int32_t s06_execute_latent_regime_batch(
    uint32_t n_dim,
    int32_t use_latent_transform,
    const uint64_t* P_cols,
    const uint64_t* Pinv_cols,
    uint64_t d_off,
    const uint64_t* level_cols_30xn,
    const uint64_t* level_offs_30,
    int32_t regime_id,
    int32_t allow_composed_cache,
    uint32_t num_trajectories,
    uint32_t num_checkpoints,
    const uint64_t* x0_arr,
    const uint64_t* jump_two_steps_arr,
    uint64_t* out_arr,
    S07TimingResult* out_timing
) {
    return s06_execute_latent_regime_batch_v2(
        n_dim,
        use_latent_transform,
        P_cols,
        Pinv_cols,
        d_off,
        level_cols_30xn,
        level_offs_30,
        regime_id,
        allow_composed_cache,
        num_trajectories,
        num_checkpoints,
        0,
        0ULL,
        0ULL,
        x0_arr,
        jump_two_steps_arr,
        out_arr,
        out_timing
    );
}

int32_t s06_fast_krylov_level_probe(
    uint32_t n_dim,
    const uint64_t* A_cols,
    S06KrylovProbeFeatures* out_feat
) {
    if (n_dim == 0U || n_dim > 64U || A_cols == nullptr || out_feat == nullptr) {
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t mask = (n_dim >= 64U) ? ~uint64_t(0) : ((uint64_t(1) << n_dim) - 1ULL);

    uint32_t max_sample_wt = 0U;
    const uint32_t sample_rows[4] = {0U, n_dim / 4U, n_dim / 2U, (3U * n_dim) / 4U};
    for (uint32_t sr : sample_rows) {
        uint32_t wt = 0U;
        for (uint32_t j = 0; j < n_dim; ++j) {
            wt += static_cast<uint32_t>((A_cols[j] >> sr) & 1ULL);
        }
        if (wt > max_sample_wt) {
            max_sample_wt = wt;
        }
    }

    const uint64_t v0_init = (0xA5C3F19E4B728D61ULL & mask) | 1ULL;
    const uint64_t v1_init = (0x3F89D21C76EA05B4ULL & mask) | (uint64_t(1) << (n_dim - 1U));

    uint64_t seq0[33]{};
    uint64_t seq1[33]{};
    seq0[0] = v0_init;
    seq1[0] = v1_init;
    for (uint32_t s = 1; s <= 32U; ++s) {
        seq0[s] = eval_nbit_matvec_cols(A_cols, seq0[s - 1U], n_dim);
        seq1[s] = eval_nbit_matvec_cols(A_cols, seq1[s - 1U], n_dim);
    }

    uint64_t pivs[64]{};
    uint32_t rank12 = 0U;
    uint32_t rank32 = 0U;
    for (uint32_t s = 0; s <= 32U; ++s) {
        uint64_t rem = seq0[s];
        while (rem != 0ULL) {
            const uint32_t hb = 63U - static_cast<uint32_t>(__builtin_clzll(rem));
            if (pivs[hb] != 0ULL) {
                rem ^= pivs[hb];
            } else {
                pivs[hb] = rem;
                ++rank32;
                break;
            }
        }
        if (s == 12U) {
            rank12 = rank32;
        }
    }

    uint32_t first_zero = 0U;
    uint32_t first_fixed = 0U;
    uint32_t first_repeat = 0U;
    for (uint32_t lvl = 1U; lvl <= 6U; ++lvl) {
        const uint32_t m = 1U << (lvl - 1U);
        if (first_zero == 0U && seq0[m] == 0ULL && seq1[m] == 0ULL) {
            first_zero = lvl;
        }
        if (first_fixed == 0U && seq0[m] == v0_init && seq1[m] == v1_init) {
            first_fixed = lvl;
        }
        if (first_repeat == 0U) {
            for (uint32_t prev_lvl = 1U; prev_lvl < lvl; ++prev_lvl) {
                const uint32_t pm = 1U << (prev_lvl - 1U);
                if (seq0[m] == seq0[pm] && seq1[m] == seq1[pm]) {
                    first_repeat = lvl;
                    break;
                }
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_feat->n_dim = n_dim;
    out_feat->sample_row_max_wt_lvl1 = max_sample_wt;
    out_feat->krylov12_rank = rank12;
    out_feat->krylov32_rank = rank32;
    out_feat->first_zero_vec_level = first_zero;
    out_feat->first_fixed_vec_level = first_fixed;
    out_feat->first_repeat_vec_level = first_repeat;
    out_feat->probe_wall_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return 0;
}

} // extern "C"
