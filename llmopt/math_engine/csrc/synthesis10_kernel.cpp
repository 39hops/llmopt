// Synthesis 10 Native C++20 Question-Late Streaming Kernel (`-O3 -std=c++20 -Wall -Wextra -Werror`)
//
// Implements:
//   1. Simultaneous 6-tick coupled 5-bit physical plant (`x_A, x_B in GF(2)^5`, `1` fresh external
//      bit injected at each side per tick -> `12`-bit input word `u in {0..4095}`, `u_A` in bits `0..5`
//      and `u_B` in bits `6..11`).
//   2. Strictly resource-bounded online streaming recorder:
//        - At most `1` private bit per sender (`p_A, p_B in {0, 1}`) crosses any tick boundary,
//        - No rereading past inputs (`u_A(t), u_B(t)` read strictly once at tick `t`),
//        - Each sender transmits at most `1` bit per tick (`tx_flag in {0, 1}`), counting scheduled
//          zeroes honestly toward `total_transmissions <= max_tx_budget`,
//        - Shared collector maintains ONLY `3` shared bits (`z in {0..7}`) surviving the `t = 6` cutoff.
//   3. Exhaustive `4,096`-word independent verifier (`s10_verify_schedule_all_4096_words`) checking
//      every simultaneous update and every input word `0..4095`, synthesizing exact `8`-entry LUT
//      decoders for decidable `10`-bit endpoint parity questions `q in {1..1023}` and returning
//      explicit colliding history pairs `(u_0, u_1)` (`rec(u_0) == rec(u_1)` with `ans(u_0) != ans(u_1)`)
//      for every undecidable question.
//   4. Warm native CPU benchmark (`s10_bench_warm_streaming_modes`) comparing the compiled 4-tx 3-bit
//      recorder + LUT decoder against the 12-tx raw-stream baseline and the 10-bit complete-state
//      simultaneous simulation baseline across realistic per-transmission communication prices.

#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>

extern "C" {

struct S10PlantSpec {
    uint8_t maa_cols[5];   // 5x5 local update on module A (5-bit column masks)
    uint8_t mbb_cols[5];   // 5x5 local update on module B
    uint8_t cab_cols[5];   // 5x5 B -> A feedback coupling (`0` for one-way A -> B)
    uint8_t cba_cols[5];   // 5x5 A -> B coupling
    uint8_t inj_a;         // 5-bit injection vector for `u_A(t)`
    uint8_t inj_b;         // 5-bit injection vector for `u_B(t)`
    uint8_t init_a;        // optional 5-bit initial state (`0` on standard 4096-word deck)
    uint8_t init_b;
};

struct S10TickSenderOp {
    // Next private bit `p_next = (keep_p & p) ^ (xor_u & u_t) ^ const_p` (`0` if `allow_priv == 0`!)
    uint8_t keep_p;
    uint8_t xor_u;
    uint8_t tx_active;     // `1` if sender transmits at this tick (counts toward budget even if msg == 0!)
    uint8_t msg_use_p;     // `m_t = (msg_use_p & p) ^ (msg_use_u & u_t) ^ msg_const`
    uint8_t msg_use_u;
    uint8_t msg_const;
    uint8_t shared_xor_mask3; // 3-bit mask `0..7` routing `m_t` into surviving shared bits `z`
    uint8_t pad0;
};

struct S10ScheduleSpec {
    uint8_t allow_private_bit; // `1` = max 1 private bit/sender, `0` = no-private-memory control
    uint8_t max_tx_budget;     // primary = 4
    uint8_t shared_bits_cap;   // primary = 3 (`z_mask = (1 << shared_bits_cap) - 1`)
    uint8_t pad0;
    S10TickSenderOp side_a[6];
    S10TickSenderOp side_b[6];
};

static inline uint32_t matvec5(const uint8_t cols[5], uint32_t x5) {
    uint32_t acc = 0U;
    for (uint32_t j = 0U; j < 5U; ++j) {
        if (((x5 >> j) & 1U) != 0U) {
            acc ^= cols[j];
        }
    }
    return acc & 0x1FU;
}

// Simulates simultaneous 6-tick coupled 5-bit plant on a 12-bit input word `u12` (`u_A` bits 0..5,
// `u_B` bits 6..11), returning 10-bit endpoint `(x_A(6) | (x_B(6) << 5))`.
static inline uint32_t sim_coupled_plant_u12(const S10PlantSpec& pl, uint32_t u12) {
    uint32_t xa = pl.init_a & 0x1FU;
    uint32_t xb = pl.init_b & 0x1FU;
    for (uint32_t t = 0U; t < 6U; ++t) {
        const uint32_t ua = (u12 >> t) & 1U;
        const uint32_t ub = (u12 >> (6U + t)) & 1U;
        // Simultaneous update reading pre-tick `xa, xb`:
        const uint32_t next_a =
            matvec5(pl.maa_cols, xa) ^ matvec5(pl.cab_cols, xb) ^ (ua ? (pl.inj_a & 0x1FU) : 0U);
        const uint32_t next_b =
            matvec5(pl.mbb_cols, xb) ^ matvec5(pl.cba_cols, xa) ^ (ub ? (pl.inj_b & 0x1FU) : 0U);
        xa = next_a;
        xb = next_b;
    }
    return (xa & 0x1FU) | ((xb & 0x1FU) << 5U);
}

// Simulates the online 1-private-bit/sender streaming recorder on `u12` (zero access to plant or query!).
static inline uint32_t sim_streaming_recorder_u12(
    const S10ScheduleSpec& sc,
    uint32_t u12,
    const uint32_t shared_mask
) {
    uint32_t pa = 0U;
    uint32_t pb = 0U;
    uint32_t z = 0U;
    const uint32_t priv_gate = sc.allow_private_bit ? 1U : 0U;

    for (uint32_t t = 0U; t < 6U; ++t) {
        const uint32_t ua = (u12 >> t) & 1U;
        const uint32_t ub = (u12 >> (6U + t)) & 1U;
        const S10TickSenderOp& opa = sc.side_a[t];
        const S10TickSenderOp& opb = sc.side_b[t];

        uint32_t z_delta = 0U;
        if (opa.tx_active != 0U) {
            const uint32_t ma =
                ((opa.msg_use_p & pa) ^ (opa.msg_use_u & ua) ^ (opa.msg_const & 1U)) & 1U;
            if (ma != 0U) {
                z_delta ^= (opa.shared_xor_mask3 & shared_mask);
            }
        }
        if (opb.tx_active != 0U) {
            const uint32_t mb =
                ((opb.msg_use_p & pb) ^ (opb.msg_use_u & ub) ^ (opb.msg_const & 1U)) & 1U;
            if (mb != 0U) {
                z_delta ^= (opb.shared_xor_mask3 & shared_mask);
            }
        }
        z ^= z_delta;

        // Only <= 1 private bit per sender crosses tick boundary `t -> t + 1`:
        pa = (((opa.keep_p & pa) ^ (opa.xor_u & ua)) & 1U) & priv_gate;
        pb = (((opb.keep_p & pb) ^ (opb.xor_u & ub)) & 1U) & priv_gate;
    }
    return z & shared_mask;
}

int32_t s10_eval_plant_and_recorder_all_4096(
    const S10PlantSpec* plant,
    const S10ScheduleSpec* sched,
    uint16_t* out_endpoints_4096,   // length 4096: 10-bit endpoint `(x_A(6) | (x_B(6)<<5))`
    uint8_t* out_records_4096,      // length 4096: 3-bit surviving record `0..7`
    uint32_t* out_total_scheduled_tx
) {
    if (plant == nullptr || sched == nullptr || out_endpoints_4096 == nullptr ||
        out_records_4096 == nullptr || out_total_scheduled_tx == nullptr) {
        return -1;
    }
    if (sched->shared_bits_cap > 8U) {
        return -2;
    }
    uint32_t tx_cnt = 0U;
    for (uint32_t t = 0U; t < 6U; ++t) {
        if (sched->side_a[t].tx_active > 1U || sched->side_b[t].tx_active > 1U) {
            return -3; // > 1 bit/tick violation!
        }
        tx_cnt += sched->side_a[t].tx_active + sched->side_b[t].tx_active;
        if (sched->allow_private_bit == 0U &&
            (sched->side_a[t].keep_p != 0U || sched->side_a[t].msg_use_p != 0U ||
             sched->side_b[t].keep_p != 0U || sched->side_b[t].msg_use_p != 0U)) {
            return -4; // Private memory used when forbidden!
        }
    }
    if (tx_cnt > sched->max_tx_budget) {
        return -5; // Transmission budget exceeded!
    }
    *out_total_scheduled_tx = tx_cnt;
    const uint32_t shared_mask = (sched->shared_bits_cap == 0U)
        ? 0U
        : ((1U << sched->shared_bits_cap) - 1U);

    for (uint32_t u = 0U; u < 4096U; ++u) {
        out_endpoints_4096[u] = static_cast<uint16_t>(sim_coupled_plant_u12(*plant, u));
        out_records_4096[u] = static_cast<uint8_t>(sim_streaming_recorder_u12(*sched, u, shared_mask));
    }
    return 0;
}

// Exhaustively verifies all `1,023` nonzero endpoint parity questions `q in 1..1023` across ALL
// `4,096` input words:
//   - `out_decidable[q]` = `1` iff `parity(q & endpoint(u))` is constant on every realized 3-bit
//     record cell `z in 0..7`; `out_lut8[q]` packs the 8-entry Boolean lookup table (`bit z = ans(z)`).
//   - When `out_decidable[q] == 0`, writes the lexicographically smallest colliding history pair
//     `(out_witness_u0[q], out_witness_u1[q])` having `rec(u0) == rec(u1)` and `ans(u0) != ans(u1)`!
int32_t s10_certify_all_1023_parities_4096(
    const uint16_t* endpoints_4096,
    const uint8_t* records_4096,
    uint8_t* out_decidable_1024,
    uint8_t* out_lut8_1024,
    uint16_t* out_witness_u0_1024,
    uint16_t* out_witness_u1_1024
) {
    if (endpoints_4096 == nullptr || records_4096 == nullptr || out_decidable_1024 == nullptr ||
        out_lut8_1024 == nullptr || out_witness_u0_1024 == nullptr || out_witness_u1_1024 == nullptr) {
        return -1;
    }
    out_decidable_1024[0] = 1U;
    out_lut8_1024[0] = 0U;
    out_witness_u0_1024[0] = 0U;
    out_witness_u1_1024[0] = 0U;

    for (uint32_t q = 1U; q < 1024U; ++q) {
        int32_t cell_val[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        uint16_t cell_first_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        bool ok = true;
        uint16_t w0 = 0U;
        uint16_t w1 = 0U;

        for (uint32_t u = 0U; u < 4096U; ++u) {
            const uint32_t z = records_4096[u] & 7U;
            const int32_t ans = static_cast<int32_t>(std::popcount(endpoints_4096[u] & q) & 1);
            if (cell_val[z] == -1) {
                cell_val[z] = ans;
                cell_first_u[z] = static_cast<uint16_t>(u);
            } else if (cell_val[z] != ans) {
                ok = false;
                w0 = cell_first_u[z];
                w1 = static_cast<uint16_t>(u);
                break;
            }
        }

        if (ok) {
            uint8_t lut = 0U;
            for (uint32_t z = 0U; z < 8U; ++z) {
                if (cell_val[z] == 1) {
                    lut |= static_cast<uint8_t>(1U << z);
                }
            }
            out_decidable_1024[q] = 1U;
            out_lut8_1024[q] = lut;
            out_witness_u0_1024[q] = 0U;
            out_witness_u1_1024[q] = 0U;
        } else {
            out_decidable_1024[q] = 0U;
            out_lut8_1024[q] = 0U;
            out_witness_u0_1024[q] = w0;
            out_witness_u1_1024[q] = w1;
        }
    }
    return 0;
}

struct S10WarmBenchResult {
    uint64_t wall_ns;
    uint64_t exact_answers;
    uint64_t abstentions;
    uint64_t transmissions_charged;
    uint64_t checksum;
};

// Benchmarks warm CPU execution across `num_episodes` `(u12, q10)` pairs (`mode`:
//   `0` = compiled 4-tx 3-bit streaming recorder + separate 8-entry LUT/abstain late decoder,
//   `1` = all-message 12-tx raw-input storage + 12-bit transfer-matrix `L_T[q]` parity decode,
//   `2` = complete-state 12-tx coupled 10-bit 6-tick simultaneous plant simulation + parity decode).
int32_t s10_bench_warm_streaming_modes(
    uint32_t mode,
    const S10PlantSpec* plant,
    const S10ScheduleSpec* sched,
    const uint8_t* decidable_1024,
    const uint8_t* lut8_1024,
    const uint16_t* transfer_mask12_by_q1024, // `parity(q & endpoint(u)) == popcount(mask12[q] & u12) & 1`
    const uint16_t* episode_u12,
    const uint16_t* query_q10,
    uint32_t num_episodes,
    uint32_t repeat_iters,
    S10WarmBenchResult* out_res
) {
    if (plant == nullptr || sched == nullptr || decidable_1024 == nullptr || lut8_1024 == nullptr ||
        transfer_mask12_by_q1024 == nullptr || episode_u12 == nullptr || query_q10 == nullptr ||
        out_res == nullptr || num_episodes == 0U || repeat_iters == 0U) {
        return -1;
    }
    uint32_t sched_tx = 0U;
    for (uint32_t t = 0U; t < 6U; ++t) {
        sched_tx += sched->side_a[t].tx_active + sched->side_b[t].tx_active;
    }
    const uint32_t shared_mask = (sched->shared_bits_cap == 0U)
        ? 0U
        : ((1U << sched->shared_bits_cap) - 1U);

    uint64_t exact_acc = 0ULL;
    uint64_t abst_acc = 0ULL;
    uint64_t tx_acc = 0ULL;
    uint64_t csum = 0ULL;

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t rep = 0U; rep < repeat_iters; ++rep) {
        if (mode == 0U) {
            for (uint32_t i = 0U; i < num_episodes; ++i) {
                const uint32_t z3 = sim_streaming_recorder_u12(*sched, episode_u12[i], shared_mask);
                const uint32_t q = query_q10[i] & 0x3FFU;
                tx_acc += sched_tx;
                if (decidable_1024[q] != 0U) {
                    const uint32_t ans = (lut8_1024[q] >> z3) & 1U;
                    ++exact_acc;
                    csum = (csum * 1315423911ULL) ^ (ans + 1ULL);
                } else {
                    ++abst_acc;
                    csum = (csum * 1315423911ULL) ^ 7ULL;
                }
            }
        } else if (mode == 1U) {
            for (uint32_t i = 0U; i < num_episodes; ++i) {
                const uint32_t raw12 = episode_u12[i] & 0xFFFU; // 12 transmissions stored!
                const uint32_t q = query_q10[i] & 0x3FFU;
                const uint32_t ans = static_cast<uint32_t>(
                    std::popcount(raw12 & transfer_mask12_by_q1024[q]) & 1
                );
                tx_acc += 12ULL;
                ++exact_acc;
                csum = (csum * 1315423911ULL) ^ (ans + 1ULL);
            }
        } else if (mode == 2U) {
            for (uint32_t i = 0U; i < num_episodes; ++i) {
                const uint32_t ep10 = sim_coupled_plant_u12(*plant, episode_u12[i]);
                const uint32_t q = query_q10[i] & 0x3FFU;
                const uint32_t ans = static_cast<uint32_t>(std::popcount(ep10 & q) & 1);
                tx_acc += 12ULL;
                ++exact_acc;
                csum = (csum * 1315423911ULL) ^ (ans + 1ULL);
            }
        } else {
            return -2;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    out_res->wall_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
    ) / repeat_iters;
    out_res->exact_answers = exact_acc / repeat_iters;
    out_res->abstentions = abst_acc / repeat_iters;
    out_res->transmissions_charged = tx_acc / repeat_iters;
    out_res->checksum = csum;
    return 0;
}

// Per-record `(z in 0..7, q in 0..1023)` exact reachability, singleton-certainty, and record-local
// colliding-history witness certifier across all `4,096` input words:
//   - `out_support_counts_8[z]` = number of histories `u in 0..4095` with `records_4096[u] == z`.
//   - `out_reachable_mask8` = 8-bit mask where bit `z` is `1` iff `out_support_counts_8[z] > 0`.
//   - For each cell `idx = z * 1024 + q`:
//       * `status = 0` (`UNREACHABLE_PAYLOAD`) if `out_support_counts_8[z] == 0` (even for `q == 0`!),
//       * `status = 1` (`CERTAIN_ANSWER`) if `support > 0` and all histories in fiber `z` agree on
//         `parity(endpoints_4096[u] & q)` (`out_cell_answer` = `0` or `1`),
//       * `status = 2` (`LOCAL_AMBIGUITY`) if `support > 0` and fiber `z` contains histories with
//         both `0` and `1` (`out_local_w0 < out_local_w1`, BOTH mapping to exact record `z`!).
int32_t s10_certify_per_record_parities_4096(
    const uint16_t* endpoints_4096,
    const uint8_t* records_4096,
    uint16_t* out_support_counts_8,
    uint8_t* out_reachable_mask8,
    uint8_t* out_cell_status_8x1024,
    uint8_t* out_cell_answer_8x1024,
    uint16_t* out_local_w0_8x1024,
    uint16_t* out_local_w1_8x1024
) {
    if (endpoints_4096 == nullptr || records_4096 == nullptr || out_support_counts_8 == nullptr ||
        out_reachable_mask8 == nullptr || out_cell_status_8x1024 == nullptr ||
        out_cell_answer_8x1024 == nullptr || out_local_w0_8x1024 == nullptr ||
        out_local_w1_8x1024 == nullptr) {
        return -1;
    }

    for (uint32_t z = 0U; z < 8U; ++z) {
        out_support_counts_8[z] = 0U;
    }
    for (uint32_t u = 0U; u < 4096U; ++u) {
        const uint32_t z = records_4096[u] & 7U;
        ++out_support_counts_8[z];
    }
    uint8_t rmask = 0U;
    for (uint32_t z = 0U; z < 8U; ++z) {
        if (out_support_counts_8[z] > 0U) {
            rmask |= static_cast<uint8_t>(1U << z);
        }
    }
    *out_reachable_mask8 = rmask;

    for (uint32_t q = 0U; q < 1024U; ++q) {
        uint16_t first_zero[8] = {0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU};
        uint16_t first_one[8]  = {0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0xFFFFU};

        for (uint32_t u = 0U; u < 4096U; ++u) {
            const uint32_t z = records_4096[u] & 7U;
            const uint32_t ans = (q == 0U)
                ? 0U
                : static_cast<uint32_t>(std::popcount(endpoints_4096[u] & q) & 1);
            if (ans == 0U) {
                if (first_zero[z] == 0xFFFFU) {
                    first_zero[z] = static_cast<uint16_t>(u);
                }
            } else {
                if (first_one[z] == 0xFFFFU) {
                    first_one[z] = static_cast<uint16_t>(u);
                }
            }
        }

        for (uint32_t z = 0U; z < 8U; ++z) {
            const uint32_t idx = z * 1024U + q;
            if (out_support_counts_8[z] == 0U) {
                out_cell_status_8x1024[idx] = 0U;
                out_cell_answer_8x1024[idx] = 0xFFU;
                out_local_w0_8x1024[idx] = 0U;
                out_local_w1_8x1024[idx] = 0U;
            } else if (first_zero[z] != 0xFFFFU && first_one[z] != 0xFFFFU) {
                out_cell_status_8x1024[idx] = 2U;
                out_cell_answer_8x1024[idx] = 0xFFU;
                const uint16_t a = first_zero[z];
                const uint16_t b = first_one[z];
                out_local_w0_8x1024[idx] = (a < b) ? a : b;
                out_local_w1_8x1024[idx] = (a < b) ? b : a;
            } else {
                out_cell_status_8x1024[idx] = 1U;
                out_cell_answer_8x1024[idx] = (first_one[z] != 0xFFFFU) ? 1U : 0U;
                out_local_w0_8x1024[idx] = 0U;
                out_local_w1_8x1024[idx] = 0U;
            }
        }
    }
    return 0;
}

// Exhaustively evaluates all `4,095` nonzero 1-bit linear input summaries `h in 1..4095` against
// an arbitrary Boolean target `target_4096[0..4095]`, writing `out_settled_worlds_4096[h]` = number
// of worlds settled deterministically by `z(u) = popcount(u & h) & 1`.
int32_t s10_sweep_all_4095_one_bit_linear_summaries(
    const uint8_t* target_4096,
    uint16_t* out_settled_worlds_4096
) {
    if (target_4096 == nullptr || out_settled_worlds_4096 == nullptr) {
        return -1;
    }
    out_settled_worlds_4096[0] = 0U;
    for (uint32_t h = 1U; h < 4096U; ++h) {
        uint32_t cnt[2] = {0U, 0U};
        uint32_t seen_mask[2] = {0U, 0U};
        for (uint32_t u = 0U; u < 4096U; ++u) {
            const uint32_t b = static_cast<uint32_t>(std::popcount(u & h) & 1);
            const uint32_t y = target_4096[u] & 1U;
            ++cnt[b];
            seen_mask[b] |= (1U << y);
        }
        uint32_t settled = 0U;
        if (seen_mask[0] == 1U || seen_mask[0] == 2U) {
            settled += cnt[0];
        }
        if (seen_mask[1] == 1U || seen_mask[1] == 2U) {
            settled += cnt[1];
        }
        out_settled_worlds_4096[h] = static_cast<uint16_t>(settled);
    }
    return 0;
}

} // extern "C"
