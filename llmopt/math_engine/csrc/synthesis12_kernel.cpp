// Synthesis 12 Native C++20 Streaming Protocol Simulator, Minimax Verifier & Warm CPU Benchmark.
// Supports arbitrary deterministic (both GF(2)-affine and general nonlinear LUT) 6-tick two-sender
// + collector recording protocols with asymmetric private storage p_A, p_B in {0, 1, 2},
// collector capacity C in {2, 3, 4}, and charged transmission masks (counting scheduled zeroes!).

#include <chrono>
#include <cstdint>

extern "C" {

struct CS12CompiledProtocol {
    uint8_t p_a_bits;        // 0..2 private bits for Sender A (<= 4 states)
    uint8_t p_b_bits;        // 0..2 private bits for Sender B (<= 4 states)
    uint8_t collector_bits;  // 2..4 collector bits (<= 16 states)
    uint8_t sched_a_mask6;   // 6-bit active send mask on Sender A (counts scheduled zeroes!)
    uint8_t sched_b_mask6;   // 6-bit active send mask on Sender B (counts scheduled zeroes!)
    // Per-tick Sender A LUTs indexed by `(priv_a << 1) | stream_a_t` in 0..7:
    //   msg_lut_a[t] bit `idx` gives outgoing 1-bit message when `(sched_a_mask6 >> t) & 1`.
    //   priv_lut_a[t][idx] gives next `p_a_bits`-bit private state in 0..3.
    uint8_t msg_lut_a[6];
    uint8_t priv_lut_a[6][8];
    // Per-tick Sender B LUTs indexed by `(priv_b << 1) | stream_b_t` in 0..7:
    uint8_t msg_lut_b[6];
    uint8_t priv_lut_b[6][8];
    // Per-tick Collector transition LUT indexed by `(col_state << 2) | (ma << 1) | mb` in 0..63:
    // (When a sender does not transmit at tick `t`, its wire input to the collector is `0`, and
    // collector LUT only branches on active wires at tick `t`.)
    uint8_t col_next_lut[6][64];
};

struct CS12VerifySummary {
    int32_t rc;                      // 0 = valid, <0 = contract violation
    uint32_t charged_transmissions;  // popcount(sched_a) + popcount(sched_b)
    uint32_t active_clock_rounds;    // popcount(sched_a | sched_b)
    uint32_t completion_deadline;    // max active tick + 1 (0 if silent)
    uint32_t reachable_records_mask; // 16-bit mask of reachable collector states
    uint32_t reachable_record_count; // number of reachable collector states
    uint32_t zero_forgetting_ok;     // 1 iff every new record maps to <=1 old_class
    uint32_t worst_distinct_eps;     // max distinct endpoint classes in any reachable record
    uint32_t ep_counts_by_record[16];
    uint32_t support_by_record[16];
};

static inline uint32_t popcnt32(uint32_t x) {
    return static_cast<uint32_t>(__builtin_popcount(x));
}

static inline uint8_t run_one_history(const CS12CompiledProtocol* p, uint32_t u12) {
    uint8_t pa = 0;
    uint8_t pb = 0;
    uint8_t col = 0;
    const uint8_t col_mask = static_cast<uint8_t>((1u << p->collector_bits) - 1u);
    const uint8_t pa_mask = static_cast<uint8_t>((1u << p->p_a_bits) - 1u);
    const uint8_t pb_mask = static_cast<uint8_t>((1u << p->p_b_bits) - 1u);

    for (uint32_t t = 0; t < 6; ++t) {
        const uint8_t ba = static_cast<uint8_t>((u12 >> t) & 1u);
        const uint8_t bb = static_cast<uint8_t>((u12 >> (6u + t)) & 1u);

        const uint8_t idx_a = static_cast<uint8_t>(((pa & pa_mask) << 1) | ba);
        const uint8_t idx_b = static_cast<uint8_t>(((pb & pb_mask) << 1) | bb);

        const uint8_t act_a = static_cast<uint8_t>((p->sched_a_mask6 >> t) & 1u);
        const uint8_t act_b = static_cast<uint8_t>((p->sched_b_mask6 >> t) & 1u);

        const uint8_t ma = act_a ? static_cast<uint8_t>((p->msg_lut_a[t] >> idx_a) & 1u) : 0u;
        const uint8_t mb = act_b ? static_cast<uint8_t>((p->msg_lut_b[t] >> idx_b) & 1u) : 0u;

        pa = static_cast<uint8_t>(p->priv_lut_a[t][idx_a] & pa_mask);
        pb = static_cast<uint8_t>(p->priv_lut_b[t][idx_b] & pb_mask);

        const uint8_t c_idx = static_cast<uint8_t>(((col & col_mask) << 2) | (ma << 1) | mb);
        col = static_cast<uint8_t>(p->col_next_lut[t][c_idx] & col_mask);
    }
    return col;
}

int32_t s12_simulate_all_4096(
    const CS12CompiledProtocol* proto,
    uint8_t* out_records_4096
) {
    if (!proto || !out_records_4096) return -1;
    if (proto->p_a_bits > 2 || proto->p_b_bits > 2) return -2;
    if (proto->collector_bits < 1 || proto->collector_bits > 4) return -3;
    if ((proto->sched_a_mask6 & ~0x3Fu) != 0 || (proto->sched_b_mask6 & ~0x3Fu) != 0) return -4;

    for (uint32_t u = 0; u < 4096; ++u) {
        out_records_4096[u] = run_one_history(proto, u);
    }
    return 0;
}

int32_t s12_verify_protocol_4096(
    const CS12CompiledProtocol* proto,
    const uint16_t* old_class_4096,
    const uint16_t* ep_class_4096,
    uint32_t max_tx_cap,
    uint8_t* out_records_4096,
    CS12VerifySummary* out_sum
) {
    if (!proto || !old_class_4096 || !ep_class_4096 || !out_records_4096 || !out_sum) return -1;
    int32_t rc = s12_simulate_all_4096(proto, out_records_4096);
    if (rc != 0) {
        out_sum->rc = rc;
        return rc;
    }

    const uint32_t tx_a = popcnt32(proto->sched_a_mask6);
    const uint32_t tx_b = popcnt32(proto->sched_b_mask6);
    const uint32_t tot_tx = tx_a + tx_b;
    const uint32_t union_m = static_cast<uint32_t>(proto->sched_a_mask6 | proto->sched_b_mask6);
    const uint32_t rounds = popcnt32(union_m);
    uint32_t deadline = 0;
    for (uint32_t t = 0; t < 6; ++t) {
        if ((union_m >> t) & 1u) deadline = t + 1u;
    }

    out_sum->charged_transmissions = tot_tx;
    out_sum->active_clock_rounds = rounds;
    out_sum->completion_deadline = deadline;

    if (tot_tx > max_tx_cap) {
        out_sum->rc = -10;
        return -10;
    }

    int32_t old_owner[16];
    for (int i = 0; i < 16; ++i) {
        old_owner[i] = -1;
        out_sum->ep_counts_by_record[i] = 0;
        out_sum->support_by_record[i] = 0;
    }

    // Track distinct endpoint IDs (`0..4095`) per collector record `0..15` using a 64x64 bitset:
    uint64_t ep_seen[16][64];
    for (int r = 0; r < 16; ++r) {
        for (int w = 0; w < 64; ++w) ep_seen[r][w] = 0ULL;
    }

    uint32_t zero_forget = 1u;
    uint32_t reach_mask = 0u;

    for (uint32_t u = 0; u < 4096; ++u) {
        const uint8_t z = out_records_4096[u];
        reach_mask |= (1u << z);
        out_sum->support_by_record[z] += 1u;

        const int32_t oc = static_cast<int32_t>(old_class_4096[u]);
        if (old_owner[z] == -1) {
            old_owner[z] = oc;
        } else if (old_owner[z] != oc) {
            zero_forget = 0u;
        }

        const uint16_t ec = ep_class_4096[u];
        if (ec >= 4096u) {
            out_sum->rc = -11;
            return -11;
        }
        ep_seen[z][ec >> 6] |= (1ULL << (ec & 63u));
    }

    uint32_t worst_ep = 0u;
    for (int r = 0; r < 16; ++r) {
        if ((reach_mask >> r) & 1u) {
            uint32_t cnt = 0u;
            for (int w = 0; w < 64; ++w) {
                cnt += static_cast<uint32_t>(__builtin_popcountll(ep_seen[r][w]));
            }
            out_sum->ep_counts_by_record[r] = cnt;
            if (cnt > worst_ep) worst_ep = cnt;
        }
    }

    out_sum->reachable_records_mask = reach_mask;
    out_sum->reachable_record_count = popcnt32(reach_mask);
    out_sum->zero_forgetting_ok = zero_forget;
    out_sum->worst_distinct_eps = worst_ep;
    out_sum->rc = (zero_forget == 1u) ? 0 : -12;
    return out_sum->rc;
}

int32_t s12_bench_warm_protocol_ns(
    const CS12CompiledProtocol* proto,
    uint32_t outer_reps,
    double* out_ns_per_history,
    uint64_t* out_checksum
) {
    if (!proto || !out_ns_per_history || !out_checksum || outer_reps == 0) return -1;
    volatile uint64_t sink = 0;
    for (uint32_t u = 0; u < 4096; ++u) {
        sink += run_one_history(proto, u);
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t acc = 0;
    for (uint32_t rep = 0; rep < outer_reps; ++rep) {
        for (uint32_t u = 0; u < 4096; ++u) {
            acc += run_one_history(proto, (u + rep) & 4095u);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    sink += acc;
    const double total_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
    );
    *out_ns_per_history = total_ns / static_cast<double>(static_cast<uint64_t>(outer_reps) * 4096ULL);
    *out_checksum = static_cast<uint64_t>(sink);
    return 0;
}

}  // extern "C"
