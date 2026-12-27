// synthesis13_kernel.cpp
// Native C++20 (-O3 -Wall -Wextra -Werror) streaming schedule simulator,
// hardware-limit validator, RM(2, 12) 79-monomial evaluator, and steady_clock
// latency benchmark for Synthesis 13 (Single-Budget Pre-Question Resource Discovery).

#include <chrono>
#include <cstdint>
#include <cstring>

extern "C" {

struct CS13ScheduleSpec {
    uint8_t p_a_bits;            // 0..2
    uint8_t p_b_bits;            // 0..2
    uint8_t retained_bits;       // 0..3
    uint8_t sched_a_mask6;       // 0..63 (scheduled bits incl. zeros!)
    uint8_t sched_b_mask6;       // 0..63 (scheduled bits incl. zeros!)
    uint8_t msg_lut_a[6];        // truth table on ((p_a << 1) | bit_a) in 0..7
    uint8_t priv_lut_a[6][8];    // next p_a in 0..(2^p_a - 1); 0 at t == 5
    uint8_t msg_lut_b[6];        // truth table on ((p_b << 1) | bit_b) in 0..7
    uint8_t priv_lut_b[6][8];    // next p_b in 0..(2^p_b - 1); 0 at t == 5
    uint8_t col_next_lut[6][32]; // next collector state on ((c << 2) | (m_a << 1) | m_b), c in 0..7
};

struct CS13ScheduleStats {
    int32_t rc;
    uint32_t scheduled_messages_incl_zeros;
    uint32_t actual_nonzero_pulses_total_4096;
    uint32_t active_clock_rounds;
    uint32_t reachable_records_mask;
    uint32_t reachable_records_count;
};

static inline uint32_t popcnt32(uint32_t x) {
    return static_cast<uint32_t>(__builtin_popcount(x));
}

int32_t s13_validate_and_eval_4096(
    const CS13ScheduleSpec* spec,
    uint8_t* records_out_4096,
    CS13ScheduleStats* stats_out
) {
    if (!spec || !records_out_4096 || !stats_out) {
        return -1;
    }
    std::memset(stats_out, 0, sizeof(CS13ScheduleStats));
    if (spec->p_a_bits > 2 || spec->p_b_bits > 2 || spec->retained_bits > 3) {
        stats_out->rc = -2;
        return -2;
    }
    if (spec->sched_a_mask6 > 63 || spec->sched_b_mask6 > 63) {
        stats_out->rc = -3;
        return -3;
    }

    const uint8_t lim_a = static_cast<uint8_t>(1u << spec->p_a_bits);
    const uint8_t lim_b = static_cast<uint8_t>(1u << spec->p_b_bits);
    const uint8_t lim_c = static_cast<uint8_t>(1u << spec->retained_bits);
    const uint8_t idx_lim_a = static_cast<uint8_t>(lim_a << 1);
    const uint8_t idx_lim_b = static_cast<uint8_t>(lim_b << 1);

    for (int t = 0; t < 6; ++t) {
        const bool sa_on = ((spec->sched_a_mask6 >> t) & 1u) != 0;
        const bool sb_on = ((spec->sched_b_mask6 >> t) & 1u) != 0;
        if (!sa_on && spec->msg_lut_a[t] != 0) {
            stats_out->rc = -4;  // unscheduled tick cannot emit wire bits
            return -4;
        }
        if (!sb_on && spec->msg_lut_b[t] != 0) {
            stats_out->rc = -5;
            return -5;
        }
        for (uint8_t idx = 0; idx < 8; ++idx) {
            if (idx < idx_lim_a) {
                const uint8_t na = spec->priv_lut_a[t][idx];
                if (na >= lim_a || (t == 5 && na != 0)) {
                    stats_out->rc = -6;
                    return -6;
                }
            }
            if (idx < idx_lim_b) {
                const uint8_t nb = spec->priv_lut_b[t][idx];
                if (nb >= lim_b || (t == 5 && nb != 0)) {
                    stats_out->rc = -7;
                    return -7;
                }
            }
        }
        for (uint8_t c = 0; c < lim_c; ++c) {
            for (uint8_t ma = 0; ma < 2; ++ma) {
                if (!sa_on && ma != 0) continue;
                for (uint8_t mb = 0; mb < 2; ++mb) {
                    if (!sb_on && mb != 0) continue;
                    const uint8_t c_idx = static_cast<uint8_t>((c << 2) | (ma << 1) | mb);
                    if (spec->col_next_lut[t][c_idx] >= lim_c) {
                        stats_out->rc = -8;
                        return -8;
                    }
                }
            }
        }
    }

    uint32_t reach_mask = 0;
    uint32_t nonzero_pulses = 0;
    for (uint32_t u = 0; u < 4096; ++u) {
        uint8_t pa = 0;
        uint8_t pb = 0;
        uint8_t col = 0;
        for (int t = 0; t < 6; ++t) {
            const uint8_t ba = static_cast<uint8_t>((u >> t) & 1u);
            const uint8_t bb = static_cast<uint8_t>((u >> (6 + t)) & 1u);
            const uint8_t ia = static_cast<uint8_t>((pa << 1) | ba);
            const uint8_t ib = static_cast<uint8_t>((pb << 1) | bb);
            const uint8_t ma = ((spec->sched_a_mask6 >> t) & 1u)
                ? static_cast<uint8_t>((spec->msg_lut_a[t] >> ia) & 1u)
                : 0u;
            const uint8_t mb = ((spec->sched_b_mask6 >> t) & 1u)
                ? static_cast<uint8_t>((spec->msg_lut_b[t] >> ib) & 1u)
                : 0u;
            nonzero_pulses += static_cast<uint32_t>(ma + mb);
            pa = spec->priv_lut_a[t][ia];
            pb = spec->priv_lut_b[t][ib];
            col = spec->col_next_lut[t][(col << 2) | (ma << 1) | mb];
        }
        records_out_4096[u] = col;
        reach_mask |= (1u << col);
    }

    stats_out->rc = 0;
    stats_out->scheduled_messages_incl_zeros =
        popcnt32(spec->sched_a_mask6) + popcnt32(spec->sched_b_mask6);
    stats_out->actual_nonzero_pulses_total_4096 = nonzero_pulses;
    stats_out->active_clock_rounds =
        popcnt32(static_cast<uint32_t>(spec->sched_a_mask6 | spec->sched_b_mask6));
    stats_out->reachable_records_mask = reach_mask;
    stats_out->reachable_records_count = popcnt32(reach_mask);
    return 0;
}

double s13_benchmark_record_and_decode_ns(
    const CS13ScheduleSpec* spec,
    const int8_t* cert_lut_8x8,  // cert_lut[r * 8 + q] in {-1 (refuse), 0, 1}
    uint32_t outer_repeats,
    uint64_t* sink_out
) {
    if (!spec || !cert_lut_8x8 || outer_repeats == 0) {
        return -1.0;
    }
    volatile uint64_t acc = 0;
    // Warmup pass:
    for (uint32_t u = 0; u < 4096; ++u) {
        uint8_t pa = 0, pb = 0, col = 0;
        for (int t = 0; t < 6; ++t) {
            const uint8_t ia = static_cast<uint8_t>((pa << 1) | ((u >> t) & 1u));
            const uint8_t ib = static_cast<uint8_t>((pb << 1) | ((u >> (6 + t)) & 1u));
            const uint8_t ma = ((spec->sched_a_mask6 >> t) & 1u)
                ? static_cast<uint8_t>((spec->msg_lut_a[t] >> ia) & 1u) : 0u;
            const uint8_t mb = ((spec->sched_b_mask6 >> t) & 1u)
                ? static_cast<uint8_t>((spec->msg_lut_b[t] >> ib) & 1u) : 0u;
            pa = spec->priv_lut_a[t][ia];
            pb = spec->priv_lut_b[t][ib];
            col = spec->col_next_lut[t][(col << 2) | (ma << 1) | mb];
        }
        acc += static_cast<uint64_t>(cert_lut_8x8[(col << 3) | (u & 7u)] + 2);
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t run_acc = 0;
    for (uint32_t rep = 0; rep < outer_repeats; ++rep) {
        for (uint32_t u = 0; u < 4096; ++u) {
            uint8_t pa = 0, pb = 0, col = 0;
            for (int t = 0; t < 6; ++t) {
                const uint8_t ia = static_cast<uint8_t>((pa << 1) | ((u >> t) & 1u));
                const uint8_t ib = static_cast<uint8_t>((pb << 1) | ((u >> (6 + t)) & 1u));
                const uint8_t ma = ((spec->sched_a_mask6 >> t) & 1u)
                    ? static_cast<uint8_t>((spec->msg_lut_a[t] >> ia) & 1u) : 0u;
                const uint8_t mb = ((spec->sched_b_mask6 >> t) & 1u)
                    ? static_cast<uint8_t>((spec->msg_lut_b[t] >> ib) & 1u) : 0u;
                pa = spec->priv_lut_a[t][ia];
                pb = spec->priv_lut_b[t][ib];
                col = spec->col_next_lut[t][(col << 2) | (ma << 1) | mb];
            }
            run_acc += static_cast<uint64_t>(cert_lut_8x8[(col << 3) | ((u + rep) & 7u)] + 2);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (sink_out) {
        *sink_out = run_acc + acc;
    }
    const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return total_ns / (static_cast<double>(outer_repeats) * 4096.0);
}

}  // extern "C"
