// synthesis14_kernel.cpp
// Native C++20 (-O3 -Wall -Wextra -Werror) streaming schedule validator,
// 4,096-point Fast Walsh-Hadamard & RM(2,12) evaluator, standalone compiled
// discovery procedure engine (14E), and steady_clock latency benchmark
// for Synthesis 14 (Learning When Spending Budget to Improve Reasoning Pays for Itself).

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

struct CS14ScheduleSpec {
    uint8_t p_a_bits;            // 0..2
    uint8_t p_b_bits;            // 0..2
    uint8_t retained_bits;       // 0..3
    uint8_t sched_a_mask6;       // 0..63 (scheduled bits incl. zeros)
    uint8_t sched_b_mask6;       // 0..63 (scheduled bits incl. zeros)
    uint8_t msg_lut_a[6];        // truth table on ((p_a << 1) | bit_a) in 0..7
    uint8_t priv_lut_a[6][8];    // next p_a in 0..(2^p_a - 1); 0 at t == 5
    uint8_t msg_lut_b[6];        // truth table on ((p_b << 1) | bit_b) in 0..7
    uint8_t priv_lut_b[6][8];    // next p_b in 0..(2^p_b - 1); 0 at t == 5
    uint8_t col_next_lut[6][32]; // next collector state on ((c << 2) | (m_a << 1) | m_b), c in 0..7
};

struct CS14ScheduleStats {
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

int32_t s14_validate_and_eval_4096(
    const CS14ScheduleSpec* spec,
    uint8_t* records_out_4096,
    CS14ScheduleStats* stats_out
) {
    if (!spec || !records_out_4096 || !stats_out) {
        return -1;
    }
    std::memset(stats_out, 0, sizeof(CS14ScheduleStats));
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
            stats_out->rc = -4;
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

// Fast native C++20 4,096-point Fast Walsh-Hadamard Transform + top-K peak extractor
// used by frozen standalone compiled procedures in 14E & 14G CPU wall-time benchmarks:
int32_t s14_compiled_walsh_peaks_4096(
    const uint8_t* truth_4096,
    int32_t min_abs_mag,
    int32_t max_out,
    uint16_t* masks_out,
    int32_t* mags_out,
    double* elapsed_us_out
) {
    if (!truth_4096 || !masks_out || !mags_out || max_out <= 0) {
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::array<int32_t, 4096> spec{};
    for (size_t u = 0; u < 4096; ++u) {
        spec[u] = (truth_4096[u] & 1u) ? -1 : 1;
    }
    for (size_t step = 1; step < 4096; step <<= 1) {
        const size_t jump = step << 1;
        for (size_t base = 0; base < 4096; base += jump) {
            for (size_t i = base; i < base + step; ++i) {
                const int32_t a = spec[i];
                const int32_t b = spec[i + step];
                spec[i] = a + b;
                spec[i + step] = a - b;
            }
        }
    }
    struct Peak {
        int32_t mag;
        uint32_t wt;
        uint16_t mask;
    };
    std::vector<Peak> peaks;
    peaks.reserve(64);
    for (uint16_t m = 1; m < 4096; ++m) {
        const int32_t av = spec[m] >= 0 ? spec[m] : -spec[m];
        if (av >= min_abs_mag) {
            peaks.push_back(Peak{av, popcnt32(m), m});
        }
    }
    std::sort(peaks.begin(), peaks.end(), [](const Peak& x, const Peak& y) {
        if (x.mag != y.mag) return x.mag > y.mag;
        if (x.wt != y.wt) return x.wt < y.wt;
        return x.mask < y.mask;
    });
    const int32_t cnt = static_cast<int32_t>(
        std::min<size_t>(peaks.size(), static_cast<size_t>(max_out))
    );
    for (int32_t i = 0; i < cnt; ++i) {
        masks_out[i] = peaks[static_cast<size_t>(i)].mask;
        mags_out[i] = peaks[static_cast<size_t>(i)].mag;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (elapsed_us_out) {
        *elapsed_us_out = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return cnt;
}

double s14_benchmark_record_and_decode_ns(
    const CS14ScheduleSpec* spec,
    const int8_t* cert_lut_8x8,
    uint32_t outer_repeats,
    uint64_t* sink_out
) {
    if (!spec || !cert_lut_8x8 || outer_repeats == 0) {
        return -1.0;
    }
    volatile uint64_t acc = 0;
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

#ifdef S14_STANDALONE_PROCEDURE_MAIN
// Standalone executable mode (14E: "Freeze any discovered procedure as a standalone executable"):
// Reads a 1,024-hex-char (4,096-bit) channel truth table from argv[1] and min_mag from argv[2],
// executes the compiled Walsh-subspace / difference-closure procedure in native C++20, and emits
// deterministic JSON candidate subspaces to stdout.
static std::vector<uint16_t> rref12(const std::vector<uint16_t>& rows) {
    std::vector<uint16_t> b;
    for (uint16_t r0 : rows) {
        uint16_t r = static_cast<uint16_t>(r0 & 0xFFFu);
        for (uint16_t h : b) {
            if ((r ^ h) < r) r = static_cast<uint16_t>(r ^ h);
        }
        if (r != 0) {
            for (uint16_t& h : b) {
                if ((h ^ r) < h) h = static_cast<uint16_t>(h ^ r);
            }
            b.push_back(r);
            std::sort(b.begin(), b.end(), std::greater<uint16_t>());
        }
    }
    return b;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: s14_proc_exec <1024_hex_truth4096> <min_mag>\n");
        return 2;
    }
    const char* hex = argv[1];
    if (std::strlen(hex) != 1024) {
        std::fprintf(stderr, "Expected 1024 hex chars for 4096-bit truth table\n");
        return 3;
    }
    const int32_t min_mag = static_cast<int32_t>(std::strtol(argv[2], nullptr, 10));
    std::array<uint8_t, 4096> truth{};
    for (size_t i = 0; i < 1024; ++i) {
        const char ch = hex[i];
        uint8_t nib = 0;
        if (ch >= '0' && ch <= '9') nib = static_cast<uint8_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') nib = static_cast<uint8_t>(10 + ch - 'a');
        else if (ch >= 'A' && ch <= 'F') nib = static_cast<uint8_t>(10 + ch - 'A');
        else return 4;
        for (size_t b = 0; b < 4; ++b) {
            truth[(i << 2) | b] = static_cast<uint8_t>((nib >> b) & 1u);
        }
    }
    std::array<uint16_t, 16> masks{};
    std::array<int32_t, 16> mags{};
    double us = 0.0;
    const int32_t cnt = s14_compiled_walsh_peaks_4096(
        truth.data(), min_mag, 16, masks.data(), mags.data(), &us
    );
    std::printf("{\"peaks_count\":%d,\"elapsed_us\":%.3f,\"top_peaks\":[", cnt, us);
    for (int32_t i = 0; i < cnt; ++i) {
        std::printf("%s[%u,%d]", (i == 0 ? "" : ","), static_cast<unsigned>(masks[static_cast<size_t>(i)]), mags[static_cast<size_t>(i)]);
    }
    std::printf("],\"subspaces_2d\":[");
    bool first = true;
    for (int32_t i = 0; i < std::min<int32_t>(cnt, 4); ++i) {
        for (int32_t j = i + 1; j < std::min<int32_t>(cnt, 4); ++j) {
            const auto rb = rref12({masks[static_cast<size_t>(i)], masks[static_cast<size_t>(j)]});
            if (rb.size() == 2) {
                std::printf("%s[%u,%u]", (first ? "" : ","), static_cast<unsigned>(rb[0]), static_cast<unsigned>(rb[1]));
                first = false;
            }
        }
    }
    std::printf("]}\n");
    return 0;
}
#endif
