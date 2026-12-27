// Synthesis 11 Native C++20 Warm Joint-Possibility-Set & Clause-Intersection Kernel
// (`-O3 -std=c++20 -Wall -Wextra -Werror`)
//
// Benchmarks actual warm CPU execution of:
//   - Mode 0: Direct constituent ternary LUT check only (`k <= 3` inputs),
//   - Mode 1: Active early-stopping bitmask clause-intersection joint possibility decoder
//             over `2^k`-bit state masks (`k in {2, 3}`, `uint8_t` bitsets),
//   - Mode 2: Brute-force all-catalog-probes intersection without early stopping,
// strictly separated from setup/calibration/subprocess costs and synthetic bit-price sweeps.

#include <bit>
#include <chrono>
#include <cstdint>

extern "C" {

struct S11ProbeTableEntry {
    uint8_t reachable_record_mask8; // bit z == 1 iff record z has nonempty support
    uint8_t certain_mask8;          // bit z == 1 iff probe is deterministic on record z
    uint8_t value_lut8;             // bit z == deterministic probe bit (0 or 1) when certain
    uint8_t when_0_xmask8;          // subset of {0,1}^k allowed when probe == 0
    uint8_t when_1_xmask8;          // subset of {0,1}^k allowed when probe == 1
    uint8_t is_direct_input;        // 1 for X_0..X_{k-1}, 0 for auxiliary catalog probes
    uint8_t pad0;
    uint8_t pad1;
};

struct S11WarmBenchStats {
    uint64_t wall_ns;
    uint64_t certain_count;
    uint64_t abstain_count;
    uint64_t invalid_record_count;
    uint64_t probe_lookups_charged;
    uint64_t checksum;
};

int32_t s11_bench_warm_joint_possibility_decoder(
    uint32_t mode,                  // 0 = direct only, 1 = active early-stop, 2 = all catalog probes
    uint32_t k_inputs,              // 2 or 3
    uint8_t base_x_mask8,           // initial {0,1}^k support mask (e.g. 0x0F for k=2, 0xFF for k=3)
    const S11ProbeTableEntry* probes,
    uint32_t num_probes,            // ordered by learned priority (direct + ranked aux)
    const uint8_t* record_stream,   // length num_queries: 3-bit record z in 0..7
    const uint8_t* target_tt_stream,// length num_queries: 2^k-bit Boolean objective truth table
    uint32_t num_queries,
    uint32_t repeat_iters,
    S11WarmBenchStats* out_stats
) {
    if (probes == nullptr || record_stream == nullptr || target_tt_stream == nullptr ||
        out_stats == nullptr || (k_inputs != 2U && k_inputs != 3U) ||
        num_probes < k_inputs || num_queries == 0U || repeat_iters == 0U) {
        return -1;
    }

    const uint8_t full_x = static_cast<uint8_t>((1U << (1U << k_inputs)) - 1U);
    uint64_t cert_acc = 0ULL;
    uint64_t abst_acc = 0ULL;
    uint64_t inv_acc = 0ULL;
    uint64_t lookups_acc = 0ULL;
    uint64_t csum = 0ULL;

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t rep = 0U; rep < repeat_iters; ++rep) {
        for (uint32_t i = 0U; i < num_queries; ++i) {
            const uint32_t z = record_stream[i] & 7U;
            const uint8_t tt = target_tt_stream[i] & full_x;

            // First probe lookup always validates reachability of record `z`:
            ++lookups_acc;
            if (((probes[0].reachable_record_mask8 >> z) & 1U) == 0U) {
                ++inv_acc;
                csum = (csum * 1315423911ULL) ^ 0x99ULL;
                continue;
            }

            uint8_t cur_x = base_x_mask8 & full_x;
            if (((probes[0].certain_mask8 >> z) & 1U) != 0U) {
                const uint32_t b0 = (probes[0].value_lut8 >> z) & 1U;
                cur_x &= (b0 == 0U) ? probes[0].when_0_xmask8 : probes[0].when_1_xmask8;
            }

            const uint32_t max_p = (mode == 0U) ? k_inputs : num_probes;
            for (uint32_t p = 1U; p < max_p; ++p) {
                if (mode == 1U) {
                    const bool has1 = (cur_x & tt) != 0U;
                    const bool has0 = (cur_x & static_cast<uint8_t>(~tt & full_x)) != 0U;
                    if (cur_x != 0U && (has1 != has0)) {
                        break; // Early stop: objective settled!
                    }
                    // Skip probe if neither 0 nor 1 branch can narrow `cur_x`:
                    if ((cur_x & probes[p].when_0_xmask8) == cur_x &&
                        (cur_x & probes[p].when_1_xmask8) == cur_x) {
                        continue;
                    }
                }
                ++lookups_acc;
                if (((probes[p].certain_mask8 >> z) & 1U) != 0U) {
                    const uint32_t bp = (probes[p].value_lut8 >> z) & 1U;
                    cur_x &= (bp == 0U) ? probes[p].when_0_xmask8 : probes[p].when_1_xmask8;
                }
            }

            const bool end1 = (cur_x & tt) != 0U;
            const bool end0 = (cur_x & static_cast<uint8_t>(~tt & full_x)) != 0U;
            if (cur_x != 0U && (end1 != end0)) {
                ++cert_acc;
                const uint64_t ans = end1 ? 1ULL : 0ULL;
                csum = (csum * 1315423911ULL) ^ (ans + 1ULL);
            } else {
                ++abst_acc;
                csum = (csum * 1315423911ULL) ^ 7ULL;
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    out_stats->wall_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
    ) / repeat_iters;
    out_stats->certain_count = cert_acc / repeat_iters;
    out_stats->abstain_count = abst_acc / repeat_iters;
    out_stats->invalid_record_count = inv_acc / repeat_iters;
    out_stats->probe_lookups_charged = lookups_acc / repeat_iters;
    out_stats->checksum = csum;
    return 0;
}

} // extern "C"
