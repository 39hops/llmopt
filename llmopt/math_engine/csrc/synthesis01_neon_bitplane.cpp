// Synthesis 01 Item #5 — M3 Pro Ordinary C++ vs 64-Bit Bit-Planes vs ARM64 NEON Benchmark.
// Evaluates verified 2-track reachability (`any`), return (`ring`), and forced-switch (`forced`)
// machines across single requests (`B = 1`), irregular batches (`B = 7, 19, 37, 100`), and full
// batches (`B = 64, 256`) at sequence lengths `n in {64, 4096}` across `random`, `corridors`,
// and `branches`. Separates pre-packed bit-planes from live byte-to-bitplane packing (scalar vs
// ARM64 NEON bit-transpose) and absorbing-sink early exit.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define HAS_ARM_NEON 1
#else
#define HAS_ARM_NEON 0
#endif

using U = std::uint8_t;
using W = std::uint64_t;

struct Mask64 {
    W f[4];
};

static void check_rt(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

// Frozen verified transition tables from Procedures.lean (`AnyQ`, `RingQ`, `ForcedQ`, `SmallQ`):
static constexpr U T_any[64] = {
    1,2,3,0,2,2,0,0,3,0,3,0,0,0,0,0,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,
    1,1,1,1,2,2,2,2,3,3,3,3,0,0,0,0
};
static constexpr U O_any[4] = {1, 0, 1, 1};

static constexpr U T_forced[256] = {
    1,2,3,4,5,6,7,8,9,0,10,11,12,13,14,15,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,
    1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,
    1,2,3,4,2,2,4,4,3,4,3,4,4,4,4,4,
    1,5,9,12,1,5,9,12,1,5,9,12,1,5,9,12,
    1,6,10,15,1,6,10,15,1,6,10,15,1,6,10,15,
    1,5,9,12,2,6,0,13,3,7,10,14,4,8,11,15,
    1,6,10,15,2,6,11,15,3,8,10,15,4,8,11,15,
    1,1,1,1,5,5,5,5,9,9,9,9,12,12,12,12,
    1,1,1,1,6,6,6,6,10,10,10,10,15,15,15,15,
    1,2,3,4,6,6,8,8,10,11,10,11,15,15,15,15,
    1,5,9,12,5,5,12,12,9,12,9,12,12,12,12,12,
    1,6,10,15,5,6,14,15,9,13,10,15,12,13,14,15,
    1,5,9,12,6,6,13,13,10,14,10,14,15,15,15,15,
    1,6,10,15,6,6,15,15,10,15,10,15,15,15,15,15
};
static constexpr U O_Ring[16] = {1,0,1,0,1,0,1,0,1,1,1,1,1,1,1,1};
static constexpr U O_Forced[16] = {0,0,0,1,0,1,0,1,0,0,0,0,0,0,0,0};

static constexpr U T_small[208] = {
    1,2,3,4,5,1,6,7,8,0,1,9,10,11,12,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,
    1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,
    1,2,3,4,2,2,4,4,3,4,3,4,4,4,4,4,
    1,5,8,10,1,5,8,10,1,5,8,10,1,5,8,10,
    1,5,8,10,2,1,0,11,3,6,1,12,4,7,9,1,
    1,1,1,1,2,1,9,1,3,7,1,1,4,7,9,1,
    1,1,1,1,5,5,5,5,8,8,8,8,10,10,10,10,
    1,2,3,4,1,1,7,7,1,9,1,9,1,1,1,1,
    1,5,8,10,5,5,10,10,8,10,8,10,10,10,10,10,
    1,1,1,1,5,1,12,1,8,11,1,1,10,11,12,1,
    1,5,8,10,1,1,11,11,1,12,1,12,1,1,1,1
};
static constexpr U O_Small[13] = {0,0,0,1,0,1,1,0,0,0,0,0,0};

static inline U shift2(U x, U a) {
    return static_cast<U>(((0u - (x & 1u)) & a & 3u) | ((0u - (x >> 1u)) & (a >> 2u)));
}

template <int Task>
static inline U decode_ans(U x, U y) {
    if constexpr (Task == 0) {
        return static_cast<U>(x != 0);
    }
    bool ring = ((x & 1u) | (y & 2u)) != 0;
    return static_cast<U>(Task == 1 ? ring : (((x | y) != 0) && !ring));
}

static inline void bitplane_step(W& v0, W& v1, const Mask64& m) {
    W a = (v0 & m.f[0]) | (v1 & m.f[2]);
    W b = (v0 & m.f[1]) | (v1 & m.f[3]);
    v0 = a;
    v1 = b;
}

static inline constexpr Mask64 const_letter(unsigned x) {
    return {{0ULL - W(x & 1u), 0ULL - W((x >> 1u) & 1u), 0ULL - W((x >> 2u) & 1u), 0ULL - W((x >> 3u) & 1u)}};
}

// Fast ARM64 NEON 16-byte to 4x16-bit bit-plane extractor:
static inline Mask64 pack_chunk_neon(const U* step_bytes, std::size_t lanes) {
#if HAS_ARM_NEON
    if (lanes == 64) {
        alignas(16) static constexpr U kPow2[16] = {
            1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
        };
        uint8x16_t weights = vld1q_u8(kPow2);
        Mask64 out{{0, 0, 0, 0}};
        for (int blk = 0; blk < 4; ++blk) {
            uint8x16_t v = vld1q_u8(step_bytes + 16 * blk);
            for (int bit = 0; bit < 4; ++bit) {
                uint8x16_t mask_b = vdupq_n_u8(static_cast<U>(1u << bit));
                uint8x16_t hit = vandq_u8(vtstq_u8(v, mask_b), weights);
                unsigned lo8 = vaddlv_u8(vget_low_u8(hit));
                unsigned hi8 = vaddlv_u8(vget_high_u8(hit));
                W chunk16 = static_cast<W>(lo8 | (hi8 << 8));
                out.f[bit] |= (chunk16 << (16 * blk));
            }
        }
        return out;
    }
#endif
    Mask64 z{{0, 0, 0, 0}};
    for (std::size_t j = 0; j < lanes; ++j) {
        U b = step_bytes[j];
        z.f[0] |= W(b & 1u) << j;
        z.f[1] |= W((b >> 1u) & 1u) << j;
        z.f[2] |= W((b >> 2u) & 1u) << j;
        z.f[3] |= W((b >> 3u) & 1u) << j;
    }
    return z;
}

struct IrregularBatch {
    std::size_t B;
    std::size_t n;
    std::size_t chunks64;
    std::vector<U> lane_major;   // B * n
    std::vector<U> step_major;   // n * B
    std::vector<Mask64> prepacked;  // chunks64 * n

    IrregularBatch(std::size_t batch_size, std::size_t seq_len, int family, std::mt19937& g)
        : B(batch_size),
          n(seq_len),
          chunks64((batch_size + 63) / 64),
          lane_major(batch_size * seq_len),
          step_major(seq_len * batch_size),
          prepacked(chunks64 * seq_len) {
        for (std::size_t j = 0; j < B; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                U m = static_cast<U>(g() & 15u);
                if (family == 1) {
                    m = (g() & 1u) ? 9u : 6u;
                    if (i == 0 && (j % 3 != 0)) {
                        m &= 3u;
                    }
                    if (i + 1 == n && (j % 3 == 1)) {
                        m &= 12u;
                    }
                } else if (family == 2) {
                    m = static_cast<U>(m & (g() & 15u));
                    m |= static_cast<U>(1u << (((j + i) & 1u) ? 2u : 1u));
                }
                lane_major[j * n + i] = m;
                step_major[i * B + j] = m;
            }
        }
        for (std::size_t c = 0; c < chunks64; ++c) {
            std::size_t base_j = c * 64;
            std::size_t lanes = std::min<std::size_t>(64, B - base_j);
            for (std::size_t i = 0; i < n; ++i) {
                prepacked[c * n + i] = pack_chunk_neon(step_major.data() + i * B + base_j, lanes);
            }
        }
    }
};

static std::vector<U> reference_check(const IrregularBatch& d, int task) {
    std::vector<U> out(d.B, 0);
    for (std::size_t j = 0; j < d.B; ++j) {
        int a[2][2] = {{1, 0}, {0, 1}};
        for (std::size_t i = 0; i < d.n; ++i) {
            int b[2][2] = {{0, 0}, {0, 0}};
            U sym = d.lane_major[j * d.n + i];
            for (int st = 0; st < 2; ++st) {
                for (int x = 0; x < 2; ++x) {
                    for (int y = 0; y < 2; ++y) {
                        if ((sym >> (2 * x + y)) & 1u) {
                            b[st][y] = std::min(2, b[st][y] + a[st][x]);
                        }
                    }
                }
            }
            a[0][0] = b[0][0]; a[0][1] = b[0][1];
            a[1][0] = b[1][0]; a[1][1] = b[1][1];
        }
        int s = a[0][0] + a[1][1];
        int t = s + a[0][1] + a[1][0];
        if (task == 0) out[j] = static_cast<U>(t > 0);
        else if (task == 1) out[j] = static_cast<U>(s > 0);
        else out[j] = static_cast<U>(t > 0 && s == 0);
    }
    return out;
}

template <int Task>
static void run_ordinary_table(const IrregularBatch& d, std::vector<U>& out) {
    for (std::size_t j = 0; j < d.B; ++j) {
        const U* seq = d.lane_major.data() + j * d.n;
        unsigned q = 0;
        if constexpr (Task == 0) {
            for (std::size_t i = 0; i < d.n; ++i) q = T_any[16 * q + seq[i]];
            out[j] = O_any[q];
        } else if constexpr (Task == 1) {
            for (std::size_t i = 0; i < d.n; ++i) q = T_forced[16 * q + seq[i]];
            out[j] = O_Ring[q];
        } else {
            for (std::size_t i = 0; i < d.n; ++i) q = T_small[16 * q + seq[i]];
            out[j] = O_Small[q];
        }
    }
}

template <int Task>
static void run_ordinary_early_stop(const IrregularBatch& d, std::vector<U>& out) {
    for (std::size_t j = 0; j < d.B; ++j) {
        const U* seq = d.lane_major.data() + j * d.n;
        U a = (Task == 0) ? 3u : 1u;
        U b = (Task == 0) ? 0u : 2u;
        for (std::size_t i = 0; i < d.n && (a | b); ++i) {
            U m = seq[i];
            a = shift2(a, m);
            if constexpr (Task != 0) {
                b = shift2(b, m);
            }
        }
        out[j] = decode_ans<Task>(a, b);
    }
}

template <int Task>
static void run_neon_byte_lanes(const IrregularBatch& d, std::vector<U>& out) {
    std::size_t j = 0;
#if HAS_ARM_NEON
    uint8x16_t b0 = vdupq_n_u8(1);
    uint8x16_t b1 = vdupq_n_u8(2);
    uint8x16_t b2 = vdupq_n_u8(4);
    uint8x16_t b3 = vdupq_n_u8(8);
    for (; j + 16 <= d.B; j += 16) {
        uint8x16_t a = vdupq_n_u8(Task == 0 ? 3 : 1);
        uint8x16_t b = vdupq_n_u8(Task == 0 ? 0 : 2);
        for (std::size_t i = 0; i < d.n; ++i) {
            uint8x16_t m = vld1q_u8(d.step_major.data() + i * d.B + j);
            uint8x16_t a0 = vtstq_u8(a, b0);
            uint8x16_t a1 = vtstq_u8(a, b1);
            uint8x16_t na0 = vandq_u8(vorrq_u8(vandq_u8(a0, vtstq_u8(m, b0)), vandq_u8(a1, vtstq_u8(m, b2))), b0);
            uint8x16_t na1 = vandq_u8(vorrq_u8(vandq_u8(a0, vtstq_u8(m, b1)), vandq_u8(a1, vtstq_u8(m, b3))), b1);
            a = vorrq_u8(na0, na1);
            if constexpr (Task != 0) {
                uint8x16_t c0 = vtstq_u8(b, b0);
                uint8x16_t c1 = vtstq_u8(b, b1);
                uint8x16_t nb0 = vandq_u8(vorrq_u8(vandq_u8(c0, vtstq_u8(m, b0)), vandq_u8(c1, vtstq_u8(m, b2))), b0);
                uint8x16_t nb1 = vandq_u8(vorrq_u8(vandq_u8(c0, vtstq_u8(m, b1)), vandq_u8(c1, vtstq_u8(m, b3))), b1);
                b = vorrq_u8(nb0, nb1);
            }
            if (vmaxvq_u8(vorrq_u8(a, b)) == 0) {
                break;
            }
        }
        alignas(16) U a_buf[16], b_buf[16];
        vst1q_u8(a_buf, a);
        vst1q_u8(b_buf, b);
        for (int k = 0; k < 16; ++k) {
            out[j + k] = decode_ans<Task>(a_buf[k], b_buf[k]);
        }
    }
#endif
    for (; j < d.B; ++j) {
        U a = (Task == 0) ? 3u : 1u;
        U b = (Task == 0) ? 0u : 2u;
        for (std::size_t i = 0; i < d.n && (a | b); ++i) {
            U m = d.step_major[i * d.B + j];
            a = shift2(a, m);
            if constexpr (Task != 0) {
                b = shift2(b, m);
            }
        }
        out[j] = decode_ans<Task>(a, b);
    }
}

template <int Task, bool Prepacked, bool EarlySink>
static void run_bitplane64(const IrregularBatch& d, std::vector<U>& out) {
    for (std::size_t c = 0; c < d.chunks64; ++c) {
        std::size_t base_j = c * 64;
        std::size_t lanes = std::min<std::size_t>(64, d.B - base_j);
        W lane_mask = (lanes == 64) ? ~0ULL : ((1ULL << lanes) - 1ULL);

        W res_bits = 0;
        if constexpr (Task == 0) {
            W x0 = lane_mask, y0 = lane_mask;
            for (std::size_t i = 0; i < d.n; ++i) {
                Mask64 m = Prepacked ? d.prepacked[c * d.n + i]
                                     : pack_chunk_neon(d.step_major.data() + i * d.B + base_j, lanes);
                bitplane_step(x0, y0, m);
                if constexpr (EarlySink) {
                    if ((x0 | y0) == 0) break;
                }
            }
            res_bits = (x0 | y0) & lane_mask;
        } else {
            // Track 0->* (letter 1) and Track 1->* (letter 2), plus general any (if Task == 2):
            W x1 = lane_mask, y1 = lane_mask;
            W x2 = lane_mask, y2 = lane_mask;
            bitplane_step(x1, y1, const_letter(1));
            bitplane_step(x2, y2, const_letter(2));
            W xa = lane_mask, ya = lane_mask;

            for (std::size_t i = 0; i < d.n; ++i) {
                Mask64 m = Prepacked ? d.prepacked[c * d.n + i]
                                     : pack_chunk_neon(d.step_major.data() + i * d.B + base_j, lanes);
                bitplane_step(x1, y1, m);
                bitplane_step(x2, y2, m);
                if constexpr (Task == 2) {
                    bitplane_step(xa, ya, m);
                }
                if constexpr (EarlySink) {
                    W live = x1 | y1 | x2 | y2 | (Task == 2 ? (xa | ya) : 0ULL);
                    if (live == 0) break;
                }
            }
            bitplane_step(x1, y1, const_letter(1));
            bitplane_step(x2, y2, const_letter(4));
            W ring_bits = (x1 | y1 | x2 | y2) & lane_mask;
            if constexpr (Task == 1) {
                res_bits = ring_bits;
            } else {
                W any_bits = (xa | ya) & lane_mask;
                res_bits = any_bits ^ ring_bits;
            }
        }

        for (std::size_t k = 0; k < lanes; ++k) {
            out[base_j + k] = static_cast<U>((res_bits >> k) & 1ULL);
        }
    }
}

int main(int argc, char** argv) {
    std::mt19937 g(260125);
    // 1. Verify irregular batch sizes B in {1, 7, 19, 37, 64, 100, 256} and lengths {5, 64, 513}:
    std::size_t verified_words = 0;
    for (std::size_t B : {1ULL, 7ULL, 19ULL, 37ULL, 64ULL, 100ULL, 256ULL}) {
        for (std::size_t n : {5ULL, 64ULL, 513ULL}) {
            for (int fam = 0; fam < 3; ++fam) {
                IrregularBatch batch(B, n, fam, g);
                std::vector<U> out(B);
                for (int task = 0; task < 3; ++task) {
                    auto ref = reference_check(batch, task);
                    auto check_arm = [&](auto fn) {
                        std::fill(out.begin(), out.end(), 255);
                        fn(batch, out);
                        check_rt(out == ref, "Synthesis 01 M3 Pro arm parity mismatch");
                    };
                    if (task == 0) {
                        check_arm(run_ordinary_table<0>);
                        check_arm(run_ordinary_early_stop<0>);
                        check_arm(run_neon_byte_lanes<0>);
                        check_arm(run_bitplane64<0, true, false>);
                        check_arm(run_bitplane64<0, false, false>);
                        check_arm(run_bitplane64<0, false, true>);
                    } else if (task == 1) {
                        check_arm(run_ordinary_table<1>);
                        check_arm(run_ordinary_early_stop<1>);
                        check_arm(run_neon_byte_lanes<1>);
                        check_arm(run_bitplane64<1, true, false>);
                        check_arm(run_bitplane64<1, false, false>);
                        check_arm(run_bitplane64<1, false, true>);
                    } else {
                        check_arm(run_ordinary_table<2>);
                        check_arm(run_ordinary_early_stop<2>);
                        check_arm(run_neon_byte_lanes<2>);
                        check_arm(run_bitplane64<2, true, false>);
                        check_arm(run_bitplane64<2, false, false>);
                        check_arm(run_bitplane64<2, false, true>);
                    }
                }
                verified_words += B;
            }
        }
    }

    if (argc >= 2 && std::string(argv[1]) == "verify") {
        std::cout << "{\"verified_irregular_words\":" << verified_words
                  << ",\"arm_neon_enabled\":" << HAS_ARM_NEON << "}\n";
        return 0;
    }

    // 2. Benchmark across single-request (B=1), irregular batch (B=19, B=100), and B=64 at n=64 & n=4096:
    std::cout << "task,family,B,n,arm,ns_batch,ns_per_word\n";
    for (std::size_t B : {1ULL, 19ULL, 64ULL, 100ULL}) {
        for (std::size_t n : {64ULL, 4096ULL}) {
            for (int fam : {0, 1, 2}) {
                IrregularBatch d(B, n, fam, g);
                auto ref0 = reference_check(d, 0);
                std::vector<U> out(B);
                using Runner = void (*)(const IrregularBatch&, std::vector<U>&);
                std::vector<std::pair<const char*, Runner>> arms = {
                    {"ordinary_table_cpp", run_ordinary_table<0>},
                    {"ordinary_early_stop_cpp", run_ordinary_early_stop<0>},
                    {"neon_byte_lanes_u8x16", run_neon_byte_lanes<0>},
                    {"bitplane64_prepacked", run_bitplane64<0, true, false>},
                    {"bitplane64_live_pack_no_stop", run_bitplane64<0, false, false>},
                    {"bitplane64_fused_neon_pack_sink", run_bitplane64<0, false, true>},
                };
                int reps = std::max(8, static_cast<int>(160000 / (n * std::max<std::size_t>(1, B / 16))));
                for (const auto& [name, fn] : arms) {
                    std::vector<double> samples;
                    samples.reserve(7);
                    for (int r = 0; r < 7; ++r) {
                        auto t0 = std::chrono::steady_clock::now();
                        for (int it = 0; it < reps; ++it) {
                            asm volatile("" ::: "memory");
                            fn(d, out);
                        }
                        double ns = std::chrono::duration<double, std::nano>(
                                        std::chrono::steady_clock::now() - t0
                                    ).count() /
                                    reps;
                        check_rt(out == ref0, "benchmark arm output mismatch");
                        samples.push_back(ns);
                    }
                    std::sort(samples.begin(), samples.end());
                    double med = samples[3];
                    std::cout << "any," << fam << ',' << B << ',' << n << ',' << name << ','
                              << std::fixed << std::setprecision(2) << med << ',' << (med / B) << '\n';
                }
            }
        }
    }
    return 0;
}
