// Build 01 Silicon Addendum — M3 Pro Scalar & ARM64 NEON C++20 Switchboard Planner.
// Replays all 1,152 full-code episodes & 23,444 live-mask updates bit-for-bit against the
// Python reference, timing belief updates and question selection separately, and comparing
// scoring multiple worlds per instruction (Strategy 2) vs scoring multiple questions per
// instruction (Strategy 3) with exact 64-bit wide intermediates.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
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

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

struct alignas(16) Block {
    u16 x[8];
};

struct alignas(64) Plan {
    // World-major layout for world-parallel NEON (mask[j][reply].x[code]):
    Block mask[12][2];
    // Question-major layout for question-parallel NEON (qmask[code][0..15], last 4 padded 0):
    alignas(16) u16 qmask_yes[8][16];
};

struct Step {
    int a;
    int k;
    int r;
    int expected;
};

struct Trial {
    int plan;
    u16 initial;
    std::vector<Step> steps;
};

struct State {
    Block d[6];  // 6 * 8 * 2 = 96 bytes of domain masks
    unsigned alive;  // 8-bit live code mask
};

static void check_rt(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

struct Workload {
    std::vector<Trial> input;
    Plan plans[24]{};
    int updates = 0;

    void load_from_file(const std::string& path) {
        std::ifstream f(path);
        check_rt(f.is_open(), "failed to open input.txt");
        int n = 0;
        f >> n;
        check_rt(n == 24, "expected 24 plans");
        updates = 0;
        input.clear();
        for (int p = 0; p < n; ++p) {
            int sd = 0, k = 0;
            f >> sd >> k;
            check_rt(sd == 52000 + p && k == 12, "bad plan header");
            for (int j = 0; j < 12; ++j) {
                for (int i = 0; i < 8; ++i) {
                    int col = 0;
                    f >> col;
                    check_rt(col >= 0 && col < 4, "bad feature column");
                    plans[p].mask[j][0].x[i] = 0;
                    plans[p].mask[j][1].x[i] = 0;
                    for (int z = 0; z < 16; ++z) {
                        plans[p].mask[j][(z >> col) & 1].x[i] |= static_cast<u16>(1u << z);
                    }
                }
            }
            for (int i = 0; i < 8; ++i) {
                for (int j = 0; j < 16; ++j) {
                    plans[p].qmask_yes[i][j] = (j < 12) ? plans[p].mask[j][1].x[i] : 0;
                }
            }
            for (int t = 0; t < 48; ++t) {
                int b = 0, h = 0;
                f >> b >> h;
                check_rt(b == t % 2 && h > 0 && h <= 72, "bad trial header");
                Trial e{p, 0, {}};
                for (int s = 1; s < 16; ++s) {
                    if (!b || std::popcount(static_cast<unsigned>(s)) == 1 ||
                        s == 3 || s == 5 || s == 10 || s == 12 || s == 15) {
                        e.initial |= static_cast<u16>(1u << s);
                    }
                }
                for (int j = 0; j < h; ++j) {
                    Step a{};
                    f >> a.a >> a.k >> a.r >> a.expected;
                    check_rt(
                        f.good() && unsigned(a.a) < 6 && unsigned(a.k) < 12 &&
                            unsigned(a.r) < 2 && unsigned(a.expected) < 256,
                        "bad step entry"
                    );
                    e.steps.push_back(a);
                    ++updates;
                }
                input.push_back(std::move(e));
            }
        }
        check_rt(input.size() == 1152 && updates == 23444, "unexpected episode/update count");
    }
};

inline State init_state(u16 m) {
    State s{};
    for (auto& r : s.d) {
        for (auto& v : r.x) {
            v = m;
        }
    }
    s.alive = 255u;
    return s;
}

template <int K>
inline void apply_step(State& s, int a, const Block& m) {
    auto& r = s.d[a];
    if constexpr (K == 0 || !HAS_ARM_NEON) {
        unsigned v = 0;
        for (int i = 0; i < 8; ++i) {
            r.x[i] &= m.x[i];
            v |= static_cast<unsigned>(r.x[i] != 0) << i;
        }
        s.alive &= v;
    } else {
#if HAS_ARM_NEON
        alignas(16) static constexpr u16 kBits[8] = {1, 2, 4, 8, 16, 32, 64, 128};
        uint16x8_t dom = vld1q_u16(r.x);
        uint16x8_t keep = vld1q_u16(m.x);
        uint16x8_t rev = vandq_u16(dom, keep);
        vst1q_u16(r.x, rev);
        uint16x8_t nz = vtstq_u16(rev, rev);
        unsigned live_bits = vaddvq_u16(vandq_u16(nz, vld1q_u16(kBits)));
        s.alive &= live_bits;
#endif
    }
}

// Strategy 0: Scalar baseline
// Strategy 1: Scalar with hoisted ways[a][i]
// Strategy 2: ARM64 NEON scoring 8 worlds per instruction (world-parallel)
// Strategy 3: ARM64 NEON scoring 8..12 questions per instruction (question-parallel)
template <int Strategy>
int next_query(const State& s, const Plan& p) {
    if (std::popcount(s.alive) < 2) {
        return -1;
    }
    unsigned ids[8]{};
    unsigned n = 0;
    for (unsigned z = s.alive; z; z &= z - 1) {
        ids[n++] = std::countr_zero(z);
    }

    u32 mass[8]{};
    u32 ways[6][8]{};
    for (unsigned k = 0; k < n; ++k) {
        int i = static_cast<int>(ids[k]);
        u32 t = 1;
        for (const auto& r : s.d) {
            t *= static_cast<u32>(std::popcount(static_cast<unsigned>(r.x[i])));
        }
        mass[i] = t;
        if constexpr (Strategy >= 2) {
            for (int a = 0; a < 6; ++a) {
                ways[a][i] = t / static_cast<u32>(std::popcount(static_cast<unsigned>(s.d[a].x[i])));
            }
        }
    }

    u64 best = 0;
    u64 bal = 0;
    int pick = -1;

    for (int a = 0; a < 6; ++a) {
        if constexpr (Strategy == 1) {
            for (unsigned k = 0; k < n; ++k) {
                int i = static_cast<int>(ids[k]);
                ways[a][i] = mass[i] / static_cast<u32>(std::popcount(static_cast<unsigned>(s.d[a].x[i])));
            }
        }

#if HAS_ARM_NEON
        if constexpr (Strategy == 2) {
            // World-parallel NEON: all 8 world lanes sit in one 128-bit register!
            // Inactive worlds have ways[a][i] == 0 and mass[i] == 0, so summing all 8 lanes is exact!
            uint16x8_t dom_vec = vld1q_u16(s.d[a].x);
            uint32x4_t ways_lo = vld1q_u32(ways[a]);
            uint32x4_t ways_hi = vld1q_u32(ways[a] + 4);
            uint32x4_t mass_lo = vld1q_u32(mass);
            uint32x4_t mass_hi = vld1q_u32(mass + 4);
            u64 total_mass = vaddlvq_u32(mass_lo) + vaddlvq_u32(mass_hi);

            for (int j = 0; j < 12; ++j) {
                uint16x8_t m_yes = vandq_u16(dom_vec, vld1q_u16(p.mask[j][1].x));
                // Popcount each of the 8 u16 world lanes in 2 NEON instructions:
                uint16x8_t cnt16 = vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(m_yes)));
                uint32x4_t cnt_lo = vmovl_u16(vget_low_u16(cnt16));
                uint32x4_t cnt_hi = vmovl_high_u16(cnt16);

                // Exact 32x32 -> 64-bit y_i = ways_i * cnt_i across all 8 worlds:
                uint64x2_t y0 = vmull_u32(vget_low_u32(ways_lo), vget_low_u32(cnt_lo));
                uint64x2_t y1 = vmull_high_u32(ways_lo, cnt_lo);
                uint64x2_t y2 = vmull_u32(vget_low_u32(ways_hi), vget_low_u32(cnt_hi));
                uint64x2_t y3 = vmull_high_u32(ways_hi, cnt_hi);

                uint64x2_t y_sum01 = vaddq_u64(y0, y1);
                uint64x2_t y_sum23 = vaddq_u64(y2, y3);
                uint64x2_t y_sum = vaddq_u64(y_sum01, y_sum23);
                u64 Y = vgetq_lane_u64(y_sum, 0) + vgetq_lane_u64(y_sum, 1);
                u64 N = total_mass - Y;
                if (!Y || !N) {
                    continue;
                }

                // Exact 64-bit same = sum_i y_i * (mass_i - y_i):
                // Since y_i <= mass_i <= 15^6 = 11,390,625 < 2^24, y_i fits in u32 too!
                uint32x4_t y32_lo = vcombine_u32(vmovn_u64(y0), vmovn_u64(y1));
                uint32x4_t y32_hi = vcombine_u32(vmovn_u64(y2), vmovn_u64(y3));
                uint32x4_t no32_lo = vsubq_u32(mass_lo, y32_lo);
                uint32x4_t no32_hi = vsubq_u32(mass_hi, y32_hi);

                uint64x2_t s0 = vmull_u32(vget_low_u32(y32_lo), vget_low_u32(no32_lo));
                uint64x2_t s1 = vmull_high_u32(y32_lo, no32_lo);
                uint64x2_t s2 = vmull_u32(vget_low_u32(y32_hi), vget_low_u32(no32_hi));
                uint64x2_t s3 = vmull_high_u32(y32_hi, no32_hi);
                uint64x2_t s_tot = vaddq_u64(vaddq_u64(s0, s1), vaddq_u64(s2, s3));
                u64 same = vgetq_lane_u64(s_tot, 0) + vgetq_lane_u64(s_tot, 1);

                u64 score = Y * N - same;
                u64 b_val = std::min(Y, N);
                if (pick < 0 || score > best || (score == best && b_val > bal)) {
                    pick = 12 * a + j;
                    best = score;
                    bal = b_val;
                }
            }
            continue;
        }

        if constexpr (Strategy == 3) {
            // Question-parallel NEON: score all 12 questions (in two 8-lane NEON vectors)
            // simultaneously per active world k, using exact wide 64-bit accumulators!
            uint64x2_t Y_acc[6] = {
                vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0),
                vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0)
            };
            uint64x2_t same_acc[6] = {
                vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0),
                vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0)
            };
            u64 total_mass = 0;

            for (unsigned k = 0; k < n; ++k) {
                int i = static_cast<int>(ids[k]);
                total_mass += mass[i];
                uint16x8_t dom_b = vdupq_n_u16(s.d[a].x[i]);
                uint32x4_t w_b = vdupq_n_u32(ways[a][i]);
                uint32x4_t m_b = vdupq_n_u32(mass[i]);

                // Questions 0..7 in one 128-bit popcount!
                uint16x8_t q0_7 = vandq_u16(dom_b, vld1q_u16(p.qmask_yes[i]));
                uint16x8_t c0_7 = vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(q0_7)));
                uint32x4_t c0_3 = vmulq_u32(w_b, vmovl_u16(vget_low_u16(c0_7)));
                uint32x4_t c4_7 = vmulq_u32(w_b, vmovl_high_u16(c0_7));
                uint32x4_t no0_3 = vsubq_u32(m_b, c0_3);
                uint32x4_t no4_7 = vsubq_u32(m_b, c4_7);

                Y_acc[0] = vaddw_u32(Y_acc[0], vget_low_u32(c0_3));
                Y_acc[1] = vaddw_high_u32(Y_acc[1], c0_3);
                Y_acc[2] = vaddw_u32(Y_acc[2], vget_low_u32(c4_7));
                Y_acc[3] = vaddw_high_u32(Y_acc[3], c4_7);

                same_acc[0] = vmlal_u32(same_acc[0], vget_low_u32(c0_3), vget_low_u32(no0_3));
                same_acc[1] = vmlal_high_u32(same_acc[1], c0_3, no0_3);
                same_acc[2] = vmlal_u32(same_acc[2], vget_low_u32(c4_7), vget_low_u32(no4_7));
                same_acc[3] = vmlal_high_u32(same_acc[3], c4_7, no4_7);

                // Questions 8..11 in half-register popcount!
                uint16x4_t q8_11 = vand_u16(vget_low_u16(dom_b), vld1_u16(p.qmask_yes[i] + 8));
                uint16x4_t c8_11_16 = vpaddl_u8(vcnt_u8(vreinterpret_u8_u16(q8_11)));
                uint32x4_t c8_11 = vmulq_u32(w_b, vmovl_u16(c8_11_16));
                uint32x4_t no8_11 = vsubq_u32(m_b, c8_11);

                Y_acc[4] = vaddw_u32(Y_acc[4], vget_low_u32(c8_11));
                Y_acc[5] = vaddw_high_u32(Y_acc[5], c8_11);
                same_acc[4] = vmlal_u32(same_acc[4], vget_low_u32(c8_11), vget_low_u32(no8_11));
                same_acc[5] = vmlal_high_u32(same_acc[5], c8_11, no8_11);
            }

            alignas(16) u64 Y_arr[12];
            alignas(16) u64 same_arr[12];
            for (int blk = 0; blk < 6; ++blk) {
                vst1q_u64(Y_arr + 2 * blk, Y_acc[blk]);
                vst1q_u64(same_arr + 2 * blk, same_acc[blk]);
            }

            for (int j = 0; j < 12; ++j) {
                u64 Y = Y_arr[j];
                u64 N = total_mass - Y;
                if (!Y || !N) {
                    continue;
                }
                u64 score = Y * N - same_arr[j];
                u64 b_val = std::min(Y, N);
                if (pick < 0 || score > best || (score == best && b_val > bal)) {
                    pick = 12 * a + j;
                    best = score;
                    bal = b_val;
                }
            }
            continue;
        }
#endif

        for (int j = 0; j < 12; ++j) {
            u64 Y = 0;
            u64 N = 0;
            u64 same = 0;
            for (unsigned k = 0; k < n; ++k) {
                int i = static_cast<int>(ids[k]);
                u16 m = s.d[a].x[i];
                u32 w = (Strategy == 0)
                            ? (mass[i] / static_cast<u32>(std::popcount(static_cast<unsigned>(m))))
                            : ways[a][i];
                u64 y = static_cast<u64>(w) *
                        static_cast<u64>(std::popcount(static_cast<unsigned>(m & p.mask[j][1].x[i])));
                u64 no = mass[i] - y;
                Y += y;
                N += no;
                same += y * no;
            }
            if (!Y || !N) {
                continue;
            }
            u64 score = Y * N - same;
            u64 b_val = std::min(Y, N);
            if (pick < 0 || score > best || (score == best && b_val > bal)) {
                pick = 12 * a + j;
                best = score;
                bal = b_val;
            }
        }
    }
    return pick;
}

template <int K, int P, bool Test>
__attribute__((noinline)) u64 sweep(const Workload& wl) {
    u64 h = 0;
    for (const auto& e : wl.input) {
        auto s = init_state(e.initial);
        const auto& p = wl.plans[e.plan];
        for (const auto& z : e.steps) {
            int j = z.a * 12 + z.k;
            if constexpr (P >= 0) {
                int pick = next_query<P>(s, p);
                if constexpr (Test) {
                    check_rt(pick == j, "next_query deviated from Python reference action");
                }
                if (pick < 0) {
                    throw std::runtime_error("unexpected halt");
                }
                j = pick;
            }
            apply_step<K>(s, j / 12, p.mask[j % 12][z.r]);
            if constexpr (Test) {
                check_rt(s.alive == static_cast<unsigned>(z.expected), "live mask deviated from Python reference");
            }
            h = (h << 5) - h + s.alive;
        }
        if constexpr (P >= 0) {
            int pick = next_query<P>(s, p);
            if constexpr (Test) {
                check_rt(pick == -1, "final stopping condition deviated from Python reference");
            }
            h += static_cast<unsigned>(pick + 1);
        }
    }
    return h;
}

static void fuzz_verify(const Workload& wl) {
    std::mt19937 rng(121255);
    for (int t = 0; t < 2000; ++t) {
        State s0 = init_state(static_cast<u16>(rng() | 1u));
        State s1 = s0;
        for (int r = 0; r < 64; ++r) {
            Block q{};
            for (auto& x : q.x) {
                x = static_cast<u16>(rng());
            }
            int a = static_cast<int>(rng() % 6);
            apply_step<0>(s0, a, q);
            apply_step<1>(s1, a, q);
            check_rt(s0.alive == s1.alive, "NEON filter alive mismatch in fuzz");
            for (int i = 0; i < 8; ++i) {
                check_rt(s0.d[a].x[i] == s1.d[a].x[i], "NEON filter domain mismatch in fuzz");
            }
        }
    }

    std::mt19937 gen(9831);
    for (int t = 0; t < 10000; ++t) {
        State s = init_state(65534u);
        const auto& p = wl.plans[gen() % 24];
        int count = static_cast<int>(gen() % 32);
        for (int j = 0; j < count; ++j) {
            apply_step<0>(s, static_cast<int>(gen() % 6), p.mask[gen() % 12][gen() % 2]);
        }
        int best0 = next_query<0>(s, p);
        check_rt(next_query<1>(s, p) == best0, "hoist scalar mismatch");
        check_rt(next_query<2>(s, p) == best0, "world-parallel NEON mismatch");
        check_rt(next_query<3>(s, p) == best0, "question-parallel NEON mismatch");
    }
}

int main(int argc, char** argv) {
    check_rt(argc >= 2, "usage: ad225q_neon_engine <input.txt> [test|rounds_seed]");
    Workload wl;
    wl.load_from_file(argv[1]);
    fuzz_verify(wl);

    using Fn = u64 (*)(const Workload&);
    struct Arm {
        const char* name;
        Fn test_fn;
        Fn run_fn;
        int reps;
    };
    std::vector<Arm> arms = {
        {"filter_scalar", sweep<0, -1, true>, sweep<0, -1, false>, 220},
        {"filter_neon_u16x8", sweep<1, -1, true>, sweep<1, -1, false>, 220},
        {"planner_scalar", sweep<0, 0, true>, sweep<0, 0, false>, 4},
        {"planner_hoist_scalar", sweep<0, 1, true>, sweep<0, 1, false>, 4},
        {"planner_hoist_neon_filter", sweep<1, 1, true>, sweep<1, 1, false>, 4},
        {"planner_world_neon_u16x8", sweep<1, 2, true>, sweep<1, 2, false>, 4},
        {"planner_question_neon_u64x2", sweep<1, 3, true>, sweep<1, 3, false>, 4},
    };

    u64 expected = arms.front().test_fn(wl);
    for (const auto& a : arms) {
        check_rt(a.test_fn(wl) == expected && a.run_fn(wl) == expected, "checksum parity failed");
    }

    if (argc >= 3 && std::string(argv[2]) == "test") {
        std::cout << "{\"verified_episodes\":" << wl.input.size()
                  << ",\"verified_updates\":" << wl.updates
                  << ",\"checksum\":" << expected
                  << ",\"arm_neon_enabled\":" << HAS_ARM_NEON << "}\n";
        return 0;
    }

    unsigned rng_seed = (argc >= 3) ? static_cast<unsigned>(std::stoul(argv[2])) : 25u;
    std::mt19937 rng(rng_seed);
    std::cout << "round,arm,ns_update,us_episode\n";
    for (int repeat = 0; repeat < 11; ++repeat) {
        std::shuffle(arms.begin(), arms.end(), rng);
        for (const auto& a : arms) {
            auto start = std::chrono::steady_clock::now();
            for (int j = 0; j < a.reps; ++j) {
                asm volatile("" ::: "memory");
                check_rt(a.run_fn(wl) == expected, "timed run checksum mismatch");
            }
            double ns = std::chrono::duration<double, std::nano>(
                            std::chrono::steady_clock::now() - start
                        ).count() /
                        a.reps;
            std::cout << repeat << ',' << a.name << ',' << std::fixed << std::setprecision(4)
                      << (ns / wl.updates) << ',' << (ns / 1000.0 / wl.input.size()) << '\n';
        }
    }
    return 0;
}
