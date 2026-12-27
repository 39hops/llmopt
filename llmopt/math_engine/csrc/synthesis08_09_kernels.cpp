// Synthesis 08 & Synthesis 09 Native C++20 Kernels (`-O3 -std=c++20 -Wall -Wextra -Werror`)
//
// Provides three zero-stack-bloat native instruments:
//   1. `s08_exact_min_linear_width`: Exhaustive bitmask subset enumerator for `N <= 5` (`d in {1,2,3}`)
//      computing the mathematically EXACT minimum linear recoverable width `M_d(F^c)` across an
//      arbitrary set of jump matrices `{B_0, ..., B_{K-1}}` without heuristic local-search bounds,
//      returning an explicit `uint32_t` witness row-set mask when `M <= max_m`.
//   2. `s08_bench_matched_horizons`: Matched-horizon native C++20 execution benchmark comparing:
//        - Mode 0: Certified period-reduced physical dyadic `L2` (+ optional `step1`)
//        - Mode 1: Direct precomposed horizon map `G^H = (A_H, b_H)` (separating compose_ns vs exec_ns)
//        - Mode 2: Resident single-clock redundant encoded state (`M >= N`, `1` pass/active level)
//        - Mode 3: Resident fixed-basis desynchronized component-local schedule (`M = N`, multi-pass)
//        - Mode 4: Full per-query `Encode -> Component-Local Sparse Passes -> Decode` conversion
//   3. `s09_eval_coupled_fsm_all_inputs`: Fast exhaustive `2^N`-state evaluator for anonymous
//      interacting finite binary machines under `(link, tick)` transmission masks across all 4
//      Synthesis 09 Track A contracts (`1 bit`, `1 component`, `entire endpoint`, `full trajectory`).

#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {

// ============================================================================
// 1. S08.3: Exact Small-Block Exhaustive Dual-Subset Width Enumerator (N <= 5)
// ============================================================================

static inline bool mask_spans_n(const uint32_t* elems, uint32_t m, uint32_t n_dim) {
    if (m < n_dim) {
        return false;
    }
    uint32_t basis[6] = {0, 0, 0, 0, 0, 0};
    uint32_t rank = 0;
    for (uint32_t i = 0; i < m; ++i) {
        uint32_t v = elems[i];
        for (uint32_t b = 0; b < n_dim; ++b) {
            if ((v >> b) & 1U) {
                if (basis[b] != 0U) {
                    v ^= basis[b];
                } else {
                    basis[b] = v;
                    ++rank;
                    if (rank == n_dim) {
                        return true;
                    }
                    break;
                }
            }
        }
    }
    return rank == n_dim;
}

static inline bool check_subset_closed(
    const uint32_t* elems,
    uint32_t m,
    uint32_t n_dim,
    uint32_t d_read,
    uint32_t sub_mask,
    uint32_t req_union
) {
    if (!mask_spans_n(elems, m, n_dim)) {
        return false;
    }
    uint32_t span_d = sub_mask;
    if (d_read >= 2U) {
        for (uint32_t i = 0; i < m; ++i) {
            const uint32_t ui = elems[i];
            for (uint32_t j = i + 1; j < m; ++j) {
                const uint32_t uij = ui ^ elems[j];
                span_d |= (1U << (uij - 1U));
                if (d_read >= 3U) {
                    for (uint32_t k = j + 1; k < m; ++k) {
                        const uint32_t uijk = uij ^ elems[k];
                        if (uijk != 0U) {
                            span_d |= (1U << (uijk - 1U));
                        }
                    }
                }
            }
        }
    }
    return (req_union & ~span_d) == 0U;
}

struct ExactSearchCtx {
    uint32_t n_dim;
    uint32_t num_nonzero;
    uint32_t d_read;
    uint32_t target_m;
    const uint32_t* req_img; // length 32, 1-indexed bitmasks in [0 .. num_nonzero-1]
    uint32_t elems[16];
    uint32_t found_mask;
    uint64_t subsets_checked;
};

static bool dfs_exact_subset(
    ExactSearchCtx& ctx,
    uint32_t start_val,
    uint32_t depth,
    uint32_t sub_mask,
    uint32_t req_union
) {
    if (depth == ctx.target_m) {
        ++ctx.subsets_checked;
        if (check_subset_closed(ctx.elems, ctx.target_m, ctx.n_dim, ctx.d_read, sub_mask, req_union)) {
            ctx.found_mask = sub_mask;
            return true;
        }
        return false;
    }
    const uint32_t rem = ctx.target_m - depth;
    const uint32_t max_v = ctx.num_nonzero - rem + 1U;
    for (uint32_t v = start_val; v <= max_v; ++v) {
        ctx.elems[depth] = v;
        const uint32_t bit = 1U << (v - 1U);
        if (dfs_exact_subset(ctx, v + 1U, depth + 1U, sub_mask | bit, req_union | ctx.req_img[v])) {
            return true;
        }
    }
    return false;
}

// `jump_t_cols`: `num_jumps * n_dim` `uint32_t` entries where `jump_t_cols[q * n_dim + j]` is
// column `j` of `B_q^T` (i.e. row `j` of `B_q`!) as an `n_dim`-bit mask.
int32_t s08_exact_min_linear_width(
    uint32_t n_dim,
    uint32_t num_jumps,
    const uint32_t* jump_t_cols,
    uint32_t d_read,
    uint32_t max_search_m,
    uint32_t* out_min_m,
    uint32_t* out_witness_mask,
    uint64_t* out_subsets_checked
) {
    if (n_dim == 0U || n_dim > 5U || d_read < 1U || d_read > 3U ||
        jump_t_cols == nullptr || out_min_m == nullptr ||
        out_witness_mask == nullptr || out_subsets_checked == nullptr) {
        return -1;
    }
    const uint32_t num_nz = (1U << n_dim) - 1U;
    uint32_t req_img[32];
    std::memset(req_img, 0, sizeof(req_img));

    for (uint32_t v = 1U; v <= num_nz; ++v) {
        uint32_t mask_acc = 0U;
        for (uint32_t q = 0U; q < num_jumps; ++q) {
            const uint32_t* cols_q = jump_t_cols + q * n_dim;
            uint32_t img = 0U;
            uint32_t tmp = v;
            while (tmp != 0U) {
                const uint32_t b = static_cast<uint32_t>(std::countr_zero(tmp));
                img ^= cols_q[b];
                tmp &= (tmp - 1U);
            }
            if (img != 0U) {
                mask_acc |= (1U << (img - 1U));
            }
        }
        req_img[v] = mask_acc;
    }

    // For d == 1, exact minimum width is smallest union of B^T-closures that spans GF(2)^n_dim:
    if (d_read == 1U) {
        uint32_t closure[32];
        std::memset(closure, 0, sizeof(closure));
        for (uint32_t v = 1U; v <= num_nz; ++v) {
            uint32_t cl = (1U << (v - 1U));
            bool changed = true;
            while (changed) {
                changed = false;
                uint32_t next_cl = cl;
                uint32_t tmp = cl;
                while (tmp != 0U) {
                    const uint32_t idx = static_cast<uint32_t>(std::countr_zero(tmp));
                    next_cl |= req_img[idx + 1U];
                    tmp &= (tmp - 1U);
                }
                if (next_cl != cl) {
                    cl = next_cl;
                    changed = true;
                }
            }
            closure[v] = cl;
        }
        // Search up to n_dim generators `v_1 < ... < v_r` (`r <= n_dim`):
        uint32_t best_m = num_nz;
        uint32_t best_mask = (num_nz == 31U) ? 0x7FFFFFFFU : ((1U << num_nz) - 1U);
        uint64_t checked = 0ULL;

        // Recursive generator union up to n_dim basis elements:
        auto search_d1 = [&](auto& self, uint32_t start_v, uint32_t rank_so_far,
                             const uint32_t* basis_in, uint32_t cur_mask) -> void {
            const uint32_t pop = static_cast<uint32_t>(std::popcount(cur_mask));
            if (pop >= best_m) {
                return;
            }
            if (rank_so_far == n_dim) {
                ++checked;
                best_m = pop;
                best_mask = cur_mask;
                return;
            }
            // Check if cur_mask already spans n_dim!
            uint32_t basis_cur[6];
            std::memcpy(basis_cur, basis_in, sizeof(basis_cur));
            uint32_t r_cur = rank_so_far;
            uint32_t tmp = cur_mask;
            while (tmp != 0U && r_cur < n_dim) {
                const uint32_t val = static_cast<uint32_t>(std::countr_zero(tmp)) + 1U;
                tmp &= (tmp - 1U);
                uint32_t x = val;
                for (uint32_t b = 0; b < n_dim; ++b) {
                    if ((x >> b) & 1U) {
                        if (basis_cur[b] != 0U) {
                            x ^= basis_cur[b];
                        } else {
                            basis_cur[b] = x;
                            ++r_cur;
                            break;
                        }
                    }
                }
            }
            if (r_cur == n_dim) {
                ++checked;
                best_m = pop;
                best_mask = cur_mask;
                return;
            }
            for (uint32_t v = start_v; v <= num_nz; ++v) {
                if ((cur_mask & (1U << (v - 1U))) != 0U) {
                    continue;
                }
                uint32_t x = v;
                bool indep = false;
                for (uint32_t b = 0; b < n_dim; ++b) {
                    if ((x >> b) & 1U) {
                        if (basis_cur[b] != 0U) {
                            x ^= basis_cur[b];
                        } else {
                            indep = true;
                            break;
                        }
                    }
                }
                if (indep) {
                    self(self, v + 1U, r_cur, basis_cur, cur_mask | closure[v]);
                }
            }
        };
        uint32_t empty_basis[6] = {0, 0, 0, 0, 0, 0};
        search_d1(search_d1, 1U, 0U, empty_basis, 0U);
        *out_min_m = best_m;
        *out_witness_mask = best_mask;
        *out_subsets_checked = checked;
        return 0;
    }

    const uint32_t cap_m = (max_search_m < num_nz) ? max_search_m : num_nz;
    // Sound symmetry reduction: if jump 0 (`B_0^T`) commutes with all `B_q^T` and its orbit from `1`
    // covers all `num_nz` nonzero vectors (hence `B_0^T in GL(n_dim, GF(2))` is a transitive automorphism
    // of the entire closure problem!), then every non-empty closed spanning set has a `B_0^T`-translate
    // containing `1`!
    bool fix_v1 = false;
    if (num_jumps >= 1U) {
        const uint32_t* b0 = jump_t_cols;
        auto apply_mat = [&](const uint32_t* cols, uint32_t v) -> uint32_t {
            uint32_t out = 0U;
            uint32_t tmp = v;
            while (tmp != 0U) {
                const uint32_t b = static_cast<uint32_t>(std::countr_zero(tmp));
                out ^= cols[b];
                tmp &= (tmp - 1U);
            }
            return out;
        };
        uint32_t orb_mask = 0U;
        uint32_t cur_v = 1U;
        for (uint32_t step = 0U; step < num_nz; ++step) {
            if (cur_v == 0U || ((orb_mask >> (cur_v - 1U)) & 1U) != 0U) {
                break;
            }
            orb_mask |= (1U << (cur_v - 1U));
            cur_v = apply_mat(b0, cur_v);
        }
        const uint32_t full_nz_mask = (num_nz == 31U) ? 0x7FFFFFFFU : ((1U << num_nz) - 1U);
        if (orb_mask == full_nz_mask && cur_v == 1U) {
            bool all_commute = true;
            for (uint32_t q = 1U; q < num_jumps && all_commute; ++q) {
                const uint32_t* bq = jump_t_cols + q * n_dim;
                for (uint32_t basis_i = 0U; basis_i < n_dim; ++basis_i) {
                    const uint32_t e = 1U << basis_i;
                    if (apply_mat(b0, apply_mat(bq, e)) != apply_mat(bq, apply_mat(b0, e))) {
                        all_commute = false;
                        break;
                    }
                }
            }
            fix_v1 = all_commute;
        }
    }

    uint64_t total_checked = 0ULL;
    for (uint32_t m = n_dim; m <= cap_m; ++m) {
        ExactSearchCtx ctx{};
        ctx.n_dim = n_dim;
        ctx.num_nonzero = num_nz;
        ctx.d_read = d_read;
        ctx.target_m = m;
        ctx.req_img = req_img;
        ctx.found_mask = 0U;
        ctx.subsets_checked = 0ULL;

        bool ok = false;
        if (fix_v1) {
            ctx.elems[0] = 1U;
            ok = dfs_exact_subset(ctx, 2U, 1U, 1U, req_img[1U]);
        } else {
            ok = dfs_exact_subset(ctx, 1U, 0U, 0U, 0U);
        }
        total_checked += ctx.subsets_checked;
        if (ok) {
            *out_min_m = m;
            *out_witness_mask = ctx.found_mask;
            *out_subsets_checked = total_checked;
            return 0;
        }
    }

    *out_min_m = 0U;
    *out_witness_mask = 0U;
    *out_subsets_checked = total_checked;
    return 1; // Exceeds max_search_m (proven > cap_m!)
}

// ============================================================================
// 2. S08.4 & S08.5: Matched-Horizon Native Execution Modes (`N <= 62`)
// ============================================================================

struct S08SparseRowRule {
    uint16_t idx0;
    uint16_t idx1;
    uint16_t idx2;
    uint8_t fan_in;     // 0, 1, 2, or 3
    uint8_t const_flip; // 0 or 1
};

struct S08BenchResult {
    uint64_t precompose_ns;
    uint64_t exec_ns;
    uint64_t total_passes_executed;
    uint64_t checksum_xor;
    int32_t rc;
};

static inline uint64_t apply_gf2_cols64(const uint64_t* cols, uint64_t x) {
    uint64_t acc = 0ULL;
    while (x != 0ULL) {
        const uint32_t b = static_cast<uint32_t>(std::countr_zero(x));
        acc ^= cols[b];
        x &= (x - 1ULL);
    }
    return acc;
}

static inline uint64_t eval_sparse_pass64(
    const S08SparseRowRule* rules,
    uint32_t width,
    uint64_t z_in
) {
    uint64_t z_out = 0ULL;
    for (uint32_t r = 0U; r < width; ++r) {
        const S08SparseRowRule& rl = rules[r];
        uint64_t bit = rl.const_flip & 1ULL;
        if (rl.fan_in >= 1U) {
            bit ^= (z_in >> rl.idx0) & 1ULL;
        }
        if (rl.fan_in >= 2U) {
            bit ^= (z_in >> rl.idx1) & 1ULL;
        }
        if (rl.fan_in >= 3U) {
            bit ^= (z_in >> rl.idx2) & 1ULL;
        }
        z_out |= (bit << r);
    }
    return z_out;
}

// Benchmarks 4 physical/compiled execution modes on matched horizons & state batches:
//   mode == 0: Reduced physical dyadic `L2` (`lvl_cols[30*64]`, `lvl_b[30]`, optional `step1`)
//   mode == 1: Precomposed single-horizon affine map `(A_H, b_H)` built once from `L2` levels
//   mode == 2: Resident component-local sparse schedule (`num_passes` passes of `width`-bit rules)
//   mode == 3: Full conversion `E(x) -> num_passes sparse passes -> D(z)` per query
int32_t s08_bench_matched_horizon_modes(
    uint32_t mode,
    uint32_t n_dim,
    uint32_t latent_width,
    const uint64_t* l2_cols_30x64,
    const uint64_t* l2_b_30,
    const uint64_t* enc_cols_64,
    uint64_t enc_offset,
    const uint64_t* dec_cols_64,
    uint64_t dec_offset,
    uint32_t num_passes,
    const S08SparseRowRule* pass_rules, // `num_passes * latent_width`
    uint64_t reduced_two_step_jumps,
    const uint64_t* in_states,
    uint64_t* out_states,
    uint32_t num_queries,
    uint32_t repeat_iters,
    S08BenchResult* out_res
) {
    if (n_dim == 0U || n_dim > 62U || latent_width == 0U || latent_width > 64U ||
        in_states == nullptr || out_states == nullptr || out_res == nullptr || repeat_iters == 0U) {
        return -1;
    }
    std::memset(out_res, 0, sizeof(S08BenchResult));
    if ((reduced_two_step_jumps >> 30U) != 0ULL) {
        out_res->rc = -51;
        return -51;
    }

    uint64_t pre_cols[64];
    uint64_t pre_b = 0ULL;

    if (mode == 1U) {
        if (l2_cols_30x64 == nullptr || l2_b_30 == nullptr) {
            return -2;
        }
        const auto t_p0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0U; r < repeat_iters; ++r) {
            for (uint32_t j = 0U; j < n_dim; ++j) {
                pre_cols[j] = 1ULL << j;
            }
            for (uint32_t j = n_dim; j < 64U; ++j) {
                pre_cols[j] = 0ULL;
            }
            pre_b = 0ULL;
            uint64_t rem = reduced_two_step_jumps;
            uint32_t lvl = 0U;
            while (rem != 0ULL && lvl < 30U) {
                if ((rem & 1ULL) != 0ULL) {
                    const uint64_t* a_cols = l2_cols_30x64 + static_cast<size_t>(lvl) * 64ULL;
                    uint64_t next_cols[64];
                    for (uint32_t j = 0U; j < n_dim; ++j) {
                        next_cols[j] = apply_gf2_cols64(a_cols, pre_cols[j]);
                    }
                    pre_b = apply_gf2_cols64(a_cols, pre_b) ^ l2_b_30[lvl];
                    std::memcpy(pre_cols, next_cols, n_dim * sizeof(uint64_t));
                }
                rem >>= 1U;
                ++lvl;
            }
        }
        const auto t_p1 = std::chrono::steady_clock::now();
        out_res->precompose_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_p1 - t_p0).count()
        ) / repeat_iters;
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t xor_acc = 0ULL;
    uint64_t passes_acc = 0ULL;

    for (uint32_t rep = 0U; rep < repeat_iters; ++rep) {
        if (mode == 0U) {
            if (l2_cols_30x64 == nullptr || l2_b_30 == nullptr) {
                return -2;
            }
            for (uint32_t q = 0U; q < num_queries; ++q) {
                uint64_t cur = in_states[q];
                uint64_t rem = reduced_two_step_jumps;
                uint32_t lvl = 0U;
                while (rem != 0ULL) {
                    if ((rem & 1ULL) != 0ULL) {
                        const uint64_t* a_cols = l2_cols_30x64 + static_cast<size_t>(lvl) * 64ULL;
                        cur = apply_gf2_cols64(a_cols, cur) ^ l2_b_30[lvl];
                        ++passes_acc;
                    }
                    rem >>= 1U;
                    ++lvl;
                }
                out_states[q] = cur;
                xor_acc ^= cur;
            }
        } else if (mode == 1U) {
            for (uint32_t q = 0U; q < num_queries; ++q) {
                const uint64_t cur = apply_gf2_cols64(pre_cols, in_states[q]) ^ pre_b;
                out_states[q] = cur;
                xor_acc ^= cur;
                ++passes_acc;
            }
        } else if (mode == 2U) {
            if (num_passes > 0U && pass_rules == nullptr) {
                return -3;
            }
            for (uint32_t q = 0U; q < num_queries; ++q) {
                uint64_t z = in_states[q];
                for (uint32_t p = 0U; p < num_passes; ++p) {
                    z = eval_sparse_pass64(
                        pass_rules + static_cast<size_t>(p) * latent_width,
                        latent_width,
                        z
                    );
                    ++passes_acc;
                }
                out_states[q] = z;
                xor_acc ^= z;
            }
        } else if (mode == 3U) {
            if (enc_cols_64 == nullptr || dec_cols_64 == nullptr ||
                (num_passes > 0U && pass_rules == nullptr)) {
                return -4;
            }
            for (uint32_t q = 0U; q < num_queries; ++q) {
                uint64_t z = apply_gf2_cols64(enc_cols_64, in_states[q]) ^ enc_offset;
                for (uint32_t p = 0U; p < num_passes; ++p) {
                    z = eval_sparse_pass64(
                        pass_rules + static_cast<size_t>(p) * latent_width,
                        latent_width,
                        z
                    );
                    ++passes_acc;
                }
                const uint64_t y = apply_gf2_cols64(dec_cols_64, z) ^ dec_offset;
                out_states[q] = y;
                xor_acc ^= y;
            }
        } else {
            return -5;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_res->exec_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
    ) / repeat_iters;
    out_res->total_passes_executed = passes_acc / repeat_iters;
    out_res->checksum_xor = xor_acc;
    out_res->rc = 0;
    return 0;
}

// ============================================================================
// 3. S09 Track A & B: Fast Coupled Finite-State Machine All-Input Evaluator
// ============================================================================

struct S09LinkSpec {
    uint8_t src_bit;     // global bit index 0 .. N-1 read from sender
    uint8_t dst_module;  // receiver module id
    uint8_t msg_slot;    // local incoming message slot 0 .. max_msg_slots-1 on receiver
    uint8_t pad0;
};

// Evaluates an anonymous interacting FSM across `num_inputs` states (`<= 4096`) over `horizon`
// ticks (`<= 8`) under a `(link, tick)` activation bitmask `active_link_tick_mask` where bit
// `(t * num_links + l)` gates link `l` at tick `t` (`0 <= t < horizon`).
//
// Each global state bit `b` (`0 <= b < n_dim`) belongs to module `bit_module[b]` and updates via a
// truth table `bit_tt[b * tt_stride + local_addr]` where `local_addr` packs:
//   - the owner module's local state bits (`mod_dim[m]` bits), followed by
//   - the owner module's incoming message slots (`mod_msg_slots[m]` bits).
// Total `mod_dim[m] + mod_msg_slots[m] <= 8` (`tt_stride <= 256`).
int32_t s09_eval_coupled_fsm_batch(
    uint32_t n_dim,
    uint32_t num_modules,
    const uint8_t* mod_offset,    // length num_modules
    const uint8_t* mod_dim,       // length num_modules
    const uint8_t* mod_msg_slots, // length num_modules
    uint32_t num_links,
    const S09LinkSpec* links,     // length num_links
    uint32_t horizon,
    uint32_t tt_stride,           // <= 256
    const uint8_t* bit_tt,        // n_dim * tt_stride (`0` or `1`)
    uint64_t active_link_tick_mask,
    const uint16_t* inputs,       // length num_inputs
    uint32_t num_inputs,
    uint16_t* out_endpoints,      // length num_inputs
    uint16_t* out_full_traj       // optional (length num_inputs * horizon)
) {
    if (n_dim == 0U || n_dim > 12U || num_modules == 0U || num_modules > 6U ||
        num_links > 16U || horizon == 0U || horizon > 8U ||
        (num_links * horizon) > 64U || tt_stride == 0U || tt_stride > 256U ||
        mod_offset == nullptr || mod_dim == nullptr || mod_msg_slots == nullptr ||
        inputs == nullptr || out_endpoints == nullptr || bit_tt == nullptr) {
        return -1;
    }

    uint8_t bit_owner[12];
    for (uint32_t m = 0U; m < num_modules; ++m) {
        const uint32_t off = mod_offset[m];
        const uint32_t dim = mod_dim[m];
        const uint32_t slots = mod_msg_slots[m];
        if (dim + slots > 8U || (1U << (dim + slots)) > tt_stride) {
            return -2;
        }
        for (uint32_t j = 0U; j < dim; ++j) {
            if (off + j >= n_dim) {
                return -2;
            }
            bit_owner[off + j] = static_cast<uint8_t>(m);
        }
    }
    for (uint32_t l = 0U; l < num_links; ++l) {
        if (links == nullptr || links[l].src_bit >= n_dim ||
            links[l].dst_module >= num_modules ||
            links[l].msg_slot >= mod_msg_slots[links[l].dst_module]) {
            return -3;
        }
    }

    for (uint32_t idx = 0U; idx < num_inputs; ++idx) {
        uint32_t st = inputs[idx];

        for (uint32_t t = 0U; t < horizon; ++t) {
            uint8_t msg_vec[6] = {0, 0, 0, 0, 0, 0};
            const uint64_t tick_shift = static_cast<uint64_t>(t) * num_links;
            for (uint32_t l = 0U; l < num_links; ++l) {
                if (((active_link_tick_mask >> (tick_shift + l)) & 1ULL) != 0ULL) {
                    const S09LinkSpec& lk = links[l];
                    const uint32_t bit_val = (st >> lk.src_bit) & 1U;
                    msg_vec[lk.dst_module] = static_cast<uint8_t>(
                        msg_vec[lk.dst_module] | (bit_val << lk.msg_slot)
                    );
                }
            }

            uint32_t mod_addr[6] = {0, 0, 0, 0, 0, 0};
            for (uint32_t m = 0U; m < num_modules; ++m) {
                const uint32_t local_mask = (1U << mod_dim[m]) - 1U;
                const uint32_t local_st = (st >> mod_offset[m]) & local_mask;
                mod_addr[m] = local_st | (static_cast<uint32_t>(msg_vec[m]) << mod_dim[m]);
            }

            uint32_t next_st = 0U;
            for (uint32_t b = 0U; b < n_dim; ++b) {
                const uint32_t m = bit_owner[b];
                const uint32_t val = bit_tt[b * tt_stride + mod_addr[m]] & 1U;
                next_st |= (val << b);
            }
            st = next_st;
            if (out_full_traj != nullptr) {
                out_full_traj[static_cast<size_t>(idx) * horizon + t] = static_cast<uint16_t>(st);
            }
        }

        out_endpoints[idx] = static_cast<uint16_t>(st);
    }

    return 0;
}

} // extern "C"
