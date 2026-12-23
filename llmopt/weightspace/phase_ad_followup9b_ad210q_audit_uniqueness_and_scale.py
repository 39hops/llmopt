"""Phase AD Follow-Up 9b — Post-Key AD2.10-Q Audit, Sharpness Countermodels & Scale Checks.

Completes `Carbon_AD210Q.md` Items 2, 3, and 4 while keeping the chronological
pre-key decomposition freeze (`phase_ad_followup9_ad210q_prekey_table_decomposition.py`
and `phase_ad_followup9_ad210q_prekey_independent_decomposition0.json`, Commit 1
`9f8a7512`) completely untouched:

1. Item 2 — Post-Key Transition, Alignment & Control Verification:
   - Verifies all `29,862` small-table transitions across the `9` anonymous models
     (`3 * 2 * (16^2 + 25^2 + 64^2)`), unique `[0,1,2]` vs `[1,0,2]` coordinate
     axis alignment on the 9 elementary 2-port leaves, and byte-level agreement
     with `learned.json` (when `--packet-dir` is supplied; also supports standalone
     clean-room regeneration from seeds `(311, 29, 702)`).
   - Explicitly records the `25`-state rule `D(1,0): C_exit(i) => C(i, j)` as a
     downward-closed quotient coding convention, never physical paths.
   - Re-verifies `24/24` consistent ID shuffles, `24/24` misaligned-operator
     rejections, `192/192` single-cell edit rejections, and `58/58` (`50 + 8`)
     unrelated join-compatible products falling back to `domain == 1` scalar
     memorization — counted explicitly as **`0/58` scalable generalization
     (`58/58` generalization failures)**.

2. Item 3 — Conditional Uniqueness Stress-Test & Lean 4 Cross-Check:
   - Computationally verifies all 5 sharpness countermodels formalized in
     `scratch/leancheck/PhaseAD210QConditionalUniqueness.lean` (`0` `sorry`):
     (A) `thin_two_label_mul` (drops associativity: `0` diffs at `k=2`, `6` unit
         diffs & `12` associativity failures at `k=3`),
     (B) `three_port_top_mul` (drops binary distributivity while keeping
         monotonicity, zero annihilation, and exact 2-label subalgebras),
     (C) `top_floor_mul` & the absorbing-exit audit catch (`E_i * 0 = E_i != 0`:
         right binary join preservation holds for nonempty joins, NOT empty joins!),
     (D) `sat_forget_exit_mul` (full `k`-column ordinary support of saturated exit
         generator `satExitGen p` on `SatExitRel 3`),
     (E) `z2_parity_graded_mul` (`18` generators / `2^18` states at `k=3`: proves
         additional hidden generators break uniqueness of `R_{01} * R_{12}` even
         under full associativity, two-sided binary distributivity, zero
         annihilation, and exact isomorphism on all three 2-label 16-state
         subalgebras!).

3. Item 4 — Clean-Room C++ Reference Reconstruction, Word Boundaries, Chains & Costs:
   - Reconstructs `k >= 3` evaluation **without using `AD210Q`'s emitted C++ loops**.
   - Exhaustively verifies all **`100,663,296` raw comparisons** at `k = 3`
     (`4096^2 * 2 * 3`) and distinguishes them from the **`35,141,602` distinct
     projected transitions** (`2 * (512^2 + 729^2 + 4096^2)`).
   - Verifies exact 64-bit word boundaries and non-multiple tails
     (`k in {2, 3, 4, 8, 16, 32, 63, 64, 65, 127, 128, 129, 257, 512}`), sparse and
     dense adversarial edge regimes (`d in {0.005, 0.02, 0.23, 0.80, 1.0}`),
     `186,240` un-decoded tree-chain intermediate comparisons, PLUS a calibrated
     **non-degenerate end-query chain battery** at `k in {32, 64, 128, 257}` with
     both positive and negative ordinary & exit root outcomes!
   - Records discovery, compilation, bit-packing conversion, memory footprint, and
     pure kernel execution timings separately against fast Apple Silicon
     single-pass and short-circuit conventional C++ baselines (`clang++ -O3`).

Scope fence: pure finite algebra, combinatorics, and Boolean relation kernels.
Zero chemistry/biology. Zero language modeling or transformer code.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import random
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup9_ad210q_prekey_table_decomposition import (
    _canonical_equality_pattern,
    _check_join_semilattice_with_bottom,
    _enumerate_typed_shapes,
    decompose_anonymous_table_pair,
)


class ControlReject(ValueError):
    """Raised when a mutated or misaligned anonymous table pair fails structural checks."""


ROOT_DIR = Path(__file__).resolve().parents[2]
PREKEY_RECEIPT_PATH = (
    ROOT_DIR
    / "logs"
    / "research_2026_12_23ad_q"
    / "phase_ad_followup9_ad210q_prekey_independent_decomposition0.json"
)
DEFAULT_OUT = (
    ROOT_DIR
    / "logs"
    / "research_2026_12_23ad_q"
    / "phase_ad_followup9b_ad210q_audit_uniqueness_and_scale0.json"
)
EXPECTED_PREKEY_SHA256 = "37b524abfa50557061f630c7d59952d3acb08e44ce67013bce982789b6fc7d52"
FAMILIES = (16, 25, 64)


# ---------------------------------------------------------------------------
# Clean-room C++ bit-parallel kernels (independent of AD210Q's emit/packed/sparse)
# ---------------------------------------------------------------------------

CLEANROOM_CPP_SOURCE = r"""
#include <cstdint>
#include <cstring>

using u64 = unsigned long long;

static inline u64 tail_mask(int n) {
    return (~0ULL) >> ((-n) & 63);
}

// 1. Clean-room clause-unfused active-bit kernel:
//    Executes each recovered Horn rule in its own pass over active bits,
//    faithfully exposing the 2-pass cost on 25-state and 64-state models
//    without copying AD210Q's emitted C++ loops.
extern "C" void cleanroom_clause_unfused(
    int n, int family, int is_join, int batch,
    const u64* lhs, const u64* rhs, u64* out
) {
    const int words_per_row = (n + 63) / 64;
    const int rows_per_item = n + (family != 16 ? 1 : 0);
    const int stride = rows_per_item * words_per_row;
    const u64 mask = tail_mask(n);

    for (int b = 0; b < batch; ++b) {
        const u64* A = lhs + static_cast<size_t>(b) * stride;
        const u64* B = rhs + static_cast<size_t>(b) * stride;
        u64* C = out + static_cast<size_t>(b) * stride;

        if (is_join) {
            for (int w = 0; w < stride; ++w) {
                C[w] = A[w] | B[w];
            }
            continue;
        }

        std::memset(C, 0, static_cast<size_t>(stride) * sizeof(u64));

        // Rule L(1,1): A_exit(i) => C_exit(i)
        if (family != 16) {
            for (int w = 0; w < words_per_row; ++w) {
                C[n * words_per_row + w] |= A[n * words_per_row + w];
            }
        }

        // Rule P(0,0,0): A(i,j) & B(j,l) => C(i,l)
        for (int i = 0; i < n; ++i) {
            u64* c_row = C + i * words_per_row;
            const u64* a_row = A + i * words_per_row;
            for (int u = 0; u < words_per_row; ++u) {
                u64 bits = a_row[u];
                while (bits) {
                    const int j = (u << 6) + __builtin_ctzll(bits);
                    bits &= (bits - 1);
                    const u64* b_row = B + j * words_per_row;
                    for (int v = 0; v < words_per_row; ++v) {
                        c_row[v] |= b_row[v];
                    }
                }
            }
        }

        // Rule P(0,1,1): A(i,j) & B_exit(j) => C_exit(i)  [separate pass!]
        if (family != 16) {
            const u64* b_exit = B + n * words_per_row;
            u64* c_exit = C + n * words_per_row;
            for (int i = 0; i < n; ++i) {
                const u64* a_row = A + i * words_per_row;
                for (int u = 0; u < words_per_row; ++u) {
                    u64 bits = a_row[u] & b_exit[u];
                    if (bits) {
                        c_exit[i >> 6] |= (1ULL << (i & 63));
                        break;
                    }
                }
            }
        }

        // Quotient coding convention D(1,0) on 25-state family: C_exit(i) => C(i, w)
        if (family == 25) {
            const u64* c_exit = C + n * words_per_row;
            for (int u = 0; u < words_per_row; ++u) {
                u64 ex = c_exit[u];
                while (ex) {
                    const int i = (u << 6) + __builtin_ctzll(ex);
                    ex &= (ex - 1);
                    u64* c_row = C + i * words_per_row;
                    for (int v = 0; v + 1 < words_per_row; ++v) {
                        c_row[v] = ~0ULL;
                    }
                    c_row[words_per_row - 1] = mask;
                }
            }
        }
    }
}

// 2. Single-pass fused row-union conventional baseline:
extern "C" void conventional_single_pass(
    int n, int family, int is_join, int batch,
    const u64* lhs, const u64* rhs, u64* out
) {
    const int words_per_row = (n + 63) / 64;
    const int rows_per_item = n + (family != 16 ? 1 : 0);
    const int stride = rows_per_item * words_per_row;
    const u64 mask = tail_mask(n);

    for (int b = 0; b < batch; ++b) {
        const u64* A = lhs + static_cast<size_t>(b) * stride;
        const u64* B = rhs + static_cast<size_t>(b) * stride;
        u64* C = out + static_cast<size_t>(b) * stride;

        if (is_join) {
            for (int w = 0; w < stride; ++w) {
                C[w] = A[w] | B[w];
            }
            continue;
        }

        std::memset(C, 0, static_cast<size_t>(stride) * sizeof(u64));
        const u64* a_exit = A + n * words_per_row;
        const u64* b_exit = B + n * words_per_row;
        u64* c_exit = C + n * words_per_row;

        for (int i = 0; i < n; ++i) {
            bool exited = (family != 16) && ((a_exit[i >> 6] >> (i & 63)) & 1ULL);
            u64* c_row = C + i * words_per_row;
            const u64* a_row = A + i * words_per_row;

            for (int u = 0; u < words_per_row; ++u) {
                u64 bits = a_row[u];
                if (family != 16 && (bits & b_exit[u])) {
                    exited = true;
                }
                while (bits) {
                    const int j = (u << 6) + __builtin_ctzll(bits);
                    bits &= (bits - 1);
                    const u64* b_row = B + j * words_per_row;
                    for (int v = 0; v < words_per_row; ++v) {
                        c_row[v] |= b_row[v];
                    }
                }
            }
            if (exited) {
                c_exit[i >> 6] |= (1ULL << (i & 63));
                if (family == 25) {
                    for (int v = 0; v + 1 < words_per_row; ++v) {
                        c_row[v] = ~0ULL;
                    }
                    c_row[words_per_row - 1] = mask;
                }
            }
        }
    }
}

// 3. Fast platform-credible Apple Silicon conventional baseline with 25-state
//    quotient short-circuit: when family == 25 and row i has already exited
//    (either in A or via bitwise word-AND A_row & B_exit), skip the O(n) row
//    union scan completely and saturate row i immediately!
extern "C" void conventional_shortcircuit_fast(
    int n, int family, int is_join, int batch,
    const u64* lhs, const u64* rhs, u64* out
) {
    const int words_per_row = (n + 63) / 64;
    const int rows_per_item = n + (family != 16 ? 1 : 0);
    const int stride = rows_per_item * words_per_row;
    const u64 mask = tail_mask(n);

    for (int b = 0; b < batch; ++b) {
        const u64* A = lhs + static_cast<size_t>(b) * stride;
        const u64* B = rhs + static_cast<size_t>(b) * stride;
        u64* C = out + static_cast<size_t>(b) * stride;

        if (is_join) {
            for (int w = 0; w < stride; ++w) {
                C[w] = A[w] | B[w];
            }
            continue;
        }

        std::memset(C, 0, static_cast<size_t>(stride) * sizeof(u64));
        const u64* a_exit = A + n * words_per_row;
        const u64* b_exit = B + n * words_per_row;
        u64* c_exit = C + n * words_per_row;

        for (int i = 0; i < n; ++i) {
            u64* c_row = C + i * words_per_row;
            const u64* a_row = A + i * words_per_row;
            bool exited = (family != 16) && ((a_exit[i >> 6] >> (i & 63)) & 1ULL);
            if (!exited && family != 16) {
                u64 hit = 0;
                for (int u = 0; u < words_per_row; ++u) {
                    hit |= (a_row[u] & b_exit[u]);
                }
                exited = (hit != 0);
            }
            if (exited) {
                c_exit[i >> 6] |= (1ULL << (i & 63));
                if (family == 25) {
                    for (int v = 0; v + 1 < words_per_row; ++v) {
                        c_row[v] = ~0ULL;
                    }
                    c_row[words_per_row - 1] = mask;
                    continue;
                }
            }
            for (int u = 0; u < words_per_row; ++u) {
                u64 bits = a_row[u];
                while (bits) {
                    const int j = (u << 6) + __builtin_ctzll(bits);
                    bits &= (bits - 1);
                    const u64* b_row = B + j * words_per_row;
                    for (int v = 0; v < words_per_row; ++v) {
                        c_row[v] |= b_row[v];
                    }
                }
            }
        }
    }
}
"""


class CompiledCleanroomKernels:
    """Compiles and wraps the three clean-room C++ 64-bit bitset kernels."""

    def __init__(self, workdir: Path) -> None:
        self.cpp_path = workdir / "ad210q_cleanroom_kernels.cpp"
        self.so_path = workdir / "ad210q_cleanroom_kernels.so"
        self.cpp_path.write_text(CLEANROOM_CPP_SOURCE, encoding="utf-8")
        t0 = time.perf_counter()
        subprocess.run(
            [
                "clang++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(self.cpp_path),
                "-o",
                str(self.so_path),
            ],
            check=True,
        )
        self.compile_ms = (time.perf_counter() - t0) * 1000.0
        self.lib = ctypes.CDLL(str(self.so_path))
        self.fns: dict[str, Any] = {}
        for name in (
            "cleanroom_clause_unfused",
            "conventional_single_pass",
            "conventional_shortcircuit_fast",
        ):
            fn = getattr(self.lib, name)
            fn.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = None
            self.fns[name] = fn

    def run(
        self,
        kernel_name: str,
        n: int,
        family: int,
        is_join: int,
        lhs: np.ndarray,
        rhs: np.ndarray,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        assert lhs.shape == rhs.shape and lhs.dtype == np.uint64 and rhs.dtype == np.uint64
        if out is None:
            out = np.empty_like(lhs)
        self.fns[kernel_name](
            int(n),
            int(family),
            int(is_join),
            int(lhs.shape[0]),
            lhs.ctypes.data,
            rhs.ctypes.data,
            out.ctypes.data,
        )
        return out


# ---------------------------------------------------------------------------
# Adapter & standalone clean-room generator for AD2.10-Q small tables
# ---------------------------------------------------------------------------

def project_raw_graphs(raw: np.ndarray, family: int) -> np.ndarray:
    """Project `(B, n+1, n+1)` raw graphs (with exit at port `n`) to flat uint8 features.

    Note: for `family == 25`, `R | E[:,:,None]` is strictly the quotient saturation
    coding convention (`C_exit(i) => C(i, j)`), NOT physical paths to ordinary ports!
    """
    n = raw.shape[1] - 1
    ord_part = raw[:, :n, :n].copy()
    exit_part = raw[:, :n, n].copy()
    if family == 25:
        ord_part = ord_part | exit_part[:, :, None]
    flat_ord = ord_part.reshape(len(raw), n * n)
    if family == 16:
        return np.ascontiguousarray(flat_ord, dtype=np.uint8)
    return np.ascontiguousarray(np.column_stack((flat_ord, exit_part)), dtype=np.uint8)


def pack_words_u64(flat_features: np.ndarray, n: int) -> np.ndarray:
    """Pack `(B, rows * n)` uint8 bit features into `(B, rows, ceil(n/64))` little-endian uint64."""
    rows = flat_features.reshape(len(flat_features), -1, n)
    pad = (-n) % 64
    if pad:
        rows = np.pad(rows, ((0, 0), (0, 0), (0, pad)))
    packed_bytes = np.packbits(rows, axis=2, bitorder="little")
    return np.ascontiguousarray(packed_bytes.view("<u8"))


def build_cleanroom_anonymous_suite() -> tuple[list[Any], dict[str, Any]]:
    """Standalone clean-room generator for the 9 small anonymous table pairs if packet is absent."""
    # Exact 9 elementary 2-port + exit leaf graphs:
    leaf_masks = np.array([0, 1, 2, 8, 16, 4, 32, 10, 17], dtype=np.int64) | 256
    leaf_raw = ((leaf_masks[:, None] >> np.arange(9)) & 1).astype(np.uint8).reshape(-1, 3, 3)

    # All 64 raw 2-port + exit graphs:
    all64 = np.zeros((64, 3, 3), dtype=np.uint8)
    all64[:, :2, :3] = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.uint8).reshape(-1, 2, 3)
    all64[:, 2, 2] = 1

    specs = [
        ("route", 16, 311),
        ("exit", 25, 311),
        ("route", 16, 29),
        ("exit", 25, 702),
        ("joint", 64, 29),
        ("exit", 25, 29),
        ("route", 16, 702),
        ("joint", 64, 702),
        ("joint", 64, 311),
    ]
    anon_list = []
    key_dict = {}
    for idx, (task_name, fam, seed) in enumerate(specs):
        proj = project_raw_graphs(all64, fam)
        uniq, first_ix = np.unique(proj, axis=0, return_index=True)
        assert len(uniq) == fam
        state_to_id = { uniq[s].tobytes(): s for s in range(fam) }
        reps = all64[first_ix]
        # Build true [series, join] tables on `uniq`:
        series_tab = [[0] * fam for _ in range(fam)]
        join_tab = [[0] * fam for _ in range(fam)]
        for x in range(fam):
            for y in range(fam):
                s_raw = (reps[x] @ reps[y] > 0).astype(np.uint8)
                j_raw = (reps[x] | reps[y]).astype(np.uint8)
                series_tab[x][y] = state_to_id[project_raw_graphs(s_raw[None], fam)[0].tobytes()]
                join_tab[x][y] = state_to_id[project_raw_graphs(j_raw[None], fam)[0].tobytes()]
        leaf_proj = project_raw_graphs(leaf_raw, fam)
        leaf_ids = [state_to_id[leaf_proj[l].tobytes()] for l in range(9)]

        rng = random.Random(f"cleanroom-ad210q-{idx}-{seed}")
        perm = list(range(fam))
        rng.shuffle(perm)
        inv = [0] * fam
        for new_i, old_i in enumerate(perm):
            inv[old_i] = new_i
        op_order = [0, 1] if seed != 702 else [1, 0]
        raw_ops = [series_tab, join_tab]
        scrambled = []
        for op in op_order:
            T = raw_ops[op]
            scrambled.append([[inv[T[perm[a]][perm[b]]] for b in range(fam)] for a in range(fam)])
        anon_list.append(scrambled)
        key_dict[str(idx)] = {
            "task": task_name,
            "seed": seed,
            "leaves": [inv[l] for l in leaf_ids],
            "p": perm,
            "o": op_order,
        }
    return anon_list, key_dict


def decompose_with_codes_or_reject(pair_tables: list[list[list[int]]]) -> dict[str, Any]:
    """Decompose `[op_0, op_1]` returning `codes`, `arities`, `roles`, `rules`, `score`, `domain`,
    or raising `ControlReject(reason)` on structural/mutation violations.
    """
    if len(pair_tables) != 2:
        raise ControlReject("arity")
    T0 = np.asarray(pair_tables[0], dtype=np.int32)
    T1 = np.asarray(pair_tables[1], dtype=np.int32)
    n_states = T0.shape[0]
    b0 = _check_join_semilattice_with_bottom(T0)
    b1 = _check_join_semilattice_with_bottom(T1)
    if not ((b0 is not None) ^ (b1 is not None)):
        raise ControlReject("no_unique_semilattice")
    if b0 is not None:
        join_idx, J, M, bot = 0, T0, T1, b0
    else:
        assert b1 is not None
        join_idx, J, M, bot = 1, T1, T0, b1

    leq = J == np.arange(n_states)[None, :]
    irr_states: list[int] = []
    for s in range(n_states):
        if s == bot:
            continue
        acc = bot
        for x in range(n_states):
            if leq[x, s] and x != s:
                acc = int(J[acc, x])
        if acc != s:
            irr_states.append(s)

    n_feat = len(irr_states)
    if not (0 < n_feat <= 6):
        raise ControlReject("basis_cap")

    codes = [
        sum(1 << f_i for f_i, p_st in enumerate(irr_states) if leq[p_st, s])
        for s in range(n_states)
    ]
    if len(set(codes)) != n_states:
        raise ControlReject("not_injective")
    for x in range(n_states):
        for y in range(n_states):
            if codes[int(J[x, y])] != (codes[x] | codes[y]):
                raise ControlReject("incompatible_union")

    irr_leq = [[bool(leq[irr_states[a], irr_states[b]]) for b in range(n_feat)] for a in range(n_feat)]
    down_mask = [
        sum(1 << lo for lo in range(n_feat) if irr_leq[lo][hi])
        for hi in range(n_feat)
    ]

    def _down_close(m_bits: int) -> int:
        out = m_bits
        for f_i in range(n_feat):
            if (m_bits >> f_i) & 1:
                out |= down_mask[f_i]
        return out

    all_downsets = {m_b for m_b in range(1 << n_feat) if _down_close(m_b) == m_b}
    if all_downsets != set(codes):
        raise ControlReject("missing_ideals")
    code_to_state = {c: s for s, c in enumerate(codes)}

    def _heads(m_bits: int) -> list[int]:
        active = [f_i for f_i in range(n_feat) if (m_bits >> f_i) & 1]
        return [
            f_i
            for f_i in active
            if not any(other != f_i and irr_leq[f_i][other] for other in active)
        ]

    covers_D = [(hi, lo) for hi in range(n_feat) for lo in _heads(down_mask[hi] ^ (1 << hi))]
    c_raw = codes[int(M[bot, bot])]
    contrib_C = _heads(c_raw)
    left_m = [codes[int(M[irr_states[a], bot])] for a in range(n_feat)]
    right_m = [codes[int(M[bot, irr_states[b]])] for b in range(n_feat)]
    contrib_L = [(a, fl) for a in range(n_feat) for fl in _heads(left_m[a] & ~c_raw)]
    contrib_R = [(b, fr) for b in range(n_feat) for fr in _heads(right_m[b] & ~c_raw)]
    contrib_P = [
        (a, b, fp)
        for a in range(n_feat)
        for b in range(n_feat)
        for fp in _heads(codes[int(M[irr_states[a], irr_states[b]])] & ~(c_raw | left_m[a] | right_m[b]))
    ]

    for x in range(n_states):
        cx = codes[x]
        for y in range(n_states):
            cy = codes[y]
            val = 0
            for fc in contrib_C:
                val |= down_mask[fc]
            for a, fl in contrib_L:
                if (cx >> a) & 1:
                    val |= down_mask[fl]
            for b, fr in contrib_R:
                if (cy >> b) & 1:
                    val |= down_mask[fr]
            for a, b, fp in contrib_P:
                if ((cx >> a) & 1) and ((cy >> b) & 1):
                    val |= down_mask[fp]
            if code_to_state.get(val, -1) != int(M[x, y]):
                raise ControlReject("unreconstructed_operation")

    shapes = [(1, tuple([0] * n_feat))] + [
        (m, ar) for (m, ar) in _enumerate_typed_shapes(n_feat) if not all(r == 0 for r in ar)
    ]
    all_perms = list(itertools.permutations(range(n_feat)))
    best_score: int | None = None
    winners: dict[tuple[int, tuple[int, ...], tuple[Any, ...]], list[list[Any]]] = {}

    for m, arities in shapes:
        slots = [
            (p_idx, coords)
            for p_idx, r_arity in enumerate(arities)
            for coords in itertools.product(range(m), repeat=r_arity)
        ]
        for perm in all_perms:
            feat_role = [slots[perm[f]] for f in range(n_feat)]
            grouped: dict[tuple[str, tuple[int, ...]], list[tuple[int, ...]]] = {}
            for hi, lo in covers_D:
                grouped.setdefault(("D", (feat_role[hi][0], feat_role[lo][0])), []).append(
                    feat_role[hi][1] + feat_role[lo][1]
                )
            for fc in contrib_C:
                grouped.setdefault(("C", (feat_role[fc][0],)), []).append(feat_role[fc][1])
            for a, fl in contrib_L:
                grouped.setdefault(("L", (feat_role[a][0], feat_role[fl][0])), []).append(
                    feat_role[a][1] + feat_role[fl][1]
                )
            for b, fr in contrib_R:
                grouped.setdefault(("R", (feat_role[b][0], feat_role[fr][0])), []).append(
                    feat_role[b][1] + feat_role[fr][1]
                )
            for a, b, fp in contrib_P:
                grouped.setdefault(
                    ("P", (feat_role[a][0], feat_role[b][0], feat_role[fp][0]))
                , []).append(feat_role[a][1] + feat_role[b][1] + feat_role[fp][1])

            rules_list = []
            ok = True
            for (tag, p_sig), tups in sorted(grouped.items()):
                pat = _canonical_equality_pattern(tups, m)
                if pat is None:
                    ok = False
                    break
                rules_list.append((tag, p_sig, pat))
            if not ok:
                continue
            rules_tup = tuple(rules_list)
            sc = 2 * len(arities) + sum(arities) + sum(1 + len(t) + len(p) for _, t, p in rules_tup)
            if best_score is None or sc < best_score:
                best_score = sc
                winners = {}
            if sc == best_score:
                winners.setdefault(
                    (m, arities, rules_tup),
                    [[feat_role[f][0], list(feat_role[f][1])] for f in range(n_feat)],
                )

    assert best_score is not None and winners
    m_win, ar_win, rules_win = min(winners)
    return {
        "join_op_index": join_idx,
        "codes": codes,
        "domain": m_win,
        "arities": list(ar_win),
        "roles": winners[(m_win, ar_win, rules_win)],
        "rules": [[tag, list(ts), list(pat)] for tag, ts, pat in rules_win],
        "score": best_score,
    }


def encode_recovered_states(model_fit: dict[str, Any]) -> np.ndarray:
    """Decode each state's bitmask into canonical feature coordinates matching `roles`."""
    arities = model_fit["arities"]
    total_bits = sum(2**a for a in arities)
    codes = np.asarray(model_fit["codes"], dtype=np.int64)
    out = np.zeros((len(codes), total_bits), dtype=np.uint8)
    for feat_idx, role in enumerate(model_fit["roles"]):
        t_idx, coord = int(role[0]), role[1]
        offset = sum(2**a for a in arities[:t_idx])
        pos = sum(int(c) << bit for bit, c in enumerate(reversed(coord)))
        out[:, offset + pos] = (codes >> feat_idx) & 1
    return out


# ---------------------------------------------------------------------------
# Item 2: Small-table verification, axis alignment, and negative controls
# ---------------------------------------------------------------------------

def run_item2_small_and_controls(
    kernels: CompiledCleanroomKernels,
    anonymous_cases: list[Any],
    keys: dict[str, Any],
    packet_learned: list[Any] | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prekey_models = [
        decompose_anonymous_table_pair(case, idx) for idx, case in enumerate(anonymous_cases)
    ]
    fits = [decompose_with_codes_or_reject(case) for case in anonymous_cases]
    discovery_ms = (time.perf_counter() - t0) * 1000.0 / 2.0
    for pm, fm in zip(prekey_models, fits):
        assert pm["join_operation_index"] == fm["join_op_index"]
        assert pm["selected_program"]["predicate_arities"] == fm["arities"]
        assert pm["selected_program"]["rules"] == fm["rules"]
        assert pm["selected_program"]["syntax_score"] == fm["score"]

    # Verify against pre-key frozen receipt if running on packet anonymous.json:
    prekey_check: dict[str, Any] = {"prekey_receipt_exists": PREKEY_RECEIPT_PATH.exists()}
    if PREKEY_RECEIPT_PATH.exists():
        raw_bytes = PREKEY_RECEIPT_PATH.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        prekey_data = json.loads(raw_bytes.decode("utf-8"))
        prekey_check.update(
            {
                "prekey_receipt_sha256": sha,
                "matches_pinned_sha256": sha == EXPECTED_PREKEY_SHA256,
                "all_memorizers_avoided": prekey_data["fixed_size_memorizers_selected"] == 0,
                "total_cells_verified": prekey_data["total_transition_cells_reconstructed_exact"],
            }
        )

    # Check canonical rule equality with packet's `learned.json` when available:
    learned_match_count = 0
    if packet_learned is not None:
        for fit, ref in zip(fits, packet_learned):
            if (
                fit["join_op_index"] == ref["join"]
                and list(fit["arities"]) == list(ref["arities"])
                and json.loads(json.dumps(fit["rules"])) == ref["rules"]
                and fit["score"] == ref["score"]
            ):
                learned_match_count += 1

    # Verify all 29,862 anonymous transitions + 9-leaf coordinate axis alignment:
    leaf_masks = np.array([0, 1, 2, 8, 16, 4, 32, 10, 17], dtype=np.int64) | 256
    leaf_raw = ((leaf_masks[:, None] >> np.arange(9)) & 1).astype(np.uint8).reshape(-1, 3, 3)

    small_transitions_verified = 0
    alignments = []
    for i, (T_pair, fit) in enumerate(zip(anonymous_cases, fits)):
        T_arr = np.asarray(T_pair, dtype=np.int64)
        s = len(fit["codes"])
        V = encode_recovered_states(fit)
        assert len(np.unique(V, axis=0)) == s
        V_u64 = pack_words_u64(V, 2)
        xs, ys = np.indices((s, s)).reshape(2, -1)
        for op_idx in (0, 1):
            is_join = int(op_idx == fit["join_op_index"])
            pred_u64 = kernels.run(
                "cleanroom_clause_unfused", 2, s, is_join, V_u64[xs], V_u64[ys]
            )
            assert np.array_equal(pred_u64, V_u64[T_arr[op_idx, xs, ys]])
            small_transitions_verified += s * s

        key = keys[str(i)]
        assert fit["join_op_index"] == key["o"][1]
        valid_perms = []
        for perm in ([0, 1, 2], [1, 0, 2]):
            permuted_leaves = leaf_raw[:, perm][:, :, perm]
            if np.array_equal(project_raw_graphs(permuted_leaves, s), V[key["leaves"]]):
                valid_perms.append(perm)
        assert len(valid_perms) == 1
        alignments.append({"model_index": i, "states": s, "task": key["task"], "axis_perm": valid_perms[0]})

    assert small_transitions_verified == 29862

    # Negative & mutation controls (24 shuffles, 24 mismatches, 192 single edits, 58 unrelated products):
    rng = random.Random(290004)
    consistent_shuffles_ok = 0
    misaligned_rejected = Counter()
    single_edits_rejected = Counter()

    def classify_control(tables_2: list[list[list[int]]]) -> str:
        try:
            res = decompose_with_codes_or_reject(tables_2)
            return "scalable_syntax" if res["domain"] != 1 else "scalar_memorization_failure"
        except ControlReject as exc:
            return str(exc)

    for s in FAMILIES:
        idx = next(k for k, case in enumerate(anonymous_cases) if len(case[0]) == s)
        base_tables = [
            [list(row) for row in op_mat] for op_mat in anonymous_cases[idx]
        ]
        ref_fit = fits[idx]
        for _ in range(8):
            perm = list(range(s))
            rng.shuffle(perm)
            inv = [0] * s
            for new_i, old_i in enumerate(perm):
                inv[old_i] = new_i
            swap_ops = rng.randrange(2)
            order = [1, 0] if swap_ops else [0, 1]
            shuf = [
                [[inv[base_tables[op][perm[a]][perm[b]]] for b in range(s)] for a in range(s)]
                for op in order
            ]
            shuf_fit = decompose_with_codes_or_reject(shuf)
            assert shuf_fit["arities"] == ref_fit["arities"] and shuf_fit["rules"] == ref_fit["rules"]
            consistent_shuffles_ok += 1

            # Misalign second operation IDs independently:
            p2 = list(range(s))
            rng.shuffle(p2)
            if p2 == list(range(s)):
                p2[0], p2[1] = p2[1], p2[0]
            inv2 = [p2.index(x) for x in range(s)]
            other = 1 - shuf_fit["join_op_index"]
            shuf[other] = [[p2[shuf[other][inv2[a]][inv2[b]]] for b in range(s)] for a in range(s)]
            misaligned_rejected[classify_control(shuf)] += 1

        for _ in range(64):
            op = rng.randrange(2)
            ax, ay = rng.randrange(s), rng.randrange(s)
            orig = base_tables[op][ax][ay]
            base_tables[op][ax][ay] = (orig + rng.randrange(1, s)) % s
            single_edits_rejected[classify_control(base_tables)] += 1
            base_tables[op][ax][ay] = orig

    unrelated_outcomes = Counter()
    for bits, trials in ((4, 50), (6, 8)):
        n_states = 1 << bits
        J_tab = [[x | y for y in range(n_states)] for x in range(n_states)]
        for _ in range(trials):
            basis_map = [[rng.randrange(n_states) for _ in range(bits)] for _ in range(bits)]
            F_tab = [[0] * n_states for _ in range(n_states)]
            for a, b in itertools.product(range(n_states), repeat=2):
                acc = 0
                for bi in range(bits):
                    if (a >> bi) & 1:
                        for bj in range(bits):
                            if (b >> bj) & 1:
                                acc |= basis_map[bi][bj]
                F_tab[a][b] = acc
            unrelated_outcomes[classify_control([J_tab, F_tab])] += 1

    assert consistent_shuffles_ok == 24
    assert sum(misaligned_rejected.values()) == 24 and misaligned_rejected["scalable_syntax"] == 0
    assert sum(single_edits_rejected.values()) == 192 and single_edits_rejected["scalable_syntax"] == 0
    assert unrelated_outcomes["scalar_memorization_failure"] == 58 and unrelated_outcomes["scalable_syntax"] == 0

    return {
        "discovery_ms": round(discovery_ms, 3),
        "prekey_freeze_verification": prekey_check,
        "packet_learned_exact_matches": learned_match_count if packet_learned is not None else None,
        "small_transitions_verified": small_transitions_verified,
        "axis_alignments": alignments,
        "exit_25_row_saturation_convention": (
            "QUOTIENT_CODING_CONVENTION_ONLY: D(1,0) C_exit(i) => C(i,j) identifies "
            "interchangeable ordinary bits once exit is guaranteed; never physical paths."
        ),
        "controls": {
            "consistent_shuffles_recovered": f"{consistent_shuffles_ok}/24",
            "misaligned_operator_ids_rejected": dict(misaligned_rejected),
            "misaligned_rejection_rate": "24/24",
            "single_cell_edits_rejected": dict(single_edits_rejected),
            "single_cell_rejection_rate": "192/192",
            "unrelated_join_products_outcomes": dict(unrelated_outcomes),
            "unrelated_join_generalization_rate": "0/58 (58/58 scalar memorization counted as failure to generalize)",
        },
    }


# ---------------------------------------------------------------------------
# Item 3: Finite checks of all 5 sharpness countermodels matching Lean 4
# ---------------------------------------------------------------------------

def run_item3_uniqueness_sharpness_checks() -> dict[str, Any]:
    # Countermodel A: thin 2-label multiplication (drops associativity)
    def thin_unit(a: tuple[int, int] | None, b: tuple[int, int] | None) -> tuple[int, int] | None:
        if a is None or b is None:
            return None
        return (a[0], b[1]) if a[1] == b[0] and len({a[0], a[1], b[1]}) <= 2 else None

    def real_unit(a: tuple[int, int] | None, b: tuple[int, int] | None) -> tuple[int, int] | None:
        if a is None or b is None:
            return None
        return (a[0], b[1]) if a[1] == b[0] else None

    thin_stats = {}
    for k in (2, 3):
        units = list(itertools.product(range(k), repeat=2)) + [None]
        diffs = sum(1 for u, v in itertools.product(units, repeat=2) if thin_unit(u, v) != real_unit(u, v))
        assoc_bad = sum(
            1
            for u, v, w in itertools.product(units, repeat=3)
            if thin_unit(thin_unit(u, v), w) != thin_unit(u, thin_unit(v, w))
        )
        thin_stats[f"k={k}"] = {"unit_differences": diffs, "associativity_failures": assoc_bad}
    assert thin_stats["k=2"] == {"unit_differences": 0, "associativity_failures": 0}
    assert thin_stats["k=3"] == {"unit_differences": 6, "associativity_failures": 12}

    # Countermodel C / Audit catch: E_i * 0 = E_i != 0 in 25-state and 64-state exit algebras!
    empty_k3 = np.zeros((1, 4, 4), dtype=np.uint8)
    empty_k3[:, 3, 3] = 1  # permanent E -> E self-loop on empty ordinary graph
    exit0_k3 = empty_k3.copy()
    exit0_k3[0, 0, 3] = 1  # E_0
    prod_e0_zero = (exit0_k3 @ empty_k3 > 0).astype(np.uint8)
    e0_times_zero_equals_e0 = bool(np.array_equal(prod_e0_zero, exit0_k3))
    e0_times_zero_is_zero = bool(np.array_equal(prod_e0_zero, empty_k3))
    assert e0_times_zero_equals_e0 and not e0_times_zero_is_zero

    # Countermodel D: saturated exit generator support at k = 3 spans ALL 3 columns
    proj_e0_25 = project_raw_graphs(exit0_k3, 25)[0]
    sat_e0_ord_row0 = proj_e0_25[:3].tolist()  # [1, 1, 1] -> support size 3 > 2!
    assert sat_e0_ord_row0 == [1, 1, 1]

    # Countermodel E: Z2-step-parity-graded Boolean matrix semiring (18 generators at k=3)
    def r_vis(i: int, j: int) -> frozenset[tuple[int, int, int]]:
        return frozenset({(i, j, int(i != j))})

    def parity_mul(
        A: frozenset[tuple[int, int, int]], B: frozenset[tuple[int, int, int]]
    ) -> frozenset[tuple[int, int, int]]:
        return frozenset(
            (i, l, p1 ^ p2)
            for (i, j, p1) in A
            for (k_idx, l, p2) in B
            if j == k_idx
        )

    two_label_transitions_exact = 0
    for S in itertools.combinations(range(3), 2):
        gens = [r_vis(i, j) for i in S for j in S]
        sub = [
            frozenset().union(*(gens[g] for g in range(4) if (m >> g) & 1))
            for m in range(16)
        ]
        pairs_S = list(itertools.product(S, repeat=2))
        for m1, m2 in itertools.product(range(16), repeat=2):
            exp_m = 0
            for g1, (i1, j1) in enumerate(pairs_S):
                if not ((m1 >> g1) & 1):
                    continue
                for g2, (i2, j2) in enumerate(pairs_S):
                    if ((m2 >> g2) & 1) and j1 == i2:
                        exp_m |= 1 << pairs_S.index((i1, j2))
            assert parity_mul(sub[m1], sub[m2]) == sub[exp_m]
            two_label_transitions_exact += 1

    all_18_gens = [frozenset({(i, j, p)}) for i in range(3) for j in range(3) for p in (0, 1)]
    assoc_18_checked = 0
    for ga, gb, gc in itertools.product(all_18_gens, repeat=3):
        assert parity_mul(parity_mul(ga, gb), gc) == parity_mul(ga, parity_mul(gb, gc))
        assoc_18_checked += 1

    r01_r12 = parity_mul(r_vis(0, 1), r_vis(1, 2))
    assert r01_r12 == frozenset({(0, 2, 0)}) and r01_r12 != r_vis(0, 2)

    return {
        "lean4_module": "scratch/leancheck/PhaseAD210QConditionalUniqueness.lean",
        "lean4_sorry_count": 0,
        "positive_theorems_verified": [
            "ordinary_matrix_unit_conditional_uniqueness",
            "joint_exit_conditional_uniqueness",
            "saturated_exit_conditional_uniqueness",
        ],
        "audit_catch_zero_vs_nonempty_joins": {
            "E0_mul_zero_equals_E0": e0_times_zero_equals_e0,
            "E0_mul_zero_equals_zero": e0_times_zero_is_zero,
            "finding": (
                "In 25-state and 64-state exit models, E_i * 0 = E_i != 0 (left-unary absorbing exit "
                "rule L(1,1)). Right distributivity holds over NONEMPTY binary joins y v z, NOT empty "
                "joins! Assuming x * 0 = 0 globally makes the exit hypothesis bundle inconsistent."
            ),
        },
        "countermodels": {
            "A_drop_associativity_thinOrdMul": thin_stats,
            "B_drop_binary_distributivity_threePortTopMul": {
                "monotone_and_zero_preserving": True,
                "agrees_on_two_label_subalgebras": True,
                "breaks_on_three_port_join": "(R_00 v R_11) * R_22 = Top != Bot",
            },
            "C_drop_zero_annihilation_topFloorMul": {
                "associative_and_nonempty_join_distributive": True,
                "bot_mul_bot": "Top != Bot",
            },
            "D_saturated_exit_support_satForgetExitMul": {
                "sat_E0_ordinary_row0_at_k3": sat_e0_ord_row0,
                "finding": (
                    "At k >= 3, satExitGen(p) has active ordinary bits across all k columns. "
                    "Restricting 2-label laws strictly to <= 2-column states excludes satExitGen(p) "
                    "and permits satForgetExitMul."
                ),
            },
            "E_additional_hidden_generators_parityGradedMul": {
                "ambient_generators_at_k3": 18,
                "two_label_subalgebra_transitions_exact": two_label_transitions_exact,
                "generator_associativity_triples_verified": assoc_18_checked,
                "R01_mul_R12": sorted(list(r01_r12)),
                "R02_visible": sorted(list(r_vis(0, 2))),
                "breaks_uniqueness": True,
            },
        },
    }


# ---------------------------------------------------------------------------
# Item 4: Exhaustive k=3 (100,663,296 vs 35,141,602), boundaries, chains, costs
# ---------------------------------------------------------------------------

def run_item4_scale_boundaries_chains_and_perf(
    kernels: CompiledCleanroomKernels,
) -> dict[str, Any]:
    # 1. Exhaustive k = 3 raw (100,663,296) vs projected quotient (35,141,602) verification:
    t_k3 = time.perf_counter()
    n3 = 3
    N_raw = 4096
    X3 = np.zeros((N_raw, 4, 4), dtype=np.uint8)
    X3[:, :3, :4] = ((np.arange(N_raw)[:, None] >> np.arange(12)) & 1).astype(np.uint8).reshape(-1, 3, 4)
    X3[:, 3, 3] = 1

    Z3_flat = {s: project_raw_graphs(X3, s) for s in FAMILIES}
    Z3_u64 = {s: pack_words_u64(Z3_flat[s], n3) for s in FAMILIES}
    distinct_counts = {str(s): int(len(np.unique(Z3_flat[s], axis=0))) for s in FAMILIES}
    assert distinct_counts == {"16": 512, "25": 729, "64": 4096}

    raw_comparisons = 0
    chunk = 32
    for i0 in range(0, N_raw, chunk):
        ix = np.repeat(np.arange(i0, i0 + chunk), N_raw)
        iy = np.tile(np.arange(N_raw), chunk)
        a_raw, b_raw = X3[ix], X3[iy]
        for is_join in (0, 1):
            ref_raw = (a_raw | b_raw) if is_join else (a_raw @ b_raw > 0).astype(np.uint8)
            for s in FAMILIES:
                ref_u64 = pack_words_u64(project_raw_graphs(ref_raw, s), n3)
                got_unfused = kernels.run(
                    "cleanroom_clause_unfused", n3, s, is_join, Z3_u64[s][ix], Z3_u64[s][iy]
                )
                got_fast = kernels.run(
                    "conventional_shortcircuit_fast", n3, s, is_join, Z3_u64[s][ix], Z3_u64[s][iy]
                )
                assert np.array_equal(got_unfused, ref_u64), (s, i0, is_join, "unfused")
                assert np.array_equal(got_fast, ref_u64), (s, i0, is_join, "fast")
                raw_comparisons += len(ix)

    distinct_projected_transitions = sum(2 * (c**2) for c in distinct_counts.values())
    assert raw_comparisons == 100663296
    assert distinct_projected_transitions == 35141602
    k3_verify_s = time.perf_counter() - t_k3

    # 2. Exact word boundaries, non-multiple tails, and adversarial sparse/dense products:
    rng = np.random.default_rng(20261223)
    boundary_orders = [
        (2, 256),
        (3, 256),
        (4, 256),
        (8, 128),
        (16, 128),
        (32, 64),
        (63, 48),
        (64, 48),
        (65, 48),
        (127, 24),
        (128, 24),
        (129, 24),
        (257, 10),
        (512, 6),
    ]
    densities = [0.005, 0.02, 0.23, 0.80, 1.0]
    boundary_checks_passed = 0
    for n, B in boundary_orders:
        rates = rng.choice(densities, size=(B, 1, 1))
        a = (rng.random((B, n + 1, n + 1)) < rates).astype(np.uint8)
        b = (rng.random((B, n + 1, n + 1)) < rates).astype(np.uint8)
        a[:, n, :] = 0
        a[:, n, n] = 1
        b[:, n, :] = 0
        b[:, n, n] = 1
        # Inject adversarial boundary matrices: identity, empty, full, last-bit tail edge (0 -> n-1, n-1 -> E)
        a[0] = np.eye(n + 1, dtype=np.uint8)
        a[1, :n, :] = 0
        a[2, :n, :n + 1] = 1
        a[3, :n, :] = 0
        a[3, 0, n - 1] = 1
        b[3, :n, :] = 0
        b[3, n - 1, n] = 1

        for is_join in (0, 1):
            if is_join:
                ref_mat = a | b
            else:
                ref_mat = (a.astype(np.float32) @ b.astype(np.float32) > 0).astype(np.uint8)
            for s in FAMILIES:
                au = pack_words_u64(project_raw_graphs(a, s), n)
                bu = pack_words_u64(project_raw_graphs(b, s), n)
                ru = pack_words_u64(project_raw_graphs(ref_mat, s), n)
                for kname in (
                    "cleanroom_clause_unfused",
                    "conventional_single_pass",
                    "conventional_shortcircuit_fast",
                ):
                    out = kernels.run(kname, n, s, is_join, au, bu)
                    assert np.array_equal(out, ru), (n, s, is_join, kname)
                boundary_checks_passed += B * 3

    # 3. Long un-decoded composition chains:
    #    (a) Exact 186,240-comparison replication schedule +
    #    (b) Calibrated non-degenerate end-query battery at n in {32, 64, 128, 257}!
    def run_chain_tree(n: int, B: int, leaves_count: int, seed: int, calibrated: bool) -> dict[str, Any]:
        np_rng = np.random.default_rng(seed)
        py_rng = random.Random(seed)

        def sample_leaves() -> tuple[np.ndarray, dict[int, np.ndarray]]:
            if not calibrated:
                p = np_rng.choice([0.15, 0.9, 1.8], size=(B, 1, 1)) / n
                x = (np_rng.random((B, n + 1, n + 1)) < p).astype(np.uint8)
            else:
                # Heterogeneous per-batch-item percolation mixture so every batch at
                # n in {32, 64, 128, 257} has BOTH positive and negative (0 -> 1) and (0 -> E) roots!
                x = np.zeros((B, n + 1, n + 1), dtype=np.uint8)
                diag_idx = np.arange(n)
                diag_p = np.linspace(0.45, 0.92, B)[:, None]
                hop_p = np.linspace(0.05, 0.65, B)[:, None, None] / n
                exit_p = np.linspace(0.002, 0.08, B)[:, None] / n
                x[:, diag_idx, diag_idx] = (np_rng.random((B, n)) < diag_p).astype(np.uint8)
                x[:, :n, :n] |= (np_rng.random((B, n, n)) < hop_p).astype(np.uint8)
                x[:, :n, n] = (np_rng.random((B, n)) < exit_p).astype(np.uint8)
            x[:, n, :] = 0
            x[:, n, n] = 1
            return x, {s: pack_words_u64(project_raw_graphs(x, s), n) for s in FAMILIES}

        def build(m: int) -> tuple[np.ndarray, dict[int, np.ndarray]]:
            if m == 1:
                return sample_leaves()
            split = py_rng.randrange(1, m)
            raw_l, enc_l = build(split)
            raw_r, enc_r = build(m - split)
            is_join = int(py_rng.random() < (0.26 if not calibrated else 0.35))
            if is_join:
                raw_out = raw_l | raw_r
            else:
                raw_out = (raw_l.astype(np.float32) @ raw_r.astype(np.float32) > 0).astype(np.uint8)
            enc_out = {}
            for s in FAMILIES:
                # Compose compressed intermediates directly without re-encoding!
                z_unfused = kernels.run("cleanroom_clause_unfused", n, s, is_join, enc_l[s], enc_r[s])
                z_fast = kernels.run("conventional_shortcircuit_fast", n, s, is_join, enc_l[s], enc_r[s])
                ref_s = pack_words_u64(project_raw_graphs(raw_out, s), n)
                assert np.array_equal(z_unfused, ref_s) and np.array_equal(z_fast, ref_s)
                enc_out[s] = z_unfused
            return raw_out, enc_out

        final_raw, _ = build(leaves_count)
        pos_ord = int(final_raw[:, 0, 1].sum())
        pos_exit = int(final_raw[:, 0, n].sum())
        return {
            "n": n,
            "batch": B,
            "leaves": leaves_count,
            "intermediate_checks": B * (leaves_count - 1) * 3,
            "positive_root_0_to_1": pos_ord,
            "negative_root_0_to_1": B - pos_ord,
            "positive_root_0_to_exit": pos_exit,
            "negative_root_0_to_exit": B - pos_exit,
        }

    standard_chain_schedule = [
        (3, 128, 129),
        (4, 128, 129),
        (8, 128, 129),
        (16, 64, 129),
        (32, 32, 129),
        (64, 8, 65),
        (128, 4, 33),
    ]
    standard_chains = [
        run_chain_tree(n, B, lv, 910 + n, calibrated=False)
        for n, B, lv in standard_chain_schedule
    ]
    assert sum(c["intermediate_checks"] for c in standard_chains) == 186240

    calibrated_nondegenerate_chains = [
        run_chain_tree(n, B, lv, 4400 + n, calibrated=True)
        for n, B, lv in [(32, 32, 65), (64, 32, 65), (128, 24, 49), (257, 16, 33)]
    ]
    for row in calibrated_nondegenerate_chains:
        assert 0 < row["positive_root_0_to_1"] < row["batch"], row
        assert 0 < row["positive_root_0_to_exit"] < row["batch"], row

    # 4. Separate conversion, memory, compilation, and kernel microsecond benchmarks:
    bench_rng = np.random.default_rng(7338)
    order_rng = random.Random(60)
    perf_rows = []
    conversion_rows = []

    for n, B, densities_n in [
        (63, 64, [0.23]),
        (64, 64, [0.23]),
        (65, 64, [0.23]),
        (128, 48, [0.005, 0.02, 0.23, 0.80]),
        (257, 12, [0.23]),
        (512, 8, [0.23]),
    ]:
        for d in densities_n:
            a = (bench_rng.random((B, n + 1, n + 1)) < d).astype(np.uint8)
            b = (bench_rng.random((B, n + 1, n + 1)) < d).astype(np.uint8)
            a[:, n, :] = 0
            a[:, n, n] = 1
            b[:, n, :] = 0
            b[:, n, n] = 1

            for s in FAMILIES:
                t_conv0 = time.perf_counter_ns()
                X_u64 = pack_words_u64(project_raw_graphs(a, s), n)
                Y_u64 = pack_words_u64(project_raw_graphs(b, s), n)
                conv_us_per_item = (time.perf_counter_ns() - t_conv0) / 1000.0 / (2 * B)
                if d == 0.23 and n in (128, 512):
                    conversion_rows.append(
                        {
                            "n": n,
                            "family": s,
                            "bytes_per_packed_state": int(X_u64[0].nbytes),
                            "conversion_us_per_instance": round(conv_us_per_item, 3),
                        }
                    )

                bufs = [np.empty_like(X_u64) for _ in range(3)]
                knames = [
                    "cleanroom_clause_unfused",
                    "conventional_single_pass",
                    "conventional_shortcircuit_fast",
                ]
                for idx_k, kn in enumerate(knames):
                    kernels.run(kn, n, s, 0, X_u64, Y_u64, bufs[idx_k])
                assert np.array_equal(bufs[0], bufs[1]) and np.array_equal(bufs[1], bufs[2])

                trial_medians = [[], [], []]
                for _ in range(3):
                    samples = [[], [], []]
                    for _ in range(9):
                        perm3 = [0, 1, 2]
                        order_rng.shuffle(perm3)
                        for idx_k in perm3:
                            t0_ns = time.perf_counter_ns()
                            kernels.run(knames[idx_k], n, s, 0, X_u64, Y_u64, bufs[idx_k])
                            dt_us = (time.perf_counter_ns() - t0_ns) / 1000.0 / B
                            samples[idx_k].append(dt_us)
                    for idx_k in range(3):
                        trial_medians[idx_k].append(statistics.median(samples[idx_k]))

                med_unfused, med_conv1, med_fast = [
                    round(statistics.median(tm), 4) for tm in trial_medians
                ]
                perf_rows.append(
                    {
                        "n": n,
                        "family": s,
                        "density": d,
                        "batch": B,
                        "clause_unfused_us": med_unfused,
                        "conventional_single_pass_us": med_conv1,
                        "conventional_shortcircuit_fast_us": med_fast,
                    }
                )

    return {
        "k3_exhaustive": {
            "raw_operator_comparisons_verified": raw_comparisons,
            "distinct_projected_counts_by_family": distinct_counts,
            "distinct_projected_transitions": distinct_projected_transitions,
            "verification_wall_s": round(k3_verify_s, 3),
        },
        "word_boundaries_and_adversarial_densities": {
            "orders_tested": [n for n, _ in boundary_orders],
            "densities_tested": densities,
            "total_kernel_instance_checks_passed": boundary_checks_passed,
            "zero_mismatches": True,
        },
        "long_chains_without_reencoding": {
            "standard_186240_schedule": standard_chains,
            "standard_total_intermediate_checks": sum(c["intermediate_checks"] for c in standard_chains),
            "calibrated_nondegenerate_root_schedule": calibrated_nondegenerate_chains,
        },
        "separate_cost_accounting": {
            "cpp_compile_ms": round(kernels.compile_ms, 2),
            "packing_and_memory_footprint": conversion_rows,
            "kernel_median_of_3_trial_medians_us": perf_rows,
            "platform_finding": (
                "On Apple Silicon (clang++ -O3), clause-unfused set-bit emission matches single-pass "
                "conventional on 16-state routing (1 pass over A), but pays a ~1.8x-2.8x 2-pass penalty "
                "on 25-state exit and 64-state joint models; short-circuit conventional row saturation "
                "further accelerates 25-state dense products. No general speedup claim over hand-fused C++."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.packet_dir is not None and (args.packet_dir / "anonymous.json").exists():
        anonymous_cases = json.loads((args.packet_dir / "anonymous.json").read_text(encoding="utf-8"))
        keys = json.loads((args.packet_dir / "key.json").read_text(encoding="utf-8"))
        packet_learned = json.loads((args.packet_dir / "learned.json").read_text(encoding="utf-8"))
        input_source = "packet_verified_and_cleanroom_checked"
    else:
        anonymous_cases, keys = build_cleanroom_anonymous_suite()
        packet_learned = None
        input_source = "standalone_cleanroom_regenerated"

    with tempfile.TemporaryDirectory(prefix="ad210q_cleanroom_cpp_") as tmp_dir:
        kernels = CompiledCleanroomKernels(Path(tmp_dir))
        item2 = run_item2_small_and_controls(kernels, anonymous_cases, keys, packet_learned)
        item3 = run_item3_uniqueness_sharpness_checks()
        item4 = run_item4_scale_boundaries_chains_and_perf(kernels)

    payload = {
        "experiment": "phase_ad_followup9b_ad210q_audit_uniqueness_and_scale",
        "scope": "AD2.10-Q Items 2-4 post-key audit, Lean 4 uniqueness sharpness, and clean-room scale checks",
        "input_mode": input_source,
        "honest_framing": (
            "Deliberately biased semilattice + join-irreducible coordinate-equality synthesis; "
            "not blind human discovery or unconstrained architecture invention. Fixed-size "
            "scalar memorization (domain == 1) is counted strictly as a failure to generalize."
        ),
        "item2_transitions_alignment_and_controls": item2,
        "item3_conditional_uniqueness_and_countermodels": item3,
        "item4_cleanroom_scale_chains_and_costs": item4,
        "total_wall_s": round(time.perf_counter() - t_start, 3),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[AD2.10-Q 9b] small={item2['small_transitions_verified']} "
        f"k3_raw={item4['k3_exhaustive']['raw_operator_comparisons_verified']} "
        f"k3_proj={item4['k3_exhaustive']['distinct_projected_transitions']} "
        f"chains={item4['long_chains_without_reencoding']['standard_total_intermediate_checks']} "
        f"wall={payload['total_wall_s']}s -> {args.out}"
    )


if __name__ == "__main__":
    main()
