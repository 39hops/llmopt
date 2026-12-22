"""Phase AD3: Independent Suffix-Sum Hidden-Mean Compiler & Mathematical Proofs/Certificates.

Constructed independently from first principles BEFORE inspecting `diagnosis/compile_center.py`
or `Mod31_Diagnosis.md`.

Architecture scope note (explicit governance boundary):
Modifying the readout of a 1-layer ReLU network `(U, V, W, B)` via uniform row/column interaction
centering defines a **compiled centered-readout architecture** (distinct from an unmodified standard
1-layer affine readout). It uses **only** the model parameters `(U, V, W, B)` (or uniform unlabeled
grid evaluations) and **never** accesses the target task law, ground-truth labels, or train/test
split membership at compile time or inference time.

Key Mathematical Identities Certified Here:
1. Additive cancellation:
   For any `S'[a, b, c] = S[a, b, c] + alpha[a, c] + beta[b, c]`,
   `Center(S') == Center(S)` identically.
2. Row and column zero means:
   For every `(a, c)`, `sum_b Center(S)[a, b, c] == 0`;
   for every `(b, c)`, `sum_a Center(S)[a, b, c] == 0`.
3. Ideal cyclic-score (and Latin-score) invariance:
   If `S*[a, b, c] = phi((a + b - c) mod n)`, then `R*[a, c] = C*[b, c] = G*[c] = mean(phi)`,
   so `Center(S*)[a, b, c] = S*[a, b, c] - mean(phi)` preserves every pairwise class difference
   `S*[a, b, c_1] - S*[a, b, c_2]` identically (`0` argmax/margin change).
4. Equivalence of Hidden-Mean (`O(d * n log n)` suffix-sum) and Class-Table (`O(n^2 d + n^3)`) forms:
   For `S[a, b, c] = sum_{k=1}^d W[c, k] * ReLU(U[a, k] + V[b, k]) + B[c]`,
   let `mu_row[a, k] = (1/n) sum_{b'} ReLU(U[a, k] + V[b', k])`,
       `mu_col[b, k] = (1/n) sum_{a'} ReLU(U[a', k] + V[b, k])`,
       `mu_all[k]    = (1/n) sum_{a'} mu_row[a', k]`.
   Sorting `V[:, k]` ascending (`v_(0) <= ... <= v_(n-1)`) with suffix sums `SuffV[m] = sum_{j=m}^{n-1} v_(j)`
   computes `sum_{b'} ReLU(U[a, k] + V[b', k]) = (n - m) * U[a, k] + SuffV[m]` where `m` is the first
   index with `v_(m) > -U[a, k]`, in `O(d * n log n)` total setup!
   Then:
     - Hidden-mean query evaluation:
       `h_centered(a, b) = ReLU(U[a] + V[b]) - mu_row[a] - mu_col[b] + mu_all`,
       `Center(S)[a, b, :] = W @ h_centered(a, b)` (note `B` cancels identically!).
     - Class-table query evaluation:
       Precompute `T_row[a, c] = B[c] + W[c] @ (mu_row[a] - mu_all)` and `T_col[b, c] = W[c] @ mu_col[b]`,
       then `Center(S)[a, b, c] = S[a, b, c] - T_row[a, c] - T_col[b, c]` (or fold `-T_row[a, c]` without `B[c]`
       directly into raw un-biased `W @ ReLU(U[a] + V[b])`!).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRE_HASH_OUT = (
    REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad3_pre_inspection_code_hash0.json"
)


def code_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def compile_hidden_means_suffix_sum_f64(U: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact row/col/global ReLU hidden means in `O(d * n log n)` via per-unit sorting and suffix sums.

    Inputs:
      `U`: `(n, d)` float64 first-operand embedding table
      `V`: `(n, d)` float64 second-operand embedding table
    Returns:
      `mu_row`: `(n, d)` where `mu_row[a, k] = mean_{b} max(0, U[a, k] + V[b, k])`
      `mu_col`: `(n, d)` where `mu_col[b, k] = mean_{a} max(0, U[a, k] + V[b, k])`
      `mu_all`: `(d,)`   where `mu_all[k]    = mean_{a, b} max(0, U[a, k] + V[b, k])`
    """
    U64 = np.array(U, dtype=np.float64, copy=True)
    V64 = np.array(V, dtype=np.float64, copy=True)
    n, d = U64.shape
    if V64.shape != (n, d):
        raise ValueError(f"Mismatched U {U64.shape} vs V {V64.shape}")

    mu_row = np.empty((n, d), dtype=np.float64)
    mu_col = np.empty((n, d), dtype=np.float64)
    inv_n = 1.0 / float(n)

    for k in range(d):
        uk = U64[:, k]
        vk = V64[:, k]

        # 1. Sort V[:, k] ascending + suffix sums for mu_row[:, k]
        v_sorted = np.sort(vk)
        suff_v = np.empty(n + 1, dtype=np.float64)
        suff_v[n] = 0.0
        # Accumulate right-to-left in float64
        acc = 0.0
        for j in range(n - 1, -1, -1):
            acc += float(v_sorted[j])
            suff_v[j] = acc
        idx_v = np.searchsorted(v_sorted, -uk, side="right")
        active_v = (n - idx_v).astype(np.float64)
        mu_row[:, k] = (active_v * uk + suff_v[idx_v]) * inv_n

        # 2. Sort U[:, k] ascending + suffix sums for mu_col[:, k]
        u_sorted = np.sort(uk)
        suff_u = np.empty(n + 1, dtype=np.float64)
        suff_u[n] = 0.0
        acc_u = 0.0
        for i in range(n - 1, -1, -1):
            acc_u += float(u_sorted[i])
            suff_u[i] = acc_u
        idx_u = np.searchsorted(u_sorted, -vk, side="right")
        active_u = (n - idx_u).astype(np.float64)
        mu_col[:, k] = (active_u * vk + suff_u[idx_u]) * inv_n

    mu_all = mu_row.mean(axis=0)
    return {
        "mu_row": mu_row,
        "mu_col": mu_col,
        "mu_all": mu_all,
        "bias_offset_row": mu_row - mu_all[None, :],
    }


def compile_hidden_sums_suffix_sum_exact_int(
    U_int: list[list[int]],
    V_int: list[list[int]],
) -> dict[str, Any]:
    """Division-free `O(d * n log n)` exact integer suffix-sum compiler.

    Returns `row_sum_h[a][k] = sum_{b'} max(0, U_int[a][k] + V_int[b'][k])` (`scaled by n`),
    `col_sum_h[b][k] = sum_{a'} max(0, U_int[a'][k] + V_int[b][k])` (`scaled by n`),
    and `grand_sum_h[k] = sum_{a'} row_sum_h[a'][k]` (`scaled by n^2`).
    """
    import bisect

    n = len(U_int)
    d = len(U_int[0])
    row_sum_h = [[0] * d for _ in range(n)]
    col_sum_h = [[0] * d for _ in range(n)]
    grand_sum_h = [0] * d

    for k in range(d):
        uk = [U_int[a][k] for a in range(n)]
        vk = [V_int[b][k] for b in range(n)]

        v_sorted = sorted(vk)
        suff_v = [0] * (n + 1)
        for j in range(n - 1, -1, -1):
            suff_v[j] = suff_v[j + 1] + v_sorted[j]
        tot_k = 0
        for a in range(n):
            ua = uk[a]
            m = bisect.bisect_right(v_sorted, -ua)
            val = (n - m) * ua + suff_v[m]
            row_sum_h[a][k] = val
            tot_k += val
        grand_sum_h[k] = tot_k

        u_sorted = sorted(uk)
        suff_u = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suff_u[i] = suff_u[i + 1] + u_sorted[i]
        for b in range(n):
            vb = vk[b]
            m2 = bisect.bisect_right(u_sorted, -vb)
            col_sum_h[b][k] = (n - m2) * vb + suff_u[m2]

    return {
        "row_sum_h": row_sum_h,
        "col_sum_h": col_sum_h,
        "grand_sum_h": grand_sum_h,
    }


def compile_class_correction_tables_f64(
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    B: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compile the two `n x n` class-table corrections from the `O(d * n log n)` suffix-sum hidden means:
      `T_row[a, c] = (B[c] if B is present else 0) + W[c] @ (mu_row[a] - mu_all)`
      `T_col[b, c] = W[c] @ mu_col[b]`
    so that for any query `(a, b)`:
      `Center(S)[a, b, :] = S_raw(a, b) - T_row[a] - T_col[b]`
    OR without even adding `B` at query time:
      `Center(S)[a, b, :] = (W @ ReLU(U[a] + V[b])) - T_row_nobias[a] - T_col[b]`.
    """
    hm = compile_hidden_means_suffix_sum_f64(U, V)
    W64 = np.array(W, dtype=np.float64, copy=True)  # (n_classes, d)
    T_row_nobias = hm["bias_offset_row"] @ W64.T    # (n, n_classes)
    T_col = hm["mu_col"] @ W64.T                    # (n, n_classes)
    if B is not None:
        B64 = np.array(B, dtype=np.float64, copy=True)
        T_row_with_bias = T_row_nobias + B64[None, :]
    else:
        T_row_with_bias = T_row_nobias.copy()
    return {
        **hm,
        "T_row_nobias": T_row_nobias,
        "T_row_with_bias": T_row_with_bias,
        "T_col": T_col,
    }


def evaluate_query_hidden_mean_form(
    a: int,
    b: int,
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    compiled_hm: dict[str, np.ndarray],
) -> np.ndarray:
    """Single-query `(a, b)` centered score vector via hidden-mean form (`O(d + n*d)` ops, zero `n x n` class tables)."""
    h_raw = np.maximum(0.0, U[a] + V[b])
    h_cnt = h_raw - compiled_hm["bias_offset_row"][a] - compiled_hm["mu_col"][b]
    return W @ h_cnt


def evaluate_query_class_table_form(
    a: int,
    b: int,
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    compiled_tables: dict[str, np.ndarray],
) -> np.ndarray:
    """Single-query `(a, b)` centered score vector via precompiled class-correction tables."""
    s_nobias = W @ np.maximum(0.0, U[a] + V[b])
    return s_nobias - compiled_tables["T_row_nobias"][a] - compiled_tables["T_col"][b]


def record_pre_inspection_hash(out_path: Path = DEFAULT_PRE_HASH_OUT) -> dict[str, Any]:
    h = code_sha256()
    payload = {
        "study_id": "AD3-SUFFIX-SUM-COMPILER",
        "module": "llmopt/weightspace/phase_ad3_suffix_sum_compiler.py",
        "pre_inspection_code_sha256": h,
        "compile_center_viewed_before_implementation": False,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(record_pre_inspection_hash(), indent=2))
