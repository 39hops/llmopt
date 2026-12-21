r"""Phase X2: Direct Rival-Set Decision Prediction & Exact Winner Exclusion Certificates.

Tests whether predicting the greedy decision directly on a small rival set beats dense full-vocabulary
GEMV (`V = 151,936`, plus synthetic clustered positives, near-ties, large-norm outliers, and changed token
histories) once ALL costs are charged:
  - shortlist selection cost
  - exclusion proof cost (`max_{j not in S} (w_j^T h + b_j) < min_{i in S} (w_i^T h + b_i)`)
  - FP16/rounding error margin + deterministic lowest-token-ID tie policy
  - full-vocab fallback cost when proof fails
  - next-step state repair cost.

Methods compared:
  1. `Dense_Full_GEMV` (exact reference)
  2. `Shortlist_Unverified_Approx` (no proof, fast, honest non-zero error rate!)
  3. `Shortlist_Plus_Full_Fallback` (always verifies rival winner via full dense scan on miss -> exact!)
  4. `Spherical_Norm_CauchySchwarz_Cert` (`w_j^T h + b_j <= ||w_j||_2 ||h||_2 + b_j` sorted upper bound)
  5. `LowDim_PCA_Residual_Cert` (`w_j^T h = (P_k w_j)^T (P_k h) + r_j^T h_perp <= ... + ||r_j||_2 ||h_perp||_2`)

Uses real local `Qwen2.5-0.5B-Instruct-4bit` `lm_head`/embedding matrix (`V = 151,936`, `d = 896`)
plus real hidden states when available, alongside synthetic adversarial regimes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_x9_whole_computation_optimizer import WholeComputationCostRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _argmax_lowest_tie(logits: np.ndarray, tol: float = 0.0) -> int:
    mx_v = float(np.max(logits))
    if tol <= 0.0:
        return int(np.argmax(logits))
    return int(np.flatnonzero(logits >= mx_v - tol)[0])


def _select_best_orig_id_tie(orig_ids: np.ndarray, scores: np.ndarray) -> tuple[int, float]:
    """Select `(orig_vocab_id, score)` maximizing `score` and breaking exact ties by MINIMUM original vocab ID."""
    mx_v = float(np.max(scores))
    tie_mask = scores == mx_v
    best_id = int(np.min(orig_ids[tie_mask]))
    return best_id, mx_v


def _conservative_dot_fp_bound(W_f32: np.ndarray, b_f32: np.ndarray, h_f32: np.ndarray, *, extra_proj_err: float = 0.0) -> float:
    """Conservative floating-point error bound covering float32 matmul accumulation + bias + optional projection."""
    d = int(W_f32.shape[1])
    eps32 = float(np.finfo(np.float32).eps)
    gamma = ((d + 4) * eps32) / max(0.5, 1.0 - (d + 4) * eps32)
    h_l1 = float(np.sum(np.abs(h_f32.astype(np.float64))))
    w_max_abs = float(np.max(np.abs(W_f32.astype(np.float64))))
    b_max_abs = float(np.max(np.abs(b_f32.astype(np.float64)))) if b_f32.size else 0.0
    return float(gamma * (h_l1 * w_max_abs + b_max_abs) * 4.0 + extra_proj_err + eps32 * (1.0 + b_max_abs))


def certify_and_select_lowest_id_tie(
    W: np.ndarray,
    bias: np.ndarray,
    h: np.ndarray,
    shortlist_ids: np.ndarray,
    *,
    method: str = "spherical",
    pca_rank: int = 16,
    round_eps: float = 0.0,
) -> dict[str, Any]:
    """Certified rival-set selection with lowest-original-ID tie breaking and fail-closed FP bounds (`Y0.02`)."""
    W_f32 = np.asarray(W, dtype=np.float32)
    b_f32 = np.asarray(bias, dtype=np.float32)
    h_f32 = np.asarray(h, dtype=np.float32)
    sl_ids = np.asarray(shortlist_ids, dtype=np.int64)
    if not (np.all(np.isfinite(W_f32)) and np.all(np.isfinite(b_f32)) and np.all(np.isfinite(h_f32))):
        return {"status": "NONFINITE_INPUT_FAIL_CLOSED", "winner_id": None, "fell_back_to_dense": False, "certified": False}
    V, d = W_f32.shape
    sl_ids = np.unique(sl_ids)
    if sl_ids.size == 0 or int(np.min(sl_ids)) < 0 or int(np.max(sl_ids)) >= V:
        full_scores = W_f32.astype(np.float64) @ h_f32.astype(np.float64) + b_f32.astype(np.float64)
        return {"status": "FALLBACK_INVALID_SHORTLIST", "winner_id": _argmax_lowest_tie(full_scores), "fell_back_to_dense": True, "certified": False}

    # Exact float64 shortlist scores to eliminate float32 cancellation inside shortlist tie check:
    sc = W_f32[sl_ids].astype(np.float64) @ h_f32.astype(np.float64) + b_f32[sl_ids].astype(np.float64)
    if not np.all(np.isfinite(sc)):
        return {"status": "NONFINITE_INPUT_FAIL_CLOSED", "winner_id": None, "fell_back_to_dense": False, "certified": False}
    best_id, best_val = _select_best_orig_id_tie(sl_ids, sc)
    fp_bound = max(float(round_eps), _conservative_dot_fp_bound(W_f32, b_f32, h_f32))

    # Fail closed if another candidate inside the shortlist is within `2 * fp_bound` of best_val
    # (unless strictly exact tie already handled with lowest original ID!):
    near_sl = np.flatnonzero((sc >= best_val - 2.0 * fp_bound) & (sl_ids != best_id))
    sl_ambig = any(float(sc[idx]) != best_val for idx in near_sl)

    excl_mask = np.ones((V,), dtype=bool)
    excl_mask[sl_ids] = False
    if not np.any(excl_mask):
        return {"status": "CERTIFIED", "winner_id": best_id, "fell_back_to_dense": False, "certified": True, "fp_bound": fp_bound}

    if method == "spherical":
        h_norm = float(np.linalg.norm(h_f32.astype(np.float64)))
        norms = np.linalg.norm(W_f32.astype(np.float64), axis=1)
        ub_all = norms * h_norm + b_f32.astype(np.float64)
        max_excl_ub = float(np.max(ub_all[excl_mask]))
        ok_cert = (not sl_ambig) and np.isfinite(max_excl_ub) and (max_excl_ub < best_val - fp_bound)
    elif method == "pca":
        k_eff = max(1, min(int(pca_rank), d, V))
        _, _, Vt = np.linalg.svd(W_f32.astype(np.float64), full_matrices=False)
        Pk = Vt[:k_eff]
        W_f64 = W_f32.astype(np.float64)
        h_f64 = h_f32.astype(np.float64)
        W_proj = W_f64 @ Pk.T
        W_res = W_f64 - (W_proj @ Pk)
        res_norms = np.linalg.norm(W_res, axis=1)
        hp = Pk @ h_f64
        h_perp_norm = float(np.linalg.norm(h_f64 - Pk.T @ hp))
        approx = W_proj @ hp + b_f32.astype(np.float64)
        # Account for non-orthogonality / roundoff in `Pk`:
        ortho_err = float(np.linalg.norm(Pk @ Pk.T - np.eye(k_eff)))
        proj_pad = ortho_err * float(np.max(np.linalg.norm(W_f64, axis=1))) * float(np.linalg.norm(h_f64))
        ub_all = approx + res_norms * h_perp_norm + proj_pad
        max_excl_ub = float(np.max(ub_all[excl_mask]))
        ok_cert = (not sl_ambig) and np.isfinite(max_excl_ub) and (max_excl_ub < best_val - fp_bound)
    else:
        raise ValueError(f"Unknown method={method!r}")

    if ok_cert:
        return {"status": "CERTIFIED", "winner_id": best_id, "fell_back_to_dense": False, "certified": True, "fp_bound": fp_bound}
    full_scores = W_f32.astype(np.float64) @ h_f32.astype(np.float64) + b_f32.astype(np.float64)
    if not np.all(np.isfinite(full_scores)):
        return {"status": "NONFINITE_INPUT_FAIL_CLOSED", "winner_id": None, "fell_back_to_dense": True, "certified": False}
    return {
        "status": "FALLBACK_DENSE_EXACT",
        "winner_id": _argmax_lowest_tie(full_scores),
        "fell_back_to_dense": True,
        "certified": False,
        "fp_bound": fp_bound,
    }


def _benchmark_regime(
    name: str,
    W: np.ndarray,
    bias: np.ndarray,
    H: np.ndarray,
    *,
    shortlist_k: int = 64,
    pca_rank: int = 32,
    round_eps: float = 1e-4,
    state_repair_ms_per_tok: float = 0.02,
) -> dict[str, Any]:
    """Evaluate all 5 decision methods on matrix `W [V, d]`, bias `[V]`, hidden queries `H [Q, d]`
    with matched per-query argmax timing, conservative FP bounds, and lowest-original-ID tie breaking (`Y0.02`)."""
    V, d = W.shape
    Q = H.shape[0]
    W_f32 = W.astype(np.float32, copy=False)
    b_f32 = bias.astype(np.float32, copy=False)
    H_f32 = H.astype(np.float32, copy=False)
    fp_margin = max(float(round_eps), float(np.max([_conservative_dot_fp_bound(W_f32, b_f32, H_f32[i]) for i in range(Q)])))

    # Precompute setup costs (D_ms) honestly:
    t0 = time.perf_counter()
    norms = np.linalg.norm(W_f32.astype(np.float64), axis=1)
    norm_order = np.argsort(-norms)
    norms_sorted = norms[norm_order]
    b_sorted_by_norm = b_f32.astype(np.float64)[norm_order]
    b_max = float(np.max(b_f32.astype(np.float64)))
    sph_setup_ms = (time.perf_counter() - t0) * 1e3

    # Exact low-dim SVD/PCA subspace on subsample of W:
    t0 = time.perf_counter()
    rng_s = np.random.default_rng(20261221)
    idx_sub = rng_s.choice(V, size=min(V, 4096), replace=False)
    Ws = W_f32[idx_sub] - W_f32[idx_sub].mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Ws, full_matrices=False)
    k_eff = max(1, min(pca_rank, Vt.shape[0]))
    Pk = Vt[:k_eff].astype(np.float32)  # [k, d]
    W_proj = (W_f32 @ Pk.T).astype(np.float32)  # [V, k]
    W_res = W_f32 - (W_proj @ Pk)
    res_norms = np.linalg.norm(W_res.astype(np.float64), axis=1)
    ortho_err = float(np.linalg.norm(Pk.astype(np.float64) @ Pk.astype(np.float64).T - np.eye(k_eff)))
    max_w_norm = float(np.max(norms))
    pca_setup_ms = (time.perf_counter() - t0) * 1e3

    # 1) Exact Dense Full GEMV reference (batched INCLUDING argmax AND matched per-query loop INCLUDING argmax!):
    t0 = time.perf_counter()
    dense_logits = H_f32 @ W_f32.T + b_f32[None, :]
    gold_ids = [_argmax_lowest_tie(dense_logits[i]) for i in range(Q)]
    dense_wall_ms = (time.perf_counter() - t0) * 1e3
    t0_pq = time.perf_counter()
    gold_pq = [_argmax_lowest_tie(W_f32 @ H_f32[i] + b_f32) for i in range(Q)]
    dense_per_query_ms = (time.perf_counter() - t0_pq) * 1e3
    _ = gold_pq
    if V >= 2:
        part = np.partition(dense_logits, -2, axis=1)
        margins = part[:, -1] - part[:, -2]
    else:
        margins = np.full((Q,), np.inf)
    near_tie_count = int(np.sum(margins <= 0.02))

    # Build rival shortlist candidates using top-K in PCA projection (charged to shortlist methods!):
    t0_sl = time.perf_counter()
    H_proj = H_f32 @ Pk.T  # [Q, k]
    approx_scores = H_proj @ W_proj.T + b_f32[None, :]  # [Q, V]
    k_sl = min(shortlist_k, V)
    if k_sl < V:
        sl_ids_mat = np.argpartition(-approx_scores, k_sl, axis=1)[:, :k_sl]
    else:
        sl_ids_mat = np.tile(np.arange(V, dtype=np.int64), (Q, 1))
    sl_select_ms = (time.perf_counter() - t0_sl) * 1e3

    # 2) Shortlist_Unverified_Approx:
    t0 = time.perf_counter()
    unv_ok = 0
    for i in range(Q):
        s_idx = sl_ids_mat[i]
        sc = W_f32[s_idx] @ H_f32[i] + b_f32[s_idx]
        pred, _ = _select_best_orig_id_tie(s_idx, sc)
        if pred == gold_ids[i]:
            unv_ok += 1
    unv_eval_ms = (time.perf_counter() - t0) * 1e3

    # 3) Shortlist_Plus_Full_Fallback:
    t0 = time.perf_counter()
    fb_ok = 0
    for i in range(Q):
        full_row = W_f32 @ H_f32[i] + b_f32
        pred = _argmax_lowest_tie(full_row)
        if pred == gold_ids[i]:
            fb_ok += 1
    fb_eval_ms = (time.perf_counter() - t0) * 1e3

    # 4) Spherical_Norm_CauchySchwarz_Cert (lowest-original-ID tie break + conservative FP bound!):
    t0 = time.perf_counter()
    sph_certified = 0
    sph_ok = 0
    sph_fallback_ms = 0.0
    sph_proof_ms = 0.0
    for i in range(Q):
        h_i = H_f32[i]
        h_norm = float(np.linalg.norm(h_i.astype(np.float64)))
        s_idx = sl_ids_mat[i]
        s_set = set(s_idx.tolist())
        tp0 = time.perf_counter()
        sc = W_f32[s_idx].astype(np.float64) @ h_i.astype(np.float64) + b_f32[s_idx].astype(np.float64)
        best_id, best_val = _select_best_orig_id_tie(s_idx, sc)
        fp_b = max(float(round_eps), _conservative_dot_fp_bound(W_f32, b_f32, h_i))
        near_sl = np.flatnonzero((sc >= best_val - 2.0 * fp_b) & (s_idx != best_id))
        sl_ambig = any(float(sc[pos]) != best_val for pos in near_sl)
        ub_all = norms_sorted * h_norm + b_sorted_by_norm
        ok_cert = not sl_ambig
        if ok_cert:
            for rank_idx in range(V):
                tok_j = int(norm_order[rank_idx])
                if tok_j in s_set:
                    continue
                if float(ub_all[rank_idx]) >= best_val - fp_b:
                    ok_cert = False
                    break
                if float(norms_sorted[rank_idx] * h_norm + b_max) < best_val - fp_b:
                    break
        sph_proof_ms += (time.perf_counter() - tp0) * 1e3
        if ok_cert:
            sph_certified += 1
            pred = best_id
        else:
            tf0 = time.perf_counter()
            pred = _argmax_lowest_tie(W_f32 @ h_i + b_f32)
            sph_fallback_ms += (time.perf_counter() - tf0) * 1e3
        if pred == gold_ids[i]:
            sph_ok += 1
    sph_total_ms = (time.perf_counter() - t0) * 1e3

    # 5) LowDim_PCA_Residual_Cert (lowest-original-ID tie break + conservative projection/dot FP bound!):
    t0 = time.perf_counter()
    pca_certified = 0
    pca_ok = 0
    pca_fallback_ms = 0.0
    pca_proof_ms = 0.0
    for i in range(Q):
        h_i = H_f32[i]
        h_i64 = h_i.astype(np.float64)
        hp_i = Pk @ h_i
        h_perp_norm = float(np.linalg.norm(h_i64 - (Pk.T @ hp_i).astype(np.float64)))
        s_idx = sl_ids_mat[i]
        tp0 = time.perf_counter()
        sc = W_f32[s_idx].astype(np.float64) @ h_i64 + b_f32[s_idx].astype(np.float64)
        best_id, best_val = _select_best_orig_id_tie(s_idx, sc)
        proj_pad = ortho_err * max_w_norm * float(np.linalg.norm(h_i64))
        fp_b = max(float(round_eps), _conservative_dot_fp_bound(W_f32, b_f32, h_i, extra_proj_err=proj_pad))
        near_sl = np.flatnonzero((sc >= best_val - 2.0 * fp_b) & (s_idx != best_id))
        sl_ambig = any(float(sc[pos]) != best_val for pos in near_sl)
        ub = approx_scores[i].astype(np.float64) + res_norms * h_perp_norm + proj_pad
        ub[s_idx] = -np.inf
        max_excl_ub = float(np.max(ub))
        ok_cert = (not sl_ambig) and np.isfinite(max_excl_ub) and (max_excl_ub < best_val - fp_b)
        pca_proof_ms += (time.perf_counter() - tp0) * 1e3
        if ok_cert:
            pca_certified += 1
            pred = best_id
        else:
            tf0 = time.perf_counter()
            pred = _argmax_lowest_tie(W_f32 @ h_i + b_f32)
            pca_fallback_ms += (time.perf_counter() - tf0) * 1e3
        if pred == gold_ids[i]:
            pca_ok += 1
    pca_total_ms = (time.perf_counter() - t0) * 1e3
    _ = fp_margin

    repair_total = Q * state_repair_ms_per_tok

    def _entry(
        mid: str,
        D_ms: float,
        C_ms: float,
        A_ms: float,
        R_ms: float,
        ok_n: int,
        cert_n: int,
        bytes_extra: int,
        zero_err_guaranteed: bool,
    ) -> dict[str, Any]:
        tot_ms = D_ms + C_ms + A_ms + R_ms + repair_total
        rec = WholeComputationCostRecord(
            method_id=mid,
            amortization_scope="across_inputs",
            D_ms=D_ms,
            C_ms_total=C_ms + repair_total,
            A_ms_total=A_ms,
            R_ms_total=R_ms,
            peak_bytes=W_f32.nbytes + bytes_extra,
            n_inputs=Q,
            n_events=Q,
            valid=(ok_n == Q),
        ).to_dict()
        return {
            "accuracy_exact": ok_n / Q,
            "certified_skip_rate": cert_n / Q,
            "zero_error_guaranteed": zero_err_guaranteed,
            "total_wall_ms_incl_setup_and_repair": round(tot_ms, 4),
            "verified_exact_tok_per_s_no_setup": round(
                (ok_n / max(1e-6, (C_ms + A_ms + R_ms + repair_total) / 1e3)) if zero_err_guaranteed else 0.0, 2
            ),
            "cost_ms": {"setup_D": round(D_ms, 3), "compute_C": round(C_ms, 3), "proof_A": round(A_ms, 3), "fallback_R": round(R_ms, 3), "state_repair": round(repair_total, 3)},
            "x9_record": rec,
        }

    return {
        "regime": name,
        "V": V,
        "d": d,
        "Q": Q,
        "near_tie_count_le_0p02": near_tie_count,
        "min_margin": round(float(np.min(margins)), 6),
        "median_margin": round(float(np.median(margins)), 6),
        "methods": {
            "Dense_Full_GEMV": _entry("Dense_Full_GEMV", 0.0, dense_wall_ms, 0.0, 0.0, Q, Q, 0, True),
            "Dense_Full_GEMV_PerQuery": _entry("Dense_Full_GEMV_PerQuery", 0.0, dense_per_query_ms, 0.0, 0.0, Q, Q, 0, True),
            "Shortlist_Unverified_Approx": _entry(
                "Shortlist_Unverified_Approx", pca_setup_ms, sl_select_ms + unv_eval_ms, 0.0, 0.0, unv_ok, 0, W_proj.nbytes, False
            ),
            "Shortlist_Plus_Full_Fallback": _entry(
                "Shortlist_Plus_Full_Fallback", pca_setup_ms, sl_select_ms + unv_eval_ms, 0.0, fb_eval_ms, fb_ok, fb_ok, W_proj.nbytes, True
            ),
            "Spherical_Norm_CauchySchwarz_Cert": _entry(
                "Spherical_Norm_CauchySchwarz_Cert",
                sph_setup_ms + pca_setup_ms,
                sl_select_ms + max(0.0, sph_total_ms - sph_proof_ms - sph_fallback_ms),
                sph_proof_ms,
                sph_fallback_ms,
                sph_ok,
                sph_certified,
                norms.nbytes + W_proj.nbytes,
                True,
            ),
            "LowDim_PCA_Residual_Cert": _entry(
                "LowDim_PCA_Residual_Cert",
                pca_setup_ms,
                sl_select_ms + max(0.0, pca_total_ms - pca_proof_ms - pca_fallback_ms),
                pca_proof_ms,
                pca_fallback_ms,
                pca_ok,
                pca_certified,
                W_proj.nbytes + res_norms.nbytes,
                True,
            ),
        },
    }


def _try_load_real_qwen_lm_head() -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Load real local `Qwen2.5-0.5B-Instruct-4bit` embedding/lm_head (`V=151936, d=896`) if present."""
    snap_glob = list(
        (Path.home() / ".cache" / "huggingface" / "hub" / "models--mlx-community--Qwen2.5-0.5B-Instruct-4bit" / "snapshots").glob("*")
    )
    if not snap_glob:
        return None, None, "QWEN_SNAPSHOT_NOT_FOUND"
    snap = sorted(snap_glob)[0]
    try:
        from mlx_lm import load as mlx_load
        import mlx.core as mx

        model, tok = mlx_load(str(snap))
        emb = model.model.embed_tokens
        if hasattr(emb, "scales"):
            w = mx.dequantize(emb.weight, emb.scales, emb.biases, group_size=64, bits=4).astype(mx.float32)
        else:
            w = emb.weight.astype(mx.float32)
        # Collect 16 real hidden states from short prompts:
        prompts = [
            "Prove that 2+2=4.",
            "def fib(n): return n if n<2 else fib(n-1)+fib(n-2)",
            "The capital of France is",
            "In fluid mechanics, the divergence of an incompressible velocity field is",
        ]
        hs = []
        for pr in prompts:
            ids = mx.array([tok.encode(pr)], dtype=mx.int32)
            h_seq = model.model(ids)
            mx.eval(h_seq)
            for pos in range(-min(4, h_seq.shape[1]), 0):
                hs.append(np.array(h_seq[0, pos, :], dtype=np.float32))
        mx.eval(w)
        return np.array(w, dtype=np.float32), np.stack(hs, axis=0), str(snap.name)
    except Exception as exc:
        return None, None, f"QWEN_LOAD_FAILED:{type(exc).__name__}"


def run_phase_x2_study(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261221)
    regimes: dict[str, Any] = {}

    # 1) Clustered positives (low-rank friendly):
    V1, d1, Q1 = 16384, 128, 32
    centers = rng.normal(0.0, 1.0, size=(8, d1)).astype(np.float32)
    W_cl = centers[rng.integers(0, 8, size=V1)] + rng.normal(0.0, 0.08, size=(V1, d1)).astype(np.float32)
    b_cl = rng.normal(0.0, 0.05, size=(V1,)).astype(np.float32)
    H_cl = centers[rng.integers(0, 8, size=Q1)] + rng.normal(0.0, 0.05, size=(Q1, d1)).astype(np.float32)
    regimes["1_clustered_positives"] = _benchmark_regime("clustered_positives", W_cl, b_cl, H_cl, pca_rank=16)

    # 2) Near ties (intentionally tiny margins <= 0.02!):
    W_nt = rng.normal(0.0, 0.5, size=(V1, d1)).astype(np.float32)
    W_nt[1] = W_nt[0] + rng.normal(0.0, 1e-4, size=(d1,)).astype(np.float32)
    b_nt = np.zeros((V1,), dtype=np.float32)
    H_nt = np.repeat(W_nt[0:1] / (np.linalg.norm(W_nt[0]) + 1e-8), Q1, axis=0) + rng.normal(0.0, 1e-3, size=(Q1, d1)).astype(np.float32)
    regimes["2_near_ties_and_rounding"] = _benchmark_regime("near_ties", W_nt, b_nt, H_nt, pca_rank=16, round_eps=1e-3)

    # 3) Large-norm outliers (defeats spherical norm bound!):
    W_out = rng.normal(0.0, 0.5, size=(V1, d1)).astype(np.float32)
    W_out[:16] *= 25.0  # orthogonal high-norm outliers!
    b_out = rng.normal(0.0, 0.2, size=(V1,), dtype=np.float32) if False else rng.normal(0.0, 0.2, size=(V1,)).astype(np.float32)
    H_out = rng.normal(0.0, 1.0, size=(Q1, d1)).astype(np.float32)
    # Zero out outlier subspace coordinates so true winner has normal norm while spherical UB explodes!
    H_out[:, :16] = 0.0
    W_out[:16, 16:] = 0.0
    regimes["3_large_norm_outliers"] = _benchmark_regime("large_norm_outliers", W_out, b_out, H_out, pca_rank=24)

    # 4) Changed token history (shifted distribution vs setup PCA sample):
    H_shift = rng.normal(0.5, 1.5, size=(Q1, d1)).astype(np.float32)
    regimes["4_changed_token_history"] = _benchmark_regime("changed_token_history", W_cl, b_cl, H_shift, pca_rank=16)

    # 5) Real local Qwen2.5-0.5B-Instruct-4bit `V = 151,936, d = 896`!
    Wq, Hq, q_tag = _try_load_real_qwen_lm_head()
    if Wq is not None and Hq is not None:
        regimes["5_real_qwen_v151936"] = _benchmark_regime(
            f"real_qwen_v151936_{q_tag[:8]}", Wq, np.zeros((Wq.shape[0],), dtype=np.float32), Hq, shortlist_k=128, pca_rank=64
        )
        qwen_loaded = True
    else:
        qwen_loaded = False

    # Verify zero-error guarantee holds strictly on EVERY certified arm across ALL regimes:
    all_cert_exact = all(
        rv["methods"][m]["accuracy_exact"] == 1.0
        for rv in regimes.values()
        for m in ("Dense_Full_GEMV", "Shortlist_Plus_Full_Fallback", "Spherical_Norm_CauchySchwarz_Cert", "LowDim_PCA_Residual_Cert")
    )
    verdicts = {
        "all_verified_and_fallback_arms_100pct_exact": all_cert_exact,
        "real_qwen_v151936_benchmarked": qwen_loaded,
        "no_scipy_imported": "scipy" not in sys.modules,
    }
    mod_p = Path(__file__).resolve()
    result = {
        "experiment_id": "phase_x2_direct_decision_and_rival_sets_2026_12_21x",
        "registered_study": "PHASE-X2-RIVAL-SET-EXCLUSION-CERTS-AND-QWEN-V151936-0",
        "evaluation_module": "llmopt/weightspace/phase_x2_direct_decision_and_rival_sets.py",
        "evaluation_module_sha256": _sha256_file(mod_p),
        "qwen_snapshot_tag": q_tag,
        "scipy_imported": "scipy" in sys.modules,
        "regimes": regimes,
        "verdicts": verdicts,
        "all_verdicts_pass": bool(all(verdicts.values())),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
