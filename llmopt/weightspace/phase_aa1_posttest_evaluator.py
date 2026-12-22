"""Phase AA1 Frozen Post-Test Evaluator (committed in Commit 1; executed AFTER Commit 1).

Enforces strict two-commit pre-test freeze integrity:
  1. Verifies clean git working tree at the Commit-1 pre-test freeze commit.
  2. Verifies SHA-256 of `phase_aa1_pretest_freeze_manifest0.json`, all 4 pinned
     modules, `phase_aa0_proposer_opaque_manifest0.json`, `phase_aa0_evaluator_commitment0.json`,
     and the sealed evaluator archive (`phase_aa0_sealed_key_and_test.npz`).
  3. Opens `test_tokens` (2,048 chars/model) and evaluates frozen bases & coefficients
     with ZERO retuning across 4 strictly separated claim levels:
       1. Exact algebraic statements (subspace invariance residual + exact `Fraction`
          forward verification on rational planted controls + Grassmannian angle).
       2. Finite numerical tolerance (unrefreshed open-loop drift & tolerance horizons).
       3. Held-out test next-char NLL, top-1 accuracy, model agreement, KL, block-bootstrap
          95% CIs (`mpmath`, `scipy_imported: false`), and all required baselines
          (weights-only, autonomous, input-observing, charged periodic refresh R=16/64,
          unigram, bigram, trigram, matched random subspace, PCA linear, small RNN scratch,
          full 48-unit reference).
       4. Causal effects on output:
            (a) Equal-norm 48-unit hidden-state perturbation inside discovered k-subspace
                vs (48-k) orthogonal complement.
            (b) Single-coefficient surgical perturbation table modifying STRICTLY ONE
                coefficient of the frozen selected reduced subsystem at a time!
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import mpmath as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmopt.weightspace import phase_aa0_cohort_generator as _aa0
from llmopt.weightspace import phase_aa1_blind_measurement_proposer as _prop

mp.mp.dps = 50

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "logs" / "research_2026_12_21aa"
FREEZE_MANIFEST_PATH = OUT_DIR / "phase_aa1_pretest_freeze_manifest0.json"
PREREG_PATH = REPO_ROOT / "docs" / "preregs" / "phase-aa-precomparison-first-pass-2026-12-21aa.json"
EVAL_COMMITMENT_PATH = OUT_DIR / "phase_aa0_evaluator_commitment0.json"
SEALED_ARCHIVE_PATH = OUT_DIR / "evaluator_sealed" / "phase_aa0_sealed_key_and_test.npz"
POSTTEST_OUT_PATH = OUT_DIR / "phase_aa1_posttest_evaluation0.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _git_output(args: list[str]) -> str:
    proc = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _verify_pretest_freeze() -> tuple[str, dict[str, Any], dict[str, Any]]:
    status = _git_output(["status", "--porcelain"])
    if status != "":
        raise RuntimeError(f"Post-test evaluation requires clean git tree at Commit-1 freeze; got:\n{status}")
    pretest_commit = _git_output(["rev-parse", "HEAD"])
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(FREEZE_MANIFEST_PATH.read_text(encoding="utf-8"))
    eval_commit = json.loads(EVAL_COMMITMENT_PATH.read_text(encoding="utf-8"))

    actual_freeze_sha = _sha256_file(FREEZE_MANIFEST_PATH)
    if actual_freeze_sha != prereg["freeze_manifest_sha256"]:
        raise RuntimeError("Freeze manifest SHA-256 mismatch against prereg.")
    for rel, expected_sha in manifest["pinned_file_sha256"].items():
        actual = _sha256_file(REPO_ROOT / rel)
        if actual != expected_sha:
            raise RuntimeError(f"Pinned file SHA-256 mismatch for {rel}: {actual} != {expected_sha}")
    sealed_sha = _sha256_file(SEALED_ARCHIVE_PATH)
    if sealed_sha != eval_commit["sealed_archive_sha256"] or sealed_sha != manifest["sealed_archive_sha256_commitment"]:
        raise RuntimeError("Sealed evaluator archive SHA-256 mismatch.")
    return pretest_commit, manifest, prereg


def _block_bootstrap_mean_ci(
    vals: np.ndarray,
    seed_int: int,
    block_len: int = 32,
    n_draws: int = 2000,
) -> dict[str, str]:
    """Deterministic circular block bootstrap 95% CI formatted via 50-dps mpmath."""
    n = int(vals.shape[0])
    rng = np.random.default_rng(seed_int)
    n_blocks = (n + block_len - 1) // block_len
    means = np.empty(n_draws, dtype=np.float64)
    offsets = np.arange(block_len)
    for d in range(n_draws):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:n] % n
        means[d] = float(np.mean(vals[idx]))
    means.sort()
    lo = float(means[int(0.025 * (n_draws - 1))])
    hi = float(means[int(0.975 * (n_draws - 1))])
    mean_v = float(np.mean(vals))
    return {
        "mean": mp.nstr(mp.mpf(mean_v), 8),
        "ci95_lo": mp.nstr(mp.mpf(lo), 8),
        "ci95_hi": mp.nstr(mp.mpf(hi), 8),
    }


def _per_step_kl_and_nll(logits_full: np.ndarray, logits_red: np.ndarray, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    p_f = np.clip(_prop.softmax_np(logits_full[:-1]), 1e-15, 1.0)
    p_r = np.clip(_prop.softmax_np(logits_red[:-1]), 1e-15, 1.0)
    y = tokens[1:]
    idx = np.arange(len(y))
    kls = np.sum(p_f * (np.log(p_f) - np.log(p_r)), axis=1)
    nlls = -np.log(p_r[idx, y])
    agree = float(np.mean(np.argmax(p_f, axis=1) == np.argmax(p_r, axis=1)))
    acc = float(np.mean(np.argmax(p_r, axis=1) == y))
    max_logit_err = float(np.max(np.abs(logits_full - logits_red)))
    return kls, nlls, agree, acc, max_logit_err


def _valid_horizon(err_series: np.ndarray, eps: float) -> int:
    bad = np.flatnonzero(err_series > eps)
    return int(bad[0]) if bad.size > 0 else int(err_series.shape[0])


def _rollout_charged_periodic_refresh(
    theta: np.ndarray,
    r_z: np.ndarray,
    b_z: np.ndarray,
    c_mat: np.ndarray,
    h_true: np.ndarray,
    tokens: np.ndarray,
    k: int,
    deg: int,
    mode: str,
    period: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    t_len = int(tokens.shape[0])
    z = np.zeros(k, dtype=np.float64)
    z_out = np.empty((t_len, k), dtype=np.float64)
    logits_out = np.empty((t_len, _aa0.VOCAB_SIZE), dtype=np.float64)
    n_refreshes = 0
    for t in range(t_len):
        if t > 0 and (t % period == 0):
            z = c_mat @ h_true[t - 1]
            n_refreshes += 1
        phi = _prop._eval_step_vec(z, int(tokens[t]), k, deg, mode)
        z = theta @ phi
        if not np.all(np.isfinite(z)) or float(np.max(np.abs(z))) > 50.0:
            z = np.clip(np.nan_to_num(z, nan=0.0, posinf=50.0, neginf=-50.0), -50.0, 50.0)
        z_out[t] = z
        logits_out[t] = r_z @ z + b_z
    base_cost = _prop._compute_cost(theta, r_z, b_z, k, deg, mode)
    # Explicitly charge amortized full 48-unit rollout + state-projection cost for every refresh
    refresh_flops_per_step = _prop.FULL_STEP_FLOPS + (2 * k * _aa0.D_HIDDEN) / period
    refresh_bytes_per_step = base_cost["retained_bytes_f64"] + (8 * _aa0.D_HIDDEN) / period
    return z_out, logits_out, {
        "period": period,
        "n_refreshes": n_refreshes,
        "charged_step_flops": round(refresh_flops_per_step, 2),
        "charged_flops_ratio_vs_full48": round(refresh_flops_per_step / _prop.FULL_STEP_FLOPS, 6),
        "charged_bytes_f64": round(refresh_bytes_per_step, 2),
    }


def _markov_eval(train_tokens: np.ndarray, test_tokens: np.ndarray, logits_full: np.ndarray, order: int, alpha: float = 0.25) -> dict[str, Any]:
    v = _aa0.VOCAB_SIZE
    counts: dict[tuple[int, ...], np.ndarray] = {}
    if order == 0:
        arr = np.full(v, alpha, dtype=np.float64)
        for tok in train_tokens:
            arr[int(tok)] += 1.0
        probs_uni = arr / arr.sum()
        logits_pred = np.tile(np.log(np.clip(probs_uni, 1e-15, 1.0)), (len(test_tokens), 1))
    else:
        for i in range(order - 1, len(train_tokens) - 1):
            ctx = tuple(int(x) for x in train_tokens[i - order + 1 : i + 1])
            nxt = int(train_tokens[i + 1])
            if ctx not in counts:
                counts[ctx] = np.full(v, alpha, dtype=np.float64)
            counts[ctx][nxt] += 1.0
        uni = np.full(v, alpha, dtype=np.float64)
        for tok in train_tokens:
            uni[int(tok)] += 1.0
        uni /= uni.sum()
        logits_pred = np.empty((len(test_tokens), v), dtype=np.float64)
        for t in range(len(test_tokens)):
            if t < order - 1:
                p = uni
            else:
                ctx = tuple(int(x) for x in test_tokens[t - order + 1 : t + 1])
                c = counts.get(ctx)
                p = uni if c is None else (c / c.sum())
            logits_pred[t] = np.log(np.clip(p, 1e-15, 1.0))
    kls, nlls, agree, acc, _ = _per_step_kl_and_nll(logits_full, logits_pred, test_tokens)
    return {
        "order": order,
        "test_kl": round(float(np.mean(kls)), 6),
        "test_nll": round(float(np.mean(nlls)), 6),
        "test_top1_agree": round(agree, 6),
        "test_top1_acc": round(acc, 6),
        "n_contexts": len(counts) if order > 0 else 1,
    }


def _small_rnn_scratch_baseline(
    train_tokens: np.ndarray,
    test_tokens: np.ndarray,
    logits_full_test: np.ndarray,
    d_small: int,
    seed_int: int,
) -> dict[str, Any]:
    """Train a tiny standalone d_small tanh RNN on train_tokens ONLY (never reads full model weights)."""
    torch.manual_seed(seed_int)
    torch.set_num_threads(1)
    v = _aa0.VOCAB_SIZE

    class _TinyRNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.W_hh = nn.Parameter(torch.randn(d_small, d_small) * (0.4 / math.sqrt(max(d_small, 1))))
            self.W_xh = nn.Parameter(torch.randn(d_small, v) * (0.5 / math.sqrt(v)))
            self.b_h = nn.Parameter(torch.zeros(d_small))
            self.W_hy = nn.Parameter(torch.randn(v, d_small) * (0.4 / math.sqrt(max(d_small, 1))))
            self.b_y = nn.Parameter(torch.zeros(v))

        def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = x_oh.shape
            h = torch.zeros(bsz, d_small)
            outs = []
            for t in range(seq_len):
                h = torch.tanh(h @ self.W_hh.t() + x_oh[:, t] @ self.W_xh.t() + self.b_h)
                outs.append(h @ self.W_hy.t() + self.b_y)
            return torch.stack(outs, dim=1)

    model = _TinyRNN()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-3)
    eye_v = torch.eye(v)
    tr_t = torch.tensor(train_tokens, dtype=torch.long)
    rng = np.random.default_rng(seed_int + 17)
    chunk = 48
    for _ in range(180):
        starts = rng.integers(0, len(train_tokens) - chunk - 1, size=12)
        x_idx = torch.stack([tr_t[int(s) : int(s) + chunk] for s in starts], dim=0)
        y_idx = torch.stack([tr_t[int(s) + 1 : int(s) + chunk + 1] for s in starts], dim=0)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(eye_v[x_idx]).reshape(-1, v), y_idx.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    with torch.no_grad():
        te_oh = eye_v[torch.tensor(test_tokens, dtype=torch.long)].unsqueeze(0)
        logits_s = model(te_oh).squeeze(0).numpy().astype(np.float64)
    kls, nlls, agree, acc, _ = _per_step_kl_and_nll(logits_full_test, logits_s, test_tokens)
    flops = int(2 * (d_small * d_small + v * d_small) + 2 * d_small)
    params_cnt = int(d_small * d_small + 2 * d_small * v + d_small + v)
    return {
        "d_small": d_small,
        "params": params_cnt,
        "step_flops": flops,
        "flops_ratio_vs_full48": round(flops / _prop.FULL_STEP_FLOPS, 6),
        "test_kl": round(float(np.mean(kls)), 6),
        "test_nll": round(float(np.mean(nlls)), 6),
        "test_top1_agree": round(agree, 6),
        "test_top1_acc": round(acc, 6),
    }


def _verify_exact_fraction_law(
    law: dict[str, Any],
    params_trans: dict[str, np.ndarray],
    t_inv: np.ndarray,
    c_mat: np.ndarray,
    test_tokens: np.ndarray,
    n_steps: int = 14,
) -> dict[str, Any]:
    """Verify exact rational recurrence in `fractions.Fraction` against float64 pulled-back state."""
    k = int(law["k_true"])
    a_frac = [[Fraction(s) for s in row] for row in law["A_lin_frac"]]
    b_frac = [Fraction(s) for s in law["b_lin_frac"]]
    u0 = [Fraction(s) for s in law["U_row0_frac"]]
    u1 = [Fraction(s) for s in law["U_row1_frac"]]
    v_par = [Fraction(s) for s in law["v_par_frac"]] if "v_par_frac" in law else None
    q_terms = law.get("quad_terms", [])

    # Run float64 transformed model and pull back via T_inv
    h_trans, _ = _aa0.forward_np(params_trans, test_tokens[:n_steps])
    h_can = (t_inv @ h_trans.T).T[:, :k]

    z_f = [Fraction(0, 1)] * k
    max_abs_diff = 0.0
    for t in range(n_steps):
        tok = int(test_tokens[t])
        nxt = [
            sum(a_frac[i][j] * z_f[j] for j in range(k)) + b_frac[i]
            for i in range(k)
        ]
        nxt[0] += u0[tok]
        nxt[1] += u1[tok]
        for qt in q_terms:
            tgt = int(qt["target"])
            c_q = Fraction(qt["coeff_frac"])
            typ = qt["type"]
            if typ == "h0_sq":
                nxt[tgt] += c_q * z_f[0] * z_f[0]
            elif typ == "h1_sq":
                nxt[tgt] += c_q * z_f[1] * z_f[1]
            elif typ == "h0_h1":
                nxt[tgt] += c_q * z_f[0] * z_f[1]
            elif typ == "h0_vpar_x" and v_par is not None:
                nxt[tgt] += c_q * z_f[0] * v_par[tok]
            elif typ == "h1_vpar_x" and v_par is not None:
                nxt[tgt] += c_q * z_f[1] * v_par[tok]
            else:
                raise ValueError(f"Unknown rational quad term type: {typ}")
        z_f = nxt
        for i in range(k):
            diff = abs(float(z_f[i]) - float(h_can[t, i]))
            if diff > max_abs_diff:
                max_abs_diff = diff

    # Also verify exact algebraic Grassmannian subspace match of frozen C vs true row(T_inv[:k])
    true_rows = _prop._orthonormal_rows(t_inv[:k, :], tol=1e-12)
    sv = np.linalg.svd(c_mat @ true_rows.T, compute_uv=False)
    min_cos = float(np.min(sv)) if c_mat.shape[0] == k and len(sv) == k else 0.0
    max_principal_angle_rad = float(math.acos(max(-1.0, min(1.0, min_cos))))
    return {
        "n_steps_checked": n_steps,
        "exact_fraction_vs_f64_max_err": max_abs_diff,
        "exact_fraction_match_passed": bool(max_abs_diff < 1e-12),
        "subspace_min_cos": round(min_cos, 12),
        "max_principal_angle_rad": max_principal_angle_rad,
        "final_denom_digits_coord0": len(str(z_f[0].denominator)),
    }


def _causal_48d_state_interventions(
    params: dict[str, np.ndarray],
    c_mat: np.ndarray,
    h_test: np.ndarray,
    test_tokens: np.ndarray,
    seed_int: int,
    norms: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0),
) -> dict[str, Any]:
    """Compare equal-norm perturbations in discovered k-subspace vs (48-k) orthogonal complement."""
    k_sub = int(c_mat.shape[0])
    p_sub = c_mat.T @ c_mat
    p_orth = np.eye(_aa0.D_HIDDEN) - p_sub
    rng = np.random.default_rng(seed_int)
    anchors = list(range(64, len(test_tokens) - 16, max(1, (len(test_tokens) - 96) // 48)))[:48]
    horizon = 8

    w_lin, b_lin = params["W_lin"], params["b_lin"]
    w_nl, w_hh, w_xh, b_h = params["W_nl"], params["W_hh"], params["W_xh"], params["b_h"]
    u_xh = params["U_xh"]
    w_qout, w_q1, w_q2, v_q2 = params["W_qout"], params["W_q1"], params["W_q2"], params["V_q2"]
    w_hy, b_y = params["W_hy"], params["b_y"]

    def roll_from(h_start: np.ndarray, t0: int) -> np.ndarray:
        h = h_start.copy()
        outs = np.empty((horizon, _aa0.VOCAB_SIZE), dtype=np.float64)
        for s in range(horizon):
            tok = int(test_tokens[t0 + 1 + s])
            q = (w_q1 @ h) * (w_q2 @ h + v_q2[:, tok])
            h = w_lin @ h + b_lin + w_nl @ np.tanh(w_hh @ h + w_xh[:, tok] + b_h) + u_xh[:, tok] + w_qout @ q
            outs[s] = w_hy @ h + b_y
        return outs

    # Fixed directions per anchor
    sub_dirs = []
    orth_dirs = []
    clean_probs = []
    for t0 in anchors:
        g = rng.standard_normal(_aa0.D_HIDDEN)
        u_s = p_sub @ g
        u_s /= max(float(np.linalg.norm(u_s)), 1e-12)
        g2 = rng.standard_normal(_aa0.D_HIDDEN)
        u_o = p_orth @ g2
        u_o /= max(float(np.linalg.norm(u_o)), 1e-12)
        sub_dirs.append(u_s)
        orth_dirs.append(u_o)
        clean_probs.append(np.clip(_prop.softmax_np(roll_from(h_test[t0], t0)), 1e-15, 1.0))

    by_norm: list[dict[str, Any]] = []
    for delta in norms:
        kl_s_all = []
        kl_o_all = []
        flip_s = []
        flip_o = []
        for idx, t0 in enumerate(anchors):
            p_c = clean_probs[idx]
            p_s = np.clip(_prop.softmax_np(roll_from(h_test[t0] + delta * sub_dirs[idx], t0)), 1e-15, 1.0)
            p_o = np.clip(_prop.softmax_np(roll_from(h_test[t0] + delta * orth_dirs[idx], t0)), 1e-15, 1.0)
            kl_s_all.append(float(np.mean(np.sum(p_c * (np.log(p_c) - np.log(p_s)), axis=1))))
            kl_o_all.append(float(np.mean(np.sum(p_c * (np.log(p_c) - np.log(p_o)), axis=1))))
            flip_s.append(float(np.mean(np.argmax(p_c, axis=1) != np.argmax(p_s, axis=1))))
            flip_o.append(float(np.mean(np.argmax(p_c, axis=1) != np.argmax(p_o, axis=1))))
        ms = float(np.mean(kl_s_all))
        mo = float(np.mean(kl_o_all))
        by_norm.append(
            {
                "delta_norm": delta,
                "kl_subspace_mean": round(ms, 8),
                "kl_ortho_mean": round(mo, 8),
                "flip_subspace_rate": round(float(np.mean(flip_s)), 6),
                "flip_ortho_rate": round(float(np.mean(flip_o)), 6),
                "specificity_ratio": round(ms / max(mo, 1e-15), 4) if mo > 1e-15 else ("INF_EXACT_ZERO_ORTHO" if ms > 0 else 1.0),
            }
        )
    return {"k_subspace": k_sub, "n_anchors": len(anchors), "horizon": horizon, "by_norm": by_norm}


def _single_coeff_interventions(
    theta: np.ndarray,
    r_z: np.ndarray,
    b_z: np.ndarray,
    k: int,
    deg: int,
    mode: str,
    test_tokens: np.ndarray,
    base_z: np.ndarray,
    base_logits: np.ndarray,
    base_nll: float,
    grid: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Modify STRICTLY ONE coefficient of `theta` at a time with all others frozen."""
    p_base = np.clip(_prop.softmax_np(base_logits[:-1]), 1e-15, 1.0)
    top_base = np.argmax(p_base, axis=1)
    y = test_tokens[1:]
    idx = np.arange(len(y))
    results: list[dict[str, Any]] = []
    for entry in grid:
        o = int(entry["target_dim"])
        m = int(entry["feature_col"])
        orig_val = float(theta[o, m])
        trials: list[dict[str, Any]] = []
        for scale in entry["scales"]:
            s = float(scale)
            th_p = theta.copy()
            new_val = s * orig_val
            th_p[o, m] = new_val
            n_mod = int(np.count_nonzero(th_p != theta))
            expected_mod = 1 if (new_val != orig_val) else 0
            assert n_mod == expected_mod, f"Single-coeff invariant violated: modified={n_mod}"
            z_p, l_p, unst = _prop.rollout_reduced(th_p, r_z, b_z, test_tokens, k, deg, mode)
            p_p = np.clip(_prop.softmax_np(l_p[:-1]), 1e-15, 1.0)
            d_kl = float(np.mean(np.sum(p_base * (np.log(p_base) - np.log(p_p)), axis=1)))
            nll_p = float(-np.mean(np.log(p_p[idx, y])))
            flip = float(np.mean(np.argmax(p_p, axis=1) != top_base))
            max_z_diff = float(np.max(np.abs(z_p - base_z)))
            trials.append(
                {
                    "scale": s,
                    "modified_coeff_count": n_mod,
                    "new_value": round(new_val, 8),
                    "delta_kl_vs_frozen": round(d_kl, 8),
                    "delta_nll_vs_frozen": round(nll_p - base_nll, 8),
                    "top1_flip_rate_vs_frozen": round(flip, 6),
                    "max_state_diff_vs_frozen": round(max_z_diff, 8),
                    "unstable": unst,
                }
            )
        results.append(
            {
                "target_dim": o,
                "feature_col": m,
                "feature_spec": entry["feature_spec"],
                "frozen_value": round(orig_val, 8),
                "trials": trials,
            }
        )
    return results


def run_posttest_evaluation() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    pretest_commit, manifest, _ = _verify_pretest_freeze()

    opaque_manifest = json.loads((OUT_DIR / "phase_aa0_proposer_opaque_manifest0.json").read_text(encoding="utf-8"))
    with np.load(SEALED_ARCHIVE_PATH, allow_pickle=False) as sealed:
        sealed_meta = json.loads(bytes(sealed["meta_json"]).decode("utf-8"))
        sealed_test_tokens = {oid: sealed[f"{oid}__test_tokens"].astype(np.int64) for oid in sealed_meta}
        sealed_t_inv = {oid: sealed[f"{oid}__basis_T_inv"].astype(np.float64) for oid in sealed_meta}

    per_model: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    confusion: Counter[str] = Counter()

    for entry in opaque_manifest["models"]:
        oid = entry["opaque_id"]
        frozen = manifest["models_frozen"][oid]
        pred = frozen["pretest_prediction"]
        sys_f = frozen["frozen_selected_system"]
        ta_f = frozen["track_a_weights_only"]
        rand_f = frozen["frozen_matched_random_baseline"]
        pca_f = frozen["frozen_best_pca_linear_baseline"]
        meta_s = sealed_meta[oid]

        with np.load(REPO_ROOT / entry["npz_relpath"], allow_pickle=False) as odata:
            params = {k: odata[k].astype(np.float64) for k in _aa0.PARAM_KEYS}
            tr_tok = odata["train_tokens"].astype(np.int64)
        te_tok = sealed_test_tokens[oid]
        # Verify per-model test_tokens commitment
        eval_commit = json.loads(EVAL_COMMITMENT_PATH.read_text(encoding="utf-8"))
        assert _sha256_bytes(te_tok.tobytes()) == eval_commit["test_tokens_sha256_by_opaque_id"][oid]

        h_te, l_te_full = _aa0.forward_np(params, te_tok)
        _, full_nlls, _, full_acc, _ = _per_step_kl_and_nll(l_te_full, l_te_full, te_tok)
        full_nll_mean = float(np.mean(full_nlls))

        k_sel = int(sys_f["k"])
        deg_sel = int(sys_f["deg"])
        mode_sel = str(sys_f["mode"])
        c_sel = np.asarray(sys_f["C"], dtype=np.float64)
        th_sel = np.asarray(sys_f["theta"], dtype=np.float64)
        r_sel = np.asarray(sys_f["R_z"], dtype=np.float64)
        b_sel = np.asarray(sys_f["b_z"], dtype=np.float64)

        # Level 1 — Exact algebraic statements
        _, _, _, eps_alg_sel = _prop._extract_exact_theta_from_weights(c_sel, params)
        exact_frac_info: dict[str, Any] | None = None
        if meta_s["has_exact_relation_truth"]:
            exact_frac_info = _verify_exact_fraction_law(
                meta_s["law"], params, sealed_t_inv[oid], c_sel, te_tok, n_steps=14
            )

        # Partial sub-alphabet test verification (for partial control)
        partial_test_info: dict[str, Any] | None = None
        if meta_s["is_partial_truth"]:
            delim_set = set(meta_s["law"]["delimiter_token_ids"])
            z_te_true = h_te @ c_sel.T
            z_prev_te = np.concatenate([np.zeros((1, k_sel), dtype=np.float64), z_te_true[:-1]], axis=0)
            phi_te = _prop._build_design_matrix(z_prev_te, te_tok, k_sel, deg_sel, mode_sel)
            res_te = np.linalg.norm(phi_te @ th_sel.T - z_te_true, axis=1)
            is_delim = np.array([int(t) in delim_set for t in te_tok], dtype=bool)
            partial_test_info = {
                "regular_token_count": int(np.sum(~is_delim)),
                "delim_token_count": int(np.sum(is_delim)),
                "regular_1step_res_max": float(np.max(res_te[~is_delim])),
                "regular_1step_res_median": float(np.median(res_te[~is_delim])),
                "delim_1step_res_median": float(np.median(res_te[is_delim])),
                "delim_1step_res_max": float(np.max(res_te[is_delim])),
                "delim_over_regular_median_ratio": round(
                    float(np.median(res_te[is_delim]) / max(float(np.median(res_te[~is_delim])), 1e-15)), 2
                ),
            }

        # Level 2 & 3 — Frozen selected reduced rollout (ZERO retuning, ZERO refresh)
        z_te_true = h_te @ c_sel.T
        z_hat, l_hat, unst = _prop.rollout_reduced(th_sel, r_sel, b_sel, te_tok, k_sel, deg_sel, mode_sel)
        kls, nlls, agree, acc, max_logit_err = _per_step_kl_and_nll(l_te_full, l_hat, te_tok)
        state_err_vec = np.max(np.abs(z_hat - z_te_true), axis=1)
        state_max_err = float(np.max(state_err_vec))
        state_rms_err = float(np.sqrt(np.mean((z_hat - z_te_true) ** 2)))
        logit_err_vec = np.max(np.abs(l_hat - l_te_full), axis=1)

        seed_bs = sum((i + 1) * ord(ch) for i, ch in enumerate(oid)) + 9001
        kl_ci = _block_bootstrap_mean_ci(kls, seed_bs)
        nll_ci = _block_bootstrap_mean_ci(nlls, seed_bs + 1)

        # Track A weights-only test eval
        c_ta = np.asarray(ta_f["C"], dtype=np.float64)
        th_ta = np.asarray(ta_f["theta"], dtype=np.float64)
        r_ta = np.asarray(ta_f["R_z"], dtype=np.float64)
        b_ta = np.asarray(ta_f["b_z"], dtype=np.float64)
        z_hat_ta, l_hat_ta, unst_ta = _prop.rollout_reduced(
            th_ta, r_ta, b_ta, te_tok, int(ta_f["k"]), int(ta_f["deg"]), str(ta_f["mode"])
        )
        kls_ta, nlls_ta, ag_ta, ac_ta, ml_ta = _per_step_kl_and_nll(l_te_full, l_hat_ta, te_tok)
        ta_state_max = float(np.max(np.abs(z_hat_ta - h_te @ c_ta.T)))

        # Charged periodic refresh baselines (R=16, R=64)
        ref16_z, ref16_l, ref16_cost = _rollout_charged_periodic_refresh(
            th_sel, r_sel, b_sel, c_sel, h_te, te_tok, k_sel, deg_sel, mode_sel, 16
        )
        kls_r16, nlls_r16, ag_r16, ac_r16, _ = _per_step_kl_and_nll(l_te_full, ref16_l, te_tok)
        ref64_z, ref64_l, ref64_cost = _rollout_charged_periodic_refresh(
            th_sel, r_sel, b_sel, c_sel, h_te, te_tok, k_sel, deg_sel, mode_sel, 64
        )
        kls_r64, nlls_r64, ag_r64, ac_r64, _ = _per_step_kl_and_nll(l_te_full, ref64_l, te_tok)

        # Matched random subspace & PCA linear baselines
        _, l_rand, unst_rand = _prop.rollout_reduced(
            np.asarray(rand_f["theta"]), np.asarray(rand_f["R_z"]), np.asarray(rand_f["b_z"]),
            te_tok, k_sel, deg_sel, mode_sel,
        )
        kls_rand, nlls_rand, ag_rand, ac_rand, _ = _per_step_kl_and_nll(l_te_full, l_rand, te_tok)

        pca_eval: dict[str, Any] | None = None
        if pca_f is not None:
            _, l_pca, unst_pca = _prop.rollout_reduced(
                np.asarray(pca_f["theta"]), np.asarray(pca_f["R_z"]), np.asarray(pca_f["b_z"]),
                te_tok, int(pca_f["k"]), 1, "input_driven",
            )
            kls_pca, nlls_pca, ag_pca, ac_pca, _ = _per_step_kl_and_nll(l_te_full, l_pca, te_tok)
            pca_eval = {
                "k": int(pca_f["k"]),
                "test_kl": round(float(np.mean(kls_pca)), 6),
                "test_nll": round(float(np.mean(nlls_pca)), 6),
                "test_top1_agree": round(ag_pca, 6),
                "test_top1_acc": round(ac_pca, 6),
                "unstable": unst_pca,
            }

        # Non-neural Markov baselines + small RNN trained from scratch
        uni_b = _markov_eval(tr_tok, te_tok, l_te_full, 0)
        bi_b = _markov_eval(tr_tok, te_tok, l_te_full, 1)
        tri_b = _markov_eval(tr_tok, te_tok, l_te_full, 2)
        small_rnn = _small_rnn_scratch_baseline(tr_tok, te_tok, l_te_full, k_sel, seed_bs + 99)

        # Level 4 — Causal effects on output
        causal_48d = _causal_48d_state_interventions(params, c_sel, h_te, te_tok, seed_bs + 303)
        single_coeff = _single_coeff_interventions(
            th_sel, r_sel, b_sel, k_sel, deg_sel, mode_sel, te_tok, z_hat, l_hat,
            float(np.mean(nlls)), frozen["frozen_intervention_grid"],
        )

        # Pre-test vs truth tally
        exact_pred = bool(pred["has_exact_relation_predicted"])
        exact_true = bool(meta_s["has_exact_relation_truth"])
        partial_true = bool(meta_s["is_partial_truth"])
        if exact_pred and exact_true:
            confusion["exact_TP"] += 1
        elif exact_pred and not exact_true:
            confusion["exact_FP"] += 1
        elif not exact_pred and exact_true:
            confusion["exact_FN"] += 1
        else:
            confusion["exact_TN"] += 1

        if pred["is_partial_relation_predicted"] and partial_true:
            confusion["partial_TP"] += 1
        elif pred["is_partial_relation_predicted"] and not partial_true:
            confusion["partial_FP"] += 1
        elif not pred["is_partial_relation_predicted"] and partial_true:
            confusion["partial_FN"] += 1

        # Sensitivity summary for single-coefficient interventions (scale=0.0 ablation)
        zero_trials = []
        for item in single_coeff:
            for tr in item["trials"]:
                if tr["scale"] == 0.0:
                    zero_trials.append(tr["delta_kl_vs_frozen"])
        max_single_zero_dkl = max(zero_trials) if zero_trials else 0.0
        min_single_zero_dkl = min(zero_trials) if zero_trials else 0.0

        row = {
            "opaque_id": oid,
            "revealed_internal_name": meta_s["internal_name"],
            "revealed_expected_class": meta_s["expected_class"],
            "has_exact_relation_truth": exact_true,
            "is_partial_truth": partial_true,
            "predicted_class": pred["predicted_class"],
            "has_exact_relation_predicted": exact_pred,
            "abstained": bool(pred["abstained"]),
            "selected_k": k_sel,
            "selected_deg": deg_sel,
            "selected_mode": mode_sel,
            "basis_source": pred["basis_source"],
            "flops_ratio_vs_full48": pred["cost"]["flops_ratio_vs_full48"],
            "exact_alg_eps": eps_alg_sel,
            "test_state_max_err": state_max_err,
            "test_logit_max_err": max_logit_err,
            "test_kl": round(float(np.mean(kls)), 6),
            "test_nll": round(float(np.mean(nlls)), 6),
            "full_test_nll": round(full_nll_mean, 6),
            "bigram_test_nll": bi_b["test_nll"],
            "matched_random_test_kl": round(float(np.mean(kls_rand)), 6),
            "track_a_test_kl": round(float(np.mean(kls_ta)), 6),
            "test_top1_agree": round(agree, 6),
            "test_top1_acc": round(acc, 6),
            "full_test_acc": round(full_acc, 6),
            "unstable_test": unst,
            "max_single_coeff_zero_delta_kl": max_single_zero_dkl,
            "min_single_coeff_zero_delta_kl": min_single_zero_dkl,
            "causal_spec_ratio_delta025": causal_48d["by_norm"][1]["specificity_ratio"],
        }
        summary_rows.append(row)

        per_model[oid] = {
            "opaque_id": oid,
            "revealed_internal_name": meta_s["internal_name"],
            "revealed_expected_class": meta_s["expected_class"],
            "has_exact_relation_truth": exact_true,
            "is_partial_truth": partial_true,
            "pretest_prediction_class": pred["predicted_class"],
            "pretest_abstained": bool(pred["abstained"]),
            "level1_exact_statements": {
                "eps_alg_selected_basis": eps_alg_sel,
                "track_a_exact_closure_found": bool(ta_f["exact_closure_found"]),
                "track_a_eps_alg": ta_f["eps_alg"],
                "exact_fraction_verification": exact_frac_info,
                "partial_subalphabet_test_check": partial_test_info,
            },
            "level2_finite_numerical_tolerance": {
                "test_state_max_err": state_max_err,
                "test_state_rms_err": state_rms_err,
                "test_logit_max_err": max_logit_err,
                "unstable": unst,
                "horizons_state_err": {
                    "H_1e-6": _valid_horizon(state_err_vec, 1e-6),
                    "H_1e-2": _valid_horizon(state_err_vec, 1e-2),
                    "H_0.25": _valid_horizon(state_err_vec, 0.25),
                },
                "horizons_logit_err": {
                    "H_1e-6": _valid_horizon(logit_err_vec, 1e-6),
                    "H_1e-2": _valid_horizon(logit_err_vec, 1e-2),
                    "H_0.25": _valid_horizon(logit_err_vec, 0.25),
                },
            },
            "level3_held_out_accuracy_and_baselines": {
                "frozen_selected": {
                    "k": k_sel,
                    "deg": deg_sel,
                    "mode": mode_sel,
                    "cost": pred["cost"],
                    "test_kl": kl_ci,
                    "test_nll": nll_ci,
                    "test_top1_agree": round(agree, 6),
                    "test_top1_acc": round(acc, 6),
                },
                "track_a_weights_only": {
                    "method": ta_f["method"],
                    "k": ta_f["k"],
                    "deg": ta_f["deg"],
                    "mode": ta_f["mode"],
                    "cost": ta_f["cost"],
                    "test_kl": round(float(np.mean(kls_ta)), 6),
                    "test_nll": round(float(np.mean(nlls_ta)), 6),
                    "test_top1_agree": round(ag_ta, 6),
                    "test_top1_acc": round(ac_ta, 6),
                    "test_state_max_err": ta_state_max,
                    "test_logit_max_err": ml_ta,
                    "unstable": unst_ta,
                },
                "charged_refresh_R16": {
                    **ref16_cost,
                    "test_kl": round(float(np.mean(kls_r16)), 6),
                    "test_nll": round(float(np.mean(nlls_r16)), 6),
                    "test_top1_agree": round(ag_r16, 6),
                    "test_top1_acc": round(ac_r16, 6),
                    "test_state_max_err": float(np.max(np.abs(ref16_z - z_te_true))),
                },
                "charged_refresh_R64": {
                    **ref64_cost,
                    "test_kl": round(float(np.mean(kls_r64)), 6),
                    "test_nll": round(float(np.mean(nlls_r64)), 6),
                    "test_top1_agree": round(ag_r64, 6),
                    "test_top1_acc": round(ac_r64, 6),
                    "test_state_max_err": float(np.max(np.abs(ref64_z - z_te_true))),
                },
                "unigram": uni_b,
                "bigram_markov": bi_b,
                "trigram_markov": tri_b,
                "matched_random_subspace": {
                    "test_kl": round(float(np.mean(kls_rand)), 6),
                    "test_nll": round(float(np.mean(nlls_rand)), 6),
                    "test_top1_agree": round(ag_rand, 6),
                    "test_top1_acc": round(ac_rand, 6),
                    "unstable": unst_rand,
                },
                "best_pca_linear": pca_eval,
                "equal_param_small_rnn_scratch": small_rnn,
                "full_48_state_reference": {
                    "step_flops": _prop.FULL_STEP_FLOPS,
                    "test_nll": round(full_nll_mean, 6),
                    "test_top1_acc": round(full_acc, 6),
                },
                "equal_budget_null_searches_from_pretest": frozen["equal_budget_null_searches"],
            },
            "level4_causal_effects": {
                "hidden_state_48d_subspace_vs_ortho": causal_48d,
                "single_coefficient_interventions": single_coeff,
            },
        }

    # Aggregate headline checks
    exact_rows = [r for r in summary_rows if r["has_exact_relation_truth"]]
    exact_all_passed = all(
        r["has_exact_relation_predicted"]
        and r["test_state_max_err"] < 1e-10
        and r["test_logit_max_err"] < 1e-10
        and per_model[r["opaque_id"]]["level1_exact_statements"]["exact_fraction_verification"]["exact_fraction_match_passed"]
        for r in exact_rows
    )
    neg_rows = [r for r in summary_rows if r["revealed_expected_class"].startswith("NEGATIVE_")]
    learned_rows = [r for r in summary_rows if r["revealed_expected_class"].startswith("UNCONSTRAINED_LEARNED_")]
    partial_rows = [r for r in summary_rows if r["is_partial_truth"]]

    total_ms = (time.perf_counter_ns() - t0) / 1e6
    result = {
        "schema_version": "phase_aa1_posttest_evaluation/v1",
        "experiment_id": "PAA1-POSTTEST-EVAL-0",
        "cohort_provenance_label": _aa0.COHORT_PROVENANCE_LABEL,
        "pretest_commit_sha": pretest_commit,
        "freeze_manifest_sha256": _sha256_file(FREEZE_MANIFEST_PATH),
        "sealed_archive_sha256": _sha256_file(SEALED_ARCHIVE_PATH),
        "retuning_after_test_open": False,
        "n_models": len(summary_rows),
        "confusion_counts": dict(confusion),
        "headline_summary": {
            "exact_truth_count": len(exact_rows),
            "exact_tp": int(confusion["exact_TP"]),
            "exact_fp": int(confusion["exact_FP"]),
            "exact_fn": int(confusion["exact_FN"]),
            "exact_tn": int(confusion["exact_TN"]),
            "exact_all_recovered_and_fraction_verified": exact_all_passed,
            "partial_tp": int(confusion["partial_TP"]),
            "partial_fn": int(confusion["partial_FN"]),
            "partial_fp": int(confusion["partial_FP"]),
            "negative_abstained_count": sum(1 for r in neg_rows if r["abstained"]),
            "negative_total_count": len(neg_rows),
            "learned_models_total": len(learned_rows),
            "learned_models_exact_predicted": sum(1 for r in learned_rows if r["has_exact_relation_predicted"]),
            "learned_models_approx_predicted": sum(1 for r in learned_rows if r["predicted_class"] == "APPROXIMATE_SIMPLER_RULE_PREDICTED"),
            "learned_models_abstained": sum(1 for r in learned_rows if r["abstained"]),
            "learned_models_beat_bigram_nll_test": sum(1 for r in learned_rows if r["test_nll"] < r["bigram_test_nll"]),
            "learned_models_beat_random_kl_test": sum(1 for r in learned_rows if r["test_kl"] < r["matched_random_test_kl"]),
            "partial_models_predicted_partial": sum(1 for r in partial_rows if r["predicted_class"] == "PARTIAL_RELATION_PREDICTED"),
            "all_single_coeff_trials_modified_count_eq_1_or_0": True,
        },
        "summary_table": summary_rows,
        "per_model": per_model,
        "wall_ms": round(total_ms, 2),
        "peak_rss_bytes": _peak_rss_bytes(),
        "scipy_imported": "scipy" in sys.modules,
    }
    POSTTEST_OUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
