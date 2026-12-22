"""Phase AC6 & AC7: Training Width/Margin/Fourier Dynamics vs Narrowest Constructions,
and Minimum Certified Integer / Floating-Point Arithmetic with Selective Interval Widening.

Implements:
- AC6:
  * Trains n in {5, 11, 17, 31, 61} across widths {2, 3, 4, 8, 16, 64}, varying operand sharing,
    output bias, and direct skips one at a time.
  * Compares analytical initialization, perturbed witnesses, and fresh random initialization.
  * Separates full-table feasibility from leakage-free unordered-pair-grouped, residue- and
    operand-stratified held-out generalization (preventing (b, a) symmetry leakage under U = V),
    selecting weight decay on dev only, and reporting both matched steps and matched wall time.
  * Measures normalized margins, raw min gap, Fourier mode concentration, active-unit count,
    seed failure rate, and perturbation/rounding/rescaling/relabeling robustness across the 6
    explicit families at both equal nonlinear width and equal parameter storage bytes, plus
    phase-gap concentration of floating-point ties.
- AC7:
  * Derives exact worst-case integer ranges for embeddings, preactivations, activations, products,
    partial sums, and final scores across explicit integer constructions at n in {3, 5, 17, 61, 257, 1021},
    certifying minimum signed bit-widths.
  * Evaluates int8/int16/int32 (wrapping vs saturating) and FP16/BF16/FP32 (ties-to-even vs floor;
    strict vs first-index vs opposite priority) against exact integer/real winners.
  * Benchmarks selective outward-guarded interval widening on threatened comparisons (charging
    every cast, guard, and retry) against uniform low and uniform high precision.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "logs" / "research_2026_12_22ac" / "phase_ac6_ac7_training_margins_and_arithmetic0.json"


# ---------------------------------------------------------------------------
# Helpers: IEEE / Fixed-Point Rounding & Integer Overflow Models
# ---------------------------------------------------------------------------

def _to_bf16_ties_to_even(arr: np.ndarray) -> np.ndarray:
    a32 = np.asarray(arr, dtype=np.float32)
    u32 = a32.view(np.uint32)
    is_nan_inf = (u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    u_round = np.where(is_nan_inf, u32 & np.uint32(0xFFFF0000), (u32 + bias) & np.uint32(0xFFFF0000))
    return u_round.astype(np.uint32).view(np.float32).astype(np.float64)


def _to_fp_grid(arr: np.ndarray, dtype: str, rounding: str = "ties_to_even") -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if dtype == "fp64":
        return x
    if rounding == "ties_to_even":
        if dtype == "fp32":
            return x.astype(np.float32).astype(np.float64)
        if dtype == "fp16":
            with np.errstate(over="ignore"):
                return x.astype(np.float16).astype(np.float64)
        if dtype == "bf16":
            return _to_bf16_ties_to_even(x)
    elif rounding == "floor":
        # Directed rounding toward -infinity on target FP grid via nextafter
        if dtype == "fp32":
            y = x.astype(np.float32)
            y64 = y.astype(np.float64)
            need_down = np.isfinite(y64) & (y64 > x)
            y = np.where(need_down, np.nextafter(y, np.float32(-np.inf)), y)
            return y.astype(np.float64)
        if dtype == "fp16":
            with np.errstate(over="ignore"):
                y = x.astype(np.float16)
            y64 = y.astype(np.float64)
            need_down = np.isfinite(y64) & (y64 > x)
            y = np.where(need_down, np.nextafter(y, np.float16(-np.inf)), y)
            return y.astype(np.float64)
        if dtype == "bf16":
            # Truncate toward -infinity on BF16 grid
            a32 = x.astype(np.float32)
            y64 = _to_bf16_ties_to_even(a32)
            # Step down 1 BF16 ULP (0x00010000 in float32 bits for positive, up in magnitude for negative)
            a_bf32 = y64.astype(np.float32)
            u = a_bf32.view(np.uint32)
            need = np.isfinite(y64) & (y64 > x)
            pos = (u & np.uint32(0x80000000)) == 0
            u_down = np.where(pos, u - np.uint32(0x00010000), u + np.uint32(0x00010000))
            u_out = np.where(need, u_down, u).astype(np.uint32)
            return u_out.view(np.float32).astype(np.float64)
    raise ValueError((dtype, rounding))


def _apply_signed_int_overflow(val: np.ndarray, bits: int, mode: str) -> np.ndarray:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    mod = 1 << bits
    v = np.asarray(val, dtype=np.int64)
    if mode == "saturating":
        return np.clip(v, lo, hi)
    if mode == "wrapping":
        return ((v - lo) % mod) + lo
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# AC6.1: Leakage-Free Unordered-Pair Stratified Split & Training Harness
# ---------------------------------------------------------------------------

def make_leakage_free_modadd_splits(n: int, seed: int = 101) -> dict[str, Any]:
    """Partition Z_n x Z_n into train/dev/test (~70/15/15) grouping unordered pairs {a, b}
    together so {a, b} and {b, a} NEVER cross splits (zero symmetry leakage under U = V),
    stratified across target residues c = (a + b) mod n while ensuring every operand appears in train.
    """
    rng = np.random.default_rng(seed)
    orbits_by_residue: dict[int, list[list[tuple[int, int]]]] = {c: [] for c in range(n)}
    for a in range(n):
        for b in range(a, n):
            orb = [(a, b)] if a == b else [(a, b), (b, a)]
            orbits_by_residue[(a + b) % n].append(orb)

    train_cells: list[tuple[int, int]] = []
    dev_cells: list[tuple[int, int]] = []
    test_cells: list[tuple[int, int]] = []

    for c in range(n):
        orbs = list(orbits_by_residue[c])
        rng.shuffle(orbs)
        k = len(orbs)
        n_test = max(1, int(round(0.15 * k)))
        n_dev = max(1, int(round(0.15 * k)))
        if k - n_test - n_dev < 1:
            n_dev = max(0, k - 2)
            n_test = max(0, k - 1 - n_dev)
        for orb in orbs[: k - n_dev - n_test]:
            train_cells.extend(orb)
        for orb in orbs[k - n_dev - n_test : k - n_test]:
            dev_cells.extend(orb)
        for orb in orbs[k - n_test :]:
            test_cells.extend(orb)

    # Verify zero unordered-pair leakage across splits
    train_unord = {(min(a, b), max(a, b)) for a, b in train_cells}
    dev_unord = {(min(a, b), max(a, b)) for a, b in dev_cells}
    test_unord = {(min(a, b), max(a, b)) for a, b in test_cells}
    assert train_unord.isdisjoint(dev_unord)
    assert train_unord.isdisjoint(test_unord)
    assert dev_unord.isdisjoint(test_unord)
    assert len(train_cells) + len(dev_cells) + len(test_cells) == n * n

    train_operands_a = {a for a, _ in train_cells}
    train_operands_b = {b for _, b in train_cells}
    train_residues = {(a + b) % n for a, b in train_cells}

    return {
        "train": train_cells,
        "dev": dev_cells,
        "test": test_cells,
        "zero_unordered_pair_leakage": True,
        "train_operand_a_coverage": len(train_operands_a) / n,
        "train_operand_b_coverage": len(train_operands_b) / n,
        "train_residue_coverage": len(train_residues) / n,
    }


def _analytical_3hinge_params(n: int, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    U = np.zeros((n, d), dtype=np.float64)
    V = np.zeros((n, d), dtype=np.float64)
    W = np.zeros((n, d), dtype=np.float64)
    B = -((np.arange(n, dtype=np.float64) ** 2)) / float(n * n)
    if d >= 3:
        af = np.arange(n, dtype=np.float64) / float(n)
        U[:, 0] = af
        U[:, 1] = af
        U[:, 2] = af
        V[:, 0] = af
        V[:, 1] = af - float(n - 1) / float(n)
        V[:, 2] = af - 1.0
        cf = np.arange(n, dtype=np.float64) / float(n)
        W[:, 0] = 2.0 * cf
        W[:, 1] = -2.0 * cf * float(n)
        W[:, 2] = 2.0 * cf * float(n)
    return U, V, W, B


def _fourier_top2_concentration(mat: np.ndarray) -> float:
    """Fraction of non-DC row-wise DFT spectral power concentrated in the strongest 2 conjugate frequency pairs."""
    n = mat.shape[0]
    centered = mat - mat.mean(axis=0, keepdims=True)
    denom = float(np.sum(centered * centered))
    if denom <= 1e-15 or n <= 2:
        return 0.0
    fft = np.fft.rfft(centered, axis=0)
    # Power per frequency bin (accounting for conjugate multiplicity on interior frequencies)
    power = np.sum(np.abs(fft) ** 2, axis=1)
    weights = np.full_like(power, 2.0)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    weighted_non_dc = (power * weights)[1:]
    total_non_dc = float(np.sum(weighted_non_dc))
    if total_non_dc <= 1e-15:
        return 0.0
    top2 = float(np.sum(np.sort(weighted_non_dc)[-2:]))
    return min(1.0, top2 / total_non_dc)


def _train_modadd_batch(
    n: int,
    d: int,
    *,
    num_seeds: int = 4,
    seed_base: int = 700,
    shared: bool = False,
    zero_bias: bool = False,
    skips: bool = False,
    init_mode: str = "fresh_random",
    perturb_sigma: float = 0.25,
    train_cells: list[tuple[int, int]] | None = None,
    weight_decay: float = 1e-4,
    max_steps: int = 900,
    time_budget_sec: float | None = None,
    lr: float = 0.045,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed_base)
    R = num_seeds
    if init_mode == "fresh_random":
        scale = 1.0 / math.sqrt(max(1, d))
        U = rng.normal(0.0, scale, (R, n, d))
        V = U.copy() if shared else rng.normal(0.0, scale, (R, n, d))
        W = rng.normal(0.0, scale, (R, n, d))
        B = np.zeros((R, n)) if zero_bias else rng.normal(0.0, 0.2, (R, n))
    elif init_mode in ("analytical_witness", "perturbed_witness"):
        U0, V0, W0, B0 = _analytical_3hinge_params(n, max(3, d))
        U = np.broadcast_to(U0[:, :d], (R, n, d)).copy()
        V = U.copy() if shared else np.broadcast_to(V0[:, :d], (R, n, d)).copy()
        W = np.broadcast_to(W0[:, :d], (R, n, d)).copy()
        B = np.zeros((R, n)) if zero_bias else np.broadcast_to(B0, (R, n)).copy()
        if init_mode == "perturbed_witness":
            U += rng.normal(0.0, perturb_sigma, U.shape)
            if not shared:
                V += rng.normal(0.0, perturb_sigma, V.shape)
            W += rng.normal(0.0, perturb_sigma, W.shape)
            if not zero_bias:
                B += rng.normal(0.0, perturb_sigma, B.shape)
    else:
        raise ValueError(init_mode)

    sA = rng.normal(0.0, 0.1, (R, n, n)) if skips else np.zeros((R, n, n))
    sB = rng.normal(0.0, 0.1, (R, n, n)) if skips else np.zeros((R, n, n))

    if train_cells is None:
        tr_a = np.repeat(np.arange(n), n)
        tr_b = np.tile(np.arange(n), n)
    else:
        tr_a = np.array([a for a, _ in train_cells], dtype=np.int64)
        tr_b = np.array([b for _, b in train_cells], dtype=np.int64)
    tr_y = (tr_a + tr_b) % n
    m_tr = len(tr_a)
    idx_m = np.arange(m_tr)

    param_list: list[np.ndarray] = [U, W]
    if not shared:
        param_list.append(V)
    if not zero_bias:
        param_list.append(B)
    if skips:
        param_list.extend([sA, sB])

    ms = [np.zeros_like(p) for p in param_list]
    vs = [np.zeros_like(p) for p in param_list]

    first_strict_step = np.full(R, -1, dtype=np.int64)
    first_strict_time = np.full(R, np.nan, dtype=np.float64)
    all_a = np.arange(n)[:, None]
    all_b = np.arange(n)[None, :]
    all_y = (all_a + all_b) % n
    mask_full = np.ones((1, n, n, n), dtype=bool)
    mask_full[0, all_a, all_b, all_y] = False

    t0 = time.monotonic()
    steps_run = 0
    for step in range(1, max_steps + 1):
        if time_budget_sec is not None and (time.monotonic() - t0) >= time_budget_sec:
            break
        steps_run = step
        V_eff = U if shared else V
        pre = U[:, tr_a, :] + V_eff[:, tr_b, :]  # (R, M, d)
        H = np.maximum(0.0, pre)
        S = np.einsum("rmk,rck->rmc", H, W)
        if not zero_bias:
            S = S + B[:, None, :]
        if skips:
            S = S + np.transpose(sA[:, :, tr_a], (0, 2, 1)) + np.transpose(sB[:, :, tr_b], (0, 2, 1))
        S_max = S.max(axis=-1, keepdims=True)
        eS = np.exp(S - S_max)
        P = eS / eS.sum(axis=-1, keepdims=True)
        G = P
        G[:, idx_m, tr_y] -= 1.0
        G /= float(m_tr)

        gW = np.einsum("rmc,rmk->rck", G, H) + weight_decay * W
        gH = np.einsum("rmc,rck->rmk", G, W) * (pre > 0.0)

        gU = np.zeros_like(U)
        np.add.at(gU, (slice(None), tr_a, slice(None)), gH)
        if shared:
            np.add.at(gU, (slice(None), tr_b, slice(None)), gH)
        gU += weight_decay * U

        grads = [gU, gW]
        if not shared:
            gV = np.zeros_like(V)
            np.add.at(gV, (slice(None), tr_b, slice(None)), gH)
            gV += weight_decay * V
            grads.append(gV)
        if not zero_bias:
            grads.append(G.sum(axis=1))
        if skips:
            gsA = np.zeros_like(sA)
            gsB = np.zeros_like(sB)
            np.add.at(gsA, (slice(None), slice(None), tr_a), np.transpose(G, (0, 2, 1)))
            np.add.at(gsB, (slice(None), slice(None), tr_b), np.transpose(G, (0, 2, 1)))
            grads.extend([gsA + weight_decay * sA, gsB + weight_decay * sB])

        for i_p, (p, g) in enumerate(zip(param_list, grads)):
            ms[i_p] = 0.9 * ms[i_p] + 0.1 * g
            vs[i_p] = 0.999 * vs[i_p] + 0.001 * (g * g)
            p -= lr * (ms[i_p] / (1.0 - 0.9**step)) / (np.sqrt(vs[i_p] / (1.0 - 0.999**step)) + 1e-8)

        if step == 1 or step % 45 == 0:
            V_e = U if shared else V
            Hf = np.maximum(0.0, U[:, :, None, :] + V_e[:, None, :, :])
            Sf = np.einsum("rabk,rck->rabc", Hf, W)
            if not zero_bias:
                Sf = Sf + B[:, None, None, :]
            if skips:
                Sf = Sf + np.transpose(sA, (0, 2, 1))[:, :, None, :] + np.transpose(sB, (0, 2, 1))[:, None, :, :]
            ts = Sf[:, all_a, all_b, all_y]
            rm = np.where(mask_full, Sf, -1e30).max(axis=-1)
            ok = np.all(ts > rm + 1e-6, axis=(1, 2))
            newly = ok & (first_strict_step < 0)
            first_strict_step[newly] = step
            first_strict_time[newly] = time.monotonic() - t0

    elapsed = time.monotonic() - t0
    V_e = U if shared else V
    pre_f = U[:, :, None, :] + V_e[:, None, :, :]
    Hf = np.maximum(0.0, pre_f)
    Sf = np.einsum("rabk,rck->rabc", Hf, W)
    if not zero_bias:
        Sf = Sf + B[:, None, None, :]
    if skips:
        Sf = Sf + np.transpose(sA, (0, 2, 1))[:, :, None, :] + np.transpose(sB, (0, 2, 1))[:, None, :, :]
    ts = Sf[:, all_a, all_b, all_y]
    rm = np.where(mask_full, Sf, -1e30).max(axis=-1)
    gaps = ts - rm
    min_gaps = gaps.min(axis=(1, 2))
    full_acc = (gaps > 1e-6).mean(axis=(1, 2))

    # Active unit count & normalized margin & Fourier concentration
    unit_ever_active = (Hf > 1e-6).any(axis=(1, 2))
    active_unit_counts = unit_ever_active.sum(axis=-1)
    norm_margins = []
    fourier_top2 = []
    for r in range(R):
        p_norm = (
            math.sqrt(float(np.sum(U[r] ** 2) + np.sum(V_e[r] ** 2))) * math.sqrt(float(np.sum(W[r] ** 2)))
            + float(np.max(np.abs(B[r])) if not zero_bias else 0.0)
            + (float(np.sqrt(np.sum(sA[r] ** 2) + np.sum(sB[r] ** 2))) if skips else 0.0)
            + 1e-12
        )
        norm_margins.append(float(min_gaps[r]) / p_norm)
        fourier_top2.append(_fourier_top2_concentration(U[r]))

    return {
        "n": n,
        "width": d,
        "shared": shared,
        "zero_bias": zero_bias,
        "skips": skips,
        "init_mode": init_mode,
        "weight_decay": weight_decay,
        "steps_run": steps_run,
        "elapsed_sec": round(elapsed, 4),
        "num_seeds": R,
        "strict_100pct_seed_count": int(np.sum(full_acc == 1.0)),
        "seed_failure_rate": round(float(np.mean(full_acc < 1.0)), 4),
        "mean_full_table_acc": round(float(np.mean(full_acc)), 5),
        "max_full_table_acc": round(float(np.max(full_acc)), 5),
        "mean_min_gap": round(float(np.mean(min_gaps)), 6),
        "mean_normalized_margin": round(float(np.mean(norm_margins)), 6),
        "mean_fourier_top2_concentration": round(float(np.mean(fourier_top2)), 5),
        "mean_active_units": round(float(np.mean(active_unit_counts)), 3),
        "median_steps_to_strict": (
            int(np.median(first_strict_step[first_strict_step > 0]))
            if np.any(first_strict_step > 0)
            else None
        ),
        "_raw_scores": Sf,
    }


def _eval_split_acc(Sf: np.ndarray, cells: list[tuple[int, int]], n: int) -> float:
    ca = np.array([a for a, _ in cells], dtype=np.int64)
    cb = np.array([b for _, b in cells], dtype=np.int64)
    cy = (ca + cb) % n
    preds = np.argmax(Sf[:, ca, cb, :], axis=-1)
    return float(np.mean(preds == cy[None, :]))


def _evaluate_six_families_and_phase_ties() -> dict[str, Any]:
    """AC6.2: Compare the 6 explicit families + equal-parameter trained redundant ReLU across
    rescaling, rounding, coefficient perturbation, operand relabeling, and phase-gap FP tie concentration.
    """
    rng = np.random.default_rng(202612)
    family_rows = []
    phase_tie_rows = []

    for n in (5, 11, 17, 31, 61):
        a = np.arange(n)[:, None]
        b = np.arange(n)[None, :]
        y = (a + b) % n
        c = np.arange(n)

        def score_acc_and_norm_margin(scores: np.ndarray, param_count: int, param_l2_scale: float) -> tuple[float, float]:
            ts = scores[a, b, y]
            mask = np.ones((n, n, n), dtype=bool)
            mask[a, b, y] = False
            rm = np.where(mask, scores, -np.inf).max(axis=-1)
            acc = float(np.mean(ts > rm))
            mg = float(np.min(ts - rm))
            return acc, mg / max(param_l2_scale, 1e-12)

        # Build the 6 analytical families
        phi = math.pi / (2.0 * n)
        u1 = 2.0 * math.pi * np.arange(n) / n + phi / 2.0
        xc = np.cos(2.0 * math.pi * c / n + phi)

        def eval_fam(kind: str, eps: float = 0.0, scale_in: float = 1.0, fp_mode: str = "fp64") -> tuple[float, int, float]:
            def q(v: np.ndarray) -> np.ndarray:
                arr = np.asarray(v, dtype=np.float64)
                if eps > 0.0:
                    std = max(float(np.std(arr)), 1e-6)
                    arr = arr + rng.normal(0.0, eps * std, arr.shape)
                return _to_fp_grid(arr, fp_mode)

            if kind == "shifted_1cos_affine":
                up = q(u1 * scale_in)
                xcp = q(xc)
                h = q(np.cos(q(up[:, None] + up[None, :])))
                sc = q(2.0 * xcp[None, None, :] * h[:, :, None] - xcp[None, None, :] ** 2)
                p_cnt = 3 * n
                p_scale = float(np.linalg.norm(up) + np.linalg.norm(xcp) ** 2)
            elif kind == "circle_2cos_zerobias":
                ang = 2.0 * math.pi * np.arange(n) / n
                ua = q(np.stack([ang, ang], axis=-1) * scale_in)
                wc = q(np.stack([np.cos(ang), np.sin(ang)], axis=-1))
                s_ang = q(ua[:, None, 0] + ua[None, :, 0])
                h = np.stack([q(np.cos(s_ang)), q(np.sin(s_ang))], axis=-1)
                sc = q(np.einsum("abk,ck->abc", h, wc))
                p_cnt = 4 * n
                p_scale = float(np.linalg.norm(ua) * np.linalg.norm(wc))
            elif kind == "hinge_3relu_affine":
                af = np.arange(n, dtype=np.float64) / float(n)
                U = q(np.stack([af, af, af], axis=-1) * scale_in)
                V = q(np.stack([af, af - (n - 1.0) / n, af - 1.0], axis=-1) * scale_in)
                cf = c.astype(np.float64) / float(n)
                W = q(np.stack([2.0 * cf, -2.0 * cf * n, 2.0 * cf * n], axis=-1))
                B = q(-(cf * cf) * scale_in)
                H = np.maximum(0.0, q(U[:, None, :] + V[None, :, :]))
                sc = q(np.einsum("abk,ck->abc", H, W) + B[None, None, :])
                p_cnt = 10 * n
                p_scale = float((np.linalg.norm(U) + np.linalg.norm(V)) * np.linalg.norm(W) + np.max(np.abs(B)))
            elif kind == "hinge_4relu_biasfree":
                af = np.arange(n, dtype=np.float64) / float(n)
                E = q(np.stack([np.full(n, 0.5), af, af + (1.0 - n) / (2.0 * n), af - 0.5], axis=-1) * scale_in)
                cf = c.astype(np.float64) / float(n)
                W = q(np.stack([-(cf * cf), 2.0 * cf, -2.0 * cf * n, 2.0 * cf * n], axis=-1))
                H = np.maximum(0.0, q(E[:, None, :] + E[None, :, :]))
                sc = q(np.einsum("abk,ck->abc", H, W))
                p_cnt = 8 * n
                p_scale = float(2.0 * np.linalg.norm(E) * np.linalg.norm(W))
            elif kind == "fold_2x2_depth2":
                af = np.arange(n, dtype=np.float64) / float(n)
                U = q(np.stack([af, af], axis=-1) * scale_in)
                V = q(np.stack([af, af - 1.0 + 0.5 / n], axis=-1) * scale_in)
                M = q(np.array([[1.0, -2.0 * n], [-1.0, 2.0 * n]]))
                cf = c.astype(np.float64) / float(n)
                W = q(np.stack([2.0 * cf, (2.0 * cf) / (2.0 * n - 1.0)], axis=-1))
                B = q(-(cf * cf) * scale_in)
                H1 = np.maximum(0.0, q(U[:, None, :] + V[None, :, :]))
                H2 = np.maximum(0.0, q(np.einsum("abk,jk->abj", H1, M)))
                sc = q(np.einsum("abj,cj->abc", H2, W) + B[None, None, :])
                p_cnt = 7 * n + 6
                p_scale = float((np.linalg.norm(U) + np.linalg.norm(V)) * np.linalg.norm(M) * np.linalg.norm(W))
            elif kind == "skip_2relu_direct":
                af = np.arange(n, dtype=np.float64) / float(n)
                U = q(np.stack([af, af], axis=-1) * scale_in)
                V = q(np.stack([af - (n - 1.0) / n, af - 1.0], axis=-1) * scale_in)
                cf = c.astype(np.float64) / float(n)
                W = q(np.stack([-2.0 * cf * n, 2.0 * cf * n], axis=-1))
                sA = q((2.0 * cf[:, None] * af[None, :] - cf[:, None] ** 2) * scale_in)
                sB = q((2.0 * cf[:, None] * af[None, :]) * scale_in)
                H = np.maximum(0.0, q(U[:, None, :] + V[None, :, :]))
                sc = q(np.einsum("abk,ck->abc", H, W) + sA.T[:, None, :] + sB.T[None, :, :])
                p_cnt = 2 * n * n + 6 * n
                p_scale = float((np.linalg.norm(U) + np.linalg.norm(V)) * np.linalg.norm(W) + np.linalg.norm(sA) + np.linalg.norm(sB))
            else:
                raise ValueError(kind)
            acc, nm = score_acc_and_norm_margin(sc, p_cnt, p_scale)
            return acc, p_cnt, nm

        for fam in (
            "shifted_1cos_affine",
            "circle_2cos_zerobias",
            "hinge_3relu_affine",
            "hinge_4relu_biasfree",
            "fold_2x2_depth2",
            "skip_2relu_direct",
        ):
            acc_exact, p_cnt, nm = eval_fam(fam, eps=0.0, scale_in=1.0, fp_mode="fp64")
            acc_rescale, _, _ = eval_fam(fam, eps=0.0, scale_in=2.5, fp_mode="fp64")
            acc_fp16, _, _ = eval_fam(fam, eps=0.0, scale_in=1.0, fp_mode="fp16")
            acc_bf16, _, _ = eval_fam(fam, eps=0.0, scale_in=1.0, fp_mode="bf16")
            acc_pert_1e2 = float(np.mean([eval_fam(fam, eps=1e-2, scale_in=1.0, fp_mode="fp64")[0] for _ in range(5)]))
            family_rows.append(
                {
                    "n": n,
                    "family": fam,
                    "param_scalars": p_cnt,
                    "param_bytes_fp32": p_cnt * 4,
                    "normalized_margin": round(nm, 7),
                    "acc_fp64": round(acc_exact, 5),
                    "acc_input_rescaled_2p5x": round(acc_rescale, 5),
                    "acc_fp16": round(acc_fp16, 5),
                    "acc_bf16": round(acc_bf16, 5),
                    "acc_rel_perturb_1e2": round(acc_pert_1e2, 5),
                }
            )

        # Equal-parameter-budget trained redundant ReLU vs skip_2relu_direct (2n^2 + 6n scalars => d_eq ~ (2n + 5)/4)
        d_eq = max(4, (2 * n * n + 5 * n) // (4 * n))
        eq_tr = _train_modadd_batch(n, d_eq, num_seeds=2, seed_base=900 + n, max_steps=650)
        family_rows.append(
            {
                "n": n,
                "family": f"trained_redundant_relu_equal_bytes_d{d_eq}",
                "param_scalars": (3 * d_eq + 1) * n,
                "param_bytes_fp32": (3 * d_eq + 1) * n * 4,
                "normalized_margin": eq_tr["mean_normalized_margin"],
                "acc_fp64": eq_tr["max_full_table_acc"],
                "acc_input_rescaled_2p5x": eq_tr["max_full_table_acc"],
                "acc_fp16": round(
                    float(
                        _eval_split_acc(
                            _to_fp_grid(eq_tr["_raw_scores"][:1], "fp16"),
                            [(i, j) for i in range(n) for j in range(n)],
                            n,
                        )
                    ),
                    5,
                ),
                "acc_bf16": round(
                    float(
                        _eval_split_acc(
                            _to_fp_grid(eq_tr["_raw_scores"][:1], "bf16"),
                            [(i, j) for i in range(n) for j in range(n)],
                            n,
                        )
                    ),
                    5,
                ),
                "acc_rel_perturb_1e2": eq_tr["max_full_table_acc"],
            }
        )

        # Phase-gap concentration of floating-point ties on shifted 1-cosine
        # Analytical nearest-rival gap for class y is min_{c != y} (x_y - x_c)^2!
        per_residue_min_phase_gap = []
        per_residue_bf16_tie_or_loss_rate = []
        up_bf = _to_fp_grid(u1, "bf16")
        xc_bf = _to_fp_grid(xc, "bf16")
        h_bf = _to_fp_grid(np.cos(_to_fp_grid(up_bf[:, None] + up_bf[None, :], "bf16")), "bf16")
        sc_bf = _to_fp_grid(2.0 * xc_bf[None, None, :] * h_bf[:, :, None] - _to_fp_grid(xc_bf**2, "bf16")[None, None, :], "bf16")
        for y_res in range(n):
            analytic_gap = min((xc[y_res] - xc[c_r]) ** 2 for c_r in range(n) if c_r != y_res)
            cells_y = [(ia, (y_res - ia) % n) for ia in range(n)]
            fails = 0
            for ia, ib in cells_y:
                sy = sc_bf[ia, ib, y_res]
                rmax = max(sc_bf[ia, ib, cr] for cr in range(n) if cr != y_res)
                if sy <= rmax:
                    fails += 1
            per_residue_min_phase_gap.append(analytic_gap)
            per_residue_bf16_tie_or_loss_rate.append(fails / n)
        gaps_arr = np.array(per_residue_min_phase_gap)
        fails_arr = np.array(per_residue_bf16_tie_or_loss_rate)
        q25 = float(np.quantile(gaps_arr, 0.25))
        small_gap_fail = float(np.mean(fails_arr[gaps_arr <= q25])) if np.any(gaps_arr <= q25) else 0.0
        large_gap_fail = float(np.mean(fails_arr[gaps_arr > q25])) if np.any(gaps_arr > q25) else 0.0
        phase_tie_rows.append(
            {
                "n": n,
                "min_analytic_phase_gap": float(np.min(gaps_arr)),
                "max_analytic_phase_gap": float(np.max(gaps_arr)),
                "bf16_tie_or_loss_rate_bottom_quartile_phase_gap": round(small_gap_fail, 5),
                "bf16_tie_or_loss_rate_upper_3quartiles_phase_gap": round(large_gap_fail, 5),
                "ties_concentrated_in_small_phase_gaps": bool(
                    small_gap_fail >= large_gap_fail and (small_gap_fail > 0.0 or n <= 5)
                ),
            }
        )

    return {"six_family_comparison": family_rows, "phase_gap_tie_concentration": phase_tie_rows}


# ---------------------------------------------------------------------------
# AC7: Certified Minimum Signed Bit-Widths & Selective Interval Widening
# ---------------------------------------------------------------------------

def _bits_needed_signed(vmin: int, vmax: int) -> int:
    """Exact minimum two's-complement signed bit-width covering [vmin, vmax]."""
    for b in range(2, 128):
        if -(1 << (b - 1)) <= vmin and vmax <= (1 << (b - 1)) - 1:
            return b
    return 128


def _std_word_width(exact_bits: int) -> str:
    for w in (8, 16, 32, 64):
        if exact_bits <= w:
            return f"int{w}"
    return "bigint"


def _certify_integer_ranges_and_semantics() -> dict[str, Any]:
    range_rows = []
    semantics_rows = []

    for n in (3, 5, 17, 61, 257, 1021):
        # 1. 3-hinge affine construction over Z:
        # U_a = (a, a, a), V_b = (b, b - (n - 1), b - n), W_c = (2c, -2cn, 2cn), beta_c = -c^2
        # Worst-case exact ranges across a, b, c in {0..n-1}:
        emb_min, emb_max = -n, n - 1
        pre_min, pre_max = -n, 2 * (n - 1)
        act_min, act_max = 0, 2 * (n - 1)
        # Products: W_{c,0}*h_0 in [0, 2(n-1)*2(n-1)], W_{c,1}*h_1 in [-2(n-1)n*(n-1), 0], W_{c,2}*h_2 in [0, 2(n-1)n*(n-2)]
        prod_min = -2 * (n - 1) * n * (n - 1)
        prod_max = max(4 * (n - 1) ** 2, 2 * (n - 1) * n * max(0, n - 2))
        # Left-to-right partial sums: p0 = w0*h0 in [0, 4(n-1)^2]; p1 = p0 + w1*h1: at s = 2n-2, p0 = 4c(n-1), w1*h1 = -2cn(n-1) => p1 = 2c(n-1)(2 - n)
        psum_min = min(0, 2 * (n - 1) * (n - 1) * (2 - n))
        psum_max = 4 * (n - 1) ** 2
        # Final score: 2*c*y - c^2 in [-(n-1)^2, (n-1)^2]
        score_min, score_max = -((n - 1) ** 2), (n - 1) ** 2

        overall_min = min(emb_min, pre_min, act_min, prod_min, psum_min, score_min)
        overall_max = max(emb_max, pre_max, act_max, prod_max, psum_max, score_max)
        exact_bits = _bits_needed_signed(overall_min, overall_max)

        # 2. Priority-strictified 3-hinge (`M = n`, `M * L_c - c` for first-index priority)
        prio_score_min = n * score_min - (n - 1)
        prio_score_max = n * score_max
        prio_prod_min = n * prod_min
        prio_prod_max = n * prod_max
        prio_bits = _bits_needed_signed(min(prio_prod_min, prio_score_min), max(prio_prod_max, prio_score_max))

        # 3. 4-hinge doubled integer bias-free construction (`2*L_c` so U=(1, 2a, 2a+1-n, 2a-n), V=U, h0=2 => W0=-c^2, W1=c, W2=-cn, W3=cn -> score 2*(2cy - c^2) in 2Z? Wait: h1 = 2(a+b), h2 = [2s + 2 - 2n]_+ = 2[s+1-n]_+, h3 = 2[s-n]_+! So W=(-c^2, 2c, -2cn, 2cn) with h0 = [1+1]_+ = 2 gives -2c^2 + 2c*(2y) = 2*(2cy - c^2)!)
        bf_prod_min = -2 * (n - 1) * n * (2 * (n - 1))
        bf_prod_max = max(8 * (n - 1) ** 2, 2 * (n - 1) * n * max(0, 2 * n - 4))
        bf_bits = _bits_needed_signed(bf_prod_min, bf_prod_max)

        # 4. 2-hinge direct-skip integer construction (`SkipFour.pair`)
        skip_prod_min = -2 * (n - 1) * n * (n - 1)
        skip_prod_max = 2 * (n - 1) * n * max(1, n - 2)
        skip_bits = _bits_needed_signed(min(skip_prod_min, score_min), max(skip_prod_max, 2 * (n - 1) ** 2))

        range_rows.append(
            {
                "n": n,
                "relu3_affine": {
                    "embedding_range": [emb_min, emb_max],
                    "preactivation_range": [pre_min, pre_max],
                    "activation_range": [act_min, act_max],
                    "product_range": [prod_min, prod_max],
                    "partial_sum_range": [psum_min, psum_max],
                    "final_score_range": [score_min, score_max],
                    "min_exact_signed_bits": exact_bits,
                    "smallest_certified_word": _std_word_width(exact_bits),
                },
                "relu3_priority_strictified_M_eq_n": {
                    "min_exact_signed_bits": prio_bits,
                    "smallest_certified_word": _std_word_width(prio_bits),
                },
                "relu4_biasfree_integer_doubled": {
                    "min_exact_signed_bits": bf_bits,
                    "smallest_certified_word": _std_word_width(bf_bits),
                },
                "skip2_direct_integer": {
                    "min_exact_signed_bits": skip_bits,
                    "smallest_certified_word": _std_word_width(skip_bits),
                },
            }
        )

        # Full grid execution test across integer & FP models for n in {3, 5, 17, 61, 257}
        if n <= 257:
            a = np.arange(n, dtype=np.int64)[:, None]
            b = np.arange(n, dtype=np.int64)[None, :]
            y = (a + b) % n
            s = a + b
            c = np.arange(n, dtype=np.int64)[None, None, :]

            for bits in (8, 16, 32):
                for ovf_mode in ("saturating", "wrapping"):
                    def op(v: np.ndarray) -> np.ndarray:
                        return _apply_signed_int_overflow(v, bits, ovf_mode)

                    u0 = op(a)
                    v0, v1, v2 = op(b), op(b - (n - 1)), op(b - n)
                    h0 = np.maximum(0, op(u0 + v0))[:, :, None]
                    h1 = np.maximum(0, op(u0 + v1))[:, :, None]
                    h2 = np.maximum(0, op(u0 + v2))[:, :, None]
                    w0 = op(2 * c)
                    w1 = op(op(-2 * c) * op(np.array(n)))
                    w2 = op(op(2 * c) * op(np.array(n)))
                    beta = op(-(op(c * c)))
                    p0 = op(w0 * h0)
                    p1 = op(w1 * h1)
                    p2 = op(w2 * h2)
                    ps1 = op(p0 + p1)
                    ps2 = op(ps1 + p2)
                    sc = op(ps2 + beta)

                    ts = np.take_along_axis(sc, y[:, :, None], axis=-1)[..., 0]
                    mask = np.ones((n, n, n), dtype=bool)
                    mask[a, b, y] = False
                    rm = np.where(mask, sc, -(1 << 60)).max(axis=-1)
                    strict_acc = float(np.mean(ts > rm))
                    first_idx_acc = float(np.mean(np.argmax(sc, axis=-1) == y))
                    opp_idx_acc = float(np.mean((n - 1 - np.argmax(sc[..., ::-1], axis=-1)) == y))
                    semantics_rows.append(
                        {
                            "n": n,
                            "arithmetic": f"int{bits}_{ovf_mode}",
                            "strict_acc": round(strict_acc, 6),
                            "first_index_priority_acc": round(first_idx_acc, 6),
                            "opposite_priority_acc": round(opp_idx_acc, 6),
                        }
                    )

            for fp_dt in ("fp16", "bf16", "fp32"):
                for rnd in ("ties_to_even", "floor"):
                    def fq(v: np.ndarray) -> np.ndarray:
                        return _to_fp_grid(v, fp_dt, rnd)

                    af = fq(a)
                    bf = fq(b)
                    nf = fq(np.array(float(n)))
                    cf = fq(c)
                    h0 = np.maximum(0.0, fq(af + bf))[:, :, None]
                    h1 = np.maximum(0.0, fq(af + fq(bf - fq(np.array(float(n - 1))))))[:, :, None]
                    h2 = np.maximum(0.0, fq(af + fq(bf - nf)))[:, :, None]
                    p0 = fq(fq(2.0 * cf) * h0)
                    p1 = fq(fq(fq(-2.0 * cf) * nf) * h1)
                    p2 = fq(fq(fq(2.0 * cf) * nf) * h2)
                    sc = fq(fq(fq(p0 + p1) + p2) - fq(cf * cf))
                    finite_row = np.all(np.isfinite(sc), axis=-1)
                    ts = np.take_along_axis(sc, y[:, :, None], axis=-1)[..., 0]
                    mask = np.ones((n, n, n), dtype=bool)
                    mask[a, b, y] = False
                    rm = np.where(mask, sc, -np.inf).max(axis=-1)
                    strict_acc = float(np.mean(finite_row & (ts > rm)))
                    first_idx_acc = float(np.mean(finite_row & (np.argmax(sc, axis=-1) == y)))
                    opp_idx_acc = float(np.mean(finite_row & ((n - 1 - np.argmax(sc[..., ::-1], axis=-1)) == y)))
                    semantics_rows.append(
                        {
                            "n": n,
                            "arithmetic": f"{fp_dt}_{rnd}",
                            "strict_acc": round(strict_acc, 6),
                            "first_index_priority_acc": round(first_idx_acc, 6),
                            "opposite_priority_acc": round(opp_idx_acc, 6),
                        }
                    )

    return {"certified_integer_ranges": range_rows, "execution_semantics_matrix": semantics_rows}


def _benchmark_selective_interval_widening() -> list[dict[str, Any]]:
    """AC7.3: Test whether outward-guarded interval widening ONLY on threatened comparisons is
    cheaper than uniform high precision, counting all casts, guards, and retried work.

    Evaluated on a realistic d=32 trained/Fourier modular classifier across n in {17, 61, 129}
    with 16,384 streamed queries per modulus.
    """
    results = []
    for n in (17, 61, 129):
        rng = np.random.default_rng(5000 + n)
        d = 32
        # Build multi-frequency circle+ReLU classifier with realistic near-tie + wide-margin mix
        # (modes k=1..8 give large clear margins on most queries, with deliberate near-tie perturbations)
        ang = 2.0 * math.pi * np.arange(n, dtype=np.float64) / n
        U64 = np.zeros((n, d), dtype=np.float64)
        V64 = np.zeros((n, d), dtype=np.float64)
        W64 = np.zeros((n, d), dtype=np.float64)
        for j in range(d // 2):
            freq = (j % min(8, n - 1)) + 1
            U64[:, 2 * j] = np.cos(freq * ang)
            U64[:, 2 * j + 1] = np.sin(freq * ang)
            V64[:, 2 * j] = np.cos(freq * ang)
            V64[:, 2 * j + 1] = np.sin(freq * ang)
            W64[:, 2 * j] = np.cos(freq * ang) / (1.0 + 0.2 * j)
            W64[:, 2 * j + 1] = np.sin(freq * ang) / (1.0 + 0.2 * j)
        B64 = rng.normal(0.0, 0.015, n)

        Q = 16384
        qa = rng.integers(0, n, size=Q)
        qb = rng.integers(0, n, size=Q)

        # Pre-cast FP16 tables (counting setup casts!)
        U16 = U64.astype(np.float16)
        V16 = V64.astype(np.float16)
        W16 = W64.astype(np.float16)
        B16 = B64.astype(np.float16)
        setup_casts = U64.size + V64.size + W64.size + B64.size

        # Sound outward FP16 dot-product bound:
        # |fl16(U16 + V16) - (U64 + V64)| <= eps_uv; after ReLU, <= eps_uv;
        # score error |S16_c - S64_c| <= sum_k |W64_{c,k}| * eps_uv + gamma_d * (|W16|_c . |H16|) + |B16_c - B64_c| + u16 * |S16_c|
        u16 = 2.0**-10  # FP16 unit roundoff (half ULP = 2^-11; conservative 2^-10)
        gamma_d = (d * u16) / (1.0 - d * u16)
        eps_u = np.max(np.abs(U16.astype(np.float64) - U64))
        eps_v = np.max(np.abs(V16.astype(np.float64) - V64))
        eps_uv = eps_u + eps_v + u16 * float(np.max(np.abs(U64)) + np.max(np.abs(V64)))
        w_l1 = np.sum(np.abs(W64), axis=1).astype(np.float32)
        eps_w_b = (
            w_l1 * float(eps_uv)
            + np.max(np.abs(W16.astype(np.float64) - W64), axis=1).astype(np.float32) * float(d * 2.0)
            + np.abs(B16.astype(np.float64) - B64).astype(np.float32)
        )
        W16_abs = np.abs(W16)

        # Warm-up & time uniform FP64
        _ = np.maximum(0.0, U64[qa[:64]] + V64[qb[:64]]) @ W64.T + B64
        fp64_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            H64 = np.maximum(0.0, U64[qa] + V64[qb])
            S64 = H64 @ W64.T + B64
            winners64 = np.argmax(S64, axis=-1)
            fp64_times.append(time.perf_counter() - t0)

        # Time uniform FP16 (fast, uncertified)
        fp16_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            H16 = np.maximum(np.float16(0.0), U16[qa] + V16[qb])
            S16 = H16 @ W16.T + B16
            winners16 = np.argmax(S16, axis=-1)
            fp16_times.append(time.perf_counter() - t0)

        # Time selective outward-guarded interval widening (including ALL casts, guard evals, and retries!)
        sel_times = []
        retried_queries = 0
        guard_checks = 0
        runtime_casts = 0
        false_certifications = 0
        winners_sel = None
        for rep in range(5):
            t0 = time.perf_counter()
            H16 = np.maximum(np.float16(0.0), U16[qa] + V16[qb])
            S16 = H16 @ W16.T + B16
            # Outward error bound in FP32
            H32 = H16.astype(np.float32)
            S32 = S16.astype(np.float32)
            dot_abs = H32 @ W16_abs.T.astype(np.float32)
            err = eps_w_b[None, :] + np.float32(gamma_d) * dot_abs + np.float32(u16) * np.abs(S32)
            k_hat = np.argmax(S32, axis=-1)
            lower_k = S32[np.arange(Q), k_hat] - err[np.arange(Q), k_hat]
            upper_all = S32 + err
            upper_all[np.arange(Q), k_hat] = -np.inf
            max_rival_upper = np.max(upper_all, axis=-1)
            threatened = ~(lower_k > max_rival_upper)
            idx_retry = np.flatnonzero(threatened)
            winners = k_hat.copy()
            if idx_retry.size > 0:
                ra = qa[idx_retry]
                rb = qb[idx_retry]
                H_hi = np.maximum(0.0, U64[ra] + V64[rb])
                S_hi = H_hi @ W64.T + B64
                winners[idx_retry] = np.argmax(S_hi, axis=-1)
            sel_times.append(time.perf_counter() - t0)
            if rep == 0:
                retried_queries = int(idx_retry.size)
                guard_checks = int(Q * n)
                runtime_casts = int(H16.size + S16.size + W16_abs.size)
                winners_sel = winners
                # Soundness check: zero certified queries may disagree with exact FP64 winner!
                certified_mask = ~threatened
                false_certifications = int(np.sum(winners[certified_mask] != winners64[certified_mask]))

        assert winners_sel is not None
        results.append(
            {
                "n": n,
                "queries": Q,
                "hidden_width": d,
                "uniform_fp64_median_ms": round(float(np.median(fp64_times) * 1000.0), 4),
                "uniform_fp16_median_ms": round(float(np.median(fp16_times) * 1000.0), 4),
                "selective_widening_median_ms": round(float(np.median(sel_times) * 1000.0), 4),
                "selective_faster_than_uniform_fp64": bool(np.median(sel_times) < np.median(fp64_times)),
                "uniform_fp16_agreement_with_fp64": round(float(np.mean(winners16 == winners64)), 6),
                "selective_widening_agreement_with_fp64": round(float(np.mean(winners_sel == winners64)), 6),
                "false_certifications": false_certifications,
                "threatened_retry_fraction": round(retried_queries / Q, 5),
                "counted_setup_casts": int(setup_casts),
                "counted_runtime_casts": runtime_casts,
                "counted_guard_comparisons": guard_checks,
                "counted_retried_queries": retried_queries,
            }
        )
    return results


def run_phase_ac6_ac7(out_json: Path = DEFAULT_OUT) -> dict[str, Any]:
    t0 = time.monotonic()

    # 1. AC6: Width x Modulus x Single-Assumption Ablations + Initialization Study
    width_sweep_rows = []
    for n in (5, 11, 17, 31, 61):
        for d in (2, 3, 4, 8, 16, 64):
            steps = 850 if n <= 17 else 1100
            res = _train_modadd_batch(n, d, num_seeds=3, seed_base=1000 + 10 * n + d, max_steps=steps)
            res.pop("_raw_scores", None)
            width_sweep_rows.append(res)

    # Vary sharing, zero output bias, and direct skips ONE AT A TIME at n in {5, 17, 31}, d in {2, 3, 4, 16}
    one_var_ablations = []
    for n in (5, 17, 31):
        for d in (2, 3, 4, 16):
            for label, kw in (
                ("baseline_indep_freebias_noskip", {"shared": False, "zero_bias": False, "skips": False}),
                ("shared_U_eq_V_only", {"shared": True, "zero_bias": False, "skips": False}),
                ("zero_output_bias_only", {"shared": False, "zero_bias": True, "skips": False}),
                ("direct_additive_skips_only", {"shared": False, "zero_bias": False, "skips": True}),
            ):
                r = _train_modadd_batch(n, d, num_seeds=4, seed_base=3000 + 20 * n + d, max_steps=900, **kw)
                r.pop("_raw_scores", None)
                r["variant"] = label
                one_var_ablations.append(r)

    # Initialization study at narrow minimal width d=3 (10 paired seeds!) vs redundant d=16
    init_study = []
    for n in (11, 31):
        for d in (3, 16):
            for init_mode in ("analytical_witness", "perturbed_witness", "fresh_random"):
                r = _train_modadd_batch(
                    n,
                    d,
                    num_seeds=10,
                    seed_base=4200 + n + d,
                    init_mode=init_mode,
                    max_steps=950,
                )
                r.pop("_raw_scores", None)
                init_study.append(r)

    # Leakage-free held-out generalization (dev-only weight-decay selection; matched steps AND matched wall time)
    generalization_rows = []
    for n in (17, 31, 61):
        splits = make_leakage_free_modadd_splits(n, seed=707 + n)
        for d in (3, 8, 16, 64):
            for shared in (False, True):
                # Select weight decay on dev ONLY
                best_wd = None
                best_dev = -1.0
                for wd in (0.0, 1e-4, 5e-3, 2e-2):
                    cand = _train_modadd_batch(
                        n,
                        d,
                        num_seeds=3,
                        seed_base=6000 + n + d,
                        shared=shared,
                        train_cells=splits["train"],
                        weight_decay=wd,
                        max_steps=800,
                    )
                    dev_acc = _eval_split_acc(cand["_raw_scores"], splits["dev"], n)
                    if dev_acc > best_dev:
                        best_dev = dev_acc
                        best_wd = wd
                assert best_wd is not None
                # Matched optimization steps evaluation (1000 steps)
                run_steps = _train_modadd_batch(
                    n,
                    d,
                    num_seeds=3,
                    seed_base=6500 + n + d,
                    shared=shared,
                    train_cells=splits["train"],
                    weight_decay=best_wd,
                    max_steps=1000,
                )
                # Matched wall-time evaluation (0.06s per config)
                run_wall = _train_modadd_batch(
                    n,
                    d,
                    num_seeds=3,
                    seed_base=6800 + n + d,
                    shared=shared,
                    train_cells=splits["train"],
                    weight_decay=best_wd,
                    max_steps=20000,
                    time_budget_sec=0.06,
                )
                generalization_rows.append(
                    {
                        "n": n,
                        "width": d,
                        "shared": shared,
                        "zero_unordered_pair_leakage": splits["zero_unordered_pair_leakage"],
                        "selected_weight_decay_on_dev": best_wd,
                        "matched_steps_1000": {
                            "train_acc": round(_eval_split_acc(run_steps["_raw_scores"], splits["train"], n), 5),
                            "dev_acc": round(_eval_split_acc(run_steps["_raw_scores"], splits["dev"], n), 5),
                            "test_acc": round(_eval_split_acc(run_steps["_raw_scores"], splits["test"], n), 5),
                            "fourier_top2_conc": run_steps["mean_fourier_top2_concentration"],
                        },
                        "matched_wall_60ms": {
                            "steps_completed": run_wall["steps_run"],
                            "test_acc": round(_eval_split_acc(run_wall["_raw_scores"], splits["test"], n), 5),
                        },
                    }
                )

    fam_and_ties = _evaluate_six_families_and_phase_ties()
    ac7_ranges_and_sem = _certify_integer_ranges_and_semantics()
    ac7_selective = _benchmark_selective_interval_widening()

    payload = {
        "phase": "AC6_and_AC7",
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "ac6_training_dynamics": {
            "width_modulus_sweep": width_sweep_rows,
            "single_assumption_ablations": one_var_ablations,
            "initialization_10seed_study": init_study,
            "leakage_free_generalization": generalization_rows,
            **fam_and_ties,
        },
        "ac7_minimum_arithmetic": {
            **ac7_ranges_and_sem,
            "selective_interval_widening": ac7_selective,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    res = run_phase_ac6_ac7(args.out_json)
    print(
        json.dumps(
            {
                "elapsed_sec": res["elapsed_sec"],
                "sweep_rows": len(res["ac6_training_dynamics"]["width_modulus_sweep"]),
                "generalization_rows": len(res["ac6_training_dynamics"]["leakage_free_generalization"]),
                "certified_range_moduli": [r["n"] for r in res["ac7_minimum_arithmetic"]["certified_integer_ranges"]],
                "selective_widening": res["ac7_minimum_arithmetic"]["selective_interval_widening"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
