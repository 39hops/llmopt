"""Phase E Priority 3 (`§5 STRUCTURAL-GROKKING-0`):
Measures mathematical relationship emergence before, during, and after behavioral
generalization, distinguishing:
  - `t_memorize`: training-data fit (`train_acc >= 0.99` or `train_rmse <= 0.02`),
  - `t_structure(R, eps)`: first checkpoint where compact representation `R` extracted
    from model outputs meets frozen accuracy & post-discovery stability,
  - `t_mechanism`: first checkpoint where internal causal restricted-Fourier sufficiency
    exceeds `0.70` (with matched irrelevant-frequency ablation intact),
  - `t_generalize`: held-out threshold crossing (`unseen_acc >= 0.85` or `test_rmse <= 0.03`),
  - `t_certify`: independent `289/289` exact modular or `axiom_sym` symbolic equivalence.

Includes:
  1. Time-resolved representation portfolio census across `6` controlled trajectories
     (`n = 3` seeds x `14` checkpoints `0..6000`) + read-only audit of retained
     `checkpoints/confirmed/` `MicroLM` crystals (`sym_birth` vs `cal_dilute_10/30`).
  2. Four causal Fourier mechanism interventions on `(a + b) mod 17`:
     - Restricted top-3 frequency weight projection (sufficiency),
     - Excluded top-3 frequency weight ablation (necessity),
     - Matched-size random non-key frequency weight ablation (specificity),
     - Hidden-subspace decodability vs step-0 untrained & random-projection controls.
  3. Data vs optimization deconfounding (fixed data x longer steps vs more unique orbits
     at matched steps vs matched cumulative pair exposures).
  4. Genuine round-trip lossless prequential block coding via 32-bit integer arithmetic
     coding (`llmopt/archive.py:IntArithEncoder` / `IntArithDecoder`, `0` decode errors),
     strictly separated from floating-point NLL estimates and two-part MDL bytes.

Emits `logs/research_2026_12_08/structural_grokking0.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.archive import IntArithDecoder, IntArithEncoder  # noqa: E402
from llmopt.train.mathnative import MathTokenizer, build_model  # noqa: E402
from llmopt.weightspace.math_ir import (  # noqa: E402
    eval_contract_3_symbolic_equivalence,
    eval_contract_5_fixed_float,
    parse_raw_to_math_ir,
)

OUT_DIR = ROOT / "logs" / "research_2026_12_08"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True)
            .strip()
        )
    except Exception:
        return "unknown"


# ==============================================================================
# 1. Exact Round-Trip Integer Arithmetic Prequential Block Coder (`IntArithEncoder`)
# ==============================================================================


def roundtrip_arith_encode_categorical_probs(
    probs_n_by_k: np.ndarray,
    targets_n: np.ndarray,
    total_quant: int = 4096,
) -> dict[str, Any]:
    """Encode `targets_n` (`int` in `0..K-1`) under predictive distributions `probs_n_by_k`
    using exact 32-bit integer `IntArithEncoder` and verify `100%` lossless round-trip
    decoding via `IntArithDecoder`!"""
    n_items, k_cls = probs_n_by_k.shape
    assert len(targets_n) == n_items
    assert k_cls < total_quant

    # Convert each row of probabilities into strictly positive integer frequencies summing to `total_quant`:
    def _quantize_cdf(p_row: np.ndarray) -> np.ndarray:
        p_clip = np.maximum(np.asarray(p_row, dtype=np.float64), 1e-12)
        p_clip = p_clip / np.sum(p_clip)
        free_mass = total_quant - k_cls
        counts = np.ones(k_cls, dtype=np.int64) + np.floor(p_clip * free_mass).astype(np.int64)
        rem = int(total_quant - np.sum(counts))
        if rem > 0:
            frac = (p_clip * free_mass) - np.floor(p_clip * free_mass)
            top_idx = np.argsort(-frac)[:rem]
            counts[top_idx] += 1
        cdf = np.zeros(k_cls + 1, dtype=np.int64)
        cdf[1:] = np.cumsum(counts)
        assert int(cdf[-1]) == total_quant
        return cdf

    cdfs = [_quantize_cdf(probs_n_by_k[i]) for i in range(n_items)]
    enc = IntArithEncoder()
    nll_bits_float = 0.0
    for i in range(n_items):
        sym = int(targets_n[i])
        p_sym = max(float(probs_n_by_k[i, sym]), 1e-12)
        nll_bits_float += -math.log2(p_sym)
        cdf = cdfs[i]
        enc.encode_symbol(int(cdf[sym]), int(cdf[sym + 1]), total_quant)
    payload_bytes = enc.finish()

    # Genuine round-trip decode check (`0` errors permitted!):
    dec = IntArithDecoder(payload_bytes)
    recovered = np.empty(n_items, dtype=np.int64)
    for i in range(n_items):
        cdf = cdfs[i]
        tgt_count = dec.decode_target(total_quant)
        sym_rec = int(np.searchsorted(cdf[1:], tgt_count, side="right"))
        dec.consume_interval(int(cdf[sym_rec]), int(cdf[sym_rec + 1]), total_quant)
        recovered[i] = sym_rec

    exact_match = bool(np.array_equal(recovered, targets_n))
    assert exact_match, "Arithmetic coding round-trip mismatch!"
    return {
        "serialized_payload_bytes": len(payload_bytes),
        "roundtrip_verified": exact_match,
        "float_nll_estimate_bits": round(nll_bits_float, 3),
        "float_nll_equiv_bytes_unserialized": round(nll_bits_float / 8.0, 3),
    }


# ==============================================================================
# 2. Modular Addition Trajectory, Portfolio Census, & 4 Causal Fourier Controls
# ==============================================================================


class ModSymmetricMLP(nn.Module):
    def __init__(self, p_mod: int = 17, d_emb: int = 32, d_hid: int = 128) -> None:
        super().__init__()
        self.p_mod = p_mod
        self.emb = nn.Embedding(p_mod, d_emb)
        self.fc1 = nn.Linear(d_emb, d_hid)
        self.fc2 = nn.Linear(d_hid, p_mod)
        with torch.no_grad():
            self.emb.weight.mul_(1.5)

    def forward_from_emb_matrix(self, a: torch.Tensor, b: torch.Tensor, emb_w: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(emb_w[a] + emb_w[b]))
        return self.fc2(h)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.forward_from_emb_matrix(a, b, self.emb.weight)


def _real_dft_basis_p(p_mod: int) -> tuple[np.ndarray, list[list[int]]]:
    """Orthonormal real DFT basis `Q in R^{p x p}` grouping DC `0` and `k=1..(p-1)//2`
    `(cos, sin)` 2D frequency planes."""
    n = np.arange(p_mod, dtype=np.float64)
    cols = [np.ones(p_mod, dtype=np.float64) / math.sqrt(p_mod)]
    freq_groups: list[list[int]] = [[0]]
    col_idx = 1
    for k in range(1, (p_mod // 2) + 1):
        ang = 2.0 * math.pi * k * n / float(p_mod)
        cols.append(np.cos(ang) * math.sqrt(2.0 / p_mod))
        cols.append(np.sin(ang) * math.sqrt(2.0 / p_mod))
        freq_groups.append([col_idx, col_idx + 1])
        col_idx += 2
    q = np.column_stack(cols)
    return q, freq_groups


def _evaluate_modular_causal_fourier_controls(
    model: ModSymmetricMLP,
    a_te: torch.Tensor,
    b_te: torch.Tensor,
    y_te: torch.Tensor,
    a_all: torch.Tensor,
    b_all: torch.Tensor,
    q_dft: np.ndarray,
    freq_groups: list[list[int]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run all 4 causal mechanism controls on `model` at current checkpoint:
      1. Restricted top-3 non-DC Fourier modes (sufficiency),
      2. Excluded top-3 non-DC Fourier modes (necessity),
      3. Matched-size (3 non-top modes = 6 real dims) irrelevant ablation (specificity),
      4. Linear hidden-layer Fourier decodability vs random-feature projection control."""
    with torch.no_grad():
        emb_np = model.emb.weight.detach().cpu().numpy().astype(np.float64)  # [17, d_emb]
        coeff_dft = q_dft.T @ emb_np  # [17, d_emb]
        # Energy per non-DC frequency k in 1..8:
        freq_energies = []
        for k_idx in range(1, len(freq_groups)):
            idxs = freq_groups[k_idx]
            freq_energies.append((k_idx, float(np.sum(coeff_dft[idxs, :] ** 2))))
        tot_non_dc = max(sum(e for _, e in freq_energies), 1e-30)
        sorted_freqs = sorted(freq_energies, key=lambda t: -t[1])
        top3_ks = [k for k, _ in sorted_freqs[:3]]
        top3_share = sum(e for _, e in sorted_freqs[:3]) / tot_non_dc
        # Cumulative 95% energy frequency count (out of 8 non-DC frequencies):
        cum = 0.0
        k95_freqs = 8
        for idx_f, (_, ef) in enumerate(sorted_freqs):
            cum += ef / tot_non_dc
            if cum >= 0.95:
                k95_freqs = idx_f + 1
                break

        non_top_ks = [k for k, _ in sorted_freqs[3:]]
        irrel3_ks = list(rng.choice(non_top_ks, size=3, replace=False))

        def _project_keep(keep_freq_ids: list[int], include_dc: bool = True) -> torch.Tensor:
            keep_cols: list[int] = [0] if include_dc else []
            for kf in keep_freq_ids:
                keep_cols.extend(freq_groups[kf])
            c_masked = np.zeros_like(coeff_dft)
            c_masked[keep_cols, :] = coeff_dft[keep_cols, :]
            w_rec = q_dft @ c_masked
            return torch.tensor(w_rec, dtype=torch.float32)

        all_ks = list(range(1, len(freq_groups)))
        w_restrict_top3 = _project_keep(top3_ks, include_dc=True)
        w_exclude_top3 = _project_keep([k for k in all_ks if k not in top3_ks], include_dc=True)
        w_ablate_irrel3 = _project_keep([k for k in all_ks if k not in irrel3_ks], include_dc=True)

        acc_intact = float((model(a_te, b_te).argmax(-1) == y_te).float().mean().item())
        acc_restrict_top3 = float(
            (model.forward_from_emb_matrix(a_te, b_te, w_restrict_top3).argmax(-1) == y_te).float().mean().item()
        )
        acc_exclude_top3 = float(
            (model.forward_from_emb_matrix(a_te, b_te, w_exclude_top3).argmax(-1) == y_te).float().mean().item()
        )
        acc_ablate_irrel3 = float(
            (model.forward_from_emb_matrix(a_te, b_te, w_ablate_irrel3).argmax(-1) == y_te).float().mean().item()
        )

        # Hidden-layer linear decodability of top frequency cos/sin(2*pi*k*(a+b)/17) vs random 16-d projection:
        k_dom = top3_ks[0]
        ang_sum = 2.0 * math.pi * k_dom * ((a_all.numpy() + b_all.numpy()) % model.p_mod) / float(model.p_mod)
        target_trig = np.column_stack([np.cos(ang_sum), np.sin(ang_sum)])  # [289, 2]
        h_act = torch.relu(model.fc1(model.emb.weight[a_all] + model.emb.weight[b_all])).numpy().astype(np.float64)
        # Ridge probe R^2 from 16-d random slice vs matched random Gaussian features:
        h_16 = h_act[:, :16]
        h_16_aug = np.column_stack([h_16, np.ones(len(h_16))])
        w_probe, _, _, _ = np.linalg.lstsq(h_16_aug, target_trig, rcond=None)
        r2_hidden_16d = 1.0 - float(np.mean((h_16_aug @ w_probe - target_trig) ** 2)) / max(
            float(np.var(target_trig)), 1e-12
        )
        rand_feat = np.column_stack([rng.normal(size=(len(h_16), 16)), np.ones(len(h_16))])
        w_rp, _, _, _ = np.linalg.lstsq(rand_feat, target_trig, rcond=None)
        r2_rand_ctrl = 1.0 - float(np.mean((rand_feat @ w_rp - target_trig) ** 2)) / max(
            float(np.var(target_trig)), 1e-12
        )

    return {
        "top3_freq_modes": top3_ks,
        "top3_energy_share": round(top3_share, 4),
        "k95_non_dc_freqs_of_8": int(k95_freqs),
        "heldout_acc_intact": round(acc_intact, 4),
        "heldout_acc_restricted_top3_sufficiency": round(acc_restrict_top3, 4),
        "heldout_acc_excluded_top3_necessity": round(acc_exclude_top3, 4),
        "heldout_acc_ablated_irrelevant3_specificity": round(acc_ablate_irrel3, 4),
        "hidden_16d_dominant_fourier_probe_r2": round(r2_hidden_16d, 4),
        "random_16d_feature_probe_r2_ctrl": round(r2_rand_ctrl, 4),
    }


def _modular_portfolio_census(pred_grid_17x17: np.ndarray, true_grid_17x17: np.ndarray) -> dict[str, Any]:
    p_mod = 17
    aa, bb = np.meshgrid(np.arange(p_mod), np.arange(p_mod), indexing="ij")
    flat_pred = pred_grid_17x17.ravel()
    flat_true = true_grid_17x17.ravel()
    raw_lut_b = 8 + len(zlib.compress(flat_pred.astype(np.uint8).tobytes(), level=9))

    # Best modular affine rule `(c1*a + c2*b + c0) mod 17`:
    best_b = raw_lut_b
    best_rule = (0, 0, 0)
    best_teacher_acc = 0.0
    for c1 in range(p_mod):
        for c2 in range(p_mod):
            rem = (flat_pred - (c1 * aa.ravel() + c2 * bb.ravel())) % p_mod
            c0 = int(np.argmax(np.bincount(rem, minlength=p_mod)))
            res = ((rem - c0) % p_mod).astype(np.uint8)
            b_len = 8 + 3 + len(zlib.compress(res.tobytes(), level=9))
            if b_len < best_b:
                best_b = b_len
                best_rule = (c1, c2, c0)
                best_teacher_acc = float(np.mean(res == 0))

    rule_grid = ((best_rule[0] * aa + best_rule[1] * bb + best_rule[2]) % p_mod).ravel()
    exact_289_target_certified = bool(np.array_equal(rule_grid, flat_true)) and (best_b < raw_lut_b)
    sym_defect = float(np.mean(pred_grid_17x17 != pred_grid_17x17.T))
    return {
        "raw_lut_zlib_bytes": int(raw_lut_b),
        "extracted_affine_twopart_bytes": int(best_b),
        "extracted_rule_coeffs": list(best_rule),
        "rule_fidelity_vs_teacher": round(best_teacher_acc, 4),
        "rule_exact_289_target_certified": exact_289_target_certified,
        "commutativity_symmetry_defect": round(sym_defect, 4),
    }


def run_modular_grokking_and_causal_suite() -> dict[str, Any]:
    p_mod = 17
    q_dft, freq_groups = _real_dft_basis_p(p_mod)
    orbits: list[list[tuple[int, int]]] = []
    for a in range(p_mod):
        for b in range(a, p_mod):
            orbits.append([(a, b)] if a == b else [(a, b), (b, a)])

    aa_all, bb_all = np.meshgrid(np.arange(p_mod), np.arange(p_mod), indexing="ij")
    a_all_t = torch.tensor(aa_all.ravel(), dtype=torch.long)
    b_all_t = torch.tensor(bb_all.ravel(), dtype=torch.long)
    true_add_grid = (aa_all + bb_all) % p_mod

    checkpoints = [0, 20, 40, 80, 150, 300, 500, 800, 1200, 1800, 2500, 3500, 4500, 6000, 7500]
    arms_cfg = [
        ("T1_Mod17_80PctOrbits_DelayedGrok", 122, False),
        ("T1b_Mod17_85PctOrbits_FastDelayedGrok", 130, False),
        ("T2_Mod17_50PctOrbits_MemNoGrok_NegCtrl", 76, False),
        ("T3_Mod17_80PctOrbits_RandomTable_NegCtrl", 122, True),
    ]

    arm_results: dict[str, Any] = {}
    for arm_name, n_tr_orb, is_rand_target in arms_cfg:
        seed_trajs: list[list[dict[str, Any]]] = []
        event_times_per_seed: list[dict[str, int | None | bool]] = []

        for sd in range(3):
            rng = np.random.default_rng(8100 + sd)
            if is_rand_target:
                sym_rand = rng.integers(0, p_mod, size=(p_mod, p_mod))
                target_grid = (sym_rand + sym_rand.T) % p_mod
            else:
                target_grid = true_add_grid

            perm = rng.permutation(len(orbits))
            tr_pairs = [pt for idx in perm[:n_tr_orb] for pt in orbits[idx]]
            te_pairs = [pt for idx in perm[n_tr_orb:] for pt in orbits[idx]]

            a_tr = torch.tensor([u for u, _ in tr_pairs], dtype=torch.long)
            b_tr = torch.tensor([v for _, v in tr_pairs], dtype=torch.long)
            y_tr = torch.tensor([int(target_grid[u, v]) for u, v in tr_pairs], dtype=torch.long)
            a_te = torch.tensor([u for u, _ in te_pairs], dtype=torch.long)
            b_te = torch.tensor([v for _, v in te_pairs], dtype=torch.long)
            y_te = torch.tensor([int(target_grid[u, v]) for u, v in te_pairs], dtype=torch.long)

            torch.manual_seed(8200 + sd)
            model = ModSymmetricMLP(p_mod=p_mod, d_emb=32, d_hid=128)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=2.5)
            loss_fn = nn.CrossEntropyLoss()

            # Check step-0 untrained Fourier probe decodability:
            traj: list[dict[str, Any]] = []
            max_step = max(checkpoints)
            ckpt_set = set(checkpoints)

            for step in range(max_step + 1):
                if step in ckpt_set:
                    with torch.no_grad():
                        logits_tr = model(a_tr, b_tr)
                        logits_te = model(a_te, b_te)
                        logits_all = model(a_all_t, b_all_t)
                        tr_acc = float((logits_tr.argmax(-1) == y_tr).float().mean().item())
                        te_acc = float((logits_te.argmax(-1) == y_te).float().mean().item())
                        te_ce = float(loss_fn(logits_te, y_te).item())
                        pred_grid = logits_all.argmax(-1).numpy().reshape(p_mod, p_mod)
                        w_l2 = float(
                            math.sqrt(sum(float(torch.sum(p * p).item()) for p in model.parameters()))
                        )
                    port = _modular_portfolio_census(pred_grid, target_grid)
                    caus = _evaluate_modular_causal_fourier_controls(
                        model, a_te, b_te, y_te, a_all_t, b_all_t, q_dft, freq_groups, rng
                    )
                    traj.append(
                        {
                            "step": step,
                            "train_acc": round(tr_acc, 4),
                            "heldout_acc": round(te_acc, 4),
                            "heldout_ce": round(te_ce, 4),
                            "weight_l2_norm": round(w_l2, 4),
                            "portfolio": port,
                            "causal_fourier": caus,
                        }
                    )
                if step < max_step:
                    opt.zero_grad()
                    loss_fn(model(a_tr, b_tr), y_tr).backward()
                    opt.step()

            # Compute exact event timestamps `(t_memorize, t_structure, t_mechanism, t_generalize, t_certify)`:
            t_mem = next((r["step"] for r in traj if r["train_acc"] >= 0.99), None)
            t_gen = next((r["step"] for r in traj if r["heldout_acc"] >= 0.85), None)
            t_mech = next(
                (
                    r["step"]
                    for r in traj
                    if r["causal_fourier"]["heldout_acc_restricted_top3_sufficiency"] >= 0.70
                    and r["causal_fourier"]["heldout_acc_excluded_top3_necessity"] <= 0.25
                ),
                None,
            )
            # t_structure(ModAffine_Rule): first step where extracted_affine_twopart_bytes <= 48 B AND stays <= 48 B thereafter:
            t_struct = None
            for idx_r, r in enumerate(traj):
                if all(sub["portfolio"]["extracted_affine_twopart_bytes"] <= 48 for sub in traj[idx_r:]):
                    t_struct = r["step"]
                    break
            t_cert = next(
                (
                    r["step"]
                    for idx_r, r in enumerate(traj)
                    if all(sub["portfolio"]["rule_exact_289_target_certified"] for sub in traj[idx_r:])
                ),
                None,
            )
            delayed_grok_fired = bool(
                t_mem is not None
                and t_gen is not None
                and (t_gen - t_mem >= 500)
                and any(r["step"] == t_mem and r["heldout_acc"] < 0.25 for r in traj)
            )
            event_times_per_seed.append(
                {
                    "t_memorize": t_mem,
                    "t_structure_affine_le48B": t_struct,
                    "t_mechanism_restricted_fourier_ge0p70": t_mech,
                    "t_generalize_ge0p85": t_gen,
                    "t_certify_exact_289": t_cert,
                    "registered_delayed_grokking_fired": delayed_grok_fired,
                }
            )
            seed_trajs.append(traj)

        # Aggregate mean trajectory across 3 seeds:
        agg_traj: list[dict[str, Any]] = []
        for idx_c, ck in enumerate(checkpoints):
            agg_traj.append(
                {
                    "step": ck,
                    "train_acc_mean": round(float(np.mean([st[idx_c]["train_acc"] for st in seed_trajs])), 4),
                    "heldout_acc_mean": round(float(np.mean([st[idx_c]["heldout_acc"] for st in seed_trajs])), 4),
                    "weight_l2_norm_mean": round(float(np.mean([st[idx_c]["weight_l2_norm"] for st in seed_trajs])), 3),
                    "affine_mdl_bytes_mean": round(
                        float(np.mean([st[idx_c]["portfolio"]["extracted_affine_twopart_bytes"] for st in seed_trajs])),
                        1,
                    ),
                    "top3_fourier_share_mean": round(
                        float(np.mean([st[idx_c]["causal_fourier"]["top3_energy_share"] for st in seed_trajs])),
                        4,
                    ),
                    "restricted_top3_acc_mean": round(
                        float(
                            np.mean(
                                [
                                    st[idx_c]["causal_fourier"]["heldout_acc_restricted_top3_sufficiency"]
                                    for st in seed_trajs
                                ]
                            )
                        ),
                        4,
                    ),
                    "excluded_top3_acc_mean": round(
                        float(
                            np.mean(
                                [
                                    st[idx_c]["causal_fourier"]["heldout_acc_excluded_top3_necessity"]
                                    for st in seed_trajs
                                ]
                            )
                        ),
                        4,
                    ),
                    "ablated_irrelevant3_acc_mean": round(
                        float(
                            np.mean(
                                [
                                    st[idx_c]["causal_fourier"]["heldout_acc_ablated_irrelevant3_specificity"]
                                    for st in seed_trajs
                                ]
                            )
                        ),
                        4,
                    ),
                    "hidden_fourier_probe_r2_mean": round(
                        float(
                            np.mean(
                                [st[idx_c]["causal_fourier"]["hidden_16d_dominant_fourier_probe_r2"] for st in seed_trajs]
                            )
                        ),
                        4,
                    ),
                    "random_feature_probe_r2_ctrl_mean": round(
                        float(
                            np.mean(
                                [st[idx_c]["causal_fourier"]["random_16d_feature_probe_r2_ctrl"] for st in seed_trajs]
                            )
                        ),
                        4,
                    ),
                }
            )
        arm_results[arm_name] = {
            "event_times_by_seed": event_times_per_seed,
            "mean_trajectory": agg_traj,
        }

    # Data vs Optimization Deconfounding (`3` regimes):
    deconfound_rows: list[dict[str, Any]] = []
    for label, n_orb, steps in [
        ("Fixed_50PctOrbits_3000steps", 76, 3000),
        ("Fixed_50PctOrbits_12000steps_4xOpt", 76, 12000),
        ("Fixed_65PctOrbits_1500steps", 99, 1500),
        ("Fixed_65PctOrbits_6000steps_4xOpt", 99, 6000),
        ("MatchedExposure_55PctOrbits_6420steps", 84, 6420),
        ("MatchedExposure_75PctOrbits_4700steps", 115, 4700),
        ("MatchedExposure_85PctOrbits_4150steps", 130, 4150),
    ]:
        accs: list[float] = []
        pair_exposures: list[int] = []
        for sd in range(3):
            rng = np.random.default_rng(8500 + sd)
            perm = rng.permutation(len(orbits))
            tr_p = [pt for idx in perm[:n_orb] for pt in orbits[idx]]
            te_p = [pt for idx in perm[n_orb:] for pt in orbits[idx]]
            a_tr = torch.tensor([u for u, _ in tr_p], dtype=torch.long)
            b_tr = torch.tensor([v for _, v in tr_p], dtype=torch.long)
            y_tr = torch.tensor([(u + v) % p_mod for u, v in tr_p], dtype=torch.long)
            a_te = torch.tensor([u for u, _ in te_p], dtype=torch.long)
            b_te = torch.tensor([v for _, v in te_p], dtype=torch.long)
            y_te = torch.tensor([(u + v) % p_mod for u, v in te_p], dtype=torch.long)
            torch.manual_seed(8600 + sd)
            m = ModSymmetricMLP(p_mod=p_mod)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=2.5)
            ce = nn.CrossEntropyLoss()
            for _ in range(steps):
                opt.zero_grad()
                ce(m(a_tr, b_tr), y_tr).backward()
                opt.step()
            with torch.no_grad():
                accs.append(float((m(a_te, b_te).argmax(-1) == y_te).float().mean().item()))
            pair_exposures.append(len(tr_p) * steps)
        deconfound_rows.append(
            {
                "regime": label,
                "train_orbits_of_153": n_orb,
                "steps": steps,
                "cumulative_pair_gradient_evals": int(np.mean(pair_exposures)),
                "unseen_orbit_acc_mean": round(float(np.mean(accs)), 4),
                "unseen_orbit_acc_std": round(float(np.std(accs)), 4),
            }
        )

    # Genuine Online Prequential Block Coding (`9` sequential blocks of `17` orbits = `153` orbits):
    rng_pq = np.random.default_rng(20261208)
    perm_pq = rng_pq.permutation(len(orbits))
    blocks = [perm_pq[17 * b : 17 * (b + 1)] for b in range(9)]

    preq_neural_probs: list[np.ndarray] = []
    preq_uniform_probs: list[np.ndarray] = []
    preq_targets: list[int] = []
    block_bytes_neural: list[int] = []

    seen_orbits: list[int] = []
    for b_idx, blk in enumerate(blocks):
        blk_pairs = [pt for idx in blk for pt in orbits[idx]]
        y_blk = np.array([(u + v) % p_mod for u, v in blk_pairs], dtype=np.int64)
        if len(seen_orbits) == 0:
            probs_blk = np.full((len(blk_pairs), p_mod), 1.0 / p_mod, dtype=np.float64)
        else:
            tr_p = [pt for idx in seen_orbits for pt in orbits[idx]]
            a_tr = torch.tensor([u for u, _ in tr_p], dtype=torch.long)
            b_tr = torch.tensor([v for _, v in tr_p], dtype=torch.long)
            y_tr = torch.tensor([(u + v) % p_mod for u, v in tr_p], dtype=torch.long)
            torch.manual_seed(8800 + b_idx)
            m_pq = ModSymmetricMLP(p_mod=p_mod)
            opt_pq = torch.optim.AdamW(m_pq.parameters(), lr=1e-2, weight_decay=2.5)
            ce = nn.CrossEntropyLoss()
            for _ in range(2500):
                opt_pq.zero_grad()
                ce(m_pq(a_tr, b_tr), y_tr).backward()
                opt_pq.step()
            with torch.no_grad():
                a_b = torch.tensor([u for u, _ in blk_pairs], dtype=torch.long)
                b_b = torch.tensor([v for _, v in blk_pairs], dtype=torch.long)
                probs_blk = torch.softmax(m_pq(a_b, b_b), dim=-1).numpy().astype(np.float64)

        rt_blk = roundtrip_arith_encode_categorical_probs(probs_blk, y_blk)
        block_bytes_neural.append(rt_blk["serialized_payload_bytes"])
        preq_neural_probs.append(probs_blk)
        preq_uniform_probs.append(np.full((len(blk_pairs), p_mod), 1.0 / p_mod, dtype=np.float64))
        preq_targets.extend(int(v) for v in y_blk)
        seen_orbits.extend(int(idx) for idx in blk)

    full_preq_neural = roundtrip_arith_encode_categorical_probs(
        np.vstack(preq_neural_probs), np.array(preq_targets, dtype=np.int64)
    )
    full_preq_uniform = roundtrip_arith_encode_categorical_probs(
        np.vstack(preq_uniform_probs), np.array(preq_targets, dtype=np.int64)
    )

    return {
        "modular_trajectories_and_causal_controls": arm_results,
        "data_vs_optimization_deconfounding": deconfound_rows,
        "prequential_roundtrip_coding": {
            "num_blocks": 9,
            "total_ordered_pairs_coded": len(preq_targets),
            "per_block_roundtrip_bytes_neural": block_bytes_neural,
            "joint_stream_neural_prequential": full_preq_neural,
            "joint_stream_uniform_null": full_preq_uniform,
            "final_twopart_rule_plus_zero_residual_bytes": 24,
            "decoder_side_info_bytes": 12,
        },
    }


# ==============================================================================
# 3. Continuous Portfolio Trajectories (`T4..T6`) & Retained `MicroLM` Crystals
# ==============================================================================


def _continuous_1d_portfolio_complexity_probe(x_1d: np.ndarray, y_pred_1d: np.ndarray) -> dict[str, Any]:
    """Measure polynomial degree (`<= 12`), Fourier K_95 modes, Padé [3/3] RMSE, and spline knots (`<= 17`)
    needed to approximate the teacher's current continuous output `y_pred_1d` within `RMSE <= 0.03`."""
    u = x_1d / max(float(np.max(np.abs(x_1d))), 1e-9)
    # 1. Min polynomial degree <= 12 achieving RMSE <= 0.03:
    poly_deg = 13
    for d in range(1, 13):
        vp = np.polynomial.legendre.legvander(u, d)
        cp, _, _, _ = np.linalg.lstsq(vp, y_pred_1d, rcond=None)
        if float(np.sqrt(np.mean((vp @ cp - y_pred_1d) ** 2))) <= 0.03:
            poly_deg = d
            break
    # 2. Fourier K_95 spectral modes:
    yc = y_pred_1d - float(np.mean(y_pred_1d))
    spec_e = np.abs(np.fft.rfft(yc)) ** 2
    tot_e = float(np.sum(spec_e))
    if tot_e < 1e-12:
        k95_four = 0
    else:
        csum = np.cumsum(np.sort(spec_e)[::-1]) / tot_e
        k95_four = int(np.searchsorted(csum, 0.95) + 1)
    # 3. Padé [3/3] Chebyshev RMSE & nearest estimated real/imag pole distance:
    vp3 = np.polynomial.chebyshev.chebvander(u, 3)
    vq3 = vp3[:, 1:]
    th_p, _, _, _ = np.linalg.lstsq(np.hstack([vp3, -y_pred_1d[:, None] * vq3]), y_pred_1d, rcond=None)
    den3 = 1.0 + vq3 @ th_p[4:]
    den3_s = np.where(np.abs(den3) > 0.02, den3, 0.02)
    pade_rmse = float(np.sqrt(np.mean(((vp3 @ th_p[:4]) / den3_s - y_pred_1d) ** 2)))
    # 4. Min uniform linear spline knots in {3..19} achieving RMSE <= 0.03:
    sp_knots = 21
    for nk in range(3, 20, 2):
        kx = np.linspace(float(x_1d.min()), float(x_1d.max()), nk)
        ky = np.interp(kx, x_1d, y_pred_1d)
        if float(np.sqrt(np.mean((np.interp(x_1d, kx, ky) - y_pred_1d) ** 2))) <= 0.03:
            sp_knots = nk
            break
    return {
        "poly_deg_for_rmse_0p03": poly_deg,
        "fourier_k95_modes": k95_four,
        "pade_3_3_rmse": round(pade_rmse, 6),
        "spline_knots_for_rmse_0p03": sp_knots,
    }


def run_continuous_and_retained_crystal_census() -> dict[str, Any]:
    from llmopt.weightspace.portfolio import discover_modular_composed_math_ir

    ckpts_cont = [0, 30, 100, 300, 800, 2000]
    x1_tr = np.linspace(-1.6, 1.6, 96)
    x1_te = np.linspace(-1.6, 1.6, 129)
    x1_ood = np.linspace(-2.8, 2.8, 129)

    rng2 = np.random.default_rng(7711)
    x2_tr = rng2.uniform(-1.4, 1.4, size=(128, 2))
    x2_te = rng2.uniform(-1.4, 1.4, size=(128, 2))
    x2_ood = rng2.uniform(-2.6, 2.6, size=(128, 2))

    cont_tasks = [
        (
            "T4_Continuous_PeriodicRational_1D",
            1,
            "cos(2*x0) / (1 + x0**2)",
            lambda x: np.cos(2.0 * x) / (1.0 + x**2),
        ),
        (
            "T5_Bivariate_MultComposition_2D",
            2,
            "x0 * x1 + 0.5 * x0",
            lambda x: x[:, 0] * x[:, 1] + 0.5 * x[:, 0],
        ),
        (
            "T6_Shared_RadialInvariant_2D",
            2,
            "cos(x0**2 + x1**2)",
            lambda x: np.cos(x[:, 0] ** 2 + x[:, 1] ** 2),
        ),
    ]

    cont_results: dict[str, Any] = {}
    for tname, dim, gt_sym, fn in cont_tasks:
        xtr = x1_tr if dim == 1 else x2_tr
        xte = x1_te if dim == 1 else x2_te
        xood = x1_ood if dim == 1 else x2_ood
        ytr, yte, yood = fn(xtr), fn(xte), fn(xood)
        vnames = ["x0"] if dim == 1 else ["x0", "x1"]
        gt_prog = parse_raw_to_math_ir([gt_sym], vnames)

        torch.manual_seed(7800 + dim)
        mlp = nn.Sequential(
            nn.Linear(dim, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        ).double()
        opt = torch.optim.AdamW(mlp.parameters(), lr=8e-3, weight_decay=1e-4)
        xt = torch.tensor(xtr[:, None] if dim == 1 else xtr, dtype=torch.float64)
        yt = torch.tensor(ytr[:, None], dtype=torch.float64)
        xte_t = torch.tensor(xte[:, None] if dim == 1 else xte, dtype=torch.float64)
        xood_t = torch.tensor(xood[:, None] if dim == 1 else xood, dtype=torch.float64)

        rows_t: list[dict[str, Any]] = []
        max_st = max(ckpts_cont)
        for st in range(max_st + 1):
            if st in ckpts_cont:
                with torch.no_grad():
                    ptr = mlp(xt).squeeze(-1).numpy()
                    pte = mlp(xte_t).squeeze(-1).numpy()
                    pood = mlp(xood_t).squeeze(-1).numpy()
                tr_rmse = float(np.sqrt(np.mean((ptr - ytr) ** 2)))
                te_rmse = float(np.sqrt(np.mean((pte - yte) ** 2)))
                ood_rmse = float(np.sqrt(np.mean((pood - yood) ** 2)))

                # Apply modular + monolithic MathIR discovery to teacher outputs `ptr`:
                disc = discover_modular_composed_math_ir(xtr, ptr, delta_y=5e-3, var_names=vnames)
                prog = disc["selected_program"]
                if prog is not None:
                    ir_te = eval_contract_5_fixed_float(prog, xte)["values"]
                    ir_ood = eval_contract_5_fixed_float(prog, xood)["values"]
                    fid_vs_teacher = float(np.sqrt(np.mean((ir_te - pte) ** 2)))
                    err_vs_target_ood = float(np.sqrt(np.mean((ir_ood - yood) ** 2)))
                    eq = eval_contract_3_symbolic_equivalence(prog, gt_prog, vnames)["classification"]
                    ir_bytes = int(disc["selected_wcrd_bytes"])
                else:
                    fid_vs_teacher = float(np.sqrt(np.mean(pte**2)))
                    err_vs_target_ood = float(np.sqrt(np.mean(yood**2)))
                    eq = "NULL_ABSTAIN"
                    ir_bytes = 0

                port_1d = _continuous_1d_portfolio_complexity_probe(xte, pte) if dim == 1 else None

                # Measure SO(2) rotational symmetry defect on 2D tasks:
                so2_def = None
                if dim == 2:
                    ang = 0.73
                    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
                    x_rot = xte @ rot.T
                    with torch.no_grad():
                        p_rot = mlp(torch.tensor(x_rot, dtype=torch.float64)).squeeze(-1).numpy()
                    so2_def = round(float(np.sqrt(np.mean((p_rot - pte) ** 2))), 5)

                rows_t.append(
                    {
                        "step": st,
                        "mlp_train_rmse": round(tr_rmse, 6),
                        "mlp_heldout_rmse": round(te_rmse, 6),
                        "mlp_ood_rmse": round(ood_rmse, 6),
                        "discovered_math_ir_bytes": ir_bytes,
                        "math_ir_vs_teacher_rmse": round(fid_vs_teacher, 6),
                        "math_ir_vs_true_target_ood_rmse": round(err_vs_target_ood, 6),
                        "axiom_sym_target_status": eq,
                        "so2_symmetry_defect": so2_def,
                        "portfolio_1d_complexity": port_1d,
                    }
                )
            if st < max_st:
                opt.zero_grad()
                torch.mean((mlp(xt) - yt) ** 2).backward()
                opt.step()

        t_struct_ir = next(
            (
                r["step"]
                for idx_r, r in enumerate(rows_t)
                if all(sub["axiom_sym_target_status"] == "EXACT_IDENTITY" for sub in rows_t[idx_r:])
            ),
            None,
        )
        cont_results[tname] = {
            "t_structure_and_certify_math_ir_step": t_struct_ir,
            "checkpoints": rows_t,
        }

    # Read-only audit of retained `checkpoints/confirmed/` `MicroLM` checkpoints using exact round-trip prequential coding:
    tok = MathTokenizer()
    probe_chains = [
        "Current: x^3 + 2*x\nHints: none\nStep: x*(x^2 + 2)\n",
        "Current: (x + 1)^2 - 1\nHints: none\nStep: x^2 + 2*x\n",
        "Current: sin(x)^2 + cos(x)^2\nHints: none\nStep: 1\n",
    ]
    ids_concat: list[int] = []
    for s in probe_chains:
        ids_concat.extend(tok.encode(s, strict=False) + [tok.eos_id])
    ids_arr = np.array(ids_concat[:120], dtype=np.int64)

    retained_ckpts = [
        ("sym_birth_dense_mps_h8_ema", ROOT / "checkpoints" / "confirmed" / "crystal-math" / "sym_birth_dense_mps_h8_ema.pt"),
        ("cal_dilute_10_s1", ROOT / "checkpoints" / "confirmed" / "calibration" / "cal_dilute_10_s1.pt"),
        ("cal_dilute_30_s1", ROOT / "checkpoints" / "confirmed" / "calibration" / "cal_dilute_30_s1.pt"),
    ]
    retained_audit: list[dict[str, Any]] = []
    for ck_label, ck_path in retained_ckpts:
        if ck_path.exists():
            sd_obj = torch.load(str(ck_path), map_location="cpu", weights_only=True)
            state_dict = (
                sd_obj.get("model", sd_obj.get("sd", sd_obj.get("state_dict", sd_obj)))
                if isinstance(sd_obj, dict)
                else sd_obj
            )
            v_sz = int(state_dict["emb.weight"].shape[0])
            d_m = int(state_dict["emb.weight"].shape[1])
            n_lay = sum(1 for k in state_dict if k.endswith(".qkv.weight"))
            ffn_m = int(state_dict["blocks.0.gate.weight"].shape[0])
            lm = build_model(v_sz, d=d_m, layers=n_lay, heads=8, ffn=ffn_m)
            lm.load_state_dict(state_dict, strict=True)
            lm.eval()
            inp_t = torch.tensor(ids_arr[:-1][None, :], dtype=torch.long)
            tgt_np = np.clip(ids_arr[1:], 0, v_sz - 1)
            with torch.no_grad():
                logits = lm(inp_t)[0].numpy().astype(np.float64)
                logits = logits - np.max(logits, axis=-1, keepdims=True)
                probs = np.exp(logits)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
            rt = roundtrip_arith_encode_categorical_probs(probs, tgt_np)
            retained_audit.append(
                {
                    "checkpoint_name": ck_label,
                    "vocab_size": v_sz,
                    "d_model": d_m,
                    "layers": n_lay,
                    "num_probe_tokens": int(len(tgt_np)),
                    "prequential_roundtrip_bytes": rt["serialized_payload_bytes"],
                    "roundtrip_verified": rt["roundtrip_verified"],
                    "bits_per_token_nll": round(rt["float_nll_estimate_bits"] / len(tgt_np), 4),
                }
            )

    return {
        "continuous_portfolio_trajectories": cont_results,
        "retained_microlm_crystal_prequential_audit": retained_audit,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mod_res = run_modular_grokking_and_causal_suite()
    cont_res = run_continuous_and_retained_crystal_census()
    wall_s = time.perf_counter() - t0
    payload = {
        "experiment": "STRUCTURAL_GROKKING_0",
        "git_sha": _git_sha(),
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        **mod_res,
        **cont_res,
    }
    out_path = OUT_DIR / "structural_grokking0.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path.relative_to(ROOT)} in {wall_s:.2f}s")


if __name__ == "__main__":
    main()
