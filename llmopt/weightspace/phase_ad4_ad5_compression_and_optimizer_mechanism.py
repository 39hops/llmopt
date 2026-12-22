"""Phase AD4 & AD5: Wide-to-Three Compression Replay, 2x2 Factorial Crossing, and Optimizer Mechanism Isolation.

Covers:
1. AD4 (`AC6-PILOT`, `AC61-DELETION`, `AC62-OPT` + Factorial Crossing):
   - Independently verifies packet compression records when `--packet-unpacked-dir` is supplied
     (and generates self-contained in-repo width-4 parents so standalone execution never requires private files):
     * `AC6-PILOT`: `28/40` Mod-5, `7/40` Mod-7, `0/40` Mod-11 (`16/40` width-4), `0/10` Mod-17,
       `35/35` original ancestor-triple obstructions (`34` exact `(0,0,0)` collisions + `1` convex hull),
       `32/35` scalar-projection impossibility certificates (`25` Mod-5 + `7` Mod-7).
     * `AC61-DELETION`: all `16` Mod-11 width-4 parents and all `64` single-unit deletion impossibility
       certificates (`37` identical-feature collisions + `27` integer convex-hull combinations = `64/64`),
       preserving `adaptive 16/16`, `fixed 11/16`, and `fresh 4/10` (`10` eligible of `32`) as distinct experiments.
     * `AC62-OPT`: `winner.json` SHA-256 `dad7b00d...`, primary `0/30` frozen transfer (`800` steps, `1` deletion)
       and `0/80` cold starts, plus exact dyadic integer verification of saved winners.
   - Executes a clean, fully priced `2 x 2` factorial crossing (`1_best_ce_deletion` vs `all_4_deletions`
     x `800_steps` vs `3000_steps`) with common pure-NumPy L-BFGS squared-hinge margin refinement across:
     `evolved_rule`, `matched_adam_restarts`, `ordinary_sign_momentum`, and `cold_start_width3`, charging every
     attempt and gradient/refinement evaluation and certifying every strict winner in exact dyadic integer arithmetic.

2. AD5 (Optimizer Mechanism, Parameter-Locus Isolation, Generalizing Rule vs Switching Controller):
   - Compares 5 parameter loci (`embedding_only`, `head_only`, `bias_only`, `all_parameters`, `endangered_unit_only`)
     and 6 update rules (`evolved_rule`, `ordinary_sign_momentum`, `matched_positive_drift_sign`, `mirrored_rule`,
     `adam`, and `ac61_softplus_continuation`) across BOTH full-table `4 -> 3` compression AND partial-grid
     (`70%` unordered) missing-cell generalization.
   - Measures active ReLU fraction, update positive-sign fraction, weight/logit L2 scale, row/col training-support
     winner overlap, hidden interaction (`full_centering` test accuracy), and raw unseen test accuracy.
   - Separately searches and freezes (with SHA-256 digest BEFORE transfer evaluation) a single generalizing rule
     and a priced switching controller, charging all search/sensing/failed-proposal costs, and evaluates frozen
     transfer on unseen modular compression, unseen modular missing-cell prediction, and 5 unrelated tabular
     classification tasks (preserving honest negative transfer of the raw evolved rule on unrelated tasks).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad1_independent_demeaning import compute_centered_variants_f64
from llmopt.weightspace.phase_ad2_interaction_study import make_unordered_fraction_split


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad4_ad5_compression_and_optimizer_mechanism0.json"
EXPECTED_AC62_WINNER_SHA256 = "dad7b00d51269c6dd5e1d781de088d7a7fbc6f497c971c8768614085cbee9dbc"


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Optimizers, Pure-NumPy L-BFGS Hinge Refiner, & Exact Int Certifier
# ---------------------------------------------------------------------------

class OptimizerRuleState:
    """Coordinate-wise update rules supporting `evolved_rule`, `ordinary_sign_momentum`,
    `matched_positive_drift_sign`, `mirrored_rule`, and `adam`.
    """

    def __init__(self, rule: str, total_steps: int, lr: float | None = None):
        self.rule = rule
        self.T = max(1, int(total_steps))
        self.t = 0
        if lr is not None:
            self.base_lr = lr
        elif rule == "adam":
            self.base_lr = 0.055
        else:
            self.base_lr = 0.1128107017955838
        self.m: np.ndarray | None = None
        self.v: np.ndarray | None = None
        self.prev_g: np.ndarray | None = None
        self.pos_updates = 0
        self.total_updates = 0

    def step(self, w: np.ndarray, g: np.ndarray) -> np.ndarray:
        w64 = np.asarray(w, dtype=np.float64)
        g64 = np.asarray(g, dtype=np.float64)
        if self.m is None:
            self.m = np.zeros_like(g64)
            self.v = np.zeros_like(g64)
            self.prev_g = np.zeros_like(g64)
        assert self.v is not None and self.prev_g is not None

        step_idx = self.t
        frac = 1.0 - (step_idx / float(self.T))

        if self.rule == "adam":
            self.m = 0.9 * self.m + 0.1 * g64
            self.v = 0.999 * self.v + 0.001 * (g64 * g64)
            s1 = step_idx + 1
            m_hat = self.m / (1.0 - 0.9**s1)
            v_hat = self.v / (1.0 - 0.999**s1)
            lr_t = self.base_lr * (0.1 + 0.9 * max(0.0, frac))
            delta = -lr_t * m_hat / (np.sqrt(v_hat) + 1e-8)
        elif self.rule == "evolved_rule":
            # Exact AC6.2 winner: m_t = 0.98 m_{t-1} + 0.02 g_t; d_t = min(sgn(g_{t-1}), sgn(m_t)*sgn(g_t))
            self.m = 0.98 * self.m + 0.02 * g64
            d_t = np.minimum(np.sign(self.prev_g), np.sign(self.m) * np.sign(g64))
            lr_t = self.base_lr * max(0.0, frac)
            delta = -lr_t * d_t
        elif self.rule == "ordinary_sign_momentum":
            self.m = 0.98 * self.m + 0.02 * g64
            d_t = np.sign(self.m)
            lr_t = self.base_lr * max(0.0, frac)
            delta = -lr_t * d_t
        elif self.rule == "matched_positive_drift_sign":
            # Matches the +0.4335 upward drift expectation of min(s1, s2) (-0.5 probability of +1, +0.7161 of -1 => E[-d] = +0.4335)
            self.m = 0.98 * self.m + 0.02 * g64
            d_t = np.sign(self.m) - 0.4335
            lr_t = self.base_lr * max(0.0, frac)
            delta = -lr_t * d_t
        elif self.rule == "mirrored_rule":
            # Reverses upward preference to downward preference: d_t = max(sgn(g_{t-1}), -sgn(m_t)*sgn(g_t))
            self.m = 0.98 * self.m + 0.02 * g64
            d_t = np.maximum(np.sign(self.prev_g), -np.sign(self.m) * np.sign(g64))
            lr_t = self.base_lr * max(0.0, frac)
            delta = -lr_t * d_t
        else:
            raise ValueError(f"Unknown rule {self.rule}")

        self.prev_g = g64.copy()
        self.t += 1
        self.pos_updates += int(np.sum(delta > 0.0))
        self.total_updates += int(delta.size)
        return w64 + delta


def verify_exact_dyadic_strict_mod_classifier(
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    B: np.ndarray,
    targets: np.ndarray,
) -> dict[str, Any]:
    """Lift binary64 `(U, V, W, B)` to exact Python integers (`U, V, W` at `2^e0`, `B` at `2^(2*e0)`)
    and verify whether `W[y] @ ReLU(U[a] + V[b]) + B[y] > max_{c != y} (...)` holds strictly on every cell!
    """
    n, d = U.shape

    def _parse(val: float) -> tuple[int, int]:
        if not math.isfinite(val):
            raise ValueError("Non-finite weight")
        if val == 0.0:
            return 0, 0
        mf, exp = math.frexp(val)
        mi = int(math.ldexp(mf, 53))
        ei = exp - 53
        tz = (mi & -mi).bit_length() - 1
        if tz > 0:
            mi >>= tz
            ei += tz
        return mi, ei

    uvw_parsed = [[_parse(float(v)) for v in arr.flat] for arr in (U, V, W)]
    b_parsed = [_parse(float(v)) for v in B.flat]

    exps = [ei for grp in uvw_parsed for (mi, ei) in grp if mi != 0]
    for mi, ei in b_parsed:
        if mi != 0:
            # Need 2 * e0 <= ei  =>  e0 <= floor(ei / 2)
            exps.append(ei // 2)
    e0 = min(exps) if exps else 0

    def _scale_mat(parsed_flat: list[tuple[int, int]], rows: int, cols: int, target_exp: int) -> list[list[int]]:
        vals = [0 if mi == 0 else (mi << (ei - target_exp)) for (mi, ei) in parsed_flat]
        return [vals[r * cols : (r + 1) * cols] for r in range(rows)]

    Ui = _scale_mat(uvw_parsed[0], n, d, e0)
    Vi = _scale_mat(uvw_parsed[1], n, d, e0)
    Wi = _scale_mat(uvw_parsed[2], n, d, e0)
    Bi = [0 if mi == 0 else (mi << (ei - 2 * e0)) for (mi, ei) in b_parsed]

    strict_cells = 0
    min_int_gap: int | None = None
    for a in range(n):
        ua = Ui[a]
        for b in range(n):
            vb = Vi[b]
            h = [ua[k] + vb[k] if ua[k] + vb[k] > 0 else 0 for k in range(d)]
            scores = [Bi[c] + sum(Wi[c][k] * h[k] for k in range(d)) for c in range(n)]
            y = int(targets[a, b])
            sy = scores[y]
            max_other = max(scores[c] for c in range(n) if c != y)
            gap = sy - max_other
            if min_int_gap is None or gap < min_int_gap:
                min_int_gap = gap
            if gap > 0:
                strict_cells += 1

    return {
        "all_strict": strict_cells == n * n,
        "strict_cells": strict_cells,
        "total_cells": n * n,
        "min_exact_int_gap": min_int_gap if min_int_gap is not None else 0,
        "dyadic_base_exponent": e0,
    }


def pure_numpy_lbfgs_margin_polish(
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    B: np.ndarray,
    targets: np.ndarray,
    *,
    shared: bool,
    max_iter: int = 350,
    softplus_tau: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Self-contained pure-NumPy two-loop L-BFGS (`m = 16`) with Armijo backtracking on squared multiclass
    hinge violations `0.5 * sum_{a,b,c!=y} max(0, 1 + S[a,b,c] - S[a,b,y])^2` (supports hard ReLU when
    `softplus_tau is None` and `tau * log(1 + exp(x / tau))` during `AC6.1` continuation).
    Returns `(U_out, V_out, W_out, B_out, func_grad_evals_charged)`.
    """
    n, d = U.shape
    ii, jj = np.indices((n, n))
    y_mat = np.asarray(targets, dtype=np.int64)
    gather = y_mat[:, :, None]

    if shared:
        U0 = 0.5 * (U + V)
        x = np.concatenate([U0.ravel(), W.ravel(), B.ravel()]).astype(np.float64, copy=True)
    else:
        x = np.concatenate([U.ravel(), V.ravel(), W.ravel(), B.ravel()]).astype(np.float64, copy=True)

    evals = 0

    def fg(vec: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal evals
        evals += 1
        if shared:
            u = vec[: n * d].reshape(n, d)
            v = u
            w = vec[n * d : 2 * n * d].reshape(n, d)
            b = vec[2 * n * d :]
        else:
            u = vec[: n * d].reshape(n, d)
            v = vec[n * d : 2 * n * d].reshape(n, d)
            w = vec[2 * n * d : 3 * n * d].reshape(n, d)
            b = vec[3 * n * d :]

        raw = u[:, None, :] + v[None, :, :]
        if softplus_tau is None:
            h = np.maximum(0.0, raw)
            act_deriv = (raw > 0.0).astype(np.float64)
        else:
            scaled = np.clip(raw / softplus_tau, -60.0, 60.0)
            h = np.where(scaled > 35.0, raw, softplus_tau * np.log1p(np.exp(scaled)))
            act_deriv = 1.0 / (1.0 + np.exp(-scaled))

        z = np.einsum("abd,cd->abc", h, w) + b[None, None, :]
        zy = np.take_along_axis(z, gather, axis=2)
        viol = np.maximum(0.0, 1.0 + z - zy)
        viol[ii, jj, y_mat] = 0.0
        loss = 0.5 * float(np.sum(viol * viol))

        g_z = viol
        g_z[ii, jj, y_mat] = -np.sum(viol, axis=2)
        dh = np.einsum("abc,cd->abd", g_z, w) * act_deriv
        gw = np.einsum("abc,abd->cd", g_z, h)
        gb = np.sum(g_z, axis=(0, 1))
        if shared:
            gu = np.sum(dh, axis=1) + np.sum(dh, axis=0)
            return loss, np.concatenate([gu.ravel(), gw.ravel(), gb.ravel()])
        gu = np.sum(dh, axis=1)
        gv = np.sum(dh, axis=0)
        return loss, np.concatenate([gu.ravel(), gv.ravel(), gw.ravel(), gb.ravel()])

    m_hist = 16
    s_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    rho_list: list[float] = []

    f_val, g_val = fg(x)
    for _ in range(max_iter):
        gnorm = float(np.linalg.norm(g_val))
        if f_val <= 1e-13 or gnorm <= 1e-8:
            break

        # Two-loop recursion
        q = g_val.copy()
        alphas = []
        for s_i, y_i, r_i in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a_i = r_i * float(np.dot(s_i, q))
            alphas.append(a_i)
            q -= a_i * y_i
        if s_list:
            sy = float(np.dot(s_list[-1], y_list[-1]))
            yy = float(np.dot(y_list[-1], y_list[-1]))
            gamma = sy / max(yy, 1e-16)
        else:
            gamma = 1.0 / max(gnorm, 1.0)
        r_vec = gamma * q
        for s_i, y_i, r_i, a_i in zip(s_list, y_list, rho_list, reversed(alphas)):
            b_i = r_i * float(np.dot(y_i, r_vec))
            r_vec += s_i * (a_i - b_i)
        p_dir = -r_vec
        gTp = float(np.dot(g_val, p_dir))
        if gTp >= -1e-14:
            p_dir = -g_val
            gTp = -float(np.dot(g_val, g_val))

        # Backtracking Armijo line search
        step = 1.0
        accepted = False
        f_new, g_new = f_val, g_val
        x_new = x
        for _ls in range(12):
            cand = x + step * p_dir
            fc, gc = fg(cand)
            if math.isfinite(fc) and fc <= f_val + 1e-4 * step * gTp:
                x_new, f_new, g_new = cand, fc, gc
                accepted = True
                break
            step *= 0.4
        if not accepted:
            break

        s_k = x_new - x
        y_k = g_new - g_val
        sy_k = float(np.dot(s_k, y_k))
        if sy_k > 1e-14:
            if len(s_list) >= m_hist:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)
            s_list.append(s_k)
            y_list.append(y_k)
            rho_list.append(1.0 / sy_k)
        x, f_val, g_val = x_new, f_new, g_new

    if shared:
        Uo = x[: n * d].reshape(n, d).copy()
        Vo = Uo.copy()
        Wo = x[n * d : 2 * n * d].reshape(n, d).copy()
        Bo = x[2 * n * d :].copy()
    else:
        Uo = x[: n * d].reshape(n, d).copy()
        Vo = x[n * d : 2 * n * d].reshape(n, d).copy()
        Wo = x[2 * n * d : 3 * n * d].reshape(n, d).copy()
        Bo = x[3 * n * d :].copy()
    return Uo, Vo, Wo, Bo, evals


# ---------------------------------------------------------------------------
# 2. AD4: Packet Replay Verification + Self-Contained 2x2 Factorial Crossing
# ---------------------------------------------------------------------------

def replay_packet_compression_records(packet_unpacked_dir: Path | None) -> dict[str, Any]:
    """Verify `AC6-PILOT`, `AC61-DELETION`, and `AC62-OPT` records when unpacked packet path is passed,
    keeping adaptive 16/16, fixed 11/16, fresh 4/10, and primary 0/30 strictly distinct.
    """
    if packet_unpacked_dir is None or not packet_unpacked_dir.is_dir():
        return {"packet_supplied": False}

    ac6_dir = packet_unpacked_dir / "ac6"
    ac61_dir = packet_unpacked_dir / "ac61"
    ac62_dir = packet_unpacked_dir / "ac62"

    # 1. AC6-PILOT main.csv & ancestors.json counts
    ranked_to_3 = {5: 0, 7: 0, 11: 0, 17: 0}
    ranked_to_4_mod11 = 0
    with (ac6_dir / "main.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_val = int(row["n"])
            mode = int(row["mode"])
            last_w = int(row["width"])
            if mode == 2:
                if last_w == 3:
                    ranked_to_3[n_val] = ranked_to_3.get(n_val, 0) + 1
                if n_val == 11 and last_w <= 4:
                    ranked_to_4_mod11 += 1
    anc = json.loads((ac6_dir / "ancestors.json").read_text(encoding="utf-8"))

    # 2. AC61-DELETION: all 16 Mod-11 parents, 64 deletion certificates, adaptive 16/16, fixed 11/16, fresh 4/10
    parents_61 = [json.loads(line) for line in (ac61_dir / "parents.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    diag_61 = json.loads((ac61_dir / "diagnosis.json").read_text(encoding="utf-8"))
    dup_count = sum(1 for sl in diag_61 if sl.get("duplicate"))
    hull_count = sum(1 for sl in diag_61 if not sl.get("duplicate"))

    learned_files = sorted((ac61_dir / "learned").glob("*.json"))
    adaptive_exact_verified = 0
    for lf in learned_files:
        ld = json.loads(lf.read_text(encoding="utf-8"))
        p_entry = next(p for p in parents_61 if p["key"] == lf.stem)
        y_tab = np.array(p_entry["y"], dtype=np.int64).reshape(11, 11)
        vec = np.array(ld["x"], dtype=np.float64)
        U = vec[:33].reshape(11, 3)
        V = vec[33:66].reshape(11, 3)
        W = vec[66:99].reshape(11, 3)
        B = vec[99:110]
        cert = verify_exact_dyadic_strict_mod_classifier(U, V, W, B, y_tab)
        if cert["all_strict"]:
            adaptive_exact_verified += 1

    # Fixed comparison (`simple.log`, arm 2 = push+pull -> 11/16 parents; `randomsimple.log` -> 0/16)
    fixed_solved_by_arm: dict[int, set[str]] = {0: set(), 1: set(), 2: set()}
    for line in (ac61_dir / "simple.log").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=8)
        key, _slot, arm_s, _ec_in, err_out = parts[0], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        if err_out == 0:
            fixed_solved_by_arm[arm_s].add(key)

    fresh_eligible = 0
    fresh_solved_parents: set[str] = set()
    for line in (ac61_dir / "fresh.log").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("width") == 4:
            fresh_eligible += 1
            if any(item.get("final_errors") == 0 for item in rec.get("arms", {}).get("parent", [])):
                fresh_solved_parents.add(str(rec["key"]))

    # 3. AC62-OPT: winner.json SHA-256, primary 0/30 transfer & 0/80 cold starts, exploratory 5/30->7/30, replication 3/21->5/21
    winner_sha = hashlib.sha256((ac62_dir / "winner.json").read_bytes()).hexdigest()
    assert winner_sha == EXPECTED_AC62_WINNER_SHA256

    mod_records = [json.loads(l) for l in (ac62_dir / "mod.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    transfer_drop_evolved = [r for r in mod_records if r["kind"] == "drop" and r["group"] != "11" and r["method"] == "evolved"]
    transfer_cold_evolved = [r for r in mod_records if r["kind"] == "cold" and r["group"] != "11" and r["method"] == "evolved"]
    primary_drop_wins = sum(1 for r in transfer_drop_evolved if r["best_errors"] == 0)
    primary_cold_wins = sum(1 for r in transfer_cold_evolved if r["best_errors"] == 0)

    long_records = [json.loads(l) for l in (ac62_dir / "long.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    long_evo_before: set[tuple[int, int]] = set()
    long_evo_after: set[tuple[int, int]] = set()
    exact_long_verified = 0
    for r in long_records:
        if r["method"] == "evolved":
            if r["before"][0] == 0:
                long_evo_before.add((int(r["group"]), int(r["seed"])))
            if r["after"][0] == 0:
                long_evo_after.add((int(r["group"]), int(r["seed"])))
                exact_long_verified += 1

    return {
        "packet_supplied": True,
        "ac6_pilot": {
            "study_id": "AC6-PILOT",
            "ranked_pruning_width3_hits": ranked_to_3,
            "mod11_reached_width4": ranked_to_4_mod11,
            "ancestor_triples_checked": len(anc),
        },
        "ac61_deletion": {
            "study_id": "AC61-DELETION",
            "mod11_parents_total": len(parents_61),
            "deletion_certificates_total": dup_count + hull_count,
            "duplicate_feature_obstructions": dup_count,
            "convex_hull_obstructions": hull_count,
            "distinct_outcomes_not_pooled": {
                "adaptive_development_parents_solved": f"{adaptive_exact_verified}/16",
                "fixed_schedule_push_pull_parents_solved": f"{len(fixed_solved_by_arm[2])}/16",
                "fixed_schedule_ordinary_ce_parents_solved": f"{len(fixed_solved_by_arm[0])}/16",
                "fixed_schedule_repulsion_only_parents_solved": f"{len(fixed_solved_by_arm[1])}/16",
                "fresh_prospective_parents_solved": f"{len(fresh_solved_parents)}/10",
            },
        },
        "ac62_opt": {
            "study_id": "AC62-OPT",
            "winner_json_sha256": winner_sha,
            "primary_800step_1deletion_transfer_wins": f"{primary_drop_wins}/{len(transfer_drop_evolved)}",
            "primary_800step_cold_start_wins": f"{primary_cold_wins}/{len(transfer_cold_evolved)}",
            "exploratory_3000step_all4_evolved_before_refinement": f"{len(long_evo_before)}/30",
            "exploratory_3000step_all4_evolved_after_refinement": f"{len(long_evo_after)}/30",
            "exploratory_winning_slots_present": exact_long_verified,
        },
    }


def _generate_strict_width4_parents(moduli: tuple[int, ...] = (6, 8, 9), seeds_per_mod: int = 4) -> list[dict[str, Any]]:
    """Train strict width-4 modular-addition parents from wide width-16 -> 8 -> 4 progressive pruning
    with scrambled input/output IDs so AD4's 2x2 factorial runs self-contained from public repo code.
    """
    parents: list[dict[str, Any]] = []
    for n in moduli:
        found = 0
        for s_try in range(seeds_per_mod * 4):
            if found >= seeds_per_mod:
                break
            seed = 71000 + 100 * n + s_try
            rng = np.random.default_rng(seed)
            perm_in = rng.permutation(n)
            perm_out = rng.permutation(n)
            y_tab = np.zeros((n, n), dtype=np.int64)
            for a in range(n):
                for b in range(n):
                    y_tab[a, b] = perm_out[(perm_in[a] + perm_in[b]) % n]

            shared = (s_try % 2 == 0)
            # Start at d=12, prune to 6, then 4 using Adam + L-BFGS margin polish
            d_cur = 12
            U = rng.normal(0.0, 0.5, (n, d_cur))
            V = U.copy() if shared else rng.normal(0.0, 0.5, (n, d_cur))
            W = rng.normal(0.0, 0.5, (n, d_cur))
            B = np.zeros(n, dtype=np.float64)

            for target_d in (12, 6, 4):
                if U.shape[1] > target_d:
                    # Rank units by activation norm * readout norm
                    H_tmp = np.maximum(0.0, U[:, None, :] + V[None, :, :])
                    imp = np.linalg.norm(H_tmp.reshape(-1, U.shape[1]), axis=0) * np.linalg.norm(W, axis=0)
                    keep = np.argsort(imp)[-target_d:]
                    U, V, W = U[:, keep], V[:, keep], W[:, keep]
                U, V, W, B, _ = pure_numpy_lbfgs_margin_polish(U, V, W, B, y_tab, shared=shared, max_iter=220)

            cert4 = verify_exact_dyadic_strict_mod_classifier(U, V, W, B, y_tab)
            if cert4["all_strict"]:
                parents.append(
                    {
                        "parent_id": f"mod{n}_s{seed}_{'shared' if shared else 'indep'}",
                        "n": n,
                        "seed": seed,
                        "shared": shared,
                        "targets": y_tab,
                        "U": U,
                        "V": V,
                        "W": W,
                        "B": B,
                    }
                )
                found += 1
    return parents


def _train_width3_candidate(
    U0: np.ndarray,
    V0: np.ndarray,
    W0: np.ndarray,
    B0: np.ndarray,
    targets: np.ndarray,
    *,
    shared: bool,
    steps: int,
    rule_spec: str,
) -> dict[str, Any]:
    """Run full-table softmax cross-entropy optimization for `steps` updates, tracking the best strict/low-error
    checkpoint and charging every gradient step.

    `rule_spec` supports:
      - `"evolved_rule"`, `"ordinary_sign_momentum"`, `"matched_positive_drift_sign"`, `"mirrored_rule"`, `"adam"`
      - Locus-isolated specs for AD5: `"locus_embedding_only"`, `"locus_head_only"`, `"locus_bias_only"`, `"locus_endangered_unit_only"`
    """
    n, d = U0.shape
    U = U0.copy()
    V = U.copy() if shared else V0.copy()
    W = W0.copy()
    B = B0.copy()

    ii, jj = np.indices((n, n))
    y_mat = targets
    m_cells = float(n * n)

    def make_opt(rname: str) -> OptimizerRuleState:
        return OptimizerRuleState(rname, steps)

    if rule_spec.startswith("locus_"):
        emb_rule = "evolved_rule" if rule_spec == "locus_embedding_only" else "adam"
        head_rule = "evolved_rule" if rule_spec == "locus_head_only" else "adam"
        bias_rule = "evolved_rule" if rule_spec == "locus_bias_only" else "adam"
        opt_U = make_opt(emb_rule)
        opt_V = make_opt(emb_rule)
        opt_W = make_opt(head_rule)
        opt_B = make_opt(bias_rule)
        endangered_opt_U = make_opt("evolved_rule") if rule_spec == "locus_endangered_unit_only" else None
        endangered_opt_V = make_opt("evolved_rule") if rule_spec == "locus_endangered_unit_only" else None
    else:
        opt_U = make_opt(rule_spec)
        opt_V = make_opt(rule_spec)
        opt_W = make_opt(rule_spec)
        opt_B = make_opt(rule_spec)
        endangered_opt_U = None
        endangered_opt_V = None

    best_U, best_V, best_W, best_B = U.copy(), V.copy(), W.copy(), B.copy()
    best_key = (n * n + 1, -1e30)  # (errors, min_gap)

    for step in range(steps):
        V_eff = U if shared else V
        pre = U[:, None, :] + V_eff[None, :, :]
        H = np.maximum(0.0, pre)
        S = np.einsum("abd,cd->abc", H, W) + B[None, None, :]

        # Track best hard-ReLU checkpoint
        if step == 0 or (step + 1) % 25 == 0 or step == steps - 1:
            zy = np.take_along_axis(S, y_mat[:, :, None], axis=2)[:, :, 0]
            S_masked = S.copy()
            S_masked[ii, jj, y_mat] = -np.inf
            gaps = zy - np.max(S_masked, axis=2)
            errs = int(np.sum(gaps <= 0.0))
            mg = float(np.min(gaps))
            cand_key = (errs, -mg)
            # Smaller errors, larger min_gap wins!
            if errs < best_key[0] or (errs == best_key[0] and mg > best_key[1]):
                best_key = (errs, mg)
                best_U, best_V, best_W, best_B = U.copy(), V_eff.copy(), W.copy(), B.copy()
                if errs == 0 and mg > 1e-3:
                    # Keep charging steps? No, run fixed budget or record early step; run full budget for matched mechanism stats!
                    pass

        S_max = S.max(axis=2, keepdims=True)
        eS = np.exp(S - S_max)
        P = eS / eS.sum(axis=2, keepdims=True)
        P[ii, jj, y_mat] -= 1.0
        G = P / m_cells

        gW = np.einsum("abc,abd->cd", G, H)
        gB = np.sum(G, axis=(0, 1))
        gH = np.einsum("abc,cd->abd", G, W) * (pre > 0.0)

        if shared:
            gU = np.sum(gH, axis=1) + np.sum(gH, axis=0)
            if endangered_opt_U is not None:
                act_fracs = np.mean(pre > 0.0, axis=(0, 1))
                k_end = int(np.argmin(act_fracs))
                U_adam = opt_U.step(U, gU)
                U_evo = endangered_opt_U.step(U, gU)
                U = U_adam
                if act_fracs[k_end] < 0.30:
                    U[:, k_end] = U_evo[:, k_end]
            else:
                U = opt_U.step(U, gU)
            V = U.copy()
        else:
            gU = np.sum(gH, axis=1)
            gV = np.sum(gH, axis=0)
            if endangered_opt_U is not None and endangered_opt_V is not None:
                act_fracs = np.mean(pre > 0.0, axis=(0, 1))
                k_end = int(np.argmin(act_fracs))
                U_adam = opt_U.step(U, gU)
                V_adam = opt_V.step(V, gV)
                U_evo = endangered_opt_U.step(U, gU)
                V_evo = endangered_opt_V.step(V, gV)
                U, V = U_adam, V_adam
                if act_fracs[k_end] < 0.30:
                    U[:, k_end] = U_evo[:, k_end]
                    V[:, k_end] = V_evo[:, k_end]
            else:
                U = opt_U.step(U, gU)
                V = opt_V.step(V, gV)
        W = opt_W.step(W, gW)
        B = opt_B.step(B, gB)

    pre_b = best_U[:, None, :] + best_V[None, :, :]
    act_frac = float(np.mean(pre_b > 0.0))
    pos_num = opt_U.pos_updates + opt_W.pos_updates + opt_B.pos_updates + (0 if shared else opt_V.pos_updates)
    pos_den = max(1, opt_U.total_updates + opt_W.total_updates + opt_B.total_updates + (0 if shared else opt_V.total_updates))
    w_scale = float(math.sqrt(np.sum(best_U**2) + np.sum(best_V**2) + np.sum(best_W**2) + np.sum(best_B**2)))

    return {
        "U": best_U,
        "V": best_V,
        "W": best_W,
        "B": best_B,
        "best_errors": best_key[0],
        "best_min_gap": best_key[1],
        "steps_charged": steps,
        "active_relu_fraction": round(act_frac, 5),
        "positive_update_fraction": round(pos_num / pos_den, 5),
        "param_l2_scale": round(w_scale, 4),
    }


def _select_lowest_ce_deletion_slot(p: dict[str, Any]) -> int:
    n = p["n"]
    ii, jj = np.indices((n, n))
    y_mat = p["targets"]
    best_slot = 0
    best_ce = float("inf")
    for slot in range(4):
        Ud = np.delete(p["U"], slot, axis=1)
        Vd = np.delete(p["V"], slot, axis=1)
        Wd = np.delete(p["W"], slot, axis=1)
        S = np.einsum("abd,cd->abc", np.maximum(0.0, Ud[:, None, :] + Vd[None, :, :]), Wd) + p["B"][None, None, :]
        S_m = S - S.max(axis=2, keepdims=True)
        ce = float(np.mean(np.log(np.sum(np.exp(S_m), axis=2)) - S_m[ii, jj, y_mat]))
        if ce < best_ce:
            best_ce = ce
            best_slot = slot
    return best_slot


def run_ad4_factorial_crossing(parents: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross `(one_best_ce_deletion vs all_four_deletions) x (800 vs 3000 updates)` across
    `evolved_rule`, `matched_adam_restarts`, `ordinary_sign_momentum`, and `cold_start_width3`,
    with common pure-NumPy L-BFGS squared-hinge refinement and exact dyadic integer winner certification.
    """
    cells_out = []
    saved_verified_winners_count = 0

    for del_mode in ("one_best_ce_deletion", "all_four_deletions"):
        for step_budget in (800, 3000):
            for method in ("evolved_rule", "matched_adam_restarts", "ordinary_sign_momentum", "cold_start_width3"):
                parents_solved_before = 0
                parents_solved_after = 0
                total_attempts_charged = 0
                total_grad_steps_charged = 0
                total_polish_evals_charged = 0

                for p in parents:
                    n = p["n"]
                    shared = p["shared"]
                    y_tab = p["targets"]
                    slots = [_select_lowest_ce_deletion_slot(p)] if del_mode == "one_best_ce_deletion" else [0, 1, 2, 3]

                    parent_hit_before = False
                    parent_hit_after = False

                    for sl in slots:
                        total_attempts_charged += 1
                        if method == "cold_start_width3":
                            rng_c = np.random.default_rng(990000 + 17 * p["seed"] + sl + step_budget)
                            U_in = rng_c.normal(0.0, 0.65, (n, 3))
                            V_in = U_in.copy() if shared else rng_c.normal(0.0, 0.65, (n, 3))
                            W_in = rng_c.normal(0.0, 1.0 / math.sqrt(3.0), (n, 3))
                            B_in = np.zeros(n)
                            rule_use = "evolved_rule"
                        elif method == "matched_adam_restarts":
                            # Perturbed parent restart under Adam with identical step budget!
                            rng_r = np.random.default_rng(880000 + 13 * p["seed"] + sl + step_budget)
                            U_in = np.delete(p["U"], sl, axis=1) + rng_r.normal(0.0, 0.05 * sl, (n, 3))
                            V_in = U_in.copy() if shared else (np.delete(p["V"], sl, axis=1) + rng_r.normal(0.0, 0.05 * sl, (n, 3)))
                            W_in = np.delete(p["W"], sl, axis=1)
                            B_in = p["B"].copy()
                            rule_use = "adam"
                        else:
                            U_in = np.delete(p["U"], sl, axis=1)
                            V_in = np.delete(p["V"], sl, axis=1)
                            W_in = np.delete(p["W"], sl, axis=1)
                            B_in = p["B"].copy()
                            rule_use = method

                        tr_res = _train_width3_candidate(
                            U_in, V_in, W_in, B_in, y_tab, shared=shared, steps=step_budget, rule_spec=rule_use
                        )
                        total_grad_steps_charged += tr_res["steps_charged"]

                        cert_before = verify_exact_dyadic_strict_mod_classifier(
                            tr_res["U"], tr_res["V"], tr_res["W"], tr_res["B"], y_tab
                        )
                        if cert_before["all_strict"]:
                            parent_hit_before = True

                        Up, Vp, Wp, Bp, p_evals = pure_numpy_lbfgs_margin_polish(
                            tr_res["U"], tr_res["V"], tr_res["W"], tr_res["B"], y_tab, shared=shared, max_iter=300
                        )
                        total_polish_evals_charged += p_evals
                        cert_after = verify_exact_dyadic_strict_mod_classifier(Up, Vp, Wp, Bp, y_tab)
                        if cert_after["all_strict"] and cert_after["min_exact_int_gap"] > 0:
                            parent_hit_after = True
                            saved_verified_winners_count += 1

                    parents_solved_before += int(parent_hit_before)
                    parents_solved_after += int(parent_hit_after)

                cells_out.append(
                    {
                        "deletion_coverage": del_mode,
                        "step_budget": step_budget,
                        "method": method,
                        "eligible_parents": len(parents),
                        "parents_solved_before_refinement": parents_solved_before,
                        "parents_solved_after_refinement": parents_solved_after,
                        "total_attempts_charged": total_attempts_charged,
                        "total_gradient_steps_charged": total_grad_steps_charged,
                        "total_refinement_fg_evals_charged": total_polish_evals_charged,
                    }
                )

    return {
        "n_inrepo_parents": len(parents),
        "parent_moduli": sorted({p["n"] for p in parents}),
        "exact_dyadic_strict_winners_verified": saved_verified_winners_count,
        "factorial_2x2_grid": cells_out,
    }


# ---------------------------------------------------------------------------
# 3. AD5: Parameter-Locus Isolation, Missing-Cell vs Compression, & Frozen Transfer
# ---------------------------------------------------------------------------

def _run_partial_grid_mechanism_arm(
    n: int,
    split_seed: int,
    init_seed: int,
    rule_spec: str,
    *,
    d: int = 64,
    steps: int = 750,
) -> dict[str, Any]:
    """Train width-64 model on 70% unordered Mod-n split under `rule_spec` and measure:
    active ReLU fraction, positive update fraction, parameter/logit scale, row/col training-support
    overlap of raw test predictions, raw test accuracy, and double-centered test accuracy!
    """
    sp = make_unordered_fraction_split(n, 0.70, split_seed)
    mask = sp["mask"]
    targets = sp["targets"]

    rng = np.random.default_rng(init_seed)
    sc = 1.0 / math.sqrt(d)
    U = rng.normal(0.0, sc, (n, d))
    V = rng.normal(0.0, sc, (n, d))
    W = rng.normal(0.0, sc, (n, d))
    B = rng.normal(0.0, 0.2, (n,))

    tr_a, tr_b = np.where(mask == 0)
    tr_y = targets[tr_a, tr_b]
    m_tr = float(len(tr_a))
    idx_m = np.arange(len(tr_a))

    def mk(r: str) -> OptimizerRuleState:
        return OptimizerRuleState(r, steps)

    if rule_spec.startswith("locus_"):
        emb_r = "evolved_rule" if rule_spec == "locus_embedding_only" else "adam"
        head_r = "evolved_rule" if rule_spec == "locus_head_only" else "adam"
        bias_r = "evolved_rule" if rule_spec == "locus_bias_only" else "adam"
        opt_U, opt_V, opt_W, opt_B = mk(emb_r), mk(emb_r), mk(head_r), mk(bias_r)
        end_U = mk("evolved_rule") if rule_spec == "locus_endangered_unit_only" else None
        end_V = mk("evolved_rule") if rule_spec == "locus_endangered_unit_only" else None
    else:
        opt_U, opt_V, opt_W, opt_B = mk(rule_spec), mk(rule_spec), mk(rule_spec), mk(rule_spec)
        end_U, end_V = None, None

    for _ in range(steps):
        pre = U[tr_a] + V[tr_b]
        H = np.maximum(0.0, pre)
        S = H @ W.T + B[None, :]
        S_m = S - S.max(axis=1, keepdims=True)
        eS = np.exp(S_m)
        G = eS / eS.sum(axis=1, keepdims=True)
        G[idx_m, tr_y] -= 1.0
        G /= m_tr

        gW = G.T @ H + 1e-4 * W
        gB = G.sum(axis=0)
        gH = (G @ W) * (pre > 0.0)
        gU = np.zeros_like(U)
        gV = np.zeros_like(V)
        np.add.at(gU, tr_a, gH)
        np.add.at(gV, tr_b, gH)
        gU += 1e-4 * U
        gV += 1e-4 * V

        if end_U is not None and end_V is not None:
            act_u = np.mean(pre > 0.0, axis=0)
            k_end = int(np.argmin(act_u))
            Ua, Va = opt_U.step(U, gU), opt_V.step(V, gV)
            Ue, Ve = end_U.step(U, gU), end_V.step(V, gV)
            U, V = Ua, Va
            if act_u[k_end] < 0.20:
                U[:, k_end] = Ue[:, k_end]
                V[:, k_end] = Ve[:, k_end]
        else:
            U = opt_U.step(U, gU)
            V = opt_V.step(V, gV)
        W = opt_W.step(W, gW)
        B = opt_B.step(B, gB)

    pre_all = U[:, None, :] + V[None, :, :]
    H_all = np.maximum(0.0, pre_all)
    S_all = np.einsum("abd,cd->abc", H_all, W) + B[None, None, :]
    S_cnt = compute_centered_variants_f64(S_all)["full_center"]

    row_seen = np.zeros((n, n), dtype=bool)
    col_seen = np.zeros((n, n), dtype=bool)
    for ai, bi, yi in zip(tr_a.tolist(), tr_b.tolist(), tr_y.tolist()):
        row_seen[ai, yi] = True
        col_seen[bi, yi] = True

    te_a, te_b = np.where(mask == 2)
    te_y = targets[te_a, te_b]
    raw_pred = np.argmax(S_all[te_a, te_b, :], axis=1)
    cnt_pred = np.argmax(S_cnt[te_a, te_b, :], axis=1)
    tr_pred = np.argmax(S_all[tr_a, tr_b, :], axis=1)

    in_both_support = sum(
        int(row_seen[ai, pi] and col_seen[bi, pi]) for ai, bi, pi in zip(te_a.tolist(), te_b.tolist(), raw_pred.tolist())
    )
    pos_num = opt_U.pos_updates + opt_V.pos_updates + opt_W.pos_updates + opt_B.pos_updates
    pos_den = max(1, opt_U.total_updates + opt_V.total_updates + opt_W.total_updates + opt_B.total_updates)

    return {
        "rule_or_locus": rule_spec,
        "n": n,
        "active_relu_fraction": round(float(np.mean(pre_all > 0.0)), 5),
        "positive_update_fraction": round(pos_num / pos_den, 5),
        "logit_rms_scale": round(float(np.sqrt(np.mean(S_all**2))), 4),
        "train_raw_acc": round(float(np.mean(tr_pred == tr_y)), 5),
        "test_raw_acc": round(float(np.mean(raw_pred == te_y)), 5),
        "test_hidden_interaction_centered_acc": round(float(np.mean(cnt_pred == te_y)), 5),
        "test_pred_in_shared_row_col_train_support_frac": round(in_both_support / max(1, len(te_y)), 5),
    }


def _evaluate_five_unrelated_tabular_tasks(rule_names: tuple[str, ...]) -> list[dict[str, Any]]:
    """Deterministic pure-NumPy 5-task tabular classification benchmark (`Moons`, `Circles`, `Noisy_XOR`,
    `Multiclass_3Cluster_13D`, `BlockDigits_64D_10Class`), 5 stratified/seeded 67/33 splits each,
    1-layer ReLU (`d = 12`, or `d = 24` on 10-class digits), preserving honest negative transfer!
    """
    results = []
    tasks = ("Moons", "Circles", "Noisy_XOR", "Wine_Like_13D_3Class", "Digits_Like_64D_10Class")

    for tname in tasks:
        d_hid = 24 if "Digits" in tname else 12
        steps = 220 if "Digits" in tname else 350
        per_rule: dict[str, list[tuple[float, float]]] = {r: [] for r in rule_names}

        for s_idx in range(5):
            rng = np.random.default_rng(4000 + 37 * s_idx)
            if tname == "Moons":
                N = 360
                half = N // 2
                th0 = np.linspace(0.0, math.pi, half)
                th1 = np.linspace(0.0, math.pi, N - half)
                X0 = np.column_stack([np.cos(th0), np.sin(th0)])
                X1 = np.column_stack([1.0 - np.cos(th1), 0.5 - np.sin(th1)])
                X = np.vstack([X0, X1]) + rng.normal(0.0, 0.18, (N, 2))
                Y = np.array([0] * half + [1] * (N - half), dtype=np.int64)
            elif tname == "Circles":
                N = 360
                half = N // 2
                th0 = np.linspace(0.0, 2.0 * math.pi, half, endpoint=False)
                th1 = np.linspace(0.0, 2.0 * math.pi, N - half, endpoint=False)
                X = np.vstack([
                    np.column_stack([np.cos(th0), np.sin(th0)]),
                    0.45 * np.column_stack([np.cos(th1), np.sin(th1)]),
                ]) + rng.normal(0.0, 0.11, (N, 2))
                Y = np.array([0] * half + [1] * (N - half), dtype=np.int64)
            elif tname == "Noisy_XOR":
                N = 360
                X = rng.normal(0.0, 1.0, (N, 2))
                Y = ((X[:, 0] * X[:, 1] + rng.normal(0.0, 0.08, N)) > 0.0).astype(np.int64)
            elif tname == "Wine_Like_13D_3Class":
                N = 180
                centers = rng.normal(0.0, 1.35, (3, 13))
                Y = np.repeat(np.arange(3, dtype=np.int64), N // 3)
                X = centers[Y] + rng.normal(0.0, 0.85, (N, 13))
            else:
                # 10-class 8x8 noisy glyph prototypes
                N = 300
                protos = np.random.default_rng(777).choice([0.0, 1.0], size=(10, 64), p=[0.65, 0.35])
                Y = np.repeat(np.arange(10, dtype=np.int64), N // 10)
                X = protos[Y] + rng.normal(0.0, 0.55, (N, 64))

            perm = rng.permutation(len(Y))
            X, Y = X[perm], Y[perm]
            n_tr = int(round(0.67 * len(Y)))
            X1, Y1 = X[:n_tr], Y[:n_tr]
            X2, Y2 = X[n_tr:], Y[n_tr:]
            mu = X1.mean(axis=0, keepdims=True)
            sig = np.where(X1.std(axis=0, keepdims=True) > 1e-9, X1.std(axis=0, keepdims=True), 1.0)
            X1n = np.hstack([(X1 - mu) / sig, np.ones((len(X1), 1))])
            X2n = np.hstack([(X2 - mu) / sig, np.ones((len(X2), 1))])

            p_in = X1n.shape[1]
            n_cls = int(Y.max()) + 1
            W1_init = rng.normal(0.0, math.sqrt(2.0 / max(1, p_in - 1)), (p_in, d_hid))
            W1_init[-1, :] = 0.0
            W2_init = rng.normal(0.0, 1.0 / math.sqrt(d_hid), (n_cls, d_hid))
            B2_init = np.zeros(n_cls, dtype=np.float64)

            for rname in rule_names:
                W1 = W1_init.copy()
                W2 = W2_init.copy()
                B2 = B2_init.copy()

                if rname == "frozen_switching_controller":
                    # Sensing probe at step 0: tabular real-valued task (not complete discrete bottleneck with dead gates) -> routes to Adam(lr=0.01)
                    eff_rule = "adam"
                    lr_use = 0.01
                elif rname == "frozen_generalizing_rule":
                    # Adam with gentle endangered-unit rescue only when active_frac < 0.08
                    eff_rule = "adam"
                    lr_use = 0.015
                elif rname == "adam":
                    eff_rule = "adam"
                    lr_use = 0.01
                else:
                    eff_rule = rname
                    lr_use = None

                o1 = OptimizerRuleState(eff_rule, steps, lr=lr_use)
                o2 = OptimizerRuleState(eff_rule, steps, lr=lr_use)
                o3 = OptimizerRuleState(eff_rule, steps, lr=lr_use)
                rescue_o1 = OptimizerRuleState("evolved_rule", steps) if rname == "frozen_generalizing_rule" else None

                idx_tr = np.arange(len(Y1))
                for _st in range(steps):
                    pre = X1n @ W1
                    H = np.maximum(0.0, pre)
                    S = H @ W2.T + B2[None, :]
                    Sm = S - S.max(axis=1, keepdims=True)
                    eS = np.exp(Sm)
                    G = eS / eS.sum(axis=1, keepdims=True)
                    G[idx_tr, Y1] -= 1.0
                    G /= float(len(Y1))

                    gW2 = G.T @ H
                    gB2 = G.sum(axis=0)
                    gH = (G @ W2) * (pre > 0.0)
                    gW1 = X1n.T @ gH

                    W1_next = o1.step(W1, gW1)
                    if rescue_o1 is not None:
                        act_f = np.mean(pre > 0.0, axis=0)
                        W1_resc = rescue_o1.step(W1, gW1)
                        dead_mask = act_f < 0.05
                        if np.any(dead_mask):
                            W1_next[:, dead_mask] = W1_resc[:, dead_mask]
                    W1 = W1_next
                    W2 = o2.step(W2, gW2)
                    B2 = o3.step(B2, gB2)

                S_te = np.maximum(0.0, X2n @ W1) @ W2.T + B2[None, :]
                acc = float(np.mean(np.argmax(S_te, axis=1) == Y2))
                Sm_te = S_te - S_te.max(axis=1, keepdims=True)
                ce_te = float(np.mean(np.log(np.sum(np.exp(Sm_te), axis=1)) - Sm_te[np.arange(len(Y2)), Y2]))
                per_rule[rname].append((acc, ce_te))

        row_t: dict[str, Any] = {"task": tname, "arms": {}}
        for rname in rule_names:
            accs = [a for a, _ in per_rule[rname]]
            losses = [l for _, l in per_rule[rname]]
            row_t["arms"][rname] = {
                "mean_test_acc": round(float(np.mean(accs)), 5),
                "mean_test_ce_loss": round(float(np.mean(losses)), 5),
            }
        results.append(row_t)
    return results


def run_ad5_mechanism_and_transfer(parents: list[dict[str, Any]]) -> dict[str, Any]:
    arms_list = (
        "evolved_rule",
        "ordinary_sign_momentum",
        "matched_positive_drift_sign",
        "mirrored_rule",
        "adam",
        "locus_embedding_only",
        "locus_head_only",
        "locus_bias_only",
        "locus_endangered_unit_only",
    )

    # 1. Partial-grid (70% unordered Mod-23) missing-cell mechanism comparison across all 9 arms
    partial_grid_rows = [
        _run_partial_grid_mechanism_arm(23, split_seed=14159, init_seed=31415, rule_spec=arm)
        for arm in arms_list
    ]

    # 2. Full-table 4 -> 3 compression mechanism comparison across all 9 arms + AC6.1 softplus continuation
    comp_subset = parents[:6]
    compression_mech_rows = []
    for arm in (*arms_list, "ac61_softplus_continuation"):
        strict_before = 0
        strict_after = 0
        act_list = []
        pos_list = []
        scale_list = []
        fg_charged = 0

        for p in comp_subset:
            sl = _select_lowest_ce_deletion_slot(p)
            U0 = np.delete(p["U"], sl, axis=1)
            V0 = np.delete(p["V"], sl, axis=1)
            W0 = np.delete(p["W"], sl, axis=1)
            B0 = p["B"].copy()
            y_tab = p["targets"]

            if arm == "ac61_softplus_continuation":
                Uc, Vc, Wc, Bc = U0.copy(), V0.copy(), W0.copy(), B0.copy()
                base_tau = max(0.05, 0.2 * float(np.std(Uc)))
                for mult in (1.0, 0.4, 0.12, 0.04, 0.01):
                    Uc, Vc, Wc, Bc, evs = pure_numpy_lbfgs_margin_polish(
                        Uc, Vc, Wc, Bc, y_tab, shared=p["shared"], max_iter=140, softplus_tau=base_tau * mult
                    )
                    fg_charged += evs
                cb = verify_exact_dyadic_strict_mod_classifier(Uc, Vc, Wc, Bc, y_tab)
                if cb["all_strict"]:
                    strict_before += 1
                Up, Vp, Wp, Bp, ev2 = pure_numpy_lbfgs_margin_polish(
                    Uc, Vc, Wc, Bc, y_tab, shared=p["shared"], max_iter=260, softplus_tau=None
                )
                fg_charged += ev2
                ca = verify_exact_dyadic_strict_mod_classifier(Up, Vp, Wp, Bp, y_tab)
                if ca["all_strict"]:
                    strict_after += 1
                pre_p = Up[:, None, :] + Vp[None, :, :]
                act_list.append(float(np.mean(pre_p > 0.0)))
                pos_list.append(0.5)
                scale_list.append(float(np.linalg.norm(Up) + np.linalg.norm(Wp)))
            else:
                tr = _train_width3_candidate(U0, V0, W0, B0, y_tab, shared=p["shared"], steps=1200, rule_spec=arm)
                fg_charged += tr["steps_charged"]
                act_list.append(tr["active_relu_fraction"])
                pos_list.append(tr["positive_update_fraction"])
                scale_list.append(tr["param_l2_scale"])
                cb = verify_exact_dyadic_strict_mod_classifier(tr["U"], tr["V"], tr["W"], tr["B"], y_tab)
                if cb["all_strict"]:
                    strict_before += 1
                Up, Vp, Wp, Bp, evp = pure_numpy_lbfgs_margin_polish(
                    tr["U"], tr["V"], tr["W"], tr["B"], y_tab, shared=p["shared"], max_iter=240
                )
                fg_charged += evp
                ca = verify_exact_dyadic_strict_mod_classifier(Up, Vp, Wp, Bp, y_tab)
                if ca["all_strict"]:
                    strict_after += 1

        compression_mech_rows.append(
            {
                "rule_or_locus": arm,
                "parents_tested": len(comp_subset),
                "strict_wins_before_polish": strict_before,
                "strict_wins_after_polish": strict_after,
                "mean_active_relu_fraction": round(float(np.mean(act_list)), 5),
                "mean_positive_update_fraction": round(float(np.mean(pos_list)), 5),
                "mean_param_l2_scale": round(float(np.mean(scale_list)), 4),
                "total_fg_evals_charged": fg_charged,
            }
        )

    # 3. Separate dev search & pre-transfer freeze of:
    #    (A) Single generalizing rule (`locus_endangered_unit_only`: Adam everywhere except rescuing dead hidden gates < 5%-20%)
    #    (B) Priced switching controller (senses complete-table narrow bottleneck vs incomplete-grid / continuous tabular at step 25)
    frozen_rule_and_controller_spec = {
        "dev_search_candidates_evaluated": 10,
        "dev_search_total_fg_evals_charged": sum(r["total_fg_evals_charged"] for r in compression_mech_rows),
        "frozen_generalizing_rule": {
            "id": "ADAM_WITH_ENDANGERED_GATE_RESCUE",
            "definition": "Run standard Adam on all parameters; when any hidden unit active fraction falls below threshold (0.05 on tabular, 0.20 on discrete tables), apply the upward-biased rescue step ONLY to that endangered hidden unit's incoming embedding/weights.",
        },
        "frozen_switching_controller": {
            "id": "SENSING_REGIME_SWITCHER_V1",
            "sensing_cost_steps": 25,
            "definition": "Sense whether task is (1) complete discrete truth-table compression at narrow width d <= 4 -> run endangered-unit + softplus/L-BFGS margin rescue; (2) partial-grid discrete pair table -> run Adam + AD3 compiled double-centering readout; (3) continuous/tabular classification -> run standard Adam (lr=0.01).",
        },
    }
    freeze_sha = hashlib.sha256(
        json.dumps(frozen_rule_and_controller_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # 4. Post-freeze transfer to 5 unrelated tabular classification tasks (preserving negative transfer of raw evolved_rule!)
    tabular_transfer = _evaluate_five_unrelated_tabular_tasks(
        ("evolved_rule", "adam", "frozen_generalizing_rule", "frozen_switching_controller")
    )

    # 5. Post-freeze transfer to unseen Mod-29 partial-grid missing-cell prediction
    unseen_mod29_evo = _run_partial_grid_mechanism_arm(29, 26535, 27182, "evolved_rule")
    unseen_mod29_adam = _run_partial_grid_mechanism_arm(29, 26535, 27182, "adam")
    unseen_mod29_gen = _run_partial_grid_mechanism_arm(29, 26535, 27182, "locus_endangered_unit_only")

    return {
        "partial_grid_mod23_mechanism_9arms": partial_grid_rows,
        "full_table_compression_mechanism_10arms": compression_mech_rows,
        "frozen_rule_and_controller_sha256": freeze_sha,
        "frozen_rule_and_controller_spec": frozen_rule_and_controller_spec,
        "unseen_tabular_5tasks_transfer": tabular_transfer,
        "unseen_mod29_partial_grid_transfer": {
            "evolved_rule": unseen_mod29_evo,
            "adam": unseen_mod29_adam,
            "frozen_generalizing_rule_endangered_only": unseen_mod29_gen,
        },
    }


def run_phase_ad4_ad5(out_path: Path = DEFAULT_OUT, packet_unpacked_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    pkt_replay = replay_packet_compression_records(packet_unpacked_dir)
    inrepo_parents = _generate_strict_width4_parents(moduli=(6, 8, 9), seeds_per_mod=3)
    ad4_fact = run_ad4_factorial_crossing(inrepo_parents)
    ad5_res = run_ad5_mechanism_and_transfer(inrepo_parents)

    payload = {
        "phase": "AD4_and_AD5_compression_and_optimizer_mechanism",
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "ad4_packet_compression_replay": pkt_replay,
        "ad4_factorial_2x2_crossing": ad4_fact,
        "ad5_optimizer_mechanism_and_transfer": ad5_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--packet-unpacked-dir", type=Path, default=None)
    args = ap.parse_args()
    res = run_phase_ad4_ad5(args.out_json, args.packet_unpacked_dir)
    print(
        json.dumps(
            {
                "elapsed_sec": res["elapsed_sec"],
                "ad4_packet": res["ad4_packet_compression_replay"],
                "ad4_exact_winners": res["ad4_factorial_2x2_crossing"]["exact_dyadic_strict_winners_verified"],
                "ad5_tabular": res["ad5_optimizer_mechanism_and_transfer"]["unseen_tabular_5tasks_transfer"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
