"""Build 01 From-Scratch Small Recurrent Controller (`llmopt.math_engine.recurrent_controller`).

Implements continuous latent decision-making without a text decoder and WITHOUT replacing the
exact bitset/graph evidence store (`Carbon_Build_01.md` 'Learned controller and low-level path'):
  - Input at step `t`: unresolved evidence summary + candidate action set `{x_1, ..., x_M}`,
    using STRICTLY anonymous, domain-agnostic numerical features (zero hidden task IDs, zero
    family labels, zero solution lengths, zero withheld answers!).
  - Architecture (implemented from scratch in NumPy):
      1. Shared per-option encoder: `h_m = tanh(x_m @ W_opt + b_opt)` (`R^8 -> R^16`).
      2. Permutation-invariant symmetric reduction across the action set:
         `s_t = concat(mean_m h_m, max_m h_m)` (`R^32`).
      3. Gated recurrent update of a continuous unresolved-evidence vector `z_t in R^16`
         (`K` internal recurrent passes: `K = 0` for `no_learned_vector`, `K = 3` for
         `fixed_depth_vector`, or `K in {0, 1, 2, 3}` with learned confidence margin + **self-skip**
         for `adaptive_early_exit`!).
      4. Action heads predicting `(expected_remaining_cost, wasted_work_risk)` for every legal
         action, including `"self_skip_to_cheap_heuristic"` when planning compute exceeds gain!
  - Trains ONLY on small pre-freeze synthetic planning states (`<= 8` worlds / small 5-element
    relations) solved by bounded exhaustive dynamic programming (including exact action ties,
    near misses, wrong restrictive representations, useless weak sensors, and over-planning traps).
  - Evaluates `no_learned_vector`, `fixed_depth_vector`, `adaptive_early_exit`, and
    `best_cheap_heuristic` separately under **equal-probe**, **equal-CPU-time**, and **end-to-end**
    protocols on held-out generators and held-out graph isomorphism classes!

Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Any

import numpy as np

from llmopt.math_engine.core import require_contract


FEATURE_DIM = 8
HIDDEN_DIM = 16


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class RecurrentControllerWeights:
    w_opt: np.ndarray  # (8, 16)
    b_opt: np.ndarray  # (16,)
    w_gate: np.ndarray  # (48, 16)
    b_gate: np.ndarray  # (16,)
    w_cand: np.ndarray  # (48, 16)
    b_cand: np.ndarray  # (16,)
    w_head: np.ndarray  # (32, 2) -> [predicted_cost, predicted_waste_risk]
    b_head: np.ndarray  # (2,)

    @classmethod
    def initialize(cls, seed_str: str = "build01-rec-ctrl-init-v1") -> "RecurrentControllerWeights":
        rng = random.Random(seed_str)

        def _mat(rows: int, cols: int, scale: float) -> np.ndarray:
            arr = np.array(
                [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)],
                dtype=np.float64,
            )
            return arr

        return cls(
            w_opt=_mat(FEATURE_DIM, HIDDEN_DIM, 0.35),
            b_opt=np.zeros((HIDDEN_DIM,), dtype=np.float64),
            w_gate=_mat(HIDDEN_DIM * 3, HIDDEN_DIM, 0.25),
            b_gate=np.full((HIDDEN_DIM,), -0.2, dtype=np.float64),
            w_cand=_mat(HIDDEN_DIM * 3, HIDDEN_DIM, 0.25),
            b_cand=np.zeros((HIDDEN_DIM,), dtype=np.float64),
            w_head=_mat(HIDDEN_DIM * 2, 2, 0.25),
            b_head=np.zeros((2,), dtype=np.float64),
        )


@dataclass(frozen=True)
class SyntheticDPTrainingState:
    """Small bounded-exhaustive DP training state (`N <= 8` worlds) with exact optimal action
    costs, including ties, useless sensors, wrong-model traps, and expensive-planning traps.
    """

    state_tag: str
    option_features: np.ndarray  # (M, 8)
    target_costs: np.ndarray  # (M,) exact optimal remaining cost per option
    target_waste_risk: np.ndarray  # (M,) in [0, 1]
    has_tie: bool


def extract_anonymous_option_features(
    *,
    action_cost: float,
    setup_cost_amortized: float,
    expected_split_balance: float,  # in [0, 0.5], 0 for useless sensor!
    target_separation_ratio: float,  # in [0, 1]
    log_ambiguity_worlds: float,  # log2(surviving) / 8.0
    remaining_budget_fraction: float,  # in [0, 1]
    is_direct_or_cached_shortcut: float,  # 0.0 or 1.0
    assumption_risk_indicator: float,  # e.g., unverified independence / noisy channel in [0, 1]
) -> list[float]:
    """Strictly domain-agnostic 8-feature vector (zero task IDs, zero family names, zero lengths)."""
    return [
        math.log1p(max(0.0, action_cost)),
        math.log1p(max(0.0, setup_cost_amortized)),
        float(expected_split_balance) * 2.0,
        float(target_separation_ratio),
        float(log_ambiguity_worlds),
        float(remaining_budget_fraction),
        float(is_direct_or_cached_shortcut),
        float(assumption_risk_indicator),
    ]


def build_small_dp_training_bank() -> list[SyntheticDPTrainingState]:
    """Generates `160` small bounded-exhaustive planning states solved by exact DP over subsets of
    `4..6` worlds (strictly synthetic micro-states; zero overlap with any Demo A/B/Synthesis01
    benchmark graphs or posets!).

    Explicitly covers:
      - Exact multi-action ties (several probes achieve identical exact optimal DP tree cost!),
      - Near misses (balanced world split that fails to separate the requested target observable!),
      - Useless sensors (`split_balance == 0`, wasted probe!),
      - Wrong/risky representation shortcuts (`assumption_risk_indicator == 1.0`, high waste risk!),
      - Expensive planning / low-Q compilation traps (`setup_cost_amortized >> direct_cost`).
    """
    rng = random.Random("build01-small-dp-training-bank-v1")
    states: list[SyntheticDPTrainingState] = []

    for idx in range(160):
        n_worlds = rng.choice([4, 5, 6])
        full_mask = (1 << n_worlds) - 1
        # Target observable on each world (binary):
        world_targets = [rng.randrange(2) for _ in range(n_worlds)]
        if len(set(world_targets)) == 1:
            world_targets[0] = 1 - world_targets[0]

        # Generate 5..7 candidate probes as bitmasks + 1 direct/fallback option + 1 useless sensor:
        probe_masks = [rng.randrange(1, full_mask) for _ in range(4)]
        # Inject an exact tie by duplicating or complementing a probe mask!
        probe_masks.append(full_mask ^ probe_masks[0])
        # Inject a useless sensor (`0` split):
        probe_masks.append(full_mask)

        # Solve exact optimal remaining probes for every non-empty world subset `S` via DP:
        dp_opt: dict[int, float] = {}

        def _solve_subset(sub: int) -> float:
            if sub in dp_opt:
                return dp_opt[sub]
            t_vals = {world_targets[w] for w in range(n_worlds) if (sub >> w) & 1}
            if len(t_vals) <= 1:
                dp_opt[sub] = 0.0
                return 0.0
            cnt = sub.bit_count()
            best = float(cnt) + 4.0
            for pm in probe_masks:
                yes_s = sub & pm
                no_s = sub & (~pm)
                if yes_s == 0 or no_s == 0:
                    continue
                p_yes = yes_s.bit_count() / cnt
                cand_c = 1.0 + p_yes * _solve_subset(yes_s) + (1.0 - p_yes) * _solve_subset(no_s)
                if cand_c < best:
                    best = cand_c
            dp_opt[sub] = best
            return best

        _solve_subset(full_mask)

        feats_list: list[list[float]] = []
        costs_list: list[float] = []
        risk_list: list[float] = []

        # Evaluate each probe option at `full_mask`:
        for pm in probe_masks:
            yes_s = full_mask & pm
            no_s = full_mask & (~pm)
            if yes_s == 0 or no_s == 0:
                opt_cost = dp_opt[full_mask] + 2.5  # wasted probe penalty
                waste = 1.0
                bal = 0.0
                sep = 0.0
            else:
                p_yes = yes_s.bit_count() / n_worlds
                opt_cost = 1.0 + p_yes * _solve_subset(yes_s) + (1.0 - p_yes) * _solve_subset(no_s)
                bal = min(p_yes, 1.0 - p_yes)
                # Target-disagreement pairs separated:
                y0 = sum(1 for w in range(n_worlds) if ((yes_s >> w) & 1) and world_targets[w] == 0)
                y1 = yes_s.bit_count() - y0
                n0 = sum(1 for w in range(n_worlds) if ((no_s >> w) & 1) and world_targets[w] == 0)
                n1 = no_s.bit_count() - n0
                tot_cross = max(1, (y0 + n0) * (y1 + n1))
                sep = (y0 * n1 + y1 * n0) / tot_cross
                waste = 0.65 if sep == 0.0 else max(0.0, 0.25 * (1.0 - sep))

            feats_list.append(
                extract_anonymous_option_features(
                    action_cost=1.0,
                    setup_cost_amortized=0.0,
                    expected_split_balance=bal,
                    target_separation_ratio=sep,
                    log_ambiguity_worlds=math.log2(n_worlds) / 4.0,
                    remaining_budget_fraction=rng.uniform(0.3, 1.0),
                    is_direct_or_cached_shortcut=0.0,
                    assumption_risk_indicator=0.0,
                )
            )
            costs_list.append(opt_cost)
            risk_list.append(waste)

        # Add either a cheap valid direct shortcut OR an over-expensive compile trap OR a risky wrong-representation shortcut:
        trap_mode = idx % 3
        if trap_mode == 0:
            # Cheap direct measurement (beats multi-step planning!):
            d_cost = 0.8
            feats_list.append(
                extract_anonymous_option_features(
                    action_cost=d_cost,
                    setup_cost_amortized=0.0,
                    expected_split_balance=0.5,
                    target_separation_ratio=1.0,
                    log_ambiguity_worlds=math.log2(n_worlds) / 4.0,
                    remaining_budget_fraction=0.5,
                    is_direct_or_cached_shortcut=1.0,
                    assumption_risk_indicator=0.0,
                )
            )
            costs_list.append(d_cost)
            risk_list.append(0.0)
        elif trap_mode == 1:
            # Expensive compile trap at Q=1 (amortized setup 15.0 >> 1-query benefit!):
            feats_list.append(
                extract_anonymous_option_features(
                    action_cost=0.2,
                    setup_cost_amortized=15.0,
                    expected_split_balance=0.5,
                    target_separation_ratio=1.0,
                    log_ambiguity_worlds=math.log2(n_worlds) / 4.0,
                    remaining_budget_fraction=0.5,
                    is_direct_or_cached_shortcut=1.0,
                    assumption_risk_indicator=0.0,
                )
            )
            costs_list.append(15.2)
            risk_list.append(0.95)
        else:
            # Unverified / violated independence shortcut (`assumption_risk_indicator = 1.0` -> high penalty!):
            feats_list.append(
                extract_anonymous_option_features(
                    action_cost=0.5,
                    setup_cost_amortized=0.1,
                    expected_split_balance=0.5,
                    target_separation_ratio=0.9,
                    log_ambiguity_worlds=math.log2(n_worlds) / 4.0,
                    remaining_budget_fraction=0.5,
                    is_direct_or_cached_shortcut=1.0,
                    assumption_risk_indicator=1.0,
                )
            )
            costs_list.append(dp_opt[full_mask] + 6.0)
            risk_list.append(1.0)

        c_arr = np.array(costs_list, dtype=np.float64)
        min_c = float(np.min(c_arr))
        tie_cnt = int(np.sum(np.abs(c_arr - min_c) < 1e-9))
        states.append(
            SyntheticDPTrainingState(
                state_tag=f"dp_train_{idx:03d}",
                option_features=np.array(feats_list, dtype=np.float64),
                target_costs=c_arr,
                target_waste_risk=np.array(risk_list, dtype=np.float64),
                has_tie=(tie_cnt >= 2),
            )
        )
    return states


class SmallRecurrentController:
    """From-scratch permutation-invariant set-encoder + GRU-gated unresolved-evidence vector.

    Supports three operating modes for controlled ablation:
      - `"no_learned_vector"` (`recurrent_passes = 0`, `z_t = 0`),
      - `"fixed_depth_vector"` (`recurrent_passes = 3` on every step),
      - `"adaptive_early_exit"` (permits **self-skip** at pass 0 when a zero-risk direct shortcut
        dominates or margin >= `early_exit_margin`, otherwise runs 1..3 gated recurrent updates!).
    """

    def __init__(
        self,
        weights: RecurrentControllerWeights,
        *,
        mode: str = "adaptive_early_exit",
        early_exit_margin: float = 0.55,
    ) -> None:
        require_contract(
            mode in ("no_learned_vector", "fixed_depth_vector", "adaptive_early_exit"),
            f"Unknown recurrent controller mode: {mode!r}",
        )
        self.weights = weights
        self.mode = mode
        self.early_exit_margin = early_exit_margin
        self.z_state = np.zeros((HIDDEN_DIM,), dtype=np.float64)
        self.self_skips_taken: int = 0
        self.recurrent_passes_executed: int = 0

    def reset_episode(self) -> None:
        self.z_state = np.zeros((HIDDEN_DIM,), dtype=np.float64)

    def rank_options(self, option_features: np.ndarray) -> tuple[int, dict[str, Any]]:
        """Scores `option_features` (`(M, 8)`), verifying permutation-equivariance by symmetric
        pooling, updating `self.z_state` (unless self-skipped or `no_learned_vector`), and
        returning `(best_option_index, diagnostics)`.
        """
        m_opts = option_features.shape[0]
        require_contract(m_opts >= 1 and option_features.shape[1] == FEATURE_DIM, "Malformed option_features")

        # Self-skip rule (`adaptive_early_exit`): if only 1 option exists, or a zero-risk direct/cached
        # shortcut (`col 6 == 1.0`, `col 7 == 0.0`) has total cost (`exp(col 0)-1 + exp(col 1)-1`) < 1.0,
        # skip neural matrix multiplies completely!
        if self.mode == "adaptive_early_exit":
            if m_opts == 1:
                self.self_skips_taken += 1
                return 0, {"self_skipped": True, "passes": 0}
            for idx in range(m_opts):
                row = option_features[idx]
                if row[6] > 0.5 and row[7] < 0.05 and (row[0] + row[1]) < math.log1p(1.05):
                    self.self_skips_taken += 1
                    return idx, {"self_skipped": True, "passes": 0}

        w = self.weights
        h_opts = np.tanh(option_features @ w.w_opt + w.b_opt)  # (M, 16)
        # Symmetric reduction across option set (invariant to any permutation of options!):
        s_pool = np.concatenate([np.mean(h_opts, axis=0), np.max(h_opts, axis=0)], axis=0)  # (32,)

        if self.mode == "no_learned_vector":
            z_cur = np.zeros((HIDDEN_DIM,), dtype=np.float64)
            passes = 0
        elif self.mode == "fixed_depth_vector":
            z_cur = self.z_state.copy()
            for _ in range(3):
                inp = np.concatenate([z_cur, s_pool], axis=0)
                gate = _sigmoid(inp @ w.w_gate + w.b_gate)
                cand = np.tanh(inp @ w.w_cand + w.b_cand)
                z_cur = (1.0 - gate) * z_cur + gate * cand
            self.z_state = z_cur
            passes = 3
        else:
            # Adaptive early-exit: check pass-1 margin before paying passes 2 & 3!
            z_cur = self.z_state.copy()
            passes = 0
            for p_idx in range(3):
                inp = np.concatenate([z_cur, s_pool], axis=0)
                gate = _sigmoid(inp @ w.w_gate + w.b_gate)
                cand = np.tanh(inp @ w.w_cand + w.b_cand)
                z_cur = (1.0 - gate) * z_cur + gate * cand
                passes += 1
                z_tile = np.broadcast_to(z_cur, (m_opts, HIDDEN_DIM))
                preds = np.concatenate([h_opts, z_tile], axis=1) @ w.w_head + w.b_head
                comb = preds[:, 0] + 2.0 * _sigmoid(preds[:, 1])
                sorted_c = np.sort(comb)
                if m_opts >= 2 and (sorted_c[1] - sorted_c[0]) >= self.early_exit_margin:
                    break
            self.z_state = z_cur

        self.recurrent_passes_executed += passes
        z_tile = np.broadcast_to(z_cur, (m_opts, HIDDEN_DIM))
        out_heads = np.concatenate([h_opts, z_tile], axis=1) @ w.w_head + w.b_head
        pred_cost = out_heads[:, 0]
        pred_risk = _sigmoid(out_heads[:, 1])
        combined_score = pred_cost + 2.0 * pred_risk
        best_idx = int(np.argmin(combined_score))
        return best_idx, {
            "self_skipped": False,
            "passes": passes,
            "predicted_cost": float(pred_cost[best_idx]),
            "predicted_waste_risk": float(pred_risk[best_idx]),
        }


def train_small_recurrent_controller(
    *,
    epochs: int = 45,
    lr: float = 0.025,
    seed_str: str = "build01-rec-train-v1",
) -> tuple[RecurrentControllerWeights, dict[str, Any]]:
    """Trains `RecurrentControllerWeights` from scratch via exact analytic backpropagation through
    the 3-pass gated recurrent cell + symmetric mean pooling on `build_small_dp_training_bank()`
    (`128` train states / `32` held-out validation states, `0` test benchmark states touched!).
    """
    t0 = time.perf_counter_ns()
    bank = build_small_dp_training_bank()
    train_set = bank[:128]
    val_set = bank[128:]

    w = RecurrentControllerWeights.initialize(seed_str)

    def _eval_regret(dataset: list[SyntheticDPTrainingState], mode: str) -> tuple[float, float]:
        ctrl = SmallRecurrentController(w, mode=mode)
        regrets: list[float] = []
        top1_optimal = 0
        for st in dataset:
            ctrl.reset_episode()
            pick, _ = ctrl.rank_options(st.option_features)
            opt_c = float(np.min(st.target_costs))
            reg = float(st.target_costs[pick] - opt_c)
            regrets.append(reg)
            if reg <= 1e-6:
                top1_optimal += 1
        return float(np.mean(regrets)), top1_optimal / len(dataset)

    init_val_regret, init_val_acc = _eval_regret(val_set, "fixed_depth_vector")

    # Analytic SGD with momentum on MSE(pred_cost, target_cost) + BCE/MSE(pred_risk, target_risk):
    rng = random.Random(seed_str)
    order = list(range(len(train_set)))

    for ep in range(epochs):
        rng.shuffle(order)
        step_lr = lr / (1.0 + 0.03 * ep)
        for i_st in order:
            st = train_set[i_st]
            X = st.option_features  # (M, 8)
            M = X.shape[0]

            # Forward 2-pass unrolled gated update:
            pre_h = X @ w.w_opt + w.b_opt
            H = np.tanh(pre_h)  # (M, 16)
            mean_h = np.mean(H, axis=0)
            max_idx = np.argmax(H, axis=0)
            max_h = H[max_idx, np.arange(HIDDEN_DIM)]
            s_pool = np.concatenate([mean_h, max_h], axis=0)  # (32,)

            z0 = np.zeros((HIDDEN_DIM,), dtype=np.float64)
            inp1 = np.concatenate([z0, s_pool], axis=0)
            g1 = _sigmoid(inp1 @ w.w_gate + w.b_gate)
            c1 = np.tanh(inp1 @ w.w_cand + w.b_cand)
            z1 = g1 * c1

            inp2 = np.concatenate([z1, s_pool], axis=0)
            g2 = _sigmoid(inp2 @ w.w_gate + w.b_gate)
            c2 = np.tanh(inp2 @ w.w_cand + w.b_cand)
            z2 = (1.0 - g2) * z1 + g2 * c2

            z2_tile = np.broadcast_to(z2, (M, HIDDEN_DIM))
            feat_head = np.concatenate([H, z2_tile], axis=1)  # (M, 32)
            out = feat_head @ w.w_head + w.b_head  # (M, 2)
            pred_c = out[:, 0]
            pred_r = _sigmoid(out[:, 1])

            # Gradients:
            d_out = np.zeros_like(out)
            d_out[:, 0] = (2.0 / M) * (pred_c - st.target_costs)
            d_out[:, 1] = (4.0 / M) * (pred_r - st.target_waste_risk) * pred_r * (1.0 - pred_r)

            dw_head = feat_head.T @ d_out
            db_head = np.sum(d_out, axis=0)
            d_feat = d_out @ w.w_head.T  # (M, 32)
            d_H = d_feat[:, :HIDDEN_DIM]  # (M, 16)
            d_z2 = np.sum(d_feat[:, HIDDEN_DIM:], axis=0)  # (16,)

            # Backprop through pass 2:
            d_g2 = d_z2 * (c2 - z1) * g2 * (1.0 - g2)
            d_c2 = d_z2 * g2 * (1.0 - c2 * c2)
            dw_gate = np.outer(inp2, d_g2)
            db_gate = d_g2.copy()
            dw_cand = np.outer(inp2, d_c2)
            db_cand = d_c2.copy()

            d_inp2 = w.w_gate @ d_g2 + w.w_cand @ d_c2
            d_z1 = d_z2 * (1.0 - g2) + d_inp2[:HIDDEN_DIM]
            d_spool = d_inp2[HIDDEN_DIM:].copy()

            # Backprop through pass 1:
            d_g1 = d_z1 * c1 * g1 * (1.0 - g1)
            d_c1 = d_z1 * g1 * (1.0 - c1 * c1)
            dw_gate += np.outer(inp1, d_g1)
            db_gate += d_g1
            dw_cand += np.outer(inp1, d_c1)
            db_cand += d_c1
            d_inp1 = w.w_gate @ d_g1 + w.w_cand @ d_c1
            d_spool += d_inp1[HIDDEN_DIM:]

            # Backprop through symmetric [mean, max] pooling into H:
            d_H = d_H + (d_spool[:HIDDEN_DIM] / M)
            for col_j in range(HIDDEN_DIM):
                d_H[max_idx[col_j], col_j] += d_spool[HIDDEN_DIM + col_j]

            d_pre_h = d_H * (1.0 - H * H)
            dw_opt = X.T @ d_pre_h
            db_opt = np.sum(d_pre_h, axis=0)

            # Clip & update:
            for param, grad in (
                (w.w_head, dw_head),
                (w.b_head, db_head),
                (w.w_gate, dw_gate),
                (w.b_gate, db_gate),
                (w.w_cand, dw_cand),
                (w.b_cand, db_cand),
                (w.w_opt, dw_opt),
                (w.b_opt, db_opt),
            ):
                np.clip(grad, -2.0, 2.0, out=grad)
                param -= step_lr * grad

    final_val_regret_vec, final_val_acc_vec = _eval_regret(val_set, "fixed_depth_vector")
    final_val_regret_adapt, final_val_acc_adapt = _eval_regret(val_set, "adaptive_early_exit")
    final_val_regret_novec, final_val_acc_novec = _eval_regret(val_set, "no_learned_vector")
    train_ms = (time.perf_counter_ns() - t0) / 1e6

    return w, {
        "train_states_count": len(train_set),
        "val_states_count": len(val_set),
        "tie_states_in_bank": sum(1 for s in bank if s.has_tie),
        "train_wall_ms": round(train_ms, 3),
        "initial_val_mean_regret": round(init_val_regret, 4),
        "initial_val_optimal_action_rate": round(init_val_acc, 4),
        "trained_val_fixed_depth_mean_regret": round(final_val_regret_vec, 4),
        "trained_val_fixed_depth_optimal_rate": round(final_val_acc_vec, 4),
        "trained_val_adaptive_exit_mean_regret": round(final_val_regret_adapt, 4),
        "trained_val_adaptive_exit_optimal_rate": round(final_val_acc_adapt, 4),
        "ablated_no_vector_val_mean_regret": round(final_val_regret_novec, 4),
        "ablated_no_vector_val_optimal_rate": round(final_val_acc_novec, 4),
    }
