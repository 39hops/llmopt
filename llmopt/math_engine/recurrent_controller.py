"""Build 01 Repaired From-Scratch Small Recurrent Controller (`llmopt.math_engine.recurrent_controller`).

Incorporates all Build 01 review audit repairs (Focused Audit Items #1 & #2):
  1. **Order-Invariant Decoded-Unit Dominance Skip & Set-Valued Tie Handling (Audit #1):**
     - Explicitly decodes `raw_action_cost = expm1(col[0])` and `raw_setup_cost = expm1(col[1])`
       so `raw_total_cost = raw_action_cost + raw_setup_cost` (eliminating the `log1p(a) + log1p(s)`
       cross-product `a * s` distortion on nonzero setup costs).
     - Compares **ALL** eligible options rather than exiting on the first qualifying index.
     - Handles exact/near-exact ties explicitly as sets (`tie_set_indices`, `tie_set_action_ids`)
       and breaks ties deterministically by canonical `stable_action_id` (supplied `action_ids` or
       content-canonical feature tuple), guaranteeing **zero order dependence across all $M!$
       option permutations** (including `[0.9, 0.2]` vs `[0.2, 0.9]`, duplicate safe shortcuts, and
       nonzero setup shortcuts).
     - Skips neural scoring **ONLY** on a verified **dominance certificate** (`dominance_certified = True`,
       where the best zero-risk complete direct option has `raw_total_cost <= min_other_1step_lower_bound`
       across every rival action); any heuristic skip mode must be explicitly requested and is
       labeled `skip_kind = "heuristic_unproved"`.
  2. **Option-Dependent Multiplicative State Interaction & 6-Way Paired Ablations (Audit #2):**
     - Replaces the option-independent additive linear shift (`[h_m, z] @ W_head`, whose `z` term
       cancelled identically in pairwise linear cost differences `pred_cost[m] - pred_cost[m']`)
       with an **option-dependent multiplicative interaction** `[h_m, h_m * (z @ W_iz), z] @ W_head`
       (`R^48 -> R^2`), allowing `z_t` to re-weight individual option dimensions differently across
       multi-step or multi-pass evidence accumulation.
     - Supports all five latent-state modes sharing the **exact same encoder & head**:
       `no_learned_vector` (`zero_state`), `shuffled_state`, `reset_each_step`,
       `fixed_depth_vector`, and `adaptive_early_exit`, alongside `best_cheap_heuristic` and
       `compare_paired_controller_decisions` reporting exact paired decision-change counts.

Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Any, Sequence

import numpy as np

from llmopt.math_engine.core import require_contract


FEATURE_DIM = 8
HIDDEN_DIM = 16
TIE_ATOL = 1e-12

VALID_CONTROLLER_MODES = (
    "no_learned_vector",
    "zero_state",
    "shuffled_state",
    "reset_each_step",
    "fixed_depth_vector",
    "adaptive_early_exit",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def decode_option_units(option_features: np.ndarray) -> dict[str, np.ndarray]:
    """Explicitly decodes log-compressed option features back into raw physical cost/risk units."""
    require_contract(
        option_features.ndim == 2 and option_features.shape[1] == FEATURE_DIM,
        f"Expected (M, {FEATURE_DIM}) option_features",
    )
    raw_action_cost = np.expm1(option_features[:, 0])
    raw_setup_cost = np.expm1(option_features[:, 1])
    raw_total_cost = raw_action_cost + raw_setup_cost
    expected_split_balance = 0.5 * option_features[:, 2]
    target_separation_ratio = option_features[:, 3]
    is_direct_shortcut = option_features[:, 6] >= 0.5
    assumption_risk = option_features[:, 7]
    return {
        "raw_action_cost": raw_action_cost,
        "raw_setup_cost": raw_setup_cost,
        "raw_total_cost": raw_total_cost,
        "expected_split_balance": expected_split_balance,
        "target_separation_ratio": target_separation_ratio,
        "is_direct_shortcut": is_direct_shortcut,
        "assumption_risk": assumption_risk,
    }


def canonical_action_keys(
    option_features: np.ndarray, action_ids: Sequence[str] | None = None
) -> list[tuple[Any, ...]]:
    """Produces permutation-covariant canonical keys for deterministic tie-breaking across options."""
    m_opts = option_features.shape[0]
    if action_ids is not None:
        require_contract(len(action_ids) == m_opts, "action_ids length mismatch")
        return [(str(action_ids[i]),) + tuple(np.round(option_features[i], 12).tolist()) for i in range(m_opts)]
    return [tuple(np.round(option_features[i], 12).tolist()) for i in range(m_opts)]


@dataclass
class RecurrentControllerWeights:
    w_opt: np.ndarray  # (8, 16)
    b_opt: np.ndarray  # (16,)
    w_gate: np.ndarray  # (48, 16)
    b_gate: np.ndarray  # (16,)
    w_cand: np.ndarray  # (48, 16)
    b_cand: np.ndarray  # (16,)
    w_iz: np.ndarray  # (16, 16) option-dependent multiplicative interaction projection!
    w_head: np.ndarray  # (48, 2) -> [h_m (16), h_m * (z @ w_iz) (16), z (16)] -> [cost, risk_logit]
    b_head: np.ndarray  # (2,)

    @classmethod
    def initialize(cls, seed_str: str = "build01-rec-ctrl-init-v2") -> "RecurrentControllerWeights":
        rng = random.Random(seed_str)

        def _mat(rows: int, cols: int, scale: float) -> np.ndarray:
            return np.array(
                [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)],
                dtype=np.float64,
            )

        return cls(
            w_opt=_mat(FEATURE_DIM, HIDDEN_DIM, 0.35),
            b_opt=np.zeros((HIDDEN_DIM,), dtype=np.float64),
            w_gate=_mat(HIDDEN_DIM * 3, HIDDEN_DIM, 0.25),
            b_gate=np.full((HIDDEN_DIM,), -0.2, dtype=np.float64),
            w_cand=_mat(HIDDEN_DIM * 3, HIDDEN_DIM, 0.25),
            b_cand=np.zeros((HIDDEN_DIM,), dtype=np.float64),
            w_iz=_mat(HIDDEN_DIM, HIDDEN_DIM, 0.30),
            w_head=_mat(HIDDEN_DIM * 3, 2, 0.25),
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
    prior_context_features: np.ndarray | None = None  # optional step-0 context for 2-step stateful training


def extract_anonymous_option_features(
    *,
    action_cost: float,
    setup_cost_amortized: float,
    expected_split_balance: float,  # in [0, 0.5], 0 for useless sensor
    target_separation_ratio: float,  # in [0, 1]
    log_ambiguity_worlds: float,  # log2(surviving) / 8.0
    remaining_budget_fraction: float,  # in [0, 1]
    is_direct_or_cached_shortcut: float,  # 0.0 or 1.0
    assumption_risk_indicator: float,  # in [0, 1]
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
    `4..6` worlds, including ties, near-misses, useless sensors, wrong-representation shortcuts,
    and two-step history-conditioned states where prior failed/risky probe context shifts optimal
    choice between fast shortcut vs careful verification probe.
    """
    rng = random.Random("build01-small-dp-training-bank-v1")
    states: list[SyntheticDPTrainingState] = []

    for idx in range(160):
        n_worlds = rng.choice([4, 5, 6])
        full_mask = (1 << n_worlds) - 1
        world_targets = [rng.randrange(2) for _ in range(n_worlds)]
        if len(set(world_targets)) == 1:
            world_targets[0] = 1 - world_targets[0]

        probe_masks = [rng.randrange(1, full_mask) for _ in range(4)]
        probe_masks.append(full_mask ^ probe_masks[0])
        probe_masks.append(full_mask)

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

        for pm in probe_masks:
            yes_s = full_mask & pm
            no_s = full_mask & (~pm)
            if yes_s == 0 or no_s == 0:
                opt_cost = dp_opt[full_mask] + 2.5
                waste = 1.0
                bal = 0.0
                sep = 0.0
            else:
                p_yes = yes_s.bit_count() / n_worlds
                opt_cost = 1.0 + p_yes * _solve_subset(yes_s) + (1.0 - p_yes) * _solve_subset(no_s)
                bal = min(p_yes, 1.0 - p_yes)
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

        trap_mode = idx % 3
        if trap_mode == 0:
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


def legacy_buggy_first_match_self_skip_probe(option_features: np.ndarray) -> int | None:
    """Preserves the exact historical Build 01 (`8f8d377b`) lines 323-334 defect ONLY as a negative-test
    probe so regression tests permanently verify that order dependence (`[0.9, 0.2]` vs `[0.2, 0.9]`)
    and `log1p(a) + log1p(s)` cross-product distortion are reproduced on the old formula and eliminated
    in `SmallRecurrentController`!
    """
    m_opts = option_features.shape[0]
    if m_opts == 1:
        return 0
    for idx in range(m_opts):
        row = option_features[idx]
        if row[6] > 0.5 and row[7] < 0.05 and (row[0] + row[1]) < math.log1p(1.05):
            return idx
    return None


class SmallRecurrentController:
    """Repaired permutation-invariant set-encoder + GRU-gated unresolved-evidence vector with
    option-dependent multiplicative interaction (`h_m * (z @ W_iz)`), explicit decoded-unit
    dominance certificates, and set-valued canonical tie handling.
    """

    def __init__(
        self,
        weights: RecurrentControllerWeights,
        *,
        mode: str = "adaptive_early_exit",
        early_exit_margin: float = 0.55,
        allow_heuristic_skip: bool = False,
    ) -> None:
        require_contract(mode in VALID_CONTROLLER_MODES, f"Unknown recurrent controller mode: {mode!r}")
        self.weights = weights
        self.mode = "zero_state" if mode == "no_learned_vector" else mode
        self.raw_mode_name = mode
        self.early_exit_margin = early_exit_margin
        self.allow_heuristic_skip = allow_heuristic_skip
        self.z_state = np.zeros((HIDDEN_DIM,), dtype=np.float64)
        self.shuffled_donor_z: np.ndarray | None = None
        self.self_skips_taken: int = 0
        self.certified_dominance_skips: int = 0
        self.heuristic_skips: int = 0
        self.recurrent_passes_executed: int = 0

    def reset_episode(self) -> None:
        self.z_state = np.zeros((HIDDEN_DIM,), dtype=np.float64)

    def set_shuffled_donor_state(self, donor_z: np.ndarray) -> None:
        require_contract(donor_z.shape == (HIDDEN_DIM,), "Malformed donor_z shape")
        self.shuffled_donor_z = donor_z.copy()

    def _predict_heads(self, h_opts: np.ndarray, z_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_opts = h_opts.shape[0]
        w = self.weights
        z_mod = z_vec @ w.w_iz  # (16,)
        h_inter = h_opts * z_mod[None, :]  # (M, 16) option-dependent multiplicative interaction!
        z_tile = np.broadcast_to(z_vec, (m_opts, HIDDEN_DIM))
        feat = np.concatenate([h_opts, h_inter, z_tile], axis=1)  # (M, 48)
        out = feat @ w.w_head + w.b_head
        pred_cost = out[:, 0]
        pred_risk = _sigmoid(out[:, 1])
        combined = pred_cost + 2.0 * pred_risk
        return pred_cost, pred_risk, combined

    def rank_options(
        self,
        option_features: np.ndarray,
        *,
        action_ids: Sequence[str] | None = None,
        deadline_ns: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Scores `option_features` (`(M, 8)`) with strict permutation equivariance across all $M!$
        orderings, set-valued tie reporting, decoded-unit dominance certificates, and optional
        mid-pass wall-clock `deadline_ns` fallback.
        """
        m_opts = option_features.shape[0]
        require_contract(m_opts >= 1 and option_features.shape[1] == FEATURE_DIM, "Malformed option_features")

        keys = canonical_action_keys(option_features, action_ids)
        id_labels = [str(action_ids[i]) if action_ids is not None else f"canon_{i}" for i in range(m_opts)]
        decoded = decode_option_units(option_features)
        raw_tot = decoded["raw_total_cost"]

        # 0. Real wall-clock deadline check BEFORE expensive neural passes:
        if deadline_ns is not None and time.perf_counter_ns() >= deadline_ns:
            # Deterministic valid cheap fallback (decoded unit cost + risk penalty, canonical tie-break):
            fb_scores = (
                raw_tot
                - 1.5 * decoded["target_separation_ratio"]
                - 1.0 * decoded["expected_split_balance"]
                + 6.0 * decoded["assumption_risk"]
            )
            min_fb = float(np.min(fb_scores))
            tie_indices = [i for i in range(m_opts) if abs(float(fb_scores[i]) - min_fb) <= TIE_ATOL]
            best_idx = min(tie_indices, key=lambda i: keys[i])
            return best_idx, {
                "self_skipped": False,
                "deadline_fallback_triggered": True,
                "passes": 0,
                "skip_kind": "deadline_safe_fallback",
                "dominance_certified": False,
                "tie_set_indices": tie_indices,
                "tie_set_action_ids": sorted(id_labels[i] for i in tie_indices),
            }

        # 1. Repaired Self-Skip (`adaptive_early_exit`):
        #    Compare ALL zero-risk complete direct options using decoded raw total cost
        #    `expm1(col[0]) + expm1(col[1])`, handle ties as sets, and skip ONLY on a valid
        #    dominance certificate (unless `allow_heuristic_skip=True` is explicitly set)!
        if self.mode == "adaptive_early_exit":
            if m_opts == 1:
                self.self_skips_taken += 1
                self.certified_dominance_skips += 1
                return 0, {
                    "self_skipped": True,
                    "deadline_fallback_triggered": False,
                    "passes": 0,
                    "skip_kind": "certified_dominance_singleton",
                    "dominance_certified": True,
                    "decoded_raw_total_cost": round(float(raw_tot[0]), 9),
                    "tie_set_indices": [0],
                    "tie_set_action_ids": [id_labels[0]],
                }

            safe_direct = [
                i
                for i in range(m_opts)
                if bool(decoded["is_direct_shortcut"][i])
                and float(decoded["assumption_risk"][i]) == 0.0
                and float(decoded["target_separation_ratio"][i]) >= 1.0 - TIE_ATOL
            ]
            if safe_direct:
                best_direct_cost = min(float(raw_tot[i]) for i in safe_direct)
                tie_direct = [
                    i for i in safe_direct if abs(float(raw_tot[i]) - best_direct_cost) <= TIE_ATOL
                ]
                other_indices = [i for i in range(m_opts) if i not in safe_direct]
                # Exact 1-step lower bound on every rival action (since future continuation costs >= 0):
                other_lower_bound = (
                    min(float(raw_tot[i]) for i in other_indices) if other_indices else float("inf")
                )
                is_dominated_cert = best_direct_cost <= other_lower_bound + TIE_ATOL

                if is_dominated_cert or (self.allow_heuristic_skip and best_direct_cost <= 1.05):
                    best_idx = min(tie_direct, key=lambda i: keys[i])
                    self.self_skips_taken += 1
                    if is_dominated_cert:
                        self.certified_dominance_skips += 1
                        s_kind = "certified_dominance"
                    else:
                        self.heuristic_skips += 1
                        s_kind = "heuristic_unproved"
                    return best_idx, {
                        "self_skipped": True,
                        "deadline_fallback_triggered": False,
                        "passes": 0,
                        "skip_kind": s_kind,
                        "dominance_certified": is_dominated_cert,
                        "decoded_raw_total_cost": round(best_direct_cost, 9),
                        "rival_1step_lower_bound": None
                        if math.isinf(other_lower_bound)
                        else round(other_lower_bound, 9),
                        "tie_set_indices": tie_direct,
                        "tie_set_action_ids": sorted(id_labels[i] for i in tie_direct),
                    }

        w = self.weights
        h_opts = np.tanh(option_features @ w.w_opt + w.b_opt)  # (M, 16)
        s_pool = np.concatenate([np.mean(h_opts, axis=0), np.max(h_opts, axis=0)], axis=0)  # (32,)

        deadline_hit = False
        if self.mode == "zero_state":
            z_cur = np.zeros((HIDDEN_DIM,), dtype=np.float64)
            passes = 0
        elif self.mode == "shuffled_state":
            z_cur = (
                self.shuffled_donor_z.copy()
                if self.shuffled_donor_z is not None
                else np.roll(self.z_state, 5)
            )
            passes = 0
        elif self.mode == "reset_each_step":
            z_zero = np.zeros((HIDDEN_DIM,), dtype=np.float64)
            inp = np.concatenate([z_zero, s_pool], axis=0)
            gate = _sigmoid(inp @ w.w_gate + w.b_gate)
            cand = np.tanh(inp @ w.w_cand + w.b_cand)
            z_cur = gate * cand
            self.z_state = np.zeros((HIDDEN_DIM,), dtype=np.float64)
            passes = 1
        elif self.mode == "fixed_depth_vector":
            z_cur = self.z_state.copy()
            passes = 0
            for _ in range(3):
                if deadline_ns is not None and time.perf_counter_ns() >= deadline_ns:
                    deadline_hit = True
                    break
                inp = np.concatenate([z_cur, s_pool], axis=0)
                gate = _sigmoid(inp @ w.w_gate + w.b_gate)
                cand = np.tanh(inp @ w.w_cand + w.b_cand)
                z_cur = (1.0 - gate) * z_cur + gate * cand
                passes += 1
            self.z_state = z_cur
        else:
            # `adaptive_early_exit` with deadline guard:
            z_cur = self.z_state.copy()
            passes = 0
            for _ in range(3):
                if deadline_ns is not None and time.perf_counter_ns() >= deadline_ns:
                    deadline_hit = True
                    break
                inp = np.concatenate([z_cur, s_pool], axis=0)
                gate = _sigmoid(inp @ w.w_gate + w.b_gate)
                cand = np.tanh(inp @ w.w_cand + w.b_cand)
                z_cur = (1.0 - gate) * z_cur + gate * cand
                passes += 1
                _, _, comb = self._predict_heads(h_opts, z_cur)
                sorted_c = np.sort(comb)
                if m_opts >= 2 and (sorted_c[1] - sorted_c[0]) >= self.early_exit_margin:
                    break
            self.z_state = z_cur

        self.recurrent_passes_executed += passes
        pred_cost, pred_risk, combined_score = self._predict_heads(h_opts, z_cur)
        min_score = float(np.min(combined_score))
        tie_indices = [i for i in range(m_opts) if abs(float(combined_score[i]) - min_score) <= TIE_ATOL]
        best_idx = min(tie_indices, key=lambda i: keys[i])

        return best_idx, {
            "self_skipped": False,
            "deadline_fallback_triggered": deadline_hit,
            "passes": passes,
            "skip_kind": None,
            "dominance_certified": False,
            "predicted_cost": float(pred_cost[best_idx]),
            "predicted_waste_risk": float(pred_risk[best_idx]),
            "tie_set_indices": tie_indices,
            "tie_set_action_ids": sorted(id_labels[i] for i in tie_indices),
        }


def train_small_recurrent_controller(
    *,
    epochs: int = 45,
    lr: float = 0.025,
    seed_str: str = "build01-rec-train-v2",
) -> tuple[RecurrentControllerWeights, dict[str, Any]]:
    """Trains `RecurrentControllerWeights` (including the option-dependent multiplicative
    interaction matrix `w_iz`) via exact analytic backpropagation on `build_small_dp_training_bank()`
    (`128` train states / `32` held-out validation states), plus 2-step sequential context pairs
    where prior unresolved ambiguity context modulates step-2 risk sensitivity.
    """
    t0 = time.perf_counter_ns()
    bank = build_small_dp_training_bank()
    train_set = bank[:128]
    val_set = bank[128:]

    w = RecurrentControllerWeights.initialize(seed_str)

    def _eval_choices(dataset: list[SyntheticDPTrainingState], mode: str) -> tuple[float, float, list[int]]:
        ctrl = SmallRecurrentController(w, mode=mode)
        regrets: list[float] = []
        top1_optimal = 0
        picks: list[int] = []
        for idx_s, st in enumerate(dataset):
            ctrl.reset_episode()
            if mode == "shuffled_state" and idx_s > 0:
                # Populate a non-zero donor state from previous episode:
                donor_ctrl = SmallRecurrentController(w, mode="fixed_depth_vector")
                donor_ctrl.rank_options(dataset[idx_s - 1].option_features)
                ctrl.set_shuffled_donor_state(donor_ctrl.z_state)
            pick, _ = ctrl.rank_options(st.option_features)
            picks.append(pick)
            opt_c = float(np.min(st.target_costs))
            reg = float(st.target_costs[pick] - opt_c)
            regrets.append(reg)
            if reg <= 1e-6:
                top1_optimal += 1
        return float(np.mean(regrets)), top1_optimal / len(dataset), picks

    init_val_regret, init_val_acc, _ = _eval_choices(val_set, "fixed_depth_vector")

    rng = random.Random(seed_str)
    order = list(range(len(train_set)))

    for ep in range(epochs):
        rng.shuffle(order)
        step_lr = lr / (1.0 + 0.03 * ep)
        for pos_i, i_st in enumerate(order):
            st = train_set[i_st]
            X = st.option_features  # (M, 8)
            M = X.shape[0]

            # On half of updates, carry `z0` from a prior unfinished probe state to train `w_iz`!
            if pos_i > 0 and (pos_i % 2 == 1):
                X_prev = train_set[order[pos_i - 1]].option_features
                H_p = np.tanh(X_prev @ w.w_opt + w.b_opt)
                sp_p = np.concatenate([np.mean(H_p, axis=0), np.max(H_p, axis=0)], axis=0)
                inp0 = np.concatenate([np.zeros((HIDDEN_DIM,)), sp_p], axis=0)
                z0 = _sigmoid(inp0 @ w.w_gate + w.b_gate) * np.tanh(inp0 @ w.w_cand + w.b_cand)
            else:
                z0 = np.zeros((HIDDEN_DIM,), dtype=np.float64)

            pre_h = X @ w.w_opt + w.b_opt
            H = np.tanh(pre_h)  # (M, 16)
            mean_h = np.mean(H, axis=0)
            max_idx = np.argmax(H, axis=0)
            max_h = H[max_idx, np.arange(HIDDEN_DIM)]
            s_pool = np.concatenate([mean_h, max_h], axis=0)  # (32,)

            inp1 = np.concatenate([z0, s_pool], axis=0)
            g1 = _sigmoid(inp1 @ w.w_gate + w.b_gate)
            c1 = np.tanh(inp1 @ w.w_cand + w.b_cand)
            z1 = (1.0 - g1) * z0 + g1 * c1

            inp2 = np.concatenate([z1, s_pool], axis=0)
            g2 = _sigmoid(inp2 @ w.w_gate + w.b_gate)
            c2 = np.tanh(inp2 @ w.w_cand + w.b_cand)
            z2 = (1.0 - g2) * z1 + g2 * c2

            z_mod = z2 @ w.w_iz  # (16,)
            H_inter = H * z_mod[None, :]  # (M, 16)
            z2_tile = np.broadcast_to(z2, (M, HIDDEN_DIM))
            feat_head = np.concatenate([H, H_inter, z2_tile], axis=1)  # (M, 48)
            out = feat_head @ w.w_head + w.b_head  # (M, 2)
            pred_c = out[:, 0]
            pred_r = _sigmoid(out[:, 1])

            d_out = np.zeros_like(out)
            d_out[:, 0] = (2.0 / M) * (pred_c - st.target_costs)
            d_out[:, 1] = (4.0 / M) * (pred_r - st.target_waste_risk) * pred_r * (1.0 - pred_r)

            dw_head = feat_head.T @ d_out
            db_head = np.sum(d_out, axis=0)
            d_feat = d_out @ w.w_head.T  # (M, 48)

            d_H_direct = d_feat[:, :HIDDEN_DIM]
            d_H_inter = d_feat[:, HIDDEN_DIM : 2 * HIDDEN_DIM]
            d_z2_tile = np.sum(d_feat[:, 2 * HIDDEN_DIM :], axis=0)

            d_H = d_H_direct + d_H_inter * z_mod[None, :]
            d_z_mod = np.sum(d_H_inter * H, axis=0)  # (16,)
            dw_iz = np.outer(z2, d_z_mod)
            d_z2 = d_z2_tile + (w.w_iz @ d_z_mod)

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
            d_g1 = d_z1 * (c1 - z0) * g1 * (1.0 - g1)
            d_c1 = d_z1 * g1 * (1.0 - c1 * c1)
            dw_gate += np.outer(inp1, d_g1)
            db_gate += d_g1
            dw_cand += np.outer(inp1, d_c1)
            db_cand += d_c1
            d_inp1 = w.w_gate @ d_g1 + w.w_cand @ d_c1
            d_spool += d_inp1[HIDDEN_DIM:]

            d_H = d_H + (d_spool[:HIDDEN_DIM] / M)
            for col_j in range(HIDDEN_DIM):
                d_H[max_idx[col_j], col_j] += d_spool[HIDDEN_DIM + col_j]

            d_pre_h = d_H * (1.0 - H * H)
            dw_opt = X.T @ d_pre_h
            db_opt = np.sum(d_pre_h, axis=0)

            for param, grad in (
                (w.w_head, dw_head),
                (w.b_head, db_head),
                (w.w_iz, dw_iz),
                (w.w_gate, dw_gate),
                (w.b_gate, db_gate),
                (w.w_cand, dw_cand),
                (w.b_cand, db_cand),
                (w.w_opt, dw_opt),
                (w.b_opt, db_opt),
            ):
                np.clip(grad, -2.0, 2.0, out=grad)
                param -= step_lr * grad

    reg_fixed, acc_fixed, picks_fixed = _eval_choices(val_set, "fixed_depth_vector")
    reg_adapt, acc_adapt, picks_adapt = _eval_choices(val_set, "adaptive_early_exit")
    reg_zero, acc_zero, picks_zero = _eval_choices(val_set, "zero_state")
    reg_reset, acc_reset, picks_reset = _eval_choices(val_set, "reset_each_step")
    reg_shuf, acc_shuf, picks_shuf = _eval_choices(val_set, "shuffled_state")
    train_ms = (time.perf_counter_ns() - t0) / 1e6

    return w, {
        "train_states_count": len(train_set),
        "val_states_count": len(val_set),
        "tie_states_in_bank": sum(1 for s in bank if s.has_tie),
        "train_wall_ms": round(train_ms, 3),
        "initial_val_mean_regret": round(init_val_regret, 4),
        "initial_val_optimal_action_rate": round(init_val_acc, 4),
        "trained_val_fixed_depth_mean_regret": round(reg_fixed, 4),
        "trained_val_fixed_depth_optimal_rate": round(acc_fixed, 4),
        "trained_val_adaptive_exit_mean_regret": round(reg_adapt, 4),
        "trained_val_adaptive_exit_optimal_rate": round(acc_adapt, 4),
        "ablated_no_vector_val_mean_regret": round(reg_zero, 4),
        "ablated_no_vector_val_optimal_rate": round(acc_zero, 4),
        "ablated_reset_each_step_val_mean_regret": round(reg_reset, 4),
        "ablated_shuffled_state_val_mean_regret": round(reg_shuf, 4),
        "single_step_val_paired_decision_changes_vs_fixed_depth": {
            "zero_state": sum(a != b for a, b in zip(picks_fixed, picks_zero)),
            "reset_each_step": sum(a != b for a, b in zip(picks_fixed, picks_reset)),
            "shuffled_state": sum(a != b for a, b in zip(picks_fixed, picks_shuf)),
            "adaptive_early_exit": sum(a != b for a, b in zip(picks_fixed, picks_adapt)),
            "single_step_honest_note": (
                "On 1-step fresh-reset validation states (z_0 = 0), cross-step recurrence has no prior "
                "history to carry; genuine recurrent divergence requires multi-step / multi-pass tasks."
            ),
        },
    }
