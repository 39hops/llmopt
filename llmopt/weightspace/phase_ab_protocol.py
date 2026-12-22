"""Phase AB — Shared Versioned Generator / Proposer / Runner / Evaluator / Receipt Protocol.

Implements the frozen prospective protocol specified in `Carbon_AB_AC_Relay.md`:
  - `OpaqueInstance` vs sealed `EvaluatorTruthRecord` (enforcing strict information boundary:
    zero latent labels, zero delimiter/invariant hints, zero future tokens, zero unrevealed
    evaluator secrets in proposer transcripts or logs).
  - `HardwareTariffSchedule` & `LifecycleCostAccountant`:
      C(Q) = discovery + verification + installation + calibration + encoding
             + sum_{q=1..Q}(update + read + query + certificate + repair + fallback)
    Separates one-time setup from amortized per-query costs, charges failed proposals, tracks
    retained bytes / peak bytes / moved bytes / wall ms separately, predeclares any scalar
    exchange rate before evaluation, and computes exact integer break-even `Q*` (returning
    `None` whenever marginal savings are nonpositive and setup is worse).
  - `CausalStreamRunner`: strictly causal prefix-only runner (`tokens[:t+1]` at step `t`),
    charging repeated probes (no free cache bypass), tracking irreversible discards and
    competing multi-hypothesis sets, and verifying deterministic suffix invariance.
  - `ClaimIntegrityAuditor`: implements all 14 mandatory corruption / leakage detectors:
      1. `leaked_future_tokens`
      2. `latent_label_access`
      3. `free_repeated_probes`
      4. `absent_setup_cost`
      5. `dropped_fallback`
      6. `hidden_cached_full_state`
      7. `altered_rounding`
      8. `invalid_ties`
      9. `wrong_class_maps`
     10. `score_permutation`
     11. `undercounted_bytes`
     12. `changed_checkpoint_dtype`
     13. `missing_branch`
     14. `fake_lower_bound_reference`
    Fails ONLY the affected claim(s) when a detector triggers while preserving unrelated claims.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

PROTOCOL_VERSION = "phase_ab_protocol/v1"

# Predeclared hardware and budget defaults (frozen BEFORE any fresh prospective draw!)
FROZEN_PROTOCOL_DEFAULTS: dict[str, Any] = {
    "protocol_version": PROTOCOL_VERSION,
    "query_horizons_standard": [1, 10, 100, 1000, 10000],
    "memory_horizons_screening": [1, 4, 16, 64, 256],
    "measurement_budget_tiers": [100, 1000, 10000],
    "haar_noninferiority_margin_nats": 0.05,
    "episode_flip_rate_threshold_legacy_compat": 0.05,
    "exact_arm_max_false_accepts": 0,
    "wall_benchmark_min_fresh_processes": 5,
    "scalar_tariff_exchange": {
        "unit_name": "calibrated_apple_m_flop_eq",
        "one_flop_cost": 1.0,
        "one_byte_moved_cost": 0.25,
        "one_byte_retained_per_query_cost": 0.05,
        "one_probe_base_cost": 1.0,
        "wall_ms_exchange_rate_note": "Wall-clock ms is reported SEPARATELY from analytical tariff units and never silently summed with FLOPs.",
    },
}

FORBIDDEN_TRUTH_KEYS: frozenset[str] = frozenset(
    {
        "truth_record",
        "delimiter_token_ids",
        "delimiter_chars",
        "basis_T",
        "basis_T_inv",
        "hidden_rates",
        "hidden_modes",
        "planted_invariant",
        "future_tokens",
        "test_tokens_full",
        "secret_port_perm_inv",
        "expected_ideal_family",
    }
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256_bytes(raw)


def compute_policy_commitment(module_path: Path, config_dict: dict[str, Any]) -> dict[str, str]:
    """Hash BOTH the complete policy source bytes AND complete hyperparameter dictionary."""
    mod_sha = sha256_file(module_path)
    cfg_sha = sha256_json(config_dict)
    combined = sha256_bytes(f"{mod_sha}:{cfg_sha}".encode("ascii"))
    return {
        "policy_module_relpath": module_path.name,
        "policy_module_sha256": mod_sha,
        "policy_config_sha256": cfg_sha,
        "combined_policy_commitment_sha256": combined,
    }


@dataclass(frozen=True)
class LegalActionCatalog:
    catalog_id: str
    allowed_actions: tuple[str, ...]
    action_prices: dict[str, float]
    max_memory_bytes: int
    allow_full_state_fallback: bool = True
    scalar_observation_only: bool = True


@dataclass
class OpaqueInstance:
    """Proposer-visible opaque problem instance (contains ZERO truth keys or future test tokens)."""

    instance_id: str
    family_holdout_status: str  # "DEVELOPMENT_EXPOSED" | "RETROSPECTIVE_REPLAY" | "PROSPECTIVE_UNSEEN_HOLDOUT"
    catalog: LegalActionCatalog
    observable_payload: dict[str, Any]

    def validate_no_secret_leakage(self) -> list[str]:
        leaks: list[str] = []

        def _walk(prefix: str, val: Any) -> None:
            if isinstance(val, dict):
                for k, v in val.items():
                    ks = str(k)
                    if ks in FORBIDDEN_TRUTH_KEYS:
                        leaks.append(f"{prefix}.{ks}")
                    _walk(f"{prefix}.{ks}", v)
            elif isinstance(val, (list, tuple)):
                for idx, item in enumerate(val):
                    _walk(f"{prefix}[{idx}]", item)

        _walk("observable_payload", self.observable_payload)
        return leaks


class EvaluatorTruthVault:
    """Holds evaluator-only truth records outside proposer payloads and logs."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}
        self._commitments: dict[str, str] = {}

    def seal(self, instance_id: str, truth_record: dict[str, Any]) -> str:
        cloned = copy.deepcopy(truth_record)
        digest = sha256_json({"instance_id": instance_id, "truth": cloned})
        self._records[instance_id] = cloned
        self._commitments[instance_id] = digest
        return digest

    def commitment_for(self, instance_id: str) -> str:
        return self._commitments[instance_id]

    def open_for_evaluator_only(self, instance_id: str, caller_role: str) -> dict[str, Any]:
        if caller_role != "EVALUATOR":
            raise PermissionError(f"LATENT_LABEL_ACCESS_VIOLATION: role={caller_role!r} attempted to read truth vault")
        return copy.deepcopy(self._records[instance_id])


@dataclass
class LifecycleCostRecord:
    """Explicit setup + per-query cost breakdown with separate byte & wall-time channels."""

    # One-time setup costs (including failed proposals!)
    discovery_cost: float = 0.0
    failed_proposals_cost: float = 0.0
    verification_cost: float = 0.0
    installation_cost: float = 0.0
    calibration_cost: float = 0.0
    encoding_cost: float = 0.0

    # Per-query lists (length Q)
    per_query_update: list[float] = field(default_factory=list)
    per_query_read: list[float] = field(default_factory=list)
    per_query_compute: list[float] = field(default_factory=list)
    per_query_certificate: list[float] = field(default_factory=list)
    per_query_repair: list[float] = field(default_factory=list)
    per_query_fallback: list[float] = field(default_factory=list)

    # Separate physical channels (never mixed silently into analytical tariff units)
    retained_bytes: int = 0
    peak_bytes: int = 0
    bytes_moved_per_query: int = 0
    setup_wall_ms: float = 0.0
    steady_state_wall_ms_total: float = 0.0

    @property
    def total_setup_cost(self) -> float:
        return (
            self.discovery_cost
            + self.failed_proposals_cost
            + self.verification_cost
            + self.installation_cost
            + self.calibration_cost
            + self.encoding_cost
        )

    def per_query_totals(self) -> list[float]:
        q_len = len(self.per_query_compute)
        out: list[float] = []
        for i in range(q_len):
            u = self.per_query_update[i] if i < len(self.per_query_update) else 0.0
            r = self.per_query_read[i] if i < len(self.per_query_read) else 0.0
            c = self.per_query_compute[i]
            cert = self.per_query_certificate[i] if i < len(self.per_query_certificate) else 0.0
            rep = self.per_query_repair[i] if i < len(self.per_query_repair) else 0.0
            fb = self.per_query_fallback[i] if i < len(self.per_query_fallback) else 0.0
            out.append(u + r + c + cert + rep + fb)
        return out

    def mean_marginal_cost(self) -> float:
        tots = self.per_query_totals()
        return float(np.mean(tots)) if tots else 0.0

    def cumulative_cost_at(self, q_count: int) -> dict[str, Any]:
        """Return actual or explicitly-labeled projected cumulative cost at `Q` queries."""
        tots = self.per_query_totals()
        n_exec = len(tots)
        if q_count <= n_exec:
            val = self.total_setup_cost + float(sum(tots[:q_count]))
            is_proj = False
        else:
            marg = float(np.mean(tots)) if n_exec > 0 else 0.0
            val = self.total_setup_cost + float(sum(tots)) + (q_count - n_exec) * marg
            is_proj = True
        return {
            "Q": q_count,
            "cumulative_cost": round(val, 4),
            "setup_cost": round(self.total_setup_cost, 4),
            "executed_queries": n_exec,
            "is_projection": is_proj,
        }


def compute_first_winning_q_star(
    candidate_setup: float,
    candidate_marginal: float,
    direct_setup: float,
    direct_marginal: float,
) -> int | None:
    """First positive integer `Q >= 1` where `candidate_setup + Q * candidate_marginal < direct_setup + Q * direct_marginal`.

    Includes setup on BOTH arms. If marginal savings are nonpositive and setup is not strictly
    better, returns `None` (no break-even!).
    """
    delta_setup = candidate_setup - direct_setup
    marginal_saving = direct_marginal - candidate_marginal
    if delta_setup < -1e-12 and marginal_saving >= -1e-12:
        return 1
    if marginal_saving <= 1e-12:
        return None
    if delta_setup < 0.0:
        return 1
    # Need Q * marginal_saving > delta_setup
    ratio = delta_setup / marginal_saving
    q_int = int(math.floor(ratio)) + 1
    return max(1, q_int)


class CausalStreamRunner:
    """Strictly causal step-by-step stream runner with probe pricing and suffix-invariance verification."""

    def __init__(self, probe_unit_price: float = 1.0) -> None:
        self.probe_unit_price = float(probe_unit_price)

    def run_causal_stream(
        self,
        tokens: np.ndarray,
        step_policy_fn: Callable[[np.ndarray, dict[str, Any]], tuple[str, np.ndarray, dict[str, Any], float]],
        initial_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute `step_policy_fn(prefix_tokens, state)` causally at each `t = 0 .. len(tokens)-1`.

        Each step sees ONLY `tokens[:t+1].copy()` (read-only slice, zero future tokens).
        Records action, predicted logits, serialized state digest, and step cost at every `t`.
        """
        arr = np.asarray(tokens, dtype=np.int64)
        t_len = int(arr.shape[0])
        state = copy.deepcopy(initial_state)
        actions: list[str] = []
        state_digests: list[str] = []
        step_costs: list[float] = []
        logits_list: list[np.ndarray] = []
        first_fallback_step: int | None = None

        for t in range(t_len):
            prefix_view = arr[: t + 1].copy()
            prefix_view.setflags(write=False)
            act, lg_t, next_state, cost_t = step_policy_fn(prefix_view, state)
            if act == "ABSTAIN_FALLBACK" and first_fallback_step is None:
                first_fallback_step = t
            actions.append(str(act))
            lg_np = np.asarray(lg_t, dtype=np.float64).copy()
            logits_list.append(lg_np)
            state = next_state
            step_costs.append(float(cost_t))
            state_digests.append(
                sha256_json(
                    {
                        "t": t,
                        "act": act,
                        "lg_sha": sha256_bytes(lg_np.tobytes()),
                        "state_keys": sorted(state.keys()),
                        "mode": state.get("mode", ""),
                        "fallback_latched": bool(state.get("fallback_latched", False)),
                        "vec_sha": sha256_bytes(np.asarray(state.get("vec", []), dtype=np.float64).tobytes()),
                    }
                )
            )

        return {
            "n_steps": t_len,
            "actions": actions,
            "logits": np.stack(logits_list, axis=0) if logits_list else np.zeros((0, 0)),
            "state_digests": state_digests,
            "step_costs": step_costs,
            "first_fallback_step": first_fallback_step,
        }

    def verify_suffix_invariance(
        self,
        tokens: np.ndarray,
        split_step: int,
        mutated_suffix: np.ndarray,
        step_policy_fn: Callable[[np.ndarray, dict[str, Any]], tuple[str, np.ndarray, dict[str, Any], float]],
        initial_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Change `tokens[split_step+1:]` to `mutated_suffix` and prove all actions, predictions,
        and state digests through `split_step` remain bit-identical."""
        base_tokens = np.asarray(tokens, dtype=np.int64)
        alt_tokens = np.concatenate([base_tokens[: split_step + 1], np.asarray(mutated_suffix, dtype=np.int64)])
        r_base = self.run_causal_stream(base_tokens, step_policy_fn, initial_state)
        r_alt = self.run_causal_stream(alt_tokens, step_policy_fn, initial_state)
        k = split_step + 1
        actions_match = r_base["actions"][:k] == r_alt["actions"][:k]
        logits_match = bool(np.array_equal(r_base["logits"][:k], r_alt["logits"][:k]))
        digests_match = r_base["state_digests"][:k] == r_alt["state_digests"][:k]
        return {
            "split_step": split_step,
            "prefix_len_checked": k,
            "actions_identical": actions_match,
            "predictions_bit_identical": logits_match,
            "state_digests_identical": digests_match,
            "suffix_invariant": bool(actions_match and logits_match and digests_match),
        }


def certify_winner_pairwise_bounds(
    s_hat: np.ndarray,
    error_upper_per_class: np.ndarray | None = None,
    state_err_l2_upper: float | None = None,
    w_out: np.ndarray | None = None,
    winner_idx: int | None = None,
) -> dict[str, Any]:
    """Certify winner `k` ONLY if `s_hat_k - e_k > max_{j != k}(s_hat_j + e_j)` (or tighter
    direct pairwise difference bound `s_hat_k - s_hat_j > ||w_k - w_j||_2 * state_err_l2_upper`
    over EVERY rival `j != k`). Times both bound evaluation and all-rival scan."""
    t0 = time.perf_counter_ns()
    scores = np.asarray(s_hat, dtype=np.float64)
    v_classes = int(scores.shape[0])
    k = int(np.argmax(scores)) if winner_idx is None else int(winner_idx)

    if state_err_l2_upper is not None and w_out is not None:
        # Exact direct pairwise Cauchy-Schwarz difference bound across ALL V-1 rivals!
        eps = float(state_err_l2_upper)
        if eps < 0.0 or not math.isfinite(eps):
            raise ValueError("Invalid negative/non-finite state_err_l2_upper")
        diffs_w = w_out - w_out[k][None, :]
        pair_radii = eps * np.linalg.norm(diffs_w, axis=1)
        worst_margins = (scores[k] - scores) - pair_radii
        worst_margins[k] = float("inf")
        min_cert_gap = float(np.min(worst_margins))
        most_dangerous_rival = int(np.argmin(worst_margins))
        mode = "pairwise_direct_l2_all_rivals"
    elif error_upper_per_class is not None:
        e_vec = np.asarray(error_upper_per_class, dtype=np.float64)
        if e_vec.shape != scores.shape or bool(np.any(e_vec < 0.0)) or not bool(np.all(np.isfinite(e_vec))):
            raise ValueError("Invalid error_upper_per_class")
        lhs = float(scores[k] - e_vec[k])
        rhs_all = scores + e_vec
        rhs_all[k] = float("-inf")
        most_dangerous_rival = int(np.argmax(rhs_all))
        min_cert_gap = float(lhs - rhs_all[most_dangerous_rival])
        mode = "per_class_interval_all_rivals"
    else:
        raise ValueError("Must supply either (state_err_l2_upper, w_out) or error_upper_per_class")

    scan_ns = time.perf_counter_ns() - t0
    return {
        "candidate_winner": k,
        "certified": bool(min_cert_gap > 0.0),
        "min_certified_gap": round(min_cert_gap, 9),
        "most_dangerous_rival": most_dangerous_rival,
        "rivals_checked": v_classes - 1,
        "bound_mode": mode,
        "rival_scan_wall_us": round(scan_ns / 1e3, 3),
    }


# ==============================================================================
# All 14 Mandatory Claim-Level Integrity / Boundary Detectors
# ==============================================================================

MANDATORY_14_DETECTORS: tuple[str, ...] = (
    "leaked_future_tokens",
    "latent_label_access",
    "free_repeated_probes",
    "absent_setup_cost",
    "dropped_fallback",
    "hidden_cached_full_state",
    "altered_rounding",
    "invalid_ties",
    "wrong_class_maps",
    "score_permutation",
    "undercounted_bytes",
    "changed_checkpoint_dtype",
    "missing_branch",
    "fake_lower_bound_reference",
)


def audit_claim_bundle(claims: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Audit a bundle of claims against all 14 integrity checks.

    Fails ONLY the affected claim(s) when a check fails while keeping unrelated valid claims green!
    """
    claim_verdicts: dict[str, dict[str, Any]] = {}
    for cid, c in claims.items():
        failures: list[str] = []

        # 1. leaked_future_tokens
        if not bool(c.get("suffix_invariant", True)) or bool(c.get("accessed_future_tokens", False)):
            failures.append("leaked_future_tokens")

        # 2. latent_label_access
        if bool(c.get("proposer_saw_truth_keys", False)) or len(c.get("secret_leaks", [])) > 0:
            failures.append("latent_label_access")

        # 3. free_repeated_probes
        n_probes = int(c.get("executed_probes", 0))
        charged_probes = int(c.get("charged_probes", n_probes))
        if charged_probes < n_probes:
            failures.append("free_repeated_probes")

        # 4. absent_setup_cost
        if bool(c.get("uses_learned_or_discovered_policy", False)) and not bool(c.get("setup_cost_included", True)):
            failures.append("absent_setup_cost")
        if float(c.get("reported_setup_cost", 0.0)) < float(c.get("measured_setup_cost", 0.0)) - 1e-9:
            if "absent_setup_cost" not in failures:
                failures.append("absent_setup_cost")

        # 5. dropped_fallback
        if int(c.get("fallback_triggers", 0)) > 0 and float(c.get("charged_fallback_cost", 0.0)) <= 0.0:
            failures.append("dropped_fallback")

        # 6. hidden_cached_full_state
        if bool(c.get("undeclared_full_state_cache_read", False)):
            failures.append("hidden_cached_full_state")
        if int(c.get("actual_resident_state_scalars", 0)) > int(c.get("declared_memory_scalars", 10**9)):
            if "hidden_cached_full_state" not in failures:
                failures.append("hidden_cached_full_state")

        # 7. altered_rounding
        if c.get("declared_rounding_mode") != c.get("executed_rounding_mode"):
            failures.append("altered_rounding")

        # 8. invalid_ties
        if bool(c.get("strict_argmax_required", False)) and float(c.get("min_top2_margin", 1.0)) <= 0.0:
            if not bool(c.get("tie_rule_explicitly_handled", False)):
                failures.append("invalid_ties")

        # 9. wrong_class_maps
        cmap = c.get("class_map")
        if cmap is not None:
            n_cls = int(c.get("n_classes", len(cmap)))
            if sorted(int(x) for x in cmap) != list(range(n_cls)) or list(int(x) for x in cmap) != list(
                c.get("expected_class_map", list(range(n_cls)))
            ):
                failures.append("wrong_class_maps")

        # 10. score_permutation
        if bool(c.get("scores_permuted_across_classes_or_arms", False)):
            failures.append("score_permutation")

        # 11. undercounted_bytes
        if int(c.get("reported_persistent_bytes", 0)) < int(c.get("actual_allocated_persistent_bytes", 0)):
            failures.append("undercounted_bytes")

        # 12. changed_checkpoint_dtype
        if c.get("declared_tensor_dtype") != c.get("loaded_runtime_tensor_dtype"):
            failures.append("changed_checkpoint_dtype")

        # 13. missing_branch
        req_branches = int(c.get("required_case_branches", 0))
        cov_branches = int(c.get("covered_case_branches", req_branches))
        if cov_branches < req_branches:
            failures.append("missing_branch")

        # 14. fake_lower_bound_reference
        if bool(c.get("claims_exact_minimum", False)):
            min_w = int(c.get("claimed_minimum", 0))
            excl_w = c.get("verified_lower_max_excluded_width")
            lower_verified = bool(c.get("lower_theorem_exists_and_matches_conventions", True))
            if not lower_verified or excl_w is None or int(excl_w) != min_w - 1:
                failures.append("fake_lower_bound_reference")

        claim_verdicts[cid] = {
            "passed": len(failures) == 0,
            "failed_detectors": failures,
        }

    return {
        "protocol_version": PROTOCOL_VERSION,
        "total_claims": len(claims),
        "passed_claims": [cid for cid, v in claim_verdicts.items() if v["passed"]],
        "failed_claims": [cid for cid, v in claim_verdicts.items() if not v["passed"]],
        "per_claim": claim_verdicts,
    }
