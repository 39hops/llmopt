"""Core Typed Interfaces, Trust Boundary, 8 Costed Operators, Replaceable Controllers,
4 Typed Outcomes, and Independent Reference Verifier (`llmopt.math_engine.core`).

Enforces Build 01 architectural invariants:
  - Distinct types for `GuaranteedFeasibilityRequest` vs `SampledObservationRequest` vs
    `RelationPairRequest` vs `DirectMeasurementRequest`.
  - Strict trust boundary: `OracleGateway` accepts only legal requests and charges budgets;
    ground truth stays inside `EvaluatorVault` and never enters `AnonymousProblemView`,
    `BeliefState`, `Operator`, or `Controller`.
  - Zero hidden task IDs, family names, solution lengths, withheld answers, or geometry metadata
    exposed to any controller policy.
  - Budget timeouts (`OutcomeKind.UNKNOWN`) strictly separated from impossibility/ambiguity
    certificates (`OutcomeKind.AMBIGUOUS`, requiring two independently recomputed consistent
    worlds with divergent target answers) and model contradictions (`OutcomeKind.INCONSISTENT`).
  - Zero removable Python `assert` statements (`python -O` invariant) and zero built-in `hash()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

from llmopt.math_engine.audit_repairs import certify_two_world_ambiguity_recomputed


REPO_ROOT = Path(__file__).resolve().parents[2]
AXIOM_BUILD_DIR = REPO_ROOT.parent / "axiom" / "build-rel"


class EngineContractError(ValueError):
    """Raised on any trust-boundary, budget, or verification contract violation."""


def require_contract(cond: bool, msg: str) -> None:
    if not cond:
        raise EngineContractError(msg)


def stable_sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ==============================================================================
# 1. Distinct Request / Reply Types & Cost Vector
# ==============================================================================


@dataclass(frozen=True)
class GuaranteedFeasibilityRequest:
    """Exact deterministic feasibility query: 'Does move `edge` remain possible under `button`?'"""

    button: int
    edge: tuple[int, int]
    request_kind: str = "guaranteed_feasibility"


@dataclass(frozen=True)
class SampledObservationRequest:
    """Stochastic rollout sample (NOT a guaranteed feasibility test!).

    Absence of a transition in finite samples NEVER certifies impossibility.
    """

    button: int
    start_state: int
    reset_before: bool = False
    request_kind: str = "sampled_observation"


@dataclass(frozen=True)
class SampledObservationReply:
    next_state: int | None
    rare_outcome_flag: bool
    reset_cost_charged: float


@dataclass(frozen=True)
class RelationPairRequest:
    """Single relation/comparison probe between two anonymous elements."""

    lhs_index: int
    rhs_index: int
    request_kind: str = "relation_pair"


@dataclass(frozen=True)
class DirectMeasurementRequest:
    """Direct target measurement (permitted ONLY when problem explicitly enables it)."""

    slot: int = 0
    request_kind: str = "direct_measurement"


LegalOracleRequest = (
    GuaranteedFeasibilityRequest
    | SampledObservationRequest
    | RelationPairRequest
    | DirectMeasurementRequest
)


@dataclass(frozen=True)
class CostVector:
    probe_cost: float = 1.0
    reset_cost: float = 2.0
    direct_measurement_cost: float = 1.0
    setup_unit_cost: float = 1.0
    compute_us_weight: float = 0.001


# ==============================================================================
# 2. Anonymous Problem View & Strict Oracle Gateway (Trust Boundary)
# ==============================================================================


@dataclass(frozen=True)
class AnonymousProblemView:
    """What the solver & controller are allowed to see.

    Explicitly omits `problem_id`, `family_name`, `generator_name`, `solution_length`,
    and all ground-truth worlds/answers!
    """

    element_count: int
    action_count: int
    passive_structure: tuple[tuple[int, int], ...]
    initial_observations: tuple[tuple[str, Any, Any], ...]
    permissible_request_kinds: frozenset[str]
    target_descriptor: dict[str, Any]
    cost_vector: CostVector
    assumptions: tuple[str, ...]
    reset_semantics: str
    max_probes_budget: int
    max_time_ms_budget: float
    max_memory_bytes_budget: int
    expected_reuse_queries_q: int = 1


class EvaluatorVault:
    """Evaluator-only vault holding ground truth outside solver/controller reach."""

    def __init__(
        self,
        *,
        problem_id: str,
        family_name: str,
        ground_truth: Any,
        oracle_handler: Callable[[LegalOracleRequest], Any],
        observation_recomputer: Callable[[Any, Any], Any],
        target_recomputer: Callable[[Any], Any],
    ) -> None:
        self._problem_id = problem_id
        self._family_name = family_name
        self._ground_truth = ground_truth
        self._oracle_handler = oracle_handler
        self.observation_recomputer = observation_recomputer
        self.target_recomputer = target_recomputer

    @property
    def problem_id(self) -> str:
        return self._problem_id

    @property
    def family_name(self) -> str:
        return self._family_name

    def evaluate_true_target(self) -> Any:
        return self.target_recomputer(self._ground_truth)

    def serve_legal_request(self, req: LegalOracleRequest) -> Any:
        return self._oracle_handler(req)


class OracleGateway:
    """Restricted capability passed to operators during solving.

    Validates request type & budget before delegating to the sealed handler, logging every
    external act and exact cost without ever exposing the vault reference.
    """

    def __init__(self, view: AnonymousProblemView, handler: Callable[[LegalOracleRequest], Any]) -> None:
        self._view = view
        self._handler = handler
        self.probes_used: int = 0
        self.resets_used: int = 0
        self.total_oracle_cost: float = 0.0
        self.transcript: list[dict[str, Any]] = []

    def remaining_probes(self) -> int:
        return max(0, self._view.max_probes_budget - self.probes_used)

    def query(self, req: LegalOracleRequest) -> Any:
        req_kind = getattr(req, "request_kind", "")
        require_contract(
            req_kind in self._view.permissible_request_kinds,
            f"Forbidden request kind {req_kind!r}; permitted={sorted(self._view.permissible_request_kinds)}",
        )
        require_contract(
            self.probes_used < self._view.max_probes_budget,
            f"Oracle probe budget exhausted ({self.probes_used} >= {self._view.max_probes_budget})",
        )

        if isinstance(req, GuaranteedFeasibilityRequest):
            require_contract(0 <= req.button < self._view.action_count, "Button out of range")
            step_cost = self._view.cost_vector.probe_cost
            req_ser: dict[str, Any] = {
                "kind": req.request_kind,
                "button": req.button,
                "edge": [req.edge[0], req.edge[1]],
            }
        elif isinstance(req, SampledObservationRequest):
            require_contract(0 <= req.button < self._view.action_count, "Button out of range")
            require_contract(0 <= req.start_state < self._view.element_count, "State out of range")
            step_cost = self._view.cost_vector.probe_cost + (
                self._view.cost_vector.reset_cost if req.reset_before else 0.0
            )
            if req.reset_before:
                self.resets_used += 1
            req_ser = {
                "kind": req.request_kind,
                "button": req.button,
                "start_state": req.start_state,
                "reset_before": req.reset_before,
            }
        elif isinstance(req, RelationPairRequest):
            require_contract(
                0 <= req.lhs_index < self._view.element_count
                and 0 <= req.rhs_index < self._view.element_count,
                "Relation indices out of range",
            )
            step_cost = self._view.cost_vector.probe_cost
            req_ser = {
                "kind": req.request_kind,
                "lhs_index": req.lhs_index,
                "rhs_index": req.rhs_index,
            }
        elif isinstance(req, DirectMeasurementRequest):
            step_cost = self._view.cost_vector.direct_measurement_cost
            req_ser = {"kind": req.request_kind, "slot": req.slot}
        else:
            raise EngineContractError(f"Unsupported request type: {type(req).__name__}")

        self.probes_used += 1
        self.total_oracle_cost += step_cost
        reply = self._handler(req)
        rep_ser = (
            {
                "next_state": reply.next_state,
                "rare_outcome_flag": reply.rare_outcome_flag,
                "reset_cost_charged": reply.reset_cost_charged,
            }
            if isinstance(reply, SampledObservationReply)
            else reply
        )
        self.transcript.append(
            {
                "step": self.probes_used,
                "request": req_ser,
                "reply": rep_ser,
                "step_cost": step_cost,
            }
        )
        return reply


# ==============================================================================
# 3. Compact Belief State (96-Byte Factorized Masks + Joint Bitset + Cache Epoch)
# ==============================================================================


@dataclass
class Factorized96BMaskStore:
    """96-byte factorized local effect domains (`6` buttons x `8` codes x `uint16_t`) + 8-bit `alive`.

    Valid ONLY under conditional independence of button effects given a candidate code
    (`Domains.survives` in `scratch/leancheck/Domains.lean`).
    """

    num_buttons: int = 6
    num_codes: int = 8
    initial_mask16: int = 0xFFFE
    domains: list[list[int]] = field(default_factory=list)
    alive_mask8: int = 0xFF

    def __post_init__(self) -> None:
        m = self.initial_mask16 & 0xFFFE
        if not self.domains:
            self.domains = [[m for _ in range(self.num_codes)] for _ in range(self.num_buttons)]
        self.recompute_alive()

    def recompute_alive(self) -> int:
        live = (1 << self.num_codes) - 1
        for b in range(self.num_buttons):
            row = self.domains[b]
            for c in range(self.num_codes):
                if (row[c] & 0xFFFE) == 0:
                    live &= ~(1 << c)
        self.alive_mask8 = live
        return live

    def apply_observation_mask(self, button: int, keep_per_code: list[int]) -> int:
        if button < 0 or button >= self.num_buttons:
            self.alive_mask8 = 0
            return 0
        row = self.domains[button]
        possible = 0
        for c in range(self.num_codes):
            revised = row[c] & keep_per_code[c] & 0xFFFE
            row[c] = revised
            if revised != 0:
                possible |= 1 << c
        self.alive_mask8 &= possible
        return self.alive_mask8

    def surviving_assignment_count(self) -> int:
        total = 0
        for c in range(self.num_codes):
            if (self.alive_mask8 >> c) & 1:
                prod = 1
                for b in range(self.num_buttons):
                    prod *= self.domains[b][c].bit_count()
                total += prod
        return total

    def storage_bytes(self) -> int:
        # 6 * 8 * 2 = 96 bytes of uint16 masks + 1 byte alive bitmask = 97 bytes!
        return self.num_buttons * self.num_codes * 2 + 1


@dataclass
class ExactJointBitsetStore:
    """Exact joint bitset representation over `N` joint explanations (fallback when cross-button
    or relational coupling invalidates factorized local masks).
    """

    universe_size: int
    alive_bitset: int

    @classmethod
    def full(cls, universe_size: int) -> "ExactJointBitsetStore":
        require_contract(universe_size >= 0, "Negative universe size")
        return cls(universe_size=universe_size, alive_bitset=(1 << universe_size) - 1)

    def surviving_count(self) -> int:
        return self.alive_bitset.bit_count()

    def storage_bytes(self) -> int:
        return max(1, (self.universe_size + 7) // 8)


@dataclass
class BeliefState:
    """Solver belief state with structural sharing, bitset ambiguity tracking, cache epoch
    invalidation, resource meters, and replayable evidence log.
    """

    representation_mode: str  # "factorized_96b", "joint_bitset", "poset_closure"
    factorized_store: Factorized96BMaskStore | None = None
    joint_store: ExactJointBitsetStore | None = None
    poset_reach_bitsets: list[int] | None = None
    cache_epoch: int = 0
    cached_artifacts: dict[str, tuple[int, Any]] = field(default_factory=dict)
    evidence_log: list[dict[str, Any]] = field(default_factory=list)
    assumptions_active: list[str] = field(default_factory=list)
    remaining_probes: int = 0
    remaining_time_ms: float = 0.0

    def put_cache(self, key: str, value: Any) -> None:
        self.cached_artifacts[key] = (self.cache_epoch, value)

    def get_valid_cache(self, key: str) -> Any | None:
        entry = self.cached_artifacts.get(key)
        if entry is None:
            return None
        saved_epoch, val = entry
        if saved_epoch != self.cache_epoch:
            return None
        return val

    def invalidate_caches_on_edit(self, edit_reason: str) -> None:
        self.cache_epoch += 1
        self.evidence_log.append({"event": "cache_invalidated", "epoch": self.cache_epoch, "reason": edit_reason})

    def ambiguity_memory_bytes(self) -> int:
        total = 0
        if self.factorized_store is not None:
            total += self.factorized_store.storage_bytes()
        if self.joint_store is not None:
            total += self.joint_store.storage_bytes()
        if self.poset_reach_bitsets is not None:
            n = len(self.poset_reach_bitsets)
            total += n * max(1, (n + 7) // 8)
        return max(1, total)


# ==============================================================================
# 4. Eight Costed Operators & Four Typed Outcomes
# ==============================================================================


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    preconditions: tuple[str, ...]
    affected_target: str
    setup_cost_us: float
    per_query_cost_us: float
    peak_memory_bytes: int
    failure_modes: tuple[str, ...]
    applicable_verifier: str


STANDARD_EIGHT_OPERATORS: dict[str, OperatorSpec] = {
    "direct_enumeration": OperatorSpec(
        name="direct_enumeration",
        preconditions=("finite_explicit_universe",),
        affected_target="any_exact_finite_target",
        setup_cost_us=5.0,
        per_query_cost_us=120.0,
        peak_memory_bytes=16384,
        failure_modes=("exponential_blowup_on_large_joint_spaces", "budget_timeout"),
        applicable_verifier="Python_Exact_Reference",
    ),
    "partition_refinement": OperatorSpec(
        name="partition_refinement",
        preconditions=("finite_relation_or_transition_graph",),
        affected_target="equivalence_classes_and_transitive_closure",
        setup_cost_us=18.0,
        per_query_cost_us=4.0,
        peak_memory_bytes=4096,
        failure_modes=("stale_cache_if_edges_edited_without_epoch_bump",),
        applicable_verifier="Python_Exact_Reference",
    ),
    "transition_overlap": OperatorSpec(
        name="transition_overlap",
        preconditions=("complete_passive_directed_edge_set",),
        affected_target="candidate_coordinate_factorizations",
        setup_cost_us=220.0,
        per_query_cost_us=2.0,
        peak_memory_bytes=8192,
        failure_modes=("non_shift_graph_returns_none", "short_stream_twist_ambiguity"),
        applicable_verifier="Lean4_Kernel (Overlap.lean / Parallel.lean) + Python_Exact_Reference",
    ),
    "discovered_move_equivalence": OperatorSpec(
        name="discovered_move_equivalence",
        preconditions=("calibration_response_signatures_or_rival_codes",),
        affected_target="proxy_actuation_and_deployment_transfer",
        setup_cost_us=95.0,
        per_query_cost_us=6.0,
        peak_memory_bytes=4096,
        failure_modes=("coarse_calibration_menu_collapses_classes", "post_calibration_coordinate_shift"),
        applicable_verifier="Python_Exact_Reference",
    ),
    "counterexample_search": OperatorSpec(
        name="counterexample_search",
        preconditions=("candidate_shortcut_or_transfer_class_or_proof_bridge",),
        affected_target="drift_alarm_cycle_witness_or_lemma_refutation",
        setup_cost_us=15.0,
        per_query_cost_us=12.0,
        peak_memory_bytes=4096,
        failure_modes=("bounded_probe_cap_leaves_shift_unresolved",),
        applicable_verifier="Python_Exact_Reference",
    ),
    "representation_change": OperatorSpec(
        name="representation_change",
        preconditions=("verified_structural_precondition_or_counterexample_trigger",),
        affected_target="belief_store_96b_vs_joint_bitset_vs_compiled_table_vs_dag",
        setup_cost_us=45.0,
        per_query_cost_us=0.5,
        peak_memory_bytes=32768,
        failure_modes=("linked_factors_break_96b_independence_requiring_joint_fallback",),
        applicable_verifier="Lean4_Kernel (Domains.lean / Build01Certs) + Python_Exact_Reference",
    ),
    "observation_selection": OperatorSpec(
        name="observation_selection",
        preconditions=("non_empty_permissible_oracle_requests", "remaining_probe_budget>=1"),
        affected_target="next_informative_oracle_request",
        setup_cost_us=8.0,
        per_query_cost_us=18.0,
        peak_memory_bytes=2048,
        failure_modes=("over_planning_loses_at_Q1_when_direct_probe_is_cheaper",),
        applicable_verifier="Python_Exact_Reference",
    ),
    "exact_checking": OperatorSpec(
        name="exact_checking",
        preconditions=("candidate_answer_or_two_worlds_or_contradiction_witness",),
        affected_target="final_certified_outcome",
        setup_cost_us=10.0,
        per_query_cost_us=25.0,
        peak_memory_bytes=8192,
        failure_modes=("verifier_rejection_blocks_promotion",),
        applicable_verifier="Python_Exact_Reference + Lean4_Kernel + Axiom_Interface11",
    ),
}


class OutcomeKind(str, Enum):
    ANSWER = "ANSWER"
    AMBIGUOUS = "AMBIGUOUS"
    UNKNOWN = "UNKNOWN"
    INCONSISTENT = "INCONSISTENT"


@dataclass
class EngineOutcome:
    kind: OutcomeKind
    answer: Any = None
    assumptions: list[str] = field(default_factory=list)
    derivation: dict[str, Any] = field(default_factory=dict)
    ambiguous_witness: dict[str, Any] | None = None
    inconsistency_witness: dict[str, Any] | None = None
    unknown_reason: str | None = None
    sampled_estimates: dict[str, Any] | None = None
    sampled_uncertainty: dict[str, Any] | None = None
    verifier_backend: str = "Pending"
    verified: bool = False
    operators_invoked: list[str] = field(default_factory=list)
    controller_name: str = "direct"
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "answer": self.answer,
            "assumptions": self.assumptions,
            "derivation": self.derivation,
            "ambiguous_witness": self.ambiguous_witness,
            "inconsistency_witness": self.inconsistency_witness,
            "unknown_reason": self.unknown_reason,
            "sampled_estimates": self.sampled_estimates,
            "sampled_uncertainty": self.sampled_uncertainty,
            "verifier_backend": self.verifier_backend,
            "verified": self.verified,
            "operators_invoked": self.operators_invoked,
            "controller_name": self.controller_name,
            "metrics": self.metrics,
        }


# ==============================================================================
# 5. Read-Only Axiom Interface 11 Bridge & Independent Reference Verifier
# ==============================================================================


PINNED_AXIOM_INTERFACE_VERSION = 11
PINNED_AXIOM_GIT_SHA = "69c6c0babffbf363ed2ea2db13217552e8ac08f8"
LEGAL_AXIOM_INTERFACE11_CLASSIFICATIONS = frozenset(
    {
        "EXACT_IDENTITY",
        "CONDITIONAL_IDENTITY",
        "NOT_EQUIVALENT",
        "UNRESOLVED",
    }
)


class AxiomInterface11Bridge:
    """Read-only bridge to sibling `../axiom/build-rel/axiom_sym` (`INTERFACE_VERSION == 11`).

    Validates ONLY the symbolic polynomial/rational equivalence subset that `axiom_sym` actually
    checks, leaving `../axiom` completely untouched. Enforces exact literal classification
    semantics (`cls_str == "EXACT_IDENTITY"` ONLY for unconditional equivalence; keeps
    `CONDITIONAL_IDENTITY` separate with its domain obligations; fails closed on `NOT_EQUIVALENT`,
    `UNRESOLVED`, malformed responses, non-integer/mismatched `INTERFACE_VERSION`, or mismatched
    `GIT_SHA` when present).
    """

    def __init__(self, *, require_pinned_git_sha: bool = False) -> None:
        self._mod: Any | None = None
        self.available: bool = False
        self.interface_version: int = 0
        self.axiom_git_sha: str | None = None
        self.module_basename: str | None = None
        self.module_sha256: str | None = None
        self.unavailable_reason: str = ""
        if AXIOM_BUILD_DIR.is_dir():
            added_sys_path = False
            if str(AXIOM_BUILD_DIR) not in sys.path:
                sys.path.insert(0, str(AXIOM_BUILD_DIR))
                added_sys_path = True
            try:
                import axiom_sym as ax  # type: ignore[import-not-found]

                version = getattr(ax, "INTERFACE_VERSION", None)
                if type(version) is not int or version != PINNED_AXIOM_INTERFACE_VERSION:
                    self.unavailable_reason = "unsupported_axiom_interface"
                    return

                raw_git_sha = getattr(ax, "GIT_SHA", None)
                if raw_git_sha is not None:
                    if type(raw_git_sha) is not str or raw_git_sha != PINNED_AXIOM_GIT_SHA:
                        self.unavailable_reason = "unsupported_axiom_git_sha"
                        return
                    self.axiom_git_sha = raw_git_sha
                elif require_pinned_git_sha:
                    self.unavailable_reason = "missing_axiom_git_sha"
                    return

                if not callable(getattr(ax, "classify_functional_equivalence", None)):
                    self.unavailable_reason = "classify_functional_equivalence_missing"
                    return

                mod_file = getattr(ax, "__file__", None)
                if type(mod_file) is str and Path(mod_file).is_file():
                    mp = Path(mod_file).resolve()
                    self.module_basename = mp.name
                    self.module_sha256 = hashlib.sha256(mp.read_bytes()).hexdigest()

                self.interface_version = version
                self._mod = ax
                self.available = True
            except Exception as exc:
                self.unavailable_reason = f"{type(exc).__name__}:{exc}"
                if added_sys_path and str(AXIOM_BUILD_DIR) in sys.path:
                    sys.path.remove(str(AXIOM_BUILD_DIR))
        else:
            self.unavailable_reason = "sibling_axiom_build_rel_not_present"

    def check_polynomial_equivalence(
        self, lhs_expr: str, rhs_expr: str, variables: list[str]
    ) -> dict[str, Any]:
        if (
            type(lhs_expr) is not str
            or not lhs_expr.strip()
            or type(rhs_expr) is not str
            or not rhs_expr.strip()
            or not isinstance(variables, (list, tuple))
            or len(variables) == 0
            or any(type(v) is not str or not v.strip() for v in variables)
        ):
            return {
                "backend": "Invalid_Input",
                "axiom_available": self.available,
                "classification": "INVALID_INPUT",
                "valid_response": False,
                "is_conditional_identity": False,
                "extra_conditions_required": [],
                "lhs_domain_conditions": [],
                "rhs_domain_conditions": [],
                "verified_by_axiom": False,
                "proof_boundary_status": {
                    "python_only_executed": False,
                    "lean_kernel_executed": False,
                    "axiom_cpp_executed": False,
                },
            }

        if (
            not self.available
            or self.interface_version != PINNED_AXIOM_INTERFACE_VERSION
            or self._mod is None
            or not callable(getattr(self._mod, "classify_functional_equivalence", None))
        ):
            return {
                "backend": "Pending",
                "axiom_available": False,
                "reason": self.unavailable_reason or "classify_functional_equivalence_missing",
                "classification": "UNAVAILABLE",
                "valid_response": False,
                "is_conditional_identity": False,
                "extra_conditions_required": [],
                "lhs_domain_conditions": [],
                "rhs_domain_conditions": [],
                "verified_by_axiom": False,
                "proof_boundary_status": {
                    "python_only_executed": False,
                    "lean_kernel_executed": False,
                    "axiom_cpp_executed": False,
                },
            }

        try:
            res = self._mod.classify_functional_equivalence(lhs_expr, rhs_expr, list(variables))
        except Exception as exc:
            return {
                "backend": f"Axiom_Interface{self.interface_version}",
                "axiom_available": True,
                "classification": "INVALID_RESPONSE",
                "error": f"{type(exc).__name__}",
                "valid_response": False,
                "is_conditional_identity": False,
                "extra_conditions_required": [],
                "lhs_domain_conditions": [],
                "rhs_domain_conditions": [],
                "verified_by_axiom": False,
                "proof_boundary_status": {
                    "python_only_executed": False,
                    "lean_kernel_executed": False,
                    "axiom_cpp_executed": True,
                },
            }

        raw_cls = getattr(res, "classification", None)
        valid_cls = type(raw_cls) is str and raw_cls in LEGAL_AXIOM_INTERFACE11_CLASSIFICATIONS
        cls_str = raw_cls if valid_cls else "INVALID_RESPONSE"

        raw_extra = getattr(res, "extra_conditions_required", [])
        raw_lhs_cond = getattr(res, "lhs_domain_conditions", [])
        raw_rhs_cond = getattr(res, "rhs_domain_conditions", [])
        extra_conds = [str(c) for c in raw_extra] if isinstance(raw_extra, (list, tuple)) else None
        lhs_conds = [str(c) for c in raw_lhs_cond] if isinstance(raw_lhs_cond, (list, tuple)) else None
        rhs_conds = [str(c) for c in raw_rhs_cond] if isinstance(raw_rhs_cond, (list, tuple)) else None
        if extra_conds is None or lhs_conds is None or rhs_conds is None:
            cls_str = "INVALID_RESPONSE"
            valid_cls = False
            extra_conds = extra_conds or []
            lhs_conds = lhs_conds or []
            rhs_conds = rhs_conds or []

        raw_diff = getattr(res, "witness_abs_diff", 0.0)
        witness_diff = float(raw_diff) if isinstance(raw_diff, (int, float)) and type(raw_diff) is not bool else 0.0
        raw_pt = getattr(res, "witness_point", {})
        witness_pt = {str(k): float(v) for k, v in raw_pt.items()} if isinstance(raw_pt, dict) else {}

        # Interface 11 classify_functional_equivalence uses identity labels:
        # ONLY literal "EXACT_IDENTITY" with zero extra domain obligations counts as unconditional verification.
        is_exact = valid_cls and cls_str == "EXACT_IDENTITY" and len(extra_conds) == 0
        is_cond = valid_cls and cls_str == "CONDITIONAL_IDENTITY"

        return {
            "backend": f"Axiom_Interface{self.interface_version}",
            "axiom_available": True,
            "axiom_git_sha": self.axiom_git_sha,
            "module_basename": self.module_basename,
            "module_sha256": self.module_sha256,
            "classification": cls_str,
            "valid_response": valid_cls,
            "is_conditional_identity": is_cond,
            "extra_conditions_required": extra_conds,
            "lhs_domain_conditions": lhs_conds,
            "rhs_domain_conditions": rhs_conds,
            "witness_abs_diff": witness_diff,
            "witness_point": witness_pt,
            "verified_by_axiom": is_exact,
            "proof_boundary_status": {
                "python_only_executed": False,
                "lean_kernel_executed": False,
                "axiom_cpp_executed": True,
            },
        }


class ReferenceVerifier:
    """Independent trusted reference checker outside controller/policy mutation.

    A verifier failure NEVER silently becomes success: any malformed certificate raises
    `EngineContractError` and leaves `outcome.verified = False`.
    """

    def __init__(self) -> None:
        self.axiom = AxiomInterface11Bridge()

    def verify_outcome(
        self,
        outcome: EngineOutcome,
        *,
        domain_answer_checker: Callable[[EngineOutcome], tuple[bool, str, str]] | None = None,
        two_world_hooks: dict[str, Any] | None = None,
        contradiction_checker: Callable[[dict[str, Any]], bool] | None = None,
    ) -> EngineOutcome:
        t0 = time.perf_counter_ns()
        outcome.verified = False

        if outcome.kind == OutcomeKind.ANSWER:
            require_contract(len(outcome.assumptions) > 0, "ANSWER requires explicit assumptions")
            require_contract(domain_answer_checker is not None, "ANSWER requires independent domain checker")
            assert_ok, backend_label, detail = domain_answer_checker(outcome)
            require_contract(assert_ok, f"Independent ANSWER verification failed: {detail}")
            outcome.verifier_backend = backend_label
            outcome.verified = True

        elif outcome.kind == OutcomeKind.AMBIGUOUS:
            require_contract(outcome.ambiguous_witness is not None, "AMBIGUOUS requires two-world witness")
            require_contract(two_world_hooks is not None, "AMBIGUOUS requires domain recomputation hooks")
            wit = outcome.ambiguous_witness
            cert = certify_two_world_ambiguity_recomputed(
                problem_id=str(two_world_hooks.get("problem_id", "anonymous_problem")),
                target_fn_name=str(two_world_hooks["target_fn_name"]),
                requested_observations=list(two_world_hooks["requested_observations"]),
                expected_observation_responses=dict(two_world_hooks["expected_observation_responses"]),
                world_a=dict(wit["world_a"]),
                world_b=dict(wit["world_b"]),
                recompute_observation_fn=two_world_hooks["recompute_observation_fn"],
                recompute_target_fn=two_world_hooks["recompute_target_fn"],
                min_required_observations=int(two_world_hooks.get("min_required_observations", 0)),
            )
            outcome.ambiguous_witness = {**wit, "independent_certificate": cert}
            outcome.verifier_backend = "Python_Exact_Reference"
            outcome.verified = True

        elif outcome.kind == OutcomeKind.INCONSISTENT:
            require_contract(
                outcome.inconsistency_witness is not None,
                "INCONSISTENT requires concrete contradiction witness",
            )
            require_contract(
                contradiction_checker is not None,
                "INCONSISTENT requires independent contradiction checker",
            )
            require_contract(
                contradiction_checker(outcome.inconsistency_witness),
                f"Contradiction witness failed independent check: {outcome.inconsistency_witness}",
            )
            outcome.verifier_backend = "Python_Exact_Reference"
            outcome.verified = True

        elif outcome.kind == OutcomeKind.UNKNOWN:
            require_contract(
                bool(outcome.unknown_reason),
                "UNKNOWN outcome requires explicit non-empty unknown_reason",
            )
            if outcome.sampled_estimates is not None or outcome.sampled_uncertainty is not None:
                require_contract(
                    outcome.sampled_estimates is not None and outcome.sampled_uncertainty is not None,
                    "Sampled environments must populate sampled_estimates AND sampled_uncertainty separately",
                )
            outcome.verifier_backend = "Python_Exact_Reference"
            outcome.verified = True

        else:
            raise EngineContractError(f"Unknown OutcomeKind: {outcome.kind}")

        verify_us = (time.perf_counter_ns() - t0) / 1e3
        outcome.metrics["verifier_wall_us"] = round(verify_us, 3)
        return outcome
