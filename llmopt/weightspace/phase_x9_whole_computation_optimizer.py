r"""Phase X9 Core: Common Whole-Computation Cost Accounting, Pareto Frontier & Causal Optimizer.

Every Phase X study feeds measured costs into one schema:
  total_wall_ms = D_ms + V_ms + sum_inputs(E_ms) + sum_events(U_ms + S_ms + C_ms + A_ms + R_ms)
  objective_ms  = expected_total_wall_ms
                + lambda_ms_per_mb_s * memory_mb_s
                + rho_tail * max(0.0, p95_latency_ms - slo_p95_ms)
subject to:
  peak_bytes <= capacity_cap_bytes
  valid == True (verified answers only; abstentions/failures priced explicitly).

Units:
  - D_ms, V_ms, E_ms, U_ms, S_ms, C_ms, A_ms, R_ms, p95_latency_ms, slo_p95_ms: milliseconds (ms)
  - memory_mb_s: megabyte-seconds (MB * s, 1 MB = 1,000,000 bytes)
  - lambda_ms_per_mb_s: ms / (MB * s)
  - rho_tail: dimensionless ms / ms of p95 tail excess above SLO
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class WholeComputationCostRecord:
    """Common cost record covering discovery, proof, encoding, updates, switching, query, audit & recovery."""

    method_id: str
    amortization_scope: str  # "from_scratch" | "across_inputs" | "across_families"
    D_ms: float = 0.0  # discovery / search / training setup
    V_ms: float = 0.0  # independent verification / formal proof setup
    E_ms_total: float = 0.0  # encoding across all inputs
    U_ms_total: float = 0.0  # incremental state updates
    S_ms_total: float = 0.0  # representation / policy switches
    C_ms_total: float = 0.0  # query execution
    A_ms_total: float = 0.0  # per-answer verification / audit
    R_ms_total: float = 0.0  # recovery / fallback / cold archive restore
    memory_mb_s: float | None = None
    peak_bytes: int = 0
    p95_latency_ms: float | None = None
    max_latency_ms: float | None = None
    task_id: str = "unspecified"
    measurement_kind: str = "UNSPECIFIED"
    n_inputs: int = 1
    n_events: int = 1
    valid: bool = True
    abstained: bool = False
    failure_reason: str | None = None

    @property
    def total_wall_ms(self) -> float:
        return (
            self.D_ms
            + self.V_ms
            + self.E_ms_total
            + self.U_ms_total
            + self.S_ms_total
            + self.C_ms_total
            + self.A_ms_total
            + self.R_ms_total
        )

    def objective(
        self,
        *,
        lambda_ms_per_mb_s: float = 0.5,
        rho_tail: float = 2.0,
        slo_p95_ms: float = 10.0,
        capacity_cap_bytes: int | None = None,
    ) -> float:
        if not self.valid:
            return math.inf
        if capacity_cap_bytes is not None and self.peak_bytes > capacity_cap_bytes:
            return math.inf
        mem_term = 0.0 if self.memory_mb_s is None else lambda_ms_per_mb_s * self.memory_mb_s
        tail_excess = 0.0 if self.p95_latency_ms is None else max(0.0, self.p95_latency_ms - slo_p95_ms)
        return self.total_wall_ms + mem_term + rho_tail * tail_excess

    def to_dict(
        self,
        *,
        lambda_ms_per_mb_s: float = 0.5,
        rho_tail: float = 2.0,
        slo_p95_ms: float = 10.0,
        capacity_cap_bytes: int | None = None,
    ) -> dict[str, Any]:
        d = asdict(self)
        d["total_wall_ms"] = round(self.total_wall_ms, 6)
        obj = self.objective(
            lambda_ms_per_mb_s=lambda_ms_per_mb_s,
            rho_tail=rho_tail,
            slo_p95_ms=slo_p95_ms,
            capacity_cap_bytes=capacity_cap_bytes,
        )
        d["objective_ms"] = None if not math.isfinite(obj) else round(obj, 6)
        d["feasible"] = bool(math.isfinite(obj))
        d["memory_mb_s_status"] = "UNKNOWN" if self.memory_mb_s is None else "MEASURED"
        d["p95_latency_ms_status"] = "UNKNOWN" if self.p95_latency_ms is None else "MEASURED"
        d["units"] = {
            "time": "ms",
            "memory_time": "MB*s",
            "peak_bytes": "bytes",
            "lambda_ms_per_mb_s": lambda_ms_per_mb_s,
            "rho_tail_ms_per_ms": rho_tail,
            "slo_p95_ms": slo_p95_ms,
        }
        return d


def compute_breakeven_queries(
    setup_candidate_ms: float,
    per_query_candidate_ms: float,
    setup_baseline_ms: float,
    per_query_baseline_ms: float,
) -> dict[str, Any]:
    """Compare setup difference to per-query savings.

    Explicitly enforces: if per-query savings <= 0 for a more expensive setup,
    there is NO positive break-even (returns `has_positive_breakeven=False`, `breakeven_queries=None`).
    """
    setup_diff = float(setup_candidate_ms - setup_baseline_ms)
    savings_per_q = float(per_query_baseline_ms - per_query_candidate_ms)
    if setup_diff <= 0.0 and savings_per_q >= 0.0:
        return {
            "setup_diff_ms": round(setup_diff, 6),
            "per_query_savings_ms": round(savings_per_q, 6),
            "has_positive_breakeven": True,
            "breakeven_queries": 0,
            "status": "STRICTLY_DOMINATES_FROM_Q0",
        }
    if savings_per_q <= 0.0:
        return {
            "setup_diff_ms": round(setup_diff, 6),
            "per_query_savings_ms": round(savings_per_q, 6),
            "has_positive_breakeven": False,
            "breakeven_queries": None,
            "status": "NO_POSITIVE_BREAKEVEN_NONPOSITIVE_SAVINGS",
        }
    q_star = math.ceil(setup_diff / savings_per_q)
    return {
        "setup_diff_ms": round(setup_diff, 6),
        "per_query_savings_ms": round(savings_per_q, 6),
        "has_positive_breakeven": True,
        "breakeven_queries": int(q_star),
        "status": "POSITIVE_BREAKEVEN_EXISTS",
    }


def extract_pareto_frontier(
    records: list[WholeComputationCostRecord],
    *,
    capacity_cap_bytes: int | None = None,
    require_same_task: bool = False,
) -> list[str]:
    """Return IDs of feasible valid records on the `(total_wall_ms, memory_mb_s, p95_latency_ms)` Pareto frontier.
    Unmeasured `None` metrics are treated conservatively as `+inf` during domination checks so missing values never masquerade as 0."""
    feas = [
        r
        for r in records
        if r.valid and (capacity_cap_bytes is None or r.peak_bytes <= capacity_cap_bytes)
    ]
    if require_same_task and len({r.task_id for r in feas}) > 1:
        raise ValueError("Refusing cross-task Pareto frontier comparison; pass identical task_id records.")
    frontier: list[str] = []
    for a in feas:
        va = (
            a.total_wall_ms,
            math.inf if a.memory_mb_s is None else a.memory_mb_s,
            math.inf if a.p95_latency_ms is None else a.p95_latency_ms,
        )
        dominated = False
        for b in feas:
            if a is b:
                continue
            vb = (
                b.total_wall_ms,
                math.inf if b.memory_mb_s is None else b.memory_mb_s,
                math.inf if b.p95_latency_ms is None else b.p95_latency_ms,
            )
            if all(bi <= ai for bi, ai in zip(vb, va)) and any(bi < ai for bi, ai in zip(vb, va)):
                dominated = True
                break
        if not dominated:
            frontier.append(a.method_id)
    return frontier


def select_best_feasible_method(
    records: list[WholeComputationCostRecord],
    *,
    lambda_ms_per_mb_s: float = 0.5,
    rho_tail: float = 2.0,
    slo_p95_ms: float = 10.0,
    capacity_cap_bytes: int | None = None,
) -> WholeComputationCostRecord | None:
    """Return the lowest-objective feasible valid method, or `None` if none fits within constraints."""
    best: WholeComputationCostRecord | None = None
    best_obj = math.inf
    for r in records:
        obj = r.objective(
            lambda_ms_per_mb_s=lambda_ms_per_mb_s,
            rho_tail=rho_tail,
            slo_p95_ms=slo_p95_ms,
            capacity_cap_bytes=capacity_cap_bytes,
        )
        if obj < best_obj:
            best_obj = obj
            best = r
    return best


def simulate_causal_query_stream_policy(
    policy_name: str,
    events: list[dict[str, Any]],
    *,
    method_costs: dict[str, dict[str, float]],
    capacity_cap_bytes: int = 16_000_000,
    lambda_ms_per_mb_s: float = 0.5,
    rho_tail: float = 2.0,
    slo_p95_ms: float = 10.0,
    switch_penalty_ms: float = 0.05,
) -> dict[str, Any]:
    """Simulate a causal policy (or hindsight oracle) over a stream of query events.

    Each event dict contains:
      - `input_id`: int (which ring / system instance is queried)
      - `family_id`: str (rule family for cross-family amortization)
      - `query_kind`: "answer" | "surprise_state"
      - `horizon`: int
      - `direct_ms`: float (cost to compute directly)
      - `cached_hit_ms`: float (cost on cache hit)
      - `cached_step_ms`: float (incremental rollout cost to extend cache to horizon)
      - `cached_peak_bytes`: int
      - `shortcut_available`: bool (whether a shortcut exists for this family)
      - `shortcut_verified`: bool (whether X10 verified the shortcut — invalid ones get rejected!)
      - `shortcut_D_ms`: float
      - `shortcut_V_ms`: float
      - `shortcut_E_ms`: float
      - `shortcut_C_ms`: float
      - `shortcut_A_ms`: float
      - `shortcut_peak_bytes`: int
      - `archive_recover_ms`: float (cost to recover full state on a surprise_state query after discard)
    """
    # Track causal state ONLY (no peeking ahead unless policy_name == "Hindsight_Oracle")
    discovered_families: set[str] = set()
    failed_families: set[str] = set()
    encoded_inputs_shortcut: set[tuple[str, str, int, int]] = set()
    cached_horizon: dict[tuple[str, str, int, int], int] = {}
    seen_input_counts: dict[tuple[str, str, int, int], int] = {}
    seen_family_counts: dict[str, int] = {}
    recent_query_kinds: list[str] = []
    current_mode_by_input: dict[tuple[str, str, int, int], str] = {}

    tot_D = tot_V = tot_E = tot_U = tot_S = tot_C = tot_A = tot_R = 0.0
    mem_mb_s = 0.0
    peak_bytes = 0
    per_event_lat: list[float] = []
    switches = 0
    abstentions = 0
    failed_shortcuts_rejected = 0

    if policy_name == "Hindsight_Oracle":
        hs_fam_savings_vs_best_non_sc: dict[str, float] = {}
        hs_fam_setup: dict[str, float] = {}
        hs_fam_surprise: dict[str, int] = {}
        hs_cache_h: dict[tuple[str, str, int, int], int] = {}
        for ev in events:
            fid = str(ev["family_id"])
            tid = str(ev.get("task_id", fid))
            iid = int(ev["input_id"])
            ver = int(ev.get("input_version", 0))
            ck = (fid, tid, iid, ver)
            h_ev = int(ev["horizon"])
            if ev["query_kind"] == "surprise_state":
                hs_fam_surprise[fid] = hs_fam_surprise.get(fid, 0) + 1
            elif ev["shortcut_available"] and ev["shortcut_verified"] and int(ev["shortcut_peak_bytes"]) <= capacity_cap_bytes:
                prev_h = hs_cache_h.get(ck, -1)
                lazy_c = float(ev["cached_hit_ms"]) + (float(ev["cached_step_ms"]) * (h_ev - max(0, prev_h)) if h_ev > prev_h else 0.0)
                if int(ev["cached_peak_bytes"]) <= capacity_cap_bytes:
                    hs_cache_h[ck] = max(prev_h, h_ev)
                    alt_c = min(float(ev["direct_ms"]), lazy_c)
                else:
                    alt_c = float(ev["direct_ms"])
                hs_fam_savings_vs_best_non_sc[fid] = hs_fam_savings_vs_best_non_sc.get(fid, 0.0) + max(
                    0.0, alt_c - float(ev["shortcut_C_ms"]) - float(ev["shortcut_A_ms"])
                )
                hs_fam_setup[fid] = float(ev["shortcut_D_ms"]) + float(ev["shortcut_V_ms"])
        hs_deploy_fams = {
            fid
            for fid, sav in hs_fam_savings_vs_best_non_sc.items()
            if sav > hs_fam_setup.get(fid, 0.0) + hs_fam_surprise.get(fid, 0) * 0.25
        }
    else:
        hs_deploy_fams = set()

    _ = method_costs

    for ev in events:
        iid = int(ev["input_id"])
        fid = str(ev["family_id"])
        tid = str(ev.get("task_id", fid))
        ver = int(ev.get("input_version", 0))
        ck = (fid, tid, iid, ver)
        qkind = str(ev["query_kind"])
        h_ev = int(ev["horizon"])
        seen_input_counts[ck] = seen_input_counts.get(ck, 0) + 1
        seen_family_counts[fid] = seen_family_counts.get(fid, 0) + 1
        recent_query_kinds.append(qkind)
        if len(recent_query_kinds) > 8:
            recent_query_kinds.pop(0)
        surprise_rate_hat = sum(1 for k in recent_query_kinds if k == "surprise_state") / len(recent_query_kinds)

        ev_lat = 0.0
        if qkind == "surprise_state":
            prev_h = cached_horizon.get(ck, -1)
            if ck in cached_horizon and current_mode_by_input.get(ck) in ("lazy_cache", "direct_keep"):
                if h_ev <= prev_h:
                    c_hit = float(ev["cached_hit_ms"])
                    tot_C += c_hit
                    ev_lat += c_hit
                else:
                    ext_steps = h_ev - max(0, prev_h)
                    u_c = float(ev["cached_step_ms"]) * ext_steps
                    c_hit = float(ev["cached_hit_ms"])
                    tot_U += u_c
                    tot_C += c_hit
                    ev_lat += u_c + c_hit
                    cached_horizon[ck] = h_ev
            else:
                r_cost = float(ev["archive_recover_ms"]) + (float(ev["cached_step_ms"]) * max(0, h_ev) if h_ev > max(0, prev_h) else 0.0)
                tot_R += r_cost
                ev_lat += r_cost
                cached_horizon[ck] = max(prev_h, h_ev)
            prev_m = current_mode_by_input.get(ck)
            if prev_m and prev_m != "lazy_cache":
                tot_S += switch_penalty_ms
                ev_lat += switch_penalty_ms
                switches += 1
            current_mode_by_input[ck] = "lazy_cache"
            rec_bytes = int(ev.get("recovery_peak_bytes", ev["cached_peak_bytes"]))
            peak_bytes = max(peak_bytes, int(ev["cached_peak_bytes"]), rec_bytes)
            per_event_lat.append(ev_lat)
            mem_mb_s += (peak_bytes / 1e6) * (ev_lat / 1e3)
            continue

        want_mode = "direct"
        if policy_name == "Always_Direct":
            want_mode = "direct"
        elif policy_name == "Always_Lazy_Cache":
            want_mode = "lazy_cache" if int(ev["cached_peak_bytes"]) <= capacity_cap_bytes else "direct"
        elif policy_name == "Always_Discover_Shortcut":
            want_mode = "shortcut" if (fid not in failed_families and int(ev["shortcut_peak_bytes"]) <= capacity_cap_bytes) else (
                "lazy_cache" if int(ev["cached_peak_bytes"]) <= capacity_cap_bytes else "direct"
            )
        elif policy_name == "Static_Threshold_NoHysteresis":
            if seen_family_counts[fid] >= 3 and fid not in failed_families and surprise_rate_hat < 0.3 and int(ev["shortcut_peak_bytes"]) <= capacity_cap_bytes:
                want_mode = "shortcut"
            elif seen_input_counts[ck] >= 2 and int(ev["cached_peak_bytes"]) <= capacity_cap_bytes:
                want_mode = "lazy_cache"
        elif policy_name in ("Learned_X9_Causal_Optimizer", "Heuristic_Threshold_X9_Policy"):
            est_savings = float(ev["direct_ms"]) - (float(ev["shortcut_C_ms"]) + float(ev["shortcut_A_ms"]))
            d_plus_v = float(ev["shortcut_D_ms"]) + float(ev["shortcut_V_ms"])
            prev_m = current_mode_by_input.get(ck)
            if fid in discovered_families and surprise_rate_hat < 0.45 and int(ev["shortcut_peak_bytes"]) <= capacity_cap_bytes:
                want_mode = "shortcut" if est_savings > 0.0 else ("lazy_cache" if int(ev["cached_peak_bytes"]) <= capacity_cap_bytes else "direct")
            elif (
                fid not in failed_families
                and fid not in discovered_families
                and est_savings > 0.0
                and surprise_rate_hat < 0.25
                and int(ev["shortcut_peak_bytes"]) <= capacity_cap_bytes
                and seen_family_counts[fid] >= max(3, int(math.ceil(d_plus_v / max(1e-6, est_savings * 3.0))))
                and float(ev.get("causal_predicted_remaining_family_queries", seen_family_counts[fid] * 2)) * est_savings > d_plus_v
            ):
                want_mode = "shortcut"
            elif seen_input_counts[ck] >= 2 and int(ev["cached_peak_bytes"]) <= capacity_cap_bytes:
                want_mode = "lazy_cache"
            elif prev_m == "lazy_cache" and surprise_rate_hat >= 0.35 and int(ev["cached_peak_bytes"]) <= capacity_cap_bytes:
                want_mode = "lazy_cache"
            else:
                want_mode = "direct"
        elif policy_name == "Hindsight_Oracle":
            if fid in hs_deploy_fams and int(ev["shortcut_peak_bytes"]) <= capacity_cap_bytes:
                want_mode = "shortcut"
            elif int(ev["cached_peak_bytes"]) <= capacity_cap_bytes:
                want_mode = "lazy_cache"
            else:
                want_mode = "direct"
        else:
            raise ValueError(f"Unknown policy_name={policy_name!r}")

        prev_m = current_mode_by_input.get(ck)
        if prev_m and prev_m != want_mode:
            tot_S += switch_penalty_ms
            ev_lat += switch_penalty_ms
            switches += 1

        if want_mode == "shortcut":
            if fid not in discovered_families and fid not in failed_families:
                d_c = float(ev["shortcut_D_ms"])
                v_c = float(ev["shortcut_V_ms"])
                tot_D += d_c
                tot_V += v_c
                ev_lat += d_c + v_c
                if ev["shortcut_available"] and ev["shortcut_verified"]:
                    discovered_families.add(fid)
                else:
                    failed_families.add(fid)
                    failed_shortcuts_rejected += 1
                    abstentions += 1
                    c_d = float(ev["direct_ms"])
                    tot_R += c_d
                    ev_lat += c_d
                    current_mode_by_input[ck] = "direct"
                    per_event_lat.append(ev_lat)
                    mem_mb_s += (max(peak_bytes, 128) / 1e6) * (ev_lat / 1e3)
                    continue
            if fid in discovered_families:
                if ck not in encoded_inputs_shortcut:
                    e_c = float(ev["shortcut_E_ms"])
                    tot_E += e_c
                    ev_lat += e_c
                    encoded_inputs_shortcut.add(ck)
                c_s = float(ev["shortcut_C_ms"])
                a_s = float(ev["shortcut_A_ms"])
                tot_C += c_s
                tot_A += a_s
                ev_lat += c_s + a_s
                peak_bytes = max(peak_bytes, int(ev["shortcut_peak_bytes"]))
                current_mode_by_input[ck] = "shortcut"
            else:
                c_d = float(ev["direct_ms"])
                tot_C += c_d
                ev_lat += c_d
                current_mode_by_input[ck] = "direct"
        elif want_mode == "lazy_cache":
            prev_h = cached_horizon.get(ck, -1)
            if h_ev <= prev_h:
                c_hit = float(ev["cached_hit_ms"])
                tot_C += c_hit
                ev_lat += c_hit
            else:
                ext_steps = h_ev - max(0, prev_h)
                u_c = float(ev["cached_step_ms"]) * ext_steps
                tot_U += u_c
                tot_C += float(ev["cached_hit_ms"])
                ev_lat += u_c + float(ev["cached_hit_ms"])
                cached_horizon[ck] = h_ev
            peak_bytes = max(peak_bytes, int(ev["cached_peak_bytes"]))
            current_mode_by_input[ck] = "lazy_cache"
        else:
            c_d = float(ev["direct_ms"])
            tot_C += c_d
            ev_lat += c_d
            current_mode_by_input[ck] = "direct"

        per_event_lat.append(ev_lat)
        mem_mb_s += (peak_bytes / 1e6) * (ev_lat / 1e3)

    lat_sorted = sorted(per_event_lat)
    p95_idx = min(len(lat_sorted) - 1, int(math.floor(0.95 * (len(lat_sorted) - 1)))) if lat_sorted else 0
    rec = WholeComputationCostRecord(
        method_id=policy_name,
        amortization_scope="across_families",
        D_ms=tot_D,
        V_ms=tot_V,
        E_ms_total=tot_E,
        U_ms_total=tot_U,
        S_ms_total=tot_S,
        C_ms_total=tot_C,
        A_ms_total=tot_A,
        R_ms_total=tot_R,
        memory_mb_s=mem_mb_s,
        peak_bytes=peak_bytes,
        p95_latency_ms=lat_sorted[p95_idx] if lat_sorted else 0.0,
        max_latency_ms=lat_sorted[-1] if lat_sorted else 0.0,
        n_inputs=len(seen_input_counts),
        n_events=len(events),
        valid=True,
    )
    out = rec.to_dict(
        lambda_ms_per_mb_s=lambda_ms_per_mb_s,
        rho_tail=rho_tail,
        slo_p95_ms=slo_p95_ms,
        capacity_cap_bytes=capacity_cap_bytes,
    )
    out["switches"] = switches
    out["abstentions"] = abstentions
    out["failed_shortcuts_rejected"] = failed_shortcuts_rejected
    return out
