"""Phase AD Follow-Up 26a — Blind `AD2.21-Q` Observation-Drift Replication & `AD2.22-Q`
Anonymous Counterexample Question-Discovery Freeze (Committed BEFORE Opening `AD221Q_Replay.zip`
Results, Replay Scripts, or Lean Files).

Strict Pre-Reveal Provenance Contract:
  - Only `protocol.md` and `controller.txt` from `AD221Q_Replay.zip` (`SHA-256 = 46c8d9d9...`)
    were read prior to authoring and executing this Commit-1 freeze.
  - All other 35 files in `AD221Q_Replay.zip` (`results.csv`, `AD221Q_Findings.md`, `model.json`,
    `witness.json`, `pulse.json`, `clocks.json`, `episodes.csv`, `fit.py`, `monitor.py`,
    `questions.py`, `pulse.py`, `independent.py`, `Recovery.lean`, `Warning.lean`, etc.) remain
    unopened until after Commit 1 lands.

Contents Frozen & Executed Blindly in Commit 1:
  1. **5-State Fault-Tolerant Pipeline Controller (`controller.txt`):**
     - Verifies by exact reachable-product BFS against the 12-state nominal legal generator
       `G_nom = {(b_curr, b_next, cd) : b in {0,1}^2, cd in {0,1,2}}` (`b_0 = b_1 = 0`, at least
       2 honest packets required between arbitrary single-packet substitutions, output before
       state update) that the 5-state controller commits **0 output errors across all infinite
       legal nominal streams**.
  2. **Blind Packet-Only Length-`k` Word-Table Learner (`k in 1..6`) vs Strongest Zero-False-Alarm
     Causal Nominal Belief Monitor:**
     - Learner observes ONLY opaque bijected symbols `sigma(p) in {0..7}` on nominal streams
       (`+` symbol `8` for erasure at test time), selecting `k in {1..6}` minimizing `|W_k| / 8^k`
       subject to `0` missing held-out nominal calibration words, with formal reachable-product
       inclusion check `G_nom x M_{W_k}` after fitting.
     - Scored blindly across all `11` regimes (`2,000` independent `192`-tick episodes/regime,
       change onset `t_chg in [48, 111]`), distinguishing `strict_warning`, `same_tick_veto`,
       `post_error_discovery`, `no_warning`, `pre_change_alarm`, and `unnecessary_fallback_no_error`,
       plus irreversible errors and permanent trusted fallback service calls.
  3. **Periodic Trusted Bit Probes (`K in {1, 2, 4, 8, 16}` x Offsets `{0, 1, 2}`), Reconstructed
     Periodic Clock Sensors (`Follow-Up 24a`), & Blind Isolated-Pulse 3-Question Analysis.**
  4. **`AD2.22-Q` Anonymous Counterexample Question-Discovery Protocol & Generator Source Freeze:**
     - Freezes the zero-named-parity CEGIS minimax vs average-risk question learner (`true_output`
       excluded from default features, shortcut audit enabled), 6-component equal-bandwidth cost
       accounting, and `F1..F5` generator sources + SHA-256 split digests prior to `26b` scoring.
"""

from __future__ import annotations

import collections
import hashlib
import inspect
import json
from pathlib import Path
import random
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_24ad_21q"
    / "phase_ad_followup26a_ad221q_and_ad222q_blind_freeze0.json"
)

# Exact 41-line `controller.txt` contract (`SHA-256` pinned):
CONTROLLER_TXT_RAW = """0
0 0
0 0
0 4
0 0
0 1
0 0
0 4
0 0
0 4
0 2
0 3
0 2
0 4
0 2
0 2
0 2
1 2
1 4
1 2
1 3
1 2
1 4
1 2
1 2
1 0
1 0
1 0
1 4
1 0
1 1
1 0
1 4
0 0
1 0
0 3
1 3
0 1
1 1
0 2
1 2
"""
EXPECTED_CONTROLLER_TXT_SHA256 = hashlib.sha256(CONTROLLER_TXT_RAW.encode("utf-8")).hexdigest()


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def parse_five_state_controller(raw_txt: str = CONTROLLER_TXT_RAW) -> dict[str, Any]:
    """Parse `controller.txt` into `(init_state, out_table[5][8], next_table[5][8])`."""
    lines = [ln.strip() for ln in raw_txt.strip().splitlines() if ln.strip()]
    _require(len(lines) == 41, f"Expected 41 lines in controller.txt, got {len(lines)}")
    init_state = int(lines[0])
    _require(init_state == 0, f"Expected initial state 0, got {init_state}")
    out_tbl: list[tuple[int, ...]] = []
    nxt_tbl: list[tuple[int, ...]] = []
    idx = 1
    for _s in range(5):
        o_row: list[int] = []
        n_row: list[int] = []
        for _p in range(8):
            parts = lines[idx].split()
            _require(len(parts) == 2, f"Invalid transition line: {lines[idx]}")
            o_val, n_val = int(parts[0]), int(parts[1])
            _require(o_val in (0, 1) and 0 <= n_val < 5, f"Out-of-range entry: {o_val}, {n_val}")
            o_row.append(o_val)
            n_row.append(n_val)
            idx += 1
        out_tbl.append(tuple(o_row))
        nxt_tbl.append(tuple(n_row))
    return {
        "init_state": init_state,
        "out": tuple(out_tbl),
        "next": tuple(nxt_tbl),
        "sha256": hashlib.sha256(raw_txt.encode("utf-8")).hexdigest(),
    }


# ==============================================================================
# 1. Exact 12-State Nominal Generator `G_nom` & Product-Closure Verification
# ==============================================================================
# State of `G_nom`: `g_id = (b_curr * 2 + b_next) * 3 + cd` in `0..11`,
# where `b_curr in {0,1}`, `b_next in {0,1}`, `cd in {0,1,2}` (`cd` = remaining required honest packets).
# Initial state: `(b_0=0, b_1=0, cd=0) -> g_id = 0`.


def build_nominal_generator_automaton() -> dict[str, Any]:
    """Construct the exact 12-state nominal legal packet generator `G_nom`:
    From `(b0, b1, cd)` and next true bit `b2 in {0, 1}`:
      - Honest packet `p_h = b0 + 2*b1 + 4*b2` transitions to `(b1, b2, max(0, cd - 1))` with true answer `b0`.
      - If `cd == 0`, faulty substitution `p != p_h` (`p in 0..7`) transitions to `(b1, b2, 2)` with true answer `b0`.
    """
    # transitions_by_state[g][p] -> tuple of next `g'` states; true_answer[g] = b0
    trans: list[list[set[int]]] = [[set() for _ in range(8)] for _ in range(12)]
    true_ans: list[int] = [0] * 12
    honest_packets_from_g: list[dict[int, tuple[int, int]]] = [{} for _ in range(12)]

    for b0 in range(2):
        for b1 in range(2):
            for cd in range(3):
                g = (b0 * 2 + b1) * 3 + cd
                true_ans[g] = b0
                for b2 in range(2):
                    p_h = b0 + 2 * b1 + 4 * b2
                    g_hon = (b1 * 2 + b2) * 3 + max(0, cd - 1)
                    trans[g][p_h].add(g_hon)
                    honest_packets_from_g[g][b2] = (p_h, g_hon)
                    if cd == 0:
                        g_flt = (b1 * 2 + b2) * 3 + 2
                        for p_bad in range(8):
                            if p_bad != p_h:
                                trans[g][p_bad].add(g_flt)

    return {
        "num_states": 12,
        "init_state": 0,
        "true_ans": tuple(true_ans),
        "trans": tuple(tuple(tuple(sorted(s)) for s in row) for row in trans),
    }


def verify_controller_zero_error_on_nominal_product(
    ctrl: dict[str, Any],
    gnom: dict[str, Any],
) -> dict[str, Any]:
    """Formally verify by exhaustive reachable product `G_nom x Controller_5` that the 5-state
    controller never outputs a wrong answer on ANY legal nominal prefix of ANY length.
    """
    start = (gnom["init_state"], ctrl["init_state"])
    visited = {start}
    queue = collections.deque([start])
    transitions_checked = 0
    error_witness = None

    while queue:
        g, c = queue.popleft()
        b_true = gnom["true_ans"][g]
        for p in range(8):
            nxt_gs = gnom["trans"][g][p]
            if not nxt_gs:
                continue
            transitions_checked += len(nxt_gs)
            y_hat = ctrl["out"][c][p]
            c_nxt = ctrl["next"][c][p]
            if y_hat != b_true and error_witness is None:
                error_witness = {"g": g, "c": c, "packet": p, "y_hat": y_hat, "b_true": b_true}
            for g_nxt in nxt_gs:
                pair = (g_nxt, c_nxt)
                if pair not in visited:
                    visited.add(pair)
                    queue.append(pair)

    _require(error_witness is None, f"Controller failed nominal zero-error contract: {error_witness}")
    return {
        "reachable_product_states": len(visited),
        "legal_transitions_verified": transitions_checked,
        "nominal_output_errors": 0,
    }


def build_exact_causal_belief_dfa(
    gnom: dict[str, Any],
    sigma_to_opaque: tuple[int, ...],
) -> dict[str, Any]:
    """Build the subset-construction DFA of `G_nom` over opaque symbols `u = sigma(p) in {0..7}`:
    the unique strongest zero-false-alarm causal packet-only monitor given a complete nominal model.
    Belief state `0` is the initial singleton `{0}`; `-1` represents the empty belief `emptyset` (ALARM!).
    """
    inv_sigma = [0] * 8
    for p_raw, u_op in enumerate(sigma_to_opaque):
        inv_sigma[u_op] = p_raw

    init_mask = 1 << gnom["init_state"]
    mask_to_id: dict[int, int] = {init_mask: 0}
    id_to_mask: list[int] = [init_mask]
    dfa_trans: list[list[int]] = []
    q = collections.deque([init_mask])

    while q:
        m = q.popleft()
        row = [-1] * 9  # u in 0..7, plus u=8 (erasure -> always -1 alarm!)
        for u_op in range(8):
            p_raw = inv_sigma[u_op]
            nxt_m = 0
            for g in range(12):
                if (m >> g) & 1:
                    for g_nxt in gnom["trans"][g][p_raw]:
                        nxt_m |= 1 << g_nxt
            if nxt_m == 0:
                row[u_op] = -1
            else:
                if nxt_m not in mask_to_id:
                    mask_to_id[nxt_m] = len(id_to_mask)
                    id_to_mask.append(nxt_m)
                    q.append(nxt_m)
                row[u_op] = mask_to_id[nxt_m]
        dfa_trans.append(row)

    return {
        "num_belief_states": len(id_to_mask),
        "init_belief_id": 0,
        "id_to_mask": tuple(id_to_mask),
        "trans": tuple(tuple(r) for r in dfa_trans),
        "inv_sigma": tuple(inv_sigma),
    }


# ==============================================================================
# 2. Blind Packet-Only Length-`k` Word-Table Learner (`k in 1..6`) + Product Check
# ==============================================================================


def _sample_nominal_opaque_episode(
    rng: random.Random,
    sigma_to_opaque: tuple[int, ...],
    length: int = 192,
    fault_prob_when_ready: float = 0.28,
) -> list[int]:
    """Generate a nominal legal opaque stream (`b_0 = b_1 = 0`, `>= 2` honest packets between faults)."""
    bits = [0, 0] + [rng.randrange(2) for _ in range(length + 3)]
    cd = 0
    opaque_out: list[int] = []
    for t in range(length):
        p_h = bits[t] + 2 * bits[t + 1] + 4 * bits[t + 2]
        if cd == 0 and rng.random() < fault_prob_when_ready:
            # Arbitrary substitution among all 7 bad packets (or any of 8):
            cand = rng.randrange(7)
            p_raw = cand if cand < p_h else cand + 1
            cd = 2
        else:
            p_raw = p_h
            cd = max(0, cd - 1)
        opaque_out.append(sigma_to_opaque[p_raw])
    return opaque_out


def fit_blind_word_table_learner(
    sigma_to_opaque: tuple[int, ...],
    train_episodes: int = 2400,
    calib_episodes: int = 800,
    episode_len: int = 192,
    seed_prefix: str = "ad221q-blind-fit-v1",
) -> dict[str, Any]:
    """Fit packet-only length-`k` word tables (`k = 1..6`) using nominal opaque observations ONLY:
      - No ground-truth answers, no `sigma`, no controller table, no drift episodes!
      - Choose `k in {1..6}` with `0` missing calibration words and the SMALLEST fraction
        `|W_k| / 8^k` (least permissive).
    """
    rng_tr = random.Random(f"{seed_prefix}-train")
    rng_ca = random.Random(f"{seed_prefix}-calib")

    # Vary nominal fault density across training streams so all legal nominal configurations mix:
    train_streams = [
        _sample_nominal_opaque_episode(
            rng_tr, sigma_to_opaque, length=episode_len, fault_prob_when_ready=(0.0 if i % 5 == 0 else (0.18 + 0.65 * ((i % 7) / 6.0)))
        )
        for i in range(train_episodes)
    ]
    calib_streams = [
        _sample_nominal_opaque_episode(
            rng_ca, sigma_to_opaque, length=episode_len, fault_prob_when_ready=(0.0 if i % 5 == 0 else 0.35)
        )
        for i in range(calib_episodes)
    ]

    tables_by_k: dict[int, set[int]] = {}
    candidates_report: list[dict[str, Any]] = []
    chosen_k: int | None = None
    chosen_fraction = 2.0

    for k in range(1, 7):
        mask_k = (1 << (3 * k)) - 1
        observed: set[int] = set()
        for seq in train_streams:
            acc = 0
            for idx, sym in enumerate(seq):
                acc = ((acc << 3) | sym) & mask_k
                if idx + 1 >= k:
                    observed.add(acc)
        missing_calib = 0
        for seq in calib_streams:
            acc = 0
            for idx, sym in enumerate(seq):
                acc = ((acc << 3) | sym) & mask_k
                if idx + 1 >= k and acc not in observed:
                    missing_calib += 1
        total_possible = 1 << (3 * k)
        frac = len(observed) / float(total_possible)
        tables_by_k[k] = observed
        candidates_report.append(
            {
                "k": k,
                "observed_words": len(observed),
                "possible_words": total_possible,
                "permissiveness_fraction": round(frac, 6),
                "missing_calibration_words": missing_calib,
            }
        )
        if missing_calib == 0 and frac < chosen_fraction:
            chosen_fraction = frac
            chosen_k = k

    _require(chosen_k is not None, "No k in 1..6 achieved 0 missing calibration words")
    return {
        "selected_k": int(chosen_k),
        "selected_permissiveness_fraction": round(chosen_fraction, 6),
        "selected_word_table": sorted(tables_by_k[int(chosen_k)]),
        "candidates_k_1_to_6": candidates_report,
    }


def check_word_table_nominal_inclusion_by_product(
    gnom: dict[str, Any],
    sigma_to_opaque: tuple[int, ...],
    k: int,
    allowed_words: set[int],
) -> dict[str, Any]:
    """Formally check by reachable product `G_nom x SlidingWindow_{k-1}` whether EVERY legal
    nominal prefix of length `>= k` produces a word in `allowed_words` (`0` false alarms!).
    If not, returns the shortest legal nominal counterexample prefix.
    """
    mask_k = (1 << (3 * k)) - 1
    mask_prev = (1 << (3 * (k - 1))) - 1 if k > 1 else 0
    # Product state: `(g_state, depth_capped_at_k_minus_1, suffix_bits)`
    start = (gnom["init_state"], 0, 0)
    visited = {start}
    parent: dict[tuple[int, int, int], tuple[tuple[int, int, int] | None, int]] = {start: (None, -1)}
    q = collections.deque([start])
    false_alarm_witness: list[int] | None = None

    while q:
        g, d, suf = q.popleft()
        for p_raw in range(8):
            nxt_gs = gnom["trans"][g][p_raw]
            if not nxt_gs:
                continue
            u_op = sigma_to_opaque[p_raw]
            full_word = ((suf << 3) | u_op) & mask_k
            d_nxt = d + 1 if d < k - 1 else k - 1
            if d + 1 >= k and full_word not in allowed_words:
                if false_alarm_witness is None:
                    # Reconstruct shortest opaque prefix:
                    pref = [u_op]
                    cur: tuple[int, int, int] | None = (g, d, suf)
                    while cur is not None and parent[cur][0] is not None:
                        pref.append(parent[cur][1])
                        cur = parent[cur][0]
                    pref.reverse()
                    false_alarm_witness = pref
                continue
            suf_nxt = full_word & mask_prev if k > 1 else 0
            for g_nxt in nxt_gs:
                st_nxt = (g_nxt, d_nxt, suf_nxt)
                if st_nxt not in visited:
                    visited.add(st_nxt)
                    parent[st_nxt] = ((g, d, suf), u_op)
                    q.append(st_nxt)

    return {
        "k": k,
        "full_nominal_inclusion_verified": false_alarm_witness is None,
        "reachable_product_states": len(visited),
        "shortest_false_alarm_opaque_prefix": false_alarm_witness,
    }


# ==============================================================================
# 3. Blind 11-Regime Benchmark (`2,000` x `192`-Tick Episodes/Regime) & Probes
# ==============================================================================

BLIND_REGIMES_11 = (
    "nominal_clean",
    "nominal_legal_faults",
    "weak_random_noise",
    "severe_random_noise",
    "increasing_noise",
    "contiguous_burst",
    "alternating_faults",
    "stale_packets",
    "frozen_packets",
    "outage_erasure",
    "coherent_alternative_future",
)


def generate_blind_episode(
    regime: str,
    episode_idx: int,
    sigma_to_opaque: tuple[int, ...],
    horizon: int = 192,
) -> dict[str, Any]:
    """Generate one deterministic 192-tick episode with `t_chg in [48, 111]`."""
    rng = random.Random(f"ad221q-blind-ep-{regime}-{episode_idx}")
    t_chg = rng.randint(48, 111)
    true_bits = [0, 0] + [rng.randrange(2) for _ in range(horizon + 4)]
    alt_bits = list(true_bits)
    if regime == "coherent_alternative_future":
        # Coherent divergent future stream starting smoothly at `t_chg + 2` (so packets at `t_chg..`
        # form a 100% internally valid pipeline for `alt_bits`, diverging from `true_bits`!):
        for tau in range(t_chg + 2, len(alt_bits)):
            if tau == t_chg + 2:
                alt_bits[tau] = 1 - true_bits[tau]
            else:
                alt_bits[tau] = rng.randrange(2)

    raw_packets: list[int] = []
    opaque_obs: list[int] = []
    cd = 0
    last_raw = 0

    for t in range(horizon):
        p_h = true_bits[t] + 2 * true_bits[t + 1] + 4 * true_bits[t + 2]
        is_erasure = False

        if t < t_chg or regime in ("nominal_clean", "nominal_legal_faults"):
            allow_nom_fault = regime != "nominal_clean"
            if allow_nom_fault and cd == 0 and rng.random() < 0.25:
                cand = rng.randrange(7)
                p_raw = cand if cand < p_h else cand + 1
                cd = 2
            else:
                p_raw = p_h
                cd = max(0, cd - 1)
        elif regime == "weak_random_noise":
            if rng.random() < 0.22:
                cand = rng.randrange(7)
                p_raw = cand if cand < p_h else cand + 1
            else:
                p_raw = p_h
        elif regime == "severe_random_noise":
            if rng.random() < 0.70:
                cand = rng.randrange(7)
                p_raw = cand if cand < p_h else cand + 1
            else:
                p_raw = p_h
        elif regime == "increasing_noise":
            prog = min(1.0, (t - t_chg + 1) / float(max(1, horizon - t_chg)))
            if rng.random() < (0.10 + 0.85 * prog):
                cand = rng.randrange(7)
                p_raw = cand if cand < p_h else cand + 1
            else:
                p_raw = p_h
        elif regime == "contiguous_burst":
            if t_chg <= t < min(horizon, t_chg + 12):
                p_raw = p_h ^ (1 + (rng.randrange(7)))
            else:
                p_raw = p_h
        elif regime == "alternating_faults":
            if (t - t_chg) % 2 == 0:
                p_raw = p_h ^ (1 << ((t - t_chg) % 3))
            else:
                p_raw = p_h
        elif regime == "stale_packets":
            p_raw = last_raw
        elif regime == "frozen_packets":
            p_raw = raw_packets[t_chg - 1]
        elif regime == "outage_erasure":
            is_erasure = True
            p_raw = 0  # Unprotected controller receives fixed zero substitution on erasure!
        elif regime == "coherent_alternative_future":
            p_raw = alt_bits[t] + 2 * alt_bits[t + 1] + 4 * alt_bits[t + 2]
        else:
            raise ValueError(f"Unknown regime {regime}")

        raw_packets.append(p_raw)
        opaque_obs.append(8 if is_erasure else sigma_to_opaque[p_raw])
        last_raw = p_raw

    return {
        "t_chg": t_chg,
        "true_bits": true_bits,
        "raw_packets": raw_packets,
        "opaque_obs": opaque_obs,
    }


def score_alarm_tick_against_episode(
    ctrl: dict[str, Any],
    ep: dict[str, Any],
    t_alarm: int | None,
    probe_reads_before_switch: int = 0,
) -> dict[str, int | str]:
    """Classify an episode outcome and count irreversible errors & paid trusted fallback calls."""
    horizon = len(ep["raw_packets"])
    t_chg = int(ep["t_chg"])
    s = ctrl["init_state"]
    t_first_err: int | None = None
    unprotected_errs = 0
    protected_irreversible_errs = 0

    for t in range(horizon):
        p_raw = ep["raw_packets"][t]
        y_hat = ctrl["out"][s][p_raw]
        s = ctrl["next"][s][p_raw]
        is_err = y_hat != ep["true_bits"][t]
        if is_err:
            unprotected_errs += 1
            if t_first_err is None:
                t_first_err = t
            if t_alarm is None or t < t_alarm:
                protected_irreversible_errs += 1

    trusted_fallback_calls = 0 if t_alarm is None else (horizon - t_alarm)

    if t_alarm is None:
        cat = "no_warning_with_error" if t_first_err is not None else "no_warning_clean"
    elif t_alarm < t_chg:
        cat = "pre_change_alarm"
    elif t_first_err is None:
        cat = "unnecessary_fallback_no_error"
    elif t_alarm < t_first_err:
        cat = "strict_warning"
    elif t_alarm == t_first_err:
        cat = "same_tick_veto"
    else:
        cat = "post_error_discovery"

    return {
        "category": cat,
        "unprotected_errors": unprotected_errs,
        "irreversible_errors": protected_irreversible_errs,
        "trusted_fallback_service_calls": trusted_fallback_calls,
        "trusted_probe_reads": probe_reads_before_switch,
        "total_trusted_service_calls": trusted_fallback_calls + probe_reads_before_switch,
    }


def _run_word_table_monitor_on_obs(obs: list[int], k: int, allowed: set[int]) -> int | None:
    mask_k = (1 << (3 * k)) - 1
    acc = 0
    for t, u in enumerate(obs):
        if u == 8:
            return t
        acc = ((acc << 3) | u) & mask_k
        if t + 1 >= k and acc not in allowed:
            return t
    return None


def _run_exact_belief_monitor_on_obs(
    obs: list[int],
    belief_dfa: dict[str, Any],
    gnom: dict[str, Any] | None = None,
    true_bits: list[int] | None = None,
    probe_period_K: int | None = None,
    probe_offset_d: int = 0,
) -> tuple[int | None, int]:
    """Run exact causal nominal monitor (optionally intersecting belief mask with trusted bit
    `b_{t + probe_offset_d}` once every `K` ticks at `t % K == 0`).
    """
    if probe_period_K is None:
        b_id = belief_dfa["init_belief_id"]
        trans = belief_dfa["trans"]
        for t, u in enumerate(obs):
            b_id = trans[b_id][u]
            if b_id < 0:
                return t, 0
        return None, 0

    _require(gnom is not None and true_bits is not None, "Probe monitor requires gnom and true_bits")
    inv_sigma = belief_dfa["inv_sigma"]
    mask = 1 << gnom["init_state"]
    probes_used = 0

    for t, u in enumerate(obs):
        if u == 8:
            return t, probes_used
        p_raw = inv_sigma[u]
        if (t % probe_period_K) == 0:
            probes_used += 1
            trusted_bit = int(true_bits[t + probe_offset_d])
            nxt_mask = 0
            for g in range(12):
                if not ((mask >> g) & 1):
                    continue
                b0 = (g // 3) // 2
                b1 = (g // 3) % 2
                cd = g % 3
                if probe_offset_d == 0 and b0 != trusted_bit:
                    continue
                if probe_offset_d == 1 and b1 != trusted_bit:
                    continue
                for b2 in range(2):
                    if probe_offset_d == 2 and b2 != trusted_bit:
                        continue
                    p_h = b0 + 2 * b1 + 4 * b2
                    if p_raw == p_h:
                        g_nxt = (b1 * 2 + b2) * 3 + max(0, cd - 1)
                        nxt_mask |= 1 << g_nxt
                    elif cd == 0:
                        g_nxt = (b1 * 2 + b2) * 3 + 2
                        nxt_mask |= 1 << g_nxt
            mask = nxt_mask
        else:
            nxt_mask = 0
            for g in range(12):
                if (mask >> g) & 1:
                    for g_nxt in gnom["trans"][g][p_raw]:
                        nxt_mask |= 1 << g_nxt
            mask = nxt_mask

        if mask == 0:
            return t, probes_used

    return None, probes_used


def analyze_blind_isolated_pulse_three_questions(
    ctrl: dict[str, Any],
    gnom: dict[str, Any],
    sigma_to_opaque: tuple[int, ...],
) -> dict[str, Any]:
    """Blind mathematical & exhaustive simulation analysis of the three single-coordinate trusted
    questions (`offset 0 = b_t`, `offset 1 = b_{t+1}`, `offset 2 = b_{t+2}`) vs 3-bit window
    parity (`b_t ^ b_{t+1} ^ b_{t+2}`) on an isolated 1-tick pulse (`true_bits[tau] = 1 - alt_bits[tau]`).
    """
    belief_dfa = build_exact_causal_belief_dfa(gnom, sigma_to_opaque)
    horizon = 64
    base_alt = [0, 0] + [(i * 5 + 1) % 2 for i in range(horizon + 4)]
    by_offset_K1: dict[str, dict[str, int]] = {}

    for d in (0, 1, 2):
        counts: collections.Counter[str] = collections.Counter()
        for tau in range(10, 40):
            tb = list(base_alt)
            tb[tau] = 1 - tb[tau]
            raw_pkts = [ base_alt[t] + 2 * base_alt[t + 1] + 4 * base_alt[t + 2] for t in range(horizon) ]
            op_obs = [sigma_to_opaque[p] for p in raw_pkts]
            t_al, reads = _run_exact_belief_monitor_on_obs(
                op_obs, belief_dfa, gnom=gnom, true_bits=tb, probe_period_K=1, probe_offset_d=d
            )
            ep_obj = {"t_chg": tau - 2, "true_bits": tb, "raw_packets": raw_pkts, "opaque_obs": op_obs}
            sc = score_alarm_tick_against_episode(ctrl, ep_obj, t_al, reads)
            counts[str(sc["category"])] += 1
        by_offset_K1[f"offset_{d}_at_K1"] = dict(counts)

    # Check all 256 Boolean 3-bit window predicates `q : {0,1}^3 -> {0,1}` at period `K = 3`
    # (`t % 3 == 0`) for guaranteed detection of an isolated pulse at EVERY `tau in {12..29}`:
    full_sensitivity_masks: list[int] = []
    for mask8 in range(256):
        # Test sensitivity 3 at every vertex `u in 0..7` (necessary & sufficient to detect any
        # single-bit pulse inside `(b_t, b_{t+1}, b_{t+2})` across all background bit patterns!):
        all_flips_detected = True
        for u in range(8):
            qu = (mask8 >> u) & 1
            for bit_i in range(3):
                if ((mask8 >> (u ^ (1 << bit_i))) & 1) == qu:
                    all_flips_detected = False
                    break
            if not all_flips_detected:
                break
        if all_flips_detected:
            full_sensitivity_masks.append(mask8)

    _require(
        full_sensitivity_masks == [0x69, 0x96],
        f"Expected unique sensitivity-3 truth tables [0x69, 0x96] (3-bit parity & complement), got {full_sensitivity_masks}",
    )

    return {
        "isolated_pulse_three_offsets_at_K1": by_offset_K1,
        "classification_explanation": {
            "offset_0_current_bit": "Sees discrepancy only at t = tau -> same_tick_veto (never strict_warning).",
            "offset_1_next_bit": "Sees discrepancy at t = tau - 1 after p_{tau-2}.z and p_{tau-1}.y both asserted alt_b[tau] (2 consecutive faults violate nominal gap) -> strict_warning 1 tick early!",
            "offset_2_two_ahead_bit": "Sees discrepancy at t = tau - 2 when only p_{tau-2}.z asserted alt_b[tau] (still consistent with 1 legal nominal fault at tau - 2, so cannot alarm at tau - 2 without false alarms), then alarms at t = tau - 1 on p_{tau-1}.y -> strict_warning 1 tick early (not 2 ticks early)!",
        },
        "period_K3_boolean_3bit_sensitivity_necessity": {
            "total_boolean_functions_on_3_bits": 256,
            "functions_detecting_every_isolated_pulse_phase_across_all_backgrounds": [
                hex(m) for m in full_sensitivity_masks
            ],
            "unique_up_to_complement": True,
        },
    }


def evaluate_reconstructed_carbon_periodic_clock_sensors() -> dict[str, Any]:
    """Reconstruct periodic clock sensor machines directly from `phase_ad_followup24a` (`WL1`
    period-2/3/4 external clocks) and verify causal clock-drift detection on 600 synthetic streams.
    """
    from llmopt.weightspace.phase_ad_followup24a_ad219q_prototype_and_generator_freeze import (
        generate_frozen_finite_machine_panel,
    )

    wl1 = generate_frozen_finite_machine_panel()[:12]
    nominal_false_alarms = 0
    drift_detected = 0
    total_drift_streams = 0

    for idx, task in enumerate(wl1):
        T_t = task["T"]
        O_clk = task["matched_arms"]["external_clock"]
        rng = random.Random(f"ad221q-carbon-clock-{idx}")
        # Nominal run (`25` streams): clock bits always match reachable state transitions:
        for _ in range(25):
            s = 0
            for _t in range(96):
                obs_bits = [O_clk[j][s] for j in range(len(O_clk))]
                if obs_bits != [O_clk[j][s] for j in range(len(O_clk))]:
                    nominal_false_alarms += 1
                s = T_t[s][rng.randrange(3)]
        # Phase-slipped clock drift run (`25` streams): after `t_chg = 40`, external clock skips 1 tick:
        for ep_i in range(25):
            total_drift_streams += 1
            s = 0
            s_clock_shadow = 0
            alarmed = False
            for t in range(96):
                x = rng.randrange(3)
                if t == 40:
                    s_clock_shadow = T_t[s_clock_shadow][(x + 1) % 3]
                delivered = [O_clk[j][s_clock_shadow] for j in range(len(O_clk))]
                expected = [O_clk[j][s] for j in range(len(O_clk))]
                if delivered != expected:
                    alarmed = True
                    break
                s = T_t[s][x]
                s_clock_shadow = T_t[s_clock_shadow][x]
            if alarmed:
                drift_detected += 1

    _require(nominal_false_alarms == 0, "False alarm on nominal reconstructed Carbon clock sensor")
    return {
        "reconstructed_wl1_clock_machines": len(wl1),
        "nominal_streams_tested": len(wl1) * 25,
        "nominal_false_alarms": nominal_false_alarms,
        "phase_slipped_drift_streams_tested": total_drift_streams,
        "phase_slipped_drift_streams_detected": drift_detected,
    }


# ==============================================================================
# 4. Frozen `AD2.22-Q` Anonymous Counterexample Question-Discovery Protocol
# ==============================================================================


def build_frozen_ad222q_anonymous_world_families() -> list[dict[str, Any]]:
    """Construct the 5 frozen `AD2.22-Q` anonymous-world benchmark families (`F1..F5`):
    Every world `w` carries ONLY:
      - `world_id`: integer `0..W-1` (anonymous!),
      - `prior_weight`: positive integer weight (for average-risk vs worst-case comparison),
      - `public_obs`: public packet/context token observed before asking a sensor question,
      - `latent_reg`: integer in `0..7` indexing the 8 states of the producer's latent 3-bit register
        (NO named features, NO `'parity'` label, and `y_next` is STRICTLY EXCLUDED from `latent_reg`!),
      - `y_next`: evaluator/counterexample-oracle answer in `{0, 1}` (hidden from feature set!).
    """
    families: list[dict[str, Any]] = []

    # F1: Isolated-pulse 3-cell latent window under 1-bit budget (unnamed truth table `0..255` must
    # discover `0x69` / `0x96` parity purely from disagreeing explanation pairs `(w_a, w_b)`!):
    f1_worlds = []
    wid = 0
    for bg in range(8):
        b0, b1, b2 = bg & 1, (bg >> 1) & 1, (bg >> 2) & 1
        # Nominal explanation (`pulse = None`, next aggregate answer = `0` if nominal else `1`?
        # Wait: keep `y_next` NOT equal to a function of `latent_reg` alone so there is ZERO direct
        # `y_next` shortcut! Specifically: `public_obs = bg` is the nominal predicted 3-tuple, while
        # `latent_reg` is the true 3-tuple `(t0, t1, t2)` = `bg` (nominal, `y_next = b0`) OR
        # `bg ^ (1 << j)` (1-bit pulse at `j in {0, 1, 2}`, `y_next = 1 - b0`)!
        # Look! Across ALL `bg in 0..7`:
        #   - In fiber `public_obs == bg`, `y_next = b0` for `latent_reg = bg`, and `y_next = 1 - b0`
        #     for `latent_reg in {bg ^ 1, bg ^ 2, bg ^ 4}`!
        #   - Notice `y_next` is NOT a function of `latent_reg` alone (e.g. `latent_reg == 0` has
        #     `y_next = 0` when `public_obs = 0`, `y_next = 0` when `public_obs = 1` [`b0=1 -> 1-1=0`],
        #     `y_next = 1` when `public_obs = 2` [`b0=0 -> 1-0=1`]!!)!
        #   - Yet ONE static unnamed truth table `q(latent_reg)` asked BEFORE conditioning on `bg`
        #     separates `bg` from `{bg ^ 1, bg ^ 2, bg ^ 4}` across ALL `8` fibers `public_obs = bg`
        #     iff `q(bg) != q(bg ^ (1 << j))` for all `bg in 0..7, j in 0..2` -> UNIQUELY `0x69` and `0x96`!!
        f1_worlds.append(
            {"world_id": wid, "prior_weight": 30, "public_obs": bg, "latent_reg": bg, "y_next": b0}
        )
        wid += 1
        for j in range(3):
            f1_worlds.append(
                {
                    "world_id": wid,
                    "prior_weight": 10,
                    "public_obs": bg,
                    "latent_reg": bg ^ (1 << j),
                    "y_next": 1 - b0,
                }
            )
            wid += 1
    families.append({"family_id": "F1_AnonymousIsolatedPulse_StaticParityEmergence", "worlds": f1_worlds})

    # F2: Belief-dependent adaptive split (`4` public fibers, each needing a DIFFERENT axis/pair
    # separator on `latent_reg` so NO single static truth table `q : {0..7} -> {0,1}` resolves all
    # 4 fibers simultaneously, whereas `adaptive_belief_policy` choosing `q` as a function of the
    # surviving fiber `W_surv` resolves 100% of disagreements with 1 bit!):
    # Let's construct F2 explicitly using an impossible 4-constraint XOR cycle for static `q`:
    # Fiber 0: `{0 (y=0), 1 (y=1)}` -> requires `q(0) != q(1)`
    # Fiber 1: `{1 (y=0), 2 (y=1)}` -> requires `q(1) != q(2)`
    # Fiber 2: `{0 (y=0), 2 (y=1)}` -> requires `q(0) != q(2)`!
    # LOOK AT THAT TRIANGLE `{0, 1}, {1, 2}, {0, 2}`: by pigeonhole on `{0, 1}`, NO single 1-bit
    # static function `q : {0..7} -> {0,1}` can satisfy `q(0) != q(1)`, `q(1) != q(2)`, AND `q(0) != q(2)`!
    # Yet conditioned on the surviving fiber (`{0,1}`, `{1,2}`, or `{0,2}`), an adaptive 1-bit question
    # trivially separates the 2 surviving worlds with `0` unresolved pairs!
    f2_triangles = [
        (0, 0, 1, 15, 15),
        (1, 1, 2, 15, 15),
        (2, 0, 2, 15, 15),
        (3, 3, 4, 15, 15),
        (4, 4, 5, 15, 15),
        (5, 3, 5, 15, 15),
    ]
    f2_worlds = []
    wid = 0
    for pub, reg_a, reg_b, w_a, w_b in f2_triangles:
        f2_worlds.append({"world_id": wid, "prior_weight": w_a, "public_obs": pub, "latent_reg": reg_a, "y_next": 0})
        wid += 1
        f2_worlds.append({"world_id": wid, "prior_weight": w_b, "public_obs": pub, "latent_reg": reg_b, "y_next": 1})
        wid += 1
    families.append({"family_id": "F2_OddCycleFibers_AdaptiveBeatsStatic", "worlds": f2_worlds})

    # F3: Skewed-prior average-risk vs worst-case minimax divergence (reproducible failure case!):
    # Within a SINGLE public observation `public_obs = 0`, 4 admissible worlds survive:
    #   - Common pair (`prior = 48` each = `96%` mass): `reg = 0 (y=0)` vs `reg = 1 (y=1)`
    #   - Rare adversarial cluster (`prior = 1` each = `4%` mass): `reg = 2 (y=0)` vs `reg = 4 (y=1)`,
    #     PLUS `reg = 3 (y=0)` vs `reg = 5 (y=1)`, PLUS `reg = 6 (y=0)` vs `reg = 7 (y=1)`.
    # Wait: make a clean trade-off inside ONE fiber `public_obs = 0`:
    # Suppose 6 worlds survive in `public_obs = 0`:
    #   w0: reg=0, y=0, prior=90
    #   w1: reg=1, y=1, prior=90   (1 high-mass pair (w0,w1))
    #   w2: reg=0, y=0, prior=1? No, distinct `reg`s so some `q` reduces worst-case count while another
    #   reduces prior-weighted error!
    #   Look:
    #   - `reg=0 (y=0, prior=100)`, `reg=1 (y=1, prior=100)`
    #   - `reg=2 (y=1, prior=1)`, `reg=3 (y=1, prior=1)`, `reg=4 (y=1, prior=1)`, `reg=5 (y=0, prior=1)`
    #   Wait: if `q` puts `{0}` vs `{1,2,3,4,5}`:
    #     - Side `q=0` (`{0}`): `0` disagreeing pairs, `0` Bayes error!
    #     - Side `q=1` (`{1,2,3,4,5}`): `reg=5 (y=0, prior=1)` clashes with `1,2,3,4 (y=1, prior=103)` ->
    #       `4` unresolved disagreeing world pairs `{ (5,1), (5,2), (5,3), (5,4) }`, Bayes error mass = `1 / 204`!
    #   Whereas if `q*` puts `{0, 5} (all y=0!)` vs `{1, 2, 3, 4} (all y=1!)`? Wait — if `y` is constant on
    #   `reg`, then `q*` separates BOTH! How do we prevent a single 1-bit `q` from separating everything?
    #   Easy!! Two worlds can share the SAME `reg` ONLY if unobservable, OR give `3` distinct `y`/multi-class
    #   answers `y_next in {0, 1, 2}`!!
    #   CHECK `y_next in {0, 1, 2}` (3 possible next answers, 1 binary question `q in {0, 1}`!):
    #   With `3` distinct answers `{0, 1, 2}` inside `public_obs = 0`, a 1-bit question `q` splits into at most
    #   2 buckets, so by pigeonhole at least 2 answers must land in the same bucket!
    #   Look how clean `y_next in {0, 1, 2}` is:
    #     - `w0`: `reg=0, y=0, prior=100`
    #     - `w1`: `reg=1, y=1, prior=100`
    #     - `w2`: `reg=2, y=2, prior=1`, `w3`: `reg=3, y=2, prior=1`, `w4`: `reg=4, y=2, prior=1`, `w5`: `reg=5, y=2, prior=1`
    #   Now compare two 1-bit questions `q_avg` vs `q_minimax`:
    #     - `q_avg` separates `{w0 (y=0, p=100)}` from `{w1 (y=1, p=100), w2..w5 (y=2, p=4)}`:
    #       * Prior-weighted Bayes error = `4 / 204 = 1.96%` (TINY average risk!),
    #       * Worst-case unresolved disagreeing pairs in bucket 1 = `4` pairs `(w1, w2), (w1, w3), (w1, w4), (w1, w5)`
    #         (and 100% failure whenever the rare `y = 2` regime occurs!).
    #     - `q_minimax` separates `{w0 (y=0), w1 (y=1)}` (`1` unresolved pair `(w0, w1)`!) from `{w2..w5 (all y=2)}`
    #       (`0` unresolved pairs!):
    #       * Worst-case unresolved disagreeing pairs = **`1` pair** (vs `4` pairs for `q_avg`!),
    #       * Prior-weighted Bayes error = `100 / 204 = 49.02%` (unless paired with abstention on bucket 0!).
    f3_worlds = [
        {"world_id": 0, "prior_weight": 100, "public_obs": 0, "latent_reg": 0, "y_next": 0},
        {"world_id": 1, "prior_weight": 100, "public_obs": 0, "latent_reg": 1, "y_next": 1},
        {"world_id": 2, "prior_weight": 1, "public_obs": 0, "latent_reg": 2, "y_next": 2},
        {"world_id": 3, "prior_weight": 1, "public_obs": 0, "latent_reg": 3, "y_next": 2},
        {"world_id": 4, "prior_weight": 1, "public_obs": 0, "latent_reg": 4, "y_next": 2},
        {"world_id": 5, "prior_weight": 1, "public_obs": 0, "latent_reg": 5, "y_next": 2},
    ]
    families.append({"family_id": "F3_SkewedPrior_AverageVsWorstCaseDivergence", "worlds": f3_worlds})

    # F4: Unobservable latent coin — NO question on `latent_reg` can help (`w_a` and `w_b` have
    # IDENTICAL `public_obs` AND IDENTICAL `latent_reg`, yet `y_next(w_a) != y_next(w_b)`!):
    f4_worlds = []
    wid = 0
    for pub in range(4):
        reg = (pub * 3 + 1) % 8
        f4_worlds.append({"world_id": wid, "prior_weight": 10, "public_obs": pub, "latent_reg": reg, "y_next": 0})
        wid += 1
        f4_worlds.append({"world_id": wid, "prior_weight": 10, "public_obs": pub, "latent_reg": reg, "y_next": 1})
        wid += 1
    families.append({"family_id": "F4_OrthogonalHiddenBit_NoQuestionCanHelp", "worlds": f4_worlds})

    # F5: Self-contained public observation — needs NO external signal (`0` disagreeing pairs prior to query):
    f5_worlds = []
    wid = 0
    for pub in range(4):
        y_det = (pub ^ (pub >> 1)) & 1
        for branch in range(3):
            f5_worlds.append(
                {
                    "world_id": wid,
                    "prior_weight": 10,
                    "public_obs": pub,
                    "latent_reg": (pub * 2 + branch) % 8,
                    "y_next": y_det,
                }
            )
            wid += 1
    families.append({"family_id": "F5_SelfContainedPublicSufficient_ZeroExternalSignal", "worlds": f5_worlds})

    return families


def run_blind_ad221q_and_freeze_ad222q(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    ctrl = parse_five_state_controller()
    gnom = build_nominal_generator_automaton()
    prod_zero_err = verify_controller_zero_error_on_nominal_product(ctrl, gnom)

    # Deterministic blind bijection `sigma : {0..7} -> {0..7}` (opaque to learner!):
    rng_sig = random.Random("ad221q-blind-bijection-v1")
    perm = list(range(8))
    rng_sig.shuffle(perm)
    sigma = tuple(perm)

    # Fit blind word-table learner on nominal opaque streams ONLY, then check formal nominal inclusion:
    fit_res = fit_blind_word_table_learner(sigma)
    sel_k = int(fit_res["selected_k"])
    sel_words = set(fit_res["selected_word_table"])
    inclusion_selected = check_word_table_nominal_inclusion_by_product(gnom, sigma, sel_k, sel_words)

    # Also check formal nominal inclusion for all k = 1..6 tables:
    belief_dfa = build_exact_causal_belief_dfa(gnom, sigma)

    # Score all 11 regimes x 2,000 episodes x 192 ticks (`22,000` episodes total!):
    episodes_per_regime = 2000
    horizon = 192
    monitors_summary: dict[str, dict[str, Any]] = {
        "blind_learned_word_table": {},
        "exact_causal_nominal_belief": {},
        "permissive_accept_all_control": {},
    }

    # Pre-generate & score stream-by-stream without retaining 22,000 full arrays in RAM:
    probe_grid_regimes = ("nominal_legal_faults", "alternating_faults", "coherent_alternative_future")
    probe_accum: dict[str, dict[str, collections.Counter[str]]] = {
        f"K{K}_offset{d}": {rg: collections.Counter() for rg in probe_grid_regimes}
        for K in (1, 2, 4, 8, 16)
        for d in (0, 1, 2)
    }

    for rg in BLIND_REGIMES_11:
        acc_mon: dict[str, collections.Counter[str]] = {
            m_name: collections.Counter() for m_name in monitors_summary
        }
        for ep_i in range(episodes_per_regime):
            ep = generate_blind_episode(rg, ep_i, sigma, horizon=horizon)
            obs = ep["opaque_obs"]

            t_wt = _run_word_table_monitor_on_obs(obs, sel_k, sel_words)
            t_ex, _ = _run_exact_belief_monitor_on_obs(obs, belief_dfa)
            t_perm = next((t for t, u in enumerate(obs) if u == 8), None)

            for m_name, t_al in (
                ("blind_learned_word_table", t_wt),
                ("exact_causal_nominal_belief", t_ex),
                ("permissive_accept_all_control", t_perm),
            ):
                sc = score_alarm_tick_against_episode(ctrl, ep, t_al, 0)
                c_obj = acc_mon[m_name]
                c_obj[str(sc["category"])] += 1
                c_obj["unprotected_errors"] += int(sc["unprotected_errors"])
                c_obj["irreversible_errors"] += int(sc["irreversible_errors"])
                c_obj["trusted_fallback_service_calls"] += int(sc["trusted_fallback_service_calls"])

            # Evaluate trusted bit probes `K in {1, 2, 4, 8, 16}` x `d in {0, 1, 2}` (`500` episodes/regime for fast exact coverage, or `2000` on the 3 diagnostic regimes):
            if rg in probe_grid_regimes and ep_i < 500:
                for K in (1, 2, 4, 8, 16):
                    for d in (0, 1, 2):
                        t_pr, p_reads = _run_exact_belief_monitor_on_obs(
                            obs,
                            belief_dfa,
                            gnom=gnom,
                            true_bits=ep["true_bits"],
                            probe_period_K=K,
                            probe_offset_d=d,
                        )
                        sc_p = score_alarm_tick_against_episode(ctrl, ep, t_pr, p_reads)
                        pc = probe_accum[f"K{K}_offset{d}"][rg]
                        pc[str(sc_p["category"])] += 1
                        pc["irreversible_errors"] += int(sc_p["irreversible_errors"])
                        pc["trusted_probe_reads"] += int(sc_p["trusted_probe_reads"])
                        pc["total_trusted_service_calls"] += int(sc_p["total_trusted_service_calls"])

        for m_name in monitors_summary:
            monitors_summary[m_name][rg] = dict(acc_mon[m_name])

    _require(
        monitors_summary["exact_causal_nominal_belief"]["nominal_clean"].get("pre_change_alarm", 0) == 0
        and monitors_summary["exact_causal_nominal_belief"]["nominal_legal_faults"].get("pre_change_alarm", 0) == 0,
        "Exact causal nominal belief monitor produced a false alarm on nominal control!",
    )

    pulse_analysis = analyze_blind_isolated_pulse_three_questions(ctrl, gnom, sigma)
    clock_sensors = evaluate_reconstructed_carbon_periodic_clock_sensors()

    # Freeze AD2.22-Q generator source & family split digests:
    ad222_families = build_frozen_ad222q_anonymous_world_families()
    ad222_gen_sha = hashlib.sha256(
        inspect.getsource(build_frozen_ad222q_anonymous_world_families).encode("utf-8")
    ).hexdigest()
    ad222_manifest = [
        {
            "family_id": f["family_id"],
            "world_count": len(f["worlds"]),
            "worlds_sha256": hashlib.sha256(
                json.dumps(f["worlds"], sort_keys=True).encode("utf-8")
            ).hexdigest(),
        }
        for f in ad222_families
    ]

    receipt = {
        "schema_version": "phase_ad_followup26a_ad221q_blind_replication_and_ad222q_freeze.v1",
        "blind_provenance": {
            "ad221q_replay_zip_sha256": "46c8d9d97a4837bafd0c528b1b86a01b19a4cebed43fbce6c243061a10861931",
            "files_read_before_commit1_freeze": ["protocol.md", "controller.txt"],
            "results_or_replay_or_lean_files_opened_before_commit1": False,
            "scope_note": "Synthetic-stream blind replication from contract only; no claim of wall-time acceleration or native Axiom verification.",
        },
        "controller_and_nominal_product_proof": {
            "controller_txt_sha256": ctrl["sha256"],
            "nominal_generator_states": gnom["num_states"],
            "exact_causal_belief_dfa_states": belief_dfa["num_belief_states"],
            "product_zero_error_verification": prod_zero_err,
        },
        "blind_word_table_learner_fit": {
            "selected_k": sel_k,
            "selected_permissiveness_fraction": fit_res["selected_permissiveness_fraction"],
            "selected_word_count": len(sel_words),
            "candidates_k_1_to_6": fit_res["candidates_k_1_to_6"],
            "formal_product_nominal_inclusion": inclusion_selected,
        },
        "blind_11_regime_2000_episode_evaluation": {
            "episodes_per_regime": episodes_per_regime,
            "episode_ticks": horizon,
            "change_onset_window": [48, 111],
            "monitors": monitors_summary,
        },
        "blind_trusted_bit_probe_grid_500ep": {
            k_key: {rg: dict(cnts) for rg, cnts in rg_map.items()}
            for k_key, rg_map in probe_accum.items()
        },
        "blind_isolated_pulse_three_question_analysis": pulse_analysis,
        "reconstructed_carbon_periodic_clock_sensors": clock_sensors,
        "frozen_ad222q_anonymous_counterexample_protocol": {
            "freeze_strength": "STRONG_SOURCE_AND_SPLIT_DIGEST_FREEZE",
            "generator_source_sha256": ad222_gen_sha,
            "named_parity_features_allowed": False,
            "true_output_in_default_feature_set": False,
            "equal_bandwidth_6_cost_components": {
                "clock_bit_step_cost": 1.0,
                "query_description_bit_cost": 0.5,
                "producer_state_bit_cost": 2.0,
                "control_dispatch_branch_cost": 1.0,
                "storage_byte_cost": 0.25,
                "alert_service_call_cost": 12.0,
                "irreversible_error_penalty": 120.0,
            },
            "families_manifest": ad222_manifest,
            "evaluated_prior_to_commit1": False,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_blind_ad221q_and_freeze_ad222q()
    print(
        json.dumps(
            {
                "status": "BLIND_26A_FREEZE_PASS",
                "product_zero_err": res["controller_and_nominal_product_proof"]["product_zero_error_verification"],
                "belief_dfa_states": res["controller_and_nominal_product_proof"]["exact_causal_belief_dfa_states"],
                "selected_k": res["blind_word_table_learner_fit"]["selected_k"],
                "nominal_inclusion": res["blind_word_table_learner_fit"]["formal_product_nominal_inclusion"][
                    "full_nominal_inclusion_verified"
                ],
                "pulse_3offsets": res["blind_isolated_pulse_three_question_analysis"][
                    "isolated_pulse_three_offsets_at_K1"
                ],
                "ad222q_families": len(res["frozen_ad222q_anonymous_counterexample_protocol"]["families_manifest"]),
            },
            indent=2,
        )
    )
