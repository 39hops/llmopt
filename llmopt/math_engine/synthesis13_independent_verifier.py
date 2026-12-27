"""Standalone Independent Schedule Interpreter, Trace-Ledger Recomputer, Direct-Grouping
Certifier, & 6-Category Adversarial Mutation Suite for Synthesis 13.

Imports ZERO learner or search modules (`synthesis13_isolated_deployment_worker` is NOT imported).
Independently validates:
  1. Schedule hardware limits (`p_a <= 2`, `p_b <= 2`, `retained_bits <= 3`, `<= 1` scheduled bit
     per sender per tick, unscheduled ticks silent, private latches reset at `t = 5`, collector
     transitions in `0..(2^R - 1)`), and runs an independent bit-serial 6-tick interpreter across
     all `4,096` input histories.
  2. Complete centicredit ledger recomputation directly from logged probe/fit/policy/search/verify
     trace events and schedule hardware fields (charging repeated probe calls and scheduled zeros!).
  3. Certificate table soundness via direct history grouping over `{0..4095}` on BOTH the true
     8-channel evaluation truth AND the declared-promise consistency space over the logged probes,
     plus refusal-witness & unreachable-record validation.
  4. Six-category (`18`-mutation) fail-closed rejection suite (`observation_identity`, `price`,
     `proof`, `messages`, `refusal`, `schedule`), requiring `18/18` rejections under `python -O`.

Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

import copy
from typing import Any, Sequence

from llmopt.math_engine.core import EngineContractError, require_contract


IND_PAIR_66: tuple[tuple[int, int], ...] = tuple(
    (i, j) for i in range(12) for j in range(i + 1, 12)
)


def _ind_phi79(u: int) -> int:
    m = 1
    for i in range(12):
        if (u >> i) & 1:
            m |= 1 << (1 + i)
    idx = 13
    for i, j in IND_PAIR_66:
        if ((u >> i) & 1) and ((u >> j) & 1):
            m |= 1 << idx
        idx += 1
    return m


IND_PHI79_TABLE: tuple[int, ...] = tuple(_ind_phi79(u) for u in range(4096))


def independent_interpret_schedule_4096(spec: dict[str, Any]) -> dict[str, Any]:
    """Independent pure-Python bit-serial interpreter over all 4,096 12-bit histories."""
    for fld in (
        "p_a_bits",
        "p_b_bits",
        "retained_bits",
        "sched_a_mask6",
        "sched_b_mask6",
        "msg_lut_a",
        "priv_lut_a",
        "msg_lut_b",
        "priv_lut_b",
        "col_next_lut",
    ):
        require_contract(fld in spec, f"Missing schedule field {fld}")

    pa_bits = spec["p_a_bits"]
    pb_bits = spec["p_b_bits"]
    r_bits = spec["retained_bits"]
    sa = spec["sched_a_mask6"]
    sb = spec["sched_b_mask6"]
    for v in (pa_bits, pb_bits, r_bits, sa, sb):
        require_contract(not isinstance(v, bool) and isinstance(v, int), "Non-integer schedule parameter")
    require_contract(0 <= pa_bits <= 2 and 0 <= pb_bits <= 2, f"Private bits out of range: {pa_bits}, {pb_bits}")
    require_contract(0 <= r_bits <= 3, f"Retained bits out of range: {r_bits}")
    require_contract(0 <= sa <= 63 and 0 <= sb <= 63, f"Schedule mask out of range: {sa}, {sb}")

    mla = spec["msg_lut_a"]
    pla = spec["priv_lut_a"]
    mlb = spec["msg_lut_b"]
    plb = spec["priv_lut_b"]
    clut = spec["col_next_lut"]
    require_contract(
        len(mla) == 6 and len(pla) == 6 and len(mlb) == 6 and len(plb) == 6 and len(clut) == 6,
        "Schedule LUT length != 6 ticks",
    )

    lim_a = 1 << pa_bits
    lim_b = 1 << pb_bits
    lim_c = 1 << r_bits

    for t in range(6):
        a_on = ((sa >> t) & 1) == 1
        b_on = ((sb >> t) & 1) == 1
        require_contract(0 <= mla[t] < 256 and 0 <= mlb[t] < 256, "Message LUT byte out of range")
        if not a_on:
            require_contract(mla[t] == 0, f"Unscheduled Sender A tick {t} has nonzero msg_lut")
        if not b_on:
            require_contract(mlb[t] == 0, f"Unscheduled Sender B tick {t} has nonzero msg_lut")
        require_contract(len(pla[t]) == 8 and len(plb[t]) == 8 and len(clut[t]) == 32, "Malformed tick LUT width")

        for idx in range(lim_a << 1):
            na = pla[t][idx]
            require_contract(0 <= na < lim_a and (t < 5 or na == 0), f"Invalid Sender A latch transition at t={t}")
        for idx in range(lim_b << 1):
            nb = plb[t][idx]
            require_contract(0 <= nb < lim_b and (t < 5 or nb == 0), f"Invalid Sender B latch transition at t={t}")
        for c in range(lim_c):
            for ma in (0, 1):
                if not a_on and ma != 0:
                    continue
                for mb in (0, 1):
                    if not b_on and mb != 0:
                        continue
                    cn = clut[t][(c << 2) | (ma << 1) | mb]
                    require_contract(0 <= cn < lim_c, f"Collector transition out of range at t={t}")

    records = [0] * 4096
    nonzero_pulses = 0
    for u in range(4096):
        pa = 0
        pb = 0
        col = 0
        for t in range(6):
            ba = (u >> t) & 1
            bb = (u >> (6 + t)) & 1
            ia = (pa << 1) | ba
            ib = (pb << 1) | bb
            ma = ((mla[t] >> ia) & 1) if ((sa >> t) & 1) else 0
            mb = ((mlb[t] >> ib) & 1) if ((sb >> t) & 1) else 0
            nonzero_pulses += ma + mb
            pa = pla[t][ia]
            pb = plb[t][ib]
            col = clut[t][(col << 2) | (ma << 1) | mb]
        records[u] = col

    scheduled_tx = sa.bit_count() + sb.bit_count()
    if "scheduled_tx" in spec:
        require_contract(
            int(spec["scheduled_tx"]) == scheduled_tx,
            f"Reported scheduled_tx {spec['scheduled_tx']} != mask popcount {scheduled_tx}",
        )

    return {
        "records_4096": records,
        "scheduled_messages_incl_zeros": scheduled_tx,
        "actual_nonzero_pulses_total_4096": nonzero_pulses,
        "active_clock_rounds": (sa | sb).bit_count(),
        "reachable_records": sorted(set(records)),
    }


def _independent_nullspace_check_from_probes(
    probe_log: Sequence[Sequence[int]],
    declared_promise: str,
) -> tuple[bool, int, list[int], list[int]]:
    """Independently solves the declared promise linear system over logged `(u, y8)` probes."""
    if declared_promise == "UNRESTRICTED_BOOLEAN":
        seen: dict[int, int] = {}
        for u_raw, y_raw in probe_log:
            u, y = int(u_raw), int(y_raw)
            if u in seen and seen[u] != y:
                return False, 4096, [0] * 8, []
            seen[u] = y
        return True, 4096, [0] * 8, [u for u in range(4096) if u not in seen]

    require_contract(
        declared_promise in ("RM1_DEGREE_LE_1", "RM2_DEGREE_LE_2"),
        f"Unknown promise {declared_promise}",
    )
    dim = 13 if declared_promise == "RM1_DEGREE_LE_1" else 79
    dmask = (1 << dim) - 1
    pivs: dict[int, tuple[int, int]] = {}
    for u_raw, y_raw in probe_log:
        row = IND_PHI79_TABLE[int(u_raw)] & dmask
        rhs = int(y_raw) & 0xFF
        for q in sorted(pivs.keys(), reverse=True):
            if (row >> q) & 1:
                prow, prhs = pivs[q]
                row ^= prow
                rhs ^= prhs
        if row == 0:
            if rhs != 0:
                return False, dim, [0] * 8, []
            continue
        p = row.bit_length() - 1
        npivs: dict[int, tuple[int, int]] = {}
        for q, (qrow, qrhs) in pivs.items():
            if (qrow >> p) & 1:
                qrow ^= row
                qrhs ^= rhs
            npivs[q] = (qrow, qrhs)
        npivs[p] = (row, rhs)
        pivs = npivs

    theta0 = [0] * 8
    for p, (_pr, prhs) in pivs.items():
        for k in range(8):
            if (prhs >> k) & 1:
                theta0[k] |= 1 << p

    nbasis: list[int] = []
    for f in range(dim):
        if f in pivs:
            continue
        vec = 1 << f
        for p, (prow, _prhs) in pivs.items():
            if (prow >> f) & 1:
                vec |= 1 << p
        nbasis.append(vec)
    return True, dim, theta0, nbasis


def verify_deployment_receipt_independently(
    deployment: dict[str, Any],
    truth_y8_4096: Sequence[int],
    expected_prices_cc: dict[str, int],
    expected_budget_cc: int,
    forecast_weights_8: Sequence[float],
    enforce_probe_promise_proof: bool = True,
) -> dict[str, Any]:
    """Full independent verification of one deployment receipt:
    1) Independent 4,096-history schedule interpretation,
    2) Independent centicredit trace-ledger recomputation (charging repeats and scheduled zeros),
    3) Direct-grouping certificate & refusal-witness verification against BOTH `truth_y8_4096`
       and the logged probe transcript (`0` incorrect certificates allowed!).
    """
    sched = deployment["schedule"]
    interp = independent_interpret_schedule_4096(sched)
    recs = interp["records_4096"]
    r_bits = int(sched["retained_bits"])
    n_slots = 1 << r_bits

    # 1. Validate probe log identities against ground-truth machine traces!
    probe_log = deployment["probe_log"]
    require_contract(isinstance(probe_log, list), "probe_log must be a list")
    for entry in probe_log:
        require_contract(isinstance(entry, (list, tuple)) and len(entry) == 2, "Malformed probe entry")
        u_p, y_p = entry[0], entry[1]
        require_contract(
            not isinstance(u_p, bool)
            and isinstance(u_p, int)
            and not isinstance(y_p, bool)
            and isinstance(y_p, int)
            and 0 <= u_p < 4096
            and 0 <= y_p < 256,
            f"Invalid probe tuple: {entry}",
        )
        require_contract(
            y_p == int(truth_y8_4096[u_p]),
            f"Tampered observation identity at history u={u_p}: logged {y_p} != truth {truth_y8_4096[u_p]}",
        )

    # 2. Recompute ledger from raw traces & expected prices (EVERY repeat probe & scheduled zero charged!):
    led = deployment["ledger_cc"]
    require_contract(int(led["budget_cc"]) == int(expected_budget_cc), "Tampered budget_cc")

    n_obs = len(probe_log)  # includes any repeated calls!
    fit_calls = int(led["fit_calls"])
    pol_steps = int(led["policy_steps"])
    search_cands = int(led["search_candidates_evaluated"])
    veto_passes = int(led.get("veto_passes", 0))
    require_contract(fit_calls in (0, 1) and pol_steps in (0, 1) and veto_passes in (0, 1), "Invalid call counts")
    require_contract(search_cands >= 0, "Negative search candidate count")
    if n_obs > 0 and any(v in (0, 1) for row in deployment["cert_table"] for v in row):
        require_contract(fit_calls >= 1, "Non-empty certification without paying fitting cost")

    exp_verify_checks = n_slots * 8 + veto_passes
    require_contract(int(led["observations_count"]) == n_obs, "Observation count mismatch")
    require_contract(int(led["verification_checks"]) == exp_verify_checks, "Verification check count mismatch")

    recomp_obs_cc = n_obs * int(expected_prices_cc["obs"])
    recomp_fit_cc = fit_calls * int(expected_prices_cc["fit"])
    recomp_pol_cc = pol_steps * int(expected_prices_cc["policy"])
    recomp_sch_cc = search_cands * int(expected_prices_cc["search"])
    recomp_ver_cc = (n_slots * 8) * int(expected_prices_cc["verify"]) + veto_passes * int(
        expected_prices_cc.get("veto", 0)
    )
    recomp_prv_cc = (int(sched["p_a_bits"]) + int(sched["p_b_bits"])) * int(expected_prices_cc["priv"])
    recomp_msg_cc = int(interp["scheduled_messages_incl_zeros"]) * int(expected_prices_cc["tx"])
    recomp_ret_cc = r_bits * int(expected_prices_cc["ret"])
    recomp_tot_cc = (
        recomp_obs_cc
        + recomp_fit_cc
        + recomp_pol_cc
        + recomp_sch_cc
        + recomp_ver_cc
        + recomp_prv_cc
        + recomp_msg_cc
        + recomp_ret_cc
    )

    checks_cc = (
        ("observations_cc", recomp_obs_cc),
        ("fitting_cc", recomp_fit_cc),
        ("policy_execution_cc", recomp_pol_cc),
        ("search_cc", recomp_sch_cc),
        ("verification_cc", recomp_ver_cc),
        ("private_bits_cc", recomp_prv_cc),
        ("messages_cc", recomp_msg_cc),
        ("final_memory_cc", recomp_ret_cc),
        ("total_spent_cc", recomp_tot_cc),
        ("remaining_cc", expected_budget_cc - recomp_tot_cc),
    )
    for k_name, exp_val in checks_cc:
        require_contract(
            int(led[k_name]) == exp_val,
            f"Ledger tampering/mismatch on {k_name}: reported {led[k_name]} != recomputed {exp_val}",
        )
    require_contract(
        int(led["scheduled_messages_incl_zeros"]) == int(interp["scheduled_messages_incl_zeros"]),
        "Scheduled message count mismatch",
    )
    require_contract(recomp_tot_cc <= expected_budget_cc, f"Over-budget deployment: {recomp_tot_cc}")

    # 3. Direct-grouping & probe-proof recheck of `cert_table` and `refusal_witnesses`:
    cert_table = deployment["cert_table"]
    require_contract(isinstance(cert_table, list) and len(cert_table) == n_slots, "Malformed cert_table rows")
    refusals = deployment["refusal_witnesses"]
    require_contract(isinstance(refusals, dict), "Malformed refusal_witnesses")

    by_r: dict[int, list[int]] = {}
    for u, r in enumerate(recs):
        by_r.setdefault(r, []).append(u)

    declared_promise = str(deployment["declared_promise"])
    p_cons, dim_p, theta0_8, nbasis = _independent_nullspace_check_from_probes(probe_log, declared_promise)
    dmask = (1 << dim_p) - 1 if dim_p < 4096 else 0
    obs_u_set = {int(u_p) for u_p, _y in probe_log}

    w_sum = sum(forecast_weights_8)
    true_raw_hits = 0
    true_weighted_hits = 0.0
    incorrect_certificates = 0

    for r_idx, row in enumerate(cert_table):
        require_contract(isinstance(row, list) and len(row) == 8, f"Malformed cert row {r_idx}")
        if r_idx not in by_r:
            for k in range(8):
                require_contract(
                    row[k] == -2,
                    f"Unreachable record {r_idx} ch {k} must carry sentinel -2, got {row[k]}",
                )
            continue

        us = by_r[r_idx]
        w_cnt = len(us)
        for k in range(8):
            verdict = row[k]
            require_contract(
                not isinstance(verdict, bool) and isinstance(verdict, int) and verdict in (-1, 0, 1),
                f"Invalid reachable verdict {verdict} at ({r_idx}, {k})",
            )
            true_vals = {((int(truth_y8_4096[u]) >> k) & 1) for u in us}

            if verdict in (0, 1):
                # Check probe-space proof soundness (cannot guess lucky certificates without calibration proof!):
                if enforce_probe_promise_proof and not bool(deployment.get("veto_called", False)):
                    require_contract(p_cons, "Certificate emitted despite falsified promise")
                    if declared_promise == "UNRESTRICTED_BOOLEAN":
                        require_contract(
                            all(u in obs_u_set for u in us),
                            f"Unverified lucky certificate on unobserved history in ({r_idx}, {k})",
                        )
                    else:
                        tk = theta0_8[k]
                        for u in us:
                            phi_u = IND_PHI79_TABLE[u] & dmask
                            require_contract(
                                ((tk & phi_u).bit_count() & 1) == verdict,
                                f"Certificate contradicts calibrated model at u={u}",
                            )
                            for v_null in nbasis:
                                require_contract(
                                    ((v_null & phi_u).bit_count() & 1) == 0,
                                    f"Unsound certificate ignores nullspace ambiguity at u={u}",
                                )

                if true_vals != {verdict}:
                    incorrect_certificates += 1
                else:
                    true_raw_hits += w_cnt
                    true_weighted_hits += forecast_weights_8[k] * w_cnt
            else:
                # `verdict == -1` (REFUSAL): validate refusal witness!
                if p_cons and not bool(deployment.get("veto_triggered", False)):
                    wkey = f"{r_idx}:{k}"
                    require_contract(wkey in refusals, f"Missing refusal witness for ({r_idx}, {k})")
                    wobj = refusals[wkey]
                    reason = wobj.get("reason")
                    if reason == "RECORD_COLLISION_AMBIGUITY":
                        wp = wobj.get("witness_pair")
                        require_contract(
                            isinstance(wp, list) and len(wp) == 2 and recs[wp[0]] == r_idx and recs[wp[1]] == r_idx,
                            f"Wrong-record refusal witness at {wkey}",
                        )
                        if declared_promise == "UNRESTRICTED_BOOLEAN":
                            v0 = (int(truth_y8_4096[wp[0]]) >> k) & 1
                            v1 = (int(truth_y8_4096[wp[1]]) >> k) & 1
                        else:
                            tk = theta0_8[k]
                            v0 = (tk & (IND_PHI79_TABLE[wp[0]] & dmask)).bit_count() & 1
                            v1 = (tk & (IND_PHI79_TABLE[wp[1]] & dmask)).bit_count() & 1
                        require_contract(v0 != v1, f"Non-disagreeing refusal witness pair at {wkey}")
                    elif reason == "CALIBRATION_NULLSPACE_AMBIGUITY":
                        u_st = int(wobj["u_star"])
                        v_alt = int(wobj["theta_alt_xor_mask"])
                        require_contract(recs[u_st] == r_idx and v_alt != 0, f"Invalid nullspace witness at {wkey}")
                        # Verify `v_alt` vanishes on ALL logged probes AND flips `u_st`:
                        for u_p, _y_p in probe_log:
                            require_contract(
                                ((v_alt & (IND_PHI79_TABLE[int(u_p)] & dmask)).bit_count() & 1) == 0,
                                f"Nullspace witness fails on logged probe {u_p}",
                            )
                        require_contract(
                            ((v_alt & (IND_PHI79_TABLE[u_st] & dmask)).bit_count() & 1) == 1,
                            f"Nullspace witness does not flip u_star={u_st}",
                        )
                    elif reason == "CALIBRATION_UNOBSERVED_HISTORY":
                        u_un = int(wobj["unobserved_u"])
                        require_contract(
                            recs[u_un] == r_idx and u_un not in obs_u_set,
                            f"Invalid unobserved-history refusal witness at {wkey}",
                        )
                    else:
                        raise EngineContractError(f"Unknown refusal reason {reason!r}")

    require_contract(
        incorrect_certificates == 0,
        f"Hard failure: {incorrect_certificates} incorrect certificates emitted!",
    )

    return {
        "verified": True,
        "incorrect_certificates": 0,
        "raw_coverage": true_raw_hits / (4096.0 * 8.0),
        "weighted_coverage": true_weighted_hits / (4096.0 * w_sum),
        "recomputed_total_spent_cc": recomp_tot_cc,
        "scheduled_messages_incl_zeros": int(interp["scheduled_messages_incl_zeros"]),
    }


def run_six_category_mutation_suite(
    valid_deployment: dict[str, Any],
    truth_y8_4096: Sequence[int],
    prices_cc: dict[str, int],
    budget_cc: int,
    weights_8: Sequence[float],
) -> dict[str, Any]:
    """Mutates all 6 required fields (`observation_identity`, `price`, `proof`, `messages`,
    `refusal`, `schedule` — 3 mutations per category = `18` mutations) and requires 18/18 rejection!
    """
    # Confirm unmodified receipt passes first:
    base_ok = verify_deployment_receipt_independently(
        valid_deployment, truth_y8_4096, prices_cc, budget_cc, weights_8
    )
    require_contract(base_ok["verified"] is True, "Baseline valid deployment failed independent verifier")

    mutations: list[tuple[str, str, Any]] = []

    # Category 1: `observation_identity` (3 mutations)
    def _m_obs1(d: dict[str, Any]) -> None:
        d["probe_log"][0][1] ^= 1

    def _m_obs2(d: dict[str, Any]) -> None:
        u0 = d["probe_log"][0][0]
        u_other = next(u for u in range(4096) if truth_y8_4096[u] != truth_y8_4096[u0])
        d["probe_log"][0][0] = u_other

    def _m_obs3(d: dict[str, Any]) -> None:
        d["probe_log"].append([4096, 0])

    mutations.extend(
        [
            ("observation_identity", "flip_logged_8bit_probe_response", _m_obs1),
            ("observation_identity", "swap_probe_history_index_without_output", _m_obs2),
            ("observation_identity", "out_of_domain_history_4096", _m_obs3),
        ]
    )

    # Category 2: `price` (3 mutations)
    def _m_pr1(d: dict[str, Any]) -> None:
        d["ledger_cc"]["observations_cc"] -= 1

    def _m_pr2(d: dict[str, Any]) -> None:
        # Duplicate a probe call without charging the repeat call:
        d["probe_log"].append(list(d["probe_log"][0]))

    def _m_pr3(d: dict[str, Any]) -> None:
        d["ledger_cc"]["budget_cc"] = budget_cc + 500

    mutations.extend(
        [
            ("price", "undercharge_observations_cc_by_1", _m_pr1),
            ("price", "unbilled_repeated_probe_call", _m_pr2),
            ("price", "inflated_budget_purse", _m_pr3),
        ]
    )

    # Category 3: `proof` (3 mutations)
    def _m_pf1(d: dict[str, Any]) -> None:
        # Flip a certified answer 0 -> 1 (or force a refusal -1 -> 0):
        for r_i, row in enumerate(d["cert_table"]):
            for k_i, v in enumerate(row):
                if v in (0, 1):
                    d["cert_table"][r_i][k_i] = 1 - v
                    return
                if v == -1:
                    d["cert_table"][r_i][k_i] = 0
                    return

    def _m_pf2(d: dict[str, Any]) -> None:
        # Drop probes so nullspace no longer proves a certified cell:
        d["probe_log"] = d["probe_log"][:2]
        d["ledger_cc"]["observations_count"] = 2
        d["ledger_cc"]["observations_cc"] = 2 * prices_cc["obs"]
        d["ledger_cc"]["total_spent_cc"] = (
            d["ledger_cc"]["observations_cc"]
            + d["ledger_cc"]["fitting_cc"]
            + d["ledger_cc"]["policy_execution_cc"]
            + d["ledger_cc"]["search_cc"]
            + d["ledger_cc"]["verification_cc"]
            + d["ledger_cc"]["private_bits_cc"]
            + d["ledger_cc"]["messages_cc"]
            + d["ledger_cc"]["final_memory_cc"]
        )
        d["ledger_cc"]["remaining_cc"] = budget_cc - d["ledger_cc"]["total_spent_cc"]

    def _m_pf3(d: dict[str, Any]) -> None:
        d["ledger_cc"]["verification_checks"] -= 1

    mutations.extend(
        [
            ("proof", "unsound_flipped_or_forged_certificate", _m_pf1),
            ("proof", "truncated_probe_transcript_breaking_nullspace_proof", _m_pf2),
            ("proof", "skipped_verification_check_count", _m_pf3),
        ]
    )

    # Category 4: `messages` (3 mutations)
    def _m_msg1(d: dict[str, Any]) -> None:
        # Schedule a silent zero pulse (`msg_lut_a[t] == 0`) without charging `messages_cc`!
        sa = d["schedule"]["sched_a_mask6"]
        free_t = next((t for t in range(6) if ((sa >> t) & 1) == 0), None)
        if free_t is not None:
            d["schedule"]["sched_a_mask6"] |= 1 << free_t
            d["schedule"]["msg_lut_a"][free_t] = 0
            d["schedule"]["scheduled_tx"] += 1
        else:
            d["ledger_cc"]["messages_cc"] -= prices_cc["tx"]

    def _m_msg2(d: dict[str, Any]) -> None:
        # Emit wire bits on an unscheduled tick:
        sa = d["schedule"]["sched_a_mask6"]
        free_t = next((t for t in range(6) if ((sa >> t) & 1) == 0), 0)
        d["schedule"]["sched_a_mask6"] &= ~(1 << free_t)
        d["schedule"]["msg_lut_a"][free_t] = 0xAA

    def _m_msg3(d: dict[str, Any]) -> None:
        d["schedule"]["scheduled_tx"] = int(d["schedule"]["scheduled_tx"]) + 1

    mutations.extend(
        [
            ("messages", "unbilled_scheduled_zero_transmission", _m_msg1),
            ("messages", "nonzero_wire_lut_on_unscheduled_tick", _m_msg2),
            ("messages", "mismatched_scheduled_tx_header", _m_msg3),
        ]
    )

    # Category 5: `refusal` (3 mutations)
    def _m_ref1(d: dict[str, Any]) -> None:
        if d["refusal_witnesses"]:
            k0 = next(iter(d["refusal_witnesses"]))
            del d["refusal_witnesses"][k0]
        else:
            d["cert_table"][0][0] = -1

    def _m_ref2(d: dict[str, Any]) -> None:
        if d["refusal_witnesses"]:
            k0 = next(iter(d["refusal_witnesses"]))
            d["refusal_witnesses"][k0] = {"reason": "RECORD_COLLISION_AMBIGUITY", "witness_pair": [0, 0]}
        else:
            d["cert_table"][0][0] = -1
            d["refusal_witnesses"]["0:0"] = {"reason": "RECORD_COLLISION_AMBIGUITY", "witness_pair": [0, 0]}

    def _m_ref3(d: dict[str, Any]) -> None:
        r_reach = next(r for r, row in enumerate(d["cert_table"]) if row[0] != -2)
        d["cert_table"][r_reach][0] = -2  # mark a reachable record as unreachable!

    mutations.extend(
        [
            ("refusal", "deleted_refusal_witness_entry", _m_ref1),
            ("refusal", "identical_history_pair_bogus_refusal_witness", _m_ref2),
            ("refusal", "false_unreachable_sentinel_on_reachable_record", _m_ref3),
        ]
    )

    # Category 6: `schedule` (3 mutations)
    def _m_sch1(d: dict[str, Any]) -> None:
        d["schedule"]["p_a_bits"] = 3  # exceeds 0..2 hardware cap!

    def _m_sch2(d: dict[str, Any]) -> None:
        d["schedule"]["retained_bits"] = 4  # exceeds 0..3 hardware cap!

    def _m_sch3(d: dict[str, Any]) -> None:
        # Leave dirty private state at final tick t == 5 (or out-of-bounds collector state):
        if int(d["schedule"]["p_a_bits"]) >= 1:
            d["schedule"]["priv_lut_a"][5][0] = 1
        else:
            d["schedule"]["col_next_lut"][0][0] = 1 << int(d["schedule"]["retained_bits"])

    mutations.extend(
        [
            ("schedule", "private_bits_exceed_hardware_limit_2", _m_sch1),
            ("schedule", "retained_bits_exceed_hardware_limit_3", _m_sch2),
            ("schedule", "final_tick_unreset_latch_or_oob_collector_state", _m_sch3),
        ]
    )

    results: list[dict[str, Any]] = []
    rejected_count = 0
    by_category: dict[str, int] = {}
    for cat, name, mut_fn in mutations:
        mut_doc = copy.deepcopy(valid_deployment)
        mut_fn(mut_doc)
        rejected = False
        err_msg = ""
        try:
            verify_deployment_receipt_independently(
                mut_doc, truth_y8_4096, prices_cc, budget_cc, weights_8
            )
        except Exception as exc:
            rejected = True
            err_msg = str(exc)
        require_contract(rejected, f"Mutation {cat}:{name} WAS NOT REJECTED!")
        rejected_count += 1
        by_category[cat] = by_category.get(cat, 0) + 1
        results.append({"category": cat, "mutation": name, "rejected": rejected, "error": err_msg[:140]})

    require_contract(rejected_count == 18 and len(by_category) == 6, "Mutation coverage incomplete")
    return {
        "total_mutations_tested": len(mutations),
        "total_mutations_rejected": rejected_count,
        "rejected_by_category": by_category,
        "details": results,
    }
