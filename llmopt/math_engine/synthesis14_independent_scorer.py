"""Synthesis 14 Standalone Independent Scorer, 8-Category Event-Ledger & Reservation Auditor,
Direct-Grouping 4,096-History Certifier, & 24-Mutation Rejection Suite.

Imports ZERO symbols from the isolated meta-worker (`synthesis14_isolated_meta_worker.py`) or
the preserved S13 worker (`synthesis13_isolated_deployment_worker.py`). Independently:
  1. Simulates every emitted 6-tick schedule on all `4,096` histories (`u in 0..4095`).
  2. Audits the event-level ledger across all 8 required priced categories:
       `observation`, `reasoning`, `deciding`, `experimenting`,
       `compiling`, `memory`, `communication`, `verification`
     and verifies both `actual_spent_cc <= budget_cc` AND `spent_after_cc + reserved_after_cc <= budget_cc`
     at every single ledger event!
  3. Recomputes category totals from raw probe transcripts, pilot records, schedule hardware bits,
     scheduled transmissions (including scheduled zeros), and verification checks.
  4. Checks exact validity of every accepted answer (`cert in {0, 1}` -> `0` wrong answers), keeps
     refusal (`cert == -1`) strictly distinct from wrong answers with explicit abstention counts
     and colliding/nullspace witness verification, and rejects `cert != -2` on unreachable records.
  5. Executes a 24-case adversarial mutation suite spanning all 8 priced categories, reservation
     accounting, accepted answers, refusal witnesses, and hardware bounds (`24/24` rejected).

Zero removable `assert` statements; zero built-in `hash()`; zero user-home paths.
"""

from __future__ import annotations

import copy
from typing import Any, Sequence

from llmopt.math_engine.core import EngineContractError, require_contract


S14_EIGHT_CATEGORIES: tuple[str, ...] = (
    "observation",
    "reasoning",
    "deciding",
    "experimenting",
    "compiling",
    "memory",
    "communication",
    "verification",
)

PAIR_66: tuple[tuple[int, int], ...] = tuple(
    (i, j) for i in range(12) for j in range(i + 1, 12)
)


def _rm2_row79(u: int) -> int:
    mask = 1 | ((u & 0xFFF) << 1)
    idx = 13
    for i, j in PAIR_66:
        if ((u >> i) & 1) and ((u >> j) & 1):
            mask |= 1 << idx
        idx += 1
    return mask


RM2_ROWS_4096: tuple[int, ...] = tuple(_rm2_row79(u) for u in range(4096))


def independent_interpret_s14_schedule_4096(spec: dict[str, Any]) -> dict[str, Any]:
    """Standalone bit-serial 6-tick hardware validator and 4,096-history interpreter."""
    p_a = int(spec["p_a_bits"])
    p_b = int(spec["p_b_bits"])
    r_bits = int(spec["retained_bits"])
    sa = int(spec["sched_a_mask6"])
    sb = int(spec["sched_b_mask6"])
    mla = [int(x) for x in spec["msg_lut_a"]]
    mlb = [int(x) for x in spec["msg_lut_b"]]
    pla = [[int(v) for v in row] for row in spec["priv_lut_a"]]
    plb = [[int(v) for v in row] for row in spec["priv_lut_b"]]
    clut = [[int(v) for v in row] for row in spec["col_next_lut"]]

    require_contract(0 <= p_a <= 2 and 0 <= p_b <= 2, f"Private bits out of bounds: {p_a}, {p_b}")
    require_contract(0 <= r_bits <= 3, f"Retained bits out of bounds: {r_bits}")
    require_contract(0 <= sa <= 63 and 0 <= sb <= 63, f"Schedule mask out of bounds: {sa}, {sb}")
    require_contract(
        len(mla) == 6 and len(mlb) == 6 and len(pla) == 6 and len(plb) == 6 and len(clut) == 6,
        "Malformed 6-tick LUT dimensions",
    )

    lim_a = 1 << p_a
    lim_b = 1 << p_b
    lim_c = 1 << r_bits

    for t in range(6):
        sa_on = ((sa >> t) & 1) != 0
        sb_on = ((sb >> t) & 1) != 0
        if not sa_on:
            require_contract(mla[t] == 0, f"Unscheduled Sender A tick {t} has nonzero wire LUT")
        if not sb_on:
            require_contract(mlb[t] == 0, f"Unscheduled Sender B tick {t} has nonzero wire LUT")
        require_contract(len(pla[t]) == 8 and len(plb[t]) == 8 and len(clut[t]) == 32, "Bad LUT row len")
        for ia in range(lim_a << 1):
            na = pla[t][ia]
            require_contract(0 <= na < lim_a and (t < 5 or na == 0), f"Invalid Sender A latch at t={t}")
        for ib in range(lim_b << 1):
            nb = plb[t][ib]
            require_contract(0 <= nb < lim_b and (t < 5 or nb == 0), f"Invalid Sender B latch at t={t}")
        for c in range(lim_c):
            for ma in (0, 1):
                if not sa_on and ma == 1:
                    continue
                for mb in (0, 1):
                    if not sb_on and mb == 1:
                        continue
                    cn = clut[t][(c << 2) | (ma << 1) | mb]
                    require_contract(0 <= cn < lim_c, f"Collector next state {cn} >= {lim_c} at t={t}")

    records = [0] * 4096
    reach_mask = 0
    nonzero_pulses = 0
    for u in range(4096):
        pa = 0
        pb = 0
        col = 0
        for t in range(6):
            ia = (pa << 1) | ((u >> t) & 1)
            ib = (pb << 1) | ((u >> (6 + t)) & 1)
            ma = ((mla[t] >> ia) & 1) if ((sa >> t) & 1) else 0
            mb = ((mlb[t] >> ib) & 1) if ((sb >> t) & 1) else 0
            nonzero_pulses += ma + mb
            pa = pla[t][ia]
            pb = plb[t][ib]
            col = clut[t][(col << 2) | (ma << 1) | mb]
        records[u] = col
        reach_mask |= 1 << col

    sched_tx = sa.bit_count() + sb.bit_count()
    if "scheduled_tx" in spec:
        require_contract(int(spec["scheduled_tx"]) == sched_tx, "Mismatched scheduled_tx header")

    return {
        "records_4096": records,
        "scheduled_messages_incl_zeros": sched_tx,
        "actual_nonzero_pulses_total_4096": nonzero_pulses,
        "reachable_records_mask": reach_mask,
        "reachable_records_count": reach_mask.bit_count(),
    }


def _independent_rm2_nullspace_check(
    probes: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    pivots: dict[int, tuple[int, int]] = {}
    inconsistent_mask8 = 0
    for u, y8 in probes:
        row = RM2_ROWS_4096[u]
        rhs = y8 & 0xFF
        for p in sorted(pivots.keys(), reverse=True):
            if (row >> p) & 1:
                pr, py = pivots[p]
                row ^= pr
                rhs ^= py
        if row == 0:
            if rhs != 0:
                inconsistent_mask8 |= rhs
        else:
            msb = row.bit_length() - 1
            for ep in list(pivots.keys()):
                er, ey = pivots[ep]
                if (er >> msb) & 1:
                    pivots[ep] = (er ^ row, ey ^ rhs)
            pivots[msb] = (row, rhs)

    theta0_8 = [0] * 8
    for p, (_r, py) in pivots.items():
        for k in range(8):
            if (py >> k) & 1:
                theta0_8[k] |= 1 << p

    pivot_set = set(pivots.keys())
    null_basis: list[int] = []
    for f_col in range(79):
        if f_col in pivot_set:
            continue
        vec = 1 << f_col
        for p, (pr, _py) in pivots.items():
            if (pr >> f_col) & 1:
                vec |= 1 << p
        null_basis.append(vec)

    return {
        "inconsistent_channel_mask8": inconsistent_mask8,
        "rank": len(pivots),
        "null_dim": len(null_basis),
        "theta0_8": theta0_8,
        "null_basis": null_basis,
    }


def score_s14_deployment_independently(
    receipt: dict[str, Any],
    truth_y8_4096: Sequence[int],
    prices_cc: dict[str, int],
    budget_cc: int,
    forecast_weights_8: Sequence[float],
) -> dict[str, Any]:
    """Separate scorer verifying event-level 8-category ledgers, reserved vs actual costs,
    exact accepted answers (`0` wrong allowed), and explicit abstention counts + witnesses.
    """
    require_contract(len(truth_y8_4096) == 4096, "Expected 4,096 truth entries")
    require_contract(len(forecast_weights_8) == 8 and sum(forecast_weights_8) > 0.0, "Bad forecast weights")

    # 1. Verify probe transcript against actual machine truth:
    raw_probes = receipt["probe_log"]
    require_contract(isinstance(raw_probes, list), "probe_log must be a list")
    probes: list[tuple[int, int]] = []
    for item in raw_probes:
        require_contract(
            isinstance(item, (list, tuple)) and len(item) == 2 and 0 <= int(item[0]) < 4096,
            f"Malformed probe entry: {item}",
        )
        u_q, y_q = int(item[0]), int(item[1])
        require_contract(
            y_q == int(truth_y8_4096[u_q]),
            f"Tampered observation identity at u={u_q}: logged {y_q} != truth {truth_y8_4096[u_q]}",
        )
        probes.append((u_q, y_q))

    # 2. Audit event-level ledger, reservation envelope, and all 8 priced categories:
    events = receipt["event_ledger"]
    ledger = receipt["ledger_cc"]
    require_contract(isinstance(events, list) and len(events) > 0, "Empty or invalid event_ledger")
    require_contract(int(ledger["budget_cc"]) == budget_cc, "Tampered budget_cc")

    running_spent = 0
    max_peak_committed = 0
    cat_from_events: dict[str, int] = {c: 0 for c in S14_EIGHT_CATEGORIES}
    counts_from_events: dict[str, int] = {}

    for expected_seq, ev in enumerate(events):
        require_contract(int(ev["seq"]) == expected_seq, f"Non-sequential ledger event {ev}")
        cat = str(ev["category"])
        require_contract(cat in cat_from_events, f"Unknown ledger category: {cat}")
        cnt = int(ev["count"])
        unit_p = int(ev["unit_price_cc"])
        delta = int(ev["delta_cc"])
        res_after = int(ev["reserved_after_cc"])
        sp_after = int(ev["spent_after_cc"])
        act_key = str(ev["action"])

        require_contract(cnt >= 0 and unit_p >= 0 and delta == cnt * unit_p, f"Bad event arithmetic: {ev}")
        # Check unit price matches tariff key for this action!
        expected_unit_p = int(prices_cc[act_key])
        require_contract(
            unit_p == expected_unit_p,
            f"Tampered unit price on {act_key}: event {unit_p} != tariff {expected_unit_p}",
        )
        running_spent += delta
        require_contract(sp_after == running_spent, f"Running spend mismatch at seq={expected_seq}")
        require_contract(res_after >= 0, f"Negative reservation at seq={expected_seq}")
        require_contract(
            sp_after + res_after <= budget_cc,
            f"Reserved+spent overrun at seq={expected_seq}: {sp_after} + {res_after} > {budget_cc}",
        )
        max_peak_committed = max(max_peak_committed, sp_after + res_after)
        cat_from_events[cat] += delta
        counts_from_events[act_key] = counts_from_events.get(act_key, 0) + cnt

    require_contract(int(events[-1]["reserved_after_cc"]) == 0, "Unsettled reservation at end of deployment!")
    require_contract(int(ledger["actual_spent_cc"]) == running_spent, "actual_spent_cc mismatch vs event sum")
    require_contract(
        int(ledger["peak_reserved_plus_spent_cc"]) == max_peak_committed,
        "peak_reserved_plus_spent_cc mismatch",
    )
    require_contract(
        int(ledger["remaining_cc"]) == budget_cc - running_spent and running_spent <= budget_cc,
        "Budget overrun or remaining_cc mismatch",
    )
    for c in S14_EIGHT_CATEGORIES:
        require_contract(
            int(ledger["by_category_cc"][c]) == cat_from_events[c],
            f"Category total mismatch on {c}: ledger {ledger['by_category_cc'][c]} != events {cat_from_events[c]}",
        )

    # 3. Cross-check physical schedule, probe count, and verification count against event counts:
    sim = independent_interpret_s14_schedule_4096(receipt["schedule"])
    records = sim["records_4096"]
    sched = receipt["schedule"]
    p_a = int(sched["p_a_bits"])
    p_b = int(sched["p_b_bits"])
    r_bits = int(sched["retained_bits"])
    num_cells = 1 << r_bits

    require_contract(
        counts_from_events.get("obs_probe", 0) == len(probes),
        f"Observation event count {counts_from_events.get('obs_probe', 0)} != probe_log len {len(probes)}",
    )
    require_contract(
        counts_from_events.get("priv_bit", 0) == (p_a + p_b),
        f"Private-bit charge count {counts_from_events.get('priv_bit', 0)} != {p_a + p_b}",
    )
    require_contract(
        counts_from_events.get("ret_bit", 0) == r_bits,
        f"Retained-bit charge count {counts_from_events.get('ret_bit', 0)} != {r_bits}",
    )
    require_contract(
        counts_from_events.get("comm_tx", 0) == sim["scheduled_messages_incl_zeros"],
        f"Communication tx charge {counts_from_events.get('comm_tx', 0)} != {sim['scheduled_messages_incl_zeros']}",
    )
    require_contract(
        counts_from_events.get("verify_cell", 0) >= num_cells * 8,
        f"Insufficient cell verification checks: {counts_from_events.get('verify_cell', 0)} < {num_cells * 8}",
    )

    # 4. Direct-grouping verification across all 4,096 histories + calibration nullspace check:
    cert_table = receipt["cert_table"]
    refusal_witnesses = receipt.get("refusal_witnesses", {})
    require_contract(len(cert_table) == num_cells, f"cert_table len {len(cert_table)} != {num_cells}")

    cal = _independent_rm2_nullspace_check(probes)
    inconsistent_mask8 = int(cal["inconsistent_channel_mask8"])
    declared_promise = str(receipt.get("declared_promise", "RM2_DEGREE_LE_2"))

    by_cell: list[list[int]] = [[] for _ in range(num_cells)]
    for u, r in enumerate(records):
        by_cell[r].append(u)

    w_sum = float(sum(forecast_weights_8))
    accepted_exact_raw = 0
    accepted_exact_weighted = 0.0
    wrong_accepted_answers = 0
    abstention_cell_channels = 0
    abstention_history_channels = 0
    abstention_weighted_histories = 0.0

    for r in range(num_cells):
        row = cert_table[r]
        require_contract(isinstance(row, list) and len(row) == 8, f"Bad cert_table row at r={r}")
        us = by_cell[r]
        if not us:
            for k in range(8):
                require_contract(
                    int(row[k]) == -2,
                    f"Unreachable record r={r} ch={k} must be -2, found {row[k]}",
                )
            continue

        for k in range(8):
            verdict = int(row[k])
            require_contract(verdict in (-1, 0, 1), f"Invalid reachable verdict {verdict} at ({r}, {k})")
            if verdict == -1:
                abstention_cell_channels += 1
                abstention_history_channels += len(us)
                abstention_weighted_histories += float(forecast_weights_8[k]) * len(us)
                wkey = f"{r}:{k}"
                require_contract(wkey in refusal_witnesses, f"Missing refusal witness for ({r}, {k})")
                wit = refusal_witnesses[wkey]
                w_kind = str(wit.get("kind", ""))
                if w_kind == "RECORD_COLLISION":
                    u0, u1 = int(wit["u0"]), int(wit["u1"])
                    require_contract(
                        0 <= u0 < 4096 and 0 <= u1 < 4096 and records[u0] == r and records[u1] == r and u0 != u1,
                        f"Invalid RECORD_COLLISION witness at {wkey}: {wit}",
                    )
                    # Verify the calibrated model theta0_8 indeed collides with opposite predictions on (u0, u1):
                    th = cal["theta0_8"][k]
                    b0 = ((RM2_ROWS_4096[u0] & th).bit_count()) & 1
                    b1 = ((RM2_ROWS_4096[u1] & th).bit_count()) & 1
                    require_contract(b0 != b1, f"Non-disagreeing collision witness at {wkey}")
                elif w_kind == "NULLSPACE_AMBIGUITY":
                    u0 = int(wit["u0"])
                    w_vec = int(wit["null_vec79"])
                    require_contract(
                        0 <= u0 < 4096 and records[u0] == r and w_vec != 0,
                        f"Invalid NULLSPACE_AMBIGUITY witness at {wkey}",
                    )
                    require_contract(
                        all(((RM2_ROWS_4096[up] & w_vec).bit_count() & 1) == 0 for up, _yp in probes)
                        and (((RM2_ROWS_4096[u0] & w_vec).bit_count() & 1) == 1),
                        f"Invalid nullspace orthogonality witness at {wkey}",
                    )
                elif w_kind == "PROMISE_VIOLATION_GUARD":
                    require_contract(
                        ((inconsistent_mask8 >> k) & 1) == 1 or declared_promise == "PROMISE_FALSIFIED",
                        f"Unjustified PROMISE_VIOLATION_GUARD at {wkey}",
                    )
                else:
                    raise EngineContractError(f"Unknown refusal witness kind {w_kind!r} at {wkey}")
            else:
                # Accepted answer! Must NOT emit on a promise-falsified channel AND must be sound
                # across ALL calibration-consistent RM(2,12) polynomials AND true across all 4,096 histories!
                if declared_promise == "RM2_DEGREE_LE_2":
                    require_contract(
                        ((inconsistent_mask8 >> k) & 1) == 0,
                        f"Accepted certificate emitted on promise-inconsistent channel {k}!",
                    )
                    th = cal["theta0_8"][k]
                    for u in us:
                        rm_u = RM2_ROWS_4096[u]
                        pred_b = (rm_u & th).bit_count() & 1
                        require_contract(pred_b == verdict, f"Certificate contradicts calibrated model at u={u}")
                        for nv in cal["null_basis"]:
                            require_contract(
                                ((rm_u & nv).bit_count() & 1) == 0,
                                f"Unsound certificate ignores nullspace ambiguity at u={u}, ch={k}",
                            )
                all_match_truth = True
                for u in us:
                    if ((int(truth_y8_4096[u]) >> k) & 1) != verdict:
                        wrong_accepted_answers += 1
                        all_match_truth = False
                if all_match_truth:
                    accepted_exact_raw += len(us)
                    accepted_exact_weighted += float(forecast_weights_8[k]) * len(us)

    return {
        "wrong_accepted_answers": wrong_accepted_answers,
        "exact_raw_coverage": accepted_exact_raw / (4096.0 * 8.0),
        "exact_weighted_coverage": accepted_exact_weighted / (4096.0 * w_sum),
        "abstention_cell_channels": abstention_cell_channels,
        "abstention_history_channels": abstention_history_channels,
        "abstention_raw_fraction": abstention_history_channels / (4096.0 * 8.0),
        "abstention_weighted_fraction": abstention_weighted_histories / (4096.0 * w_sum),
        "actual_spent_cc": running_spent,
        "peak_reserved_plus_spent_cc": max_peak_committed,
        "remaining_cc": budget_cc - running_spent,
        "by_category_cc": cat_from_events,
        "scheduled_messages_incl_zeros": sim["scheduled_messages_incl_zeros"],
        "reachable_records_count": sim["reachable_records_count"],
    }


def run_s14_24_mutation_suite(
    valid_receipt: dict[str, Any],
    truth_y8_4096: Sequence[int],
    prices_cc: dict[str, int],
    budget_cc: int,
    forecast_weights_8: Sequence[float],
) -> dict[str, Any]:
    """24 adversarial mutations across all 8 priced categories, reservation bounds, certificates,
    refusal witnesses, unreachable slots, and 6-tick hardware limits (`24/24` must be rejected!).
    """
    base = score_s14_deployment_independently(
        valid_receipt, truth_y8_4096, prices_cc, budget_cc, forecast_weights_8
    )
    require_contract(base["wrong_accepted_answers"] == 0, "Baseline receipt had wrong accepted answers!")

    cases: list[tuple[str, str, Any]] = []

    # 8 category ledger undercharge/price-tamper mutations (1 per category):
    for cat in S14_EIGHT_CATEGORIES:
        def _mk_cat_tamper(c_name: str):
            def _mut(d: dict[str, Any]) -> None:
                d["ledger_cc"]["by_category_cc"][c_name] = int(d["ledger_cc"]["by_category_cc"][c_name]) - 1
            return _mut
        cases.append((cat, f"tamper_category_total_{cat}", _mk_cat_tamper(cat)))

    # 2 observation identity mutations:
    def _m_obs_flip(d: dict[str, Any]) -> None:
        d["probe_log"][0][1] = int(d["probe_log"][0][1]) ^ 1

    def _m_obs_unbilled(d: dict[str, Any]) -> None:
        d["probe_log"].append(list(d["probe_log"][0]))

    # 2 reservation & purse mutations:
    def _m_res_overrun(d: dict[str, Any]) -> None:
        d["event_ledger"][0]["reserved_after_cc"] = budget_cc + 1

    def _m_unsettled_res(d: dict[str, Any]) -> None:
        d["event_ledger"][-1]["reserved_after_cc"] = 10

    def _m_unit_price_spoof(d: dict[str, Any]) -> None:
        d["event_ledger"][0]["unit_price_cc"] = max(0, int(d["event_ledger"][0]["unit_price_cc"]) - 1)
        d["event_ledger"][0]["delta_cc"] = int(d["event_ledger"][0]["count"]) * int(d["event_ledger"][0]["unit_price_cc"])

    def _m_purse_inflate(d: dict[str, Any]) -> None:
        d["ledger_cc"]["budget_cc"] = budget_cc + 500

    # 4 proof / accepted-answer / nullspace / refusal-witness mutations:
    def _m_flip_cert(d: dict[str, Any]) -> None:
        for r_i, row in enumerate(d["cert_table"]):
            for k_i, v in enumerate(row):
                if v in (0, 1):
                    d["cert_table"][r_i][k_i] = 1 - v
                    return
        d["cert_table"][0][0] = 0
        d["probe_log"] = d["probe_log"][:4]

    def _m_trunc_nullspace(d: dict[str, Any]) -> None:
        d["probe_log"] = d["probe_log"][:3]
        for ev in d["event_ledger"]:
            if ev["action"] == "obs_probe":
                ev["count"] = 3
                ev["delta_cc"] = 3 * int(ev["unit_price_cc"])
                break
        # Force a bogus accepted answer on (0, 0):
        for r_i, row in enumerate(d["cert_table"]):
            if row[0] != -2:
                row[0] = 0
                break

    def _m_del_refusal_wit(d: dict[str, Any]) -> None:
        if d["refusal_witnesses"]:
            k0 = next(iter(d["refusal_witnesses"]))
            del d["refusal_witnesses"][k0]
        else:
            d["cert_table"][0][0] = -1

    def _m_bogus_collision_wit(d: dict[str, Any]) -> None:
        d["cert_table"][0][0] = -1
        d["refusal_witnesses"]["0:0"] = {"kind": "RECORD_COLLISION", "u0": 0, "u1": 0}

    def _m_false_unreachable_on_reachable(d: dict[str, Any]) -> None:
        for r_i, row in enumerate(d["cert_table"]):
            if row[0] != -2:
                row[0] = -2
                return

    # 5 schedule / hardware / scheduled-zero mutations:
    def _m_unscheduled_wire(d: dict[str, Any]) -> None:
        d["schedule"]["sched_a_mask6"] = int(d["schedule"]["sched_a_mask6"]) & ~1
        d["schedule"]["msg_lut_a"][0] = 3

    def _m_scheduled_zero_undercharge(d: dict[str, Any]) -> None:
        # Turn on a scheduled zero transmission without paying comm_tx:
        for t in range(6):
            if ((int(d["schedule"]["sched_a_mask6"]) >> t) & 1) == 0:
                d["schedule"]["sched_a_mask6"] = int(d["schedule"]["sched_a_mask6"]) | (1 << t)
                d["schedule"]["msg_lut_a"][t] = 0
                d["schedule"]["scheduled_tx"] = int(d["schedule"]["scheduled_tx"]) + 1
                return
        d["schedule"]["scheduled_tx"] = int(d["schedule"]["scheduled_tx"]) + 1

    def _m_priv_cap_breach(d: dict[str, Any]) -> None:
        d["schedule"]["p_a_bits"] = 3

    def _m_ret_cap_breach(d: dict[str, Any]) -> None:
        d["schedule"]["retained_bits"] = 4

    def _m_unreset_tick5_latch(d: dict[str, Any]) -> None:
        d["schedule"]["p_a_bits"] = max(1, int(d["schedule"]["p_a_bits"]))
        d["schedule"]["priv_lut_a"][5][0] = 1

    cases.extend([
        ("observation", "flip_logged_probe_output", _m_obs_flip),
        ("observation", "unbilled_duplicate_probe_entry", _m_obs_unbilled),
        ("reservation", "reserved_plus_spent_exceeds_purse", _m_res_overrun),
        ("reservation", "unsettled_final_reservation", _m_unsettled_res),
        ("pricing", "spoofed_event_unit_price", _m_unit_price_spoof),
        ("pricing", "inflated_purse_budget", _m_purse_inflate),
        ("proof", "flipped_accepted_certificate", _m_flip_cert),
        ("proof", "truncated_probes_unsound_nullspace_cert", _m_trunc_nullspace),
        ("refusal", "deleted_refusal_witness", _m_del_refusal_wit),
        ("refusal", "identical_history_collision_witness", _m_bogus_collision_wit),
        ("refusal", "false_unreachable_on_reachable_record", _m_false_unreachable_on_reachable),
        ("communication", "nonzero_lut_on_unscheduled_tick", _m_unscheduled_wire),
        ("communication", "unbilled_scheduled_zero_transmission", _m_scheduled_zero_undercharge),
        ("memory", "private_latch_exceeds_2bit_cap", _m_priv_cap_breach),
        ("memory", "retained_collector_exceeds_3bit_cap", _m_ret_cap_breach),
        ("schedule", "unreset_final_tick_private_latch", _m_unreset_tick5_latch),
    ])

    require_contract(len(cases) == 24, f"Expected 24 mutations, built {len(cases)}")
    details: list[dict[str, Any]] = []
    rejected = 0
    for cat, name, fn in cases:
        tampered = copy.deepcopy(valid_receipt)
        fn(tampered)
        is_rej = False
        reason = ""
        try:
            out = score_s14_deployment_independently(
                tampered, truth_y8_4096, prices_cc, budget_cc, forecast_weights_8
            )
            if out["wrong_accepted_answers"] > 0:
                is_rej = True
                reason = f"Caught wrong_accepted_answers={out['wrong_accepted_answers']}"
        except (EngineContractError, KeyError, IndexError, TypeError, ValueError) as exc:
            is_rej = True
            reason = str(exc)
        require_contract(is_rej, f"Mutation {cat}:{name} WAS NOT REJECTED!")
        rejected += 1
        details.append({"category": cat, "mutation": name, "rejected": is_rej, "reason": reason})

    return {
        "total_mutations_tested": len(cases),
        "total_mutations_rejected": rejected,
        "details": details,
    }
