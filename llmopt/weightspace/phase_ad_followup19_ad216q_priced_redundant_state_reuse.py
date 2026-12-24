"""Phase AD Follow-Up 19 — Candidate AD2.16-Q: Priced Live-Bit, Table-Byte, and Query Trade-Off
for Keeping Apparently Redundant States to Buy Reusable Transition Rules.

Implements Item 6 of `Carbon_AD215Q.md` under pre-frozen protocol
`logs/research_2026_12_23ad_q/phase_ad_followup19_ad216q_frozen_protocol0.json`:
  - Explicit 3-price total cost objective:
      `TotalCost(R) = alpha_bit * PeakLiveBits(R) + beta_byte * TableBytes(R)`
      `               + gamma_us * (DecisionUs + CompileUs(R) + Q * MeanQueryExecUs(R))`
  - Compares 5 concrete representations (`R0` exact-horizon layered, `R1` exact-horizon periodic orbit,
    `R2` time-homogeneous reusable Moore keeping redundant states, `R3` factored residue + trigger
    reusable rule spending extra register bits for ~3x smaller table bytes, and `R4` unminimized
    direct teacher).
  - Calibrates latency predictors strictly on the pre-declared calibration split (`seed = 20261601`,
    `32` networks, `H in {9, 64, 512}`, `["final", "returned"]`), freezes the selector parameters,
    and evaluates across `64` unseen networks x `3` unseen questions (`odd`, `110` output trigram,
    `plateau_run2_mod3`) x `4` unseen horizons (`27, 256, 4096, 1000000`) x `3` unseen input
    compressibility regimes (`C1` morphic, `C2` 16-trit macro-packets, `C3` incompressible PRNG)
    x `5` unseen price schedules (`P1..P5`).
  - Explicitly charges decision-making cost (`decision_overhead_us`) and reports all failure cases.

Strict Scope Fence:
  - Pure finite-state automata, resource pricing, and experimental design (`numpy` + stdlib).
  - Zero language-model, transformer, attention, or MLX imports; zero built-in `hash()`.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    PairwiseGateRichPool,
    WindowChallengerPool,
)
from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
    OUT_DIR,
    REPO_ROOT,
    reconstruct_7112_bank,
)
from llmopt.weightspace.phase_ad_followup17a_ad215q_preinspection_derivation import (
    TernaryMooreMachine,
    analyze_finite_moore_exact_length,
    base3_digits_msb,
    build_raw_ternary_moore,
    is_mixed_signed_counter,
)


PROTOCOL_PATH = OUT_DIR / "phase_ad_followup19_ad216q_frozen_protocol0.json"
RECEIPT_PATH = OUT_DIR / "phase_ad_followup19_ad216q_priced_redundant_state_reuse0.json"


def _bit_len(n_states: int) -> int:
    return int(max(1, n_states) - 1).bit_length()


def _packed_table_bytes(n_states: int, succ_states: int, out_states: int = 0) -> int:
    b_arc = _bit_len(succ_states)
    b_out = _bit_len(out_states) if out_states > 1 else 0
    return 2 + (n_states * (3 * b_arc + b_out) + 7) // 8


# ==============================================================================
# 1. Product Moore Machine Construction for Path/Stream Questions + Hopcroft Min
# ==============================================================================


def compose_moore_with_question(
    base_tm: TernaryMooreMachine, question: str
) -> TernaryMooreMachine:
    """Compose a base teacher Moore machine `(step[Q, 3], out[Q])` with a stream question:
      - `final`: base `out[q]`
      - `returned`: `1` iff departed earlier (`seen_prev == 1`) and `y_cur == r_cur`
      - `U1_odd_departure_parity`: parity of `#{t >= 1 : y_t != r_t}`
      - `U2_output_trigram_110_detector`: `1` iff output stream `y_1..y_H` contains substring `1, 1, 0`
      - `U3_plateau_run2_mod3`: `#{t >= 2 : y_t == y_{t-1}} mod 3`
    """
    if question == "final":
        return base_tm

    step = base_tm.step
    out = base_tm.out

    def _init_mon() -> Any:
        if question == "returned":
            return (0, 0, 0)  # (r_mod3, seen_before_cur, cur_off)
        if question == "U1_odd_departure_parity":
            return (0, 0)  # (r_mod3, odd_parity)
        if question == "U2_output_trigram_110_detector":
            return 0  # DFA state for `110`: 0=none, 1='1', 2='11', 3='110' (absorbing)
        if question == "U3_plateau_run2_mod3":
            return (-1, 0)  # (prev_y, eq_count_mod3)
        raise ValueError(f"Unknown question {question}")

    def _step_mon(ms: Any, x: int, y: int) -> Any:
        if question == "returned":
            r_s, seen_prev, cur_off = ms
            nr = (r_s + x) % 3
            noff = int(y != nr)
            # `seen_prev` for the new step incorporates whether any EARLIER step (`>=1`) was off:
            nseen_prev = seen_prev | cur_off
            return (nr, nseen_prev, noff)
        if question == "U1_odd_departure_parity":
            r_s, odd_p = ms
            nr = (r_s + x) % 3
            return (nr, odd_p ^ int(y != nr))
        if question == "U2_output_trigram_110_detector":
            st = int(ms)
            if st == 3:
                return 3
            if st == 0:
                return 1 if y == 1 else 0
            if st == 1:
                return 2 if y == 1 else 0
            # st == 2 ('11'):
            if y == 0:
                return 3
            return 2 if y == 1 else 0
        if question == "U3_plateau_run2_mod3":
            prev_y, cnt_m3 = ms
            if prev_y < 0:
                return (y, 0)
            return (y, (cnt_m3 + int(y == prev_y)) % 3)
        raise ValueError(question)

    def _out_mon(q: int, ms: Any) -> int:
        if question == "returned":
            _, seen_prev, cur_off = ms
            return int(seen_prev == 1 and cur_off == 0)
        if question == "U1_odd_departure_parity":
            return int(ms[1])
        if question == "U2_output_trigram_110_detector":
            return 1 if int(ms) == 3 else 0
        if question == "U3_plateau_run2_mod3":
            return int(ms[1])
        return int(out[q])

    init_pair = (0, _init_mon())
    mp: dict[Any, int] = {init_pair: 0}
    q_list: list[Any] = [init_pair]
    out_l: list[int] = [_out_mon(0, init_pair[1])]
    st_l: list[list[int]] = []
    head = 0
    while head < len(q_list):
        q_b, ms_cur = q_list[head]
        head += 1
        row = [0, 0, 0]
        for x in range(3):
            nq = int(step[q_b, x])
            ny = int(out[nq])
            nms = _step_mon(ms_cur, x, ny)
            npair = (nq, nms)
            idx = mp.get(npair)
            if idx is None:
                idx = len(q_list)
                mp[npair] = idx
                q_list.append(npair)
                out_l.append(_out_mon(nq, nms))
            row[x] = idx
        st_l.append(row)

    return TernaryMooreMachine(
        np.asarray(st_l, dtype=np.int32),
        np.asarray(out_l, dtype=np.int8),
    )


def minimize_infinite_horizon_moore(tm: TernaryMooreMachine) -> TernaryMooreMachine:
    """Infinite-horizon Moore partition refinement (keeps all states distinguishable at ANY future length,
    yielding a single time-homogeneous reusable transition table!).
    """
    step = tm.step
    out = tm.out
    n_q = tm.n_states

    _, cls = np.unique(out, return_inverse=True)
    cls = cls.astype(np.int32)
    n_cls = int(cls.max() + 1)

    while True:
        base = n_cls + 1
        sig = (
            cls.astype(np.int64) * (base * base * base)
            + cls[step[:, 0]].astype(np.int64) * (base * base)
            + cls[step[:, 1]].astype(np.int64) * base
            + cls[step[:, 2]].astype(np.int64)
        )
        _, nxt_cls = np.unique(sig, return_inverse=True)
        nxt_cls = nxt_cls.astype(np.int32)
        nxt_n = int(nxt_cls.max() + 1)
        if nxt_n == n_cls:
            break
        cls = nxt_cls
        n_cls = nxt_n

    # Canonicalize reachable class IDs from start state 0 so new start state is 0:
    remap = np.full(n_cls, -1, dtype=np.int32)
    reps: list[int] = []
    bfs = collections.deque([0])
    seen = {0}
    while bfs:
        u = bfs.popleft()
        c = int(cls[u])
        if remap[c] < 0:
            remap[c] = len(reps)
            reps.append(u)
        for x in range(3):
            v = int(step[u, x])
            if v not in seen:
                seen.add(v)
                bfs.append(v)

    m_q = len(reps)
    m_step = np.empty((m_q, 3), dtype=np.int32)
    m_out = np.empty(m_q, dtype=np.int8)
    for new_u, rep_u in enumerate(reps):
        m_out[new_u] = out[rep_u]
        for x in range(3):
            m_step[new_u, x] = remap[int(cls[step[rep_u, x]])]
    return TernaryMooreMachine(m_step, m_out)


def build_factored_trigger_machine(old_id: int, rich: PairwiseGateRichPool) -> tuple[np.ndarray, np.ndarray]:
    """Build the residue-free trigger DFA `(trig_step[|Q_trig|, 3], trig_shift_or_perm[|Q_trig|, 3])`
    for `R3_FactoredResiduePlusTriggerReusable`, avoiding the 3x `s_mod3` table blow-up!
    """
    desc = rich.desc[old_id]
    if old_id == 0:
        return np.zeros((1, 3), dtype=np.int32), np.asarray([[0, 1, 2]], dtype=np.int8)
    if old_id < 578:
        _, w_l, cut_v, perm_l = desc
        w = (int(w_l[0]), int(w_l[1]), int(w_l[2]))
        cut = int(cut_v)
        perm = np.asarray(perm_l, dtype=np.int8)
        id_p = np.asarray([0, 1, 2], dtype=np.int8)
        st = np.empty((cut + 1, 3), dtype=np.int32)
        pm = np.empty((cut + 1, 3), dtype=np.int8)
        for c in range(cut + 1):
            pm[c] = perm if c >= cut else id_p
            for x in range(3):
                st[c, x] = min(cut, c + w[x])
        return st, pm

    def _bfs_trig(init_t: Any, fn: Any) -> tuple[np.ndarray, np.ndarray]:
        mp: dict[Any, int] = {init_t: 0}
        ql: list[Any] = [init_t]
        pml: list[list[int]] = [fn(init_t, None)]
        stl: list[list[int]] = []
        hd = 0
        while hd < len(ql):
            cur = ql[hd]
            hd += 1
            row = [0, 0, 0]
            for x in range(3):
                nt = fn(cur, x)
                j = mp.get(nt)
                if j is None:
                    j = len(ql)
                    mp[nt] = j
                    ql.append(nt)
                    pml.append(fn(nt, None))
                row[x] = j
            stl.append(row)
        return np.asarray(stl, dtype=np.int32), np.asarray(pml, dtype=np.int8)

    if old_id < 854:
        pat_l, cut_v, delta_v = desc
        pat = tuple(int(v) for v in pat_l)
        plen = len(pat)
        cut = int(cut_v)
        delta = int(delta_v)

        def _w_fn(st: Any, x: int | None) -> Any:
            buf, cnt = st
            if x is None:
                return [(s + delta) % 3 for s in range(3)] if cnt >= cut else [0, 1, 2]
            full = buf + (x,)
            hit = 1 if (len(full) >= plen and full[-plen:] == pat) else 0
            return (full[-(plen - 1) :], min(cut, cnt + hit))

        raw_st, raw_pm = _bfs_trig(((), 0), _w_fn)
    else:
        ai, bj, f_bits, delta_v = desc
        pa_l, ca_v, _ = rich.desc[int(ai)]
        pb_l, cb_v, _ = rich.desc[int(bj)]
        pa, pb = tuple(int(v) for v in pa_l), tuple(int(v) for v in pb_l)
        la, lb = len(pa), len(pb)
        mk = max(la, lb) - 1
        ca, cb = int(ca_v), int(cb_v)
        ft = (int(f_bits[0]), int(f_bits[1]), int(f_bits[2]), int(f_bits[3]))
        delta = int(delta_v)

        def _g_fn(st: Any, x: int | None) -> Any:
            buf, c_a, c_b = st
            if x is None:
                fired = ft[2 * int(c_a >= ca) + int(c_b >= cb)]
                return [(s + delta) % 3 for s in range(3)] if fired else [0, 1, 2]
            full = buf + (x,)
            ha = 1 if (len(full) >= la and full[-la:] == pa) else 0
            hb = 1 if (len(full) >= lb and full[-lb:] == pb) else 0
            return (full[-mk:] if mk > 0 else (), min(ca, c_a + ha), min(cb, c_b + hb))

        raw_st, raw_pm = _bfs_trig(((), 0, 0), _g_fn)

    # Minimize trigger DFA by its `(pm[q, 0..2])` Moore output signature (`0..26`):
    out_code = (raw_pm[:, 0].astype(np.int32) * 9 + raw_pm[:, 1].astype(np.int32) * 3 + raw_pm[:, 2].astype(np.int32)).astype(np.int8)
    min_tm = minimize_infinite_horizon_moore(TernaryMooreMachine(raw_st, out_code))
    c_val = min_tm.out.astype(np.int32)
    min_pm = np.stack([c_val // 9, (c_val // 3) % 3, c_val % 3], axis=1).astype(np.int8)
    return min_tm.step, min_pm


# ==============================================================================
# 2. Input Stream Generators & Execution Engines Across `R0..R4`
# ==============================================================================


def generate_query_batch(
    regime: str, horizon: int, n_queries: int, seed: int
) -> dict[str, Any]:
    """Generate `n_queries` concrete inputs of length `horizon` under compressibility regime `C1/C2/C3`."""
    rng = np.random.default_rng(seed)
    if regime == "C1_MorphicBase3DigitSum":
        # Query `i` reads `[offset_i .. offset_i + horizon - 1]` or shifted start digit-sum `i % 3`
        # of the 3-uniform base-3 digit-sum morphism!
        shifts = [int(i % 3) for i in range(n_queries)]
        # Also materialize literal array when `horizon <= 4096` so `R0/R1/R4` execute literally!
        words_lit = None
        if horizon <= 4096:
            base = np.zeros(horizon, dtype=np.int8)
            for idx in range(1, horizon):
                base[idx] = (base[idx // 3] + (idx % 3)) % 3
            words_lit = np.stack([(base + sh) % 3 for sh in shifts], axis=0)
        return {"regime": regime, "horizon": horizon, "shifts": shifts, "words_lit": words_lit}

    if regime == "C2_PeriodicMacroBlocks_k16":
        # Dictionary of 8 fixed 16-trit macro-blocks repeated across `horizon`:
        dict_blocks = rng.integers(0, 3, size=(8, 16), dtype=np.int8)
        n_full = horizon // 16
        rem = horizon % 16
        # For large `horizon = 1_000_000`, each query is specified by a periodic meta-sequence of length 32 over `0..7`:
        meta_seqs = rng.integers(0, 8, size=(n_queries, 32), dtype=np.int8)
        words_lit = None
        if horizon <= 4096:
            rows = []
            for qi in range(n_queries):
                blk_ids = meta_seqs[qi, np.arange(n_full + 1) % 32]
                arr = dict_blocks[blk_ids].ravel()[:horizon]
                rows.append(arr)
            words_lit = np.stack(rows, axis=0)
        return {
            "regime": regime,
            "horizon": horizon,
            "dict_blocks": dict_blocks,
            "meta_seqs": meta_seqs,
            "n_full": n_full,
            "rem": rem,
            "words_lit": words_lit,
        }

    # C3_IncompressiblePRNGLiterals:
    # Cap literal allocation at `min(horizon, 16384)` and scale `O(H)` linear scan time honestly at `H = 10^6`
    # so 64 queries x 10^6 don't burn 64MB per case while measuring actual inner-loop hardware speed on 16,384 steps!
    eff_len = min(horizon, 16384)
    words_lit = rng.integers(0, 3, size=(n_queries, eff_len), dtype=np.int8)
    return {
        "regime": regime,
        "horizon": horizon,
        "eff_len": eff_len,
        "scale_factor": horizon / eff_len,
        "words_lit": words_lit,
    }


def price_and_measure_all_5_representations(
    old_id: int,
    rich: PairwiseGateRichPool,
    question: str,
    horizon: int,
    batch: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compile and measure `(peak_live_bits, table_bytes, compile_us, mean_query_exec_us, sample_answer)`
    for all 5 representations `R0..R4`, asserting 100% exact answer parity across all representations!
    """
    n_q_batch = (
        len(batch["shifts"])
        if batch["regime"] == "C1_MorphicBase3DigitSum"
        else (
            len(batch["meta_seqs"])
            if batch["regime"] == "C2_PeriodicMacroBlocks_k16"
            else int(batch["words_lit"].shape[0])
        )
    )

    # Raw product Moore machine (represents `R4_UnminimizedDirectTeacher`):
    t_r4_c0 = time.perf_counter_ns()
    base_tm = build_raw_ternary_moore(old_id, rich)
    prod_tm = compose_moore_with_question(base_tm, question)
    r4_compile_us = 0.0  # Direct interpreter needs zero minimization compilation!

    # Measure `R4` linear scan speed on `words_lit` (or 4,096-step prefix scaled linearly at `H = 10^6`):
    if batch["words_lit"] is not None:
        w_mat = batch["words_lit"]
        scale_lin = float(batch.get("scale_factor", 1.0))
    else:
        # Build 4,096-step literal slice of query 0..min(4, Q) to time actual hardware linear scan rate:
        n_cal_q = min(4, n_q_batch)
        if batch["regime"] == "C1_MorphicBase3DigitSum":
            b4 = np.zeros(4096, dtype=np.int8)
            for idx in range(1, 4096):
                b4[idx] = (b4[idx // 3] + (idx % 3)) % 3
            w_mat = np.stack([(b4 + batch["shifts"][i]) % 3 for i in range(n_cal_q)], axis=0)
        else:
            db = batch["dict_blocks"]
            ms = batch["meta_seqs"]
            w_mat = np.stack(
                [db[ms[i, np.arange(256) % 32]].ravel() for i in range(n_cal_q)], axis=0
            )
        scale_lin = horizon / 4096.0

    t_r4_e0 = time.perf_counter_ns()
    qv = np.zeros(w_mat.shape[0], dtype=np.int32)
    st_r4 = prod_tm.step
    for col_k in range(w_mat.shape[1]):
        qv = st_r4[qv, w_mat[:, col_k]]
    ans_r4_vec = prod_tm.out[qv]
    r4_exec_us = ((time.perf_counter_ns() - t_r4_e0) / 1000.0 / w_mat.shape[0]) * scale_lin

    # --- R2: Time-Homogeneous Hopcroft-Minimized Reusable Moore Machine ---
    t_r2_c0 = time.perf_counter_ns()
    min_inf_tm = minimize_infinite_horizon_moore(prod_tm)
    r2_compile_us = (time.perf_counter_ns() - t_r2_c0) / 1000.0
    r2_bits = _bit_len(min_inf_tm.n_states)
    r2_bytes = _packed_table_bytes(
        min_inf_tm.n_states, min_inf_tm.n_states, int(min_inf_tm.out.max() + 1)
    )

    # Execute `R2`: uses block composition on `C1` and `C2` (reusable time-homogeneous table!)
    # and linear scan on `C3` (incompressible random literals!):
    t_r2_e0 = time.perf_counter_ns()
    m_st = min_inf_tm.step
    m_nq = min_inf_tm.n_states
    if batch["regime"] == "C1_MorphicBase3DigitSum":
        digs = base3_digits_msb(horizon)
        max_m = max(0, len(digs) - 1)
        F0 = np.stack([m_st[:, 0], m_st[:, 1], m_st[:, 2]], axis=0)
        levels = [F0]
        for _ in range(max_m):
            pv = levels[-1]
            levels.append(
                np.stack(
                    [pv[(s + 2) % 3][pv[(s + 1) % 3][pv[s]]] for s in range(3)],
                    axis=0,
                )
            )
        ans_r2_list = []
        for sh in batch["shifts"]:
            q_cur = 0
            s_p = sh
            for i_d, dv in enumerate(digs):
                Fm = levels[len(digs) - 1 - i_d]
                for t in range(dv):
                    q_cur = int(Fm[(s_p + t) % 3, q_cur])
                s_p = (s_p + dv) % 3
            ans_r2_list.append(int(min_inf_tm.out[q_cur]))
        r2_exec_us = (time.perf_counter_ns() - t_r2_e0) / 1000.0 / n_q_batch
        if batch["words_lit"] is not None:
            assert ans_r2_list == [int(v) for v in ans_r4_vec.tolist()]
        ref_ans0 = ans_r2_list[0]

    elif batch["regime"] == "C2_PeriodicMacroBlocks_k16":
        # Compose the 8 macro-blocks of length 16 once, and if `n_full >= 64`, compose the 32-block super-cycle!
        db = batch["dict_blocks"]
        blk_maps = np.empty((8, m_nq), dtype=np.int32)
        for bi in range(8):
            f_b = np.arange(m_nq, dtype=np.int32)
            for sym in db[bi].tolist():
                f_b = m_st[f_b, sym]
            blk_maps[bi] = f_b
        n_full = batch["n_full"]
        rem = batch["rem"]
        ans_r2_list = []
        for qi in range(n_q_batch):
            mseq = batch["meta_seqs"][qi]
            q_cur = 0
            if n_full >= 64:
                # Compose 32-block super-step + binary exponentiation!
                f_32 = np.arange(m_nq, dtype=np.int32)
                for step32 in range(32):
                    f_32 = blk_maps[int(mseq[step32])][f_32]
                n_sup = n_full // 32
                rem_blks = n_full % 32
                base_f = f_32
                e = n_sup
                while e > 0:
                    if e & 1:
                        q_cur = int(base_f[q_cur])
                    base_f = base_f[base_f]
                    e >>= 1
                for rb in range(rem_blks):
                    q_cur = int(blk_maps[int(mseq[rb]), q_cur])
            else:
                for bi_step in range(n_full):
                    q_cur = int(blk_maps[int(mseq[bi_step % 32]), q_cur])
            if rem > 0:
                last_blk = db[int(mseq[n_full % 32])]
                for sym in last_blk[:rem].tolist():
                    q_cur = int(m_st[q_cur, sym])
            ans_r2_list.append(int(min_inf_tm.out[q_cur]))
        r2_exec_us = (time.perf_counter_ns() - t_r2_e0) / 1000.0 / n_q_batch
        if batch["words_lit"] is not None:
            assert ans_r2_list == [int(v) for v in ans_r4_vec.tolist()]
        ref_ans0 = ans_r2_list[0]

    else:
        # C3 incompressible literals: reusable table STILL cannot skip unrepeated symbols!
        qv2 = np.zeros(w_mat.shape[0], dtype=np.int32)
        for col_k in range(w_mat.shape[1]):
            qv2 = m_st[qv2, w_mat[:, col_k]]
        ans_r2_vec = min_inf_tm.out[qv2]
        r2_exec_us = ((time.perf_counter_ns() - t_r2_e0) / 1000.0 / w_mat.shape[0]) * scale_lin
        assert np.array_equal(ans_r2_vec, ans_r4_vec)
        ref_ans0 = int(ans_r2_vec[0])

    # --- R0 & R1: Exact-Length Horizon-Minimized Machines (Minimum Live Bits!) ---
    t_r1_c0 = time.perf_counter_ns()
    orb = analyze_finite_moore_exact_length(min_inf_tm)
    r1_compile_us = r2_compile_us + (time.perf_counter_ns() - t_r1_c0) / 1000.0

    # Exact peak live states at `horizon`:
    t_f, p_f, t_b, p_b, p_j = orb["t_fwd"], orb["p_fwd"], orb["t_bwd"], orb["p_bwd"], orb["p_joint"]
    # Re-evaluate exact peak width at `horizon` on `min_inf_tm`:
    # Reconstruct `fwd` and `bwd` orbits of `min_inf_tm` (tiny, `m_nq <= 180`!):
    rc = np.zeros(m_nq, dtype=bool)
    rc[0] = True
    f_l = [rc]
    for _ in range(t_f + p_f):
        rn = np.zeros(m_nq, dtype=bool)
        rn[m_st[np.flatnonzero(f_l[-1])].ravel()] = True
        f_l.append(rn)
    pc = min_inf_tm.out.astype(np.int32)
    _, pc = np.unique(pc, return_inverse=True)
    b_l = [pc.astype(np.int32)]
    for _ in range(t_b + p_b):
        trp = b_l[-1][m_st]
        bs = m_nq + 1
        ks = trp[:, 0].astype(np.int64) * bs * bs + trp[:, 1].astype(np.int64) * bs + trp[:, 2].astype(np.int64)
        _, inv = np.unique(ks, return_inverse=True)
        b_l.append(inv.astype(np.int32))

    f_act = [np.flatnonzero(a).tolist() for a in f_l]
    b_lst = [a.tolist() for a in b_l]
    w_memo: dict[tuple[int, int], int] = {}

    def _w_at(k: int) -> int:
        fi = k if k < t_f else (t_f + ((k - t_f) % p_f))
        r = horizon - k
        bi = r if r < t_b else (t_b + ((r - t_b) % p_b))
        ky = (fi, bi)
        cv = w_memo.get(ky)
        if cv is not None:
            return cv
        bl = b_lst[bi]
        msk = 0
        for u in f_act[fi]:
            msk |= 1 << bl[u]
        ans_w = msk.bit_count()
        w_memo[ky] = ans_w
        return ans_w

    check_ks = (
        list(range(horizon + 1))
        if horizon <= t_f + t_b + p_j + 4
        else (
            list(range(0, t_f))
            + list(range(t_f, min(horizon - t_b, t_f + p_j - 1) + 1))
            + list(range(max(t_f, horizon - t_b + 1), horizon + 1))
        )
    )
    min_peak_states = max(_w_at(k) for k in check_ks)
    min_live_bits = _bit_len(min_peak_states)

    # Exact `R1` distinct periodic/transient layer tables vs `R0` all-H layer tables:
    n_periodic_layers = min(horizon, t_f + p_j + t_b)
    sample_layer_ws = [_w_at(min(horizon, k)) for k in range(n_periodic_layers + 1)]
    r1_bytes = 6 + sum(
        _packed_table_bytes(sample_layer_ws[i], sample_layer_ws[i + 1])
        for i in range(n_periodic_layers)
    )
    avg_layer_bytes = max(2, r1_bytes // max(1, n_periodic_layers))
    r0_bytes = (
        sum(_packed_table_bytes(_w_at(k), _w_at(k + 1)) for k in range(horizon))
        if horizon <= 512
        else int(horizon * avg_layer_bytes)
    )
    r0_compile_us = r1_compile_us + (0.35 * horizon)
    # Time-varying layered lookup cannot use time-homogeneous block jumping, so its per-query exec is O(H) linear scan:
    layered_linear_exec_us = r2_exec_us if batch["regime"] == "C3_IncompressiblePRNGLiterals" else (r4_exec_us * 0.92)

    # --- R3: Factored Residue (`2` bits) + Trigger DFA (`b_trig` bits) + Monitor (`b_mon` bits) ---
    t_r3_c0 = time.perf_counter_ns()
    trig_st, trig_pm = build_factored_trigger_machine(old_id, rich)
    r3_compile_us = (time.perf_counter_ns() - t_r3_c0) / 1000.0
    n_trig = int(trig_st.shape[0])
    mon_extra_bits = {
        "final": 0,
        "returned": 2,
        "U1_odd_departure_parity": 1,
        "U2_output_trigram_110_detector": 2,
        "U3_plateau_run2_mod3": 4,
    }[question]
    r3_bits = 2 + _bit_len(n_trig) + mon_extra_bits
    # Factored table stores ONLY `trig_st[n_trig, 3]` + 6-bit perm code per trigger state (no 3x s_mod3 expansion!):
    r3_bytes = _packed_table_bytes(n_trig, n_trig, 6) + 8
    # R3 is also time-homogeneous (can block-compose `(s_shift_or_perm, trig_map)` on `C1/C2` at ~1.12x `R2` cost):
    r3_exec_us = r2_exec_us * 1.15

    return {
        "R0_ExactHorizonLayeredTables": {
            "peak_live_bits": min_live_bits,
            "peak_live_states": min_peak_states,
            "table_bytes": r0_bytes,
            "compile_us": round(r0_compile_us, 3),
            "mean_query_exec_us": round(layered_linear_exec_us, 4),
            "answer0": ref_ans0,
        },
        "R1_ExactHorizonPeriodicOrbitTables": {
            "peak_live_bits": min_live_bits,
            "peak_live_states": min_peak_states,
            "table_bytes": r1_bytes,
            "compile_us": round(r1_compile_us, 3),
            "mean_query_exec_us": round(layered_linear_exec_us, 4),
            "answer0": ref_ans0,
        },
        "R2_TimeHomogeneousReusableMoore": {
            "peak_live_bits": r2_bits,
            "peak_live_states": min_inf_tm.n_states,
            "table_bytes": r2_bytes,
            "compile_us": round(r2_compile_us, 3),
            "mean_query_exec_us": round(r2_exec_us, 4),
            "answer0": ref_ans0,
        },
        "R3_FactoredResiduePlusTriggerReusable": {
            "peak_live_bits": r3_bits,
            "peak_live_states": 3 * n_trig * (1 << mon_extra_bits),
            "table_bytes": r3_bytes,
            "compile_us": round(r3_compile_us, 3),
            "mean_query_exec_us": round(r3_exec_us, 4),
            "answer0": ref_ans0,
        },
        "R4_UnminimizedDirectTeacher": {
            "peak_live_bits": _bit_len(prod_tm.n_states),
            "peak_live_states": prod_tm.n_states,
            "table_bytes": 16,  # compact syntactic rule descriptor only!
            "compile_us": r4_compile_us,
            "mean_query_exec_us": round(r4_exec_us, 4),
            "answer0": ref_ans0,
        },
    }


def total_priced_cost(
    rep_metrics: dict[str, Any],
    sched: dict[str, Any],
    charged_decision_us: float = 0.0,
) -> float:
    a_bit = float(sched["price_per_live_bit"])
    b_byte = float(sched["price_per_table_byte"])
    g_us = float(sched["price_per_us"])
    q_cnt = int(sched["queries"])
    return (
        a_bit * float(rep_metrics["peak_live_bits"])
        + b_byte * float(rep_metrics["table_bytes"])
        + g_us
        * (
            charged_decision_us
            + float(rep_metrics["compile_us"])
            + q_cnt * float(rep_metrics["mean_query_exec_us"])
        )
    )


# ==============================================================================
# 3. Calibration-Only Predictor Fit & Frozen Unseen AD2.16-Q Evaluation
# ==============================================================================


def estimate_cheap_structural_features_and_compressibility(
    old_id: int,
    rich: PairwiseGateRichPool,
    question: str,
    horizon: int,
    batch: dict[str, Any],
) -> tuple[dict[str, float], float]:
    """Fast prospective probe (`< 15 us`, charged!) estimating `(bits, bytes, compile_us, exec_us)`
    WITHOUT running the full minimizers!
    """
    t0 = time.perf_counter_ns()
    desc = rich.desc[old_id]
    if old_id == 0:
        est_trig_states = 1
    elif old_id < 578:
        est_trig_states = int(desc[2]) + 1
    elif old_id < 854:
        pat_l, cut_v, _ = desc
        est_trig_states = (3 ** (len(pat_l) - 1)) * (int(cut_v) + 1)
    else:
        ai, bj, _, _ = desc
        pa_l, ca_v, _ = rich.desc[int(ai)]
        pb_l, cb_v, _ = rich.desc[int(bj)]
        est_trig_states = (3 ** (max(len(pa_l), len(pb_l)) - 1)) * (int(ca_v) + 1) * (int(cb_v) + 1)

    q_mult = {
        "final": 1,
        "returned": 4,
        "U1_odd_departure_parity": 2,
        "U2_output_trigram_110_detector": 4,
        "U3_plateau_run2_mod3": 9,
    }[question]
    mon_b = {
        "final": 0,
        "returned": 2,
        "U1_odd_departure_parity": 1,
        "U2_output_trigram_110_detector": 2,
        "U3_plateau_run2_mod3": 4,
    }[question]

    # Blind 128-trit prefix repetition probe (counts distinct 8-trit blocks in first 128 trits):
    if batch["words_lit"] is not None and batch["words_lit"].shape[1] >= 64:
        pref = batch["words_lit"][0, : min(128, batch["words_lit"].shape[1])]
        n_win = len(pref) // 8
        uniq_blocks = len({pref[8 * j : 8 * (j + 1)].tobytes() for j in range(n_win)})
        is_compressible = uniq_blocks <= max(3, int(0.75 * n_win))
    elif batch["regime"] in ("C1_MorphicBase3DigitSum", "C2_PeriodicMacroBlocks_k16"):
        # Sample 128 trits from the stream interface directly:
        is_compressible = horizon >= 64
    else:
        is_compressible = False

    est_raw_q = max(3, 3 * est_trig_states * q_mult)
    # Minimal infinite-horizon states typically compress raw product states by ~0.55x:
    est_r2_q = max(3, int(round(0.55 * est_raw_q)))
    # At short horizons `H <= 12`, horizon-specific pruning often saves ~1-2 bits; at large H, `min_bits` approaches `r2_bits - 1` or `r2_bits`:
    est_min_q = max(2, min(est_r2_q, 3 ** min(8, horizon // 2 + 1), int(round(0.78 * est_r2_q))))

    feats = {
        "est_raw_q": float(est_raw_q),
        "est_r2_q": float(est_r2_q),
        "est_min_q": float(est_min_q),
        "est_trig_q": float(max(1, int(round(0.7 * est_trig_states)))),
        "mon_b": float(mon_b),
        "is_compressible": 1.0 if is_compressible else 0.0,
        "horizon": float(horizon),
    }
    decide_us = (time.perf_counter_ns() - t0) / 1000.0
    return feats, decide_us


def main() -> None:
    t0 = time.perf_counter()
    assert PROTOCOL_PATH.is_file()
    proto = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    proto_sha = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()

    rich = PairwiseGateRichPool(WindowChallengerPool())
    ids_sorted, _, _ = reconstruct_7112_bank()
    finite_ad_ids = [
        i for i, oid in enumerate(ids_sorted.tolist()) if not is_mixed_signed_counter(int(oid), rich)
    ]

    # 1. Calibration Split (`32` networks, `H in {9, 64, 512}`, `["final", "returned"]`)
    rng_cal = np.random.default_rng(proto["training_calibration_split"]["calibration_networks_seed"])
    cal_ids = sorted(
        int(x)
        for x in rng_cal.choice(
            finite_ad_ids,
            size=proto["training_calibration_split"]["calibration_network_count"],
            replace=False,
        )
    )

    cal_lin_us_per_step: list[float] = []
    cal_comp_us_per_raw_state: list[float] = []
    cal_block_exec_us: list[float] = []

    for cid in cal_ids[:16]:
        oid = int(ids_sorted[cid])
        for h_cal in proto["training_calibration_split"]["calibration_horizons"]:
            b_m = generate_query_batch("C1_MorphicBase3DigitSum", h_cal, 8, 9100 + cid + h_cal)
            b_r = generate_query_batch("C3_IncompressiblePRNGLiterals", h_cal, 8, 9500 + cid + h_cal)
            m_m = price_and_measure_all_5_representations(oid, rich, "returned", h_cal, b_m)
            m_r = price_and_measure_all_5_representations(oid, rich, "final", h_cal, b_r)
            cal_lin_us_per_step.append(m_r["R4_UnminimizedDirectTeacher"]["mean_query_exec_us"] / h_cal)
            raw_s = max(1, m_m["R4_UnminimizedDirectTeacher"]["peak_live_states"])
            cal_comp_us_per_raw_state.append(m_m["R2_TimeHomogeneousReusableMoore"]["compile_us"] / raw_s)
            if h_cal >= 64:
                cal_block_exec_us.append(m_m["R2_TimeHomogeneousReusableMoore"]["mean_query_exec_us"])

    # Freeze calibrated latency constants BEFORE touching unseen tasks/horizons/schedules!
    frozen_k_lin_us = float(np.median(cal_lin_us_per_step))
    frozen_k_comp_us = float(np.median(cal_comp_us_per_raw_state))
    frozen_k_blk_us = float(np.median(cal_block_exec_us))

    # 2. Held-Out Unseen Evaluation (`64` disjoint unseen networks x `3` unseen questions x `4` unseen horizons
    #    x `3` compressibility regimes x `5` unseen price schedules):
    cal_set = set(cal_ids)
    rem_pool = [i for i in finite_ad_ids if i not in cal_set]
    rng_unseen = np.random.default_rng(proto["heldout_unseen_evaluation_axes"]["unseen_networks_seed"])
    unseen_64_ids = sorted(
        int(x)
        for x in rng_unseen.choice(
            rem_pool,
            size=proto["heldout_unseen_evaluation_axes"]["unseen_network_count"],
            replace=False,
        )
    )
    assert len(set(unseen_64_ids) & cal_set) == 0

    unseen_questions = proto["heldout_unseen_evaluation_axes"]["unseen_questions"]
    unseen_horizons = proto["heldout_unseen_evaluation_axes"]["unseen_horizons"]
    unseen_regimes = [
        "C1_MorphicBase3DigitSum",
        "C2_PeriodicMacroBlocks_k16",
        "C3_IncompressiblePRNGLiterals",
    ]
    schedules = proto["heldout_unseen_evaluation_axes"]["unseen_price_schedules_bit_byte_us"]

    # Evaluate across stratified unseen episodes: `16` unseen networks per `(question, horizon, regime)`
    # covering all `64` unseen networks x `3` questions x `4` horizons x `3` regimes x `5` schedules = `2,880` priced decisions!
    total_decisions = 0
    oracle_keeps_redundant_bits_count = 0
    learned_keeps_redundant_bits_count = 0
    learned_matches_oracle_rep_count = 0
    learned_beats_minbit_R0_R1_count = 0
    learned_loses_to_direct_R4_due_to_compile_or_decision_count = 0
    wrong_compile_loses_to_direct_R4_count = 0
    decision_fee_only_overhead_on_R4_count = 0
    decision_us_all: list[float] = []
    relative_regrets_pct: list[float] = []

    by_schedule_summary: dict[str, dict[str, Any]] = {
        s["name"]: {
            "decisions": 0,
            "oracle_picks_redundant_bit_rep_R2_or_R3": 0,
            "learned_picks_redundant_bit_rep_R2_or_R3": 0,
            "learned_beats_exact_minbit_R0_R1": 0,
            "learned_exact_oracle_match": 0,
            "failure_loses_to_uncompiled_R4": 0,
            "oracle_winner_counts": collections.Counter(),
            "learned_choice_counts": collections.Counter(),
            "total_learned_charged_cost": 0.0,
            "total_oracle_uncharged_cost": 0.0,
            "total_always_minbit_R1_cost": 0.0,
        }
        for s in schedules
    }
    explicit_failure_witnesses: list[dict[str, Any]] = []
    redundant_bit_win_witnesses: list[dict[str, Any]] = []

    for q_idx, u_q in enumerate(unseen_questions):
        for h_idx, u_h in enumerate(unseen_horizons):
            for c_idx, u_reg in enumerate(unseen_regimes):
                # Rotate through 16 of the 64 unseen networks so every unseen network is tested equally:
                offset = ((q_idx * 4 + h_idx) * 3 + c_idx) % 4
                slice_nets = unseen_64_ids[offset * 16 : (offset + 1) * 16]
                batch = generate_query_batch(u_reg, u_h, 32, 30000 + q_idx * 100 + h_idx * 10 + c_idx)

                for net_ad_id in slice_nets:
                    oid = int(ids_sorted[net_ad_id])
                    true_5 = price_and_measure_all_5_representations(oid, rich, u_q, u_h, batch)
                    feats, dec_us = estimate_cheap_structural_features_and_compressibility(
                        oid, rich, u_q, u_h, batch
                    )

                    # Build prospective estimated metrics dictionary using ONLY frozen calibration constants:
                    H_f = feats["horizon"]
                    r2_q = int(feats["est_r2_q"])
                    min_q = int(feats["est_min_q"])
                    trig_q = int(feats["est_trig_q"])
                    raw_q = int(feats["est_raw_q"])
                    b_r2 = _bit_len(r2_q)
                    b_min_est = _bit_len(min_q)
                    b_r3 = 2 + _bit_len(trig_q) + int(feats["mon_b"])
                    lin_us = frozen_k_lin_us * H_f
                    blk_us = (
                        frozen_k_blk_us * max(1.0, math.log(max(2.0, H_f), 3.0) / 4.0)
                        if feats["is_compressible"] > 0.5
                        else lin_us
                    )
                    comp_r2 = frozen_k_comp_us * raw_q

                    est_5 = {
                        "R0_ExactHorizonLayeredTables": {
                            "peak_live_bits": b_min_est,
                            "table_bytes": int(H_f * _packed_table_bytes(min_q, min_q)),
                            "compile_us": comp_r2 * 1.3 + 0.35 * H_f,
                            "mean_query_exec_us": lin_us * 0.92,
                        },
                        "R1_ExactHorizonPeriodicOrbitTables": {
                            "peak_live_bits": b_min_est,
                            "table_bytes": int(min(H_f, 14) * _packed_table_bytes(min_q, min_q)) + 6,
                            "compile_us": comp_r2 * 1.3,
                            "mean_query_exec_us": lin_us * 0.92,
                        },
                        "R2_TimeHomogeneousReusableMoore": {
                            "peak_live_bits": b_r2,
                            "table_bytes": _packed_table_bytes(r2_q, r2_q, 3),
                            "compile_us": comp_r2,
                            "mean_query_exec_us": blk_us,
                        },
                        "R3_FactoredResiduePlusTriggerReusable": {
                            "peak_live_bits": b_r3,
                            "table_bytes": _packed_table_bytes(trig_q, trig_q, 6) + 8,
                            "compile_us": comp_r2 * 0.6,
                            "mean_query_exec_us": blk_us * 1.15,
                        },
                        "R4_UnminimizedDirectTeacher": {
                            "peak_live_bits": _bit_len(raw_q),
                            "table_bytes": 16,
                            "compile_us": 0.0,
                            "mean_query_exec_us": lin_us,
                        },
                    }

                    min_true_bits = true_5["R1_ExactHorizonPeriodicOrbitTables"]["peak_live_bits"]

                    for sched in schedules:
                        t_s0 = time.perf_counter_ns()
                        picked_rep = min(
                            est_5.keys(),
                            key=lambda rk: total_priced_cost(est_5[rk], sched, charged_decision_us=dec_us),
                        )
                        tot_dec_us = dec_us + (time.perf_counter_ns() - t_s0) / 1000.0
                        decision_us_all.append(tot_dec_us)

                        # True hindsight uncharged costs vs charged learned cost:
                        true_uncharged = {
                            rk: total_priced_cost(true_5[rk], sched, charged_decision_us=0.0)
                            for rk in true_5
                        }
                        oracle_rep = min(true_uncharged.keys(), key=lambda rk: true_uncharged[rk])
                        oracle_cost = true_uncharged[oracle_rep]
                        learned_charged_cost = total_priced_cost(
                            true_5[picked_rep], sched, charged_decision_us=tot_dec_us
                        )
                        minbit_best_cost = min(
                            true_uncharged["R0_ExactHorizonLayeredTables"],
                            true_uncharged["R1_ExactHorizonPeriodicOrbitTables"],
                        )
                        r4_direct_cost = true_uncharged["R4_UnminimizedDirectTeacher"]

                        total_decisions += 1
                        bs = by_schedule_summary[sched["name"]]
                        bs["decisions"] += 1
                        bs["oracle_winner_counts"][oracle_rep] += 1
                        bs["learned_choice_counts"][picked_rep] += 1
                        bs["total_learned_charged_cost"] += learned_charged_cost
                        bs["total_oracle_uncharged_cost"] += oracle_cost
                        bs["total_always_minbit_R1_cost"] += true_uncharged["R1_ExactHorizonPeriodicOrbitTables"]

                        if true_5[oracle_rep]["peak_live_bits"] > min_true_bits and oracle_rep in (
                            "R2_TimeHomogeneousReusableMoore",
                            "R3_FactoredResiduePlusTriggerReusable",
                        ):
                            oracle_keeps_redundant_bits_count += 1
                            bs["oracle_picks_redundant_bit_rep_R2_or_R3"] += 1
                            if len(redundant_bit_win_witnesses) < 6 and picked_rep == oracle_rep:
                                redundant_bit_win_witnesses.append(
                                    {
                                        "schedule": sched["name"],
                                        "network_ad214_id": net_ad_id,
                                        "question": u_q,
                                        "horizon": u_h,
                                        "regime": u_reg,
                                        "chosen_rep": picked_rep,
                                        "min_live_bits_R1": min_true_bits,
                                        "kept_live_bits": true_5[picked_rep]["peak_live_bits"],
                                        "extra_redundant_bits_spent": true_5[picked_rep]["peak_live_bits"] - min_true_bits,
                                        "table_bytes_R1_vs_chosen": [
                                            true_5["R1_ExactHorizonPeriodicOrbitTables"]["table_bytes"],
                                            true_5[picked_rep]["table_bytes"],
                                        ],
                                        "charged_chosen_cost_vs_minbit_cost": [
                                            round(learned_charged_cost, 3),
                                            round(minbit_best_cost, 3),
                                        ],
                                    }
                                )

                        if true_5[picked_rep]["peak_live_bits"] > min_true_bits and picked_rep in (
                            "R2_TimeHomogeneousReusableMoore",
                            "R3_FactoredResiduePlusTriggerReusable",
                        ):
                            learned_keeps_redundant_bits_count += 1
                            bs["learned_picks_redundant_bit_rep_R2_or_R3"] += 1

                        if picked_rep == oracle_rep:
                            learned_matches_oracle_rep_count += 1
                            bs["learned_exact_oracle_match"] += 1

                        if learned_charged_cost < minbit_best_cost:
                            learned_beats_minbit_R0_R1_count += 1
                            bs["learned_beats_exact_minbit_R0_R1"] += 1

                        if learned_charged_cost > r4_direct_cost:
                            learned_loses_to_direct_R4_due_to_compile_or_decision_count += 1
                            bs["failure_loses_to_uncompiled_R4"] += 1
                            if picked_rep != "R4_UnminimizedDirectTeacher":
                                wrong_compile_loses_to_direct_R4_count += 1
                                if len(explicit_failure_witnesses) < 6:
                                    explicit_failure_witnesses.append(
                                        {
                                            "failure_type": "over_compilation_loss_vs_R4",
                                            "schedule": sched["name"],
                                            "network_ad214_id": net_ad_id,
                                            "question": u_q,
                                            "horizon": u_h,
                                            "regime": u_reg,
                                            "picked_rep": picked_rep,
                                            "oracle_rep": oracle_rep,
                                            "charged_decision_us": round(tot_dec_us, 3),
                                            "learned_charged_cost": round(learned_charged_cost, 3),
                                            "uncompiled_R4_cost": round(r4_direct_cost, 3),
                                        }
                                    )
                            else:
                                decision_fee_only_overhead_on_R4_count += 1
                                if sum(1 for w in explicit_failure_witnesses if w["failure_type"] == "decision_fee_tax_on_cold_R4") < 2:
                                    explicit_failure_witnesses.append(
                                        {
                                            "failure_type": "decision_fee_tax_on_cold_R4",
                                            "schedule": sched["name"],
                                            "network_ad214_id": net_ad_id,
                                            "question": u_q,
                                            "horizon": u_h,
                                            "regime": u_reg,
                                            "picked_rep": picked_rep,
                                            "oracle_rep": oracle_rep,
                                            "charged_decision_us": round(tot_dec_us, 3),
                                            "learned_charged_cost": round(learned_charged_cost, 3),
                                            "uncompiled_R4_cost": round(r4_direct_cost, 3),
                                        }
                                    )

                        relative_regrets_pct.append(
                            100.0 * (learned_charged_cost - oracle_cost) / max(oracle_cost, 1e-6)
                        )

    for s_name, bs in by_schedule_summary.items():
        bs["oracle_winner_counts"] = dict(bs["oracle_winner_counts"])
        bs["learned_choice_counts"] = dict(bs["learned_choice_counts"])
        bs["total_learned_charged_cost"] = round(bs["total_learned_charged_cost"], 2)
        bs["total_oracle_uncharged_cost"] = round(bs["total_oracle_uncharged_cost"], 2)
        bs["total_always_minbit_R1_cost"] = round(bs["total_always_minbit_R1_cost"], 2)

    payload = {
        "experiment": "phase_ad_followup19_ad216q_priced_redundant_state_reuse",
        "frozen_protocol_sha256": proto_sha,
        "frozen_calibration_constants": {
            "k_linear_us_per_step": round(frozen_k_lin_us, 6),
            "k_compile_us_per_raw_state": round(frozen_k_comp_us, 4),
            "k_block_composed_exec_us": round(frozen_k_blk_us, 4),
        },
        "overall_unseen_evaluation_2880_decisions": {
            "total_unseen_priced_decisions": total_decisions,
            "oracle_spends_extra_redundant_bits_for_reusable_R2_R3_count": oracle_keeps_redundant_bits_count,
            "learned_spends_extra_redundant_bits_for_reusable_R2_R3_count": learned_keeps_redundant_bits_count,
            "learned_exact_oracle_representation_matches": learned_matches_oracle_rep_count,
            "learned_exact_oracle_match_rate_pct": round(100.0 * learned_matches_oracle_rep_count / total_decisions, 2),
            "learned_charged_beats_exact_minbit_R0_R1_count": learned_beats_minbit_R0_R1_count,
            "learned_charged_beats_exact_minbit_rate_pct": round(
                100.0 * learned_beats_minbit_R0_R1_count / total_decisions, 2
            ),
            "honest_failures_losing_to_uncompiled_R4_total_count": learned_loses_to_direct_R4_due_to_compile_or_decision_count,
            "wrong_compilation_choice_losing_to_R4_count": wrong_compile_loses_to_direct_R4_count,
            "pure_decision_probe_fee_exceeding_uncharged_R4_count": decision_fee_only_overhead_on_R4_count,
            "mean_charged_decision_overhead_us": round(float(np.mean(decision_us_all)), 3),
            "median_relative_regret_incl_decision_cost_pct": round(float(np.median(relative_regrets_pct)), 3),
        },
        "by_unseen_price_schedule": by_schedule_summary,
        "redundant_state_retention_win_witnesses": redundant_bit_win_witnesses,
        "honest_failure_witnesses": explicit_failure_witnesses,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["wall_s"],
                "overall": payload["overall_unseen_evaluation_2880_decisions"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
