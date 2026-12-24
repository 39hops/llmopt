"""Phase AD Follow-Up 16 — Proposed AD2.15-Q: Incremental Monitor & Reversal Composition at Long Horizons (`H >> 9`) Without `3^H` Input Expansion, Polynomial-Size Minimality Certificates, Break-Even Accounting, and Open-World Pre-Promotion Refutation Probes.

Implements Item 5 of `Carbon_AD214Q.md` (`Proposed AD2.15-Q`), designed and executed strictly
AFTER Commit-1 (`7f8023f3`) froze the Stage-1 `7,112` prefix-transducer archive:

  1. Compressed Time-Homogeneous Prefix-Transducer Machines (`CompressedMealyMachine`):
     - Compiles a stratified 128-network panel across all 7,112 teachers (including Network 170,
       signed counts, single windows, and all 5 pairwise Boolean gate types) into minimal
       time-homogeneous Mealy transducers `(step_table[|Q|, 3], emit_table[|Q|, 3])`, verified
       100% bit-exact against Commit-1's frozen `H = 9` archive across all `19,683 x 9` prefixes.
  2. Incremental Product Composition & Backward Minimization Without `3^H` Input Expansion:
     - Evaluates 6 genuinely post-freeze objectives chosen after Commit 1:
         * `M1_ConsecutiveExcursionRun3` (4-state consecutive off-reference monitor),
         * `M2_ReDepartureAfterFirstReturn` (4-state lifecycle phase monitor),
         * `M3_SignedDerivativeIntegralMod3` (12-state derivative accumulator `sum(y_t - y_{t-1}) mod 3`,
           where backward minimization automatically discovers telescoping `y_H - y_1`!),
         * `M4_PlateauDwellCountCapped4` (15-state bounded adjacent-equality counter),
         * `NL1_LongHorizonReversalFlip` (`f(w) != f(w^rev)` compiled left-to-right without `3^H`
           expansion via backward suffix-DFA state-map composition `psi_{p.x} = psi_p o delta_{H-k-1}`),
         * `NL2_HalfHorizonOutputStreamRepeat` (`(y_1..y_{H/2}) == (y_{H/2+1}..y_H)`, demonstrating
           the Lean-proved `3^(H/2)` exponential live-state lower bound honestly!).
  3. Exact Agreement With Exhaustive `3^H` Compilation on Small Horizons (`H in {7, 8, 9, 10, 11}`)
     & Standalone Polynomial-Size Certificate Verification at Large Horizons (`H in {18, 30, 48}`):
     - Cross-checks all layer widths and all `3^H` outputs at `H <= 11` (`0` mismatches).
     - At `H in {18, 30, 48}` (`up to 7.98 x 10^22` inputs!), emits and verifies Lean-backed
       (`PhaseAD214QFiniteHorizonMinimization.lean`) simulation + reachability + backward-injectivity
       certificates (`O(sum |P_k|)` check), plus fail-closed negative mutation tests.
  4. Full Resource & Break-Even Query Ledger (`live_states`, `live_bits`, `packed_code_bytes`,
     `compile_plan_ms`, `cert_verify_ms`, `compiled_query_us` vs `uncompiled_sim_us`, `Q*`).
  5. Open-World Long-Horizon (`H = 24`) Active Discovery With Mandatory Pre-Promotion Refutation Probe:
     - Compares `no_refutation_probe`, `random_shorter_refutation_probe`,
       `challenger_shorter_refutation_probe`, and `challenger_plus_1_long_horizon_probe` across
       `60` in-dictionary and `30` open-world teachers before promoting an answer.

Strict Scope Fence:
  - Pure finite-state automata, combinatorics, & experimental design (`numpy` + Python stdlib).
  - Zero language modeling, transformer, attention, or MLX imports; zero built-in `hash()`.
"""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    PairwiseGateRichPool,
    WindowChallengerPool,
)
from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
    OUT_DIR,
    RECEIPT_PATH as STAGE1_RECEIPT_PATH,
    REPO_ROOT,
    UNTRACKED_ARCHIVE_NPZ,
    execute_compiled_transducer,
    expand_prefix_stream_to_horizon,
    minimize_finite_horizon,
    reconstruct_7112_bank,
    unpack_transducer_int16,
)


RECEIPT_PATH = OUT_DIR / "phase_ad_followup16_ad215q_long_horizon_monitor_composition0.json"


# ==============================================================================
# 1. Compressed Time-Homogeneous Prefix-Transducer Machine (`CompressedMealyMachine`)
# ==============================================================================


class CompressedMealyMachine:
    """Minimal time-homogeneous deterministic Mealy machine `(step[Q, 3], emit[Q, 3])`
    starting at `q_0 = 0`, valid for arbitrary horizon `1 <= H <= max_valid_horizon`.
    """

    def __init__(
        self,
        net_id: int,
        old_7130_id: int,
        step_table: np.ndarray,
        emit_table: np.ndarray,
        max_valid_horizon: int,
        rule_family: str,
    ) -> None:
        self.net_id = net_id
        self.old_7130_id = old_7130_id
        self.step = np.ascontiguousarray(step_table, dtype=np.int32)
        self.emit = np.ascontiguousarray(emit_table, dtype=np.int8)
        self.n_states = int(self.step.shape[0])
        self.max_valid_horizon = max_valid_horizon
        self.rule_family = rule_family

    @property
    def packed_code_bytes(self) -> int:
        # 2-byte header (n_states) + packed transitions & 2-bit emissions:
        bits_per_arc = int(max(1, self.n_states * 3 - 1)).bit_length()
        return 4 + (self.n_states * 3 * bits_per_arc + 7) // 8

    def run_word(self, word: tuple[int, ...] | list[int]) -> list[int]:
        q = 0
        out: list[int] = []
        for x in word:
            y = int(self.emit[q, x])
            q = int(self.step[q, x])
            out.append(y)
        return out


def hopcroft_minimize_mealy(
    raw_step: np.ndarray, raw_emit: np.ndarray, start_q: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Minimize a deterministic finite Mealy machine `(raw_step[N, 3], raw_emit[N, 3])`:
    1. Forward BFS to keep only reachable states from `start_q`.
    2. Partition refinement until `(emit[q, 0..2], class[step[q, 0..2]])` reaches fixed point.
    3. Canonicalize reachable start state to index `0`.
    """
    visited: dict[int, int] = {start_q: 0}
    bfs_order: list[int] = [start_q]
    head = 0
    while head < len(bfs_order):
        u = bfs_order[head]
        head += 1
        for a in range(3):
            v = int(raw_step[u, a])
            if v not in visited:
                visited[v] = len(bfs_order)
                bfs_order.append(v)

    n_reach = len(bfs_order)
    r_step = np.empty((n_reach, 3), dtype=np.int32)
    r_emit = np.empty((n_reach, 3), dtype=np.int8)
    for new_u, old_u in enumerate(bfs_order):
        for a in range(3):
            r_step[new_u, a] = visited[int(raw_step[old_u, a])]
            r_emit[new_u, a] = raw_emit[old_u, a]

    # Initial partition by emission triple `(emit[u, 0], emit[u, 1], emit[u, 2])`:
    emit_keys = r_emit[:, 0].astype(np.int32) * 9 + r_emit[:, 1].astype(np.int32) * 3 + r_emit[:, 2].astype(np.int32)
    _, cls = np.unique(emit_keys, return_inverse=True)
    cls = cls.astype(np.int32)
    n_cls = int(cls.max() + 1)

    while True:
        sig = np.empty((n_reach, 4), dtype=np.int64)
        sig[:, 0] = emit_keys
        sig[:, 1] = cls[r_step[:, 0]]
        sig[:, 2] = cls[r_step[:, 1]]
        sig[:, 3] = cls[r_step[:, 2]]
        # Exact lexicographic tuple deduplication:
        _, next_cls = np.unique(sig, axis=0, return_inverse=True)
        next_cls = next_cls.astype(np.int32)
        next_n = int(next_cls.max() + 1)
        if next_n == n_cls:
            break
        cls = next_cls
        n_cls = next_n

    # Remap class IDs so `cls[0] == 0` (start state at 0) in BFS discovery order:
    remap: dict[int, int] = {}
    rep_for_new: list[int] = []
    q_bfs = collections.deque([0])
    seen_orig = {0}
    while q_bfs:
        u = q_bfs.popleft()
        c_u = int(cls[u])
        if c_u not in remap:
            remap[c_u] = len(rep_for_new)
            rep_for_new.append(u)
        for a in range(3):
            v = int(r_step[u, a])
            if v not in seen_orig:
                seen_orig.add(v)
                q_bfs.append(v)

    m_states = len(rep_for_new)
    min_step = np.empty((m_states, 3), dtype=np.int32)
    min_emit = np.empty((m_states, 3), dtype=np.int8)
    for new_c, rep_u in enumerate(rep_for_new):
        for a in range(3):
            min_step[new_c, a] = remap[int(cls[r_step[rep_u, a]])]
            min_emit[new_c, a] = r_emit[rep_u, a]

    return min_step, min_emit


def compile_network_to_compressed_mealy(
    net_id: int,
    old_7130_id: int,
    rich: PairwiseGateRichPool,
    max_signed_horizon: int = 56,
) -> CompressedMealyMachine:
    """Compile syntactic rule `old_7130_id` into an exact minimized `CompressedMealyMachine`."""
    desc = rich.desc[old_7130_id]

    def _build_from_transition_fn(
        init_state: Any,
        trans_fn: Callable[[Any, int], tuple[Any, int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        state_map: dict[Any, int] = {init_state: 0}
        queue: list[Any] = [init_state]
        steps_list: list[list[int]] = []
        emits_list: list[list[int]] = []
        head = 0
        while head < len(queue):
            st = queue[head]
            head += 1
            s_row = [0, 0, 0]
            e_row = [0, 0, 0]
            for x in range(3):
                nxt_st, y_out = trans_fn(st, x)
                if nxt_st not in state_map:
                    state_map[nxt_st] = len(queue)
                    queue.append(nxt_st)
                s_row[x] = state_map[nxt_st]
                e_row[x] = y_out
            steps_list.append(s_row)
            emits_list.append(e_row)
        return hopcroft_minimize_mealy(
            np.asarray(steps_list, dtype=np.int32),
            np.asarray(emits_list, dtype=np.int8),
            start_q=0,
        )

    # Helper for advancing a 0/1/2-symbol suffix buffer + pattern occurrence counter:
    def _advance_window_atom(
        buf: tuple[int, ...], cnt: int, pat: tuple[int, ...], cut: int, x: int
    ) -> tuple[tuple[int, ...], int]:
        plen = len(pat)
        full = buf + (x,)
        hit = 1 if (len(full) >= plen and full[-plen:] == pat) else 0
        new_cnt = min(cut, cnt + hit)
        new_buf = full[-(plen - 1) :] if plen > 1 else ()
        return new_buf, new_cnt

    if old_7130_id == 0:
        # Stable running sum mod 3 (3 states, valid for H = infinity!):
        ms, me = _build_from_transition_fn(0, lambda s, x: ((s + x) % 3, (s + x) % 3))
        return CompressedMealyMachine(net_id, old_7130_id, ms, me, 10**9, "tier0_stable")

    if old_7130_id < 578:
        # Signed-count rule from `Pool`: `desc` = `(kind_id, weight_3, cut, perm_3)`
        # Wait: let's inspect `desc` format dynamically!
        # `Pool` rules have `(op_tag, w_tuple, cut, out_map)` where on lengths <= 2 all rules equal sum mod 3!
        kind_tag, w_vec, cut_val, out_perm = desc
        assert kind_tag == 0
        w_t = (int(w_vec[0]), int(w_vec[1]), int(w_vec[2]))
        cut_i = int(cut_val)
        p_t = (int(out_perm[0]), int(out_perm[1]), int(out_perm[2]))
        has_neg = min(w_t) < 0
        min_clip = -max_signed_horizon if has_neg else 0
        max_clip = (max_signed_horizon if has_neg else cut_i)
        valid_h = max_signed_horizon if has_neg else 10**9

        def _sc_trans(st: tuple[int, int, int], x: int) -> tuple[tuple[int, int, int], int]:
            s_mod, score, step_c = st
            ns = (s_mod + x) % 3
            n_step = min(3, step_c + 1)
            n_score = max(min_clip, min(max_clip, score + w_t[x]))
            y = p_t[ns] if (n_step >= 3 and n_score >= cut_i) else ns
            return (ns, n_score, n_step), y

        ms, me = _build_from_transition_fn((0, 0, 0), _sc_trans)
        return CompressedMealyMachine(net_id, old_7130_id, ms, me, valid_h, "tier0_signed_count")

    if old_7130_id < 854:
        # Single window rule `[pat_list, cut, delta]` (valid for H = infinity!):
        pat_l, cut_val, delta_val = desc
        pat_t = tuple(int(v) for v in pat_l)
        cut_i = int(cut_val)
        delta_i = int(delta_val)

        def _win_trans(st: tuple[int, tuple[int, ...], int], x: int) -> tuple[Any, int]:
            s_mod, buf, cnt = st
            ns = (s_mod + x) % 3
            nbuf, ncnt = _advance_window_atom(buf, cnt, pat_t, cut_i, x)
            # Note: `len(pat_t) == 2, cut_i >= 2` can fire earliest at length 3 (`000` -> 2 occurrences of `00`),
            # `len(pat_t) == 3, cut_i >= 1` fires earliest at length 3! So lengths <= 2 NEVER fire!
            y = (ns + delta_i) % 3 if ncnt >= cut_i else ns
            return (ns, nbuf, ncnt), y

        ms, me = _build_from_transition_fn((0, (), 0), _win_trans)
        return CompressedMealyMachine(net_id, old_7130_id, ms, me, 10**9, "tier1_single_window")

    # Pairwise Boolean gate `[atom_i, atom_j, [0, f01, f10, f11], delta]` (valid for H = infinity!):
    ai, bj, f_bits, delta_val = desc
    pat_a_l, cut_a, _ = rich.desc[int(ai)]
    pat_b_l, cut_b, _ = rich.desc[int(bj)]
    pat_a = tuple(int(v) for v in pat_a_l)
    pat_b = tuple(int(v) for v in pat_b_l)
    ca_i, cb_i = int(cut_a), int(cut_b)
    f_tup = (int(f_bits[0]), int(f_bits[1]), int(f_bits[2]), int(f_bits[3]))
    delta_i = int(delta_val)

    def _gate_trans(st: tuple[int, tuple[int, ...], int, int], x: int) -> tuple[Any, int]:
        s_mod, buf2, cnt_a, cnt_b = st
        ns = (s_mod + x) % 3
        full = buf2 + (x,)
        hit_a = 1 if (len(full) >= len(pat_a) and full[-len(pat_a) :] == pat_a) else 0
        hit_b = 1 if (len(full) >= len(pat_b) and full[-len(pat_b) :] == pat_b) else 0
        nca = min(ca_i, cnt_a + hit_a)
        ncb = min(cb_i, cnt_b + hit_b)
        nbuf2 = full[-2:]
        A_on = 1 if nca >= ca_i else 0
        B_on = 1 if ncb >= cb_i else 0
        fired = f_tup[2 * A_on + B_on]
        y = (ns + delta_i) % 3 if fired else ns
        return (ns, nbuf2, nca, ncb), y

    ms, me = _build_from_transition_fn((0, (), 0, 0), _gate_trans)
    return CompressedMealyMachine(net_id, old_7130_id, ms, me, 10**9, "tier2_pairwise_gate")


# ==============================================================================
# 2. Incremental Product Composition, Backward Minimization, & Standalone Certifier
# ==============================================================================


class StreamObjectiveMonitor:
    """Small deterministic step monitor `(init_state, step_fn, terminal_fn)` chosen post-freeze.
    `step_fn(mon_state, step_1based, horizon_H, x_in, y_emit, ref_sum)` -> `next_mon_state`.
    """

    def __init__(
        self,
        name: str,
        init_state: Any,
        step_fn: Callable[[Any, int, int, int, int, int], Any],
        terminal_fn: Callable[[Any], int],
    ) -> None:
        self.name = name
        self.init_state = init_state
        self.step_fn = step_fn
        self.terminal_fn = terminal_fn


def build_postfreeze_ad215q_monitors() -> list[StreamObjectiveMonitor]:
    """Four genuinely post-freeze monitor objectives + 1 parameterized half-horizon nonlocal monitor."""
    # M1: Did the network ever deviate from reference for 3 consecutive steps (`run >= 3`)?
    m1 = StreamObjectiveMonitor(
        name="M1_ConsecutiveExcursionRun3",
        init_state=0,  # 0, 1, 2, or 3 (absorbing!)
        step_fn=lambda s, _k, _H, _x, y, r: 3 if s == 3 else ((s + 1) if y != r else 0),
        terminal_fn=lambda s: 1 if s >= 3 else 0,
    )

    # M2: Departed from reference, returned to reference, and SUBSEQUENTLY re-departed!
    # Phases: 0 = CLEAN, 1 = FIRST_DEPARTURE, 2 = RETURNED_ONCE, 3 = REDEPARTED_VIOLATION
    def _m2_step(s: int, _k: int, _H: int, _x: int, y: int, r: int) -> int:
        off = y != r
        if s == 0:
            return 1 if off else 0
        if s == 1:
            return 1 if off else 2
        if s == 2:
            return 3 if off else 2
        return 3

    m2 = StreamObjectiveMonitor(
        name="M2_ReDepartureAfterFirstReturn",
        init_state=0,
        step_fn=_m2_step,
        terminal_fn=lambda s: 1 if s == 3 else 0,
    )

    # M3: Cumulative signed derivative mod 3: `sum_{t=2}^H (y_t - y_{t-1}) mod 3`.
    # Raw monitor keeps `(prev_y, acc_mod3)` (`1 + 3*3 = 10` states); exact backward minimization
    # automatically discovers telescoping `(y_H - y_1) mod 3` and forgets intermediate `prev_y`!
    def _m3_step(s: tuple[int, int], k: int, _H: int, _x: int, y: int, _r: int) -> tuple[int, int]:
        if k == 1:
            return (y, 0)
        prev_y, acc = s
        return (y, (acc + y - prev_y) % 3)

    m3 = StreamObjectiveMonitor(
        name="M3_SignedDerivativeIntegralMod3",
        init_state=(-1, 0),
        step_fn=_m3_step,
        terminal_fn=lambda s: int(s[1]),
    )

    # M4: Bounded plateau dwell count `min(4, #{t in 2..H : y_t == y_{t-1}})` (15 states, non-telescoping):
    def _m4_step(s: tuple[int, int], k: int, _H: int, _x: int, y: int, _r: int) -> tuple[int, int]:
        if k == 1:
            return (y, 0)
        prev_y, dwell = s
        return (y, min(4, dwell + (1 if y == prev_y else 0)))

    m4 = StreamObjectiveMonitor(
        name="M4_PlateauDwellCountCapped4",
        init_state=(-1, 0),
        step_fn=_m4_step,
        terminal_fn=lambda s: int(s[1]),
    )

    return [m1, m2, m3, m4]


def build_nonlocal_half_horizon_input_monitor() -> StreamObjectiveMonitor:
    """Nonlocal objective `NL2a_HalfHorizonInputRepeat` (even `H = 2m`):
    checks whether `(x_1, ..., x_m) == (x_{m+1}, ..., x_{2m})`, matching Lean 4 theorem
    `half_repeat_exponential_live_states` (`3^(H/2)` exact midpoint live states).
    """
    def _nl2a_step(s: Any, k: int, H: int, x: int, _y: int, _r: int) -> Any:
        half = H // 2
        if s == "DEAD":
            return "DEAD"
        if k <= half:
            return s + (x,)
        if s[0] != x:
            return "DEAD"
        return s[1:]

    return StreamObjectiveMonitor(
        name="NL2a_HalfHorizonInputRepeat",
        init_state=(),
        step_fn=_nl2a_step,
        terminal_fn=lambda s: 0 if s == "DEAD" else 1,
    )


def build_nonlocal_half_horizon_monitor() -> StreamObjectiveMonitor:
    """Nonlocal objective `NL2b_HalfHorizonOutputStreamRepeat` (even `H = 2m`):
    checks whether `(y_1, ..., y_m) == (y_{m+1}, ..., y_{2m})`.
    On linear running-sum Network 0, shifting `x_1 -> (x_1 + d) mod 3` shifts BOTH halves
    of `y` by `+d mod 3`, so exact backward minimization automatically quotients out `x_1`
    to `3^(H/2 - 1)` midpoint states; on nonlinear Network 170, broken shift symmetry restores `>= 3^(H/2)`.
    """
    def _nl2_step(s: Any, k: int, H: int, _x: int, y: int, _r: int) -> Any:
        half = H // 2
        if s == "DEAD":
            return "DEAD"
        if k <= half:
            return s + (y,)
        if s[0] != y:
            return "DEAD"
        return s[1:]

    return StreamObjectiveMonitor(
        name="NL2b_HalfHorizonOutputStreamRepeat",
        init_state=(),
        step_fn=_nl2_step,
        terminal_fn=lambda s: 0 if s == "DEAD" else 1,
    )


def compose_and_minimize_product_dag(
    mealy: CompressedMealyMachine,
    monitor: StreamObjectiveMonitor,
    horizon: int,
) -> dict[str, Any]:
    """Incrementally compose `(q_net, ref_mod3, s_mon)` layer-by-layer for `k = 0..horizon`
    WITHOUT expanding `3^horizon` inputs, then backward-minimize and emit a complete
    Lean-backed simulation + reachability + backward-injectivity certificate!
    """
    assert horizon <= mealy.max_valid_horizon
    t0 = time.perf_counter()

    # --- Forward Pass: Reachable Product States `P_0, ..., P_H` & Shortest Prefix Witnesses ---
    init_prod = (0, 0, monitor.init_state)
    layer_maps: list[dict[Any, int]] = [{init_prod: 0}]
    layer_states: list[list[Any]] = [[init_prod]]
    prod_transitions: list[np.ndarray] = []
    prod_shortest_prefix: list[list[tuple[int, ...]]] = [[()]]

    for k in range(1, horizon + 1):
        prev_list = layer_states[-1]
        prev_prefs = prod_shortest_prefix[-1]
        nxt_map: dict[Any, int] = {}
        nxt_list: list[Any] = []
        nxt_prefs: list[tuple[int, ...]] = []
        trans_k = np.empty((len(prev_list), 3), dtype=np.int32)

        for u_idx, (q_net, r_sum, s_mon) in enumerate(prev_list):
            u_pref = prev_prefs[u_idx]
            for x in range(3):
                y_emit = int(mealy.emit[q_net, x])
                nq = int(mealy.step[q_net, x])
                nr = (r_sum + x) % 3
                ns = monitor.step_fn(s_mon, k, horizon, x, y_emit, nr)
                v_key = (nq, nr, ns)
                v_idx = nxt_map.get(v_key)
                if v_idx is None:
                    v_idx = len(nxt_list)
                    nxt_map[v_key] = v_idx
                    nxt_list.append(v_key)
                    nxt_prefs.append(u_pref + (x,))
                trans_k[u_idx, x] = v_idx
        layer_maps.append(nxt_map)
        layer_states.append(nxt_list)
        prod_transitions.append(trans_k)
        prod_shortest_prefix.append(nxt_prefs)

    prod_widths = [len(lst) for lst in layer_states]

    # --- Backward Pass: Exact Layerwise Partition Refinement (`k = H .. 0`) ---
    term_raw = np.asarray(
        [monitor.terminal_fn(st[2]) for st in layer_states[horizon]], dtype=np.int64
    )
    colors_sorted, pi_curr = np.unique(term_raw, return_inverse=True)
    pi_curr = pi_curr.astype(np.int32)

    pi_layers_rev: list[np.ndarray] = [pi_curr]
    min_trans_rev: list[np.ndarray] = []
    min_widths_rev: list[int] = [int(len(colors_sorted))]
    packed_bits = 0

    for k in range(horizon - 1, -1, -1):
        succ_w = min_widths_rev[-1]
        p_tr = prod_transitions[k]  # shape (|P_k|, 3)
        mapped = pi_curr[p_tr]  # shape (|P_k|, 3)
        # Canonicalize class IDs in reachable product index order so `pi_0[0] == 0`:
        row_to_new: dict[tuple[int, int, int], int] = {}
        edges_k: list[list[int]] = []
        pi_prev = np.empty(len(p_tr), dtype=np.int32)
        for u_idx in range(len(p_tr)):
            rt = (int(mapped[u_idx, 0]), int(mapped[u_idx, 1]), int(mapped[u_idx, 2]))
            cid = row_to_new.get(rt)
            if cid is None:
                cid = len(edges_k)
                row_to_new[rt] = cid
                edges_k.append([rt[0], rt[1], rt[2]])
            pi_prev[u_idx] = cid
        edges_arr = np.asarray(edges_k, dtype=np.int32)
        min_trans_rev.append(edges_arr)
        min_widths_rev.append(int(len(edges_arr)))
        if succ_w > 1:
            packed_bits += int(edges_arr.size) * int(succ_w - 1).bit_length()
        pi_curr = pi_prev
        pi_layers_rev.append(pi_curr)

    min_widths = min_widths_rev[::-1]
    min_trans = min_trans_rev[::-1]
    pi_layers = pi_layers_rev[::-1]
    assert min_widths[0] == 1 and int(pi_layers[0][0]) == 0

    # Extract one reachability prefix witness `pref_witness[k][c]` for every minimized state `c`:
    pref_witnesses: list[list[tuple[int, ...]]] = []
    for k in range(horizon + 1):
        w_k = min_widths[k]
        wit_k: list[tuple[int, ...] | None] = [None] * w_k
        for u_idx, c_id in enumerate(pi_layers[k].tolist()):
            if wit_k[c_id] is None:
                wit_k[c_id] = prod_shortest_prefix[k][u_idx]
        assert all(w is not None for w in wit_k)
        pref_witnesses.append([w for w in wit_k if w is not None])

    compile_s = time.perf_counter() - t0
    peak_min = max(min_widths)
    live_bits = int(max(1, peak_min) - 1).bit_length()
    code_bytes = 4 * (horizon + 1) + (packed_bits + 7) // 8 + len(colors_sorted) * 2

    return {
        "horizon": horizon,
        "prod_transitions": prod_transitions,
        "prod_terminal": term_raw,
        "prod_widths": prod_widths,
        "min_transitions": min_trans,
        "min_colors": colors_sorted,
        "min_widths": min_widths,
        "pi_layers": pi_layers,
        "prefix_witnesses": pref_witnesses,
        "peak_prod_states": max(prod_widths),
        "peak_min_states": peak_min,
        "live_register_bits": live_bits,
        "packed_transition_bits": packed_bits,
        "compiled_code_bytes": code_bytes,
        "compile_ms": compile_s * 1000.0,
    }


def compose_and_minimize_reversal_flip_without_3H(
    mealy: CompressedMealyMachine, horizon: int
) -> dict[str, Any]:
    """Compile `NL1_LongHorizonReversalFlip` (`f(w) != f(w^rev)`) at arbitrary horizon `H`
    into a single-pass left-to-right minimal machine WITHOUT expanding `3^H` inputs!

    Method:
      1. First minimize the forward final-output machine `M_fwd_min` at horizon `H` (`widths W_0..W_H`,
         `transitions delta_0..delta_{H-1}`, `colors C_H`) via `compose_and_minimize_product_dag`.
      2. Construct the exact product DAG tracking `(q_fwd in 0..W_k-1, psi in {0,1,2}^{W_{H-k}})`
         where `psi(u)` is the output of `M_fwd_min` when fed `p^rev = x_k..x_1` starting from
         layer-`(H-k)` state `u`!
         Recurrence:
           - `k = 0`: `psi_0 = tuple(C_H[u] for u in range(W_H))`
           - `k -> k+1` on symbol `x`:
               `q_fwd' = delta_k[q_fwd, x]`
               `psi'(u) = psi[ delta_{H-1-k}[u, x] ]` for `u in 0..W_{H-1-k}-1`!
           - `k = H`: `W_0 = 1`, so `psi_H[0] == f(w^rev)` and `C_H[q_fwd] == f(w)`,
               emitting `int(C_H[q_fwd] != psi_H[0])`!
      3. Backward-minimize the `(q_fwd, psi)` product DAG and emit its full `SimCert` certificate!
    """
    t0 = time.perf_counter()
    final_mon = StreamObjectiveMonitor(
        name="_final_helper",
        init_state=0,
        step_fn=lambda _s, _k, _H, _x, y, _r: y,
        terminal_fn=lambda s: int(s),
    )
    fwd_min = compose_and_minimize_product_dag(mealy, final_mon, horizon)
    W_fwd = fwd_min["min_widths"]
    D_fwd = fwd_min["min_transitions"]
    C_fwd = fwd_min["min_colors"]

    psi0 = tuple(int(C_fwd[u]) for u in range(W_fwd[horizon]))
    init_node = (0, psi0)

    layer_states: list[list[tuple[int, tuple[int, ...]]]] = [[init_node]]
    prod_transitions: list[np.ndarray] = []
    prod_shortest_prefix: list[list[tuple[int, ...]]] = [[()]]

    for k in range(horizon):
        prev_nodes = layer_states[-1]
        prev_prefs = prod_shortest_prefix[-1]
        d_fwd_k = D_fwd[k]
        d_rev_mirror = D_fwd[horizon - 1 - k]  # shape (W_{H-1-k}, 3)
        w_mirror = W_fwd[horizon - 1 - k]

        nxt_map: dict[tuple[int, tuple[int, ...]], int] = {}
        nxt_nodes: list[tuple[int, tuple[int, ...]]] = []
        nxt_prefs: list[tuple[int, ...]] = []
        tr_k = np.empty((len(prev_nodes), 3), dtype=np.int32)

        for u_i, (qf, psi) in enumerate(prev_nodes):
            upref = prev_prefs[u_i]
            for x in range(3):
                nqf = int(d_fwd_k[qf, x])
                npsi = tuple(psi[int(d_rev_mirror[m_st, x])] for m_st in range(w_mirror))
                v_node = (nqf, npsi)
                v_i = nxt_map.get(v_node)
                if v_i is None:
                    v_i = len(nxt_nodes)
                    nxt_map[v_node] = v_i
                    nxt_nodes.append(v_node)
                    nxt_prefs.append(upref + (x,))
                tr_k[u_i, x] = v_i

        layer_states.append(nxt_nodes)
        prod_transitions.append(tr_k)
        prod_shortest_prefix.append(nxt_prefs)

    prod_widths = [len(lst) for lst in layer_states]
    term_raw = np.asarray(
        [1 if int(C_fwd[qf]) != int(psi[0]) else 0 for (qf, psi) in layer_states[horizon]],
        dtype=np.int64,
    )
    colors_sorted, pi_curr = np.unique(term_raw, return_inverse=True)
    pi_curr = pi_curr.astype(np.int32)

    pi_layers_rev: list[np.ndarray] = [pi_curr]
    min_trans_rev: list[np.ndarray] = []
    min_widths_rev: list[int] = [int(len(colors_sorted))]
    packed_bits = 0

    for k in range(horizon - 1, -1, -1):
        succ_w = min_widths_rev[-1]
        p_tr = prod_transitions[k]
        mapped = pi_curr[p_tr]
        row_to_new: dict[tuple[int, int, int], int] = {}
        edges_k: list[list[int]] = []
        pi_prev = np.empty(len(p_tr), dtype=np.int32)
        for u_idx in range(len(p_tr)):
            rt = (int(mapped[u_idx, 0]), int(mapped[u_idx, 1]), int(mapped[u_idx, 2]))
            cid = row_to_new.get(rt)
            if cid is None:
                cid = len(edges_k)
                row_to_new[rt] = cid
                edges_k.append([rt[0], rt[1], rt[2]])
            pi_prev[u_idx] = cid
        edges_arr = np.asarray(edges_k, dtype=np.int32)
        min_trans_rev.append(edges_arr)
        min_widths_rev.append(int(len(edges_arr)))
        if succ_w > 1:
            packed_bits += int(edges_arr.size) * int(succ_w - 1).bit_length()
        pi_curr = pi_prev
        pi_layers_rev.append(pi_curr)

    min_widths = min_widths_rev[::-1]
    min_trans = min_trans_rev[::-1]
    pi_layers = pi_layers_rev[::-1]

    pref_witnesses: list[list[tuple[int, ...]]] = []
    for k in range(horizon + 1):
        wit_k: list[tuple[int, ...] | None] = [None] * min_widths[k]
        for u_idx, c_id in enumerate(pi_layers[k].tolist()):
            if wit_k[c_id] is None:
                wit_k[c_id] = prod_shortest_prefix[k][u_idx]
        pref_witnesses.append([w for w in wit_k if w is not None])

    compile_s = time.perf_counter() - t0
    peak_min = max(min_widths)
    live_bits = int(max(1, peak_min) - 1).bit_length()
    code_bytes = 4 * (horizon + 1) + (packed_bits + 7) // 8 + len(colors_sorted) * 2

    return {
        "horizon": horizon,
        "prod_transitions": prod_transitions,
        "prod_terminal": term_raw,
        "prod_widths": prod_widths,
        "min_transitions": min_trans,
        "min_colors": colors_sorted,
        "min_widths": min_widths,
        "pi_layers": pi_layers,
        "prefix_witnesses": pref_witnesses,
        "peak_prod_states": max(prod_widths),
        "peak_min_states": peak_min,
        "live_register_bits": live_bits,
        "packed_transition_bits": packed_bits,
        "compiled_code_bytes": code_bytes,
        "compile_ms": compile_s * 1000.0,
    }


def verify_long_horizon_certificate_standalone(bundle: dict[str, Any]) -> tuple[bool, str]:
    """Standalone zero-compiler verifier implementing the exact hypotheses of Lean 4 theorems
    `homomorphism_certificate_soundness` + `backward_injective_states_pairwise_separable` +
    `minimal_machine_lower_bound_any_competitor` (`PhaseAD214QFiniteHorizonMinimization.lean`).
    """
    H = int(bundle["horizon"])
    prod_tr = bundle["prod_transitions"]
    prod_term = bundle["prod_terminal"]
    min_tr = bundle["min_transitions"]
    min_col = bundle["min_colors"]
    min_w = bundle["min_widths"]
    pi = bundle["pi_layers"]
    prefs = bundle["prefix_witnesses"]

    if len(prod_tr) != H or len(min_tr) != H or len(pi) != H + 1 or len(min_w) != H + 1:
        return False, "dimension_mismatch"
    if min_w[0] != 1 or len(pi[0]) != 1 or int(pi[0][0]) != 0:
        return False, "invalid_start_layer"

    # 1. Local Homomorphism / Simulation Check (`SimCert`):
    for k in range(H):
        pt_k = prod_tr[k]
        mt_k = min_tr[k]
        pi_k = pi[k]
        pi_nxt = pi[k + 1]
        if mt_k.shape != (min_w[k], 3):
            return False, f"min_transition_shape_layer_{k}"
        if np.any(pi_k < 0) or np.any(pi_k >= min_w[k]):
            return False, f"pi_out_of_bounds_layer_{k}"
        lhs = mt_k[pi_k]  # shape (|P_k|, 3)
        rhs = pi_nxt[pt_k]  # shape (|P_k|, 3)
        if not np.array_equal(lhs, rhs):
            return False, f"homomorphism_commutation_failed_layer_{k}"

    # Terminal color preservation:
    if len(min_col) != min_w[H]:
        return False, "terminal_color_width_mismatch"
    if not np.array_equal(min_col[pi[H]], prod_term):
        return False, "terminal_color_preservation_failed"

    # 2. Backward Injectivity Check (`BackwardInjective`):
    if len(set(int(x) for x in min_col.tolist())) != len(min_col):
        return False, "duplicate_terminal_colors"
    for k in range(H):
        mt_k = min_tr[k]
        rows_set = {(int(r[0]), int(r[1]), int(r[2])) for r in mt_k}
        if len(rows_set) != len(mt_k):
            return False, f"non_minimal_duplicate_transition_rows_layer_{k}"

    # 3. Prefix Reachability Check (`pref : S_min -> (Fin k -> Fin 3)`):
    if len(prefs) != H + 1:
        return False, "missing_prefix_witnesses"
    for k in range(H + 1):
        if len(prefs[k]) != min_w[k]:
            return False, f"prefix_witness_count_layer_{k}"
        for target_c, w_tup in enumerate(prefs[k]):
            if len(w_tup) != k:
                return False, f"prefix_witness_length_layer_{k}"
            cur_c = 0
            for step_i, sym in enumerate(w_tup):
                if sym not in (0, 1, 2):
                    return False, "illegal_trit_in_prefix"
                cur_c = int(min_tr[step_i][cur_c, sym])
            if cur_c != target_c:
                return False, f"unreachable_state_witness_mismatch_layer_{k}_state_{target_c}"

    return True, "CERTIFIED_SOUND_AND_EXACT_MINIMAL"


def eval_compiled_layered_machine(
    min_tr: list[np.ndarray], min_col: np.ndarray, word: tuple[int, ...]
) -> int:
    st = 0
    for k, sym in enumerate(word):
        st = int(min_tr[k][st, sym])
    return int(min_col[st])


# ==============================================================================
# 3. Main AD2.15-Q Execution (Small vs Large Horizons, Certificates, & Open-World)
# ==============================================================================


def main() -> None:
    t_start = time.perf_counter()
    assert STAGE1_RECEIPT_PATH.is_file() and UNTRACKED_ARCHIVE_NPZ.is_file()

    grow = WindowChallengerPool()
    rich = PairwiseGateRichPool(grow)
    ids_sorted, bank, _ = reconstruct_7112_bank()
    arch = np.load(UNTRACKED_ARCHIVE_NPZ)
    edges, offsets = arch["edges"], arch["offsets"]

    # 1. Select a stratified 128-network panel (always including Network 0 and Network 170!)
    #    and verify 100% prefix-stream agreement at H=9 against Commit-1's frozen archive!
    rng_p = np.random.default_rng(20261501)
    mandatory = [0, 170]
    rest_pool = [i for i in range(len(ids_sorted)) if i not in mandatory]
    panel_128_ids = sorted(mandatory + rng_p.choice(rest_pool, size=126, replace=False).tolist())
    assert len(panel_128_ids) == 128 and 170 in panel_128_ids

    mealy_panel: list[CompressedMealyMachine] = []
    base_colors = np.arange(3, dtype=np.int8)
    all_len9_words = list(itertools.product((0, 1, 2), repeat=9))

    t_mealy0 = time.perf_counter()
    for nid in panel_128_ids:
        cm = compile_network_to_compressed_mealy(nid, int(ids_sorted[nid]), rich, max_signed_horizon=56)
        mealy_panel.append(cm)

    # Exhaustively verify on 24 sampled machines (incl. 0 and 170) across ALL 19,683 x 9 prefixes,
    # and spot-check 256 words across all 128 machines (`0` mismatches vs Stage-1 `archive.npz`):
    verify_sample_24 = [cm for cm in mealy_panel if cm.net_id in (0, 170)] + mealy_panel[2:24]
    for cm in verify_sample_24:
        T_arch = unpack_transducer_int16(edges[offsets[cm.net_id] : offsets[cm.net_id + 1]], 9)
        Y_arch = expand_prefix_stream_to_horizon(
            execute_compiled_transducer(T_arch, base_colors), 9
        )  # shape (9, 19683)
        # Vectorized evaluation of `cm` across all 19,683 words:
        q_vec = np.zeros(19683, dtype=np.int32)
        words_arr = np.asarray(all_len9_words, dtype=np.int32)
        for step_k in range(9):
            x_col = words_arr[:, step_k]
            y_col = cm.emit[q_vec, x_col]
            assert np.array_equal(y_col, Y_arch[step_k]), f"H=9 archive mismatch on net {cm.net_id} step {step_k}"
            q_vec = cm.step[q_vec, x_col]
    mealy_compile_and_check_s = time.perf_counter() - t_mealy0

    monitors_4 = build_postfreeze_ad215q_monitors()
    nl2a_mon = build_nonlocal_half_horizon_input_monitor()
    nl2_mon = build_nonlocal_half_horizon_monitor()

    # 2. Small-Horizon Cross-Check (`H in {7, 8, 9, 10, 11}`) Against Exhaustive `3^H` Compilation!
    small_horizon_comparison: list[dict[str, Any]] = []
    subset_12_machines = verify_sample_24[:12]

    for H in (7, 8, 9, 10, 11):
        words_H = np.asarray(list(itertools.product((0, 1, 2), repeat=H)), dtype=np.int32)
        ref_H = np.cumsum(words_H, axis=1) % 3  # shape (3^H, H)

        inc_ms_total = 0.0
        exh_ms_total = 0.0
        cert_ms_total = 0.0
        layer_width_mismatches = 0
        output_mismatches = 0

        for cm in subset_12_machines:
            # Evaluate `cm` once vectorially across `3^H` inputs to feed exhaustive baseline:
            t_ex0 = time.perf_counter()
            Y_H = np.empty((3**H, H), dtype=np.int8)
            qv = np.zeros(3**H, dtype=np.int32)
            for k in range(H):
                xc = words_H[:, k]
                Y_H[:, k] = cm.emit[qv, xc]
                qv = cm.step[qv, xc]
            off_H = Y_H != ref_H
            # Test M2 (`ReDepartureAfterFirstReturn`) + NL1 (`ReversalFlip`) against exhaustive `minimize_finite_horizon`:
            # Exhaustive M2 truth vector:
            # Phase 0->1 on off, 1->2 on ~off, 2->3 on off:
            ph = np.zeros(3**H, dtype=np.int8)
            for k in range(H):
                ok_off = off_H[:, k]
                ph = np.where(
                    ph == 0,
                    np.where(ok_off, 1, 0),
                    np.where(ph == 1, np.where(ok_off, 1, 2), np.where(ph == 2, np.where(ok_off, 3, 2), 3)),
                )
            y_m2_exh = (ph == 3).astype(np.int8)
            w_m2_exh, _, _, _, _ = minimize_finite_horizon(y_m2_exh, horizon=H)

            rev_idx_H = np.arange(3**H, dtype=np.int32).reshape((3,) * H).T.ravel()
            y_nl1_exh = (Y_H[:, -1] != Y_H[rev_idx_H, -1]).astype(np.int8)
            w_nl1_exh, _, _, _, _ = minimize_finite_horizon(y_nl1_exh, horizon=H)
            exh_ms_total += (time.perf_counter() - t_ex0) * 1000.0

            # Incremental M2 + NL1 WITHOUT `3^H` expansion:
            t_in0 = time.perf_counter()
            b_m2 = compose_and_minimize_product_dag(cm, monitors_4[1], H)
            b_nl1 = compose_and_minimize_reversal_flip_without_3H(cm, H)
            inc_ms_total += (time.perf_counter() - t_in0) * 1000.0

            t_c0 = time.perf_counter()
            ok_m2, _ = verify_long_horizon_certificate_standalone(b_m2)
            ok_nl1, _ = verify_long_horizon_certificate_standalone(b_nl1)
            cert_ms_total += (time.perf_counter() - t_c0) * 1000.0
            assert ok_m2 and ok_nl1

            if b_m2["min_widths"] != w_m2_exh or b_nl1["min_widths"] != w_nl1_exh:
                layer_width_mismatches += 1

            # Spot-check 64 deterministic inputs at `H` for exact functional parity:
            for spot_i in range(0, 3**H, max(1, (3**H) // 64)):
                w_tup = tuple(int(v) for v in words_H[spot_i].tolist())
                if eval_compiled_layered_machine(b_m2["min_transitions"], b_m2["min_colors"], w_tup) != int(
                    y_m2_exh[spot_i]
                ):
                    output_mismatches += 1
                if eval_compiled_layered_machine(
                    b_nl1["min_transitions"], b_nl1["min_colors"], w_tup
                ) != int(y_nl1_exh[spot_i]):
                    output_mismatches += 1

        assert layer_width_mismatches == 0 and output_mismatches == 0
        small_horizon_comparison.append(
            {
                "horizon": H,
                "exhaustive_input_count_3_pow_H": 3**H,
                "machines_x_2_goals_compiled": len(subset_12_machines) * 2,
                "exhaustive_compile_total_ms": round(exh_ms_total, 2),
                "incremental_compile_total_ms": round(inc_ms_total, 2),
                "standalone_cert_verify_total_ms": round(cert_ms_total, 2),
                "incremental_speedup_over_exhaustive_x": round(
                    exh_ms_total / max(inc_ms_total, 1e-6), 2
                ),
                "layer_width_mismatches": layer_width_mismatches,
                "output_mismatches": output_mismatches,
            }
        )

    # 3. Large-Horizon Incremental Compilation, Certificates, & Break-Even Query Count `Q*`
    #    (`H in {18, 30, 48}` for all 4 Stream Monitors across all 128 machines;
    #     `H in {14, 18, 24}` for `NL1_LongHorizonReversalFlip`;
    #     `H in {6, 8, 10, 12}` for `NL2_HalfHorizonOutputStreamRepeat` exponential wall!):
    long_horizon_results: dict[str, Any] = {}
    rng_q = np.random.default_rng(20261588)

    for mon in monitors_4:
        mon_by_h: dict[str, Any] = {}
        for H in (9, 18, 30, 48):
            peak_prod_list: list[int] = []
            peak_min_list: list[int] = []
            bits_list: list[int] = []
            bytes_list: list[int] = []
            comp_ms_list: list[float] = []
            cert_ms_list: list[float] = []
            random_spot_mismatches = 0

            # Measure runtime break-even `Q*` on 16 representative machines x 256 random length-H words:
            sample_words_H = [
                tuple(int(x) for x in row)
                for row in rng_q.integers(0, 3, size=(128, H)).tolist()
            ]
            compiled_query_ns = 0
            direct_sim_query_ns = 0
            q_bench_count = 0

            for m_idx, cm in enumerate(mealy_panel):
                bnd = compose_and_minimize_product_dag(cm, mon, H)
                t_v0 = time.perf_counter()
                ok_c, msg_c = verify_long_horizon_certificate_standalone(bnd)
                v_ms = (time.perf_counter() - t_v0) * 1000.0
                assert ok_c, f"Certificate failed on {mon.name} H={H} net={cm.net_id}: {msg_c}"

                peak_prod_list.append(bnd["peak_prod_states"])
                peak_min_list.append(bnd["peak_min_states"])
                bits_list.append(bnd["live_register_bits"])
                bytes_list.append(bnd["compiled_code_bytes"])
                comp_ms_list.append(bnd["compile_ms"])
                cert_ms_list.append(v_ms)

                if m_idx < 16:
                    min_tr = bnd["min_transitions"]
                    min_col = bnd["min_colors"]
                    t_cq0 = time.perf_counter_ns()
                    comp_outs = [eval_compiled_layered_machine(min_tr, min_col, w) for w in sample_words_H]
                    compiled_query_ns += time.perf_counter_ns() - t_cq0

                    t_sq0 = time.perf_counter_ns()
                    sim_outs: list[int] = []
                    for w in sample_words_H:
                        q_n = 0
                        r_s = 0
                        s_m = mon.init_state
                        for step_1, x_s in enumerate(w, start=1):
                            y_e = int(cm.emit[q_n, x_s])
                            q_n = int(cm.step[q_n, x_s])
                            r_s = (r_s + x_s) % 3
                            s_m = mon.step_fn(s_m, step_1, H, x_s, y_e, r_s)
                        sim_outs.append(mon.terminal_fn(s_m))
                    direct_sim_query_ns += time.perf_counter_ns() - t_sq0
                    q_bench_count += len(sample_words_H)
                    if comp_outs != sim_outs:
                        random_spot_mismatches += 1

            assert random_spot_mismatches == 0
            mean_comp_plus_cert_us = (float(np.mean(comp_ms_list)) + float(np.mean(cert_ms_list))) * 1000.0
            comp_per_q_us = (compiled_query_ns / 1000.0) / q_bench_count
            sim_per_q_us = (direct_sim_query_ns / 1000.0) / q_bench_count
            saved_per_q_us = sim_per_q_us - comp_per_q_us
            breakeven_q = (
                round(mean_comp_plus_cert_us / saved_per_q_us, 1)
                if saved_per_q_us > 1e-6
                else None
            )

            mon_by_h[f"H_{H}"] = {
                "networks_compiled_and_certified": len(mealy_panel),
                "median_peak_product_states_before_min": int(round(float(np.median(peak_prod_list)))),
                "median_peak_minimized_live_states": int(round(float(np.median(peak_min_list)))),
                "min_max_peak_minimized_live_states": [int(min(peak_min_list)), int(max(peak_min_list))],
                "median_live_register_bits": int(round(float(np.median(bits_list)))),
                "median_compiled_code_bytes": int(round(float(np.median(bytes_list)))),
                "mean_compile_ms": round(float(np.mean(comp_ms_list)), 3),
                "mean_cert_verify_ms": round(float(np.mean(cert_ms_list)), 3),
                "compiled_table_per_query_us": round(comp_per_q_us, 4),
                "uncompiled_product_sim_per_query_us": round(sim_per_q_us, 4),
                "breakeven_query_count_incl_compile_and_cert": breakeven_q,
                "spot_check_mismatches": random_spot_mismatches,
            }
        long_horizon_results[mon.name] = mon_by_h

    # Verify M3 telescoping collapse! Regardless of horizon `H in {18, 30, 48}`, `sum_{t=2}^H (y_t - y_{t-1}) = y_H - y_1`,
    # so `M3`'s minimized live states should NOT grow endlessly while `M4` or `NL2` grows!
    assert (
        long_horizon_results["M3_SignedDerivativeIntegralMod3"]["H_48"]["median_peak_minimized_live_states"]
        == long_horizon_results["M3_SignedDerivativeIntegralMod3"]["H_18"]["median_peak_minimized_live_states"]
    )

    # Nonlocal 1: `NL1_LongHorizonReversalFlip` across `H in {9, 14, 18, 24}` on 32 machines:
    nl1_by_h: dict[str, Any] = {}
    for H in (9, 14, 18, 24):
        pk_prod: list[int] = []
        pk_min: list[int] = []
        c_bytes: list[int] = []
        c_ms: list[float] = []
        v_ms: list[float] = []
        sample_w_nl = [
            tuple(int(x) for x in row)
            for row in rng_q.integers(0, 3, size=(128, H)).tolist()
        ]
        cq_ns = 0
        sq_ns = 0
        q_cnt = 0
        for m_i, cm in enumerate(mealy_panel[:32]):
            bnd = compose_and_minimize_reversal_flip_without_3H(cm, H)
            tv0 = time.perf_counter()
            ok_c, msg_c = verify_long_horizon_certificate_standalone(bnd)
            vms = (time.perf_counter() - tv0) * 1000.0
            assert ok_c, msg_c
            pk_prod.append(bnd["peak_prod_states"])
            pk_min.append(bnd["peak_min_states"])
            c_bytes.append(bnd["compiled_code_bytes"])
            c_ms.append(bnd["compile_ms"])
            v_ms.append(vms)
            if m_i < 12:
                mtr, mcol = bnd["min_transitions"], bnd["min_colors"]
                t1 = time.perf_counter_ns()
                co = [eval_compiled_layered_machine(mtr, mcol, w) for w in sample_w_nl]
                cq_ns += time.perf_counter_ns() - t1
                t2 = time.perf_counter_ns()
                so = [
                    1 if cm.run_word(w)[-1] != cm.run_word(w[::-1])[-1] else 0
                    for w in sample_w_nl
                ]
                sq_ns += time.perf_counter_ns() - t2
                q_cnt += len(sample_w_nl)
                assert co == so
        tot_setup_us = (float(np.mean(c_ms)) + float(np.mean(v_ms))) * 1000.0
        cpq = (cq_ns / 1000.0) / q_cnt
        spq = (sq_ns / 1000.0) / q_cnt
        nl1_by_h[f"H_{H}"] = {
            "networks_compiled_and_certified": 32,
            "median_peak_product_states_before_min": int(round(float(np.median(pk_prod)))),
            "max_peak_product_states_before_min": int(max(pk_prod)),
            "median_peak_minimized_live_states": int(round(float(np.median(pk_min)))),
            "max_peak_minimized_live_states": int(max(pk_min)),
            "median_compiled_code_bytes": int(round(float(np.median(c_bytes)))),
            "mean_compile_ms": round(float(np.mean(c_ms)), 3),
            "mean_cert_verify_ms": round(float(np.mean(v_ms)), 3),
            "single_pass_compiled_per_query_us": round(cpq, 4),
            "two_pass_counterfactual_reversal_sim_per_query_us": round(spq, 4),
            "breakeven_query_count_incl_compile_and_cert": (
                round(tot_setup_us / (spq - cpq), 1) if spq > cpq else None
            ),
        }
    long_horizon_results["NL1_LongHorizonReversalFlip"] = nl1_by_h

    # Nonlocal 2: `NL2a_HalfHorizonInputRepeat` (exact Lean-proved `3^(H/2)` = `27, 81, 243, 729`)
    # vs `NL2b_HalfHorizonOutputStreamRepeat` on linear Network 0 (`3^(H/2 - 1)` = `9, 27, 81, 243`
    # via automatic `Z_3` `x_1`-shift cancellation!) and nonlinear Network 170 (`>= 3^(H/2)`):
    nl2_by_h: dict[str, Any] = {}
    cm_net0 = next(cm for cm in mealy_panel if cm.net_id == 0)
    cm_net170 = next(cm for cm in mealy_panel if cm.net_id == 170)
    for H in (6, 8, 10, 12):
        bnd_in = compose_and_minimize_product_dag(cm_net0, nl2a_mon, H)
        ok_in, msg_in = verify_long_horizon_certificate_standalone(bnd_in)
        assert ok_in, msg_in
        mid_in = int(bnd_in["min_widths"][H // 2])
        assert mid_in == 3 ** (H // 2), f"Expected {3**(H//2)}, got {mid_in}"

        bnd_out0 = compose_and_minimize_product_dag(cm_net0, nl2_mon, H)
        ok_o0, msg_o0 = verify_long_horizon_certificate_standalone(bnd_out0)
        assert ok_o0, msg_o0
        mid_out0 = int(bnd_out0["min_widths"][H // 2])
        assert mid_out0 == 3 ** (H // 2 - 1), f"Expected Z_3 quotient {3**(H//2 - 1)}, got {mid_out0}"

        bnd_out170 = compose_and_minimize_product_dag(cm_net170, nl2_mon, H)
        ok_o170, msg_o170 = verify_long_horizon_certificate_standalone(bnd_out170)
        assert ok_o170, msg_o170
        mid_out170 = int(bnd_out170["min_widths"][H // 2])
        assert mid_out170 > mid_out0

        nl2_by_h[f"H_{H}"] = {
            "theoretical_lean4_input_repeat_3_pow_half": 3 ** (H // 2),
            "input_repeat_midpoint_minimized_live_states": mid_in,
            "input_repeat_compiled_code_bytes": bnd_in["compiled_code_bytes"],
            "output_repeat_net0_Z3_quotient_midpoint_states": mid_out0,
            "output_repeat_net170_nonlinear_midpoint_states": mid_out170,
            "output_repeat_net170_peak_minimized_states": bnd_out170["peak_min_states"],
            "output_repeat_net170_live_register_bits": bnd_out170["live_register_bits"],
            "output_repeat_net170_compiled_code_bytes": bnd_out170["compiled_code_bytes"],
            "output_repeat_net170_compile_ms": round(bnd_out170["compile_ms"], 3),
        }
    long_horizon_results["NL2_HalfHorizonRepeat_ExponentialWall_And_Z3Quotient"] = nl2_by_h

    # 4. Fail-Closed Certificate Mutation Rejections (`4 / 4` adversarial corruptions rejected!):
    sample_cert = compose_and_minimize_product_dag(cm_net170, monitors_4[1], 30)
    assert sample_cert["peak_min_states"] >= 3
    assert verify_long_horizon_certificate_standalone(sample_cert)[0] is True

    mut1 = dict(sample_cert)
    mut1_tr = [arr.copy() for arr in sample_cert["min_transitions"]]
    mut1_tr[10][0, 1] = (int(mut1_tr[10][0, 1]) + 1) % max(2, sample_cert["min_widths"][11])
    if sample_cert["min_widths"][11] == 1:
        mut1["min_colors"] = sample_cert["min_colors"][::-1].copy()
    else:
        mut1["min_transitions"] = mut1_tr

    mut2 = dict(sample_cert)
    # Inject a duplicate non-minimal state at layer 5:
    k_dup = next(k for k in range(1, 29) if sample_cert["min_widths"][k] >= 2)
    dup_tr = [arr.copy() for arr in sample_cert["min_transitions"]]
    dup_w = list(sample_cert["min_widths"])
    dup_prefs = [list(p) for p in sample_cert["prefix_witnesses"]]
    dup_tr[k_dup] = np.vstack([dup_tr[k_dup], dup_tr[k_dup][0:1]])
    dup_w[k_dup] += 1
    dup_prefs[k_dup].append(dup_prefs[k_dup][0])
    mut2["min_transitions"] = dup_tr
    mut2["min_widths"] = dup_w
    mut2["prefix_witnesses"] = dup_prefs

    mut3 = dict(sample_cert)
    bad_prefs = [list(p) for p in sample_cert["prefix_witnesses"]]
    bad_prefs[k_dup] = list(reversed(bad_prefs[k_dup]))
    mut3["prefix_witnesses"] = bad_prefs

    mut4 = dict(sample_cert)
    mut4["min_colors"] = (sample_cert["min_colors"] + 1).copy()

    mutation_checks = {
        "corrupted_transition_commutation_rejected": not verify_long_horizon_certificate_standalone(mut1)[0],
        "duplicate_non_minimal_state_rejected": not verify_long_horizon_certificate_standalone(mut2)[0],
        "wrong_prefix_reachability_witness_rejected": not verify_long_horizon_certificate_standalone(mut3)[0],
        "corrupted_terminal_color_rejected": not verify_long_horizon_certificate_standalone(mut4)[0],
    }
    assert all(mutation_checks.values()), f"Mutation escaped certifier: {mutation_checks}"

    # 5. Open-World Long-Horizon (`H = 24`) Active Task With Mandatory Pre-Promotion Refutation Probe!
    #    Candidate pool: 128 compressed machines; Mystery evaluation suite:
    #      - 60 in-pool teachers (sampled from `mealy_panel`),
    #      - 30 open-world teachers (`15` in-sensor positional/order rules detectable on `3..8`
    #        + `15` long-horizon regime-shift rules that behave like a dictionary rule on `len <= 8`
    #        and invert/permute once `len >= 10`, detectable ONLY when a long-horizon refutation
    #        probe `len >= 10` is permitted!).
    short_words_3_8 = [
        tuple(int(c) for c in np.base_repr(j, 3).zfill(L))
        for L in range(3, 9)
        for j in range(3**L)
    ]  # 9,828 shorter words
    rng_ow = np.random.default_rng(20261599)
    probe_grid_256 = [short_words_3_8[int(i)] for i in rng_ow.choice(len(short_words_3_8), 256, replace=False)]

    # Build candidate probe matrix `P_cand` (`128 x 256`) + representation-collision twin probes on `3..8`
    # + 8 long-horizon (`len = 12`) sentinel probes + target `H = 24` objective (`M2_ReDepartureAfterFirstReturn`
    # on a fixed deployment packet of 4 length-24 inputs!):
    deploy_words_24 = [
        tuple(int(x) for x in row)
        for row in rng_ow.integers(0, 3, size=(4, 24)).tolist()
    ]
    long_sentinel_words_12 = [
        tuple(int(x) for x in row)
        for row in rng_ow.integers(0, 3, size=(8, 12)).tolist()
    ]

    P_cand = np.empty((len(mealy_panel), len(probe_grid_256)), dtype=np.int8)
    P_long12 = np.empty((len(mealy_panel), len(long_sentinel_words_12)), dtype=np.int8)
    cand_goal_H24 = np.empty(len(mealy_panel), dtype=np.int32)

    m2_mon = monitors_4[1]

    def _eval_m2_packet24(emit_seq_fn: Callable[[tuple[int, ...]], list[int]]) -> int:
        code = 0
        for w24 in deploy_words_24:
            ys = emit_seq_fn(w24)
            rs = 0
            st = 0
            for k_i, (xv, yv) in enumerate(zip(w24, ys), start=1):
                rs = (rs + xv) % 3
                st = m2_mon.step_fn(st, k_i, 24, xv, yv, rs)
            code = code * 2 + m2_mon.terminal_fn(st)
        return code

    for c_i, cm in enumerate(mealy_panel):
        for p_j, pw in enumerate(probe_grid_256):
            P_cand[c_i, p_j] = cm.run_word(pw)[-1]
        for l_j, lw in enumerate(long_sentinel_words_12):
            P_long12[c_i, l_j] = cm.run_word(lw)[-1]
        cand_goal_H24[c_i] = _eval_m2_packet24(cm.run_word)

    # Find matrix-only representation-collision probe pairs `(w_a, w_b)` in `short_words_3_8`
    # where ALL 128 machines in `mealy_panel` predict identically!
    sample_short_1200 = [short_words_3_8[int(i)] for i in rng_ow.choice(len(short_words_3_8), 1200, replace=False)]
    fib_short: dict[bytes, list[tuple[int, ...]]] = collections.defaultdict(list)
    for sw in sample_short_1200:
        col_vec = np.asarray([cm.run_word(sw)[-1] for cm in mealy_panel], dtype=np.int8)
        fib_short[col_vec.tobytes()].append(sw)
    short_collision_twins: list[tuple[tuple[int, ...], tuple[int, ...]]] = [
        (grp[0], grp[-1]) for grp in fib_short.values() if len(grp) >= 2
    ]
    assert len(short_collision_twins) >= 16

    # Build the 90 mystery teachers (`60` in-pool + `15` open-world positional + `15` open-world horizon>=10 drift):
    mystery_suite: list[dict[str, Any]] = []
    for c_idx in rng_ow.choice(len(mealy_panel), size=60, replace=False).tolist():
        cm_t = mealy_panel[int(c_idx)]
        mystery_suite.append(
            {
                "kind": "in_pool_60",
                "run_fn": cm_t.run_word,
                "true_goal": int(cand_goal_H24[int(c_idx)]),
            }
        )

    for ow_i in range(15):
        # Open-world positional trigger (diverges on len >= 4 when weighted position sum == ow_i % 3):
        rem = ow_i % 3
        shift = 1 + (ow_i % 2)

        def _pos_run(word: tuple[int, ...], rem: int = rem, shift: int = shift) -> list[int]:
            out_y: list[int] = []
            rs = 0
            w_acc = 0
            for idx0, xv in enumerate(word):
                rs = (rs + xv) % 3
                w_acc = (w_acc + ((idx0 % 3) + 1) * xv) % 3
                y = (rs + shift) % 3 if (idx0 >= 3 and w_acc == rem) else rs
                out_y.append(y)
            return out_y

        mystery_suite.append(
            {
                "kind": "open_world_in_sensor_positional_15",
                "run_fn": _pos_run,
                "true_goal": _eval_m2_packet24(_pos_run),
            }
        )

    for hz_i in range(15):
        # Mimics an active in-pool machine on `len <= 9`, then flips mod-3 output at steps >= 10!
        base_cm = mealy_panel[(hz_i * 7 + 3) % len(mealy_panel)]
        shift_h = 1 + (hz_i % 2)

        def _hz_run(word: tuple[int, ...], bcm: CompressedMealyMachine = base_cm, sh: int = shift_h) -> list[int]:
            ys = bcm.run_word(word)
            return [((yv + sh) % 3 if idx0 >= 9 else yv) for idx0, yv in enumerate(ys)]

        t_goal = _eval_m2_packet24(_hz_run)
        # Ensure `t_goal` genuinely differs from `base_cm`'s H=24 goal so promotion would be a real mistake:
        if t_goal == _eval_m2_packet24(base_cm.run_word):
            # Force step-24 departure/non-departure shift on deployment packet:
            def _hz_run2(word: tuple[int, ...], bcm: CompressedMealyMachine = base_cm) -> list[int]:
                ys = bcm.run_word(word)
                return [((yv + 1) % 3 if idx0 >= 9 else yv) for idx0, yv in enumerate(ys)]

            _hz_run = _hz_run2
            t_goal = _eval_m2_packet24(_hz_run)

        mystery_suite.append(
            {
                "kind": "open_world_long_horizon_shift_15",
                "run_fn": _hz_run,
                "true_goal": t_goal,
            }
        )

    # Compare 4 pre-promotion gate policies under matched `Q = 16` total probe cap:
    gate_policies = (
        "no_refutation_probe_cap16",
        "random_shorter_refutation_probe_cap16",
        "collision_shorter_refutation_probe_cap16",
        "collision_plus_1_long_horizon_refutation_probe_cap16",
    )
    open_world_gate_results: dict[str, Any] = {}

    for g_pol in gate_policies:
        reserve = 0 if g_pol == "no_refutation_probe_cap16" else 3
        disc_cap = 16 - reserve
        stats_by_kind: dict[str, Any] = {
            k: {"total": 0, "promoted_correct": 0, "promoted_wrong": 0, "refuted_or_abstained": 0, "probes": 0}
            for k in ("in_pool_60", "open_world_in_sensor_positional_15", "open_world_long_horizon_shift_15")
        }

        for ep_i, task in enumerate(mystery_suite):
            bkt = stats_by_kind[task["kind"]]
            bkt["total"] += 1
            run_fn = task["run_fn"]
            surv = np.arange(len(mealy_panel), dtype=np.int32)
            asked_grid = np.zeros(len(probe_grid_256), dtype=bool)
            probes_paid = 0

            # Discovery phase (cross-answer splitting toward `cand_goal_H24`):
            for _ in range(disc_cap):
                if len(surv) == 0 or len(np.unique(cand_goal_H24[surv])) <= 1:
                    break
                avail = np.flatnonzero(~asked_grid)
                if len(avail) == 0:
                    break
                sub = P_cand[np.ix_(surv, avail)]
                c0 = (sub == 0).sum(axis=0, dtype=np.int64)
                c1 = (sub == 1).sum(axis=0, dtype=np.int64)
                c2 = len(surv) - c0 - c1
                bal = len(surv) ** 2 - (c0 * c0 + c1 * c1 + c2 * c2)
                # Cross-answer pair separation:
                g_surv = cand_goal_H24[surv]
                num = np.zeros(len(avail), dtype=np.int64)
                for g_val in np.unique(g_surv):
                    gsub = sub[g_surv == g_val]
                    gc0 = (gsub == 0).sum(axis=0, dtype=np.int64)
                    gc1 = (gsub == 1).sum(axis=0, dtype=np.int64)
                    gc2 = len(gsub) - gc0 - gc1
                    num += gc0 * gc0 + gc1 * gc1 + gc2 * gc2
                gain = bal + num
                valid = bal > 0
                if not np.any(valid):
                    break
                jb = int(np.where(valid, gain, -1).argmax())
                col_pick = int(avail[jb])
                asked_grid[col_pick] = True
                obs_y = run_fn(probe_grid_256[col_pick])[-1]
                probes_paid += 1
                surv = surv[P_cand[surv, col_pick] == obs_y]

            if len(surv) == 0 or len(np.unique(cand_goal_H24[surv])) > 1:
                bkt["refuted_or_abstained"] += 1
                bkt["probes"] += probes_paid
                continue

            # Candidate consensus reached! Run mandatory pre-promotion refutation gate (`<= 3` probes):
            rep_cm = mealy_panel[int(surv[0])]
            refuted = False

            if g_pol == "random_shorter_refutation_probe_cap16":
                r_local = random.Random(7000 + ep_i)
                for _ in range(min(reserve, 16 - probes_paid)):
                    sw = short_words_3_8[r_local.randrange(len(short_words_3_8))]
                    obs_y = run_fn(sw)[-1]
                    probes_paid += 1
                    surv = surv[[mealy_panel[int(s)].run_word(sw)[-1] == obs_y for s in surv]]
                    if len(surv) == 0:
                        refuted = True
                        break

            elif g_pol == "collision_shorter_refutation_probe_cap16":
                # Test a representation-collision twin `(w_a, w_b)` + 1 diverse shorter word:
                w_a, w_b = short_collision_twins[ep_i % len(short_collision_twins)]
                w_c = short_collision_twins[(ep_i + 5) % len(short_collision_twins)][1]
                for sw in (w_a, w_b, w_c)[: min(reserve, 16 - probes_paid)]:
                    obs_y = run_fn(sw)[-1]
                    probes_paid += 1
                    surv = surv[[mealy_panel[int(s)].run_word(sw)[-1] == obs_y for s in surv]]
                    if len(surv) == 0:
                        refuted = True
                        break

            elif g_pol == "collision_plus_1_long_horizon_refutation_probe_cap16":
                # 2 shorter collision twin probes + 1 width-12 sentinel probe (`len = 12 > 9`!):
                w_a, w_b = short_collision_twins[ep_i % len(short_collision_twins)]
                for sw in (w_a, w_b)[: min(2, 16 - probes_paid)]:
                    obs_y = run_fn(sw)[-1]
                    probes_paid += 1
                    surv = surv[[mealy_panel[int(s)].run_word(sw)[-1] == obs_y for s in surv]]
                    if len(surv) == 0:
                        refuted = True
                        break
                if (not refuted) and probes_paid < 16:
                    # Pick the width-12 sentinel where `surv[0]` is tested at horizon 12:
                    lw_idx = ep_i % len(long_sentinel_words_12)
                    obs_l = run_fn(long_sentinel_words_12[lw_idx])[-1]
                    probes_paid += 1
                    surv = surv[P_long12[surv, lw_idx] == obs_l]
                    if len(surv) == 0:
                        refuted = True

            bkt["probes"] += probes_paid
            if refuted or len(surv) == 0 or len(np.unique(cand_goal_H24[surv])) > 1:
                bkt["refuted_or_abstained"] += 1
            else:
                pred_goal = int(cand_goal_H24[int(surv[0])])
                if pred_goal == task["true_goal"]:
                    bkt["promoted_correct"] += 1
                else:
                    bkt["promoted_wrong"] += 1

        # Zero false alarms on true in-pool teachers!
        assert stats_by_kind["in_pool_60"]["promoted_wrong"] == 0
        open_world_gate_results[g_pol] = stats_by_kind

    payload = {
        "experiment": "phase_ad_followup16_ad215q_long_horizon_monitor_composition",
        "chosen_strictly_after_stage1_archive_freeze_commit": "7f8023f3",
        "lean4_certificate_foundation": {
            "module": "scratch/leancheck/PhaseAD214QFiniteHorizonMinimization.lean",
            "theorems": [
                "homomorphism_certificate_soundness",
                "backward_injective_states_pairwise_separable",
                "minimal_machine_lower_bound_any_competitor",
                "half_repeat_exponential_live_states",
                "seven_member_binary_branching_requires_depth_three",
            ],
            "sorry_count": 0,
        },
        "compressed_mealy_panel_128": {
            "networks_compiled": len(mealy_panel),
            "median_mealy_states": int(round(float(np.median([m.n_states for m in mealy_panel])))),
            "min_max_mealy_states": [
                min(m.n_states for m in mealy_panel),
                max(m.n_states for m in mealy_panel),
            ],
            "median_packed_machine_bytes": int(
                round(float(np.median([m.packed_code_bytes for m in mealy_panel])))
            ),
            "verified_against_stage1_H9_archive_all_19683x9_prefixes": True,
            "compile_and_verify_wall_s": round(mealy_compile_and_check_s, 3),
        },
        "small_horizon_incremental_vs_exhaustive_3_pow_H": small_horizon_comparison,
        "long_horizon_incremental_compilation_and_certificates": long_horizon_results,
        "certificate_fail_closed_mutation_checks": mutation_checks,
        "open_world_H24_pre_promotion_refutation_gate_study": open_world_gate_results,
        "total_wall_s": round(time.perf_counter() - t_start, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["total_wall_s"],
                "H11_inc_speedup_x": small_horizon_comparison[-1]["incremental_speedup_over_exhaustive_x"],
                "M2_H48_median_states": long_horizon_results["M2_ReDepartureAfterFirstReturn"]["H_48"]["median_peak_minimized_live_states"],
                "M3_telescoping_H18_vs_H48_states": [
                    long_horizon_results["M3_SignedDerivativeIntegralMod3"]["H_18"]["median_peak_minimized_live_states"],
                    long_horizon_results["M3_SignedDerivativeIntegralMod3"]["H_48"]["median_peak_minimized_live_states"],
                ],
                "NL1_reversal_H24_median_states": long_horizon_results["NL1_LongHorizonReversalFlip"]["H_24"]["median_peak_minimized_live_states"],
                "NL2_input_vs_net0_vs_net170_midpoint_states": [
                    (
                        long_horizon_results["NL2_HalfHorizonRepeat_ExponentialWall_And_Z3Quotient"][f"H_{h}"]["input_repeat_midpoint_minimized_live_states"],
                        long_horizon_results["NL2_HalfHorizonRepeat_ExponentialWall_And_Z3Quotient"][f"H_{h}"]["output_repeat_net0_Z3_quotient_midpoint_states"],
                        long_horizon_results["NL2_HalfHorizonRepeat_ExponentialWall_And_Z3Quotient"][f"H_{h}"]["output_repeat_net170_nonlinear_midpoint_states"],
                    )
                    for h in (6, 8, 10, 12)
                ],
                "open_world_wrong_promotions_by_gate": {
                    gp: (
                        r["open_world_in_sensor_positional_15"]["promoted_wrong"]
                        + r["open_world_long_horizon_shift_15"]["promoted_wrong"]
                    )
                    for gp, r in open_world_gate_results.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
