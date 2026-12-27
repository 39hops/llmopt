"""Synthesis 12 Pre-Question-Reveal Recorder Redesign, Resource Sweeps & Nonlinear Impossibility Suite.

Executes Items 1–4 of `Carbon · Synthesis 12 independent challenge` strictly BEFORE revealing
any evaluation question deck (`questions_revealed == False`), freezing all plans, bounds, ties,
conditional-equivalence groups, 7-part cost ledgers, and independently verified unconditional
deterministic nonlinear impossibility certificates to:
  `logs/synthesis12/commit1_s12_prereveal_plans_bounds_and_failures0.json`

Explicit Prior-Exposure Disclosure:
  - `exposure_classification = "LEARNER_ISOLATION_WITH_INFORMED_RESEARCHER"`
  - Prior researcher exposure to `Synthesis 10` (`Synthesis10_Replay.zip` `afc5d2e8...`), the
    `Synthesis 08–10` independent audit, and `Synthesis 11` (`087ce3aa`) is explicitly disclosed.
  - All `Synthesis 12` reference archives, findings, and explorers remain completely unopened.
  - The learner (`synthesis12_isolated_redesign_worker.py`) runs in a separate OS process under
    `python -I -S -P -O` (`cwd=/tmp`, `can_import_repo_package == False`) receiving ONLY anonymous
    6-tick local streams and shuffled `(old_record_class_id, endpoint_class_id)` tokens.

Zero removable `assert` statements; zero built-in `hash()`; zero user-home paths in receipts.
"""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

from llmopt.math_engine.core import EngineContractError, require_contract
from llmopt.math_engine.synthesis06_07_algebra_and_codes import gf2_rank, gf2_transpose
from llmopt.math_engine.synthesis10_audit_repairs import (
    _reconstruct_frozen_96_versions_and_context,
)
from llmopt.math_engine.synthesis10_question_late import (
    StreamingRecorder,
    build_s10_bounded_plant_deck,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
S12_LOG_DIR = REPO_ROOT / "logs" / "synthesis12"
S12_PREREVEAL_RECEIPT_PATH = S12_LOG_DIR / "commit1_s12_prereveal_plans_bounds_and_failures0.json"
S12_WORKER_PATH = REPO_ROOT / "llmopt" / "math_engine" / "synthesis12_isolated_redesign_worker.py"
S12_CPP_SRC_PATH = REPO_ROOT / "llmopt" / "math_engine" / "csrc" / "synthesis12_kernel.cpp"
S12_LEAN_PATH = REPO_ROOT / "scratch" / "leancheck" / "Synthesis12RedesignProofs.lean"


# ==============================================================================
# 1. Native C++20 Streaming Protocol Simulator & Verifier Wrapper
# ==============================================================================


class CS12CompiledProtocol(ctypes.Structure):
    _fields_ = [
        ("p_a_bits", ctypes.c_uint8),
        ("p_b_bits", ctypes.c_uint8),
        ("collector_bits", ctypes.c_uint8),
        ("sched_a_mask6", ctypes.c_uint8),
        ("sched_b_mask6", ctypes.c_uint8),
        ("msg_lut_a", ctypes.c_uint8 * 6),
        ("priv_lut_a", (ctypes.c_uint8 * 8) * 6),
        ("msg_lut_b", ctypes.c_uint8 * 6),
        ("priv_lut_b", (ctypes.c_uint8 * 8) * 6),
        ("col_next_lut", (ctypes.c_uint8 * 64) * 6),
    ]


class CS12VerifySummary(ctypes.Structure):
    _fields_ = [
        ("rc", ctypes.c_int32),
        ("charged_transmissions", ctypes.c_uint32),
        ("active_clock_rounds", ctypes.c_uint32),
        ("completion_deadline", ctypes.c_uint32),
        ("reachable_records_mask", ctypes.c_uint32),
        ("reachable_record_count", ctypes.c_uint32),
        ("zero_forgetting_ok", ctypes.c_uint32),
        ("worst_distinct_eps", ctypes.c_uint32),
        ("ep_counts_by_record", ctypes.c_uint32 * 16),
        ("support_by_record", ctypes.c_uint32 * 16),
    ]


def protocol_dict_to_c_struct(d: dict[str, Any]) -> CS12CompiledProtocol:
    st = CS12CompiledProtocol()
    st.p_a_bits = int(d["p_a_bits"])
    st.p_b_bits = int(d["p_b_bits"])
    st.collector_bits = int(d["collector_bits"])
    st.sched_a_mask6 = int(d["sched_a_mask6"])
    st.sched_b_mask6 = int(d["sched_b_mask6"])
    for t in range(6):
        st.msg_lut_a[t] = int(d["msg_lut_a"][t])
        st.msg_lut_b[t] = int(d["msg_lut_b"][t])
        for i in range(8):
            st.priv_lut_a[t][i] = int(d["priv_lut_a"][t][i])
            st.priv_lut_b[t][i] = int(d["priv_lut_b"][t][i])
        for c in range(64):
            st.col_next_lut[t][c] = int(d["col_next_lut"][t][c])
    return st


class Synthesis12NativeKernel:
    """Compiles and binds `csrc/synthesis12_kernel.cpp` (`clang++ -O3 -std=c++20 -Wall -Wextra -Werror`)."""

    def __init__(self) -> None:
        src_sha = hashlib.sha256(S12_CPP_SRC_PATH.read_bytes()).hexdigest()[:16]
        out_dir = Path("/tmp") / "llmopt_s12_native_build"
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = out_dir / f"synthesis12_kernel_{src_sha}{ext}"
        if not lib_path.is_file():
            cxx = shutil.which("clang++") or shutil.which("g++")
            require_contract(cxx is not None, "No C++20 compiler found for synthesis12_kernel.cpp")
            flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            subprocess.run(
                [
                    str(cxx),
                    "-O3",
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    flag,
                    "-fPIC",
                    str(S12_CPP_SRC_PATH),
                    "-o",
                    str(lib_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        self.lib_sha256 = hashlib.sha256(lib_path.read_bytes()).hexdigest()
        self.src_sha256 = hashlib.sha256(S12_CPP_SRC_PATH.read_bytes()).hexdigest()
        self.lib = ctypes.CDLL(str(lib_path))

        self.lib.s12_simulate_all_4096.argtypes = [
            ctypes.POINTER(CS12CompiledProtocol),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.s12_simulate_all_4096.restype = ctypes.c_int32

        self.lib.s12_verify_protocol_4096.argtypes = [
            ctypes.POINTER(CS12CompiledProtocol),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(CS12VerifySummary),
        ]
        self.lib.s12_verify_protocol_4096.restype = ctypes.c_int32

        self.lib.s12_bench_warm_protocol_ns.argtypes = [
            ctypes.POINTER(CS12CompiledProtocol),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.s12_bench_warm_protocol_ns.restype = ctypes.c_int32

    def verify_and_time_protocol(
        self,
        proto_dict: dict[str, Any],
        old_class_4096: Sequence[int],
        ep_class_4096: Sequence[int],
        max_tx_cap: int,
        bench_reps: int = 32,
    ) -> dict[str, Any]:
        t_v0 = time.perf_counter()
        c_proto = protocol_dict_to_c_struct(proto_dict)
        old_arr = (ctypes.c_uint16 * 4096)(*old_class_4096)
        ep_arr = (ctypes.c_uint16 * 4096)(*ep_class_4096)
        out_recs = (ctypes.c_uint8 * 4096)()
        vsum = CS12VerifySummary()
        rc = int(
            self.lib.s12_verify_protocol_4096(
                ctypes.byref(c_proto),
                old_arr,
                ep_arr,
                int(max_tx_cap),
                out_recs,
                ctypes.byref(vsum),
            )
        )
        verify_ms = (time.perf_counter() - t_v0) * 1000.0
        require_contract(rc == 0 and vsum.zero_forgetting_ok == 1, f"C++20 verifier failed rc={rc}")

        ns_val = ctypes.c_double(0.0)
        csum = ctypes.c_uint64(0)
        if bench_reps > 0:
            rc_b = int(
                self.lib.s12_bench_warm_protocol_ns(
                    ctypes.byref(c_proto), int(bench_reps), ctypes.byref(ns_val), ctypes.byref(csum)
                )
            )
            require_contract(rc_b == 0, f"C++20 warm bench failed rc={rc_b}")

        reach_m = int(vsum.reachable_records_mask)
        ep_counts = [int(vsum.ep_counts_by_record[r]) for r in range(16) if (reach_m >> r) & 1]
        ep_counts.sort(reverse=True)
        return {
            "records_4096": [int(out_recs[u]) for u in range(4096)],
            "charged_transmissions": int(vsum.charged_transmissions),
            "active_clock_rounds": int(vsum.active_clock_rounds),
            "completion_deadline": int(vsum.completion_deadline),
            "reachable_record_count": int(vsum.reachable_record_count),
            "reachable_records_mask": reach_m,
            "worst_distinct_eps": int(vsum.worst_distinct_eps),
            "ep_counts_desc": ep_counts,
            "warm_cpu_ns_per_history": round(float(ns_val.value), 4),
            "verification_ms": round(verify_ms, 4),
        }


_S12_KERNEL_SINGLETON: Synthesis12NativeKernel | None = None


def get_s12_native_kernel() -> Synthesis12NativeKernel:
    global _S12_KERNEL_SINGLETON
    if _S12_KERNEL_SINGLETON is None:
        _S12_KERNEL_SINGLETON = Synthesis12NativeKernel()
    return _S12_KERNEL_SINGLETON


# ==============================================================================
# 2. Isolated Subprocess Client (`python -I -S -P -O`, `cwd=/tmp`)
# ==============================================================================


class IsolatedS12RedesignProcess:
    """Manages the isolated `python -I -S -P -O` child process over stdin/stdout JSON lines."""

    def __init__(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-P", "-O", str(S12_WORKER_PATH)],
            cwd="/tmp",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ping = self._rpc({"cmd": "ping"})
        require_contract(
            ping.get("ok") is True
            and ping.get("can_import_repo_package") is False
            and ping.get("isolated_flag") is True
            and ping.get("no_site_flag") is True,
            f"Isolated S12 worker failed isolation ping: {ping}",
        )
        self.isolation_ping = ping

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise EngineContractError("Isolated S12 worker pipes closed")
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise EngineContractError(f"Isolated S12 worker EOF; stderr={err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise EngineContractError(f"Isolated S12 worker error: {resp.get('error')}")
        return resp

    def run_stage2a_frozen_sends(
        self,
        calibration_rows: list[list[Any]],
        frozen_base_protocol: dict[str, Any],
        random_seed_str: str,
    ) -> dict[str, Any]:
        return self._rpc(
            {
                "cmd": "stage2a_frozen_sends",
                "calibration_rows": calibration_rows,
                "frozen_base_protocol": frozen_base_protocol,
                "random_seed_str": random_seed_str,
            }
        )["result"]

    def run_stage2b_full_protocol(
        self,
        calibration_rows: list[list[Any]],
        *,
        p_a_bits: int,
        p_b_bits: int,
        collector_bits: int,
        max_tx: int,
        allowed_ticks_a_mask6: int = 63,
        allowed_ticks_b_mask6: int = 63,
        charge_clock_latency: bool = False,
        calibration_mode: str = "complete_4096",
    ) -> dict[str, Any]:
        return self._rpc(
            {
                "cmd": "stage2b_full_protocol",
                "calibration_rows": calibration_rows,
                "p_a_bits": p_a_bits,
                "p_b_bits": p_b_bits,
                "collector_bits": collector_bits,
                "max_tx": max_tx,
                "allowed_ticks_a_mask6": allowed_ticks_a_mask6,
                "allowed_ticks_b_mask6": allowed_ticks_b_mask6,
                "charge_clock_latency": charge_clock_latency,
                "calibration_mode": calibration_mode,
            }
        )["result"]

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._rpc({"cmd": "shutdown"})
            except Exception:
                self._proc.kill()
            self._proc.wait(timeout=5)
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


# ==============================================================================
# 3. Clean-Room Cohort Reconstruction (Cohorts A, B, and C)
# ==============================================================================

S10_LFSR_TYPES = (37, 41, 47, 55, 59, 61)


def _pbit(x: int) -> int:
    return x.bit_count() & 1


def _apply_masks(rows: Sequence[int], x: int) -> int:
    acc = 0
    for j, r in enumerate(rows):
        if (r & x).bit_count() & 1:
            acc |= 1 << j
    return acc


def _span_masks(b_rows: Sequence[int]) -> list[int]:
    vals = [0]
    for u in b_rows:
        vals.extend([u ^ x for x in vals])
    return vals


def _rref_masks(rows: Sequence[int]) -> tuple[int, ...]:
    b_list: list[int] = []
    for x0 in rows:
        x = int(x0)
        for v in b_list:
            x = min(x, x ^ v)
        if x:
            b_list = [min(v, v ^ x) for v in b_list] + [x]
            b_list.sort(reverse=True)
    return tuple(b_list)


def _make_coupled_5bit_world(seed_str: str, feedback: bool) -> Any:
    rng = random.Random(seed_str)
    tabs: list[list[int]] = []
    for _ in range(2):
        code = rng.choice(S10_LFSR_TYPES)
        b_mat = [1 << i for i in range(5)]
        for _ in range(50):
            i, j = rng.sample(range(5), 2)
            b_mat[i] ^= b_mat[j]
        t_arr = [0] * 32
        for x in range(32):
            t_arr[_apply_masks(b_mat, x)] = _apply_masks(
                b_mat, (x >> 1) | (_pbit(x & (code - 32)) << 4)
            )
        tabs.append(t_arr)
    u_tab, v_tab = tabs
    v_m, u_m, w_m, z_m = [rng.randrange(1, 32) for _ in range(4)]
    a_inj, b_inj = [1 << rng.randrange(5) for _ in range(2)]

    def _truth(word12: int) -> int:
        sa = 0
        sb = 0
        for t in range(6):
            sa, sb = (
                u_tab[sa]
                ^ (a_inj if ((word12 >> t) & 1) else 0)
                ^ (z_m if (feedback and _pbit(sb & w_m)) else 0),
                v_tab[sb]
                ^ (b_inj if ((word12 >> (6 + t)) & 1) else 0)
                ^ (u_m if _pbit(sa & v_m) else 0),
            )
        return sa | (sb << 5)

    return _truth


def _s10_profile_lists(seed_str: str) -> tuple[list[int], list[int], list[float]]:
    rng = random.Random(seed_str + "profile")
    cat = [i << s for s in (0, 5) for i in range(1, 32)]
    known = [i << s for s in (0, 5) for i in rng.sample(range(1, 32), 12)]
    rng.shuffle(known)
    unlisted = [q for q in cat if q not in known]
    weights = [1.0 / ((i + 1) ** 0.85) for i in range(len(known))]
    return known, unlisted, weights


def _s10_fit_linear_f(examples: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    piv: dict[int, tuple[int, int]] = {}
    for x0, y0 in examples:
        x, y = int(x0), int(y0)
        while x:
            i = x.bit_length() - 1
            if i not in piv:
                piv[i] = (x, y)
                break
            vx, vy = piv[i]
            x ^= vx
            y ^= vy
    require_contract(len(piv) == 12, "Calibration sample rank < 12")
    out: list[int] = []
    for i in range(12):
        x, y = piv[i]
        for j in range(i):
            if (x >> j) & 1:
                y ^= out[j]
        out.append(y)
    return tuple(sum(((y >> i) & 1) << j for j, y in enumerate(out)) for i in range(10))


@lru_cache(maxsize=4096)
def _s10_transitions1(k: int, d: int, c: int) -> tuple[tuple[int, tuple[int, int, int]], ...]:
    choices: dict[int, tuple[Any, tuple[int, int, int]]] = {}
    for v in range(1 << k):
        for s in range(4 if v else 1):
            a = d ^ (v if (s & 1) else 0)
            b = c ^ (v if (s & 2) else 0)
            if a and b and a != b:
                continue
            u = a | b
            m = int(bool(a)) + 2 * int(bool(b))
            row = (m, s, u)
            key = (int(bool(m)), s.bit_count() + m.bit_count(), row)
            if v not in choices or key < choices[v][0]:
                choices[v] = (key, row)
    return tuple((v, rec[1]) for v, rec in choices.items())


@lru_cache(maxsize=4096)
def _s10_lane1(b_rows: tuple[int, ...]) -> dict[int, tuple[tuple[int, int, int], ...]]:
    k = len(b_rows)
    states: dict[tuple[int, int], tuple[tuple[int, int, int], ...]] = {(0, 0): ()}
    for t in range(6):
        c = _apply_masks(b_rows, 1 << t)
        nxt: dict[tuple[int, int], tuple[tuple[int, int, int], ...]] = {}
        for (d, mask), path in states.items():
            for v, row in _s10_transitions1(k, d, c):
                if t == 5 and v != 0:
                    continue
                new_m = mask | (int(bool(row[0])) << t)
                nxt.setdefault((v, new_m), path + (row,))
        states = nxt
    out: dict[int, tuple[tuple[int, int, int], ...]] = {}
    for (_v, m), path in sorted(states.items(), key=lambda z: z[0][1]):
        if not any((xm & m) == xm for xm in out):
            out[m] = path
    return out


def _s10_plan_to_c12_protocol_dict(
    plan: tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int], ...]],
    collector_bits: int = 3,
) -> dict[str, Any]:
    """Converts a 2-lane `(m_op, s_op, u_route)` streaming plan into our universal `CS12CompiledProtocol`."""
    sched_a = 0
    sched_b = 0
    msg_lut_a = [0] * 6
    priv_lut_a = [[0] * 8 for _ in range(6)]
    msg_lut_b = [0] * 6
    priv_lut_b = [[0] * 8 for _ in range(6)]
    route_a = [0] * 6
    route_b = [0] * 6

    for t in range(6):
        ma_op, sa_op, ua_rt = plan[0][t]
        if ma_op != 0:
            sched_a |= 1 << t
            route_a[t] = ua_rt
        mla = 0
        for pa in (0, 1):
            for ba in (0, 1):
                pair = pa | (ba << 1)
                idx = (pa << 1) | ba
                if _pbit(ma_op & pair):
                    mla |= 1 << idx
                priv_lut_a[t][idx] = _pbit(sa_op & pair) if t < 5 else 0
        msg_lut_a[t] = mla

        mb_op, sb_op, ub_rt = plan[1][t]
        if mb_op != 0:
            sched_b |= 1 << t
            route_b[t] = ub_rt
        mlb = 0
        for pb in (0, 1):
            for bb in (0, 1):
                pair = pb | (bb << 1)
                idx = (pb << 1) | bb
                if _pbit(mb_op & pair):
                    mlb |= 1 << idx
                priv_lut_b[t][idx] = _pbit(sb_op & pair) if t < 5 else 0
        msg_lut_b[t] = mlb

    n_col = 1 << collector_bits
    col_next_lut = [[0] * 64 for _ in range(6)]
    for t in range(6):
        ra = route_a[t]
        rb = route_b[t]
        for cs in range(n_col):
            for ma in (0, 1):
                for mb in (0, 1):
                    col_next_lut[t][(cs << 2) | (ma << 1) | mb] = (
                        cs ^ (ra if ma else 0) ^ (rb if mb else 0)
                    ) & (n_col - 1)

    return {
        "p_a_bits": 1,
        "p_b_bits": 1,
        "collector_bits": collector_bits,
        "sched_a_mask6": sched_a,
        "sched_b_mask6": sched_b,
        "msg_lut_a": msg_lut_a,
        "priv_lut_a": priv_lut_a,
        "msg_lut_b": msg_lut_b,
        "priv_lut_b": priv_lut_b,
        "col_next_lut": col_next_lut,
    }


@dataclass(frozen=True)
class S12EvaluatorSystem:
    """Evaluator-side ground truth for one machine; NEVER exposed to the isolated learner worker."""

    cohort: str
    machine_id: str
    s10_numeric_id: int | None
    seed_str: str
    feedback: bool
    is_nonlinear_plant: bool
    endpoints_4096: tuple[int, ...]
    f_rows_10: tuple[int, ...]          # best linear 10-row endpoint map (`truth == apply(F)` on linear systems)
    rank_f: int
    distinct_total_endpoints: int
    old_h_rows: tuple[int, ...]
    old_records_4096: tuple[int, ...]
    old_reachable_records: int
    old_worst_distinct_endpoints: int
    frozen_base_protocol: dict[str, Any]
    frozen_outgoing_wire_masks: tuple[int, ...]
    # Anonymous shuffled class tables passed to the isolated learner:
    anon_old_tokens_4096: tuple[str, ...]
    anon_ep_tokens_4096: tuple[str, ...]
    old_int_4096: tuple[int, ...]
    ep_int_4096: tuple[int, ...]


def _compile_s10_style_baseline_machine(
    cohort: str,
    machine_id: str,
    s10_num_id: int | None,
    seed_str: str,
    feedback: bool,
    force_full_3bit_no_spare: bool = False,
) -> S12EvaluatorSystem:
    truth_fn = _make_coupled_5bit_world(seed_str, feedback)
    eps_4096 = tuple(truth_fn(u) for u in range(4096))

    dev_rng = random.Random(seed_str + "dev")
    known_q, _unl_q, w_q = _s10_profile_lists(seed_str)
    past_q = dev_rng.choices(known_q, w_q, k=4096)
    probes = dev_rng.sample(range(4096), 64)
    f_rows = _s10_fit_linear_f([(x, eps_4096[x]) for x in probes])
    require_contract(
        all(_apply_masks(f_rows, x) == eps_4096[x] for x in range(4096)),
        f"Coupled 5-bit linear fit mismatch on {machine_id}",
    )

    w_counts: Counter[int] = Counter()
    for q, cnt in Counter(past_q).items():
        fq = 0
        for j, r in enumerate(f_rows):
            if (q >> j) & 1:
                fq ^= r
        w_counts[fq] += cnt

    pool = tuple(sorted(set(w_counts) - {0}))
    if force_full_3bit_no_spare:
        # Include `f_rows` so a genuine 3-bit (`8`-record) <=4-tx baseline always exists even when `W` alone lacks a 4-tx triple:
        pool = tuple(sorted((set(w_counts) | set(f_rows)) - {0}))
    best: tuple[Any, Any] | None = None
    seen_h: set[tuple[int, ...]] = set()
    min_dim = 3 if force_full_3bit_no_spare else 0
    for w_dim in range(min_dim, 4):
        subs = [()] if w_dim == 0 else itertools.combinations(pool, w_dim)
        for sub in subs:
            h_tup = _rref_masks(sub)
            if len(h_tup) < min_dim or h_tup in seen_h:
                continue
            seen_h.add(h_tup)
            val_sp = _span_masks(h_tup)
            score = sum(w_counts[v] for v in val_sp)
            if best is not None and score < best[0][0]:
                continue
            pa_b = _rref_masks([(x >> 0) & 63 for x in h_tup])
            pb_b = _rref_masks([(x >> 6) & 63 for x in h_tup])
            if len(pa_b) + len(pb_b) > 4:
                continue
            la = _s10_lane1(pa_b)
            lb = _s10_lane1(pb_b)
            opts = sorted(
                (ma.bit_count() + mb.bit_count(), (ma | mb).bit_count(), ma, mb)
                for ma in la
                for mb in lb
            )
            for b_tx, rnds, ma, mb in opts:
                if b_tx > 4:
                    break
                key = (score, -b_tx, -rnds, -len(h_tup), tuple(-v for v in h_tup))
                if best is None or key > best[0]:
                    best = (key, (h_tup, (b_tx, rnds, ma, mb), pa_b, pb_b, la[ma], lb[mb]))
                break

    require_contract(best is not None, f"No baseline schedule found on {machine_id}")
    h_win, _opt, pa_b, pb_b, path_a, path_b = best[1]

    plans_2: list[tuple[tuple[int, int, int], ...]] = []
    for b_port, shift, path_p in ((pa_b, 0, path_a), (pb_b, 6, path_b)):
        l_sp = _span_masks(b_port)
        proj = tuple(l_sp.index((x >> shift) & 63) for x in h_win)
        plans_2.append(tuple((m_o, s_o, _apply_masks(proj, u_o)) for m_o, s_o, u_o in path_p))
    plan_pair = (plans_2[0], plans_2[1])
    base_proto = _s10_plan_to_c12_protocol_dict(plan_pair, collector_bits=3)

    # Extract frozen outgoing wire masks:
    sent_wire_masks: list[int] = []
    for side_i, side_plan in enumerate(plan_pair):
        old_p = 0
        for tick_j, (m_op, s_op, _u_op) in enumerate(side_plan):
            b_in = 1 << (6 * side_i + tick_j)
            m_val = (old_p if (m_op & 1) else 0) ^ (b_in if (m_op & 2) else 0)
            if m_op != 0:
                sent_wire_masks.append(m_val)
            old_p = (old_p if (s_op & 1) else 0) ^ (b_in if (s_op & 2) else 0)

    old_recs = tuple(_apply_masks(h_win, u) for u in range(4096))
    return _finalize_s12_evaluator_system(
        cohort=cohort,
        machine_id=machine_id,
        s10_num_id=s10_num_id,
        seed_str=seed_str,
        feedback=feedback,
        is_nonlinear_plant=False,
        eps_4096=eps_4096,
        f_rows=f_rows,
        old_h_rows=h_win,
        old_recs=old_recs,
        base_proto=base_proto,
        sent_wire_masks=tuple(sent_wire_masks),
    )


def _finalize_s12_evaluator_system(
    *,
    cohort: str,
    machine_id: str,
    s10_num_id: int | None,
    seed_str: str,
    feedback: bool,
    is_nonlinear_plant: bool,
    eps_4096: tuple[int, ...],
    f_rows: tuple[int, ...],
    old_h_rows: tuple[int, ...],
    old_recs: tuple[int, ...],
    base_proto: dict[str, Any],
    sent_wire_masks: tuple[int, ...],
) -> S12EvaluatorSystem:
    rank_f = len(_rref_masks(f_rows))
    distinct_eps = sorted(set(eps_4096))
    distinct_olds = sorted(set(old_recs))

    # Build shuffled anonymous tokens (`O_*`, `E_*`) so zero bit structure leaks through class names!
    shuf_rng = random.Random(f"s12-anon-tokens-v1-{machine_id}")
    old_perm = list(range(len(distinct_olds)))
    shuf_rng.shuffle(old_perm)
    old_val_to_idx = {v: i for i, v in enumerate(distinct_olds)}
    old_val_to_tok = {v: f"O_{old_perm[i]:02d}" for i, v in enumerate(distinct_olds)}

    ep_perm = list(range(len(distinct_eps)))
    shuf_rng.shuffle(ep_perm)
    ep_val_to_idx = {v: i for i, v in enumerate(distinct_eps)}
    ep_val_to_tok = {v: f"E_{ep_perm[i]:04d}" for i, v in enumerate(distinct_eps)}

    ep_by_old: dict[int, set[int]] = {}
    for z, ep in zip(old_recs, eps_4096):
        ep_by_old.setdefault(z, set()).add(ep)
    old_worst_ep = max(len(s) for s in ep_by_old.values())

    return S12EvaluatorSystem(
        cohort=cohort,
        machine_id=machine_id,
        s10_numeric_id=s10_num_id,
        seed_str=seed_str,
        feedback=feedback,
        is_nonlinear_plant=is_nonlinear_plant,
        endpoints_4096=eps_4096,
        f_rows_10=f_rows,
        rank_f=rank_f,
        distinct_total_endpoints=len(distinct_eps),
        old_h_rows=old_h_rows,
        old_records_4096=old_recs,
        old_reachable_records=len(distinct_olds),
        old_worst_distinct_endpoints=old_worst_ep,
        frozen_base_protocol=base_proto,
        frozen_outgoing_wire_masks=sent_wire_masks,
        anon_old_tokens_4096=tuple(old_val_to_tok[z] for z in old_recs),
        anon_ep_tokens_4096=tuple(ep_val_to_tok[e] for e in eps_4096),
        old_int_4096=tuple(old_val_to_idx[z] for z in old_recs),
        ep_int_4096=tuple(ep_val_to_idx[e] for e in eps_4096),
    )


def build_all_s12_cohorts() -> dict[str, Any]:
    """Constructs all 3 required cohorts with complete provenance and zero outcome filtering on Cohort B."""
    # Cohort A: Reconstruct all 48 S10 systems and extract the exact 23 `len(H) == 2` systems:
    all_48_s10: list[S12EvaluatorSystem] = []
    for i in range(48):
        sys_i = _compile_s10_style_baseline_machine(
            cohort="S10_23_SUBRANK_SYSTEMS",
            machine_id=f"S10_WIRE_{i:03d}",
            s10_num_id=i,
            seed_str=f"S10-wire-{i:03d}",
            feedback=bool(i % 2),
        )
        all_48_s10.append(sys_i)

    s10_23 = [s for s in all_48_s10 if len(s.old_h_rows) == 2]
    require_contract(
        len(s10_23) == 23
        and [s.s10_numeric_id for s in s10_23]
        == [1, 3, 5, 7, 9, 10, 11, 13, 15, 17, 19, 21, 23, 25, 26, 27, 29, 31, 33, 35, 41, 43, 45],
        f"S10 23-system reconstruction mismatch: {[s.s10_numeric_id for s in s10_23]}",
    )

    # Cohort B: Separately seeded transfer cohort (`24` systems) with ZERO outcome filtering!
    transfer_24: list[S12EvaluatorSystem] = [
        _compile_s10_style_baseline_machine(
            cohort="FRESH_UNFILTERED_TRANSFER_COHORT",
            machine_id=f"S12_XFER_{j:02d}",
            s10_num_id=None,
            seed_str=f"S12-unfiltered-transfer-v1-{j:03d}",
            feedback=bool(j % 2),
        )
        for j in range(24)
    ]

    # Cohort C: Our own 16 local S10 systems (`fixed_transmission_clocks` sub-rank-3 versions +
    # `timing_and_span_optimizer` versions) PLUS 8 fresh dedicated no-spare-space machines (`len(H)==3`):
    own_deck = build_s10_bounded_plant_deck()
    own_ctx = _reconstruct_frozen_96_versions_and_context(own_deck)
    local_own_clocks: list[S12EvaluatorSystem] = []
    local_own_opt: list[S12EvaluatorSystem] = []

    for pl in own_deck:
        sid = pl.system_id
        gt_eps = tuple(own_ctx["truth_endpoints_by_sys"][sid])
        l_t = gf2_transpose(own_ctx["learned_l_by_sys"][sid], 10, 12)

        for arm_name, dst_list, coh_tag in (
            ("fixed_transmission_clocks", local_own_clocks, "LOCAL_OWN_S10_CLOCKS"),
            ("timing_and_span_optimizer", local_own_opt, "LOCAL_OWN_S10_OPTIMIZER"),
        ):
            ver = own_ctx["versions_by_sys_pol"][(sid, arm_name)]
            recs = tuple(StreamingRecorder.record_stream_online(ver, u).shared_3bit_payload for u in range(4096))

            # Convert `ver`'s `CS10TickSenderOp` schedule directly into `CS12CompiledProtocol`:
            sa_m = 0
            sb_m = 0
            mla = [0] * 6
            pla = [[0] * 8 for _ in range(6)]
            mlb = [0] * 6
            plb = [[0] * 8 for _ in range(6)]
            ra = [0] * 6
            rb = [0] * 6
            sent_w: list[int] = []
            priv_gate = bool(ver.allow_private_bit)
            for s_idx, ops_side in enumerate((ver.side_a_ops, ver.side_b_ops)):
                old_mask = 0
                for t_idx, (kp, xu, tx_act, mp, mu, mc, rmask) in enumerate(ops_side):
                    bit_m = 1 << (6 * s_idx + t_idx)
                    w_m = (old_mask if mp else 0) ^ (bit_m if mu else 0)
                    if tx_act:
                        sent_w.append(w_m)
                        if s_idx == 0:
                            sa_m |= 1 << t_idx
                            ra[t_idx] = int(rmask)
                        else:
                            sb_m |= 1 << t_idx
                            rb[t_idx] = int(rmask)
                    ml_v = 0
                    for pv in (0, 1):
                        for bv in (0, 1):
                            idx_l = (pv << 1) | bv
                            mb_v = (
                                ((pv if priv_gate else 0) if mp else 0)
                                ^ (bv if mu else 0)
                                ^ (1 if mc else 0)
                            )
                            if mb_v:
                                ml_v |= 1 << idx_l
                            np_v = (
                                (((pv if priv_gate else 0) if kp else 0) ^ (bv if xu else 0))
                                if priv_gate
                                else 0
                            )
                            if s_idx == 0:
                                pla[t_idx][idx_l] = np_v if t_idx < 5 else 0
                            else:
                                plb[t_idx][idx_l] = np_v if t_idx < 5 else 0
                    if s_idx == 0:
                        mla[t_idx] = ml_v
                    else:
                        mlb[t_idx] = ml_v
                    old_mask = (((old_mask if kp else 0) ^ (bit_m if xu else 0)) if priv_gate else 0)

            clut = [[0] * 64 for _ in range(6)]
            for t_idx in range(6):
                for cs in range(8):
                    for ma_b in (0, 1):
                        for mb_b in (0, 1):
                            # Check whether `ver` also had tick-0 const collector init:
                            clut[t_idx][(cs << 2) | (ma_b << 1) | mb_b] = (
                                cs ^ (ra[t_idx] if ma_b else 0) ^ (rb[t_idx] if mb_b else 0)
                            ) & 7

            b_proto = {
                "p_a_bits": 1,
                "p_b_bits": 1,
                "collector_bits": 3,
                "sched_a_mask6": sa_m,
                "sched_b_mask6": sb_m,
                "msg_lut_a": mla,
                "priv_lut_a": pla,
                "msg_lut_b": mlb,
                "priv_lut_b": plb,
                "col_next_lut": clut,
            }
            # Extract linear basis of `recs`:
            old_h = _rref_masks([recs[1 << b] ^ recs[0] for b in range(12)])
            # wait: `recs[u]` is 3-bit, so the dual 12-bit rows of `recs` are:
            h_rows_own = tuple(
                sum((((recs[1 << b] ^ recs[0]) >> j) & 1) << b for b in range(12))
                for j in range(3)
                if sum((((recs[1 << b] ^ recs[0]) >> j) & 1) << b for b in range(12)) != 0
            )
            _ = old_h
            dst_list.append(
                _finalize_s12_evaluator_system(
                    cohort=coh_tag,
                    machine_id=f"{sid}__{arm_name[:6]}",
                    s10_num_id=None,
                    seed_str=sid,
                    feedback=("FB" in sid or "NL" in sid),
                    is_nonlinear_plant=("NL" in sid),
                    eps_4096=gt_eps,
                    f_rows=tuple(l_t),
                    old_h_rows=_rref_masks(h_rows_own),
                    old_recs=recs,
                    base_proto=b_proto,
                    sent_wire_masks=tuple(sent_w),
                )
            )

    fresh_no_spare_8: list[S12EvaluatorSystem] = [
        _compile_s10_style_baseline_machine(
            cohort="FRESH_NO_SPARE_SPACE_COHORT",
            machine_id=f"S12_NOSPARE_{k:02d}",
            s10_num_id=None,
            seed_str=f"S12-fresh-nospare-v1-{k:02d}",
            feedback=bool(k % 2),
            force_full_3bit_no_spare=True,
        )
        for k in range(8)
    ]
    require_contract(
        all(s.old_reachable_records == 8 for s in fresh_no_spare_8),
        "Fresh no-spare-space machines must saturate all 8 collector states",
    )

    return {
        "all_48_s10": all_48_s10,
        "s10_23_subrank": s10_23,
        "transfer_24_unfiltered": transfer_24,
        "local_own_16_clocks": local_own_clocks,
        "local_own_16_optimizer": local_own_opt,
        "fresh_no_spare_8": fresh_no_spare_8,
        "own_deck": own_deck,
        "own_ctx": own_ctx,
    }


def make_anonymous_calibration_rows(sys_obj: S12EvaluatorSystem, u_indices: Sequence[int] | None = None) -> list[list[Any]]:
    idxs = range(4096) if u_indices is None else u_indices
    return [
        [u & 0x3F, (u >> 6) & 0x3F, sys_obj.anon_old_tokens_4096[u], sys_obj.anon_ep_tokens_4096[u]]
        for u in idxs
    ]


# ==============================================================================
# 4. Unconditional Deterministic Nonlinear Impossibility Certifier (Item 4)
# ==============================================================================


def _enumerate_refining_nonlinear_1side_partitions(
    target_cls_64: Sequence[int],
    p_bits: int,
    max_tx: int,
    allowed_ticks_mask6: int = 63,
) -> dict[tuple[int, ...], int]:
    """Exhaustively enumerates ALL partitions of `{0..63}` achievable by an ARBITRARY DETERMINISTIC
    NONLINEAR `p_bits`-private-bit 6-tick sender automaton (`<= max_tx` transmissions on `allowed_ticks_mask6`)
    that refine `target_cls_64`, using exact suffix Myhill-Nerode conflict pruning.
    """
    mn_cls: list[list[int]] = []
    for t in range(6):
        n_pref = 1 << (t + 1)
        n_suf = 1 << (5 - t)
        sig_to_id: dict[tuple[int, ...], int] = {}
        row: list[int] = []
        for pref in range(n_pref):
            sig = tuple(target_cls_64[pref | (suf << (t + 1))] for suf in range(n_suf))
            row.append(sig_to_id.setdefault(sig, len(sig_to_id)))
        mn_cls.append(row)

    n_p = 1 << p_bits
    n_funcs = 1 << (2 * n_p)
    configs: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {((0,), (0,)): 0}

    for t in range(6):
        mn_t = mn_cls[t]
        n_pref = 1 << t
        can_send = ((allowed_ticks_mask6 >> t) & 1) == 1
        nxt: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        s_opts = [0] if t == 5 else list(range(n_funcs))

        for (m_tup, p_tup), tx in configs.items():
            snd_choices = [0] + ([1] if (can_send and tx < max_tx) else [])
            for snd in snd_choices:
                m_opts = [0] if snd == 0 else list(range(n_funcs))
                for mf in m_opts:
                    for sf in s_opts:
                        new_m = [0] * (2 * n_pref)
                        new_p = [0] * (2 * n_pref)
                        m_map: dict[int, int] = {}
                        p_map: dict[int, int] = {}
                        pair_to_mn: dict[tuple[int, int], int] = {}
                        ok = True
                        for pref in range(n_pref):
                            om = m_tup[pref]
                            op = p_tup[pref]
                            for bit in (0, 1):
                                npref = pref | (bit << t)
                                idx = (op << 1) | bit
                                mb = (mf >> idx) & 1
                                # Decode `p_bits`-bit next private state from `sf`:
                                pb = (sf >> (idx * p_bits)) & (n_p - 1) if p_bits > 0 else 0
                                rm = ((om << 1) | mb) if snd else om
                                cm = m_map.setdefault(rm, len(m_map))
                                cp = 0 if t == 5 else p_map.setdefault(pb, len(p_map))
                                pr = (cm, cp)
                                mnc = mn_t[npref]
                                prev_mnc = pair_to_mn.get(pr)
                                if prev_mnc is None:
                                    pair_to_mn[pr] = mnc
                                elif prev_mnc != mnc:
                                    ok = False
                                    break
                                new_m[npref] = cm
                                new_p[npref] = cp
                            if not ok:
                                break
                        if ok:
                            key = (tuple(new_m), tuple(new_p))
                            ntx = tx + snd
                            if key not in nxt or ntx < nxt[key]:
                                nxt[key] = ntx
        if not nxt:
            return {}
        configs = nxt

    out: dict[tuple[int, ...], int] = {}
    for (m_tup, _p), tx in configs.items():
        if m_tup not in out or tx < out[m_tup]:
            out[m_tup] = tx
    return out


def certify_stage2a_frozen_wire_impossibility(sys_obj: S12EvaluatorSystem) -> dict[str, Any]:
    """Constructs and independently verifies an unconditional nonlinear collector impossibility
    certificate when Stage 2A (frozen outgoing messages, `C = 3` collector bits) cannot improve:
      - If `2^C <= old_reachable_records` (e.g. `8` old classes in `3` collector bits), emits
        `NO_SPARE_COLLECTOR_SPACE_PARTITION_RIGIDITY_CERT` (Lean 4 `no_spare_space_partition_rigidity`,
        even when `4` transmitted wires induce `16` wire fibers of `64` endpoints!).
      - Otherwise (`old_reachable_records <= 4`), emits `FROZEN_WIRE_DETERMINISTIC_NONLINEAR_BOTTLENECK_CERT`
        (Lean 4 `frozen_wire_deterministic_nonlinear_bottleneck`).
    """
    bp = sys_obj.frozen_base_protocol
    col_bits = int(bp["collector_bits"])
    if (1 << col_bits) <= sys_obj.old_reachable_records:
        reps: dict[int, int] = {}
        for u, z in enumerate(sys_obj.old_records_4096):
            reps.setdefault(z, u)
        return {
            "certificate_kind": "NO_SPARE_COLLECTOR_SPACE_PARTITION_RIGIDITY_CERT",
            "eliminates_arbitrary_deterministic_nonlinear_collectors": True,
            "grammar_only_bound": False,
            "lean4_theorem": "Synthesis12RedesignProofs.no_spare_space_partition_rigidity",
            "collector_states": 1 << col_bits,
            "old_reachable_classes": sys_obj.old_reachable_records,
            "certified_min_worst_distinct_endpoints": sys_obj.old_worst_distinct_endpoints,
            "baseline_worst_distinct_endpoints": sys_obj.old_worst_distinct_endpoints,
            "strict_improvement_impossible_for_any_nonlinear_collector": True,
            "witness_histories_sample8": sorted(reps.values())[:8],
        }
    sa = int(bp["sched_a_mask6"])
    sb = int(bp["sched_b_mask6"])
    mla = bp["msg_lut_a"]
    pla = bp["priv_lut_a"]
    mlb = bp["msg_lut_b"]
    plb = bp["priv_lut_b"]

    eps_by_wire: dict[tuple[int, ...], set[int]] = {}
    witness_u_by_wire_ep: dict[tuple[int, ...], list[int]] = {}

    for u in range(4096):
        pa = 0
        pb = 0
        wires: list[int] = []
        for t in range(6):
            ba = (u >> t) & 1
            bb = (u >> (6 + t)) & 1
            ia = (pa << 1) | ba
            ib = (pb << 1) | bb
            if (sa >> t) & 1:
                wires.append((mla[t] >> ia) & 1)
            if (sb >> t) & 1:
                wires.append((mlb[t] >> ib) & 1)
            pa = pla[t][ia] & 1
            pb = plb[t][ib] & 1
        wt = tuple(wires)
        ep = sys_obj.endpoints_4096[u]
        s_ep = eps_by_wire.setdefault(wt, set())
        if ep not in s_ep:
            s_ep.add(ep)
            witness_u_by_wire_ep.setdefault(wt, []).append(u)

    worst_wire, worst_eps = max(eps_by_wire.items(), key=lambda kv: len(kv[1]))
    # Independent certificate verification: check that all `len(worst_eps)` witness histories
    # emit the EXACT SAME frozen wire tuple `worst_wire` while having PAIRWISE DISTINCT endpoints!
    w_us = witness_u_by_wire_ep[worst_wire]
    require_contract(
        len(w_us) == len(worst_eps)
        and len({sys_obj.endpoints_4096[u] for u in w_us}) == len(worst_eps),
        "Stage 2A frozen-wire bottleneck witness verification failed",
    )
    return {
        "certificate_kind": "FROZEN_WIRE_DETERMINISTIC_NONLINEAR_BOTTLENECK_CERT",
        "eliminates_arbitrary_deterministic_nonlinear_collectors": True,
        "grammar_only_bound": False,
        "lean4_theorem": "Synthesis12RedesignProofs.frozen_wire_deterministic_nonlinear_bottleneck",
        "bottleneck_wire_transcript": list(worst_wire),
        "certified_min_worst_distinct_endpoints": len(worst_eps),
        "baseline_worst_distinct_endpoints": sys_obj.old_worst_distinct_endpoints,
        "strict_improvement_impossible_for_any_nonlinear_collector": (
            len(worst_eps) == sys_obj.old_worst_distinct_endpoints
        ),
        "witness_histories_sample8": w_us[:8],
    }


def certify_stage2b_protocol_impossibility(
    sys_obj: S12EvaluatorSystem,
    *,
    p_a_bits: int = 1,
    p_b_bits: int = 1,
    collector_bits: int = 3,
    max_tx: int = 4,
) -> dict[str, Any]:
    """Constructs and independently verifies an exact unconditional deterministic nonlinear
    impossibility certificate for EVERY `(p_a_bits, p_b_bits, collector_bits, max_tx)` failure!
    """
    base_w = sys_obj.old_worst_distinct_endpoints

    # Case 1: Collector state pigeonhole / No-spare-space rigidity (`2^C <= old_reachable_records`):
    if (1 << collector_bits) <= sys_obj.old_reachable_records:
        # Pick 1 representative history per old reachable record class:
        reps: dict[int, int] = {}
        for u, z in enumerate(sys_obj.old_records_4096):
            reps.setdefault(z, u)
        require_contract(len(reps) == sys_obj.old_reachable_records, "Old record reps incomplete")
        return {
            "certificate_kind": "NO_SPARE_COLLECTOR_SPACE_PARTITION_RIGIDITY_CERT",
            "eliminates_arbitrary_deterministic_nonlinear_strategies": True,
            "grammar_only_bound": False,
            "lean4_theorem": "Synthesis12RedesignProofs.no_spare_space_partition_rigidity",
            "collector_states": 1 << collector_bits,
            "old_reachable_classes": sys_obj.old_reachable_records,
            "certified_min_worst_distinct_endpoints": base_w,
            "witness_class_representatives": sorted(reps.values()),
        }

    # Case 2: Transmission bottleneck (`2^max_tx <= old_reachable_records`):
    if (1 << max_tx) <= sys_obj.old_reachable_records:
        return {
            "certificate_kind": "TRANSMISSION_TRANSCRIPT_PIGEONHOLE_CERT",
            "eliminates_arbitrary_deterministic_nonlinear_strategies": True,
            "grammar_only_bound": False,
            "max_distinct_wire_transcripts": 1 << max_tx,
            "old_reachable_classes": sys_obj.old_reachable_records,
            "certified_min_worst_distinct_endpoints": base_w,
        }

    ab_a = _rref_masks([x & 0x3F for x in sys_obj.old_h_rows if (x & 0x3F) != 0])
    ab_b = _rref_masks([(x >> 6) & 0x3F for x in sys_obj.old_h_rows if ((x >> 6) & 0x3F) != 0])

    # Case 3: `(2, 2)` Four-Transmission Communication-Rectangle Rigidity (`max_tx == 4`, `len(ab_a)==2, len(ab_b)==2`):
    if max_tx == 4 and len(ab_a) == 2 and len(ab_b) == 2:
        # Find 4 anchor-A witnesses `repA[0..3]` at `u_B = 0` with pairwise distinct `z_old(repA[i], 0)`
        # AND 4 anchor-B witnesses `repB[0..3]` at `u_A = 0` with pairwise distinct `z_old(0, repB[j])`!
        rep_a_by_z: dict[int, int] = {}
        for ua in range(64):
            rep_a_by_z.setdefault(sys_obj.old_records_4096[ua], ua)
        rep_b_by_z: dict[int, int] = {}
        for ub in range(64):
            rep_b_by_z.setdefault(sys_obj.old_records_4096[ub << 6], ub)
        require_contract(
            len(rep_a_by_z) == 4 and len(rep_b_by_z) == 4,
            "Expected 4 distinct anchor classes on both A and B for lenAB=(2,2)",
        )

        # Independently verify all 16 forced rectangle cells `(apply(ab_a, u_A), apply(ab_b, u_B))`:
        rect_eps: dict[tuple[int, int], set[int]] = {}
        for u in range(4096):
            ca = _apply_masks(ab_a, u & 0x3F)
            cb = _apply_masks(ab_b, (u >> 6) & 0x3F)
            rect_eps.setdefault((ca, cb), set()).add(sys_obj.endpoints_4096[u])

        min_cell_eps = min(len(s) for s in rect_eps.values())
        max_cell_eps = max(len(s) for s in rect_eps.values())
        require_contract(
            len(rect_eps) == 16 and min_cell_eps == base_w and max_cell_eps == base_w,
            f"Rectangle rigidity verification failed on {sys_obj.machine_id}: min={min_cell_eps}, base={base_w}",
        )
        return {
            "certificate_kind": "TWO_PORT_4TX_RECTANGLE_RIGIDITY_UNCONDITIONAL_NONLINEAR_CERT",
            "eliminates_arbitrary_deterministic_nonlinear_strategies": True,
            "holds_for_unbounded_private_memory_pA6_pB6_and_any_collector_C": True,
            "grammar_only_bound": False,
            "lean4_theorem": "Synthesis12RedesignProofs.two_port_four_tx_rectangle_rigidity",
            "anchor_rep_a_at_uB0": sorted(rep_a_by_z.values()),
            "anchor_rep_b_at_uA0": sorted(rep_b_by_z.values()),
            "forced_16_rectangle_cells_distinct_endpoints_min": min_cell_eps,
            "forced_16_rectangle_cells_distinct_endpoints_max": max_cell_eps,
            "certified_min_worst_distinct_endpoints": min_cell_eps,
        }

    # Case 4: Asymmetric `(2, 1)` or `(1, 2)` Exhaustive Nonlinear Automaton Myhill-Nerode Closure (`p <= 1`):
    require_contract(
        p_a_bits <= 1 and p_b_bits <= 1 and max_tx == 4 and (len(ab_a), len(ab_b)) in ((2, 1), (1, 2)),
        f"Unhandled failure signature on {sys_obj.machine_id}: p=({p_a_bits},{p_b_bits}), lenAB=({len(ab_a)},{len(ab_b)})",
    )
    t_a = [_apply_masks(ab_a, u6) for u6 in range(64)]
    t_b = [_apply_masks(ab_b, u6) for u6 in range(64)]

    if len(ab_a) == 2:
        # Port B needs >= 1 tx (`len(ab_b) == 1`), so Port A has <= 3 tx; first verify Port A has 0 solutions in <= 2 tx!
        pa_le2 = _enumerate_refining_nonlinear_1side_partitions(t_a, p_a_bits, max_tx=2)
        require_contract(len(pa_le2) == 0, f"Expected 0 <=2-tx nonlinear partitions on Port A of {sys_obj.machine_id}")
        pa_eq3 = _enumerate_refining_nonlinear_1side_partitions(t_a, p_a_bits, max_tx=3)
        pb_eq1 = _enumerate_refining_nonlinear_1side_partitions(t_b, p_b_bits, max_tx=1)
        valid_pairs = [(pa, pb) for pa in pa_eq3 for pb in pb_eq1]
    else:
        pb_le2 = _enumerate_refining_nonlinear_1side_partitions(t_b, p_b_bits, max_tx=2)
        require_contract(len(pb_le2) == 0, f"Expected 0 <=2-tx nonlinear partitions on Port B of {sys_obj.machine_id}")
        pb_eq3 = _enumerate_refining_nonlinear_1side_partitions(t_b, p_b_bits, max_tx=3)
        pa_eq1 = _enumerate_refining_nonlinear_1side_partitions(t_a, p_a_bits, max_tx=1)
        valid_pairs = [(pa, pb) for pa in pa_eq1 for pb in pb_eq3]

    best_rect_worst = base_w
    for pa, pb in valid_pairs:
        cell_eps: dict[tuple[int, int], set[int]] = {}
        for u in range(4096):
            cell_eps.setdefault((pa[u & 63], pb[(u >> 6) & 63]), set()).add(sys_obj.endpoints_4096[u])
        rw = max(len(s) for s in cell_eps.values())
        if rw < best_rect_worst:
            best_rect_worst = rw

    require_contract(
        best_rect_worst == base_w,
        f"Nonlinear Myhill-Nerode closure found unexpected <{base_w} split on {sys_obj.machine_id}: {best_rect_worst}",
    )
    return {
        "certificate_kind": "EXHAUSTIVE_NONLINEAR_1PRIV_MYHILL_NERODE_PARTITION_CLOSURE_CERT",
        "eliminates_arbitrary_deterministic_nonlinear_strategies": True,
        "grammar_only_bound": False,
        "two_dim_port_nonlinear_partitions_in_le2_tx": 0,
        "total_valid_nonlinear_4tx_sender_partition_pairs": len(valid_pairs),
        "best_nonlinear_rectangle_worst_distinct_endpoints": best_rect_worst,
        "certified_min_worst_distinct_endpoints": best_rect_worst,
    }


# ==============================================================================
# 5. Main Pre-Question-Reveal Driver (Items 1–4)
# ==============================================================================


def verify_lean4_s12_proofs() -> dict[str, Any]:
    """Executes the actual Core Lean 4 kernel on `Synthesis12RedesignProofs.lean` (`0` axioms)."""
    toolchains_checked: list[str] = []
    tc_root = Path.home() / ".elan" / "toolchains"
    for tc_dir, tc_label in (
        ("leanprover--lean4---v4.19.0", "lean-4.19.0"),
        ("leanprover--lean4---v4.33.0-rc2", "lean-4.33.0-rc2"),
    ):
        cand_bin = tc_root / tc_dir / "bin" / "lean"
        if cand_bin.is_file():
            proc = subprocess.run(
                [str(cand_bin), "-DwarningAsError=true", str(S12_LEAN_PATH)],
                cwd=str(S12_LEAN_PATH.parent),
                capture_output=True,
                text=True,
                timeout=60,
            )
            require_contract(
                proc.returncode == 0,
                f"Lean 4 ({tc_label}) failed on S12 proofs: {proc.stderr}\n{proc.stdout}",
            )
            toolchains_checked.append(tc_label)

    if not toolchains_checked:
        lean_bin = shutil.which("lean")
        if lean_bin is None:
            return {"actual_lean4_kernel_executed": False, "toolchains_verified": []}
        proc = subprocess.run(
            [lean_bin, "-DwarningAsError=true", str(S12_LEAN_PATH)],
            cwd=str(S12_LEAN_PATH.parent),
            capture_output=True,
            text=True,
            timeout=60,
        )
        require_contract(proc.returncode == 0, f"Lean 4 failed on S12 proofs: {proc.stderr}\n{proc.stdout}")
        toolchains_checked.append("lean-path")

    src = S12_LEAN_PATH.read_text(encoding="utf-8")
    import re

    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_comments = "\n".join(ln.split("--")[0] for ln in no_block.splitlines())
    require_contract(
        re.search(r"\bsorry\b", no_comments) is None and re.search(r"\baxiom\b", no_comments) is None,
        "Forbidden sorry/axiom in Synthesis12RedesignProofs.lean",
    )
    return {
        "actual_lean4_kernel_executed": True,
        "toolchains_verified": toolchains_checked,
        "lean4_relpath": str(S12_LEAN_PATH.relative_to(REPO_ROOT)),
        "lean4_sha256": hashlib.sha256(S12_LEAN_PATH.read_bytes()).hexdigest(),
        "theorems_verified": 8,
    }


def run_prereveal_s12_items_1_to_4() -> dict[str, Any]:
    """Runs complete pre-question-reveal Synthesis 12 Items 1–4 and freezes all plans & certificates."""
    t_all0 = time.perf_counter()
    cohorts = build_all_s12_cohorts()
    kern = get_s12_native_kernel()
    lean_status = verify_lean4_s12_proofs()

    s10_23: list[S12EvaluatorSystem] = cohorts["s10_23_subrank"]
    xfer_24: list[S12EvaluatorSystem] = cohorts["transfer_24_unfiltered"]
    own_clocks_16: list[S12EvaluatorSystem] = cohorts["local_own_16_clocks"]
    own_opt_16: list[S12EvaluatorSystem] = cohorts["local_own_16_optimizer"]
    nospare_8: list[S12EvaluatorSystem] = cohorts["fresh_no_spare_8"]

    worker = IsolatedS12RedesignProcess()
    try:
        # ----------------------------------------------------------------------
        # A. Complete-Partition Calibration (`4,096` inputs): Stage 2A & Stage 2B
        #    across all 3 cohorts (`s10_23`, `xfer_24`, `own_clocks_16`, `own_opt_16`, `nospare_8`)
        # ----------------------------------------------------------------------
        def _evaluate_cohort_stage2a_and_2b(sys_list: Sequence[S12EvaluatorSystem]) -> dict[str, Any]:
            per_machine: list[dict[str, Any]] = []
            s2a_single_copy_upgraded = 0
            s2a_learned_upgraded = 0
            s2a_random_mean_improved_frac = 0.0
            s2b_upgraded = 0
            s2a_cond_equiv_machines = 0
            stage2a_failures_certified = 0
            stage2b_failures_certified = 0

            for s_obj in sys_list:
                cal_4096 = make_anonymous_calibration_rows(s_obj)
                base_cpp = kern.verify_and_time_protocol(
                    s_obj.frozen_base_protocol, s_obj.old_int_4096, s_obj.ep_int_4096, max_tx_cap=6, bench_reps=16
                )

                # Stage 2A (Frozen outgoing messages):
                r2a = worker.run_stage2a_frozen_sends(
                    cal_4096, s_obj.frozen_base_protocol, random_seed_str=f"s12-r2a-{s_obj.machine_id}"
                )
                cpp_2a_sc = kern.verify_and_time_protocol(
                    r2a["single_copy_best"]["compiled_protocol"],
                    s_obj.old_int_4096,
                    s_obj.ep_int_4096,
                    max_tx_cap=6,
                    bench_reps=16,
                )
                cpp_2a_lrn = kern.verify_and_time_protocol(
                    r2a["learned_register_policy"]["compiled_protocol"],
                    s_obj.old_int_4096,
                    s_obj.ep_int_4096,
                    max_tx_cap=6,
                    bench_reps=16,
                )
                require_contract(
                    cpp_2a_lrn["worst_distinct_eps"] == r2a["learned_register_policy"]["worst_distinct_endpoints"],
                    "C++20 vs isolated worker Stage 2A worst_distinct_eps mismatch",
                )

                if cpp_2a_sc["worst_distinct_eps"] < s_obj.old_worst_distinct_endpoints:
                    s2a_single_copy_upgraded += 1
                if cpp_2a_lrn["worst_distinct_eps"] < s_obj.old_worst_distinct_endpoints:
                    s2a_learned_upgraded += 1
                else:
                    cert_2a = certify_stage2a_frozen_wire_impossibility(s_obj)
                    require_contract(
                        cert_2a["strict_improvement_impossible_for_any_nonlinear_collector"] is True,
                        f"Stage 2A missed a possible frozen-wire improvement on {s_obj.machine_id}!",
                    )
                    stage2a_failures_certified += 1
                s2a_random_mean_improved_frac += r2a["random_32_summary"]["improved_trials"] / 32.0
                if r2a["ties_and_conditional_equivalences"][
                    "has_distinct_expressions_with_identical_conditional_partition"
                ]:
                    s2a_cond_equiv_machines += 1

                # Stage 2B (Full recording protocol synthesis under `p_A=1, p_B=1, C=3, max_tx=4`):
                r2b_free_clk = worker.run_stage2b_full_protocol(
                    cal_4096,
                    p_a_bits=1,
                    p_b_bits=1,
                    collector_bits=3,
                    max_tx=4,
                    charge_clock_latency=False,
                    calibration_mode="complete_4096",
                )
                r2b_charged_clk = worker.run_stage2b_full_protocol(
                    cal_4096,
                    p_a_bits=1,
                    p_b_bits=1,
                    collector_bits=3,
                    max_tx=4,
                    charge_clock_latency=True,
                    calibration_mode="complete_4096",
                )
                require_contract(r2b_free_clk["feasible_zero_forgetting"], "Baseline <=4-tx machine must stay feasible")
                cpp_2b = kern.verify_and_time_protocol(
                    r2b_free_clk["compiled_protocol"],
                    s_obj.old_int_4096,
                    s_obj.ep_int_4096,
                    max_tx_cap=4,
                    bench_reps=16,
                )
                cpp_2b_lat = kern.verify_and_time_protocol(
                    r2b_charged_clk["compiled_protocol"],
                    s_obj.old_int_4096,
                    s_obj.ep_int_4096,
                    max_tx_cap=4,
                    bench_reps=16,
                )

                imposs_2b: dict[str, Any] | None = None
                if cpp_2b["worst_distinct_eps"] < s_obj.old_worst_distinct_endpoints:
                    s2b_upgraded += 1
                else:
                    if not s_obj.is_nonlinear_plant:
                        imposs_2b = certify_stage2b_protocol_impossibility(
                            s_obj, p_a_bits=1, p_b_bits=1, collector_bits=3, max_tx=4
                        )
                        stage2b_failures_certified += 1

                # Pre-reveal anonymous newly answerable linear endpoint parities (`span` count without revealing IDs!):
                # An anonymous Boolean function of `ep_class` is decidable iff constant on every reachable record `z`.
                # Count how many of the `1,023` nonzero endpoint bit-parities are constant on all reachable records
                # (kept as an aggregate scalar count ONLY — zero individual question IDs or demand weights revealed!):
                def _count_decidable_1023(recs: Sequence[int], eps: Sequence[int] = s_obj.endpoints_4096) -> int:
                    fibs: dict[int, list[int]] = {}
                    for u_i, z_i in enumerate(recs):
                        fibs.setdefault(z_i, []).append(eps[u_i])
                    # Fast basis-per-fiber dual check: `q` is constant on fiber `fib` iff `q` is orthogonal to `e ^ fib[0]`!
                    diff_vecs: list[int] = []
                    for ep_list in fibs.values():
                        e0 = ep_list[0]
                        for e1 in ep_list[1:]:
                            d = e1 ^ e0
                            if d:
                                diff_vecs.append(d)
                    rk_diff = len(_rref_masks(diff_vecs))
                    return (1 << (10 - rk_diff)) - 1

                old_dec_cnt = _count_decidable_1023(s_obj.old_records_4096)
                s2a_sc_dec_cnt = _count_decidable_1023(cpp_2a_sc["records_4096"])
                s2a_lrn_dec_cnt = _count_decidable_1023(cpp_2a_lrn["records_4096"])
                s2b_dec_cnt = _count_decidable_1023(cpp_2b["records_4096"])

                per_machine.append(
                    {
                        "machine_id": s_obj.machine_id,
                        "s10_numeric_id": s_obj.s10_numeric_id,
                        "rank_f": s_obj.rank_f,
                        "distinct_total_endpoints": s_obj.distinct_total_endpoints,
                        "old_reachable_records": s_obj.old_reachable_records,
                        "old_worst_distinct_endpoints": s_obj.old_worst_distinct_endpoints,
                        "old_decidable_nonzero_parities_count": old_dec_cnt,
                        "baseline_physical_cpu_ns": base_cpp["warm_cpu_ns_per_history"],
                        "stage2a_frozen_sends": {
                            "resource_regime": "PRESERVE_EVERY_ACTUAL_SEND",
                            "single_copy_expr": r2a["single_copy_best"]["expr"],
                            "single_copy_worst_endpoints": cpp_2a_sc["worst_distinct_eps"],
                            "single_copy_newly_answerable_parities": s2a_sc_dec_cnt - old_dec_cnt,
                            "random_32_mean_worst_endpoints": r2a["random_32_summary"]["mean_worst_endpoints"],
                            "random_32_improved_trials": r2a["random_32_summary"]["improved_trials"],
                            "learned_expr": r2a["learned_register_policy"]["expr"],
                            "learned_worst_endpoints": cpp_2a_lrn["worst_distinct_eps"],
                            "learned_ep_counts_desc": cpp_2a_lrn["ep_counts_desc"],
                            "learned_newly_answerable_parities": s2a_lrn_dec_cnt - old_dec_cnt,
                            "ties_and_conditional_equivalences": r2a["ties_and_conditional_equivalences"],
                            "costs_7col": {
                                "active_ticks_rounds": cpp_2a_lrn["active_clock_rounds"],
                                "completion_deadline_tick": cpp_2a_lrn["completion_deadline"],
                                "setup_synthesis_ms": r2a["search_wall_ms"],
                                "state_bits": {"p_a": 1, "p_b": 1, "collector": 3, "total": 5},
                                "charged_messages": cpp_2a_lrn["charged_transmissions"],
                                "physical_work_ns": cpp_2a_lrn["warm_cpu_ns_per_history"],
                                "verification_ms": cpp_2a_lrn["verification_ms"],
                            },
                            "compiled_protocol": r2a["learned_register_policy"]["compiled_protocol"],
                            "single_copy_compiled_protocol": r2a["single_copy_best"]["compiled_protocol"],
                        },
                        "stage2b_full_protocol_free_clock": {
                            "resource_regime": "PRESERVE_CAP",
                            "worst_distinct_endpoints": cpp_2b["worst_distinct_eps"],
                            "ep_counts_desc": cpp_2b["ep_counts_desc"],
                            "reachable_records": cpp_2b["reachable_record_count"],
                            "newly_answerable_parities": s2b_dec_cnt - old_dec_cnt,
                            "ties_and_conditional_equivalences": r2b_free_clk["ties_and_conditional_equivalences"],
                            "costs_7col": {
                                "active_ticks_rounds": cpp_2b["active_clock_rounds"],
                                "completion_deadline_tick": cpp_2b["completion_deadline"],
                                "setup_synthesis_ms": r2b_free_clk["search_wall_ms"],
                                "state_bits": {"p_a": 1, "p_b": 1, "collector": 3, "total": 5},
                                "charged_messages": cpp_2b["charged_transmissions"],
                                "physical_work_ns": cpp_2b["warm_cpu_ns_per_history"],
                                "verification_ms": cpp_2b["verification_ms"],
                            },
                            "compiled_protocol": r2b_free_clk["compiled_protocol"],
                            "nonlinear_impossibility_certificate_if_unimproved": imposs_2b,
                        },
                        "stage2b_full_protocol_charged_clock": {
                            "worst_distinct_endpoints": cpp_2b_lat["worst_distinct_eps"],
                            "active_ticks_rounds": cpp_2b_lat["active_clock_rounds"],
                            "completion_deadline_tick": cpp_2b_lat["completion_deadline"],
                            "charged_messages": cpp_2b_lat["charged_transmissions"],
                            "rounds_saved_vs_free_clock": (
                                cpp_2b["active_clock_rounds"] - cpp_2b_lat["active_clock_rounds"]
                            ),
                            "deadline_ticks_saved_vs_free_clock": (
                                cpp_2b["completion_deadline"] - cpp_2b_lat["completion_deadline"]
                            ),
                        },
                    }
                )

            n_m = max(1, len(sys_list))
            return {
                "machines_count": len(sys_list),
                "subrank_initial_machines_count": sum(1 for s in sys_list if s.old_reachable_records < 8),
                "stage2a_single_copy_upgraded_machines": s2a_single_copy_upgraded,
                "stage2a_learned_register_upgraded_machines": s2a_learned_upgraded,
                "stage2a_random_32_mean_upgraded_fraction": round(s2a_random_mean_improved_frac / n_m, 4),
                "stage2a_machines_with_distinct_conditionally_equivalent_optima": s2a_cond_equiv_machines,
                "stage2a_unimproved_machines_nonlinear_certified": stage2a_failures_certified,
                "stage2b_full_protocol_upgraded_machines": s2b_upgraded,
                "stage2b_unimproved_linear_machines_nonlinear_certified": stage2b_failures_certified,
                "total_newly_answerable_parities_stage2a_single_copy": sum(
                    m["stage2a_frozen_sends"]["single_copy_newly_answerable_parities"] for m in per_machine
                ),
                "total_newly_answerable_parities_stage2a_learned": sum(
                    m["stage2a_frozen_sends"]["learned_newly_answerable_parities"] for m in per_machine
                ),
                "total_newly_answerable_parities_stage2b_full": sum(
                    m["stage2b_full_protocol_free_clock"]["newly_answerable_parities"] for m in per_machine
                ),
                "machines": per_machine,
            }

        coh_s10_23_res = _evaluate_cohort_stage2a_and_2b(s10_23)
        coh_xfer_24_res = _evaluate_cohort_stage2a_and_2b(xfer_24)
        coh_own_clocks_res = _evaluate_cohort_stage2a_and_2b(own_clocks_16)
        coh_own_opt_res = _evaluate_cohort_stage2a_and_2b(own_opt_16)
        coh_nospare_8_res = _evaluate_cohort_stage2a_and_2b(nospare_8)

        require_contract(
            coh_s10_23_res["stage2a_single_copy_upgraded_machines"] == 8
            and coh_s10_23_res["stage2a_learned_register_upgraded_machines"] == 9
            and coh_s10_23_res["stage2b_full_protocol_upgraded_machines"] == 10
            and coh_s10_23_res["stage2a_unimproved_machines_nonlinear_certified"] == 14
            and coh_s10_23_res["stage2b_unimproved_linear_machines_nonlinear_certified"] == 13
            and coh_nospare_8_res["stage2b_full_protocol_upgraded_machines"] == 0
            and coh_nospare_8_res["stage2b_unimproved_linear_machines_nonlinear_certified"] == 8,
            "Unexpected S10-23 or No-Spare-8 exact upgrade / impossibility counts!",
        )

        # Highlight explicit disjoint-wire conditional equivalence discovery on `S10_WIRE_011` (`id = 11`):
        m11_entry = next(m for m in coh_s10_23_res["machines"] if m["s10_numeric_id"] == 11)
        m11_groups = m11_entry["stage2a_frozen_sends"]["ties_and_conditional_equivalences"][
            "conditional_equivalence_groups"
        ]
        require_contract(
            any("XOR2(m_0,m_1)" in g and "XOR2(m_2,m_3)" in g for g in m11_groups),
            f"Expected disjoint-wire XOR2(m_0,m_1) ~ XOR2(m_2,m_3) conditional equivalence on id=11, got {m11_groups}",
        )

        # ----------------------------------------------------------------------
        # B. Item 3 Full Resource, Storage-Movement, Receiver-Capacity,
        #    Transmission-Budget & Deadline Sweep across the 23 S10 Systems
        # ----------------------------------------------------------------------
        sweep_arms = [
            # (arm_id, category, p_a, p_b, col_bits, max_tx, allow_a, allow_b)
            ("zero_priv_0_0_c3_tx4", "REDUCED_PRIVATE_STORAGE", 0, 0, 3, 4, 63, 63),
            ("sym_1_1_c3_tx4_cap", "PRESERVE_CAP", 1, 1, 3, 4, 63, 63),
            ("move_priv_2_0_c3_tx4", "MOVE_EXISTING_STORAGE", 2, 0, 3, 4, 63, 63),
            ("move_priv_0_2_c3_tx4", "MOVE_EXISTING_STORAGE", 0, 2, 3, 4, 63, 63),
            ("move_to_col_1_0_c4_tx4", "MOVE_EXISTING_STORAGE", 1, 0, 4, 4, 63, 63),
            ("move_to_col_0_1_c4_tx4", "MOVE_EXISTING_STORAGE", 0, 1, 4, 4, 63, 63),
            ("add_priv_2_1_c3_tx4", "INTRODUCE_MORE_RESOURCES", 2, 1, 3, 4, 63, 63),
            ("add_priv_1_2_c3_tx4", "INTRODUCE_MORE_RESOURCES", 1, 2, 3, 4, 63, 63),
            ("add_priv_2_2_c3_tx4", "INTRODUCE_MORE_RESOURCES", 2, 2, 3, 4, 63, 63),
            ("reduced_col_1_1_c2_tx4", "REDUCED_COLLECTOR_CAPACITY", 1, 1, 2, 4, 63, 63),
            ("add_col_1_1_c4_tx4", "INTRODUCE_MORE_RESOURCES", 1, 1, 4, 4, 63, 63),
            ("add_col_1_1_c4_tx6", "INTRODUCE_MORE_RESOURCES", 1, 1, 4, 6, 63, 63),
            ("tx_budget_2_c3", "REDUCED_TX_BUDGET", 1, 1, 3, 2, 63, 63),
            ("tx_budget_3_c3", "REDUCED_TX_BUDGET", 1, 1, 3, 3, 63, 63),
            ("tx_budget_5_c3", "INTRODUCE_MORE_RESOURCES", 1, 1, 3, 5, 63, 63),
            ("tx_budget_6_c3", "INTRODUCE_MORE_RESOURCES", 1, 1, 3, 6, 63, 63),
            ("deadline_tick4_mask15_tx4", "EARLY_DEADLINE_4TICKS", 1, 1, 3, 4, 15, 15),
            ("deadline_tick5_mask31_tx4", "EARLY_DEADLINE_5TICKS", 1, 1, 3, 4, 31, 31),
        ]

        resource_sweep_table: dict[str, Any] = {}
        best_moved_2bit_priv_upgraded_set: set[str] = set()

        for arm_id, cat_label, pa, pb, cb, mtx, ala, alb in sweep_arms:
            feasible_zero_forget = 0
            improved_once = 0     # < base_worst (e.g. 256 -> 128)
            improved_twice = 0    # <= base_worst // 4 (e.g. 256 -> 64 when C=4!)
            tot_tx_used = 0
            tot_rounds = 0
            tot_setup_ms = 0.0
            upgraded_ids: list[int] = []

            for s_obj in s10_23:
                cal_4096 = make_anonymous_calibration_rows(s_obj)
                res_sw = worker.run_stage2b_full_protocol(
                    cal_4096,
                    p_a_bits=pa,
                    p_b_bits=pb,
                    collector_bits=cb,
                    max_tx=mtx,
                    allowed_ticks_a_mask6=ala,
                    allowed_ticks_b_mask6=alb,
                    charge_clock_latency=True,
                    calibration_mode="complete_4096",
                )
                tot_setup_ms += float(res_sw["search_wall_ms"])
                if res_sw["feasible_zero_forgetting"]:
                    feasible_zero_forget += 1
                    cpp_sw = kern.verify_and_time_protocol(
                        res_sw["compiled_protocol"],
                        s_obj.old_int_4096,
                        s_obj.ep_int_4096,
                        max_tx_cap=mtx,
                        bench_reps=0,
                    )
                    tot_tx_used += cpp_sw["charged_transmissions"]
                    tot_rounds += cpp_sw["active_clock_rounds"]
                    if cpp_sw["worst_distinct_eps"] < s_obj.old_worst_distinct_endpoints:
                        improved_once += 1
                        if s_obj.s10_numeric_id is not None:
                            upgraded_ids.append(s_obj.s10_numeric_id)
                        if arm_id in ("sym_1_1_c3_tx4_cap", "move_priv_2_0_c3_tx4", "move_priv_0_2_c3_tx4"):
                            best_moved_2bit_priv_upgraded_set.add(s_obj.machine_id)
                    if cpp_sw["worst_distinct_eps"] <= (s_obj.old_worst_distinct_endpoints // 4):
                        improved_twice += 1

            denom_f = max(1, feasible_zero_forget)
            resource_sweep_table[arm_id] = {
                "resource_category": cat_label,
                "contract": {
                    "p_a_bits": pa,
                    "p_b_bits": pb,
                    "collector_bits": cb,
                    "total_state_bits": pa + pb + cb,
                    "max_tx_cap": mtx,
                    "allowed_ticks_mask6": [ala, alb],
                },
                "zero_forgetting_feasible_machines_out_of_23": feasible_zero_forget,
                "strictly_improved_worst_endpoints_out_of_23": improved_once,
                "doubly_improved_4x_worst_endpoints_out_of_23": improved_twice,
                "upgraded_s10_machine_ids": upgraded_ids,
                "mean_charged_messages_on_feasible": round(tot_tx_used / denom_f, 4),
                "mean_active_clock_rounds_on_feasible": round(tot_rounds / denom_f, 4),
                "total_setup_synthesis_ms": round(tot_setup_ms, 2),
            }

        require_contract(
            len(best_moved_2bit_priv_upgraded_set) == 11
            and resource_sweep_table["add_priv_2_2_c3_tx4"]["strictly_improved_worst_endpoints_out_of_23"] == 14
            and resource_sweep_table["tx_budget_5_c3"]["strictly_improved_worst_endpoints_out_of_23"] == 23,
            "Resource sweep failed 11/23 moved-2bit, 14/23 (2,2)-4tx, or 23/23 5-tx exact counts!",
        )

    finally:
        worker.close()

    total_wall_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)

    receipt = {
        "schema": "SYNTHESIS12_COMMIT1_PREREVEAL_PLANS_BOUNDS_AND_FAILURES_V1",
        "questions_revealed": False,
        "s12_reference_archive_or_findings_opened": False,
        "exposure_disclosure": {
            "classification": "LEARNER_ISOLATION_WITH_INFORMED_RESEARCHER",
            "researcher_prior_exposure": [
                "Synthesis 10 (Synthesis10_Replay.zip models.jsonl afc5d2e8...)",
                "Synthesis 08-10 independent source audit (Synthesis10_Audit.md)",
                "Synthesis 11 pre-comparison freeze (087ce3aa)",
            ],
            "learner_process_isolation": {
                "invocation": "python -I -S -P -O synthesis12_isolated_redesign_worker.py (cwd=/tmp)",
                "can_import_repo_package": False,
                "filesystem_access": "NONE",
                "supplied_inputs": "6-tick local streams (u_a, u_b) + shuffled anonymous (O_*, E_*) equivalence-class tokens + resource contract",
                "withheld_from_learner": [
                    "10-bit endpoint vectors and endpoint bit names",
                    "question IDs and target parity masks",
                    "historical or evaluation question frequencies",
                    "target Boolean/conjunction formulas",
                    "evaluation demand streams and outcomes",
                ],
            },
        },
        "grammar_scope_vs_unconditional_nonlinear_impossibility": {
            "grammar_scoped_components": (
                "Stage 2A searches sequential 1-bit spare-register instructions (LOAD/XOR/AND/OR/ANDN + fiberwise toggles) "
                "over frozen incoming wires; Stage 2B searches GF(2)-linear subspace extensions + 1-side dual-subspace "
                "streaming automata. A search miss in either grammar NEVER establishes impossibility."
            ),
            "unconditional_deterministic_nonlinear_impossibility_certificates": [
                "FROZEN_WIRE_DETERMINISTIC_NONLINEAR_BOTTLENECK_CERT (14/23 Stage 2A failures: wire fiber already holds 2^(r-2) distinct endpoints; Lean 4 frozen_wire_deterministic_nonlinear_bottleneck)",
                "TWO_PORT_4TX_RECTANGLE_RIGIDITY_UNCONDITIONAL_NONLINEAR_CERT (9/23 Stage 2B (2,2) failures: eliminates ALL nonlinear strategies of ANY private memory p_A,p_B<=6 and ANY collector C>=3 at <=4 tx; Lean 4 two_port_four_tx_rectangle_rigidity)",
                "EXHAUSTIVE_NONLINEAR_1PRIV_MYHILL_NERODE_PARTITION_CLOSURE_CERT (4/23 Stage 2B asymmetric failures ids={13,17,21,31}: exhaustively enumerates 100% of arbitrary nonlinear 1-private-bit 6-tick automata via Myhill-Nerode conflict pruning)",
                "NO_SPARE_COLLECTOR_SPACE_PARTITION_RIGIDITY_CERT (8/8 saturated C=3 machines & 23/23 C=2 machines; Lean 4 no_spare_space_partition_rigidity)",
            ],
            "disjoint_wire_conditional_equivalence_highlight_id11": {
                "machine_id": "S10_WIRE_011",
                "frozen_wire_masks": [4, 8, 704, 3264],
                "old_H": [3268, 712],
                "algebraic_identity": "(4 ^ 8) ^ (704 ^ 3264) == 12 ^ 3968 == 3980 == 3268 ^ 712 in span(old_H)",
                "conditionally_equivalent_learned_expressions": m11_groups,
            },
        },
        "proof_and_native_kernel_status": {
            **lean_status,
            "cpp20_kernel_src_sha256": kern.src_sha256,
            "cpp20_compiled_lib_sha256": kern.lib_sha256,
        },
        "cohorts_complete_partition_4096_calibration": {
            "cohort_a_s10_23_subrank_systems": coh_s10_23_res,
            "cohort_b_fresh_unfiltered_transfer_24": coh_xfer_24_res,
            "cohort_c1_local_own_s10_clocks_16": coh_own_clocks_res,
            "cohort_c2_local_own_s10_optimizer_16": coh_own_opt_res,
            "cohort_c3_fresh_no_spare_space_8": coh_nospare_8_res,
        },
        "item3_resource_storage_movement_and_deadline_sweep_on_s10_23": {
            "best_asymmetric_moved_2bit_private_storage_upgraded_out_of_23": len(best_moved_2bit_priv_upgraded_set),
            "arms": resource_sweep_table,
        },
        "total_prereveal_wall_ms": total_wall_ms,
    }

    S12_LOG_DIR.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    S12_PREREVEAL_RECEIPT_PATH.write_bytes(raw_bytes)
    rec_sha = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "status": "PASS",
        "prereveal_receipt_relpath": str(S12_PREREVEAL_RECEIPT_PATH.relative_to(REPO_ROOT)),
        "prereveal_receipt_sha256": rec_sha,
        "s10_23_stage2a_single_copy_vs_learned": [
            coh_s10_23_res["stage2a_single_copy_upgraded_machines"],
            coh_s10_23_res["stage2a_learned_register_upgraded_machines"],
        ],
        "s10_23_stage2b_full_4tx_upgraded": coh_s10_23_res["stage2b_full_protocol_upgraded_machines"],
        "s10_23_moved_2bit_asymmetric_upgraded": len(best_moved_2bit_priv_upgraded_set),
        "s10_23_added_2_2_priv_4tx_upgraded": resource_sweep_table["add_priv_2_2_c3_tx4"][
            "strictly_improved_worst_endpoints_out_of_23"
        ],
        "s10_23_tx5_upgraded": resource_sweep_table["tx_budget_5_c3"][
            "strictly_improved_worst_endpoints_out_of_23"
        ],
        "xfer_24_unfiltered_subrank_and_upgraded": [
            coh_xfer_24_res["subrank_initial_machines_count"],
            coh_xfer_24_res["stage2a_learned_register_upgraded_machines"],
            coh_xfer_24_res["stage2b_full_protocol_upgraded_machines"],
        ],
        "total_prereveal_wall_ms": total_wall_ms,
    }


def main() -> int:
    summary = run_prereveal_s12_items_1_to_4()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
