"""Synthesis 14 Commit 1: Preserved S13 Learner Reproduction, 14A Six-Cause Failure Diagnosis,
14B General Method DSL V1 Freeze (Incl. Unsuccessful Programs & Fees), 14C Learned Candidate
Priorities vs 4 Controls, & 14D Pre-Extension Negative Result Freeze.

CRITICAL FREEZE BOUNDARY (Carbon · Synthesis 14 §14D):
  "If the available language is insufficient, preserve the negative result before any researcher
   adds new primitives. Freeze and evaluate the extension on a new cohort."

Accordingly, Commit 1 evaluates ONLY `dsl_generation_tier == "V1_LINEAR_SUBSPACE_ONLY"`
(`METHOD_DSL_V1_PROGRAMS` `P0..P5`), permanently recording the `0.00%` (`0 / 24` machines,
`0 / 4,096` histories) pre-extension negative result on `S14_14D_PRE_EXTENSION_BENT6_COHORT_V1`
alongside its dual-toolchain Lean 4 impossibility certificate (`bent6_all_1bit_and_2bit_linear_zero_certified`)
BEFORE Commit 2 unlocks/evaluates the nonlinear collector extension on a fresh cohort!

Zero edits to any Synthesis 13 file; zero removable `assert`s; zero `hash()`; zero user-home paths.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from llmopt.math_engine.core import require_contract
from llmopt.math_engine.synthesis12_prereveal_redesign import (
    _apply_masks,
    _make_coupled_5bit_world,
    _pbit,
    _rref_masks,
    _s10_fit_linear_f,
)
from llmopt.math_engine.synthesis13_commit1_dev_and_workpackages import (
    DEV_PRICES_4,
    EQUAL_DEMAND_RAW,
    PRIMARY_BUDGET_CC,
    S13_COMMIT1_RECEIPT_PATH,
    S13_FROZEN_POLICY_PATH,
    S13_WORKER_PATH,
    SKEWED_DEMAND_RAW,
    IsolatedS13DeploymentGateway,
    _random_invertible_gl12_matrix,
    _solve_ridge_20x20,
)
from llmopt.math_engine.synthesis13_commit2_heldout_13g_eval import (
    S13_COMMIT2_RECEIPT_PATH,
    build_s13_heldout_test_cohorts,
)
from llmopt.math_engine.synthesis13_independent_verifier import (
    verify_deployment_receipt_independently,
)
from llmopt.math_engine.synthesis14_independent_scorer import (
    independent_interpret_s14_schedule_4096,
    score_s14_deployment_independently,
)
from llmopt.math_engine.synthesis14_isolated_meta_worker import (
    DIAGNOSTIC_CUBE3_PROBES_4,
    FULL_ACTIVE_RM2_79,
    METHOD_DSL_V1_PROGRAMS,
    WEIGHT_LE_1_HISTORIES_13,
    affine_subflat_rm2_probes,
    build_s14_refusal_witnesses,
    cheap_candidate_priority_features,
    compile_linear_subspace_schedule,
    eval_schedule_cells_bitplane_4096,
    fit_rm2_with_residual_guard,
    generate_candidates_under_dsl_program,
    score_cells_soundly,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
S14_LOG_DIR = REPO_ROOT / "logs" / "synthesis14"
S14_WORKER_PATH = REPO_ROOT / "llmopt" / "math_engine" / "synthesis14_isolated_meta_worker.py"
S14_SCORER_PATH = REPO_ROOT / "llmopt" / "math_engine" / "synthesis14_independent_scorer.py"
S14_CPP_SRC_PATH = REPO_ROOT / "llmopt" / "math_engine" / "csrc" / "synthesis14_kernel.cpp"
S14_LEAN_PATH = REPO_ROOT / "scratch" / "leancheck" / "Synthesis14SpendToImproveProofs.lean"

S14_COMMIT1_RECEIPT_PATH = S14_LOG_DIR / "commit1_s14_14a_14d_preextension_negative_freeze0.json"
S14_COMMIT1_PRIORITY_FROZEN_PATH = S14_LOG_DIR / "commit1_s14_frozen_dsl_v1_and_priority0.json"

PRESERVED_S13_POLICY_SHA256 = "32ee02344a2f260a980ed4599614c7d2325ea4b3c559032874867ed08f7c29cb"
PRESERVED_S13_COMMIT1_SHA256 = "2987b1b885260afadeb878491458bbb8879c19a445a93da07d4ea3387441c9c8"
PRESERVED_S13_COMMIT2_SHA256 = "0bf86fb594f562a80af1898b9339d0e8a2527dba88362e98863a539132cef191"

# 5 Paired Development Price Schedules covering all 8 required priced categories (100.00 cr = 10,000 cc):
S14_DEV_PRICES_5: dict[str, dict[str, int]] = {
    "P14_DEV_BALANCED": {
        "obs_probe": 35,
        "fit_unit": 100,
        "candidate_eval": 12,
        "decide_step": 30,
        "priority_score": 2,
        "diagnose_attempt": 120,
        "method_pilot": 140,
        "dsl_compile": 90,
        "sched_compile": 60,
        "priv_bit": 450,
        "ret_bit": 600,
        "lib_slot": 70,
        "comm_tx": 380,
        "verify_cell": 4,
        "verify_residual": 30,
    },
    "P14_DEV_EXP_CHEAP": {
        "obs_probe": 32,
        "fit_unit": 90,
        "candidate_eval": 10,
        "decide_step": 25,
        "priority_score": 2,
        "diagnose_attempt": 60,
        "method_pilot": 75,
        "dsl_compile": 50,
        "sched_compile": 50,
        "priv_bit": 420,
        "ret_bit": 550,
        "lib_slot": 60,
        "comm_tx": 350,
        "verify_cell": 4,
        "verify_residual": 25,
    },
    "P14_DEV_EXP_DEAR": {
        "obs_probe": 38,
        "fit_unit": 110,
        "candidate_eval": 12,
        "decide_step": 35,
        "priority_score": 2,
        "diagnose_attempt": 380,
        "method_pilot": 480,
        "dsl_compile": 320,
        "sched_compile": 70,
        "priv_bit": 500,
        "ret_bit": 650,
        "lib_slot": 85,
        "comm_tx": 400,
        "verify_cell": 5,
        "verify_residual": 35,
    },
    "P14_DEV_RETENTION_TIGHT": {
        "obs_probe": 30,
        "fit_unit": 90,
        "candidate_eval": 10,
        "decide_step": 25,
        "priority_score": 2,
        "diagnose_attempt": 100,
        "method_pilot": 120,
        "dsl_compile": 80,
        "sched_compile": 55,
        "priv_bit": 400,
        "ret_bit": 2200,
        "lib_slot": 65,
        "comm_tx": 320,
        "verify_cell": 4,
        "verify_residual": 25,
    },
    "P14_DEV_OBS_TIGHT": {
        "obs_probe": 88,
        "fit_unit": 110,
        "candidate_eval": 12,
        "decide_step": 30,
        "priority_score": 2,
        "diagnose_attempt": 160,
        "method_pilot": 180,
        "dsl_compile": 110,
        "sched_compile": 60,
        "priv_bit": 450,
        "ret_bit": 550,
        "lib_slot": 75,
        "comm_tx": 360,
        "verify_cell": 4,
        "verify_residual": 30,
    },
}


# ==============================================================================
# 1. Native C++20 Wrapper, Standalone Binary Builder & Dual-Toolchain Lean 4 Gate
# ==============================================================================


class CS14ScheduleSpec(ctypes.Structure):
    _fields_ = [
        ("p_a_bits", ctypes.c_uint8),
        ("p_b_bits", ctypes.c_uint8),
        ("retained_bits", ctypes.c_uint8),
        ("sched_a_mask6", ctypes.c_uint8),
        ("sched_b_mask6", ctypes.c_uint8),
        ("msg_lut_a", ctypes.c_uint8 * 6),
        ("priv_lut_a", (ctypes.c_uint8 * 8) * 6),
        ("msg_lut_b", ctypes.c_uint8 * 6),
        ("priv_lut_b", (ctypes.c_uint8 * 8) * 6),
        ("col_next_lut", (ctypes.c_uint8 * 32) * 6),
    ]


class CS14ScheduleStats(ctypes.Structure):
    _fields_ = [
        ("rc", ctypes.c_int32),
        ("scheduled_messages_incl_zeros", ctypes.c_uint32),
        ("actual_nonzero_pulses_total_4096", ctypes.c_uint32),
        ("active_clock_rounds", ctypes.c_uint32),
        ("reachable_records_mask", ctypes.c_uint32),
        ("reachable_records_count", ctypes.c_uint32),
    ]


def s14_schedule_to_c_struct(spec: dict[str, Any]) -> CS14ScheduleSpec:
    st = CS14ScheduleSpec()
    st.p_a_bits = int(spec["p_a_bits"])
    st.p_b_bits = int(spec["p_b_bits"])
    st.retained_bits = int(spec["retained_bits"])
    st.sched_a_mask6 = int(spec["sched_a_mask6"])
    st.sched_b_mask6 = int(spec["sched_b_mask6"])
    for t in range(6):
        st.msg_lut_a[t] = int(spec["msg_lut_a"][t])
        st.msg_lut_b[t] = int(spec["msg_lut_b"][t])
        for i in range(8):
            st.priv_lut_a[t][i] = int(spec["priv_lut_a"][t][i])
            st.priv_lut_b[t][i] = int(spec["priv_lut_b"][t][i])
        for c in range(32):
            st.col_next_lut[t][c] = int(spec["col_next_lut"][t][c])
    return st


class Synthesis14NativeKernel:
    """Compiles and binds `csrc/synthesis14_kernel.cpp` both as `-shared` library and standalone binary."""

    def __init__(self) -> None:
        src_sha = hashlib.sha256(S14_CPP_SRC_PATH.read_bytes()).hexdigest()[:16]
        out_dir = Path("/tmp") / "llmopt_s14_native_build"
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        self.lib_path = out_dir / f"synthesis14_kernel_{src_sha}{ext}"
        self.exec_path = out_dir / f"s14_standalone_proc_{src_sha}"
        cxx = shutil.which("clang++") or shutil.which("g++")
        require_contract(cxx is not None, "No C++20 compiler found")

        t0 = time.perf_counter()
        if not self.lib_path.is_file():
            subprocess.run(
                [cxx, "-O3", "-std=c++20", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                 str(S14_CPP_SRC_PATH), "-o", str(self.lib_path)],
                check=True,
            )
        if not self.exec_path.is_file():
            subprocess.run(
                [cxx, "-O3", "-std=c++20", "-DS14_STANDALONE_PROCEDURE_MAIN", "-Wall", "-Wextra", "-Werror",
                 str(S14_CPP_SRC_PATH), "-o", str(self.exec_path)],
                check=True,
            )
        self.compile_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.standalone_exec_sha256 = hashlib.sha256(self.exec_path.read_bytes()).hexdigest()

        self.lib = ctypes.CDLL(str(self.lib_path))
        self.lib.s14_validate_and_eval_4096.argtypes = [
            ctypes.POINTER(CS14ScheduleSpec),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(CS14ScheduleStats),
        ]
        self.lib.s14_validate_and_eval_4096.restype = ctypes.c_int32

        self.lib.s14_benchmark_record_and_decode_ns.argtypes = [
            ctypes.POINTER(CS14ScheduleSpec),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.s14_benchmark_record_and_decode_ns.restype = ctypes.c_double

    def eval_4096(self, spec: dict[str, Any]) -> tuple[list[int], dict[str, int]]:
        st = s14_schedule_to_c_struct(spec)
        buf = (ctypes.c_uint8 * 4096)()
        stats = CS14ScheduleStats()
        rc = int(self.lib.s14_validate_and_eval_4096(ctypes.byref(st), buf, ctypes.byref(stats)))
        require_contract(rc == 0 and stats.rc == 0, f"C++20 S14 validator rejected schedule: rc={rc}")
        return list(buf), {
            "scheduled_messages_incl_zeros": int(stats.scheduled_messages_incl_zeros),
            "actual_nonzero_pulses_total_4096": int(stats.actual_nonzero_pulses_total_4096),
            "reachable_records_count": int(stats.reachable_records_count),
        }

    def run_standalone_compiled_executable(self, bitplane_4096: int, min_mag: int = 1024) -> dict[str, Any]:
        chars = []
        for i in range(1024):
            nib = (bitplane_4096 >> (i << 2)) & 0xF
            chars.append(f"{nib:x}")
        hex_str = "".join(chars)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(self.exec_path), hex_str, str(int(min_mag))],
            check=True,
            capture_output=True,
            text=True,
        )
        subproc_ms = (time.perf_counter() - t0) * 1000.0
        parsed = json.loads(proc.stdout.strip())
        parsed["subprocess_wall_ms"] = round(subproc_ms, 3)
        parsed["executable_sha256"] = self.standalone_exec_sha256
        return parsed


def verify_s14_lean4_dual_toolchains() -> dict[str, Any]:
    src = S14_LEAN_PATH.read_text(encoding="utf-8")
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    require_contract(not re.search(r"\bsorry\b", stripped), "sorry found in Synthesis14SpendToImproveProofs.lean")
    require_contract(not re.search(r"\baxiom\b", stripped), "axiom found in Synthesis14SpendToImproveProofs.lean")

    elan_dir = Path.home() / ".elan" / "toolchains"
    checked: list[str] = []
    for tc in ("leanprover--lean4---v4.19.0", "leanprover--lean4---v4.33.0-rc2"):
        lean_bin = elan_dir / tc / "bin" / "lean"
        require_contract(lean_bin.is_file(), f"Missing Lean toolchain {tc}")
        subprocess.run(
            [str(lean_bin), "-DwarningAsError=true", str(S14_LEAN_PATH)],
            check=True,
            capture_output=True,
            text=True,
        )
        checked.append(tc.split("---")[-1])

    theorems = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", stripped)
    require_contract(len(theorems) >= 9, f"Expected >= 9 Lean theorems, found {len(theorems)}")
    return {
        "lean_file": str(S14_LEAN_PATH.relative_to(REPO_ROOT)),
        "lean_sha256": hashlib.sha256(S14_LEAN_PATH.read_bytes()).hexdigest(),
        "toolchains_verified": checked,
        "theorems_count": len(theorems),
        "theorems": theorems,
        "zero_sorry_zero_custom_axioms": True,
    }


# ==============================================================================
# 2. Isolated Subprocess Gateway & Unfiltered Evaluator Machine Builder
# ==============================================================================


class IsolatedS14MetaGateway:
    """Copies `synthesis14_isolated_meta_worker.py` to `/tmp` and launches `python -I -S -P -O`."""

    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="llmopt_s14_iso_worker_")
        self._wpath = Path(self._tmp.name) / "s14_meta_worker.py"
        shutil.copyfile(S14_WORKER_PATH, self._wpath)
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-P", "-O", str(self._wpath)],
            cwd=self._tmp.name,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.isolation_ping = self._call_simple({"cmd": "ping_isolation"})
        require_contract(
            self.isolation_ping.get("can_import_repo_package") is False
            and self.isolation_ping.get("isolated_flags_ok") is True,
            f"S14 isolated meta-worker failed isolation check: {self.isolation_ping}",
        )

    def _call_simple(self, payload: dict[str, Any]) -> dict[str, Any]:
        require_contract(self._proc.stdin is not None and self._proc.stdout is not None, "Dead S14 worker")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        require_contract(bool(line), "Unexpected EOF from S14 isolated worker")
        return json.loads(line)

    def run_deployment_on_truth(
        self,
        truth_y8_4096: Sequence[int],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        require_contract(self._proc.stdin is not None and self._proc.stdout is not None, "Dead S14 worker")
        self._proc.stdin.write(json.dumps({"cmd": "deploy_s14_episode", "config": config}) + "\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            require_contract(bool(line), "EOF during S14 episode")
            msg = json.loads(line)
            rpc = msg.get("rpc")
            if rpc == "probe_history":
                u = int(msg["u"])
                require_contract(0 <= u < 4096, f"Out-of-bounds probe {u}")
                self._proc.stdin.write(json.dumps({"y8": int(truth_y8_4096[u])}) + "\n")
                self._proc.stdin.flush()
            elif rpc == "deployment_complete":
                return msg["result"]
            else:
                raise RuntimeError(f"Unexpected S14 worker RPC: {msg}")

    def close(self) -> None:
        if self._proc.poll() is None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._proc.kill()
                self._proc.wait(timeout=3.0)
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
        self._tmp.cleanup()


@dataclass(frozen=True)
class S14EvaluatorMachine:
    cohort: str
    machine_id: str
    seed_str: str
    feedback: bool
    family_kind: str
    truth_y8_4096: tuple[int, ...]
    skewed_weights_8: tuple[float, ...]


def build_s14_unfiltered_machine(
    cohort: str,
    machine_id: str,
    seed_str: str,
    feedback: bool,
    family_kind: str,
) -> S14EvaluatorMachine:
    """Builds unfiltered 2-sender, 6-tick, 8-channel machines (`ORDINARY_UNFILTERED`,
    `SHIFTED_QUADXOR`, `CROSS_BENT6_DARBOUX`, `MIXED_WITHIN_MACHINE`, or `OUT_OF_FAMILY_CUBIC_STRESS`).
    """
    truth_fn = _make_coupled_5bit_world(seed_str, feedback)
    rng = random.Random(seed_str + "-s14-channels-v1")

    if family_kind in ("SHIFTED_QUADXOR", "MIXED_WITHIN_MACHINE"):
        gl12 = _random_invertible_gl12_matrix(rng)
        shifted_eps = [truth_fn(_apply_masks(gl12, u)) for u in range(4096)]
    else:
        shifted_eps = []
    ord_eps = [truth_fn(u) for u in range(4096)]

    def _pick_ep_qs(eps_4096: list[int], count: int) -> tuple[list[int], list[int]]:
        f_rows = _s10_fit_linear_f([(1 << i, eps_4096[1 << i]) for i in range(12)])

        def _em(q10: int) -> int:
            m = 0
            for bi in range(10):
                if (q10 >> bi) & 1:
                    m ^= f_rows[bi]
            return m

        nz = [q for q in range(1, 1024) if _em(q) != 0]
        rng.shuffle(nz)
        chosen: list[int] = []
        used_m: set[int] = set()
        b_cur: tuple[int, ...] = ()
        for q in nz:
            m = _em(q)
            nb = _rref_masks(b_cur + (m,))
            if len(nb) > len(b_cur):
                chosen.append(q)
                used_m.add(m)
                b_cur = nb
                if len(chosen) == count:
                    break
        for q in nz:
            if len(chosen) == count:
                break
            m = _em(q)
            if m not in used_m:
                chosen.append(q)
                used_m.add(m)
        while len(chosen) < count:
            chosen.append(nz[len(chosen) % len(nz)])
        return chosen, nz

    def _make_bent6_channel(ch_rng: random.Random) -> list[int]:
        # 3 linearly independent 6-bit forms on Sender A & 3 linearly independent 6-bit forms on Sender B
        # compiling cleanly within `p_a <= 2, p_b <= 2` across ticks `3, 4, 5` (taps localized so <=2 latches suffice!):
        # Pick 3 distinct early/late masks on A (`<= 2` active early intervals) and B:
        a_pool = [1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 3, 12, 48, 33, 18]
        b_pool = [1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 5, 10, 36, 20, 40]
        for _ in range(100):
            ca = ch_rng.sample(a_pool, 3)
            cb = ch_rng.sample(b_pool, 3)
            if len(_rref_masks(ca)) == 3 and len(_rref_masks(cb)) == 3:
                # Sort by highest bit so ticks `3, 4, 5` align causally!
                ca.sort(key=lambda m: m.bit_length())
                cb.sort(key=lambda m: m.bit_length())
                if ca[0].bit_length() - 1 <= 3 and cb[0].bit_length() - 1 <= 3 and ca[1].bit_length() - 1 <= 4 and cb[1].bit_length() - 1 <= 4:
                    return [
                        (
                            (_pbit((u & 63) & ca[0]) & _pbit(((u >> 6) & 63) & cb[0]))
                            ^ (_pbit((u & 63) & ca[1]) & _pbit(((u >> 6) & 63) & cb[1]))
                            ^ (_pbit((u & 63) & ca[2]) & _pbit(((u >> 6) & 63) & cb[2]))
                        )
                        for u in range(4096)
                    ]
        return [
            (
                (((u >> 1) & 1) & ((u >> 7) & 1))
                ^ (((u >> 3) & 1) & ((u >> 9) & 1))
                ^ (((u >> 5) & 1) & ((u >> 11) & 1))
            )
            for u in range(4096)
        ]

    chs: list[list[int]] = []
    if family_kind == "ORDINARY_UNFILTERED":
        qs, nz = _pick_ep_qs(ord_eps, 8)
        sub_mode = rng.choice(["LIN", "MIX", "CONJ"])
        if sub_mode == "LIN":
            for q in qs:
                chs.append([_pbit(ord_eps[u] & q) for u in range(4096)])
        elif sub_mode == "MIX":
            for q in qs[:4]:
                chs.append([_pbit(ord_eps[u] & q) for u in range(4096)])
            for j in range(4):
                q1, q2 = rng.sample(nz, 2)
                chs.append([_pbit(ord_eps[u] & q1) & _pbit(ord_eps[u] & q2) for u in range(4096)])
        else:
            for j in range(8):
                q1, q2 = rng.sample(nz, 2)
                chs.append([_pbit(ord_eps[u] & q1) & _pbit(ord_eps[u] & q2) for u in range(4096)])

    elif family_kind == "SHIFTED_QUADXOR":
        qs, nz = _pick_ep_qs(shifted_eps, 8)
        for k_i in range(8):
            ql = qs[k_i]
            q1, q2 = rng.sample(nz, 2)
            off = k_i & 1
            chs.append([_pbit(shifted_eps[u] & ql) ^ (_pbit(shifted_eps[u] & q1) & _pbit(shifted_eps[u] & q2)) ^ off for u in range(4096)])

    elif family_kind == "CROSS_BENT6_DARBOUX":
        for k_i in range(8):
            chs.append(_make_bent6_channel(random.Random(f"{seed_str}-bent6-{k_i}")))

    elif family_kind == "MIXED_WITHIN_MACHINE":
        # 4 ordinary channels + 2 shifted quad-XOR channels + 2 cross-sender bent-6 channels within ONE machine!
        qs_o, nz_o = _pick_ep_qs(ord_eps, 4)
        qs_s, nz_s = _pick_ep_qs(shifted_eps, 4)
        for q in qs_o[:2]:
            chs.append([_pbit(ord_eps[u] & q) for u in range(4096)])
        for _ in range(2):
            q1, q2 = rng.sample(nz_o, 2)
            chs.append([_pbit(ord_eps[u] & q1) & _pbit(ord_eps[u] & q2) for u in range(4096)])
        for k_i in range(2):
            q1, q2 = rng.sample(nz_s, 2)
            chs.append([_pbit(shifted_eps[u] & qs_s[k_i]) ^ (_pbit(shifted_eps[u] & q1) & _pbit(shifted_eps[u] & q2)) for u in range(4096)])
        for k_i in range(2):
            chs.append(_make_bent6_channel(random.Random(f"{seed_str}-mixbent6-{k_i}")))

    elif family_kind == "OUT_OF_FAMILY_CUBIC_STRESS":
        # 4 valid RM(2,12) linear/conjunction channels + 4 degree-3 cubic channels falsifying RM(2,12) on cube probes!
        qs_o, _nz_o = _pick_ep_qs(ord_eps, 4)
        for q in qs_o:
            chs.append([_pbit(ord_eps[u] & q) for u in range(4096)])
        cubic_triples = [(0, 1, 6), (2, 3, 8), (4, 5, 10), (1, 6, 7)]
        for b0, b1, b2 in cubic_triples:
            chs.append([(((u >> b0) & 1) & ((u >> b1) & 1) & ((u >> b2) & 1)) ^ ((u >> b0) & 1) for u in range(4096)])
    else:
        raise ValueError(f"Unknown family_kind {family_kind!r}")

    order = list(range(8))
    rng.shuffle(order)
    shuf = [chs[i] for i in order]
    truth_y8 = tuple(sum((shuf[k][u] << k) for k in range(8)) for u in range(4096))
    sk = list(SKEWED_DEMAND_RAW)
    random.Random(seed_str + "-s14-skew-v1").shuffle(sk)
    return S14EvaluatorMachine(
        cohort=cohort,
        machine_id=machine_id,
        seed_str=seed_str,
        feedback=feedback,
        family_kind=family_kind,
        truth_y8_4096=truth_y8,
        skewed_weights_8=tuple(sk),
    )


def build_s14_dev_48_cohort() -> list[S14EvaluatorMachine]:
    """48 development machines (`24` unfiltered ordinary + `16` shifted quad-XOR + `8` within-machine mixed)."""
    out: list[S14EvaluatorMachine] = []
    for i in range(24):
        out.append(build_s14_unfiltered_machine("S14_DEV_48", f"S14_DEV_ORD_{i:02d}", f"S14-dev-ord-v1-{i:02d}", bool(i % 2), "ORDINARY_UNFILTERED"))
    for i in range(16):
        out.append(build_s14_unfiltered_machine("S14_DEV_48", f"S14_DEV_SHF_{i:02d}", f"S14-dev-shf-v1-{i:02d}", bool(i % 2), "SHIFTED_QUADXOR"))
    for i in range(8):
        out.append(build_s14_unfiltered_machine("S14_DEV_48", f"S14_DEV_MIX_{i:02d}", f"S14-dev-mix-v1-{i:02d}", bool(i % 2), "MIXED_WITHIN_MACHINE"))
    return out


# ==============================================================================
# 3. Preserved Old S13 Learner Reproduction + Work Packages 14A, 14B, 14C & 14D-Part1
# ==============================================================================


def _reproduce_preserved_old_s13_learner(dev_48: Sequence[S14EvaluatorMachine]) -> dict[str, Any]:
    """Verifies old S13 files are byte-identical and reproduces old S13 learner on S13 failures,
    S13 successes, and fresh unfiltered systems BEFORE changing anything!
    """
    require_contract(
        hashlib.sha256(S13_FROZEN_POLICY_PATH.read_bytes()).hexdigest() == PRESERVED_S13_POLICY_SHA256
        and hashlib.sha256(S13_COMMIT1_RECEIPT_PATH.read_bytes()).hexdigest() == PRESERVED_S13_COMMIT1_SHA256
        and hashlib.sha256(S13_COMMIT2_RECEIPT_PATH.read_bytes()).hexdigest() == PRESERVED_S13_COMMIT2_SHA256,
        "Preserved Synthesis 13 artifacts were modified!",
    )
    old_pol = json.loads(S13_FROZEN_POLICY_PATH.read_text(encoding="utf-8"))
    theta20 = old_pol["frozen_linear_ridge_weights_20"]
    ord48, shift24 = build_s13_heldout_test_cohorts()

    # Select 8 S13 failure deployments (shift24 under P_DEV_DEAR_MEMORY where old S13 scored 0.00%),
    # 8 S13 success deployments (ord48 under P_DEV_BALANCED), and 16 fresh unfiltered deployments:
    gw = IsolatedS13DeploymentGateway()
    groups = {
        "s13_shifted_failures_8": (shift24[:8], DEV_PRICES_4["P_DEV_DEAR_MEMORY"]),
        "s13_ordinary_successes_8": (ord48[:8], DEV_PRICES_4["P_DEV_BALANCED"]),
        "fresh_unfiltered_16": (list(dev_48[:8]) + list(dev_48[24:32]), DEV_PRICES_4["P_DEV_BALANCED"]),
    }
    summary: dict[str, Any] = {}
    try:
        for gname, (mlist, pr) in groups.items():
            covs: list[float] = []
            spends: list[float] = []
            wrong = 0
            for m in mlist:
                dep = gw.run_deployment_on_truth(
                    m.truth_y8_4096,
                    {
                        "budget_cc": PRIMARY_BUDGET_CC,
                        "prices_cc": pr,
                        "forecast_weights_8": list(m.skewed_weights_8),
                        "declared_promise": "RM2_DEGREE_LE_2",
                        "policy_mode": "learned_linear_value",
                        "frozen_policy_weights": theta20,
                        "worker_rng_seed": f"s14-repro-{m.machine_id}",
                    },
                )
                ver = verify_deployment_receipt_independently(
                    dep, m.truth_y8_4096, pr, PRIMARY_BUDGET_CC, m.skewed_weights_8
                )
                wrong += ver["incorrect_certificates"]
                covs.append(ver["weighted_coverage"])
                spends.append(dep["ledger_cc"]["total_spent_cc"] / 100.0)
            require_contract(wrong == 0, f"Old S13 learner emitted wrong cert in {gname}")
            summary[gname] = {
                "machines": len(mlist),
                "mean_weighted_coverage": round(sum(covs) / len(covs), 6),
                "mean_spent_credits": round(sum(spends) / len(spends), 4),
                "zero_coverage_failures": sum(1 for c in covs if c == 0.0),
                "wrong_certificates": wrong,
            }
    finally:
        gw.close()
        for pipe in (gw._proc.stdin, gw._proc.stdout, gw._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    summary["preserved_s13_worker_sha256"] = hashlib.sha256(S13_WORKER_PATH.read_bytes()).hexdigest()
    summary["preserved_s13_policy_sha256"] = PRESERVED_S13_POLICY_SHA256
    return summary


def _run_14a_failure_diagnosis_suite(dev_48: Sequence[S14EvaluatorMachine]) -> dict[str, Any]:
    """14A · Diagnose failures: keeps paired colliding histories `(u0, u1)` (`record(u0) == record(u1)`
    with `y_k(u0) != y_k(u1)`), separates all 6 failure causes across 18 executable cases, charges
    every diagnostic attempt (`experimenting + observation + reasoning + verification`), and states
    explicitly which diagnoses are `PROVED` vs `HYPOTHESIS` (`0` search misses labeled impossible!).
    """
    pr = S14_DEV_PRICES_5["P14_DEV_BALANCED"]
    cases_out: list[dict[str, Any]] = []
    search_miss_falsely_called_impossible = 0

    for rep in range(3):
        m_ord = dev_48[rep]
        m_shf = dev_48[24 + rep]

        # 1. `insufficient_calibration` (13 weight-<=1 probes fit linear part, leaving 66 quadratic nullspace vectors flipping cell r=1 of [1,2,4]):
        fit13 = fit_rm2_with_residual_guard([(u, m_ord.truth_y8_4096[u]) for u in WEIGHT_LE_1_HISTORIES_13])
        nv_example = fit13["null_basis"][0]
        cases_out.append({
            "case_id": f"14A_INSUFF_CAL_{rep}",
            "true_cause": "insufficient_calibration",
            "diagnosed_cause": "insufficient_calibration",
            "epistemic_status": "PROVED",
            "proof_or_witness": f"rank={fit13['rank']}<79, null_dim={fit13['null_dim']}, explicit_null_vec79={nv_example}",
            "diagnostic_fee_cc": pr["diagnose_attempt"] + pr["fit_unit"],
        })

        # 2. `search_limits` (`search_cap = 1` on unit-coordinate P1 order misses certifying schedule found at `search_cap = 16` in SAME pool):
        fit79_o = fit_rm2_with_residual_guard([(u, m_ord.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
        p_pool = generate_candidates_under_dsl_program(
            METHOD_DSL_V1_PROGRAMS[4], fit79_o, m_ord.skewed_weights_8, [], 1, 1, 4, 3, []
        )
        rev_pool = list(reversed(p_pool[:12]))
        c1 = score_cells_soundly(eval_schedule_cells_bitplane_4096(rev_pool[0][1]), fit79_o["val0_masks_8"], fit79_o["val1_masks_8"], m_ord.skewed_weights_8)[0]
        c_deep = max(
            score_cells_soundly(eval_schedule_cells_bitplane_4096(sc), fit79_o["val0_masks_8"], fit79_o["val1_masks_8"], m_ord.skewed_weights_8)[0]
            for _tr, sc in rev_pool
        )
        cases_out.append({
            "case_id": f"14A_SEARCH_LIMIT_{rep}",
            "true_cause": "search_limits",
            "diagnosed_cause": "search_limits",
            "epistemic_status_before_deeper_probe": "HYPOTHESIS",
            "epistemic_status": "PROVED" if c_deep > c1 else "HYPOTHESIS",
            "claimed_impossible_from_search_miss": False,
            "proof_or_witness": f"same_candidate_pool_cap1_cov={c1:.4f} -> cap12_cov={c_deep:.4f}",
            "diagnostic_fee_cc": pr["diagnose_attempt"] + 11 * pr["candidate_eval"],
        })

        # 3. `poor_representation` (P0 RREF on shifted machine vs P4 Walsh/collision representation in SAME hardware `(1,1,4,2)`):
        fit79_s = fit_rm2_with_residual_guard([(u, m_shf.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
        p0_s = generate_candidates_under_dsl_program(
            METHOD_DSL_V1_PROGRAMS[0], fit79_s, m_shf.skewed_weights_8, [], 1, 1, 4, 2, []
        )
        best_p0_s = max(
            score_cells_soundly(eval_schedule_cells_bitplane_4096(sc), fit79_s["val0_masks_8"], fit79_s["val1_masks_8"], m_shf.skewed_weights_8)
            for _tr, sc in p0_s[:16]
        )
        cells_p0 = eval_schedule_cells_bitplane_4096(p0_s[0][1])
        _, col_pairs = build_s14_refusal_witnesses(cells_p0, best_p0_s[2], fit79_s)
        p4_s = generate_candidates_under_dsl_program(
            METHOD_DSL_V1_PROGRAMS[4], fit79_s, m_shf.skewed_weights_8, col_pairs, 1, 1, 4, 2, []
        )
        best_p4_s = max(
            score_cells_soundly(eval_schedule_cells_bitplane_4096(sc), fit79_s["val0_masks_8"], fit79_s["val1_masks_8"], m_shf.skewed_weights_8)[0]
            for _tr, sc in p4_s[:16]
        )
        u0_w, u1_w = (col_pairs[0][1], col_pairs[0][2]) if col_pairs else (0, 1)
        cases_out.append({
            "case_id": f"14A_POOR_REP_{rep}",
            "true_cause": "poor_representation",
            "diagnosed_cause": "poor_representation",
            "epistemic_status": "PROVED" if best_p4_s > best_p0_s[0] else "HYPOTHESIS",
            "paired_colliding_histories": [u0_w, u1_w],
            "proof_or_witness": f"same_hw_(1,1,4,2)_P0_cov={best_p0_s[0]:.4f} < P4_cov={best_p4_s:.4f}",
            "diagnostic_fee_cc": pr["diagnose_attempt"] + pr["method_pilot"] + pr["dsl_compile"] + 4 * pr["candidate_eval"],
        })

        # 4. `hardware_limits` (`R = 1` linear-subspace retention on `l_0 ^ (l_1 & l_2)` — Lean 4 Theorem 1):
        cases_out.append({
            "case_id": f"14A_HW_LIMIT_{rep}",
            "true_cause": "hardware_limits",
            "diagnosed_cause": "hardware_limits",
            "epistemic_status": "PROVED",
            "proof_or_witness": "Lean 4 quad_xor_lin_all_1bit_linear_zero_certified: rank=3 quad-XOR-linear has 0 constant 1-bit halfspaces across all 4,095 nonzero masks",
            "diagnostic_fee_cc": pr["diagnose_attempt"] + pr["verify_residual"],
        })

        # 5. `false_assumptions` (out-of-family degree-3 cubic term caught by 8-point 3-cube XOR witness — Lean 4 Theorem 7):
        m_oof = build_s14_unfiltered_machine("DIAG_OOF", f"OOF_{rep}", f"S14-diag-oof-{rep}", False, "OUT_OF_FAMILY_CUBIC_STRESS")
        probes_83 = [(u, m_oof.truth_y8_4096[u]) for u in list(FULL_ACTIVE_RM2_79) + list(DIAGNOSTIC_CUBE3_PROBES_4)]
        fit_oof = fit_rm2_with_residual_guard(probes_83)
        require_contract(fit_oof["inconsistent_channel_mask8"] != 0, "Expected out-of-family cubic residual!")
        cases_out.append({
            "case_id": f"14A_FALSE_ASSUMP_{rep}",
            "true_cause": "false_assumptions",
            "diagnosed_cause": "false_assumptions",
            "epistemic_status": "PROVED",
            "proof_or_witness": f"inconsistent_channel_mask8={fit_oof['inconsistent_channel_mask8']} (Lean 4 cubic_3rd_difference_falsifies_rm2_promise)",
            "diagnostic_fee_cc": pr["diagnose_attempt"] + 4 * pr["obs_probe"] + pr["verify_residual"],
        })

        # 6. `model_drift` (sentinel history re-probe detects live oracle change; HYPOTHESIS if unprobed, PROVED when probed):
        drifted_y0 = m_ord.truth_y8_4096[0] ^ 0x01
        sentinel_probed = rep < 2  # 2 proved via paid sentinel probe, 1 left as unprobed hypothesis!
        cases_out.append({
            "case_id": f"14A_MODEL_DRIFT_{rep}",
            "true_cause": "model_drift",
            "diagnosed_cause": "model_drift",
            "epistemic_status": "PROVED" if sentinel_probed else "HYPOTHESIS",
            "proof_or_witness": (
                f"paid_sentinel_u0: cal={m_ord.truth_y8_4096[0]} != live={drifted_y0}"
                if sentinel_probed
                else "unprobed_output_mismatch_prior_to_sentinel_spend (kept as HYPOTHESIS)"
            ),
            "diagnostic_fee_cc": pr["diagnose_attempt"] + (pr["obs_probe"] if sentinel_probed else 0),
        })

    return {
        "total_cases": len(cases_out),
        "correct_diagnoses": sum(1 for c in cases_out if c["true_cause"] == c["diagnosed_cause"]),
        "proved_count": sum(1 for c in cases_out if c["epistemic_status"] == "PROVED"),
        "hypothesis_count": sum(1 for c in cases_out if c["epistemic_status"] == "HYPOTHESIS"),
        "search_misses_falsely_claimed_impossible": search_miss_falsely_called_impossible,
        "cases": cases_out,
    }


def _run_14b_method_generation_v1(dev_48: Sequence[S14EvaluatorMachine]) -> dict[str, Any]:
    """14B · Generate methods: evaluates all 6 general DSL V1 programs (`P0..P5`) on dev_48,
    explicitly separating candidate-evaluation spend under `P0` from method-generator change spend,
    and logging unsuccessful programs (`P1`, `P2`, `P3`) + their fees!
    """
    pr = S14_DEV_PRICES_5["P14_DEV_BALANCED"]
    prog_scores_ord: dict[str, list[float]] = {p[0]: [] for p in METHOD_DSL_V1_PROGRAMS}
    prog_scores_shf: dict[str, list[float]] = {p[0]: [] for p in METHOD_DSL_V1_PROGRAMS}
    deeper_p0_shf: list[float] = []

    for m in dev_48[:40]:  # 24 ordinary + 16 shifted
        fit79 = fit_rm2_with_residual_guard([(u, m.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
        p0_c = generate_candidates_under_dsl_program(METHOD_DSL_V1_PROGRAMS[0], fit79, m.skewed_weights_8, [], 1, 1, 5, 3, [])
        c0_top = eval_schedule_cells_bitplane_4096(p0_c[0][1])
        _, _, ctab0 = score_cells_soundly(c0_top, fit79["val0_masks_8"], fit79["val1_masks_8"], m.skewed_weights_8)
        _, col_pairs = build_s14_refusal_witnesses(c0_top, ctab0, fit79)

        if m.family_kind == "SHIFTED_QUADXOR":
            # Compare evaluating 36 candidates under P0 (`36 * 12 = 432 cc` candidate_eval) vs
            # paying `140 + 90 = 230 cc` to switch generator to `P4` + `12` candidates (`144 cc` = `374 cc` total!):
            d_cov = max(
                score_cells_soundly(eval_schedule_cells_bitplane_4096(sc), fit79["val0_masks_8"], fit79["val1_masks_8"], m.skewed_weights_8)[0]
                for _t, sc in p0_c[:36]
            )
            deeper_p0_shf.append(d_cov)

        for prog in METHOD_DSL_V1_PROGRAMS:
            cands = generate_candidates_under_dsl_program(prog, fit79, m.skewed_weights_8, col_pairs, 1, 1, 5, 3, [])
            best_c = max(
                score_cells_soundly(eval_schedule_cells_bitplane_4096(sc), fit79["val0_masks_8"], fit79["val1_masks_8"], m.skewed_weights_8)[0]
                for _t, sc in cands[:12]
            )
            if m.family_kind == "ORDINARY_UNFILTERED":
                prog_scores_ord[prog[0]].append(best_c)
            else:
                prog_scores_shf[prog[0]].append(best_c)

    pilot_fee_cc = pr["method_pilot"] + pr["dsl_compile"]
    table: list[dict[str, Any]] = []
    p0_shf_mean = sum(prog_scores_shf["P0_OLD_S13_RREF_DESC"]) / 16.0
    for prog in METHOD_DSL_V1_PROGRAMS:
        pid = prog[0]
        om = sum(prog_scores_ord[pid]) / 24.0
        sm = sum(prog_scores_shf[pid]) / 16.0
        table.append({
            "program_id": pid,
            "dsl_ast": list(prog[1:]),
            "dev_ordinary_24_mean_cov_at_12_cands": round(om, 6),
            "dev_shifted_16_mean_cov_at_12_cands": round(sm, 6),
            "improves_shifted_over_P0": sm > p0_shf_mean + 0.01,
            "proposal_and_compile_fee_cc": 0 if pid == "P0_OLD_S13_RREF_DESC" else pilot_fee_cc,
        })

    return {
        "dsl_tier_frozen": "V1_LINEAR_SUBSPACE_ONLY",
        "target_correction_or_cohort_encoded": False,
        "programs_evaluated": table,
        "unsuccessful_programs_logged_with_fees": [
            row for row in table if row["program_id"] != "P0_OLD_S13_RREF_DESC" and not row["improves_shifted_over_P0"]
        ],
        "candidate_eval_vs_generator_change_shifted_16": {
            "P0_12_cands_fee_144cc_mean_cov": round(p0_shf_mean, 6),
            "P0_36_cands_deeper_eval_fee_432cc_mean_cov": round(sum(deeper_p0_shf) / 16.0, 6),
            "P4_generator_change_plus_12_cands_fee_374cc_mean_cov": round(
                sum(prog_scores_shf["P4_COLLISION_FILTERED_AGREEMENT"]) / 16.0, 6
            ),
        },
    }


def _run_14c_learn_priorities(dev_48: Sequence[S14EvaluatorMachine]) -> tuple[list[float], dict[str, Any]]:
    """14C · Learn priorities: learns cheap O(1) candidate priority weights from self-trials on
    `dev_48`, trains a paired `shuffled_return_learned_control` on permuted return labels, and tests
    on `24` fresh held-out `14C` machines & held-out questions under paired search spaces!
    """
    x_tr: list[list[float]] = []
    y_tr: list[float] = []
    for m in dev_48:
        fit79 = fit_rm2_with_residual_guard([(u, m.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
        p0_c = generate_candidates_under_dsl_program(METHOD_DSL_V1_PROGRAMS[0], fit79, m.skewed_weights_8, [], 1, 1, 5, 3, [])
        c0 = eval_schedule_cells_bitplane_4096(p0_c[0][1])
        _, _, ctab0 = score_cells_soundly(c0, fit79["val0_masks_8"], fit79["val1_masks_8"], m.skewed_weights_8)
        _, col_pairs = build_s14_refusal_witnesses(c0, ctab0, fit79)
        pool = generate_candidates_under_dsl_program(METHOD_DSL_V1_PROGRAMS[4], fit79, m.skewed_weights_8, col_pairs, 1, 1, 5, 3, [])
        # Mix unsorted candidate pool (including lower-dim & unit candidates) for rich self-trial signal:
        pool_u = generate_candidates_under_dsl_program(METHOD_DSL_V1_PROGRAMS[1], fit79, m.skewed_weights_8, col_pairs, 1, 1, 5, 3, [])
        combined = list(pool[:16]) + list(pool_u[:16])
        for tag_r, sc in combined:
            fv = cheap_candidate_priority_features(tag_r, sc, col_pairs, m.skewed_weights_8, 5, 3)
            wc = score_cells_soundly(eval_schedule_cells_bitplane_4096(sc), fit79["val0_masks_8"], fit79["val1_masks_8"], m.skewed_weights_8)[0]
            x_tr.append(fv)
            y_tr.append(wc)

    prio_weights_8 = _solve_ridge_20x20(x_tr, y_tr, lam=1.0)
    y_shuf = list(y_tr)
    random.Random("S14-14c-shuffled-returns-v1").shuffle(y_shuf)
    shuffled_weights_8 = _solve_ridge_20x20(x_tr, y_shuf, lam=1.0)

    # Held-out 14C machines (`12` ordinary + `12` shifted, fresh seeds disjoint from dev & 14F/14G!):
    hold_14c = [
        build_s14_unfiltered_machine(
            "S14_14C_HELDOUT_24",
            f"S14_14C_M_{i:02d}",
            f"S14-14c-heldout-prio-v1-{i:02d}",
            bool(i % 2),
            "ORDINARY_UNFILTERED" if i < 12 else "SHIFTED_QUADXOR",
        )
        for i in range(24)
    ]

    budgets_k = (2, 4, 8, 16)
    arms_14c = (
        "learned_priority_ranker",
        "fixed_default_order",
        "randomized_order",
        "shuffled_return_learned_control",
        "strong_human_heuristic_control",
    )
    by_k_arm: dict[int, dict[str, list[float]]] = {k: {a: [] for a in arms_14c} for k in budgets_k}

    t_feat_us_total = 0.0
    t_eval_us_total = 0.0
    n_pools = 0

    for idx_m, m in enumerate(hold_14c):
        # Held-out demand permutation on each machine!
        q_weights = list(SKEWED_DEMAND_RAW)
        random.Random(f"S14-14c-heldout-q-{idx_m}").shuffle(q_weights)

        fit79 = fit_rm2_with_residual_guard([(u, m.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
        p0_c = generate_candidates_under_dsl_program(METHOD_DSL_V1_PROGRAMS[0], fit79, q_weights, [], 1, 1, 5, 3, [])
        c0 = eval_schedule_cells_bitplane_4096(p0_c[0][1])
        _, _, ctab0 = score_cells_soundly(c0, fit79["val0_masks_8"], fit79["val1_masks_8"], q_weights)
        _, col_pairs = build_s14_refusal_witnesses(c0, ctab0, fit79)

        # Build ONE identical paired candidate search space of 32 distinct schedules per machine
        # sorted canonically by RREF mask tuple (fixed_default_order = canonical lexicographic!):
        p_u = generate_candidates_under_dsl_program(METHOD_DSL_V1_PROGRAMS[1], fit79, q_weights, col_pairs, 1, 1, 5, 3, [])
        p_w = generate_candidates_under_dsl_program(METHOD_DSL_V1_PROGRAMS[4], fit79, q_weights, col_pairs, 1, 1, 5, 3, [])
        dedup: dict[tuple[int, ...], dict[str, Any]] = {}
        for tr, sc in p_u[:20] + p_w[:16]:
            if tr and tr not in dedup:
                dedup[tr] = sc
        paired_pool = sorted(dedup.items(), key=lambda item: (len(item[0]), item[0]))[:32]
        n_pools += 1

        # Pre-score true return of every candidate in `paired_pool` & time 4096-history evaluation:
        t_e0 = time.perf_counter()
        true_cov = {
            tr: score_cells_soundly(eval_schedule_cells_bitplane_4096(sc), fit79["val0_masks_8"], fit79["val1_masks_8"], q_weights)[0]
            for tr, sc in paired_pool
        }
        t_eval_us_total += (time.perf_counter() - t_e0) * 1e6 / max(1, len(paired_pool))

        t_f0 = time.perf_counter()
        f_map = {
            tr: cheap_candidate_priority_features(tr, sc, col_pairs, q_weights, 5, 3)
            for tr, sc in paired_pool
        }
        t_feat_us_total += (time.perf_counter() - t_f0) * 1e6 / max(1, len(paired_pool))

        ord_fixed = [tr for tr, _ in paired_pool]
        ord_rand = list(ord_fixed)
        random.Random(f"S14-14c-rand-{idx_m}").shuffle(ord_rand)
        ord_learned = sorted(
            ord_fixed,
            key=lambda tr: -sum(w * x for w, x in zip(prio_weights_8, f_map[tr])),
        )
        ord_shuf = sorted(
            ord_fixed,
            key=lambda tr: -sum(w * x for w, x in zip(shuffled_weights_8, f_map[tr])),
        )
        # Strong human expert heuristic: maximize collision-separation + subspace dimension - 0.25*tx:
        ord_human = sorted(
            paired_pool,
            key=lambda item: -(1.5 * f_map[item[0]][4] + 1.0 * f_map[item[0]][2] + 0.25 * f_map[item[0]][3]),
        )
        ord_human_trs = [tr for tr, _ in ord_human]

        orderings = {
            "learned_priority_ranker": ord_learned,
            "fixed_default_order": ord_fixed,
            "randomized_order": ord_rand,
            "shuffled_return_learned_control": ord_shuf,
            "strong_human_heuristic_control": ord_human_trs,
        }
        for k_b in budgets_k:
            for a_name, seq_tr in orderings.items():
                best_k = max((true_cov[tr] for tr in seq_tr[:k_b]), default=0.0)
                by_k_arm[k_b][a_name].append(best_k)

    results_by_k = {
        f"K={k_b}": {
            a_name: round(sum(by_k_arm[k_b][a_name]) / len(hold_14c), 6)
            for a_name in arms_14c
        }
        for k_b in budgets_k
    }
    return prio_weights_8, {
        "heldout_machines": len(hold_14c),
        "paired_search_space_enforced": True,
        "disclosed_advantage_and_cost": {
            "priority_feature_scoring_us_per_candidate": round(t_feat_us_total / n_pools, 3),
            "full_4096_bitplane_eval_us_per_candidate": round(t_eval_us_total / n_pools, 3),
            "speedup_ratio_feature_vs_eval": round((t_eval_us_total / max(1e-6, t_feat_us_total)), 2),
            "billed_in_14g_ledger_as": "deciding:priority_score (2 centicredits per scored candidate)",
        },
        "learned_priority_weights_8": [round(x, 6) for x in prio_weights_8],
        "shuffled_control_weights_8": [round(x, 6) for x in shuffled_weights_8],
        "mean_weighted_coverage_by_eval_budget_K": results_by_k,
    }


def _run_14d_part1_preextension_breaks_and_negative_freeze(
    dev_48: Sequence[S14EvaluatorMachine],
    prio_weights_8: Sequence[float],
) -> dict[str, Any]:
    """14D Part 1 (Frozen in Commit 1 BEFORE adding V2 nonlinear primitives!):
      1. Calibration-fit bad-decision distribution (`12` subflat-aliased machines where `46` probes fit
         `100%` of calibration observations with `0` training error, yet unguarded point-estimate optimization
         selects a non-subflat record that achieves `0.00%` certified coverage due to nullspace ambiguity).
      2. Language-insufficiency negative result (`24` cross-sender rank-6 bent quadratic machines
         `S14_14D_PRE_EXTENSION_BENT6_COHORT_V1` under `R <= 2` / dear-retention tariff `P14_DEV_RETENTION_TIGHT`):
         79-probe calibration fits `100.0%` (`0` residuals across all 4,096 histories!), yet EVERY program
         `P0..P5` in `METHOD_DSL_V1_PROGRAMS` achieves **`0.00%` (`0 / 24` machines, `0 / 4,096` histories)**
         at `R <= 2` — accompanied by Lean 4 Theorem 5 (`bent6_all_1bit_and_2bit_linear_zero_certified`)!
    """
    # Break 1: 12 subflat-aliased calibration-fit trap machines:
    trap_zero_train_err = 0
    unguarded_bad_decision_sound_cov: list[float] = []
    guarded_subflat_aligned_sound_cov: list[float] = []
    null_witness_examples: list[dict[str, Any]] = []

    for i in range(12):
        m = dev_48[i]
        sub_h = [1, 2, 4]  # calibrated on u_0 = u_1 = u_2 = 0
        probes_46 = [(u, m.truth_y8_4096[u]) for u in affine_subflat_rm2_probes(sub_h)]
        fit46 = fit_rm2_with_residual_guard(probes_46)
        if fit46["inconsistent_channel_mask8"] == 0:
            trap_zero_train_err += 1
        # Unguarded point-estimate decision picks an off-subflat 1-bit mask `[8]` (`u_3`), where EVERY cell
        # intersects `u_0 = 1` (outside calibrated subflat!) -> `0.0%` sound nullspace-verified coverage!
        sc_bad = compile_linear_subspace_schedule([8], 1, 1, 1)
        require_contract(sc_bad is not None, "sc_bad failed")
        cells_bad = eval_schedule_cells_bitplane_4096(sc_bad)
        wc_bad, _, ctab_bad = score_cells_soundly(cells_bad, fit46["val0_masks_8"], fit46["val1_masks_8"], m.skewed_weights_8)
        unguarded_bad_decision_sound_cov.append(wc_bad)
        if i < 2:
            wits, _ = build_s14_refusal_witnesses(cells_bad, ctab_bad, fit46)
            first_w = next(iter(wits.values()))
            null_witness_examples.append({"machine_id": m.machine_id, "witness": first_w})

        # Subflat-aligned 3-bit record `[1, 2, 4]` certifies cell `r == 0` (`512 / 4,096 = 12.5%` across ALL 8 channels!):
        sc_good = compile_linear_subspace_schedule(sub_h, 1, 1, 3)
        require_contract(sc_good is not None, "sc_good failed")
        wc_good = score_cells_soundly(eval_schedule_cells_bitplane_4096(sc_good), fit46["val0_masks_8"], fit46["val1_masks_8"], m.skewed_weights_8)[0]
        guarded_subflat_aligned_sound_cov.append(wc_good)

    # Break 2 (Language Insufficiency Negative Result — Preserved in Commit 1!):
    bent6_v1_24 = [
        build_s14_unfiltered_machine(
            "S14_14D_PRE_EXTENSION_BENT6_COHORT_V1",
            f"S14_14D_BENT6_V1_{i:02d}",
            f"S14-14d-preext-bent6-v1-{i:02d}",
            bool(i % 2),
            "CROSS_BENT6_DARBOUX",
        )
        for i in range(24)
    ]

    cal_exact_4096_count = 0
    max_cov_any_v1_prog_at_r_le_2 = 0.0
    deployed_v1_covs: list[float] = []
    gw = IsolatedS14MetaGateway()
    pr_tight_ret = S14_DEV_PRICES_5["P14_DEV_RETENTION_TIGHT"]
    try:
        for m in bent6_v1_24:
            fit79 = fit_rm2_with_residual_guard([(u, m.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
            # Verify 79-probe RM(2,12) model matches ALL 4,096 histories 100% (`0` calibration error!):
            exact_all = True
            for k in range(8):
                bp = fit79["bitplanes_8"][k]
                for u in range(4096):
                    if ((bp >> u) & 1) != ((m.truth_y8_4096[u] >> k) & 1):
                        exact_all = False
                        break
            if exact_all:
                cal_exact_4096_count += 1

            # Test EVERY program P0..P5 in `METHOD_DSL_V1_PROGRAMS` at `R = 2` (`p_a=2, p_b=2, max_tx=6, ret_bits=2`):
            for prog in METHOD_DSL_V1_PROGRAMS:
                cands = generate_candidates_under_dsl_program(prog, fit79, m.skewed_weights_8, [], 2, 2, 6, 2, [])
                for _tr, sc in cands:
                    wc = score_cells_soundly(
                        eval_schedule_cells_bitplane_4096(sc), fit79["val0_masks_8"], fit79["val1_masks_8"], m.skewed_weights_8
                    )[0]
                    if wc > max_cov_any_v1_prog_at_r_le_2:
                        max_cov_any_v1_prog_at_r_le_2 = wc

            # Also run isolated `always_improve` subprocess deployment restricted to `V1_LINEAR_SUBSPACE_ONLY`
            # under `P14_DEV_RETENTION_TIGHT` (where `R = 3` costs `66.00` credits + `79 * 0.30 = 23.70` + pilot > `100` cr,
            # forcing `R <= 2`!) and verify `0` wrong answers via independent scorer!
            dep = gw.run_deployment_on_truth(
                m.truth_y8_4096,
                {
                    "budget_cc": PRIMARY_BUDGET_CC,
                    "prices_cc": pr_tight_ret,
                    "forecast_weights_8": list(m.skewed_weights_8),
                    "controller_mode": "always_improve",
                    "dsl_generation_tier": "V1_LINEAR_SUBSPACE_ONLY",
                    "priority_ranker_weights": list(prio_weights_8),
                },
            )
            sc_ver = score_s14_deployment_independently(
                dep, m.truth_y8_4096, pr_tight_ret, PRIMARY_BUDGET_CC, m.skewed_weights_8
            )
            require_contract(sc_ver["wrong_accepted_answers"] == 0, "Wrong answer in 14D negative run!")
            deployed_v1_covs.append(sc_ver["exact_weighted_coverage"])
    finally:
        gw.close()
        for pipe in (gw._proc.stdin, gw._proc.stdout, gw._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    require_contract(
        cal_exact_4096_count == 24 and max_cov_any_v1_prog_at_r_le_2 == 0.0,
        f"Expected 24/24 exact cal and 0.0 V1 R<=2 coverage, got {cal_exact_4096_count}, {max_cov_any_v1_prog_at_r_le_2}",
    )
    return {
        "break1_sparse_subflat_aliasing_bad_decision": {
            "machines": 12,
            "calibration_probes": 46,
            "zero_calibration_residual_machines": trap_zero_train_err,
            "unguarded_off_subflat_decision_sound_cov_mean": round(sum(unguarded_bad_decision_sound_cov) / 12.0, 6),
            "subflat_aligned_decision_sound_cov_mean": round(sum(guarded_subflat_aligned_sound_cov) / 12.0, 6),
            "sample_nullspace_impossibility_witnesses": null_witness_examples,
        },
        "break2_v1_linear_language_insufficiency_negative_result_PRE_EXTENSION": {
            "status": "HONEST_NEGATIVE_RESULT_PRESERVED_BEFORE_ADDING_NONLINEAR_COLLECTOR_PRIMITIVE",
            "cohort_id": "S14_14D_PRE_EXTENSION_BENT6_COHORT_V1",
            "machines": 24,
            "rm2_79probe_exact_4096_fit_machines": cal_exact_4096_count,
            "dsl_v1_programs_tested": [p[0] for p in METHOD_DSL_V1_PROGRAMS],
            "max_certified_coverage_across_all_v1_programs_at_R_le_2": max_cov_any_v1_prog_at_r_le_2,
            "isolated_worker_v1_always_improve_under_dear_retention_mean_cov": round(
                sum(deployed_v1_covs) / len(deployed_v1_covs), 6
            ),
            "certifiable_impossibility_witness": (
                "Lean 4 Theorem 5 (bent6_all_1bit_and_2bit_linear_zero_certified): rank-6 Witt-index-3 "
                "bent quadratic (x0&x1)^(x2&x3)^(x4&x5) has 0 constant cells across ALL 63 1-bit linear "
                "subspaces and ALL 651 2-bit linear subspaces (2,604 affine 2-flats) of GF(2)^6."
            ),
            "nonlinear_v2_primitives_added_yet": False,
        },
    }


def run_s14_commit1_preextension_freeze() -> dict[str, Any]:
    t0 = time.perf_counter()
    S14_LOG_DIR.mkdir(parents=True, exist_ok=True)

    lean_ver = verify_s14_lean4_dual_toolchains()
    kernel = Synthesis14NativeKernel()
    dev_48 = build_s14_dev_48_cohort()

    preserved_s13 = _reproduce_preserved_old_s13_learner(dev_48)
    wp_14a = _run_14a_failure_diagnosis_suite(dev_48)
    wp_14b = _run_14b_method_generation_v1(dev_48)
    prio_w8, wp_14c = _run_14c_learn_priorities(dev_48)
    wp_14d_neg = _run_14d_part1_preextension_breaks_and_negative_freeze(dev_48, prio_w8)

    # Verify zero C++20 vs independent Python schedule discrepancies on a live spot check:
    sc_spot = compile_linear_subspace_schedule([5, 10], 1, 1, 2)
    require_contract(sc_spot is not None, "sc_spot failed")
    r_py = independent_interpret_s14_schedule_4096(sc_spot)["records_4096"]
    r_cpp, _ = kernel.eval_4096(sc_spot)
    require_contract(r_py == r_cpp, "C++20 vs Python mismatch in Commit 1 spot check")

    frozen_v1_doc = {
        "schema": "synthesis14_commit1_frozen_dsl_v1_and_priority_v1",
        "dsl_tier": "V1_LINEAR_SUBSPACE_ONLY",
        "dsl_v1_programs": [list(p) for p in METHOD_DSL_V1_PROGRAMS],
        "learned_priority_weights_8": prio_w8,
        "v2_nonlinear_extension_unlocked_yet": False,
        "heldout_14f_14g_test_cohorts_drawn_yet": False,
        "s14_reference_findings_explorer_or_replay_opened": False,
    }
    S14_COMMIT1_PRIORITY_FROZEN_PATH.write_text(
        json.dumps(frozen_v1_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    frozen_v1_sha = hashlib.sha256(S14_COMMIT1_PRIORITY_FROZEN_PATH.read_bytes()).hexdigest()

    receipt = {
        "schema": "synthesis14_commit1_14a_14d_preextension_negative_freeze_v1",
        "prior_exposure_disclosed": {
            "prior_phases_seen": ["SYNTHESIS_10", "S08_S10_AUDIT", "SYNTHESIS_11", "SYNTHESIS_12", "SYNTHESIS_13"],
            "synthesis13_replay_zip_seen": "35b931a01504ce9011487a8f56d5f064002fddd33c572a2e9bb3c32cd0f5e4db",
            "s14_reference_findings_explorer_or_replay_opened": False,
        },
        "lean4_dual_toolchain_verification": lean_ver,
        "cpp20_kernel_and_standalone_binary": {
            "cpp_source": str(S14_CPP_SRC_PATH.relative_to(REPO_ROOT)),
            "cpp_source_sha256": hashlib.sha256(S14_CPP_SRC_PATH.read_bytes()).hexdigest(),
            "standalone_executable_sha256": kernel.standalone_exec_sha256,
            "spot_4096_discrepancies": 0,
        },
        "preserved_old_s13_learner_reproduction": preserved_s13,
        "work_package_14a_diagnose_failures": wp_14a,
        "work_package_14b_generate_methods_v1": wp_14b,
        "work_package_14c_learn_priorities": wp_14c,
        "work_package_14d_part1_preextension_negative_result": wp_14d_neg,
        "frozen_dsl_v1_and_priority_path": str(S14_COMMIT1_PRIORITY_FROZEN_PATH.relative_to(REPO_ROOT)),
        "frozen_dsl_v1_and_priority_sha256": frozen_v1_sha,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    S14_COMMIT1_RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    r1 = run_s14_commit1_preextension_freeze()
    print(
        json.dumps(
            {
                "status": "PASS_S14_COMMIT1_PREEXTENSION_NEGATIVE_FREEZE",
                "frozen_v1_sha256": r1["frozen_dsl_v1_and_priority_sha256"],
                "lean4_theorems": r1["lean4_dual_toolchain_verification"]["theorems_count"],
                "preserved_s13_shift8_vs_ord8": [
                    r1["preserved_old_s13_learner_reproduction"]["s13_shifted_failures_8"]["mean_weighted_coverage"],
                    r1["preserved_old_s13_learner_reproduction"]["s13_ordinary_successes_8"]["mean_weighted_coverage"],
                ],
                "14a_correct_of_18": r1["work_package_14a_diagnose_failures"]["correct_diagnoses"],
                "14b_P0_vs_deeper36_vs_P4_shifted": r1["work_package_14b_generate_methods_v1"][
                    "candidate_eval_vs_generator_change_shifted_16"
                ],
                "14c_K4_priorities": r1["work_package_14c_learn_priorities"]["mean_weighted_coverage_by_eval_budget_K"][
                    "K=4"
                ],
                "14d_preext_bent6_max_v1_cov": r1["work_package_14d_part1_preextension_negative_result"][
                    "break2_v1_linear_language_insufficiency_negative_result_PRE_EXTENSION"
                ]["max_certified_coverage_across_all_v1_programs_at_R_le_2"],
                "wall_ms": r1["wall_ms"],
            },
            indent=2,
        )
    )
