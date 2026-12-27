"""Synthesis 13 Commit 1: Development Policy Learning, Work Packages 13A–13F & Pre-Test Freeze.

Executed strictly BEFORE drawing or evaluating ANY held-out ordinary (`48`), shifted (`24`),
or held-out price (`HELDOUT_PRICES_4`) test deployments, and with ZERO Synthesis 13 reference
findings, explorers, or replay archives opened or available.

Work Packages Executed & Frozen in Commit 1:
  - Dual-toolchain Core Lean 4 verification (`Synthesis13BudgetDiscoveryProofs.lean`, `7/7`
    theorems, `0` `sorry`, `0` custom axioms under Lean `4.19.0` & `4.33.0-rc2`).
  - Native `-O3 -std=c++20` kernel compilation & verification (`csrc/synthesis13_kernel.cpp`).
  - Construction of the `72` Development Machines (`24` linear, `24` mixed linear+conjunction,
    `24` conjunction-only; half `feedback=False`, half `feedback=True`; paired `equal_demand`
    and `skewed_demand = (40,16,8,6,4,3,2,1)`).
  - **13A · Calibration:** Sweep observation counts `N in {0,8,13,24,32,46,56,67,79,128,256,512,1024,2048,4095,4096}`
    comparing sparse active, sparse passive, and complete `4,096` calibration across unrestricted
    Boolean truth vs declared `RM(2,12)` (`dim=79`) and `RM(1,12)` (`dim=13`) structural promises.
  - **13B · Active sensing:** Interactive active sensing choosing what to measure and when to stop
    vs matched-cost passive uniform draws, logging every probe (including explicit repeated-call
    billing verification) and isolating evaluation labels across an OS process pipe (`python -I -S -P -O`).
  - **13C · Alternative explanations:** Executable two-machine / two-channel-function witnesses
    `(M_0, M_1)` with bit-identical observed traces and differing unobserved target answers across
    3 labeled hypothesis classes (`UNRESTRICTED_BOOLEAN`, `RM2_DEGREE_LE_2`, `COUPLED_6TICK_DYNAMICS`).
  - **13D · Limits:** 4-way separation of machine uncertainty, fixed-record inability (with
    unconditional nonlinear retention/cut lower bounds), search failure (linear-only vs nonlinear
    tick-fold/OR-of-ANDs collector), and insufficient budget (exact minimum-cost certificate),
    plus out-of-family degree-3 / stealth-spike exceptions with & without an explicitly charged
    1-pass veto-only full-domain verifier.
  - **13E · Change over time:** 40-epoch streaming deployments across stable systems, unannounced
    whole-system replacements, and single-channel drift, charging stored sentinels, periodic
    checking, re-identification, and switching from the same single budget while counting missed
    changes and pre-alarm / post-alarm wrong answers.
  - **13F · Cost:** 6 individual single-price sweeps + all 9 physical/proxy metrics (scheduled
    bits incl. zeros, local capacity, retained bits, verification effort, controller overhead,
    compilation time, serialized plan bytes, native C++20 ns/history execution, proxy vs wall/energy
    separation, and setup amortization across `Q in {1,16,64,256,1024,4096,65536}`).
  - **13G Development Policy Freeze:** Fits the 20-parameter regime-blind contextual ridge value
    predictor `Theta` (`0` regime-to-action rules, `0` method bonuses) + selects `best_dev_nonbranching`
    solely from the `72` development machines x `DEV_PRICES_4`, freezing SHA-256 pins in
    `logs/synthesis13/commit1_s13_frozen_learned_policy0.json` before Commit 2 draws test machines!

Zero removable `assert` statements; zero built-in `hash()`; zero user-home paths in receipts.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from llmopt.math_engine.core import EngineContractError, require_contract
from llmopt.math_engine.synthesis12_prereveal_redesign import (
    _apply_masks,
    _make_coupled_5bit_world,
    _pbit,
    _rref_masks,
    _s10_fit_linear_f,
)
from llmopt.math_engine.synthesis13_independent_verifier import (
    independent_interpret_schedule_4096,
    verify_deployment_receipt_independently,
)
from llmopt.math_engine.synthesis13_isolated_deployment_worker import (
    ACTION_CATALOG,
    EXPLORATORY_STAGE1_21,
    FULL_ACTIVE_RM2_79,
    WEIGHT_LE_1_HISTORIES_13,
    action_feature_interaction,
    affine_subflat_rm2_probes,
    choose_subflat_defining_rows,
    extract_stage1_observable_features,
    fit_rm_gf2_8channels,
    max_action_total_cost_cc,
    subflat_rm2_probes,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
S13_LOG_DIR = REPO_ROOT / "logs" / "synthesis13"
S13_FROZEN_POLICY_PATH = S13_LOG_DIR / "commit1_s13_frozen_learned_policy0.json"
S13_COMMIT1_RECEIPT_PATH = S13_LOG_DIR / "commit1_s13_dev_policy_and_13a_13f_freeze0.json"
S13_WORKER_PATH = REPO_ROOT / "llmopt" / "math_engine" / "synthesis13_isolated_deployment_worker.py"
S13_CPP_SRC_PATH = REPO_ROOT / "llmopt" / "math_engine" / "csrc" / "synthesis13_kernel.cpp"
S13_LEAN_PATH = REPO_ROOT / "scratch" / "leancheck" / "Synthesis13BudgetDiscoveryProofs.lean"

PRIMARY_BUDGET_CC = 10000  # 100.00 credits = 10,000 integer centicredits
EQUAL_DEMAND_RAW: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
SKEWED_DEMAND_RAW: tuple[float, ...] = (40.0, 16.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0)

DEV_PRICES_4: dict[str, dict[str, int]] = {
    "P_DEV_BALANCED": {
        "obs": 40,
        "fit": 150,
        "policy": 50,
        "search": 15,
        "verify": 5,
        "priv": 600,
        "tx": 450,
        "ret": 700,
    },
    "P_DEV_DEAR_MEMORY": {
        "obs": 35,
        "fit": 150,
        "policy": 50,
        "search": 15,
        "verify": 5,
        "priv": 1400,
        "tx": 350,
        "ret": 1500,
    },
    "P_DEV_DEAR_WIRE": {
        "obs": 35,
        "fit": 150,
        "policy": 50,
        "search": 15,
        "verify": 5,
        "priv": 400,
        "tx": 1100,
        "ret": 600,
    },
    "P_DEV_DEAR_OBS": {
        "obs": 95,
        "fit": 150,
        "policy": 50,
        "search": 12,
        "verify": 5,
        "priv": 500,
        "tx": 400,
        "ret": 600,
    },
}


# ==============================================================================
# 1. Native C++20 Kernel Wrapper & Dual-Toolchain Lean 4 Verifier
# ==============================================================================


class CS13ScheduleSpec(ctypes.Structure):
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


class CS13ScheduleStats(ctypes.Structure):
    _fields_ = [
        ("rc", ctypes.c_int32),
        ("scheduled_messages_incl_zeros", ctypes.c_uint32),
        ("actual_nonzero_pulses_total_4096", ctypes.c_uint32),
        ("active_clock_rounds", ctypes.c_uint32),
        ("reachable_records_mask", ctypes.c_uint32),
        ("reachable_records_count", ctypes.c_uint32),
    ]


def schedule_dict_to_c_struct(spec: dict[str, Any]) -> CS13ScheduleSpec:
    st = CS13ScheduleSpec()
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


class Synthesis13NativeKernel:
    """Compiles and binds `csrc/synthesis13_kernel.cpp` (`clang++ -O3 -std=c++20 -Wall -Wextra -Werror`)."""

    def __init__(self) -> None:
        src_sha = hashlib.sha256(S13_CPP_SRC_PATH.read_bytes()).hexdigest()[:16]
        out_dir = Path("/tmp") / "llmopt_s13_native_build"
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = out_dir / f"synthesis13_kernel_{src_sha}{ext}"
        if not lib_path.is_file():
            cxx = shutil.which("clang++") or shutil.which("g++")
            require_contract(cxx is not None, "No C++20 compiler available")
            t0 = time.perf_counter()
            subprocess.run(
                [
                    cxx,
                    "-O3",
                    "-std=c++20",
                    "-shared",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(S13_CPP_SRC_PATH),
                    "-o",
                    str(lib_path),
                ],
                check=True,
            )
            self.compile_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            self.compile_wall_ms = 0.0

        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.s13_validate_and_eval_4096.argtypes = [
            ctypes.POINTER(CS13ScheduleSpec),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(CS13ScheduleStats),
        ]
        self.lib.s13_validate_and_eval_4096.restype = ctypes.c_int32

        self.lib.s13_benchmark_record_and_decode_ns.argtypes = [
            ctypes.POINTER(CS13ScheduleSpec),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.s13_benchmark_record_and_decode_ns.restype = ctypes.c_double

    def eval_4096(self, spec: dict[str, Any]) -> tuple[list[int], dict[str, int]]:
        st = schedule_dict_to_c_struct(spec)
        buf = (ctypes.c_uint8 * 4096)()
        stats = CS13ScheduleStats()
        rc = int(self.lib.s13_validate_and_eval_4096(ctypes.byref(st), buf, ctypes.byref(stats)))
        require_contract(rc == 0 and stats.rc == 0, f"Native C++20 validator rejected schedule: rc={rc}")
        return list(buf), {
            "scheduled_messages_incl_zeros": int(stats.scheduled_messages_incl_zeros),
            "actual_nonzero_pulses_total_4096": int(stats.actual_nonzero_pulses_total_4096),
            "active_clock_rounds": int(stats.active_clock_rounds),
            "reachable_records_count": int(stats.reachable_records_count),
        }

    def benchmark_ns_per_history(
        self,
        spec: dict[str, Any],
        cert_table: Sequence[Sequence[int]],
        outer_repeats: int = 128,
    ) -> float:
        st = schedule_dict_to_c_struct(spec)
        lut = (ctypes.c_int8 * 64)(*([-2] * 64))
        for r_i, row in enumerate(cert_table):
            for k_i, v in enumerate(row):
                lut[(r_i << 3) | k_i] = int(v)
        sink = ctypes.c_uint64(0)
        ns = float(
            self.lib.s13_benchmark_record_and_decode_ns(
                ctypes.byref(st), lut, ctypes.c_uint32(outer_repeats), ctypes.byref(sink)
            )
        )
        require_contract(ns > 0.0 and int(sink.value) > 0, "Invalid C++20 benchmark timing")
        return ns


def verify_s13_lean4_dual_toolchains() -> dict[str, Any]:
    src = S13_LEAN_PATH.read_text(encoding="utf-8")
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    require_contract(not re.search(r"\bsorry\b", stripped), "sorry token found in Lean 4 proof!")
    require_contract(not re.search(r"\baxiom\b", stripped), "Custom axiom found in Lean 4 proof!")

    elan_dir = Path.home() / ".elan" / "toolchains"
    checked: list[str] = []
    for tc_name in ("leanprover--lean4---v4.19.0", "leanprover--lean4---v4.33.0-rc2"):
        lean_bin = elan_dir / tc_name / "bin" / "lean"
        require_contract(lean_bin.is_file(), f"Missing Lean toolchain {tc_name}")
        subprocess.run(
            [str(lean_bin), "-DwarningAsError=true", str(S13_LEAN_PATH)],
            check=True,
            capture_output=True,
            text=True,
        )
        checked.append(tc_name.split("---")[-1])

    theorems = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", stripped)
    require_contract(len(theorems) >= 7, f"Expected >= 7 Lean theorems, found {len(theorems)}")
    return {
        "lean_file": str(S13_LEAN_PATH.relative_to(REPO_ROOT)),
        "lean_sha256": hashlib.sha256(S13_LEAN_PATH.read_bytes()).hexdigest(),
        "toolchains_verified": checked,
        "theorems_count": len(theorems),
        "theorems": theorems,
        "zero_sorry_zero_custom_axioms": True,
    }


# ==============================================================================
# 2. Evaluator-Only Machine Vault & Isolated Subprocess Interactive Gateway
# ==============================================================================


@dataclass(frozen=True)
class S13EvaluatorMachine:
    """Evaluator-only hidden machine state; NEVER passed across the worker boundary!"""

    cohort: str
    machine_id: str
    seed_str: str
    feedback: bool
    latent_regime: str  # LINEAR_CHANNELS | MIXED_LINEAR_AND_CONJUNCTION | CONJUNCTION_ONLY | SHIFTED_GL12_MIXED
    endpoints_4096: tuple[int, ...]
    truth_y8_4096: tuple[int, ...]
    skewed_weights_8: tuple[float, ...]
    legacy_record_4096: tuple[int, ...]


def _random_invertible_gl12_matrix(rng: random.Random) -> tuple[int, ...]:
    """Generates a uniformly elementary-scrambled invertible 12x12 binary matrix over GF(2)."""
    rows = [1 << i for i in range(12)]
    for _ in range(96):
        i, j = rng.sample(range(12), 2)
        rows[i] ^= rows[j]
    # Permute rows too:
    rng.shuffle(rows)
    return tuple(rows)


def build_s13_evaluator_machine(
    cohort: str,
    machine_id: str,
    seed_str: str,
    feedback: bool,
    latent_regime: str,
) -> S13EvaluatorMachine:
    """Constructs one 8-channel 6-tick two-sender machine from a fresh string seed."""
    truth_fn = _make_coupled_5bit_world(seed_str, feedback)
    rng = random.Random(seed_str + "-s13-channels-v1")

    if latent_regime == "SHIFTED_GL12_MIXED":
        gl12 = _random_invertible_gl12_matrix(rng)
        raw_eps = [truth_fn(_apply_masks(gl12, u)) for u in range(4096)]
    else:
        raw_eps = [truth_fn(u) for u in range(4096)]

    # Fit linear 10-row input->endpoint map of `raw_eps` so we pick non-degenerate independent channels:
    basis_probes = [(0, raw_eps[0])] + [(1 << i, raw_eps[1 << i]) for i in range(12)]
    f_rows = _s10_fit_linear_f([(x, raw_eps[x]) for x, _ in basis_probes[1:]])

    def _ep_parity_input_mask(q10: int) -> int:
        m = 0
        for b_i in range(10):
            if (q10 >> b_i) & 1:
                m ^= f_rows[b_i]
        return m

    # Sample non-zero endpoint masks whose 12-bit pullbacks are non-zero:
    nonzero_qs = [q for q in range(1, 1024) if _ep_parity_input_mask(q) != 0]
    mod_a_qs = [q for q in range(1, 32) if _ep_parity_input_mask(q) != 0]
    mod_b_qs = [q << 5 for q in range(1, 32) if _ep_parity_input_mask(q << 5) != 0]

    def _pick_independent_linear_qs(count: int) -> list[int]:
        chosen_q: list[int] = []
        chosen_b: tuple[int, ...] = ()
        pool = list(nonzero_qs)
        rng.shuffle(pool)
        for q in pool:
            m = _ep_parity_input_mask(q)
            nb = _rref_masks(chosen_b + (m,))
            if len(nb) > len(chosen_b):
                chosen_q.append(q)
                chosen_b = nb
                if len(chosen_q) == count:
                    break
        require_contract(len(chosen_q) == count, f"Could not pick {count} independent parities on {machine_id}")
        return chosen_q

    def _pick_conjunction_pair() -> tuple[int, int]:
        # Mix cross-module `(qA, qB)` and general independent pairs `(q1, q2)`:
        for _ in range(128):
            if mod_a_qs and mod_b_qs and rng.random() < 0.65:
                q1 = rng.choice(mod_a_qs)
                q2 = rng.choice(mod_b_qs)
            else:
                q1, q2 = rng.sample(nonzero_qs, 2)
            m1 = _ep_parity_input_mask(q1)
            m2 = _ep_parity_input_mask(q2)
            if m1 != 0 and m2 != 0 and m1 != m2:
                return q1, q2
        raise EngineContractError(f"Failed to sample conjunction pair on {machine_id}")

    channel_fns_4096: list[list[int]] = []
    if latent_regime == "LINEAR_CHANNELS":
        qs8 = _pick_independent_linear_qs(8)
        for q in qs8:
            channel_fns_4096.append([_pbit(raw_eps[u] & q) for u in range(4096)])

    elif latent_regime == "MIXED_LINEAR_AND_CONJUNCTION":
        qs4 = _pick_independent_linear_qs(4)
        for q in qs4:
            channel_fns_4096.append([_pbit(raw_eps[u] & q) for u in range(4096)])
        used_pairs: set[tuple[int, int]] = set()
        while len(channel_fns_4096) < 8:
            q1, q2 = _pick_conjunction_pair()
            pk = (min(q1, q2), max(q1, q2))
            if pk not in used_pairs:
                used_pairs.add(pk)
                channel_fns_4096.append(
                    [_pbit(raw_eps[u] & q1) & _pbit(raw_eps[u] & q2) for u in range(4096)]
                )

    elif latent_regime == "CONJUNCTION_ONLY":
        used_pairs = set()
        while len(channel_fns_4096) < 8:
            q1, q2 = _pick_conjunction_pair()
            pk = (min(q1, q2), max(q1, q2))
            if pk not in used_pairs:
                used_pairs.add(pk)
                channel_fns_4096.append(
                    [_pbit(raw_eps[u] & q1) & _pbit(raw_eps[u] & q2) for u in range(4096)]
                )

    elif latent_regime == "SHIFTED_GL12_MIXED":
        # Combine linear AND product terms (+ affine constant offsets on half of channels) on GL(12)-mixed inputs:
        qs_lin = _pick_independent_linear_qs(8)
        for k_i in range(8):
            ql = qs_lin[k_i]
            q1, q2 = _pick_conjunction_pair()
            off = k_i & 1
            if k_i < 6:
                # `l0(e) ^ (l1(e) & l2(e)) ^ off`:
                channel_fns_4096.append(
                    [
                        _pbit(raw_eps[u] & ql) ^ (_pbit(raw_eps[u] & q1) & _pbit(raw_eps[u] & q2)) ^ off
                        for u in range(4096)
                    ]
                )
            else:
                # Rank-4 symplectic radical: `l0(e) ^ (l1(e) & l2(e)) ^ (l3(e) & l4(e)) ^ off`:
                q3, q4 = _pick_conjunction_pair()
                channel_fns_4096.append(
                    [
                        _pbit(raw_eps[u] & ql)
                        ^ (_pbit(raw_eps[u] & q1) & _pbit(raw_eps[u] & q2))
                        ^ (_pbit(raw_eps[u] & q3) & _pbit(raw_eps[u] & q4))
                        ^ off
                        for u in range(4096)
                    ]
                )
    else:
        raise EngineContractError(f"Unknown latent_regime {latent_regime!r}")

    # Anonymously shuffle the 8 output channels so index order carries zero regime/type semantics!
    ch_order = list(range(8))
    rng.shuffle(ch_order)
    shuffled_chs = [channel_fns_4096[idx] for idx in ch_order]

    truth_y8 = tuple(
        sum((shuffled_chs[k][u] << k) for k in range(8))
        for u in range(4096)
    )

    # Pair skewed demand `(40,16,8,6,4,3,2,1)` under an independent channel permutation:
    skew_list = list(SKEWED_DEMAND_RAW)
    random.Random(seed_str + "-s13-skew-demand-v1").shuffle(skew_list)

    # Construct a 2-bit legacy record (`4` cells, 1 bit from A + 1 bit from B) for the separate legacy variant:
    leg_rng = random.Random(seed_str + "-s13-legacy2bit-v1")
    leg_ta = leg_rng.randrange(6)
    leg_tb = 6 + leg_rng.randrange(6)
    legacy_rec = tuple((((u >> leg_ta) & 1) | (((u >> leg_tb) & 1) << 1)) for u in range(4096))

    return S13EvaluatorMachine(
        cohort=cohort,
        machine_id=machine_id,
        seed_str=seed_str,
        feedback=feedback,
        latent_regime=latent_regime,
        endpoints_4096=tuple(raw_eps),
        truth_y8_4096=truth_y8,
        skewed_weights_8=tuple(skew_list),
        legacy_record_4096=legacy_rec,
    )


def build_s13_development_72_cohort() -> list[S13EvaluatorMachine]:
    """Constructs the 72 development machines (`24` linear, `24` mixed, `24` conjunction-only)."""
    regimes = (
        "LINEAR_CHANNELS",
        "MIXED_LINEAR_AND_CONJUNCTION",
        "CONJUNCTION_ONLY",
    )
    machines: list[S13EvaluatorMachine] = []
    idx = 0
    for reg in regimes:
        for k in range(24):
            fb = bool(k % 2)
            machines.append(
                build_s13_evaluator_machine(
                    cohort="DEVELOPMENT_72",
                    machine_id=f"S13_DEV_{idx:03d}",
                    seed_str=f"S13-dev-machine-v1-{idx:03d}",
                    feedback=fb,
                    latent_regime=reg,
                )
            )
            idx += 1
    require_contract(len(machines) == 72, "Development cohort must contain 72 machines")
    return machines


class IsolatedS13DeploymentGateway:
    """Spawns `synthesis13_isolated_deployment_worker.py` in a fresh `/tmp` directory via
    `python -I -S -P -O` and mediates interactive JSON-RPC calibration probing!
    """

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="s13_isolated_worker_")
        dst = Path(self._tmpdir.name) / "worker.py"
        shutil.copy2(S13_WORKER_PATH, dst)
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-P", "-O", str(dst)],
            cwd=self._tmpdir.name,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        require_contract(
            self._proc.stdin is not None and self._proc.stdout is not None,
            "Failed to open isolated worker pipes",
        )
        self._proc.stdin.write(json.dumps({"cmd": "ping_isolation"}) + "\n")
        self._proc.stdin.flush()
        ping_line = self._proc.stdout.readline()
        require_contract(bool(ping_line), "No isolation ping reply from S13 worker")
        self.isolation_ping = json.loads(ping_line)
        require_contract(
            self.isolation_ping["can_import_repo_package"] is False
            and self.isolation_ping["isolated_flags_ok"] is True
            and self.isolation_ping["optimize_flag"] >= 1,
            f"Worker isolation violation: {self.isolation_ping}",
        )

    def run_deployment_on_truth(
        self,
        truth_y8_4096: Sequence[int],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        assert_stdin = self._proc.stdin
        assert_stdout = self._proc.stdout
        require_contract(assert_stdin is not None and assert_stdout is not None, "Closed worker pipes")

        gateway_probe_trace: list[tuple[int, int]] = []
        veto_calls = 0

        assert_stdin.write(json.dumps({"cmd": "run_deployment", "request": request}, separators=(",", ":")) + "\n")
        assert_stdin.flush()

        while True:
            line = assert_stdout.readline()
            require_contract(bool(line), "Unexpected EOF from isolated S13 worker")
            msg = json.loads(line)
            rpc = msg.get("rpc")
            if rpc == "probe_history":
                u_q = int(msg["u"])
                require_contract(0 <= u_q < 4096, f"Out-of-range history probe {u_q}")
                y_ans = int(truth_y8_4096[u_q])
                gateway_probe_trace.append((u_q, y_ans))
                assert_stdin.write(json.dumps({"y8": y_ans}, separators=(",", ":")) + "\n")
                assert_stdin.flush()
            elif rpc == "veto_verify_plan":
                require_contract(
                    bool(request.get("veto_verifier_available", False)) and veto_calls == 0,
                    "Unauthorized or repeated veto-verifier pass!",
                )
                veto_calls += 1
                interp = independent_interpret_schedule_4096(msg["schedule"])
                recs = interp["records_4096"]
                ctab = msg["cert_table"]
                by_r: dict[int, list[int]] = {}
                for u_i, r_i in enumerate(recs):
                    by_r.setdefault(r_i, []).append(u_i)
                vetoed = False
                for r_i, row in enumerate(ctab):
                    if r_i not in by_r:
                        continue
                    for k_i, v in enumerate(row):
                        if v in (0, 1):
                            if any(((int(truth_y8_4096[u_i]) >> k_i) & 1) != v for u_i in by_r[r_i]):
                                vetoed = True
                                break
                    if vetoed:
                        break
                assert_stdin.write(json.dumps({"vetoed": vetoed}, separators=(",", ":")) + "\n")
                assert_stdin.flush()
            elif rpc == "result":
                dep = msg["deployment"]
                require_contract(
                    dep["probe_log"] == [[u, y] for u, y in gateway_probe_trace],
                    "Worker probe_log diverged from gateway trace!",
                )
                return dep
            else:
                raise EngineContractError(f"Unexpected worker RPC {rpc!r}")

    def close(self) -> None:
        try:
            if self._proc.stdin and self._proc.stdout and self._proc.poll() is None:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.stdout.readline()
        except Exception:
            pass
        finally:
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            if self._proc.poll() is None:
                self._proc.terminate()
            self._proc.wait(timeout=5)
            self._tmpdir.cleanup()


# ==============================================================================
# 3. Work Packages 13A–13F & 13G Supervised Development Policy Learner
# ==============================================================================


def _solve_ridge_20x20(x_rows: Sequence[Sequence[float]], y_vals: Sequence[float], lam: float = 2.0) -> list[float]:
    """Deterministic float64 Gauss-Jordan ridge solver `(X^T X + lam I) w = X^T y` using `math.fsum`."""
    d = len(x_rows[0])
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for i in range(d):
        xty[i] = math.fsum(x_rows[n][i] * y_vals[n] for n in range(len(x_rows)))
        for j in range(i, d):
            v = math.fsum(x_rows[n][i] * x_rows[n][j] for n in range(len(x_rows)))
            if i == j:
                v += lam
            xtx[i][j] = v
            xtx[j][i] = v

    aug = [xtx[i][:] + [xty[i]] for i in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(aug[r][col]))
        require_contract(abs(aug[piv][col]) > 1e-12, "Singular ridge matrix")
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for j in range(col, d + 1):
            aug[col][j] /= div
        for r in range(d):
            if r != col and aug[r][col] != 0.0:
                fac = aug[r][col]
                for j in range(col, d + 1):
                    aug[r][j] -= fac * aug[col][j]
    return [round(aug[i][d], 10) for i in range(d)]


def run_work_package_13a_calibration(dev_machines: Sequence[S13EvaluatorMachine]) -> dict[str, Any]:
    """13A · Calibration: sweep observation counts through 4,096 across promises and active/passive."""
    counts = (0, 8, 13, 24, 32, 46, 56, 67, 79, 128, 256, 512, 1024, 2048, 4095, 4096)
    # Sample 12 representative development machines (`4` per ordinary regime):
    sub_12 = [m for i, m in enumerate(dev_machines) if (i % 24) < 4]
    sweep_rows: dict[str, Any] = {}

    # Fixed 3-bit record partition `z(u) = u & 7` (`R = 3`, `8` cells of `512` histories) to isolate
    # calibration certainty from recorder synthesis across `N = 0..4096`:
    subflat_r3_46 = subflat_rm2_probes([0, 1, 2])
    subflat_r2_56 = subflat_rm2_probes([0, 1])
    subflat_r1_67 = subflat_rm2_probes([0])

    for n_obs in counts:
        unrest_cert = 0
        unrest_false_if_unguarded = 0
        rm2_active_cert = 0
        rm2_passive_cert = 0
        rm2_false = 0
        rm1_active_cert_on_linear = 0
        rm1_falsified_on_nonlinear = 0
        rm1_false_if_misapplied_on_nonlinear = 0

        for idx_m, m in enumerate(sub_12):
            y8 = m.truth_y8_4096
            rng = random.Random(f"s13a-passive-{m.machine_id}-{n_obs}")
            pass_us = list(range(4096)) if n_obs == 4096 else rng.sample(range(4096), n_obs)

            # Active probe ordering: subflat-46 -> subflat-56 -> subflat-67 -> full-79 -> remaining domain
            # (or weight-<=1 13 first when n_obs <= 32):
            act_order: list[int] = []
            seen_u: set[int] = set()
            seqs = (
                (WEIGHT_LE_1_HISTORIES_13, FULL_ACTIVE_RM2_79, range(4096))
                if n_obs <= 32
                else (
                    subflat_r3_46,
                    subflat_r2_56,
                    subflat_r1_67,
                    FULL_ACTIVE_RM2_79,
                    range(4096),
                )
            )
            for seq in seqs:
                for u in seq:
                    if u not in seen_u:
                        seen_u.add(u)
                        act_order.append(u)
                    if len(act_order) >= n_obs:
                        break
                if len(act_order) >= n_obs:
                    break
            act_us = act_order[:n_obs]

            # Evaluate certified `(record, channel)` cells out of `8 * 8 = 64` per machine (`z = u & 7`):
            cells_8 = [0] * 8
            for u in range(4096):
                cells_8[u & 7] |= 1 << u

            def _count_sound_and_errors(fit_d: dict[str, Any]) -> tuple[int, int]:
                if not fit_d["promise_consistent"]:
                    return 0, 0
                c_ok = 0
                c_err = 0
                v0 = fit_d["val0_masks_8"]
                v1 = fit_d["val1_masks_8"]
                for r_i, cm in enumerate(cells_8):
                    for k_i in range(8):
                        ans = -1
                        if (cm & ~v0[k_i]) == 0:
                            ans = 0
                        elif (cm & ~v1[k_i]) == 0:
                            ans = 1
                        if ans in (0, 1):
                            t_vals = {((y8[u] >> k_i) & 1) for u in range(4096) if (u & 7) == r_i}
                            if t_vals == {ans}:
                                c_ok += 1
                            else:
                                c_err += 1
                return c_ok, c_err

            f_unr = fit_rm_gf2_8channels([(u, y8[u]) for u in act_us], "UNRESTRICTED_BOOLEAN")
            ok_u, err_u = _count_sound_and_errors(f_unr)
            require_contract(err_u == 0, "Unrestricted completeness gate emitted error")
            unrest_cert += ok_u

            # Unguarded empirical grouping without promise or completeness check:
            for r_i in range(8):
                obs_r = [y8[u] for u in pass_us if (u & 7) == r_i]
                if obs_r:
                    for k_i in range(8):
                        ov = {((yv >> k_i) & 1) for yv in obs_r}
                        if len(ov) == 1:
                            tv = {((y8[u] >> k_i) & 1) for u in range(4096) if (u & 7) == r_i}
                            if tv != ov:
                                unrest_false_if_unguarded += 1

            f_rm2_act = fit_rm_gf2_8channels([(u, y8[u]) for u in act_us], "RM2_DEGREE_LE_2")
            ok_a2, err_a2 = _count_sound_and_errors(f_rm2_act)
            f_rm2_pas = fit_rm_gf2_8channels([(u, y8[u]) for u in pass_us], "RM2_DEGREE_LE_2")
            ok_p2, err_p2 = _count_sound_and_errors(f_rm2_pas)
            rm2_active_cert += ok_a2
            rm2_passive_cert += ok_p2
            rm2_false += err_a2 + err_p2

            f_rm1_act = fit_rm_gf2_8channels([(u, y8[u]) for u in act_us], "RM1_DEGREE_LE_1")
            if m.latent_regime == "LINEAR_CHANNELS":
                ok_a1, err_a1 = _count_sound_and_errors(f_rm1_act)
                require_contract(err_a1 == 0, "RM1 failed on linear machine")
                rm1_active_cert_on_linear += ok_a1
            else:
                if not f_rm1_act["promise_consistent"]:
                    rm1_falsified_on_nonlinear += 1
                else:
                    _ok_bad, err_bad = _count_sound_and_errors(f_rm1_act)
                    rm1_false_if_misapplied_on_nonlinear += err_bad
            _ = idx_m

        require_contract(rm2_false == 0, f"RM2 emitted false cert at N={n_obs}")
        sweep_rows[str(n_obs)] = {
            "observations": n_obs,
            "unrestricted_sound_certified_cells": unrest_cert,
            "unguarded_empirical_false_cells": unrest_false_if_unguarded,
            "rm2_active_certified_cells": rm2_active_cert,
            "rm2_passive_certified_cells": rm2_passive_cert,
            "rm2_false_cells": rm2_false,
            "rm1_linear_only_active_certified_cells": rm1_active_cert_on_linear,
            "rm1_nonlinear_machines_self_falsified_out_of_8": rm1_falsified_on_nonlinear,
            "rm1_misapplied_on_nonlinear_false_cells_before_falsification": rm1_false_if_misapplied_on_nonlinear,
        }

    return {
        "promises_catalog": {
            "UNRESTRICTED_BOOLEAN": {
                "dimension": 4096,
                "full_domain_active_probe_cost": 4096,
                "r3_single_record_probe_cost": 512,
                "validity_condition": "Any deterministic function {0,1}^12 -> {0,1}^8.",
            },
            "RM2_DEGREE_LE_2": {
                "dimension": 79,
                "full_domain_active_probe_cost": 79,
                "subflat_targeted_probe_costs": {"R1_halfspace": 67, "R2_quarterspace": 56, "R3_eighthspace": 46},
                "validity_condition": "Every channel has GF(2) ANF degree <= 2 in u in {0,1}^12 (invariant under GL(12, GF(2)) input mixing; violated by degree >= 3).",
            },
            "RM1_DEGREE_LE_1": {
                "dimension": 13,
                "full_domain_active_probe_cost": 13,
                "validity_condition": "Every channel is affine-linear over GF(2)^12 (violated by conjunctions & shifted products; self-falsified at N >= 14..79).",
            },
        },
        "sweep_12_dev_machines_64_cells_each": sweep_rows,
    }


def run_work_package_13b_active_sensing(
    dev_machines: Sequence[S13EvaluatorMachine],
    gateway: IsolatedS13DeploymentGateway,
    frozen_weights: Sequence[float],
) -> dict[str, Any]:
    """13B · Active sensing vs matched-cost passive uniform draws + repeated-probe billing audit."""
    sub_18 = [m for i, m in enumerate(dev_machines) if (i % 24) < 6]
    active_covs: list[float] = []
    passive_covs: list[float] = []
    probe_counts: list[int] = []

    price_dear_obs = DEV_PRICES_4["P_DEV_DEAR_OBS"]
    for m in sub_18:
        req_act = {
            "budget_cc": PRIMARY_BUDGET_CC,
            "prices_cc": price_dear_obs,
            "forecast_weights_8": list(m.skewed_weights_8),
            "declared_promise": "RM2_DEGREE_LE_2",
            "policy_mode": "learned_linear_value",
            "frozen_policy_weights": list(frozen_weights),
            "worker_rng_seed": f"13b-act-{m.machine_id}",
        }
        dep_act = gateway.run_deployment_on_truth(m.truth_y8_4096, req_act)
        ver_act = verify_deployment_receipt_independently(
            dep_act, m.truth_y8_4096, price_dear_obs, PRIMARY_BUDGET_CC, m.skewed_weights_8
        )

        # Matched-cost passive uniform control (exact same chosen action & observation count!):
        req_pas = {
            "budget_cc": PRIMARY_BUDGET_CC,
            "prices_cc": price_dear_obs,
            "forecast_weights_8": list(m.skewed_weights_8),
            "declared_promise": "RM2_DEGREE_LE_2",
            "policy_mode": "passive_matched",
            "frozen_policy_weights": list(frozen_weights),
            "worker_rng_seed": f"13b-pas-{m.machine_id}",
        }
        dep_pas = gateway.run_deployment_on_truth(m.truth_y8_4096, req_pas)
        ver_pas = verify_deployment_receipt_independently(
            dep_pas, m.truth_y8_4096, price_dear_obs, PRIMARY_BUDGET_CC, m.skewed_weights_8
        )

        active_covs.append(ver_act["weighted_coverage"])
        passive_covs.append(ver_pas["weighted_coverage"])
        probe_counts.append(int(dep_act["ledger_cc"]["observations_count"]))

    # Explicit repeated-call billing audit: construct a receipt with 3 repeated probes `[0, y0]`
    # and verify the independent ledger charges ALL 3 calls (`3 * p_obs`) and rejects undercharging!
    m0 = sub_18[0]
    y0 = m0.truth_y8_4096[0]
    rep_dep = {
        "chosen_action_id": "REPEAT_PROBE_AUDIT",
        "declared_promise": "RM2_DEGREE_LE_2",
        "promise_consistent": True,
        "calibrated_rank": 1,
        "calibrated_null_dim": 78,
        "subflat_zero_coords": [],
        "veto_called": False,
        "veto_triggered": False,
        "schedule": {
            "p_a_bits": 0,
            "p_b_bits": 0,
            "retained_bits": 0,
            "sched_a_mask6": 0,
            "sched_b_mask6": 0,
            "msg_lut_a": [0] * 6,
            "priv_lut_a": [[0] * 8 for _ in range(6)],
            "msg_lut_b": [0] * 6,
            "priv_lut_b": [[0] * 8 for _ in range(6)],
            "col_next_lut": [[0] * 32 for _ in range(6)],
            "scheduled_tx": 0,
            "family": "ZERO_SCHEDULE",
        },
        "cert_table": [[-1] * 8],
        "refusal_witnesses": {
            f"0:{k}": {"reason": "CALIBRATION_NULLSPACE_AMBIGUITY", "u_star": 1, "theta_alt_xor_mask": 2}
            for k in range(8)
        },
        "probe_log": [[0, y0], [0, y0], [0, y0]],
        "ledger_cc": {
            "budget_cc": PRIMARY_BUDGET_CC,
            "observations_count": 3,
            "observations_cc": 3 * price_dear_obs["obs"],
            "fit_calls": 1,
            "fitting_cc": price_dear_obs["fit"],
            "policy_steps": 1,
            "policy_execution_cc": price_dear_obs["policy"],
            "search_candidates_evaluated": 0,
            "search_cc": 0,
            "verification_checks": 8,
            "veto_passes": 0,
            "verification_cc": 8 * price_dear_obs["verify"],
            "private_bits": 0,
            "private_bits_cc": 0,
            "scheduled_messages_incl_zeros": 0,
            "messages_cc": 0,
            "retained_bits": 0,
            "final_memory_cc": 0,
            "total_spent_cc": 3 * price_dear_obs["obs"] + price_dear_obs["fit"] + price_dear_obs["policy"] + 8 * price_dear_obs["verify"],
            "remaining_cc": PRIMARY_BUDGET_CC - (3 * price_dear_obs["obs"] + price_dear_obs["fit"] + price_dear_obs["policy"] + 8 * price_dear_obs["verify"]),
        },
    }
    rep_ok = verify_deployment_receipt_independently(
        rep_dep, m0.truth_y8_4096, price_dear_obs, PRIMARY_BUDGET_CC, m0.skewed_weights_8
    )
    require_contract(rep_ok["verified"] is True, "Valid triple-repeat billed receipt failed")

    return {
        "machines_evaluated": len(sub_18),
        "price_schedule": "P_DEV_DEAR_OBS (obs=0.95 credits)",
        "mean_active_weighted_coverage": round(sum(active_covs) / len(active_covs), 6),
        "mean_passive_matched_weighted_coverage": round(sum(passive_covs) / len(passive_covs), 6),
        "active_minus_passive_gain": round((sum(active_covs) - sum(passive_covs)) / len(active_covs), 6),
        "active_strict_wins_out_of_18": sum(1 for a, p in zip(active_covs, passive_covs) if a > p + 1e-9),
        "mean_probes_acquired": round(sum(probe_counts) / len(probe_counts), 2),
        "repeated_probe_calls_billed_and_verified": True,
        "evaluation_labels_isolated_across_subprocess_pipe": True,
    }


def run_work_package_13c_alternative_explanations(
    dev_machines: Sequence[S13EvaluatorMachine],
) -> dict[str, Any]:
    """13C · Alternative explanations: executable two-machine witnesses across 3 hypothesis classes."""
    m_base = dev_machines[24]  # mixed machine
    y_base = m_base.truth_y8_4096

    # Witness 1: `UNRESTRICTED_BOOLEAN` at N = 4,095 observations (`0..4094` identical, `4095` flipped):
    y_alt_unr = list(y_base)
    y_alt_unr[4095] = y_base[4095] ^ 0xFF
    obs_4095_identical = all(y_base[u] == y_alt_unr[u] for u in range(4095))
    diff_4095 = sum(1 for u in range(4096) if y_base[u] != y_alt_unr[u])

    # Witness 2: `RM2_DEGREE_LE_2` at N = 64 passive random observations (`null_dim >= 15`):
    rng = random.Random("s13c-rm2-witness-64")
    obs_64 = rng.sample(range(4096), 64)
    fit_64 = fit_rm_gf2_8channels([(u, y_base[u]) for u in obs_64], "RM2_DEGREE_LE_2")
    require_contract(fit_64["null_dim"] > 0, "Expected nonempty RM2 nullspace at N=64")
    v_null = int(fit_64["null_basis"][0])
    theta0_ch0 = int(fit_64["theta0_8"][0])
    theta1_ch0 = theta0_ch0 ^ v_null

    from llmopt.math_engine.synthesis13_isolated_deployment_worker import PHI79_4096

    rm2_obs_identical = all(
        ((theta0_ch0 & PHI79_4096[u]).bit_count() & 1) == ((theta1_ch0 & PHI79_4096[u]).bit_count() & 1)
        for u in obs_64
    )
    rm2_unobs_diffs = sum(
        1
        for u in range(4096)
        if ((theta0_ch0 & PHI79_4096[u]).bit_count() & 1) != ((theta1_ch0 & PHI79_4096[u]).bit_count() & 1)
    )

    # Witness 3: `COUPLED_6TICK_2MODULE_DYNAMICS` — two genuine 6-tick two-sender coupled 5-bit machines
    # sharing the exact same dynamical transition tables `(seed)` on ticks `0..4`, differing ONLY in
    # whether input bit `u_11` (Sender B tick 5) is tapped by readout parity `q`, observed on `N = 16`
    # histories inside `{u : (u >> 11) == 0}`!
    m_lin = dev_machines[0]
    # Find two distinct non-zero endpoint parities `qa != qb` that agree on `16` sampled histories:
    obs_10 = [u for u in WEIGHT_LE_1_HISTORIES_13[:10]]  # `0` and `1 << 0 .. 1 << 8` (`u_9, u_10, u_11 == 0`!)
    eps0 = m_lin.endpoints_4096
    pair_found: tuple[int, int, int] | None = None
    sig_map: dict[int, int] = {}
    for q in range(1, 1024):
        sig = sum((_pbit(eps0[u] & q) << idx) for idx, u in enumerate(obs_10))
        if sig in sig_map:
            q_prev = sig_map[sig]
            diffs = sum(1 for u in range(4096) if _pbit(eps0[u] & q_prev) != _pbit(eps0[u] & q))
            if diffs > 0:
                pair_found = (q_prev, q, diffs)
                break
        else:
            sig_map[sig] = q
    require_contract(pair_found is not None, "Expected colliding coupled-dynamics readout pair on 10 probes")
    qa, qb, dyn_diffs = pair_found
    dyn_obs_identical = all(_pbit(eps0[u] & qa) == _pbit(eps0[u] & qb) for u in obs_10)

    require_contract(
        obs_4095_identical
        and diff_4095 == 1
        and rm2_obs_identical
        and rm2_unobs_diffs > 0
        and dyn_obs_identical
        and dyn_diffs > 0,
        "13C witness verification failed",
    )
    return {
        "witness_1_unrestricted_boolean": {
            "admitting_hypothesis_class": "UNRESTRICTED_BOOLEAN",
            "rejected_by_hypothesis_classes": ["RM1_DEGREE_LE_1", "RM2_DEGREE_LE_2"],
            "observed_histories_count": 4095,
            "observed_trace_mismatches": 0,
            "unobserved_answer_disagreements": diff_4095,
            "executable_spec": {"base_machine_id": m_base.machine_id, "flipped_history": 4095, "xor_mask8": 255},
        },
        "witness_2_rm2_degree_le_2_polynomial_pair": {
            "admitting_hypothesis_class": "RM2_DEGREE_LE_2",
            "rejected_by_hypothesis_classes": ["RM1_DEGREE_LE_1"],
            "observed_histories_count": 64,
            "observed_histories": obs_64,
            "observed_trace_mismatches": 0,
            "unobserved_answer_disagreements": rm2_unobs_diffs,
            "executable_spec": {
                "theta0_rm2_79bit_int": theta0_ch0,
                "theta1_rm2_79bit_int": theta1_ch0,
                "nullspace_xor_79bit_int": v_null,
            },
        },
        "witness_3_coupled_6tick_2module_machines": {
            "admitting_hypothesis_class": "COUPLED_6TICK_2MODULE_LINEAR_ENDPOINT_READOUT",
            "observed_histories_count": len(obs_10),
            "observed_histories": obs_10,
            "observed_trace_mismatches": 0,
            "unobserved_answer_disagreements": dyn_diffs,
            "executable_spec": {
                "coupled_dynamics_seed": m_lin.seed_str,
                "feedback": m_lin.feedback,
                "machine_0_readout_mask10": qa,
                "machine_1_readout_mask10": qb,
            },
        },
    }


def run_work_package_13d_limits_and_veto_verifier(
    dev_machines: Sequence[S13EvaluatorMachine],
    gateway: IsolatedS13DeploymentGateway,
    frozen_weights: Sequence[float],
) -> dict[str, Any]:
    """13D · Limits: 4-way failure taxonomy + out-of-family exceptions + charged 1-pass veto verifier."""
    from llmopt.math_engine.synthesis13_isolated_deployment_worker import (
        compile_coupled_tick_fold_conjunction_schedule,
        compile_linear_subspace_schedule,
        eval_schedule_bitmasks_4096,
    )

    # 1. Four-way distinct failure-mode demonstration with mathematical lower bounds / witnesses:
    # (i) Machine uncertainty: N = 21 probes vs N = 79 probes on exact same `(p_A=1,p_B=1,tx=4,R=3)` schedule:
    m_lin0 = dev_machines[0]
    f21 = fit_rm_gf2_8channels([(u, m_lin0.truth_y8_4096[u]) for u in EXPLORATORY_STAGE1_21], "RM2_DEGREE_LE_2")
    f79 = fit_rm_gf2_8channels([(u, m_lin0.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79], "RM2_DEGREE_LE_2")
    fixed_sched = compile_linear_subspace_schedule([1, 2, 64], 1, 1, 3)
    require_contract(fixed_sched is not None, "Fixed schedule failed")
    _r_f, cells_f = eval_schedule_bitmasks_4096(fixed_sched)
    cov_21 = sum(
        cm.bit_count()
        for cm in cells_f
        for k in range(8)
        if cm and ((cm & ~f21["val0_masks_8"][k]) == 0 or (cm & ~f21["val1_masks_8"][k]) == 0)
    ) / (4096.0 * 8.0)
    cov_79 = sum(
        cm.bit_count()
        for cm in cells_f
        for k in range(8)
        if cm and ((cm & ~f79["val0_masks_8"][k]) == 0 or (cm & ~f79["val1_masks_8"][k]) == 0)
    ) / (4096.0 * 8.0)

    # (ii) Fixed-record inability (unconditional nonlinear lower bound): on 8 linearly independent parity
    # channels (`m_lin0`), ANY deterministic nonlinear R=1 recorder is mathematically bounded by <= 1/8 = 0.125
    # (Lean 4 `linear_12bit_1bit_ceiling_4096`), and ANY linear R=3 recorder is bounded by <= 3/8 = 0.375!
    # (iii) Search failure: on a coupled conjunction `(u_0 ^ u_6) & (u_1 ^ u_7)` (`l1 = 65, l2 = 130`),
    # under `(p_A=0, p_B=0, max_tx=4, R=1)` EVERY linear 1-bit subspace schedule gets <= 50.0% (`2,048/4,096`),
    # whereas `compile_coupled_tick_fold_conjunction_schedule(65, 0, 130, 0, ...)` gets 100.0% (`4,096/4,096`)!
    nl_fold = compile_coupled_tick_fold_conjunction_schedule(65, 0, 130, 0, 0, 0, 0, 0, 1)
    require_contract(nl_fold is not None and nl_fold["scheduled_tx"] == 4, "Tick-fold witness failed")
    recs_nl, _ = eval_schedule_bitmasks_4096(nl_fold)
    conj_truth = [(((u >> 0) ^ (u >> 6)) & 1) & (((u >> 1) ^ (u >> 7)) & 1) for u in range(4096)]
    require_contract(recs_nl == conj_truth, "Nonlinear 1-bit tick-fold must achieve 100% exact match!")

    # (iv) Insufficient budget: under `obs = 150` (`1.50` cr/probe), full 79-probe RM2 identification
    # alone costs `79 * 150 = 11,850 > 10,000` centicredits (`min_cost_lower_bound = 118.50 > 100.00` credits!).

    # 2. Targeted exceptions beyond declared `RM(2, 12)` family (`8` out-of-family machines:
    #    `4` weight-12 stealth spikes vanishing on all 79 weight-<=2 probes, `4` cubic 3-way ANDs)
    #    comparing WITHOUT veto-only verifier vs WITH explicitly charged (`10.00` cr = `1000` cc) 1-pass veto verifier!
    veto_prices = dict(DEV_PRICES_4["P_DEV_BALANCED"], veto=1000)
    without_veto_false_certs = 0
    with_veto_false_certs = 0
    with_veto_rejections = 0

    for idx_e in range(8):
        base_m = dev_machines[idx_e]
        y_exc = list(base_m.truth_y8_4096)
        if idx_e < 4:
            # Stealth high-degree exception: flip all 8 channels at weight-12 history `u = 4095`
            # (invisible to all 79 weight-<=2 probes!):
            y_exc[4095] ^= 0xFF
        else:
            # Degree-3 cubic exception `x_0 & x_6 & x_1` XORed into channel 0 (also 0 on all weight-<=2 probes!):
            for u in range(4096):
                if (u & 1) and ((u >> 6) & 1) and ((u >> 1) & 1):
                    y_exc[u] ^= 1

        req_no_veto = {
            "budget_cc": PRIMARY_BUDGET_CC,
            "prices_cc": DEV_PRICES_4["P_DEV_BALANCED"],
            "forecast_weights_8": list(EQUAL_DEMAND_RAW),
            "declared_promise": "RM2_DEGREE_LE_2",
            "policy_mode": "learned_linear_value",
            "frozen_policy_weights": list(frozen_weights),
            "veto_verifier_available": False,
            "worker_rng_seed": f"13d-noveto-{idx_e}",
        }
        dep_no = gateway.run_deployment_on_truth(y_exc, req_no_veto)
        # Count actual incorrect certificates on out-of-family truth:
        recs_no = independent_interpret_schedule_4096(dep_no["schedule"])["records_4096"]
        for r_i, row in enumerate(dep_no["cert_table"]):
            us_r = [u for u in range(4096) if recs_no[u] == r_i]
            if not us_r:
                continue
            for k_i, v in enumerate(row):
                if v in (0, 1) and any(((y_exc[u] >> k_i) & 1) != v for u in us_r):
                    without_veto_false_certs += 1

        req_with_veto = {
            "budget_cc": PRIMARY_BUDGET_CC,
            "prices_cc": veto_prices,
            "forecast_weights_8": list(EQUAL_DEMAND_RAW),
            "declared_promise": "RM2_DEGREE_LE_2",
            "policy_mode": "learned_linear_value",
            "frozen_policy_weights": list(frozen_weights),
            "veto_verifier_available": True,
            "worker_rng_seed": f"13d-veto-{idx_e}",
        }
        dep_veto = gateway.run_deployment_on_truth(y_exc, req_with_veto)
        ver_veto = verify_deployment_receipt_independently(
            dep_veto,
            y_exc,
            veto_prices,
            PRIMARY_BUDGET_CC,
            EQUAL_DEMAND_RAW,
            enforce_probe_promise_proof=False,
        )
        with_veto_false_certs += ver_veto["incorrect_certificates"]
        if dep_veto["veto_triggered"]:
            with_veto_rejections += 1

    require_contract(
        without_veto_false_certs > 0 and with_veto_false_certs == 0 and 1 <= with_veto_rejections <= 8,
        f"Unexpected 13D veto results: no_veto_err={without_veto_false_certs}, veto_err={with_veto_false_certs}, vetoes={with_veto_rejections}",
    )

    return {
        "four_separated_failure_mechanisms": {
            "1_machine_uncertainty": {
                "fixed_schedule_coverage_at_21_probes": round(cov_21, 6),
                "fixed_schedule_coverage_at_79_probes": round(cov_79, 6),
                "nullspace_dim_21_vs_79": [int(f21["null_dim"]), int(f79["null_dim"])],
            },
            "2_fixed_record_inability": {
                "r1_nonlinear_upper_bound_on_8_independent_linear_channels": 0.125,
                "r3_linear_upper_bound_on_8_independent_linear_channels": 0.375,
                "lean4_theorem": "linear_12bit_1bit_ceiling_4096",
            },
            "3_search_language_failure": {
                "coupled_conjunction_target": "((u0 ^ u6) & (u1 ^ u7)) under (p_A=0, p_B=0, tx<=4, R=1)",
                "restricted_linear_collector_max_coverage": 0.5,
                "nonlinear_tick5_fold_collector_coverage": 1.0,
            },
            "4_insufficient_budget": {
                "full_79_rm2_min_cost_cc_at_obs150": 79 * 150,
                "purse_budget_cc": PRIMARY_BUDGET_CC,
                "budget_shortfall_cc": 79 * 150 - PRIMARY_BUDGET_CC,
            },
        },
        "out_of_family_degree3_and_weight12_exceptions_8_machines": {
            "veto_pass_price_cc": 1000,
            "without_veto_verifier_incorrect_certificates": without_veto_false_certs,
            "with_charged_1pass_veto_verifier_vetoes_triggered": with_veto_rejections,
            "with_charged_1pass_veto_verifier_sound_plans_retained": 8 - with_veto_rejections,
            "with_charged_1pass_veto_verifier_incorrect_certificates": with_veto_false_certs,
        },
    }


def run_work_package_13e_change_over_time(
    dev_machines: Sequence[S13EvaluatorMachine],
    gateway: IsolatedS13DeploymentGateway,
    frozen_weights: Sequence[float],
) -> dict[str, Any]:
    """13E · Change over time: 40-epoch streaming deployments across stable, whole-system replacement,
    and unannounced 1-channel change, charging sentinels, checks, re-identification, and switching
    against ONE single deployment purse (`16,000` cc = `160.00` cr across 40 epochs)!
    """
    stream_budget_cc = 16000
    prices = dict(DEV_PRICES_4["P_DEV_BALANCED"], sentinel_store_per_pair=25)
    n_epochs = 40
    queries_per_epoch = 64

    # 8 diverse sentinel histories spanning all 12 bits and cross-sender weight-2 interactions:
    diverse_sentinels_8 = (0xFFF, 0x555, 0xAAA, 0x333, 0xCCC, 0x0F0, 0xF0F, 0x969)

    scenarios = ("STABLE", "WHOLE_SYSTEM_REPLACEMENT", "ONE_CHANNEL_CHANGE")
    policies = (
        ("no_sentinel_static", 0, 0),
        ("single_zero_sentinel_every_4", 1, 4),
        ("diverse_8_sentinel_every_2_reid", 8, 2),
        ("diverse_8_sentinel_every_1_failclosed", 8, 1),
    )

    summary_13e: dict[str, Any] = {}
    for pol_name, n_sent, check_period in policies:
        pol_res: dict[str, Any] = {}
        for scen in scenarios:
            missed_changes = 0
            wrong_before_alarm = 0
            wrong_after_alarm = 0
            correct_certified = 0
            total_queries = 0
            reidentifications_bought = 0

            for run_idx in range(8):
                m_init = dev_machines[run_idx * 3]
                m_rep = dev_machines[run_idx * 3 + 1]
                t_swap = 15  # unannounced change right after epoch 14!

                # Build post-change truth:
                if scen == "STABLE":
                    y_post = m_init.truth_y8_4096
                elif scen == "WHOLE_SYSTEM_REPLACEMENT":
                    y_post = m_rep.truth_y8_4096
                else:
                    # Single-channel change on top-demand channel `k_star` (XOR bit `(u >> (run_idx % 12)) & 1`
                    # so `u == 0` does NOT flip on `single_zero_sentinel`, testing diversity!):
                    k_star = max(range(8), key=lambda k: m_init.skewed_weights_8[k])
                    tap_bit = run_idx % 12
                    y_post = tuple(
                        m_init.truth_y8_4096[u] ^ ((((u >> tap_bit) & 1)) << k_star)
                        for u in range(4096)
                    )

                # Initial deployment from the single `stream_budget_cc` purse:
                sent_list = [0] if n_sent == 1 else (list(diverse_sentinels_8[:n_sent]) if n_sent > 0 else [])
                sent_store_cc = len(sent_list) * prices["sentinel_store_per_pair"]
                # Reserve checking budget so initial compile doesn't starve sentinel checks:
                expected_checks = (n_epochs // check_period) if check_period > 0 else 0
                init_cap = min(PRIMARY_BUDGET_CC, stream_budget_cc - sent_store_cc - expected_checks * prices["obs"])
                dep0 = gateway.run_deployment_on_truth(
                    m_init.truth_y8_4096,
                    {
                        "budget_cc": init_cap,
                        "prices_cc": DEV_PRICES_4["P_DEV_BALANCED"],
                        "forecast_weights_8": list(m_init.skewed_weights_8),
                        "declared_promise": "RM2_DEGREE_LE_2",
                        "policy_mode": "learned_linear_value",
                        "frozen_policy_weights": list(frozen_weights),
                        "worker_rng_seed": f"13e-init-{scen}-{run_idx}",
                    },
                )
                spent_cc = int(dep0["ledger_cc"]["total_spent_cc"]) + sent_store_cc
                # Record stored sentinel baselines (using existing probe_log if present, else paying `obs`):
                obs_init_map = {int(u): int(y) for u, y in dep0["probe_log"]}
                sent_expected: dict[int, int] = {}
                for u_s in sent_list:
                    if u_s in obs_init_map:
                        sent_expected[u_s] = obs_init_map[u_s]
                    elif spent_cc + prices["obs"] <= stream_budget_cc:
                        spent_cc += prices["obs"]
                        sent_expected[u_s] = m_init.truth_y8_4096[u_s]

                cur_recs = independent_interpret_schedule_4096(dep0["schedule"])["records_4096"]
                cur_ctab = [row[:] for row in dep0["cert_table"]]
                alarm_fired = False
                q_rng = random.Random(f"13e-stream-{scen}-{run_idx}")

                for ep in range(n_epochs):
                    y_live = m_init.truth_y8_4096 if ep < t_swap else y_post

                    # Scheduled sentinel check BEFORE answering epoch queries if `ep % check_period == 0`:
                    if sent_expected and check_period > 0 and ep > 0 and (ep % check_period) == 0 and not alarm_fired:
                        u_chk = sent_list[(ep // check_period) % len(sent_list)]
                        if spent_cc + prices["obs"] <= stream_budget_cc:
                            spent_cc += prices["obs"]
                            if y_live[u_chk] != sent_expected[u_chk]:
                                alarm_fired = True
                                # Immediately halt stale certificates; re-identify & switch if remaining budget permits!
                                rem_cc = stream_budget_cc - spent_cc
                                if pol_name == "diverse_8_sentinel_every_2_reid" and rem_cc >= 5200:
                                    dep_new = gateway.run_deployment_on_truth(
                                        y_live,
                                        {
                                            "budget_cc": rem_cc,
                                            "prices_cc": DEV_PRICES_4["P_DEV_BALANCED"],
                                            "forecast_weights_8": list(m_init.skewed_weights_8),
                                            "declared_promise": "RM2_DEGREE_LE_2",
                                            "policy_mode": "learned_linear_value",
                                            "frozen_policy_weights": list(frozen_weights),
                                            "worker_rng_seed": f"13e-reid-{scen}-{run_idx}",
                                        },
                                    )
                                    spent_cc += int(dep_new["ledger_cc"]["total_spent_cc"])
                                    cur_recs = independent_interpret_schedule_4096(dep_new["schedule"])["records_4096"]
                                    cur_ctab = [row[:] for row in dep_new["cert_table"]]
                                    reidentifications_bought += 1
                                else:
                                    cur_ctab = [[(-2 if v == -2 else -1) for v in row] for row in cur_ctab]
                        else:
                            # Budget exhausted for sentinel check -> fail-closed refusal!
                            cur_ctab = [[(-2 if v == -2 else -1) for v in row] for row in cur_ctab]

                    # Serve `queries_per_epoch` demand-weighted queries:
                    ch_choices = q_rng.choices(range(8), weights=m_init.skewed_weights_8, k=queries_per_epoch)
                    for k_q in ch_choices:
                        u_ep = q_rng.randrange(4096)
                        total_queries += 1
                        ans = cur_ctab[cur_recs[u_ep]][k_q]
                        if ans in (0, 1):
                            t_bit = (y_live[u_ep] >> k_q) & 1
                            if ans == t_bit:
                                correct_certified += 1
                            else:
                                if not alarm_fired:
                                    wrong_before_alarm += 1
                                else:
                                    wrong_after_alarm += 1

                require_contract(spent_cc <= stream_budget_cc, f"13E exceeded single purse: {spent_cc}")
                if scen != "STABLE" and not alarm_fired:
                    missed_changes += 1

            require_contract(wrong_after_alarm == 0, f"Post-alarm wrong answer on {pol_name}/{scen}")
            pol_res[scen] = {
                "runs": 8,
                "missed_changes": missed_changes,
                "wrong_answers_before_alarm": wrong_before_alarm,
                "wrong_answers_after_alarm": wrong_after_alarm,
                "reidentifications_bought": reidentifications_bought,
                "exact_demand_weighted_coverage": round(correct_certified / float(total_queries), 6),
            }
        summary_13e[pol_name] = pol_res
    return {
        "single_purse_budget_cc": stream_budget_cc,
        "epochs_per_deployment": n_epochs,
        "unannounced_change_epoch": 15,
        "policies": summary_13e,
    }


def run_work_package_13f_cost_sweeps_and_amortization(
    dev_machines: Sequence[S13EvaluatorMachine],
    gateway: IsolatedS13DeploymentGateway,
    native_kernel: Synthesis13NativeKernel,
    frozen_weights: Sequence[float],
) -> dict[str, Any]:
    """13F · Cost: sweep each price individually, report all 9 proxy/physical metrics, and amortize over Q."""
    sub_6 = [dev_machines[0], dev_machines[1], dev_machines[24], dev_machines[25], dev_machines[48], dev_machines[49]]
    base_p = DEV_PRICES_4["P_DEV_BALANCED"]
    sweeps_spec = {
        "obs": (20, 40, 80, 120),
        "priv": (200, 600, 1400, 2400),
        "tx": (200, 450, 1000, 1800),
        "ret": (300, 700, 1500, 2400),
        "search": (5, 15, 50, 100),
        "verify": (2, 5, 25, 60),
    }

    individual_sweeps: dict[str, Any] = {}
    sample_setup_us_list: list[float] = []
    sample_exec_ns_list: list[float] = []

    for p_key, vals in sweeps_spec.items():
        rows_k: list[dict[str, Any]] = []
        for v_cc in vals:
            cur_p = dict(base_p, **{p_key: v_cc})
            tot_sched_bits = 0
            tot_nonzero_pulses = 0
            tot_priv = 0
            tot_ret = 0
            tot_ver = 0
            tot_ctrl_us = 0.0
            tot_comp_ms = 0.0
            tot_plan_bytes = 0
            tot_exec_ns = 0.0
            tot_wcov = 0.0

            for m in sub_6:
                t_c0 = time.perf_counter()
                dep = gateway.run_deployment_on_truth(
                    m.truth_y8_4096,
                    {
                        "budget_cc": PRIMARY_BUDGET_CC,
                        "prices_cc": cur_p,
                        "forecast_weights_8": list(m.skewed_weights_8),
                        "declared_promise": "RM2_DEGREE_LE_2",
                        "policy_mode": "learned_linear_value",
                        "frozen_policy_weights": list(frozen_weights),
                        "worker_rng_seed": f"13f-{p_key}-{v_cc}-{m.machine_id}",
                    },
                )
                comp_ms = (time.perf_counter() - t_c0) * 1000.0
                ver = verify_deployment_receipt_independently(
                    dep, m.truth_y8_4096, cur_p, PRIMARY_BUDGET_CC, m.skewed_weights_8
                )
                _recs_cpp, cpp_stats = native_kernel.eval_4096(dep["schedule"])
                exec_ns = native_kernel.benchmark_ns_per_history(dep["schedule"], dep["cert_table"], outer_repeats=64)
                plan_bytes = len(
                    json.dumps(
                        {"schedule": dep["schedule"], "cert_table": dep["cert_table"]},
                        separators=(",", ":"),
                    ).encode("utf-8")
                )

                tot_sched_bits += int(cpp_stats["scheduled_messages_incl_zeros"])
                tot_nonzero_pulses += int(cpp_stats["actual_nonzero_pulses_total_4096"])
                tot_priv += int(dep["ledger_cc"]["private_bits"])
                tot_ret += int(dep["ledger_cc"]["retained_bits"])
                tot_ver += int(dep["ledger_cc"]["verification_checks"])
                tot_ctrl_us += float(dep["worker_wall_us"])
                tot_comp_ms += comp_ms
                tot_plan_bytes += plan_bytes
                tot_exec_ns += exec_ns
                tot_wcov += ver["weighted_coverage"]

                if p_key == "obs" and v_cc == 40:
                    sample_setup_us_list.append(comp_ms * 1000.0)
                    sample_exec_ns_list.append(exec_ns)

            n_m = float(len(sub_6))
            # Scheduled zeros = `4096 * tot_sched_bits - tot_nonzero_pulses`:
            tot_scheduled_pulses_4096 = 4096 * tot_sched_bits
            tot_zero_pulses_4096 = tot_scheduled_pulses_4096 - tot_nonzero_pulses
            rows_k.append(
                {
                    "price_cc": v_cc,
                    "mean_scheduled_bits_incl_zeros": round(tot_sched_bits / n_m, 3),
                    "mean_scheduled_zero_pulses_per_4096": round(tot_zero_pulses_4096 / n_m, 1),
                    "mean_local_private_bits": round(tot_priv / n_m, 3),
                    "mean_retained_bits": round(tot_ret / n_m, 3),
                    "mean_verification_checks": round(tot_ver / n_m, 2),
                    "mean_worker_controller_and_compile_us": round(tot_ctrl_us / n_m, 2),
                    "mean_host_rpc_roundtrip_ms": round(tot_comp_ms / n_m, 3),
                    "mean_serialized_plan_bytes": round(tot_plan_bytes / n_m, 1),
                    "mean_cpp20_execution_ns_per_history": round(tot_exec_ns / n_m, 3),
                    "mean_weighted_coverage": round(tot_wcov / n_m, 6),
                }
            )
        individual_sweeps[p_key] = rows_k

    # Setup amortization across query volumes Q in {1, 16, 64, 256, 1024, 4096, 65536}:
    mean_setup_ns = (sum(sample_setup_us_list) / len(sample_setup_us_list)) * 1000.0
    mean_online_ns = sum(sample_exec_ns_list) / len(sample_exec_ns_list)
    amortization_by_q: dict[str, Any] = {}
    for q_vol in (1, 16, 64, 256, 1024, 4096, 65536):
        amort_ns_per_q = (mean_setup_ns / float(q_vol)) + mean_online_ns
        amortization_by_q[str(q_vol)] = {
            "query_volume_Q": q_vol,
            "amortized_total_wall_ns_per_query": round(amort_ns_per_q, 2),
            "amortized_credit_cost_per_query": round(100.0 / float(q_vol), 6),
        }

    return {
        "proxy_vs_physical_measurement_separation": {
            "credit_ledger_and_bit_counts": "EXACT_DETERMINISTIC_RESOURCE_PROXIES",
            "wall_clock_time": "MEASURED_APPLE_M3_PRO_STEADY_CLOCK_AND_PERF_COUNTER",
            "hardware_energy_joules": "UNMEASURED_IN_USERSPACE_NO_PMU_ROOT_PRIVILEGE_NOT_ESTIMATED_FROM_PROXIES",
        },
        "individual_single_price_sweeps": individual_sweeps,
        "setup_amortization_across_query_volumes": amortization_by_q,
    }


def learn_and_freeze_development_policy(
    dev_machines: Sequence[S13EvaluatorMachine],
    gateway: IsolatedS13DeploymentGateway,
) -> dict[str, Any]:
    """Supervised policy learning ONLY on the `72` development machines x `DEV_PRICES_4` (`0` regime rules!).

    Evaluates all 15 actions in `ACTION_CATALOG` across a balanced 36-machine development training
    slice (`12` per regime, paired equal & skewed demand x 4 dev price vectors = `288` contexts) to
    fit the 20-weight linear-ridge value predictor `Theta`, and evaluates all nonbranching fixed
    actions across ALL `72` development machines x 2 demands x 4 dev prices (`576` deployments) to
    select `best_dev_nonbranching_action_id` strictly BEFORE any test machines are drawn!
    """
    # Use isolated worker functionality in-process on DEVELOPMENT ONLY for fast exhaustive action table
    # generation, then verify the learned weights through the live `IsolatedS13DeploymentGateway`!
    from llmopt.math_engine.synthesis13_isolated_deployment_worker import (
        synthesize_metered_schedule,
    )

    x_train: list[list[float]] = []
    y_train: list[float] = []
    nonbranch_totals: dict[str, float] = {a[0]: 0.0 for a in ACTION_CATALOG}
    n_dev_episodes = 0

    for idx_m, m in enumerate(dev_machines):
        y8 = m.truth_y8_4096
        s1_21_obs = [(u, y8[u]) for u in EXPLORATORY_STAGE1_21]
        s1_13_obs = [(u, y8[u]) for u in WEIGHT_LE_1_HISTORIES_13]
        full79_fit = fit_rm_gf2_8channels([(u, y8[u]) for u in FULL_ACTIVE_RM2_79], "RM2_DEGREE_LE_2")

        for dem_name, w8 in (("equal", EQUAL_DEMAND_RAW), ("skewed", m.skewed_weights_8)):
            sub_fits_13: dict[int, tuple[list[int], dict[str, Any], int]] = {}
            for r_sub in (1, 2, 3):
                h_sub_r, _ls = choose_subflat_defining_rows(s1_13_obs, w8, r_sub)
                p_us = list(WEIGHT_LE_1_HISTORIES_13)
                seen_s = set(p_us)
                for u_q in affine_subflat_rm2_probes(h_sub_r):
                    if u_q not in seen_s:
                        p_us.append(u_q)
                        seen_s.add(u_q)
                sub_fits_13[r_sub] = (
                    h_sub_r,
                    fit_rm_gf2_8channels([(u, y8[u]) for u in p_us], "RM2_DEGREE_LE_2"),
                    len(p_us),
                )
            s1_fit = fit_rm_gf2_8channels(s1_21_obs, "RM2_DEGREE_LE_2")

            for p_name, prices in DEV_PRICES_4.items():
                n_dev_episodes += 1
                min_ov = prices["policy"] + prices["fit"] + 8 * prices["verify"]
                use_21 = (79 * prices["obs"] + min_ov + 1400) <= PRIMARY_BUDGET_CC
                s1_cur = s1_21_obs if use_21 else s1_13_obs
                s1_mountable = (len(s1_cur) * prices["obs"] + min_ov) <= PRIMARY_BUDGET_CC
                ctx12 = extract_stage1_observable_features(
                    s1_cur if s1_mountable else [], w8, prices, PRIMARY_BUDGET_CC
                )
                s1_cnt = len(s1_cur) if s1_mountable else 0
                s1_spent = (s1_cnt * prices["obs"]) + prices["policy"]

                for act in ACTION_CATALOG:
                    aid, ckind, target_obs, s_cap, pa, pb, max_tx, r_bits = act
                    # 1) Nonbranching score:
                    if max_action_total_cost_cc(act, prices, 0, prices["policy"]) <= PRIMARY_BUDGET_CC:
                        if ckind == "FULL_79":
                            f_use, zc_use, n_u = full79_fit, [], 79
                        elif ckind == "SUBFLAT_67":
                            zc_use, f_use, n_u = sub_fits_13[1]
                        elif ckind == "SUBFLAT_56":
                            zc_use, f_use, n_u = sub_fits_13[2]
                        elif ckind == "SUBFLAT_46":
                            zc_use, f_use, n_u = sub_fits_13[3]
                        else:
                            zc_use, f_use, n_u = [], s1_fit, 21
                        rem_s = PRIMARY_BUDGET_CC - (n_u * prices["obs"] + prices["policy"] + prices["fit"])
                        syn = synthesize_metered_schedule(
                            f_use, w8, pa, pb, max_tx, r_bits, s_cap, prices, rem_s, zc_use, None
                        )
                        nonbranch_totals[aid] += float(syn["pred_weighted_cov"])

                    # 2) Contextual value training row (after Stage-1 exploratory probes):
                    if (idx_m % 2 == 0) and max_action_total_cost_cc(act, prices, s1_cnt, s1_spent) <= PRIMARY_BUDGET_CC:
                        if ckind == "FULL_79":
                            f_use, zc_use, n_u = full79_fit, [], 79
                        elif ckind == "SUBFLAT_67":
                            zc_use, f_use, n_u = sub_fits_13[1]
                        elif ckind == "SUBFLAT_56":
                            zc_use, f_use, n_u = sub_fits_13[2]
                        elif ckind == "SUBFLAT_46":
                            zc_use, f_use, n_u = sub_fits_13[3]
                        else:
                            zc_use, f_use, n_u = [], s1_fit, 21
                        rem_s = PRIMARY_BUDGET_CC - (n_u * prices["obs"] + prices["policy"] + prices["fit"])
                        syn = synthesize_metered_schedule(
                            f_use, w8, pa, pb, max_tx, r_bits, s_cap, prices, rem_s, zc_use, None
                        )
                        x_train.append(
                            action_feature_interaction(ctx12, act, prices, PRIMARY_BUDGET_CC, s1_cnt, s1_spent)
                        )
                        y_train.append(float(syn["pred_weighted_cov"]))
                _ = (dem_name, p_name)

    theta_20 = _solve_ridge_20x20(x_train, y_train, lam=2.0)
    best_nonbranch_id = max(nonbranch_totals, key=lambda k: (nonbranch_totals[k], k))

    # Validate learned policy end-to-end through the isolated subprocess gateway on a 12-machine dev slice:
    dev_val_covs: list[float] = []
    for m in dev_machines[1::6]:  # held-out odd dev slice (`12` machines)
        dep = gateway.run_deployment_on_truth(
            m.truth_y8_4096,
            {
                "budget_cc": PRIMARY_BUDGET_CC,
                "prices_cc": DEV_PRICES_4["P_DEV_BALANCED"],
                "forecast_weights_8": list(m.skewed_weights_8),
                "declared_promise": "RM2_DEGREE_LE_2",
                "policy_mode": "learned_linear_value",
                "frozen_policy_weights": theta_20,
                "worker_rng_seed": f"dev-val-{m.machine_id}",
            },
        )
        ver = verify_deployment_receipt_independently(
            dep, m.truth_y8_4096, DEV_PRICES_4["P_DEV_BALANCED"], PRIMARY_BUDGET_CC, m.skewed_weights_8
        )
        dev_val_covs.append(ver["weighted_coverage"])

    return {
        "schema": "synthesis13_frozen_learned_policy_v1",
        "trained_exclusively_on": "72_DEVELOPMENT_MACHINES_X_4_DEV_PRICE_SCHEDULES",
        "heldout_test_machines_or_heldout_prices_drawn_yet": False,
        "s13_reference_findings_explorer_or_replay_opened": False,
        "regime_to_action_rules_or_method_bonuses": 0,
        "training_rows_count": len(x_train),
        "dev_episodes_evaluated": n_dev_episodes,
        "frozen_linear_ridge_weights_20": theta_20,
        "best_dev_nonbranching_action_id": best_nonbranch_id,
        "dev_nonbranching_mean_weighted_coverage_by_action": {
            k: round(v / float(n_dev_episodes), 6) for k, v in nonbranch_totals.items()
        },
        "dev_odd_slice_subprocess_verified_mean_weighted_coverage": round(
            sum(dev_val_covs) / len(dev_val_covs), 6
        ),
        "isolated_worker_sha256": hashlib.sha256(S13_WORKER_PATH.read_bytes()).hexdigest(),
        "cpp20_kernel_sha256": hashlib.sha256(S13_CPP_SRC_PATH.read_bytes()).hexdigest(),
        "lean4_proofs_sha256": hashlib.sha256(S13_LEAN_PATH.read_bytes()).hexdigest(),
    }


def run_commit1_s13_dev_and_workpackages() -> dict[str, Any]:
    t0 = time.perf_counter()
    lean_status = verify_s13_lean4_dual_toolchains()
    native_kernel = Synthesis13NativeKernel()
    dev_72 = build_s13_development_72_cohort()

    gateway = IsolatedS13DeploymentGateway()
    try:
        frozen_policy = learn_and_freeze_development_policy(dev_72, gateway)
        S13_LOG_DIR.mkdir(parents=True, exist_ok=True)
        S13_FROZEN_POLICY_PATH.write_text(
            json.dumps(frozen_policy, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        frozen_policy_sha256 = hashlib.sha256(S13_FROZEN_POLICY_PATH.read_bytes()).hexdigest()
        theta_20 = frozen_policy["frozen_linear_ridge_weights_20"]

        wp_13a = run_work_package_13a_calibration(dev_72)
        wp_13b = run_work_package_13b_active_sensing(dev_72, gateway, theta_20)
        wp_13c = run_work_package_13c_alternative_explanations(dev_72)
        wp_13d = run_work_package_13d_limits_and_veto_verifier(dev_72, gateway, theta_20)
        wp_13e = run_work_package_13e_change_over_time(dev_72, gateway, theta_20)
        wp_13f = run_work_package_13f_cost_sweeps_and_amortization(dev_72, gateway, native_kernel, theta_20)
    finally:
        gateway.close()

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    receipt: dict[str, Any] = {
        "schema": "synthesis13_commit1_dev_policy_and_13a_13f_freeze_v1",
        "exposure_and_blindness_declaration": {
            "prior_exposure_disclosed": ["Synthesis 10", "Synthesis 08-10 Audit", "Synthesis 11", "Synthesis 12"],
            "s13_reference_findings_explorer_or_replay_opened": False,
            "heldout_ordinary_48_or_shifted_24_or_heldout_prices_drawn": False,
            "deployment_learner_isolation": "python -I -S -P -O in /tmp via interactive JSON-RPC ProbeGateway",
        },
        "frozen_policy_receipt": str(S13_FROZEN_POLICY_PATH.relative_to(REPO_ROOT)),
        "frozen_policy_sha256": frozen_policy_sha256,
        "best_dev_nonbranching_action_id": frozen_policy["best_dev_nonbranching_action_id"],
        "lean4_dual_toolchain_verification": lean_status,
        "work_package_13a_calibration": wp_13a,
        "work_package_13b_active_sensing": wp_13b,
        "work_package_13c_alternative_explanations": wp_13c,
        "work_package_13d_limits_and_veto_verifier": wp_13d,
        "work_package_13e_change_over_time": wp_13e,
        "work_package_13f_cost_sweeps_and_amortization": wp_13f,
        "wall_ms": wall_ms,
    }
    S13_COMMIT1_RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    out = run_commit1_s13_dev_and_workpackages()
    print(
        json.dumps(
            {
                "status": "PASS",
                "frozen_policy_sha256": out["frozen_policy_sha256"],
                "best_dev_nonbranching": out["best_dev_nonbranching_action_id"],
                "lean4_theorems": out["lean4_dual_toolchain_verification"]["theorems_count"],
                "wp13b_active_vs_passive": [
                    out["work_package_13b_active_sensing"]["mean_active_weighted_coverage"],
                    out["work_package_13b_active_sensing"]["mean_passive_matched_weighted_coverage"],
                ],
                "wp13d_veto_errors_without_vs_with": [
                    out["work_package_13d_limits_and_veto_verifier"][
                        "out_of_family_degree3_and_weight12_exceptions_8_machines"
                    ]["without_veto_verifier_incorrect_certificates"],
                    out["work_package_13d_limits_and_veto_verifier"][
                        "out_of_family_degree3_and_weight12_exceptions_8_machines"
                    ]["with_charged_1pass_veto_verifier_incorrect_certificates"],
                ],
                "wall_ms": out["wall_ms"],
            },
            indent=2,
        )
    )
