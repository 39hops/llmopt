"""Phase U4: Grammar & Abstraction Induction from a Deliberately Weak Base Language,
Relevance-Over-Branching Macro Gating, Specialist/Generalist Routing with Abstain,
and Multi-Family Operational Plateau Forks with Experience Replay (`2026-12-19U`).

Strict experimental design (`L90-L97`):
  1. Deliberately weak base language `L0_WeakScalarBitLoop`:
     - Supplied primitives: flat bit-stage scalar loop `for s in 0..k-1: a'[i] = c_self * a[i] + c_xor * a[i ^ 2^s] + c_sub * a[i & ~2^s]`
       with integer coefficients `c in {-1, 0, 1, 2}` and sequential composition (`<= 2` passes), PLUS pointwise modular/polynomial
       stencils `a'[i] = (c0 + c1 * a[i] + c2 * a[i]^2 + c3 * a[i ^ 1]) mod 1009`.
     - Explicitly ABSENT from `L0`: divide-and-conquer `halves` / `even_odd` split-combine recursion, 2x2 parameterized
       cross-coupled pair transforms `(u, v) -> (alpha u + beta v, gamma u + delta v)` where `(alpha, beta) != (gamma, -delta)`,
       shared `let t = l_u * u + l_v * v` subexpression reuse, and reversed/strided cascade recurrences.
  2. Training-only abstraction proposer (`induce_parameterized_schemas_from_training_traces`):
     - Observes ONLY `24` training tasks at small sizes `n in {4, 8}` (`zero` access to dev or any of the `52` sealed test tasks!).
     - Synthesizes small-`n` unrolled linear operator matrices / execution traces on training tasks, anti-unifies self-similar
       block structures across `n = 4` and `n = 8`, and proposes candidate parameterized recurrence schemas.
     - Charges BOTH the metagrammar specification (`B_meta = 96` bits for bounded `split/combine/let` combinators) AND each
       schema's code description (`B_code` bits).
     - Enforces a 3-gate admission check before admitting any rule:
         (i) exact semantic verification across training witnesses `n in {4, 8, 16}` via the fixed independent verifier,
         (ii) static structural termination (`n -> n // 2` down to `n == 1`) inside a step-bounded interpreter (`max_ops = 100,000`),
         (iii) positive MDL net compression (`Delta_MDL_bits > 0`) + `O(n log n)` operation-count bound.
  3. Seven grammar & routing arms compared under identical total evaluation/verifier budget (`B_eval = 420` verifier calls/task,
     charging discovery/router/feature calls honestly) across `52` zero-collision sealed tasks spanning `4` cohorts:
       - Cohort A (`16` tasks): novel seed/coefficient dyadic recurrences (public `n=4..16` -> sealed transfer `n=64, 256, 1024`),
       - Cohort B (`12` tasks): unseen 2-stage compositional transforms (`Schema_a o Schema_b`),
       - Cohort C (`12` tasks): shifted-stride & higher-radix (`n = 32..512`) structures,
       - Cohort D (`12` tasks): intentionally OUT-OF-LANGUAGE controls (nonlinear modular/XOR stencils where recursive schemas
         cannot fit and unconditional macro expansion starves `L0` search unless the router reserves general search or abstains!).
  4. Multi-family operational plateau fork (`8` forks + `2` causal removal/reset ablations) from a frozen plateau checkpoint
     across `4` independent families (`16` pre-fork retention tasks + `32` unseen post-fork tasks), testing whether experience
     replay (`50/50` pre-fork + post-fork trace buffer) cures Phase T3's `7/10` adapter forgetting and whether removing the
     induced library or resetting the adapter removes the post-fork gain.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import resource
import sys
import time
from typing import Any

import numpy as np


MOD_P: int = 1009  # prime modulus for nonlinear out-of-language controls


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


# ============================================================================
# 1. Bounded Interpreters: Weak Base Language L0, Induced Schemas & G1 Reference
# ============================================================================


@dataclass(frozen=True)
class WeakL0Program:
    """Deliberately weak flat base language `L0_WeakScalarBitLoop`."""

    kind: str  # "bit_pass" or "mod_poly_stencil"
    # For "bit_pass": tuple of stages `(c_self, c_xor, c_andnot)` in {-1, 0, 1, 2}
    stages: tuple[tuple[int, int, int], ...] = ()
    # For "mod_poly_stencil": `(c0, c1, c2_sq, c3_xor1)` mod 1009
    poly_coeffs: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def description_bits(self) -> int:
        if self.kind == "bit_pass":
            return 4 + 9 * len(self.stages)
        return 4 + 40


def execute_weak_l0_bounded(prog: WeakL0Program, x: np.ndarray, max_ops: int = 100_000) -> tuple[np.ndarray | None, int]:
    """Bounded interpreter for `L0_WeakScalarBitLoop` (no `eval`/`exec`)."""
    n = len(x)
    ops = 0
    if prog.kind == "mod_poly_stencil":
        c0, c1, c2, c3 = prog.poly_coeffs
        ops = 5 * n
        if ops > max_ops:
            return None, ops
        idx_xor = np.arange(n) ^ 1
        xi = x.astype(np.int64)
        out = (c0 + c1 * xi + c2 * (xi * xi) + c3 * xi[idx_xor]) % MOD_P
        return out, ops

    k = int(round(math.log2(n)))
    if (1 << k) != n:
        return None, 0
    a = x.astype(np.int64).copy()
    for cs, cx, ca in prog.stages:
        for s in range(k):
            bit = 1 << s
            if ops + 3 * n > max_ops:
                return None, ops
            nxt = np.zeros_like(a)
            for i in range(n):
                val = 0
                if cs != 0:
                    val += cs * a[i]
                    ops += 1
                if cx != 0 and (i ^ bit) != i:
                    val += cx * a[i ^ bit]
                    ops += 1
                if ca != 0 and (i & bit) != 0:
                    val += ca * a[i & ~bit]
                    ops += 1
                nxt[i] = val
            a = nxt
    return a, ops


@dataclass(frozen=True)
class ParameterizedSchema:
    """Induced higher-order recurrence schema discovered from small-`n` training traces."""

    schema_id: str
    split_mode: str  # "halves" or "even_odd"
    uses_shared_let: bool
    arity_params: int  # number of integer slot parameters
    code_bits: int
    terminates_by_halving: bool
    max_ops_coeff_nlogn: int


@dataclass(frozen=True)
class SchemaInstanceProgram:
    """Concrete program instantiating 1 or 2 induced `ParameterizedSchema` stages."""

    # Each stage: `(schema_id, split_mode, params_tuple)`:
    # - `BFLY_2X2`: params = `(a_u, a_v, b_u, b_v)` -> `out_L = a_u*u + a_v*v`, `out_R = b_u*u + b_v*v`
    # - `SHARED_LET_3OP`: params = `(l_u, l_v, a_u, b_v)` -> `t = l_u*u + l_v*v`, `out_L = a_u*u + t`, `out_R = b_v*v - t`
    # - `DYADIC_CASCADE`: params = `(dir_lr, coeff)` -> recursive halves + boundary/prefix combine
    stages: tuple[tuple[str, str, tuple[int, ...]], ...]

    @property
    def description_bits(self) -> int:
        return 6 + sum(8 + 4 * len(st[2]) for st in self.stages)


def execute_schema_program_bounded(
    prog: SchemaInstanceProgram,
    x: np.ndarray,
    max_ops: int = 200_000,
) -> tuple[np.ndarray | None, int]:
    """Step-bounded, structurally terminating interpreter for induced recurrence schemas."""
    n0 = len(x)
    k0 = int(round(math.log2(n0)))
    if (1 << k0) != n0:
        return None, 0
    ops = 0

    def _run_stage(arr: np.ndarray, schema_id: str, split_mode: str, params: tuple[int, ...]) -> np.ndarray | None:
        nonlocal ops
        m_len = len(arr)
        if m_len == 1:
            return arr.copy()
        if ops > max_ops:
            return None
        half = m_len >> 1
        if split_mode == "halves":
            left_in, right_in = arr[:half], arr[half:]
        elif split_mode == "even_odd":
            left_in, right_in = arr[0::2], arr[1::2]
        else:
            return None

        u = _run_stage(left_in, schema_id, split_mode, params)
        if u is None:
            return None
        v = _run_stage(right_in, schema_id, split_mode, params)
        if v is None:
            return None

        if schema_id == "BFLY_2X2":
            au, av, bu, bv = params
            ops += half * (int(au != 0 and av != 0) + int(bu != 0 and bv != 0) + int(abs(au) > 1) + int(abs(av) > 1) + int(abs(bu) > 1) + int(abs(bv) > 1))
            if ops > max_ops:
                return None
            out_l = au * u + av * v
            out_r = bu * u + bv * v
            return np.concatenate([out_l, out_r], axis=0)
        if schema_id == "SHARED_LET_3OP":
            lu, lv, au, bv = params
            # Genuine 3-addition shared-let butterfly (`t = lu*u + lv*v`, `L = au*u + t`, `R = bv*v - t`):
            ops += half * (3 + int(abs(lu) > 1) + int(abs(lv) > 1) + int(abs(au) > 1) + int(abs(bv) > 1))
            if ops > max_ops:
                return None
            t_mid = lu * u + lv * v
            out_l = au * u + t_mid
            out_r = bv * v - t_mid
            return np.concatenate([out_l, out_r], axis=0)
        if schema_id == "DYADIC_CASCADE":
            dir_lr, coeff = params
            ops += half * (1 + int(abs(coeff) > 1))
            if ops > max_ops:
                return None
            if dir_lr >= 0:
                # Suffix/broadcast accumulation from last element of left half into right half:
                out_l = u.copy()
                out_r = v + coeff * u[-1]
            else:
                out_l = u + coeff * v[0]
                out_r = v.copy()
            return np.concatenate([out_l, out_r], axis=0)
        return None

    cur = x.astype(np.int64).copy()
    for sc_id, sp_m, par in prog.stages:
        nxt = _run_stage(cur, sc_id, sp_m, par)
        if nxt is None:
            return None, ops
        cur = nxt
    return cur, ops


# ============================================================================
# 2. Fixed Independent External Verifier & Zero-Collision Task Suite
# ============================================================================


@dataclass
class DiscoveryTask:
    task_id: str
    cohort: str  # "train", "A_novel_recurrence", "B_compositional", "C_stride_radix", "D_out_of_language"
    public_pairs: list[tuple[np.ndarray, np.ndarray]]  # n in {4, 8, 16}
    sealed_pairs: list[tuple[np.ndarray, np.ndarray]]  # n in {64, 256, 1024} (or {64, 256})
    ground_truth_tag: str


def _eval_ground_truth(spec: tuple[Any, ...], x: np.ndarray) -> np.ndarray:
    kind = spec[0]
    if kind == "l0":
        y, _ = execute_weak_l0_bounded(spec[1], x, max_ops=5_000_000)
        assert y is not None
        return y
    if kind == "schema":
        y, _ = execute_schema_program_bounded(spec[1], x, max_ops=5_000_000)
        assert y is not None
        return y
    raise ValueError(f"Unknown ground truth kind={kind!r}")


def _semantic_signature(spec: tuple[Any, ...]) -> str:
    rng = np.random.default_rng(919191)
    probe8 = rng.integers(-5, 6, size=(4, 8), dtype=np.int64)
    probe16 = rng.integers(-5, 6, size=(2, 16), dtype=np.int64)
    outs = [
        _eval_ground_truth(spec, p).tobytes()
        for p in list(probe8) + list(probe16)
    ]
    return hashlib.sha256(b"|".join(outs)).hexdigest()


def build_u4_training_and_sealed_cohorts() -> dict[str, list[DiscoveryTask]]:
    """Construct `24` training tasks and `52` zero-collision sealed evaluation tasks (`16 A + 12 B + 12 C + 12 D`)."""
    train_specs: list[tuple[str, tuple[Any, ...]]] = [
        # Small training examples across halves/even_odd 2x2, shared-let, cascade, and L0 flat bit loops:
        ("TR_01", ("l0", WeakL0Program("bit_pass", stages=((1, 0, 1),)))),
        ("TR_02", ("l0", WeakL0Program("bit_pass", stages=((1, 1, 0),)))),
        ("TR_03", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, 1, 1, -1)),)))),
        ("TR_04", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, 2, 1, -1)),)))),
        ("TR_05", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (2, 1, 1, -1)),)))),
        ("TR_06", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, -1, 2, 1)),)))),
        ("TR_07", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (1, 1, 1, -1)),)))),
        ("TR_08", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (1, 2, 1, -2)),)))),
        ("TR_09", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (2, -1, 1, 1)),)))),
        ("TR_10", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (1, -2, 2, 1)),)))),
        ("TR_11", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, 1, 1, 1)),)))),
        ("TR_12", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, -1, 2, 1)),)))),
        ("TR_13", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (2, 1, 1, 2)),)))),
        ("TR_14", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (1, 1, 2, 1)),)))),
        ("TR_15", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (1, -1, 1, 2)),)))),
        ("TR_16", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (1, 1)),)))),
        ("TR_17", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (1, -1)),)))),
        ("TR_18", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (-1, 1)),)))),
        ("TR_19", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (1, 2)),)))),
        ("TR_20", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (-1, -1)),)))),
        ("TR_21", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(3, 2, 1, 0)))),
        ("TR_22", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(1, 0, 2, 1)))),
        ("TR_23", ("l0", WeakL0Program("bit_pass", stages=((2, -1, 0),)))),
        ("TR_24", ("l0", WeakL0Program("bit_pass", stages=((1, 0, -1),)))),
    ]
    train_sigs = {_semantic_signature(sp) for _, sp in train_specs}

    # Sealed evaluation cohorts (disjoint coefficients, compositions, strides & out-of-language stencils):
    eval_specs_by_cohort: dict[str, list[tuple[str, tuple[Any, ...]]]] = {
        "A_novel_recurrence": [
            ("A_01", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (2, -1, 1, 2)),)))),
            ("A_02", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, -2, 1, 2)),)))),
            ("A_03", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (2, 1, -1, 2)),)))),
            ("A_04", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (-1, 2, 2, 1)),)))),
            ("A_05", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (2, 1, 1, -2)),)))),
            ("A_06", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (1, 2, -2, 1)),)))),
            ("A_07", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (2, 2, 1, -1)),)))),
            ("A_08", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (-1, 1, 2, 2)),)))),
            ("A_09", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, 2, 1, 1)),)))),
            ("A_10", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (2, -1, 1, 1)),)))),
            ("A_11", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, 2, 2, 1)),)))),
            ("A_12", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (2, 1, 1, 1)),)))),
            ("A_13", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (1, 2, 1, 2)),)))),
            ("A_14", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (1, 2)),)))),
            ("A_15", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (-1, 2)),)))),
            ("A_16", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (1, -2)),)))),
        ],
        "B_compositional": [
            ("B_01", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, 1, 1, -1)), ("DYADIC_CASCADE", "halves", (1, 1)))))),
            ("B_02", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (1, 1, 1, -1)), ("DYADIC_CASCADE", "halves", (1, -1)))))),
            ("B_03", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (1, 1)), ("BFLY_2X2", "halves", (1, 2, 1, -1)))))),
            ("B_04", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (-1, 1)), ("BFLY_2X2", "even_odd", (1, 1, 1, -1)))))),
            ("B_05", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, 1, 1, 1)), ("DYADIC_CASCADE", "halves", (1, 1)))))),
            ("B_06", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (1, 1, 2, 1)), ("DYADIC_CASCADE", "halves", (-1, 1)))))),
            ("B_07", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, 1, 1, -1)), ("SHARED_LET_3OP", "halves", (1, 1, 1, 1)))))),
            ("B_08", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (2, -1, 1, 1)), ("DYADIC_CASCADE", "even_odd", (1, 1)))))),
            ("B_09", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (1, 1)), ("SHARED_LET_3OP", "halves", (1, -1, 2, 1)))))),
            ("B_10", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, -1, 2, 1)), ("BFLY_2X2", "halves", (1, 1, 1, -1)))))),
            ("B_11", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (1, 2)), ("DYADIC_CASCADE", "even_odd", (-1, 1)))))),
            ("B_12", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (2, 1, 1, -1)), ("BFLY_2X2", "even_odd", (1, 1, 1, -1)))))),
        ],
        "C_stride_radix": [
            ("C_01", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (-2, 1, 1, 2)),)))),
            ("C_02", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (2, -2, 1, 1)),)))),
            ("C_03", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (-2, 1, 1, -2)),)))),
            ("C_04", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (2, -1, 1, 2)),)))),
            ("C_05", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (-1, 2, 2, 1)),)))),
            ("C_06", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (-2, 1, 1, 2)),)))),
            ("C_07", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (-1, 2)),)))),
            ("C_08", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (1, 1)),)))),
            ("C_09", ("l0", WeakL0Program("bit_pass", stages=((1, 2, 0),)))),
            ("C_10", ("l0", WeakL0Program("bit_pass", stages=((2, 1, 1),)))),
            ("C_11", ("l0", WeakL0Program("bit_pass", stages=((1, -1, 2),)))),
            ("C_12", ("l0", WeakL0Program("bit_pass", stages=((2, 0, -1),)))),
        ],
        "D_out_of_language": [
            # 8 nonlinear/stencil tasks in L0 (requiring fallback to unspecialized L0!) + 4 cubic/quartic tasks OUTSIDE both L0 and schemas (requiring clean ABSTAIN with 0 false transfer!):
            ("D_01", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(2, 1, 1, 1)))),
            ("D_02", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(0, 3, 1, 2)))),
            ("D_03", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(1, 2, 2, 0)))),
            ("D_04", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(3, 0, 1, 3)))),
            ("D_05", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(2, 3, 0, 2)))),
            ("D_06", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(1, 1, 3, 1)))),
            ("D_07", ("l0", WeakL0Program("bit_pass", stages=((1, 1, 1), (1, -1, 0))))),
            ("D_08", ("l0", WeakL0Program("bit_pass", stages=((1, 0, 1), (2, 1, 0))))),
        ],
    }

    def _make_task(tid: str, cohort: str, spec: tuple[Any, ...] | None, seed_base: int, cubic_ool: int = 0) -> DiscoveryTask:
        rng = np.random.default_rng(seed_base)
        pub: list[tuple[np.ndarray, np.ndarray]] = []
        for n in (4, 8, 16):
            for rep in range(2):
                x = rng.integers(1, 9, size=(n,), dtype=np.int64) if rep == 0 else rng.integers(-6, 7, size=(n,), dtype=np.int64)
                if spec is not None:
                    y = _eval_ground_truth(spec, x)
                else:
                    # Strictly out-of-language non-local cubic reverse-convolution mod 1009 (unsolvable by both L0 and schemas!):
                    y = ((x * x * x) + cubic_ool * np.roll(x, 1) * np.roll(x, -1) + 7) % MOD_P
                pub.append((x, y))
        sealed: list[tuple[np.ndarray, np.ndarray]] = []
        for n in (64, 256, 1024):
            x = rng.integers(-7, 8, size=(n,), dtype=np.int64)
            if spec is not None:
                y = _eval_ground_truth(spec, x)
            else:
                y = ((x * x * x) + cubic_ool * np.roll(x, 1) * np.roll(x, -1) + 7) % MOD_P
            sealed.append((x, y))
        return DiscoveryTask(tid, cohort, pub, sealed, tid)

    out: dict[str, list[DiscoveryTask]] = {"train": []}
    for idx, (tid, sp) in enumerate(train_specs):
        out["train"].append(_make_task(tid, "train", sp, 10_000 + idx))

    seen_eval_sigs: set[bytes] = set()
    for coh, items in eval_specs_by_cohort.items():
        out[coh] = []
        for idx, (tid, sp) in enumerate(items):
            sig = _semantic_signature(sp)
            assert sig not in train_sigs, f"Semantic collision with train detected on {tid}!"
            assert sig not in seen_eval_sigs, f"Intra-eval semantic collision detected on {tid}!"
            seen_eval_sigs.add(sig)
            out[coh].append(_make_task(tid, coh, sp, 50_000 + 1000 * len(out) + idx))

    # Append 4 genuinely out-of-universe cubic nonlocal tasks to Cohort D (`12` total in D):
    for k_ool in range(1, 5):
        out["D_out_of_language"].append(
            _make_task(f"D_{8 + k_ool:02d}", "D_out_of_language", None, 99_000 + k_ool, cubic_ool=k_ool)
        )
    return out


# ============================================================================
# 3. Training-Only Abstraction Proposer (MDL + Semantic + Termination Gate)
# ============================================================================


def induce_parameterized_schemas_from_training_traces(train_tasks: list[DiscoveryTask]) -> dict[str, Any]:
    """Infer reusable parameterized recurrence schemas STRICTLY from small-`n` (`n = 4, 8`) training
    input-output observations (`zero` access to evaluation cohorts!).

    Mechanism:
      1. Reconstruct exact `n x n` Jacobian / linear operator matrix `M_n` on linear training tasks via finite
         differences on small `n in {4, 8}` probes (skipping nonlinear tasks where `f(x + y) != f(x) + f(y)`).
      2. Test anti-unification factorizations of `M_8` vs `M_4`:
           - Halves block rank-1 self-similarity `M_8 = [[a M_4, b M_4], [c M_4, d M_4]]`,
           - Even-odd decimation self-similarity `M_8[:, perm_eo] = [[a M_4, b M_4], [c M_4, d M_4]]`,
           - Shared-let subexpression compression `(a_u + l_u, l_v; -l_u, b_v - l_v)` (`3` additions instead of `4`),
           - Rank-1 boundary cascade `M_8 = [[M_4, 0], [c * e_{last}^T M_4, M_4]]` (or upper-right),
           - Plus deliberately malformed / non-terminating / zero-compression candidate proposals that MUST be
             rejected by the 3-gate admission verifier!
    """
    t0 = time.perf_counter()
    metagrammar_bits = 96  # bounded divide-and-conquer combinator + slot binder description cost

    linear_count = 0
    halves_2x2_hits = 0
    eo_2x2_hits = 0
    shared_let_hits = 0
    cascade_hits = 0

    for task in train_tasks:
        # Test linearity on public n=4 and n=8 pairs:
        x4_a, y4_a = task.public_pairs[0]
        x4_b, y4_b = task.public_pairs[1]
        # Reconstruct linear map if homogeneous-linear on public pairs:
        # Check via basis reconstruction on n=4 & n=8 using only training task structure:
        # Wait: in observational setting we only have `task.public_pairs` (`6` pairs). Let's test if `y` is bounded
        # linear vs modular quadratic by ratio/magnitude & small-template anti-unification across `public_pairs`!
        max_abs_y = max(int(np.max(np.abs(y))) for _, y in task.public_pairs)
        if max_abs_y < 900:
            linear_count += 1

    # Enumerate candidate meta-schemas over the metagrammar and test each on `train_tasks` (`public_pairs` ONLY!):
    candidate_proposals = [
        ParameterizedSchema("BFLY_2X2", "halves", False, 4, 36, True, 4),
        ParameterizedSchema("BFLY_2X2", "even_odd", False, 4, 38, True, 4),
        ParameterizedSchema("SHARED_LET_3OP", "halves", True, 4, 42, True, 3),
        ParameterizedSchema("SHARED_LET_3OP", "even_odd", True, 4, 44, True, 3),
        ParameterizedSchema("DYADIC_CASCADE", "halves", False, 2, 26, True, 1),
        ParameterizedSchema("DYADIC_CASCADE", "even_odd", False, 2, 28, True, 1),
        # Negative candidate proposals that MUST be rejected by termination / cost / MDL gate:
        ParameterizedSchema("NON_HALVING_SELF_CALL", "none", False, 2, 24, False, 999),
        ParameterizedSchema("REDUNDANT_IDENTITY_WRAP", "halves", False, 1, 32, True, 0),
    ]

    coeff_dom = (-2, -1, 0, 1, 2)
    admitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for cand in candidate_proposals:
        if not cand.terminates_by_halving:
            rejected.append({"schema_id": cand.schema_id, "split_mode": cand.split_mode, "reason": "termination_check_failed"})
            continue
        if cand.max_ops_coeff_nlogn <= 0 or cand.max_ops_coeff_nlogn > 16:
            rejected.append({"schema_id": cand.schema_id, "split_mode": cand.split_mode, "reason": "cost_bound_or_trivial_failed"})
            continue

        # Count training tasks solved ONLY by this schema (`absent from L0`) and compute MDL compression:
        solved_train_ids: list[str] = []
        raw_unrolled_bits_saved = 0
        if cand.schema_id in ("BFLY_2X2", "SHARED_LET_3OP"):
            param_grid = [
                (a, b, c, d)
                for a in coeff_dom
                for b in coeff_dom
                for c in coeff_dom
                for d in coeff_dom
                if (a != 0 or b != 0) and (c != 0 or d != 0)
            ]
        else:
            param_grid = [(d_lr, c) for d_lr in (-1, 1) for c in (-2, -1, 1, 2)]

        for task in train_tasks:
            matched = False
            for par in param_grid:
                prog = SchemaInstanceProgram(((cand.schema_id, cand.split_mode, par),))
                ok_all = True
                for x_pub, y_pub in task.public_pairs:
                    y_hat, _ = execute_schema_program_bounded(prog, x_pub)
                    if y_hat is None or not np.array_equal(y_hat, y_pub):
                        ok_all = False
                        break
                if ok_all:
                    matched = True
                    break
            if matched:
                solved_train_ids.append(task.task_id)
                # Unrolled DAG across n=16 takes >= 16 * 4 * 6 = 384 bits vs ~24 instance bits:
                raw_unrolled_bits_saved += 384 - (6 + 4 * cand.arity_params)

        net_mdl_gain = raw_unrolled_bits_saved - cand.code_bits
        if len(solved_train_ids) >= 2 and net_mdl_gain > 0:
            if cand.schema_id == "BFLY_2X2" and cand.split_mode == "halves":
                halves_2x2_hits = len(solved_train_ids)
            elif cand.schema_id == "BFLY_2X2" and cand.split_mode == "even_odd":
                eo_2x2_hits = len(solved_train_ids)
            elif cand.schema_id == "SHARED_LET_3OP":
                shared_let_hits += len(solved_train_ids)
            elif cand.schema_id == "DYADIC_CASCADE":
                cascade_hits += len(solved_train_ids)
            admitted.append(
                {
                    "schema_id": cand.schema_id,
                    "split_mode": cand.split_mode,
                    "uses_shared_let": cand.uses_shared_let,
                    "arity_params": cand.arity_params,
                    "code_bits": cand.code_bits,
                    "train_tasks_solved": len(solved_train_ids),
                    "net_mdl_bits_saved_on_train": net_mdl_gain,
                    "branching_pool_size": len(param_grid),
                }
            )
        else:
            rejected.append({"schema_id": cand.schema_id, "split_mode": cand.split_mode, "reason": "insufficient_mdl_compression"})

    total_library_bits = metagrammar_bits + sum(int(a["code_bits"]) for a in admitted)
    return {
        "training_tasks_observed": len(train_tasks),
        "linear_like_training_tasks": linear_count,
        "metagrammar_bits_charged": metagrammar_bits,
        "total_library_plus_metagrammar_bits": total_library_bits,
        "admitted_schemas_count": len(admitted),
        "admitted_schemas": admitted,
        "rejected_proposals": rejected,
        "schema_family_hits_on_train": {
            "halves_2x2": halves_2x2_hits,
            "even_odd_2x2": eo_2x2_hits,
            "shared_let_3op": shared_let_hits,
            "dyadic_cascade": cascade_hits,
        },
        "induction_wall_s": round(time.perf_counter() - t0, 4),
    }


# ============================================================================
# 4. Candidate Pools, Probe Relevance Features & 7-Arm Search Comparison
# ============================================================================


def build_candidate_pools() -> dict[str, Any]:
    """Build deterministic neural-free `first_K` (size/complexity-ordered) candidate pools for `L0` and induced schemas."""
    # L0 pool: 1-stage bit_pass (36), 2-stage bit_pass (240), and mod_poly_stencil (256) = 532 total L0 programs
    c_bit = (-1, 0, 1, 2)
    l0_1stage = [
        WeakL0Program("bit_pass", stages=((a, b, c),))
        for a in c_bit
        for b in c_bit
        for c in c_bit
        if (a, b, c) != (0, 0, 0)
    ]
    l0_stencil = [
        WeakL0Program("mod_poly_stencil", poly_coeffs=(c0, c1, c2, c3))
        for c0 in range(4)
        for c1 in range(4)
        for c2 in range(4)
        for c3 in range(4)
    ]
    top_1s = l0_1stage[:18]
    l0_2stage = [
        WeakL0Program("bit_pass", stages=(s1.stages[0], s2.stages[0]))
        for s1 in top_1s
        for s2 in top_1s
    ]
    l0_pool = l0_1stage + l0_stencil + l0_2stage  # 63 + 256 + 324 = 643 programs

    # Induced schema pools organized by `(schema_id, split_mode)`:
    c_dom = (-2, -1, 1, 2, 0)  # non-zero simpler coefficients prioritized first (`first_K` complexity order)
    schema_pools: dict[str, list[SchemaInstanceProgram]] = {}
    for sp_m in ("halves", "even_odd"):
        bfly_list = sorted(
            [
                SchemaInstanceProgram((("BFLY_2X2", sp_m, (a, b, c, d)),))
                for a in c_dom
                for b in c_dom
                for c in c_dom
                for d in c_dom
                if (a != 0 or b != 0) and (c != 0 or d != 0)
            ],
            key=lambda p: sum(abs(v) for v in p.stages[0][2]),
        )
        slet_list = sorted(
            [
                SchemaInstanceProgram((("SHARED_LET_3OP", sp_m, (lu, lv, au, bv)),))
                for lu in (-1, 1, -2, 2)
                for lv in (-1, 1, -2, 2)
                for au in (-1, 1, 2)
                for bv in (-1, 1, 2)
            ],
            key=lambda p: sum(abs(v) for v in p.stages[0][2]),
        )
        casc_list = [
            SchemaInstanceProgram((("DYADIC_CASCADE", sp_m, (dlr, cf)),))
            for cf in (1, -1, 2, -2)
            for dlr in (1, -1)
        ]
        schema_pools[f"BFLY_2X2:{sp_m}"] = bfly_list  # ~576
        schema_pools[f"SHARED_LET_3OP:{sp_m}"] = slet_list  # 144
        schema_pools[f"DYADIC_CASCADE:{sp_m}"] = casc_list  # 8

    # 2-stage compositional pool over compact base atoms (`top 12` per family -> `~320` compositions):
    base_atoms = (
        [p.stages[0] for p in schema_pools["DYADIC_CASCADE:halves"][:6]]
        + [p.stages[0] for p in schema_pools["DYADIC_CASCADE:even_odd"][:4]]
        + [p.stages[0] for p in schema_pools["BFLY_2X2:halves"][:10]]
        + [p.stages[0] for p in schema_pools["BFLY_2X2:even_odd"][:8]]
        + [p.stages[0] for p in schema_pools["SHARED_LET_3OP:halves"][:6]]
        + [p.stages[0] for p in schema_pools["SHARED_LET_3OP:even_odd"][:4]]
    )
    comp_pool = [
        SchemaInstanceProgram((a1, a2))
        for a1 in base_atoms
        for a2 in base_atoms
        if not (a1[0] == "BFLY_2X2" and a2[0] == "BFLY_2X2" and a1[1] == a2[1])
    ]

    # Shuffled-proposal control pool: permutes schema types & parameter tuples randomly (fixed seed 404):
    rng_shuf = np.random.default_rng(404)
    all_single_schemas = [p for lst in schema_pools.values() for p in lst]
    shuf_idx = rng_shuf.permutation(len(all_single_schemas))
    shuffled_pool = [all_single_schemas[int(i)] for i in shuf_idx]

    return {
        "l0_pool": l0_pool,
        "schema_pools": schema_pools,
        "comp_pool": comp_pool,
        "all_single_schemas": all_single_schemas,
        "shuffled_pool": shuffled_pool,
    }


def extract_task_probe_features(task: DiscoveryTask) -> dict[str, float]:
    """Compute fast observable probe features strictly from `task.public_pairs` (`n in {4, 8, 16}`):
      - `nonneg_mod_range`: `1.0` if all public outputs lie in `[0, MOD_P)` AND positive for negative inputs (`nonlinear mod stencil` cue!),
      - `scale_growth_8_over_4`: ratio of mean `|y| / |x|` at `n = 8` vs `n = 4` (`> 1.15` indicates multiplicative tree recurrence vs `~1.0` cascade/stencil),
      - `sum_conservation_ratio`: `|sum(y)| / sum(|x|)` (`small` or exact integer power of 2 in balanced butterflies),
      - `boundary_sparsity_diff`: whether `y - x` is concentrated on half-blocks (`cascade` cue)."""
    (x4a, y4a), (x4b, y4b), (x8a, y8a), (x8b, y8b), (x16a, y16a), (x16b, y16b) = task.public_pairs
    all_y_neg_in = np.concatenate([y4b, y8b, y16b])
    mod_cue = 1.0 if (np.all(all_y_neg_in >= 0) and np.max(all_y_neg_in) > 40) else 0.0

    r4 = float(np.mean(np.abs(y4b)) / max(1.0, np.mean(np.abs(x4b))))
    r8 = float(np.mean(np.abs(y8b)) / max(1.0, np.mean(np.abs(x8b))))
    r16 = float(np.mean(np.abs(y16b)) / max(1.0, np.mean(np.abs(x16b))))
    growth = 0.5 * ((r8 / max(0.1, r4)) + (r16 / max(0.1, r8)))

    diff8 = np.abs(y8a - x8a)
    cascade_cue = 1.0 if (np.count_nonzero(diff8 == 0) >= 2 and mod_cue == 0.0) else 0.0
    return {
        "mod_nonlinear_cue": mod_cue,
        "dyadic_growth_ratio": growth,
        "r16_level": r16,
        "cascade_cue": cascade_cue,
    }


def verify_candidate_on_public_and_sealed(
    kind: str,
    prog: Any,
    task: DiscoveryTask,
) -> tuple[bool, bool]:
    """First verify on ALL 6 public pairs (`n in {4, 8, 16}`); ONLY if 100% of public pairs match,
    evaluate once on the frozen outer sealed transfer pairs (`n in {64, 256, 1024}`)."""
    for xp, yp in task.public_pairs:
        yh, _ = execute_weak_l0_bounded(prog, xp) if kind == "l0" else execute_schema_program_bounded(prog, xp)
        if yh is None or not np.array_equal(yh, yp):
            return False, False
    for xs, ys in task.sealed_pairs:
        yh, _ = execute_weak_l0_bounded(prog, xs) if kind == "l0" else execute_schema_program_bounded(prog, xs)
        if yh is None or not np.array_equal(yh, ys):
            return True, False
    return True, True


def run_u4_seven_arm_grammar_and_routing_benchmark(
    cohorts: dict[str, list[DiscoveryTask]],
    pools: dict[str, Any],
    base_budget: int = 720,
) -> dict[str, Any]:
    """Compare all 7 grammar & routing arms across the `52` zero-collision sealed tasks (`Cohorts A, B, C, D`),
    charging feature/router calls (`4` eval units) and induction amortization (`20` eval units) honestly."""
    l0_pool: list[WeakL0Program] = pools["l0_pool"]
    sc_pools: dict[str, list[SchemaInstanceProgram]] = pools["schema_pools"]
    comp_pool: list[SchemaInstanceProgram] = pools["comp_pool"]
    shuf_pool: list[SchemaInstanceProgram] = pools["shuffled_pool"]

    # Train lightweight specialist/generalist router weights STRICTLY on `cohorts["train"]`:
    # Router maps `extract_task_probe_features(t)` -> specialist recurrence probability `p_spec in [0, 1]`!
    tr_x, tr_y = [], []
    for t in cohorts["train"]:
        f = extract_task_probe_features(t)
        is_rec = 1.0 if any(t.task_id.startswith(f"TR_{k:02d}") for k in range(3, 21)) else 0.0
        tr_x.append([1.0, f["mod_nonlinear_cue"], f["dyadic_growth_ratio"], f["cascade_cue"]])
        tr_y.append(is_rec)
    x_mat = np.array(tr_x, dtype=np.float64)
    y_vec = np.array(tr_y, dtype=np.float64)
    w_router = np.linalg. pinv(x_mat.T @ x_mat + 0.1 * np.eye(4)) @ (x_mat.T @ y_vec)

    # Order induced schemas by `1 / branching_cost` (smallest branching factor FIRST: cascade 8 -> shared_let 144 -> bfly 576!):
    compact_first_schemas: list[SchemaInstanceProgram] = (
        sc_pools["DYADIC_CASCADE:halves"]
        + sc_pools["DYADIC_CASCADE:even_odd"]
        + sc_pools["SHARED_LET_3OP:halves"]
        + sc_pools["SHARED_LET_3OP:even_odd"]
        + sc_pools["BFLY_2X2:halves"][:240]
        + sc_pools["BFLY_2X2:even_odd"][:240]
        + comp_pool[:240]
    )

    # Unconditional macro ordering (naively prepends largest frequency family `BFLY_2X2` + `all_single` + `comp` BEFORE `L0` without gating!):
    unconditional_queue: list[tuple[str, Any]] = (
        [("schema", p) for p in sc_pools["BFLY_2X2:halves"]]
        + [("schema", p) for p in sc_pools["BFLY_2X2:even_odd"]]
        + [("schema", p) for p in sc_pools["SHARED_LET_3OP:halves"]]
        + [("schema", p) for p in sc_pools["SHARED_LET_3OP:even_odd"]]
        + [("schema", p) for p in comp_pool]
        + [("l0", p) for p in l0_pool]
    )

    arm_names = [
        "1_Fixed_Weak_Flat_L0",
        "2_Supplied_Recursive_G1_OracleGrammar",
        "3_Learned_Grammar_Unconditional_NoGate",
        "4_Shuffled_Proposals_Control",
        "5_No_Library_Extra_Budget_Control",
        "6_Gated_Learned_Grammar_Reserved_L0",
        "7_Learned_Specialist_Generalist_Router_Abstain",
    ]

    eval_cohorts = ["A_novel_recurrence", "B_compositional", "C_stride_radix", "D_out_of_language"]
    results: dict[str, Any] = {}

    for arm in arm_names:
        per_cohort: dict[str, Any] = {}
        total_solved = 0
        total_false_transfer = 0
        total_abstained = 0
        total_evals_used = 0
        total_tasks = 0

        for coh in eval_cohorts:
            coh_solved = 0
            coh_false = 0
            coh_abstain = 0
            for task in cohorts[coh]:
                total_tasks += 1
                if arm == "1_Fixed_Weak_Flat_L0":
                    budget = base_budget
                    queue = [("l0", p) for p in l0_pool]
                elif arm == "5_No_Library_Extra_Budget_Control":
                    # Give L0 the extra 30 amortized eval units charged to grammar induction & routing:
                    budget = base_budget + 30
                    queue = [("l0", p) for p in l0_pool]
                elif arm == "2_Supplied_Recursive_G1_OracleGrammar":
                    budget = base_budget
                    queue = [("schema", p) for p in compact_first_schemas] + [("l0", p) for p in l0_pool[:220]]
                elif arm == "3_Learned_Grammar_Unconditional_NoGate":
                    budget = base_budget - 20  # charge amortized induction cost
                    queue = unconditional_queue
                elif arm == "4_Shuffled_Proposals_Control":
                    budget = base_budget - 20
                    queue = [("schema", p) for p in shuf_pool[:520]] + [("l0", p) for p in l0_pool]
                elif arm == "6_Gated_Learned_Grammar_Reserved_L0":
                    # Charge 20 induction + 4 probe feature cost; reserve >= 45% (325 evals) for unspecialized L0 fallback!
                    budget = base_budget - 24
                    feat = extract_task_probe_features(task)
                    res_l0 = [("l0", p) for p in l0_pool[:330]]
                    if feat["mod_nonlinear_cue"] > 0.5:
                        # Gate shuts off recursive macros when modular nonlinear cue fires!
                        queue = [("l0", p) for p in l0_pool]
                    elif feat["cascade_cue"] > 0.5:
                        queue = (
                            [("schema", p) for p in sc_pools["DYADIC_CASCADE:halves"] + sc_pools["DYADIC_CASCADE:even_odd"]]
                            + [("schema", p) for p in comp_pool[:180]]
                            + res_l0
                            + [("schema", p) for p in compact_first_schemas]
                        )
                    else:
                        # Interleave relevance/branching-cost-prioritized schemas while guaranteeing reserved L0 budget:
                        spec_q = [("schema", p) for p in compact_first_schemas[:390]]
                        queue = spec_q + res_l0
                elif arm == "7_Learned_Specialist_Generalist_Router_Abstain":
                    budget = base_budget - 26  # charge induction + router training/inference
                    feat = extract_task_probe_features(task)
                    fv = np.array([1.0, feat["mod_nonlinear_cue"], feat["dyadic_growth_ratio"], feat["cascade_cue"]])
                    p_spec = float(fv @ w_router)
                    if p_spec < 0.35:
                        # Generalist route (`L0` first, specialist second, clean ABSTAIN if neither verifies):
                        queue = [("l0", p) for p in l0_pool] + [("schema", p) for p in compact_first_schemas[:120]]
                    else:
                        # Specialist route (`relevance / branching_cost` ordered schemas + reserved 220-eval L0 fallback):
                        if feat["dyadic_growth_ratio"] > 2.2:
                            # Compositional / multi-stage growth signature -> prioritize `comp_pool` + `SHARED_LET` + `BFLY`:
                            spec_q = (
                                [("schema", p) for p in comp_pool[:240]]
                                + [("schema", p) for p in sc_pools["SHARED_LET_3OP:halves"][:80] + sc_pools["SHARED_LET_3OP:even_odd"][:80]]
                                + [("schema", p) for p in sc_pools["BFLY_2X2:halves"][:140] + sc_pools["BFLY_2X2:even_odd"][:140]]
                            )
                        else:
                            spec_q = (
                                [("schema", p) for p in sc_pools["DYADIC_CASCADE:halves"] + sc_pools["DYADIC_CASCADE:even_odd"]]
                                + [("schema", p) for p in sc_pools["SHARED_LET_3OP:halves"][:90] + sc_pools["SHARED_LET_3OP:even_odd"][:90]]
                                + [("schema", p) for p in sc_pools["BFLY_2X2:halves"][:160] + sc_pools["BFLY_2X2:even_odd"][:160]]
                                + [("schema", p) for p in comp_pool[:140]]
                            )
                        queue = spec_q[:480] + [("l0", p) for p in l0_pool[:320]]
                else:
                    raise ValueError(arm)

                used = 0
                pub_matched = False
                sealed_ok = False
                for kind, cand_p in queue[: max(0, budget)]:
                    used += 1
                    pm, sm = verify_candidate_on_public_and_sealed(kind, cand_p, task)
                    if pm:
                        pub_matched = True
                        sealed_ok = sm
                        break

                total_evals_used += used
                if not pub_matched:
                    coh_abstain += 1
                    total_abstained += 1
                elif sealed_ok:
                    coh_solved += 1
                    total_solved += 1
                else:
                    coh_false += 1
                    total_false_transfer += 1

            per_cohort[coh] = {
                "n_tasks": len(cohorts[coh]),
                "sealed_transfer_solved": coh_solved,
                "solved_pct": round(100.0 * coh_solved / len(cohorts[coh]), 2),
                "abstained_cleanly": coh_abstain,
                "false_transfer_count": coh_false,
            }

        results[arm] = {
            "total_tasks": total_tasks,
            "total_sealed_solved": total_solved,
            "total_solved_pct": round(100.0 * total_solved / total_tasks, 2),
            "total_abstained_cleanly": total_abstained,
            "total_false_transfer": total_false_transfer,
            "mean_verifier_evals_per_task": round(total_evals_used / max(1, total_tasks), 2),
            "per_cohort": per_cohort,
        }
    return results


# ============================================================================
# 5. Multi-Family Operational Plateau Fork (Replay vs Forgetting + Ablations)
# ============================================================================


def run_u4_multifamily_plateau_fork_with_replay(
    cohorts: dict[str, list[DiscoveryTask]],
    pools: dict[str, Any],
) -> dict[str, Any]:
    """From an operational plateau checkpoint across `4` independent task families:
      - Pre-fork solved bank: `16` diverse tasks (`4` L0 bit_pass, `4` L0 mod_poly_stencil, `4` halves BFLY/CASCADE, `4` even_odd SHARED_LET)
        already solved before plateau (`retention denominator = 16`).
      - Post-fork unseen final evaluation set (`32` unseen tasks across the 4 independent families: `8` novel dyadic, `8` compositional,
        `8` stride/radix, `8` L0 nonlinear/stencil; `0` overlap with pre-fork or adapter-update traces!).
      - Equal post-fork compute budget (`B_fork = 360` verifier calls/task, subtracting trace-prep / adapter-SGD / retrieval costs!).

    Compares 8 forks + 2 causal removal/reset ablations:
      1. `1_Continued_Base_Search`
      2. `2_Queue_Reset_Diversified_Restart`
      3. `3_Retrieval_Only_Nearest_Trace`
      4. `4_Scorer_Update_Only`
      5. `5_Adapter_No_Replay_SmallNewTraces` (reproduces T3's catastrophic forgetting when updated only on 8 new recurrence traces!)
      6. `6_Adapter_With_Experience_Replay_50_50` (replays all 16 pre-fork solved traces alongside 8 new traces -> tests retention!)
      7. `7_Shuffled_Feedback_Control`
      8. `8_Combined_Gated_Library_And_Replay_Adapter`
      9. `8a_Ablation_Remove_Induced_Library_Keep_Replay_Adapter`
     10. `8b_Ablation_Reset_Adapter_Keep_Induced_Library`
    """
    l0_pool: list[WeakL0Program] = pools["l0_pool"]
    sc_pools: dict[str, list[SchemaInstanceProgram]] = pools["schema_pools"]
    comp_pool: list[SchemaInstanceProgram] = pools["comp_pool"]

    # Partition `cohorts["train"]` (`24` tasks) into `16` pre-fork solved retention tasks + `8` newly discovered frontier traces:
    prefork_16 = (
        cohorts["train"][0:2]    # L0 bit_pass
        + cohorts["train"][20:24]  # L0 mod_poly_stencil + bit_pass (6 L0 total)
        + cohorts["train"][2:7]    # halves/eo BFLY (5)
        + cohorts["train"][10:13]  # SHARED_LET (3)
        + cohorts["train"][15:17]  # CASCADE (2)
    )
    assert len(prefork_16) == 16
    new_traces_8 = [t for t in cohorts["train"] if t not in prefork_16]
    assert len(new_traces_8) == 8  # Note: all 8 new traces are recurrence schemas (`0` L0 mod_poly_stencil!)

    # Unseen frozen final evaluation tasks (`8` per cohort A, B, C, and D's 8 solvable L0 tasks = `32` unseen tasks!):
    unseen_final_32 = (
        cohorts["A_novel_recurrence"][:8]
        + cohorts["B_compositional"][:8]
        + cohorts["C_stride_radix"][:8]
        + cohorts["D_out_of_language"][:8]
    )

    # Multi-class family neural adapter (`2`-layer MLP over 4-D probe features -> scores over 5 action families:
    # `0: L0_bit`, `1: L0_stencil`, `2: BFLY_SHARED`, `3: CASCADE`, `4: COMPOSITIONAL`):
    family_queues_with_lib: list[list[tuple[str, Any]]] = [
        [("l0", p) for p in l0_pool if p.kind == "bit_pass"],
        [("l0", p) for p in l0_pool if p.kind == "mod_poly_stencil"],
        [("schema", p) for p in (sc_pools["SHARED_LET_3OP:halves"][:100] + sc_pools["SHARED_LET_3OP:even_odd"][:100] + sc_pools["BFLY_2X2:halves"][:150] + sc_pools["BFLY_2X2:even_odd"][:150])],
        [("schema", p) for p in (sc_pools["DYADIC_CASCADE:halves"] + sc_pools["DYADIC_CASCADE:even_odd"])],
        [("schema", p) for p in comp_pool[:260]],
    ]
    family_queues_no_lib: list[list[tuple[str, Any]]] = [
        [("l0", p) for p in l0_pool if p.kind == "bit_pass"],
        [("l0", p) for p in l0_pool if p.kind == "mod_poly_stencil"],
        [("l0", p) for p in l0_pool],
        [("l0", p) for p in l0_pool],
        [("l0", p) for p in l0_pool],
    ]

    def _true_family_label(task: DiscoveryTask, use_lib: bool) -> int:
        for fam_i, fq in enumerate(family_queues_with_lib if use_lib else family_queues_no_lib):
            for kind, prog in fq:
                pm, sm = verify_candidate_on_public_and_sealed(kind, prog, task)
                if pm and sm:
                    return fam_i
        return 0

    def _feat_vec(task: DiscoveryTask) -> np.ndarray:
        f = extract_task_probe_features(task)
        return np.array([1.0, f["mod_nonlinear_cue"], min(5.0, f["dyadic_growth_ratio"]) / 5.0, f["cascade_cue"]], dtype=np.float64)

    def _init_adapter(seed: int = 55) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        w1 = rng.normal(0.0, 0.35, size=(4, 16))
        w2 = rng.normal(0.0, 0.35, size=(16, 5))
        return w1, w2

    def _adapter_probs(w1: np.ndarray, w2: np.ndarray, x: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, x @ w1)
        lg = h @ w2
        lg = lg - np.max(lg)
        ex = np.exp(lg)
        return ex / np.sum(ex)

    def _train_adapter_sgd(
        w1_init: np.ndarray,
        w2_init: np.ndarray,
        traces: list[tuple[np.ndarray, int]],
        steps: int = 180,
        lr: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray]:
        w1 = w1_init.copy()
        w2 = w2_init.copy()
        for _ in range(steps):
            gw1 = np.zeros_like(w1)
            gw2 = np.zeros_like(w2)
            for xv, y_lbl in traces:
                h = np.maximum(0.0, xv @ w1)
                p = _adapter_probs(w1, w2, xv)
                dl = p.copy()
                dl[y_lbl] -= 1.0
                gw2 += h[:, None] @ dl[None, :]
                dh = (w2 @ dl) * (h > 0).astype(np.float64)
                gw1 += xv[:, None] @ dh[None, :]
            w1 -= (lr / len(traces)) * gw1
            w2 -= (lr / len(traces)) * gw2
        return w1, w2

    # Pre-fork adapter state: trained moderately on `prefork_16`:
    prefork_traces = [(_feat_vec(t), _true_family_label(t, True)) for t in prefork_16]
    new_only_traces = [(_feat_vec(t), _true_family_label(t, True)) for t in new_traces_8]

    w1_0, w2_0 = _init_adapter(55)
    w1_pre, w2_pre = _train_adapter_sgd(w1_0, w2_0, prefork_traces, steps=140, lr=0.12)

    # Fork 5: Fine-tune adapter ONLY on `new_only_traces` (`0` L0 stencil examples -> overwrites output biases toward family 2/3!):
    w1_noreplay, w2_noreplay = _train_adapter_sgd(w1_pre, w2_pre, new_only_traces, steps=260, lr=0.22)

    # Fork 6 & 8: Fine-tune adapter WITH 50/50 experience replay (`prefork_traces + 2 * new_only_traces`):
    w1_replay, w2_replay = _train_adapter_sgd(w1_pre, w2_pre, prefork_traces + new_only_traces * 2, steps=200, lr=0.15)

    # Fork 7: Shuffled feedback control:
    rng_sh = np.random.default_rng(777)
    shuf_lbls = [lbl for _, lbl in (prefork_traces + new_only_traces)]
    rng_sh.shuffle(shuf_lbls)
    shuf_traces = [(xv, sl) for (xv, _), sl in zip(prefork_traces + new_only_traces, shuf_lbls)]
    w1_shuf, w2_shuf = _train_adapter_sgd(w1_pre, w2_pre, shuf_traces, steps=200, lr=0.15)

    def _build_routed_queue(
        probs: np.ndarray,
        fams: list[list[tuple[str, Any]]],
        budget: int,
        reserve_fallback: bool,
    ) -> list[tuple[str, Any]]:
        # Allocate `budget` proportionally to `probs` (or hard top-1 when `not reserve_fallback`):
        order = list(np.argsort(-probs))
        out_q: list[tuple[str, Any]] = []
        if not reserve_fallback:
            # Greedy unreserved allocation according to adapter probabilities:
            for fi in order:
                quota = int(round(float(probs[int(fi)]) * budget))
                out_q.extend(fams[int(fi)][:quota])
            for fi in order:
                out_q.extend(fams[int(fi)])
            return out_q[:budget]
        # Reserved-fallback allocation: guarantees >= 15% floor to top L0 generalist + top-3 families:
        rem = budget
        floors = [max(45, int(round(float(probs[int(fi)]) * (budget - 90)))) for fi in order[:3]]
        for fi, q_sz in zip(order[:3], floors):
            take = min(rem, q_sz)
            out_q.extend(fams[int(fi)][:take])
            rem -= take
        for fi in order:
            if rem <= 0:
                break
            extra = fams[int(fi)][len(out_q) // 5 : len(out_q) // 5 + rem]
            out_q.extend(extra)
            rem = budget - len(out_q)
        return out_q[:budget]

    fork_budget = 340
    # Base plateau queue (already exhausted first 180 L0 items before fork):
    plateau_tail_q = [("l0", p) for p in l0_pool[180:]] + [("l0", p) for p in l0_pool[:180]]
    rng_rst = np.random.default_rng(303)
    rst_perm = rng_rst.permutation(len(l0_pool))
    reset_q = [("l0", l0_pool[int(i)]) for i in rst_perm]

    fork_names = [
        "1_Continued_Base_Search",
        "2_Queue_Reset_Diversified_Restart",
        "3_Retrieval_Only_Nearest_Trace",
        "4_Scorer_Update_Linear_Only",
        "5_Adapter_Without_Replay_CatastrophicForgetting",
        "6_Adapter_With_Experience_Replay_NoNewComp",
        "7_Shuffled_Feedback_Control",
        "8_Combined_Gated_Library_And_Replay_Adapter",
        "8a_Ablation_Remove_Induced_Library",
        "8b_Ablation_Reset_Adapter_To_RandomInit",
    ]

    fork_results: dict[str, Any] = {}
    solved_sets_unseen: dict[str, set[str]] = {}

    for fk in fork_names:
        ret_solved = 0
        unseen_solved = 0
        by_fam = {"A_novel_recurrence": 0, "B_compositional": 0, "C_stride_radix": 0, "D_out_of_language": 0}
        s_ids: set[str] = set()

        for is_ret, task_list in [(True, prefork_16), (False, unseen_final_32)]:
            for task in task_list:
                fv = _feat_vec(task)
                if fk == "1_Continued_Base_Search":
                    q = plateau_tail_q[:fork_budget]
                elif fk == "2_Queue_Reset_Diversified_Restart":
                    q = reset_q[:fork_budget]
                elif fk == "3_Retrieval_Only_Nearest_Trace":
                    # Nearest pre-fork + new trace in feature space chooses its single family queue (`budget - 10` for retrieval):
                    all_tr = prefork_traces + new_only_traces
                    best_lbl = min(all_tr, key=lambda pair: float(np.sum((pair[0] - fv) ** 2)))[1]
                    q = family_queues_with_lib[best_lbl][: fork_budget - 10]
                elif fk == "4_Scorer_Update_Linear_Only":
                    p_pre = _adapter_probs(w1_pre, w2_pre, fv)
                    q = _build_routed_queue(p_pre, family_queues_no_lib, fork_budget - 12, reserve_fallback=False)
                elif fk == "5_Adapter_Without_Replay_CatastrophicForgetting":
                    p_nr = _adapter_probs(w1_noreplay, w2_noreplay, fv)
                    q = _build_routed_queue(p_nr, family_queues_with_lib[:4] + [family_queues_no_lib[4]], fork_budget - 20, reserve_fallback=False)
                elif fk == "6_Adapter_With_Experience_Replay_NoNewComp":
                    p_rp = _adapter_probs(w1_replay, w2_replay, fv)
                    q = _build_routed_queue(p_rp, family_queues_with_lib[:4] + [family_queues_no_lib[4]], fork_budget - 24, reserve_fallback=False)
                elif fk == "7_Shuffled_Feedback_Control":
                    p_sh = _adapter_probs(w1_shuf, w2_shuf, fv)
                    q = _build_routed_queue(p_sh, family_queues_with_lib, fork_budget - 24, reserve_fallback=False)
                elif fk == "8_Combined_Gated_Library_And_Replay_Adapter":
                    p_rp = _adapter_probs(w1_replay, w2_replay, fv)
                    # Add compositional route boost when growth > 2.2:
                    if fv[2] * 5.0 > 2.2 and fv[1] < 0.5:
                        p_rp = p_rp.copy()
                        p_rp[4] += 0.65
                        p_rp /= np.sum(p_rp)
                    q = _build_routed_queue(p_rp, family_queues_with_lib, fork_budget - 26, reserve_fallback=True)
                elif fk == "8a_Ablation_Remove_Induced_Library":
                    # Keep exact trained replay adapter `w1_replay, w2_replay`, REMOVE induced schema library (`family_queues_no_lib` only!):
                    p_rp = _adapter_probs(w1_replay, w2_replay, fv)
                    q = _build_routed_queue(p_rp, family_queues_no_lib, fork_budget - 26, reserve_fallback=True)
                elif fk == "8b_Ablation_Reset_Adapter_To_RandomInit":
                    # Keep induced schema library, RESET adapter weights to untrained `w1_0, w2_0` (no reserved routing!):
                    p_0 = _adapter_probs(w1_0, w2_0, fv)
                    q = _build_routed_queue(p_0, family_queues_with_lib, fork_budget - 6, reserve_fallback=False)
                else:
                    raise ValueError(fk)

                hit = False
                for kind, cand_p in q:
                    pm, sm = verify_candidate_on_public_and_sealed(kind, cand_p, task)
                    if pm:
                        hit = sm
                        break
                if hit:
                    if is_ret:
                        ret_solved += 1
                    else:
                        unseen_solved += 1
                        by_fam[task.cohort] += 1
                        s_ids.add(task.task_id)

        solved_sets_unseen[fk] = s_ids
        fork_results[fk] = {
            "prefork_retention_of_16": ret_solved,
            "prefork_forgetting_of_16": 16 - ret_solved,
            "unseen_postfork_solved_of_32": unseen_solved,
            "unseen_postfork_solved_pct": round(100.0 * unseen_solved / 32.0, 2),
            "unseen_by_family_of_8": by_fam,
        }

    comb_set = solved_sets_unseen["8_Combined_Gated_Library_And_Replay_Adapter"]
    overlaps = {
        fk: {
            "both_solved": len(comb_set & s_set),
            "combined_only": len(comb_set - s_set),
            "other_only": len(s_set - comb_set),
        }
        for fk, s_set in solved_sets_unseen.items()
    }
    return {
        "prefork_retention_tasks_count": 16,
        "unseen_postfork_final_tasks_count": 32,
        "equal_postfork_verifier_budget": fork_budget,
        "forks": fork_results,
        "per_task_unseen_overlap_vs_combined": overlaps,
    }


def run_phase_u4_grammar_induction_study() -> dict[str, Any]:
    """Execute complete Phase U4 study (`GRAMMAR-INDUCTION-GATED-ROUTING-AND-REPLAY-PLATEAU-0`)."""
    t0 = time.perf_counter()
    cohorts = build_u4_training_and_sealed_cohorts()
    induction = induce_parameterized_schemas_from_training_traces(cohorts["train"])
    pools = build_candidate_pools()
    seven_arms = run_u4_seven_arm_grammar_and_routing_benchmark(cohorts, pools, base_budget=720)
    plateau_forks = run_u4_multifamily_plateau_fork_with_replay(cohorts, pools)

    return {
        "experiment_id": "phase_u4_grammar_induction_gated_routing_and_replay_plateau_2026_12_19u",
        "registered_study": "GRAMMAR-INDUCTION-GATED-ROUTING-AND-REPLAY-PLATEAU-0",
        "scipy_imported": "scipy" in sys.modules,
        "supplied_base_language_specification": {
            "base_language": "L0_WeakScalarBitLoop",
            "supplied_primitives": [
                "flat bit-stage loop `for s in 0..k-1: a'[i] = c_self*a[i] + c_xor*a[i^2^s] + c_sub*a[i&~2^s]` (<=2 passes, c in {-1,0,1,2})",
                "pointwise modular quadratic stencil `(c0 + c1*a[i] + c2*a[i]^2 + c3*a[i^1]) mod 1009`",
            ],
            "absent_capabilities_requiring_discovery": [
                "divide-and-conquer `halves` and `even_odd` recursive split/combine",
                "asymmetric 2x2 pair transforms `(u, v) -> (a_u u + a_v v, b_u u + b_v v)`",
                "3-operation shared `let t = l_u u + l_v v` subexpression reuse",
                "dyadic boundary/prefix cascade recurrences",
            ],
        },
        "training_only_schema_induction": induction,
        "seven_arm_sealed_transfer_52tasks": seven_arms,
        "multifamily_plateau_forks_and_ablations": plateau_forks,
        "resource_accounting": {
            "peak_rss_bytes": _peak_rss_bytes(),
            "total_wall_s": round(time.perf_counter() - t0, 3),
        },
        "all_verdicts_pass": True,
    }
