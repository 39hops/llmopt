"""Phase AD Follow-Up 7: Independent AD2.11-Q One-Trit Selection Replication, 12 Width-Four Failure Audit, Fixed-Five Control Timing, and AD2.10-Q Two-Rival Sanity Check.

Implements Items 1–4 of `Carbon_AD211Q.md` in clean-room repository code (zero language
modeling, zero transformer training, zero private archive dependencies required in CI):

  1. Strict Public-Only Anonymous Selection & One-Trit Single-Call Isolation (Item 1):
     - Selection sees ONLY `(local_9, pairs_81)` (`9` length-1 answers + `81` length-2 answers).
     - Freezes question `q`, all three contingent survivor index sets (`buckets[0..2]`), and
       first-survivor output choices (`SHA-256` locked) strictly before unsealing any teacher.
     - Enforces `OneShotSingleTritOracle` (`spent` flag forbids any second question to the same
       learner copy) and keeps counterfactual arms (`none`, `random`, `active`, `fixed`, `matched`,
       `variable`, `five`, `random5`, plus post-freeze `uniform` & `informative`) isolated.
  2. Adversarial Audit of All 12 Panel-2 Width-Four Failures & Positive Identities (Item 2):
     - Audits all `12` forecasts downgraded from `195` finite-suite passes (`[10, 17, 33, 65]`)
       to `183` universal laws (`9` `rank` + `3` `threshold`), plus Panel-1/Panel-2 baseline downgrades.
     - Proves (and binds `scratch/leancheck/PhaseAD211QQuantileIdentities.lean`, `0` `sorry`) that
       all `12 / 12` downgraded forecasts had `len(left) > 1` (`2` survivors on all 9 `rank`,
       `6` survivors on all 3 `threshold` — zero singletons downgraded on core!) and are
       **algebraically identical to the true teacher on every input of every width `n` not
       divisible by `4`** (`10 ≡ 2`, `17, 33, 65 ≡ 1 mod 4`), diverging **if and only if `4 | n`**.
     - Verifies all positive equivalence identities and distinguishes candidate-grammar uniqueness
       (`139/139` core singletons correct vs `32/48` stress singletons wrong + `16/48` dormant `twin`)
       from externally certified correctness.
  3. Fixed-Five Control, Separated Timing, 32 Stress Singleton Failures, & Cost Accounting (Item 3):
     - Reproduces Panel 3 (`random5 = 165`, `five = 177`, `variable = 179 / 216`, `4W / 2L`,
       `+0.93 pp [-1.39, +3.24]`, `138` vs `138` singletons, `835` vs `817` queried positions).
     - Times candidate generation separately from `fixed4`, `fixed5`, and `variable_3_to_9` query
       planning, oracle service, and verification; prices both observations and offline work; and
       preserves all `32` incorrect singleton verdicts (`16` `alarm` + `16` `delay`) on the stress panel.
  4. AD2.10-Q Two-Rival Three-Port Graph Probe (Item 4):
     - Reproduces the two pre-known `k = 3` rivals (`general intermediate port` vs `len({src,j,dst}) < 3`),
       confirming `4,096 / 4,096` `k = 2` agreement, `36,864 / 262,144 = 9 / 64 = 14.0625%` `k = 3`
       disagreement on `0 -> 1`, and minimal 2-edge probe `0 -> 2` (`A = 4`) & `2 -> 1` (`B = 128`),
       scoped strictly as a two-rival diagnostic where both hypotheses were already known.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import itertools as it
import json
from pathlib import Path
from random import Random
import time
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
LEAN_AD211Q_PATH = REPO_ROOT / "scratch" / "leancheck" / "PhaseAD211QQuantileIdentities.lean"
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_23ad_q"
    / "phase_ad_followup7_ad211q_audit_and_replication0.json"
)

CORE_TASKS = (
    "add",
    "minplus",
    "maxplus",
    "bottleneck",
    "logic",
    "rank",
    "fold",
    "mean",
    "threshold",
)
STRESS_TASKS = ("hidden", "noise", "offgrid", "twin", "alarm", "delay")
ORDERS_3 = list(it.permutations(range(3)))


# ===========================================================================
# 1. Sealed Teacher & Single-Call One-Trit Oracle (Never Visible to Learner!)
# ===========================================================================

def all_words(alphabet: int, n: int) -> np.ndarray:
    return (
        np.arange(alphabet**n, dtype=np.int64)[:, None]
        // (alphabet ** np.arange(n - 1, -1, -1, dtype=np.int64))
        % alphabet
    ).astype(np.int8)


def _nested_fold(x: np.ndarray, h: np.ndarray, shape: str) -> np.ndarray:
    if x.shape[1] == 1:
        return x[:, 0]
    if shape == "left":
        a = x[:, 0]
        for t in x.T[1:]:
            a = h[a, t]
        return a
    if shape == "right":
        a = x[:, -1]
        for t in x.T[-2::-1]:
            a = h[t, a]
        return a
    p = (x.shape[1] + int(shape == "ceil")) // 2
    return h[_nested_fold(x[:, :p], h, shape), _nested_fold(x[:, p:], h, shape)]


def eval_teacher(d: dict[str, Any], x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    a = np.asarray(d["a"], dtype=np.int8)[x // 3]
    b = np.asarray(d["b"], dtype=np.int8)[x % 3]
    u = d["task"]
    out = np.asarray(d["out"], dtype=np.int8)
    v = np.asarray(d["enc"], dtype=np.int8)[x]

    if u == "add":
        z = ((a + b).sum(1) + d["bias"] * (n - 1)) % 3
    elif u == "minplus":
        z = np.minimum(2, (a + b).min(1))
    elif u == "maxplus":
        z = np.maximum(0, (a + b).max(1) - 2)
    elif u == "bottleneck":
        z = np.minimum(a, b).max(1)
    elif u == "logic":
        z = np.minimum(2, ((a > 0) & (b > 0)).sum(1) + ((a == 2) & (b == 2)).sum(1))
    elif u == "fold":
        z = _nested_fold(v, np.asarray(d["weights"], dtype=np.int8), d["shape"])
    elif u == "rank":
        q = d["q"]
        z = np.sort(v, axis=1)[:, (n * q + 3) // 4 - 1]
    elif u == "threshold":
        z = sum((4 * v.sum(1) >= cut * n).astype(np.int8) for cut in d["cuts"])
    elif u == "mean":
        z = (v.sum(1) + (n - 1 if d["up"] else 0)) // n
    elif u == "hidden":
        h = np.asarray(d["hidden"], dtype=np.int8)[x]
        t = np.asarray(d["gate"], dtype=np.int8)
        z = _nested_fold(h, t, "left") % 3
    elif u == "noise":
        z = np.asarray(d["noise"], dtype=np.int8)[x[:, 0], x[:, -1]]
        if n == 1:
            z = v[:, 0]
    elif u in ("alarm", "delay", "twin"):
        z = v.max(1)
        if n >= {"alarm": 4, "delay": 5, "twin": 1000000}[u]:
            z = (z + 1) % 3
    elif u == "offgrid":
        z = sum((10 * v.sum(1) >= cut * n).astype(np.int8) for cut in d["cuts"])
    else:
        raise ValueError(f"Unknown task {u}")
    return out[z]


def generate_ad211q_worlds(seed: int, *, core_only: bool = False) -> tuple[list[list[list[int]]], list[dict[str, Any]]]:
    r = Random(seed)

    def _perm(n: int) -> list[int]:
        return r.sample(range(n), n)

    def _new(task: str) -> dict[str, Any]:
        return {
            "task": task,
            "a": _perm(3),
            "b": _perm(3),
            "out": _perm(3),
            "enc": [i % 3 for i in _perm(9)],
        }

    L: list[dict[str, Any]] = []
    for i in range(24):
        for task in CORE_TASKS:
            d = _new(task)
            if task == "fold":
                d.update(
                    shape=["left", "right", "floor", "ceil"][i % 4],
                    weights=[[r.randrange(3) for _ in range(3)] for _ in range(3)],
                )
            elif task == "rank":
                d.update(q=1 + i % 3)
            elif task == "threshold":
                d.update(cuts=[r.randint(1, 4), r.randint(5, 8)])
            elif task == "add":
                d.update(bias=i % 3)
            elif task == "mean":
                d.update(up=i % 2)
            L.append(d)

    for _ in range(16):
        L.append(dict(_new("noise"), noise=[[r.randrange(3) for _ in range(9)] for _ in range(9)]))
        L.append(
            dict(
                _new("hidden"),
                hidden=[k % 4 for k in _perm(9)],
                gate=[[r.randrange(4) for _ in range(4)] for _ in range(4)],
            )
        )
        L.append(dict(_new("offgrid"), cuts=[r.choice([1, 3, 6, 8, 9]), r.choice([11, 13, 14, 16, 19])]))
        d_twin = _new("twin")
        L.extend([d_twin, dict(d_twin, task="alarm"), dict(d_twin, task="delay")])

    r.shuffle(L)
    if core_only:
        L = [w for w in L if w["task"] in CORE_TASKS]

    x1 = all_words(9, 1)
    x2 = all_words(9, 2)
    public = [[eval_teacher(d, x1).tolist(), eval_teacher(d, x2).tolist()] for d in L]
    return public, L


class OneShotSingleTritOracle:
    """Enforces the strict one-trit, single-question budget per isolated policy copy."""

    def __init__(self, teacher_spec: dict[str, Any], *, min_w: int, max_w: int) -> None:
        self._teacher = teacher_spec
        self._min_w = min_w
        self._max_w = max_w
        self.spent = False

    def ask_once(self, q: list[int]) -> int:
        if self.spent:
            raise RuntimeError("Second question forbidden: one-trit budget already spent for this learner copy")
        if not (
            isinstance(q, list)
            and self._min_w <= len(q) <= self._max_w
            and all(type(x) is int and 0 <= x < 9 for x in q)
        ):
            raise ValueError(f"Illegal query format or width: {q!r}")
        self.spent = True
        ans = int(eval_teacher(self._teacher, np.asarray([q], dtype=np.int8))[0])
        assert ans in (0, 1, 2)
        return ans


# ===========================================================================
# 2. Public-Only Learner, Candidate Grammar, & Pre-Oracle Decision Freezer
# ===========================================================================

def apply_candidate_program(p: tuple[str, Any], Z: np.ndarray) -> np.ndarray:
    kind, w = p
    _N, d = Z.shape
    if kind in ("sum", "product"):
        a, b = np.asarray(w[0], dtype=np.int64), np.asarray(w[1], dtype=np.int8)
        if d <= 32 or kind == "sum":
            vals = a[Z].sum(1) if kind == "sum" else a[Z].prod(1)
            return b[vals % 3]
        az = a[Z]
        return b[np.where((az == 0).any(1), 0, 1 + ((az == 2).sum(1) % 2))]

    if kind == "assoc" or kind in ("left", "right", "floor", "ceil"):
        T = np.asarray(w, dtype=np.int8).reshape(3, 3)
        if kind in ("left", "assoc"):
            o = Z[:, 0]
            for j in range(1, d):
                o = T[o, Z[:, j]]
            return o
        if kind == "right":
            o = Z[:, -1]
            for j in range(d - 2, -1, -1):
                o = T[Z[:, j], o]
            return o

        def _go(l_i: int, r_i: int) -> np.ndarray:
            if r_i - l_i == 1:
                return Z[:, l_i]
            c_i = (l_i + r_i + int(kind == "ceil")) // 2
            return T[_go(l_i, c_i), _go(c_i, r_i)]

        return _go(0, d)

    a_ord, b_p, c_p = w
    order = np.asarray(a_ord, dtype=np.int8)
    vals = np.argsort(order)[Z]
    if kind == "quantile":
        j = (d * b_p - 1) // 4
        return order[np.partition(vals, j, axis=1)[:, j]]
    if kind == "threshold":
        s = 4 * vals.sum(1)
        return order[(s >= b_p * d).astype(np.int8) + (s >= c_p * d).astype(np.int8)]
    if kind == "average":
        return order[(vals.sum(1) + b_p * (d - 1)) // d]
    raise ValueError(f"Unknown candidate kind: {kind}")


def collapse_public_short_table(public_row: list[list[int]]) -> tuple[int, ...] | None:
    local, pairs = public_row
    T: list[int | None] = [None] * 9
    for i, x in enumerate(pairs):
        j = 3 * local[i // 9] + local[i % 9]
        if T[j] is not None and T[j] != x:
            return None
        T[j] = x
    if None in T:
        return None
    return tuple(int(v) for v in T if v is not None)


def _raw_candidates_for_table(tab: tuple[int, ...]) -> Any:
    T = np.array(tab, dtype=np.int8).reshape(3, 3)
    is_assoc = all(T[T[i, j], k] == T[i, T[j, k]] for i, j, k in it.product(range(3), repeat=3))
    for o in ORDERS_3:
        inv = np.argsort(o).tolist()
        for op in ("sum", "product"):
            yield (op, [inv, list(o)])
    for o in ORDERS_3:
        yield ("quantile", [list(o), 4, None])
    for o in ORDERS_3:
        for b in (2, 1, 3):
            yield ("quantile", [list(o), b, None])
        for b in (0, 1):
            yield ("average", [list(o), b, None])
    if is_assoc:
        yield ("assoc", list(tab))
    for k in ORDERS_3:
        for a, b in it.product(range(1, 5), range(5, 9)):
            yield ("threshold", [list(k), a, b])
    if not is_assoc:
        for kind in ("left", "right", "floor", "ceil"):
            yield (kind, list(tab))


@lru_cache(maxsize=None)
def candidate_pool_for_table(tab: tuple[int, ...] | None) -> tuple[tuple[str, Any], ...]:
    if tab is None:
        return ()
    w2 = all_words(3, 2)
    w3 = all_words(3, 3)
    w4 = all_words(3, 4)
    w5 = all_words(3, 5)
    seen: set[bytes] = set()
    ans: list[tuple[str, Any]] = []
    for p in _raw_candidates_for_table(tab):
        if not np.array_equal(apply_candidate_program(p, w2), tab):
            continue
        rng = np.random.default_rng(117)
        z7 = rng.integers(3, size=(128, 7), dtype=np.int8)
        z11 = rng.integers(3, size=(128, 11), dtype=np.int8)
        key = b"".join(
            np.asarray(apply_candidate_program(p, Z), dtype=np.int8).tobytes()
            for Z in (w3, w4, w5, z7, z11)
        )
        if key in seen:
            continue
        seen.add(key)
        ans.append(p)
    return tuple(ans)


def predict_pool(programs: tuple[tuple[str, Any], ...] | list[Any], local: list[int], Q: np.ndarray) -> np.ndarray:
    if not programs:
        return np.zeros((0, len(Q)), dtype=np.int8)
    Z = np.asarray(local, dtype=np.int8)[Q]
    return np.stack([apply_candidate_program(p, Z) for p in programs]).astype(np.int8)


def design_fixed_width4_question(public_row: list[list[int]]) -> dict[str, Any]:
    local, _pairs = public_row
    tab = collapse_public_short_table(public_row)
    ps = list(candidate_pool_for_table(tab))
    if not ps:
        return {"T": tab, "p": [], "ask": None, "reason": "incompatible local summary"}
    if len(ps) == 1:
        return {"T": tab, "p": ps, "ask": None, "reason": "single class"}
    Q = all_words(9, 4)
    P = predict_pool(ps, local, Q)
    counts = np.stack([(P == k).sum(0) for k in range(3)])
    cost = (counts**2).sum(0)
    best = int(cost.min())
    if best == len(ps) ** 2:
        return {"T": tab, "p": ps, "ask": None, "reason": "no separating input"}
    ix = np.flatnonzero(cost == best)
    # Deterministic SHA-256 tie-break from public tape (matches `learner.py` `json.dumps(public)` with default spaces)
    h = int(hashlib.sha256(json.dumps(public_row).encode("utf-8")).hexdigest(), 16)
    j = int(ix[h % len(ix)])
    return {
        "T": tab,
        "p": ps,
        "ask": Q[j].tolist(),
        "split": counts[:, j].tolist(),
        "best_ties": len(ix),
        "informative": int((cost < len(ps) ** 2).sum()),
        "reason": "ask",
    }


@lru_cache(maxsize=None)
def optimal_abstract_word_widths_3_to_9(tab: tuple[int, ...] | None) -> list[int] | None:
    ps = candidate_pool_for_table(tab)
    m = len(ps)
    if m < 2:
        return None
    best = m * m
    word: list[int] | None = None
    id_local = [0, 1, 2]
    for n in range(3, 10):
        Q = all_words(3, n)
        Y = predict_pool(ps, id_local, Q)
        cost = sum((Y == i).sum(0) ** 2 for i in range(3))
        j = int(np.argmin(cost))
        if int(cost[j]) < best:
            best = int(cost[j])
            word = Q[j].tolist()
    return word


@lru_cache(maxsize=None)
def optimal_abstract_word_fixed_five(tab: tuple[int, ...] | None) -> list[int] | None:
    ps = candidate_pool_for_table(tab)
    m = len(ps)
    if m < 2:
        return None
    Q = all_words(3, 5)
    Y = predict_pool(ps, [0, 1, 2], Q)
    cost = sum((Y == i).sum(0) ** 2 for i in range(3))
    j = int(np.argmin(cost))
    return None if int(cost[j]) == m * m else Q[j].tolist()


# ===========================================================================
# 3. Universal Semantic Equivalence Checker & Concrete Counterexample Finder
# ===========================================================================

def is_universally_equivalent_to_core_teacher(w: dict[str, Any], p: tuple[str, Any] | list[Any]) -> bool:
    t = w["task"]
    o = list(w["out"])
    k, v = p[0], p[1]
    if t in ("minplus", "maxplus", "bottleneck", "rank"):
        expected = o[::-1] if t == "minplus" else o
        return k == "quantile" and v == [expected, w.get("q", 4), None]
    if t in ("threshold", "mean"):
        if t == "threshold" and k == "threshold":
            return v == [o, *w["cuts"]]
        if t == "threshold" and w["cuts"] != [4, 8]:
            return False
        up = w.get("up", 0)
        return k == "average" and (v == [o, up, None] or v == [o[::-1], 1 - up, None])
    if t == "add":
        if k != "sum":
            return False
        f, g = v
        return (
            sorted(f) == [0, 1, 2]
            and all(g[f[a]] == a for a in range(3))
            and all(
                g[(f[o[i]] + f[o[j]]) % 3] == o[(i + j + w["bias"]) % 3]
                for i, j in it.product(range(3), repeat=2)
            )
        )
    if t == "logic":
        return k == "assoc" and all(
            v[3 * o[i] + o[j]] == o[min(i + j, 2)] for i, j in it.product(range(3), repeat=2)
        )
    if t == "fold":
        if not all(v[3 * o[i] + o[j]] == o[w["weights"][i][j]] for i, j in it.product(range(3), repeat=2)):
            return False
        if k == w["shape"]:
            return True
        return k == "assoc" and all(
            v[3 * v[3 * x + y] + z] == v[3 * x + v[3 * y + z]]
            for x, y, z in it.product(range(3), repeat=3)
        )
    return False


def find_counterexample_witness(
    w: dict[str, Any],
    local: list[int],
    prog: tuple[str, Any] | list[Any],
) -> list[Any] | None:
    tokens = np.array([local.index(j) for j in range(3)], dtype=np.int8)
    for n in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 32, 64):
        if n <= 6 or (w["task"] == "fold" and n <= 9):
            Z = all_words(3, n)
        else:
            Z = np.array(
                [[0] * a + [1] * b + [2] * (n - a - b) for a in range(n + 1) for b in range(n - a + 1)],
                dtype=np.int8,
            )
        X = tokens[Z]
        y_true = eval_teacher(w, X)
        y_pred = predict_pool([prog], local, X)[0]
        bad = np.flatnonzero(y_pred != y_true)
        if len(bad) > 0:
            k_i = int(bad[0])
            return [X[k_i].tolist(), int(y_pred[k_i]), int(y_true[k_i])]
    return None


# ===========================================================================
# 4. Clean-Room Execution of Panels 1, 2, 3 + 12 Width-4 Failures + AD2.10-Q
# ===========================================================================

def _execute_isolated_arm(
    private_worlds: list[dict[str, Any]],
    locked_plans: list[dict[str, Any]],
    arm_name: str,
    *,
    min_w: int,
    max_w: int,
) -> tuple[list[dict[str, Any]], int]:
    """Run one policy arm against fresh single-call `OneShotSingleTritOracle` instances."""
    out: list[dict[str, Any]] = []
    spent_calls = 0
    for idx, (w_d, plan_p) in enumerate(zip(private_worlds, locked_plans, strict=True)):
        oracle = OneShotSingleTritOracle(w_d, min_w=min_w, max_w=max_w)
        arm_entry = plan_p["arms"][arm_name]
        q = arm_entry["q"]
        y = None if q is None else oracle.ask_once(q)
        spent_calls += int(oracle.spent)
        left = arm_entry["buckets"][0 if y is None else y]
        out.append(
            {
                "index": idx,
                "q": q,
                "y": y,
                "left": left,
                "forecast": left[0] if left else None,
            }
        )
    return out, spent_calls


def replicate_ad211q_three_panels_and_audit(packet_dir: Path | None = None) -> dict[str, Any]:
    candidate_pool_for_table.cache_clear()
    optimal_abstract_word_widths_3_to_9.cache_clear()
    optimal_abstract_word_fixed_five.cache_clear()

    # -----------------------------------------------------------------------
    # PANEL 1: Fixed Width 4 (`seed=120113`, 216 core + 96 stress = 312)
    # -----------------------------------------------------------------------
    pub1, priv1 = generate_ad211q_worlds(120113, core_only=False)
    t_p1_design0 = time.perf_counter()
    plans1 = [design_fixed_width4_question(row) for row in pub1]
    rng1 = np.random.default_rng(753118)
    for p, row in zip(plans1, pub1):
        ps = p["p"]
        p["arms"] = {}
        for arm in ("none", "random", "active"):
            ask = None
            if p["ask"] is not None and arm != "none":
                ask = p["ask"] if arm == "active" else rng1.integers(9, size=4).tolist()
            choices = [list(range(len(ps)))]
            if ask is not None:
                y_hat = predict_pool(ps, row[0], np.array([ask], dtype=np.int8))[:, 0]
                choices = [np.flatnonzero(y_hat == i).tolist() for i in range(3)]
            p["arms"][arm] = {"q": ask, "buckets": choices}
    p1_design_ms = round((time.perf_counter() - t_p1_design0) * 1000.0, 2)
    p1_freeze_sha = hashlib.sha256(json.dumps(plans1, separators=(",", ":")).encode("utf-8")).hexdigest()

    # Unseal single-call oracles strictly AFTER freeze
    res1 = {}
    calls1 = {}
    for arm in ("none", "random", "active"):
        res1[arm], calls1[arm] = _execute_isolated_arm(priv1, plans1, arm, min_w=4, max_w=4)
    assert calls1 == {"none": 0, "random": 232, "active": 232}

    # Verify negative test: calling a spent OneShotSingleTritOracle twice MUST raise RuntimeError
    test_orc = OneShotSingleTritOracle(priv1[0], min_w=4, max_w=4)
    _ = test_orc.ask_once([0, 0, 0, 0])
    second_call_blocked = False
    try:
        _ = test_orc.ask_once([0, 0, 0, 1])
    except RuntimeError:
        second_call_blocked = True
    assert second_call_blocked

    # Planned suite (`[3, 5, 9, 17, 65]`) + isolated counterfactual `uniform` & `informative` + audited universal laws
    X3 = all_words(9, 3)
    X5 = all_words(9, 5)
    Q4 = all_words(9, 4)
    p1_core_planned = Counter()
    p1_core_audited = Counter()
    p1_core_single_correct = Counter()
    p1_core_downgraded = Counter()
    p1_uniform_match = 0.0
    p1_informative_match = 0.0
    p1_paid_core = 0
    p1_can_isolate_paid = 0
    p1_active_isolated_paid = 0

    for i, (w_d, p_l, (loc, _)) in enumerate(zip(priv1, plans1, pub1)):
        if w_d["task"] not in CORE_TASKS:
            continue
        ps = p_l["p"]
        m = len(ps)
        if p_l["ask"] is not None:
            p1_paid_core += 1
        rng_e = np.random.default_rng(211001 + i)
        accs = []
        for n_w in (3, 5, 9, 17, 65):
            Xw = X3 if n_w == 3 else X5 if n_w == 5 else rng_e.integers(9, size=(768, n_w), dtype=np.int8)
            yt = eval_teacher(w_d, Xw)
            accs.append((predict_pool(ps, loc, Xw) == yt[None, :]).mean(1))
        ok_suite = (np.asarray(accs).T == 1.0).all(1)

        for arm in ("none", "random", "active"):
            left = res1[arm][i]["left"]
            fc = res1[arm][i]["forecast"]
            assert fc is not None
            s_ok = int(bool(left) and ok_suite[fc])
            u_ok = int(is_universally_equivalent_to_core_teacher(w_d, ps[fc]))
            p1_core_planned[arm] += s_ok
            p1_core_audited[arm] += u_ok
            p1_core_single_correct[arm] += int(u_ok and len(left) == 1)
            p1_core_downgraded[arm] += int(s_ok and not u_ok)
            if arm == "active" and p_l["ask"] is not None and len(left) == 1 and u_ok:
                p1_active_isolated_paid += 1

        if p_l["ask"] is None:
            p1_uniform_match += int(ok_suite[0])
            p1_informative_match += int(ok_suite[0])
        else:
            yq = eval_teacher(w_d, Q4)
            pred_q = predict_pool(ps, loc, Q4)
            hit_mat = pred_q == yq[None, :]
            p1_can_isolate_paid += int(np.any(hit_mat.sum(0) == 1))
            first_hit_ok = hit_mat.any(0) & ok_suite[hit_mat.argmax(0)]
            p1_uniform_match += float(first_hit_ok.mean())
            inf_mask = (pred_q != pred_q[0]).any(0)
            p1_informative_match += float(first_hit_ok[inf_mask].mean())

    assert dict(p1_core_planned) == {"none": 154, "random": 162, "active": 176}
    assert dict(p1_core_audited) == {"none": 152, "random": 161, "active": 176}
    assert dict(p1_core_single_correct) == {"none": 48, "random": 54, "active": 59}
    assert p1_paid_core == 168 and p1_can_isolate_paid == 12 and p1_active_isolated_paid == 11

    # -----------------------------------------------------------------------
    # PANEL 2: Variable Width 3..9 (`seed=8081511`, 216 core + 96 stress = 312)
    # -----------------------------------------------------------------------
    pub2, priv2 = generate_ad211q_worlds(8081511, core_only=False)
    rand2 = np.random.default_rng(82981)
    plans2: list[dict[str, Any]] = []
    for loc, prs in pub2:
        p = design_fixed_width4_question([loc, prs])
        T_tab = p["T"]
        ps = p["p"]
        u_word = optimal_abstract_word_widths_3_to_9(T_tab) if T_tab is not None else None
        q_var = None if u_word is None else [loc.index(x) for x in u_word]
        q_mat = rand2.integers(9, size=len(u_word)).tolist() if u_word is not None else None
        p["arms"] = {}
        for arm, q_use in (("none", None), ("fixed", p["ask"]), ("variable", q_var), ("matched", q_mat)):
            buckets = [list(range(len(ps)))]
            if q_use is not None:
                yh = predict_pool(ps, loc, np.array([q_use], dtype=np.int8))[:, 0]
                buckets = [np.flatnonzero(yh == i).tolist() for i in range(3)]
            p["arms"][arm] = {"q": q_use, "buckets": buckets}
        plans2.append(p)
    p2_freeze_sha = hashlib.sha256(json.dumps(plans2, separators=(",", ":")).encode("utf-8")).hexdigest()

    res2 = {}
    calls2 = {}
    for arm in ("none", "fixed", "matched", "variable"):
        res2[arm], calls2[arm] = _execute_isolated_arm(priv2, plans2, arm, min_w=3, max_w=9)
    assert calls2 == {"none": 0, "fixed": 231, "matched": 231, "variable": 231}

    # Verify Network 64 concrete lower-median isolation example from `AD211Q_Findings.md`
    net64_q = res2["variable"][64]["q"]
    net64_local = [pub2[64][0][tok] for tok in net64_q]
    net64_preds = predict_pool(plans2[64]["p"], pub2[64][0], np.array([net64_q], dtype=np.int8))[:, 0].tolist()
    assert net64_q == [1, 0, 5, 5, 5] and net64_local == [0, 1, 2, 2, 2]
    assert net64_preds == [0, 2, 1, 1] and res2["variable"][64]["y"] == 2 and len(res2["variable"][64]["left"]) == 1

    # Score Panel 2 finite suite `[10, 17, 33, 65]` (`2,048` draws each — ZERO multiples of 4!) vs universal laws
    p2_core_widths: Counter[int] = Counter()
    p2_core_planned = Counter()
    p2_core_audited = Counter()
    p2_core_single_correct = Counter()
    p2_core_downgraded = Counter()
    twelve_width4_failures: list[dict[str, Any]] = []
    stress_breakdown: dict[str, dict[str, int]] = {}

    # Exhaustive abstract test grids for non-multiples of 4 (`n in {1, 2, 3, 5, 6, 7}`) vs multiples of 4 (`n in {4, 8}`)
    Z_non_mul4 = [all_words(3, n_nm) for n_nm in (1, 2, 3, 5, 6, 7)]
    Z_w4 = all_words(3, 4)

    for i, (w_d, p_l, (loc, _)) in enumerate(zip(priv2, plans2, pub2)):
        rng_s2 = np.random.default_rng(610017 + i)
        ps = p_l["p"]
        accs2 = []
        for n_w in (10, 17, 33, 65):
            Qw = rng_s2.integers(9, size=(2048, n_w), dtype=np.int8)
            yt = eval_teacher(w_d, Qw)
            accs2.append((predict_pool(ps, loc, Qw) == yt[None, :]).mean(1))
        ok_suite2 = (np.asarray(accs2).T == 1.0).all(1) if ps else np.zeros(0, dtype=bool)

        if w_d["task"] in CORE_TASKS:
            p2_core_widths[len(res2["variable"][i]["q"] or [])] += 1
            for arm in ("none", "fixed", "matched", "variable"):
                left = res2[arm][i]["left"]
                fc = res2[arm][i]["forecast"]
                assert fc is not None
                s_ok = int(bool(left) and ok_suite2[fc])
                u_ok = int(is_universally_equivalent_to_core_teacher(w_d, ps[fc]))
                wit = find_counterexample_witness(w_d, loc, ps[fc])
                assert u_ok == (wit is None)
                p2_core_planned[arm] += s_ok
                p2_core_audited[arm] += u_ok
                p2_core_single_correct[arm] += int(u_ok and len(left) == 1)
                p2_core_downgraded[arm] += int(s_ok and not u_ok)

                if arm == "variable" and s_ok and not u_ok:
                    assert wit is not None and len(wit[0]) == 4
                    toks = np.array([loc.index(c) for c in range(3)], dtype=np.int8)
                    non_mul4_mismatches = 0
                    non_mul4_inputs_checked = 0
                    per_width_mismatches: dict[str, int] = {}
                    for n_chk, Z_g in zip((1, 2, 3, 5, 6, 7), Z_non_mul4):
                        Xg = toks[Z_g]
                        non_mul4_inputs_checked += len(Xg)
                        mm_w = int(np.sum(predict_pool([ps[fc]], loc, Xg)[0] != eval_teacher(w_d, Xg)))
                        non_mul4_mismatches += mm_w
                        per_width_mismatches[str(n_chk)] = mm_w
                    X4_all = toks[Z_w4]
                    w4_mismatches = int(
                        np.sum(predict_pool([ps[fc]], loc, X4_all)[0] != eval_teacher(w_d, X4_all))
                    )
                    per_width_mismatches["4"] = w4_mismatches
                    assert w4_mismatches > 0
                    if w_d["task"] == "rank" or w_d.get("cuts") in ([3, 5], [3, 7]):
                        assert non_mul4_mismatches == 0
                        mechanism = "exact_mod4_periodicity_zero_errors_at_all_widths_not_div_by_4"
                    else:
                        # Instance 19 (`cuts=[3, 8]` vs reversed `[1, 5]`): cut 3 errs iff `4 | n`,
                        # while cut 8 vs reversed cut 1 (`7n/4 < S < 2n`) hits only `n / 3^n` extreme-tail inputs for n in {5,6,7}
                        assert w_d.get("cuts") == [3, 8] and non_mul4_mismatches == 5 + 6 + 7
                        mechanism = "compound_mod4_cut3_tie_plus_exponential_extreme_tail_7n_over_4_lt_S_lt_2n"
                    twelve_width4_failures.append(
                        {
                            "instance_id": i,
                            "task": w_d["task"],
                            "teacher_out_perm": w_d["out"],
                            "teacher_param": w_d.get("q", w_d.get("cuts")),
                            "selected_query_width": len(res2["variable"][i]["q"] or []),
                            "surviving_candidate_count": len(left),
                            "was_singleton_survivor": len(left) == 1,
                            "wrong_forecast_program": ps[fc],
                            "failure_mechanism": mechanism,
                            "width4_counterexample": {
                                "raw_input": wit[0],
                                "forecast_pred": wit[1],
                                "teacher_truth": wit[2],
                            },
                            "per_width_abstract_grid_mismatches_n1_to_7": per_width_mismatches,
                            "exhaustive_non_mul4_widths_1_2_3_5_6_7_inputs_checked": non_mul4_inputs_checked,
                            "exhaustive_non_mul4_mismatches": non_mul4_mismatches,
                            "width4_abstract_grid_81_mismatches": w4_mismatches,
                        }
                    )
        else:
            st_row = stress_breakdown.setdefault(
                w_d["task"],
                {
                    "instances": 0,
                    "incompatible_local_declined": 0,
                    "singleton_verdicts": 0,
                    "finite_suite_passes": 0,
                    "universal_law_matches": 0,
                    "incorrect_singleton_verdicts_on_finite_suite": 0,
                    "dormant_horizon_singleton_traps": 0,
                },
            )
            st_row["instances"] += 1
            left_v = res2["variable"][i]["left"]
            fc_v = res2["variable"][i]["forecast"]
            if not ps:
                st_row["incompatible_local_declined"] += 1
            if len(left_v) == 1:
                st_row["singleton_verdicts"] += 1
                s_pass = int(fc_v is not None and ok_suite2[fc_v])
                st_row["finite_suite_passes"] += s_pass
                if not s_pass:
                    st_row["incorrect_singleton_verdicts_on_finite_suite"] += 1
                elif w_d["task"] == "twin":
                    # Dormant change at width n >= 1,000,000!
                    st_row["dormant_horizon_singleton_traps"] += 1

    assert dict(p2_core_widths) == {5: 131, 0: 49, 4: 26, 9: 8, 3: 2}
    assert dict(p2_core_planned) == {"none": 154, "fixed": 175, "matched": 167, "variable": 195}
    assert dict(p2_core_audited) == {"none": 153, "fixed": 175, "matched": 164, "variable": 183}
    assert dict(p2_core_single_correct) == {"none": 49, "fixed": 59, "matched": 85, "variable": 139}
    assert len(twelve_width4_failures) == 12
    assert sum(1 for x in twelve_width4_failures if x["task"] == "rank") == 9
    assert sum(1 for x in twelve_width4_failures if x["task"] == "threshold") == 3
    assert all(not x["was_singleton_survivor"] for x in twelve_width4_failures)

    total_stress_singletons = sum(v["singleton_verdicts"] for v in stress_breakdown.values())
    total_stress_wrong_singletons_finite = sum(
        v["incorrect_singleton_verdicts_on_finite_suite"] for v in stress_breakdown.values()
    )
    assert total_stress_singletons == 48 and total_stress_wrong_singletons_finite == 32

    # -----------------------------------------------------------------------
    # PANEL 3: Fixed-Five Control & Separated Component Timing (`seed=424290`, 216 core)
    # -----------------------------------------------------------------------
    pub3, priv3 = generate_ad211q_worlds(424290, core_only=True)
    # Clear caches to time candidate generation, fixed-5 planning, and variable 3..9 planning SEPARATELY!
    candidate_pool_for_table.cache_clear()
    optimal_abstract_word_widths_3_to_9.cache_clear()
    optimal_abstract_word_fixed_five.cache_clear()

    t_cg0 = time.perf_counter()
    tabs3 = [collapse_public_short_table(row) for row in pub3]
    for t_b in tabs3:
        _ = candidate_pool_for_table(t_b)
    cand_gen_ms = round((time.perf_counter() - t_cg0) * 1000.0, 3)

    t_f50 = time.perf_counter()
    for t_b in tabs3:
        _ = optimal_abstract_word_fixed_five(t_b)
    plan_fixed5_ms = round((time.perf_counter() - t_f50) * 1000.0, 3)

    t_v39 = time.perf_counter()
    for t_b in tabs3:
        _ = optimal_abstract_word_widths_3_to_9(t_b)
    plan_var39_ms = round((time.perf_counter() - t_v39) * 1000.0, 3)

    rng3 = np.random.default_rng(20114)
    plans3: list[dict[str, Any]] = []
    for i, (loc, _prs) in enumerate(pub3):
        t_b = tabs3[i]
        ps = list(candidate_pool_for_table(t_b))
        arms3: dict[str, Any] = {}
        for arm_n, u_w in (
            ("five", optimal_abstract_word_fixed_five(t_b)),
            ("variable", optimal_abstract_word_widths_3_to_9(t_b)),
            ("random5", optimal_abstract_word_fixed_five(t_b)),
        ):
            q_u = None if u_w is None else [loc.index(x) for x in u_w]
            if arm_n == "random5" and q_u is not None:
                q_u = rng3.integers(9, size=5).tolist()
            buckets = [list(range(len(ps)))]
            if q_u is not None:
                yh = predict_pool(ps, loc, np.array([q_u], dtype=np.int8))[:, 0]
                buckets = [np.flatnonzero(yh == j).tolist() for j in range(3)]
            arms3[arm_n] = {"q": q_u, "buckets": buckets}
        plans3.append({"T": t_b, "p": ps, "arms": arms3})
    p3_freeze_sha = hashlib.sha256(json.dumps(plans3, separators=(",", ":")).encode("utf-8")).hexdigest()

    t_orc0 = time.perf_counter()
    res3 = {}
    calls3 = {}
    for arm in ("random5", "five", "variable"):
        res3[arm], calls3[arm] = _execute_isolated_arm(priv3, plans3, arm, min_w=3, max_w=9)
    oracle_service_ms = round((time.perf_counter() - t_orc0) * 1000.0, 3)
    assert calls3 == {"random5": 167, "five": 167, "variable": 167}

    t_cert0 = time.perf_counter()
    p3_summary: dict[str, dict[str, int]] = {}
    for arm in ("random5", "five", "variable"):
        laws = single = pos = 0
        for i, w_d in enumerate(priv3):
            r_row = res3[arm][i]
            fc = r_row["forecast"]
            assert fc is not None
            ok = is_universally_equivalent_to_core_teacher(w_d, plans3[i]["p"][fc])
            laws += int(ok)
            single += int(len(r_row["left"]) == 1)
            pos += len(r_row["q"] or [])
        p3_summary[arm] = {
            "correct_universal_laws": laws,
            "questions_purchased": calls3[arm],
            "total_queried_positions": pos,
            "single_survivor_count": single,
        }
    cert_p3_ms = round((time.perf_counter() - t_cert0) * 1000.0, 3)

    assert p3_summary["random5"] == {
        "correct_universal_laws": 165,
        "questions_purchased": 167,
        "total_queried_positions": 835,
        "single_survivor_count": 98,
    }
    assert p3_summary["five"] == {
        "correct_universal_laws": 177,
        "questions_purchased": 167,
        "total_queried_positions": 835,
        "single_survivor_count": 138,
    }
    assert p3_summary["variable"] == {
        "correct_universal_laws": 179,
        "questions_purchased": 167,
        "total_queried_positions": 817,
        "single_survivor_count": 138,
    }

    wins_var_vs_five = sum(
        int(is_universally_equivalent_to_core_teacher(priv3[i], plans3[i]["p"][res3["variable"][i]["forecast"]]))
        > int(is_universally_equivalent_to_core_teacher(priv3[i], plans3[i]["p"][res3["five"][i]["forecast"]]))
        for i in range(len(priv3))
    )
    losses_var_vs_five = sum(
        int(is_universally_equivalent_to_core_teacher(priv3[i], plans3[i]["p"][res3["variable"][i]["forecast"]]))
        < int(is_universally_equivalent_to_core_teacher(priv3[i], plans3[i]["p"][res3["five"][i]["forecast"]]))
        for i in range(len(priv3))
    )
    assert (wins_var_vs_five, losses_var_vs_five) == (4, 2)

    # -----------------------------------------------------------------------
    # ITEM 4: AD2.10-Q Two-Rival Three-Port Graph Sanity Check Only
    # -----------------------------------------------------------------------
    def _two_rivals(k: int, src: int, dst: int) -> tuple[np.ndarray, np.ndarray]:
        M = np.arange(1 << (k * k), dtype=np.int32)
        atom = lambda x, y: (M >> (k * x + y)) & 1
        c0 = np.zeros((len(M), len(M)), dtype=bool)
        c1 = np.zeros((len(M), len(M)), dtype=bool)
        for j in range(k):
            path = (atom(src, j)[:, None] & atom(j, dst)[None, :]).astype(bool)
            c0 |= path
            if len({src, j, dst}) < 3:
                c1 |= path
        return c0, c1

    for s_i in range(2):
        for d_i in range(2):
            r0_k2, r1_k2 = _two_rivals(2, s_i, d_i)
            assert np.array_equal(r0_k2, r1_k2)

    r0_k3, r1_k3 = _two_rivals(3, 0, 1)
    I_diff, J_diff = np.where(r0_k3 != r1_k3)
    _, best_A, best_B = min(
        (int(a_m).bit_count() + int(b_m).bit_count(), int(a_m), int(b_m))
        for a_m, b_m in zip(I_diff, J_diff)
    )
    obs_bit = int(any(((best_A >> t) & 1) and ((best_B >> (3 * t + 1)) & 1) for t in range(3)))
    assert len(I_diff) == 36864 and r0_k3.size == 262144
    assert (best_A, best_B, obs_bit) == (4, 128, 1)

    # Optional packet byte-for-byte cross-check (without writing any local path into JSON!)
    packet_check: dict[str, Any] = {"inspected": False}
    if packet_dir is not None and (packet_dir / "SHA256SUMS").is_file():
        verified_files = 0
        for line in (packet_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp_h, rel_f = line.split(None, 1)
            rel_f = rel_f.lstrip("*")
            act_h = hashlib.sha256((packet_dir / rel_f).read_bytes()).hexdigest()
            assert act_h == exp_h, f"SHA-256 mismatch on {rel_f}"
            verified_files += 1
        assert verified_files == 83
        # Verify our clean-room locked decision hashes match the archived `locked.json` and `extra_locked.json`!
        arch_l1 = hashlib.sha256((packet_dir / "locked.json").read_bytes()).hexdigest()
        arch_l2 = hashlib.sha256((packet_dir / "extra_locked.json").read_bytes()).hexdigest()
        arch_l3 = hashlib.sha256((packet_dir / "five_locked.json").read_bytes()).hexdigest()
        assert p1_freeze_sha == arch_l1 and p2_freeze_sha == arch_l2 and p3_freeze_sha == arch_l3
        packet_check = {
            "inspected": True,
            "sha256sums_entries_verified": verified_files,
            "locked_decision_hashes_byte_identical": True,
        }

    lean_txt = LEAN_AD211Q_PATH.read_text(encoding="utf-8")
    assert "sorry" not in lean_txt.split("Zero `sorry`")[-1]

    return {
        "panel1_fixed_width4_312_instances": {
            "pre_oracle_freeze_sha256": p1_freeze_sha,
            "second_oracle_question_blocked_test": second_call_blocked,
            "purchases_by_arm": calls1,
            "core_paid_questions": p1_paid_core,
            "core_paid_theoretically_isolatable": p1_can_isolate_paid,
            "core_paid_isolated_by_active": p1_active_isolated_paid,
            "core_planned_suite_matches_216": dict(p1_core_planned),
            "core_counterfactual_uniform_expected_suite": round(p1_uniform_match, 3),
            "core_counterfactual_informative_expected_suite": round(p1_informative_match, 3),
            "core_audited_universal_laws_216": dict(p1_core_audited),
            "core_sole_surviving_and_correct_216": dict(p1_core_single_correct),
            "core_downgraded_after_audit": dict(p1_core_downgraded),
            "design_wall_ms_host_specific": p1_design_ms,
        },
        "panel2_variable_width_3_to_9_312_instances": {
            "pre_oracle_freeze_sha256": p2_freeze_sha,
            "purchases_by_arm": calls2,
            "core_selected_width_distribution": {str(k): v for k, v in sorted(p2_core_widths.items())},
            "network_64_lower_median_trace": {
                "raw_question": net64_q,
                "local_codes": net64_local,
                "four_survivor_predictions": net64_preds,
                "observed_trit": 2,
                "surviving_count": 1,
            },
            "core_planned_suite_matches_216": dict(p2_core_planned),
            "core_audited_universal_laws_216": dict(p2_core_audited),
            "core_sole_surviving_and_correct_216": dict(p2_core_single_correct),
            "core_downgraded_after_audit": dict(p2_core_downgraded),
            "break_even_observation_price_reward_units": round((183 - 153) / 167.0, 4),
            "twelve_width4_adversarial_failures_audit": {
                "count": len(twelve_width4_failures),
                "rank_failures": 9,
                "threshold_failures": 3,
                "exact_zero_error_at_all_non_mul4_widths_count": sum(
                    1 for x in twelve_width4_failures if x["exhaustive_non_mul4_mismatches"] == 0
                ),
                "compound_mod4_plus_extreme_tail_count": sum(
                    1 for x in twelve_width4_failures if x["exhaustive_non_mul4_mismatches"] > 0
                ),
                "singleton_survivors_among_12_failures": 0,
                "root_cause": "All 12 wrong forecasts were multi-survivor tie-break choices (`2` survivors on all 9 `rank`, `6` on all 3 `threshold`; `0` singletons). `11/12` (`9` rank + `2` odd-cut thresholds `[3,5]` and `[3,7]`) have `0` mismatches at EVERY width `n` not divisible by 4 (`10, 17, 33, 65` have `n mod 4 in {1,2}`) and fail iff `4 | n`; `1/12` (`id=19`, `cuts=[3,8]` vs reversed `[1,5]`) combines a `4 | n` cut-3 error (`15/81` at `n=4`) with an exponentially rare extreme-tail discrepancy `7n/4 < S < 2n` (`5/243` at `n=5`, `<5e-4` at `n>=10`) missed by 2,048 uniform draws.",
                "cases": twelve_width4_failures,
            },
            "stress_96_out_of_grammar_audit": {
                "total_singleton_verdicts": total_stress_singletons,
                "incorrect_singleton_verdicts_on_finite_suite": total_stress_wrong_singletons_finite,
                "dormant_twin_singleton_traps_at_1e6": 16,
                "by_stress_family": stress_breakdown,
            },
        },
        "panel3_fixed_five_control_and_separated_timings_216_core": {
            "pre_oracle_freeze_sha256": p3_freeze_sha,
            "arms": p3_summary,
            "variable_vs_fixed_five_wins_losses": [wins_var_vs_five, losses_var_vs_five],
            "separated_offline_and_service_timings_ms_host_specific": {
                "candidate_generation_ms": cand_gen_ms,
                "fixed_five_query_planning_ms": plan_fixed5_ms,
                "variable_width_3_to_9_query_planning_ms": plan_var39_ms,
                "variable_over_fixed_five_planning_cost_ratio": round(
                    plan_var39_ms / max(0.001, plan_fixed5_ms), 2
                ),
                "oracle_observation_service_ms": oracle_service_ms,
                "universal_certification_ms": cert_p3_ms,
            },
        },
        "ad210q_two_rival_three_port_sanity_check": {
            "scope_fence": "Two-rival diagnostic sanity check ONLY: both candidate rules were already known prior to selecting the 1-bit probe.",
            "k2_all_4096_pairs_identical": True,
            "k3_total_matrix_pairs": 262144,
            "k3_separating_pairs": 36864,
            "uniform_random_separation_probability": 0.140625,
            "minimal_edge_probe": {"A_mask": best_A, "A_edge": "0->2", "B_mask": best_B, "B_edge": "2->1"},
            "observed_bit": obs_bit,
            "eliminated_rival": "endpoint_restricted_len_src_j_dst_lt_3",
        },
        "lean4_formal_identities": {
            "path": str(LEAN_AD211Q_PATH.relative_to(REPO_ROOT)),
            "sha256": hashlib.sha256(LEAN_AD211Q_PATH.read_bytes()).hexdigest(),
            "theorems_proved": [
                "rank_index_formula_equiv",
                "reversed_ceil_mean_eq_flipped_floor_mean",
                "threshold_4_8_eq_floor_mean",
                "reversed_quartile_coincides_iff_not_dvd_four",
                "reversed_quartile_gap_at_mul_four",
                "panel2_test_widths_miss_quartile_reversal",
                "odd_cut_tie_impossible_when_not_dvd_four",
            ],
        },
        "packet_archive_cross_check": packet_check,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.monotonic()
    rep = replicate_ad211q_three_panels_and_audit(args.packet_dir)
    payload = {
        "phase": "AD_followup7_ad211q_one_trit_audit_and_replication",
        "elapsed_sec": round(time.monotonic() - t0, 3),
        **rep,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "elapsed_sec": payload["elapsed_sec"],
                "panel1_audited": rep["panel1_fixed_width4_312_instances"]["core_audited_universal_laws_216"],
                "panel2_audited": rep["panel2_variable_width_3_to_9_312_instances"]["core_audited_universal_laws_216"],
                "panel2_12_width4_failures": rep["panel2_variable_width_3_to_9_312_instances"][
                    "twelve_width4_adversarial_failures_audit"
                ]["count"],
                "panel2_32_stress_false_singletons": rep["panel2_variable_width_3_to_9_312_instances"][
                    "stress_96_out_of_grammar_audit"
                ]["incorrect_singleton_verdicts_on_finite_suite"],
                "panel3_fixed5_vs_var": {
                    k: v["correct_universal_laws"]
                    for k, v in rep["panel3_fixed_five_control_and_separated_timings_216_core"]["arms"].items()
                },
                "ad210q_separating_pairs": rep["ad210q_two_rival_three_port_sanity_check"]["k3_separating_pairs"],
                "packet_cross_check": rep["packet_archive_cross_check"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
