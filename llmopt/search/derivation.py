"""Derivation search: Stockfish-for-math foundations (roadmap #1).

Chess mapping: a State is a position (expression + goal kind); a Move
is a sympy rewrite applied to the whole expression; the move layer only
ever emits *legal* moves — sympy performs the rewrite, so unlike a
model-proposed edit, a generated successor cannot be mathematically
wrong, only unhelpful. The HCE (hand-crafted evaluation, chess sense)
scores states; beam search minimizes it.

This module is deliberately model-free: enumerated moves + HCE + beam
is the rung-0 engine. The fine-tuned model slots in later as a move
*proposer* (ordering/pruning the enumeration), exactly like a policy
net in front of a classical searcher.

HCE v0 (lower = better):
- tree size (sympy count_ops) — solving usually shrinks things
- unsolved-operator count: nodes a finished answer cannot contain
  (Derivative, Integral, Limit) weigh heavily
- small step penalty per ply to prefer short derivations
Calibration harness (does HCE correlate with solve rate?) lives in the
bench script, per the roadmap.

Rung 1 (2026-07-06): doit_one is gone from the move set. Moves are
(rule, Derivative-node) pairs from search.rules — the search composes
the derivation and sympy is demoted to per-edge verifier (verify_edge).
Algebra cleanup moves are kept trimmed (no simplify: an algebra
mega-move that collapses plies). doit remains available to the
verifier and to tests as ground truth. Rung 2 adds integration rules
(u-sub via Subs carriers, stepwise by-parts); Limit states remain
unsolvable. Integral edges verify modulo additive constants. Specs:
docs/superpowers/specs/2026-07-06-hce-rung1-primitive-moves-design.md
docs/superpowers/specs/2026-07-07-rung2-integration-moves-design.md
"""

from __future__ import annotations

import signal
import time
import zlib
from dataclasses import dataclass, field
from typing import Callable, Iterator

import sympy as sp

from llmopt.search.rules import CORE_RULES, INT_RULES, LIM_RULES, MACRO_RULES

UNSOLVED = (sp.Derivative, sp.Integral, sp.Limit)


@dataclass(frozen=True)
class State:
    expr: sp.Expr
    plies: int = 0
    history: tuple[str, ...] = field(default_factory=tuple)

    def key(self) -> str:
        return sp.srepr(self.expr)


def is_solved(state: State) -> bool:
    return not state.expr.has(*UNSOLVED)


def hce(state: State) -> float:
    """Hand-crafted evaluation, v0. Lower is better."""
    unsolved = sum(1 for _ in state.expr.atoms(*UNSOLVED))
    return 100.0 * unsolved + float(sp.count_ops(state.expr)) + 0.1 * state.plies


# ------------------------------------------------------------- moves

ALGEBRA_MOVES: list[tuple[str, Callable[[sp.Expr], sp.Expr]]] = [
    ("expand", sp.expand),
    ("factor", sp.factor),
    ("cancel", sp.cancel),
    ("together", sp.together),
    ("trigsimp", sp.trigsimp),
    ("powsimp", sp.powsimp),
    ("subs_eval", lambda e: _subs_eval(e)),
    ("euler", lambda e: _euler_rewrite(e)),
]


def _euler_rewrite(e: sp.Expr) -> sp.Expr:
    """The ceiling-mover (Artin's complex-numbers thread): rewrite trig
    to complex exponentials so integrals with no real-form derivation
    (e.g. sin^2) become exponential chains the EXISTING rules solve.
    Only fires when trig sits under an unsolved Integral (elsewhere it
    just bloats states for the HCE to bury)."""
    if not any(i.has(sp.sin, sp.cos, sp.tan) for i in e.atoms(sp.Integral)):
        return e
    return sp.expand(e.rewrite(sp.exp))


def _subs_eval(e: sp.Expr) -> sp.Expr:
    """Back-substitute solved Subs carriers (from i_usub) — a visible ply."""
    repl = {s: s.doit() for s in e.atoms(sp.Subs) if not s.expr.has(*UNSOLVED)}
    return e.xreplace(repl) if repl else e


def _is_zero(d: sp.Expr, *, exact: bool = False) -> bool:
    """Bounded zero-test for edge verification.

    When ``exact=False`` (default in-search mode), uses an expand fast path
    followed by a 3-point numerical screen (with mixed signs) for
    branch-free expressions to avoid 20+ minute simplify() stalls on complex
    intermediate states. This numerical screen is a fast heuristic filter,
    NOT a general symbolic proof of identity. Expressions containing
    branch-cut / sign-sensitive operators (Abs, sign, log, Piecewise,
    fractional powers) or calls with ``exact=True`` bypass the numerical
    screen and require exact symbolic simplification ``sp.simplify(d) == 0``.
    """
    d = sp.expand(d)
    if d == 0:
        return True
    if d.has(sp.Integral, sp.Subs):
        # unsolved carriers survived structural cancellation (nested
        # i_parts residue). evalf here would run numerical QUADRATURE
        # (measured minutes per edge) and simplify is no better. Reject:
        # verification incompleteness only prunes a legal move — it can
        # never admit an illegal one, so soundness is preserved.
        return False
    frees = sorted(d.free_symbols, key=str)
    has_branch = (
        d.has(sp.Abs, sp.sign, sp.log, sp.Piecewise)
        or any(not p.exp.is_integer for p in d.atoms(sp.Pow))
    )
    if frees and not exact and not has_branch:
        decided = True
        signs = (1, -1, 1)
        for k in range(3):
            subs = {
                v: signs[k] * (
                    sp.Rational(7183, 10000) + sp.Rational(17 * (k + 1) + 5 * i, 100)
                )
                for i, v in enumerate(frees)
            }
            try:
                val = complex(d.evalf(30, subs=subs))
            except Exception:
                decided = False
                break
            if abs(val) > 1e-15:
                return False
            if abs(val) > 1e-25:  # suspicious near-zero: escalate
                decided = False
                break
        if decided:
            return True
    return sp.simplify(d) == 0


def verify_edge(parent: sp.Expr, child: sp.Expr, *, exact: bool = False) -> bool:
    """Oracle check: a legal move preserves the value. Integral edges
    are verified modulo an additive constant (antiderivatives are an
    equivalence class); Derivative-only edges must match exactly.

    Integral edges are checked by DIFFERENTIATING the difference, not
    by doit(): d/dx of an unevaluated Integral is just its integrand,
    so the check never asks sympy to integrate — the first version did
    (one full integration per candidate edge) and was ~100x slower.
    Derivative of the difference vanishing for every free symbol is
    exactly equality-mod-constant."""
    # Timeboxed: .doit() on a diff'd nested Integral (i_parts emits
    # Integral(g, x, x)) hands the residue to heurisch — sympy's own
    # integrator, 1.7-60s per edge (2026-07-10 profile: 63s of a 120s
    # wall inside verify). A verify that can't finish inside the box
    # returns False: conservative-sound (may reject a true edge,
    # never accepts a false one).
    # doit(integrals=False): a diff'd nested Integral must NEVER be
    # handed to sympy's integrators — heurisch legally burned its full
    # 2s box on 34/34 verifies (56s of a 90s wall, second profile).
    # Structurally-equal Integral atoms cancel in the subtraction;
    # survivors are rejected by _is_zero's carrier check, which is the
    # same conservative-sound outcome heurisch was buying slowly.
    def _check() -> bool:
        try:
            if parent.has(sp.Integral):
                has_def = any(
                    len(lim) > 1
                    for it in parent.atoms(sp.Integral)
                    for lim in it.limits
                )
                frees = parent.free_symbols | child.free_symbols
                if has_def or not frees:
                    return _is_zero(parent.doit() - child.doit(), exact=exact)
                d = parent - child
                return all(
                    _is_zero(sp.diff(d, v).doit(integrals=False), exact=exact)
                    for v in frees)
            return _is_zero(parent.doit(integrals=False)
                            - child.doit(integrals=False), exact=exact)
        except Exception:
            return False

    return _timeboxed(_check, default=False)


class _RuleTimeout(BaseException):
    # BaseException so a rule's own broad `except Exception` can't
    # swallow it (pathology #4's lesson)
    pass


RULE_WALL = 2.0  # seconds per rule/move application


def _timeboxed(fn, *args, default):
    """Run fn under a RULE_WALL timer, returning default on timeout or
    crash. Cooperates with the scripts' outer signal.alarm wall: the
    outer timer's remaining time is saved and restored (minus elapsed),
    so per-rule boxes never extend a search's total budget. If the
    OUTER wall expires while a rule runs, our handler fires instead;
    the restored remainder (floored at 50ms) re-raises it promptly.
    Main-thread only, like every signal user in this repo."""
    remaining, _ = signal.getitimer(signal.ITIMER_REAL)
    old_handler = signal.getsignal(signal.SIGALRM)

    def _fire(signum, frame):
        raise _RuleTimeout()

    signal.signal(signal.SIGALRM, _fire)
    wall = RULE_WALL  # module global: replay_verify raises it
    budget = wall if remaining <= 0 else min(wall, remaining)
    signal.setitimer(signal.ITIMER_REAL, budget)
    t0 = time.monotonic()
    try:
        return fn(*args)
    except _RuleTimeout:
        # if the OUTER wall expired while we held the handler, this
        # fire belongs to it — re-raise through the outer handler or
        # the box would convert the search's whole wall into rule
        # timeouts forever (measured in the unit test)
        if (remaining > 0 and time.monotonic() - t0 >= remaining
                and callable(old_handler)):
            signal.signal(signal.SIGALRM, old_handler)
            old_handler(signal.SIGALRM, None)
        return default
    except Exception:
        return default
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if remaining > 0:
            left = remaining - (time.monotonic() - t0)
            signal.setitimer(signal.ITIMER_REAL, max(0.05, left))


_RULE_CACHE: dict = {}  # (rule id, node) -> candidates; nodes are
# immutable sympy objects (hashable), rules pure — sound to memoize


def successors(
    state: State, *, use_macros: bool = False, verify_p: float = 1.0,
    only_rules: "set[str] | None" = None,
    move_filter: "Callable[[str], bool] | None" = None,
    exact: bool = False,
) -> Iterator[tuple[str, State]]:
    """Legal, non-identity, sympy-verified successor states. Rule moves
    target one Derivative node ((rule, node) pairs — real branching);
    algebra moves rewrite the whole expression.

    verify_p < 1 samples which edges pay the oracle (deterministic in
    the child key, so runs reproduce). Soundness lives at the boundary:
    beam_search replays and FULLY verifies any winning path before
    reporting solved — sampling can only waste search, never emit a
    wrong answer (spec O2, 2026-07-07-engine-optimizations-design.md)."""
    seen = {state.key()}
    rules = CORE_RULES + MACRO_RULES if use_macros else CORE_RULES

    def want(name: str) -> bool:
        return only_rules is None or name in only_rules

    rules = [(n, r) for n, r in rules if want(n)]

    def emit(name: str, new_expr: sp.Expr) -> Iterator[tuple[str, State]]:
        child = State(new_expr, state.plies + 1, state.history + (name,))
        if child.key() in seen:
            return
        if verify_p >= 1.0 or (zlib.crc32(child.key().encode("utf-8")) % 1000) < verify_p * 1000:
            # timed-out verification rejects the edge (safe direction)
            if not _timeboxed(
                lambda a, b: verify_edge(a, b, exact=exact),
                state.expr, new_expr, default=False,
            ):
                return
        seen.add(child.key())
        yield name, child

    def _safe(rule, node) -> list:
        # a rule crashing deep in sympy (measured: i_usub's simplify
        # reached manualintegrate's non-real comparison on a euler
        # state) must cost one move, never the whole search — and a
        # rule STALLING on a monster expression must cost one time
        # box, never the wall (the L4 timeout economics: the blow-up
        # bill is paid generating children, so the budget must live
        # here, not at queue insertion)
        # rules are pure functions of the node, and the same subnode
        # recurs across sibling states (every i_sum split preserves
        # the other integrals) — memoize per (rule, node)
        k = (id(rule), node)
        if k in _RULE_CACHE:
            return _RULE_CACHE[k]
        out = _timeboxed(rule, node, default=[])
        if len(_RULE_CACHE) < 200_000:  # bound growth, keep it simple
            _RULE_CACHE[k] = out
        return out

    for node in sorted(state.expr.atoms(sp.Derivative), key=sp.count_ops):
        node_s = None  # sstr only when needed: labels are lazy
        for rule_name, rule in rules:
            if move_filter is not None:
                node_s = node_s or sp.sstr(node)
                if not move_filter(f"{rule_name}@{node_s}"):
                    continue
            for rewrite in _safe(rule, node):
                node_s = node_s or sp.sstr(node)
                yield from emit(f"{rule_name}@{node_s}",
                                state.expr.xreplace({node: rewrite}))
    for node in sorted(state.expr.atoms(sp.Integral), key=sp.count_ops):
        # multi-limit integrals (sympy collapses ∫∫f at construction, e.g.
        # from a du=1 by-parts split): peel — apply rules to the innermost
        # limit, rewrap the rest. Rules themselves stay single-limit.
        nested = len(node.limits) > 1
        inner = sp.Integral(node.function, node.limits[0]) if nested else node
        inner_s = None
        for rule_name, rule in INT_RULES:
            if not want(rule_name):
                continue
            if move_filter is not None:
                inner_s = inner_s or sp.sstr(inner)
                if not move_filter(f"{rule_name}@{inner_s}"):
                    continue
            for rewrite in _safe(rule, inner):
                new_node = (
                    sp.Integral(rewrite, *node.limits[1:]) if nested else rewrite
                )
                inner_s = inner_s or sp.sstr(inner)
                yield from emit(f"{rule_name}@{inner_s}",
                                state.expr.xreplace({node: new_node}))
    for node in sorted(state.expr.atoms(sp.Limit), key=sp.count_ops):
        node_s = None
        for rule_name, rule in LIM_RULES:
            if not want(rule_name):
                continue
            if move_filter is not None:
                node_s = node_s or sp.sstr(node)
                if not move_filter(f"{rule_name}@{node_s}"):
                    continue
            for rewrite in _safe(rule, node):
                node_s = node_s or sp.sstr(node)
                yield from emit(f"{rule_name}@{node_s}",
                                state.expr.xreplace({node: rewrite}))
    for name, fn in ALGEBRA_MOVES:
        # same time box: trigsimp/factor on a monster state can stall
        if not want(name):
            continue
        new = _timeboxed(fn, state.expr, default=None)
        if new is None:
            continue
        yield from emit(name, new)


# ------------------------------------------------------------- search

@dataclass
class SearchResult:
    solved: bool
    state: State
    nodes: int
    corrupted: bool = False  # a sampled-mode winning path failed full
    # verification and was discarded (honest-accounting counter)


def replay_verify(
    root: sp.Expr,
    history: tuple[str, ...],
    expected_expr: sp.Expr | None = None,
    *,
    exact: bool = True,
) -> bool:
    """Fully re-verify a winning path edge by edge (verify_p=1).

    Runs with a generous rule wall: in-search verification is allowed
    to be impatient (a timed-out verify just rejects one candidate
    edge), but the soundness BOUNDARY replays only a handful of edges
    per solve and must not discard a real win over a 2s budget
    (measured: i_ansatz_exp's verify exceeded RULE_WALL and flagged a
    correct path corrupted).

    Labels are NOT unique: multi-branch rules (i_parts' (u,dv) splits,
    i_usub's candidates) emit several children under one name, so a
    first-match walk can follow the wrong sibling and falsely flag a
    real win corrupted (latent since rung 2; exposed when the autopsy
    rules made multi-split wins common). Replay therefore BACKTRACKS
    over all same-label children and checks that the terminal state is
    solved (and matches expected_expr when provided)."""
    global RULE_WALL
    saved, RULE_WALL = RULE_WALL, 60.0

    def walk(cur: State, i: int) -> bool:
        if i == len(history):
            if not is_solved(cur):
                return False
            if expected_expr is not None and cur.expr != expected_expr:
                return False
            return True
        for name, child in successors(
            cur, use_macros=True, verify_p=1.0, exact=exact
        ):
            if name == history[i] and walk(child, i + 1):
                return True
        return False

    try:
        return walk(State(root), 0)
    finally:
        RULE_WALL = saved


def beam_search(
    expr: sp.Expr,
    *,
    width: int = 8,
    max_plies: int = 12,
    max_nodes: int | None = None,
    use_macros: bool = False,
    trace: list[State] | None = None,
    eval_fn: Callable[[State], float] = hce,
    proposer: Callable[
        [State, list[tuple[str, State]]], list[tuple[str, State]]
    ]
    | None = None,
    propose_k: int | Callable[..., int] | None = None,
    verify_p: float = 1.0,
    exact: bool = False,
    state_filter: "Callable[[State], bool] | None" = None,
    select_fn: "Callable[[list[State], int], list[State]] | None" = None,
    expand_rules: "Callable[[State], set[str] | None] | None" = None,
    ply_hook: "Callable[[int, list[State], int], bool] | None" = None,
) -> SearchResult:
    """Minimize hce over the rewrite tree. Returns the best solved
    state found, else the best-evaluated state at exhaustion."""
    root = State(expr)
    if is_solved(root):
        return SearchResult(True, root, 1)
    beam = [root]
    best_solved: State | None = None
    visited = {root.key()}
    nodes = 1
    for ply in range(max_plies):
        candidates: list[State] = []
        for s in beam:
            # policy-gated expansion: evaluate only the predicted rule
            # subset; empty result falls back to the full rule set
            # (a gate miss costs one full expansion, never a solution)
            gate = expand_rules(s) if expand_rules is not None else None
            kids = list(successors(s, use_macros=use_macros,
                                   verify_p=verify_p, exact=exact,
                                   only_rules=gate))
            if not kids and gate is not None:
                kids = list(successors(s, use_macros=use_macros,
                                       verify_p=verify_p, exact=exact))
            scores = None
            if proposer is not None:
                out = proposer(s, kids)
                if isinstance(out, tuple):
                    kids, scores = out
                else:
                    kids = out
            if propose_k is not None:
                k = (propose_k(s, kids, scores) if callable(propose_k)
                     else propose_k)
                kk = max(1, int(k))
                # never guillotine a terminal: a kid that is already
                # a complete solution must survive any proposal cut
                # (measured 2026-07-11: the policy ranked i_heurisch's
                # SOLVED kid 5th on rational integrands; k=3 cut a
                # finished answer on 7/60 L6 problems)
                kids = kids[:kk] + [kc for kc in kids[kk:]
                                    if is_solved(kc[1])]
            for _, child in kids:
                if child.key() in visited:
                    continue
                visited.add(child.key())
                if state_filter is not None and not state_filter(child):
                    continue  # e.g. magic.is_dead: theorem-certified cut
                if trace is not None:
                    trace.append(child)
                nodes += 1
                if is_solved(child) and (
                    best_solved is None or eval_fn(child) < eval_fn(best_solved)
                ):
                    best_solved = child
                candidates.append(child)
                if max_nodes is not None and nodes >= max_nodes:
                    break
            if max_nodes is not None and nodes >= max_nodes:
                break
        if max_nodes is not None and nodes >= max_nodes:
            break
        if not candidates:
            break
        candidates.sort(key=eval_fn)
        # select_fn sees eval-sorted candidates; default = pure top-width
        # (entropy-bonus experiment: bench_entropy_beam.py)
        beam = (select_fn(candidates, width) if select_fn is not None
                else candidates[:width])
        # a solved state that also tops the beam won't improve: stop
        if best_solved is not None and eval_fn(best_solved) <= eval_fn(beam[0]):
            break
        # engine-level regret (2026-07-12): the wall anatomy says
        # solves average ~0.3s and failures burn the 120s wall — a
        # hook that reads the live beam and predicts doom lets the
        # caller abort and bank the wall. Observation point only;
        # policy (probe + swept threshold) lives with the caller.
        if ply_hook is not None and best_solved is None:
            if ply_hook(ply, beam, nodes):
                break
    if best_solved is not None:
        if (verify_p < 1.0 or not exact) and not replay_verify(
            expr, best_solved.history, expected_expr=best_solved.expr, exact=True
        ):
            # sampled or fast-evalf mode let a corrupted path through: discard, report
            return SearchResult(False, min(beam, key=eval_fn), nodes,
                                corrupted=True)
        return SearchResult(True, best_solved, nodes)
    return SearchResult(False, min(beam, key=eval_fn), nodes)
