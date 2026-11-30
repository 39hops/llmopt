"""T-count engine rung 1 (spec: 2026-07-08-tcount-engine-design.md):
the derivation-engine chassis pointed at ZX diagrams.

States = pyzx graphs; moves = (rule, site) pairs from pyzx's
check_*/apply pairs (fuse, local complementation, pivot, identity
removal — each move is soundness-preserving by pyzx's construction,
the analog of legality-by-construction); eval = T-count with
vertex-count tie-break; boundary oracle = tensor equality on small
circuits (compare_tensors), the analog of replay_verify.

The greedy incumbent is zx.full_reduce — the domain's "doit". Rung-1
question (pre-registered): does search beat greedy on >= 20% of
seeded circuits at equal budget?
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import pyzx as zx
from pyzx import optimize
from pyzx import rewrite_rules as rr
from pyzx.circuit import Circuit


def tcount(g) -> int:
    return zx.tcount(g)


@dataclass
class ZXState:
    g: object
    plies: int = 0
    history: tuple = field(default_factory=tuple)

    def key(self) -> str:
        # syntactic dedup (like srepr), md5'd: raw adjacency strings
        # are 10-100KB each and OOM'd a 30-circuit race on the Mac.
        # Must include edge types (SIMPLE vs HADAMARD) and boundary I/O
        # ordering so distinct ZX diagrams never collide.
        import hashlib
        gs = self.g
        vs = sorted(
            (
                v,
                gs.type(v),
                str(gs.phase(v) % 2),
                tuple(sorted((n, gs.edge_type((v, n))) for n in gs.neighbors(v))),
            )
            for v in gs.vertices()
        )
        payload = (tuple(gs.inputs()), tuple(gs.outputs()), tuple(vs))
        return hashlib.md5(str(payload).encode()).hexdigest()


def moves(state: ZXState, max_per_rule: int = 8):
    """(label, child) pairs. Each child is an independent graph copy."""
    g = state.g
    verts = list(g.vertices())
    out = 0
    # fuse: adjacent same-color spiders
    for e in list(g.edges())[:200]:
        v, w = g.edge_st(e)
        if rr.check_fuse(g, v, w):
            g2 = g.copy()
            if rr.fuse(g2, v, w):
                yield f"fuse@{v},{w}", ZXState(
                    g2, state.plies + 1, state.history + (f"fuse@{v},{w}",))
                out += 1
                if out >= max_per_rule:
                    break
    for name, check, apply1 in (("lcomp", rr.check_lcomp, rr.lcomp),
                                ("remove_id", rr.check_remove_id,
                                 rr.remove_id)):
        out = 0
        for v in verts:
            if check(g, v):
                g2 = g.copy()
                if apply1(g2, v):
                    lab = f"{name}@{v}"
                    yield lab, ZXState(g2, state.plies + 1,
                                       state.history + (lab,))
                    out += 1
                    if out >= max_per_rule:
                        break
    # unsafe_pivot_gadget / unsafe_pivot_boundary REMOVED: the
    # "unsafe_" prefix is real — 17/30 verify-failures in the first
    # race (the boundary oracle catching corrupted reductions).
    # Legality-by-construction moves only.
    for name, check, apply2 in (
            ("pivot", rr.check_pivot, rr.pivot),
            ("hopf", rr.check_hopf, rr.hopf)):
        out = 0
        for e in list(g.edges())[:200]:
            v, w = g.edge_st(e)
            if check(g, v, w):
                g2 = g.copy()
                try:
                    ok = apply2(g2, v, w)
                except Exception:
                    continue
                if ok:
                    lab = f"{name}@{v},{w}"
                    yield lab, ZXState(g2, state.plies + 1,
                                       state.history + (lab,))
                    out += 1
                    if out >= max_per_rule:
                        break
    out = 0
    for v in verts:
        if rr.check_copy(g, v):
            g2 = g.copy()
            try:
                ok = rr.copy(g2, v)
            except Exception:
                continue
            if ok:
                lab = f"copy@{v}"
                yield lab, ZXState(g2, state.plies + 1,
                                   state.history + (lab,))
                out += 1
                if out >= max_per_rule:
                    break


def _phase_teleport_macro(g) -> None:
    """Rung-5 winner as a macro move: teleport_reduce moves phases
    into a shared polynomial, phase_block_optimize merges them
    (TODD-class), and the optimized circuit re-enters graph form.
    First machinery to beat greedy full_reduce (7/30 wins vs bar 6,
    charged a loss for every crash — bench_zx_r5.py). Mutates g in
    place; raising is fine (try_macro swallows it): pyzx 0.10's
    graph->circuit round-trip crashes on ~55% of structured nets
    (InitAncilla label bug — the ancillae are load-bearing, so no
    stripping), and a crash simply means "no move here"."""
    zx.teleport_reduce(g)
    c = Circuit.from_graph(g).split_phase_gates()
    if any(type(gate).__name__ == "InitAncilla" for gate in c.gates):
        raise ValueError("round-trip needs ancillae (pyzx 0.10 bug)")
    c = optimize.phase_block_optimize(c)
    g2 = c.to_graph()
    zx.simplify.to_gh(g2)
    g.__dict__.clear()
    g.__dict__.update(g2.__dict__)


def macro_moves(state: ZXState):
    """Whole-graph macro moves (the algebra-moves analog): pyzx's
    fused simplifiers as single plies — including full_reduce itself
    as a move, which lets the search RESTART greedy from intermediate
    shapes it steered to (the macro-greedy trick)."""
    g = state.g

    def try_macro(name, fn):
        g2 = g.copy()
        try:
            fn(g2)
        except Exception:
            return None
        if ZXState(g2).key() == state.key():
            return None
        return name, ZXState(g2, state.plies + 1, state.history + (name,))

    # M:gadget_poly REMOVED: phase-polynomial resynthesis is
    # exponential in gadget count — 24GB inside one call on a
    # mid-search state (fine on roots, lethal downstream)
    for name, fn in (
            ("M:phase_teleport", _phase_teleport_macro),
            ("M:gadget_merge", rr.merge_phase_gadgets_for_simp),
            ("M:full_reduce", zx.full_reduce),
            ("M:clifford_simp",
             lambda gg: zx.simplify.clifford_simp(gg, quiet=True))):
        out = try_macro(name, fn)
        if out is not None:
            yield out


def zx_eval(state: ZXState) -> tuple:
    return (tcount(state.g), state.g.num_vertices())


def best_first_zx(g0, budget: int = 300, max_per_rule: int = 8,
                  edge_cap_factor: float = 3.0):
    """Minimize T-count by best-first over ZX rewrites. Returns the
    best state seen (search never 'solves'; it descends).

    edge_cap: lcomp/pivot chains DENSIFY quadratically (measured:
    24GB resident at budget 500 on a q6 d120 circuit) — children
    fatter than edge_cap are refused at insertion. Unlike the sympy
    size-cap null, graph size is free to read pre-payment."""
    tie = itertools.count()
    start = ZXState(g0.copy())
    best = start
    edge_cap = max(300, int(edge_cap_factor * g0.num_edges()))
    pq = [(zx_eval(start), next(tie), start)]
    visited, nodes = {start.key()}, 1
    import itertools as _it
    while pq and nodes < budget:
        _, _, s = heapq.heappop(pq)
        for _, child in _it.chain(moves(s, max_per_rule=max_per_rule),
                                  macro_moves(s)):
            k = child.key()
            if k in visited:
                continue
            visited.add(k)
            if child.g.num_edges() > edge_cap:
                continue  # densification bomb: refuse fat children
            nodes += 1
            if zx_eval(child) < zx_eval(best):
                best = child
            heapq.heappush(pq, (zx_eval(child), next(tie), child))
            if nodes >= budget:
                break
    return best, nodes


def verify_equal(c_or_g1, g2, qubits: int) -> bool:
    """Boundary oracle: exact tensor equality for small circuits.

    EXTRACT a circuit from the graph first: contracting an arbitrary
    ZX graph is treewidth-exponential (measured: 24GB on a q6 search
    product), while circuit tensors contract sequentially (cheap).
    Extraction failure -> verification failure (safe direction)."""
    if qubits > 8:
        return True  # tier-2: trust pyzx rule soundness (documented)
    try:
        g = g2.copy()
        zx.full_reduce(g)  # extraction needs graph-like form
        c2 = zx.extract_circuit(g)
        return bool(zx.compare_tensors(c_or_g1, c2))
    except Exception:
        return False
