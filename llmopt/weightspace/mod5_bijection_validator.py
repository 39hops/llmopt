r"""Unified fail-closed Mod-5 certificate coverage & identity-bijection validator (`Phase V0.1`).

Shared across:
  - `phase_t_mod5_stage4_audit_and_cad.py` (`T2` `cap=750` fresh & resumed Stage-4 streams)
  - `phase_t_mod5_deep_114_and_20shard_replay.py` (`T-Addendum` 20-shard Stage-3 identity bijection +
    baseline `cap=750`, Tier-1 `cap=15000`, and Tier-2 `cap=50000` resume & fresh loaders)
  - `phase_u3` / `phase_v4` ($\mathbb{Z}^9 \times \mathbb{Z}^9$ H-cone `chamber_trees` streams)

Enforces:
  1. Independent pure-Python reconstruction of $G_{400}$ canonical mask keys `(can_s1, can_s2)`,
     original-pair weights (`g400_pair_orbit_size_py`), Stage-0 non-degeneracy, degenerate 1-neuron
     face exclusions (`h_1 = 0`, `h_2 = 0`), and expected open Weyl chambers `(inv_pi, inv_sig)`.
  2. Exact set bijection (multiplicity 1, zero missing, zero extra, zero duplicates) between supplied
     chamber certificate trees and the independently reconstructed expected chamber set for every
     `closed=True` row. Never trusts a cached `closed` flag or `perm_trees=[]` without an explicit,
     independently verified Stage-3 full-domain exclusion proof.
  3. Cache sidecar binding to `(schema_version, inputs_sha256, max_nodes_cap, solver_code_sha256, stream_sha256)`.
  4. Explicit separation of verified closures vs explicit unknown keys, with transactional fail-closed
     rejection so a failed resume cannot leave partial claims in any aggregate.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Callable


class Mod5ValidationError(ValueError):
    """Raised when a Mod-5 certificate row or stream violates coverage, bijection, or proof checks."""


class Mod5CacheBindingError(Mod5ValidationError):
    """Raised when a cached Mod-5 certificate stream's metadata does not match expected inputs/code/caps."""


_CANONICAL_DECIMAL_INT_RE = re.compile(r"^(0|-?[1-9][0-9]*)\Z")


def parse_strict_decimal_int_str(
    val: str,
    field_name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """Parse a canonical signed decimal integer string strictly (no whitespace/newlines, `+`,
    leading zeros on nonzero values, decimal points, or exponents)."""
    if not isinstance(val, str):
        raise Mod5ValidationError(f"Field `{field_name}` must be str, got {type(val).__name__} ({val!r})")
    if not _CANONICAL_DECIMAL_INT_RE.match(val):
        raise Mod5ValidationError(f"Field `{field_name}` is not a canonical signed decimal integer string: {val!r}")
    iv = int(val, 10)
    if min_val is not None and iv < min_val:
        raise Mod5ValidationError(f"Field `{field_name}`={iv} below minimum {min_val}")
    if max_val is not None and iv > max_val:
        raise Mod5ValidationError(f"Field `{field_name}`={iv} exceeds maximum {max_val}")
    return iv


def require_strict_int(
    val: Any,
    field_name: str,
    *,
    allow_canonical_decimal_str: bool = False,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """Reject booleans, floats, and malformed strings before integer conversion (`0` silent truncation)."""
    if isinstance(val, bool):
        raise Mod5ValidationError(f"Field `{field_name}` must be an integer, not bool ({val!r})")
    if isinstance(val, int):
        iv = val
    elif allow_canonical_decimal_str and isinstance(val, str):
        if not _CANONICAL_DECIMAL_INT_RE.match(val):
            raise Mod5ValidationError(f"Field `{field_name}` is not a canonical signed decimal integer string: {val!r}")
        iv = int(val, 10)
    else:
        raise Mod5ValidationError(
            f"Field `{field_name}` must be a strict int"
            f"{' or canonical decimal string' if allow_canonical_decimal_str else ''}, got {type(val).__name__} ({val!r})"
        )
    if min_val is not None and iv < min_val:
        raise Mod5ValidationError(f"Field `{field_name}`={iv} below minimum {min_val}")
    if max_val is not None and iv > max_val:
        raise Mod5ValidationError(f"Field `{field_name}`={iv} exceeds maximum {max_val}")
    return iv


# Precompute the 200 spatial permutations of G_200 = (Z_5^2 \rtimes (Z_5^x \times Z_2)) on the 5x5 grid:
def _build_g200_perm_table() -> list[tuple[int, ...]]:
    perms: list[tuple[int, ...]] = []
    for sc in (1, 2, 3, 4):
        for sw in (0, 1):
            for sh1 in range(5):
                for sh2 in range(5):
                    pt = [0] * 25
                    for a in range(5):
                        for b in range(5):
                            na = ((sc * b + sh1) % 5) if sw else ((sc * a + sh1) % 5)
                            nb = ((sc * a + sh2) % 5) if sw else ((sc * b + sh2) % 5)
                            pt[5 * a + b] = 5 * na + nb
                    perms.append(tuple(pt))
    return perms


G200_PERM_TABLE: list[tuple[int, ...]] = _build_g200_perm_table()
MASK_25_ALL: int = 0x1FFFFFF


def act_g200_mask_py(pt: tuple[int, ...], mask: int) -> int:
    out = 0
    m = int(mask)
    while m:
        lsb = m & -m
        bit = lsb.bit_length() - 1
        out |= 1 << pt[bit]
        m ^= lsb
    return out


def g400_canonical_pair_py(s1: int, s2: int) -> tuple[int, int]:
    """Compute the exact $G_{400} = G_{200} \\times S_2$ lexicographically minimal canonical pair."""
    best: tuple[int, int] | None = None
    m1, m2 = int(s1), int(s2)
    for pt in G200_PERM_TABLE:
        a = act_g200_mask_py(pt, m1)
        b = act_g200_mask_py(pt, m2)
        cand = (a, b) if a <= b else (b, a)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


def g400_pair_orbit_size_py(s1: int, s2: int) -> int:
    """Independently count unordered original `(mask_a, mask_b)` pairs represented by `(s1, s2)` under $G_{400}$."""
    seen: set[tuple[int, int]] = set()
    m1, m2 = int(s1), int(s2)
    for pt in G200_PERM_TABLE:
        a = act_g200_mask_py(pt, m1)
        b = act_g200_mask_py(pt, m2)
        seen.add((a, b) if a <= b else (b, a))
    return len(seen)


def is_stage0_dead_py(s1: int, s2: int) -> bool:
    """Return True iff jointly inactive cells `~(s1 | s2)` hit >= 2 residue classes `(a + b) mod 5`."""
    joint_active = (int(s1) | int(s2)) & MASK_25_ALL
    inactive = (~joint_active) & MASK_25_ALL
    classes_hit = 0
    for r in range(5):
        for c in range(5):
            p = 5 * r + c
            if (inactive >> p) & 1:
                classes_hit |= 1 << ((r + c) % 5)
    return classes_hit.bit_count() >= 2


def is_boundary_or_equal_py(s1: int, s2: int) -> bool:
    return int(s1) == int(s2) or int(s1) == MASK_25_ALL or int(s2) == MASK_25_ALL


def _transitive_close_5_py(le: list[list[bool]]) -> list[list[bool]]:
    out = [row[:] for row in le]
    for k in range(5):
        for i in range(5):
            if out[i][k]:
                for j in range(5):
                    if out[k][j]:
                        out[i][j] = True
    return out


def _extract_total_order_inv_perm_py(le: list[list[bool]]) -> tuple[int, ...] | None:
    """If `le` is a total antisymmetric order on `{0..4}`, return `inv_p` (`inv_p[cls] = rank in 0..4`), else None."""
    ranks = [-1] * 5
    for c in range(5):
        # Count how many `d` satisfy `d <= c` (`le[d][c] == True`):
        for d in range(5):
            if c != d:
                if le[c][d] and le[d][c]:
                    return None
                if not le[c][d] and not le[d][c]:
                    return None
        pred = sum(1 for d in range(5) if d != c and le[d][c])
        ranks[c] = pred
    if sorted(ranks) != [0, 1, 2, 3, 4]:
        return None
    return tuple(ranks)


ChamberKey = tuple[tuple[int, ...], tuple[int, ...]]


def verify_partial_stage3_partition_and_extract_open_chambers_py(
    s1: int,
    s2: int,
    nodes_list: list[dict[str, Any]],
    verify_s3_leaf_fn: Callable[[int, int, list[list[bool]], list[list[bool]], int, list[Any]], bool],
) -> dict[str, Any]:
    """Pure-Python root-to-leaf partition verifier for a partial Stage-3 Weyl tree.

    Starting from the full unconstrained root `(le_a = I_5, le_b = I_5)`:
      - `kind in {2, 3}` internal split on `(p1, p2)` (`0 <= p1 != p2 < 5`) branches exhaustively into
        `p1 <= p2` (`left`) and `p2 <= p1` (`right`).
      - `kind == 0` closed Stage-3 leaf MUST pass `verify_s3_leaf_fn(s1, s2, le_a, le_b, D, weights)` in pure Python `int`.
      - `kind == 1` open Stage-3 leaf MUST have reached a total order on both `le_a` and `le_b`; its exact
        `(inv_pi, inv_sig)` chamber key is extracted purely in Python from `(le_a, le_b)` (and cross-checked
        against any node annotations if present).

    Proves with zero C++ trust that `(verified closed Stage-3 leaves) \\sqcup (extracted open chambers)`
    covers $\\mathbb{R}^5 \\times \\mathbb{R}^5$!
    """
    if not isinstance(nodes_list, list) or not nodes_list:
        raise Mod5ValidationError("Empty or missing partial Stage-3 partition tree")
    nodes: dict[int, dict[str, Any]] = {}
    for nd in nodes_list:
        nid = int(nd["id"])
        if nid in nodes:
            raise Mod5ValidationError(f"Duplicate node id {nid} in partial Stage-3 tree")
        nodes[nid] = nd
    if 0 not in nodes:
        raise Mod5ValidationError("Missing root node 0 in partial Stage-3 tree")

    visited: set[int] = set()
    closed_leaves = 0
    open_chambers: list[ChamberKey] = []
    non_aligned_open = 0
    init_le_a = [[i == j for j in range(5)] for i in range(5)]
    init_le_b = [[i == j for j in range(5)] for i in range(5)]

    stack: list[tuple[int, list[list[bool]], list[list[bool]]]] = [(0, init_le_a, init_le_b)]
    while stack:
        nid, le_a, le_b = stack.pop()
        if nid not in nodes or nid in visited:
            raise Mod5ValidationError(f"Missing or cyclic node {nid} in partial Stage-3 tree")
        visited.add(nid)
        nd = nodes[nid]
        kind = int(nd["kind"])
        if kind == 0:
            d_val = int(nd.get("D", "0"))
            weights = nd.get("weights", [])
            if not verify_s3_leaf_fn(int(s1), int(s2), le_a, le_b, d_val, weights):
                raise Mod5ValidationError(f"Invalid closed Stage-3 Farkas leaf {nid} for ({s1}, {s2})")
            closed_leaves += 1
        elif kind == 1:
            inv_pi = _extract_total_order_inv_perm_py(le_a)
            inv_sig = _extract_total_order_inv_perm_py(le_b)
            if inv_pi is None or inv_sig is None:
                raise Mod5ValidationError(f"Open Stage-3 leaf {nid} is not a total Weyl chamber order")
            if "inv_pi" in nd and tuple(int(x) for x in nd["inv_pi"]) != inv_pi:
                raise Mod5ValidationError(f"Open Stage-3 leaf {nid} inv_pi mismatch vs path order")
            if "inv_sig" in nd and tuple(int(x) for x in nd["inv_sig"]) != inv_sig:
                raise Mod5ValidationError(f"Open Stage-3 leaf {nid} inv_sig mismatch vs path order")
            if inv_pi != inv_sig:
                non_aligned_open += 1
            open_chambers.append((inv_pi, inv_sig))
        elif kind in (2, 3):
            p1, p2 = int(nd["p1"]), int(nd["p2"])
            lid, rid = int(nd["left"]), int(nd["right"])
            if not (0 <= p1 < 5 and 0 <= p2 < 5 and p1 != p2 and lid != rid):
                raise Mod5ValidationError(f"Malformed split parameters at node {nid}")
            if kind == 2:
                if le_a[p1][p2] or le_a[p2][p1]:
                    raise Mod5ValidationError(f"Redundant split on already-ordered pair ({p1},{p2}) at node {nid}")
                la_l = [r[:] for r in le_a]
                la_l[p1][p2] = True
                la_l = _transitive_close_5_py(la_l)
                la_r = [r[:] for r in le_a]
                la_r[p2][p1] = True
                la_r = _transitive_close_5_py(la_r)
                stack.append((rid, la_r, le_b))
                stack.append((lid, la_l, le_b))
            else:
                if le_b[p1][p2] or le_b[p2][p1]:
                    raise Mod5ValidationError(f"Redundant split on already-ordered pair ({p1},{p2}) at node {nid}")
                lb_l = [r[:] for r in le_b]
                lb_l[p1][p2] = True
                lb_l = _transitive_close_5_py(lb_l)
                lb_r = [r[:] for r in le_b]
                lb_r[p2][p1] = True
                lb_r = _transitive_close_5_py(lb_r)
                stack.append((rid, le_a, lb_r))
                stack.append((lid, le_a, lb_l))
        else:
            raise Mod5ValidationError(f"Unknown node kind {kind} at node {nid}")

    if len(visited) != len(nodes):
        raise Mod5ValidationError("Unreachable orphan nodes in partial Stage-3 partition tree")
    if len(open_chambers) != len(set(open_chambers)):
        raise Mod5ValidationError("Duplicate open Weyl chambers produced by partial Stage-3 partition tree")

    return {
        "verified": True,
        "total_nodes": len(nodes),
        "closed_s3_leaves_verified": closed_leaves,
        "open_chambers": open_chambers,
        "open_chambers_set": set(open_chambers),
        "non_aligned_open_chambers": non_aligned_open,
    }


@dataclass(frozen=True)
class ExpectedOrbitSpec:
    orbit_idx: int
    shard_id: int
    s1: int
    s2: int
    can_s1: int
    can_s2: int
    original_pairs: int
    deg_h2_zero_verified: bool
    deg_h1_zero_verified: bool
    s3_partition_verified: bool
    expected_chambers: frozenset[ChamberKey]


STAGE4_CACHE_SCHEMA_VERSION = "mod5_stage4_bijection_v2"


def compute_cache_binding_metadata(
    *,
    inputs_sha256: str,
    max_nodes_cap: int,
    solver_code_sha256: str,
    stream_path: Path,
    schema_version: str = STAGE4_CACHE_SCHEMA_VERSION,
) -> dict[str, Any]:
    stream_sha = hashlib.sha256(stream_path.read_bytes()).hexdigest()
    return {
        "schema_version": schema_version,
        "inputs_sha256": inputs_sha256,
        "max_nodes_cap": int(max_nodes_cap),
        "solver_code_sha256": solver_code_sha256,
        "stream_sha256": stream_sha,
    }


def cache_sidecar_path(stream_path: Path) -> Path:
    return stream_path.with_name(stream_path.name + ".meta.json")


def verify_cache_binding_metadata(
    stream_path: Path,
    expected_binding: dict[str, Any],
    *,
    sidecar_doc: dict[str, Any] | None = None,
) -> None:
    """Fail closed if a cached stream's sidecar or pinned SHA/schema/cap/solver binding disagrees."""
    if not stream_path.exists():
        raise Mod5CacheBindingError(f"Cached certificate stream missing: {stream_path.name}")
    actual_stream_sha = hashlib.sha256(stream_path.read_bytes()).hexdigest()
    has_pinned_stream_sha = "expected_stream_sha256" in expected_binding
    if has_pinned_stream_sha:
        if actual_stream_sha != expected_binding["expected_stream_sha256"]:
            raise Mod5CacheBindingError(
                f"Pinned historical stream SHA-256 mismatch on {stream_path.name}: "
                f"{actual_stream_sha[:12]} != {expected_binding['expected_stream_sha256'][:12]}"
            )
    else:
        # Replacement / resumed streams without a pinned historical stream SHA MUST supply full provenance!
        for req_key in ("schema_version", "inputs_sha256", "max_nodes_cap", "solver_code_sha256"):
            if req_key not in expected_binding or expected_binding[req_key] in (None, ""):
                raise Mod5CacheBindingError(
                    f"Replacement stream {stream_path.name} missing required provenance binding key `{req_key}`"
                )
    doc = sidecar_doc
    if doc is None:
        sp = cache_sidecar_path(stream_path)
        if sp.exists():
            try:
                doc = json.loads(sp.read_text(encoding="utf-8"))
            except Exception as exc:
                raise Mod5CacheBindingError(f"Corrupt cache sidecar {sp.name}: {exc}") from exc
        elif not has_pinned_stream_sha:
            raise Mod5CacheBindingError(f"Missing required cache binding sidecar {sp.name}")

    if doc is not None:
        for key in ("schema_version", "inputs_sha256", "max_nodes_cap", "solver_code_sha256"):
            if not has_pinned_stream_sha and key not in doc:
                raise Mod5CacheBindingError(f"Sidecar for {stream_path.name} missing required provenance field `{key}`")
            if key in expected_binding and doc.get(key) != expected_binding[key]:
                raise Mod5CacheBindingError(
                    f"Stale/mismatched cache binding field `{key}` on {stream_path.name}: "
                    f"got {doc.get(key)!r}, expected {expected_binding[key]!r}"
                )
        if doc.get("stream_sha256") != actual_stream_sha:
            raise Mod5CacheBindingError(f"Sidecar stream_sha256 mismatch on {stream_path.name}")


def validate_stage4_orbit_row_bijection(
    row: dict[str, Any],
    spec: ExpectedOrbitSpec,
    tree_verifier_fn: Callable[[ExpectedOrbitSpec, list[int], list[int], list[dict[str, Any]]], dict[str, Any]],
    *,
    tree_list_key: str = "perm_trees",
) -> dict[str, Any]:
    """Fail-closed single-orbit validator used identically for fresh runs and resumed caches.

    Checks:
      1. Exact `(orbit_idx, s1, s2)` and optional `(can_s1, can_s2)` match against `spec`.
      2. If `closed` is False, classifies explicitly as `UNKNOWN` (never closed).
      3. If `closed` is True:
         - Requires `spec.deg_h2_zero_verified`, `spec.deg_h1_zero_verified`, and `spec.s3_partition_verified`.
         - Requires `row[tree_list_key]` to exist as a list (NO silent `.get(..., [])` acceptance!).
         - Requires exact set bijection with multiplicity 1 between supplied `(inv_pi, inv_sig)` keys
           and `spec.expected_chambers`. If `spec.expected_chambers` is non-empty, `[]` is ALWAYS rejected;
           if `spec.expected_chambers` is empty, closure requires `spec.s3_partition_verified` (complete
           Stage-3 proof) AND `len(trees) == 0`.
         - Verifies every chamber tree independently via `tree_verifier_fn`.
    """
    if not isinstance(row, dict):
        raise Mod5ValidationError("Orbit certificate row must be a JSON object")
    for req_field in ("orbit_idx", "s1", "s2", "closed"):
        if req_field not in row:
            raise Mod5ValidationError(f"Missing required field `{req_field}` in orbit row")
    if not isinstance(row["closed"], bool):
        raise Mod5ValidationError(f"Field `closed` must be a boolean, got {type(row['closed']).__name__}")

    oid = require_strict_int(row["orbit_idx"], "orbit_idx", min_val=0)
    if oid != spec.orbit_idx:
        raise Mod5ValidationError(f"Orbit ID mismatch: row has {oid}, expected {spec.orbit_idx}")
    row_s1 = require_strict_int(row["s1"], "s1", min_val=0, max_val=MASK_25_ALL)
    row_s2 = require_strict_int(row["s2"], "s2", min_val=0, max_val=MASK_25_ALL)
    if (row_s1, row_s2) != (spec.s1, spec.s2):
        raise Mod5ValidationError(
            f"Mask pair mismatch on orbit {oid}: row has ({row_s1}, {row_s2}), expected ({spec.s1}, {spec.s2})"
        )
    if "can_s1" in row or "can_s2" in row:
        if "can_s1" not in row or "can_s2" not in row:
            raise Mod5ValidationError(f"Partial canonical mask fields on orbit {oid}")
        rc1 = require_strict_int(row["can_s1"], "can_s1", min_val=0, max_val=MASK_25_ALL)
        rc2 = require_strict_int(row["can_s2"], "can_s2", min_val=0, max_val=MASK_25_ALL)
        if (rc1, rc2) != (spec.can_s1, spec.can_s2):
            raise Mod5ValidationError(f"Canonical mask mismatch on orbit {oid}")
    if g400_canonical_pair_py(row_s1, row_s2) != (spec.can_s1, spec.can_s2):
        raise Mod5ValidationError(f"Recomputed G_400 canonical pair mismatch on orbit {oid}")

    if not row["closed"]:
        return {
            "status": "UNKNOWN",
            "orbit_idx": oid,
            "closed_verified": False,
            "original_pairs": spec.original_pairs,
            "chambers_verified": 0,
            "leaves_verified": 0,
            "nodes_verified": 0,
        }

    # Row claims closure (`closed == True`): EVERY obligation must hold!
    if not (spec.deg_h2_zero_verified and spec.deg_h1_zero_verified):
        raise Mod5ValidationError(f"Orbit {oid} lacks independently verified degenerate 1-neuron face exclusions")
    if not spec.s3_partition_verified:
        raise Mod5ValidationError(f"Orbit {oid} lacks independently verified partial Stage-3 Weyl partition")
    if tree_list_key not in row or not isinstance(row[tree_list_key], list):
        raise Mod5ValidationError(f"Closed orbit {oid} missing list field `{tree_list_key}`")

    trees = row[tree_list_key]
    if len(spec.expected_chambers) > 0 and len(trees) == 0:
        raise Mod5ValidationError(
            f"Closed orbit {oid} supplied empty `{tree_list_key}=[]` for {len(spec.expected_chambers)} expected chambers"
        )

    supplied_keys: list[ChamberKey] = []
    parsed_perms: list[tuple[list[int], list[int]]] = []
    for idx_t, pt in enumerate(trees):
        if not isinstance(pt, dict) or "inv_pi" not in pt or "inv_sig" not in pt or "nodes" not in pt:
            raise Mod5ValidationError(f"Malformed chamber tree #{idx_t} on orbit {oid}")
        raw_pi, raw_sig = pt["inv_pi"], pt["inv_sig"]
        if not isinstance(raw_pi, (list, tuple)) or not isinstance(raw_sig, (list, tuple)):
            raise Mod5ValidationError(f"Chamber permutations must be lists/tuples in tree #{idx_t} on orbit {oid}")
        if len(raw_pi) != 5 or len(raw_sig) != 5:
            raise Mod5ValidationError(f"Chamber permutation length != 5 in tree #{idx_t} on orbit {oid}")
        ip = tuple(require_strict_int(x, f"inv_pi[{j}]", min_val=0, max_val=4) for j, x in enumerate(raw_pi))
        isg = tuple(require_strict_int(x, f"inv_sig[{j}]", min_val=0, max_val=4) for j, x in enumerate(raw_sig))
        if sorted(ip) != [0, 1, 2, 3, 4] or sorted(isg) != [0, 1, 2, 3, 4]:
            raise Mod5ValidationError(f"Invalid S_5 permutation in chamber tree #{idx_t} on orbit {oid}")
        if not isinstance(pt["nodes"], list):
            raise Mod5ValidationError(f"Field `nodes` must be a list in tree #{idx_t} on orbit {oid}")
        supplied_keys.append((ip, isg))
        parsed_perms.append((list(ip), list(isg)))

    if len(supplied_keys) != len(set(supplied_keys)):
        raise Mod5ValidationError(f"Duplicate chamber `(inv_pi, inv_sig)` entries on closed orbit {oid}")
    supplied_set = frozenset(supplied_keys)
    if supplied_set != spec.expected_chambers:
        missing = len(spec.expected_chambers - supplied_set)
        extra = len(supplied_set - spec.expected_chambers)
        raise Mod5ValidationError(
            f"Chamber bijection failure on orbit {oid}: missing={missing}, extra={extra}, "
            f"supplied={len(supplied_set)}, expected={len(spec.expected_chambers)}"
        )

    leaves_tot = 0
    nodes_tot = 0
    for pt, (ip_list, isg_list) in zip(trees, parsed_perms):
        res = tree_verifier_fn(spec, ip_list, isg_list, pt["nodes"])
        if not res.get("verified", False):
            raise Mod5ValidationError(
                f"Chamber tree proof failed on orbit {oid} chamber ({ip_list}, {isg_list}): {res.get('reason', 'unverified')}"
            )
        leaves_tot += int(res.get("leaves_verified", res.get("farkas_leaves_verified", 0)))
        nodes_tot += int(res.get("nodes_checked", res.get("total_nodes", 0)))

    return {
        "status": "VERIFIED_CLOSED",
        "orbit_idx": oid,
        "closed_verified": True,
        "original_pairs": spec.original_pairs,
        "chambers_verified": len(trees),
        "leaves_verified": leaves_tot,
        "nodes_verified": nodes_tot,
    }


def validate_stage4_stream_bijection(
    jsonl_path: Path,
    expected_specs_by_idx: dict[int, ExpectedOrbitSpec],
    tree_verifier_fn: Callable[[ExpectedOrbitSpec, list[int], list[int], list[dict[str, Any]]], dict[str, Any]],
    *,
    expected_entering_ids: set[int] | None = None,
    tree_list_key: str = "perm_trees",
    expected_cache_binding: dict[str, Any] | None = None,
    tier_label: str = "stage4",
    strict_fail_closed: bool = True,
) -> dict[str, Any]:
    """Transactional fail-closed validator for a complete Stage-4 / H-cone JSONL stream.

    Never mutates caller state during validation; if `strict_fail_closed=True`, ANY corrupt line,
    missing/extra/duplicate orbit row, cache-binding mismatch, chamber-bijection failure, or bad Farkas
    leaf raises `Mod5ValidationError` before returning any closures.
    """
    if not jsonl_path.exists():
        raise Mod5ValidationError(f"Certificate stream does not exist: {jsonl_path.name}")
    if expected_cache_binding is not None:
        verify_cache_binding_metadata(jsonl_path, expected_cache_binding)

    raw_text = jsonl_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise Mod5ValidationError(f"Certificate stream is empty: {jsonl_path.name}")

    target_domain = set(expected_specs_by_idx.keys()) if expected_entering_ids is None else set(expected_entering_ids)
    if not target_domain.issubset(expected_specs_by_idx.keys()):
        raise Mod5ValidationError("expected_entering_ids contains unknown orbit_idx outside expected_specs_by_idx")

    seen_ids: set[int] = set()
    verified_closed: dict[int, dict[str, Any]] = {}
    explicit_unknown: dict[int, ExpectedOrbitSpec] = {}
    invalid_rejected: list[dict[str, Any]] = []
    leaves_sum = 0
    nodes_sum = 0
    chambers_sum = 0
    closed_pairs_sum = 0

    for line_no, raw_line in enumerate(raw_text.splitlines(), 1):
        s = raw_line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except Exception as exc:
            raise Mod5ValidationError(f"Truncated or malformed JSON at {jsonl_path.name}:{line_no}: {exc}") from exc
        if not isinstance(row, dict) or "orbit_idx" not in row:
            raise Mod5ValidationError(f"Missing `orbit_idx` at {jsonl_path.name}:{line_no}")
        oid = require_strict_int(row["orbit_idx"], "orbit_idx", min_val=0)
        if oid in seen_ids:
            raise Mod5ValidationError(f"Duplicate `orbit_idx={oid}` at {jsonl_path.name}:{line_no}")
        if oid not in target_domain:
            raise Mod5ValidationError(f"Unexpected/extra `orbit_idx={oid}` outside entering domain at {jsonl_path.name}:{line_no}")
        seen_ids.add(oid)
        spec = expected_specs_by_idx[oid]

        try:
            v_out = validate_stage4_orbit_row_bijection(row, spec, tree_verifier_fn, tree_list_key=tree_list_key)
        except Mod5ValidationError as exc:
            if strict_fail_closed:
                raise
            invalid_rejected.append({"orbit_idx": oid, "line_no": line_no, "reason": str(exc)})
            explicit_unknown[oid] = spec
            continue

        if v_out["closed_verified"]:
            row_copy = dict(row)
            row_copy["closed_at_tier"] = tier_label
            row_copy["validated_original_pairs"] = spec.original_pairs
            row_copy["validated_chambers"] = v_out["chambers_verified"]
            row_copy["validated_leaves"] = v_out["leaves_verified"]
            row_copy["validated_nodes"] = v_out["nodes_verified"]
            verified_closed[oid] = row_copy
            closed_pairs_sum += spec.original_pairs
            chambers_sum += int(v_out["chambers_verified"])
            leaves_sum += int(v_out["leaves_verified"])
            nodes_sum += int(v_out["nodes_verified"])
        else:
            explicit_unknown[oid] = spec

    if seen_ids != target_domain:
        missing_ids = sorted(target_domain - seen_ids)
        if strict_fail_closed:
            raise Mod5ValidationError(
                f"Incomplete stream {jsonl_path.name}: missing {len(missing_ids)} expected orbit rows (first={missing_ids[:5]})"
            )
        for mid in missing_ids:
            explicit_unknown[mid] = expected_specs_by_idx[mid]

    unknown_pairs_sum = sum(sp.original_pairs for sp in explicit_unknown.values())
    total_entering_pairs = sum(expected_specs_by_idx[oid].original_pairs for oid in target_domain)
    if closed_pairs_sum + unknown_pairs_sum != total_entering_pairs:
        raise Mod5ValidationError(
            f"Pair conservation violated on {jsonl_path.name}: {closed_pairs_sum} + {unknown_pairs_sum} != {total_entering_pairs}"
        )

    return {
        "tier_label": tier_label,
        "entering_orbits_count": len(target_domain),
        "entering_original_pairs": total_entering_pairs,
        "verified_closed_count": len(verified_closed),
        "verified_closed_original_pairs": closed_pairs_sum,
        "explicit_unknown_count": len(explicit_unknown),
        "explicit_unknown_original_pairs": unknown_pairs_sum,
        "invalid_rejected_count": len(invalid_rejected),
        "invalid_rejected_rows": invalid_rejected,
        "verified_chambers_total": chambers_sum,
        "verified_leaves_total": leaves_sum,
        "verified_nodes_total": nodes_sum,
        "verified_closed_by_idx": verified_closed,
        "explicit_unknown_ids_sorted": sorted(explicit_unknown.keys()),
    }


def validate_stage3_partition_identity_bijection(
    *,
    expected_stage1_survivor_pairs_by_partition: dict[str, list[tuple[int, int]]],
    s3_jsonl_paths_by_partition: dict[str, Path],
    open_orbits_by_partition: dict[str, list[dict[str, Any]]],
    verify_s3_tree_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Verify exact `(can_s1, can_s2)` identity bijection (NOT count-only!) across all 20 interior shards
    plus the `boundary` partition (`16,379` Stage-3 trees + `358` open orbits = `16,737` Stage-1 survivors).

    Enforces:
      1. Zero duplicate canonical keys within any partition and zero cross-partition collisions across all 21 partitions.
      2. Every exported Stage-3 tree passes `verify_s3_tree_fn` in pure Python `int` AND is not Stage-0 dead.
      3. In every partition, `(verified Stage-3 canonical keys) \\sqcup (open_orbits canonical keys)` equals the
         independently enumerated `expected_stage1_survivor_pairs_by_partition[part]` canonical key set!
    """
    if set(expected_stage1_survivor_pairs_by_partition.keys()) != set(s3_jsonl_paths_by_partition.keys()):
        raise Mod5ValidationError("Partition key mismatch between expected Stage-1 survivors and Stage-3 streams")
    if set(expected_stage1_survivor_pairs_by_partition.keys()) != set(open_orbits_by_partition.keys()):
        raise Mod5ValidationError("Partition key mismatch between expected Stage-1 survivors and open_orbits")

    global_seen_canonical: dict[tuple[int, int], str] = {}
    total_s3_verified = 0
    total_s3_leaves = 0
    total_s3_over_85 = 0
    max_s3_nodes = 0
    total_open = 0
    per_partition_report: dict[str, dict[str, Any]] = {}

    for part in sorted(expected_stage1_survivor_pairs_by_partition.keys()):
        exp_raw_pairs = expected_stage1_survivor_pairs_by_partition[part]
        exp_can_keys: list[tuple[int, int]] = []
        for a, b in exp_raw_pairs:
            if is_stage0_dead_py(a, b):
                raise Mod5ValidationError(f"Stage-0 dead pair ({a}, {b}) found in Stage-1 survivors of {part}")
            exp_can_keys.append(g400_canonical_pair_py(a, b))
        if len(exp_can_keys) != len(set(exp_can_keys)):
            raise Mod5ValidationError(f"Duplicate canonical orbit keys in expected Stage-1 survivors of {part}")
        exp_can_set = set(exp_can_keys)

        s3_path = s3_jsonl_paths_by_partition[part]
        if not s3_path.exists():
            raise Mod5ValidationError(f"Missing Stage-3 certificate stream for {part}: {s3_path.name}")

        part_s3_can: set[tuple[int, int]] = set()
        part_leaves = 0
        part_over_85 = 0
        part_max_nd = 0
        with s3_path.open("r", encoding="utf-8") as fin:
            for line_no, line in enumerate(fin, 1):
                s = line.strip()
                if not s:
                    continue
                try:
                    tree_obj = json.loads(s)
                except Exception as exc:
                    raise Mod5ValidationError(f"Malformed JSON in {s3_path.name}:{line_no}: {exc}") from exc
                if not isinstance(tree_obj, dict) or "s1" not in tree_obj or "s2" not in tree_obj:
                    raise Mod5ValidationError(f"Missing `s1`/`s2` in {s3_path.name}:{line_no}")
                s1 = require_strict_int(tree_obj["s1"], "s1", min_val=0, max_val=MASK_25_ALL)
                s2 = require_strict_int(tree_obj["s2"], "s2", min_val=0, max_val=MASK_25_ALL)
                if is_stage0_dead_py(s1, s2):
                    raise Mod5ValidationError(f"Stage-0 dead pair ({s1},{s2}) in Stage-3 certs {s3_path.name}:{line_no}")
                ckey = g400_canonical_pair_py(s1, s2)
                if ckey in part_s3_can:
                    raise Mod5ValidationError(f"Duplicate Stage-3 canonical key {ckey} in {part}")
                if ckey in global_seen_canonical:
                    raise Mod5ValidationError(
                        f"Cross-shard Stage-3 canonical key collision {ckey}: {part} vs {global_seen_canonical[ckey]}"
                    )
                chk = verify_s3_tree_fn(tree_obj)
                if not chk.get("verified", False):
                    raise Mod5ValidationError(
                        f"Stage-3 tree verification failed in {s3_path.name}:{line_no}: {chk.get('reason')}"
                    )
                part_s3_can.add(ckey)
                global_seen_canonical[ckey] = part
                nd_c = int(chk["total_nodes"])
                part_leaves += int(chk["farkas_leaves_verified"])
                if nd_c > 85:
                    part_over_85 += 1
                if nd_c > part_max_nd:
                    part_max_nd = nd_c

        part_open_can: set[tuple[int, int]] = set()
        for op in open_orbits_by_partition[part]:
            if not isinstance(op, dict) or "s1" not in op or "s2" not in op:
                raise Mod5ValidationError(f"Malformed open orbit record in {part}: {op!r}")
            os1 = require_strict_int(op["s1"], "open.s1", min_val=0, max_val=MASK_25_ALL)
            os2 = require_strict_int(op["s2"], "open.s2", min_val=0, max_val=MASK_25_ALL)
            ckey = g400_canonical_pair_py(os1, os2)
            if "can_s1" in op or "can_s2" in op:
                if "can_s1" not in op or "can_s2" not in op:
                    raise Mod5ValidationError(f"Partial canonical open orbit fields in {part}: {op!r}")
                oc1 = require_strict_int(op["can_s1"], "open.can_s1", min_val=0, max_val=MASK_25_ALL)
                oc2 = require_strict_int(op["can_s2"], "open.can_s2", min_val=0, max_val=MASK_25_ALL)
                if (oc1, oc2) != ckey:
                    raise Mod5ValidationError(f"Open orbit canonical mismatch in {part}: {op}")
            if ckey in part_open_can:
                raise Mod5ValidationError(f"Duplicate open orbit key {ckey} in {part}")
            if ckey in part_s3_can:
                raise Mod5ValidationError(f"Key {ckey} claimed both Stage-3 closed and open in {part}")
            if ckey in global_seen_canonical:
                raise Mod5ValidationError(
                    f"Cross-shard open orbit collision {ckey}: {part} vs {global_seen_canonical[ckey]}"
                )
            part_open_can.add(ckey)
            global_seen_canonical[ckey] = part

        union_can = part_s3_can | part_open_can
        if union_can != exp_can_set:
            missing = len(exp_can_set - union_can)
            extra = len(union_can - exp_can_set)
            raise Mod5ValidationError(
                f"Stage-3 identity bijection failed in {part}: missing={missing}, extra={extra}, "
                f"s3={len(part_s3_can)}, open={len(part_open_can)}, expected={len(exp_can_set)}"
            )

        total_s3_verified += len(part_s3_can)
        total_s3_leaves += part_leaves
        total_s3_over_85 += part_over_85
        max_s3_nodes = max(max_s3_nodes, part_max_nd)
        total_open += len(part_open_can)
        per_partition_report[part] = {
            "expected_stage1_survivors": len(exp_can_set),
            "stage3_verified_identities": len(part_s3_can),
            "stage3_open_identities": len(part_open_can),
            "exact_bijection_verified": True,
            "stage3_leaves_verified": part_leaves,
            "stage3_trees_over_85_nodes": part_over_85,
            "max_tree_nodes": part_max_nd,
        }

    return {
        "partitions_bijection_verified": len(per_partition_report),
        "total_stage1_survivor_identities": total_s3_verified + total_open,
        "total_stage3_closed_identities_bijection_verified": total_s3_verified,
        "total_stage3_open_identities_bijection_verified": total_open,
        "total_stage3_leaves_verified": total_s3_leaves,
        "total_stage3_trees_over_85_nodes": total_s3_over_85,
        "max_stage3_tree_nodes": max_s3_nodes,
        "global_unique_canonical_keys": len(global_seen_canonical),
        "per_partition": per_partition_report,
    }


def run_stage4_stream_mutation_suite(
    valid_jsonl_path: Path,
    expected_specs_by_idx: dict[int, ExpectedOrbitSpec],
    tree_verifier_fn: Callable[[ExpectedOrbitSpec, list[int], list[int], list[dict[str, Any]]], dict[str, Any]],
    *,
    expected_entering_ids: set[int],
    tree_list_key: str = "perm_trees",
    valid_cache_binding: dict[str, Any] | None = None,
) -> dict[str, bool]:
    """Mutate a GENUINE accepted certificate stream across all 12 required failure classes and verify
    that every single mutation fails closed without leaving partial claims in an existing aggregate."""
    valid_lines = [ln for ln in valid_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    valid_objs = [json.loads(ln) for ln in valid_lines]

    # Locate a closed row and a multi-chamber closed row in the genuine stream:
    closed_indices = [i for i, r in enumerate(valid_objs) if r.get("closed") is True]
    multi_indices = [i for i in closed_indices if len(valid_objs[i].get(tree_list_key, [])) >= 2]
    if not closed_indices:
        raise RuntimeError("Mutation suite requires at least 1 closed row in valid_jsonl_path")
    c0_pos = closed_indices[0]
    mc_pos = multi_indices[0] if multi_indices else c0_pos

    # Pre-existing aggregate to prove transactional immunity (failed resume CANNOT pollute aggregate!):
    sentinel_aggregate = {-999: {"sentinel": True}}

    def _expect_fail(mut_lines: list[str] | None, *, binding_override: dict[str, Any] | None = None, absent: bool = False) -> bool:
        agg_snapshot = copy.deepcopy(sentinel_aggregate)
        with tempfile.TemporaryDirectory(prefix="mod5_mut_") as td:
            p = Path(td) / "mutated.jsonl"
            if not absent and mut_lines is not None:
                p.write_text("\n".join(mut_lines) + ("\n" if mut_lines else ""), encoding="utf-8")
            try:
                res = validate_stage4_stream_bijection(
                    p,
                    expected_specs_by_idx,
                    tree_verifier_fn,
                    expected_entering_ids=expected_entering_ids,
                    tree_list_key=tree_list_key,
                    expected_cache_binding=binding_override,
                    strict_fail_closed=True,
                )
                # Merge would only happen after validate_stage4_stream_bijection succeeds:
                sentinel_aggregate.update(res["verified_closed_by_idx"])
                return False
            except Mod5ValidationError:
                return sentinel_aggregate == agg_snapshot

    results: dict[str, bool] = {}

    # 0. Sanity: genuine accepted stream MUST pass!
    clean_res = validate_stage4_stream_bijection(
        valid_jsonl_path,
        expected_specs_by_idx,
        tree_verifier_fn,
        expected_entering_ids=expected_entering_ids,
        tree_list_key=tree_list_key,
        expected_cache_binding=valid_cache_binding,
        strict_fail_closed=True,
    )
    results["clean_genuine_stream_passes"] = clean_res["verified_closed_count"] == len(closed_indices)

    # 1. `closed=true` with empty `perm_trees=[]` (`pr33_replay.py` P0 finding!):
    m1 = copy.deepcopy(valid_objs)
    m1[c0_pos][tree_list_key] = []
    results["reject_closed_with_empty_tree_list"] = _expect_fail([json.dumps(r) for r in m1])

    # 2. Absent file:
    results["reject_absent_file"] = _expect_fail(None, absent=True)

    # 3. Empty file:
    results["reject_empty_file"] = _expect_fail([])

    # 4. Truncated JSON line:
    m4 = [json.dumps(r) for r in valid_objs]
    m4[-1] = m4[-1][: max(5, len(m4[-1]) // 2)]
    results["reject_truncated_json_line"] = _expect_fail(m4)

    # 5. Dropped/missing orbit row (incomplete domain):
    results["reject_missing_orbit_row"] = _expect_fail([json.dumps(r) for r in valid_objs[:-1]])

    # 6. Duplicated orbit row:
    m6 = [json.dumps(r) for r in valid_objs] + [json.dumps(valid_objs[c0_pos])]
    results["reject_duplicated_orbit_row"] = _expect_fail(m6)

    # 7. Swapped `(s1, s2)` masks on a closed row with `s1 != s2`:
    swap_pos = next((i for i in closed_indices if int(valid_objs[i]["s1"]) != int(valid_objs[i]["s2"])), c0_pos)
    m7 = copy.deepcopy(valid_objs)
    m7[swap_pos]["s1"], m7[swap_pos]["s2"] = m7[swap_pos]["s2"], m7[swap_pos]["s1"]
    results["reject_swapped_s1_s2_masks"] = _expect_fail([json.dumps(r) for r in m7])

    # 8. Redirected `orbit_idx` (valid certificate of `c0_pos` redirected to a different `other_pos`, dropping `other_pos`):
    other_pos = (c0_pos + 1) % len(valid_objs)
    m8 = copy.deepcopy(valid_objs)
    m8[other_pos] = copy.deepcopy(valid_objs[c0_pos])
    m8[other_pos]["orbit_idx"] = valid_objs[other_pos]["orbit_idx"]
    results["reject_redirected_orbit_id"] = _expect_fail([json.dumps(r) for r in m8])

    # 9. Extra unexpected `orbit_idx` outside target domain:
    m9 = [json.dumps(r) for r in valid_objs]
    extra_row = copy.deepcopy(valid_objs[c0_pos])
    extra_row["orbit_idx"] = 999999
    m9.append(json.dumps(extra_row))
    results["reject_extra_unexpected_orbit_row"] = _expect_fail(m9)

    # 10. Partially missing 1 chamber (`len == K - 1` on a multi-chamber closed orbit):
    m10 = copy.deepcopy(valid_objs)
    m10[mc_pos][tree_list_key] = m10[mc_pos][tree_list_key][:-1]
    results["reject_partially_missing_one_chamber"] = _expect_fail([json.dumps(r) for r in m10])

    # 11. 1 missing chamber replaced with a duplicate to preserve `len == K`:
    if len(valid_objs[mc_pos][tree_list_key]) >= 2:
        m11 = copy.deepcopy(valid_objs)
        m11[mc_pos][tree_list_key][-1] = copy.deepcopy(m11[mc_pos][tree_list_key][0])
        results["reject_missing_chamber_replaced_by_duplicate_preserving_count"] = _expect_fail(
            [json.dumps(r) for r in m11]
        )
    else:
        m11 = copy.deepcopy(valid_objs)
        m11[mc_pos][tree_list_key] = [
            copy.deepcopy(m11[mc_pos][tree_list_key][0]),
            copy.deepcopy(m11[mc_pos][tree_list_key][0]),
        ]
        results["reject_missing_chamber_replaced_by_duplicate_preserving_count"] = _expect_fail(
            [json.dumps(r) for r in m11]
        )

    # 12. Stale cache binding metadata (`wrong max_nodes_cap` or `wrong solver_code_sha256`):
    stale_binding = {
        "schema_version": STAGE4_CACHE_SCHEMA_VERSION,
        "inputs_sha256": "0" * 64,
        "max_nodes_cap": 999999,
        "solver_code_sha256": "f" * 64,
    }
    results["reject_stale_or_missing_cache_binding"] = _expect_fail(
        [json.dumps(r) for r in valid_objs],
        binding_override=stale_binding,
    )

    # 13. Float / boolean coercion mutations (`7 -> 7.5`, `s1 -> s1 + 0.5`, `inv_pi[0] -> 0.5`, `bool` in numeric field):
    mf_oid = copy.deepcopy(valid_objs)
    mf_oid[c0_pos]["orbit_idx"] = float(mf_oid[c0_pos]["orbit_idx"]) + 0.5
    mf_s1 = copy.deepcopy(valid_objs)
    mf_s1[c0_pos]["s1"] = float(mf_s1[c0_pos]["s1"]) + 0.5
    mf_pi = copy.deepcopy(valid_objs)
    mf_pi[c0_pos][tree_list_key][0]["inv_pi"][0] = 0.5
    mb_pi = copy.deepcopy(valid_objs)
    mb_pi[c0_pos][tree_list_key][0]["inv_pi"][1] = True
    results["reject_float_and_bool_numeric_coercion"] = (
        _expect_fail([json.dumps(r) for r in mf_oid])
        and _expect_fail([json.dumps(r) for r in mf_s1])
        and _expect_fail([json.dumps(r) for r in mf_pi])
        and _expect_fail([json.dumps(r) for r in mb_pi])
    )

    # 14. Transactional immunity: verify sentinel_aggregate was NEVER modified across any failed mutation!
    results["failed_resume_never_pollutes_aggregate"] = sentinel_aggregate == {-999: {"sentinel": True}}
    return results
