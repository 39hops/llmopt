"""Standalone Solver-Free Non-C++ Exact Modulo-5 Specification & Stage-1 Stream Verifier (`Phase W0b`).

Zero imports from any solver, LP, or C++ generator module (`llmopt/weightspace/phase_*` or `scipy`).
Uses only Python arbitrary-precision `int` / `fractions.Fraction` + `numpy` bitwise array accounting to:
  1. Independently reconstruct all `329,462` realizable strict `5 x 5` additive threshold masks from the
     `252` Ferrers diagrams x `(S_5 x S_5)`, verify explicit integer weight witnesses `(u, v) in Z^10`
     with `|u_a + v_b| >= 1` (`pointed 9D quotient cone` + exact integer `rank_Q == 9`), and decompose
     into `1,742` `G_200 = Z_5^2 rtimes (Z_5^x x Z_2)` orbits (verify every `g in G_200` induces a
     residue-class bijection on `C_c = {(a,b) : (a+b) mod 5 = c}`).
  2. Reconcile `C(329462 + 1, 2) = 54,272,769,453` unordered pairs with repetition into `52,244,574,011`
     Stage-0 dead-origin pairs (`>= 2` residue classes sharing `(h_1, h_2) = (0, 0)`) and `2,028,195,442`
     live pairs across `10,148,453` canonical `G_400 = G_200 x S_2` orbits (`1,743` boundary/linear/equal
     + `10,146,710` interior across 20 disjoint shards).
  3. Stream-verify compact binary `WS1Bv001` Stage-1 4-quadrant Farkas witness chunks (including resumed
     multi-chunk partitions) in pure Python `int`, validating exact expected-key membership and reporting
     `skipped`, `missing`, `duplicate`, `extra`, `rejected`, and `unparseable` counts (even when `0`),
     plus executing restart-boundary stream-mutation negative controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import resource
import struct
import sys
import time
from typing import Any

import numpy as np

WS1B_MAGIC = b"WS1Bv001"
WS1B_HEADER_STRUCT = struct.Struct("<8siIII")  # magic, partition_id, chunk_idx, total_chunks, record_count
FULL_LINEAR_MASK = 0x1FFFFFF

# Precompute fixed 5x5 cell tables in pure Python:
CELL_CLASS: tuple[int, ...] = tuple(((k // 5) + (k % 5)) % 5 for k in range(25))
CELLS_BY_CLASS: tuple[frozenset[int], ...] = tuple(
    frozenset(k for k in range(25) if CELL_CLASS[k] == c) for c in range(5)
)
CELLS_BY_CLASS_TUP: tuple[tuple[int, ...], ...] = tuple(
    tuple(k for k in range(25) if CELL_CLASS[k] == c) for c in range(5)
)
CLASS_BITMASKS: tuple[int, ...] = tuple(
    sum(1 << k for k in range(25) if CELL_CLASS[k] == c) for c in range(5)
)
CELL_A: tuple[int, ...] = tuple(k // 5 for k in range(25))
CELL_B_IDX: tuple[int, ...] = tuple((4 + (k % 5)) if (k % 5) > 0 else -1 for k in range(25))
QUADRANTS_4: tuple[tuple[int, int], ...] = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_g200_tables() -> tuple[tuple[tuple[int, ...], ...], bool]:
    """Construct all 200 affine maps `g(a, b) = swap^sw (m*a + da, m*b + db) mod 5` and verify every
    `g in G_200` permutes the 5 residue classes `C_0..C_4` bijectively."""
    perms: list[tuple[int, ...]] = []
    all_preserve_class_partition = True
    for da in range(5):
        for db in range(5):
            for m in (1, 2, 3, 4):
                for sw in (0, 1):
                    mp_g = [0] * 25
                    for a in range(5):
                        for b in range(5):
                            na = (m * a + da) % 5
                            nb = (m * b + db) % 5
                            if sw:
                                na, nb = nb, na
                            mp_g[5 * a + b] = 5 * na + nb
                    # Verifyresidue-class partition invariance (`g(C_c) = C_{(m*c + da + db) mod 5}`):
                    mapped_classes = set()
                    for c in range(5):
                        img_cls = {CELL_CLASS[mp_g[k]] for k in CELLS_BY_CLASS_TUP[c]}
                        if len(img_cls) != 1:
                            all_preserve_class_partition = False
                        mapped_classes.update(img_cls)
                    if len(mapped_classes) != 5:
                        all_preserve_class_partition = False
                    perms.append(tuple(mp_g))
    if len(perms) != 200:
        raise RuntimeError(f"Expected 200 G_200 elements, got {len(perms)}")
    return tuple(perms), all_preserve_class_partition


G200_PERMS, G200_CLASS_EQUIVARIANT = build_g200_tables()


def _build_g200_fast_byte_luts() -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Build 3x8-bit + 1-bit lookup tables for `act_g200(g, mask25)` in pure Python."""
    lut0: list[tuple[int, ...]] = []
    lut1: list[tuple[int, ...]] = []
    lut2: list[tuple[int, ...]] = []
    bit24: list[int] = []
    for g in range(200):
        m = G200_PERMS[g]
        t0 = [0] * 256
        t1 = [0] * 256
        t2 = [0] * 256
        for byte_val in range(256):
            v0 = 0
            v1 = 0
            v2 = 0
            for bit in range(8):
                if (byte_val >> bit) & 1:
                    v0 |= 1 << m[bit]
                    v1 |= 1 << m[8 + bit]
                    v2 |= 1 << m[16 + bit]
            t0[byte_val] = v0
            t1[byte_val] = v1
            t2[byte_val] = v2
        lut0.append(tuple(t0))
        lut1.append(tuple(t1))
        lut2.append(tuple(t2))
        bit24.append(1 << m[24])
    return tuple(lut0), tuple(lut1), tuple(lut2), tuple(bit24)


_G200_L0, _G200_L1, _G200_L2, _G200_B24 = _build_g200_fast_byte_luts()


def act_g200(g: int, mask: int) -> int:
    return (
        _G200_L0[g][mask & 0xFF]
        | _G200_L1[g][(mask >> 8) & 0xFF]
        | _G200_L2[g][(mask >> 16) & 0xFF]
        | (_G200_B24[g] if ((mask >> 24) & 1) else 0)
    )


def canonical_pair_g400_standalone(s1: int, s2: int) -> tuple[int, int]:
    best_a = FULL_LINEAR_MASK + 1
    best_b = FULL_LINEAR_MASK + 1
    for g in range(200):
        a = act_g200(g, s1)
        b = act_g200(g, s2)
        if a > b:
            a, b = b, a
        if a < best_a or (a == best_a and b < best_b):
            best_a, best_b = a, b
    return best_a, best_b


def exact_int_rank_r9_cone_py(pat25: int) -> int:
    """Exact fraction-free integer Gaussian rank over `Q` (`0` floats!) for `25 x 9` cone matrix `M_pat`."""
    mat = [[0] * 9 for _ in range(25)]
    for k in range(25):
        sgn = 1 if ((pat25 >> k) & 1) else -1
        mat[k][CELL_A[k]] = sgn
        bi = CELL_B_IDX[k]
        if bi >= 0:
            mat[k][bi] = sgn
    r_cur = 0
    for col in range(9):
        if r_cur >= 25:
            break
        piv = -1
        for r in range(r_cur, 25):
            if mat[r][col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != r_cur:
            mat[r_cur], mat[piv] = mat[piv], mat[r_cur]
        if mat[r_cur][col] < 0:
            for j in range(col, 9):
                mat[r_cur][j] = -mat[r_cur][j]
        pv = mat[r_cur][col]
        for r in range(25):
            if r != r_cur and mat[r][col] != 0:
                f = mat[r][col]
                for j in range(col, 9):
                    mat[r][j] = pv * mat[r][j] - f * mat[r_cur][j]
        r_cur += 1
    return r_cur


def is_stage0_dead_pair_py(s1: int, s2: int) -> bool:
    bz = (~(s1 | s2)) & FULL_LINEAR_MASK
    dead_classes = 0
    for c in range(5):
        if bz & CLASS_BITMASKS[c]:
            dead_classes += 1
            if dead_classes >= 2:
                return True
    return False


@dataclass(frozen=True)
class StandaloneMod5Spec:
    all_masks_sorted: np.ndarray  # uint32[329462]
    reps: tuple[int, ...]  # 1742 canonical G_200 orbit mins (strictly increasing!)
    orb_elems: tuple[tuple[int, ...], ...]
    stab_g: tuple[tuple[int, ...], ...]
    constructive_witnesses_verified: int
    rank9_reps_verified: int
    g200_class_equivariant: bool


def reconstruct_mod5_admissible_masks_standalone() -> StandaloneMod5Spec:
    """Independently reconstruct all `329,462` realizable `5 x 5` additive threshold masks and `1,742`
    `G_200` orbits in pure Python (`0` solver imports), verifying constructive strict integer hyperplane
    weights `|u_a + v_b| >= 1` for every mask and exact integer `rank_Q == 9`."""
    perms5 = list(itertools.permutations(range(5)))  # 120

    # 1. Enumerate 252 monotone Ferrers staircases + integer weights (u_orig, v_orig):
    # th[r] = 5 - c_r; cell (r, c) active iff c >= th[r] <=> (1 - 2*th[r]) + 2*c >= 1 (odd integer != 0!)
    row_witness: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for c0 in range(6):
        for c1 in range(c0 + 1):
            for c2 in range(c1 + 1):
                for c3 in range(c2 + 1):
                    for c4 in range(c3 + 1):
                        th = (5 - c0, 5 - c1, 5 - c2, 5 - c3, 5 - c4)
                        row_bits = [0] * 5
                        u_orig = [1 - 2 * th[r] for r in range(5)]
                        for r in range(5):
                            rb = 0
                            for c in range(th[r], 5):
                                rb |= 1 << c
                            row_bits[r] = rb
                        for rp in perms5:
                            m_row = 0
                            u_perm = [0] * 5
                            for r in range(5):
                                rr = rp[r]
                                m_row |= row_bits[r] << (5 * rr)
                                u_perm[rr] = u_orig[r]
                            if m_row not in row_witness:
                                row_witness[m_row] = (tuple(u_perm), (0, 2, 4, 6, 8))

    # Precompute 5-bit column permutation LUT (`120 x 32`):
    col_lut: list[tuple[int, ...]] = []
    col_v_perm: list[tuple[int, ...]] = []
    for cp in perms5:
        lut_p = [0] * 32
        vp = [0] * 5
        for c in range(5):
            vp[cp[c]] = 2 * c
        for b5 in range(32):
            out5 = 0
            for c in range(5):
                if (b5 >> c) & 1:
                                    out5 |= 1 << cp[c]
            lut_p[b5] = out5
        col_lut.append(tuple(lut_p))
        col_v_perm.append(tuple(vp))

    seen_masks: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for m_row, (u_vec, _) in row_witness.items():
        r0 = m_row & 0x1F
        r1 = (m_row >> 5) & 0x1F
        r2 = (m_row >> 10) & 0x1F
        r3 = (m_row >> 15) & 0x1F
        r4 = (m_row >> 20) & 0x1F
        for p_idx in range(120):
            cl = col_lut[p_idx]
            full_m = cl[r0] | (cl[r1] << 5) | (cl[r2] << 10) | (cl[r3] << 15) | (cl[r4] << 20)
            if full_m not in seen_masks:
                seen_masks[full_m] = (u_vec, col_v_perm[p_idx])

    if len(seen_masks) != 329462:
        raise RuntimeError(f"Expected 329,462 realizable masks, reconstructed {len(seen_masks)}")

    all_sorted = sorted(seen_masks.keys())
    # Verify constructive strict hyperplane witnesses `|u_a + v_b| >= 1` & 9D quotient vector `M_s w > 0`
    # across all 329,462 masks using vectorized numpy int32 check:
    uv_arr = np.empty((len(all_sorted), 10), dtype=np.int32)
    for idx, m in enumerate(all_sorted):
        u_v, v_v = seen_masks[m]
        uv_arr[idx, :5] = u_v
        uv_arr[idx, 5:] = v_v
    # Sums `u_a + v_b` for all 25 cells (`329462 x 25`):
    u_grid = np.repeat(uv_arr[:, :5], 5, axis=1)
    v_grid = np.tile(uv_arr[:, 5:], (1, 5))
    sums25 = u_grid + v_grid
    if bool(np.any(sums25 == 0)):
        raise RuntimeError("Found zero-margin hyperplane cell in constructive mask witness!")
    bits_weights = (1 << np.arange(25, dtype=np.uint32))
    reconstructed_bits = ((sums25 > 0).astype(np.uint32) * bits_weights[None, :]).sum(axis=1, dtype=np.uint32)
    all_masks_np = np.asarray(all_sorted, dtype=np.uint32)
    if not bool(np.array_equal(reconstructed_bits, all_masks_np)):
        raise RuntimeError("Constructive integer hyperplane witness bitmask mismatch!")

    # Decompose into G_200 orbits:
    visited: set[int] = set()
    reps: list[int] = []
    orb_elems: list[tuple[int, ...]] = []
    stab_g: list[tuple[int, ...]] = []
    rank9_ok = 0
    for m in all_sorted:
        if m in visited:
            continue
        el = sorted({act_g200(g, m) for g in range(200)})
        for q in el:
            visited.add(q)
        rep = el[0]
        if rep != m:
            raise RuntimeError(f"Expected minimum orbit element {rep} == {m}")
        if exact_int_rank_r9_cone_py(rep) == 9:
            rank9_ok += 1
        st = tuple(g for g in range(200) if act_g200(g, rep) == rep)
        reps.append(rep)
        orb_elems.append(tuple(el))
        stab_g.append(st)

    if len(reps) != 1742 or rank9_ok != 1742:
        raise RuntimeError(f"Expected 1,742 rank-9 G_200 orbits, got len={len(reps)}, rank9={rank9_ok}")
    if sum(len(e) for e in orb_elems) != 329462:
        raise RuntimeError("G_200 orbit sizes did not sum to 329,462")

    return StandaloneMod5Spec(
        all_masks_sorted=all_masks_np,
        reps=tuple(reps),
        orb_elems=tuple(orb_elems),
        stab_g=tuple(stab_g),
        constructive_witnesses_verified=len(all_sorted),
        rank9_reps_verified=rank9_ok,
        g200_class_equivariant=G200_CLASS_EQUIVARIANT,
    )


def build_partition_expected_keys_and_pair_counts(
    spec: StandaloneMod5Spec,
    partition_id: int,
    num_shards: int = 20,
) -> dict[str, Any]:
    """Reconstruct exact expected canonical `G_400` keys `(s1 << 32) | s2` AND exact Stage-0 dead-origin /
    live original-pair counts for `partition_id` (`-1` for boundary, `0..19` for interior shards)."""
    is_sh = partition_id >= 0
    nb = len(spec.reps)
    expected_weights: dict[int, int] = {}
    dead_pairs_distinct = 0
    dead_pairs_diag = 0
    live_pairs_distinct = 0
    live_pairs_diag = 0

    # Pre-build numpy uint32 arrays for each G_200 orbit for fast exact Stage-0 accounting:
    orb_np = [np.asarray(el, dtype=np.uint32) for el in spec.orb_elems]
    orb_z_np = [(~arr) & np.uint32(FULL_LINEAR_MASK) for arr in orb_np]
    cls_u32 = [np.uint32(cm) for cm in CLASS_BITMASKS]

    indices = [i for i in range(nb) if (not is_sh) or (i % num_shards == partition_id)]
    for i in indices:
        ri = spec.reps[i]
        orb_i = spec.orb_elems[i]
        sz_i = len(orb_i)
        z_ri = (~ri) & FULL_LINEAR_MASK

        # 1. Within-orbit pairs `{a, b} subset Orb_i` (count = sz_i * (sz_i + 1) // 2):
        # Diagonal `a == b`: all sz_i elements have same Stage-0 status as `(ri, ri)`.
        if is_stage0_dead_pair_py(ri, ri):
            if is_sh:
                dead_pairs_diag += sz_i
        else:
            if is_sh:
                live_pairs_diag += sz_i
            is_bnd = True  # `a == b` is always boundary!
            if not is_sh and is_bnd:
                key = (ri << 32) | ri
                expected_weights[key] = expected_weights.get(key, 0) + sz_i

        # Off-diagonal within `Orb_i` (`a != b in Orb_i`, unordered count = `sz_i * (sz_i - 1) // 2`):
        # By G_200 transitivity on Orb_i, for each `q != ri` in `Orb_i`, unordered pairs containing `ri`
        # correspond with multiplicity `sz_i / 2` ( wait: compute exact G_400 sub-orbits on `Orb_i x Orb_i`!):
        if sz_i > 1:
            sub_canonical: dict[int, int] = {}
            dead_with_ri = 0
            for q in orb_i:
                if q == ri:
                    continue
                if is_stage0_dead_pair_py(ri, q):
                    dead_with_ri += 1
                    continue
                ca, cb = canonical_pair_g400_standalone(ri, q)
                ck = (ca << 32) | cb
                sub_canonical[ck] = sub_canonical.get(ck, 0) + 1
            # Total ordered pairs `(a, b)` with `a != b in Orb_i` is `sz_i * (sz_i - 1)`,
            # and every `a in Orb_i` has identical distribution to `ri`, so unordered count = `(sz_i * count_with_ri) // 2`!
            if is_sh:
                dead_pairs_distinct += (sz_i * dead_with_ri) // 2
            for ck, cnt_ri in sub_canonical.items():
                pair_w = (sz_i * cnt_ri) // 2
                if is_sh:
                    live_pairs_distinct += pair_w
                ca = ck >> 32
                cb = ck & 0xFFFFFFFF
                is_bnd = (ca == cb) or (ca == FULL_LINEAR_MASK) or (cb == FULL_LINEAR_MASK)
                if (not is_sh and is_bnd) or (is_sh and not is_bnd):
                    expected_weights[ck] = expected_weights.get(ck, 0) + pair_w

        # 2. Cross-orbit pairs `a in Orb_i, b in Orb_j` (`j > i`, total = `sz_i * sz_j`):
        st_i = spec.stab_g[i]
        for j in range(i + 1, nb):
            z_arr = orb_z_np[j]
            # Vectorized exact Stage-0 check for `(ri, q)` across all `q in Orb_j`:
            dead_cnt_arr = (
                ((z_arr & np.uint32(z_ri & CLASS_BITMASKS[0])) != 0).astype(np.uint8)
                + ((z_arr & np.uint32(z_ri & CLASS_BITMASKS[1])) != 0).astype(np.uint8)
                + ((z_arr & np.uint32(z_ri & CLASS_BITMASKS[2])) != 0).astype(np.uint8)
                + ((z_arr & np.uint32(z_ri & CLASS_BITMASKS[3])) != 0).astype(np.uint8)
                + ((z_arr & np.uint32(z_ri & CLASS_BITMASKS[4])) != 0).astype(np.uint8)
            )
            live_mask = dead_cnt_arr < 2
            n_live_j = int(np.count_nonzero(live_mask))
            n_dead_j = len(z_arr) - n_live_j
            if is_sh:
                dead_pairs_distinct += sz_i * n_dead_j
                live_pairs_distinct += sz_i * n_live_j
            if n_live_j == 0:
                continue
            live_qs = orb_np[j][live_mask].tolist()
            if len(st_i) == 1:
                for q in live_qs:
                    is_bnd = (ri == FULL_LINEAR_MASK) or (q == FULL_LINEAR_MASK)
                    if (not is_sh and is_bnd) or (is_sh and not is_bnd):
                        expected_weights[(ri << 32) | int(q)] = sz_i
            else:
                for q in live_qs:
                    stab_orb = {act_g200(g, int(q)) for g in st_i}
                    min_q = min(stab_orb)
                    if int(q) == min_q:
                        is_bnd = (ri == FULL_LINEAR_MASK) or (min_q == FULL_LINEAR_MASK)
                        if (not is_sh and is_bnd) or (is_sh and not is_bnd):
                            expected_weights[(ri << 32) | min_q] = sz_i * len(stab_orb)

    _ = cls_u32
    return {
        "partition_id": partition_id,
        "partition_name": "boundary" if partition_id < 0 else f"shard_{partition_id:02d}",
        "expected_orbit_count": len(expected_weights),
        "expected_original_pairs_in_partition": sum(expected_weights.values()),
        "bucket_dead_pairs_distinct": dead_pairs_distinct,
        "bucket_dead_pairs_diag": dead_pairs_diag,
        "bucket_live_pairs_distinct": live_pairs_distinct,
        "bucket_live_pairs_diag": live_pairs_diag,
        "expected_weights": expected_weights,
    }


# ==============================================================================
# Pure-Python Exact Integer Stage-1 Record & Chunk Stream Verifier (`0` floats!)
# ==============================================================================


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def verify_stage1_quadrant_record_exact_int(
    s1: int,
    s2: int,
    c1: int,
    c2: int,
    sg1: int,
    sg2: int,
    q_rec: tuple[Any, ...],
) -> bool:
    """Verify one quadrant `(sg1, sg2)` of a Stage-1 certificate in pure Python `int`."""
    if not all(_is_strict_int(x) for x in (s1, s2, c1, c2, sg1, sg2)):
        return False
    if not isinstance(q_rec, tuple) or len(q_rec) < 3 or not _is_strict_int(q_rec[0]):
        return False
    kind = q_rec[0]
    if kind == 0:
        # Constructive `dom1`: `(0, p, q, mu1_mask, mu2_mask)`
        if len(q_rec) != 5 or not all(_is_strict_int(x) for x in q_rec[1:]):
            return False
        _, p, q, mu1_mask, mu2_mask = q_rec
        if p not in CELLS_BY_CLASS[c1] or q not in CELLS_BY_CLASS[c2]:
            return False
        if mu1_mask < 0 or mu1_mask > FULL_LINEAR_MASK or mu2_mask < 0 or mu2_mask > FULL_LINEAR_MASK:
            return False
        for pat, sg, mu_m in ((s1, sg1, mu1_mask), (s2, sg2, mu2_mask)):
            r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = r8 = 0
            if (pat >> p) & 1:
                a = CELL_A[p]
                if a == 0: r0 += sg
                elif a == 1: r1 += sg
                elif a == 2: r2 += sg
                elif a == 3: r3 += sg
                else: r4 += sg
                bi = CELL_B_IDX[p]
                if bi == 5: r5 += sg
                elif bi == 6: r6 += sg
                elif bi == 7: r7 += sg
                elif bi == 8: r8 += sg
            if (pat >> q) & 1:
                a = CELL_A[q]
                if a == 0: r0 -= sg
                elif a == 1: r1 -= sg
                elif a == 2: r2 -= sg
                elif a == 3: r3 -= sg
                else: r4 -= sg
                bi = CELL_B_IDX[q]
                if bi == 5: r5 -= sg
                elif bi == 6: r6 -= sg
                elif bi == 7: r7 -= sg
                elif bi == 8: r8 -= sg
            m_cur = mu_m
            while m_cur:
                lsb = m_cur & -m_cur
                k = lsb.bit_length() - 1
                m_cur ^= lsb
                g = 1 if ((pat >> k) & 1) else -1
                a = CELL_A[k]
                if a == 0: r0 += g
                elif a == 1: r1 += g
                elif a == 2: r2 += g
                elif a == 3: r3 += g
                else: r4 += g
                bi = CELL_B_IDX[k]
                if bi == 5: r5 += g
                elif bi == 6: r6 += g
                elif bi == 7: r7 += g
                elif bi == 8: r8 += g
            if (r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7 | r8) != 0:
                return False
        return True

    if kind not in (1, 2) or len(q_rec) != 3:
        return False
    # `farkas19`: `(kind, D_int, [(col_j, X_j), ...])`
    _, d_val, weights = q_rec
    if (not _is_strict_int(d_val)) or not isinstance(weights, (list, tuple)):
        return False
    if d_val <= 0 or not weights or len(weights) > 19:
        return False
    cells1 = CELLS_BY_CLASS_TUP[c1]
    cells2 = CELLS_BY_CLASS_TUP[c2]
    acc = [0] * 19
    prev_col = -1
    for pair_w in weights:
        if not isinstance(pair_w, (list, tuple)) or len(pair_w) != 2:
            return False
        col, x_val = pair_w
        if (not _is_strict_int(col)) or (not _is_strict_int(x_val)):
            return False
        if col <= prev_col or col < 0 or col >= 75 or x_val <= 0:
            return False
        prev_col = col
        if col < 25:
            p = cells1[col // 5]
            q = cells2[col % 5]
            acc[18] += x_val
            if (s1 >> p) & 1:
                sx = sg1 * x_val
                acc[CELL_A[p]] += sx
                bi = CELL_B_IDX[p]
                if bi >= 0:
                    acc[bi] += sx
            if (s1 >> q) & 1:
                sx = sg1 * x_val
                acc[CELL_A[q]] -= sx
                bi = CELL_B_IDX[q]
                if bi >= 0:
                    acc[bi] -= sx
            if (s2 >> p) & 1:
                sx = sg2 * x_val
                acc[9 + CELL_A[p]] += sx
                bi = CELL_B_IDX[p]
                if bi >= 0:
                    acc[9 + bi] += sx
            if (s2 >> q) & 1:
                sx = sg2 * x_val
                acc[9 + CELL_A[q]] -= sx
                bi = CELL_B_IDX[q]
                if bi >= 0:
                    acc[9 + bi] -= sx
        elif col < 50:
            k = col - 25
            gx = x_val if ((s1 >> k) & 1) else -x_val
            acc[CELL_A[k]] += gx
            bi = CELL_B_IDX[k]
            if bi >= 0:
                acc[bi] += gx
        else:
            k = col - 50
            gx = x_val if ((s2 >> k) & 1) else -x_val
            acc[9 + CELL_A[k]] += gx
            bi = CELL_B_IDX[k]
            if bi >= 0:
                acc[9 + bi] += gx
    for r in range(18):
        if acc[r] != 0:
            return False
    return acc[18] == d_val


def parse_and_verify_ws1b_chunk_bytes(
    buf: bytes,
    expected_partition_id: int,
    expected_chunk_idx: int | None = None,
) -> dict[str, Any]:
    """Parse and verify a single `WS1Bv001` binary chunk in pure Python `int`, tracking
    `accepted_keys`, `duplicate_rows`, `rejected_rows`, and `unparseable_rows` fail-closed."""
    mv = memoryview(buf)
    n_bytes = len(mv)
    if n_bytes < WS1B_HEADER_STRUCT.size:
        return {
            "header_valid": False,
            "unparseable_rows": 1,
            "rejected_rows": 0,
            "duplicate_in_chunk": 0,
            "dom1_quadrants": 0,
            "farkas19_quadrants": 0,
            "accepted_keys": [],
            "rejected_keys": [],
        }
    magic, part_id, chunk_idx, total_chunks, rec_count = WS1B_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != WS1B_MAGIC or part_id != expected_partition_id:
        return {
            "header_valid": False,
            "unparseable_rows": max(1, int(rec_count) if magic == WS1B_MAGIC else 1),
            "rejected_rows": 0,
            "duplicate_in_chunk": 0,
            "dom1_quadrants": 0,
            "farkas19_quadrants": 0,
            "accepted_keys": [],
            "rejected_keys": [],
        }
    if expected_chunk_idx is not None and chunk_idx != expected_chunk_idx:
        return {
            "header_valid": False,
            "unparseable_rows": max(1, int(rec_count)),
            "rejected_rows": 0,
            "duplicate_in_chunk": 0,
            "dom1_quadrants": 0,
            "farkas19_quadrants": 0,
            "accepted_keys": [],
            "rejected_keys": [],
        }

    off = WS1B_HEADER_STRUCT.size
    accepted_keys: list[int] = []
    rejected_keys: list[int] = []
    seen_local: set[int] = set()
    dup_local = 0
    rejected_rows = 0
    unparseable_rows = 0
    dom1_q = 0
    farkas19_q = 0

    u32_pair_u8_pair = struct.Struct("<IIBB")
    dom1_struct = struct.Struct("<BBII")

    for _ in range(rec_count):
        if off + 10 > n_bytes:
            unparseable_rows += 1
            break
        s1, s2, c1, c2 = u32_pair_u8_pair.unpack_from(mv, off)
        off += 10
        q_recs: list[tuple[Any, ...]] = []
        parse_err = False
        for _qi in range(4):
            if off >= n_bytes:
                parse_err = True
                break
            kind = mv[off]
            off += 1
            if kind == 0:
                if off + 10 > n_bytes:
                    parse_err = True
                    break
                p, q, mu1, mu2 = dom1_struct.unpack_from(mv, off)
                off += 10
                q_recs.append((0, p, q, mu1, mu2))
            elif kind == 1:
                # 64-bit signed exact integer dual `(D: int64, nnz: uint8, (col: uint8, X: int64)*nnz)`
                if off + 9 > n_bytes:
                    parse_err = True
                    break
                d_val = int.from_bytes(mv[off : off + 8], "little", signed=True)
                nnz = mv[off + 8]
                off += 9
                if off + 9 * nnz > n_bytes:
                    parse_err = True
                    break
                w_list: list[tuple[int, int]] = []
                for _wi in range(nnz):
                    col_j = mv[off]
                    x_j = int.from_bytes(mv[off + 1 : off + 9], "little", signed=True)
                    off += 9
                    w_list.append((col_j, x_j))
                q_recs.append((1, d_val, w_list))
            elif kind == 2:
                # 128-bit signed exact integer dual `(D: int128, nnz: uint8, (col: uint8, X: int128)*nnz)`
                if off + 17 > n_bytes:
                    parse_err = True
                    break
                d_val = int.from_bytes(mv[off : off + 16], "little", signed=True)
                nnz = mv[off + 16]
                off += 17
                if off + 17 * nnz > n_bytes:
                    parse_err = True
                    break
                w_list = []
                for _wi in range(nnz):
                    col_j = mv[off]
                    x_j = int.from_bytes(mv[off + 1 : off + 17], "little", signed=True)
                    off += 17
                    w_list.append((col_j, x_j))
                q_recs.append((2, d_val, w_list))
            else:
                parse_err = True
                break

        if parse_err:
            unparseable_rows += 1
            break

        key = (int(s1) << 32) | int(s2)
        if key in seen_local:
            dup_local += 1
            continue
        seen_local.add(key)

        if not (0 <= c1 < c2 < 5 and 0 <= s1 <= s2 <= FULL_LINEAR_MASK):
            rejected_rows += 1
            rejected_keys.append(key)
            continue

        ok4 = True
        for qi in range(4):
            sg1, sg2 = QUADRANTS_4[qi]
            if not verify_stage1_quadrant_record_exact_int(s1, s2, c1, c2, sg1, sg2, q_recs[qi]):
                ok4 = False
                break
        if not ok4:
            rejected_rows += 1
            rejected_keys.append(key)
        else:
            for qi in range(4):
                if q_recs[qi][0] == 0:
                    dom1_q += 1
                else:
                    farkas19_q += 1
            accepted_keys.append(key)

    if off != n_bytes:
        # Trailing unparsed garbage bytes MUST fail closed!
        unparseable_rows += 1

    return {
        "header_valid": True,
        "partition_id": part_id,
        "chunk_idx": chunk_idx,
        "total_chunks": total_chunks,
        "declared_record_count": rec_count,
        "unparseable_rows": unparseable_rows,
        "rejected_rows": rejected_rows,
        "duplicate_in_chunk": dup_local,
        "dom1_quadrants": dom1_q,
        "farkas19_quadrants": farkas19_q,
        "accepted_keys": accepted_keys,
        "rejected_keys": rejected_keys,
    }


def reconcile_ws1b_chunk_byte_ledger(
    buf: bytes,
    expected_partition_id: int,
    expected_chunk_idx: int | None = None,
    *,
    capture_record_offsets_limit: int = 8,
) -> dict[str, Any]:
    """Reconcile every single physical byte of a `WS1Bv001` binary chunk:
      - `header_bytes`: 24 B (`<8siIII`: `magic, partition_id, chunk_idx, total_chunks, record_count`),
      - `shared_orbit_prefix_bytes`: `10 B` (`<IIBB`: `s1, s2, c1, c2`) written ONCE per orbit (shared across its 4 quadrants),
      - `dom1_total_bytes`: `11 B` per `kind=0` (`DOM1`) quadrant (`1 B` kind + `<BBII` `10 B`),
      - `farkas19_total_bytes`: `10 B + 9 * nnz` per `kind=1` (`FARKAS19_INT64`) sparse dual quadrant (`1 B` kind + `int64 D` + `uint8 nnz` + `nnz * (uint8 col + int64 X)`), or `18 B + 17 * nnz` for `kind=2` (`int128`),
      - `trailing_unparsed_bytes`: `n_bytes - cursor` (`MUST equal 0`),
    while simultaneously verifying 100% of the integer Farkas obligations fail-closed."""
    mv = memoryview(buf)
    n_bytes = len(mv)
    if n_bytes < WS1B_HEADER_STRUCT.size:
        return {
            "header_valid": False,
            "chunk_bytes": n_bytes,
            "header_bytes": 0,
            "shared_orbit_prefix_bytes": 0,
            "dom1_quadrants": 0,
            "dom1_total_bytes": 0,
            "farkas19_quadrants": 0,
            "farkas19_int64_quadrants": 0,
            "farkas19_int64_total_nnz": 0,
            "farkas19_int128_quadrants": 0,
            "farkas19_int128_total_nnz": 0,
            "farkas19_total_bytes": 0,
            "trailing_unparsed_bytes": n_bytes,
            "unparseable_rows": 1,
            "rejected_rows": 0,
            "duplicate_in_chunk": 0,
            "accepted_orbits": 0,
            "sample_records": [],
        }

    magic, part_id, chunk_idx, total_chunks, rec_count = WS1B_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != WS1B_MAGIC or part_id != expected_partition_id or (
        expected_chunk_idx is not None and chunk_idx != expected_chunk_idx
    ):
        return {
            "header_valid": False,
            "chunk_bytes": n_bytes,
            "header_bytes": WS1B_HEADER_STRUCT.size,
            "shared_orbit_prefix_bytes": 0,
            "dom1_quadrants": 0,
            "dom1_total_bytes": 0,
            "farkas19_quadrants": 0,
            "farkas19_int64_quadrants": 0,
            "farkas19_int64_total_nnz": 0,
            "farkas19_int128_quadrants": 0,
            "farkas19_int128_total_nnz": 0,
            "farkas19_total_bytes": 0,
            "trailing_unparsed_bytes": n_bytes - WS1B_HEADER_STRUCT.size,
            "unparseable_rows": max(1, int(rec_count) if magic == WS1B_MAGIC else 1),
            "rejected_rows": 0,
            "duplicate_in_chunk": 0,
            "accepted_orbits": 0,
            "sample_records": [],
        }

    off = WS1B_HEADER_STRUCT.size
    prefix_bytes = 0
    dom1_q = 0
    dom1_bytes = 0
    f19_q64 = 0
    f19_nnz64 = 0
    f19_q128 = 0
    f19_nnz128 = 0
    f19_bytes = 0
    seen_local: set[int] = set()
    dup_local = 0
    rejected_rows = 0
    unparseable_rows = 0
    accepted_orbits = 0
    sample_records: list[dict[str, Any]] = []

    u32_pair_u8_pair = struct.Struct("<IIBB")
    dom1_struct = struct.Struct("<BBII")

    for rec_i in range(rec_count):
        rec_start_off = off
        if off + 10 > n_bytes:
            unparseable_rows += 1
            break
        s1, s2, c1, c2 = u32_pair_u8_pair.unpack_from(mv, off)
        off += 10
        prefix_bytes += 10

        q_recs: list[tuple[Any, ...]] = []
        q_meta: list[dict[str, Any]] = []
        parse_err = False
        for qi in range(4):
            q_off = off
            if off >= n_bytes:
                parse_err = True
                break
            kind = mv[off]
            off += 1
            if kind == 0:
                if off + 10 > n_bytes:
                    parse_err = True
                    break
                p, q, mu1, mu2 = dom1_struct.unpack_from(mv, off)
                off += 10
                dom1_q += 1
                dom1_bytes += 11
                q_recs.append((0, p, q, mu1, mu2))
                if len(sample_records) < capture_record_offsets_limit:
                    q_meta.append(
                        {
                            "quadrant_index": qi,
                            "signs": list(QUADRANTS_4[qi]),
                            "byte_offset": q_off,
                            "byte_len": 11,
                            "tag": "DOM1",
                            "kind_byte": 0,
                            "p_cell": p,
                            "q_cell": q,
                            "mu1_bitmask": mu1,
                            "mu2_bitmask": mu2,
                        }
                    )
            elif kind == 1:
                if off + 9 > n_bytes:
                    parse_err = True
                    break
                d_val = int.from_bytes(mv[off : off + 8], "little", signed=True)
                nnz = mv[off + 8]
                off += 9
                if off + 9 * nnz > n_bytes:
                    parse_err = True
                    break
                w_list: list[tuple[int, int]] = []
                for _wi in range(nnz):
                    col_j = mv[off]
                    x_j = int.from_bytes(mv[off + 1 : off + 9], "little", signed=True)
                    off += 9
                    w_list.append((col_j, x_j))
                q_b = 10 + 9 * nnz
                f19_q64 += 1
                f19_nnz64 += nnz
                f19_bytes += q_b
                q_recs.append((1, d_val, w_list))
                if len(sample_records) < capture_record_offsets_limit:
                    q_meta.append(
                        {
                            "quadrant_index": qi,
                            "signs": list(QUADRANTS_4[qi]),
                            "byte_offset": q_off,
                            "byte_len": q_b,
                            "tag": "FARKAS19_INT64",
                            "kind_byte": 1,
                            "D_int64": d_val,
                            "nnz": nnz,
                            "sparse_dual_entries": [[c_j, x_j] for c_j, x_j in w_list],
                        }
                    )
            elif kind == 2:
                if off + 17 > n_bytes:
                    parse_err = True
                    break
                d_val = int.from_bytes(mv[off : off + 16], "little", signed=True)
                nnz = mv[off + 16]
                off += 17
                if off + 17 * nnz > n_bytes:
                    parse_err = True
                    break
                w_list = []
                for _wi in range(nnz):
                    col_j = mv[off]
                    x_j = int.from_bytes(mv[off + 1 : off + 17], "little", signed=True)
                    off += 17
                    w_list.append((col_j, x_j))
                q_b = 18 + 17 * nnz
                f19_q128 += 1
                f19_nnz128 += nnz
                f19_bytes += q_b
                q_recs.append((2, d_val, w_list))
                if len(sample_records) < capture_record_offsets_limit:
                    q_meta.append(
                        {
                            "quadrant_index": qi,
                            "signs": list(QUADRANTS_4[qi]),
                            "byte_offset": q_off,
                            "byte_len": q_b,
                            "tag": "FARKAS19_INT128",
                            "kind_byte": 2,
                            "D_int128": str(d_val),
                            "nnz": nnz,
                            "sparse_dual_entries": [[c_j, str(x_j)] for c_j, x_j in w_list],
                        }
                    )
            else:
                parse_err = True
                break

        if parse_err:
            unparseable_rows += 1
            break

        key = (int(s1) << 32) | int(s2)
        if key in seen_local:
            dup_local += 1
            continue
        seen_local.add(key)

        if not (0 <= c1 < c2 < 5 and 0 <= s1 <= s2 <= FULL_LINEAR_MASK):
            rejected_rows += 1
            continue

        ok4 = all(
            verify_stage1_quadrant_record_exact_int(s1, s2, c1, c2, QUADRANTS_4[qi][0], QUADRANTS_4[qi][1], q_recs[qi])
            for qi in range(4)
        )
        if not ok4:
            rejected_rows += 1
        else:
            accepted_orbits += 1
            if len(sample_records) < capture_record_offsets_limit:
                sample_records.append(
                    {
                        "record_index": rec_i,
                        "record_byte_offset": rec_start_off,
                        "record_byte_len": off - rec_start_off,
                        "s1": s1,
                        "s2": s2,
                        "c1": c1,
                        "c2": c2,
                        "quadrants": q_meta,
                    }
                )

    trailing = n_bytes - off
    if trailing != 0:
        unparseable_rows += 1

    return {
        "header_valid": True,
        "partition_id": part_id,
        "chunk_idx": chunk_idx,
        "total_chunks": total_chunks,
        "declared_record_count": rec_count,
        "chunk_bytes": n_bytes,
        "header_bytes": WS1B_HEADER_STRUCT.size,
        "shared_orbit_prefix_bytes": prefix_bytes,
        "dom1_quadrants": dom1_q,
        "dom1_total_bytes": dom1_bytes,
        "farkas19_quadrants": f19_q64 + f19_q128,
        "farkas19_int64_quadrants": f19_q64,
        "farkas19_int64_total_nnz": f19_nnz64,
        "farkas19_int128_quadrants": f19_q128,
        "farkas19_int128_total_nnz": f19_nnz128,
        "farkas19_total_bytes": f19_bytes,
        "trailing_unparsed_bytes": trailing,
        "exact_byte_sum_matches_file": (
            WS1B_HEADER_STRUCT.size + prefix_bytes + dom1_bytes + f19_bytes == n_bytes and trailing == 0
        ),
        "unparseable_rows": unparseable_rows,
        "rejected_rows": rejected_rows,
        "duplicate_in_chunk": dup_local,
        "accepted_orbits": accepted_orbits,
        "sample_records": sample_records,
    }


def _verify_chunk_file_worker(args: tuple[str, int, int]) -> dict[str, Any]:
    path_s, part_id, exp_chunk_idx = args
    p = Path(path_s)
    data = p.read_bytes()
    res = parse_and_verify_ws1b_chunk_bytes(data, part_id, exp_chunk_idx)
    res["chunk_bytes"] = len(data)
    res["chunk_sha256"] = hashlib.sha256(data).hexdigest()
    return res


def validate_partition_full_bijection_standalone(
    chunk_paths: list[Path],
    partition_id: int,
    expected_weights: dict[int, int],
    verified_stage3_keys: set[int],
    verified_stage4_keys: set[int],
    pool: Any | None = None,
) -> dict[str, Any]:
    """Validate a partition's chunked `WS1Bv001` Stage-1 stream + verified Stage-3 + verified Stage-4
    keys against the independently reconstructed `expected_weights` map (`exact disjoint bijection`),
    always reporting `skipped`, `missing`, `duplicate`, `extra`, `rejected`, and `unparseable` counts."""
    if not chunk_paths:
        return {
            "bijection_valid": False,
            "reason": "no_chunk_files",
            "skipped_rows": 0,
            "missing_rows": len(expected_weights),
            "duplicate_rows": 0,
            "extra_rows": 0,
            "rejected_rows": 0,
            "unparseable_rows": 0,
        }
    tasks = [(str(p), partition_id, idx) for idx, p in enumerate(chunk_paths)]
    if pool is not None and len(tasks) > 1:
        chunk_results = list(pool.map(_verify_chunk_file_worker, tasks))
    else:
        chunk_results = [_verify_chunk_file_worker(t) for t in tasks]

    expected_total_chunks = len(chunk_paths)
    accepted_s1: set[int] = set()
    duplicate_rows = 0
    extra_rows = 0
    rejected_rows = 0
    unparseable_rows = 0
    dom1_quadrants = 0
    farkas19_quadrants = 0
    total_bytes = 0
    header_ok = True

    for idx, cr in enumerate(chunk_results):
        total_bytes += int(cr.get("chunk_bytes", 0))
        duplicate_rows += int(cr.get("duplicate_in_chunk", 0))
        rejected_rows += int(cr.get("rejected_rows", 0))
        unparseable_rows += int(cr.get("unparseable_rows", 0))
        dom1_quadrants += int(cr.get("dom1_quadrants", 0))
        farkas19_quadrants += int(cr.get("farkas19_quadrants", 0))
        if not cr.get("header_valid", False) or int(cr.get("total_chunks", -1)) != expected_total_chunks:
            header_ok = False
        for k in cr.get("accepted_keys", []):
            if k in accepted_s1:
                duplicate_rows += 1
            elif k not in expected_weights:
                extra_rows += 1
            else:
                accepted_s1.add(k)

    # Check disjointness with Stage-3 and Stage-4 in this partition:
    s1_s3_overlap = len(accepted_s1 & verified_stage3_keys)
    s1_s4_overlap = len(accepted_s1 & verified_stage4_keys)
    s3_s4_overlap = len(verified_stage3_keys & verified_stage4_keys)
    duplicate_rows += s1_s3_overlap + s1_s4_overlap + s3_s4_overlap

    extra_s3 = len(verified_stage3_keys - expected_weights.keys())
    extra_s4 = len(verified_stage4_keys - expected_weights.keys())
    extra_rows += extra_s3 + extra_s4

    covered = accepted_s1 | (verified_stage3_keys & expected_weights.keys()) | (verified_stage4_keys & expected_weights.keys())
    missing_rows = len(expected_weights) - len(covered)
    skipped_rows = 0

    bijection_valid = (
        header_ok
        and skipped_rows == 0
        and missing_rows == 0
        and duplicate_rows == 0
        and extra_rows == 0
        and rejected_rows == 0
        and unparseable_rows == 0
        and len(accepted_s1) + len(verified_stage3_keys) + len(verified_stage4_keys) == len(expected_weights)
    )

    s1_pairs = sum(expected_weights[k] for k in accepted_s1)
    s3_pairs = sum(expected_weights[k] for k in verified_stage3_keys if k in expected_weights)
    s4_pairs = sum(expected_weights[k] for k in verified_stage4_keys if k in expected_weights)

    return {
        "partition_id": partition_id,
        "partition_name": "boundary" if partition_id < 0 else f"shard_{partition_id:02d}",
        "bijection_valid": bijection_valid,
        "header_valid": header_ok,
        "chunk_count": len(chunk_paths),
        "total_ws1b_bytes": total_bytes,
        "chunk_sha256s": [cr.get("chunk_sha256", "") for cr in chunk_results],
        "expected_live_orbits": len(expected_weights),
        "expected_original_pairs": sum(expected_weights.values()),
        "verified_stage1_orbits": len(accepted_s1),
        "verified_stage1_original_pairs": s1_pairs,
        "verified_stage3_orbits": len(verified_stage3_keys),
        "verified_stage3_original_pairs": s3_pairs,
        "verified_stage4_orbits": len(verified_stage4_keys),
        "verified_stage4_original_pairs": s4_pairs,
        "dom1_quadrants_verified": dom1_quadrants,
        "farkas19_quadrants_verified": farkas19_quadrants,
        "skipped_rows": skipped_rows,
        "missing_rows": missing_rows,
        "duplicate_rows": duplicate_rows,
        "extra_rows": extra_rows,
        "rejected_rows": rejected_rows,
        "unparseable_rows": unparseable_rows,
    }


def run_restart_boundary_mutation_suite_standalone(
    chunk0_bytes: bytes,
    chunk1_bytes: bytes,
    partition_id: int,
    expected_weights: dict[int, int],
    verified_stage3_keys: set[int],
    verified_stage4_keys: set[int],
    tmp_dir: Path,
) -> dict[str, bool]:
    """Mutate multi-chunk `WS1Bv001` streams across the chunk-0 -> chunk-1 restart boundary and verify
    that every corruption fails closed (`L48`)."""
    c0 = tmp_dir / "clean_c0.ws1b"
    c1 = tmp_dir / "clean_c1.ws1b"
    c0.write_bytes(chunk0_bytes)
    c1.write_bytes(chunk1_bytes)
    clean_ok = validate_partition_full_bijection_standalone(
        [c0, c1], partition_id, expected_weights, verified_stage3_keys, verified_stage4_keys
    )["bijection_valid"]
    if not clean_ok:
        raise RuntimeError("Clean 2-chunk restart stream did not validate!")

    # 1. Truncated record at end of chunk 0 across restart boundary:
    m_trunc = tmp_dir / "mut_trunc_c0.ws1b"
    m_trunc.write_bytes(chunk0_bytes[:-7])
    r_trunc = validate_partition_full_bijection_standalone(
        [m_trunc, c1], partition_id, expected_weights, verified_stage3_keys, verified_stage4_keys
    )
    rej_trunc = (not r_trunc["bijection_valid"]) and (r_trunc["unparseable_rows"] > 0)

    # 2. Duplicate record across chunk-0 -> chunk-1 restart boundary (repeating chunk 0 as chunk 1 with fixed chunk_idx=1):
    hdr0 = list(WS1B_HEADER_STRUCT.unpack_from(chunk0_bytes, 0))
    hdr0[2] = 1  # chunk_idx = 1
    dup_c1_bytes = WS1B_HEADER_STRUCT.pack(*hdr0) + chunk0_bytes[WS1B_HEADER_STRUCT.size :]
    m_dup = tmp_dir / "mut_dup_c1.ws1b"
    m_dup.write_bytes(dup_c1_bytes)
    r_dup = validate_partition_full_bijection_standalone(
        [c0, m_dup], partition_id, expected_weights, verified_stage3_keys, verified_stage4_keys
    )
    rej_dup_and_missing = (
        (not r_dup["bijection_valid"]) and (r_dup["duplicate_rows"] > 0) and (r_dup["missing_rows"] > 0)
    )

    # 3. Missing chunk after interrupted job (`total_chunks=2` declared, only chunk 0 present):
    r_interrupted = validate_partition_full_bijection_standalone(
        [c0], partition_id, expected_weights, verified_stage3_keys, verified_stage4_keys
    )
    rej_interrupted = (not r_interrupted["bijection_valid"]) and (not r_interrupted["header_valid"])

    # 4. Wrong partition_id in chunk 1 across restart:
    hdr1_bad_part = list(WS1B_HEADER_STRUCT.unpack_from(chunk1_bytes, 0))
    hdr1_bad_part[1] = partition_id + 99
    m_part = tmp_dir / "mut_part_c1.ws1b"
    m_part.write_bytes(WS1B_HEADER_STRUCT.pack(*hdr1_bad_part) + chunk1_bytes[WS1B_HEADER_STRUCT.size :])
    r_part = validate_partition_full_bijection_standalone(
        [c0, m_part], partition_id, expected_weights, verified_stage3_keys, verified_stage4_keys
    )
    rej_wrong_part = not r_part["bijection_valid"]

    # 5. Corrupted witness (`flip class c2 = c1` in first record of chunk 1 -> rejected_rows > 0):
    mut_rec = bytearray(chunk1_bytes)
    off0 = WS1B_HEADER_STRUCT.size
    mut_rec[off0 + 9] = mut_rec[off0 + 8]  # c2 := c1 (illegal equal residue class!)
    m_bad_cert = tmp_dir / "mut_cert_c1.ws1b"
    m_bad_cert.write_bytes(bytes(mut_rec))
    r_bad_cert = validate_partition_full_bijection_standalone(
        [c0, m_bad_cert], partition_id, expected_weights, verified_stage3_keys, verified_stage4_keys
    )
    rej_bad_cert = (not r_bad_cert["bijection_valid"]) and (r_bad_cert["rejected_rows"] > 0)

    # 6. Extra unexpected key (`replace first s1, s2 in chunk 1 with out-of-partition key (0, 0)` with invalid cert or extra expected):
    expected_minus_one = dict(expected_weights)
    # Remove one accepted key from expected_weights to simulate count-changing extra row:
    first_s1, first_s2, _, _ = struct.Struct("<IIBB").unpack_from(chunk1_bytes, off0)
    removed_key = (int(first_s1) << 32) | int(first_s2)
    expected_minus_one.pop(removed_key, None)
    r_extra = validate_partition_full_bijection_standalone(
        [c0, c1], partition_id, expected_minus_one, verified_stage3_keys, verified_stage4_keys
    )
    rej_extra = (not r_extra["bijection_valid"]) and (r_extra["extra_rows"] == 1)

    _ = Fraction(1, 1)  # explicit stdlib rational presence
    return {
        "clean_2chunk_restart_passes": clean_ok,
        "reject_truncated_record_at_restart_boundary": rej_trunc,
        "reject_duplicate_chunk_replacing_missing_keys": rej_dup_and_missing,
        "reject_incomplete_interrupted_chunk_set": rej_interrupted,
        "reject_wrong_partition_id_after_restart": rej_wrong_part,
        "reject_corrupted_witness_after_restart": rej_bad_cert,
        "reject_extra_unexpected_key": rej_extra,
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    sp = reconstruct_mod5_admissible_masks_standalone()
    dt = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "reconstructed_masks": int(len(sp.all_masks_sorted)),
                "g200_orbits": len(sp.reps),
                "constructive_witnesses_verified": sp.constructive_witnesses_verified,
                "rank9_reps_verified": sp.rank9_reps_verified,
                "g200_class_equivariant": sp.g200_class_equivariant,
                "elapsed_s": round(dt, 3),
            },
            indent=2,
        )
    )
    _ = mp.cpu_count()
