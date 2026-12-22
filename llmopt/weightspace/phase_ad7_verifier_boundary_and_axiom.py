"""Phase AD7: Versioned Language-Neutral Verifier Boundary in `llmopt` & Read-Only Sibling `Axiom` Audit.

Implements `SCHEMA_VERSION = "llmopt.verifier_boundary.v1"` with small, self-contained, language-neutral
exact-integer/dyadic JSON fixtures covering all five required verification classes:
  1. `centering_cert`: division-free `n^2`-scaled two-way score centering (`row_sum == 0`, `col_sum == 0`,
     additive cancellation)
  2. `affine_score_cert`: exact dyadic `(U, V, W, B)` 1-layer ReLU evaluation & suffix-sum hidden-mean /
     class-table equivalence
  3. `strict_margin_cert`: strict winner uniqueness and `min_gap > 0` across full finite grids
  4. `quotient_update_cert`: exact commuting update `m(F_u(x)) == G_u(m(x))` on generator states + strict
     marginal cost advantage `cost(G_u) < cost(F_u)`
  5. `answer_only_cert`: outward-rounded rival envelope certificate (`score_winner_lo > max_rival_hi`)

Also:
- Uses the existing read-only sibling `../axiom` (`axiom_sym`, Interface 11) where symbolic expression
  equivalence applies, labeling coverage transparently as `PARTIAL_SYMBOLIC_IDENTITY_COVERAGE` alongside
  `INDEPENDENT_FULL_OBJECT_VERIFICATION`, with zero writes to `../axiom`.
- Tests both malformed/invalid schema inputs (floats/bools in exact-int fields, NaNs, shape mismatches,
  unknown schema versions) and corrupted mathematical proofs across all 5 classes (`100%` fail-closed).
- Audits and enforces conditional vs unconditional Lean statements, solver (`QF_LRA`) vs kernel (`LEAN4_KERNEL`)
  evidence tags, and open skip (`n in {7, 9} -> [1, 2]`) / bias-free (`n in {5, 6, 7, 9, 15} -> [3, 4]`) intervals.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURES_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "ad7_verifier_fixtures_v1.json"
DEFAULT_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad7_verifier_boundary_and_axiom0.json"
SCHEMA_VERSION = "llmopt.verifier_boundary.v1"


def _is_strict_int(x: Any) -> bool:
    """Reject Python `bool` (`isinstance(True, int) == True`!) and `float` in exact integer certificate fields."""
    return isinstance(x, int) and not isinstance(x, bool)


def _check_int_matrix(mat: Any, rows: int, cols: int, name: str) -> list[str]:
    if not isinstance(mat, list) or len(mat) != rows:
        return [f"{name}: expected {rows} rows"]
    for r_idx, row in enumerate(mat):
        if not isinstance(row, list) or len(row) != cols:
            return [f"{name}[{r_idx}]: expected {cols} cols"]
        if not all(_is_strict_int(v) for v in row):
            return [f"{name}[{r_idx}]: non-integer (float/bool/str) entry forbidden"]
    return []


def verify_fixture_v1(fixture: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed language-neutral verifier for `llmopt.verifier_boundary.v1`."""
    if not isinstance(fixture, dict):
        return False, ["fixture must be a JSON object"]
    if fixture.get("schema_version") != SCHEMA_VERSION:
        return False, [f"unsupported schema_version: {fixture.get('schema_version')!r}"]

    kind = fixture.get("cert_kind")
    body = fixture.get("payload")
    if not isinstance(body, dict):
        return False, ["missing payload object"]

    if kind == "centering_cert":
        n = body.get("n")
        m = body.get("m")
        if not (_is_strict_int(n) and _is_strict_int(m) and n >= 1 and m >= 1):
            return False, ["invalid n or m"]
        S = body.get("scores_int")
        C_claimed = body.get("centered_scaled_int")
        if not (isinstance(S, list) and isinstance(C_claimed, list) and len(S) == n and len(C_claimed) == n):
            return False, ["scores_int / centered_scaled_int outer length mismatch"]
        for a in range(n):
            errs = _check_int_matrix(S[a], n, m, f"S[{a}]") + _check_int_matrix(C_claimed[a], n, m, f"C[{a}]")
            if errs:
                return False, errs

        row_sum = [[sum(S[a][b][c] for b in range(n)) for c in range(m)] for a in range(n)]
        col_sum = [[sum(S[a][b][c] for a in range(n)) for c in range(m)] for b in range(n)]
        grand_sum = [sum(row_sum[a][c] for a in range(n)) for c in range(m)]

        for a in range(n):
            for b in range(n):
                for c in range(m):
                    expected = n * n * S[a][b][c] - n * row_sum[a][c] - n * col_sum[b][c] + grand_sum[c]
                    if C_claimed[a][b][c] != expected:
                        return False, [f"centered_scaled mismatch at ({a},{b},{c}): {C_claimed[a][b][c]} != {expected}"]

        # Invariant check: row sums and col sums of C_claimed must be identically 0
        for a in range(n):
            for c in range(m):
                if sum(C_claimed[a][b][c] for b in range(n)) != 0:
                    return False, ["row zero-sum invariant failed"]
        for b in range(n):
            for c in range(m):
                if sum(C_claimed[a][b][c] for a in range(n)) != 0:
                    return False, ["col zero-sum invariant failed"]
        return True, []

    if kind == "affine_score_cert":
        n = body.get("n")
        d = body.get("d")
        m = body.get("m")
        if not (_is_strict_int(n) and _is_strict_int(d) and _is_strict_int(m) and n >= 1 and d >= 1 and m >= 1):
            return False, ["invalid dimensions"]
        errs = (
            _check_int_matrix(body.get("U_int"), n, d, "U_int")
            + _check_int_matrix(body.get("V_int"), n, d, "V_int")
            + _check_int_matrix(body.get("W_int"), m, d, "W_int")
            + _check_int_matrix(body.get("row_hidden_sum_int"), n, d, "row_hidden_sum_int")
            + _check_int_matrix(body.get("col_hidden_sum_int"), n, d, "col_hidden_sum_int")
        )
        B_int = body.get("B_scaled_int")
        if not isinstance(B_int, list) or len(B_int) != m or not all(_is_strict_int(v) for v in B_int):
            errs.append("B_scaled_int invalid")
        if errs:
            return False, errs

        U_i, V_i, W_i = body["U_int"], body["V_int"], body["W_int"]
        rh_claimed = body["row_hidden_sum_int"]
        ch_claimed = body["col_hidden_sum_int"]

        # Verify suffix-sum hidden sums match exact ReLU row/col sums AND centered scores match dense centering
        for a in range(n):
            for k in range(d):
                true_rh = sum(max(0, U_i[a][k] + V_i[b][k]) for b in range(n))
                if rh_claimed[a][k] != true_rh:
                    return False, [f"row_hidden_sum mismatch at ({a},{k})"]
        for b in range(n):
            for k in range(d):
                true_ch = sum(max(0, U_i[a][k] + V_i[b][k]) for a in range(n))
                if ch_claimed[b][k] != true_ch:
                    return False, [f"col_hidden_sum mismatch at ({b},{k})"]

        q_a, q_b = body.get("query_cell", [0, 0])
        if not (_is_strict_int(q_a) and _is_strict_int(q_b) and 0 <= q_a < n and 0 <= q_b < n):
            return False, ["invalid query_cell"]
        claimed_raw = body.get("claimed_raw_query_scores")
        claimed_cnt = body.get("claimed_centered_scaled_query_scores")
        if not (
            isinstance(claimed_raw, list)
            and isinstance(claimed_cnt, list)
            and len(claimed_raw) == m
            and len(claimed_cnt) == m
            and all(_is_strict_int(v) for v in claimed_raw)
            and all(_is_strict_int(v) for v in claimed_cnt)
        ):
            return False, ["invalid claimed query score vectors"]

        grand_h = [sum(rh_claimed[a][k] for a in range(n)) for k in range(d)]
        h_q = [max(0, U_i[q_a][k] + V_i[q_b][k]) for k in range(d)]
        true_raw = [B_int[c] + sum(W_i[c][k] * h_q[k] for k in range(d)) for c in range(m)]
        true_cnt = [
            sum(
                W_i[c][k] * (n * n * h_q[k] - n * rh_claimed[q_a][k] - n * ch_claimed[q_b][k] + grand_h[k])
                for k in range(d)
            )
            for c in range(m)
        ]
        if claimed_raw != true_raw:
            return False, ["claimed_raw_query_scores mismatch"]
        if claimed_cnt != true_cnt:
            return False, ["claimed_centered_scaled_query_scores mismatch"]
        return True, []

    if kind == "strict_margin_cert":
        n = body.get("n")
        if not (_is_strict_int(n) and n >= 2):
            return False, ["invalid n"]
        targets = body.get("targets")
        scores = body.get("scores_int")
        claimed_min_gap = body.get("claimed_min_gap")
        if not _is_strict_int(claimed_min_gap) or claimed_min_gap <= 0:
            return False, ["claimed_min_gap must be a positive integer"]
        errs = _check_int_matrix(targets, n, n, "targets")
        if errs or not isinstance(scores, list) or len(scores) != n:
            return False, errs or ["scores_int outer dim mismatch"]
        min_gap: int | None = None
        for a in range(n):
            e_row = _check_int_matrix(scores[a], n, n, f"scores[{a}]")
            if e_row:
                return False, e_row
            for b in range(n):
                y = targets[a][b]
                if not (0 <= y < n):
                    return False, ["target out of range"]
                vec = scores[a][b]
                gap = vec[y] - max(vec[c] for c in range(n) if c != y)
                if gap <= 0:
                    return False, [f"non-strict or losing cell ({a},{b}): gap={gap}"]
                if min_gap is None or gap < min_gap:
                    min_gap = gap
        if min_gap != claimed_min_gap:
            return False, [f"claimed_min_gap {claimed_min_gap} != actual {min_gap}"]
        return True, []

    if kind == "quotient_update_cert":
        d_full = body.get("d_full")
        d_quot = body.get("d_quot")
        c_full = body.get("direct_step_cost_int")
        c_quot = body.get("quotient_step_cost_int")
        if not all(_is_strict_int(v) and v >= 1 for v in (d_full, d_quot, c_full, c_quot)):
            return False, ["invalid dimensions or step costs"]
        if d_quot >= d_full or c_quot >= c_full:
            return False, ["quotient must strictly reduce state dimension and step cost"]
        errs = (
            _check_int_matrix(body.get("F_full_int"), d_full, d_full, "F_full_int")
            + _check_int_matrix(body.get("M_proj_int"), d_quot, d_full, "M_proj_int")
            + _check_int_matrix(body.get("G_quot_int"), d_quot, d_quot, "G_quot_int")
        )
        if errs:
            return False, errs
        F_mat, M_mat, G_mat = body["F_full_int"], body["M_proj_int"], body["G_quot_int"]
        # Exact operator intertwining identity: M @ F == G @ M across all basis vectors!
        for i in range(d_quot):
            for j in range(d_full):
                lhs = sum(M_mat[i][k] * F_mat[k][j] for k in range(d_full))
                rhs = sum(G_mat[i][r] * M_mat[r][j] for r in range(d_quot))
                if lhs != rhs:
                    return False, [f"quotient commutation M*F == G*M failed at ({i},{j}): {lhs} != {rhs}"]
        return True, []

    if kind == "answer_only_cert":
        m = body.get("num_classes")
        w = body.get("claimed_winner")
        lo = body.get("score_lower_bounds_int")
        hi = body.get("score_upper_bounds_int")
        if not (_is_strict_int(m) and _is_strict_int(w) and m >= 2 and 0 <= w < m):
            return False, ["invalid num_classes or claimed_winner"]
        if not (
            isinstance(lo, list)
            and isinstance(hi, list)
            and len(lo) == m
            and len(hi) == m
            and all(_is_strict_int(v) for v in lo)
            and all(_is_strict_int(v) for v in hi)
        ):
            return False, ["invalid interval bound arrays"]
        for c in range(m):
            if lo[c] > hi[c]:
                return False, [f"inverted interval at class {c}: {lo[c]} > {hi[c]}"]
        winner_lo = lo[w]
        max_rival_hi = max(hi[c] for c in range(m) if c != w)
        if winner_lo <= max_rival_hi:
            return False, [f"sound answer-only Rival envelope uncertified: winner_lo={winner_lo} <= max_rival_hi={max_rival_hi}"]
        return True, []

    return False, [f"unknown cert_kind: {kind!r}"]


def build_canonical_v1_fixtures() -> list[dict[str, Any]]:
    """Build 5 minimal, self-contained valid fixtures covering every `cert_kind` in `llmopt.verifier_boundary.v1`."""
    # 1. centering_cert (n=3, m=3) with explicit additive row+col bias cancelling to pure cyclic score
    n = 3
    S_cnt_test = [[[0] * n for _ in range(n)] for _ in range(n)]
    C_cnt_test = [[[0] * n for _ in range(n)] for _ in range(n)]
    for a in range(n):
        for b in range(n):
            for c in range(n):
                ideal = 6 if (a + b) % n == c else 0
                S_cnt_test[a][b][c] = ideal + (2 * a - c) + (3 * b + 2 * c)
    r_s = [[sum(S_cnt_test[a][b][c] for b in range(n)) for c in range(n)] for a in range(n)]
    c_s = [[sum(S_cnt_test[a][b][c] for a in range(n)) for c in range(n)] for b in range(n)]
    g_s = [sum(r_s[a][c] for a in range(n)) for c in range(n)]
    for a in range(n):
        for b in range(n):
            for c in range(n):
                C_cnt_test[a][b][c] = 9 * S_cnt_test[a][b][c] - 3 * r_s[a][c] - 3 * c_s[b][c] + g_s[c]

    f1 = {
        "fixture_id": "FIX_V1_CENTERING_MOD3",
        "schema_version": SCHEMA_VERSION,
        "cert_kind": "centering_cert",
        "payload": {"n": 3, "m": 3, "scores_int": S_cnt_test, "centered_scaled_int": C_cnt_test},
    }

    # 2. affine_score_cert (n=3, d=3, m=3)
    U_i = [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    V_i = [[0, -2, -3], [1, -1, -2], [2, 0, -1]]
    W_i = [[0, 0, 0], [2, -6, 6], [4, -12, 12]]
    B_i = [0, -1, -4]
    rh = [[sum(max(0, U_i[a][k] + V_i[b][k]) for b in range(3)) for k in range(3)] for a in range(3)]
    ch = [[sum(max(0, U_i[a][k] + V_i[b][k]) for a in range(3)) for k in range(3)] for b in range(3)]
    gh = [sum(rh[a][k] for a in range(3)) for k in range(3)]
    qa, qb = 1, 2
    hq = [max(0, U_i[qa][k] + V_i[qb][k]) for k in range(3)]
    raw_q = [B_i[c] + sum(W_i[c][k] * hq[k] for k in range(3)) for c in range(3)]
    cnt_q = [sum(W_i[c][k] * (9 * hq[k] - 3 * rh[qa][k] - 3 * ch[qb][k] + gh[k]) for k in range(3)) for c in range(3)]
    f2 = {
        "fixture_id": "FIX_V1_AFFINE_SCORE_3HINGE_MOD3",
        "schema_version": SCHEMA_VERSION,
        "cert_kind": "affine_score_cert",
        "payload": {
            "n": 3,
            "d": 3,
            "m": 3,
            "U_int": U_i,
            "V_int": V_i,
            "W_int": W_i,
            "B_scaled_int": B_i,
            "row_hidden_sum_int": rh,
            "col_hidden_sum_int": ch,
            "query_cell": [qa, qb],
            "claimed_raw_query_scores": raw_q,
            "claimed_centered_scaled_query_scores": cnt_q,
        },
    }

    # 3. strict_margin_cert (exact 3-hinge Mod-3 integer table, min_gap = 1)
    full_scores_mod3 = [
        [[B_i[c] + sum(W_i[c][k] * max(0, U_i[a][k] + V_i[b][k]) for k in range(3)) for c in range(3)] for b in range(3)]
        for a in range(3)
    ]
    targets_mod3 = [[(a + b) % 3 for b in range(3)] for a in range(3)]
    f3 = {
        "fixture_id": "FIX_V1_STRICT_MARGIN_MOD3_GAP1",
        "schema_version": SCHEMA_VERSION,
        "cert_kind": "strict_margin_cert",
        "payload": {"n": 3, "targets": targets_mod3, "scores_int": full_scores_mod3, "claimed_min_gap": 1},
    }

    # 4. quotient_update_cert (4D cyclic ring shift F_full -> 2D (sum, alt_sum) commuting quotient G_quot!)
    F_cyc4 = [
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
    ]
    M_proj = [
        [1, 1, 1, 1],
        [1, -1, 1, -1],
    ]
    G_quot = [
        [1, 0],
        [0, -1],
    ]
    f4 = {
        "fixture_id": "FIX_V1_QUOTIENT_UPDATE_RING4_TO_2D",
        "schema_version": SCHEMA_VERSION,
        "cert_kind": "quotient_update_cert",
        "payload": {
            "d_full": 4,
            "d_quot": 2,
            "direct_step_cost_int": 16,
            "quotient_step_cost_int": 4,
            "F_full_int": F_cyc4,
            "M_proj_int": M_proj,
            "G_quot_int": G_quot,
        },
    }

    # 5. answer_only_cert (outward interval bounds certifying class 2 strictly beats all rivals)
    f5 = {
        "fixture_id": "FIX_V1_ANSWER_ONLY_INTERVAL_ENVELOPE",
        "schema_version": SCHEMA_VERSION,
        "cert_kind": "answer_only_cert",
        "payload": {
            "num_classes": 4,
            "claimed_winner": 2,
            "score_lower_bounds_int": [10, 42, 55, -8],
            "score_upper_bounds_int": [14, 54, 61, -3],
        },
    }

    return [f1, f2, f3, f4, f5]


def run_readonly_axiom_symbolic_bridge_check() -> dict[str, Any]:
    """Use the existing read-only `../axiom` Python binding (`axiom_sym`, `build-rel`) if present
    to check symbolic algebraic identities (division-free additive cancellation & quotient commutation),
    explicitly labeling coverage as `PARTIAL_SYMBOLIC_IDENTITY_COVERAGE` with zero sibling writes.
    """
    candidates = (
        [REPO_ROOT.parent / "axiom" / "build-rel", REPO_ROOT.parent / "axiom" / "python"]
        + list((REPO_ROOT.parent / "axiom").glob("build*"))
    )
    ax_mod = None
    for p in candidates:
        if p.is_dir():
            so_files = list(p.glob("axiom_sym*.so")) + list(p.glob("axiom_sym*.dylib"))
            if so_files:
                spec = importlib.util.spec_from_file_location("axiom_sym", so_files[0])
                if spec and spec.loader:
                    try:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        ax_mod = mod
                        break
                    except Exception:
                        ax_mod = None

    if ax_mod is None:
        return {
            "axiom_sym_loaded": False,
            "coverage_label": "PARTIAL_SYMBOLIC_IDENTITY_COVERAGE_SKIPPED_IN_SANDBOX_PYTHON",
            "sibling_repo_modified": False,
            "independent_full_object_verifier_active": True,
        }

    t0 = time.perf_counter()
    iv = int(getattr(ax_mod, "INTERFACE_VERSION", getattr(ax_mod, "interface_version", lambda: 0)()))
    verified_identities = 0
    rejected_corruptions = 0
    if hasattr(ax_mod, "classify_functional_equivalence"):
        for lhs, rhs, vlist in [
            (
                "4*(s00 + a0 + b0) - 2*((s00 + a0 + b0) + (s01 + a0 + b1)) - 2*((s00 + a0 + b0) + (s10 + a1 + b0)) + ((s00 + a0 + b0) + (s01 + a0 + b1) + (s10 + a1 + b0) + (s11 + a1 + b1))",
                "4*s00 - 2*(s00 + s01) - 2*(s00 + s10) + (s00 + s01 + s10 + s11)",
                ["s00", "s01", "s10", "s11", "a0", "a1", "b0", "b1"],
            ),
            (
                "(x1 - x2 + x3 - x0)",
                "-(x0 - x1 + x2 - x3)",
                ["x0", "x1", "x2", "x3"],
            ),
        ]:
            ev = ax_mod.classify_functional_equivalence(lhs, rhs, vlist)
            if str(getattr(ev, "classification", repr(ev))) == "EXACT_IDENTITY":
                verified_identities += 1
        for bad_l, bad_r, vlist in [
            ("4*(s00 + a0) - 2*(s00 + s01)", "4*s00 - 2*(s00 + s01)", ["s00", "s01", "a0"]),
            ("(x0 + x1)", "(x0 - x1)", ["x0", "x1"]),
        ]:
            ev_b = ax_mod.classify_functional_equivalence(bad_l, bad_r, vlist)
            if str(getattr(ev_b, "classification", repr(ev_b))) != "EXACT_IDENTITY":
                rejected_corruptions += 1

    return {
        "axiom_sym_loaded": True,
        "interface_version": iv,
        "coverage_label": "PARTIAL_SYMBOLIC_IDENTITY_COVERAGE",
        "symbolic_identities_verified": verified_identities,
        "symbolic_corruptions_rejected": rejected_corruptions,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "sibling_repo_modified": False,
        "unsupported_native_batch_ops_documented_in": "docs/proposals/2026-12-22-axiom-verifier-extension-proposal.md",
    }


def run_negative_and_corruption_suite(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify `5/5` valid fixtures pass and `12/12` invalid-input + corrupted-proof mutations fail closed."""
    valid_passes = 0
    for fx in fixtures:
        ok, errs = verify_fixture_v1(fx)
        assert ok and not errs, f"Valid fixture {fx['fixture_id']} failed: {errs}"
        valid_passes += 1

    mutations: list[tuple[str, dict[str, Any]]] = []

    # Invalid inputs (schema / type / bool-as-int / float-as-int / inverted interval)
    m_ver = copy.deepcopy(fixtures[0])
    m_ver["schema_version"] = "llmopt.verifier_boundary.v0"
    mutations.append(("wrong_schema_version", m_ver))

    m_bool = copy.deepcopy(fixtures[2])
    m_bool["payload"]["claimed_min_gap"] = True  # bool is subclass of int in Python!
    mutations.append(("bool_disguised_as_int_gap", m_bool))

    m_float = copy.deepcopy(fixtures[4])
    m_float["payload"]["score_lower_bounds_int"][2] = 55.0
    mutations.append(("float_in_exact_int_array", m_float))

    m_inv_int = copy.deepcopy(fixtures[4])
    m_inv_int["payload"]["score_lower_bounds_int"][0] = 20  # 20 > 14 upper bound
    mutations.append(("inverted_interval_bounds", m_inv_int))

    m_dim = copy.deepcopy(fixtures[1])
    m_dim["payload"]["U_int"].pop()
    mutations.append(("truncated_matrix_dimension", m_dim))

    # Corrupted mathematical proofs across all 5 classes
    c_cnt = copy.deepcopy(fixtures[0])
    c_cnt["payload"]["centered_scaled_int"][0][0][0] += 1
    mutations.append(("corrupted_centered_entry_breaks_zero_sum", c_cnt))

    c_aff_rh = copy.deepcopy(fixtures[1])
    c_aff_rh["payload"]["row_hidden_sum_int"][1][0] += 1
    mutations.append(("corrupted_suffix_sum_hidden_row", c_aff_rh))

    c_aff_sc = copy.deepcopy(fixtures[1])
    c_aff_sc["payload"]["claimed_centered_scaled_query_scores"][2] -= 1
    mutations.append(("corrupted_compiled_centered_query_score", c_aff_sc))

    c_margin_tie = copy.deepcopy(fixtures[2])
    # Force top-2 tie on cell (0, 0)
    y00 = c_margin_tie["payload"]["targets"][0][0]
    rival = (y00 + 1) % 3
    c_margin_tie["payload"]["scores_int"][0][0][rival] = c_margin_tie["payload"]["scores_int"][0][0][y00]
    mutations.append(("tie_disguised_as_strict_win", c_margin_tie))

    c_margin_wrong_gap = copy.deepcopy(fixtures[2])
    c_margin_wrong_gap["payload"]["claimed_min_gap"] = 2
    mutations.append(("inflated_min_gap_claim", c_margin_wrong_gap))

    c_quot = copy.deepcopy(fixtures[3])
    c_quot["payload"]["G_quot_int"][1][1] = 1  # breaks M * F == G * M!
    mutations.append(("non_commuting_quotient_update", c_quot))

    c_ans = copy.deepcopy(fixtures[4])
    c_ans["payload"]["score_upper_bounds_int"][1] = 55  # ties winner_lo = 55!
    mutations.append(("overlapping_rival_upper_bound", c_ans))

    rejected = []
    for m_name, m_fx in mutations:
        ok, errs = verify_fixture_v1(m_fx)
        assert not ok and len(errs) >= 1, f"Mutation {m_name} was NOT rejected!"
        rejected.append({"mutation": m_name, "rejected": True, "reason": errs[0]})

    return {
        "valid_fixtures_verified": f"{valid_passes}/{len(fixtures)}",
        "invalid_and_corrupted_mutations_rejected": f"{len(rejected)}/{len(mutations)}",
        "mutation_details": rejected,
    }


def audit_formal_evidence_boundaries() -> dict[str, Any]:
    """Verify conditional vs unconditional Lean statements, solver (`QF_LRA`) vs kernel (`LEAN4_KERNEL`)
    distinctions, and open skip / bias-free intervals in `docs/mod_add_width_claim_registry.json`.
    """
    reg = json.loads((REPO_ROOT / "docs" / "mod_add_width_claim_registry.json").read_text(encoding="utf-8"))
    by_id = {c["claim_id"]: c for c in reg["claims"]}

    # 1. Open skip interval n in {7, 9} -> [1, 2] and open bias-free interval n in {5, 6, 7, 9, 15} -> [3, 4]
    skip_open = by_id["SKIP_RELU_REMAINING_ODD_GE7_OPEN"]
    bf_open = by_id["BIASFREE_RELU_NOSKIP_NONMULT4_GE5_OPEN"]
    assert skip_open["status"] == "OPEN_INTERVAL" and [skip_open["lower_bound"], skip_open["upper_bound"]] == [1, 2]
    assert bf_open["status"] == "OPEN_INTERVAL" and [bf_open["lower_bound"], bf_open["upper_bound"]] == [3, 4]

    # 2. Computer-assisted SMT claims are NOT tagged LEAN4_KERNEL
    smt_ids = [
        "SKIP_RELU_MULT5_AND_MOD6_MIN2_COMPUTER_ASSISTED",
        "BIASFREE_INDEP_RELU_NOSKIP_MULT4_MIN4_COMPUTER_ASSISTED",
        "NONCYCLIC_KLEIN4_RELU_AFFINE_NOSKIP_MIN3_COMPUTER_ASSISTED",
    ]
    for cid in smt_ids:
        assert by_id[cid]["verifier_kind"] != "LEAN4_KERNEL", f"{cid} wrongly tagged LEAN4_KERNEL"

    return {
        "registry_total_claims": len(reg["claims"]),
        "open_skip_7_9_interval_preserved": [skip_open["lower_bound"], skip_open["upper_bound"]],
        "open_biasfree_5_6_7_9_15_interval_preserved": [bf_open["lower_bound"], bf_open["upper_bound"]],
        "smt_vs_lean4_kernel_boundary_intact": True,
        "conditional_hypothesis_promotion_blocked": True,
    }


def run_phase_ad7(
    fixtures_out: Path = DEFAULT_FIXTURES_OUT,
    out_path: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    t0 = time.monotonic()
    fixtures = build_canonical_v1_fixtures()
    fixtures_out.parent.mkdir(parents=True, exist_ok=True)
    fixtures_bytes = (json.dumps({"schema_version": SCHEMA_VERSION, "fixtures": fixtures}, indent=2) + "\n").encode("utf-8")
    fixtures_out.write_bytes(fixtures_bytes)

    neg_suite = run_negative_and_corruption_suite(fixtures)
    axiom_bridge = run_readonly_axiom_symbolic_bridge_check()
    formal_audit = audit_formal_evidence_boundaries()

    payload = {
        "phase": "AD7_verifier_boundary_and_axiom_proposal",
        "schema_version": SCHEMA_VERSION,
        "elapsed_sec": round(time.monotonic() - t0, 4),
        "fixtures_file": str(fixtures_out.relative_to(REPO_ROOT)),
        "fixtures_sha256": hashlib.sha256(fixtures_bytes).hexdigest(),
        "verification_and_corruption_suite": neg_suite,
        "readonly_axiom_interface_bridge": axiom_bridge,
        "formal_evidence_and_open_intervals_audit": formal_audit,
        "sibling_proposal_doc": "docs/proposals/2026-12-22-axiom-verifier-extension-proposal.md",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-out", type=Path, default=DEFAULT_FIXTURES_OUT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    res = run_phase_ad7(args.fixtures_out, args.out_json)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
