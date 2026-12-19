"""Machine-checkable claim-to-receipt ledger verifier for Phase S errata and Phase T studies.

Maps headline claims to exact receipt files, benchmark `experiment_id` pins, JSON field paths,
units, comparison directions, numeric thresholds, epistemic classes (`PROVED_LEAN`,
`CHECKED_EXACT_INSTANCE`, `MEASURED_EMPIRICAL`, `REFUTED_NEGATIVE`, `UNRESOLVED_OPEN`,
`WITHDRAWN_ERRATA`), and certified bound invariants (`actual_error <= certified_bound <= tolerance`).

Any corrupted bound, altered percentage/metric, missing JSON path, or mismatched benchmark ID
causes `verify_claim_ledger` to fail closed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


VALID_EPISTEMIC_CLASSES: frozenset[str] = frozenset(
    {
        "PROVED_LEAN",
        "CHECKED_EXACT_INSTANCE",
        "MEASURED_EMPIRICAL",
        "REFUTED_NEGATIVE",
        "UNRESOLVED_OPEN",
        "WITHDRAWN_ERRATA",
    }
)

VALID_DIRECTIONS: frozenset[str] = frozenset({"==", "<=", ">=", "<", ">", "approx_eq", "certified_bound_chain"})


def resolve_json_pointer(doc: Any, pointer: str) -> tuple[bool, Any]:
    """Resolve a `/`-delimited JSON path (`a/b/0/c`) against `doc`.
    Returns `(found, value)` without raising on missing keys."""
    if pointer == "" or pointer == "/":
        return True, doc
    parts = [p for p in pointer.strip("/").split("/") if p != ""]
    cur = doc
    for part in parts:
        if isinstance(cur, dict):
            if part not in cur:
                return False, None
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                idx = int(part)
            except ValueError:
                return False, None
            if idx < 0 or idx >= len(cur):
                return False, None
            cur = cur[idx]
        else:
            return False, None
    return True, cur


def verify_single_claim_entry(
    claim: dict[str, Any],
    receipt_cache: dict[str, dict[str, Any]],
    repo_root: Path,
) -> dict[str, Any]:
    """Verify one claim row from a claim ledger against its JSON receipt.
    Returns `{"claim_id": ..., "passed": bool, "errors": [...]}`."""
    errors: list[str] = []
    cid = str(claim.get("claim_id", "<missing_claim_id>"))
    epistemic = str(claim.get("epistemic_class", ""))
    if epistemic not in VALID_EPISTEMIC_CLASSES:
        errors.append(f"Invalid epistemic_class={epistemic!r}")

    for req_field in ("claim_id", "study_id", "receipt_relpath", "expected_experiment_id", "unit", "direction"):
        if req_field not in claim or claim[req_field] in (None, ""):
            errors.append(f"Missing required ledger metadata field {req_field!r}")

    if errors:
        return {"claim_id": cid, "passed": False, "errors": errors}

    # Withdrawn errata claims verify that the raw receipt does NOT contain the withdrawn field/value,
    # or explicitly record why the prose claim was withdrawn:
    rel_path = str(claim["receipt_relpath"])
    if rel_path not in receipt_cache:
        full_p = repo_root / rel_path
        if not full_p.exists():
            return {"claim_id": cid, "passed": False, "errors": [f"Missing receipt file: {rel_path}"]}
        receipt_cache[rel_path] = json.loads(full_p.read_text(encoding="utf-8"))

    doc = receipt_cache[rel_path]
    actual_exp_id = doc.get("experiment_id")
    if actual_exp_id != claim["expected_experiment_id"]:
        errors.append(
            f"Benchmark experiment_id mismatch: expected {claim['expected_experiment_id']!r}, got {actual_exp_id!r}"
        )

    if epistemic == "WITHDRAWN_ERRATA":
        absent_ptr = claim.get("verify_absent_json_path")
        sup_ptr = claim.get("superseded_field_path")
        sup_cid = claim.get("superseded_by_claim_id")
        sup_rec = claim.get("superseded_by_receipt_relpath")
        if absent_ptr:
            found_abs, _ = resolve_json_pointer(doc, str(absent_ptr))
            if found_abs:
                errors.append(f"Withdrawn claim path {absent_ptr!r} unexpectedly exists in receipt")
        elif sup_ptr and sup_cid and sup_rec:
            found_sup, _ = resolve_json_pointer(doc, str(sup_ptr))
            if not found_sup:
                errors.append(f"Superseded historical field {sup_ptr!r} missing from {rel_path}")
            sup_full = repo_root / str(sup_rec)
            if str(sup_rec) not in receipt_cache and not sup_full.exists():
                errors.append(f"Superseding receipt {sup_rec!r} does not exist")
        else:
            errors.append(
                "WITHDRAWN_ERRATA entry must specify verify_absent_json_path or "
                "(superseded_field_path, superseded_by_claim_id, superseded_by_receipt_relpath)"
            )
        return {"claim_id": cid, "passed": len(errors) == 0, "errors": errors}

    direction = str(claim["direction"])
    if direction not in VALID_DIRECTIONS:
        errors.append(f"Unsupported direction={direction!r}")
        return {"claim_id": cid, "passed": False, "errors": errors}

    if direction == "certified_bound_chain":
        # Enforces `0 <= actual_error <= certified_bound <= tolerance` with finite numeric checks!
        err_ptr = str(claim.get("actual_error_path", ""))
        bnd_ptr = str(claim.get("certified_bound_path", ""))
        tol_val = claim.get("tolerance_threshold")
        if not err_ptr or not bnd_ptr or tol_val is None:
            errors.append("certified_bound_chain requires actual_error_path, certified_bound_path, tolerance_threshold")
            return {"claim_id": cid, "passed": False, "errors": errors}
        ok_e, v_err = resolve_json_pointer(doc, err_ptr)
        ok_b, v_bnd = resolve_json_pointer(doc, bnd_ptr)
        if not ok_e:
            errors.append(f"Missing actual_error_path {err_ptr!r}")
        if not ok_b:
            errors.append(f"Missing certified_bound_path {bnd_ptr!r}")
        if ok_e and ok_b:
            try:
                fe = float(v_err)
                fb = float(v_bnd)
                ft = float(tol_val)
            except (TypeError, ValueError):
                errors.append(f"Non-numeric bound chain values: err={v_err!r}, bound={v_bnd!r}, tol={tol_val!r}")
            else:
                if not (math.isfinite(fe) and math.isfinite(fb) and math.isfinite(ft)):
                    errors.append(f"Non-finite bound chain values: err={fe}, bound={fb}, tol={ft}")
                else:
                    if fe < 0.0:
                        errors.append(f"Negative actual error {fe}")
                    if fe > fb:
                        errors.append(f"Corrupted certified bound: actual_error {fe:.6e} > certified_bound {fb:.6e}")
                    if fb > ft:
                        errors.append(f"Certified bound {fb:.6e} exceeds tolerance {ft:.6e}")
        return {"claim_id": cid, "passed": len(errors) == 0, "errors": errors}

    field_ptr = str(claim.get("field_path", ""))
    if not field_ptr:
        errors.append("Missing field_path")
        return {"claim_id": cid, "passed": False, "errors": errors}

    found, val = resolve_json_pointer(doc, field_ptr)
    if not found:
        errors.append(f"Missing field_path {field_ptr!r} in {rel_path}")
        return {"claim_id": cid, "passed": False, "errors": errors}

    thresh = claim.get("threshold")
    scale = float(claim.get("scale_factor", 1.0))

    if direction == "==":
        if isinstance(thresh, bool) or isinstance(val, bool):
            if bool(val) is not bool(thresh) or type(val) is not type(thresh):
                errors.append(f"Boolean/exact mismatch at {field_ptr}: got {val!r}, expected {thresh!r}")
        elif isinstance(thresh, (int, str)) and not isinstance(thresh, bool):
            if val != thresh:
                errors.append(f"Exact value mismatch at {field_ptr}: got {val!r}, expected {thresh!r}")
        else:
            if val != thresh:
                errors.append(f"Exact value mismatch at {field_ptr}: got {val!r}, expected {thresh!r}")
    else:
        try:
            f_val = float(val) * scale
            f_thr = float(thresh)
        except (TypeError, ValueError):
            errors.append(f"Non-numeric comparison at {field_ptr}: val={val!r}, threshold={thresh!r}")
            return {"claim_id": cid, "passed": False, "errors": errors}
        if not (math.isfinite(f_val) and math.isfinite(f_thr)):
            errors.append(f"Non-finite comparison at {field_ptr}: val={f_val}, threshold={f_thr}")
            return {"claim_id": cid, "passed": False, "errors": errors}

        if direction == "<=" and not (f_val <= f_thr):
            errors.append(f"Threshold failure at {field_ptr}: {f_val} > {f_thr}")
        elif direction == ">=" and not (f_val >= f_thr):
            errors.append(f"Threshold failure at {field_ptr}: {f_val} < {f_thr}")
        elif direction == "<" and not (f_val < f_thr):
            errors.append(f"Threshold failure at {field_ptr}: {f_val} >= {f_thr}")
        elif direction == ">" and not (f_val > f_thr):
            errors.append(f"Threshold failure at {field_ptr}: {f_val} <= {f_thr}")
        elif direction == "approx_eq":
            abs_tol = float(claim.get("abs_tol", 1e-4))
            if abs(f_val - f_thr) > abs_tol:
                errors.append(
                    f"Approx mismatch at {field_ptr}: got {f_val} (scaled), expected {f_thr} +- {abs_tol}"
                )

    return {"claim_id": cid, "passed": len(errors) == 0, "errors": errors}


def verify_claim_ledger(
    ledger: dict[str, Any],
    repo_root: Path,
    override_receipts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify every claim in `ledger['claims']` against receipts under `repo_root`."""
    claims = ledger.get("claims", [])
    if not isinstance(claims, list) or len(claims) == 0:
        return {"all_passed": False, "total_claims": 0, "failed_claims": ["<empty_claims_list>"], "details": []}

    cache: dict[str, dict[str, Any]] = {}
    if override_receipts:
        for k, v in override_receipts.items():
            cache[k] = v

    seen_ids: set[str] = set()
    claims_by_id: dict[str, dict[str, Any]] = {}
    results_by_id: dict[str, dict[str, Any]] = {}
    details: list[dict[str, Any]] = []
    failed: list[str] = []
    for cl in claims:
        cid = str(cl.get("claim_id", "<missing>"))
        if cid in seen_ids:
            details.append({"claim_id": cid, "passed": False, "errors": [f"Duplicate claim_id {cid!r}"]})
            failed.append(cid)
            continue
        seen_ids.add(cid)
        claims_by_id[cid] = cl
        res = verify_single_claim_entry(cl, cache, repo_root)
        results_by_id[cid] = res
        details.append(res)
        if not res["passed"]:
            failed.append(cid)

    # Cross-check `superseded_by_claim_id` links on `WITHDRAWN_ERRATA` entries:
    for cl, res in zip(claims, details):
        if str(cl.get("epistemic_class", "")) != "WITHDRAWN_ERRATA" or not cl.get("superseded_by_claim_id"):
            continue
        cid = str(cl.get("claim_id", "<missing>"))
        target_id = str(cl["superseded_by_claim_id"])
        target_rec = str(cl.get("superseded_by_receipt_relpath", ""))
        link_errs: list[str] = []
        if target_id not in claims_by_id:
            link_errs.append(f"Superseding claim {target_id!r} missing from ledger")
        else:
            t_cl = claims_by_id[target_id]
            if str(t_cl.get("epistemic_class", "")) == "WITHDRAWN_ERRATA":
                link_errs.append(f"Superseding claim {target_id!r} cannot itself be WITHDRAWN_ERRATA")
            if str(t_cl.get("receipt_relpath", "")) != target_rec:
                link_errs.append(
                    f"Superseding claim {target_id!r} points to {t_cl.get('receipt_relpath')!r}, expected {target_rec!r}"
                )
            if not results_by_id.get(target_id, {}).get("passed", False):
                link_errs.append(f"Superseding claim {target_id!r} failed verification")
        if link_errs:
            res["errors"].extend(link_errs)
            res["passed"] = False
            if cid not in failed:
                failed.append(cid)

    return {
        "all_passed": len(failed) == 0,
        "total_claims": len(claims),
        "passed_count": len(claims) - len(failed),
        "failed_count": len(failed),
        "failed_claims": failed,
        "details": details,
    }
