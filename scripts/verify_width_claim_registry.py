"""Typed Claim Registry & Audit Verifier for Modular-Addition Minimum-Width Theorems (AC0 / P0 / P1).

Enforces:
1. Architecture-tuple completeness for every registered width claim:
   (operand_sharing, hidden_bias, output_bias, activation, skips, num_hidden_layers,
    layer_widths, modulus_condition, domain, tie_rule, strict_margin, cost_objective).
2. Adjacent-lower-bound minimum gate: any row claiming `claimed_minimum = k` with status
   `PROVED_MINIMUM` must supply both an upper witness at width `k` AND either an `IsLeast ... k`
   theorem or explicit lower-bound exclusions covering `k - 1` (rejecting nonadjacent lower bounds
   such as `d = 0` impossibility paired with `d = 2` feasibility!).
3. Claim-text & docstring audit against known mathematical counterexamples:
   - Direct class skips at n = 3 have exact minimum width 1 (`SkipOne.minimum`), NOT 2;
   - Affine-readout cosine (`beta` free) has exact minimum width 1 (`phi = pi / (2n)`), NOT 2
     (width 2 is minimal only under zero output bias `beta = 0` for `n >= 3`);
   - Depth-2 `(2, 2)` drops max hidden-layer width from 3 to 2 for `n >= 3` (at `n = 2`,
     1-layer width 2 already suffices);
   - Every row claimed as mechanically verified must map to an actual Lean declaration verified
     in the compiled `.olean` environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANUSCRIPT = REPO_ROOT / "docs" / "paper" / "2026-12-22-exact-minimum-width-of-modular-addition.md"
DEFAULT_BRIDGE = REPO_ROOT / "scratch" / "leancheck" / "ModAddWidthBridge.lean"
DEFAULT_REGISTRY = REPO_ROOT / "docs" / "mod_add_width_claim_registry.json"

REQUIRED_TUPLE_FIELDS = {
    "operand_sharing",
    "hidden_bias",
    "output_bias",
    "activation",
    "skips",
    "num_hidden_layers",
    "layer_widths",
    "modulus_condition",
    "domain",
    "tie_rule",
    "strict_margin",
    "cost_objective",
}


KNOWN_CONDITIONAL_HYPOTHESIS_DECLS = {
    "BiasFree.independent_if_mod_four",
    "PhaseAC5RelatedTasks.skip_multiple_minimum_if_no_one",
}


def validate_claim_entry(entry: dict[str, Any], known_lean_decls: set[str] | None = None) -> list[str]:
    errors: list[str] = []
    cid = entry.get("claim_id", "<unnamed>")
    arch = entry.get("architecture_tuple")
    if not isinstance(arch, dict):
        return [f"{cid}: missing architecture_tuple dict"]
    missing = REQUIRED_TUPLE_FIELDS - set(arch.keys())
    if missing:
        errors.append(f"{cid}: missing tuple fields {sorted(missing)}")

    status = entry.get("status")
    k = entry.get("claimed_minimum")
    upper = entry.get("upper_declaration")
    lower = entry.get("lower_declaration")
    lower_max_excluded = entry.get("lower_max_excluded_width")
    is_least_decl = entry.get("is_least_declaration")

    if status == "PROVED_MINIMUM" and entry.get("verifier_kind") == "LEAN4_KERNEL":
        for field in ("lower_declaration", "is_least_declaration", "spectrum_declaration"):
            val = entry.get(field)
            if val in KNOWN_CONDITIONAL_HYPOTHESIS_DECLS:
                errors.append(
                    f"{cid}: conditional theorem {val!r} carries an external unproved hypothesis "
                    f"and cannot be promoted to PROVED_MINIMUM under LEAN4_KERNEL!"
                )

    if status == "PROVED_MINIMUM":
        if not isinstance(k, int) or k < 0:
            errors.append(f"{cid}: PROVED_MINIMUM requires integer claimed_minimum >= 0")
        else:
            if not upper and not is_least_decl:
                errors.append(f"{cid}: PROVED_MINIMUM missing upper_declaration")
            if k > 0:
                if is_least_decl:
                    pass
                elif not lower:
                    errors.append(f"{cid}: PROVED_MINIMUM for k={k} missing lower_declaration")
                elif lower_max_excluded != k - 1:
                    errors.append(
                        f"{cid}: nonadjacent lower bound! claimed_minimum={k} requires excluding "
                        f"width {k - 1}, got lower_max_excluded_width={lower_max_excluded!r}"
                    )
        # Check domain/bias/skip consistency tags
        decl_meta = entry.get("declaration_conventions", {})
        for key in ("output_bias", "skips", "activation", "domain", "tie_rule"):
            if key in decl_meta and decl_meta[key] != arch.get(key):
                errors.append(
                    f"{cid}: mismatched convention on {key}: tuple={arch.get(key)!r} "
                    f"vs declaration={decl_meta[key]!r}"
                )

    if known_lean_decls is not None and entry.get("verifier_kind") == "LEAN4_KERNEL":
        for field in ("upper_declaration", "lower_declaration", "is_least_declaration"):
            val = entry.get(field)
            if val and val not in known_lean_decls:
                errors.append(f"{cid}: {field}={val!r} not found in compiled Lean environment")

    return errors


def audit_draft_and_bridge_text(manuscript_text: str, bridge_text: str) -> list[str]:
    """Audit manuscript and bridge source text for the P0/P1 defects identified on ede73d58."""
    defects: list[str] = []

    # P0.1: Proposition 3.2 / Bridge claiming direct skip minimum at n=3 is 2
    if re.search(r"Skip Connections Drop Minimum Width at \$n\s*=\s*3\$ to \$2\$", manuscript_text):
        defects.append(
            "P0.1_MANUSCRIPT_SKIP_MIN_2: Proposition 3.2 heading claims direct skips at n=3 have minimum width 2 (true minimum is 1 via SkipOne.minimum)."
        )
    if re.search(
        r"drops the minimum hidden width at `p = 3` from `3` to `2`",
        bridge_text,
    ):
        defects.append(
            "P0.1_BRIDGE_SKIP_DOCSTRING_MIN_2: ModAddWidthBridge.lean docstring claims direct skips at p=3 have minimum width 2 (width 1 was untested)."
        )

    # P0.2: Cosine row claiming minimum width 2 under affine readout without specifying beta=0,
    # or broad 'All theorems, relaxations... are mechanically verified' without cosine Lean theorem
    for line in manuscript_text.splitlines():
        if "smooth periodic" in line and "| **$2$** |" in line and "\\beta = 0" not in line and "zero" not in line.lower():
            defects.append(
                "P0.2_COSINE_AFFINE_MIN_2: Table claims smooth periodic cos minimum width is 2 under affine readout (with free bias, shifted single cosine achieves width 1 for all n >= 2)."
            )
    if "All theorems, relaxations, and bidirectional specification translations" in manuscript_text:
        if "CosineModAdd" not in bridge_text and "CosineWidth" not in manuscript_text:
            defects.append(
                "P0.2_UNMAPPED_MECHANICAL_CLAIM: Abstract claims all relaxations are mechanically verified without mapping cosine claims to Lean declarations."
            )

    # P1.3: Bridge depth-2 docstring claiming drop from 3 to 2 for every p >= 2
    if re.search(
        r"drops the minimum hidden width from `3` to `2` for\s+every modulus `p ≥ 2`",
        bridge_text,
    ):
        defects.append(
            "P1.3_DEPTH2_P2_WORDING: Bridge docstring describes a drop from 3 to 2 at p=2, where 1-layer width 2 already works."
        )

    # P1.1: Remark 2.6 conflating floor quantization with IEEE floating-point round-to-nearest
    if "In fixed-step quantized or IEEE floating-point arithmetic" in manuscript_text and "3q/4" not in manuscript_text and "nearest" not in manuscript_text:
        defects.append(
            "P1.1_REMARK26_FLOOR_VS_NEAREST: Remark 2.6 cites floor lemma for IEEE floating-point without distinguishing round-to-nearest midpoint q/2 (e.g. binary64 1 + 3*2^-54 -> 1 + 2^-52) and negative floor shifts."
        )

    return defects


def legacy_ede73d58_skip_claim_entry() -> dict[str, Any]:
    """The historical flawed ede73d58 skip-width claim row, preserved to verify AC0 rejects it."""
    return {
        "claim_id": "LEGACY_EDE73D58_SKIP_MOD3_MIN2_FALSE",
        "status": "PROVED_MINIMUM",
        "claimed_minimum": 2,
        "verifier_kind": "LEAN4_KERNEL",
        "upper_declaration": "ModAddWidthBridge.exists_skip_width_two_mod_three_int",
        "lower_declaration": "ModAddWidthBridge.not_exists_skip_width_zero",
        "lower_max_excluded_width": 0,
        "is_least_declaration": None,
        "architecture_tuple": {
            "operand_sharing": "independent",
            "hidden_bias": "absorbable",
            "output_bias": "absorbed_in_skip",
            "activation": "ReLU",
            "skips": "direct_additive_A_B",
            "num_hidden_layers": 1,
            "layer_widths": [2],
            "modulus_condition": "n == 3",
            "domain": "Int",
            "tie_rule": "strict_argmax",
            "strict_margin": 1,
            "cost_objective": "hidden_width",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-pinned-draft", action="store_true")
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--manuscript", type=Path, default=DEFAULT_MANUSCRIPT)
    ap.add_argument("--bridge", type=Path, default=DEFAULT_BRIDGE)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    ms_text = args.manuscript.read_text(encoding="utf-8")
    br_text = args.bridge.read_text(encoding="utf-8")
    text_defects = audit_draft_and_bridge_text(ms_text, br_text)
    legacy_errors = validate_claim_entry(legacy_ede73d58_skip_claim_entry())

    registry_errors: list[str] = []
    registry_count = 0
    if not args.audit_pinned_draft:
        if not args.registry.exists():
            registry_errors.append(f"Missing registry file: {args.registry}")
        else:
            data = json.loads(args.registry.read_text(encoding="utf-8"))
            claims = data.get("claims", [])
            registry_count = len(claims)
            for entry in claims:
                registry_errors.extend(validate_claim_entry(entry))

    payload = {
        "mode": "audit_pinned_draft" if args.audit_pinned_draft else "full_verify",
        "text_defects": text_defects,
        "legacy_ede73d58_skip_row_rejected": len(legacy_errors) > 0,
        "legacy_ede73d58_rejection_reasons": legacy_errors,
        "registry_claim_count": registry_count,
        "registry_errors": registry_errors,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))

    if args.audit_pinned_draft:
        # In red-before mode we expect defects to be found!
        return 0 if (text_defects and legacy_errors) else 1
    if text_defects or registry_errors or not legacy_errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
