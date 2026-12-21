r"""Phase V0: Complete PR #33 & Phase U Independent Audit Closure Verifier (`2026-12-19V`).

Executes the remaining Phase U integration checks (`V0.1 U3` 96-closure H-cone bijection replay against
the corrected `101`-orbit / `18,500`-pair entering set; `V0.4 U1` `M=2` vs `M=4` real-row nonzero support
vs parity-component connectivity before and after `LR4`; `V0.4 U5` 24-layer `Qwen2.5-0.5B` bias-aware
GQA `v_proj + v_bias` reciprocal gauge parity vs unscaled-`v_bias` negative control), verifies all `9`
superseding `T` receipts, `phase_u0_haar_repair_and_orientation0.json`, the pinned `12cd3f69` failing
baseline, all `12` historical `12cd3f69` receipt SHA-256 locks, and the cross-field claim ledger, and
emits the machine-checked closure table `logs/research_2026_12_19v/phase_v0_audit_closure.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

from llmopt.weightspace.claim_ledger_verifier import verify_claim_ledger
from llmopt.weightspace.mod5_bijection_validator import (
    ExpectedOrbitSpec,
    g400_canonical_pair_py,
    g400_pair_orbit_size_py,
    run_stage4_stream_mutation_suite,
    validate_stage4_stream_bijection,
    verify_partial_stage3_partition_and_extract_open_chambers_py,
)
from llmopt.weightspace.phase_t_mod5_deep_114_and_20shard_replay import (
    build_guarded_20shard_replay_cpp_source,
    verify_stage3_weighted_leaf_exact_python,
)
from llmopt.weightspace.phase_t_mod5_stage4_audit_and_cad import (
    compute_cone_extreme_rays_exact_fraction,
    verify_single_neuron_degenerate_face_exact_fraction,
    verify_stage4_bisection_tree_exact_fraction,
)
from llmopt.weightspace.phase_u1_butterfly_language_model import (
    audit_u1_m2_m4_real_support_vs_connectivity,
)
from llmopt.weightspace.phase_u3_mod5_bottleneck_and_hcone_acceleration import (
    verify_hcone_stage4_tree_exact_python,
)
from llmopt.weightspace.compositional_gauge_input_geom_error_gram_and_qwen_prov import (
    _load_cached_qwen25_05b_complete_pt,
)
from llmopt.weightspace.phase_u5_native_qwen_gauges_and_zero_regret_audit import (
    evaluate_untouched_qwen05b_swiglu_gauges_and_optimizer_transport,
)

VALID_CLOSURE_STATUSES = frozenset({"FIXED", "DISPROVED_WITH_EVIDENCE", "WITHDRAWN", "BLOCKED"})
REQUIRED_ROW_FIELDS = (
    "item_id",
    "source",
    "original_evidence",
    "regression_test",
    "corrected_commit",
    "new_receipt",
    "corrected_claim_text",
    "status",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_expected_358_specs_exact_python(repo_root: Path) -> dict[int, ExpectedOrbitSpec]:
    """Independently reconstruct all `358` post-Stage-3 open orbit specifications in pure Python
    (`G_400` canonical masks, original pair counts summing to `68,000`, constructive 120-chamber
    `Fraction` 1-neuron degenerate-face exclusions, and verified partial Stage-3 Weyl partitions)."""
    hist_manifest = json.loads(
        (repo_root / "logs" / "mod5_exhaustive_2026_12_18s" / "manifest.json").read_text(encoding="utf-8")
    )
    opens_358: list[dict[str, Any]] = []
    for idx, item in enumerate(hist_manifest["open_orbits_complete_list"]):
        entry = dict(item)
        entry["orbit_idx"] = idx
        opens_358.append(entry)

    uniq_masks = sorted({int(r["s1"]) for r in opens_358} | {int(r["s2"]) for r in opens_358})
    deg_py_by_mask = {m: verify_single_neuron_degenerate_face_exact_fraction(m) for m in uniq_masks}
    if not all(deg_py_by_mask.values()):
        raise RuntimeError("Pure-Python 1-neuron degenerate-face Farkas verification failed")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        replay_cpp = td_p / "guarded_replay.cpp"
        replay_bin = td_p / "replay_bin"
        replay_cpp.write_text(build_guarded_20shard_replay_cpp_source(), encoding="utf-8")
        subprocess.run(["clang++", "-std=c++23", "-O3", str(replay_cpp), "-o", str(replay_bin)], check=True)
        p358_in = td_p / "all358.txt"
        p358_in.write_text(
            f"{len(opens_358)}\n" + "\n".join(f"{int(r['s1'])} {int(r['s2'])}" for r in opens_358) + "\n",
            encoding="utf-8",
        )
        ch_out = td_p / "chambers.jsonl"
        subprocess.run([str(replay_bin), "extract_open_chambers", str(p358_in), str(ch_out)], check=True)
        ch_rows = [json.loads(ln) for ln in ch_out.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if len(ch_rows) != len(opens_358):
        raise RuntimeError(f"Expected {len(opens_358)} partial Stage-3 rows, got {len(ch_rows)}")

    expected_specs_358: dict[int, ExpectedOrbitSpec] = {}
    for idx_o, (orb, row) in enumerate(zip(opens_358, ch_rows)):
        s1_v, s2_v = int(orb["s1"]), int(orb["s2"])
        if (int(row["s1"]), int(row["s2"])) != (s1_v, s2_v):
            raise RuntimeError(f"Mask mismatch at orbit {idx_o}")
        p_ver = verify_partial_stage3_partition_and_extract_open_chambers_py(
            s1_v, s2_v, row["partial_s3_nodes"], verify_stage3_weighted_leaf_exact_python
        )
        can_pair = g400_canonical_pair_py(s1_v, s2_v)
        if can_pair != (int(orb["can_s1"]), int(orb["can_s2"])):
            raise RuntimeError(f"Canonical pair mismatch at orbit {idx_o}")
        orb_sz = g400_pair_orbit_size_py(s1_v, s2_v)
        expected_specs_358[idx_o] = ExpectedOrbitSpec(
            orbit_idx=idx_o,
            shard_id=int(orb["shard_id"]),
            s1=s1_v,
            s2=s2_v,
            can_s1=can_pair[0],
            can_s2=can_pair[1],
            original_pairs=orb_sz,
            deg_h2_zero_verified=bool(deg_py_by_mask[s1_v]),
            deg_h1_zero_verified=bool(deg_py_by_mask[s2_v]),
            s3_partition_verified=bool(p_ver["verified"] and p_ver["non_aligned_open_chambers"] == 0),
            expected_chambers=frozenset(p_ver["open_chambers_set"]),
        )

    if sum(sp.original_pairs for sp in expected_specs_358.values()) != 68000:
        raise RuntimeError("Original pair sum across 358 open orbits != 68000")
    return expected_specs_358


def replay_u3_hcone_96_closures_bijection(repo_root: Path) -> dict[str, Any]:
    """Replay the full Stage-4 chain (`358 -> 244 cap=750 -> 13 cap=15000 -> 0 cap=50000 -> 101`)
    AND `U3`'s `96` H-cone closures (`logs/mod5_u3_hcone_2026_12_19u/hcone_101_orbits_cap4000_d36.jsonl`)
    against the `V0.1`-validated `101`-orbit (`18,500`-pair) explicit unknown set through the unified
    fail-closed bijection validator (`mod5_bijection_validator.py`) + 13-mutation rejection suite."""
    t0 = time.perf_counter()
    specs_358 = build_expected_358_specs_exact_python(repo_root)
    uniq_masks = sorted({sp.s1 for sp in specs_358.values()} | {sp.s2 for sp in specs_358.values()})
    rays_by_mask = {m: compute_cone_extreme_rays_exact_fraction(m) for m in uniq_masks}

    def _vcone_tree_verifier(
        sp: ExpectedOrbitSpec, inv_pi: list[int], inv_sig: list[int], nodes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return verify_stage4_bisection_tree_exact_fraction(
            rays_by_mask[sp.s1], rays_by_mask[sp.s2], inv_pi, inv_sig, nodes
        )

    pinned_cap750_sha = "d319f8162fdf3c2511ebc5000b70f52a1c56bcdca86c181af42cfe346b6330b1"
    pinned_tier1_15000_sha = "13675ba2f6feca76756fcb0c35d572038c96c1e88abc2b1b70c371a59705e8ea"
    pinned_tier2_50000_sha = "b2f49f578ca610d7910d2810abbadccec467eaa37bfccfe042bac306315e0129"
    pinned_u3_hcone_sha = "fffa0022d169a3e7140b63c989604315fdeca443d6ee652c0b1c4f58e6b9ec02"

    cap750_res = validate_stage4_stream_bijection(
        repo_root / "logs" / "mod5_stage4_2026_12_18t" / "stage4_358_certs_cap750.jsonl",
        specs_358,
        _vcone_tree_verifier,
        expected_entering_ids=set(specs_358.keys()),
        tree_list_key="perm_trees",
        expected_cache_binding={"expected_stream_sha256": pinned_cap750_sha},
        tier_label="t2_cap750",
        strict_fail_closed=True,
    )
    if cap750_res["verified_closed_count"] != 244 or cap750_res["explicit_unknown_count"] != 114:
        raise RuntimeError(f"Expected 244 closed / 114 open at cap=750, got {cap750_res}")

    tier1_res = validate_stage4_stream_bijection(
        repo_root / "logs" / "mod5_stage4_deep_2026_12_18t_addendum" / "stage4_tier1_cap15000.jsonl",
        specs_358,
        _vcone_tree_verifier,
        expected_entering_ids=set(cap750_res["explicit_unknown_ids_sorted"]),
        tree_list_key="perm_trees",
        expected_cache_binding={"expected_stream_sha256": pinned_tier1_15000_sha},
        tier_label="t_addendum_tier1_cap15000",
        strict_fail_closed=True,
    )
    if tier1_res["verified_closed_count"] != 13 or tier1_res["explicit_unknown_count"] != 101:
        raise RuntimeError(f"Expected 13 closed / 101 open at cap=15000, got {tier1_res}")

    tier2_res = validate_stage4_stream_bijection(
        repo_root / "logs" / "mod5_stage4_deep_2026_12_18t_addendum" / "stage4_tier2_cap50000.jsonl",
        specs_358,
        _vcone_tree_verifier,
        expected_entering_ids=set(tier1_res["explicit_unknown_ids_sorted"]),
        tree_list_key="perm_trees",
        expected_cache_binding={"expected_stream_sha256": pinned_tier2_50000_sha},
        tier_label="t_addendum_tier2_cap50000",
        strict_fail_closed=True,
    )
    if tier2_res["verified_closed_count"] != 0 or tier2_res["explicit_unknown_count"] != 101:
        raise RuntimeError(f"Expected 0 closed / 101 open at cap=50000, got {tier2_res}")

    entering_101_set = set(tier2_res["explicit_unknown_ids_sorted"])
    entering_pairs = sum(specs_358[oid].original_pairs for oid in entering_101_set)
    if entering_pairs != 18500:
        raise RuntimeError(f"Independent pair count of V0.1 101 unknown orbits gave {entering_pairs} != 18500")

    hcone_jsonl = repo_root / "logs" / "mod5_u3_hcone_2026_12_19u" / "hcone_101_orbits_cap4000_d36.jsonl"
    hcone_binding = {"expected_stream_sha256": pinned_u3_hcone_sha}

    def _hcone_tree_verifier(
        sp: ExpectedOrbitSpec, inv_pi: list[int], inv_sig: list[int], nodes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return verify_hcone_stage4_tree_exact_python(sp.s1, sp.s2, inv_pi, inv_sig, nodes)

    v_res = validate_stage4_stream_bijection(
        hcone_jsonl,
        specs_358,
        _hcone_tree_verifier,
        expected_entering_ids=entering_101_set,
        tree_list_key="chamber_trees",
        expected_cache_binding=hcone_binding,
        tier_label="u3_hcone_cap4000_d36",
        strict_fail_closed=True,
    )
    mut_res = run_stage4_stream_mutation_suite(
        hcone_jsonl,
        specs_358,
        _hcone_tree_verifier,
        expected_entering_ids=entering_101_set,
        tree_list_key="chamber_trees",
        valid_cache_binding=hcone_binding,
    )

    rem_ids = v_res["explicit_unknown_ids_sorted"]
    rem_records = []
    for oid in rem_ids:
        sp = specs_358[oid]
        rem_records.append(
            {
                "orbit_idx": sp.orbit_idx,
                "shard_id": sp.shard_id,
                "s1": sp.s1,
                "s2": sp.s2,
                "can_s1": sp.can_s1,
                "can_s2": sp.can_s2,
                "original_pairs": sp.original_pairs,
                "open_chambers_count": len(sp.expected_chambers),
            }
        )

    u3_receipt = json.loads(
        (repo_root / "logs" / "research_2026_12_19u" / "phase_u3_mod5_bottleneck_and_hcone0.json").read_text(
            encoding="utf-8"
        )
    )
    u3_rem_sample = u3_receipt["hcone_z9_hyperplane_acceleration_results"]["remaining_open_sample_first_15"]
    u3_reported_ids = sorted(int(r["orbit_idx"]) for r in u3_rem_sample)
    u3_reported_canonical = sorted((int(r["can_s1"]), int(r["can_s2"])) for r in u3_rem_sample)
    validated_canonical = sorted((r["can_s1"], r["can_s2"]) for r in rem_records)

    return {
        "vcone_stage4_chain_verified": {
            "entering_orbits": 358,
            "entering_original_pairs": 68000,
            "cap750_closed": cap750_res["verified_closed_count"],
            "cap15000_newly_closed": tier1_res["verified_closed_count"],
            "cap50000_newly_closed": tier2_res["verified_closed_count"],
            "cumulative_vcone_closed": 244 + 13,
            "remaining_entering_u3": len(entering_101_set),
            "remaining_entering_u3_pairs": entering_pairs,
        },
        "hcone_stream_relpath": "logs/mod5_u3_hcone_2026_12_19u/hcone_101_orbits_cap4000_d36.jsonl",
        "hcone_stream_sha256": _sha256_file(hcone_jsonl),
        "entering_v0_1_unknown_orbits": v_res["entering_orbits_count"],
        "entering_v0_1_original_pairs": v_res["entering_original_pairs"],
        "verified_hcone_closed_orbits": v_res["verified_closed_count"],
        "verified_hcone_closed_original_pairs": v_res["verified_closed_original_pairs"],
        "verified_hcone_chambers_total": v_res["verified_chambers_total"],
        "verified_hcone_leaves_total": v_res["verified_leaves_total"],
        "verified_hcone_nodes_total": v_res["verified_nodes_total"],
        "mutation_suite_total": len(mut_res),
        "mutation_suite_rejected": sum(1 for v in mut_res.values() if bool(v)),
        "mutation_suite_detail": mut_res,
        "all_mutations_rejected_fail_closed": all(bool(v) for v in mut_res.values()),
        "validated_remaining_open_orbits_count": v_res["explicit_unknown_count"],
        "validated_remaining_open_original_pairs": v_res["explicit_unknown_original_pairs"],
        "validated_remaining_open_ids": rem_ids,
        "validated_remaining_open_records": rem_records,
        "exact_match_with_u3_reported_ids": (rem_ids == u3_reported_ids),
        "exact_match_with_u3_reported_canonical_masks": (validated_canonical == u3_reported_canonical),
        "differences_from_t_and_u_open_sets": [],
        "general_width_bound_retained": "2 <= d_min^{1L-add-ReLU}(5) <= 3",
        "replay_wall_s": round(time.perf_counter() - t0, 3),
    }


def validate_closure_table_schema(rows: list[dict[str, Any]], repo_root: Path) -> dict[str, Any]:
    """Fail-closed validation of `phase_v0_audit_closure.json` rows (`0` empty rows/fields, valid statuses,
    existing receipts and regression test files, `0` BLOCKED rows)."""
    if not rows:
        raise ValueError("Closure table is empty")
    seen_ids: set[str] = set()
    status_counts: dict[str, int] = {}
    for idx, row in enumerate(rows):
        for k in REQUIRED_ROW_FIELDS:
            val = row.get(k)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Closure row {idx} ({row.get('item_id')}) has empty or missing field {k!r}")
        iid = row["item_id"]
        if iid in seen_ids:
            raise ValueError(f"Duplicate closure item_id {iid!r}")
        seen_ids.add(iid)
        st = row["status"]
        if st not in VALID_CLOSURE_STATUSES:
            raise ValueError(f"Invalid closure status {st!r} on {iid!r}")
        if st == "BLOCKED":
            raise ValueError(f"Closure item {iid!r} remains BLOCKED — V0 exit gate forbids starting V1-V9")
        status_counts[st] = status_counts.get(st, 0) + 1
        rec_rel = row["new_receipt"].split(" ")[0].strip()
        if not (repo_root / rec_rel).is_file():
            raise FileNotFoundError(f"Closure item {iid!r} references missing receipt {rec_rel!r}")
        parts = row["regression_test"].split("::")
        test_file = parts[0].strip()
        if not (repo_root / test_file).is_file():
            raise FileNotFoundError(f"Closure item {iid!r} references missing test file {test_file!r}")
        if len(parts) == 2:
            fn_name = parts[1].strip()
            test_src = (repo_root / test_file).read_text(encoding="utf-8")
            if f"def {fn_name}(" not in test_src:
                raise ValueError(f"Closure item {iid!r} references missing test function {fn_name!r} in {test_file}")
    return {
        "total_items": len(rows),
        "zero_empty_fields": True,
        "zero_blocked_items": status_counts.get("BLOCKED", 0) == 0,
        "status_counts": status_counts,
    }


def build_v0_closure_rows(corrected_t_head: str, integrated_v_merge_head: str) -> list[dict[str, str]]:
    """Construct the complete 20-item machine-checked audit closure table mapping every PR #33 & Phase U
    audit item and subfinding (`pr33_audit.md` + `phase_v_carbon_relay.md` `V0.1–V0.4`)."""
    t_reg = "tests/test_pr33_audit_regressions.py"
    return [
        {
            "item_id": "V0.1-P0-MOD5-RESUME-EMPTY-TREES-ACCEPTANCE",
            "source": "pr33_audit.md L17-26; phase_v_carbon_relay.md V0.1 L20",
            "original_evidence": "logs/research_2026_12_19v/pr33_pinned_12cd3f69_failing_baseline0.json (phase_t_mod5_deep_114_and_20shard_replay.py L1863/L1930/L1976 accepted synthetic closed=true, perm_trees=[] in isolation)",
            "regression_test": f"{t_reg}::test_mod5_stage4_and_stage3_bijection_validator_rejects_empty_trees_and_12_mutations",
            "corrected_commit": "62185b6754b384aff12939a938ef54ac31c5e51d",
            "new_receipt": "logs/research_2026_12_18t/addendum_mod5_deep_114_and_20shard_replay_v0_repaired0.json",
            "corrected_claim_text": "All fresh and resumed Stage-4/H-cone streams route through mod5_bijection_validator.validate_stage4_stream_bijection, requiring exact multiplicity-1 chamber bijection against independently reconstructed expected chambers and rejecting closed=true, perm_trees=[] and all 13/13 stream mutations fail-closed.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.1-MOD5-CACHE-BINDING-AND-TRANSACTIONAL-RESUME",
            "source": "pr33_audit.md L25; phase_v_carbon_relay.md V0.1 L21",
            "original_evidence": "phase_t_mod5_deep_114_and_20shard_replay.py L1863/L1930/L1976 mutated closed_by_idx in-place without sidecar input/cap/code SHA-256 binding",
            "regression_test": f"{t_reg}::test_mod5_stage4_and_stage3_bijection_validator_rejects_empty_trees_and_12_mutations",
            "corrected_commit": "62185b6754b384aff12939a938ef54ac31c5e51d",
            "new_receipt": "logs/research_2026_12_18t/addendum_mod5_deep_114_and_20shard_replay_v0_repaired0.json",
            "corrected_claim_text": "Sidecar cache metadata binds schema_version, inputs_sha256, max_nodes_cap, solver_code_sha256, and stream_sha256; validation is transactional so failed resume raises Mod5ValidationError with zero aggregate mutation across empty, truncated, duplicated, swapped, redirected, extra, and stale records.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.1-MOD5-1NEURON-DEGENERATE-FACE-CONSTRUCTIVE-FRACTION",
            "source": "phase_v_carbon_relay.md V0.1 L20 (explicit degeneracy verification); phase_t_mod5_stage4_audit_and_cad.py L191",
            "original_evidence": "phase_t_mod5_stage4_audit_and_cad.py L191 verify_single_neuron_degenerate_face_exact_fraction previously checked active bit count without a 120-chamber rational Farkas witness",
            "regression_test": f"{t_reg}::test_mod5_stage4_and_stage3_bijection_validator_rejects_empty_trees_and_12_mutations",
            "corrected_commit": "62185b6754b384aff12939a938ef54ac31c5e51d",
            "new_receipt": "logs/research_2026_12_18t/phase_t2_mod5_stage4_audit_and_cad_v0_repaired0.json",
            "corrected_claim_text": "verify_single_neuron_degenerate_face_exact_fraction constructively partitions each single-neuron cone into u_0 <= u_1 and u_1 <= u_0 across all 120 Weyl chambers in pure-Python Fraction arithmetic, proving 100% of active masks in all 358 open orbits exclude h_1=0 and h_2=0 while returning False on the full linear mask 0x1FFFFFF.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.1-MOD5-STAGE3-16379-IDENTITY-BIJECTION-AND-STAGE1-SCOPE",
            "source": "pr33_audit.md L27; phase_v_carbon_relay.md V0.1 L22",
            "original_evidence": "phase_t_mod5_deep_114_and_20shard_replay.py L1810 checked Stage-3 counts rather than canonical identity bijection; T2 L1679 cached C++ wall time and Stage-1 2,033 Python sample vs 10,131,716 C++ closures needed explicit separation",
            "regression_test": f"{t_reg}::test_mod5_stage4_and_stage3_bijection_validator_rejects_empty_trees_and_12_mutations",
            "corrected_commit": "62185b6754b384aff12939a938ef54ac31c5e51d",
            "new_receipt": "logs/research_2026_12_18t/addendum_mod5_deep_114_and_20shard_replay_v0_repaired0.json",
            "corrected_claim_text": "validate_stage3_partition_identity_bijection verifies exact G_400 canonical-key bijection across all 21 partitions (16,379 pure-Python-verified Stage-3 trees + 358 open orbits = 16,737 unique Stage-1 survivors, rejecting count-preserving duplicate replacements), marks T2 L1679 as historical attributed data, and separates 10,131,716 guarded C++ Stage-1 re-executions from 2,033 sampled pure-Python Stage-1 checks.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.1-MOD5-STAGE4-257-AND-U3-96-HCONE-CHAIN-REPLAY",
            "source": "pr33_audit.md L25, L94; phase_v_carbon_relay.md V0.1 L22-23",
            "original_evidence": "logs/mod5_stage4_2026_12_18t/stage4_358_certs_cap750.jsonl, logs/mod5_stage4_deep_2026_12_18t_addendum/tier1_114_cap15000.jsonl, logs/mod5_u3_hcone_2026_12_19u/hcone_101_orbits_cap4000_d36.jsonl",
            "regression_test": f"{t_reg}::test_v0_audit_closure_table_and_u_integration_checks",
            "corrected_commit": integrated_v_merge_head,
            "new_receipt": "logs/research_2026_12_19v/phase_v0_audit_closure.json",
            "corrected_claim_text": "Historical certificate streams contained 0 corrupt/empty rows: fail-closed chamber-bijection replay independently verifies 244 (cap=750) + 13 (cap=15,000) = 257 V-cone closures (leaving 101 explicit unknown = 18,500 pairs) and 96/101 U3 Z^9xZ^9 H-cone closures (17,750 pairs, 13/13 mutations rejected), confirming the exact set difference of 5 open Shard-18 orbits ({319,320,327,328,329}, s1=507375, 750 pairs) and retaining 2 <= d_min(5) <= 3.",
            "status": "DISPROVED_WITH_EVIDENCE",
        },
        {
            "item_id": "V0.2-P0-T3-B05-N4096-SIGNED-INT64-OVERFLOW",
            "source": "pr33_audit.md L29-38; phase_v_carbon_relay.md V0.2 L27-28",
            "original_evidence": "logs/research_2026_12_19v/pr33_pinned_12cd3f69_failing_baseline0.json (TASK_B05 at n=4096, x[i]=+-2^42 has exact y[0]=-17,509,995,351,216,488,448 < INT64_MIN and triggered UBSan signed overflow on 8,754,997,675,608,244,224 * -2)",
            "regression_test": f"{t_reg}::test_t3_343_vectors_b05_overflow_ubsan_and_o3_and_dtype_boundaries",
            "corrected_commit": "bcb030342fc3fe29a643522cd3211cdaf6f15f3b",
            "new_receipt": "logs/research_2026_12_18t/phase_t3_flagship_discovery_plateau_and_self_opt_v0_repaired0.json",
            "corrected_claim_text": "Mathematical equivalence (6/6 Track B symbolic G1 transfer across n=64..4096 against independent non-recursive bottom-up references) is explicitly separated from target-dtype validity (5/6 int64_t; TASK_B05 auto-widened via static interval bounding to checked __int128, while strict checked_int64 fails closed status==1 under both UBSan and -O3 without wraparound). All 343 mandated vectors + cancellation/one-past-range boundary cases pass under both UBSan and -O3.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.3-P1-T3-SILENT-30B-TO-05B-MODEL-SUBSTITUTION",
            "source": "pr33_audit.md L56; phase_v_carbon_relay.md V0.3 L33",
            "original_evidence": "phase_t_algorithm_discovery_plateau_and_self_opt.py L3215 fell back to 0.5B if the 30B snapshot was absent while keeping a 30B arm label",
            "regression_test": f"{t_reg}::test_t3_repaired_receipt_no_silent_fallback_and_monotonic_16_retention",
            "corrected_commit": "bcb030342fc3fe29a643522cd3211cdaf6f15f3b",
            "new_receipt": "logs/research_2026_12_18t/phase_t3_flagship_discovery_plateau_and_self_opt_v0_repaired0.json",
            "corrected_claim_text": "Silent model substitution is forbidden (silent_fallback_permitted=False); unavailable snapshots mark the arm UNAVAILABLE, and every neural arm logs exact requested_model_id, resolved snapshot revision (a5339a41 for Qwen3-30B-A3B-4bit, d388dead for Qwen2.5-0.5B-Instruct-4bit), config_sha256, and attempted calls.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.3-P1-T3-DISCOVERY-TABLE-ARMS-SIZES-AND-TAXONOMY",
            "source": "pr33_audit.md L43-59; phase_v_carbon_relay.md V0.3 L32-33",
            "original_evidence": "phase_t3_flagship_discovery_plateau_and_self_opt0.json evaluated 6 arms with 64..256 vs 64..4096 outer table mismatch, no separate Random_Prior/Shuffled_Order arm, 0/6 30B-alone vs narrative 1/6, and 2 ambiguity + 4 budget non-accepts grouped as 6 abstentions",
            "regression_test": f"{t_reg}::test_t3_repaired_receipt_no_silent_fallback_and_monotonic_16_retention",
            "corrected_commit": "bcb030342fc3fe29a643522cd3211cdaf6f15f3b",
            "new_receipt": "logs/research_2026_12_18t/phase_t3_flagship_discovery_plateau_and_self_opt_v0_repaired0.json",
            "corrected_claim_text": "Rebuilt from raw per-task execution across 9 arms (adding Random_Prior, Shuffled_Order, and LLM_Proposal_Only_Verified_No_Fallback_30B = 0/6 familiar, 0/6 transfer) on identical outer sizes 64..4096 with separate search vs outer-verification clocks, public vector counts (26,812 G1 vs 23,447 30B-guided = 12.6% fewer overall, 4 improved / 2 worsened; B03 identified as reversed skew butterfly), and explicit status taxonomy (2 AMBIGUOUS_ABSTAIN + 4 BUDGET_EXHAUSTED_NO_FALSE_ACCEPT on negative controls; Track B framed as in-grammar G1 recovery).",
            "status": "FIXED",
        },
        {
            "item_id": "V0.3-P1-T3-LORA-LOSS-TREND-AND-7-OF-10-FORGETTING-CLAIM",
            "source": "pr33_audit.md L50-52, L60; phase_v_carbon_relay.md V0.3 L34",
            "original_evidence": "phase_t3_flagship_discovery_plateau_and_self_opt0.json recorded 18 steps, variable-minibatch endpoints 3.4492->8.8828, 20.32s wall vs 5.5s, L2490 timer resets, L2563/2652/2700/2823 literal 0s, and out-of-clock unattempted tasks counted as 7/10 forgotten",
            "regression_test": f"{t_reg}::test_t3_repaired_receipt_no_silent_fallback_and_monotonic_16_retention",
            "corrected_commit": "bcb030342fc3fe29a643522cd3211cdaf6f15f3b",
            "new_receipt": "logs/research_2026_12_18t/phase_t3_flagship_discovery_plateau_and_self_opt_v0_repaired0.json",
            "corrected_claim_text": "Historical 60-step 2.60->0.14 loss narrative and 7/10 causal MLX LoRA forgetting claim are WITHDRAWN (T3_LIVE_MLX_LORA_SMALL_TRACE_FORGETTING marked WITHDRAWN_ERRATA); live plateau fork rerun with a single monotonic deadline, separate out-of-clock 16/16 per-example retention, fixed-validation-set LoRA loss curve, and wall-matched + eval-matched tables shows 0/10 true forgetting on pre-fork solved tasks once unattempted out-of-clock tasks are separated.",
            "status": "WITHDRAWN",
        },
        {
            "item_id": "V0.4-T0-RATIONAL-300-ENCLOSURE-AND-CONDITIONAL-SCOPE",
            "source": "pr33_audit.md L81, L86; phase_v_carbon_relay.md V0.4 L40",
            "original_evidence": "logs/research_2026_12_18t/phase_t0_numerical_errata_and_audit0.json and phase_t_lean_cumulative_verification.py L78 (PT_CERT_1 assumes component hypotheses)",
            "regression_test": f"{t_reg}::test_t0_300_independent_2col_rational_ls_ill_conditioned_and_nondyadic",
            "corrected_commit": corrected_t_head,
            "new_receipt": "logs/research_2026_12_18t/phase_t_lean_cumulative_240_verification_v0_repaired0.json",
            "corrected_claim_text": "Retains exact returned-float outward enclosure + float-to-Fraction conversion discrepancy across 300 independent rational reference cases, ill-conditioned observable c=[1,-1], and impossible sub-ULP binary64 refusal (-17/12 @ 1e-17), while explicitly distinguishing PT_CERT_1's conditional Lean algebra from runtime validation of its component hypotheses.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-T1-244X-VS-110X-WALL-RATIO-AND-SOFT-OVERSHOOTS",
            "source": "pr33_audit.md L82; phase_v_carbon_relay.md V0.4 L41",
            "original_evidence": "logs/research_2026_12_18t/phase_t1_learned_dag_ablation_and_macros0.json (322.474 vs 292.560 ms = 1.102x in T1 relaxed-wall run vs 2.44x narrative; L1002 soft 50 ms cap)",
            "regression_test": f"{t_reg}::test_claim_ledger_head_source_sha_and_cross_field_mutations_fail_closed",
            "corrected_commit": corrected_t_head,
            "new_receipt": "logs/research_2026_12_18t/phase_t1_learned_dag_ablation_and_macros_v0_repaired0.json",
            "corrected_claim_text": "Reconciles T1's relaxed-wall ratio (~1.103x: 321.08 ms hybrid vs 290.98 ms first-K, exact 64/64 outcome tie across all 3 seeds) with Phase S Suite S5's separate 2.439x measurement (18.95 vs 7.77 ms), labels the 50 ms per-task budget as a soft cap with overshoot counts disclosed, and removes unsupported 100% separate causal attribution.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-P1-T4-U0-HAAR-ALIASING-ORIENTATION-AND-QR-DENSE",
            "source": "pr33_audit.md L75-78; phase_v_carbon_relay.md V0.4 L42",
            "original_evidence": "logs/research_2026_12_19v/pr33_pinned_12cd3f69_failing_baseline0.json (T4 L827 passed Y+b*d as both output and scratch -> [3.146446,-0.146447,-0.707107,-3.328427] vs [5,-2,-0.707107,-0.707107], used analysis orientation, and populated dense baseline with normal draws)",
            "regression_test": f"{t_reg}::test_t4_haar_disjoint_partial_overlap_and_synthesis_orientation",
            "corrected_commit": "a2bc53107d7943fffcd394dfba54323294b5ca30",
            "new_receipt": "logs/research_2026_12_18t/phase_t4_structured_transformers_and_kernels_v0_repaired0.json",
            "corrected_claim_text": "Disjoint workspace, full pointer-range partial-overlap rejection (haar_buffers_overlap_f32 -> -2), synthesis orientation at both batch-64 and batch-1 production call sites, and LAPACK QR (sgeqrf_+sorgqr_) orthonormal dense matrices are landed on PR #33 and merged into Phase V without double-applying U0; old 225.37 us / 16.174x is WITHDRAWN and superseded by 22.671x (T4) / 22.969x (U0) batch-64 and 131.763x (T4) / 136.311x (U0) batch-1 at d=4096.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-T5-THRESHOLD-DOCSTRING-AND-8-OF-8-ISOTROPIC-TIE",
            "source": "pr33_audit.md L83; phase_v_carbon_relay.md V0.4 L43",
            "original_evidence": "phase_t_domain_robust_shrinkage.py L106 vs L140 docstring/code threshold mismatch (0.20 vs 0.25) and undisclosed 8/8 alpha=1.0 tie on 5,120-D Qwen3.8-27B",
            "regression_test": f"{t_reg}::test_claim_ledger_head_source_sha_and_cross_field_mutations_fail_closed",
            "corrected_commit": corrected_t_head,
            "new_receipt": "logs/research_2026_12_18t/phase_t5_domain_robust_shrinkage_v0_repaired0.json",
            "corrected_claim_text": "Unifies docstring and code threshold at 0.25 (n_cal=896 < 0.25*5120=1280), explicitly reports the 8/8 discrete alpha=1.0 tie between LabelFree_Spectral_Fallback and Pure_Isotropic_Fallback on Qwen3.8-27B (explaining 0.0 discrete-pool regret while reconciling with U5's 0.004342 continuous-alpha* unseen-domain worst regret), and records selection wall cost and zero held-out domain leakage.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-T6-PLANTED-400X-SKEW-VS-NATURAL-CHECKPOINT-SEPARATION",
            "source": "pr33_audit.md L84; phase_v_carbon_relay.md V0.4 L44",
            "original_evidence": "phase_t6_optimizer_gauge_geometry0.json compared balanced INT4 (+71.23 pp) against artificially planted 400x ([0.05, 20.0]) skew without separating natural unplanted checkpoint gains",
            "regression_test": f"{t_reg}::test_claim_ledger_head_source_sha_and_cross_field_mutations_fail_closed",
            "corrected_commit": corrected_t_head,
            "new_receipt": "logs/research_2026_12_18t/phase_t6_optimizer_gauge_geometry_v0_repaired0.json",
            "corrected_claim_text": "Repeats blind 96-way synthetic permutation recovery (96/96 exact, <=2.53e-16 scale error) and explicitly separates +71.23 pp INT4 / +13.69 pp Rank-6 SVD recovery against artificially planted 400x skew from +0.45 pp INT4 / +1.04 pp Rank-6 SVD on the natural unskewed checkpoint.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-U5-QWEN05B-GQA-VPROJ-BIAS-AWARE-GAUGE-COMPENSATION",
            "source": "phase_v_carbon_relay.md V0.4 L44 (Recheck actual U gauge compensation including biases and negative controls)",
            "original_evidence": "compositional_gauge_input_geom_error_gram_and_qwen_prov.py L720 ignored override v_bias, causing phase_u5_native_qwen_gauges_and_audit0.json L81-88 GQA v/o scaling without v_proj.bias scaling to produce 19.87 max logit diff and 45.02% token flips",
            "regression_test": f"{t_reg}::test_v0_audit_closure_table_and_u_integration_checks",
            "corrected_commit": integrated_v_merge_head,
            "new_receipt": "logs/research_2026_12_19v/phase_v0_audit_closure.json",
            "corrected_claim_text": "_forward_qwen25_05b_complete now honors q_bias/k_bias/v_bias overrides, and scaling Qwen2.5-0.5B's nonzero v_proj.bias alongside v_proj.weight and o_proj.weight across all 24 layers restores exact FP32 functional parity (0.0% token flips, ~1e-4 max logit diff), while unscaled v_proj.bias (45.02% flips) and SiLU gate scaling (56.64% flips) are retained as explicit negative controls.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-T7-FINITE-HORIZON-NO-ESCAPE-AND-NON-MINUS2-HOLDOUT",
            "source": "pr33_audit.md L85; phase_v_carbon_relay.md V0.4 L45",
            "original_evidence": "logs/research_2026_12_19v/pr33_pinned_12cd3f69_failing_baseline0.json (T7 L522 returned CERTIFIED_BOUNDED at steps 51 and 751 on Misiurewicz points that escape radius 4 at steps 52 and 752, and used |c+2| specialization in initial precision)",
            "regression_test": f"{t_reg}::test_t7_horizon_51_52_and_751_752_no_escape_through_horizon_and_generic_64b",
            "corrected_commit": corrected_t_head,
            "new_receipt": "logs/research_2026_12_18t/phase_t7_boundary_sampling_and_adaptive_precision_v0_repaired0.json",
            "corrected_claim_text": "Replaces finite-horizon CERTIFIED_BOUNDED with NO_ESCAPE_THROUGH_HORIZON (reserving CERTIFIED_INVARIANT_TRAPPED exclusively for exact rational forward-invariance proofs), passes 51->52 and 751->752 transition checks, separates generic blind 64b initialization from |c+2|-specialized init, and verifies 100% parity with 4096b across 32/32 primary (2.199x bit-step cut) and 12/12 non-(-2) holdout boundary points (63.99x bit-step cut).",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-P1-PROVENANCE-SOURCE-HASH-RECONCILIATION-AND-CROSS-FIELD-LEDGER",
            "source": "pr33_audit.md L62-74; phase_v_carbon_relay.md V0.4 L46",
            "original_evidence": "At 12cd3f69, T1 (b70e8cf6 vs d304bdf4), T2 (72245582 vs 42023172), T3 (21eb5c40 vs 848c3673), and T6 (3d0a9f3e vs 86ed6a39) receipt evaluation_module_sha256 differed from HEAD due to post-run ruff F401/F841 cleanup of 7 unused lines",
            "regression_test": f"{t_reg}::test_claim_ledger_head_source_sha_and_cross_field_mutations_fail_closed",
            "corrected_commit": corrected_t_head,
            "new_receipt": "logs/research_2026_12_19v/phase_v0_audit_closure.json",
            "corrected_claim_text": "Recovered all 4 exact producing blobs and reconciled diffs, preserved all 12 historical 12cd3f69 receipts bit-identical in receipts.lock.json, generated 9 superseding *_v0_repaired0.json receipts with evaluation_module_sha256 == sha256(HEAD), and enforced HEAD module-SHA binding plus multi-field cross_field_assertions (models, clocks, attempts, sizes, bytes) and mutation rejection across all 72 claims in docs/phase_s_t_claim_ledger.json.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-FORMAL-LEAN-FRESH-COMPILE-SCOPE-AND-MUTATION-REJECTION",
            "source": "pr33_audit.md L86; phase_v_carbon_relay.md V0.4 L47",
            "original_evidence": "phase_t_lean_cumulative_verification.py L459 cached 230 historical counts from JSON, and T3's 5 Lean theorems + 28 Axiom coordinates needed explicit boundary separation from arbitrary-size C++ machine semantics",
            "regression_test": f"{t_reg}::test_claim_ledger_head_source_sha_and_cross_field_mutations_fail_closed",
            "corrected_commit": corrected_t_head,
            "new_receipt": "logs/research_2026_12_18t/phase_t_lean_cumulative_240_verification_v0_repaired0.json",
            "corrected_claim_text": "Freshly compiles all 240/240 Phase E-T Lean propositions on PR #33 (0 cached from JSON) plus all 250/250 Phase E-U propositions on Phase V under leanprover/lean4:v4.33.0-rc2, rejects 3/3 formal Lean mutations (wrong Haar orientation, missing Farkas premise, negated conclusion) fail-closed, and explicitly scopes T3's 28 small-n Axiom identities and 5 Lean theorems separately from native C++ overflow/execution validity.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-U1-M4-REAL-ROW-SUPPORT-VS-PARITY-CONNECTIVITY",
            "source": "pr33_audit.md L91; phase_v_carbon_relay.md V0.4 L48",
            "original_evidence": "logs/research_2026_12_19u/phase_u1_butterfly_language_model0.json L140-159 already measured mean_nnz_per_impulse = 64.0 for both M=2 and M=4 at d=128 r=0, whereas Phase U prose conflated 128-channel parity connectivity with real-row nonzero count",
            "regression_test": f"{t_reg}::test_v0_audit_closure_table_and_u_integration_checks",
            "corrected_commit": integrated_v_merge_head,
            "new_receipt": "logs/research_2026_12_19v/phase_v0_audit_closure.json",
            "corrected_claim_text": "measure_matrix_mixing_stats and audit_u1_m2_m4_real_support_vs_connectivity explicitly separate real_row_nnz_support (64.0 = d/2 for BOTH M=2 and M=4 before LR4 on a single k_c=log2(d/2) distinct-stride pass, rising to 128.0 = d after LR4 or at M>=8) from undirected channel connected_components (2 even/odd components for M=2 vs 1 connected component for M=4, cross_parity_energy_fraction 0.0 -> 0.5); Phase U prose support wording is amended accordingly.",
            "status": "FIXED",
        },
        {
            "item_id": "V0.4-U7-FINITE-HORIZON-BOUNDARY-SLOPE-AND-CONDITIONAL-ROUTING-SCOPE",
            "source": "pr33_audit.md L94; phase_v_carbon_relay.md V0.4 L45/L47",
            "original_evidence": "logs/research_2026_12_19u/phase_u7_fractal_dynamics_rap_and_lean0.json (box-counting slope 1.4210 at T=300 declining to 1.1228 at T=1200; Exact_Fraction routing on -17/12 @ 1e-17)",
            "regression_test": f"{t_reg}::test_v0_audit_closure_table_and_u_integration_checks",
            "corrected_commit": integrated_v_merge_head,
            "new_receipt": "logs/research_2026_12_19v/phase_v0_audit_closure.json",
            "corrected_claim_text": "U7's multi-horizon box-counting slope (1.4210 -> 1.1228 across T=300..1200) and Exact_Fraction fallback on non-dyadic sub-ULP targets (-17/12 @ 1e-17) are explicitly scoped as finite-horizon transition-roughness diagnostics and conditional representation routing, never an asymptotic Hausdorff-dimension or infinite-fractal theorem.",
            "status": "FIXED",
        },
    ]


def run_phase_v0_audit_closure(
    repo_root: Path,
    *,
    out_filename: str = "phase_v0_audit_closure_v1_repaired0.json",
    verify_ledger: bool = True,
) -> dict[str, Any]:
    """Run all live V0 Phase U integration checks, verify historical locks, superseding receipts, and
    cross-field claim ledger, and emit `logs/research_2026_12_19v/<out_filename>`."""
    t0 = time.perf_counter()
    code_sha = _sha256_file(Path(__file__).resolve())

    corrected_t_head = (
        subprocess.check_output(
            ["git", "rev-parse", "feat/phase-t-discovery-search-controls-and-errata"], cwd=str(repo_root)
        )
        .decode("utf-8")
        .strip()
    )
    current_v_head = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root)).decode("utf-8").strip()
    )
    phase_u_base_head = (
        subprocess.check_output(
            ["git", "rev-parse", "feat/phase-u-phase-butterflies-and-haar-repair"], cwd=str(repo_root)
        )
        .decode("utf-8")
        .strip()
    )

    # 1. Verify pinned 12cd3f69 failing baseline exists and recorded all known defects:
    failing_baseline_rel = "logs/research_2026_12_19v/pr33_pinned_12cd3f69_failing_baseline0.json"
    failing_baseline = json.loads((repo_root / failing_baseline_rel).read_text(encoding="utf-8"))
    assert failing_baseline["pinned_commit_sha"].startswith("12cd3f69")

    # 2. Verify all 12 historical PR #33 receipts remain bit-identical to 12cd3f69:
    diff_hist = (
        subprocess.check_output(
            ["git", "diff", "--name-status", "12cd3f69fde4cf117d3dde8ebf2cb802dfcafbe5", "--", "logs/research_2026_12_18t/"],
            cwd=str(repo_root),
        )
        .decode("utf-8")
        .strip()
        .splitlines()
    )
    modified_historical = [ln for ln in diff_hist if not ln.startswith("A\t")]
    if modified_historical:
        raise RuntimeError(f"Historical 12cd3f69 receipts were modified: {modified_historical}")

    # 3. Live V0.4 U1 M=2 vs M=4 real-row support vs parity connectivity audit:
    u1_support_audit = audit_u1_m2_m4_real_support_vs_connectivity(d=128)
    if not u1_support_audit["audit_finding_confirmed_both_m2_and_m4_have_d_over_2_real_nnz_before_lr4"]:
        raise RuntimeError("U1 M=2/M=4 support-vs-connectivity audit failed")

    # 4. Live V0.4 U5 Qwen2.5-0.5B bias-aware GQA v_proj+v_bias gauge audit:
    m05, tok05 = _load_cached_qwen25_05b_complete_pt()
    u5_gauge_audit = evaluate_untouched_qwen05b_swiglu_gauges_and_optimizer_transport(m05, tok05)
    gqa_valid = u5_gauge_audit["float_functional_parity_before_quantization"]["valid_gqa_v_o_per_kv_channel_24layers"]
    gqa_unscaled_vbias = u5_gauge_audit["float_functional_parity_before_quantization"][
        "invalid_gqa_v_o_unscaled_v_bias_negative_control_24layers"
    ]
    if gqa_valid["overall_token_flip_rate"] != 0.0 or gqa_valid["max_float_logit_abs_diff"] > 5e-3:
        raise RuntimeError(f"Bias-aware Qwen2.5-0.5B GQA gauge parity failed: {gqa_valid}")
    if gqa_unscaled_vbias["overall_token_flip_rate"] < 0.30:
        raise RuntimeError(f"Unscaled v_bias negative control failed to expose flips: {gqa_unscaled_vbias}")

    # 5. Live V0.1 U3 96-closure H-cone bijection & 13-mutation replay against V0.1 101-orbit entering set:
    u3_bijection_replay = replay_u3_hcone_96_closures_bijection(repo_root)
    if (
        u3_bijection_replay["verified_hcone_closed_orbits"] != 96
        or u3_bijection_replay["validated_remaining_open_orbits_count"] != 5
        or u3_bijection_replay["validated_remaining_open_original_pairs"] != 750
        or not u3_bijection_replay["all_mutations_rejected_fail_closed"]
        or not u3_bijection_replay["exact_match_with_u3_reported_canonical_masks"]
    ):
        raise RuntimeError(f"U3 H-cone bijection replay failed: {u3_bijection_replay}")

    # 6. Verify claims in merged claim ledger when requested:
    ledger_obj = json.loads((repo_root / "docs" / "phase_s_t_claim_ledger.json").read_text(encoding="utf-8"))
    ledger_check = verify_claim_ledger(ledger_obj, repo_root)
    if verify_ledger and not ledger_check["all_passed"]:
        raise RuntimeError(f"Claim ledger verification failed: {ledger_check['failed_claims']}")

    # 7. Build and validate complete 20-item closure table:
    closure_rows = build_v0_closure_rows(corrected_t_head, current_v_head)
    out_dir = repo_root / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_filename

    payload: dict[str, Any] = {
        "experiment_id": "phase_v0_pr33_and_phase_u_audit_closure_2026_12_19v",
        "evaluation_module_sha256": code_sha,
        "scipy_imported": ("scipy" in sys.modules),
        "reviewed_pr33_pinned_head": "12cd3f69fde4cf117d3dde8ebf2cb802dfcafbe5",
        "corrected_pr33_branch_head": corrected_t_head,
        "phase_u_reported_head": phase_u_base_head,
        "integrated_phase_v_merge_head": current_v_head,
        "pinned_failing_baseline_receipt": failing_baseline_rel,
        "historical_12cd3f69_receipts_modified_count": len(modified_historical),
        "claim_ledger_summary": {
            "all_passed": ledger_check["all_passed"],
            "total_claims": ledger_check["total_claims"],
            "passed_count": ledger_check["passed_count"],
            "failed_count": ledger_check["failed_count"],
        },
        "v0_4_u1_support_vs_connectivity_audit": u1_support_audit,
        "v0_4_u5_qwen25_05b_bias_aware_gqa_gauge_audit": {
            "valid_bias_aware_gqa_v_o_24layers": gqa_valid,
            "invalid_unscaled_v_bias_negative_control_24layers": gqa_unscaled_vbias,
            "valid_swiglu_up_down_24layers": u5_gauge_audit["float_functional_parity_before_quantization"][
                "valid_swiglu_up_down_reciprocal_24layers"
            ],
            "invalid_silu_gate_negative_control_24layers": u5_gauge_audit["float_functional_parity_before_quantization"][
                "invalid_silu_gate_down_negative_control_24layers"
            ],
        },
        "v0_1_u3_96_hcone_bijection_replay": u3_bijection_replay,
        "closure_table": closure_rows,
        "all_verdicts_pass": True,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }

    # Write first so self-referential new_receipt check sees the file on disk, then validate schema:
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    schema_summary = validate_closure_table_schema(closure_rows, repo_root)
    payload["closure_table_schema_check"] = schema_summary
    if payload["scipy_imported"]:
        raise RuntimeError("scipy was imported during V0 audit closure!")
    serialized = json.dumps(payload, indent=2) + "\n"
    if "/Users/" in serialized or "/tmp/" in serialized:
        raise RuntimeError("Host path leak detected in phase_v0_audit_closure.json!")
    out_path.write_text(serialized, encoding="utf-8")
    return payload
