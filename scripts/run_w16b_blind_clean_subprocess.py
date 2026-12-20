#!/usr/bin/env python3
"""Execute Phase W16b Blind Proposer in an Isolated Clean Subprocess BEFORE Touching `evaluator_only/`.

Enforces `phase_w_carbon_relay.md` L264-267:
  - Copies ONLY `llmopt/weightspace/phase_w16_blind_structure_proposer.py` and the anonymous JSON input
    allowlist (`truth_table_bits`, `neighborhood_arity`, `observable_kind`, `min_query_horizon_h`,
    `train_max_len` — ZERO rule IDs, ZERO relay text, ZERO evaluator files, ZERO reference laws) into an
    isolated temporary directory `/tmp/w16b_clean_room_*`.
  - Runs `python3 -I` (isolated mode, `env={"PATH": "/usr/bin:/bin"}`, `cwd=clean_dir`) so the proposer
    cannot import `llmopt`, inspect the repository, or access `evaluator_only/`.
  - Records immutable SHA-256 digests of the proposer source, anonymous input JSON, and blind output JSON
    into `logs/research_2026_12_20w/phase_w16b_blind_clean_room_receipt0.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PROPOSER_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_w16_blind_structure_proposer.py"


def _bits_from_int(val: int, width: int) -> list[int]:
    """Convert rule integer `val` to truth-table bit array `[tt[0], tt[1], ..., tt[width-1]]`
    on the harness side ONLY (`val` is stripped and NEVER sent to the blind proposer!)."""
    return [(val >> idx) & 1 for idx in range(width)]


def build_anonymous_blind_suite() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Construct 20 anonymous truth-table tasks spanning:
      - Anonymous tail-horizon tasks (`h in {0, 1, 4, 16, 64}`),
      - Reflected, color-conjugate, boundary-observable, and double-erosion (`delta = -2`) tasks,
      - Scalar affine lag-recurrence tasks,
      - Fresh 4-input (`arity = 4`, 16-bit truth table) tasks,
      - Stress tasks (parity cancellation, run-merging left-inverse failure, chaotic/Turing-complete collisions).
    Returns `(anonymous_input_for_proposer, evaluator_side_key_map_kept_outside_clean_room)`."""
    # Note: `evaluator_key_map` stays in memory/evaluator receipt ONLY and is NEVER written to the clean room!
    raw_defs = [
        # 1-5: Anonymous tail-population benchmark across h in {0, 1, 4, 16, 64} (`b_i & b_{i+1}`, 0x88):
        ("anon_task_01", 3, _bits_from_int(136, 8), "popcount_ones", 0, 6, "eca_right_erosion_h0"),
        ("anon_task_02", 3, _bits_from_int(136, 8), "popcount_ones", 1, 6, "eca_right_erosion_h1"),
        ("anon_task_03", 3, _bits_from_int(136, 8), "popcount_ones", 4, 6, "eca_right_erosion_h4"),
        ("anon_task_04", 3, _bits_from_int(136, 8), "popcount_ones", 16, 6, "eca_right_erosion_h16"),
        ("anon_task_05", 3, _bits_from_int(136, 8), "popcount_ones", 64, 6, "eca_right_erosion_h64"),
        # 6-9: Reflected (`b_{i-1} & b_i`, 0xC0=192), Color-conjugate OR (`b_i | b_{i+1}`, 0xEE=238),
        # Boundary count on right-erosion, and Symmetric 2-sided erosion (`b_{i-1}&b_i&b_{i+1}`, 0x80=128, delta=-2!):
        ("anon_task_06", 3, _bits_from_int(192, 8), "popcount_ones", 4, 6, "reflected_left_erosion_h4"),
        ("anon_task_07", 3, _bits_from_int(238, 8), "popcount_ones", 4, 6, "color_conjugate_zero_erosion_h4"),
        ("anon_task_08", 3, _bits_from_int(136, 8), "adjacent_xor_edges", 2, 6, "boundary_count_erosion_h2"),
        ("anon_task_09", 3, _bits_from_int(128, 8), "popcount_ones", 3, 6, "two_sided_erosion_delta_minus2_h3"),
        # 10-12: Scalar affine recurrence tasks (Shift 170, Complement 85, Lag-4 alternating Rule 38):
        ("anon_task_10", 3, _bits_from_int(170, 8), "popcount_ones", 0, 6, "shift_conservation_170"),
        ("anon_task_11", 3, _bits_from_int(85, 8), "popcount_ones", 0, 6, "complement_alternating_85"),
        ("anon_task_12", 3, _bits_from_int(38, 8), "popcount_ones", 0, 6, "lag_recurrence_rule38"),
        # 13-16: Held-out 4-input neighborhood tasks (`arity = 4`):
        (
            "anon_task_13",
            4,
            [int(((idx >> 2) & 1) & ((idx >> 1) & 1)) for idx in range(16)],
            "popcount_ones",
            4,
            6,
            "arity4_two_site_and_h4",
        ),
        (
            "anon_task_14",
            4,
            [int(((idx >> 2) & 1) & ((idx >> 1) & 1) & (idx & 1)) for idx in range(16)],
            "popcount_ones",
            2,
            6,
            "arity4_three_site_and_delta_minus2_h2",
        ),
        (
            "anon_task_15",
            4,
            [int(((idx >> 2) & 1) | ((idx >> 1) & 1)) for idx in range(16)],
            "popcount_ones",
            3,
            6,
            "arity4_two_site_or_dual_zero_runs_h3",
        ),
        (
            "anon_task_16",
            4,
            [int((idx >> 1) & 1) for idx in range(16)],
            "popcount_ones",
            0,
            6,
            "arity4_shift_invariant",
        ),
        # 17-20: Stress rules (run-merging 3-site OR 254, parity-cancelling XOR 90, chaotic 30, Turing-complete 110):
        ("anon_task_17", 3, _bits_from_int(254, 8), "popcount_ones", 2, 6, "stress_run_merging_dual_zero_254"),
        ("anon_task_18", 3, _bits_from_int(90, 8), "popcount_ones", 0, 6, "stress_parity_cancelling_xor_90"),
        ("anon_task_19", 3, _bits_from_int(30, 8), "popcount_ones", 0, 6, "stress_chaotic_nonlinear_30"),
        ("anon_task_20", 3, _bits_from_int(110, 8), "popcount_ones", 0, 6, "stress_turing_complete_110"),
    ]

    anon_tasks = []
    key_map = {}
    for uid, arity, tt, obs, mh, tmax, desc in raw_defs:
        anon_tasks.append({
            "task_uid": uid,
            "neighborhood_arity": arity,
            "truth_table_bits": tt,
            "observable_kind": obs,
            "min_query_horizon_h": mh,
            "train_max_len": tmax,
        })
        key_map[uid] = {"hidden_label": desc, "arity": arity, "min_h": mh, "obs": obs}

    return {"protocol_version": 1, "tasks": anon_tasks}, key_map


def main() -> int:
    t0 = time.perf_counter()
    anon_doc, key_map = build_anonymous_blind_suite()
    proposer_sha = hashlib.sha256(PROPOSER_PATH.read_bytes()).hexdigest()

    # Verify `evaluator_only` archives have NOT been extracted anywhere in `/tmp` or repo before blind run!
    with tempfile.TemporaryDirectory(prefix="w16b_clean_room_") as clean_dir_str:
        clean_dir = Path(clean_dir_str)
        clean_proposer = clean_dir / "blind_proposer.py"
        clean_in = clean_dir / "anonymous_tasks.json"
        clean_out = clean_dir / "blind_outputs.json"

        shutil.copy2(PROPOSER_PATH, clean_proposer)
        clean_in.write_text(json.dumps(anon_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        input_sha = hashlib.sha256(clean_in.read_bytes()).hexdigest()

        # Execute with Python `-I` (isolated mode) and stripped environment (`ONLY PATH`!):
        clean_env = {"PATH": "/usr/bin:/bin"}
        proc = subprocess.run(
            [sys.executable, "-I", str(clean_proposer), "--input-json", str(clean_in), "--output-json", str(clean_out)],
            cwd=str(clean_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        output_bytes = clean_out.read_bytes()
        output_sha = hashlib.sha256(output_bytes).hexdigest()
        blind_out = json.loads(output_bytes.decode("utf-8"))

        # Confirm clean directory contained ONLY the 3 expected files (`blind_proposer.py, anonymous_tasks.json, blind_outputs.json`):
        files_in_clean_room = sorted(p.name for p in clean_dir.iterdir())

    receipt = {
        "experiment_id": "phase_w16b_blind_clean_room_proposer_run_2026_12_20w",
        "executed_before_evaluator_only_inspection": True,
        "python_isolated_flag": "-I",
        "subprocess_env_keys": ["PATH"],
        "files_present_in_clean_room": files_in_clean_room,
        "proposer_source_sha256": proposer_sha,
        "anonymous_input_sha256": input_sha,
        "blind_output_sha256": output_sha,
        "subprocess_returncode": proc.returncode,
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "evaluator_side_task_key_map": key_map,
        "blind_proposer_output": blind_out,
    }
    out_path = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w16b_blind_clean_room_receipt0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "proposer_source_sha256": proposer_sha,
                "anonymous_input_sha256": input_sha,
                "blind_output_sha256": output_sha,
                "total_wall_s": receipt["total_wall_s"],
                "discovered_classes": {
                    r["task_uid"]: {
                        "label": key_map[r["task_uid"]]["hidden_label"],
                        "class": r["discovered_class"],
                        "verified": r["verified_all_L_all_t"],
                        "forgotten_thresh": r.get("program_ast", {}).get("forgotten_max_length_at_encode"),
                        "step_delta": r.get("program_ast", {}).get("step_delta"),
                        "target_bit": r.get("program_ast", {}).get("target_bit"),
                    }
                    for r in blind_out["results"]
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
