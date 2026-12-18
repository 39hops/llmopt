#!/usr/bin/env python3
"""Driver for Phase R Suite 3 (Flagship A): Standalone Primitive Mastery (§3.1 & §4.1),
Explicit vs. Learned Variable Binding & 12-Architecture Compositional Invocation (§4),
Cross-Specialist Intermediate Interface Compatibility (§5), and Layer-2 Causal Bifurcation +
2-Intermediate Slot Routing (§13)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import llmopt.weightspace.compositional_binding_primitive_mastery_and_interfaces as mod  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT
        / "logs"
        / "research_2026_12_17r"
        / "primitive_mastery1_variable_binding1_interfaces0_and_layer2_causal1.json",
    )
    args = parser.parse_args()

    payload = mod.run_compositional_binding_primitive_mastery_and_interfaces_suite()
    head_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode("utf-8").strip()
    )
    mod_path = Path(mod.__file__).resolve()
    script_path = Path(__file__).resolve()
    payload["provenance"] = {
        "git_baseline_commit": head_sha,
        "source_module": mod_path.relative_to(REPO_ROOT).as_posix(),
        "source_module_sha256": _sha256_file(mod_path),
        "driver_script": script_path.relative_to(REPO_ROOT).as_posix(),
        "driver_script_sha256": _sha256_file(script_path),
        "output_receipt": args.out.resolve().relative_to(REPO_ROOT).as_posix(),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if "/Users/" in text:
        raise RuntimeError("Host path leak detected in Suite R3 JSON receipt!")
    args.out.write_text(text, encoding="utf-8")
    print(
        f"[Suite R3] all_verdicts_pass={payload['all_verdicts_pass']} "
        f"wall={payload['total_wall_s']}s bytes={len(text)} -> {args.out.relative_to(REPO_ROOT)}"
    )
    return 0 if payload["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
