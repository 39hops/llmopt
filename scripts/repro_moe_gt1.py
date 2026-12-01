"""Portable faithful reproduction runner for MOE-GT-1-R4, R5, and R6.

Pins the exact historical HuggingFace revision of mlx-community/Qwen3-30B-A3B-4bit
(d388dead1515f5e085ef7a0431dd8fadf0886c57, unchanged since 2025-04-29) and the
retained demand log checkpoints/moe_gt1_arm0.json, runs the exact historical
prompt template (enable_thinking=False, MAX_TOKENS=96, PROBE_TOKENS=64, N_EVAL=120),
scores through the fail-closed llmopt.mathgen.problems.Problem.check() inside
process-isolated Oracle(wall=5.0), and logs verbatim raw completions, expected
answers, timeouts, and static solver-syntax flags for every evaluated problem.

Usage:
    .venv/bin/python scripts/repro_moe_gt1.py --suite r5
    .venv/bin/python scripts/repro_moe_gt1.py --suite r4
    .venv/bin/python scripts/repro_moe_gt1.py --suite r6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llmopt.lab.oracle import Oracle  # noqa: E402
from llmopt.mathgen.evaluate import SYSTEM, extract_expression  # noqa: E402
from llmopt.mathgen.problems import make_dataset  # noqa: E402

MODEL = "mlx-community/Qwen3-30B-A3B-4bit"
HF_REVISION = "d388dead1515f5e085ef7a0431dd8fadf0886c57"
EXPECTED_ARM0_SHA = (
    "d83a27eb9e206c0ed1d539675299885e570c1e90fe54ed78ba6a81cf252215b1"
)
ARM0 = ROOT / "checkpoints" / "moe_gt1_arm0.json"
N_EVAL = int(os.environ.get("N_EVAL", "120"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "96"))
PROBE_TOKENS = int(os.environ.get("PROBE_TOKENS", "64"))
PROBE = "The three most important ideas in computer science are"

SOLVER_PAT = re.compile(
    r"(?:\b(diff|integrate|limit|Integral|Derivative|Limit|Sum|dsolve|solve)\s*\("
    r"|\.(diff|integrate|limit|doit|solve)\s*\()"
)

# Exact historical contracts from jobs/gt1_r4.cmd, jobs/gt1_r5.cmd, jobs/gt1_r6.cmd
SUITES: dict[str, list[dict]] = {
    "r5": [
        {"seed": s, "frac": f, "rule": "top", "ruleseed": "0"}
        for s in (111, 222, 333)
        for f in (1.0, 0.453)
    ],
    "r4": [
        {"seed": s, "frac": f, "rule": "top", "ruleseed": "0"}
        for s in (4242, 777, 90210)
        for f in (1.0, 0.453)
    ],
    "r6": [
        {"seed": 1234, "frac": 0.453, "rule": "random", "ruleseed": "0"},
        {"seed": 1234, "frac": 0.453, "rule": "random", "ruleseed": "1"},
        {"seed": 1234, "frac": 0.453, "rule": "anti", "ruleseed": "0"},
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_suite(suite: str, out_dir: Path) -> None:
    import mlx
    import mlx_lm
    import sympy
    import transformers
    from huggingface_hub import snapshot_download
    from mlx_lm import generate, load
    from scratch.moe_gt1_arm2 import instrument, keep_sets_from_counts, open_loop_recall

    arm0_sha = sha256_file(ARM0)
    if arm0_sha != EXPECTED_ARM0_SHA:
        raise RuntimeError(f"ARM0 sha mismatch: {arm0_sha} != {EXPECTED_ARM0_SHA}")
    counts = json.loads(ARM0.read_text())["counts"]

    git_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()

    snap_dir = Path(snapshot_download(repo_id=MODEL, revision=HF_REVISION))
    file_hashes = {
        p.name: {"size": p.stat().st_size, "sha256": sha256_file(p)}
        for p in sorted(snap_dir.iterdir())
        if p.is_file() and not p.name.startswith(".")
    }

    model, tok = load(str(snap_dir))
    top_k = next(
        layer.mlp.top_k for layer in model.model.layers
        if hasattr(layer.mlp, "top_k")
    )

    oracle = Oracle(wall=5.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_answers = out_dir / f"moe_gt1_{suite}_repro_answers.jsonl"
    out_summary = out_dir / f"moe_gt1_{suite}_repro_summary.json"

    arms_spec = SUITES[suite]
    summary = {
        "suite": suite,
        "contract": {
            "model": MODEL,
            "hf_revision": HF_REVISION,
            "arm0_relpath": "checkpoints/moe_gt1_arm0.json",
            "arm0_sha256": arm0_sha,
            "arms_spec": arms_spec,
            "n_eval": N_EVAL,
            "max_tokens": MAX_TOKENS,
            "probe_tokens": PROBE_TOKENS,
            "snapshot_files": file_hashes,
        },
        "env": {
            "git_sha": git_sha,
            "python": platform.python_version(),
            "platform": platform.machine(),
            "mlx": getattr(mlx, "__version__", "unknown"),
            "mlx_lm": getattr(mlx_lm, "__version__", "unknown"),
            "transformers": transformers.__version__,
            "sympy": sympy.__version__,
        },
        "arms": [],
    }
    out_summary.write_text(json.dumps(summary, indent=2))

    datasets: dict[int, list] = {}
    with out_answers.open("w") as out_f:
        for spec in arms_spec:
            seed = spec["seed"]
            frac = spec["frac"]
            rule = spec["rule"]
            ruleseed = spec["ruleseed"]
            if seed not in datasets:
                datasets[seed] = make_dataset(N_EVAL, seed=seed)
            problems = datasets[seed]

            os.environ["RULE"] = rule
            os.environ["RULESEED"] = ruleseed
            keep = keep_sets_from_counts(counts, frac, top_k)
            ol = open_loop_recall(counts, keep)
            state, restore = instrument(model, keep)
            n_ok = 0
            n_timeout = 0
            n_solver_syntax = 0
            per_level: dict[int, int] = {}
            t0 = time.time()
            try:
                for idx, prob in enumerate(problems):
                    msgs = [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prob.prompt},
                    ]
                    prompt = tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    raw = generate(
                        model, tok, prompt=prompt, max_tokens=MAX_TOKENS
                    )
                    expr = extract_expression(raw)
                    res = oracle.check(prob, expr)
                    ok = bool(res.ok)
                    timed_out = bool(res.timed_out)
                    m_sol = SOLVER_PAT.search(expr)
                    has_solver = bool(m_sol)
                    solver_op = (
                        (m_sol.group(1) or m_sol.group(2)) if m_sol else None
                    )
                    if ok:
                        n_ok += 1
                        per_level[prob.level] = per_level.get(prob.level, 0) + 1
                    if timed_out:
                        n_timeout += 1
                    if has_solver:
                        n_solver_syntax += 1
                    out_f.write(json.dumps({
                        "suite": suite, "seed": seed, "frac": frac,
                        "rule": rule, "ruleseed": ruleseed,
                        "idx": idx, "level": prob.level, "kind": prob.kind,
                        "prompt": prob.prompt, "expected": prob.answer,
                        "ok": ok, "timeout": timed_out,
                        "has_solver_syntax": has_solver,
                        "solver_op": solver_op,
                        "expr": expr, "raw": raw,
                    }) + "\n")
                    if (idx + 1) % 40 == 0:
                        out_f.flush()
                        print(
                            f"[repro:{suite}] s={seed} f={frac} rule={rule}:{ruleseed} "
                            f"{idx+1}/{N_EVAL} ok={n_ok} solver={n_solver_syntax} "
                            f"to={n_timeout} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )
                cl = state["hits"] / max(state["slots"], 1)
                probe_text = generate(
                    model, tok, prompt=PROBE, max_tokens=PROBE_TOKENS
                )
            finally:
                restore()
            arm_rec = {
                "seed": seed, "frac": frac, "rule": rule, "ruleseed": ruleseed,
                "n_eval": N_EVAL, "ok": n_ok, "per_level": per_level,
                "timeout_count": n_timeout,
                "solver_syntax_count": n_solver_syntax,
                "open_recall": round(ol, 4),
                "closed_recall": round(cl, 4),
                "probe_text": probe_text,
                "elapsed_s": round(time.time() - t0, 1),
            }
            summary["arms"].append(arm_rec)
            out_summary.write_text(json.dumps(summary, indent=2))
            print(f"[repro:{suite}] DONE {arm_rec}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=sorted(SUITES), required=True)
    ap.add_argument("--out-dir", default="logs/moe_gt1_repro")
    args = ap.parse_args()
    run_suite(args.suite, ROOT / args.out_dir)


if __name__ == "__main__":
    main()
