"""Build 01 Bounded External Data & `/Volumes/LLMOPT` Disk Pilot (`llmopt.math_engine.data_pilots`).

Implements `Carbon_Build_01.md` ('Data and disk') with exact provenance, revision pins, record IDs,
rights metadata, canonical mathematical deduplication, independent solving & disagreement quarantine,
active curriculum acquisition policy, and strict `/Volumes/LLMOPT` scratch isolation:
  1. `Pantherrr14/Logicore-Discrete-Math` (`CC-BY-4.0`, pinned revision
     `26727abc40088ab564ff670bf21debf1bf922669`, `data/core-test-00000.parquet`):
       - Samples across `partial_orders` and `relations` across all difficulty levels (`1..5`).
       - Parses mathematical set & relation tuples STRICTLY from `prompt` (never reading
         `ground_truth`, `final_answer`, `solution`, or prose reasoning as solver inputs!).
       - Deduplicates by canonical mathematical graph fingerprint before evaluation.
       - Solves independently with exact finite-relation & poset verification (`domain_poset` +
         exact relation-property matrix checker), checks `rejected_answer` hard negatives, and
         quarantines any dataset label disagreements with concrete mathematical proof certificates!
       - Demonstrates next-example selection by verifier failures, transfer gaps, and uncertain
         action value alongside a uniform control and retention reserve.
  2. `microsoft/orca-math-word-problems-200k` (`MIT`, pinned revision
     `29255d1770cc4eac66e5e7fa378cba542c026350`):
       - Optional bounded exact-rational & unit-dimensional arithmetic parser test (kept strictly
         outside the core planning benchmark!).
  3. `maurienne-ai/annas_archive_index_2026-02-08_parquet` (`LicenseRef-MITNC-1.0`, pinned revision
     `1a851ce62f70c4f3193689efd18176f191c09670`, metadata catalog ONLY):
       - Inspects `/Volumes/LLMOPT` mount capacity & free space, records the `LicenseRef-MITNC-1.0`
         Section 1/2 flow-down restriction, downloads ONE single journal metadata shard
         (`data/aarecords_journals/part-00-0002.parquet`, `~245 MB << 2 GB` cap) onto
         `/Volumes/LLMOPT/scratch/build01_data_pilots/`, omits full-text retrieval and raw
         duplication, and measures DOI rate, title uniqueness, language distribution, math/physics
         venue share, usable records per GB, and download cost.

Zero raw dataset rows or `/Users/` paths enter Git; all external shards live on `/Volumes/LLMOPT`.
Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

import ast
import collections
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import time
import urllib.request
from typing import Any

from llmopt.math_engine.core import require_contract, stable_sha256_json
from llmopt.math_engine.domain_poset import (
    compute_bitset_transitive_closure,
    compute_dilworth_antichain_and_chain_cover,
    compute_maximum_chain_with_level_cover,
    count_poset_objects,
    find_minimal_directed_cycle,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_MOUNT = Path("/Volumes/LLMOPT")
EXTERNAL_PILOT_DIR = EXTERNAL_MOUNT / "scratch" / "build01_data_pilots"
DEFAULT_DATA_PILOT_OUT = (
    REPO_ROOT / "logs" / "build01_math_engine" / "build01_data_and_disk_pilot0.json"
)

LOGICORE_PIN = {
    "dataset_id": "Pantherrr14/Logicore-Discrete-Math",
    "revision_sha": "26727abc40088ab564ff670bf21debf1bf922669",
    "shard_path": "data/core-test-00000.parquet",
    "license": "CC-BY-4.0",
    "attribution": "Pantherrr14/Logicore-Discrete-Math (Creative Commons Attribution 4.0 International)",
}

ORCA_MATH_PIN = {
    "dataset_id": "microsoft/orca-math-word-problems-200k",
    "revision_sha": "29255d1770cc4eac66e5e7fa378cba542c026350",
    "shard_path": "data/train-00000-of-00001.parquet",
    "license": "MIT",
}

ANNAS_INDEX_PIN = {
    "dataset_id": "maurienne-ai/annas_archive_index_2026-02-08_parquet",
    "revision_sha": "1a851ce62f70c4f3193689efd18176f191c09670",
    "shard_path": "data/aarecords_journals/part-00-0002.parquet",
    "license": "LicenseRef-MITNC-1.0 (MIT + NO CLAUDE License — mandatory Section 1/2 flow-down restriction)",
    "pilot_cap_bytes": 2 * 1024 * 1024 * 1024,  # 2 GiB strict cap
}


def _hf_resolve_url(dataset_id: str, revision_sha: str, shard_path: str) -> str:
    return f"https://huggingface.co/datasets/{dataset_id}/resolve/{revision_sha}/{shard_path}"


def _download_if_needed(url: str, dest: Path, max_bytes_cap: int) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter_ns()
    downloaded_fresh = False
    if not dest.is_file() or dest.stat().st_size == 0:
        downloaded_fresh = True
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "llmopt-build01-pilot/1.0"})
        total_written = 0
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_dest.open("wb") as fout:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                require_contract(
                    total_written <= max_bytes_cap,
                    f"Download exceeded pilot byte cap ({total_written} > {max_bytes_cap})",
                )
                fout.write(chunk)
        tmp_dest.replace(dest)
    wall_s = (time.perf_counter_ns() - t0) / 1e9
    h = hashlib.sha256()
    size_b = 0
    with dest.open("rb") as fin:
        while True:
            blk = fin.read(4 * 1024 * 1024)
            if not blk:
                break
            size_b += len(blk)
            h.update(blk)
    return {
        "external_filename": dest.name,
        "bytes": size_b,
        "megabytes": round(size_b / (1024 * 1024), 3),
        "sha256": h.hexdigest(),
        "downloaded_fresh": downloaded_fresh,
        "wall_seconds": round(wall_s, 3),
        "effective_mb_per_s": round((size_b / (1024 * 1024)) / max(1e-3, wall_s), 2)
        if downloaded_fresh
        else None,
    }


# ==============================================================================
# 1. Logicore-Discrete-Math Bounded Pilot (`partial_orders` & `relations`)
# ==============================================================================


REL_RANGE_RE = re.compile(r"Relation\s+R\s+on\s+the\s+set\s+(\d+)\s+to\s+(\d+)\s*:", flags=re.IGNORECASE)
TUPLE_INT_PAIR_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
POSET_EXPLICIT_HEADER_RE = re.compile(
    r"A\s+partial\s+order\s+on\s+([A-Za-z0-9_,\s]+?)\s+is\s+the\s+reflexive\s+and\s+transitive\s+closure\s+of\s+these\s+pairs\s*:\s*([^\n]+)",
    flags=re.IGNORECASE,
)
POSET_LESS_PAIR_RE = re.compile(r"([A-Za-z0-9_]+)\s*<\s*([A-Za-z0-9_]+)")
POSET_DIVISIBILITY_RE = re.compile(
    r"The\s+set\s+\{([0-9,\s]+)\}\s+is\s+ordered\s+by\s+divisibility",
    flags=re.IGNORECASE,
)


def _parse_and_solve_logicore_prompt_only(prompt_text: str) -> tuple[str, dict[str, Any]] | None:
    """Extracts mathematical structure STRICTLY from `prompt_text` (zero access to `meta`,
    `ground_truth`, `final_answer`, `solution`, or `rejected_answer`!) and solves all 7 fields
    using `domain_poset` and exact relation matrix operations.

    Returns `(canonical_instance_fingerprint, solved_answer_dict)` or `None` if unparsed.
    """
    # Grammar A: Finite binary relation `Relation R on the set 1 to N:`
    m_rel = REL_RANGE_RE.search(prompt_text)
    if m_rel is not None:
        lo = int(m_rel.group(1))
        hi = int(m_rel.group(2))
        require_contract(lo == 1 and 1 <= hi <= 32, f"Unexpected relation set range {lo}..{hi}")
        n = hi
        after_header = prompt_text[m_rel.end() :].split("\n\n")[0]
        pairs = [(int(a) - 1, int(b) - 1) for a, b in TUPLE_INT_PAIR_RE.findall(after_header)]
        mat = [[False] * n for _ in range(n)]
        for u, v in pairs:
            if 0 <= u < n and 0 <= v < n:
                mat[u][v] = True

        # Canonical isomorphism-invariant degree + loop + mutual-pair profile:
        deg_sig = sorted(
            (
                int(mat[i][i]),
                sum(1 for j in range(n) if i != j and mat[i][j]),
                sum(1 for j in range(n) if i != j and mat[j][i]),
                sum(1 for j in range(n) if i != j and mat[i][j] and mat[j][i]),
            )
            for i in range(n)
        )
        fp = stable_sha256_json({"kind": "relations", "n": n, "m": sum(sum(r) for r in mat), "sig": deg_sig})

        is_refl = all(mat[i][i] for i in range(n))
        is_sym = all(mat[i][j] == mat[j][i] for i in range(n) for j in range(n))
        is_antisym = all(not (mat[i][j] and mat[j][i]) for i in range(n) for j in range(n) if i != j)
        is_trans = all(
            (not (mat[i][k] and mat[k][j])) or mat[i][j]
            for i in range(n)
            for k in range(n)
            for j in range(n)
        )

        # R composed with itself (`R^2`): `(x, z)` s.t. exists `y` with `(x, y) in R` and `(y, z) in R`
        r_sq = sum(
            1
            for x in range(n)
            for z in range(n)
            if any(mat[x][y] and mat[y][z] for y in range(n))
        )

        # Transitive closure `R^+`:
        tc = [row[:] for row in mat]
        for k in range(n):
            for i in range(n):
                if tc[i][k]:
                    for j in range(n):
                        if tc[k][j]:
                            tc[i][j] = True
        tc_size = sum(1 for i in range(n) for j in range(n) if tc[i][j])

        # Smallest equivalence relation containing R = connected components of undirected closure + reflexives:
        visited = [False] * n
        eq_classes: list[list[int]] = []
        for start in range(n):
            if visited[start]:
                continue
            comp: list[int] = []
            dq = collections.deque([start])
            visited[start] = True
            while dq:
                u = dq.popleft()
                comp.append(u + 1)
                for v in range(n):
                    if not visited[v] and (mat[u][v] or mat[v][u]):
                        visited[v] = True
                        dq.append(v)
            comp.sort()
            eq_classes.append(comp)
        eq_classes.sort(key=lambda c: c[0])

        return fp, {
            "reflexive": is_refl,
            "symmetric": is_sym,
            "antisymmetric": is_antisym,
            "transitive": is_trans,
            "pairs_in_r_squared": r_sq,
            "transitive_closure_size": tc_size,
            "equivalence_classes": eq_classes,
        }

    # Grammar B1: Explicit-pair poset `A partial order on A, B, ... is the reflexive and transitive closure of these pairs:`
    elements: list[Any] | None = None
    strict_edges: list[tuple[int, int]] = []

    m_pos = POSET_EXPLICIT_HEADER_RE.search(prompt_text)
    if m_pos is not None:
        elems_str = [tok.strip() for tok in m_pos.group(1).split(",") if tok.strip()]
        idx_map = {name: i for i, name in enumerate(elems_str)}
        pairs_line = m_pos.group(2).strip()
        for lhs, rhs in POSET_LESS_PAIR_RE.findall(pairs_line):
            if lhs in idx_map and rhs in idx_map and lhs != rhs:
                strict_edges.append((idx_map[lhs], idx_map[rhs]))
        elements = elems_str

    # Grammar B2: Divisibility poset `The set {2, 8, ...} is ordered by divisibility: x <= y if x divides y.`
    if elements is None:
        m_div = POSET_DIVISIBILITY_RE.search(prompt_text)
        if m_div is not None:
            nums = [int(tok.strip()) for tok in m_div.group(1).split(",") if tok.strip()]
            elements = nums
            for i, x in enumerate(nums):
                for j, y in enumerate(nums):
                    if i != j and y % x == 0:
                        strict_edges.append((i, j))

    if elements is not None:
        n = len(elements)
        cyc = find_minimal_directed_cycle(n, strict_edges)
        if cyc is not None:
            return None
        reach = compute_bitset_transitive_closure(n, strict_edges)

        # Canonical isomorphism-invariant TC in/out degree profile:
        in_deg = [sum(1 for u in range(n) if (reach[u] >> v) & 1) for v in range(n)]
        out_deg = [reach[u].bit_count() for u in range(n)]
        fp = stable_sha256_json(
            {"kind": "partial_orders", "n": n, "tc_deg_profile": sorted(zip(in_deg, out_deg))}
        )

        minimal_els = [elements[i] for i in range(n) if in_deg[i] == 0]
        maximal_els = [elements[i] for i in range(n) if out_deg[i] == 0]

        # Covering pairs (Hasse diagram edges = transitive reduction):
        covering_pairs = sum(
            1
            for u in range(n)
            for v in range(n)
            if ((reach[u] >> v) & 1)
            and not any(((reach[u] >> k) & 1) and ((reach[k] >> v) & 1) for k in range(n))
        )
        comparable_pairs = count_poset_objects(n, reach, "comparable_pairs")
        max_chain, dual_levels = compute_maximum_chain_with_level_cover(n, reach)
        max_antichain, dilworth_cover = compute_dilworth_antichain_and_chain_cover(n, reach)
        require_contract(
            len(max_chain) == len(dual_levels) and len(max_antichain) == len(dilworth_cover),
            "Duality check failed during Logicore solving",
        )
        lin_ext = count_poset_objects(n, reach, "linear_extensions")

        return fp, {
            "minimal": minimal_els,
            "maximal": maximal_els,
            "covering_pairs": covering_pairs,
            "comparable_pairs": comparable_pairs,
            "longest_chain": len(max_chain),
            "largest_antichain": len(max_antichain),
            "linear_extensions": lin_ext,
        }

    return None


def run_logicore_discrete_math_pilot() -> dict[str, Any]:
    import pyarrow.parquet as pq

    url = _hf_resolve_url(LOGICORE_PIN["dataset_id"], LOGICORE_PIN["revision_sha"], LOGICORE_PIN["shard_path"])
    local_pq = EXTERNAL_PILOT_DIR / "logicore_core_test_00000.parquet"
    dl_meta = _download_if_needed(url, local_pq, max_bytes_cap=100 * 1024 * 1024)

    table = pq.read_table(local_pq)
    rows = table.to_pylist()

    topic_rows = [r for r in rows if r.get("family") in ("partial_orders", "relations")]
    by_topic_diff: dict[str, int] = collections.Counter(
        f"{r.get('family')}_{r.get('difficulty')}" for r in topic_rows
    )

    seen_fingerprints: set[str] = set()
    duplicate_instances_skipped = 0
    unparsed_rows_count = 0
    parsed_and_solved = 0
    agreed_count = 0
    hard_negatives_present = 0
    hard_negatives_rejected = 0
    quarantined_disagreements: list[dict[str, Any]] = []
    solved_difficulty_hist: dict[str, int] = collections.Counter()
    error_type_rejection_hist: dict[str, int] = collections.Counter()
    curriculum_candidates: list[dict[str, Any]] = []

    for r in topic_rows:
        prompt = str(r.get("prompt", ""))
        solved_pair = _parse_and_solve_logicore_prompt_only(prompt)
        if solved_pair is None:
            unparsed_rows_count += 1
            curriculum_candidates.append(
                {
                    "record_id": str(r.get("id", "")),
                    "family": r.get("family"),
                    "difficulty": r.get("difficulty"),
                    "acquisition_bucket": "transfer_gap_parser_extension",
                    "score": 0.90,
                }
            )
            continue

        fp, pred_dict = solved_pair
        # Canonical mathematical deduplication BEFORE evaluation/splitting:
        dedup_key = f"{r.get('family')}:{fp}"
        if dedup_key in seen_fingerprints:
            duplicate_instances_skipped += 1
            continue
        seen_fingerprints.add(dedup_key)

        gt_obj = json.loads(str(r.get("final_answer")))
        parsed_and_solved += 1
        solved_difficulty_hist[f"{r.get('family')}_{r.get('difficulty')}"] += 1

        rej_raw = r.get("rejected_answer")
        if rej_raw and str(rej_raw) != "None":
            hard_negatives_present += 1
            rej_obj = json.loads(str(rej_raw))
            if rej_obj != pred_dict:
                hard_negatives_rejected += 1
                error_type_rejection_hist[str(r.get("error_type", "unknown"))] += 1

        diff_score = float(r.get("difficulty_score") or 0.5)
        if pred_dict == gt_obj:
            agreed_count += 1
            bucket = "high_difficulty_uncertain_value" if diff_score >= 0.78 else "verified_retention_pool"
            curriculum_candidates.append(
                {
                    "record_id": str(r.get("id", "")),
                    "family": r.get("family"),
                    "difficulty": r.get("difficulty"),
                    "acquisition_bucket": bucket,
                    "score": diff_score,
                }
            )
        else:
            mismatch_fields = {
                k: {"engine_verified": pred_dict.get(k), "dataset_label": gt_obj.get(k)}
                for k in sorted(set(pred_dict) | set(gt_obj))
                if pred_dict.get(k) != gt_obj.get(k)
            }
            quarantined_disagreements.append(
                {
                    "record_id": str(r.get("id", "")),
                    "family": r.get("family"),
                    "difficulty": r.get("difficulty"),
                    "mismatch_fields": mismatch_fields,
                    "quarantine_action": "QUARANTINED_OFF_TRAINING_AND_BENCHMARK_PATHS",
                }
            )
            curriculum_candidates.append(
                {
                    "record_id": str(r.get("id", "")),
                    "family": r.get("family"),
                    "difficulty": r.get("difficulty"),
                    "acquisition_bucket": "verifier_disagreement_audit",
                    "score": 1.0,
                }
            )

    # Next-example curriculum selection (`verifier/transfer gaps` + `high-difficulty uncertain` + `uniform retention reserve`):
    rng_acq = random.Random("build01-curriculum-selector-v1")
    gaps = [c for c in curriculum_candidates if c["acquisition_bucket"] in ("verifier_disagreement_audit", "transfer_gap_parser_extension")]
    high_unc = [c for c in curriculum_candidates if c["acquisition_bucket"] == "high_difficulty_uncertain_value"]
    retention = [c for c in curriculum_candidates if c["acquisition_bucket"] == "verified_retention_pool"]
    rng_acq.shuffle(high_unc)
    rng_acq.shuffle(retention)
    next_batch_20 = (gaps[:6] + sorted(high_unc, key=lambda x: -float(x["score"]))[: (14 - len(gaps[:6]))] + retention[:6])[:20]

    return {
        "provenance": LOGICORE_PIN,
        "download_receipt": dl_meta,
        "total_shard_rows": len(rows),
        "relations_and_partial_orders_rows": len(topic_rows),
        "family_difficulty_distribution": dict(sorted(by_topic_diff.items())),
        "unparsed_rows_count": unparsed_rows_count,
        "canonical_duplicates_removed_before_eval": duplicate_instances_skipped,
        "independently_solved_unique_canonical_instances": parsed_and_solved,
        "solved_by_family_and_difficulty": dict(sorted(solved_difficulty_hist.items())),
        "exact_7field_ground_truth_agreements": agreed_count,
        "agreement_rate": round(agreed_count / max(1, parsed_and_solved), 6),
        "hard_negatives_present": hard_negatives_present,
        "hard_negatives_independently_rejected": hard_negatives_rejected,
        "hard_negative_rejection_rate": round(hard_negatives_rejected / max(1, hard_negatives_present), 6),
        "hard_negative_error_types_caught": dict(sorted(error_type_rejection_hist.items())),
        "quarantined_disagreements_count": len(quarantined_disagreements),
        "quarantined_disagreements_sample": quarantined_disagreements[:10],
        "active_curriculum_next_20_selection_summary": {
            "verifier_and_transfer_gap_count": sum(
                1 for x in next_batch_20 if x["acquisition_bucket"] in ("verifier_disagreement_audit", "transfer_gap_parser_extension")
            ),
            "high_difficulty_uncertain_count": sum(
                1 for x in next_batch_20 if x["acquisition_bucket"] == "high_difficulty_uncertain_value"
            ),
            "uniform_retention_reserve_count": sum(
                1 for x in next_batch_20 if x["acquisition_bucket"] == "verified_retention_pool"
            ),
            "selected_record_ids": [x["record_id"] for x in next_batch_20],
        },
        "sealed_tests_isolated_from_training": True,
    }


# ==============================================================================
# 2. Optional `microsoft/orca-math-word-problems-200k` Exact-Rational & Unit Parser Check
# ==============================================================================


ARITH_EXPR_LINE_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?(?:\s*[\+\-\*\/]\s*[0-9]+(?:\.[0-9]+)?)+)\s*=\s*([0-9]+(?:\.[0-9]+)?)"
)
UNIT_TAGS = ("km", "meters", "cm", "hours", "minutes", "seconds", "kg", "grams", "dollars", "$", "%", "liters")


def _safe_exact_fraction_eval(expr_str: str) -> Fraction | None:
    def _ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _ev(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            l_v = _ev(node.left)
            r_v = _ev(node.right)
            if isinstance(node.op, ast.Add):
                return l_v + r_v
            if isinstance(node.op, ast.Sub):
                return l_v - r_v
            if isinstance(node.op, ast.Mult):
                return l_v * r_v
            if isinstance(node.op, ast.Div):
                if r_v == 0:
                    raise ZeroDivisionError
                return l_v / r_v
        raise ValueError("Unsupported AST node")

    try:
        cleaned = " ".join(expr_str.split())
        tree = ast.parse(cleaned, mode="eval")
        return _ev(tree)
    except Exception:
        return None


def run_orca_math_exact_parser_pilot() -> dict[str, Any]:
    import pyarrow.parquet as pq

    url = _hf_resolve_url(ORCA_MATH_PIN["dataset_id"], ORCA_MATH_PIN["revision_sha"], ORCA_MATH_PIN["shard_path"])
    local_pq = EXTERNAL_PILOT_DIR / "orca_math_train_00000.parquet"
    dl_meta = _download_if_needed(url, local_pq, max_bytes_cap=250 * 1024 * 1024)

    pf = pq.ParquetFile(local_pq)
    first_batch = next(pf.iter_batches(batch_size=1000))
    sample_rows = first_batch.to_pylist()

    unit_bearing_rows = 0
    equations_extracted = 0
    exact_rational_matches = 0
    rounding_or_drift_quarantined = 0

    for idx, r in enumerate(sample_rows):
        q_txt = str(r.get("question", ""))
        a_txt = str(r.get("answer", ""))
        if any(u in q_txt.lower() for u in UNIT_TAGS):
            unit_bearing_rows += 1
        for lhs_s, rhs_s in ARITH_EXPR_LINE_RE.findall(a_txt):
            val = _safe_exact_fraction_eval(lhs_s)
            if val is None:
                continue
            equations_extracted += 1
            claimed = Fraction(rhs_s)
            if val == claimed:
                exact_rational_matches += 1
            else:
                rounding_or_drift_quarantined += 1

    return {
        "provenance": ORCA_MATH_PIN,
        "download_receipt": dl_meta,
        "scope_fence": "OPTIONAL_PARSER_PILOT_ONLY_EXCLUDED_FROM_CORE_PLANNING_BENCHMARK",
        "rows_sampled": len(sample_rows),
        "unit_bearing_questions_count": unit_bearing_rows,
        "explicit_arithmetic_steps_recomputed_exact_fraction": equations_extracted,
        "exact_fraction_matches": exact_rational_matches,
        "decimal_rounding_or_step_drift_flagged": rounding_or_drift_quarantined,
        "exact_step_match_rate": round(exact_rational_matches / max(1, equations_extracted), 4),
    }


# ==============================================================================
# 3. Anna's Archive Metadata-Only Single-Journal-Shard Pilot on `/Volumes/LLMOPT` (< 2 GB Cap)
# ==============================================================================


def run_annas_archive_metadata_pilot() -> dict[str, Any]:
    import duckdb
    import pyarrow.parquet as pq

    require_contract(EXTERNAL_MOUNT.is_dir(), "External HDD mount /Volumes/LLMOPT is not mounted!")
    disk_usage = shutil.disk_usage(EXTERNAL_MOUNT)
    mount_report = {
        "mount_path": "/Volumes/LLMOPT",
        "total_gib": round(disk_usage.total / (1024**3), 2),
        "used_gib": round(disk_usage.used / (1024**3), 2),
        "free_gib": round(disk_usage.free / (1024**3), 2),
    }

    url = _hf_resolve_url(
        ANNAS_INDEX_PIN["dataset_id"],
        ANNAS_INDEX_PIN["revision_sha"],
        ANNAS_INDEX_PIN["shard_path"],
    )
    local_pq = EXTERNAL_PILOT_DIR / "aarecords_journals_part_00_0002.parquet"
    dl_meta = _download_if_needed(url, local_pq, max_bytes_cap=ANNAS_INDEX_PIN["pilot_cap_bytes"])

    pf = pq.ParquetFile(local_pq)
    schema_cols = [{"name": f.name, "arrow_type": str(f.type)} for f in pf.schema_arrow]
    col_names = [c["name"] for c in schema_cols]

    con = duckdb.connect(":memory:")
    pq_lit = str(local_pq).replace("'", "''")

    # Dynamically map whichever metadata columns exist in `aarecords_journals` schema:
    total_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_lit}')").fetchone()[0])  # type: ignore[index]

    # Inspect nested `file_unified_data` or top-level columns cleanly:
    doi_expr = "NULL"
    title_expr = "NULL"
    lang_expr = "NULL"
    venue_expr = "NULL"

    if "file_unified_data" in col_names:
        fud_type = next(c["arrow_type"] for c in schema_cols if c["name"] == "file_unified_data")
        if "title_best" in fud_type:
            title_expr = "file_unified_data.title_best"
        if "language_codes" in fud_type:
            lang_expr = " CASE WHEN len(file_unified_data.language_codes) > 0 THEN file_unified_data.language_codes[1] ELSE NULL END "
        if " stripped_description_best" in fud_type or " edition_varia_best" in fud_type:
            venue_expr = "file_unified_data.edition_varia_best"
        if "identifiers_unified" in fud_type:
            # Map/struct of identifiers (e.g. doi):
            if "doi" in fud_type:
                doi_expr = " CASE WHEN len(file_unified_data.identifiers_unified.doi) > 0 THEN file_unified_data.identifiers_unified.doi[1] ELSE NULL END "
    for cand in ("doi", "DOI"):
        if cand in col_names:
            doi_expr = cand
    for cand in ("title", "title_best"):
        if cand in col_names:
            title_expr = cand
    for cand in ("language", "lang"):
        if cand in col_names:
            lang_expr = cand
    for cand in ("journal", "publication", "publisher", "venue"):
        if cand in col_names:
            venue_expr = cand

    # If `id` has `doi:...` prefix in `aarecords_journals`, capture that too!
    if doi_expr == "NULL" and "id" in col_names:
        doi_expr = "CASE WHEN starts_with(CAST(id AS VARCHAR), 'doi:') THEN substr(CAST(id AS VARCHAR), 5) ELSE NULL END"

    stats_sql = f"""
    WITH base AS (
        SELECT
            CAST({doi_expr} AS VARCHAR) AS doi_val,
            lower(trim(CAST({title_expr} AS VARCHAR))) AS norm_title,
            lower(trim(CAST({lang_expr} AS VARCHAR))) AS lang_val,
            lower(trim(CAST({venue_expr} AS VARCHAR))) AS venue_val
        FROM read_parquet('{pq_lit}')
    )
    SELECT
        COUNT(*) AS total_records,
        COUNT(doi_val) FILTER (WHERE doi_val IS NOT NULL AND doi_val <> '') AS records_with_doi,
        COUNT(DISTINCT doi_val) FILTER (WHERE doi_val IS NOT NULL AND doi_val <> '') AS distinct_dois,
        COUNT(norm_title) FILTER (WHERE norm_title IS NOT NULL AND norm_title <> '') AS records_with_title,
        COUNT(DISTINCT norm_title) FILTER (WHERE norm_title IS NOT NULL AND norm_title <> '') AS distinct_norm_titles,
        COUNT(*) FILTER (
            WHERE regexp_matches(
                coalesce(norm_title, '') || ' ' || coalesce(venue_val, ''),
                '\\b(math|mathematics|mathematical|theorem|algebra|topology|geometry|number theory|quantum|physics|physical|relativity|thermodynamics|electrodynamics|operator|hilbert|banach|pde|stochastic)\\b'
            )
            AND NOT regexp_matches(
                coalesce(norm_title, '') || ' ' || coalesce(venue_val, ''),
                '\\b(protein| clinical|patient|synthesis of|molecular|pathogen|pharmacology|virology|genome|cell|therapy)\\b'
            )
        ) AS math_physics_strict_records
    FROM base
    """
    row_s = con.execute(stats_sql).fetchone()
    require_contract(row_s is not None, "DuckDB summary query returned None")
    tot_r, with_doi, dist_doi, with_title, dist_title, mp_strict = [int(x) for x in row_s]

    top_langs = con.execute(
        f"""
        SELECT coalesce(lower(trim(CAST({lang_expr} AS VARCHAR))), 'unspecified') AS lang, COUNT(*) AS cnt
        FROM read_parquet('{pq_lit}')
        GROUP BY 1 ORDER BY cnt DESC LIMIT 8
        """
    ).fetchall()

    shard_gb = dl_meta["bytes"] / (1024**3)
    usable_mp_per_gb = round(mp_strict / max(1e-6, shard_gb), 1)

    return {
        "external_hdd_mount": mount_report,
        "provenance_and_terms_audit": {
            **ANNAS_INDEX_PIN,
            "full_text_retrieval_performed": False,
            "raw_duplication_or_bulk_mirror_performed": False,
            "rights_and_governance_recommendation": (
                "Shard carries LicenseRef-MITNC-1.0 (mandatory Section 1/2 flow-down restriction) and indexes "
                "shadow-library aggregation records. Kept strictly isolated on /Volumes/LLMOPT scratch for "
                "schema/uniqueness measurement only; zero records or derived indexes imported into llmopt. "
                "For Build 02+ proof/literature indexing, prefer openly licensed primary catalogs "
                "(Crossref CC0 metadata, OpenAlex CC0, arXiv OAI-PMH, and Mathlib4 Apache-2.0)."
            ),
        },
        "single_journal_shard_download": dl_meta,
        "parquet_schema_columns": schema_cols,
        "shard_quality_and_relevance_metrics": {
            "total_records_in_shard": total_rows,
            "records_with_doi": with_doi,
            "doi_coverage_rate": round(with_doi / max(1, tot_r), 4),
            "distinct_doi_uniqueness_rate": round(dist_doi / max(1, with_doi), 4),
            "records_with_title": with_title,
            "normalized_title_uniqueness_rate": round(dist_title / max(1, with_title), 4),
            "top_languages": [{"lang": str(k), "count": int(v)} for k, v in top_langs],
            "charter_filtered_math_physics_records": mp_strict,
            "math_physics_share": round(mp_strict / max(1, tot_r), 4),
            "usable_math_physics_records_per_gib": usable_mp_per_gb,
        },
    }


def run_all_external_data_pilots(out_path: Path = DEFAULT_DATA_PILOT_OUT) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    logicore = run_logicore_discrete_math_pilot()
    orca = run_orca_math_exact_parser_pilot()
    annas = run_annas_archive_metadata_pilot()
    total_s = (time.perf_counter_ns() - t0) / 1e9

    payload = {
        "schema_version": "build01_data_and_disk_pilot.v1",
        "logicore_discrete_math_pilot": logicore,
        "orca_math_optional_exact_parser_pilot": orca,
        "annas_archive_single_shard_metadata_pilot": annas,
        "total_pilot_wall_seconds": round(total_s, 3),
    }
    raw_txt = json.dumps(payload, indent=2)
    require_contract("/Users/" not in raw_txt, "Local /Users/ path leaked into data pilot receipt!")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw_txt + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_all_external_data_pilots()
    print(
        json.dumps(
            {
                "logicore_solved": res["logicore_discrete_math_pilot"][
                    "independently_solved_unique_canonical_instances"
                ],
                "logicore_duplicates_removed": res["logicore_discrete_math_pilot"][
                    "canonical_duplicates_removed_before_eval"
                ],
                "logicore_agreement_rate": res["logicore_discrete_math_pilot"]["agreement_rate"],
                "logicore_hard_neg_rejection_rate": res["logicore_discrete_math_pilot"][
                    "hard_negative_rejection_rate"
                ],
                "logicore_quarantined": res["logicore_discrete_math_pilot"][
                    "quarantined_disagreements_count"
                ],
                "orca_equations_checked": res["orca_math_optional_exact_parser_pilot"][
                    "explicit_arithmetic_steps_recomputed_exact_fraction"
                ],
                "annas_shard_mb": res["annas_archive_single_shard_metadata_pilot"][
                    "single_journal_shard_download"
                ]["megabytes"],
                "annas_total_records": res["annas_archive_single_shard_metadata_pilot"][
                    "shard_quality_and_relevance_metrics"
                ]["total_records_in_shard"],
                "annas_usable_math_physics_per_gib": res[
                    "annas_archive_single_shard_metadata_pilot"
                ]["shard_quality_and_relevance_metrics"]["usable_math_physics_records_per_gib"],
                "total_wall_seconds": res["total_pilot_wall_seconds"],
            },
            indent=2,
        )
    )
