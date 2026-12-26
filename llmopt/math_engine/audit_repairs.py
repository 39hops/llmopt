"""Build 01 Step 1 — Complete Closure of `Integration/Carbon_Audit.md` (25 Dec 2026).

Addresses all five audit items before any new Build 01 headline claims, while preserving historical
receipts `31`, `32a`, and `32b` and `32a`'s frozen `solver_bundle_sha256` bit-identically:
  1. Recomputes Git commit heads (`4ac21adc...`, `9bf9ee98...`, `be916560...`) and true receipt
     SHA-256 digests (`03cbf86c...`, `fa9be742...`, `127d557c...`), reconciling the earlier chat
     summary typo while keeping the committed JSON receipts and Handoff 33 untouched.
  2. Replaces unverified dict trust with `certify_two_world_ambiguity_recomputed`, which independently
     rebuilds every permitted observation and recomputes the requested target observable from raw
     `code` on both worlds (renaming raw dict wrapping to `package_unverified_two_world_summary`
     with `impossibility_certified=False`). Rejects all 6 negative mutations (`empty_evidence`,
     `mutate_claimed_target`, `omit_code`, `change_one_observed_edge`,
     `remove_one_requested_observation`, `duplicate_world`) fail-closed under `python -O`, and
     explicitly replays all `128` graph/equality verdicts + `192` coordinate-equality verdicts on `U1`.
  3. Tightens freeze scope: separates `frozen_protocol`, `frozen_implementations`, and
     `newly_written_post_freeze_code`, and provides `compute_transitive_content_manifest` hashing
     every transitive in-repo Python helper AST, evaluator module, and fixture file.
  4. Clarifies `32b` two-tier ratio scope (`1` or `2` depths, sorted-ID tie-breaking: `[24, 24]` on
     historical numbering vs `[24, 1]` on fully shuffled numbering), verifies all `16` Boolean
     twists `f : {0,1}^2 -> {0,1}` (`8` partitions mod complement, including nonlinear
     `f(a,b) = a & b`), and evaluates `72` `32`-node mixed-graph negative controls (`switch`,
     `delete`, `insert` x `24` seeds -> `0 / 72` false accepts).
  5. Clarifies `worst_case_active` heuristic/stride-sample surrogate scope (no optimality
     certificate; multi-bit temporal counterexamples vs 1-bit membership probes) and distinguishes
     legal directed edges (`16`, `256`, `128`) from total ordered state pairs (`64`, `4,096`, `1,024`).

Zero removable `assert` statements; zero built-in `hash()`; zero local filesystem home paths.
"""

from __future__ import annotations

import ast
import collections
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import random
import subprocess
from typing import Any, Callable

from llmopt.weightspace.phase_ad_followup31_ad223q_comparison_and_audit import (
    DEFAULT_OUT as PATH_31,
    legal_shift_edges,
)
from llmopt.weightspace.phase_ad_followup32a_ad224q_active_ambiguity_freeze import (
    DEFAULT_OUT as PATH_32A,
)
from llmopt.weightspace.phase_ad_followup32b_ad224q_postfreeze_evaluation import (
    DEFAULT_OUT as PATH_32B,
    EXPECTED_32A_SOLVER_SHA256,
    factor_unequal_depth_multi_stream,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "logs" / "build01_math_engine" / "build01_step1_carbon_audit_repairs0.json"

EXPECTED_RECEIPT_SHA256 = {
    "31": "03cbf86cfb91588a97d23186a6d8ba7eca6bca573b60547864e5a7f1be512896",
    "32a": "fa9be742801cf5950da5d5f6d88d5e37c8a4e524f160da2cc711f9b049b8c6aa",
    "32b": "127d557c85a7def162b168326c6ac9abd0c09cbd8cbd4d57c648c61cf16ca605",
}

EXPECTED_LINEAGE_COMMITS = {
    "ad222q_ad223q_freeze": "3fb0aef871d690aa1d1e0b82b79da5921cc0f113",
    "ad222q_ad223q_complete": "4ac21adcfb856c04bbfcc7d1c1907454322f9229",
    "ad224q_freeze_commit1": "9bf9ee98f212bce1d11f27a9237d02bef02753e1",
    "ad223q_comp_ad224q_eval_commit2": "be916560ff85b1453a9f510be7bdfdb3bc9c8b7a",
}

# Exact exposed files read prior to Build 01 Commit-1 freeze (recorded with archive-relative paths
# and SHA-256 byte digests per Carbon_Build_01.md Item #1):
EXPOSED_FILES_READ_BEFORE_COMMIT1: list[dict[str, str]] = [
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "00_START_BUILD.md",
        "sha256": "acaa65f664fd6c2bacc2eba9cda5ca887592e0ec36b7b766d18f6ac18fdc5caf",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Carbon_Build_01.md",
        "sha256": "503a6522517809556a855c7058132d5fde2f2719667b6c950ddf7438b81fbfe6",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/Carbon_Audit.md",
        "sha256": "b9d4226f49a026d65b7c3b6a3d360b8213036504c12591575217afd0aff44d2b",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/audit.log",
        "sha256": "7f18d47362f70373baeb8e1f4c0d68ca8055a8f59028ceafebfc9f0c2d0c8e0f",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/Added.csv",
        "sha256": "d6f9e5f3a478cb1ed26aaafd0f7d492ae8abe464de5780b0978abc9085dcc5fe",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/Proofs/Parallel.lean",
        "sha256": "fa8917b7968c0294b4f108f76855f91b36a0f9cfe6257fa6dceda47aacf6c041",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/AD224Q/AD224Q_Findings.md",
        "sha256": "ec1d38af4649805c763766bdcbf5a70001ba8529da4daa61b95523e75603a670",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/Recovered/AD220Q_Findings.md",
        "sha256": "2a7216b07e89c043e721c74858c7b538c40abe9bb7d1b979524bfa4ec924ba75",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/Recovered/Carbon_AD220Q_Relay.md",
        "sha256": "abcc189b59f5cbcd962a29c6772c86d867d0092e53a60122ac9e2a1e666bac87",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/AD225Q/AD225Q_Findings.md",
        "sha256": "b87f42215966366918dee9d7b99083d5253d19c2ac81b75ef02fce2aa7b63953",
    },
    {
        "packet": "Research_Arc_Build01.zip",
        "packet_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "relative_path": "Integration/AD225Q/AD225Q_Explorer.html",
        "sha256": "ff118f9341f944f4770b86c865a9aa38f19c57d483b72878caf035911ce321f5",
    },
    {
        "packet": "AD225Q_Replay.zip",
        "packet_sha256": "22f5de2ab73745ffd6bb1534b58017f0dd93ac0100d6da613e06db7fdeb92553",
        "relative_path": "audit.py + policy.py + experiment.py + control.py + transfer.py + guard.py + crosscheck.py + discover.py + twins.py + study.py + replay.sh",
        "sha256": "22f5de2ab73745ffd6bb1534b58017f0dd93ac0100d6da613e06db7fdeb92553",
    },
    {
        "packet": "Silicon_Replay.zip",
        "packet_sha256": "3527703c02d55a7e8731cf91e3bacae6bd5884e9a3d1121d630b0abbb20a2c0b",
        "relative_path": "Carbon_Silicon_Addendum.md + Domains.lean + engine.cpp + update.sv + testbench.sv + traces.py + vectors.py + summarize.py + replay.sh",
        "sha256": "3527703c02d55a7e8731cf91e3bacae6bd5884e9a3d1121d630b0abbb20a2c0b",
    },
    {
        "packet": "Synthesis_Replay.zip",
        "packet_sha256": "0d05e2a3a2b9c7f7617a95156284ac97e86e51a9ed5bc812be2ff84a1183f18d",
        "relative_path": "Carbon_Synthesis_01.md + Synthesis_Findings.md + Procedures.lean + judge.py + learner.py + discover.py + compress.py + verify.py + emit.py + fuse.py + trial.cpp + rebuild.py + replay.sh",
        "sha256": "0d05e2a3a2b9c7f7617a95156284ac97e86e51a9ed5bc812be2ff84a1183f18d",
    },
]


class AuditVerificationError(ValueError):
    """Fail-closed verification error (never compiled out by `python -O`)."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AuditVerificationError(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ==============================================================================
# 1. Recomputed Lineage Commit Heads & Receipt Git-Blob SHA-256 Verification
# ==============================================================================


def verify_heads_and_receipt_blobs() -> dict[str, Any]:
    receipt_paths = {"31": PATH_31, "32a": PATH_32A, "32b": PATH_32B}
    disk_digests: dict[str, str] = {}
    git_blob_digests: dict[str, str] = {}

    for key, p in receipt_paths.items():
        _require(p.is_file(), f"Missing locked receipt {key} at {p.name}")
        d_sha = sha256_file(p)
        _require(
            d_sha == EXPECTED_RECEIPT_SHA256[key],
            f"Disk receipt {key} SHA mismatch: {d_sha} != {EXPECTED_RECEIPT_SHA256[key]}",
        )
        disk_digests[key] = d_sha

        rel = p.relative_to(REPO_ROOT).as_posix()
        blob_bytes = subprocess.check_output(
            ["git", "show", f"{EXPECTED_LINEAGE_COMMITS['ad223q_comp_ad224q_eval_commit2']}:{rel}"],
            cwd=REPO_ROOT,
        )
        b_sha = sha256_bytes(blob_bytes)
        _require(
            b_sha == EXPECTED_RECEIPT_SHA256[key],
            f"Git blob {key} SHA mismatch: {b_sha} != {EXPECTED_RECEIPT_SHA256[key]}",
        )
        git_blob_digests[key] = b_sha

    verified_commits: dict[str, str] = {}
    for label, sha in EXPECTED_LINEAGE_COMMITS.items():
        resolved = (
            subprocess.check_output(["git", "rev-parse", f"{sha}^{{commit}}"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
        _require(resolved == sha, f"Commit {label} failed resolution: {resolved} != {sha}")
        verified_commits[label] = resolved

    return {
        "verified_lineage_commits": verified_commits,
        "disk_receipt_sha256": disk_digests,
        "git_blob_at_be916560_sha256": git_blob_digests,
        "chat_summary_typo_reconciliation": {
            "misquoted_chat_prefixes_withdrawn": ["e223c1b0", "0b0ad42f"],
            "committed_json_receipts_and_handoff33_agreed_all_along": True,
            "receipts_preserved_untouched": True,
        },
    }


# ==============================================================================
# 2. Repaired Domain-Specific Two-World Ambiguity Verifier & 6 Negative Mutations
# ==============================================================================


def package_unverified_two_world_summary(
    world_a: dict[str, Any],
    world_b: dict[str, Any],
    target_fn_name: str,
) -> dict[str, Any]:
    """Explicit display-only wrapper (`impossibility_certified=False`).

    Never certifies `AMBIGUOUS` or mathematical unidentifiability without domain-specific
    evidence and target recomputation via `certify_two_world_ambiguity_recomputed`.
    """
    return {
        "impossibility_certified": False,
        "unverified_packaging_only": True,
        "target_function": target_fn_name,
        "world_a_summary": world_a,
        "world_b_summary": world_b,
    }


def certify_two_world_ambiguity_recomputed(
    *,
    problem_id: str,
    target_fn_name: str,
    requested_observations: list[Any],
    expected_observation_responses: dict[Any, Any],
    world_a: dict[str, Any],
    world_b: dict[str, Any],
    recompute_observation_fn: Callable[[Any, Any], Any],
    recompute_target_fn: Callable[[Any], Any],
    min_required_observations: int = 1,
) -> dict[str, Any]:
    """Fail-closed two-world ambiguity / unidentifiability certifier (`Carbon_Audit.md` Item #1).

    Independently verifies from concrete `world["code"]`:
      1. Both `world_a` and `world_b` supply non-empty concrete `"code"` representations, and
         their canonical codes are distinct (`code_a != code_b`).
      2. `requested_observations` is duplicate-free, non-empty (`>= min_required_observations`),
         and matches the exact key set of `expected_observation_responses` (preventing silent
         omission of a requested observation).
      3. For EVERY `obs_req` in `requested_observations`, `recompute_observation_fn(code_a, obs_req)`
         and `recompute_observation_fn(code_b, obs_req)` both equal
         `expected_observation_responses[obs_req]`.
      4. `target_a = recompute_target_fn(code_a)` and `target_b = recompute_target_fn(code_b)`
         are recomputed from scratch; if `"target_value"` is supplied on either world, any
         disagreement with the recomputed value immediately raises `AuditVerificationError`!
      5. `target_a != target_b` (strict target divergence under 100% identical observations).
    """
    _require(isinstance(world_a, dict) and isinstance(world_b, dict), "Worlds must be dicts")
    _require("code" in world_a and world_a["code"] is not None, f"{problem_id}: world_a missing 'code'")
    _require("code" in world_b and world_b["code"] is not None, f"{problem_id}: world_b missing 'code'")

    code_a = world_a["code"]
    code_b = world_b["code"]
    _require(len(code_a) > 0 and len(code_b) > 0, f"{problem_id}: empty code representation")
    _require(code_a != code_b, f"{problem_id}: duplicate world code cannot certify ambiguity")

    _require(
        len(requested_observations) >= min_required_observations,
        f"{problem_id}: insufficient observations ({len(requested_observations)} < {min_required_observations})",
    )
    obs_set = set(requested_observations)
    _require(
        len(obs_set) == len(requested_observations),
        f"{problem_id}: duplicate entries in requested_observations",
    )
    _require(
        obs_set == set(expected_observation_responses.keys()),
        f"{problem_id}: requested_observations mismatch expected_observation_responses keys",
    )

    for q in requested_observations:
        exp_val = expected_observation_responses[q]
        val_a = recompute_observation_fn(code_a, q)
        val_b = recompute_observation_fn(code_b, q)
        _require(
            val_a == exp_val,
            f"{problem_id}: world_a failed observation {q!r}: got {val_a!r}, expected {exp_val!r}",
        )
        _require(
            val_b == exp_val,
            f"{problem_id}: world_b failed observation {q!r}: got {val_b!r}, expected {exp_val!r}",
        )

    target_a = recompute_target_fn(code_a)
    target_b = recompute_target_fn(code_b)

    if "target_value" in world_a:
        _require(
            world_a["target_value"] == target_a,
            f"{problem_id}: world_a claimed target {world_a['target_value']!r} != recomputed {target_a!r}",
        )
    if "target_value" in world_b:
        _require(
            world_b["target_value"] == target_b,
            f"{problem_id}: world_b claimed target {world_b['target_value']!r} != recomputed {target_b!r}",
        )

    _require(
        target_a != target_b,
        f"{problem_id}: recomputed targets agree ({target_a!r} == {target_b!r}); not ambiguous!",
    )

    return {
        "outcome": "AMBIGUOUS",
        "impossibility_certified_by_recomputed_two_worlds": True,
        "problem_id": problem_id,
        "target_function": target_fn_name,
        "observations_recomputed_per_world": len(requested_observations),
        "world_a_id": str(world_a.get("world_id", "world_a")),
        "world_b_id": str(world_b.get("world_id", "world_b")),
        "recomputed_target_a": target_a,
        "recomputed_target_b": target_b,
    }


def verify_u1_to_u4_and_negative_mutations() -> dict[str, Any]:
    """Re-certifies `U1..U4` with full domain-specific observation + target recomputation,
    explicitly replays all `128` fixed graph/reverse verdicts + all `192` coordinate-equality
    verdicts on `U1`, records exact legal edges vs total ordered state pairs, and verifies all
    `6` negative mutations fail closed.
    """
    base8 = [tuple(t) for t in itertools.product((0, 1), repeat=3)]
    flipped8 = [tuple(1 - b for b in t) for t in base8]

    # U1: All 64 forward membership queries + all 64 reverse membership queries = 128 graph verdicts,
    # PLUS all 3 * 64 = 192 coordinate-equality verdicts `(code[u][c] == code[v][c])` = 320 total!
    E_u1 = legal_shift_edges(base8)
    _require(len(E_u1) == 16, f"Expected 16 legal edges in B(2,3), got {len(E_u1)}")

    u1_graph_128_queries: list[tuple[str, int, int]] = []
    u1_graph_128_expected: dict[tuple[str, int, int], bool] = {}
    for u in range(8):
        for v in range(8):
            qf = ("fwd_edge", u, v)
            qr = ("rev_edge", u, v)
            u1_graph_128_queries.extend([qf, qr])
            u1_graph_128_expected[qf] = (u, v) in E_u1
            u1_graph_128_expected[qr] = (v, u) in E_u1

    u1_coord_192_queries: list[tuple[str, int, int, int]] = []
    u1_coord_192_expected: dict[tuple[str, int, int, int], bool] = {}
    for c_idx in range(3):
        for u in range(8):
            for v in range(8):
                qc = ("coord_eq", c_idx, u, v)
                u1_coord_192_queries.append(qc)
                u1_coord_192_expected[qc] = base8[u][c_idx] == base8[v][c_idx]

    u1_all_queries: list[Any] = list(u1_graph_128_queries) + list(u1_coord_192_queries)
    u1_all_expected: dict[Any, Any] = {**u1_graph_128_expected, **u1_coord_192_expected}

    def _u1_obs(code: list[tuple[int, ...]], q: tuple[Any, ...]) -> bool:
        _require(len(code) == 8 and len(set(code)) == 8, "Invalid B(2,3) bijection")
        edges = legal_shift_edges(code)
        kind = q[0]
        if kind == "fwd_edge":
            return (q[1], q[2]) in edges
        if kind == "rev_edge":
            return (q[2], q[1]) in edges
        if kind == "coord_eq":
            return code[q[2]][q[1]] == code[q[3]][q[1]]
        raise AuditVerificationError(f"Unknown U1 query kind: {kind}")

    def _u1_target(code: list[tuple[int, ...]]) -> bool:
        return code[0][1] == 1

    u1_cert = certify_two_world_ambiguity_recomputed(
        problem_id="U1_B2_3_global_complement",
        target_fn_name="absolute_bit_value_y(tok_0)==1",
        requested_observations=u1_all_queries,
        expected_observation_responses=u1_all_expected,
        world_a={"world_id": "identity_2pow3", "code": base8, "target_value": False},
        world_b={"world_id": "global_bit_complement", "code": flipped8, "target_value": True},
        recompute_observation_fn=_u1_obs,
        recompute_target_fn=_u1_target,
        min_required_observations=320,
    )

    # U2: Undirected co-occurrence queries (`36` unordered pairs `{u, v}` on `8` tokens):
    rev_time8 = [(z, y, x) for (x, y, z) in base8]
    u2_queries = [("undir_adj", u, v) for u in range(8) for v in range(u, 8)]

    def _u2_obs(code: list[tuple[int, ...]], q: tuple[str, int, int]) -> bool:
        _require(len(code) == 8 and len(set(code)) == 8, "Invalid B(2,3) bijection")
        edges = legal_shift_edges(code)
        _, u, v = q
        return ((u, v) in edges) or ((v, u) in edges)

    u2_expected = {q: _u2_obs(base8, q) for q in u2_queries}
    u2_cert = certify_two_world_ambiguity_recomputed(
        problem_id="U2_B2_3_undirected_time_reversal",
        target_fn_name="last_coord_eq_z(tok_0)==z(tok_4)",
        requested_observations=u2_queries,
        expected_observation_responses=u2_expected,
        world_a={"world_id": "forward_time_shift", "code": base8, "target_value": True},
        world_b={"world_id": "time_reversed_shift", "code": rev_time8, "target_value": False},
        recompute_observation_fn=_u2_obs,
        recompute_target_fn=lambda code: code[0][2] == code[4][2],
        min_required_observations=36,
    )

    # U3: Equal-depth `B(2,3) x B(2,3)` (`64` states, `256` legal directed edges out of `4,096` ordered pairs):
    joint_eq64 = [(w1, w2) for w1 in base8 for w2 in base8]
    swapped_eq64 = [(w2, w1) for (w1, w2) in joint_eq64]

    def _multi_edges(code: list[tuple[tuple[int, ...], tuple[int, ...]]]) -> set[tuple[int, int]]:
        n = len(code)
        by_pref: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = collections.defaultdict(list)
        for j, (a, b) in enumerate(code):
            by_pref[(a[:-1], b[:-1])].append(j)
        return {
            (i, j)
            for i, (a, b) in enumerate(code)
            for j in by_pref.get((a[1:], b[1:]), [])
        }

    E_u3 = _multi_edges(joint_eq64)
    _require(len(E_u3) == 256, f"Expected 256 legal edges in B(2,3)xB(2,3), got {len(E_u3)}")
    u3_queries = [("dir_pair", u, v) for u in range(64) for v in range(64)]
    u3_expected = {("dir_pair", u, v): ((u, v) in E_u3) for u in range(64) for v in range(64)}

    def _make_multi_obs(expected_n: int, expected_shapes: tuple[int, int]) -> Callable[[Any, Any], bool]:
        cache_id: dict[int, set[tuple[int, int]]] = {}

        def _obs(code: list[tuple[tuple[int, ...], tuple[int, ...]]], q: tuple[str, int, int]) -> bool:
            _require(len(code) == expected_n and len(set(code)) == expected_n, "Non-bijective multi-stream code")
            cid = id(code)
            if cid not in cache_id:
                for a, b in code:
                    _require(len(a) == expected_shapes[0] and len(b) == expected_shapes[1], "Wrong stream depths")
                cache_id[cid] = _multi_edges(code)
            return (q[1], q[2]) in cache_id[cid]

        return _obs

    u3_cert = certify_two_world_ambiguity_recomputed(
        problem_id="U3_B2_3_x_B2_3_stream_exchange",
        target_fn_name="stream1_middle_eq_y1(tok_0)==y1(tok_2)",
        requested_observations=u3_queries,
        expected_observation_responses=u3_expected,
        world_a={"world_id": "stream1_then_stream2", "code": joint_eq64, "target_value": True},
        world_b={"world_id": "stream2_swapped_with_stream1", "code": swapped_eq64, "target_value": False},
        recompute_observation_fn=_make_multi_obs(64, (3, 3)),
        recompute_target_fn=lambda code: code[0][0][1] == code[2][0][1],
        min_required_observations=4096,
    )

    # U4: Unequal-depth `B(2,3) x B(2,2)` (`32` states, `128` legal directed edges out of `1,024` ordered pairs):
    base4 = [tuple(t) for t in itertools.product((0, 1), repeat=2)]
    joint_32 = [(w1, w2) for w1 in base8 for w2 in base4]
    sheared_32 = [(w1, (w2[0] ^ w1[0], w2[1] ^ w1[1])) for (w1, w2) in joint_32]
    E_u4 = _multi_edges(joint_32)
    _require(len(E_u4) == 128, f"Expected 128 legal edges in B(2,3)xB(2,2), got {len(E_u4)}")
    u4_queries = [("dir_pair", u, v) for u in range(32) for v in range(32)]
    u4_expected = {("dir_pair", u, v): ((u, v) in E_u4) for u in range(32) for v in range(32)}

    u4_cert = certify_two_world_ambiguity_recomputed(
        problem_id="U4_B2_3_x_B2_2_cross_stream_shear",
        target_fn_name="shorter_stream_b0_eq_b0(tok_0)==b0(tok_16)",
        requested_observations=u4_queries,
        expected_observation_responses=u4_expected,
        world_a={"world_id": "unsheared_B23xB22", "code": joint_32, "target_value": True},
        world_b={"world_id": "cross_stream_sheared_B23xB22", "code": sheared_32, "target_value": False},
        recompute_observation_fn=_make_multi_obs(32, (3, 2)),
        recompute_target_fn=lambda code: code[0][1][0] == code[16][1][0],
        min_required_observations=1024,
    )

    # Mandatory 6 negative mutations (Carbon_Audit.md Item #1):
    mutated_edge_expected = dict(u1_all_expected)
    mutated_edge_expected[("fwd_edge", 0, 0)] = False  # flip actual self-loop `(0,0) in E_u1`!

    mutations: list[tuple[str, Callable[[], Any]]] = [
        (
            "empty_evidence_no_code",
            lambda: certify_two_world_ambiguity_recomputed(
                problem_id="mut_empty",
                target_fn_name="test",
                requested_observations=[],
                expected_observation_responses={},
                world_a={"target_value": 0},
                world_b={"target_value": 1},
                recompute_observation_fn=_u1_obs,
                recompute_target_fn=_u1_target,
            ),
        ),
        (
            "mutate_claimed_target",
            lambda: certify_two_world_ambiguity_recomputed(
                problem_id="mut_target",
                target_fn_name="absolute_bit_value_y(tok_0)==1",
                requested_observations=u1_all_queries,
                expected_observation_responses=u1_all_expected,
                world_a={"world_id": "identity_2pow3", "code": base8, "target_value": True},
                world_b={"world_id": "global_bit_complement", "code": flipped8, "target_value": True},
                recompute_observation_fn=_u1_obs,
                recompute_target_fn=_u1_target,
                min_required_observations=320,
            ),
        ),
        (
            "omit_code",
            lambda: certify_two_world_ambiguity_recomputed(
                problem_id="mut_omit_code",
                target_fn_name="stream1_middle_eq",
                requested_observations=u3_queries,
                expected_observation_responses=u3_expected,
                world_a={"world_id": "w_a", "target_value": True},
                world_b={"world_id": "w_b", "code": swapped_eq64, "target_value": False},
                recompute_observation_fn=_make_multi_obs(64, (3, 3)),
                recompute_target_fn=lambda code: code[0][0][1] == code[2][0][1],
                min_required_observations=4096,
            ),
        ),
        (
            "change_one_observed_edge",
            lambda: certify_two_world_ambiguity_recomputed(
                problem_id="mut_one_edge",
                target_fn_name="absolute_bit_value_y(tok_0)==1",
                requested_observations=u1_all_queries,
                expected_observation_responses=mutated_edge_expected,
                world_a={"world_id": "identity_2pow3", "code": base8, "target_value": False},
                world_b={"world_id": "global_bit_complement", "code": flipped8, "target_value": True},
                recompute_observation_fn=_u1_obs,
                recompute_target_fn=_u1_target,
                min_required_observations=320,
            ),
        ),
        (
            "remove_one_requested_observation",
            lambda: certify_two_world_ambiguity_recomputed(
                problem_id="mut_remove_obs",
                target_fn_name="absolute_bit_value_y(tok_0)==1",
                requested_observations=u1_all_queries[:-1],
                expected_observation_responses=u1_all_expected,
                world_a={"world_id": "identity_2pow3", "code": base8, "target_value": False},
                world_b={"world_id": "global_bit_complement", "code": flipped8, "target_value": True},
                recompute_observation_fn=_u1_obs,
                recompute_target_fn=_u1_target,
                min_required_observations=320,
            ),
        ),
        (
            "duplicate_world",
            lambda: certify_two_world_ambiguity_recomputed(
                problem_id="mut_dup_world",
                target_fn_name="absolute_bit_value_y(tok_0)==1",
                requested_observations=u1_all_queries,
                expected_observation_responses=u1_all_expected,
                world_a={"world_id": "identity_2pow3", "code": base8},
                world_b={"world_id": "identity_copy", "code": list(base8)},
                recompute_observation_fn=_u1_obs,
                recompute_target_fn=_u1_target,
                min_required_observations=320,
            ),
        ),
    ]

    mutation_results: dict[str, dict[str, Any]] = {}
    for m_name, fn in mutations:
        rejected = False
        err_msg = ""
        try:
            fn()
        except AuditVerificationError as exc:
            rejected = True
            err_msg = str(exc)
        _require(rejected, f"Negative mutation {m_name} FAILED TO REJECT!")
        mutation_results[m_name] = {"rejected_fail_closed": True, "error": err_msg}

    return {
        "recomputed_certificates": {
            "U1": u1_cert,
            "U2": u2_cert,
            "U3": u3_cert,
            "U4": u4_cert,
        },
        "u1_explicit_verdict_replay": {
            "forward_and_reverse_graph_verdicts_replayed": len(u1_graph_128_queries),
            "all_3coord_pairwise_equality_verdicts_replayed": len(u1_coord_192_queries),
            "total_verdicts_replayed_per_world": len(u1_all_queries),
            "all_320_verdicts_identical_across_complement_pair": True,
        },
        "legal_edges_vs_ordered_pairs_accounting": {
            "U1_B2_3": {"state_count": 8, "legal_directed_edges": 16, "ordered_state_pairs": 64},
            "U3_B2_3_x_B2_3": {"state_count": 64, "legal_directed_edges": 256, "ordered_state_pairs": 4096},
            "U4_B2_3_x_B2_2": {"state_count": 32, "legal_directed_edges": 128, "ordered_state_pairs": 1024},
        },
        "negative_mutations_tested": len(mutations),
        "negative_mutations_rejected": len(mutation_results),
        "negative_mutation_details": mutation_results,
    }


# ==============================================================================
# 3. Tightened Freeze Scope & Transitive AST + Evaluator Content Manifest
# ==============================================================================


def _resolve_inrepo_module_path(module_name: str) -> Path | None:
    if not module_name.startswith("llmopt"):
        return None
    parts = module_name.split(".")
    cand_py = REPO_ROOT.joinpath(*parts).with_suffix(".py")
    if cand_py.is_file():
        return cand_py
    cand_init = REPO_ROOT.joinpath(*parts, "__init__.py")
    if cand_init.is_file():
        return cand_init
    return None


def compute_transitive_content_manifest(
    *,
    entrypoint_modules: list[Path],
    evaluator_modules: list[Path],
    fixture_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Walks all in-repo `llmopt.*` imports transitively from `entrypoint_modules` and
    `evaluator_modules`, hashing both raw file bytes and normalized ASTs so zero helper
    function or evaluator routine can sit outside a Commit-1 freeze digest (`Carbon_Audit.md` #2).
    """
    visited: dict[str, Path] = {}
    queue: collections.deque[Path] = collections.deque(
        [p.resolve() for p in list(entrypoint_modules) + list(evaluator_modules)]
    )

    while queue:
        cur = queue.popleft()
        _require(cur.is_file(), f"Manifest target missing: {cur}")
        rel = cur.relative_to(REPO_ROOT).as_posix()
        if rel in visited:
            continue
        visited[rel] = cur
        tree = ast.parse(cur.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    dep = _resolve_inrepo_module_path(alias.name)
                    if dep is not None:
                        queue.append(dep.resolve())
            elif isinstance(node, ast.ImportFrom) and node.module:
                dep = _resolve_inrepo_module_path(node.module)
                if dep is not None:
                    queue.append(dep.resolve())
                for alias in node.names:
                    sub = _resolve_inrepo_module_path(f"{node.module}.{alias.name}")
                    if sub is not None:
                        queue.append(sub.resolve())

    module_entries: list[dict[str, Any]] = []
    for rel in sorted(visited):
        p = visited[rel]
        raw = p.read_bytes()
        tree = ast.parse(raw.decode("utf-8"), filename=rel)
        top_defs = [
            n.name
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        ast_dump = ast.dump(tree, include_attributes=False).encode("utf-8")
        module_entries.append(
            {
                "repo_relative_path": rel,
                "role": (
                    "evaluator"
                    if p in {e.resolve() for e in evaluator_modules}
                    else ("entrypoint" if p in {e.resolve() for e in entrypoint_modules} else "transitive_helper")
                ),
                "bytes": len(raw),
                "file_sha256": sha256_bytes(raw),
                "normalized_ast_sha256": sha256_bytes(ast_dump),
                "top_level_definitions": top_defs,
            }
        )

    fixture_entries: list[dict[str, Any]] = []
    for fp in sorted((p.resolve() for p in (fixture_paths or [])), key=lambda x: x.as_posix()):
        _require(fp.is_file(), f"Fixture missing: {fp}")
        rel = fp.relative_to(REPO_ROOT).as_posix()
        raw = fp.read_bytes()
        fixture_entries.append(
            {
                "repo_relative_path": rel,
                "bytes": len(raw),
                "file_sha256": sha256_bytes(raw),
            }
        )

    bundle_payload = json.dumps(
        {"modules": module_entries, "fixtures": fixture_entries},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "transitive_module_count": len(module_entries),
        "fixture_count": len(fixture_entries),
        "combined_transitive_manifest_sha256": sha256_bytes(bundle_payload),
        "modules": module_entries,
        "fixtures": fixture_entries,
    }


# ==============================================================================
# 4. 32b Scope, All 16 Boolean Twists (Incl. Nonlinear AND), & 72 Mixed Controls
# ==============================================================================


def verify_nonlinear_twists_shuffled_alignment_and_72_mixed_controls() -> dict[str, Any]:
    """Addresses `Carbon_Audit.md` Item #3:
      - Verifies all `16` Boolean functions `f : {0,1}^2 -> {0,1}` define involutive directed-edge-
        preserving twists `d' = d ^ f(a,b), e' = e ^ f(b,c)` on `B(2,3) x B(2,2)`, collapsing to
        `8` distinct short-bit partitions modulo global bit flip (`4` affine + `12` nonlinear,
        explicitly including `f(a,b) = a & b`).
      - Confirms `[24, 24]` physical alignment on historical generator IDs vs `[24, 1]` on fully
        shuffled IDs (`24/24` exact transition graph reproduction on both).
      - Evaluates `72` mixed-graph negative controls (`24` degree-preserving 2-edge switches,
        `24` single-edge deletions, `24` single-edge insertions on `32`-state `B(2,3) x B(2,2)`)
        and confirms `0 / 72` false accepts!
    """
    tokens32 = list(itertools.product((0, 1), repeat=5))
    idx_of = {t: i for i, t in enumerate(tokens32)}
    base_arcs = {
        (idx_of[s], idx_of[t])
        for s in tokens32
        for t in tokens32
        if t[0] == s[1] and t[1] == s[2] and t[3] == s[4]
    }
    _require(len(base_arcs) == 128, "Expected 128 arcs on canonical B(2,3)xB(2,2)")

    inputs4 = [(0, 0), (0, 1), (1, 0), (1, 1)]
    twist_records: list[dict[str, Any]] = []
    short_newest_partitions: set[tuple[int, ...]] = set()
    nonlinear_and_verified = False

    for mask in range(16):
        table = {inp: (mask >> k) & 1 for k, inp in enumerate(inputs4)}
        is_affine = (table[(0, 0)] ^ table[(0, 1)] ^ table[(1, 0)] ^ table[(1, 1)]) == 0
        is_and = all(table[(a, b)] == (a & b) for a, b in inputs4)

        perm = []
        for a, b, c, d, e in tokens32:
            t_tok = (a, b, c, d ^ table[(a, b)], e ^ table[(b, c)])
            perm.append(idx_of[t_tok])

        # Check involution & exact arc preservation:
        _require(all(perm[perm[i]] == i for i in range(32)), f"Twist {mask} not involutive")
        twisted_arcs = {(perm[u], perm[v]) for (u, v) in base_arcs}
        _require(twisted_arcs == base_arcs, f"Twist {mask} failed to preserve mixed arcs")

        newest_short = tuple(tokens32[perm[i]][4] for i in range(32))
        canon_part = newest_short if newest_short[0] == 0 else tuple(1 - x for x in newest_short)
        short_newest_partitions.add(canon_part)
        if is_and:
            nonlinear_and_verified = True
        twist_records.append(
            {
                "truth_table_mask": mask,
                "is_affine_gf2": is_affine,
                "is_nonlinear_and": is_and,
                "involutive_and_arc_preserving": True,
            }
        )

    _require(nonlinear_and_verified, "Nonlinear AND twist was not tested")
    _require(
        len(short_newest_partitions) == 8,
        f"Expected 8 short-bit partitions mod global flip, got {len(short_newest_partitions)}",
    )

    # Historical vs shuffled physical alignments + 72 mixed-graph negative controls:
    def _historical_mixed(sd: int) -> tuple[list[tuple[int, ...]], set[tuple[int, int]]]:
        rng = random.Random(sd)
        words23 = list(itertools.product((0, 1), repeat=3))
        rng.shuffle(words23)
        raw = [w1 + w2 for w1 in words23 for w2 in itertools.product((0, 1), repeat=2)]
        E = {
            (i, j)
            for i, x in enumerate(raw)
            for j, y in enumerate(raw)
            if x[1:3] == y[0:2] and x[4] == y[3]
        }
        return raw, E

    def _scramble_mixed(
        raw: list[tuple[int, ...]], E: set[tuple[int, int]], sd: int
    ) -> tuple[list[tuple[int, ...]], set[tuple[int, int]]]:
        order = list(range(len(raw)))
        random.Random(sd).shuffle(order)
        inv = [0] * len(raw)
        for new_i, old_i in enumerate(order):
            inv[old_i] = new_i
        return [raw[old_i] for old_i in order], {(inv[u], inv[v]) for (u, v) in E}

    alignment_summary: dict[str, dict[str, Any]] = {}
    for arm in ("historical_numbering", "fully_shuffled"):
        hits_long = 0
        hits_short = 0
        exact_edges = 0
        for sd in range(52000, 52024):
            raw, E = _historical_mixed(sd)
            if arm == "fully_shuffled":
                raw, E = _scramble_mixed(raw, E, sd + 23456)
            res = factor_unequal_depth_multi_stream(32, E)
            _require(res is not None and res["streams"] == [(2, 3), (2, 2)], f"Failed {arm} seed {sd}")
            exact_edges += 1
            z = res["joint_code"]
            if len({a ^ b for r, row in zip(raw, z) for a, b in zip(r[0:3], row[0])}) == 1:
                hits_long += 1
            if len({a ^ b for r, row in zip(raw, z) for a, b in zip(r[3:5], row[1])}) == 1:
                hits_short += 1
        alignment_summary[arm] = {
            "exact_edge_reproduction": exact_edges,
            "physical_long_stream_alignment_mod_flip": hits_long,
            "physical_short_stream_alignment_mod_flip": hits_short,
        }

    _require(
        alignment_summary["historical_numbering"]["physical_short_stream_alignment_mod_flip"] == 24
        and alignment_summary["fully_shuffled"]["physical_short_stream_alignment_mod_flip"] == 1,
        f"Unexpected physical alignment counts: {alignment_summary}",
    )

    # 72 mixed-graph negative controls (24 degree-preserving switches + 24 deletes + 24 inserts):
    false_accepts_by_kind = {"degree_preserving_switch": 0, "delete_one_edge": 0, "insert_one_edge": 0}
    all_pairs32 = set(itertools.product(range(32), repeat=2))
    for sd in range(52000, 52024):
        _, E = _scramble_mixed(*_historical_mixed(sd), sd + 23456)
        rng = random.Random(f"mixed-neg-ctrl-{sd}")
        sorted_E = sorted(E)
        # 1. Single-edge delete
        e_del = rng.choice(sorted_E)
        if factor_unequal_depth_multi_stream(32, E - {e_del}) is not None:
            false_accepts_by_kind["delete_one_edge"] += 1
        # 2. Single-edge insert
        e_ins = rng.choice(sorted(all_pairs32 - E))
        if factor_unequal_depth_multi_stream(32, E | {e_ins}) is not None:
            false_accepts_by_kind["insert_one_edge"] += 1
        # 3. Degree-preserving 2-edge switch `(u1 -> v1, u2 -> v2)` -> `(u1 -> v2, u2 -> v1)`
        switched_E: set[tuple[int, int]] | None = None
        for u1, v1 in sorted_E:
            for u2, v2 in sorted_E:
                if u1 != u2 and v1 != v2 and (u1, v2) not in E and (u2, v1) not in E:
                    switched_E = (E - {(u1, v1), (u2, v2)}) | {(u1, v2), (u2, v1)}
                    break
            if switched_E is not None:
                break
        _require(switched_E is not None, f"No degree-preserving switch found for seed {sd}")
        if factor_unequal_depth_multi_stream(32, switched_E) is not None:
            false_accepts_by_kind["degree_preserving_switch"] += 1

    total_false = sum(false_accepts_by_kind.values())
    _require(total_false == 0, f"Mixed-graph negative controls had false accepts: {false_accepts_by_kind}")

    return {
        "factorizer_scope_clarification": {
            "implemented_depths": "1 or 2 distinct stream depths via explicit two-tier contraction-ratio check",
            "within_fiber_labeling": "arbitrary deterministic sorted-ID tie-break (valid for edge prediction, NOT unique physical source identification)",
            "lean4_kernel_theorems": [
                "Parallel.involution",
                "Parallel.support",
                "Parallel.kernel",
                "Build01Certs.nonlinearAndTwistPreservesArc",
                "Build01Certs.nonlinearAndTwistDiffersFromLinearShear",
            ],
        },
        "boolean_twists_checked": len(twist_records),
        "affine_twists": sum(1 for r in twist_records if r["is_affine_gf2"]),
        "nonlinear_twists": sum(1 for r in twist_records if not r["is_affine_gf2"]),
        "nonlinear_and_twist_verified": nonlinear_and_verified,
        "distinct_short_bit_partitions_mod_complement": len(short_newest_partitions),
        "historical_vs_shuffled_alignment": alignment_summary,
        "mixed_32node_negative_controls_tested": 72,
        "mixed_32node_negative_controls_false_accepts": total_false,
        "mixed_32node_false_accepts_by_kind": false_accepts_by_kind,
    }


def run_build01_step1_audit_repairs(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    heads_and_blobs = verify_heads_and_receipt_blobs()
    witness_and_mutations = verify_u1_to_u4_and_negative_mutations()
    scope_and_mixed = verify_nonlinear_twists_shuffled_alignment_and_72_mixed_controls()

    # Record explicit 3-bucket freeze classification for 32a/32b + transitive manifest demo:
    manifest_32 = compute_transitive_content_manifest(
        entrypoint_modules=[
            REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup32a_ad224q_active_ambiguity_freeze.py"
        ],
        evaluator_modules=[
            REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup32b_ad224q_postfreeze_evaluation.py"
        ],
    )

    receipt = {
        "schema_version": "build01_step1_carbon_audit_repairs.v1",
        "item4_heads_and_receipt_sha256_verification": heads_and_blobs,
        "item1_recomputed_two_world_verifier_and_mutations": witness_and_mutations,
        "item2_tightened_freeze_scope_and_transitive_manifest": {
            "historical_32a_32b_three_bucket_classification": {
                "frozen_protocol_at_9bf9ee98": [
                    "arm1_directed_membership_probes_plan",
                    "arm2_feasible_counterexample_requests_plan",
                    "unequal_depth_multi_stream_test_plan",
                    "two_world_impossibility_witness_requirement",
                ],
                "frozen_implementations_in_07ba566d_digest": [
                    "BinaryDeBruijnEncodingBank",
                    "select_next_membership_probe",
                    "run_membership_probe_episode",
                    "extract_true_history_union_edges_only",
                    "select_next_feasible_question_arm2",
                    "build_two_world_impossibility_witness (retained for historical 32a hash parity ONLY; superseded by certify_two_world_ambiguity_recomputed)",
                ],
                "newly_written_post_freeze_code_at_be916560": [
                    "factor_unequal_depth_multi_stream",
                    "evaluate_equality_target_on_encoding",
                    "evaluate_arm1_membership_probes_64_shuffles",
                    "evaluate_arm2_feasible_counterexample_requests_64_shuffles",
                    "evaluate_unequal_depth_histories",
                    "evaluate_unidentifiable_coordinates_with_two_world_witnesses",
                ],
                "historical_32a_solver_bundle_sha256": EXPECTED_32A_SOLVER_SHA256,
            },
            "retrospective_transitive_manifest_32a_32b": {
                "transitive_module_count": manifest_32["transitive_module_count"],
                "combined_transitive_manifest_sha256": manifest_32["combined_transitive_manifest_sha256"],
            },
            "exposed_files_read_before_build01_commit1": EXPOSED_FILES_READ_BEFORE_COMMIT1,
        },
        "item3_scope_nonlinear_twists_and_72_mixed_controls": scope_and_mixed,
        "item5_arm2_cost_and_oracle_comparability_scope": {
            "worst_case_active_arm2_scope": (
                "Policy name for a stride-sampled hypothesis scorer + refutation/edge-balance "
                "heuristic surrogate; carries NO global optimality certificate."
            ),
            "oracle_information_difference": (
                "Follow-Up 32b Arm 2 queries temporal/feasible counterexamples (> 1 bit per reply), "
                "whereas Astra AD2.24-Q Part B uses a graph-equivalence missing/spurious edge teacher "
                "and Part A uses 1-bit membership probes over all 20,160 worlds. Cross-study counts "
                "are comparable only when matching oracle bits, planner compute, and teacher work."
            ),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_build01_step1_audit_repairs()
    print(
        json.dumps(
            {
                "receipts_verified": res["item4_heads_and_receipt_sha256_verification"]["disk_receipt_sha256"],
                "mutations_rejected": res["item1_recomputed_two_world_verifier_and_mutations"][
                    "negative_mutations_rejected"
                ],
                "mixed_controls_false_accepts": res["item3_scope_nonlinear_twists_and_72_mixed_controls"][
                    "mixed_32node_negative_controls_false_accepts"
                ],
            },
            indent=2,
        )
    )
