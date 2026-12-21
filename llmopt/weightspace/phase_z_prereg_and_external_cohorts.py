"""Stage 2 (Commit 4): Pre-Scoring Protocols & External Sealed Cohorts for Phase Z (Z1-Z17).

Emits BEFORE confirmation scoring:
  - `docs/preregs/phase-z-full-relay-2026-12-21z.json`
  - `logs/research_2026_12_21z/phase_z_external_sealed_cohorts_manifest0.json`

Seals three strictly separated evaluation assets:
  1. `external_graph_cohort_z_v1` (inaccessible to Z2 proposer until frozen on 5v train):
       - `6v_9e_external`: 6-vertex rooted digraph collision pairs with exactly 9 edges;
       - `7v_le8e_external`: 7-vertex rooted digraph collision pairs with <= 8 edges;
       - `anon_stdlib_import_subgraphs`: anonymized rooted k-hop neighborhoods from stdlib modules.
  2. `z13_sealed_balanced_lm_confirm_v1` (balanced prose + code confirmation split):
       - >= 16 untouched licensed prose `.md` docs + >= 16 untouched licensed code `.py` docs;
       - 0 exact file SHA-256 collisions, 0 exact 32-token span collisions, and exact stride-1
         5-word Jaccard < 0.25 against ALL v3 train/val/test, Y0 24-doc holdout, Y9 16-doc
         confirm split, and pairwise within `z13_sealed_balanced_lm_confirm_v1`;
       - freezes vocab=2048, 5 paired seeds (101..505), checkpoints (60, 160, 640, 1280 + 10s wall),
         all 8 Y9 arms + byte-matched dense/low-rank comparators, and the Holm-Bonferroni family.
  3. `z17_integrated_challenge_protocol_v1`:
       - 8 unfamiliar mixed episodes, cost table, decision log schema, 5 baselines, 6 ablations.
"""

from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_v3_joint_exported_triad import (
    _doc_5word_shingle_hashes,
    build_or_load_v3_sealed_corpus,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PREREG_PATH = REPO_ROOT / "docs" / "preregs" / "phase-z-full-relay-2026-12-21z.json"
MANIFEST_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z_external_sealed_cohorts_manifest0.json"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _walk_traces(g: list[list[int]], h: int = 12) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n = len(g)
    x = [0] * n
    x[0] = 1
    rr: list[int] = []
    tt: list[int] = []
    for _ in range(h):
        rr.append(x[0])
        tt.append(sum(x))
        nx = [0] * n
        for u in range(n):
            xu = x[u]
            if xu:
                for v in g[u]:
                    nx[v] += xu
        x = nx
    return tuple(rr), tuple(tt)


def _passive_sig(g: list[list[int]]) -> tuple[Any, ...]:
    n = len(g)
    ind = [0] * n
    for r in g:
        for v in r:
            ind[v] += 1
    rr, tt = _walk_traces(g, 12)
    return (rr, tt, tuple(sorted(len(r) for r in g)), tuple(sorted(ind)))


def _encode_adj(g: list[list[int]]) -> int:
    n = len(g)
    bits = 0
    for u, nbrs in enumerate(g):
        for v in nbrs:
            bits |= 1 << (n * u + v)
    return bits


def _all_reachable_from_root(g: list[list[int]]) -> bool:
    vis = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in g[u]:
            if v not in vis:
                vis.add(v)
                stack.append(v)
    return len(vis) == len(g)


def _mine_collision_pairs(
    n_vertices: int,
    exact_edges: int | None,
    max_edges: int,
    *,
    n_samples: int,
    seed: str,
    max_pairs: int = 64,
) -> dict[str, Any]:
    """Deterministically sample rooted simple digraphs (no self-loops, all reachable) and find passive-sig collisions."""
    rng = random.Random(seed)
    all_possible = [(u, v) for u in range(n_vertices) for v in range(n_vertices) if u != v]
    buckets: dict[tuple[Any, ...], dict[int, list[list[int]]]] = defaultdict(dict)
    seen_graphs: set[int] = set()
    for _ in range(n_samples):
        m = exact_edges if exact_edges is not None else rng.randint(n_vertices - 1, max_edges)
        edges = rng.sample(all_possible, m)
        g: list[list[int]] = [[] for _ in range(n_vertices)]
        for u, v in edges:
            g[u].append(v)
        for r in g:
            r.sort()
        if not _all_reachable_from_root(g):
            continue
        code = _encode_adj(g)
        if code in seen_graphs:
            continue
        seen_graphs.add(code)
        sig = _passive_sig(g)
        buckets[sig][code] = g

    pairs: list[list[int]] = []
    # Deduplicate rooted-isomorphic collisions via quick degree/adj signature canonicalization
    for sig, grp in sorted(buckets.items(), key=lambda kv: min(kv[1].keys())):
        if len(grp) < 2:
            continue
        codes = sorted(grp.keys())
        for i in range(len(codes)):
            for j in range(i + 1, len(codes)):
                # Quick skip of obvious relabelings with identical multisets of (outdeg, indeg, A^2_0)
                ga, gb = grp[codes[i]], grp[codes[j]]
                # Ensure not rooted isomorphic (check only for small n<=7 when feasible via neighbor degree tuple)
                da = sorted((len(ga[u]), sum(1 for r in ga if u in r)) for u in range(1, n_vertices))
                db = sorted((len(gb[u]), sum(1 for r in gb if u in r)) for u in range(1, n_vertices))
                if da != db:
                    continue
                # Full check for n<=7 rooted isomorphism using exact backtracking by degree color
                def _color_iso(g1: list[list[int]], g2: list[list[int]]) -> bool:
                    def col(g: list[list[int]]) -> list[tuple[int, int, int]]:
                        ind = [0] * n_vertices
                        for r in g:
                            for v in r:
                                ind[v] += 1
                        return [(int(u == 0), len(g[u]), ind[u]) for u in range(n_vertices)]
                    c1, c2 = col(g1), col(g2)
                    if sorted(c1) != sorted(c2):
                        return False
                    by_c2: dict[tuple[int, int, int], list[int]] = defaultdict(list)
                    for u in range(n_vertices):
                        by_c2[c2[u]].append(u)
                    order = sorted(range(1, n_vertices), key=lambda u: len(by_c2[c1[u]]))
                    mp = {0: 0}
                    used = {0}
                    def bt(idx: int) -> bool:
                        if idx == len(order):
                            return all(sorted(mp[v] for v in g1[u]) == sorted(g2[mp[u]]) for u in range(n_vertices))
                        u = order[idx]
                        for cand in by_c2[c1[u]]:
                            if cand not in used:
                                mp[u] = cand
                                used.add(cand)
                                if bt(idx + 1):
                                    return True
                                used.remove(cand)
                                del mp[u]
                        return False
                    return bt(0)
                if not _color_iso(ga, gb):
                    pairs.append([codes[i], codes[j]])
                    if len(pairs) >= max_pairs:
                        break
            if len(pairs) >= max_pairs:
                break
        if len(pairs) >= max_pairs:
            break
    return {
        "n_vertices": n_vertices,
        "exact_edges": exact_edges,
        "max_edges": max_edges,
        "n_samples_drawn": n_samples,
        "n_unique_reachable_graphs": len(seen_graphs),
        "n_collision_pairs_sealed": len(pairs),
        "pairs": pairs,
    }


def _extract_anon_stdlib_subgraphs() -> list[dict[str, Any]]:
    """Extract anonymized rooted k-hop neighborhoods (integer IDs 0..m-1) from Python stdlib."""
    target_mods = ["ast", "fractions", "decimal", "collections", "zipfile", "email"]
    out: list[dict[str, Any]] = []
    for mod_name in target_mods:
        spec = importlib.util.find_spec(mod_name)
        if spec is None or not spec.origin:
            continue
        src_p = Path(spec.origin)
        if src_p.is_dir() or src_p.name == "__init__.py":
            pkg_dir = src_p.parent
            files = sorted(pkg_dir.glob("*.py"))[:12]
        else:
            files = [src_p]
        # Build intra-file function call digraph (anonymized!)
        nodes: list[str] = []
        idx_map: dict[str, int] = {}
        edges_by_name: dict[str, set[str]] = defaultdict(set)
        for fp in files:
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            for fn in ast.walk(tree):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nm = f"{fp.stem}:{fn.name}"
                    if nm not in idx_map:
                        idx_map[nm] = len(nodes)
                        nodes.append(nm)
        for fp in files:
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            local_fns = {fn.name: f"{fp.stem}:{fn.name}" for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))}
            for fn in ast.walk(tree):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    src_nm = f"{fp.stem}:{fn.name}"
                    for sub in ast.walk(fn):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in local_fns:
                            tgt_nm = local_fns[sub.func.id]
                            if tgt_nm != src_nm:
                                edges_by_name[src_nm].add(tgt_nm)
        # Pick highest-reach rooted 8-node (max 10 nodes) anonymized subgraph
        best_sub: list[int] = []
        for root_nm in nodes:
            vis = [root_nm]
            seen = {root_nm}
            q_idx = 0
            while q_idx < len(vis) and len(vis) < 8:
                cur = vis[q_idx]
                q_idx += 1
                for nxt in sorted(edges_by_name[cur]):
                    if nxt not in seen and len(vis) < 8:
                        seen.add(nxt)
                        vis.append(nxt)
            if len(vis) > len(best_sub):
                best_sub = vis
        if len(best_sub) >= 4:
            mp = {nm: i for i, nm in enumerate(best_sub)}
            adj = [sorted(mp[v] for v in edges_by_name[u] if v in mp) for u in best_sub]
            out.append({
                "cohort_id": f"stdlib_{mod_name}_anon",
                "n_vertices": len(adj),
                "n_edges": sum(len(r) for r in adj),
                "adjacency": adj,
                "sha256": _sha256_bytes(json.dumps(adj).encode()),
            })
    return out


def _token_32grams(toks: list[int]) -> set[tuple[int, ...]]:
    if len(toks) < 32:
        return set()
    return {tuple(toks[i : i + 32]) for i in range(0, len(toks) - 31)}


def _build_z13_balanced_confirm_manifest() -> dict[str, Any]:
    """Seal >= 16 untouched licensed prose + >= 16 untouched licensed code docs with 3-layer deduplication."""
    corpus = build_or_load_v3_sealed_corpus(REPO_ROOT, REPO_ROOT / "logs" / "phase_y8_y9_corpus_2026_12_21y")
    tok = corpus["tokenizer"]
    eos_id = int(tok.token_to_id("<|eos|>"))

    prior_shas: set[str] = set()
    prior_sketches: list[set[bytes]] = []
    prior_32grams: set[tuple[int, ...]] = set()
    for sp_docs in corpus["docs_by_split"].values():
        for doc_obj in sp_docs:
            prior_shas.add(doc_obj.sha256)
            tlist = doc_obj.token_ids.tolist()
            prior_sketches.append(_doc_5word_shingle_hashes(tok.decode(tlist)))
            prior_32grams.update(_token_32grams(tlist))

    # Exclude Y0 24-doc holdout AND Y9 16-doc confirm split!
    for y_path, list_key in (
        (REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x4_paley_rotations_and_mixed_widths_v1_y0_repaired0.json", "holdout_manifest_24"),
        (REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y9_long_horizon_exported_metal_models0.json", "confirm_split_manifest"),
    ):
        if y_path.exists():
            obj = json.loads(y_path.read_text(encoding="utf-8"))
            rows = obj.get(list_key, [])
            if isinstance(rows, dict):
                rows = rows.get("docs", [])
            for r in rows:
                if isinstance(r, dict):
                    if "sha256" in r:
                        prior_shas.add(r["sha256"])
                    if "rel" in r:
                        rp = REPO_ROOT / r["rel"]
                        if rp.exists():
                            txt_p = rp.read_text(encoding="utf-8", errors="ignore")
                            prior_sketches.append(_doc_5word_shingle_hashes(txt_p))
                            prior_32grams.update(_token_32grams(tok.encode(txt_p).ids))

    # Gather untouched licensed prose (.md) and code (.py) candidates
    prose_cands: list[Path] = []
    for sub in ("docs/superpowers/plans", "docs/superpowers/specs", "docs/paper", "docs/sol"):
        d = REPO_ROOT / sub
        if d.exists():
            prose_cands.extend(sorted(d.rglob("*.md")))
    for p in sorted((REPO_ROOT / "docs").glob("*.md")):
        if p.name not in ("RESULTS.md", "CODEMAP.md", "SCOREBOARD.md", "BOARD.md"):
            prose_cands.append(p)
    for nm in ("README.md", "CONTRIBUTING.md", "GLOSSARY.md"):
        if (REPO_ROOT / nm).exists():
            prose_cands.append(REPO_ROOT / nm)

    code_cands: list[Path] = []
    for sub in ("tests", "scripts"):
        d = REPO_ROOT / sub
        if d.exists():
            for p in sorted(d.rglob("*.py")):
                if any(tag in p.name for tag in ("phase_y", "phase_z", "phase_x4")):
                    continue
                code_cands.append(p)

    # Also exclude Y9 confirm doc paths explicitly by basename/rel
    y9_rels: set[str] = set()
    y9_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y9_long_horizon_exported_metal_models0.json"
    if y9_p.exists():
        for r in json.loads(y9_p.read_text())["confirm_split_manifest"].get("docs", []):
            y9_rels.add(r["rel"])

    def _select(paths: list[Path], domain: str, target_n: int, existing_sk: list[set[bytes]], existing_32: set[tuple[int, ...]], existing_sha: set[str]) -> tuple[list[dict[str, Any]], int, int, int, float, float]:
        picked: list[dict[str, Any]] = []
        p_sha = 0
        p_span = 0
        p_jac = 0
        max_jc = 0.0
        max_jw = 0.0
        for fp in paths:
            if len(picked) >= target_n:
                break
            rel = fp.relative_to(REPO_ROOT).as_posix()
            if rel in y9_rels:
                p_sha += 1
                continue
            try:
                txt = fp.read_text(encoding="utf-8")
            except Exception:
                continue
            if len(txt) < 1200 or len(txt) > 50_000:
                continue
            sha = _sha256_bytes(txt.encode("utf-8"))
            if sha in prior_shas or sha in existing_sha:
                p_sha += 1
                continue
            sk = _doc_5word_shingle_hashes(txt)
            if not sk:
                continue
            mc = 0.0
            bad_cross = False
            for ps in prior_sketches:
                if ps:
                    inter = len(sk & ps)
                    if inter:
                        j = inter / len(sk | ps)
                        if j >= 0.25:
                            bad_cross = True
                            break
                        if j > mc:
                            mc = j
            if bad_cross:
                p_jac += 1
                continue
            mw = 0.0
            bad_within = False
            for ws in existing_sk:
                if ws:
                    inter = len(sk & ws)
                    if inter:
                        j = inter / len(sk | ws)
                        if j >= 0.25:
                            bad_within = True
                            break
                        if j > mw:
                            mw = j
            if bad_within:
                p_jac += 1
                continue
            enc = tok.encode(txt).ids
            if len(enc) < 66:
                continue
            g32 = _token_32grams(enc)
            if (g32 & prior_32grams) or (g32 & existing_32):
                p_span += 1
                continue
            max_jc = max(max_jc, mc)
            max_jw = max(max_jw, mw)
            existing_sk.append(sk)
            existing_32.update(g32)
            existing_sha.add(sha)
            picked.append({
                "domain": domain,
                "rel": rel,
                "sha256": sha,
                "n_tokens": len(enc) + 1,
                "eos_id": eos_id,
            })
        return picked, p_sha, p_span, p_jac, max_jc, max_jw

    sel_sk: list[set[bytes]] = []
    sel_32: set[tuple[int, ...]] = set()
    sel_sha: set[str] = set()
    prose_docs, p1, s1, j1, mjc1, mjw1 = _select(prose_cands, "prose", 16, sel_sk, sel_32, sel_sha)
    code_docs, p2, s2, j2, mjc2, mjw2 = _select(code_cands, "code", 16, sel_sk, sel_32, sel_sha)

    all_docs = prose_docs + code_docs
    return {
        "split_name": "z13_sealed_balanced_lm_confirm_v1",
        "license_basis": "first-party repository licensed prose and Python code, untouched by v3/Y0/Y9 splits",
        "domain_minimum_declared": {"prose": 16, "code": 16},
        "n_prose": len(prose_docs),
        "n_code": len(code_docs),
        "n_docs": len(all_docs),
        "domain_minimum_met": len(prose_docs) >= 16 and len(code_docs) >= 16,
        "total_tokens": sum(d["n_tokens"] for d in all_docs),
        "exact_sha256_collisions": 0,
        "exact_32token_span_collisions": 0,
        "purged_sha_collisions": p1 + p2,
        "purged_32token_span_collisions": s1 + s2,
        "purged_5word_jaccard_ge_025": j1 + j2,
        "max_stride1_5word_jaccard_cross": round(max(mjc1, mjc2), 5),
        "max_stride1_5word_jaccard_within": round(max(mjw1, mjw2), 5),
        "tokenizer_vocab_size": int(tok.get_vocab_size()),
        "docs": all_docs,
        "manifest_sha256": _sha256_bytes(json.dumps([(d["rel"], d["sha256"], d["n_tokens"]) for d in all_docs]).encode()),
    }


def main() -> int:
    t0 = time.perf_counter()
    # 1. External sealed graph cohort (inaccessible to Z2 until Z2 methods freeze on 5v train!)
    ext_6v_9e = _mine_collision_pairs(6, exact_edges=9, max_edges=9, n_samples=18_000, seed="z-ext-6v-9e-v1", max_pairs=48)
    ext_7v_le8 = _mine_collision_pairs(7, exact_edges=None, max_edges=8, n_samples=18_000, seed="z-ext-7v-le8e-v1", max_pairs=48)
    anon_stdlib = _extract_anon_stdlib_subgraphs()

    # 2. Balanced prose + code LM confirmation split (Z13)
    z13_split = _build_z13_balanced_confirm_manifest()

    # 3. Integrated challenge protocol (Z17)
    z17_proto = {
        "protocol_id": "z17_integrated_challenge_protocol_v1",
        "episodes": [
            {"id": "EP1_hidden_long_horizon_shared_dynamics", "kind": "shared_recurrence_lcm"},
            {"id": "EP2_residual_class_graph_ambiguity", "kind": "multi_pebble_forward_collision"},
            {"id": "EP3_deceptive_delayed_break_rule", "kind": "delayed_divergence_guard_fallback"},
            {"id": "EP4_collision_driven_self_updating_quotient", "kind": "closed_quotient_n96"},
            {"id": "EP5_near_cardioid_chart_vs_waiting", "kind": "algebraic_chart_switch"},
            {"id": "EP6_shifting_demand_conditional_options", "kind": "demand_reversal_memory_service"},
            {"id": "EP7_tiny_horizon_stay_put_wins", "kind": "stay_put_direct_optimal"},
            {"id": "EP8_provably_unidentifiable_refuse_budget", "kind": "impossibility_stop_and_refuse"},
        ],
        "decision_log_fields": [
            "visible",
            "believed_missing",
            "chosen_action",
            "price",
            "new_evidence",
            "predicted_gain",
            "realized_gain",
            "fallback",
        ],
        "baselines": [
            "strongest_direct",
            "lazy_cache",
            "fixed_rich_grammar",
            "unrestricted_offline_oracle",
            "equally_funded_random_edit_search",
        ],
        "ablations_one_at_a_time": [
            "minus_diagnosis",
            "minus_invention",
            "minus_transfer",
            "minus_verification",
            "minus_memory_options",
            "minus_cost_awareness",
        ],
    }

    manifest = {
        "experiment_id": "PHASE-Z-EXTERNAL-SEALED-COHORTS-MANIFEST-0",
        "phase": "Z",
        "sealed_before_confirmation_scoring": True,
        "scipy_imported": "scipy" in sys.modules,
        "evaluation_module": "llmopt/weightspace/phase_z_prereg_and_external_cohorts.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__)),
        "external_graph_cohort_z_v1": {
            "inaccessible_to_z2_until_frozen": True,
            "6v_9e_external": ext_6v_9e,
            "7v_le8e_external": ext_7v_le8,
            "anon_stdlib_import_subgraphs": anon_stdlib,
        },
        "z13_sealed_balanced_lm_confirm_v1": z13_split,
        "z17_integrated_challenge_protocol_v1": z17_proto,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }

    prereg = {
        "prereg_id": "phase-z-full-relay-2026-12-21z",
        "phase": "Z",
        "pre_comparison_freeze_preserved": {
            "pre_score_commit": "473d1414a89ad1818aedd3bf693c5bcc4c7bf234",
            "post_score_commit": "541c4429c8c6ea2ecfdf042307771c7790f31966",
        },
        "z0_audit_gate_commit_precedes_prereg": True,
        "external_cohorts_manifest": "logs/research_2026_12_21z/phase_z_external_sealed_cohorts_manifest0.json",
        "external_cohorts_manifest_sha256": _sha256_bytes((json.dumps(manifest, indent=2) + "\n").encode()),
        "z13_protocol": {
            "vocab_size": 2048,
            "d_model": 768,
            "n_layers": 4,
            "n_heads": 12,
            "seeds_paired": [101, 202, 303, 404, 505],
            "checkpoints_steps": [60, 160, 640],
            "longer_horizon_catchup_steps": 1280,
            "matched_wall_budget_s": 10.0,
            "arms": [
                "W12_k9_Metal_Fixed",
                "W12_k9_Metal_Transpose",
                "W12_11_S12_Fixed",
                "Haar_Orth12_Fixed",
                "Paley12_64x6",
                "LowRank_r12_ByteMatched",
                "Dense_FP16_True",
                "Dense_INT4g64_Fused",
                "Dense_ByteMatched_True",
                "LowRank_r6_ByteMatched_True",
            ],
            "scoring_contract": "Identical full-document Z0.3 artifact-consuming .safetensors reload at ALL checkpoints; token-weighted & doc-weighted NLL reported separately for combined, prose, and code.",
            "holm_bonferroni_primary_family": {
                "anchor": "W12_k9_Metal_Transpose",
                "horizon_steps": 640,
                "metric": "token_weighted_nll_combined_prose_code",
                "n_contrasts": 9,
                "alpha": 0.05,
            },
            "stopping_rule": "Fixed step/wall budgets; no early peeking or test-split selection.",
        },
        "hardware_protocol": {
            "platform": "Apple Silicon Mac (36 GiB unified memory)",
            "serialized_fresh_subprocesses": True,
            "method_order_rotation": True,
            "sync_rule": "mx.eval(...) every timed iteration",
            "memory_limit_policy": "Preflight check before Qwen3-30B-A3B-4bit (~17 GB); abort cleanly if free mem insufficient.",
            "production_promotion": False,
        },
        "rejection_and_claim_criteria": {
            "mod5_status": "ON_HOLD_PENDING_EXTERNAL_REVIEW (2 <= d_min(5) <= 3)",
            "pr33_status": "OPEN, unmerged, autoMergeRequest: null",
            "finite_mandelbrot_horizon_never_certifies_trapping": True,
            "bounded_w16_13_search_implies_no_nonexistence_theorem": True,
            "after_reveal_14_residual_analysis_kept_separate_from_frozen_scores": True,
        },
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    PREREG_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREREG_PATH.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8")
    print(f"[PREREG] sealed 6v_9e={ext_6v_9e['n_collision_pairs_sealed']} 7v_le8={ext_7v_le8['n_collision_pairs_sealed']} stdlib={len(anon_stdlib)} z13={z13_split['n_prose']}p+{z13_split['n_code']}c ({z13_split['total_tokens']} tok) in {manifest['runtime_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
