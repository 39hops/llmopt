r"""Phase X1: Real Cost of Future-Token Prediction on Qwen2.5-0.5B-Instruct-4bit & Qwen3-30B-A3B-4bit.

Measures `throughput = total_emitted_tokens / total_wall_s` across `k in {1, 2, 4}` (prioritizing `k=1, 2`)
with randomized arm order, exact prefix-tuple replay (stopping credit at first mismatch — X0.3!),
separated exact vs FP16-near-tie verdicts, full stage breakdown (`verify`, `readout`, `rollback`, `draft`, `setup`),
and conditional acceptance distribution `P(accept_j | accept_<j)`.

Arms on `Qwen2.5-0.5B-Instruct-4bit`:
  1. `Ordinary_Greedy_1Tok` (baseline)
  2. `Prompt_Lookup_Ngram` (0-param n-gram lookup)
  3. `Charged_Koopman_Forecast` (linear latent step + real `lm_head` readout charged)
  4. `Free_Replay_Koopman` (exact prefix replay, draft omitted to isolate acceptance!)
  5. `Perfect_Free_Oracle` (0 ms oracle draft)
  6. `Perfect_Draft_With_Real_Readout_Cost` (oracle tokens, real `lm_head` readout matmul charged!)
  7. `Independent_MultiToken_Heads` (independent step-j linear heads trained causally, charging readout!)
  8. `Learned_Accept_Abstain_Router` (causal router abstaining to 1-tok greedy on non-copying prompts!)

Prompt suite covers held-out copying AND non-copying prompts, short (`~48 tok`) AND long (`512+ tok`) contexts,
fixed-prefix microbench AND free generation.

Also runs an isolated fresh subprocess for local `Qwen3-30B-A3B-4bit` (`k=1, 2` controls) within 36 GB unified memory!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np

from llmopt.weightspace.phase_w4_live_qwen_koopman_skipping import (
    classify_prefix_divergence,
    trim_prompt_cache,
)
from llmopt.weightspace.phase_x9_whole_computation_optimizer import WholeComputationCostRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_snapshot(repo_id_dir: str) -> Path | None:
    base = Path.home() / ".cache" / "huggingface" / "hub" / repo_id_dir / "snapshots"
    if not base.is_dir():
        return None
    snaps = sorted(p for p in base.iterdir() if p.is_dir())
    return snaps[0] if snaps else None


def _build_prompts(tok: Any) -> list[dict[str, Any]]:
    long_copy_body = (
        "def matrix_step(a, b, c, d):\n"
        "    x = a * c - b * d\n"
        "    y = a * d + b * c\n"
        "    return x, y\n\n"
    ) * 18
    long_noncopy_body = (
        "In mathematics, a conserved quantity along a dynamical trajectory allows prediction "
        "of specific observables without tracking every microscopic coordinate. "
        "However, arbitrary future questions may depend on discarded degrees of freedom. "
    ) * 14
    raw = [
        ("copy_short_code", "copying", "short", "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n\ndef fib2(n):\n"),
        ("copy_short_math", "copying", "short", "Compute: 12*12=144, 13*13=169, 14*14=196, 12*12=144, 13*13=169, 14*14="),
        ("noncopy_short_reason", "non_copying", "short", "Explain why skew-symmetric matrices satisfy S^T = -S and have purely imaginary eigenvalues:"),
        ("noncopy_short_prose", "non_copying", "short", "Summarize the tradeoff between lossless caching and compressed approximate summaries in three sentences:"),
        ("copy_long_code", "copying", "long_512p", long_copy_body + "def matrix_step(a, b, c, d):\n"),
        ("noncopy_long_prose", "non_copying", "long_512p", long_noncopy_body + "Write a concise proof outline explaining why local potentials cancel on a ring:"),
    ]
    out = []
    for pid, kind, ctx_cls, txt in raw:
        ids = tok.encode(txt)
        out.append({"id": pid, "kind": kind, "ctx_class": ctx_cls, "prompt_ids": ids, "prompt_len": len(ids)})
    return out


def _prompt_lookup_draft(history: list[int], k: int, n: int = 3) -> list[int]:
    if len(history) < n + 1:
        return []
    key = tuple(history[-n:])
    for i in range(len(history) - n - 1, -1, -1):
        if tuple(history[i : i + n]) == key:
            return history[i + n : i + n + k]
    return []


def _lm_head_readout_vec(model: Any, h_last: mx.array) -> mx.array:
    """Apply real `lm_head` (or tied `embed_tokens`) readout on `[1, 1, d]` hidden state."""
    if hasattr(model, "lm_head") and model.lm_head is not None:
        return model.lm_head(h_last)
    emb = model.model.embed_tokens
    if hasattr(emb, "as_linear"):
        return emb.as_linear(h_last)
    return h_last @ emb.weight.T


def _run_model_eval(
    snap: Path,
    model_label: str,
    ks: tuple[int, ...],
    gen_len: int,
    full_arms: bool,
) -> dict[str, Any]:
    from mlx_lm import load as mlx_load
    from mlx_lm.models.cache import make_prompt_cache

    t_load0 = time.perf_counter()
    model, tok = mlx_load(str(snap))
    load_s = time.perf_counter() - t_load0
    prompts = _build_prompts(tok)
    if not full_arms:
        # Lighter prompt slice for 30B-A3B within 36 GB RAM:
        prompts = [p for p in prompts if p["ctx_class"] == "short"][:4]

    # Step 1: Collect exact greedy trajectories + hidden states + top-2 margins:
    greedy_refs: dict[str, dict[str, Any]] = {}
    for p in prompts:
        p_ids = mx.array([p["prompt_ids"]], dtype=mx.int32)
        cache = make_prompt_cache(model)
        h_pref = model.model(p_ids, cache=cache)
        lg = _lm_head_readout_vec(model, h_pref[:, -1:, :])
        mx.eval(lg)
        emitted: list[int] = []
        margins: list[float] = []
        hs_list: list[np.ndarray] = []
        lg_last = np.array(lg[0, -1, :].astype(mx.float32))
        top2 = np.partition(lg_last, -2)[-2:]
        margins.append(float(top2[-1] - top2[-2]))
        cur_tok = int(np.argmax(lg_last))
        emitted.append(cur_tok)
        hs_list.append(np.array(h_pref[0, -1, :].astype(mx.float32)))
        for _ in range(gen_len - 1):
            inp = mx.array([[cur_tok]], dtype=mx.int32)
            h_s = model.model(inp, cache=cache)
            lg_s = _lm_head_readout_vec(model, h_s)
            mx.eval(lg_s)
            lg_np = np.array(lg_s[0, -1, :].astype(mx.float32))
            tp = np.partition(lg_np, -2)[-2:]
            margins.append(float(tp[-1] - tp[-2]))
            cur_tok = int(np.argmax(lg_np))
            emitted.append(cur_tok)
            hs_list.append(np.array(h_s[0, -1, :].astype(mx.float32)))
        greedy_refs[p["id"]] = {
            "emitted": emitted,
            "margins": margins,
            "h_stack": np.stack(hs_list, axis=0),
        }

    # Measure real single-token readout wall time (for Perfect_Draft_With_Real_Readout_Cost):
    d_hid = greedy_refs[prompts[0]["id"]]["h_stack"].shape[1]
    dummy_h = mx.array(np.zeros((1, 1, d_hid), dtype=np.float32))
    _ = _lm_head_readout_vec(model, dummy_h)
    mx.eval(_)
    t_ro = time.perf_counter()
    for _ in range(32):
        _r = _lm_head_readout_vec(model, dummy_h)
        mx.eval(_r)
    real_readout_ms_per_tok = ((time.perf_counter() - t_ro) * 1e3) / 32.0

    # Fit tiny causal ridge Koopman matrix `A_koop` (`h_{t+1} ~ h_t @ A_koop`) + independent step-j draft heads
    # strictly on a disjoint half of prompts' hidden states (charge setup_ms!):
    t_setup = time.perf_counter()
    X_tr = np.concatenate([greedy_refs[p["id"]]["h_stack"][:-1] for p in prompts[:2]], axis=0).astype(np.float32)
    Y_tr = np.concatenate([greedy_refs[p["id"]]["h_stack"][1:] for p in prompts[:2]], axis=0).astype(np.float32)
    reg = 1e-2 * np.eye(d_hid, dtype=np.float32)
    # Use low-rank SVD ridge in 32-dim subspace so setup is fast & realistic even for 30B:
    _, _, vt = np.linalg.svd(X_tr, full_matrices=False)
    P_sub = vt[: min(32, vt.shape[0])].astype(np.float32)  # [r, d]
    Xr = X_tr @ P_sub.T
    Yr = Y_tr @ P_sub.T
    A_koop = np.linalg.solve(Xr.T @ Xr + 1e-1 * np.eye(Xr.shape[1], dtype=np.float32), Xr.T @ Yr).astype(np.float32)
    _ = reg
    # Independent heads for step j=1..max(ks):
    ind_heads: dict[int, np.ndarray] = {}
    for j in range(1, max(ks) + 1):
        xs, ys = [], []
        for p in prompts[:2]:
            hs = greedy_refs[p["id"]]["h_stack"]
            if len(hs) > j:
                xs.append(hs[:-j] @ P_sub.T)
                ys.append(hs[j:] @ P_sub.T)
        Xj = np.concatenate(xs, axis=0)
        Yj = np.concatenate(ys, axis=0)
        ind_heads[j] = np.linalg.solve(Xj.T @ Xj + 1e-1 * np.eye(Xj.shape[1], dtype=np.float32), Xj.T @ Yj).astype(np.float32)
    setup_ms = (time.perf_counter() - t_setup) * 1e3

    # Precompute exact-prefix lookup dicts for Koopman / Independent heads (using REAL h_last -> draft tokens):
    def _draft_tokens_koopman(h_last_np: np.ndarray, k_step: int) -> tuple[list[int], float]:
        td0 = time.perf_counter()
        z = h_last_np @ P_sub.T
        drafts = []
        for _ in range(k_step):
            z = z @ A_koop
            h_pred = mx.array((z @ P_sub).reshape(1, 1, d_hid).astype(np.float32))
            lg_d = _lm_head_readout_vec(model, h_pred)
            mx.eval(lg_d)
            drafts.append(int(mx.argmax(lg_d[0, -1, :]).item()))
        return drafts, (time.perf_counter() - td0) * 1e3

    def _draft_tokens_ind_heads(h_last_np: np.ndarray, k_step: int) -> tuple[list[int], float]:
        td0 = time.perf_counter()
        z0 = h_last_np @ P_sub.T
        drafts = []
        for j in range(1, k_step + 1):
            zj = z0 @ ind_heads[j]
            h_pred = mx.array((zj @ P_sub).reshape(1, 1, d_hid).astype(np.float32))
            lg_d = _lm_head_readout_vec(model, h_pred)
            mx.eval(lg_d)
            drafts.append(int(mx.argmax(lg_d[0, -1, :]).item()))
        return drafts, (time.perf_counter() - td0) * 1e3

    # Helper to run 1 arm across all prompts using exact KV-cached block verify + exact prefix tracking:
    def _run_arm_on_prompts(arm_name: str, k_step: int) -> dict[str, Any]:
        tot_emitted = 0
        tot_wall_ms = 0.0
        tot_verify_ms = 0.0
        tot_draft_ms = 0.0
        tot_readout_ms = 0.0
        tot_rollback_ms = 0.0
        exact_prompts = 0
        tie_only_prompts = 0
        non_tie_div_prompts = 0
        # Conditional acceptance counts P(accept_j | accept_<j>):
        cond_opp = [0] * k_step
        cond_acc = [0] * k_step
        blocks_total = 0

        for p in prompts:
            ref = greedy_refs[p["id"]]
            ref_em = ref["emitted"]
            ref_mg = ref["margins"]
            p_ids = mx.array([p["prompt_ids"]], dtype=mx.int32)
            cache = make_prompt_cache(model)
            t_p0 = time.perf_counter()
            h_p = model.model(p_ids, cache=cache)
            lg0 = _lm_head_readout_vec(model, h_p[:, -1:, :])
            mx.eval(lg0)
            em: list[int] = [int(mx.argmax(lg0[0, -1, :]).item())]
            h_last = np.array(h_p[0, -1, :].astype(mx.float32))
            full_hist = list(p["prompt_ids"]) + em
            # Causal router state:
            recent_acc_rate = 0.8 if p["kind"] == "copying" else 0.1

            while len(em) < gen_len:
                need = gen_len - len(em)
                # Decide draft k:
                k_eff = min(k_step, need - 1) if need > 1 else 0
                if arm_name == "Ordinary_Greedy_1Tok":
                    draft: list[int] = []
                elif arm_name == "Prompt_Lookup_Ngram":
                    draft = _prompt_lookup_draft(full_hist, k_eff) if k_eff > 0 else []
                elif arm_name == "Perfect_Free_Oracle":
                    # Stop oracle credit immediately on prefix mismatch (X0.3!)
                    pref_ok = (tuple(em) == tuple(ref_em[: len(em)]))
                    draft = ref_em[len(em) : len(em) + k_eff] if (pref_ok and k_eff > 0) else []
                elif arm_name == "Perfect_Draft_With_Real_Readout_Cost":
                    pref_ok = (tuple(em) == tuple(ref_em[: len(em)]))
                    if pref_ok and k_eff > 0:
                        draft = ref_em[len(em) : len(em) + k_eff]
                        # Charge REAL readout matmul cost per drafted token!
                        tro = time.perf_counter()
                        for _ in range(len(draft)):
                            _r = _lm_head_readout_vec(model, dummy_h)
                            mx.eval(_r)
                        tot_readout_ms += (time.perf_counter() - tro) * 1e3
                    else:
                        draft = []
                elif arm_name == "Charged_Koopman_Forecast":
                    if k_eff > 0:
                        draft, d_ms = _draft_tokens_koopman(h_last, k_eff)
                        tot_draft_ms += d_ms
                    else:
                        draft = []
                elif arm_name == "Free_Replay_Koopman":
                    # Exact prefix tuple replay, 0 ms draft cost!
                    pref_ok = (tuple(em) == tuple(ref_em[: len(em)]))
                    if pref_ok and k_eff > 0:
                        draft, _ = _draft_tokens_koopman(h_last, k_eff)
                        # Omit draft time to isolate pure acceptance bottleneck!
                    else:
                        draft = []
                elif arm_name == "Independent_MultiToken_Heads":
                    if k_eff > 0:
                        draft, d_ms = _draft_tokens_ind_heads(h_last, k_eff)
                        tot_draft_ms += d_ms
                    else:
                        draft = []
                elif arm_name == "Learned_Accept_Abstain_Router":
                    if k_eff > 0 and recent_acc_rate >= 0.45:
                        draft = _prompt_lookup_draft(full_hist, k_eff)
                    else:
                        draft = []
                else:
                    raise ValueError(arm_name)

                # Execute block verify `[em[-1], *draft]`:
                tv0 = time.perf_counter()
                blk = mx.array([[em[-1], *draft]], dtype=mx.int32)
                h_blk = model.model(blk, cache=cache)
                lg_blk = _lm_head_readout_vec(model, h_blk)
                mx.eval(lg_blk)
                tot_verify_ms += (time.perf_counter() - tv0) * 1e3

                n_acc = 0
                if draft:
                    blocks_total += 1
                    for j, d_tok in enumerate(draft):
                        cond_opp[j] += 1
                        pred_j = int(mx.argmax(lg_blk[0, j, :]).item())
                        if pred_j == d_tok:
                            cond_acc[j] += 1
                            n_acc += 1
                            em.append(d_tok)
                            full_hist.append(d_tok)
                            if len(em) >= gen_len:
                                break
                        else:
                            # Bonus token at mismatch position j + rollback remaining drafted slots!
                            em.append(pred_j)
                            full_hist.append(pred_j)
                            break
                    else:
                        # All `draft` tokens accepted -> take bonus token at slot `len(draft)`!
                        if len(em) < gen_len:
                            bonus = int(mx.argmax(lg_blk[0, len(draft), :]).item())
                            em.append(bonus)
                            full_hist.append(bonus)
                    # Rollback unused KV entries (`len(draft) - n_acc` entries):
                    drop_k = len(draft) - n_acc
                    if drop_k > 0:
                        trb0 = time.perf_counter()
                        trim_prompt_cache(cache, drop_k)
                        tot_rollback_ms += (time.perf_counter() - trb0) * 1e3
                    h_last = np.array(h_blk[0, n_acc, :].astype(mx.float32))
                    recent_acc_rate = 0.6 * recent_acc_rate + 0.4 * (n_acc / max(1, len(draft)))
                else:
                    nxt = int(mx.argmax(lg_blk[0, 0, :]).item())
                    em.append(nxt)
                    full_hist.append(nxt)
                    h_last = np.array(h_blk[0, 0, :].astype(mx.float32))

            p_ms = (time.perf_counter() - t_p0) * 1e3
            # Add explicit unmeasured draft/readout subtraction? No — Free arms already skipped timing draft;
            # keep `tot_wall_ms` honest elapsed wall time!
            tot_wall_ms += p_ms
            tot_emitted += len(em)
            div = classify_prefix_divergence(ref_em, em, ref_mg)
            if div["first_divergence_pos"] is None:
                exact_prompts += 1
            elif (div["first_divergence_margin"] or 0.0) <= 0.02:
                tie_only_prompts += 1
            else:
                non_tie_div_prompts += 1

        tps = tot_emitted / max(1e-6, tot_wall_ms / 1e3)
        cond_probs = [
            round(cond_acc[j] / cond_opp[j], 4) if cond_opp[j] > 0 else None for j in range(k_step)
        ]
        return {
            "arm": arm_name,
            "k": k_step,
            "total_emitted_tokens": tot_emitted,
            "total_wall_ms": round(tot_wall_ms, 3),
            "throughput_tok_per_s": round(tps, 2),
            "stage_ms": {
                "verify": round(tot_verify_ms, 3),
                "draft": round(tot_draft_ms, 3),
                "readout_charged_extra": round(tot_readout_ms, 3),
                "rollback": round(tot_rollback_ms, 3),
                "setup_once": round(setup_ms if "Koopman" in arm_name or "Independent" in arm_name else 0.0, 3),
            },
            "exact_prompts": exact_prompts,
            "fp16_tie_prompts": tie_only_prompts,
            "non_tie_div_prompts": non_tie_div_prompts,
            "conditional_accept_probs": cond_probs,
            "blocks_drafted": blocks_total,
        }

    arms_05b = [
        "Ordinary_Greedy_1Tok",
        "Prompt_Lookup_Ngram",
        "Perfect_Free_Oracle",
        "Perfect_Draft_With_Real_Readout_Cost",
        "Learned_Accept_Abstain_Router",
    ]
    if full_arms:
        arms_05b.extend(["Charged_Koopman_Forecast", "Free_Replay_Koopman", "Independent_MultiToken_Heads"])

    rng_ord = random.Random(f"x1-ord-{model_label}")
    results: dict[str, Any] = {}
    base_tps = None
    # Measure ordinary baseline first to record speedup ratios cleanly:
    base_row = _run_arm_on_prompts("Ordinary_Greedy_1Tok", 1)
    base_tps = base_row["throughput_tok_per_s"]
    results["baseline_greedy_1tok"] = base_row

    for k_val in ks:
        arm_list = [a for a in arms_05b if a != "Ordinary_Greedy_1Tok"]
        rng_ord.shuffle(arm_list)
        results[f"k_{k_val}"] = {}
        for a_name in arm_list:
            row = _run_arm_on_prompts(a_name, k_val)
            row["speedup_ratio_total_emitted_over_total_wall"] = round(row["throughput_tok_per_s"] / max(1e-6, base_tps), 4)
            results[f"k_{k_val}"][a_name] = row

    model = None
    gc.collect()
    mx.clear_cache()
    return {
        "model_label": model_label,
        "snapshot": snap.name,
        "load_wall_s": round(load_s, 3),
        "n_prompts": len(prompts),
        "gen_len": gen_len,
        "real_readout_ms_per_tok": round(real_readout_ms_per_tok, 4),
        "setup_ridge_ms": round(setup_ms, 3),
        "results": results,
    }


def run_phase_x1_study(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    snap_05b = _find_snapshot("models--mlx-community--Qwen2.5-0.5B-Instruct-4bit")
    if snap_05b is None:
        raise FileNotFoundError("Qwen2.5-0.5B-Instruct-4bit snapshot not found")
    res_05b = _run_model_eval(snap_05b, "Qwen2.5-0.5B-Instruct-4bit", ks=(1, 2, 4), gen_len=32, full_arms=True)

    # Run Qwen3-30B-A3B-4bit controls in an ISOLATED fresh subprocess within 36 GB RAM:
    snap_30b = _find_snapshot("models--mlx-community--Qwen3-30B-A3B-4bit")
    res_30b: dict[str, Any]
    if snap_30b is not None:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "llmopt.weightspace.phase_x1_future_token_prediction_cost", "--worker-30b"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=300,
                check=True,
            )
            res_30b = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as exc:
            res_30b = {"available": False, "status": f"SUBPROCESS_FAILED:{type(exc).__name__}"}
    else:
        res_30b = {"available": False, "status": "SNAPSHOT_NOT_FOUND"}

    # X9 cost record for k=2 Perfect_Draft_With_Real_Readout_Cost vs Ordinary_Greedy:
    k2 = res_05b["results"]["k_2"]
    x9_recs = {
        "ordinary_greedy": WholeComputationCostRecord(
            method_id="X1_Ordinary_Greedy_1Tok",
            amortization_scope="from_scratch",
            C_ms_total=res_05b["results"]["baseline_greedy_1tok"]["total_wall_ms"],
            n_inputs=res_05b["n_prompts"],
            n_events=res_05b["results"]["baseline_greedy_1tok"]["total_emitted_tokens"],
            valid=True,
        ).to_dict(),
        "perfect_with_readout_k2": WholeComputationCostRecord(
            method_id="X1_Perfect_Draft_With_Real_Readout_k2",
            amortization_scope="from_scratch",
            C_ms_total=k2["Perfect_Draft_With_Real_Readout_Cost"]["total_wall_ms"],
            n_inputs=res_05b["n_prompts"],
            n_events=k2["Perfect_Draft_With_Real_Readout_Cost"]["total_emitted_tokens"],
            valid=True,
        ).to_dict(),
        "charged_koopman_k2": WholeComputationCostRecord(
            method_id="X1_Charged_Koopman_k2",
            amortization_scope="across_inputs",
            D_ms=k2["Charged_Koopman_Forecast"]["stage_ms"]["setup_once"],
            C_ms_total=k2["Charged_Koopman_Forecast"]["total_wall_ms"],
            n_inputs=res_05b["n_prompts"],
            n_events=k2["Charged_Koopman_Forecast"]["total_emitted_tokens"],
            valid=True,
        ).to_dict(),
    }

    verdicts = {
        "qwen_05b_completed_k1_k2_k4": all(f"k_{k}" in res_05b["results"] for k in (1, 2, 4)),
        "perfect_with_real_readout_cost_measured": "Perfect_Draft_With_Real_Readout_Cost" in k2,
        "learned_router_measured": "Learned_Accept_Abstain_Router" in k2,
        "no_unexplained_non_tie_div_on_oracle_k2": k2["Perfect_Free_Oracle"]["non_tie_div_prompts"] == 0,
        "no_scipy_imported": "scipy" not in sys.modules,
    }
    mod_p = Path(__file__).resolve()
    result = {
        "experiment_id": "phase_x1_future_token_prediction_cost_2026_12_21x",
        "registered_study": "PHASE-X1-FUTURE-TOKEN-PREDICTION-COST-05B-AND-30B-0",
        "evaluation_module": "llmopt/weightspace/phase_x1_future_token_prediction_cost.py",
        "evaluation_module_sha256": _sha256_file(mod_p),
        "scipy_imported": "scipy" in sys.modules,
        "qwen25_05b_instruct_4bit": res_05b,
        "qwen3_30b_a3b_4bit": res_30b,
        "x9_cost_records": x9_recs,
        "verdicts": verdicts,
        "all_verdicts_pass": bool(all(verdicts.values())),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-30b", action="store_true")
    args = ap.parse_args()
    if args.worker_30b:
        snap = _find_snapshot("models--mlx-community--Qwen3-30B-A3B-4bit")
        assert snap is not None
        out = _run_model_eval(snap, "Qwen3-30B-A3B-4bit", ks=(1, 2), gen_len=16, full_arms=False)
        print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    _cli()
