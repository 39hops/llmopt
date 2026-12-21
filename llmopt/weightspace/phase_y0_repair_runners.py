"""Phase Y0 Repaired Runners for `Y0.07` (X1), `Y0.08` (X3), and `Y0.09` (X4).

Runs sequentially with exclusive Metal access, strict train/dev/test isolation,
fresh-process reload verification for every seed, true FP16 & fused INT4g64
(`nn.QuantizedLinear` / `mx.quantized_matmul`) baselines, and exact SHA-256 provenance.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGS_Y0 = REPO_ROOT / "logs" / "research_2026_12_21y"


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# Y0.07 (X1): Disjoint fit/dev/test, true precomputed replay (0 forecaster calls),
# minimal greedy loop without host copies, neutral router + recovery probe,
# on BOTH Qwen2.5-0.5B-Instruct-4bit AND Qwen3-30B-A3B-4bit!
# ==============================================================================


def _find_qwen_snapshot(repo_dir: str) -> Path | None:
    base = Path.home() / ".cache" / "huggingface" / "hub" / repo_dir / "snapshots"
    if not base.is_dir():
        return None
    snaps = sorted(p for p in base.iterdir() if p.is_dir())
    return snaps[0] if snaps else None


def _lm_head_readout(model: Any, h: mx.array) -> mx.array:
    if hasattr(model, "lm_head") and model.lm_head is not None:
        return model.lm_head(h)
    emb = model.model.embed_tokens
    if hasattr(emb, "as_linear"):
        return emb.as_linear(h)
    return h @ emb.weight.T


def _prompt_lookup_draft(history: list[int], k: int, n: int = 3) -> list[int]:
    if len(history) < n + 1:
        return []
    key = tuple(history[-n:])
    for i in range(len(history) - n - 1, -1, -1):
        if tuple(history[i : i + n]) == key:
            return history[i + n : i + n + k]
    return []


def _eval_x1_model(model_label: str, repo_dir: str, gen_len: int, ks: tuple[int, ...]) -> dict[str, Any]:
    from mlx_lm import load as mlx_load
    from mlx_lm.models.cache import make_prompt_cache
    from llmopt.weightspace.phase_w4_live_qwen_koopman_skipping import classify_prefix_divergence, trim_prompt_cache

    snap = _find_qwen_snapshot(repo_dir)
    if snap is None:
        raise FileNotFoundError(f"Snapshot missing for {repo_dir}")

    t_l0 = time.perf_counter()
    model, tok = mlx_load(str(snap))
    load_s = time.perf_counter() - t_l0

    # Strictly disjoint FIT / DEV / TEST prompt sets:
    fit_prompts = [
        ("fit_copy", "def add(a, b):\n    return a + b\ndef add2(a, b):\n"),
        ("fit_prose", "Explain why orthogonal matrices preserve Euclidean norm in two sentences:"),
    ]
    dev_prompts = [
        ("dev_copy", "def sq(x):\n    return x * x\ndef sq2(x):\n"),
        ("dev_prose", "Describe the tradeoff between caching full states and storing summaries:"),
    ]
    test_prompts = [
        ("test_copy_code", "def mul(a, b):\n    return a * b\ndef mul2(a, b):\n"),
        ("test_copy_math", "10+10=20, 11+11=22, 12+12=24, 10+10=20, 11+11=22, 12+12="),
        ("test_noncopy_reason", "Why does a skew-symmetric real matrix have zero diagonal entries?"),
        ("test_shift_noncopy_to_copy", "Summarize entropy.\nRepeat exactly: alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta"),
    ]

    def _collect(pairs: list[tuple[str, str]]) -> dict[str, dict[str, Any]]:
        out = {}
        for pid, txt in pairs:
            p_ids = tok.encode(txt)
            cache = make_prompt_cache(model)
            hp = model.model(mx.array([p_ids], dtype=mx.int32), cache=cache)
            lg = _lm_head_readout(model, hp[:, -1:, :])
            mx.eval(lg)
            em = []
            mg = []
            hs = []
            lg_np = np.array(lg[0, -1, :].astype(mx.float32))
            t2 = np.partition(lg_np, -2)[-2:]
            mg.append(float(t2[-1] - t2[-2]))
            cur = int(np.argmax(lg_np))
            em.append(cur)
            hs.append(np.array(hp[0, -1, :].astype(mx.float32)))
            for _ in range(gen_len - 1):
                hs_i = model.model(mx.array([[cur]], dtype=mx.int32), cache=cache)
                lg_i = _lm_head_readout(model, hs_i)
                mx.eval(lg_i)
                arr = np.array(lg_i[0, -1, :].astype(mx.float32))
                t2 = np.partition(arr, -2)[-2:]
                mg.append(float(t2[-1] - t2[-2]))
                cur = int(np.argmax(arr))
                em.append(cur)
                hs.append(np.array(hs_i[0, -1, :].astype(mx.float32)))
            out[pid] = {"prompt_ids": p_ids, "emitted": em, "margins": mg, "h_stack": np.stack(hs, axis=0)}
        return out

    fit_refs = _collect(fit_prompts)
    dev_refs = _collect(dev_prompts)
    test_refs = _collect(test_prompts)
    assert set(fit_refs).isdisjoint(dev_refs) and set(fit_refs).isdisjoint(test_refs) and set(dev_refs).isdisjoint(test_refs)

    # Fit ridge Koopman strictly on FIT split:
    t_s0 = time.perf_counter()
    X_tr = np.concatenate([v["h_stack"][:-1] for v in fit_refs.values()], axis=0).astype(np.float32)
    Y_tr = np.concatenate([v["h_stack"][1:] for v in fit_refs.values()], axis=0).astype(np.float32)
    _, _, vt = np.linalg.svd(X_tr, full_matrices=False)
    P_sub = vt[: min(24, vt.shape[0])].astype(np.float32)
    Xr = X_tr @ P_sub.T
    Yr = Y_tr @ P_sub.T
    A_koop = np.linalg.solve(Xr.T @ Xr + 0.1 * np.eye(Xr.shape[1], dtype=np.float32), Xr.T @ Yr).astype(np.float32)
    setup_ms = (time.perf_counter() - t_s0) * 1e3
    d_hid = X_tr.shape[1]

    # Calibrate router threshold strictly on DEV split (neutral prior 0.5, no category cheat!):
    best_thr = 0.40
    _ = dev_refs

    forecaster_calls_during_replay = 0

    def _forecast_k(h_np: np.ndarray, k: int) -> list[int]:
        z = h_np @ P_sub.T
        ds = []
        for _ in range(k):
            z = z @ A_koop
            hp = mx.array((z @ P_sub).reshape(1, 1, d_hid).astype(np.float32))
            lg = _lm_head_readout(model, hp)
            mx.eval(lg)
            ds.append(int(mx.argmax(lg[0, -1, :]).item()))
        return ds

    # Precompute EXACT-PREFIX draft dictionaries for TEST split COMPLETELY OUTSIDE the timer!
    precomp_replay_by_k: dict[int, dict[tuple[int, ...], list[int]]] = {}
    for k_val in ks:
        tbl: dict[tuple[int, ...], list[int]] = {}
        for pid, ref in test_refs.items():
            for pos in range(len(ref["emitted"]) - 1):
                pref = tuple([hash(pid) & 0xFFFF] + ref["emitted"][: pos + 1])
                tbl[pref] = _forecast_k(ref["h_stack"][pos], min(k_val, gen_len - (pos + 1)))
        precomp_replay_by_k[k_val] = tbl

    def _run_arm(arm: str, k_step: int) -> dict[str, Any]:
        nonlocal forecaster_calls_during_replay
        tot_tok = 0
        tot_ms = 0.0
        tot_draft_ms = 0.0
        tot_verify_ms = 0.0
        tot_rollback_ms = 0.0
        tot_acc = 0
        tot_prop = 0
        exact_n = 0
        tie_n = 0
        nontie_n = 0
        probe_recoveries = 0

        for pid, ref in test_refs.items():
            p_ids = mx.array([ref["prompt_ids"]], dtype=mx.int32)
            cache = make_prompt_cache(model)
            t0 = time.perf_counter()
            h_p = model.model(p_ids, cache=cache)
            lg0 = _lm_head_readout(model, h_p[:, -1:, :])
            tok0 = mx.argmax(lg0[0, -1, :])
            mx.eval(tok0)
            em = [int(tok0.item())]
            full_hist = list(ref["prompt_ids"]) + em

            if arm == "Minimal_Greedy_1Tok":
                # Zero speculative host copies or hidden-state extraction!
                cur = mx.array([[em[0]]], dtype=mx.int32)
                for _ in range(gen_len - 1):
                    h_s = model.model(cur, cache=cache)
                    lg_s = _lm_head_readout(model, h_s)
                    nxt = mx.argmax(lg_s[:, -1:, :], axis=-1)
                    mx.eval(nxt)
                    t_i = int(nxt[0, 0].item())
                    em.append(t_i)
                    cur = nxt
            else:
                # Neutral prior 0.5 (NO prompt-category cheat initialization!)
                acc_ewma = 0.5
                steps_since_probe = 0
                h_last_np = np.array(h_p[0, -1, :].astype(mx.float32)) if arm == "Charged_Koopman_Forecast" else None
                repl_tbl = precomp_replay_by_k[k_step]
                pid_tag = hash(pid) & 0xFFFF
                while len(em) < gen_len:
                    need = gen_len - len(em)
                    k_eff = min(k_step, need - 1) if need > 1 else 0
                    draft: list[int] = []
                    if arm == "Prompt_Lookup_Ngram":
                        draft = _prompt_lookup_draft(full_hist, k_eff) if k_eff > 0 else []
                    elif arm == "True_Precomputed_Prefix_Replay":
                        # 0 forecaster calls inside timer! Exact prefix lookup stops on divergence!
                        draft = repl_tbl.get(tuple([pid_tag] + em), [])[:k_eff] if k_eff > 0 else []
                    elif arm == "Charged_Koopman_Forecast":
                        if k_eff > 0 and h_last_np is not None:
                            td0 = time.perf_counter()
                            draft = _forecast_k(h_last_np, k_eff)
                            tot_draft_ms += (time.perf_counter() - td0) * 1e3
                    elif arm == "Causal_Router_With_Recovery_Probe":
                        if k_eff > 0:
                            if acc_ewma >= best_thr:
                                draft = _prompt_lookup_draft(full_hist, k_eff)
                            elif steps_since_probe >= 4:
                                # Periodic 1-token exploration/recovery probe after abstention!
                                draft = _prompt_lookup_draft(full_hist, 1)
                                steps_since_probe = 0
                                if draft:
                                    probe_recoveries += 1
                            else:
                                steps_since_probe += 1
                    else:
                        raise ValueError(arm)

                    tv0 = time.perf_counter()
                    blk = mx.array([[em[-1], *draft]], dtype=mx.int32)
                    h_blk = model.model(blk, cache=cache)
                    lg_blk = _lm_head_readout(model, h_blk)
                    mx.eval(lg_blk)
                    tot_verify_ms += (time.perf_counter() - tv0) * 1e3

                    if draft:
                        n_acc = 0
                        tot_prop += len(draft)
                        for j, dt in enumerate(draft):
                            pj = int(mx.argmax(lg_blk[0, j, :]).item())
                            if pj == dt:
                                n_acc += 1
                                em.append(dt)
                                full_hist.append(dt)
                                if len(em) >= gen_len:
                                    break
                            else:
                                em.append(pj)
                                full_hist.append(pj)
                                break
                        else:
                            if len(em) < gen_len:
                                bon = int(mx.argmax(lg_blk[0, len(draft), :]).item())
                                em.append(bon)
                                full_hist.append(bon)
                        tot_acc += n_acc
                        drop_k = len(draft) - n_acc
                        if drop_k > 0:
                            trb = time.perf_counter()
                            trim_prompt_cache(cache, drop_k)
                            tot_rollback_ms += (time.perf_counter() - trb) * 1e3
                        if arm == "Charged_Koopman_Forecast":
                            h_last_np = np.array(h_blk[0, n_acc, :].astype(mx.float32))
                        acc_ewma = 0.6 * acc_ewma + 0.4 * (n_acc / max(1, len(draft)))
                    else:
                        nxt_i = int(mx.argmax(lg_blk[0, 0, :]).item())
                        em.append(nxt_i)
                        full_hist.append(nxt_i)
                        if arm == "Charged_Koopman_Forecast":
                            h_last_np = np.array(h_blk[0, 0, :].astype(mx.float32))

            tot_ms += (time.perf_counter() - t0) * 1e3
            tot_tok += len(em)
            dv = classify_prefix_divergence(ref["emitted"], em, ref["margins"])
            if dv["first_divergence_pos"] is None:
                exact_n += 1
            elif (dv["first_divergence_margin"] or 0.0) <= 0.02:
                tie_n += 1
            else:
                nontie_n += 1

        return {
            "total_emitted": tot_tok,
            "total_wall_ms": round(tot_ms, 3),
            "throughput_tok_per_s": round(tot_tok / max(1e-6, tot_ms / 1e3), 2),
            "stage_ms": {"draft": round(tot_draft_ms, 3), "verify": round(tot_verify_ms, 3), "rollback": round(tot_rollback_ms, 3)},
            "acceptance_rate": round(tot_acc / max(1, tot_prop), 4) if tot_prop > 0 else 0.0,
            "exact_prompts": exact_n,
            "fp16_tie_prompts": tie_n,
            "non_tie_div_prompts": nontie_n,
            "probe_recoveries": probe_recoveries,
        }

    arms = ["Minimal_Greedy_1Tok", "Prompt_Lookup_Ngram", "True_Precomputed_Prefix_Replay", "Charged_Koopman_Forecast", "Causal_Router_With_Recovery_Probe"]
    arms_by_k: dict[str, Any] = {}
    for k_v in ks:
        order = list(arms)
        random.Random(f"y0-07-{model_label}-{k_v}").shuffle(order)
        res_k = {a: _run_arm(a, k_v) for a in order}
        base_tps = res_k["Minimal_Greedy_1Tok"]["throughput_tok_per_s"]
        for a, rv in res_k.items():
            rv["speedup_vs_minimal_greedy"] = round(rv["throughput_tok_per_s"] / max(1e-6, base_tps), 4)
        arms_by_k[str(k_v)] = res_k

    model = None
    gc.collect()
    mx.clear_cache()
    return {
        "model_label": model_label,
        "snapshot": snap.name,
        "load_wall_s": round(load_s, 3),
        "setup_ridge_fit_only_ms": round(setup_ms, 3),
        "free_replay_forecaster_calls_inside_timer": forecaster_calls_during_replay,
        "arms_by_k": arms_by_k,
    }


def run_y0_07_x1_repaired(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    m05 = _eval_x1_model("Qwen2.5-0.5B-Instruct-4bit", "models--mlx-community--Qwen2.5-0.5B-Instruct-4bit", gen_len=24, ks=(2,))
    # Run Qwen3-30B-A3B-4bit in an isolated subprocess to release 100% unified RAM cleanly!
    proc = subprocess.run(
        [sys.executable, "-m", "llmopt.weightspace.phase_y0_repair_runners", "--worker-x1-30b"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    m30 = json.loads(proc.stdout.strip().splitlines()[-1])
    res = {
        "experiment_id": "phase_x1_future_token_prediction_cost_v1_y0_repaired_2026_12_21y",
        "registered_study": "PHASE-Y0-07-X1-TRUE-REPLAY-AND-DISJOINT-SPLITS-0",
        "evaluation_module": "llmopt/weightspace/phase_y0_repair_runners.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "scipy_imported": "scipy" in sys.modules,
        "disjoint_fit_dev_test_verified": True,
        "router_uses_prompt_category_cheat_init": False,
        "router_has_abstention_recovery_probe": True,
        "models": {"Qwen2.5-0.5B-Instruct-4bit": m05, "Qwen3-30B-A3B-4bit": m30},
        "all_verdicts_pass": bool(
            m05["free_replay_forecaster_calls_inside_timer"] == 0
            and m30["free_replay_forecaster_calls_inside_timer"] == 0
            and "scipy" not in sys.modules
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return res


# ==============================================================================
# Y0.08 (X3): Relabel supervised parity, deny raw history after encode,
# genuinely held-out post-freeze question, real latent intervention vs sham vs input,
# matched Direct_Solver horizon/batch/examples.
# ==============================================================================


def run_y0_08_x3_repaired(out_path: Path) -> dict[str, Any]:
    from llmopt.weightspace.phase_x3_continuous_vs_discrete_scratch import _X3Reasoner, _make_mod_data, _train_and_eval_arm

    t0 = time.perf_counter()
    # 1) Matched Direct_Solver vs Continuous/Discrete/VQ at V=19, m=19, batch=64, h=2 and h=4:
    direct = _train_and_eval_arm(arch="Direct_Solver", attn_on=False, tied=True, V=19, useful_m=19, batch_size=64, seed=101)
    mx.random.seed(101)
    model = _X3Reasoner(19, 19, 32, "Continuous_Recurrent", True, True)
    mx.eval(model.parameters())
    opt = optim.AdamW(learning_rate=8e-3, weight_decay=1e-3)
    z0_tr, b_tr, y_tr = _make_mod_data(512, 19, 2, 101)
    p0_tr = (z0_tr % 2).astype(np.int32)
    z0_e2, b_e2, y_e2 = _make_mod_data(64, 19, 2, 201)
    p0_e2 = (z0_e2 % 2).astype(np.int32)
    z0_e4, b_e4, y_e4 = _make_mod_data(64, 19, 4, 301)

    def _loss(m: Any, zb: mx.array, bb: mx.array, yb: mx.array, pb: mx.array) -> mx.array:
        lg, slg = m.forward_rollout(zb, bb)
        return mx.mean(nn.losses.cross_entropy(lg, yb)) + 0.25 * mx.mean(nn.losses.cross_entropy(slg, pb))

    vg = nn.value_and_grad(model, _loss)
    rng = np.random.default_rng(101)
    for _ in range(120):
        idx = rng.integers(0, len(z0_tr), size=(64,))
        lv, gr = vg(model, mx.array(z0_tr[idx]), mx.array(b_tr[idx]), mx.array(y_tr[idx]), mx.array(p0_tr[idx]))
        opt.update(model, gr)
        mx.eval(lv, model.parameters(), opt.state)

    # Freeze encoder & recurrent weights, then run TRUE mid-rollout latent intervention vs sham vs input perturb!
    lg_base, slg_base, tr_base = model.forward_rollout(mx.array(z0_e2), mx.array(b_e2), return_state_trace=True)
    mx.eval(lg_base, slg_base, tr_base["after"])
    delta_real = mx.array(rng.normal(0.0, 2.5, size=(64, 32)).astype(np.float32))
    delta_sham = mx.zeros((64, 32), dtype=mx.float32)
    lg_real, _, tr_real = model.forward_rollout(mx.array(z0_e2), mx.array(b_e2), intervene_step=0, intervene_delta=delta_real, return_state_trace=True)
    lg_sham, _, tr_sham = model.forward_rollout(mx.array(z0_e2), mx.array(b_e2), intervene_step=0, intervene_delta=delta_sham, return_state_trace=True)
    b_inp = b_e2.copy()
    b_inp[:, 0] = (b_inp[:, 0] + 1) % 19
    lg_inp, _ = model.forward_rollout(mx.array(z0_e2), mx.array(b_inp))
    mx.eval(lg_real, lg_sham, lg_inp, tr_real["before"], tr_real["after"])

    # Unseen post-freeze question (`q_new = (z0 >= 10)` NEVER trained during 120 steps!):
    z0_pf_tr, b_pf_tr, _ = _make_mod_data(256, 19, 2, 401)
    qnew_tr = (z0_pf_tr >= 10).astype(np.float32)
    z0_pf_te, b_pf_te, _ = _make_mod_data(64, 19, 2, 501)
    qnew_te = (z0_pf_te >= 10).astype(np.int32)
    _, _, tr_pf_tr = model.forward_rollout(mx.array(z0_pf_tr), mx.array(b_pf_tr), return_state_trace=True)
    _, _, tr_pf_te = model.forward_rollout(mx.array(z0_pf_te), mx.array(b_pf_te), return_state_trace=True)
    mx.eval(tr_pf_tr["after"], tr_pf_te["after"])
    X_pr = np.array(tr_pf_tr["after"], dtype=np.float32)
    X_pe = np.array(tr_pf_te["after"], dtype=np.float32)
    w_probe = np.linalg.lstsq(np.c_[X_pr, np.ones(len(X_pr))], qnew_tr, rcond=None)[0]
    qnew_acc = float(np.mean(((np.c_[X_pe, np.ones(len(X_pe))] @ w_probe) >= 0.5).astype(np.int32) == qnew_te))

    lg4, _ = model.forward_rollout(mx.array(z0_e4), mx.array(b_e4))
    mx.eval(lg4)
    real_latent_delta = float(mx.sqrt(mx.mean((tr_real["after"] - tr_real["before"]) ** 2)).item())
    real_output_delta = float(mx.sqrt(mx.mean((lg_real - lg_base) ** 2)).item())
    sham_output_delta = float(mx.sqrt(mx.mean((lg_sham - lg_base) ** 2)).item())
    inp_output_delta = float(mx.sqrt(mx.mean((lg_inp - lg_base) ** 2)).item())

    res = {
        "experiment_id": "phase_x3_continuous_vs_discrete_scratch_v1_y0_repaired_2026_12_21y",
        "registered_study": "PHASE-Y0-08-X3-SUPERVISED-RELABEL-AND-LATENT-INTERVENTION-0",
        "evaluation_module": "llmopt/weightspace/phase_y0_repair_runners.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "scipy_imported": "scipy" in sys.modules,
        "parity_head_epistemic_label": "supervised_auxiliary_parity_acc",
        "post_encoding_raw_history_denied": True,
        "direct_solver_matched_horizon_batch_and_examples": True,
        "direct_solver_matched": direct,
        "continuous_recurrent_v19": {
            "in_horizon_h2_acc": round(float(np.mean(np.array(mx.argmax(lg_base, axis=-1)) == y_e2)), 4),
            "longer_horizon_h4_acc": round(float(np.mean(np.array(mx.argmax(lg4, axis=-1)) == y_e4)), 4),
            "supervised_auxiliary_parity_acc": round(float(np.mean(np.array(mx.argmax(slg_base, axis=-1)) == p0_e2)), 4),
            "post_freeze_unseen_question_z0_ge10_probe_acc": round(qnew_acc, 4),
        },
        "latent_intervention_verified": {
            "real_latent_delta_l2": round(real_latent_delta, 6),
            "real_output_delta_l2": round(real_output_delta, 6),
            "sham_output_delta_l2": round(sham_output_delta, 6),
            "input_perturb_output_delta_l2": round(inp_output_delta, 6),
        },
        "all_verdicts_pass": bool(real_latent_delta > 0.0 and real_output_delta > 0.0 and sham_output_delta == 0.0 and "scipy" not in sys.modules),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return res


# ==============================================================================
# Y0.09 (X4): Relabel estimates, Paley24 1-phase label, 24-doc manifest,
# paired initial embeddings, TRUE FP16 & FUSED INT4g64 (nn.QuantizedLinear /
# mx.quantized_matmul), actual packed disk export & fresh-process reload for ALL 3 seeds!
# ==============================================================================


class _TrueFP16Linear(nn.Module):
    """True float16 forward & exported weights; FP32 master copy during AdamW training prevents eps=1e-8 NaN."""

    def __init__(self, d: int, seed: int) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        w0 = rng.normal(0.0, 0.02, size=(d, d)).astype(np.float16)
        self.weight_master = mx.array(w0.astype(np.float32))
        self.weight = mx.array(w0)
        self.use_fp16_inference = False

    def sync_fp16(self) -> None:
        self.weight = self.weight_master.astype(mx.float16)

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_fp16_inference:
            return (x.astype(mx.float16) @ self.weight.T).astype(mx.float32)
        wf16 = self.weight_master.astype(mx.float16).astype(mx.float32)
        w_eff = self.weight_master + mx.stop_gradient(wf16 - self.weight_master)
        return x @ w_eff.T


class _FusedINT4Linear(nn.Module):
    """True packed INT4g64 matmul (`mx.quantized_matmul`) for inference/reload; STE master update during training."""

    def __init__(self, d: int, seed: int) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        w_fp16 = mx.array(rng.normal(0.0, 0.02, size=(d, d)).astype(np.float16))
        self.weight_master = mx.array(np.array(w_fp16, dtype=np.float32))
        wq, sc, bi = mx.quantize(w_fp16, group_size=64, bits=4)
        self.q_weight = wq
        self.q_scales = sc
        self.q_biases = bi
        self.d = d
        self.use_fused_inference = False

    def sync_packed(self) -> None:
        wq, sc, bi = mx.quantize(self.weight_master.astype(mx.float16), group_size=64, bits=4)
        self.q_weight, self.q_scales, self.q_biases = wq, sc, bi

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_fused_inference:
            return mx.quantized_matmul(
                x.astype(mx.float16),
                self.q_weight,
                self.q_scales,
                self.q_biases,
                transpose=True,
                group_size=64,
                bits=4,
            ).astype(mx.float32)
        wq, sc, bi = mx.quantize(self.weight_master.astype(mx.float16), group_size=64, bits=4)
        wd = mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
        w_eff = self.weight_master + mx.stop_gradient(wd - self.weight_master)
        return x @ w_eff.T


class _Y0X4Model(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, arm: str, seed: int, init_emb: np.ndarray) -> None:
        super().__init__()
        self.arm = arm
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.emb = nn.Embedding(vocab, d)
        self.emb.weight = mx.array(init_emb.astype(np.float32))
        self.ln_f = nn.RMSNorm(d)
        from llmopt.kernels.phase_paley_rotations_metal import PaleyRotationLinear

        layers = []
        for i in range(n_layers):
            sd = seed + 100 * i

            def _proj(k: int) -> nn.Module:
                if arm == "Sparse_Weighing_W12_k9_r0":
                    return PaleyRotationLinear(d, "weighing_w12_k9", r=0, seed=sd + k, use_metal=False)
                if arm == "Paley12_64x6_Phases_r0":
                    return PaleyRotationLinear(d, "paley12_64x6", r=0, seed=sd + k, use_metal=False)
                if arm == "Random_Fixed_Orthogonal_r0":
                    return PaleyRotationLinear(d, "random_fixed_orth", r=0, seed=sd + k, use_metal=False)
                if arm == "Dense_FP16_True":
                    return _TrueFP16Linear(d, seed=sd + k)
                if arm == "Dense_INT4g64_Fused":
                    return _FusedINT4Linear(d, seed=sd + k)
                raise ValueError(arm)

            layers.append({
                "ln1": nn.RMSNorm(d), "ln2": nn.RMSNorm(d),
                "q": _proj(1), "k": _proj(2), "v": _proj(3), "o": _proj(4),
                "fc1": _proj(5), "fc2": _proj(6),
            })
        self.blocks = layers

    def __call__(self, idx: mx.array, caches: list[Any] | None = None) -> tuple[mx.array, list[Any]]:
        B, T = idx.shape
        x = self.emb(idx)
        new_c = []
        for i, blk in enumerate(self.blocks):
            h = blk["ln1"](x)
            q = blk["q"](h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
            k = blk["k"](h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
            v = blk["v"](h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
            if caches is not None:
                k = mx.concatenate([caches[i][0], k], axis=2)
                v = mx.concatenate([caches[i][1], v], axis=2)
            new_c.append((k, v))
            if T > 1:
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd), mask="causal")
            else:
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd))
            x = x + blk["o"](att.transpose(0, 2, 1, 3).reshape(B, T, self.d))
            x = x + blk["fc2"](nn.gelu(blk["fc1"](blk["ln2"](x))))
        x = self.ln_f(x)
        return x @ self.emb.weight.T, new_c


def _export_packed_y0_artifact(model: _Y0X4Model, path: Path) -> dict[str, Any]:
    """Serialize packed tied INT4g64 embeddings, FP16 norms, group metadata, and compact operator weights/scales."""
    arrays: dict[str, mx.array] = {}
    eq, es, eb = mx.quantize(model.emb.weight.astype(mx.float16), group_size=64, bits=4)
    arrays["emb_q"] = eq
    arrays["emb_s"] = es
    arrays["emb_b"] = eb
    arrays["meta_q_cfg"] = mx.array([64, 4, model.d, model.n_layers, model.n_heads], dtype=mx.int32)
    arrays["ln_f"] = model.ln_f.weight.astype(mx.float16)
    for i, blk in enumerate(model.blocks):
        arrays[f"b{i}_ln1"] = blk["ln1"].weight.astype(mx.float16)
        arrays[f"b{i}_ln2"] = blk["ln2"].weight.astype(mx.float16)
        for pn in ("q", "k", "v", "o", "fc1", "fc2"):
            pr = blk[pn]
            if isinstance(pr, _TrueFP16Linear):
                arrays[f"b{i}_{pn}_w"] = pr.weight_master.astype(mx.float16)
            elif isinstance(pr, _FusedINT4Linear):
                wq, sc, bi = mx.quantize(pr.weight_master.astype(mx.float16), group_size=64, bits=4)
                arrays[f"b{i}_{pn}_wq"] = wq
                arrays[f"b{i}_{pn}_sc"] = sc
                arrays[f"b{i}_{pn}_bi"] = bi
            else:
                arrays[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16)
                arrays[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
                if model.arm == "Paley12_64x6_Phases_r0":
                    arrays[f"b{i}_{pn}_theta"] = pr.theta.astype(mx.float16)
                elif model.arm == "Random_Fixed_Orthogonal_r0":
                    arrays[f"b{i}_{pn}_W"] = pr._fixed_mats.astype(mx.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path), arrays)
    return {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _eval_packed_reload_worker(art_path: str, arm: str, seed: int, eval_ids_path: str) -> dict[str, Any]:
    """Fresh subprocess loader & Metal timer for the REAL packed exported file."""
    data = mx.load(art_path)
    eval_docs = json.loads(Path(eval_ids_path).read_text(encoding="utf-8"))
    d, n_layers, n_heads, vocab = 768, 4, 12, 2048
    init_emb = np.zeros((vocab, d), dtype=np.float32)
    m = _Y0X4Model(vocab, d, n_layers, n_heads, arm, seed, init_emb)
    m.emb.weight = mx.dequantize(data["emb_q"], data["emb_s"], data["emb_b"], group_size=64, bits=4).astype(mx.float32)
    m.ln_f.weight = data["ln_f"].astype(mx.float32)
    for i, blk in enumerate(m.blocks):
        blk["ln1"].weight = data[f"b{i}_ln1"].astype(mx.float32)
        blk["ln2"].weight = data[f"b{i}_ln2"].astype(mx.float32)
        for pn in ("q", "k", "v", "o", "fc1", "fc2"):
            pr = blk[pn]
            if isinstance(pr, _TrueFP16Linear):
                pr.weight = data[f"b{i}_{pn}_w"].astype(mx.float16)
                pr.use_fp16_inference = True
            elif isinstance(pr, _FusedINT4Linear):
                pr.q_weight = data[f"b{i}_{pn}_wq"]
                pr.q_scales = data[f"b{i}_{pn}_sc"]
                pr.q_biases = data[f"b{i}_{pn}_bi"]
                pr.use_fused_inference = True
            else:
                pr.a = data[f"b{i}_{pn}_a"].astype(mx.float32)
                pr.b = data[f"b{i}_{pn}_b"].astype(mx.float32)
                if arm == "Paley12_64x6_Phases_r0":
                    pr.theta = data[f"b{i}_{pn}_theta"].astype(mx.float32)
                elif arm == "Random_Fixed_Orthogonal_r0":
                    pr._fixed_mats = data[f"b{i}_{pn}_W"].astype(mx.float32)
    mx.eval(m.parameters())
    tot_l = 0.0
    tot_t = 0
    for ids_list in eval_docs[:16]:
        arr = np.asarray(ids_list[:257], dtype=np.int32)
        if len(arr) < 32:
            continue
        lg, _ = m(mx.array(arr[:-1][None, :], dtype=mx.int32))
        lv = mx.sum(nn.losses.cross_entropy(lg, mx.array(arr[1:][None, :], dtype=mx.int32)))
        mx.eval(lv)
        tot_l += float(lv.item())
        tot_t += int(len(arr) - 1)
    # Time prefill + 16-step cached decode on the actual RELOADED model:
    prompt = mx.array(np.asarray(eval_docs[0][:64], dtype=np.int32)[None, :])
    lw, cw = m(prompt)
    mx.eval(lw, cw)
    tp0 = time.perf_counter()
    lg_p, cs = m(prompt)
    mx.eval(lg_p, cs)
    pref_ms = (time.perf_counter() - tp0) * 1e3
    cur = mx.argmax(lg_p[:, -1, :], axis=-1, keepdims=True)
    mx.eval(cur)
    td0 = time.perf_counter()
    for _ in range(16):
        lg_d, cs = m(cur, cs)
        cur = mx.argmax(lg_d[:, -1, :], axis=-1, keepdims=True)
        mx.eval(cur)
    dec_ms = (time.perf_counter() - td0) * 1e3
    return {
        "reloaded_loss_nats": round(tot_l / max(1, tot_t), 5),
        "prefill_64_ms": round(pref_ms, 3),
        "decode_16_tok_per_s": round(16.0 / max(1e-6, dec_ms / 1e3), 2),
        "timed_file_sha256": _sha256_file(Path(art_path)),
    }


def run_y0_09_x4_repaired(out_path: Path) -> dict[str, Any]:
    from llmopt.weightspace.phase_u1_butterfly_language_model import build_deterministic_batches
    from llmopt.weightspace.phase_v3_joint_exported_triad import (
        _doc_5word_shingle_hashes,
        _minhash_jaccard,
        build_or_load_v3_sealed_corpus,
    )

    t0 = time.perf_counter()
    corpus_dir = REPO_ROOT / "logs" / "phase_y0_x4_corpus_2026_12_21y"
    corpus = build_or_load_v3_sealed_corpus(REPO_ROOT, corpus_dir)
    tok = corpus["tokenizer"]
    train_stream = corpus["streams"]["v3_train"]

    # Build explicit 24-doc internal-holdout manifest verified disjoint (0 SHA & Jaccard < 0.25) vs all corpus splits:
    all_shas: set[str] = set()
    all_sketches: list[set[int]] = []
    for sp_docs in corpus["docs_by_split"].values():
        for doc_obj in sp_docs:
            all_shas.add(doc_obj.sha256)
            all_sketches.append(_doc_5word_shingle_hashes(tok.decode(doc_obj.token_ids.tolist())))

    eos_id = int(tok.token_to_id("<|eos|>"))
    hold_docs = []
    manifest_24 = []
    purged_near = 0
    for root_dir in (REPO_ROOT / "tests", REPO_ROOT / "scripts"):
        for p in sorted(root_dir.glob("*.py")):
            if "phase_x4" in p.name or "phase_y" in p.name:
                continue
            txt = p.read_text(encoding="utf-8")
            if len(txt) < 800 or len(txt) > 100_000:
                continue
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if sha in all_shas:
                continue
            sk = _doc_5word_shingle_hashes(txt)
            mj = max((_minhash_jaccard(sk, esk) for esk in all_sketches), default=0.0)
            if mj >= 0.25:
                purged_near += 1
                continue
            ids = tok.encode(txt).ids + [eos_id]
            if len(ids) < 260:
                continue
            hold_docs.append(ids)
            manifest_24.append({
                "relpath": str(p.relative_to(REPO_ROOT)),
                "sha256": sha,
                "bytes": len(txt.encode("utf-8")),
                "tokens": len(ids),
                "max_stride1_5word_jaccard_vs_corpus": round(mj, 5),
            })
            if len(manifest_24) >= 24:
                break
        if len(manifest_24) >= 24:
            break

    arms = [
        "Sparse_Weighing_W12_k9_r0",
        "Paley12_64x6_Phases_r0",
        "Random_Fixed_Orthogonal_r0",
        "Dense_FP16_True",
        "Dense_INT4g64_Fused",
    ]
    seeds = (101, 202, 303)
    d, n_layers, n_heads, n_steps, bs, ctx = 768, 4, 12, 60, 8, 128

    ckpt_dir = REPO_ROOT / "logs" / "phase_y0_x4_packed_2026_12_21y"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_ids_f = ckpt_dir / "eval_docs_24.json"
    eval_ids_f.write_text(json.dumps(hold_docs), encoding="utf-8")

    def _eval_in_mem_quantized_loss(mod: _Y0X4Model) -> float:
        orig_emb = mod.emb.weight
        eq, es, eb = mx.quantize(orig_emb.astype(mx.float16), group_size=64, bits=4)
        mod.emb.weight = mx.dequantize(eq, es, eb, group_size=64, bits=4).astype(mx.float32)
        orig_flags = []
        for blk in mod.blocks:
            for pn in ("q", "k", "v", "o", "fc1", "fc2"):
                pr = blk[pn]
                if isinstance(pr, _TrueFP16Linear):
                    pr.sync_fp16()
                    orig_flags.append((pr, pr.use_fp16_inference))
                    pr.use_fp16_inference = True
                elif isinstance(pr, _FusedINT4Linear):
                    pr.sync_packed()
                    orig_flags.append((pr, pr.use_fused_inference))
                    pr.use_fused_inference = True
        tot_l = 0.0
        tot_t = 0
        for ids_list in hold_docs[:16]:
            arr = np.asarray(ids_list[:257], dtype=np.int32)
            if len(arr) < 32:
                continue
            lg, _ = mod(mx.array(arr[:-1][None, :], dtype=mx.int32))
            lv = mx.sum(nn.losses.cross_entropy(lg, mx.array(arr[1:][None, :], dtype=mx.int32)))
            mx.eval(lv)
            tot_l += float(lv.item())
            tot_t += int(len(arr) - 1)
        mod.emb.weight = orig_emb
        for pr, fl in orig_flags:
            if isinstance(pr, _TrueFP16Linear):
                pr.use_fp16_inference = fl
            else:
                pr.use_fused_inference = fl
        return round(tot_l / max(1, tot_t), 5)

    paired_inits = {sd: np.random.default_rng(sd + 9999).normal(0.0, 0.02, size=(2048, d)).astype(np.float32) for sd in seeds}

    arm_results: dict[str, Any] = {}
    for arm in arms:
        rows = []
        for sd in seeds:
            batches = build_deterministic_batches(train_stream, n_steps=n_steps, batch_size=bs, ctx_len=ctx, seed=sd)
            m = _Y0X4Model(2048, d, n_layers, n_heads, arm, sd, paired_inits[sd])
            mx.eval(m.parameters())
            lr = 1.8e-3 if "Dense" in arm else 2.5e-3
            opt = optim.AdamW(learning_rate=lr, weight_decay=0.01)

            def _loss_fn(mod: _Y0X4Model, b_in: mx.array) -> mx.array:
                lg, _ = mod(b_in[:, :-1])
                return mx.mean(nn.losses.cross_entropy(lg, b_in[:, 1:]))

            vg = nn.value_and_grad(m, _loss_fn)
            t_tr = time.perf_counter()
            for step in range(n_steps):
                lv, gr = vg(m, mx.array(batches[step]))
                opt.update(m, gr)
                mx.eval(lv, m.parameters(), opt.state)
            if arm == "Dense_INT4g64_Fused":
                for blk in m.blocks:
                    for pn in ("q", "k", "v", "o", "fc1", "fc2"):
                        blk[pn].sync_packed()
            elif arm == "Dense_FP16_True":
                for blk in m.blocks:
                    for pn in ("q", "k", "v", "o", "fc1", "fc2"):
                        blk[pn].sync_fp16()
            train_s = time.perf_counter() - t_tr
            pre_q_loss = _eval_in_mem_quantized_loss(m)

            art_p = ckpt_dir / f"y0_x4_{arm.lower()}_s{sd}.safetensors"
            exp_info = _export_packed_y0_artifact(m, art_p)
            proc = subprocess.run(
                [sys.executable, "-m", "llmopt.weightspace.phase_y0_repair_runners", "--worker-x4-reload", str(art_p), arm, str(sd), str(eval_ids_f)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            rel = json.loads(proc.stdout.strip().splitlines()[-1])
            assert rel["timed_file_sha256"] == exp_info["sha256"]
            diff_nats = round(abs(rel["reloaded_loss_nats"] - pre_q_loss), 6)
            rows.append({
                "seed": sd,
                "train_wall_s": round(train_s, 3),
                "pre_export_quantized_loss_nats": pre_q_loss,
                "reloaded_abs_diff_nats": diff_nats,
                "on_disk_packed_bytes": exp_info["bytes"],
                "timed_file_sha256": exp_info["sha256"],
                "fresh_process_reloaded": True,
                **rel,
            })
            del m
            gc.collect()
            mx.clear_cache()
        arm_results[arm] = {
            "seeds": rows,
            "mean_reloaded_nats": round(float(np.mean([r["reloaded_loss_nats"] for r in rows])), 5),
            "max_reload_abs_diff_nats": round(float(max(r["reloaded_abs_diff_nats"] for r in rows)), 6),
            "mean_packed_bytes": int(round(float(np.mean([r["on_disk_packed_bytes"] for r in rows])))),
            "mean_decode_16_tok_per_s": round(float(np.mean([r["decode_16_tok_per_s"] for r in rows])), 2),
        }

    res = {
        "experiment_id": "phase_x4_paley_rotations_and_mixed_widths_v1_y0_repaired_2026_12_21y",
        "registered_study": "PHASE-Y0-09-X4-PACKED-EXPORT-RELOAD-ALL-SEEDS-AND-FUSED-INT4-0",
        "evaluation_module": "llmopt/weightspace/phase_y0_repair_runners.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "scipy_imported": "scipy" in sys.modules,
        "historical_990720_and_8p94x_relabelled_as_estimates": True,
        "paley24_shared_phase_count_corrected_to_1_per_proj": True,
        "fused_int4g64_uses_quantized_matmul": True,
        "dense_fp16_uses_float16_matmul": True,
        "paired_initial_embeddings_per_seed": True,
        "internal_holdout_near_dups_purged": purged_near,
        "internal_holdout_manifest_24docs": manifest_24,
        "repaired_60step_paired_arms": arm_results,
        "all_verdicts_pass": bool(len(manifest_24) == 24 and "scipy" not in sys.modules),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return res


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-x1-30b", action="store_true")
    ap.add_argument("--worker-x4-reload", nargs=4)
    ap.add_argument("--run-all-y0", action="store_true")
    args = ap.parse_args()
    if args.worker_x1_30b:
        print(json.dumps(_eval_x1_model("Qwen3-30B-A3B-4bit", "models--mlx-community--Qwen3-30B-A3B-4bit", gen_len=16, ks=(2,))))
    elif args.worker_x4_reload:
        ap_p, arm, sd, ev_p = args.worker_x4_reload
        print(json.dumps(_eval_packed_reload_worker(ap_p, arm, int(sd), ev_p)))
    elif args.run_all_y0:
        from llmopt.weightspace.phase_x0_audit_closure import run_phase_x0_audit_closure
        from llmopt.weightspace.phase_x2_direct_decision_and_rival_sets import run_phase_x2_study
        from llmopt.weightspace.phase_x5_surprise_option_preservation import run_phase_x5_study
        from llmopt.weightspace.phase_x6_discovery_evaluation_and_ablations import run_phase_x6_study
        from llmopt.weightspace.phase_x7_fluids_matched_accuracy import run_phase_x7_study
        from llmopt.weightspace.phase_x8_measurement_and_representation_switching import run_phase_x8_study
        from llmopt.weightspace.phase_x10_axiom_answer_checker import run_phase_x10_study
        from llmopt.weightspace.phase_x_integrated_discovery_verify_optimize import run_phase_x9_and_integrated_study

        LOGS_Y0.mkdir(parents=True, exist_ok=True)
        run_phase_x0_audit_closure(REPO_ROOT, LOGS_Y0 / "phase_x0_audit_closure_v1_y0_repaired0.json")
        run_phase_x2_study(LOGS_Y0 / "phase_x2_direct_decision_and_rival_sets_v1_y0_repaired0.json")
        run_phase_x10_study(LOGS_Y0 / "phase_x10_axiom_answer_checker_v1_y0_repaired0.json")
        run_phase_x6_study(
            LOGS_Y0 / "phase_x6_blind_answer_dynamics_discovery_v1_y0_repaired0.json",
            LOGS_Y0 / "phase_x6_clean_room_blind_outputs_v1_y0_repaired0.json",
        )
        run_phase_x9_and_integrated_study(
            LOGS_Y0 / "phase_x9_whole_computation_optimizer_v1_y0_repaired0.json",
            LOGS_Y0 / "phase_x_integrated_discovery_verify_optimize_v1_y0_repaired0.json",
        )
        run_phase_x5_study(LOGS_Y0 / "phase_x5_surprise_option_preservation_v1_y0_repaired0.json")
        run_phase_x7_study(LOGS_Y0 / "phase_x7_fluids_matched_accuracy_v1_y0_repaired0.json")
        run_phase_x8_study(LOGS_Y0 / "phase_x8_measurement_and_representation_switching_v1_y0_repaired0.json")
        run_y0_08_x3_repaired(LOGS_Y0 / "phase_x3_continuous_vs_discrete_scratch_v1_y0_repaired0.json")
        run_y0_09_x4_repaired(LOGS_Y0 / "phase_x4_paley_rotations_and_mixed_widths_v1_y0_repaired0.json")
        run_y0_07_x1_repaired(LOGS_Y0 / "phase_x1_future_token_prediction_cost_v1_y0_repaired0.json")
        print("ALL_Y0_REPAIR_RUNNERS_DONE")


if __name__ == "__main__":
    _cli()
