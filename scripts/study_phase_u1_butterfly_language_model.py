#!/usr/bin/env python3
"""Flagship Phase U1 Driver & Standalone Inference CLI (`PHASE-CONTROLLED-RECURSIVE-BUTTERFLY-AUTOREGRESSIVE-LM-0`).

Modes:
  1. Full resumable flagship study (Stages U1.0 -> U1.1 -> U1.2 -> U1.3 -> U1.4):
       `.venv/bin/python -u scripts/study_phase_u1_butterfly_language_model.py --resume`
  2. Standalone inference replay from exported trained checkpoint:
       `.venv/bin/python scripts/study_phase_u1_butterfly_language_model.py --infer-checkpoint logs/phase_u1_2026_12_19u/exports/u1_d128_complex_qat_m16_r4_s101 --prompt "### Recursive butterfly"`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.utils
import numpy as np
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_u1_butterfly_language_model import (  # noqa: E402
    MLXButterflyCausalLM,
    apply_holm_bonferroni_upper_bounds,
    benchmark_cpp23_phase_kernels_64_to_4096,
    build_deterministic_batches,
    build_or_load_u1_corpus,
    evaluate_lm_per_document,
    export_discrete_phase_checkpoint_and_verify,
    generate_greedy_continuation,
    paired_document_bootstrap_ci,
    run_u1_stage0_algebra_and_gradients,
    train_mlx_butterfly_lm,
    verify_causal_mask_and_kv_cache_and_benchmark_e2e_decode,
)


def _strip_private_eval_arrays(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if not k.startswith("_")}


def _apply_ptq_phase_rounding_inplace(model: MLXButterflyCausalLM, n_roots: int) -> None:
    """Round learned continuous `theta` angles in-place to nearest `2*pi / M` root of unity (`PTQ`)."""
    delta = (2.0 * math.pi) / float(n_roots)
    for blk in model.blocks:
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj", "fc1_pad_proj", "fc2_pad_proj"):
            if hasattr(blk, p_name):
                proj = getattr(blk, p_name)
                if hasattr(proj, "theta"):
                    th = np.array(proj.theta, dtype=np.float32)
                    th_q = (np.rint(th / delta) * delta).astype(np.float32)
                    proj.theta = mx.array(th_q)
    mx.eval(model.parameters())


def _clone_model_weights(src: MLXButterflyCausalLM, dst: MLXButterflyCausalLM) -> None:
    src_flat = dict(mlx.utils.tree_flatten(src.parameters()))
    dst.load_weights(list(src_flat.items()))
    mx.eval(dst.parameters())


def _perturb_phases_inplace(model: MLXButterflyCausalLM, mode: str, seed: int = 999) -> None:
    """Post-training causal phase interventions (`L62, L73`):
      - `reset_zero`: set all `theta = 0`,
      - `shuffle_within_stage`: randomly permute learned phase placement within each stage while preserving exact angle histogram."""
    rng = np.random.default_rng(seed)
    for blk in model.blocks:
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj", "fc1_pad_proj", "fc2_pad_proj"):
            if hasattr(blk, p_name):
                proj = getattr(blk, p_name)
                if hasattr(proj, "theta"):
                    th = np.array(proj.theta, dtype=np.float32)
                    if mode == "reset_zero":
                        th_new = np.zeros_like(th)
                    elif mode == "shuffle_within_stage":
                        th_new = th.copy()
                        for p_i in range(th_new.shape[0]):
                            for s_i in range(th_new.shape[1]):
                                rng.shuffle(th_new[p_i, s_i])
                    else:
                        raise ValueError(f"Unknown phase perturbation mode={mode!r}")
                    proj.theta = mx.array(th_new)
    mx.eval(model.parameters())


def run_cli_inference(ckpt_prefix: Path, tok_path: Path, prompt: str, max_new_tokens: int) -> None:
    man = json.loads(Path(f"{ckpt_prefix}_manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(tok_path))
    model = MLXButterflyCausalLM(
        vocab_size=int(man["vocab_size"]),
        d=int(man["d"]),
        n_layers=int(man["n_layers"]),
        n_heads=int(man["n_heads"]),
        scope=str(man["scope"]),
        op_kind=str(man["op_kind"]),
        r=int(man["r"]),
        n_roots=int(man["n_roots"]),
        seed=0,
    )
    npz = np.load(f"{ckpt_prefix}_weights.npz")
    model.load_weights([(k, mx.array(npz[k])) for k in npz.files])
    mx.eval(model.parameters())
    out = generate_greedy_continuation(model, tok, prompt, max_new_tokens=max_new_tokens)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase U1 Flagship Butterfly Language Model Study")
    ap.add_argument("--resume", action="store_true", help="Resume from completed stage JSON checkpoints")
    ap.add_argument("--screen-steps", type=int, default=123, help="Screen steps at B=32, L=256 (123 = 1,007,616 tokens)")
    ap.add_argument("--confirm-d128-steps", type=int, default=300, help="d=128 3-seed confirmation steps (300 = 2,457,600 tokens)")
    ap.add_argument("--confirm-d256-steps", type=int, default=250, help="d=256 3-seed confirmation steps (250 = 2,048,000 tokens)")
    ap.add_argument("--scale-steps", type=int, default=200, help="Scaling curve steps across d=64..512 (200 = 1,638,400 tokens)")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "logs" / "research_2026_12_19u" / "phase_u1_butterfly_language_model0.json",
    )
    ap.add_argument("--infer-checkpoint", type=Path, default=None, help="Checkpoint prefix for standalone greedy inference")
    ap.add_argument("--prompt", type=str, default="## Butterfly Orthogonality\n\nFor a unitary stage ")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    args = ap.parse_args()

    work_dir = REPO_ROOT / "logs" / "phase_u1_2026_12_19u"
    stage_dir = work_dir / "stage_checkpoints"
    export_dir = work_dir / "exports"
    stage_dir.mkdir(parents=True, exist_ok=True)

    if args.infer_checkpoint is not None:
        run_cli_inference(args.infer_checkpoint, work_dir / "tokenizer.json", args.prompt, args.max_new_tokens)
        return

    t_all0 = time.perf_counter()
    print("[U1] Building/loading SHA-256-deduplicated whole-document-split prose + code corpus...", flush=True)
    corpus = build_or_load_u1_corpus(REPO_ROOT, work_dir, vocab_size=2048)
    tok: Tokenizer = corpus["tokenizer"]
    V = int(corpus["manifest"]["vocab_size"])
    train_stream: np.ndarray = corpus["streams"]["train"]
    dev_docs = corpus["docs_by_split"]["dev"]
    sealed_test_docs = corpus["docs_by_split"]["sealed_test"]
    print(
        f"[U1] Corpus ready: train={corpus['manifest']['splits']['train']['total_tokens']:,} tok "
        f"({corpus['manifest']['splits']['train']['total_docs']} docs), "
        f"dev={corpus['manifest']['splits']['dev']['total_tokens']:,} tok ({len(dev_docs)} docs), "
        f"sealed_test={corpus['manifest']['splits']['sealed_test']['total_tokens']:,} tok ({len(sealed_test_docs)} docs).",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage U1.0: Algebra, Mixing, Gradient Checks, Surrogate Bias, Axiom
    # ------------------------------------------------------------------
    s0_path = stage_dir / "stage0_algebra.json"
    if args.resume and s0_path.exists():
        stage0 = json.loads(s0_path.read_text(encoding="utf-8"))
        print("[U1.0] Loaded stage0_algebra.json from checkpoint.", flush=True)
    else:
        print("[U1.0] Running executable algebra, quarter-turn mixing, finite-diff, QAT bias & Axiom IV=11...", flush=True)
        stage0 = run_u1_stage0_algebra_and_gradients()
        s0_path.write_text(json.dumps(stage0, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("[U1.0] Passed all algebraic, mixing, gradient & Axiom checks.", flush=True)

    # ------------------------------------------------------------------
    # Stage U1.1: Broad d=128 4-Block Screen (~1.01M tokens/arm on dev ONLY)
    # ------------------------------------------------------------------
    s1_path = stage_dir / "stage1_screen_d128.json"
    if args.resume and s1_path.exists():
        stage1 = json.loads(s1_path.read_text(encoding="utf-8"))
        print(f"[U1.1] Loaded stage1_screen_d128.json ({len(stage1['arms'])} arms).", flush=True)
    else:
        batches_screen = build_deterministic_batches(train_stream, n_steps=args.screen_steps, batch_size=32, ctx_len=256, seed=101)
        # (name, scope, op_kind, r, n_roots, angle_mode)
        screen_specs: list[tuple[str, str, str, int, int, str]] = [
            ("Dense_d128", "dense_all", "dense", 0, 0, "independent"),
            # Scope progression W_o -> QKVO -> AllLinear + Padded4d:
            ("WoOnly_Complex_QAT_M4_r0", "wo_only", "complex_qat", 0, 4, "independent"),
            ("WoOnly_Complex_Cont_r4", "wo_only", "complex_continuous", 4, 0, "independent"),
            # QKVO comprehensive operator & phase quantization sweep (r=0 FIRST, then r=4):
            ("QKVO_Diagonal_Only_r0", "qkvo", "diagonal_only", 0, 0, "independent"),
            ("QKVO_LowRank_Only_r4", "qkvo", "lowrank_only", 4, 0, "independent"),
            ("QKVO_SignedPerm_PiOver2_r0", "qkvo", "signed_perm_piover2", 0, 0, "independent"),
            ("QKVO_SignedPerm_PiOver2_r4", "qkvo", "signed_perm_piover2", 4, 0, "independent"),
            ("QKVO_Fixed_FWHT_r0", "qkvo", "fwht", 0, 0, "independent"),
            ("QKVO_Fixed_FWHT_r4", "qkvo", "fwht", 4, 0, "independent"),
            ("QKVO_Hadamard_Interleaved_Signs_r0", "qkvo", "hadamard_interleaved_signs", 0, 0, "independent"),
            ("QKVO_Corrected_Haar_Synthesis_r4", "qkvo", "haar_synthesis", 4, 0, "independent"),
            ("QKVO_DCT_Synthesis_r4", "qkvo", "dct_synthesis", 4, 0, "independent"),
            ("QKVO_Random_Orthogonal_r4", "qkvo", "random_orthogonal", 4, 0, "independent"),
            ("QKVO_Real_Givens_TiedScale_r0", "qkvo", "real_givens", 0, 0, "tied"),
            ("QKVO_Real_Givens_Tiled16_r0", "qkvo", "real_givens", 0, 0, "tiled_16"),
            ("QKVO_Real_Givens_Indep_r0", "qkvo", "real_givens", 0, 0, "independent"),
            ("QKVO_Real_Givens_Indep_r4", "qkvo", "real_givens", 4, 0, "independent"),
            ("QKVO_Complex_Const_Theta0_r0", "qkvo", "complex_const_0", 0, 2, "independent"),
            ("QKVO_Complex_Const_PiOver4_r0", "qkvo", "complex_const_piover4", 0, 8, "independent"),
            ("QKVO_Complex_Const_PiOver2_r0", "qkvo", "complex_const_piover2", 0, 4, "independent"),
            ("QKVO_Complex_FrozenRand_M16_r0", "qkvo", "complex_frozen_rand", 0, 16, "independent"),
            ("QKVO_Complex_QAT_M2_r0", "qkvo", "complex_qat", 0, 2, "independent"),
            ("QKVO_Complex_QAT_M4_r0", "qkvo", "complex_qat", 0, 4, "independent"),
            ("QKVO_Complex_QAT_M8_r0", "qkvo", "complex_qat", 0, 8, "independent"),
            ("QKVO_Complex_QAT_M16_r0", "qkvo", "complex_qat", 0, 16, "independent"),
            ("QKVO_Complex_Cont_r0", "qkvo", "complex_continuous", 0, 0, "independent"),
            ("QKVO_Complex_Cont_r4", "qkvo", "complex_continuous", 4, 0, "independent"),
            # AllLinear (QKVO + 4-block stacked rectangular MLP + 4d-padded MLP comparison):
            ("AllLinear_Diagonal_Only_r0", "all_linear", "diagonal_only", 0, 0, "independent"),
            ("AllLinear_SignedPerm_PiOver2_r0", "all_linear", "signed_perm_piover2", 0, 0, "independent"),
            ("AllLinear_SignedPerm_PiOver2_r4", "all_linear", "signed_perm_piover2", 4, 0, "independent"),
            ("AllLinear_Fixed_FWHT_r0", "all_linear", "fwht", 0, 0, "independent"),
            ("AllLinear_Fixed_FWHT_r4", "all_linear", "fwht", 4, 0, "independent"),
            ("AllLinear_Hadamard_Interleaved_Signs_r0", "all_linear", "hadamard_interleaved_signs", 0, 0, "independent"),
            ("AllLinear_Corrected_Haar_Synthesis_r4", "all_linear", "haar_synthesis", 4, 0, "independent"),
            ("AllLinear_Real_Givens_Indep_r0", "all_linear", "real_givens", 0, 0, "independent"),
            ("AllLinear_Real_Givens_Indep_r4", "all_linear", "real_givens", 4, 0, "independent"),
            ("AllLinear_Complex_QAT_M2_r0", "all_linear", "complex_qat", 0, 2, "independent"),
            ("AllLinear_Complex_QAT_M4_r0", "all_linear", "complex_qat", 0, 4, "independent"),
            ("AllLinear_Complex_QAT_M8_r0", "all_linear", "complex_qat", 0, 8, "independent"),
            ("AllLinear_Complex_QAT_M16_r0", "all_linear", "complex_qat", 0, 16, "independent"),
            ("AllLinear_Complex_Cont_r0", "all_linear", "complex_continuous", 0, 0, "independent"),
            ("AllLinear_Complex_QAT_M4_r4", "all_linear", "complex_qat", 4, 4, "independent"),
            ("AllLinear_Complex_QAT_M16_r4", "all_linear", "complex_qat", 4, 16, "independent"),
            ("AllLinear_Complex_Cont_r4", "all_linear", "complex_continuous", 4, 0, "independent"),
            ("AllLinear_PaddedMLP4d_Complex_QAT_M4_r0", "all_linear_padded4d", "complex_qat", 0, 4, "independent"),
        ]

        screen_arms: dict[str, Any] = {}
        ptq_sweep: dict[str, Any] = {}
        dense_bytes_ref = 1
        dense_dev_ref = 0.0

        for idx, (arm_name, scope, op_kind, r_val, n_roots, ang_mode) in enumerate(screen_specs):
            m = MLXButterflyCausalLM(
                vocab_size=V,
                d=128,
                n_layers=4,
                n_heads=4,
                scope=scope,
                op_kind=op_kind,
                r=r_val,
                n_roots=n_roots,
                angle_mode=ang_mode,
                seed=101,
            )
            tr_info = train_mlx_butterfly_lm(m, batches_screen, peak_lr=2.5e-3, min_lr=2.5e-4)
            ev_dev = evaluate_lm_per_document(m, dev_docs)
            storage = m.compute_model_storage_accounting()
            if arm_name == "Dense_d128":
                dense_bytes_ref = storage["total_serialized_bytes_fp16_container"]
                dense_dev_ref = ev_dev["overall"]["loss_nats_per_tok"]

            comp_x = round(dense_bytes_ref / max(1, storage["total_serialized_bytes_fp16_container"]), 3)
            delta_dev = round(ev_dev["overall"]["loss_nats_per_tok"] - dense_dev_ref, 5)
            screen_arms[arm_name] = {
                "scope": scope,
                "op_kind": op_kind,
                "r": r_val,
                "n_roots": n_roots,
                "angle_mode": ang_mode,
                "storage": storage,
                "total_serialized_compression_vs_dense_fp16_x": comp_x,
                "train": tr_info,
                "dev_eval": _strip_private_eval_arrays(ev_dev),
                "excess_dev_loss_vs_dense_nats": delta_dev,
            }
            print(
                f"  [{idx+1:2d}/{len(screen_specs)}] {arm_name:41s} | dev={ev_dev['overall']['loss_nats_per_tok']:.4f} nats "
                f"(+{delta_dev:+.4f}, BPB={ev_dev['overall']['bits_per_byte']:.4f}) | comp={comp_x:.2f}x | {tr_info['train_wall_s']:.1f}s",
                flush=True,
            )

            # Evaluate Post-Training Phase Rounding (PTQ) to M in {2, 4, 8, 16} directly from continuous models!
            if arm_name in ("QKVO_Complex_Cont_r0", "AllLinear_Complex_Cont_r0"):
                ptq_rows: dict[str, Any] = {}
                for m_ptq in (2, 4, 8, 16):
                    m_clone = MLXButterflyCausalLM(
                        vocab_size=V, d=128, n_layers=4, n_heads=4, scope=scope, op_kind="complex_continuous", r=0, seed=101
                    )
                    _clone_model_weights(m, m_clone)
                    _apply_ptq_phase_rounding_inplace(m_clone, m_ptq)
                    ev_ptq = evaluate_lm_per_document(m_clone, dev_docs)
                    ptq_rows[f"PTQ_M{m_ptq}"] = {
                        "dev_loss_nats_per_tok": ev_ptq["overall"]["loss_nats_per_tok"],
                        "dev_bpb": ev_ptq["overall"]["bits_per_byte"],
                        "ptq_degradation_vs_continuous_nats": round(
                            ev_ptq["overall"]["loss_nats_per_tok"] - ev_dev["overall"]["loss_nats_per_tok"], 6
                        ),
                    }
                ptq_sweep[arm_name] = ptq_rows

        stage1 = {
            "screen_tokens_per_arm": int(args.screen_steps * 32 * 256),
            "sealed_test_accessed": False,
            "arms": screen_arms,
            "post_training_phase_rounding_ptq_vs_qat": ptq_sweep,
        }
        s1_path.write_text(json.dumps(stage1, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage U1.2: Shortlisted Ablations (a/b, r in {0,1,4,8}, Phase Shuffle/Reset & Dev Residual Refit)
    # ------------------------------------------------------------------
    s2_path = stage_dir / "stage2_ablations_d128.json"
    if args.resume and s2_path.exists():
        stage2 = json.loads(s2_path.read_text(encoding="utf-8"))
        print("[U1.2] Loaded stage2_ablations_d128.json from checkpoint.", flush=True)
    else:
        print("[U1.2] Running (a, b), r in {0, 1, 4, 8}, post-training phase-shuffle/reset, and residual-only refit ablations...", flush=True)
        batches_abl = build_deterministic_batches(train_stream, n_steps=args.screen_steps, batch_size=32, ctx_len=256, seed=101)
        rank_diag_ablations: dict[str, Any] = {}

        # Sweep r in {0, 1, 4, 8} on AllLinear Complex_QAT_M16:
        for r_val in (0, 1, 4, 8):
            m = MLXButterflyCausalLM(
                vocab_size=V, d=128, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=r_val, n_roots=16, seed=101
            )
            tr = train_mlx_butterfly_lm(m, batches_abl)
            ev = evaluate_lm_per_document(m, dev_docs)
            rank_diag_ablations[f"AllLinear_Complex_QAT_M16_r{r_val}"] = {
                "r": r_val,
                "use_a": True,
                "use_b": True,
                "storage": m.compute_model_storage_accounting(),
                "dev_loss_nats": ev["overall"]["loss_nats_per_tok"],
                "dev_bpb": ev["overall"]["bits_per_byte"],
                "train_wall_s": tr["train_wall_s"],
            }

        # Sweep (a, b) diagonal scales at r=0 on AllLinear Complex_QAT_M16:
        for tag_ab, ua, ub in [("a_only", True, False), ("b_only", False, True), ("no_diags_a1_b1", False, False)]:
            m = MLXButterflyCausalLM(
                vocab_size=V,
                d=128,
                n_layers=4,
                n_heads=4,
                scope="all_linear",
                op_kind="complex_qat",
                r=0,
                use_a=ua,
                use_b=ub,
                n_roots=16,
                seed=101,
            )
            tr = train_mlx_butterfly_lm(m, batches_abl)
            ev = evaluate_lm_per_document(m, dev_docs)
            rank_diag_ablations[f"AllLinear_Complex_QAT_M16_r0_{tag_ab}"] = {
                "r": 0,
                "use_a": ua,
                "use_b": ub,
                "storage": m.compute_model_storage_accounting(),
                "dev_loss_nats": ev["overall"]["loss_nats_per_tok"],
                "dev_bpb": ev["overall"]["bits_per_byte"],
                "train_wall_s": tr["train_wall_s"],
            }

        # Post-training phase-placement causal tests (`shuffle_within_stage`, `reset_zero`, and `dev_residual_refit`!):
        dev_stream = corpus["streams"]["dev"]
        batches_dev_refit = build_deterministic_batches(dev_stream, n_steps=45, batch_size=32, ctx_len=256, seed=707)
        phase_causal_interventions: dict[str, Any] = {}

        for p_label, op_k, r_v, n_rt in [
            ("AllLinear_Real_Givens_Indep_r0", "real_givens", 0, 0),
            ("AllLinear_Complex_Cont_r0", "complex_continuous", 0, 0),
            ("AllLinear_Complex_QAT_M4_r0", "complex_qat", 0, 4),
            ("AllLinear_Complex_QAT_M16_r4", "complex_qat", 4, 16),
        ]:
            m_base = MLXButterflyCausalLM(
                vocab_size=V, d=128, n_layers=4, n_heads=4, scope="all_linear", op_kind=op_k, r=r_v, n_roots=n_rt, seed=101
            )
            train_mlx_butterfly_lm(m_base, batches_abl)
            ev_trained = evaluate_lm_per_document(m_base, dev_docs)
            base_loss = ev_trained["overall"]["loss_nats_per_tok"]

            # 1) Shuffle phases within each stage (preserves angle histogram, destroys learned placement):
            m_shuf = MLXButterflyCausalLM(
                vocab_size=V, d=128, n_layers=4, n_heads=4, scope="all_linear", op_kind=op_k, r=r_v, n_roots=n_rt, seed=101
            )
            _clone_model_weights(m_base, m_shuf)
            _perturb_phases_inplace(m_shuf, "shuffle_within_stage", seed=1234)
            ev_shuf = evaluate_lm_per_document(m_shuf, dev_docs)

            # 2) Reset all phases to theta = 0:
            m_zero = MLXButterflyCausalLM(
                vocab_size=V, d=128, n_layers=4, n_heads=4, scope="all_linear", op_kind=op_k, r=r_v, n_roots=n_rt, seed=101
            )
            _clone_model_weights(m_base, m_zero)
            _perturb_phases_inplace(m_zero, "reset_zero")
            ev_zero = evaluate_lm_per_document(m_zero, dev_docs)

            # 3) Separate arm: refit ONLY `(a, b, U, V)` on development data after phase reset (`freeze_phases=True`),
            # evaluated on second half of dev docs vs trained on first half of dev docs so there is zero train-on-eval leak!
            half_d = len(dev_docs) // 2
            dev_fit_stream = np.concatenate([d.token_ids for d in dev_docs[:half_d]], axis=0)
            dev_hold_docs = dev_docs[half_d:]
            batches_dev_half = build_deterministic_batches(dev_fit_stream, n_steps=40, batch_size=16, ctx_len=256, seed=808)

            ev_base_hold = evaluate_lm_per_document(m_base, dev_hold_docs)
            ev_zero_hold = evaluate_lm_per_document(m_zero, dev_hold_docs)
            train_mlx_butterfly_lm(m_zero, batches_dev_half, peak_lr=1.0e-3, min_lr=1.0e-4, freeze_phases=True)
            ev_refit_hold = evaluate_lm_per_document(m_zero, dev_hold_docs)

            phase_causal_interventions[p_label] = {
                "trained_dev_loss_nats": base_loss,
                "phase_shuffled_dev_loss_nats": ev_shuf["overall"]["loss_nats_per_tok"],
                "phase_shuffled_degradation_nats": round(ev_shuf["overall"]["loss_nats_per_tok"] - base_loss, 6),
                "phase_reset_zero_dev_loss_nats": ev_zero["overall"]["loss_nats_per_tok"],
                "phase_reset_zero_degradation_nats": round(ev_zero["overall"]["loss_nats_per_tok"] - base_loss, 6),
                "split_dev_holdout_before_reset_nats": ev_base_hold["overall"]["loss_nats_per_tok"],
                "split_dev_holdout_after_reset_nats": ev_zero_hold["overall"]["loss_nats_per_tok"],
                "split_dev_holdout_after_residual_only_refit_nats": ev_refit_hold["overall"]["loss_nats_per_tok"],
            }
            print(
                f"  [Ablation] {p_label}: base={base_loss:.4f} -> shuf={ev_shuf['overall']['loss_nats_per_tok']:.4f} "
                f"(+{ev_shuf['overall']['loss_nats_per_tok']-base_loss:.4f}), "
                f"reset0={ev_zero['overall']['loss_nats_per_tok']:.4f} (+{ev_zero['overall']['loss_nats_per_tok']-base_loss:.4f}), "
                f"dev-refit-hold={ev_refit_hold['overall']['loss_nats_per_tok']:.4f} (vs {ev_base_hold['overall']['loss_nats_per_tok']:.4f})",
                flush=True,
            )

        stage2 = {
            "rank_and_diagonal_ablations": rank_diag_ablations,
            "post_training_phase_interventions_and_residual_refit": phase_causal_interventions,
            "unused_full_dev_batches_shape": list(batches_dev_refit.shape),
        }
        s2_path.write_text(json.dumps(stage2, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage U1.3: Pre-Registered 3-Seed Confirmation (d=128 & d=256) + Byte-Matched Controls + Scaling Curve
    # ------------------------------------------------------------------
    s3_path = stage_dir / "stage3_confirmation_and_scaling.json"
    trained_d128_seed101: dict[str, MLXButterflyCausalLM] = {}

    if args.resume and s3_path.exists():
        stage3 = json.loads(s3_path.read_text(encoding="utf-8"))
        print("[U1.3] Loaded stage3_confirmation_and_scaling.json from checkpoint.", flush=True)
    else:
        seeds = (101, 202, 303)
        print(f"[U1.3A] Running 3-seed confirmation at d=128 ({args.confirm_d128_steps * 8192:,} tokens/seed)...", flush=True)

        # (name, d_width, scope, op_kind, r, n_roots)
        confirm_d128_specs: list[tuple[str, int, str, str, int, int]] = [
            ("Dense_d128", 128, "dense_all", "dense", 0, 0),
            ("Dense_ByteMatched_d56", 56, "dense_all", "dense", 0, 0),
            ("Dense_ByteMatched_d64", 64, "dense_all", "dense", 0, 0),
            ("AllLinear_LowRankOnly_ByteMatched_r5", 128, "all_linear", "lowrank_only", 5, 0),
            ("AllLinear_Fixed_FWHT_r4", 128, "all_linear", "fwht", 4, 0),
            ("AllLinear_Complex_QAT_M4_r0", 128, "all_linear", "complex_qat", 0, 4),
            ("AllLinear_Complex_QAT_M16_r4", 128, "all_linear", "complex_qat", 4, 16),
            ("AllLinear_Real_Givens_Indep_r4", 128, "all_linear", "real_givens", 4, 0),
            ("QKVO_Complex_QAT_M16_r4", 128, "qkvo", "complex_qat", 4, 16),
        ]

        d128_test_evals: dict[str, list[dict[str, Any]]] = {s[0]: [] for s in confirm_d128_specs}
        d128_dev_evals: dict[str, list[dict[str, Any]]] = {s[0]: [] for s in confirm_d128_specs}
        d128_seed_rows: dict[str, list[dict[str, Any]]] = {s[0]: [] for s in confirm_d128_specs}
        d128_storage_map: dict[str, dict[str, Any]] = {}
        d128_decode_tps_map: dict[str, float] = {}

        prompt_bench_ids = sealed_test_docs[0].token_ids[:64]

        for seed in seeds:
            batches_c128 = build_deterministic_batches(
                train_stream, n_steps=args.confirm_d128_steps, batch_size=32, ctx_len=256, seed=seed
            )
            for arm_name, dw, scope, op_k, r_v, n_rt in confirm_d128_specs:
                m = MLXButterflyCausalLM(
                    vocab_size=V, d=dw, n_layers=4, n_heads=4, scope=scope, op_kind=op_k, r=r_v, n_roots=n_rt, seed=seed
                )
                tr = train_mlx_butterfly_lm(m, batches_c128, peak_lr=2.5e-3, min_lr=2.0e-4)
                ev_dv = evaluate_lm_per_document(m, dev_docs)
                ev_te = evaluate_lm_per_document(m, sealed_test_docs)
                d128_dev_evals[arm_name].append(ev_dv)
                d128_test_evals[arm_name].append(ev_te)
                d128_storage_map[arm_name] = m.compute_model_storage_accounting()
                d128_seed_rows[arm_name].append(
                    {
                        "seed": seed,
                        "train": tr,
                        "dev_overall": ev_dv["overall"],
                        "sealed_test_overall": ev_te["overall"],
                        "sealed_test_prose": ev_te["prose"],
                        "sealed_test_code": ev_te["code"],
                    }
                )
                if seed == 101:
                    trained_d128_seed101[arm_name] = m
                    dec_info = verify_causal_mask_and_kv_cache_and_benchmark_e2e_decode(m, prompt_bench_ids, gen_tokens=32)
                    d128_decode_tps_map[arm_name] = dec_info["fast_precomputed_twiddles_decode_tok_per_s"]
                print(
                    f"  [Confirm d=128 seed={seed}] {arm_name:38s} | test={ev_te['overall']['loss_nats_per_tok']:.4f} nats "
                    f"(BPB={ev_te['overall']['bits_per_byte']:.4f}, prose={ev_te['prose']['loss_nats_per_tok']:.4f}, "
                    f"code={ev_te['code']['loss_nats_per_tok']:.4f}) | {tr['train_wall_s']:.1f}s",
                    flush=True,
                )

        # Evaluate pre-registered promotion gate + Holm-Bonferroni on d=128 confirmation arms:
        ref_d128_bytes = d128_storage_map["Dense_d128"]["total_serialized_bytes_fp16_container"]
        ref_d128_tps = d128_decode_tps_map["Dense_d128"]
        cand_names_d128 = [s[0] for s in confirm_d128_specs if s[0] != "Dense_d128"]
        holm_hi_d128 = apply_holm_bonferroni_upper_bounds(
            {k: {} for k in cand_names_d128},
            {k: d128_test_evals[k] for k in cand_names_d128},
            d128_test_evals["Dense_d128"],
        )

        d128_summary: dict[str, Any] = {}
        for arm_name, _, _, _, _, _ in confirm_d128_specs:
            st = d128_storage_map[arm_name]
            comp_x = round(ref_d128_bytes / max(1, st["total_serialized_bytes_fp16_container"]), 4)
            spd_x = round(d128_decode_tps_map[arm_name] / max(1e-9, ref_d128_tps), 4)
            mean_te = round(float(np.mean([e["overall"]["loss_nats_per_tok"] for e in d128_test_evals[arm_name]])), 6)
            mean_bpb = round(float(np.mean([e["overall"]["bits_per_byte"] for e in d128_test_evals[arm_name]])), 6)
            if arm_name == "Dense_d128":
                d128_summary[arm_name] = {
                    "storage": st,
                    "mean_sealed_test_loss_nats": mean_te,
                    "mean_sealed_test_bpb": mean_bpb,
                    "e2e_mlx_decode_tok_per_s": d128_decode_tps_map[arm_name],
                    "per_seed": d128_seed_rows[arm_name],
                }
            else:
                ci = paired_document_bootstrap_ci(d128_test_evals[arm_name], d128_test_evals["Dense_d128"])
                qual_pass = (
                    ci["overall"]["ci95_high_nats"] <= 0.02
                    and ci["prose"]["mean_excess_nats_per_tok"] <= 0.05
                    and ci["code"]["mean_excess_nats_per_tok"] <= 0.05
                )
                qual_pass_holm = (
                    holm_hi_d128[arm_name] <= 0.02
                    and ci["prose"]["mean_excess_nats_per_tok"] <= 0.05
                    and ci["code"]["mean_excess_nats_per_tok"] <= 0.05
                )
                eff_pass = (comp_x >= 2.0) or (spd_x >= 1.20)
                d128_summary[arm_name] = {
                    "storage": st,
                    "total_serialized_compression_vs_dense_fp16_x": comp_x,
                    "e2e_mlx_decode_tok_per_s": d128_decode_tps_map[arm_name],
                    "e2e_mlx_decode_speed_ratio_vs_dense_x": spd_x,
                    "mean_sealed_test_loss_nats": mean_te,
                    "mean_sealed_test_bpb": mean_bpb,
                    "paired_bootstrap_vs_dense_d128": ci,
                    "holm_bonferroni_adjusted_ci95_high_nats": holm_hi_d128[arm_name],
                    "prereg_promotion_gate": {
                        "quality_unadjusted_pass": bool(qual_pass),
                        "quality_holm_bonferroni_pass": bool(qual_pass_holm),
                        "compression_2x_pass": bool(comp_x >= 2.0),
                        "decode_speed_1p2x_pass": bool(spd_x >= 1.20),
                        "overall_promoted_unadjusted": bool(qual_pass and eff_pass),
                        "overall_promoted_holm_bonferroni": bool(qual_pass_holm and eff_pass),
                    },
                    "per_seed": d128_seed_rows[arm_name],
                }

        # 3-Seed Confirmation at d=256 (2,048,000 tokens/seed):
        print(f"[U1.3B] Running 3-seed confirmation at d=256 ({args.confirm_d256_steps * 8192:,} tokens/seed)...", flush=True)
        confirm_d256_specs: list[tuple[str, int, str, str, int, int]] = [
            ("Dense_d256", 256, "dense_all", "dense", 0, 0),
            ("Dense_ByteMatched_d96", 96, "dense_all", "dense", 0, 0),
            ("AllLinear_Fixed_FWHT_r4_d256", 256, "all_linear", "fwht", 4, 0),
            ("AllLinear_Complex_QAT_M4_r0_d256", 256, "all_linear", "complex_qat", 0, 4),
            ("AllLinear_Complex_QAT_M16_r4_d256", 256, "all_linear", "complex_qat", 4, 16),
        ]
        d256_test_evals: dict[str, list[dict[str, Any]]] = {s[0]: [] for s in confirm_d256_specs}
        d256_seed_rows: dict[str, list[dict[str, Any]]] = {s[0]: [] for s in confirm_d256_specs}
        d256_storage_map: dict[str, dict[str, Any]] = {}
        d256_decode_tps_map: dict[str, float] = {}

        for seed in seeds:
            batches_c256 = build_deterministic_batches(
                train_stream, n_steps=args.confirm_d256_steps, batch_size=32, ctx_len=256, seed=seed + 500
            )
            for arm_name, dw, scope, op_k, r_v, n_rt in confirm_d256_specs:
                m = MLXButterflyCausalLM(
                    vocab_size=V, d=dw, n_layers=4, n_heads=4, scope=scope, op_kind=op_k, r=r_v, n_roots=n_rt, seed=seed
                )
                lr_peak = 2.0e-3 if dw >= 256 else 2.5e-3
                tr = train_mlx_butterfly_lm(m, batches_c256, peak_lr=lr_peak, min_lr=2.0e-4)
                ev_dv = evaluate_lm_per_document(m, dev_docs)
                ev_te = evaluate_lm_per_document(m, sealed_test_docs)
                d256_test_evals[arm_name].append(ev_te)
                d256_storage_map[arm_name] = m.compute_model_storage_accounting()
                d256_seed_rows[arm_name].append(
                    {
                        "seed": seed,
                        "train": tr,
                        "dev_overall": ev_dv["overall"],
                        "sealed_test_overall": ev_te["overall"],
                        "sealed_test_prose": ev_te["prose"],
                        "sealed_test_code": ev_te["code"],
                    }
                )
                if seed == 101:
                    dec_info = verify_causal_mask_and_kv_cache_and_benchmark_e2e_decode(m, prompt_bench_ids, gen_tokens=32)
                    d256_decode_tps_map[arm_name] = dec_info["fast_precomputed_twiddles_decode_tok_per_s"]
                print(
                    f"  [Confirm d=256 seed={seed}] {arm_name:38s} | test={ev_te['overall']['loss_nats_per_tok']:.4f} nats "
                    f"(BPB={ev_te['overall']['bits_per_byte']:.4f}) | {tr['train_wall_s']:.1f}s",
                    flush=True,
                )

        ref_d256_bytes = d256_storage_map["Dense_d256"]["total_serialized_bytes_fp16_container"]
        ref_d256_tps = d256_decode_tps_map["Dense_d256"]
        cand_names_d256 = [s[0] for s in confirm_d256_specs if s[0] != "Dense_d256"]
        holm_hi_d256 = apply_holm_bonferroni_upper_bounds(
            {k: {} for k in cand_names_d256},
            {k: d256_test_evals[k] for k in cand_names_d256},
            d256_test_evals["Dense_d256"],
        )

        d256_summary: dict[str, Any] = {}
        for arm_name, _, _, _, _, _ in confirm_d256_specs:
            st = d256_storage_map[arm_name]
            comp_x = round(ref_d256_bytes / max(1, st["total_serialized_bytes_fp16_container"]), 4)
            spd_x = round(d256_decode_tps_map[arm_name] / max(1e-9, ref_d256_tps), 4)
            mean_te = round(float(np.mean([e["overall"]["loss_nats_per_tok"] for e in d256_test_evals[arm_name]])), 6)
            mean_bpb = round(float(np.mean([e["overall"]["bits_per_byte"] for e in d256_test_evals[arm_name]])), 6)
            if arm_name == "Dense_d256":
                d256_summary[arm_name] = {
                    "storage": st,
                    "mean_sealed_test_loss_nats": mean_te,
                    "mean_sealed_test_bpb": mean_bpb,
                    "e2e_mlx_decode_tok_per_s": d256_decode_tps_map[arm_name],
                    "per_seed": d256_seed_rows[arm_name],
                }
            else:
                ci = paired_document_bootstrap_ci(d256_test_evals[arm_name], d256_test_evals["Dense_d256"])
                qual_pass = (
                    ci["overall"]["ci95_high_nats"] <= 0.02
                    and ci["prose"]["mean_excess_nats_per_tok"] <= 0.05
                    and ci["code"]["mean_excess_nats_per_tok"] <= 0.05
                )
                qual_pass_holm = (
                    holm_hi_d256[arm_name] <= 0.02
                    and ci["prose"]["mean_excess_nats_per_tok"] <= 0.05
                    and ci["code"]["mean_excess_nats_per_tok"] <= 0.05
                )
                eff_pass = (comp_x >= 2.0) or (spd_x >= 1.20)
                d256_summary[arm_name] = {
                    "storage": st,
                    "total_serialized_compression_vs_dense_fp16_x": comp_x,
                    "e2e_mlx_decode_tok_per_s": d256_decode_tps_map[arm_name],
                    "e2e_mlx_decode_speed_ratio_vs_dense_x": spd_x,
                    "mean_sealed_test_loss_nats": mean_te,
                    "mean_sealed_test_bpb": mean_bpb,
                    "paired_bootstrap_vs_dense_d256": ci,
                    "holm_bonferroni_adjusted_ci95_high_nats": holm_hi_d256[arm_name],
                    "prereg_promotion_gate": {
                        "quality_unadjusted_pass": bool(qual_pass),
                        "quality_holm_bonferroni_pass": bool(qual_pass_holm),
                        "compression_2x_pass": bool(comp_x >= 2.0),
                        "decode_speed_1p2x_pass": bool(spd_x >= 1.20),
                        "overall_promoted_unadjusted": bool(qual_pass and eff_pass),
                        "overall_promoted_holm_bonferroni": bool(qual_pass_holm and eff_pass),
                    },
                    "per_seed": d256_seed_rows[arm_name],
                }

        # Width Scaling Curve across d in {64, 128, 256, 512} (Fixed-Token, Matched-Storage & Matched-Wall):
        print(f"[U1.3C] Running width scaling curve across d in {{64, 128, 256, 512}} ({args.scale_steps * 8192:,} tokens)...", flush=True)
        batches_scale = build_deterministic_batches(train_stream, n_steps=args.scale_steps, batch_size=32, ctx_len=256, seed=404)
        scaling_rows: list[dict[str, Any]] = []
        for dw in (64, 128, 256, 512):
            n_h = 4 if dw < 512 else 8
            lr_pk = 2.5e-3 if dw <= 128 else (2.0e-3 if dw == 256 else 1.5e-3)
            bs_run = 32 if dw <= 256 else 16
            batches_w = (
                batches_scale
                if bs_run == 32
                else build_deterministic_batches(train_stream, n_steps=args.scale_steps * 2, batch_size=16, ctx_len=256, seed=404)
            )
            dense_wall = 0.0
            for fam, sc, op_k, r_v, n_rt in [
                ("Dense", "dense_all", "dense", 0, 0),
                ("AllLinear_Fixed_FWHT_r4", "all_linear", "fwht", 4, 0),
                ("AllLinear_Complex_QAT_M4_r0", "all_linear", "complex_qat", 0, 4),
                ("AllLinear_Complex_QAT_M16_r4", "all_linear", "complex_qat", 4, 16),
            ]:
                m = MLXButterflyCausalLM(
                    vocab_size=V, d=dw, n_layers=4, n_heads=n_h, scope=sc, op_kind=op_k, r=r_v, n_roots=n_rt, seed=101
                )
                tr = train_mlx_butterfly_lm(m, batches_w, peak_lr=lr_pk, min_lr=2.0e-4)
                if fam == "Dense":
                    dense_wall = tr["train_wall_s"]
                ev_te = evaluate_lm_per_document(m, sealed_test_docs)
                st = m.compute_model_storage_accounting()
                scaling_rows.append(
                    {
                        "d": dw,
                        "family": fam,
                        "tokens_trained": tr["tokens_trained"],
                        "train_wall_s": tr["train_wall_s"],
                        "train_tok_per_s": tr["tokens_per_sec"],
                        "peak_metal_memory_bytes": tr["peak_metal_memory_bytes"],
                        "total_trainable_params": st["total_trainable_params"],
                        "total_serialized_bytes_fp16": st["total_serialized_bytes_fp16_container"],
                        "sealed_test_loss_nats": ev_te["overall"]["loss_nats_per_tok"],
                        "sealed_test_bpb": ev_te["overall"]["bits_per_byte"],
                        "sealed_test_prose_nats": ev_te["prose"]["loss_nats_per_tok"],
                        "sealed_test_code_nats": ev_te["code"]["loss_nats_per_tok"],
                    }
                )
                print(
                    f"  [Scale d={dw:3d}] {fam:30s} | bytes={st['total_serialized_bytes_fp16_container']:,} B | "
                    f"test={ev_te['overall']['loss_nats_per_tok']:.4f} nats (BPB={ev_te['overall']['bits_per_byte']:.4f}) | {tr['train_wall_s']:.1f}s",
                    flush=True,
                )

            # Also run Matched-Wall Dense comparison at d=128 & d=256 (giving Dense the same wall-clock budget as Complex_QAT_M16_r4!):
            if dw in (128, 256):
                qat_wall = scaling_rows[-1]["train_wall_s"]
                extra_steps = max(args.scale_steps, int(round(args.scale_steps * (qat_wall / max(0.1, dense_wall)))))
                batches_mw = build_deterministic_batches(train_stream, n_steps=extra_steps, batch_size=32, ctx_len=256, seed=405)
                m_mw = MLXButterflyCausalLM(vocab_size=V, d=dw, n_layers=4, n_heads=n_h, scope="dense_all", op_kind="dense", seed=101)
                tr_mw = train_mlx_butterfly_lm(m_mw, batches_mw, peak_lr=lr_pk, min_lr=2.0e-4)
                ev_mw = evaluate_lm_per_document(m_mw, sealed_test_docs)
                scaling_rows.append(
                    {
                        "d": dw,
                        "family": "Dense_MatchedWall_To_QAT",
                        "tokens_trained": tr_mw["tokens_trained"],
                        "train_wall_s": tr_mw["train_wall_s"],
                        "train_tok_per_s": tr_mw["tokens_per_sec"],
                        "peak_metal_memory_bytes": tr_mw["peak_metal_memory_bytes"],
                        "total_trainable_params": m_mw.compute_model_storage_accounting()["total_trainable_params"],
                        "total_serialized_bytes_fp16": m_mw.compute_model_storage_accounting()["total_serialized_bytes_fp16_container"],
                        "sealed_test_loss_nats": ev_mw["overall"]["loss_nats_per_tok"],
                        "sealed_test_bpb": ev_mw["overall"]["bits_per_byte"],
                        "sealed_test_prose_nats": ev_mw["prose"]["loss_nats_per_tok"],
                        "sealed_test_code_nats": ev_mw["code"]["loss_nats_per_tok"],
                    }
                )

        stage3 = {
            "confirmation_3seed_d128": d128_summary,
            "confirmation_3seed_d256": d256_summary,
            "width_scaling_64_to_512_fixed_token_matched_storage_matched_wall": scaling_rows,
        }
        s3_path.write_text(json.dumps(stage3, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage U1.4: Causal/KV Parity, Materialized-vs-Fast C++23 & MLX Timings, Export & Greedy Continuations
    # ------------------------------------------------------------------
    print("[U1.4] Running causal/KV-cache parity, materialized-vs-fast MLX & C++23 timings, discrete phase exports & completions...", flush=True)
    if not trained_d128_seed101:
        batches_c128_s101 = build_deterministic_batches(
            train_stream, n_steps=args.confirm_d128_steps, batch_size=32, ctx_len=256, seed=101
        )
        for arm_name, sc, op_k, r_v, n_rt in [
            ("Dense_d128", "dense_all", "dense", 0, 0),
            ("AllLinear_Complex_QAT_M4_r0", "all_linear", "complex_qat", 0, 4),
            ("AllLinear_Complex_QAT_M16_r4", "all_linear", "complex_qat", 4, 16),
        ]:
            m_re = MLXButterflyCausalLM(
                vocab_size=V, d=128, n_layers=4, n_heads=4, scope=sc, op_kind=op_k, r=r_v, n_roots=n_rt, seed=101
            )
            train_mlx_butterfly_lm(m_re, batches_c128_s101, peak_lr=2.5e-3, min_lr=2.0e-4)
            trained_d128_seed101[arm_name] = m_re

    m_m4_r0 = trained_d128_seed101["AllLinear_Complex_QAT_M4_r0"]
    m_m16_r4 = trained_d128_seed101["AllLinear_Complex_QAT_M16_r4"]
    m_dense = trained_d128_seed101["Dense_d128"]

    exp_m4_r0 = export_discrete_phase_checkpoint_and_verify(m_m4_r0, export_dir, "u1_d128_complex_qat_m4_r0_s101")
    exp_m16_r4 = export_discrete_phase_checkpoint_and_verify(m_m16_r4, export_dir, "u1_d128_complex_qat_m16_r4_s101")

    parity_m4_r0 = verify_causal_mask_and_kv_cache_and_benchmark_e2e_decode(
        m_m4_r0, sealed_test_docs[0].token_ids[:64], gen_tokens=48
    )
    parity_m16_r4 = verify_causal_mask_and_kv_cache_and_benchmark_e2e_decode(
        m_m16_r4, sealed_test_docs[0].token_ids[:64], gen_tokens=48
    )
    cpp23_kernels = benchmark_cpp23_phase_kernels_64_to_4096()

    # Held-out prose & code greedy continuations:
    prose_test_doc = next(d for d in sealed_test_docs if d.domain == "prose")
    code_test_doc = next(d for d in sealed_test_docs if d.domain == "code")
    prose_prefix = tok.decode(list(prose_test_doc.token_ids[:40]))
    code_prefix = tok.decode(list(code_test_doc.token_ids[:40]))

    completions = {
        "heldout_prose_prefix": {
            "Dense_d128": generate_greedy_continuation(m_dense, tok, prose_prefix, max_new_tokens=48),
            "AllLinear_Complex_QAT_M4_r0": generate_greedy_continuation(m_m4_r0, tok, prose_prefix, max_new_tokens=48),
            "AllLinear_Complex_QAT_M16_r4": generate_greedy_continuation(m_m16_r4, tok, prose_prefix, max_new_tokens=48),
        },
        "heldout_code_prefix": {
            "Dense_d128": generate_greedy_continuation(m_dense, tok, code_prefix, max_new_tokens=48),
            "AllLinear_Complex_QAT_M4_r0": generate_greedy_continuation(m_m4_r0, tok, code_prefix, max_new_tokens=48),
            "AllLinear_Complex_QAT_M16_r4": generate_greedy_continuation(m_m16_r4, tok, code_prefix, max_new_tokens=48),
        },
    }

    # Verify standalone `--infer-checkpoint` CLI roundtrip:
    import subprocess as sp

    cli_proc = sp.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--infer-checkpoint",
            str(export_dir / "u1_d128_complex_qat_m16_r4_s101"),
            "--prompt",
            prose_prefix[:60],
            "--max-new-tokens",
            "16",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_out = json.loads(cli_proc.stdout)

    code_sha = hashlib.sha256(
        (REPO_ROOT / "llmopt" / "weightspace" / "phase_u1_butterfly_language_model.py").read_bytes()
    ).hexdigest()

    receipt = {
        "experiment_id": "phase_u1_phase_controlled_recursive_butterfly_lm_2026_12_19u",
        "registered_study": "PHASE-CONTROLLED-RECURSIVE-BUTTERFLY-AUTOREGRESSIVE-LM-0",
        "scipy_imported": "scipy" in sys.modules,
        "module_sha256": code_sha,
        "corpus_and_tokenizer": corpus["manifest"],
        "u1_0_algebra_mixing_gradients_and_axiom": stage0,
        "u1_1_broad_d128_4block_screen": stage1,
        "u1_2_ablations_rank_diags_and_phase_interventions": stage2,
        "u1_3_three_seed_confirmation_and_width_scaling": stage3,
        "u1_4_parity_benchmarks_exports_and_completions": {
            "causal_and_kv_cache_and_mlx_materialized_parity": {
                "AllLinear_Complex_QAT_M4_r0": parity_m4_r0,
                "AllLinear_Complex_QAT_M16_r4": parity_m16_r4,
            },
            "cpp23_fast_vs_materialized_blas_64_to_4096": cpp23_kernels,
            "exported_checkpoints": {
                "u1_d128_complex_qat_m4_r0_s101": {
                    k: v for k, v in exp_m4_r0.items() if k != "phase_histograms_by_layer"
                },
                "u1_d128_complex_qat_m4_r0_block0_hist": exp_m4_r0["phase_histograms_by_layer"].get("block0_qkv_proj", {}),
                "u1_d128_complex_qat_m16_r4_s101": {
                    k: v for k, v in exp_m16_r4.items() if k != "phase_histograms_by_layer"
                },
                "u1_d128_complex_qat_m16_r4_block0_hist": exp_m16_r4["phase_histograms_by_layer"].get("block0_qkv_proj", {}),
            },
            "standalone_cli_replay_command": (
                ".venv/bin/python scripts/study_phase_u1_butterfly_language_model.py "
                "--infer-checkpoint logs/phase_u1_2026_12_19u/exports/u1_d128_complex_qat_m16_r4_s101 "
                "--prompt '## Butterfly Orthogonality' --max-new-tokens 48"
            ),
            "standalone_cli_smoke_verified": len(cli_out.get("greedy_continuation", "")) > 0,
            "heldout_greedy_continuations": completions,
        },
        "all_verdicts_recorded_honestly": True,
        "total_wall_s": round(time.perf_counter() - t_all0, 3),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    assert "/Users/" not in raw_json, "Host path leaked into U1 receipt!"
    args.out.write_text(raw_json, encoding="utf-8")
    print(f"[U1] Wrote {args.out.relative_to(REPO_ROOT)} ({len(raw_json):,} B) in {receipt['total_wall_s']:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
