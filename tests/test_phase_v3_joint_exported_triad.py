"""Unit tests for Phase V3: Single Exported Checkpoint Triad, Monarch Baseline & Statistical Controls."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from llmopt.weightspace.phase_u1_butterfly_language_model import MLXButterflyCausalLM
from llmopt.weightspace.phase_v3_joint_exported_triad import (
    MLXBatchedMonarchProj,
    MLXStateMatchedLongContextLM,
    _build_arm_model,
    _doc_5word_shingle_hashes,
    _minhash_jaccard,
    _paired_t_ci95_and_two_sided_p,
    _run_subprocess_bench_worker,
    export_dense_fp16_triad_v1bfly,
    export_m16_int4g64_triad_v1bfly,
    holm_bonferroni_adjust,
)


def test_monarch_orthogonality_and_shapes() -> None:
    proj = MLXBatchedMonarchProj(P=3, d=256, r=0, seed=42)
    mx.eval(proj.parameters())
    x = mx.random.normal((2, 5, 256))
    y = proj(x, broadcast_in=True, sum_out=False)
    mx.eval(y)
    assert y.shape == (2, 5, 3, 256)
    # With r=0 and unit diagonals + QR block initialization, each P-slice preserves Euclidean norm!
    nx = np.linalg.norm(np.array(x), axis=-1)
    ny0 = np.linalg.norm(np.array(y[:, :, 0, :]), axis=-1)
    assert np.max(np.abs(nx - ny0)) < 1e-4


def test_shingle_near_duplicate_and_paired_t_and_export(tmp_path: Path) -> None:
    t1 = " ".join(f"word_{i}" for i in range(80))
    t2 = " ".join(f"word_{i}" for i in range(75)) + " extra_a extra_b extra_c extra_d extra_e"
    t3 = " ".join(f"completely_different_{i}" for i in range(80))
    s1, s2, s3 = _doc_5word_shingle_hashes(t1), _doc_5word_shingle_hashes(t2), _doc_5word_shingle_hashes(t3)
    assert _minhash_jaccard(s1, s2) > 0.80
    assert _minhash_jaccard(s1, s3) == 0.0

    st = _paired_t_ci95_and_two_sided_p([-0.42, -0.39, -0.45, -0.41, -0.43])
    assert st["df"] == 4
    assert st["ci95_high"] < -0.35
    assert st["p_two_sided"] < 1e-4

    hb = holm_bonferroni_adjust({"a": 0.005, "b": 0.02, "c": 0.04})
    assert hb["a"]["reject_null_at_0p05"] is True
    assert abs(hb["a"]["holm_adjusted_p"] - 0.015) < 1e-6

    m_lm = MLXStateMatchedLongContextLM(64, d=128, mode="state_matched_sliding_window_attn_4L", window_w=192, seed=7)
    m_hyb = MLXStateMatchedLongContextLM(64, d=128, mode="hybrid_3bank_1attn_4L", window_w=192, seed=7)
    # Verify matched decode state bytes within < 0.5% at L = 768 (`393,216 B` vs `394,752 B`):
    assert abs(m_lm.decode_state_bytes_at_length(768) - m_hyb.decode_state_bytes_at_length(768)) <= 2048

    m_exp = MLXButterflyCausalLM(2048, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=5)
    mx.eval(m_exp.parameters())
    out_p = tmp_path / "triad.v1bfly"
    info = export_m16_int4g64_triad_v1bfly(m_exp, out_p, manifest_extra={"seed": 5})
    assert out_p.is_file()
    assert 540_000 <= info["file_bytes"] <= 600_000

    # Smoke-test all 8 arm constructors and all 3 fresh-worker execution modes (incl. exact token parity!):
    for arm_name in (
        "Tuned_Dense_d256",
        "ByteMatched_Dense_d80",
        "Fixed_FWHT_r4_d256",
        "Complex_QAT_M16_r4_TiedINT4g64_d256",
        "Complex_QAT_M4_r0_TiedINT4g64_d256",
        "Real_Givens_r4_TiedINT4g64_d256",
        "LowRank_r12_TiedINT4g64_d256",
        "Block_Monarch_2x16x16_r4_TiedINT4g64_d256",
    ):
        ma, _ = _build_arm_model(arm_name, 2048, seed=11)
        lg_a, _ = ma(mx.array([[1, 2, 3, 4]], dtype=mx.int32))
        mx.eval(lg_a)
        assert lg_a.shape == (1, 4, 2048), arm_name

    r_fused = _run_subprocess_bench_worker(out_p, "fused_metal_unmaterialized", batch_size=1)
    r_eager = _run_subprocess_bench_worker(out_p, "eager_mlx_reference", batch_size=1)
    assert r_fused["gen_tokens_row0"] == r_eager["gen_tokens_row0"]

    m_dense, _ = _build_arm_model("Tuned_Dense_d256", 2048, seed=5)
    dense_p = tmp_path / "dense.v1bfly"
    export_dense_fp16_triad_v1bfly(m_dense, dense_p, manifest_extra={"seed": 5})
    r_dense = _run_subprocess_bench_worker(dense_p, "dense_fp16_baseline", batch_size=1)
    assert r_dense["file_bytes"] > 7_000_000
