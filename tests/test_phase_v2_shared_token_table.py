"""Unit tests for Phase V2: Shared Token Table Compression & Tammes/Thomson Angular Diagnostics."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from llmopt.weightspace.phase_u1_butterfly_language_model import MLXButterflyCausalLM
from llmopt.weightspace.phase_v2_shared_token_table import (
    build_eight_tied_table_arms,
    compute_tammes_thomson_angular_diagnostics,
)


def test_eight_tied_table_arms_zero_materialization_and_shapes() -> None:
    m = MLXButterflyCausalLM(vocab_size=2048, d=256, n_layers=1, n_heads=4, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=11)
    arms = build_eight_tied_table_arms(m)
    assert len(arms) == 8
    ids = mx.array([[0, 7, 199, 2047]], dtype=mx.int32)
    h = mx.random.normal((1, 4, 256))
    for name, tab in arms.items():
        assert tab.materializes_full_dequant_table_per_step is False
        emb = tab.lookup(ids)
        lg = tab.project_logits(h)
        mx.eval(emb, lg)
        assert emb.shape == (1, 4, 256), name
        assert lg.shape == (1, 4, 2048), name

    # Check every single arm ties input lookup and output projection (<h, lookup(7)> == project_logits(h)[7]):
    for name, tab in arms.items():
        e_row7 = tab.lookup(mx.array([7], dtype=mx.int32))  # (1, 256)
        lg_probe = tab.project_logits(h[0, :1, :])  # (1, 2048)
        mx.eval(e_row7, lg_probe)
        dot_direct = float(mx.sum(h[0, 0, :] * e_row7[0]).item())
        assert abs(dot_direct - float(lg_probe[0, 7].item())) < 2e-2, name

    strata_dummy = {
        "freq_quartile": (np.arange(2048) % 4) + 1,
        "decoded_tokens": [f"tok_{i}" for i in range(2048)],
    }
    geom = compute_tammes_thomson_angular_diagnostics(np.array(m.emb.weight, dtype=np.float64), strata_dummy)
    assert 0.0 < geom["mutual_coherence_max_abs_cos"] <= 1.0
    assert geom["effective_spectral_rank"] > 50.0
