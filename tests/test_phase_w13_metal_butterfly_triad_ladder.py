"""Unit and receipt-verification tests for Phase W13 (`METAL-BUTTERFLY-TRIAD-D512-0`)."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from llmopt.weightspace.phase_w13_metal_butterfly_triad_ladder import (
    MLXMixedWidth768CausalLM,
    build_vocab_table_variant,
    compute_embedding_angular_diagnostics,
    holm_bonferroni,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w13_holm_bonferroni_and_angular_diagnostics() -> None:
    hb = holm_bonferroni({"a": 0.004, "b": 0.02, "c": 0.04}, alpha=0.05)
    assert hb["a"]["holm_adjusted_p"] == 0.012
    assert hb["a"]["significant_at_0p05"] is True
    assert hb["b"]["holm_adjusted_p"] == 0.04
    assert hb["b"]["significant_at_0p05"] is True

    rng = np.random.default_rng(13)
    w = rng.normal(size=(128, 64)).astype(np.float32)
    diag = compute_embedding_angular_diagnostics(w)
    assert 20.0 < diag["effective_rank_diagnostic"] <= 64.0
    assert 0.0 < diag["min_pairwise_angle_deg"] < 90.0


def test_w13_vocab_variants_and_mixed_width_768_forward() -> None:
    rng = np.random.default_rng(17)
    w_emb = mx.array(rng.normal(0.0, 0.05, size=(2048, 256)).astype(np.float32))
    for vm in ("fp16", "int4_g32", "int4_g64", "int4_g128", "lowrank_r60", "selective_fp16_rare128_int4g64"):
        vt = build_vocab_table_variant(w_emb, vm, rare_ids_sorted=list(range(200)))
        ids = mx.array(np.array([[1, 5, 199, 1024]], dtype=np.int32))
        emb = vt["lookup"](ids)
        lg = vt["project"](emb)
        mx.eval(emb, lg)
        assert emb.shape == (1, 4, 256)
        assert lg.shape == (1, 4, 2048)
        if vm == "int4_g64":
            assert vt["table_bytes"] == 294912

    m768 = MLXMixedWidth768CausalLM(2048, kind="paley12_learned_rot", r=4, seed=101)
    mx.eval(m768.parameters())
    out768, _ = m768(mx.array(np.array([[3, 9, 27, 81]], dtype=np.int32)))
    mx.eval(out768)
    assert out768.shape == (1, 4, 2048)

    w13_receipt = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w13_metal_butterfly_triad_ladder0.json"
    if w13_receipt.exists():
        doc = json.loads(w13_receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
