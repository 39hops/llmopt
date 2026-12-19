"""Offline unit tests for Phase U5 (`NATIVE-QWEN-GAUGES-ZERO-REGRET-AUDIT-AND-ISOLATED-BUTTERFLY-0`)."""

from __future__ import annotations

import numpy as np

from llmopt.weightspace.phase_u5_native_qwen_gauges_and_zero_regret_audit import (
    quantize_dequantize_int4_payload,
)


def test_swiglu_valid_up_down_reciprocal_vs_invalid_silu_gate_scaling() -> None:
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((16, 32)).astype(np.float64)
    w_gate = rng.standard_normal((64, 32)).astype(np.float64) * 0.2
    w_up = rng.standard_normal((64, 32)).astype(np.float64) * 0.2
    w_down = rng.standard_normal((32, 64)).astype(np.float64) * 0.2

    def _silu(g: np.ndarray) -> np.ndarray:
        return g / (1.0 + np.exp(-g))

    y_ref = (_silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
    s = np.geomspace(0.25, 4.0, 64)

    # Valid reciprocal scaling on linear up/down branches MUST preserve SwiGLU identically:
    y_valid = (_silu(x @ w_gate.T) * (x @ (s[:, None] * w_up).T)) @ (w_down / s[None, :]).T
    assert float(np.max(np.abs(y_valid - y_ref))) < 1e-13

    # Invalid scaling through SiLU gate branch MUST fail functional parity:
    y_invalid = (_silu(x @ (s[:, None] * w_gate).T) * (x @ w_up.T)) @ (w_down / s[None, :]).T
    assert float(np.max(np.abs(y_invalid - y_ref))) > 1e-2

    # Check INT4 payload metadata accounting:
    wq, b_pt = quantize_dequantize_int4_payload(w_up.astype(np.float32), "per_tensor")
    _, b_g64 = quantize_dequantize_int4_payload(w_up.astype(np.float32), "group64")
    assert wq.shape == (64, 32)
    assert b_pt == (64 * 32) // 2 + 4
    assert b_g64 == (64 * 32) // 2 + 2 * ((64 * 32) // 64)
