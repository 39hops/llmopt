"""Fast offline unit tests for Phase N (`llmopt.weightspace`):
  1. Lean 4 Phase N suite emission (`PN_CERT_1..PN_CERT_16`: 16 theorems, `0` `sorry`, `0` `native_decide`).
  2. `WCRT\\x01` container & pure-Python standalone modulo-3 certificate verifier fail-closed integrity.
  3. `WFQT\\x01` approximate functional-quotient container cold round-trip across explicit, shared, generated, and direct modes.
  4. `WPOL\\x02` precision-policy container cold decode (`0` sensitivity `s2`, `0` post-decode mutation, CRC32 tampering rejection).
  5. Compositional gauge balancing vs local compression collapse & nonlinear transformer gauge admissibility (`RMSNorm`, `RoPE` `SO(2)`, `SwiGLU`).
  6. Autonomous zero-leak chain-rule ODE chart switching (`y' = (1/3) y^4` Puiseux `q = 3` accuracy gain & `y' = -y` regular abstention).
  7. OCP Microscaling `MXFP4` (`E2M1` packed nibbles + block-32 `E8M0` scales) exact decoding, idempotence, and `NaN` (`255`) scale fail-closed rejection.
"""

from __future__ import annotations

from pathlib import Path
import math
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from llmopt.weightspace.basis_comp_blind_chart_coupled_ode_curv_and_gen import (
    autonomous_chain_rule_chart_switch_integrate,
)
from llmopt.weightspace.compositional_gauge_input_geom_error_gram_and_qwen_prov import (
    run_compositional_gauge_and_shared_generator_study,
)
from llmopt.weightspace.cross_arch_kimi_k3_k31_experts_and_provenance import (
    MXFP4_E2M1_LUT,
    decode_ocp_mxfp4_tensor,
    quantize_to_ocp_mxfp4_roundtrip,
)
from llmopt.weightspace.mod3_replay_functional_rd_fisher_and_lean_n import (
    STANDALONE_MOD3_VERIFIER_CODE,
    cold_decode_wfqt_quotient_container,
    emit_lean_phase_n_suite,
    pack_wcrt_container,
    pack_wfqt_quotient_container,
)
from llmopt.weightspace.wpol_v2_learned_search_kl_uncert_and_live_meta import (
    cold_decode_wpol_v2_policy_container,
    pack_wpol_v2_policy_container,
)


def test_emit_lean_phase_n_suite_16_specs_no_sorry() -> None:
    lean_src, specs = emit_lean_phase_n_suite()
    assert len(specs) == 16
    names = [s.theorem_name for s in specs]
    assert len(set(names)) == 16
    assert [s.cert_id for s in specs] == [f"PN_CERT_{i}" for i in range(1, 17)]
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "axiom " not in lean_src
    for nm in names:
        assert f"theorem {nm}" in lean_src


def test_standalone_mod3_verifier_pure_python_and_fail_closed() -> None:
    assert "import numpy" not in STANDALONE_MOD3_VERIFIER_CODE
    assert "scipy" not in STANDALONE_MOD3_VERIFIER_CODE

    bad_contract_cert = {
        "schema": "MOD3_WIDTH2_COMPLETE_EXACT_Q_CERTIFICATE_V1",
        "modulus_p": 3,
        "cone_pairs_26565": [],
        "orbits": [],
    }
    incomplete_cert = {
        "schema": "MOD3_WIDTH2_COMPLETE_EXACT_Q_CERTIFICATE_V1",
        "architectural_contract": "h(a,b)=ReLU(u_a+v_b)_in_R2_affine_3class_strict_margin",
        "modulus_p": 3,
        "hidden_width_certified_impossible": 2,
        "cone_pairs_26565": [],
        "orbits": [],
    }
    bad_crc_blob = bytearray(pack_wcrt_container(incomplete_cert))
    bad_crc_blob[-1] ^= 0xFF

    cases = [
        ("bad_magic", b"BADM\x01\x00\x00\x00" + b"\x00" * 16, "magic"),
        ("bad_crc", bytes(bad_crc_blob), "CRC32"),
        ("bad_contract", pack_wcrt_container(bad_contract_cert), "Architectural contract"),
        ("incomplete_counts", pack_wcrt_container(incomplete_cert), "Expected"),
    ]
    with tempfile.TemporaryDirectory() as td:
        ver_path = Path(td) / "standalone_verifier.py"
        ver_path.write_text(STANDALONE_MOD3_VERIFIER_CODE, encoding="utf-8")
        for tag, blob, err_sub in cases:
            cf = Path(td) / f"{tag}.wcrt"
            cf.write_bytes(blob)
            proc = subprocess.run(
                [sys.executable, str(ver_path), str(cf)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert proc.returncode != 0
            assert err_sub in proc.stderr


def test_wfqt_functional_quotient_container_roundtrip() -> None:
    rng = np.random.default_rng(20261213)
    m_out, r_dim, k_inst = 24, 4, 5
    mr = rng.standard_normal((m_out, r_dim)).astype(np.float32)
    z = rng.standard_normal((r_dim, k_inst)).astype(np.float32)

    # Mode 0: Explicit self-contained decoder `M_r` + `z`
    b0 = pack_wfqt_quotient_container(z, mr, basis_mode=0)
    y0 = cold_decode_wfqt_quotient_container(b0)
    np.testing.assert_allclose(y0, mr @ z, rtol=1e-5, atol=1e-5)

    # Mode 1: Shared amortized basis (`M_r` supplied once externally)
    b1 = pack_wfqt_quotient_container(z, None, basis_mode=1)
    assert len(b1) < len(b0)
    y1 = cold_decode_wfqt_quotient_container(b1, shared_mr=mr)
    np.testing.assert_allclose(y1, mr @ z, rtol=1e-5, atol=1e-5)

    # Tampered CRC32 must fail closed:
    bad = bytearray(b0)
    bad[-1] ^= 0x01
    with pytest.raises(ValueError):
        cold_decode_wfqt_quotient_container(bytes(bad))


def test_wpol_v2_zero_mutation_cold_decode() -> None:
    # Kind 1: Deterministic prefix trim `(b_hi=5, k_trim=3)` across 10 groups -> `[4,4,4, 5,5,5,5,5,5,5]`
    pay1 = struct.pack("<BH", 5, 3)
    blob1 = pack_wpol_v2_policy_container(kind_id=1, n_groups=10, payload=pay1, min_b=2, max_b=8)
    dec1 = cold_decode_wpol_v2_policy_container(blob1)
    assert dec1.tolist() == [4, 4, 4, 5, 5, 5, 5, 5, 5, 5]

    # Kind 7: Default bit-width + sparse `(idx_u16, bit_u8)` exceptions (`0` sensitivity input!)
    pay7 = struct.pack("<BH", 4, 2) + struct.pack("<HB", 1, 7) + struct.pack("<HB", 6, 2)
    blob7 = pack_wpol_v2_policy_container(kind_id=7, n_groups=8, payload=pay7, min_b=2, max_b=8)
    dec7 = cold_decode_wpol_v2_policy_container(blob7)
    assert dec7.tolist() == [4, 7, 4, 4, 4, 4, 2, 4]

    # Tampered CRC32 must fail closed:
    corrupted = bytearray(blob7)
    corrupted[-2] ^= 0xAA
    with pytest.raises(ValueError, match="CRC32"):
        cold_decode_wpol_v2_policy_container(bytes(corrupted))


def test_compositional_gauge_collapse_and_transformer_admissibility() -> None:
    scipy_before = "scipy" in sys.modules
    res = run_compositional_gauge_and_shared_generator_study()
    assert ("scipy" in sys.modules) == scipy_before
    ws_dir = Path(__file__).resolve().parents[1] / "llmopt" / "weightspace"
    for mod_name in (
        "mod3_replay_functional_rd_fisher_and_lean_n.py",
        "wpol_v2_learned_search_kl_uncert_and_live_meta.py",
        "compositional_gauge_input_geom_error_gram_and_qwen_prov.py",
        "basis_comp_blind_chart_coupled_ode_curv_and_gen.py",
        "cross_arch_kimi_k3_k31_experts_and_provenance.py",
    ):
        src = (ws_dir / mod_name).read_text(encoding="utf-8")
        assert "import scipy" not in src and "from scipy" not in src
    assert res["local_compression_collapse_vs_balanced_gain_x"] > 5.0
    adm = res["nonlinear_transformer_gauge_admissibility"]
    assert adm["rmsnorm_positive_scalar_max_diff"] < 1e-11
    assert adm["rmsnorm_unabsorbed_anisotropic_diag_diff"] > 0.05
    assert adm["rope_block_planar_so2_logit_max_diff"] < 1e-12
    assert adm["rope_arbitrary_orthogonal_o8_logit_diff"] > 0.05
    assert adm["swiglu_perm_plus_up_diag_max_diff"] < 1e-12
    assert adm["swiglu_gate_branch_diag_broken_diff"] > 0.05
    assert res["shared_wins_on_core_and_twins_and_abstains_on_trap_and_random"] is True


def test_autonomous_chain_rule_chart_switch_zero_leak_and_abstention() -> None:
    # 1. Puiseux `q = 3` algebraic blow-up `y' = (1/3) * y^4`, `y(0) = 1` -> exact `y(t) = (1 - t)^(-1/3)`:
    t_tgt = 0.999
    y_exact = (1.0 - t_tgt) ** (-1.0 / 3.0)
    res_blow = autonomous_chain_rule_chart_switch_integrate(
        lambda _t, y: np.array([(1.0 / 3.0) * (float(y[0]) ** 4)], dtype=np.float64),
        0.0,
        np.array([1.0], dtype=np.float64),
        t_tgt,
    )
    assert res_blow["chart_switched"] is True
    err_sw = abs(res_blow["y_final_switched"] - y_exact) / abs(y_exact)
    err_nv = abs(res_blow["y_final_naive_same_post_steps"] - y_exact) / abs(y_exact)
    assert err_sw < 1e-3
    assert err_nv / max(err_sw, 1e-16) > 1000.0

    # 2. Regular decaying linear ODE `y' = -y`, `y(0) = 1` -> must NOT trigger chart switch:
    res_reg = autonomous_chain_rule_chart_switch_integrate(
        lambda _t, y: -np.asarray(y, dtype=np.float64),
        0.0,
        np.array([1.0], dtype=np.float64),
        1.0,
    )
    assert res_reg["chart_switched"] is False
    assert abs(res_reg["y_final_switched"] - math.exp(-1.0)) < 1e-6


def test_ocp_mxfp4_decode_idempotence_and_nan_scale_rejection() -> None:
    assert len(MXFP4_E2M1_LUT) == 16
    # Construct 1x32 exact MXFP4 block with scale byte 128 (`2^(128-127) = 2.0`):
    nibbles = np.arange(32, dtype=np.uint8) % 16
    packed = (nibbles[0::2] | (nibbles[1::2] << 4))[None, :]
    scale = np.array([[128]], dtype=np.uint8)
    decoded = decode_ocp_mxfp4_tensor(packed, scale)
    expected = (MXFP4_E2M1_LUT[nibbles] * 2.0)[None, :]
    np.testing.assert_allclose(decoded, expected, rtol=0.0, atol=0.0)

    # Quantize-roundtrip on an already-representable MXFP4 matrix must be bit-exact idempotent:
    _, _, rt = quantize_to_ocp_mxfp4_roundtrip(decoded)
    np.testing.assert_allclose(rt, decoded, rtol=0.0, atol=0.0)

    # OCP MX v1.0 scale byte `255` (`NaN`) must fail closed:
    with pytest.raises(ValueError, match="255"):
        decode_ocp_mxfp4_tensor(packed, np.array([[255]], dtype=np.uint8))
