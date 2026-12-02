"""Independent audit regression tests (2026-11-29).

Covers confirmed contract defects discovered during the independent audit of:
  1. llmopt/lab/prereg.py (post-Phase-2D adjudicator blind spots)
  2. llmopt/mathgen/problems.py (Problem.check unevaluated-operator bypass
     and trailing-Answer: IndexError)
"""
from __future__ import annotations

import math

import pytest

from llmopt.lab.metrics import (METRIC_MISMATCH, UNIT_MISMATCH,
                                MetricContractError)
from llmopt.lab.prereg import (PreregSchemaError, adjudicate_prereg,
                               adjudicate_refutation, validate)
from llmopt.mathgen.problems import (make_differentiate, make_integrate,
                                     make_limit)


def _base_doc() -> dict:
    return {
        "name": "AUDIT-SYNTH-0",
        "results_id": "2026-11-29-pre-reg-audit-synth-0",
        "registered": "2026-11-29",
        "machine": "mac",
        "arms": {"A": {"description": "arm A"}},
        "bars": [
            {
                "id": 1,
                "name": "MAIN",
                "metric": "err",
                "population": "all",
                "aggregation": "mean",
                "direction": "below",
                "value": 0.5,
                "unit": "ratio",
                "arms": ["A"],
            }
        ],
        "receipts": [],
        "refuted_if": "err > 1.0",
        "registered_prior": "err ~ 0.4",
    }


def _base_obs() -> dict:
    return {
        "measurement_valid": True,
        "arms": {"A": {"admissible": True}},
        "measurements": {
            "1": {
                "value": 0.2,
                "metric": "err",
                "population": "all",
                "aggregation": "mean",
                "unit": "ratio",
            }
        },
    }


# --------------------------------------------------------- prereg.py defects

@pytest.mark.parametrize("bad_val", [True, False, math.nan, math.inf, -math.inf])
def test_validate_refuses_bool_and_nonfinite_on_refuted_if_predicate(bad_val):
    doc = _base_doc()
    doc["refuted_if_predicate"] = {
        "measurement": "ref",
        "direction": "above",
        "value": bad_val,
    }
    with pytest.raises(PreregSchemaError):
        validate(doc)


@pytest.mark.parametrize("bad_val", [True, False, math.nan, math.inf, -math.inf])
def test_validate_refuses_bool_and_nonfinite_on_conjunct(bad_val):
    doc = _base_doc()
    doc["bars"][0]["conjuncts"] = [
        {"measurement": "1:c1", "direction": "below", "value": bad_val}
    ]
    with pytest.raises(PreregSchemaError):
        validate(doc)


def test_validate_refuses_conjunct_fence_unit_mismatch():
    doc = _base_doc()
    doc["bars"][0]["conjuncts"] = [
        {
            "measurement": "1:c1",
            "direction": "below",
            "value": 0.5,
            "fence": {"width": 0.05, "unit": "ms"},  # bar unit is "ratio"
        }
    ]
    with pytest.raises(PreregSchemaError, match="fence unit"):
        validate(doc)


def test_missing_measurement_metadata_raises_typed_contract_error_not_keyerror():
    doc = _base_doc()
    obs = _base_obs()
    del obs["measurements"]["1"]["population"]
    with pytest.raises(MetricContractError) as exc:
        adjudicate_prereg(doc, obs)
    assert exc.value.reason == "metric_population_mismatch"


def test_conjunct_metric_mismatch_uses_canonical_reason_code():
    doc = _base_doc()
    doc["bars"][0]["conjuncts"] = [
        {"measurement": "1:c1", "direction": "below", "value": 0.5}
    ]
    obs = _base_obs()
    obs["measurements"]["1:c1"] = {
        "value": 0.1,
        "metric": "wrong_metric",
        "population": "all",
        "aggregation": "mean",
        "unit": "ratio",
    }
    with pytest.raises(MetricContractError) as exc:
        adjudicate_prereg(doc, obs)
    assert exc.value.reason == METRIC_MISMATCH


def test_missing_first_conjunct_does_not_mask_contract_error_in_second():
    doc = _base_doc()
    doc["bars"][0]["conjuncts"] = [
        {"measurement": "1:c1", "direction": "below", "value": 0.5},
        {"measurement": "1:c2", "direction": "below", "value": 0.5},
    ]
    obs = _base_obs()
    # 1:c1 absent (not-run), 1:c2 carries wrong population (pipeline fault)
    obs["measurements"]["1:c2"] = {
        "value": 0.1,
        "metric": "err",
        "population": "wrong_pop",
        "aggregation": "mean",
        "unit": "ratio",
    }
    with pytest.raises(MetricContractError):
        adjudicate_prereg(doc, obs)


def test_adjudicate_refutation_returns_unresolved_when_measurement_invalid():
    doc = _base_doc()
    doc["refuted_if_predicate"] = {
        "measurement": "ref",
        "direction": "above",
        "value": 1.0,
    }
    obs = _base_obs()
    obs["measurement_valid"] = False
    obs["measurement_reason"] = "dirty tree"
    obs["measurements"]["ref"] = {
        "value": 2.0,
        "metric": "err",
        "population": "all",
        "aggregation": "mean",
    }
    r = adjudicate_refutation(doc, obs)
    assert r is not None and r.startswith("UNRESOLVED (measurement_invalid:")


def test_adjudicate_refutation_refuses_fence_unit_mismatch():
    doc = _base_doc()
    doc["refuted_if_predicate"] = {
        "measurement": "ref",
        "direction": "above",
        "value": 1.0,
        "fence": {"width": 0.1, "unit": "ratio"},
    }
    obs = _base_obs()
    obs["measurements"]["ref"] = {
        "value": 2.0,
        "metric": "err",
        "population": "all",
        "aggregation": "mean",
        "unit": "ms",
    }
    with pytest.raises(MetricContractError) as exc:
        adjudicate_refutation(doc, obs)
    assert exc.value.reason == UNIT_MISMATCH


# --------------------------------------------------------- mathgen defects

def test_integrate_check_rejects_unevaluated_integral():
    p = make_integrate(level=1, seed=0)
    assert p.check(p.answer) is True
    assert p.check(f"Integral({p._expr}, x)") is False
    assert p.check(f"Integral({p._expr}, x) + C") is False
    assert p.check(f"integrate({p._expr}, x)") is False


def test_differentiate_and_limit_check_reject_unevaluated_operators():
    pd = make_differentiate(level=1, seed=0)
    assert pd.check(pd.answer) is True
    assert pd.check("Derivative(x**2, x)") is False
    assert pd.check(f"diff({pd.prompt.split(': ')[-1]}, x)") is False

    pl = make_limit(level=1, seed=0)
    assert pl.check(pl.answer) is True
    assert pl.check("Limit(x, x, 0)") is False
    assert pl.check("limit((x**2 - 1)/(x - 1), x, 1)") is False


def test_prove_discover_rejects_unevaluated_sum():
    from llmopt.mathgen.proofs import make_prove_discover
    p = make_prove_discover(level=1, seed=0)
    a_k, base = p._expr
    assert p.check(p.answer) is True
    fake = (f"CLOSED: Sum({a_k}, (k, 1, n))\n"
            f"BASE: {base}\n"
            f"STEP: Sum({a_k}, (k, 1, n+1))")
    assert p.check(fake) is False


def test_problem_check_handles_trailing_answer_marker_without_indexerror():
    p = make_integrate(level=1, seed=0)
    assert p.check("Answer:") is False
    assert p.check("some trace\nAnswer:   \n") is False


def test_parse_answer_blocks_method_calls_and_dunder_attribute_access():
    from llmopt.mathgen.problems import parse_answer
    assert parse_answer("(x**2).diff(x)") is None
    assert parse_answer("(x**2).diff(x) + 0!") is None
    assert parse_answer("(x**2).integrate(x)") is None
    assert parse_answer("(sin(x)/x).limit(x, 0)") is None
    assert parse_answer("x.__class__.__mro__") is None
    assert parse_answer("2*x + sin(x) - pi/3") is not None


def test_is_zero_exact_mode_rejects_vanishing_sample_polynomial():
    import sympy as sp
    from llmopt.search.derivation import _is_zero
    x = sp.Symbol("x")
    p = (
        (x - sp.Rational(8883, 10000))
        * (x + sp.Rational(10583, 10000))
        * (x - sp.Rational(12283, 10000))
    )
    assert _is_zero(p, exact=True) is False
    assert _is_zero(sp.Rational(1, 10**26) * x, exact=True) is False


def test_problem_check_handles_infinite_limits_and_trig_antiderivatives():
    import sympy as sp
    from llmopt.mathgen.problems import Problem
    x = sp.Symbol("x")
    p_inf = Problem(prompt="lim", answer="zoo", kind="limit", level=4, _expr=sp.zoo)
    assert p_inf.check("zoo") is True
    assert p_inf.check("0") is False
    p_oo = Problem(prompt="lim", answer="oo", kind="limit", level=4, _expr=sp.oo)
    assert p_oo.check("oo") is True
    assert p_oo.check("-oo") is False

    integrand = 135 * sp.cos(6 * x + 5) + 180 * sp.cos(8 * x + 5)
    p_trig = Problem(
        prompt="int", answer="45*sin(7*x + 5)*cos(x)",
        kind="integrate", level=4, _expr=integrand,
    )
    assert p_trig.check("45*sin(7*x + 5)*cos(x)") is True


# --------------------------------------------------------- search / calculus

def test_is_zero_rejects_branch_cut_falsehoods():
    import sympy as sp
    from llmopt.search.derivation import _is_zero
    x = sp.Symbol("x")
    assert _is_zero(sp.sqrt(x**2) - x) is False
    assert _is_zero(sp.log(x**2) - 2 * sp.log(x)) is False
    assert _is_zero(sp.Abs(x) - x) is False
    assert _is_zero((x + 1) ** 2 - (x**2 + 2 * x + 1)) is True


def test_verify_edge_rejects_wrong_definite_integral():
    import sympy as sp
    from llmopt.search.derivation import verify_edge
    x = sp.Symbol("x")
    assert verify_edge(sp.Integral(x, (x, 0, 1)), sp.Integer(999)) is False
    assert verify_edge(sp.Integral(x, (x, 0, 1)), sp.Rational(1, 2)) is True


def test_limit_rules_preserve_one_sided_direction():
    import sympy as sp
    from llmopt.search.rules import l_factor_cancel, l_hopital
    x = sp.Symbol("x")
    lim1 = sp.Limit((x**2 - 1) / (x - 1), x, 1, dir="-")
    out1 = l_factor_cancel(lim1)
    assert len(out1) == 1 and out1[0].args[3] == sp.Symbol("-")
    lim2 = sp.Limit(sp.sin(x) / x, x, 0, dir="-")
    out2 = l_hopital(lim2)
    assert len(out2) == 1 and out2[0].args[3] == sp.Symbol("-")


def test_nested_i_usub_works_on_u_symbol():
    import sympy as sp
    from llmopt.search.rules import i_usub
    u_ = sp.Symbol("u_")
    moves = i_usub(sp.Integral(2 * u_ * sp.cos(u_**2), u_))
    assert len(moves) >= 1


def test_replay_verify_checks_terminal_expr():
    import sympy as sp
    from llmopt.search.derivation import beam_search, replay_verify
    x = sp.Symbol("x")
    root = sp.Integral(2 * x, x)
    res = beam_search(root, width=4, max_plies=4)
    assert res.solved is True
    assert replay_verify(root, res.state.history, expected_expr=res.state.expr) is True
    assert replay_verify(root, res.state.history, expected_expr=sp.Integer(999)) is False


# --------------------------------------------------------- ZX & quantum

def test_zx_state_key_distinguishes_simple_and_hadamard_edges():
    zx = pytest.importorskip("pyzx")
    from llmopt.search.zx_engine import ZXState
    g1, g2 = zx.Graph(), zx.Graph()
    for g, et in ((g1, zx.EdgeType.SIMPLE), (g2, zx.EdgeType.HADAMARD)):
        a = g.add_vertex(zx.VertexType.Z, phase=0)
        b = g.add_vertex(zx.VertexType.Z, phase=0)
        g.add_edge((a, b), et)
    assert ZXState(g1).key() != ZXState(g2).key()


def test_tfim_ansatz_n2_entangles_instead_of_cancelling_cz():
    import numpy as np
    from llmopt.quantum.ground import ansatz_state
    p = np.array([0.7, 1.1])
    psi_prod = ansatz_state(p, n=2, layers=0)
    psi_ent = ansatz_state(p, n=2, layers=1)
    assert not np.allclose(psi_ent, psi_prod)
    # Single-qubit n=1 should not apply self-CZ (remains equal to RY only)
    p1 = np.array([0.7])
    assert np.allclose(ansatz_state(p1, n=1, layers=1), ansatz_state(p1, n=1, layers=0))


# --------------------------------------------------------- intmath & codecs

def test_isqrt_newton_handles_int64_upper_boundary_without_overflow():
    import torch
    from llmopt.intmath import isqrt_newton
    vals = torch.tensor([0, 1, 3037000499**2 - 1, 3037000499**2, (1 << 63) - 1], dtype=torch.int64)
    got = isqrt_newton(vals).tolist()
    assert got == [0, 1, 3037000498, 3037000499, 3037000499]


def test_qcodec_fast_rejects_trailing_bytes_and_zero_dims():
    from llmopt.lab.qcodec_fast import S16Rows, W4Rows
    w4_valid = b"\x7f" * 1 + b"\x00" * 2048 + b"\x00" * 32
    W4Rows(w4_valid, (1, 128))
    with pytest.raises(ValueError):
        W4Rows(w4_valid + b"\x00" * 16, (1, 128))
    with pytest.raises(ValueError):
        W4Rows(b"\x00" * 2048, (0, 128))

    s16_valid = b"\x7f" * 1 + b"\x00" * 32 + b"\x00" * 64
    S16Rows(s16_valid, (1, 128))
    with pytest.raises(ValueError):
        S16Rows(s16_valid + b"\x00" * 8, (1, 128))
    with pytest.raises(ValueError):
        S16Rows(b"\x00" * 32, (0, 128))


def test_qmetal_rejects_wrong_width_2d_input_and_handles_empty_batch():
    mx = pytest.importorskip("mlx.core")
    from llmopt.lab.qmetal import W4Metal
    R, C = 4, 128
    nb = (R * C) // 128
    buf = bytes([127] * nb) + b"\x00" * 2048 + b"\x00" * ((R * C) // 4)
    res = W4Metal(buf, (R, C))
    # (2, 64) has total size 128 == C but wrong width 64 != 128
    with pytest.raises(ValueError):
        res.gemm(mx.ones((2, 64), mx.float32))
    out_empty = res.gemm(mx.zeros((0, C), mx.float32))
    assert out_empty.shape == (0, R)


def test_replay_verify_defaults_to_exact_symbolic_mode():
    import inspect
    from llmopt.search.derivation import replay_verify
    sig = inspect.signature(replay_verify)
    assert sig.parameters["exact"].default is True


def test_qartifact_chain_rejects_duplicate_or_traversal_filenames(tmp_path):
    import hashlib
    from llmopt.lab import qartifact

    f = tmp_path / "manifest.json"
    f.write_text("{}")
    sha = hashlib.sha256(b"{}").hexdigest()

    dup_chain = tmp_path / "dup.txt"
    dup_chain.write_text("".join(f"{sha}  manifest.json\n" for _ in range(qartifact.CHAIN_ROWS)))
    with pytest.raises(SystemExit, match="duplicate chain filename"):
        qartifact.verify_chain(str(tmp_path), str(dup_chain))

    trav_chain = tmp_path / "trav.txt"
    rows = [f"{sha}  ../manifest.json\n"] + [
        f"{sha}  s{i}.bin\n" for i in range(qartifact.CHAIN_ROWS - 1)
    ]
    trav_chain.write_text("".join(rows))
    with pytest.raises(SystemExit, match="invalid chain filename"):
        qartifact.verify_chain(str(tmp_path), str(trav_chain))


def test_qcodec_expected_len_and_qmetal_zero_rows_refused():
    from llmopt.lab.qcodec import expected_len

    with pytest.raises(ValueError):
        expected_len("w4", [130])
    with pytest.raises(ValueError):
        expected_len("s16", [3, 100])

    mx = pytest.importorskip("mlx.core")
    _ = mx
    from llmopt.lab.qmetal import S16Metal, W4Metal

    with pytest.raises(ValueError, match="positive dimensions"):
        S16Metal(b"\x00" * 32, (0, 128))
    with pytest.raises(ValueError, match="positive dimensions"):
        W4Metal(b"\x00" * 2048, (0, 128))


def test_qbattery_json_rejects_nan_and_handles_braces_in_strings():
    from llmopt.lab import qbattery

    task = {
        "kind": "json",
        "schema": {"total": "number", "costliest_sku": "string"},
        "expected": {"total": 12.5, "costliest_sku": "A}B"},
        "tol": {"total": 0.01},
    }
    ok_nan, _ = qbattery.check_json(task, ['{"total": NaN, "costliest_sku": "A}B"}'])
    assert ok_nan is False
    ok_brace, _ = qbattery.check_json(task, ['Result: {"total": 12.5, "costliest_sku": "A}B"}'])
    assert ok_brace is True

