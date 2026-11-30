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
