"""Unit tests for Phase V6: Strict Inverse-Domain Guard, Chart Switching & Nonnormal Growth."""

from __future__ import annotations

from llmopt.weightspace.phase_v6_chart_switching_and_lyapunov import (
    build_v6_chart_switching_tasks,
    execute_chart_policy_on_task,
    fit_learned_gain_selector_on_train_split,
    propagate_inverse_enclosure_strict,
)


def test_inverse_domain_guard_and_heldout_chart_policies() -> None:
    # 0 in [v_lo, v_hi] (interior or either endpoint) MUST refuse finite u = 1/v while certifying regular v:
    for vlo, vhi in ((-0.01, 0.01), (0.0, 0.05), (-0.05, 0.0)):
        r_bad = propagate_inverse_enclosure_strict(vlo, vhi)
        assert r_bad["v_regular_certified"] is True
        assert r_bad["u_physical_certified_finite"] is False

    r_ok = propagate_inverse_enclosure_strict(0.25, 0.50)
    assert r_ok["u_physical_certified_finite"] is True
    lo, hi = r_ok["u_interval"]
    assert lo <= 2.0 and hi >= 4.0

    tasks = build_v6_chart_switching_tasks()
    cfg = fit_learned_gain_selector_on_train_split([t for t in tasks if t.split == "train"])
    by_id = {t.task_id: t for t in tasks}

    # Held-out double pole crossing certified in projective chart, failed in native chart:
    r_proj = execute_chart_policy_on_task("5_Learned_Gain_Aware_Combined_Selector", by_id["H2b_projective_double_pole_crossing"], cfg)
    r_nat = execute_chart_policy_on_task("1_Native_Integration", by_id["H2b_projective_double_pole_crossing"], cfg)
    assert r_proj["certified"] is True
    assert r_nat["certified"] is False
    truth = by_id["H2b_projective_double_pole_crossing"].oracle_value_mp()
    assert truth is not None and r_proj["enclosure"][0] <= truth <= r_proj["enclosure"][1]
