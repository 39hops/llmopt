"""Unit tests for Phase U4 (`GRAMMAR-INDUCTION-GATED-ROUTING-AND-REPLAY-PLATEAU-0`)."""

from __future__ import annotations

import numpy as np

from llmopt.weightspace.phase_u4_grammar_induction_and_plateau_routing import (
    SchemaInstanceProgram,
    WeakL0Program,
    build_u4_training_and_sealed_cohorts,
    execute_schema_program_bounded,
    execute_weak_l0_bounded,
    induce_parameterized_schemas_from_training_traces,
)


def test_u4_zero_collision_cohorts_and_schema_induction_gates() -> None:
    cohorts = build_u4_training_and_sealed_cohorts()
    assert len(cohorts["train"]) == 24
    assert sum(len(cohorts[c]) for c in ("A_novel_recurrence", "B_compositional", "C_stride_radix", "D_out_of_language")) == 52

    ind = induce_parameterized_schemas_from_training_traces(cohorts["train"])
    assert ind["admitted_schemas_count"] == 6
    rej_ids = {r["schema_id"] for r in ind["rejected_proposals"]}
    assert "NON_HALVING_SELF_CALL" in rej_ids
    assert "REDUNDANT_IDENTITY_WRAP" in rej_ids

    x8 = np.array([1, -2, 3, 4, -1, 2, 0, 5], dtype=np.int64)
    y_s, ops_s = execute_schema_program_bounded(
        SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, 1, 1, 1)),)), x8
    )
    assert y_s is not None and ops_s > 0
    y_l0, _ = execute_weak_l0_bounded(WeakL0Program("bit_pass", stages=((1, 1, 0),)), x8)
    assert y_l0 is not None
