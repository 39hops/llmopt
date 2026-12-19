"""Unit tests for Phase U2 (`HARDWARE-QUALIFICATION-132X-AND-ALMAN-RAO-0`)."""

from __future__ import annotations

from llmopt.weightspace.phase_u2_hardware_qualification_and_alman_rao import (
    theoretical_alman_rao_vs_classical_fwht_table,
)


def test_alman_rao_exact_operation_counts_and_unfused_crossover() -> None:
    tab = theoretical_alman_rao_vs_classical_fwht_table()
    rows = {r["d"]: r for r in tab["dimensions_64_to_4096"]}
    # At d = 4096 (k = 12 = 4 * 3): classical = 4096 * 12 = 49,152 adds;
    # Alman-Rao 23/24 core = 4 * (4096 / 8) * 23 = 47,104 adds (saves 2,048 adds when fused into a, b),
    # whereas unfused adds 2 * 4096 = 8,192 diagonal muls -> 55,296 > 49,152!
    r4096 = rows[4096]
    assert r4096["classical_fwht_adds"] == 49152
    assert r4096["alman_rao_23_24_core_adds"] == 47104
    assert r4096["alman_rao_fused_into_ab_saved_adds"] == 2048
    assert r4096["alman_rao_unfused_beats_classical_op_count"] is False
