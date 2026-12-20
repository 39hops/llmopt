"""Unit tests for Phase V4: Unimodular GL_9(Z) Stabilizer Transport & 5-Class Collision Witness."""

from __future__ import annotations

import numpy as np

from llmopt.weightspace.phase_u3_mod5_bottleneck_and_hcone_acceleration import (
    build_base_cone_matrices_z9,
)
from llmopt.weightspace.phase_v4_mod5_final_five import (
    get_joint_g200_stabilizer,
    invert_g200_element,
    transport_hcone_proof_tree,
)


def test_gl9z_unimodular_stabilizer_and_tree_roundtrip() -> None:
    s1, s2 = 507375, 33259510
    stab = get_joint_g200_stabilizer(s1, s2)
    assert len(stab) == 4
    g1, p1 = build_base_cone_matrices_z9(s1)

    for e in stab:
        m_mat = np.array(e["M"], dtype=np.int64)
        det = int(round(float(np.linalg.det(m_mat.astype(np.float64)))))
        assert abs(det) == 1
        e_inv = invert_g200_element(e)
        m_inv = np.array(e_inv["M"], dtype=np.int64)
        assert np.array_equal(m_mat @ m_inv, np.eye(9, dtype=np.int64))
        for p in range(25):
            gp = e["pt"][p]
            assert list(np.array(g1[gp], dtype=np.int64) @ m_mat) == g1[p]
            assert list(np.array(p1[gp], dtype=np.int64) @ m_mat) == p1[p]

    dummy_nodes = [
        {"kind": "split", "side": 1, "d": [1, -1, 0, 0, 0, 1, -1, 0, 0], "left": 1, "right": 2},
        {"kind": "leaf", "L_nz": [[0, "3"], [17, "5"]], "mu1": [[[0, "2"]], [], [], []], "mu2": [[], [[4, "1"]], [], []]},
        {"kind": "leaf", "L_nz": [[3, "1"]], "mu1": [[], [], [[25, "7"]], []], "mu2": [[], [], [], []]},
    ]
    for e in stab:
        ip2, is2, n2 = transport_hcone_proof_tree(e, [2, 3, 0, 4, 1], [2, 3, 0, 4, 1], dummy_nodes)
        ip_rt, is_rt, n_rt = transport_hcone_proof_tree(invert_g200_element(e), ip2, is2, n2)
        assert ip_rt == [2, 3, 0, 4, 1] and is_rt == [2, 3, 0, 4, 1]
        assert n_rt == dummy_nodes
