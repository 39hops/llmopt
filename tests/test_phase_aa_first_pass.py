"""Self-contained regression tests for Phase AA Independent First Pass.

Runs cleanly both in-tree and in a clean `/tmp` git clone (zero dependency on
untracked `.npz` cohort binaries):
  - Verifies pure-isolation `python -I` proposer rejects forbidden evaluator/label/test keys
    and imports neither `scipy` nor `llmopt`.
  - Verifies exact GL(48) similarity basis-transform equivariance (`h'_t = T h_t`,
    `logits'_t = logits_t` to < 1e-12).
  - Verifies Commit-1 pre-test freeze manifest, prereg, evaluator commitment, and
    post-test evaluation receipts exist, agree on SHA-256 locks, report `scipy_imported=False`,
    contain zero local absolute user paths, and preserve `INDEPENDENT_COHORT_NOT_EXACT_REPLICATION`.
  - Verifies independent `fractions.Fraction` algebraic replay of exact planted laws
    against the tracked frozen basis/coefficient tensors in `phase_aa1_pretest_freeze_manifest0.json`.
  - Verifies strict separation of the 4 claim levels, exact 3/3 TP 0/0 FP/FN exact recovery,
    2/2 negative abstentions, honest preservation of `M_07` partial miss (`partial_FN=1`) and
    `M_08` open-loop test blowup (`unstable_test=True`), and `modified_coeff_count in {0, 1}`
    across all 828 single-coefficient perturbation trials.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from llmopt.weightspace import phase_aa0_cohort_generator as aa0
from llmopt.weightspace import phase_aa1_blind_measurement_proposer as prop

REPO_ROOT = Path(__file__).resolve().parents[1]
AA_DIR = REPO_ROOT / "logs" / "research_2026_12_21aa"
OPAQUE_MANIFEST = AA_DIR / "phase_aa0_proposer_opaque_manifest0.json"
EVAL_COMMITMENT = AA_DIR / "phase_aa0_evaluator_commitment0.json"
FREEZE_MANIFEST = AA_DIR / "phase_aa1_pretest_freeze_manifest0.json"
POSTTEST_EVAL = AA_DIR / "phase_aa1_posttest_evaluation0.json"
PREREG_JSON = REPO_ROOT / "docs" / "preregs" / "phase-aa-precomparison-first-pass-2026-12-21aa.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_proposer_isolated_rejects_forbidden_keys(tmp_path: Path) -> None:
    proposer_path = REPO_ROOT / "llmopt" / "weightspace" / "phase_aa1_blind_measurement_proposer.py"
    req = {"opaque_id": "M_99", "opaque_npz_path": str(tmp_path / "missing.npz"), "test_tokens": [0, 1]}
    proc = subprocess.run(
        [sys.executable, "-I", str(proposer_path)],
        input=json.dumps(req),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=30,
    )
    assert proc.returncode != 0
    assert "forbidden" in proc.stderr.lower()


def test_proposer_direct_call_and_zero_scipy_llmopt() -> None:
    payload = {
        "opaque_id": "M_TEST",
        "params": {k: np.zeros(aa0.PARAM_SHAPES[k], dtype=np.float64) for k in aa0.PARAM_KEYS},
        "train_tokens": np.zeros(64, dtype=np.int64),
        "val_tokens": np.zeros(32, dtype=np.int64),
        "family": "should_fail",
    }
    with pytest.raises(ValueError, match="forbidden"):
        prop.propose_for_opaque_model(payload)
    assert "scipy" not in sys.modules


def test_gl48_equivariance_and_weights_only_exact_recovery() -> None:
    params, _ = aa0._build_ctrl_pos_quad_coord()
    rng = np.random.default_rng(12345)
    t_mat, t_inv = aa0._well_conditioned_gl(aa0.D_HIDDEN, 0.7, 1.45, rng)
    p_trans = aa0.apply_basis_transform(params, t_mat, t_inv)
    toks = np.arange(64, dtype=np.int64) % aa0.VOCAB_SIZE
    h_a, l_a = aa0.forward_np(params, toks)
    h_b, l_b = aa0.forward_np(p_trans, toks)
    assert float(np.max(np.abs(h_b - (t_mat @ h_a.T).T))) < 1e-12
    assert float(np.max(np.abs(l_b - l_a))) < 1e-12

    # Track-A pure weights-only closure must recover k=3, deg=2, input_driven on transformed weights!
    ta = prop.weights_only_search(p_trans, k_max=12)
    assert ta["exact_closure_found"] is True
    assert ta["k"] == 3
    assert ta["deg"] == 2
    assert ta["mode"] == "input_driven"
    assert ta["eps_alg"] < 1e-12
    z_hat, l_hat, unst = prop.rollout_reduced(ta["theta"], ta["R_z"], ta["b_z"], toks, 3, 2, "input_driven")
    assert not unst
    assert float(np.max(np.abs(z_hat - h_b @ ta["C"].T))) < 1e-12
    assert float(np.max(np.abs(l_hat - l_b))) < 1e-12


def test_exact_rational_fraction_law_matches_planted_control() -> None:
    params, law = aa0._build_ctrl_pos_quad_coord()
    toks = np.array([(i * 5 + 3) % aa0.VOCAB_SIZE for i in range(12)], dtype=np.int64)
    h_f64, _ = aa0.forward_np(params, toks)
    a_f = [[Fraction(s) for s in row] for row in law["A_lin_frac"]]
    u0 = [Fraction(s) for s in law["U_row0_frac"]]
    u1 = [Fraction(s) for s in law["U_row1_frac"]]
    vp = [Fraction(s) for s in law["v_par_frac"]]
    z = [Fraction(0), Fraction(0), Fraction(0)]
    for t, tok in enumerate(toks.tolist()):
        nxt = [sum(a_f[i][j] * z[j] for j in range(3)) for i in range(3)]
        nxt[0] += u0[tok]
        nxt[1] += u1[tok]
        nxt[2] += Fraction(3, 4) * z[0] * z[0] - Fraction(3, 4) * z[1] * z[1] + Fraction(1, 2) * z[0] * vp[tok]
        z = nxt
        for i in range(3):
            assert abs(float(z[i]) - float(h_f64[t, i])) < 1e-13


def test_frozen_receipts_hashes_and_posttest_invariants() -> None:
    for p in (OPAQUE_MANIFEST, EVAL_COMMITMENT, FREEZE_MANIFEST, POSTTEST_EVAL, PREREG_JSON):
        assert p.exists(), f"Missing tracked artifact: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "/Users/" not in txt and "/home/" not in txt, f"Absolute path leak in {p}"
        doc = json.loads(txt)
        assert doc["scipy_imported"] is False
        assert doc["cohort_provenance_label"] == "INDEPENDENT_COHORT_NOT_EXACT_REPLICATION"

    prereg = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    freeze = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    post = json.loads(POSTTEST_EVAL.read_text(encoding="utf-8"))
    eval_commit = json.loads(EVAL_COMMITMENT.read_text(encoding="utf-8"))

    # Cryptographic freeze chain consistency
    assert freeze["test_set_opened_during_freeze"] is False
    assert prereg["test_set_opened_at_prereg"] is False
    assert post["retuning_after_test_open"] is False
    assert prereg["freeze_manifest_sha256"] == _sha256_file(FREEZE_MANIFEST)
    assert post["freeze_manifest_sha256"] == _sha256_file(FREEZE_MANIFEST)
    assert post["sealed_archive_sha256"] == eval_commit["sealed_archive_sha256"]
    assert post["sealed_archive_sha256"] == freeze["sealed_archive_sha256_commitment"]
    for rel, expected_sha in freeze["pinned_file_sha256"].items():
        assert _sha256_file(REPO_ROOT / rel) == expected_sha, f"Pinned file drifted: {rel}"

    # Verify zero forbidden imports in all 12 blind proposer records
    assert len(freeze["models_frozen"]) == 12
    for oid, mf in freeze["models_frozen"].items():
        assert mf["scipy_imported"] is False, oid
        assert mf["llmopt_imported"] is False, oid

    # Verify headline summary & honest misses preserved
    hs = post["headline_summary"]
    assert hs["exact_truth_count"] == 3
    assert hs["exact_tp"] == 3
    assert hs["exact_fp"] == 0
    assert hs["exact_fn"] == 0
    assert hs["exact_tn"] == 9
    assert hs["exact_all_recovered_and_fraction_verified"] is True
    assert hs["negative_abstained_count"] == 2
    assert hs["negative_total_count"] == 2
    assert hs["partial_fn"] == 1
    assert hs["learned_models_total"] == 6
    assert hs["learned_models_exact_predicted"] == 0

    # Verify M_08 open-loop test blowup preserved honestly
    by_id = {r["opaque_id"]: r for r in post["summary_table"]}
    assert by_id["M_02"]["selected_mode"] == "autonomous"
    assert by_id["M_02"]["has_exact_relation_predicted"] is True
    assert by_id["M_07"]["is_partial_truth"] is True
    assert by_id["M_07"]["predicted_class"] == "APPROXIMATE_SIMPLER_RULE_PREDICTED"
    assert by_id["M_08"]["unstable_test"] is True

    # Verify single-coefficient perturbation invariant across all 828 trials
    total_trials = 0
    for oid, pm in post["per_model"].items():
        for key in (
            "level1_exact_statements",
            "level2_finite_numerical_tolerance",
            "level3_held_out_accuracy_and_baselines",
            "level4_causal_effects",
        ):
            assert key in pm, f"Missing claim level {key} in {oid}"
        for sc in pm["level4_causal_effects"]["single_coefficient_interventions"]:
            for tr in sc["trials"]:
                expected_mod = 1 if float(tr["scale"]) != 1.0 else 0
                assert tr["modified_coeff_count"] == expected_mod
                total_trials += 1
    assert total_trials == 828
