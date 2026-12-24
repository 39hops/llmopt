"""Regression & Audit Closure Tests for Carbon AD2.15-Q Billion-Horizon Replication and AD2.16-Q.

Verifies:
  1. Immutability of all prior historical receipts (`d5dee9a8` receipts `99f97f09`, `5c1567d4`,
     `7976f9b3`, `2a7c69d3` and Commit-1 `0a0b92e9` pre-inspection freeze receipts `71b32cc2`,
     `6a3ae224`, `26d7ee34`) plus Carbon's separate `AD2.4–AD2.8` proposal bank.
  2. Strict scope & hygiene fences across Follow-Ups 17a, 18, and 19:
     - Zero LM, transformer, attention, or MLX imports;
     - Zero built-in Python `hash(...)` calls;
     - Zero machine-local user-home paths or private `.npz`/`.npy`/`.zip` files in `logs/research_2026_12_23ad_q/`.
  3. Kernel-compiled Lean 4 artifact `scratch/leancheck/PhaseAD215QSignedCountersAndPeriodicPeaks.lean`
     (`0` `sorry`, `0` custom `axiom`, `.olean` up-to-date, all signed-counter equivalence/collision
     and periodic-peak window theorems present).
  4. Commit-1 Pre-Inspection `AD2.15-Q` Derivation (`phase_ad_followup17a`) & Post-Inspection
     Full Cross-Verification / Extensions (`phase_ad_followup18`):
     - `18` representative splits (`len = 10`), `6` within-group splits (`len = 11`), off-dictionary
       rule indistinguishable through `len = 11` (`265,719` probes);
     - `6,774` finite vs `338` mixed signed teachers, `42` nontrivial exact-length backward cycles,
       `0` discrepancies across all `6` packet result JSONs (`finite`, `signed`, `reversal`, `fresh`,
       `plateau`, `answers`);
     - Extreme saturated cuts (`-40 .. +120`), transpositions vs 3-cycles, both sign polarities (`0` DP mismatches);
     - Extension of concrete `10^9`-step `return`, `odd`, and `fresh_110` monitors to all `338 / 338`
       signed counters (`48 / 48` compiled C++17 `10^9`-step literal checks passed);
     - Unrelated substitution grammars (`G2` non-uniform Fibonacci, `G3` asymmetric 5-uniform) and
       `G4` random literal controls with matched caching and 5-metric cost separation.
  5. Pre-Frozen `AD2.16-Q` Priced Redundant-State Retention Study (`phase_ad_followup19`):
     - `2,880` unseen priced decisions across unseen questions, horizons, compressibility regimes,
       and price schedules, explicitly reporting redundant-bit wins, charged decision overhead, and
       both over-compilation and decision-fee failure modes.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
AD23Q_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"

PINNED_PRIOR_AND_COMMIT1_RECEIPTS: dict[Path, str] = {
    AD23Q_LOG_DIR / "phase_ad_followup15a_ad214q_stage1_archive_freeze0.json": "99f97f0957135f802d1404fbd861295c23e609e98012151f2bff9be908f92b88",
    AD23Q_LOG_DIR / "phase_ad_followup15b_ad214q_archive_only_transfer0.json": "5c1567d487967b00cd2ed8e694032373fa904de6723a76c5617019228dde5156",
    AD23Q_LOG_DIR / "phase_ad_followup15c_ad214q_sideinfo_and_active_trees0.json": "7976f9b31643832eada148dcce00df782f9ede8f6fe1a759b73c0df9695c9718",
    AD23Q_LOG_DIR / "phase_ad_followup16_ad215q_long_horizon_monitor_composition0.json": "2a7c69d3eca5c533d8e2621cc046fc4cb083212f3303e97609be3cf3198c863d",
    AD23Q_LOG_DIR / "phase_ad_followup17a_ad215q_preinspection_derivation0.json": "71b32cc264ff9badf34958bf25dffbadb3af690c7f5579f309616f8b7df9ffea",
    AD23Q_LOG_DIR / "phase_ad_followup19_ad216q_frozen_protocol0.json": "6a3ae2244dc3059e1e55f492b5ae8914ce7f6301f3224e94259e213ca17a2ca9",
    AD23Q_LOG_DIR / "phase_ad_followup19_ad216q_priced_redundant_state_reuse0.json": "26d7ee343532d70de899fae13d33ad701a91893f9e979120e076a3cb5e223c05",
}


def test_prior_and_commit1_preinspection_receipts_immutable() -> None:
    for path, exp_sha in PINNED_PRIOR_AND_COMMIT1_RECEIPTS.items():
        assert path.is_file(), f"Missing receipt {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == exp_sha, f"Mutated {path}"
    assert (REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad24-to-ad28-next-phase-research-bank.md").is_file()


def test_ast_scope_hygiene_and_no_private_archives() -> None:
    forbidden_imports = {"torch", "transformers", "mlx"}
    modules = (
        "llmopt/weightspace/phase_ad_followup17a_ad215q_preinspection_derivation.py",
        "llmopt/weightspace/phase_ad_followup18_ad215q_postinspection_verification_and_extensions.py",
        "llmopt/weightspace/phase_ad_followup19_ad216q_priced_redundant_state_reuse.py",
    )
    for rel in modules:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "hash", f"Built-in hash() forbidden in {rel}:{node.lineno}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports

    assert list(AD23Q_LOG_DIR.glob("*.npz")) == []
    assert list(AD23Q_LOG_DIR.glob("*.npy")) == []
    assert list(AD23Q_LOG_DIR.glob("*.zip")) == []
    u_pref = "/" + "Users/"
    h_pref = "/" + "home/"
    for j_path in sorted(AD23Q_LOG_DIR.glob("*.json")):
        txt = j_path.read_text(encoding="utf-8")
        assert u_pref not in txt and h_pref not in txt, f"Local path leaked in {j_path.name}"


def test_lean4_ad215q_signed_counters_and_periodic_peaks_compiled_zero_sorry() -> None:
    lean_path = REPO_ROOT / "scratch" / "leancheck" / "PhaseAD215QSignedCountersAndPeriodicPeaks.lean"
    olean_path = (
        REPO_ROOT
        / "scratch"
        / "leancheck"
        / ".lake"
        / "build"
        / "lib"
        / "lean"
        / "PhaseAD215QSignedCountersAndPeriodicPeaks.olean"
    )
    assert lean_path.is_file() and olean_path.is_file()
    assert olean_path.stat().st_mtime >= lean_path.stat().st_mtime
    txt = lean_path.read_text(encoding="utf-8")
    stripped = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped)
    assert not re.search(r"\baxiom\b", stripped)
    for thm in (
        "generic_equal_residue_threshold_separation",
        "generic_cross_residue_below_separation",
        "three_cycle_saturated_cross_residue_collision",
        "transposition_saturated_never_collides_across_saturation",
        "transposition_endpoint_fixed_point_equal_residue_collision",
        "joint_orbit_periodicity_in_interior",
        "periodic_peak_and_first_depth_captured_in_bounded_window",
    ):
        assert thm in stripped, f"Missing Lean theorem {thm}"


def test_ad215q_pre_and_post_inspection_receipts_and_live_verifiers() -> None:
    from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
        PairwiseGateRichPool,
        WindowChallengerPool,
    )
    from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
        reconstruct_7112_bank,
    )
    from llmopt.weightspace.phase_ad_followup17a_ad215q_preinspection_derivation import (
        build_raw_ternary_moore,
        pair_distinguishability_orbit_and_witness,
    )
    from llmopt.weightspace.phase_ad_followup18_ad215q_postinspection_verification_and_extensions import (
        build_kmp_absorbing_moore,
        eval_layered_horizon_minimal_substitution_prefix,
        eval_nonuniform_substitution_prefix,
        eval_signed_counter_billion_all_monitors,
    )

    r17a = json.loads((AD23Q_LOG_DIR / "phase_ad_followup17a_ad215q_preinspection_derivation0.json").read_text("utf-8"))
    r18 = json.loads((AD23Q_LOG_DIR / "phase_ad_followup18_ad215q_postinspection_verification_and_extensions0.json").read_text("utf-8"))

    # Item 1:
    it1 = r17a["item1_continuations_and_splits"]
    assert it1["unconditional_continuation_claim_refused"] is True
    assert it1["representative_splits_count"] == 18
    assert it1["within_group_further_splits_count"] == 6
    assert it1["off_dictionary_indistinguishable_through_len11_witness"]["diverging_length"] == 12

    # Item 2 & Item 3:
    assert r17a["item2_finite_moore_exact_length_summary"]["finite_teachers_count"] == 6774
    assert r17a["item2_finite_moore_exact_length_summary"]["nontrivial_backward_cycle_count"] == 42
    assert r17a["item2_finite_moore_exact_length_summary"]["min_max_peak_live_states_1e9"] == [3, 63]
    assert all(
        v is True
        for k, v in r17a["item2_finite_moore_exact_length_summary"]["mutation_detections"].items()
        if isinstance(v, bool)
    )
    assert r17a["item3_mixed_signed_counters_summary"]["mixed_signed_teachers_count"] == 338
    assert r17a["item4_billion_step_morphic_execution_summary"]["final_trit_1e9_distribution_all_7112"] == {
        "0": 1632,
        "1": 3854,
        "2": 1626,
    }

    # Packet & Post-Inspection Cross-Verification:
    pchk = r18["packet_cross_verification"]
    assert pchk["packet_cross_checked"] is True
    for k_m, v_m in pchk.items():
        if k_m != "packet_cross_checked":
            assert v_m == 0

    b_sum = r18["bounded_and_reversal_horizon_summaries"]
    assert b_sum["final"]["all_peaks_constant_from_length"] == 19
    assert b_sum["return"]["all_peaks_constant_from_length"] == 21
    assert b_sum["odd"]["all_peaks_constant_from_length"] == 21
    assert b_sum["flip_all_7112"]["all_peaks_constant_from_length"] == 22
    assert b_sum["flip_all_7112"]["flip_exceeds_final_at_1e9_count"] == 3264
    assert b_sum["flip_all_7112"]["billion_step_positive_flips"] == 2664
    assert b_sum["fresh_110_billion_step_positives_bounded_6774"] == 1164
    assert b_sum["fresh_110_completed_with_exact_plateau"]["all_peaks_constant_from_length"] > 0

    # Extreme signed-counter challenges & 338/338 signed monitor extension:
    assert r18["item3_signed_counter_extreme_challenges"]["mismatches"] == 0
    assert (
        r18["item3_signed_counter_extreme_challenges"]["endpoint_collision_contrast_H100_k80_cut2"][
            "three_cycle_saves_states_via_cross_residue_saturation_merge"
        ]
        > 0
    )
    ext = r18["item4_signed_counter_path_monitor_extension_all_338"]
    assert ext["concrete_1e9_morphic_extension_all_338"]["signed_teachers_evaluated"] == 338
    assert ext["cpp17_billion_step_literal_spot_verification"]["mismatches"] == 0
    assert ext["cpp17_billion_step_literal_spot_verification"]["monitor_outputs_checked"] == 48

    # Live standalone functional checks (pair-distinguishability witness, signed 3-drift brute check, Fibonacci grammar):
    rich = PairwiseGateRichPool(WindowChallengerPool())
    ids_sorted, _, _ = reconstruct_7112_bank()
    cyc_ad = r17a["item2_finite_moore_exact_length_summary"]["nontrivial_backward_cycle_sample_ids"][0]
    tm_cyc = build_raw_ternary_moore(int(ids_sorted[cyc_ad]), rich)
    pd_cyc = pair_distinguishability_orbit_and_witness(tm_cyc, H_check=1_000_000_000)
    assert pd_cyc["p_bwd"] > 1 and pd_cyc["compressed_witness"] is not None

    # Brute-check `eval_signed_counter_billion_all_monitors` at H = 2,500 across all 3 drift signs:
    N_b = 2500
    b_seq = [0] * N_b
    for idx in range(1, N_b):
        b_seq[idx] = (b_seq[idx // 3] + (idx % 3)) % 3
    tr110 = ((0, 1), (0, 2), (3, 2), (3, 3))
    for wt, ct, pm in (((1, 0, -1), 1, (1, 2, 0)), ((1, 1, -1), 4, (0, 2, 1)), ((-1, -1, 1), 2, (2, 1, 0))):
        fast_d = eval_signed_counter_billion_all_monitors(wt, ct, pm, N_b)
        sv = cv = ev = ov = m110 = yv = 0
        for xv in b_seq:
            sv = (sv + xv) % 3
            cv += wt[xv]
            yv = pm[sv] if cv >= ct else sv
            off = int(yv != sv)
            ev |= off
            ov ^= off
            m110 = tr110[m110][off]
        assert fast_d == {"final": yv, "return": int(ev == 1 and yv == sv), "odd": ov, "fresh_110": int(m110 == 3)}

    # Non-uniform Fibonacci substitution parity between layered minimal and teacher at H = 100,000:
    fib_rhs = ((0, 2), (2, 1, 0), (1, 0))
    tm_170, _ = build_kmp_absorbing_moore(int(ids_sorted[170]), rich)
    a_lay, _, _, _ = eval_layered_horizon_minimal_substitution_prefix(tm_170, fib_rhs, 0, 100_000)
    a_raw = eval_nonuniform_substitution_prefix(tm_170, fib_rhs, 0, 100_000)
    assert a_lay == a_raw


def test_ad216q_priced_redundant_state_retention_receipt() -> None:
    r19 = json.loads((AD23Q_LOG_DIR / "phase_ad_followup19_ad216q_priced_redundant_state_reuse0.json").read_text("utf-8"))
    assert r19["frozen_protocol_sha256"] == "6a3ae2244dc3059e1e55f492b5ae8914ce7f6301f3224e94259e213ca17a2ca9"
    ov = r19["overall_unseen_evaluation_2880_decisions"]
    assert ov["total_unseen_priced_decisions"] == 2880
    assert ov["oracle_spends_extra_redundant_bits_for_reusable_R2_R3_count"] > 200
    assert ov["learned_spends_extra_redundant_bits_for_reusable_R2_R3_count"] > 200
    assert ov["learned_charged_beats_exact_minbit_rate_pct"] > 80.0
    assert ov["wrong_compilation_choice_losing_to_R4_count"] > 0
    assert ov["pure_decision_probe_fee_exceeding_uncharged_R4_count"] > 0
    assert ov["mean_charged_decision_overhead_us"] > 0.0
