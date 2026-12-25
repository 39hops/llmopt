# Session Handoff — 2026-12-24-2: Superseding `AD2.19-Q` Receipt-Bound Corrections, Blind & Clean-Room `AD2.21-Q` Drift Replication + Lean 4 Pulse Necessity, and `AD2.22-Q` Counterexample Question Discovery

- **Branch:** `feat/phase-ad219q-corrections-ad221q-and-ad222q` (separate research branch descending from `796f24cf958927b8a7387eda20eae672bd1ca915`)
- **Commit 1 (Blind Pre-Reveal Freeze committed strictly before opening `AD221Q_Replay.zip` results/scripts/Lean files or scoring `WL_BLIND_SPAN_36` / `AD2.22-Q`):** `add5b7e96c6cd7539b248ffcc3b944d07690dd1a`
  - `logs/research_2026_12_24ad_21q/phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze0.json` (`f7f9c7b65104a807ad664066df69e2160d83ba1a00f5f3bbd2a286fc16df04ad`)
  - `logs/research_2026_12_24ad_21q/phase_ad_followup26a_ad221q_and_ad222q_blind_freeze0.json` (`d2bd391d32460ffe6cb54504b7dde5603d2cea42dd68582bc5cebc3bd1f2f521`)
- **Post-Freeze Receipts (Generated directly without retuning; handoff rendered programmatically by `phase_ad_followup27_receipt_bound_handoff_generator.py`):**
  - `logs/research_2026_12_24ad_21q/phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery0.json` (`74671b963b21f36b799e94aee47a55f52ef480531e0421f804cdfe03ec2d137a`)
  - `logs/research_2026_12_24ad_21q/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study0.json` (`610b4027dee513792fb59f2e47a64b48375089d08dc40ada101c006c2f3468b0`)
  - Retained historical `24a` (`43e38b8a27daa37211d6af6b862849e3107cc6d0acad82c5c4c21903349414d2`) and `24b` (`01d60a42d97bfe2691edc70722d7b303437e31055299edb1793f048bc95ae3a8`) receipts bit-identically.
- **Governance & Scope Boundaries:** PR #33 remains `OPEN`/unmerged (`autoMergeRequest: null`); Mod-5, `AD2.13-Q`, all-input `10^9` `AD2.15-Q` width, and Question 3 (`1/2` literature, joint §3b hand proof) holds intact; `native_axiom_controller_verifier_status: pending` (`../axiom` and `qserve.py` untouched).

## 1. Superseding `AD2.19-Q` Corrections & Separated Measurement vs Projection (`phase_ad_followup25a/25b`)

- **Explicit Freeze-Strength Classification:** Historical `24a -> 24b` was `WEAK_METADATA_ONLY_FREEZE_OPEN_GENERATOR_BODY` (`24a` froze `seed_prefix`, count `24`, and disjointness, while `(T, Y, O)` equations lived in `24b`, where `(acc + [acc >= 2]) mod 3 == acc & 1` exposed full memoryless parity on `24 / 24` reset tasks). Commit 1 (`add5b7e96c6cd7539b248ffcc3b944d07690dd1a`) upgraded `WL_BLIND_SPAN_36` (`fb535bf4e1ab1b3333559e64b21ac447b1302d51eae7a5a286b71208be4cdf0c`) and `AD2.22-Q` to `STRONG_SOURCE_AND_SPLIT_DIGEST_FREEZE`.
- **Receipt-Bound Numerical Corrections to `2026-12-24-1`:** In checked receipt `01d60a42d97b...`, `WL6` metadata-present has `16` tasks (`9` unique minimized behaviors), `48 -> 11` internal bits, and `8283.179 ms` combined discovery+setup+verify (implied packed arithmetic break-even `10246` streams; `WL_SEALED` `6860` streams from `362954.228 ms` vs `101280.136 ms` projected at `Q=100,000`). `WL1_external_clock` is `90 -> 40` bits and `1122.229 s` local at `Q=100,000`; `WL2` is `71 -> 39` bits and `1195.678 s` local; `[148, 146, 0]` (`702 -> [461, 482, 702]` bits) are `price in {1, 6, 40}` sweeps; 42-case supplied/buffered `p95` is `0.3707 / 3.0429 ns/step`.
- **Separated Timings, Storage, Captured Host Integration, & `WL_BLIND_SPAN_36`:** On `WL6_SyntheticParserFrontierModels`, autonomous `_exogenous_signals(T)` discovery (`0.47 ms`, synthesis `902.343 ms` -> `38` bits) is separated from pre-supplied-`O` synthesis (`8412.434 ms` -> `11` bits), verification (`0.311 ms`), and `clang++ -O3` compilation (`399.999 ms`), and hypothetical compact bytes (`512 / 672 / 624 B`) are separated from live C++ `array<int,4>`/`array<int,5>` storage (`2048 / 1992 / 2496 B` payload, `2432 / 2760 / 2880 B` with `std::vector` headers). Captured repository Python-source lexer integration (`65,536` bytes: host-only `0.8068 ns`, duplicate tracker `0.9473 ns`, integrated readout `0.838 ns`, delayed 1-step metadata fallback `1.1724 ns` catching skew at tick `32853` with `0` errors) and captured CSR-BFS integration (`1.1374 / 2.2074 / 1.2125 ns`) are directly timed. On frozen `WL_BLIND_SPAN_36` (`{'irreducible_no_bit_reduction': 12, 'memoryless_0_bits': 12, 'strict_partial_quotient': 12}`), `B=16` regrets are `{'pre_eval_ranker': 6.7975, 'cheapest_first': 4.6912, 'fixed_order': 4.6912, 'random_order': 7.9943}`. Across `900` fault schedules (`3` shapes x `5` offsets x `2` modes), earlier guard left `702` wrong output positions vs `0` for buffered `rolling_poly_xor_digest8` (`32`-tick commit latency), while an explicit 2-fault 8-bit collision witness at positions `[0, 6]` (`digest8 = 223`, `4` undetected errors) refutes universality; zero-delay 1-bit parity gives `0` flip errors and `44` late-skew errors vs `0` on inline teacher shadow.

## 2. `AD2.21-Q` Blind Replication, Clean-Room Replay, Pair-of-Worlds Verifier, & Lean 4 Pulse Necessity (`phase_ad_followup26a/26b`)

- **Separated Four Results & Dual-Toolchain Lean 4 Proofs:** Blind Commit-1 (`add5b7e9`) independently derived `k = 5`, `18` exact causal belief states, and `0` nominal product errors before opening `AD221Q_Replay.zip`. Post-unsealing clean-room replay verified: (1) `59`-state learned vs `18`-state exact monitors across `22,000` episodes (`17,406` failing: learned `8285` early / `3526` veto / `1596` late / `3999` silent / `474` unnecessary / `321917` wrong bits / `1430747` fallback calls; exact `8302` early / `3550` veto; `K=2` single-bit probes `[3213, 1249, 1179]` wrong bits; Apple Silicon C++17 `1M`-tick traversal `2.3611 / 2.2889 / 2.2898 ns/tick`), (2) offline `K=2` question selection chose `mask = 240` (`next`, missing `944 / 2,000` pulses), (3) post-test isolated-pulse diagnostic confirmed `0 / 128` strict-early and `[60, 86, 154]` (`3 / 128`: `x^y^z, x^y, y^z`) deadline questions — formalized with full 256-question necessity & strict-early impossibility in `Recovery.lean`, `Warning.lean`, and `IsolatedPulseNecessity.lean` under **Lean `4.19.0` (`-DwarningAsError=true`) and `4.33.0-rc2` (`0` `sorry`)**, and (4) Carbon 30-clock transfer (`{'veto': 40, 'early': 16, 'safe_alarm': 4}`) plus `6 / 6` pair-of-worlds boundary/mutation checks (`startup`, `erasure`, `stale`, `remerge`, `accept_all`, `off_by_one`).

## 3. `AD2.22-Q` Counterexample-Driven Question Discovery Without Named Parity (`phase_ad_followup26b`)

- **Zero-Named-Parity CEGIS Discovery & 6-Component Equal-Bandwidth Evaluation:** With `true_output` excluded and shortcut scanning verified (`0` shortcuts on `F1..F5`; injected trap exposed), anonymous world-pair counterexamples discovered unnamed `0x69` (3-bit parity) on `F1` (`12 / 12` fresh permuted confirmations `12 / 12`), proved belief-conditioned `adaptive_belief_conditioned_1bit` resolves odd-cycle `F2` (`0` unresolved pairs where static and alternating fail), exposed the reproducible skewed-prior failure case on `F3` (`average_risk` vs `worst_case` unresolved pairs `[4, 1]`, `100%` failure on rare `y = 2` branch), and selected certified zero-sensor abstention on unobservable `F4` and zero-signal internal execution on self-contained `F5` (`winners = {'F1_AnonymousIsolatedPulse_StaticParityEmergence': 'static_minimax_1bit', 'F2_OddCycleFibers_AdaptiveBeatsStatic': 'adaptive_belief_conditioned_1bit', 'F3_SkewedPrior_AverageVsWorstCaseDivergence': 'static_average_risk_1bit', 'F4_OrthogonalHiddenBit_NoQuestionCanHelp': 'abstaining_certified_zero_error_policy', 'F5_SelfContainedPublicSufficient_ZeroExternalSignal': 'self_contained_zero_signal'}`; raw section timings `{'ad221q_cleanroom_4result_replay_plus_cpp17_ms': 8074.646, 'pair_of_worlds_verifier_and_6_mutations_ms': 0.222, 'ad222q_counterexample_discovery_and_fresh_confirm_ms': 114.365} ms`).

<!-- RECEIPT_BOUND_FIELDS_JSON_START
{
  "ad221q_blind_and_post_reveal": {
    "blind_commit1_exact_belief_states": 18,
    "blind_commit1_product_zero_errors": 0,
    "blind_commit1_selected_k": 5,
    "carbon_clock_transfer": {
      "early": 16,
      "safe_alarm": 4,
      "veto": 40
    },
    "post_reveal_cpp17_ns": {
      "exact_18state_med_ns": 2.2898,
      "exact_18state_p95_ns": 2.3535,
      "learned_59state_med_ns": 2.2889,
      "learned_59state_p95_ns": 2.3617,
      "scope_note": "Prepacked normal bus table traversal only; no total-system speedup claim.",
      "unguarded_med_ns": 2.3611,
      "unguarded_p95_ns": 2.4083
    },
    "post_reveal_exact_states": 18,
    "post_reveal_exact_totals": {
      "irreversible_errors": 321236,
      "no_warning": 3980,
      "post_error_discovery": 1574,
      "safe_no_alarm": 4115,
      "same_tick_veto": 3550,
      "strict_warning": 8302,
      "trusted_fallback_calls": 1433442,
      "unnecessary_fallback": 479,
      "unprotected_errors": 767567,
      "would_fail": 17406
    },
    "post_reveal_k2_residuals": [
      3213,
      1249,
      1179
    ],
    "post_reveal_learned_states": 59,
    "post_reveal_learned_totals": {
      "irreversible_errors": 321917,
      "no_warning": 3999,
      "post_error_discovery": 1596,
      "safe_no_alarm": 4120,
      "same_tick_veto": 3526,
      "strict_warning": 8285,
      "trusted_fallback_calls": 1430747,
      "unnecessary_fallback": 474,
      "unprotected_errors": 767567,
      "would_fail": 17406
    },
    "pulse_deadline_three_masks": [
      60,
      86,
      154
    ],
    "selected_even_question_mask": 240,
    "selected_question_pulse_misses": 944
  },
  "ad222q_results": {
    "f1_discovered_mask_hex": "0x69",
    "f3_avg_vs_minimax_unresolved_pairs": [
      4,
      1
    ],
    "fresh_permuted_confirmations": "12 / 12",
    "raw_timings_ms": {
      "ad221q_cleanroom_4result_replay_plus_cpp17_ms": 8074.646,
      "ad222q_counterexample_discovery_and_fresh_confirm_ms": 114.365,
      "pair_of_worlds_verifier_and_6_mutations_ms": 0.222
    },
    "winners_by_family": {
      "F1_AnonymousIsolatedPulse_StaticParityEmergence": "static_minimax_1bit",
      "F2_OddCycleFibers_AdaptiveBeatsStatic": "adaptive_belief_conditioned_1bit",
      "F3_SkewedPrior_AverageVsWorstCaseDivergence": "static_average_risk_1bit",
      "F4_OrthogonalHiddenBit_NoQuestionCanHelp": "abstaining_certified_zero_error_policy",
      "F5_SelfContainedPublicSufficient_ZeroExternalSignal": "self_contained_zero_signal"
    }
  },
  "commit1_blind_freeze_sha": "add5b7e96c6cd7539b248ffcc3b944d07690dd1a",
  "followup25b_separated_measurements": {
    "captured_bfs_host": {
      "captured_events": 65536,
      "host_only_med_ns": 1.1374,
      "host_only_p95_ns": 1.1813,
      "host_plus_integrated_supplied_readout_med_ns": 1.2125,
      "host_plus_integrated_supplied_readout_p95_ns": 1.2741,
      "host_plus_ordinary_duplicate_tracker_med_ns": 2.2074,
      "host_plus_ordinary_duplicate_tracker_p95_ns": 2.2875
    },
    "captured_lexer_host": {
      "captured_events": 65536,
      "delayed_metadata_committed_output_errors": 0,
      "delayed_metadata_first_detected_fallback_tick": 32853,
      "delayed_metadata_skew_onset_tick": 32768,
      "host_only_med_ns": 0.8068,
      "host_only_p95_ns": 0.8297,
      "host_plus_delayed_1step_metadata_fallback_med_ns": 1.1724,
      "host_plus_delayed_1step_metadata_fallback_p95_ns": 1.3402,
      "host_plus_integrated_supplied_readout_med_ns": 0.838,
      "host_plus_integrated_supplied_readout_p95_ns": 0.8742,
      "host_plus_ordinary_duplicate_tracker_med_ns": 0.9473,
      "host_plus_ordinary_duplicate_tracker_p95_ns": 1.0713
    },
    "digest8_collision_witness": {
      "colliding_corrupted_digest8": 223,
      "corrupted_positions": [
        0,
        6
      ],
      "end_of_epoch_quotient_id_matches": true,
      "epoch_stride": 32,
      "expected_digest8": 223,
      "task_id": "wl1_fm_00",
      "undetected_wrong_output_positions": 4
    },
    "recovery_5_costs": {
      "checkpoint_metadata_bytes_across_30_machines_single_schedule": 1530,
      "checkpoint_metadata_bytes_per_512_schedule": 51,
      "input_log_buffer_bytes_per_active_stream": 32,
      "output_commit_latency_ticks": 32,
      "pending_output_buffer_bytes_per_active_stream": 32,
      "replay_steps_executed_across_all_900_fault_schedules": 31680,
      "replay_wall_time_total_us_across_all_900_fault_schedules": 1035.152,
      "trusted_reference_producer_and_digest_mean_us_per_512_trace": 267.133
    },
    "recovery_900_schedules": {
      "buffered_rolling_poly_xor_digest8_wrong_output_positions_on_single_fault_schedules": 0,
      "earlier_guard_24a_description": "Checks step feasibility (step_out is not None), checkpoint-tick observation equality, and quotient state ID equality; misses within-epoch wrong output positions when quotient IDs re-merge before the checkpoint tick.",
      "earlier_guard_wrong_output_positions": 702,
      "total_fault_schedules_tested": 900
    },
    "sealed_breakevens_with_compile_and_guards": {
      "live_bitpack_charging_synth_verify_and_compile": 8721,
      "live_bitpack_plus_guard_charging_synth_verify_and_compile": 15876,
      "prepacked_charging_synth_and_verify_only": 7336,
      "prepacked_charging_synth_verify_and_compile": 7488
    },
    "span36_b16_regrets_pct": {
      "cheapest_first": 4.6912,
      "fixed_order": 4.6912,
      "pre_eval_ranker": 6.7975,
      "random_order": 7.9943
    },
    "span36_stages_ms": {
      "autonomous_discovered_O_synthesis_ms": 1724.932,
      "autonomous_exogenous_discovery_only_ms": 0.907,
      "cpp17_clang_O3_compilation_ms": 404.715,
      "plan_verification_ms": 0.595,
      "pre_supplied_O_synthesis_ms": 9055.132
    },
    "span36_strata": {
      "irreducible_no_bit_reduction": 12,
      "memoryless_0_bits": 12,
      "strict_partial_quotient": 12
    },
    "wl6_bits_plain_disc_supp": {
      "autonomous_discovered_signals_only_bits": 38,
      "ordinary_plain_bits": 48,
      "pre_supplied_O_bits": 11
    },
    "wl6_breakevens_with_compile_and_guards": {
      "live_bitpack_charging_synth_verify_and_compile": 49176,
      "live_bitpack_plus_guard_charging_synth_verify_and_compile": 40303,
      "prepacked_charging_synth_and_verify_only": 10852,
      "prepacked_charging_synth_verify_and_compile": 11368
    },
    "wl6_hypothetical_bytes": {
      "ordinary_plain": 512,
      "packed_full_bus": 624,
      "selected_plan": 672
    },
    "wl6_live_cpp_bytes": {
      "ordinary_plain_payload_bytes": 2048,
      "ordinary_plain_with_vector_headers_bytes": 2432,
      "packed_full_bus_payload_bytes": 2496,
      "packed_full_bus_with_vector_headers_bytes": 2880,
      "selected_plan_payload_bytes": 1992,
      "selected_plan_with_vector_headers_bytes": 2760,
      "sizeof_ metadata": {
        "sizeof_array_int_4_bytes": 16,
        "sizeof_array_int_5_bytes": 20,
        "sizeof_std_vector_header_bytes": 24
      }
    },
    "wl6_stages_ms": {
      "autonomous_discovered_O_synthesis_ms": 902.343,
      "autonomous_exogenous_discovery_only_ms": 0.47,
      "cpp17_clang_O3_compilation_ms": 399.999,
      "plan_verification_ms": 0.311,
      "pre_supplied_O_synthesis_ms": 8412.434
    },
    "zero_delay_arms": {
      "zero_delay_1bit_bus_parity_with_immediate_fallback": {
        "one_step_late_skew_wrong_output_positions": 44,
        "output_commit_latency_ticks": 0,
        "pending_output_buffer_bytes": 0,
        "single_bit_flip_wrong_output_positions": 0
      },
      "zero_delay_inline_teacher_shadow": {
        "output_commit_latency_ticks": 0,
        "pending_output_buffer_bytes": 0,
        "wrong_output_positions": 0
      }
    }
  },
  "freeze_strength_24a_to_24b": "WEAK_METADATA_ONLY_FREEZE_OPEN_GENERATOR_BODY",
  "freeze_strength_25a_span36": "STRONG_SOURCE_AND_SPLIT_DIGEST_FREEZE",
  "parent_reviewed_sha": "796f24cf958927b8a7387eda20eae672bd1ca915",
  "receipt_shas": {
    "24a": "43e38b8a27daa37211d6af6b862849e3107cc6d0acad82c5c4c21903349414d2",
    "24b": "01d60a42d97bfe2691edc70722d7b303437e31055299edb1793f048bc95ae3a8",
    "25a": "f7f9c7b65104a807ad664066df69e2160d83ba1a00f5f3bbd2a286fc16df04ad",
    "25b": "74671b963b21f36b799e94aee47a55f52ef480531e0421f804cdfe03ec2d137a",
    "26a": "d2bd391d32460ffe6cb54504b7dde5603d2cea42dd68582bc5cebc3bd1f2f521",
    "26b": "610b4027dee513792fb59f2e47a64b48375089d08dc40ada101c006c2f3468b0"
  },
  "span36_manifest_sha256": "fb535bf4e1ab1b3333559e64b21ac447b1302d51eae7a5a286b71208be4cdf0c",
  "superseding_24b_corrections": {
    "cpp42_buffered_p95_ns": 3.0429,
    "cpp42_supplied_p95_ns": 0.3707,
    "exposed_price_sweep_1_6_40_bits_after": [
      461,
      482,
      702
    ],
    "exposed_price_sweep_1_6_40_less_mem": [
      148,
      146,
      0
    ],
    "sealed_24b_Q100k_ordinary_ms": 362954.228,
    "sealed_24b_Q100k_packed_ms": 101280.136,
    "sealed_24b_implied_breakeven_streams": 6860,
    "wl1_ext_bits_before_after": [
      90,
      40
    ],
    "wl1_ext_local_Q100k_s": 1122.229,
    "wl2_bits_before_after": [
      71,
      39
    ],
    "wl2_local_Q100k_s": 1195.678,
    "wl6_24b_implied_breakeven_streams": 10246,
    "wl6_bits_before_after": [
      48,
      11
    ],
    "wl6_distinct_behaviors": 9,
    "wl6_setup_disc_verify_ms": 8283.179,
    "wl6_task_count": 16
  }
}
RECEIPT_BOUND_FIELDS_JSON_END -->
