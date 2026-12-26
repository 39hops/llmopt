# Session Handoff — 2026-12-25-1: `AD2.23-Q` Clean-Room Comparison, Lean 4 `OverlapArbitraryLength`, and Pre-Frozen `AD2.24-Q` Active Ambiguity Resolution

- **Branch:** `feat/phase-ad223q-comparison-and-ad224q-active-ambiguity` (descending from `4ac21adcfb856c04bbfcc7d1c1907454322f9229`)
- **Commit 1 (`AD2.24-Q` Active Ambiguity Learner Freeze committed strictly before opening `AD223Q_Replay.zip`):** `9bf9ee98f212bce1d11f27a9237d02bef02753e1`
  - `logs/research_2026_12_25ad_23q/phase_ad_followup32a_ad224q_active_ambiguity_freeze0.json` (`fa9be742801cf5950da5d5f6d88d5e37c8a4e524f160da2cc711f9b049b8c6aa`, `solver_bundle_sha256 = 07ba566d0b2a3e4b1aafe605873edcaf7b61465658755faf473b375b88986a02`)
- **Post-Unpack / Post-Freeze Receipts (Rendered programmatically by `phase_ad_followup33_receipt_bound_handoff_ad223q_ad224q.py`):**
  - `logs/research_2026_12_25ad_23q/phase_ad_followup31_ad223q_comparison_and_audit0.json` (`03cbf86cfb91588a97d23186a6d8ba7eca6bca573b60547864e5a7f1be512896`)
  - `logs/research_2026_12_25ad_23q/phase_ad_followup32b_ad224q_postfreeze_evaluation0.json` (`127d557c85a7def162b168326c6ac9abd0c09cbd8cbd4d57c648c61cf16ca605`)
- **Liveness & Prior-Freeze Exposure Record:** Earlier `28a` job `task-11503` (`PID 95302`, `08:26:28 wall / ~98.6% single-core CPU`) stalled on `K3_strict_lead_fixed_static at active K=3, reply budget r=8 (UNSAT before r=9)`; snapshot `8794007be274...` was preserved, Clique-Seeded DSATUR cut that case to `52.86 ms` (`0.87 s` total), and Commit 1 (`3fb0aef8`) landed before opening `AD222Q_Replay.zip`. Both `3fb0aef8` and `4ac21adc` were committed and pushed before `AD223Q_Replay.zip` arrived.
- **Governance & Scope Boundaries:** PR #33 remains `OPEN`/unmerged (`autoMergeRequest: null`); Mod-5, `AD2.13-Q`, `AD2.15-Q`, and Question 3 holds intact; `native_axiom_controller_verifier_status: pending` (`../axiom` and `qserve.py` untouched).

## 1. `AD2.23-Q` Clean-Room Comparison & Five Audit Items (`phase_ad_followup31`, `11876.368 ms`)

- **Boundary Instrumentation & Single-Side Stronger-Learner Check (Item 1):** Boundary telemetry verified `9272` clean `(n, directed_edges)` calls and rejected `2` injected metadata/probability violations. Across all `256` historical seeds (`41000..41255`), `paired` recovered `256 / 256` exact codes (`0` interim wrong across `1,024` runs, first-fit rounds `{'4': 94, '5': 43, '6': 9, '7': 26, '8': 47, '9': 37}`, `12` observed + `4` held-back unseen transitions inferred on `256 / 256` seeds). Under the stronger `20,160`-class exhaustive de Bruijn learner, single-side survivor counts are `{'paired': {'1': 256}, 'actual': {'2': 76, '6': 180}, 'rival': {'1': 256}, 'bus': {'0': 256}}`: **`rival` (nominal alternative alone) forces a unique code on `256 / 256` seeds**, **`actual` (challenged pulse alone) leaves `2` (`76` seeds) or `6` (`180` seeds) competing worlds**, and **`bus` (delivered reports alone) is shift-inconsistent (`0` worlds) on `256 / 256` seeds**.
- **4-Level Hierarchy, Verdict vs Witness Ambiguity, & Independent 6-Edge Check (Item 2):** Out of `40,320` binary bijections on seed `41000`, `{'exact_shift_code_bijections': 2, 'ordered_coordinate_equality_partition_bijections': 8, 'fixed_1bit_verdict_preserving_bijections': 48, 'fixed_1bit_verdict_preserving_mod_global_rename': 24, 'fixed_1bit_verdict_preserving_unordered_axis_sets': 6, 'merely_useful_strict_lead_0210_solution_bijections': 1024, 'merely_useful_strict_lead_0210_mod_global_rename': 512}` satisfy each level (`2` exact shift codes ⊂ `8` ordered coordinate-equality codes ⊂ `48` fixed-1-bit verdict-preserving codes [`24` mod global rename, `6` axis sets, verifying the `A/D` `[3, 0]` last-field disagreement] ⊂ `1,024` merely useful `[0, 2, 1, 0]` strict-lead solutions [`512` mod global rename]; witness stream `[912, 192, 4, 2, 2, 2, 2, 2]`). Independent Pareto-antichain minimal-hitting-set B&B (`378` minimal clauses, zero SOS table) confirmed `0` sets of size `<= 5`, `26` of `8,008` sets of size `6`, and `5` inside the `12` seen edges.
- **Equivalence-Query Panel (`288 + 120`), Partial-Connectivity Bias, & Transfer Costs (Items 3 & 4):** Separated full-graph equivalence queries (`{'recovered': 288, 'equiv_queries': 41701, 'positive_edges': 41413, 'available_edges': 65304}`, `0 / 120` controls accepted, including `64 = 2^6 = 4^3 = 8^2`) from counterexample-history transfer (`{'learned_certified': 27, 'hinted_certified': 27, 'random_certified': 0, 'failures': 7671, 'draws': 8031, 'unselected_comparison': {'equal_accepted_history_pairs_recovered_of_27': 23, 'equal_total_sampled_pairs_recovered_of_27': 24, 'unselected_control_requires_quadratic_table_memory': False}}`). Exhaustive `inom{16}{12} = 1,820` enumeration proved uniform 12-edge subsets connect all four `K_{2,2}` fibers on only `4^4 = 256 / 1,820` (`0.140659`, `7.1094x` counterexample selection-bias enrichment), and held-back transitions excluded spurious sub-alphabet fits.
- **Lean 4 Arbitrary-Word-Length Partial-Connectivity Proof (Item 5):** `Overlap.lean` and `OverlapArbitraryLength.lean` compiled with `0` warnings and `0` `sorry` under **Lean `4.19.0` (`-DwarningAsError=true`)** and **Lean `4.33.0-rc2`**, proving `wordJoinLossless`, `uniqueWordOfCompatibleOverlap`, `partialConnected_iff_fiberConnected`, `partialSharedLabel`, `recursiveWordFactorization_arbitraryLength` (under explicit `TowerSoundAndConnected`), and `completeSupportFactorization_arbitraryLength`.

## 2. Pre-Frozen `AD2.24-Q` Active Ambiguity Resolution, Unequal-Depth Factorization, & Impossibility Witnesses (`phase_ad_followup32a/32b`, `66741.071 ms`)

- **Arm 1 (Directed Membership Probes `u ->? v`) & Cold-Start Lower Bound:** Because `20,160 > 2^14`, any binary cold-start probe tree has worst-case height `>= 15` (proving the 6-edge positive teaching set requires an informed teacher). Across `64` shuffled 8-token graphs (`71000..71063`), Arm-1 results are `{'recover_whole_encoding': {'random': {'episodes': 64, 'certified_correct': 64, 'probes_mean': 21.359, 'probes_median': 21.5, 'probes_min_max': [11, 34], 'positive_replies_mean': 5.688, 'negative_replies_mean': 15.672, 'surviving_encodings_at_stop_mean': 1, 'candidate_probes_scored_mean': 21.4, 'wall_ms_mean': 2.07}, 'balanced_split': {'episodes': 64, 'certified_correct': 64, 'probes_mean': 15.141, 'probes_median': 15.0, 'probes_min_max': [12, 18], 'positive_replies_mean': 5.938, 'negative_replies_mean': 9.203, 'surviving_encodings_at_stop_mean': 1, 'candidate_probes_scored_mean': 688.5, 'wall_ms_mean': 101.612}, 'worst_case_active': {'episodes': 64, 'certified_correct': 64, 'probes_mean': 15.141, 'probes_median': 15.0, 'probes_min_max': [12, 18], 'positive_replies_mean': 5.938, 'negative_replies_mean': 9.203, 'surviving_encodings_at_stop_mean': 1, 'candidate_probes_scored_mean': 688.5, 'wall_ms_mean': 99.737}, 'fixed_offline_evidence': {'episodes': 64, 'certified_correct': 64, 'probes_mean': 24.141, 'probes_median': 23.5, 'probes_min_max': [15, 35], 'positive_replies_mean': 5.672, 'negative_replies_mean': 18.469, 'surviving_encodings_at_stop_mean': 1, 'candidate_probes_scored_mean': 24.1, 'wall_ms_mean': 1.696}}, 'answer_single_equality_question': {'random': {'episodes': 64, 'certified_correct': 64, 'probes_mean': 18.406, 'probes_median': 18.0, 'probes_min_max': [3, 39], 'positive_replies_mean': 4.656, 'negative_replies_mean': 13.75, 'surviving_encodings_at_stop_mean': 31.52, 'candidate_probes_scored_mean': 18.4, 'wall_ms_mean': 5.8}, 'balanced_split': {'episodes': 64, 'certified_correct': 64, 'probes_mean': 8.5, 'probes_median': 9.0, 'probes_min_max': [2, 16], 'positive_replies_mean': 2.625, 'negative_replies_mean': 5.875, 'surviving_encodings_at_stop_mean': 330.95, 'candidate_probes_scored_mean': 505.0, 'wall_ms_mean': 310.361}, 'worst_case_active': {'episodes': 64, 'certified_correct': 64, 'probes_mean': 10.703, 'probes_median': 12.0, 'probes_min_max': [6, 15], 'positive_replies_mean': 3.781, 'negative_replies_mean': 6.922, 'surviving_encodings_at_stop_mean': 102.06, 'candidate_probes_scored_mean': 628.8, 'wall_ms_mean': 297.57}, 'fixed_offline_evidence': {'episodes': 64, 'certified_correct': 64, 'probes_mean': 20.594, 'probes_median': 20.0, 'probes_min_max': [4, 34], 'positive_replies_mean': 5.031, 'negative_replies_mean': 15.562, 'surviving_encodings_at_stop_mean': 14.69, 'candidate_probes_scored_mean': 20.6, 'wall_ms_mean': 5.497}}}`.
- **Arm 2 (Feasible Counterexample Requests Only):** Submitting 1-bit candidate partitions where only refuted proposals emit true-history directed edges yielded `{'recover_whole_encoding': {'random': {'episodes': 64, 'certified_correct': 64, 'counterexample_requests_mean': 11.844, 'counterexample_requests_median': 10.0, 'counterexample_requests_min_max': [2, 51], 'refutations_yielding_histories_mean': 11.625, 'certified_no_edge_responses_mean': 0.219, 'positive_edges_discovered_mean': 9.797, 'candidate_questions_scored_mean': 11.8, 'wall_ms_mean': 1.197}, 'balanced_split': {'episodes': 64, 'certified_correct': 64, 'counterexample_requests_mean': 6.156, 'counterexample_requests_median': 6.0, 'counterexample_requests_min_max': [2, 19], 'refutations_yielding_histories_mean': 6.031, 'certified_no_edge_responses_mean': 0.125, 'positive_edges_discovered_mean': 9.641, 'candidate_questions_scored_mean': 767.1, 'wall_ms_mean': 51.904}, 'worst_case_active': {'episodes': 64, 'certified_correct': 64, 'counterexample_requests_mean': 4.672, 'counterexample_requests_median': 5.0, 'counterexample_requests_min_max': [2, 11], 'refutations_yielding_histories_mean': 4.672, 'certified_no_edge_responses_mean': 0, 'positive_edges_discovered_mean': 9.375, 'candidate_questions_scored_mean': 587.3, 'wall_ms_mean': 54.68}, 'fixed_offline_evidence': {'episodes': 64, 'certified_correct': 64, 'counterexample_requests_mean': 27.797, 'counterexample_requests_median': 24.0, 'counterexample_requests_min_max': [5, 97], 'refutations_yielding_histories_mean': 27.656, 'certified_no_edge_responses_mean': 0.141, 'positive_edges_discovered_mean': 9.859, 'candidate_questions_scored_mean': 27.8, 'wall_ms_mean': 1.714}}, 'answer_single_equality_question': {'random': {'episodes': 64, 'certified_correct': 64, 'counterexample_requests_mean': 9.609, 'counterexample_requests_median': 5.0, 'counterexample_requests_min_max': [1, 46], 'refutations_yielding_histories_mean': 9.453, 'certified_no_edge_responses_mean': 0.156, 'positive_edges_discovered_mean': 8.688, 'candidate_questions_scored_mean': 9.6, 'wall_ms_mean': 1.351}, 'balanced_split': {'episodes': 64, 'certified_correct': 64, 'counterexample_requests_mean': 3.875, 'counterexample_requests_median': 4.0, 'counterexample_requests_min_max': [1, 11], 'refutations_yielding_histories_mean': 3.766, 'certified_no_edge_responses_mean': 0.109, 'positive_edges_discovered_mean': 8.078, 'candidate_questions_scored_mean': 488.2, 'wall_ms_mean': 50.462}, 'worst_case_active': {'episodes': 64, 'certified_correct': 64, 'counterexample_requests_mean': 3.797, 'counterexample_requests_median': 4.0, 'counterexample_requests_min_max': [1, 8], 'refutations_yielding_histories_mean': 3.797, 'certified_no_edge_responses_mean': 0, 'positive_edges_discovered_mean': 8.672, 'candidate_questions_scored_mean': 479.1, 'wall_ms_mean': 54.074}, 'fixed_offline_evidence': {'episodes': 64, 'certified_correct': 64, 'counterexample_requests_mean': 24.016, 'counterexample_requests_median': 19.0, 'counterexample_requests_min_max': [3, 97], 'refutations_yielding_histories_mean': 23.891, 'certified_no_edge_responses_mean': 0.125, 'positive_edges_discovered_mean': 8.484, 'candidate_questions_scored_mean': 24.0, 'wall_ms_mean': 1.807}}}`.
- **Multi-Stream Unequal-Depth Histories & Two-World Impossibility Witnesses:** Multi-stream tower + fiber factorization recovered `{'mixed_B2_3_x_B2_2_32tokens_recovered': '24 / 24', 'fresh_B2_4_x_B2_2_64tokens_recovered': '12 / 12', 'fresh_coprime_B3_3_x_B2_2_108tokens_recovered': '12 / 12', 'unstructured_96_controls_false_accepts': 0}` (resolving `AD2.23-Q`'s structured `mixed` `[32, 8, 2, 1]` control while keeping `0 / 96` false accepts on unstructured controls), and verified two-world impossibility certificates across `['U1_global_value_rename_impossibility', 'U2_undirected_time_reversal_impossibility', 'U3_equal_depth_stream_exchange_impossibility', 'U4_unequal_depth_shorter_stream_gauge_shear_impossibility']` (including the newly discovered cross-stream additive shear `(b_0, b_1) <-> (b_0 ^ a_0, b_1 ^ a_1)` in unequal-depth `B(2, 3) x B(2, 2)`!).

<!-- RECEIPT_BOUND_FIELDS_JSON_START
{
  "ad223q_comparison": {
    "boundary_telemetry": {
      "rejected_forbidden_metadata_or_weight_calls": 2,
      "valid_factorizer_calls": 9272
    },
    "followup31_wall_ms": 11876.368,
    "graphs_288_totals": {
      "available_edges": 65304,
      "equiv_queries": 41701,
      "positive_edges": 41413,
      "recovered": 288
    },
    "hierarchy_out_of_40320": {
      "exact_shift_code_bijections": 2,
      "fixed_1bit_verdict_preserving_bijections": 48,
      "fixed_1bit_verdict_preserving_mod_global_rename": 24,
      "fixed_1bit_verdict_preserving_unordered_axis_sets": 6,
      "merely_useful_strict_lead_0210_mod_global_rename": 512,
      "merely_useful_strict_lead_0210_solution_bijections": 1024,
      "ordered_coordinate_equality_partition_bijections": 8
    },
    "independent_6edge_check": {
      "antichain_clauses": 378,
      "size_6_global": 26,
      "size_6_seen12": 5,
      "size_le_5": 0
    },
    "interim_wrong_fits": 0,
    "lean4_overlap": {
      "axioms_used_in_arbitrary_length_partial_connectivity": [
        "propext"
      ],
      "axioms_used_in_complete_support_corollary": [
        "propext",
        "Quot.sound"
      ],
      "axioms_used_in_overlap": [],
      "custom_axioms_or_sorry": 0,
      "overlap_arbitrary_length_lean_path": "scratch/leancheck/OverlapArbitraryLength.lean",
      "overlap_lean_path": "scratch/leancheck/Overlap.lean",
      "scope_boundary": {
        "lean_proved": "Arbitrary-word-length lossless overlap joining, fiberwise partial-connectivity iff component characterization, multi-layer TowerSoundAndConnected inductive coordinate recovery, and unconditional complete-support specialization",
        "outside_lean": "Empirical Python counterexample search, equivalence-query counts, and Axiom native C++ controller verification (../axiom untouched, status: pending)"
      },
      "toolchains_verified": [
        "leanprover/lean4:v4.19.0 (-DwarningAsError=true)",
        "leanprover/lean4:v4.33.0-rc2"
      ]
    },
    "paired_first_fit_rounds": {
      "4": 94,
      "5": 43,
      "6": 9,
      "7": 26,
      "8": 47,
      "9": 37
    },
    "paired_observed_and_held_back_edges": [
      12,
      4,
      256
    ],
    "partial_connectivity_12edge": {
      "historical_counterexample_12_edge_first_fit_rate": 1.0,
      "selection_bias_enrichment_factor": 7.1094,
      "spurious_subalphabet_fit_excluded_by_held_back_evidence": true,
      "uniform_12_edge_subsets_fiber_connected_4_pow_4": 256,
      "uniform_12_edge_subsets_total_C16_12": 1820,
      "uniform_12_edge_success_rate": 0.140659
    },
    "stronger_single_side_survivor_hist": {
      "actual": {
        "2": 76,
        "6": 180
      },
      "bus": {
        "0": 256
      },
      "paired": {
        "1": 256
      },
      "rival": {
        "1": 256
      }
    },
    "transfer_27_summary": {
      "draws": 8031,
      "failures": 7671,
      "hinted_certified": 27,
      "learned_certified": 27,
      "random_certified": 0,
      "unselected_comparison": {
        "equal_accepted_history_pairs_recovered_of_27": 23,
        "equal_total_sampled_pairs_recovered_of_27": 24,
        "unselected_control_requires_quadratic_table_memory": false
      }
    },
    "verdict_vs_witness_stream": [
      912,
      192,
      4,
      2,
      2,
      2,
      2,
      2
    ]
  },
  "ad224q_postfreeze": {
    "arm1_membership_probes": {
      "answer_single_equality_question": {
        "balanced_split": {
          "candidate_probes_scored_mean": 505.0,
          "certified_correct": 64,
          "episodes": 64,
          "negative_replies_mean": 5.875,
          "positive_replies_mean": 2.625,
          "probes_mean": 8.5,
          "probes_median": 9.0,
          "probes_min_max": [
            2,
            16
          ],
          "surviving_encodings_at_stop_mean": 330.95,
          "wall_ms_mean": 310.361
        },
        "fixed_offline_evidence": {
          "candidate_probes_scored_mean": 20.6,
          "certified_correct": 64,
          "episodes": 64,
          "negative_replies_mean": 15.562,
          "positive_replies_mean": 5.031,
          "probes_mean": 20.594,
          "probes_median": 20.0,
          "probes_min_max": [
            4,
            34
          ],
          "surviving_encodings_at_stop_mean": 14.69,
          "wall_ms_mean": 5.497
        },
        "random": {
          "candidate_probes_scored_mean": 18.4,
          "certified_correct": 64,
          "episodes": 64,
          "negative_replies_mean": 13.75,
          "positive_replies_mean": 4.656,
          "probes_mean": 18.406,
          "probes_median": 18.0,
          "probes_min_max": [
            3,
            39
          ],
          "surviving_encodings_at_stop_mean": 31.52,
          "wall_ms_mean": 5.8
        },
        "worst_case_active": {
          "candidate_probes_scored_mean": 628.8,
          "certified_correct": 64,
          "episodes": 64,
          "negative_replies_mean": 6.922,
          "positive_replies_mean": 3.781,
          "probes_mean": 10.703,
          "probes_median": 12.0,
          "probes_min_max": [
            6,
            15
          ],
          "surviving_encodings_at_stop_mean": 102.06,
          "wall_ms_mean": 297.57
        }
      },
      "recover_whole_encoding": {
        "balanced_split": {
          "candidate_probes_scored_mean": 688.5,
          "certified_correct": 64,
          "episodes": 64,
          "negative_replies_mean": 9.203,
          "positive_replies_mean": 5.938,
          "probes_mean": 15.141,
          "probes_median": 15.0,
          "probes_min_max": [
            12,
            18
          ],
          "surviving_encodings_at_stop_mean": 1,
          "wall_ms_mean": 101.612
        },
        "fixed_offline_evidence": {
          "candidate_probes_scored_mean": 24.1,
          "certified_correct": 64,
          "episodes": 64,
          "negative_replies_mean": 18.469,
          "positive_replies_mean": 5.672,
          "probes_mean": 24.141,
          "probes_median": 23.5,
          "probes_min_max": [
            15,
            35
          ],
          "surviving_encodings_at_stop_mean": 1,
          "wall_ms_mean": 1.696
        },
        "random": {
          "candidate_probes_scored_mean": 21.4,
          "certified_correct": 64,
          "episodes": 64,
          "negative_replies_mean": 15.672,
          "positive_replies_mean": 5.688,
          "probes_mean": 21.359,
          "probes_median": 21.5,
          "probes_min_max": [
            11,
            34
          ],
          "surviving_encodings_at_stop_mean": 1,
          "wall_ms_mean": 2.07
        },
        "worst_case_active": {
          "candidate_probes_scored_mean": 688.5,
          "certified_correct": 64,
          "episodes": 64,
          "negative_replies_mean": 9.203,
          "positive_replies_mean": 5.938,
          "probes_mean": 15.141,
          "probes_median": 15.0,
          "probes_min_max": [
            12,
            18
          ],
          "surviving_encodings_at_stop_mean": 1,
          "wall_ms_mean": 99.737
        }
      }
    },
    "arm2_counterexample_requests": {
      "answer_single_equality_question": {
        "balanced_split": {
          "candidate_questions_scored_mean": 488.2,
          "certified_correct": 64,
          "certified_no_edge_responses_mean": 0.109,
          "counterexample_requests_mean": 3.875,
          "counterexample_requests_median": 4.0,
          "counterexample_requests_min_max": [
            1,
            11
          ],
          "episodes": 64,
          "positive_edges_discovered_mean": 8.078,
          "refutations_yielding_histories_mean": 3.766,
          "wall_ms_mean": 50.462
        },
        "fixed_offline_evidence": {
          "candidate_questions_scored_mean": 24.0,
          "certified_correct": 64,
          "certified_no_edge_responses_mean": 0.125,
          "counterexample_requests_mean": 24.016,
          "counterexample_requests_median": 19.0,
          "counterexample_requests_min_max": [
            3,
            97
          ],
          "episodes": 64,
          "positive_edges_discovered_mean": 8.484,
          "refutations_yielding_histories_mean": 23.891,
          "wall_ms_mean": 1.807
        },
        "random": {
          "candidate_questions_scored_mean": 9.6,
          "certified_correct": 64,
          "certified_no_edge_responses_mean": 0.156,
          "counterexample_requests_mean": 9.609,
          "counterexample_requests_median": 5.0,
          "counterexample_requests_min_max": [
            1,
            46
          ],
          "episodes": 64,
          "positive_edges_discovered_mean": 8.688,
          "refutations_yielding_histories_mean": 9.453,
          "wall_ms_mean": 1.351
        },
        "worst_case_active": {
          "candidate_questions_scored_mean": 479.1,
          "certified_correct": 64,
          "certified_no_edge_responses_mean": 0,
          "counterexample_requests_mean": 3.797,
          "counterexample_requests_median": 4.0,
          "counterexample_requests_min_max": [
            1,
            8
          ],
          "episodes": 64,
          "positive_edges_discovered_mean": 8.672,
          "refutations_yielding_histories_mean": 3.797,
          "wall_ms_mean": 54.074
        }
      },
      "recover_whole_encoding": {
        "balanced_split": {
          "candidate_questions_scored_mean": 767.1,
          "certified_correct": 64,
          "certified_no_edge_responses_mean": 0.125,
          "counterexample_requests_mean": 6.156,
          "counterexample_requests_median": 6.0,
          "counterexample_requests_min_max": [
            2,
            19
          ],
          "episodes": 64,
          "positive_edges_discovered_mean": 9.641,
          "refutations_yielding_histories_mean": 6.031,
          "wall_ms_mean": 51.904
        },
        "fixed_offline_evidence": {
          "candidate_questions_scored_mean": 27.8,
          "certified_correct": 64,
          "certified_no_edge_responses_mean": 0.141,
          "counterexample_requests_mean": 27.797,
          "counterexample_requests_median": 24.0,
          "counterexample_requests_min_max": [
            5,
            97
          ],
          "episodes": 64,
          "positive_edges_discovered_mean": 9.859,
          "refutations_yielding_histories_mean": 27.656,
          "wall_ms_mean": 1.714
        },
        "random": {
          "candidate_questions_scored_mean": 11.8,
          "certified_correct": 64,
          "certified_no_edge_responses_mean": 0.219,
          "counterexample_requests_mean": 11.844,
          "counterexample_requests_median": 10.0,
          "counterexample_requests_min_max": [
            2,
            51
          ],
          "episodes": 64,
          "positive_edges_discovered_mean": 9.797,
          "refutations_yielding_histories_mean": 11.625,
          "wall_ms_mean": 1.197
        },
        "worst_case_active": {
          "candidate_questions_scored_mean": 587.3,
          "certified_correct": 64,
          "certified_no_edge_responses_mean": 0,
          "counterexample_requests_mean": 4.672,
          "counterexample_requests_median": 5.0,
          "counterexample_requests_min_max": [
            2,
            11
          ],
          "episodes": 64,
          "positive_edges_discovered_mean": 9.375,
          "refutations_yielding_histories_mean": 4.672,
          "wall_ms_mean": 54.68
        }
      }
    },
    "cold_start_worst_case_lower_bound": 15,
    "followup32b_wall_ms": 66741.071,
    "impossibility_witness_ids": [
      "U1_global_value_rename_impossibility",
      "U2_undirected_time_reversal_impossibility",
      "U3_equal_depth_stream_exchange_impossibility",
      "U4_unequal_depth_shorter_stream_gauge_shear_impossibility"
    ],
    "solver_bundle_sha256": "07ba566d0b2a3e4b1aafe605873edcaf7b61465658755faf473b375b88986a02",
    "unequal_depth_recovery": {
      "fresh_B2_4_x_B2_2_64tokens_recovered": "12 / 12",
      "fresh_coprime_B3_3_x_B2_2_108tokens_recovered": "12 / 12",
      "mixed_B2_3_x_B2_2_32tokens_recovered": "24 / 24",
      "unstructured_96_controls_false_accepts": 0
    }
  },
  "commit1_ad224q_freeze_sha": "9bf9ee98f212bce1d11f27a9237d02bef02753e1",
  "liveness_and_exposure_provenance": {
    "ad222q_replay_opened_before_3fb0aef8": false,
    "ad223q_replay_opened_before_4ac21adc": false,
    "followup28a_liveness_diagnosis": {
      "completed_before_stall": [
        "reconcile_26a_26b (7 pure counterexample rounds [0,1,2,6,9,22,41,105])",
        "all 256 binary shuffles 41000..41255 (seed 41000: 8 refutations + 3 certified = 11 calls)",
        "K=2 all 4 r-minima (2/2 deadline, 4/3 strict lead) + K=3 deadline (3/2)"
      ],
      "elapsed_wall_and_cpu_at_inspection": "08:26:28 wall / ~98.6% single-core CPU",
      "k3_strict_lead_fixed_static_repaired_ms": 52.86,
      "preserved_stalled_source_sha256": "8794007be274579396294a7f46dac4a97a7462c634f654e47c26fa5d42185fb0",
      "repair_and_resumed_wall_s": 0.87,
      "slowest_stalled_case": "K3_strict_lead_fixed_static at active K=3, reply budget r=8 (UNSAT before r=9)",
      "stalled_pid": 95302,
      "stalled_task_id": "task-11503"
    },
    "prior_28a_29a_commit1_sha": "3fb0aef871d690aa1d1e0b82b79da5921cc0f113",
    "prior_28b_29b_commit2_sha": "4ac21adcfb856c04bbfcc7d1c1907454322f9229"
  },
  "parent_reviewed_sha": "4ac21adcfb856c04bbfcc7d1c1907454322f9229",
  "receipt_shas": {
    "31": "03cbf86cfb91588a97d23186a6d8ba7eca6bca573b60547864e5a7f1be512896",
    "32a": "fa9be742801cf5950da5d5f6d88d5e37c8a4e524f160da2cc711f9b049b8c6aa",
    "32b": "127d557c85a7def162b168326c6ac9abd0c09cbd8cbd4d57c648c61cf16ca605"
  }
}
RECEIPT_BOUND_FIELDS_JSON_END -->
