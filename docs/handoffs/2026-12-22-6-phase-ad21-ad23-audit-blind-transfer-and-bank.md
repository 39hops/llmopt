# Handoff 2026-12-22-6 — `AD2.1–AD2.3` Ingest, `AD2`/`AD5` Audit Repairs, Frozen Blind Transfer, and `AD2.4–AD2.8` Research Bank

- **Date:** 2026-12-22
- **Review Branch:** `feat/phase-ad-hidden-interactions-and-audit`
- **Prior Pushed Checkpoints Preserved:** `eef266ac` (`Phase AC`), `296c3cc8` (`AD0–AD3`), `ad63a20a` (`AD0–AD9`)
- **Governance & Privacy Boundaries:** PR #33 (`3678f11e`) remains OPEN, unmerged, auto-merge OFF; Mod-5 computational census promotion hold remains active; historical `AD2` and `AD4/AD5` receipts (`phase_ad2_interaction_study0.json`, `phase_ad4_ad5_compression_and_optimizer_mechanism0.json`), `docs/receipts.lock.json`, `llmopt/lab/qserve.py`, and sibling `../axiom` remain untouched; all `896` private `.npz`/`.zip` files from `AD21_AD23_Carbon.zip` (`SHA-256 = 5ac43de5...`) stay strictly outside Git history.

---

## 1. `AD2` Class-Bias Mismatch & `AD5` Original-Mod-31 Locus Overturn (`phase_ad_followup1_bias_and_locus_repairs.py`)

1. **`AD2` Class-Bias Training/Eval Mismatch Superseded:**
   - Verified $D(H W^\top + B) = D(H) W^\top \ne D(H) W^\top + B$ (`max_err < 1e-15`) and nonzero partial-mask `gB = G_tr.sum(axis=0)` (`max_norm = 0.092`), plus a concrete single-cell non-cyclic spike ($D(e_{2,5}) = 36/49 \ne 0$) showing double centering removes additive shortcuts without algebraically forcing a cyclic algorithm.
   - Separated all 3 bias arms at `40%` unordered pairs (`3` paired seeds, `900` steps):
     - **`n = 24`:** `train_with_B_drop_at_eval = 87.300%` | `train_and_keep_B = 84.123%` (`4` test predictions changed) | **`omit_B_throughout_clean = 92.081%`**.
     - **`n = 31`:** `train_with_B_drop_at_eval = 97.685%` | `train_and_keep_B = 97.685%` (`2` test predictions changed) | **`omit_B_throughout_clean = 98.611%`**.
   - Added independent `dev` weight-decay tuning on the `70%` `15`-split panel ($n \in \{19, 20, 24, 29, 35\} \times 3$ splits): **`omit_B_throughout_indep_dev_tuned` reached `100.0%` (`1.0000`) across all `15/15` splits** vs `62.47%` raw.
2. **`AD5` Support & Causal Locus Mechanism Corrected across All `8` Original Mod-31 Groups (`7` Unique Masks, `144` Models):**
   - **Support histogram:** Across `2,889` test model-cell records, the true target is always absent from `row ∪ col` (`0` in `row ∩ col`, `2,830/2,889` raw winners in `row ∩ col`), and is the **unique** locally absent class (`|miss| == 1`) in **`624 / 2,889` (`21.60%`)** records (`[8, 18, 27]` at `(1, 7)` on split `4261`); `995/2,889` (`34.44%`) centered hits measure readout accuracy, not total cyclic information.
   - **Positive-step provenance:** Separated `AC6.2`'s `71.61%` synthetic i.i.d. Gaussian rate from actual neural gradient positive-step rates (`61.549%` Mod-31, `62.827%` Mod-23, `62.207%` Mod-29).
   - **Causal locus overturn (`24` models / `2,889` test cells per arm, `< 1.46e-11` score parity vs `8/8` saved `*evo*.npz` archives):**
     - `all_evolved`: **`0 / 2,889` (`0.00%`) raw** | `995 / 2,889` (`34.44%`) centered (`71.73%` train retained)
     - **`locus_embedding_only` (`FrozenStep` on `U, V`; Adam on `W, B`):** **`0 / 2,889` (`0.00%`) raw** (`2,804` in `row ∩ col`) | **`310 / 2,889` (`10.73%`) centered** (`31.58%` train retained)
     - **`locus_head_only` (`FrozenStep` on `W`; Adam on `U, V, B`):** **`2,210 / 2,889` (`76.50%`) raw** | **`2,888 / 2,889` (`99.97%`) centered** (`100.0%` train retained)
     - **`locus_bias_only` (`FrozenStep` on `B`; Adam on `U, V, W`):** **`2,545 / 2,889` (`88.09%`) raw** | **`2,889 / 2,889` (`100.0%`) centered**
     - **`locus_head_plus_bias_only` (`FrozenStep` on `W, B`; Adam on `U, V`):** **`2,220 / 2,889` (`76.84%`) raw** | **`2,885 / 2,889` (`99.86%`) centered**
     - `all_adam`: `2,526 / 2,889` (`87.44%`) raw | `2,889 / 2,889` (`100.0%`) centered
     - **Mechanism:** The Mod-31 failure is **embedding-driven, not readout-driven**: `63.16%` upward drift on `U, V` pushes $U_a + V_b$ out of the ReLU kink regime into nearly linear/additive $U_a + V_b$, collapsing bilinear interaction energy and forcing even an Adam readout head onto familiar row/column marginals!

---

## 2. Exposed `AD2.1–AD2.3` Reproduction & Frozen Blind Transfer (`phase_ad_followup2_exposed_repro_and_blind_transfer.py`)

- **Exposed Reproduction (`EXPOSED_RESEARCH_PACKET_AD21_AD22_AD23`):** Reproduced square vs rectangular `12x20` linear centering (`305.9` `count0`-twice error vs `2.27e-13` axis-aware), WHT-32 zero-mode suppression (`1.42e-14`, `0` winner diffs), fixed-projector idempotence (`2.22e-16`) vs non-idempotent scalar shrinkage (`0.320`), all 4 `AD2.3` trace benchmarks (`copy 114/114`, `add 81 -> 111/111`, `less 104/114`, `distance 96 -> 84/108` proxy failure), `80`-model `AD2.2` summary (`63.72% -> 82.21%` auto vs `83.97%` confidence), `200/200` `15%`-budget associative skip completions (`34` & `45.5` median queries), and `100/100` size-24 competing symmetric non-associative Latin tables (`78` `{i, i+12}` switches $\implies \ge 2^{33}$ completions; `55` untouched on 2-row `45`-query forced `(0,2)=2,(1,3)=4` $\implies \ge 2^{55}$ completions).
- **Frozen Blind Transfer (`protocol_sha256 = af24244d...` locked prior to scoring):**
  - **Track A (`36` fresh models across `9` new families incl. `Z3xZ6_18`, `AltA4_12`, `RectMod18_18x24`, `RowGatedMix_26`, `SwitchedLatin_28`):** `raw = 75.40%`, `full_centering = 79.22%` (`24W/0T/12L`), `ad22_auto = 90.79%` (`20W/6T/10L`), `true_projector = 91.02%`, **`matched_within_axis_random_deletion = 91.72%`** (confirming axis-level mass beats fine singular-mode selection!), **`anisotropic_per_axis_shrinkage = 91.61%`** (`22W/11T/3L`), **`scalar_isotropic_shrinkage = 92.06%`** (`20W/15T/1L`), **`normalized_confidence_baseline = 89.43%` (`28W / 8T / 0L` — zero losses!)**, and `consensus_disagreement_fallback = 89.06%` (halving `ad22_auto` losses `10 -> 5`).
  - **Track B (`6` fresh families × `4` acquisition policies × `30` trials at `15%` budget, `0` unverified deductions used as training labels):** `Relabeled_Z35` completed `30/30` at `51.3` queries (`8.2%` of pairs, `active_disagreement` `2.68x` faster than `skip` vs `9/30` `fixed`); `HiddenSwitched_Latin28` constructed `30/30` explicit two-witness competing tables under weak symmetric-Latin promise; `OutOfFamily_MaxTable20` caught `30/30` Latin collisions in `4.2` queries; and on `HiddenSwitched_Latin20` under an *audited guessed* associativity promise, `1..3/30` trials evaded `3` post-closure audit probes—confirming finite spot-checks cannot certify an unverified global promise.
- **Banked `AD2.4–AD2.8` Next-Phase Program:** Documented unarmed in `docs/proposals/2026-12-22-ad24-to-ad28-next-phase-research-bank.md` and `docs/RIFF-LEDGER.md`.
