# Handoff 2026-12-21-5 — Phase AA Full Comparison & Research Program (`AA0–AA13`)

## Status & Branch Lineage
- **Review Branch:** `feat/phase-aa-small-computation-and-conditional-memory` (pushed for independent source review; descends cleanly from preserved pre-comparison freeze commits `2ae0c4f909eeb2bbfc11d1ba92c2e28389980c90` and `7bafff1d103c82f4fc502795ea56b38ec3f33d88`).
- **Preserved Immutable Targets:**
  - `feat/phase-aa-precomparison-independent-pass`: untouched at `7bafff1d103c82f4fc502795ea56b38ec3f33d88`, all `13/13` native `.npz` archives read-only (`verify_assets.py` `13/13` passed, `0` issues), original `M_07` (`partial_FN=1`) and `M_08` (`unstable_test=true`) misses intact in `logs/research_2026_12_21aa/phase_aa1_posttest_evaluation0.json`.
  - Phase Z branches untouched: `978acc27536213255222d761e5c44b49f962d443` and `541c4429c8c6ea2ecfdf042307771c7790f31966`.
  - PR #33 untouched: `OPEN`, unmerged, `autoMergeRequest: null`, `headRefOid: 3678f11ea216ef7a39fbd7f371ee83553238cde3`.
  - Serving (`llmopt/lab/`, `qserve.py`) untouched (`0` diff); sibling `../axiom` clean at `69c6c0babffb`; Mod-5 `2 <= d_min(5) <= 3` stays `ON_HOLD_PENDING_EXTERNAL_REVIEW`; `production_promotion = false`.

## Direct Answer to the Primary Question
> *"After matching the available input and even a one-lag matrix baseline, did the discovered rule preserve useful information that a cheaper representation would have lost?"*

1. **On unconstrained dissipative character/prose RNNs (`AA1`, `AA2`, `AA3`): NO.** Every freely trained 48-unit recurrent weight matrix (`10/10` in `aa_replay.zip`) has a degree-48 characteristic polynomial certified **irreducible over $\mathbb{Q}$** via bit-level IEEE-754 dyadic extraction + integer Faddeev–LeVerrier + finite-field Frobenius rank (`rank(F)=48, rank(F-I)=47`, onset dated to **training step 1**), ruling out any exact lower-degree rational linear invariant subspace. Because dissipative states forget initial prefixes within `~25–45` shared tokens, a cheap 1-lag matrix baseline (`VAR(1)` + per-token offset table) matches or beats higher-order scalar recurrences (`AR(3)`, `FIR(8)`, `EMA`, unguarded degree-2).
2. **Where a discovered rule DOES preserve decisive information lost by cheaper baselines:**
   - **Action-closed algebraic/quotient subspaces (`M_01/M_02/M_05`, `EP02/EP09`):** exact `0.0` KL at `0.52%–1.09%` FLOPs (`x mod 4` closes at `4` states on `N=64` ring, whereas `x mod 5` or `1[x >= 29]` blows up to `64` states).
   - **Conditional omitted-state gates (`M_07`, `E_00/E_02`, `EP03`):** warning *at* the trigger token fails if omitted history was discarded earlier; blind unsupervised omitted-state spread ranking + predictive `10`D gate-Krylov retention *before* trigger arrival cuts teacher KL **`11x–36x`** at **`~0.12x–0.14x` FLOPs** while cleanly distinguishing memoryless large-offset jumps (`E_01`, `0.025x` FLOPs). Confirmed **`6/6`** on untouched blinded controls (`E_00..E_05`) in `python -I` under pre-frozen proposer `6eda2c75...`.
   - **Conserved slot-equivalent input regimes (`M_08`, `54`-cell factorial, `E_03`, `EP04`):** unguarded quadratic rules blow up out-of-phase (`5/6` factorial phase-0 failures); pairing with blind slot-equivalent bipartite parity + validation-stability switching to a fully charged fallback eliminates all blowups (`5/6 -> 0/6`, `0` false locks on independent flags).

## Headline Scientific Results (`AA0–AA13`)
- **`AA0`:** `13/13` native `.npz` verified (`4/4` mutations rejected), `828` single-coeff trials independently re-verified (`aa_audit_replay/mutate.py` corruptions rejected), weights-only intertwining certifier (`3/3` exact, `9/9` non-exact & `6/6` corruptions rejected; `M_01` step-1 tie `1.0` tie-aware), honest `1.066x` `R=16` both-path refresh pricing, `3/3` retained Phase Z `.safetensors` 3-way binds.
- **`AA1 + AA2`:** `106/106` `aa_replay.zip` SHA256s, Python `3.12.4` vs `3.12.16` stdlib delta recorded (`94` exact, `69` differing, `1` Linux-only missing), `55/55` runs & live forwards, `10/10` Frobenius irreducibility certs (`0` SymPy), 4-representation complexity-charged joint law search (`0.0` orthogonal-conjugation diff, Cayley–Hamilton naive projection trap exposed), step-1 irreducibility onset.
- **`AA4 + AA5`:** `9/9` analytic Jury cubic stability predictions (`[-0.4578, 0.4166]`), `17–19`-step hysteresis recovery, localized 3-unit companion/cubic activation (`45` untouched units bit-identical), 4 outward-interval depressed-cubic regimes, `11` structured memory-bank arms (`[87.5%, 90.23%, 100.0%]` delays `64/16/3`).
- **`AA6 + AA7`:** Exact reduced rational generating functions across all `14` residual `6v<=8` pairs (`0` discrepancies through `t=40` and `t in {25,50,100}` repeated squaring); Padovan $1 - z^2 - z^3$ on Pairs `6` & `8` explains `14/14` separation at `t=1` vs `13/14` zero coincidence at `t=2` (Pair `13` cyclotomic $1 + z + z^2$ zeros at `t=3`; Pair `12` negative recurrence $1 - z^2 - z^3 + z^5$); noisy Bayesian stopping `100%` at cost `69.29` vs `308.50`/`518.0`.
- **`AA8 + AA9`:** Depth vs token-time separation (`AR(1) R^2 = -0.0957`, `layer_varying_linear_r32` `89.63%` vs `shared_across_depth` `68.35%`), honest `Qwen2.5-0.5B` 3-layer skip wall-time loss once KV patch + repair are charged, `0/300` full-vocab dual-norm false certs vs `61/300` shortlist-16, `Z10` `N=64` non-divisor quotient blow-up `4 -> 64`.
- **`AA10`:** `10` paired seeds (`101..110`, randomized arm order, `nominal` thermal state): `W12_k9_Metal_Transpose` (`976,765 B`) `6.52731 +- 0.07481` wins `10/10` seeds over `Fixed` (`6.63403`), `Paley12` (`6.71346`), `W12_11` (`6.76721`), `LowRank_r2` (`7.12882`), `Dense_FP16` (`29.21 MB`, `7.06531`), and `Dense_INT4g64` (`8.87 MB`, `7.07560`, all $p_{\text{sign,Holm}} = 0.01367$), tying `1.45x`-larger `Haar_Orth12` (`6.53716`); crosses `Dense_INT4g64` decode speed at `d=1024` (`0.563` vs `0.626 ms`) and `d=1536` (`0.608` vs `0.722 ms`, `>10.48M` stream tokens); **exhaustive $3^{16}$ Goethals–Seidel search constructively discovered verified ternary $W(16, 13)$ matrices in BOTH 4-circulant and 4-negacyclic families**.
- **`AA11`:** Resolved **`11/14`** `Z15` `T=16,000` Mandelbrot survivors (`10` period-`29..214` hyperbolic bulbs via Taylor–Banach contraction + Fatou, **`1` exact step-`20,511` `1,200-dps` interval escape** vs float64 `24,968`, `3` `NO_ESCAPE_THROUGH_HORIZON_64000`); 3D NS `SO(3)` (`2.74e-16`) & parabolic scaling (`9.04e-16`) verified (`singularity_or_global_regularity_claimed = false`).
- **`AA12 + AA13`:** Live Lean 4 `PAA_CERT_1..8` -> **`300/300` cumulative propositions**, C++23 `-O2 -fsanitize=address,undefined` bound to `trained_11` (`p=911`), **`14/14` negative mutations rejected**, and frozen `AA13` meta-controller **`0` silent misses** (vs `6` unguarded) at **`-48.9%` total cost** (`103,629.869` vs `202,663.808`, all `6` action families exercised).

## Tracked Receipts (`logs/research_2026_12_21aa/`, all `"scipy_imported": false`)
- `phase_aa0_evidence_chain_repair0.json`
- `phase_aa1_aa2_pilot_and_joint_laws0.json`
- `phase_aa3_conditional_memory_and_switching0.json`
- `phase_aa4_aa5_causal_c_and_memory_banks0.json`
- `phase_aa6_aa7_fourteen_timing_and_pricing0.json`
- `phase_aa8_aa9_neural_transfer_and_quotients0.json`
- `phase_aa10_metal_10seed_confirmation0.json`
- `phase_aa11_geometry_and_precision0.json`
- `phase_aa12_executable_lean_axiom0.json`
- `phase_aa13_sealed_joint_challenge0.json`
