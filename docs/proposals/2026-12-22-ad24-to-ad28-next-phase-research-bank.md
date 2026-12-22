# Banked Research Investigations `AD2.4–AD2.8` (Next Research Phase — Unarmed)

- **Date Banked:** 2026-12-22
- **Status:** `BANKED_UNARMED_FOR_NEXT_PHASE` (no external publication; PR #33 and Mod-5 computational census promotion hold remain unchanged; raw private model archives kept strictly outside Git)
- **Provenance:** Synthesized from the independent `AD2.1` (program rediscovery & WHT zero-mode subspace), `AD2.2` (score-only readout selector & projector ablations), and `AD2.3` (deductive forcing, $2^{33}/2^{55}$ competing Latin completions, 15% neural floor, and `ad63a20a` source audit) research packet and Carbon's `AD2.3` follow-up verification (`phase_ad_followup1_bias_and_locus_repairs.py`, `phase_ad_followup2_exposed_repro_and_blind_transfer.py`).

---

## `AD2.4` — Formal Verification of Partial Orthogonal Projectors, Per-Axis Shrinkage, and Disagreement Fallbacks

- **Motivation:** In `AD2.2` (`80` initial + `56` follow-up Adam models) and Carbon's fresh `36`-model blind transfer panel, most gain of SVD singular-direction toggling is matched by within-axis random mode deletion (`79.01%` vs `77.45%` on `extra/`) or simpler normalized top-2 confidence (`83.97%` vs `82.21%`), while continuous shrinkage $I + (1-\alpha)(R+C) + (1-\alpha)^2 G$ is non-idempotent for $0 < \alpha < 1$, and high-confidence anchors can mislead the proxy on distance-like tasks (`96/108 -> 84/108`).
- **Pre-Registrable Next-Phase Plan:**
  1. Certify symmetry, rank-1 mode orthogonality, fixed-mask projector idempotence ($Q^2 = Q$), and strict score margins inside `llmopt.verifier_boundary` / Axiom / Lean 4 independently of empirical accuracy.
  2. Compare closed-form anisotropic per-axis shrinkage $(\alpha_r, \alpha_c, \alpha_g)$ against true orthogonal group projectors `(G, R, C)` with an explicit abstention/fallback gate whenever line-collision proxy loss and normalized margin confidence disagree.

## `AD2.5` — General Latin Isotopy $(\pi_1, \pi_2, \sigma)$ & Quadrangle (Reidemeister / Thomsen) Deduction vs $2^k$ Switch Ambiguity

- **Motivation:** `AD2.3`'s `200/200` `15%`-budget adaptive completion relies on a shared input/output symbol vocabulary ($Y_{i,j} = \sigma^{-1}((\sigma(i) + \sigma(j)) \bmod n)$) so $(a \star b) \star c = a \star (b \star c)$ is directly queryable. Under independent row, column, and output relabelings $Y_{i,j} = \sigma((\pi_1(i) + \pi_2(j)) \bmod n)$, direct associativity is undefined because outputs do not index inputs, whereas the **Reidemeister / Thomsen quadrangle condition** ($Y_{a_1, b_2} = Y_{a_2, b_1} \land Y_{a_1, b_3} = Y_{a_3, b_1} \land Y_{a_2, b_3} = Y_{a_3, b_2} \implies$ forced fourth corners) is isotopy-invariant!
- **Pre-Registrable Next-Phase Plan:**
  1. Implement an isotopy-invariant quadrangle + intercalate-exclusion deductive solver and two-witness SAT/backtracking ambiguity finder.
  2. Characterize exact $2^k$ intercalate switch lower bounds across composite vs prime orders under general isotopy without shared input/output vocabularies.

## `AD2.6` — Safe Hybrid Verified-Deduction + Neural Low-Data Loop at the `15%` Acquisition Cliff

- **Motivation:** At a `15%` unordered query budget (`45/300` at $n=24$, `74/496` at $n=31$), clean `B = 0` double-centered neural training reaches only `5.57%–13.56%` (`hubs` beating `balanced` `13.56%` vs `7.53%` at $n=24$ and `8.81%` vs `2.56%` at $n=31$), before jumping to `95.21%–98.84%` at `40%`. Meanwhile, deductive closure solves `100%` under a *true* associative promise yet produces **confidently wrong completions on `100/100` switched non-associative tables** if associativity is falsely assumed.
- **Pre-Registrable Next-Phase Plan:**
  1. Design a two-tier acquisition loop where active queries simultaneously test structural axioms (intercalate / quadrangle falsification probes) and build high-degree operand hubs for centered neural learning.
  2. Enforce the **Zero-Unverified-Label Fence**: conditional deductions may populate the output table *only* under an externally certified promise or verified unique version-space witness, and are **never** silently injected as neural training targets on unverified tasks.

## `AD2.7` — Rectangular & Pretrained Transformer Attention / Bilinear Readout Marginal De-Biasing

- **Motivation:** `AD2.1` showed square `count0`-twice centering fails on $n \ne m$ rectangular domains while axis-aware $(n, m)$ centering restores exact cancellation, and `AD2.3` showed omitting redundant class bias $B$ during centered training improves clean 40% recovery (`87.30% -> 92.08%` at $n=24$, `97.69% -> 98.61%` at $n=31$). In multi-layer Transformers, unigram frequency and single-position additive logits similarly mask low-rank bilinear QK/OV relational terms on rare token pairs.
- **Pre-Registrable Next-Phase Plan:**
  1. Test score-only anisotropic main-effect attenuation on rectangular two-argument tables and frozen pretrained Transformer induction/arithmetic heads (`Qwen2.5-0.5B` read-only evaluation, `qserve.py` untouched).
  2. Measure when main-effect removal unmasks OOD relational composition vs when unigram priors carry essential signal (charging calibration cost and preserving negative results).

## `AD2.8` — Walsh–Hadamard / Orthogonal Zero-Mode Subspace Projection & Compiled Hardware Kernels

- **Motivation:** `AD2.1` established that on $n = 2^k$, applying a normalized Walsh–Hadamard transform on both operand axes and zeroing index-0 row/column modes equals exact double centering (`0` winner differences across `6,144` Mod-32 cells, `< 8.6e-11` float64 error), with `77.62%` surviving contrast energy on Adam vs `0.00436%` (`4.59%` after cell-mean removal) on `AC6.2` evolved models.
- **Pre-Registrable Next-Phase Plan:**
  1. Unify `AD3`'s $O(d n \log n)$ suffix-sum hidden-mean compiler with `WHT` / block-orthogonal zero-mode projection for power-of-two and composite vocabularies.
  2. Benchmark fused Apple Metal threadgroup zero-mode centering + projection against dense table evaluation with outward ULP tie guards and full loaded-byte accounting.
