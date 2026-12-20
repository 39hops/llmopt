# FINDINGS — the curated research results

This is the external-reader layer over [`RESULTS.md`](RESULTS.md). Each bullet
is one measured claim with one [`GLOSSARY.md`](../GLOSSARY.md#evidence-maturity)
maturity tag. Retractions/nulls remain visible. Scope omission never broadens a claim.

## The derivation engine

- [SINGLE-SEED] [REGIME-SCOPED: calculus search] At n=1 held-out battery, the
  string-seeded, oracle-verified engine reached 360/360; this closes that
  benchmark, not calculus in general. ([360/360 — THE BENCHMARK IS
  SOLVED](RESULTS.md#L99 "id:undated-360-360-the-benchmark-is-solved").)
- [REPLICATED] [REGIME-SCOPED: calculus search] At fixed wall time, cheaper
  verified nodes repeatedly converted into more solves across n=15 matched
  cells per budget; the routed engine then strictly dominated both pure arms.
  ([The racing arc](RESULTS.md#L74 "id:undated-the-racing-arc-all-same-held"); [The router: strict dominance,
  adopted](RESULTS.md#L910 "id:undated-the-router-strict-dominance-adopted-verified").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] At n=1 fixed battery, the
  bigram supplied move grammar; model confidence was distinct and width partly
  substituted for it. ([The component taxonomy](RESULTS.md#L234 "id:undated-the-component-taxonomy-what-actually-carries").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] Expert-iteration
  arms from mature and tabula-rasa starts both reached their operator-closure
  ceiling in one round; adding operators, rather than more self-teaching,
  moved that ceiling. ([The limit-of-self-teaching answer](RESULTS.md#L256 "id:undated-the-limit-of-self-teaching-answer").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] A causal prune arm
  using Liouville's non-elementarity certificate removed dead branches with
  zero observed false positives inside the engine's operator closure.
  ([The magic estimator](RESULTS.md#L531 "id:2026-07-09-the-magic-estimator-2026-07-09").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] In the causal autopsy
  ladder, the linear-basis arm subsumed earlier rules and moved the L4 ceiling.
  ([The autopsy ladder](RESULTS.md#L151 "id:undated-the-autopsy-ladder-failure-census-operator").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] At n=1 recorded policy ladder,
  DAgger recovered diagnosed L5 misses but stayed below its Markov teacher and
  lost the wall-time win, so Markov kept production at that rung. ([Syndrome
  policy v2 + DAgger round 2](RESULTS.md#L852 "id:2026-07-10-syndrome-policy-v2-dagger-round-2").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] At n=1 battery, the hybrid
  engine beat its SymPy subcontractor through the measured upper levels while
  retaining SymPy as judge; this is a battery result, not a general CAS rank.
  ([The L6 evening](RESULTS.md#L1005 "id:2026-07-11-the-l6-evening-engine-36-59"); [L5 CLOSED at 100%; L7
  56/60](RESULTS.md#L1036 "id:2026-07-11-l5-closed-at-100-l7-56").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] At n=1 held-out battery, four
  days of measure-everything iteration moved the full stack from 265/360 to
  360/360, with every step a named, measured component (search wisdom,
  autopsy-derived operators, a 1835-era pruning theorem); the same
  methodology speed-ran a second domain (T-count minimization) to an honest
  greedy-wins null in one day. ([The one-paragraph
  version](RESULTS.md#L55 "id:undated-the-one-paragraph-version").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] At n=1 held-out battery, the
  full stack (best-first frontier, NNUE eval, Markov ranking, entropy-gated
  0.5B confidence, Liouville pruning) reached 356/360, with the sole holdout
  budget-invariant across four budgets — a capability miss, not a search
  miss. ([THE RECORD: 356/360](RESULTS.md#L114 "id:undated-the-record-356-360-98-9").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] Racing the dict
  ranker against LLM-gated confidence on the same 24 cells isolated the
  confidence premium at +15 solves on top of identical ranking and rules
  (349 v 334), the largest confidence premium measured, and confirmed at
  n=30 (694/720). ([The hybrid record](RESULTS.md#L127 "id:undated-the-hybrid-record-349-360-96").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] The failure-census
  autopsy ladder (dump every failure, classify, implement the top family,
  repeat) moved L3/L4 solve rate rung by rung from a fixed baseline, the
  same industrialized-reading method that had earlier produced the euler and
  i_apart movers by hand. ([The autopsy ladder](RESULTS.md#L127 "id:undated-the-hybrid-record-349-360-96").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] An asynchronous
  best-first frontier strictly beat the depth-synchronized beam at equal
  node budgets (104-113 v 91-93 across variants), and with the frontier
  finally asynchronous, greedy (g=0) beat Dijkstra-weighted variants — path
  length is not worth trading nodes for when any solution is a verified
  proof. ([Best-first beats the beam](RESULTS.md#L191 "id:undated-best-first-beats-the-beam-dijkstra").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] Decomposing the
  best-first win against a shared transposition table showed asynchrony
  worth +12 solves given dedup and dedup worth +21 within best-first — the
  frontier re-treads commuting rewrite orders far more than a synchronized
  ply does. ([Best-first beats the beam](RESULTS.md#L191 "id:undated-best-first-beats-the-beam-dijkstra").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] Verifying integral
  edges by differentiating the difference instead of calling `doit()`, and a
  timeboxed expand-then-numeric-screen simplify-as-zero ladder that rejects
  Integral/Subs residues, were both required to keep the oracle's search-time
  cost bounded; probe timeouts had to catch `BaseException` because broad
  `except` swallowed the alarm. ([Engineering findings](RESULTS.md#L289 "id:undated-engineering-findings-each-measured-each-guarded").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] Macro promotion by
  measured winning-path traffic beat promotion by textbook convention: a
  mined rule covering 14.8% of winning-path traffic paid +12 solves while
  the textbook quotient rule, at zero traffic, never fired.
  ([Engineering findings](RESULTS.md#L289 "id:undated-engineering-findings-each-measured-each-guarded").)
- [NULL] [REGIME-SCOPED: calculus search] Re-mining the move prior from
  mixed-quality paths dropped the control from 334 to 300 when 41% of the
  harvest came from random-search wins; a prior inherits the policy quality
  of the paths it is mined from, not just their verified correctness, so
  re-mining only pays when the harvesting engine is at least as strong as
  the prior's current user. ([The experiment ledger](RESULTS.md#L289 "id:undated-engineering-findings-each-measured-each-guarded").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] A fused one-trunk, two-head
  architecture with a value head reading the 0.5B's hidden state lost
  honestly to the hand-featured NNUE eval (115 v 119) while the trunk stayed
  frozen under ranking-tuned LoRA; joint value-LoRA training (v2) then beat
  the hand features offline (rho +0.966) and won the frontier cell 10 v 9.
  ([The experiment ledger](RESULTS.md#L306 "id:undated-the-experiment-ledger-wins-nulls-and").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] Porting the search-engine
  methodology to T-count minimization (ZX-calculus rewrites, boundary-oracle
  verification) found the pre-registered bar (search beats greedy full_reduce
  by >=20%) FAILED honestly on random circuits — 0 wins, 30/30 exact ties —
  consistent with the literature that full_reduce is near-optimal on random
  rather than structured circuits. ([T-count engine, day
  one](RESULTS.md#L448 "id:undated-t-count-engine-day-one-rungs").)
- [MECHANISM-CONFIRMED] A T-count claimed by scoring an unextractable ZX
  diagram is fiction: safe rewrites preserve semantics but can destroy
  GFLOW, so about half a race's tempting low T-count "descents" corresponded
  to no real circuit; the eval must score the T-count of the EXTRACTED
  circuit, or the move set must be GFLOW-preserving. ([T-count engine, day
  one](RESULTS.md#L448 "id:undated-t-count-engine-day-one-rungs").)
- [REPLICATED] [REGIME-SCOPED: Qwen2.5-0.5B] A frozen-trunk value-head probe
  sweep across 24 layers peaked at 83% depth rather than the last hidden
  state (L20 +0.873 v last +0.858), replicating the global-workspace paper's
  geography at three fresh splits (L20 winning all three); a jointly-trained
  value-LoRA at the same probe point then matched the last-layer arm,
  showing the geography constrains frozen probes, not trained
  representations. ([Middle-layer value probe](RESULTS.md#L703 "id:2026-07-09-middle-layer-value-probe-2026-07").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] Sub-term probing pinned the
  frontier-mined failure census to two missing rule shapes; adding both
  moved same-seed L5 from 42% to 89.6% (223/249), a ~+12-point gain from two
  measured rules. ([Frontier rule gaps -> two rules](RESULTS.md#L703 "id:2026-07-09-middle-layer-value-probe-2026-07").)
- [RETRACTED] [REGIME-SCOPED: calculus search] Re-mining the move prior after
  the two new rules landed, on the theory that unseen-rule smoothing was
  guillotining them, regressed L5 from 89.6% to 73.1% on both a general and
  a 3x-weighted harvest — diluting winning bigrams costs more than new-rule
  mass gains, the second measured prior-mining regression; the fixed 0.01
  median smoothing was already sufficient. ([Frontier rule gaps -> two
  rules](RESULTS.md#L726 "id:2026-07-10-frontier-rule-gaps-two-rules-2026").)
- [NULL] [DEVICE-SCOPED] At draft:target cost ratio ~1:3 (Qwen2.5 0.5B draft,
  1.5B target, 3080), entropy-adaptive speculative decoding's acceptance
  signal was real (prose 0.47->0.69, code 0.79->0.90) and target passes
  nearly halved, but wall-clock never beat fixed k=3 because the adaptive
  arms burned ~40% more draft passes; the falsifiable prediction is that the
  measured pass-halving converts to wall-time only at draft:target cost
  <= ~1:10. Entropy must be computed in float32 — fp16 underflow silently
  degenerated the gate to fixed k_max in 771 passes. ([Entropy-adaptive
  speculative decoding](RESULTS.md#L762 "id:2026-07-10-entropy-adaptive-speculative-decoding-2026-07").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] Replacing a `.doit()`
  verify call (which legally re-invoked sympy's own heurisch integrator) with
  `doit(integrals=False)` cut node cost enough to widen the beam 2->3 at the
  same budget, taking same-seed L5 from 223 to 238/249 (95.6%) at 3.5x less
  wall. ([Node-cost round 2](RESULTS.md#L807 "id:2026-07-10-node-cost-round-2-2026-07").)
- [NULL] [REGIME-SCOPED: calculus search] Widening the move-proposal layer to
  k=4 was a decisive NO-ADOPT (210/249 v the 238 bar): it spent the fixed
  node budget faster by cutting search depth, and it never reached the
  target rank-5/6 move anyway — proposal-layer width mostly re-covers what
  top-3 already had, unlike selection-layer width. ([propose_k=4: decisive
  null](RESULTS.md#L828 "id:2026-07-10-propose-k-4-decisive-null-two").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] The syndrome policy (DAgger,
  state-aware move ranking) was ADOPTED into production after a
  fresh-100 tie/win race (98/96 solves at 36% less wall than Markov) and a
  fresh-80 exact tie (76/76) closed the 2-problem curated-gate deficit as
  benchmark-specific rather than a capability gap; Markov remains the
  fallback and the wall-time choice for deep-L5 batch work. ([The brain
  races, concluded](RESULTS.md#L879 "id:2026-07-10-the-brain-races-concluded-policy-adopted").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] New coordination (L6) and
  nesting (L7) generator levels found the engine held up better than
  sympy's heurisch as depth grew (L6 60% v sympy 93%; L7 60% v sympy 70%,
  a 23-point sympy drop the engine did not share), with three money
  problems the engine solved and sympy failed, certified by sympy's own
  differentiator. ([L6/L7 and the engine-vs-sympy
  probe](RESULTS.md#L974 "id:2026-07-11-l6-l7-and-the-engine-vs").)
- [SINGLE-SEED] [REGIME-SCOPED: Qwen2.5-0.5B] A 128-unit probe on the
  calculus-LoRA 0.5B's layer-20 hidden state, read mid-generation,
  predicted eventual sympy-correctness at AUC 0.914 on 2,760 trace states
  — the trajectory's fate is largely encoded early. The naive spend policy
  built on that signal then lost decisively to best-of-N at equal token
  spend (greedy 85, best-of-N 100, regret-abort 78 of 150): the signal was
  real but an uncalibrated early-abort threshold killed traces before
  their fate had formed. ([The regret probe](RESULTS.md#L1060 "id:2026-07-11-the-regret-probe-trace-fate-is").)
- [SINGLE-SEED] [REGIME-SCOPED: calculus search] A new L8 generator level,
  built from measured L6/L7 failure modes rather than imagination, probed
  at 30/40 (75%, all ten misses genuine solve failures, not hangs); a
  same-day autopsy of two missing orbitals (sqrt*log ansatz, trig(log)
  admission) closed most of the gap to 37/40. ([L8: the frontier reopened
  from the residue](RESULTS.md#L1131 "id:2026-07-11-l8-the-frontier-reopened-from-the").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: Qwen2.5-0.5B] Racing three 4-bit
  quantization schemes on real Qwen2.5-0.5B weights and real captured
  activations in function space (mean GEMV relative error) found the
  activation-aware lane (awq_lite) winning at 8.07% v uniform min/max
  10.06% and NF4-style quantile codes 8.89%, largest on late layers
  (layer-23 down_proj 14.7% -> 6.5%); a toy round on synthetic gaussian
  weights had ranked uniform first, because synthetic weights lack the
  outlier channels real transformers carry and activation-awareness
  protects — weight-space and function-space rankings disagreed in both
  rounds. ([Three-lane 4-bit quantization race](RESULTS.md#L1163 "id:2026-07-11-three-lane-4-bit-quantization-race").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] A fused int4 dequant-GEMV Metal
  kernel (packed nibbles, awq_lite scales folded in at pack time) reached
  1.11x mx.quantized_matmul at D=4096 (2.80x over fp16) but only 0.72x at
  D=896, where small decode shapes are launch/overhead-bound rather than
  bandwidth-bound. ([Fused int4 dequant-GEMV Metal
  kernel](RESULTS.md#L1185 "id:2026-07-11-fused-int4-dequant-gemv-metal-kernel").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] Engine-level regret
  (abort a search reading doom from per-ply beam features, AUC 0.760) FAILED
  its pre-registered bar (zero solve loss + >=25% wall cut) — two stubborn
  deep chains always looked doomed then landed — but at equal total wall,
  the FA-Law-native metric was a blowout (176 v 82 solves in the same
  1888s, 2.1x, stable across budgets): regret trades 2.4% completeness for
  2.1x throughput, so adoption is workload-dependent and it is not wired
  into `solve()` by default. ([Engine-level regret](RESULTS.md#L1203 "id:2026-07-12-engine-level-regret-the-thesis-pays").)
- [NULL] [REGIME-SCOPED: calculus search] A fresh L3-L8 dispatcher retrain
  (v4, 275 post-orbital disagreement rows) was NO-ADOPT against the v3
  incumbent (110 v 112 solves, fourth appearance of the starved-judge
  pattern): as engine rules cover more of the space one-ply, the arms
  converge and brain choice matters less; the currency rule softened to
  retrain only when the world changes AND the arms still disagree enough to
  route. ([Dispatcher v4: NO-ADOPT](RESULTS.md#L1228 "id:2026-07-12-dispatcher-v4-no-adopt-2026-07").)

## The micro-model program

- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: closed-system math] At n=1
  comparison, the from-scratch 19M decoder exceeded the pretrained 0.5B arm on
  the oracle gate; these were the two sides of the original comparison, not a
  reproduction route. ([Micro-model phase 2 + 0.5B run 3d](RESULTS.md#L1682 "id:2026-07-15-micro-model-phase-2-0-5b").)
- [MECHANISM-CONFIRMED] [TEACHER-FORCED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] Paired packing, diet, and integer
  training-contract arms produced favorable teacher-forced loss alongside
  free-run capability holes. Loss is therefore not a capability score across
  changed contracts; capability claims require the oracle gate. ([VERDICT
  GRAVMOE-GATE](RESULTS.md#L14470 "id:2026-08-01-verdict-gravmoe-gate-loss-said-learning").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe]
  At n=1, warm growth on the verified chain corpus beat rebirth at matched
  epochs; the result is a recipe-and-corpus observation, not a universal
  lineage law. ([GEN-6 GROWN](RESULTS.md#L2845 "id:2026-07-19-gen-6-grown-76-120-growth").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe]
  At n=1 per width, the gen-4 chain corpus had a finite useful width band and
  degraded under token-per-width starvation; this does not define a natural
  width for other grammars or doses. ([THE WIDTH FLOOR: W_min ~
  8.4M](RESULTS.md#L4470 "id:2026-07-25-the-width-floor-w-min-8"); [113M fp32 capacity re-ask](RESULTS.md#L2345 "id:2026-07-18-113m-fp32-capacity-re-ask-tokens").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: closed-system math] At n=1,
  the fitted corpus-signature × width equation predicted the held-out house
  battery; it remains a measured battery model, not a general scaling law.
  ([The closed-system equation, v0](RESULTS.md#L2677 "id:2026-07-19-the-closed-system-equation-v0-2026").)
- [SINGLE-SEED] [REGIME-SCOPED: closed-system math] At n=1 corpus analysis,
  rule-bigram clustering grouped techniques rather than difficulty levels and
  isolated the ansatz clade. ([The math phylogeny](RESULTS.md#L2098 "id:2026-07-17-the-math-phylogeny-technique-lineages-not").)
- [SINGLE-SEED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math] At n=1
  gzip-NCD corpus analysis, a separate lens isolated L4's dialect; this is a
  corroborating read, not implementation replication. ([Compression phylogeny](RESULTS.md#L2116 "id:2026-07-17-compression-phylogeny-two-lenses-one-crater").)

## Capacity fence for crystals and packing

Capacity, maximum-entropy, and sigma-pack statements below are at-capacity
house-crystal results unless a verdict transports them. The Qwen2.5-0.5B C6
chain is the boundary, not a web-trained dense-model law. ([PACKED CRYSTAL C6
VERDICT](RESULTS.md#L10676 "id:2026-07-29-packed-crystal-c6-verdict-the-falsifier").)

## The crystal laws

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] At n=1 registered RL-climb
  analysis, small near-uniform low-rank deltas and almost unchanged intermediate
  CKA supported a policy-preference edit. ([Weight anatomy](RESULTS.md#L1625 "id:2026-07-15-weight-anatomy-the-closed-system-signature").)
- [SINGLE-SEED] [REGIME-SCOPED: house crystals] At n=1 graph-anatomy census
  across six measured minds, low clustering plus connectivity supported the
  expander-topology read; this is not implementation replication. ([Graph anatomy](RESULTS.md#L2299 "id:2026-07-17-graph-anatomy-the-crystal-is-an").)
- [SINGLE-SEED] [REGIME-SCOPED: house crystals] At n=1 examined crystal,
  family-selective committees were informative but not necessary: deleting
  or reading the committee supported a holographic, preference-not-dependency
  interpretation. ([Definition neurons](RESULTS.md#L2266 "id:2026-07-17-definition-neurons-locatable-preferences-no-dependencies"); [The free router
  works](RESULTS.md#L2329 "id:2026-07-17-the-free-router-works-and-the").)
- [REPLICATED] [REGIME-SCOPED: house crystals] Committee membership changed
  while selectivity statistics persisted across three births and continued
  training; those births are the replication route, not evidence for a
  universal neuron law. ([Neuron biography](RESULTS.md#L2443 "id:2026-07-18-neuron-biography-the-lottery-is-redrawn").)
- [NULL] [REGIME-SCOPED: house crystals] No tested gauge- or
  permutation-aligned weight-distance lens recovered functional distance;
  the measured distances tracked ancestry instead. ([Gauge-aligned
  distance](RESULTS.md#L5746 "id:2026-07-26-gauge-aligned-distance-all-three-predictions"); [JOINT-PERM CLOSURE](RESULTS.md#L6163 "id:2026-07-26-joint-perm-closure-kill-condition-fires").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: house crystals] Causal quantization
  and rank-cut arms separated the axes: the tested crystals tolerated fewer
  bits but not deleted dimensions, while the latent smooth object survived
  alphabet projection. ([The alphabet is a lens, not an
  attractor](RESULTS.md#L2505 "id:2026-07-18-the-alphabet-is-a-lens-not"); [The rank floor](RESULTS.md#L2180 "id:2026-07-17-the-rank-floor-bits-are-redundant").)
- [MECHANISM-CONFIRMED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] A calculated warm-initialization
  arm advanced the gate early, then converged toward the same measured
  ceiling; initialization changed time-to-capability, not the endpoint.
  ([Warm birth](RESULTS.md#L2469 "id:2026-07-18-warm-birth-the-calculated-init-pays").)

## Alphabets and precision

- [REPLICATED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] Ternary
  parity was reproduced through independent continuation and warm-growth
  implementations; the claim is parity for these house math crystals, not
  for arbitrary models. ([Extended-training night: ternary reaches
  parity](RESULTS.md#L2397 "id:2026-07-18-extended-training-night-ternary-reaches-parity"); [GROWN-MERGED](RESULTS.md#L3643 "id:2026-07-23-grown-merged-75-120-statistical-crown").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe]
  The "+7 ternary crossover at d768" dissolves on a clean instrument:
  n=3 same-device, same-diet paired seeds read t-fp32 deltas of
  -2/+1/-3 (pooled -4, inside the |<=5| null bar) — the original
  boundary-grid point was carried by its cross-device and diet-path
  confounds; ternary and fp32 are gate-indistinguishable at d768.
  ([VERDICT REVIVE-D768-CROSSOVER](RESULTS.md#L23643 "id:2026-08-09-verdict-revive-d768-crossover-p-crossover").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe]
  At n=1 per alphabet arm, the matched tournament favored the measured
  multi-level codebook, while the later S4 arm narrowed the role of zero.
  ([The alphabet tournament](RESULTS.md#L2935 "id:2026-07-20-the-alphabet-tournament-real-valued-bracket"); [BORN-S4](RESULTS.md#L5896 "id:2026-07-26-born-s4-58-120-57-17").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe] Complex or rotational
  interiors did not improve the tested math, ZX, NNUE, or weight-FFT lenses;
  these are repeated scoped nulls, not a theorem about complex networks.
  ([Complex NNUE: NULL](RESULTS.md#L5967 "id:2026-07-26-complex-nnue-null-as-pre-registered"); [THE ZX COLUMN
  COMPLETES](RESULTS.md#L6652 "id:2026-07-26-the-zx-column-completes-alphabet-follows"); [Weight-FFT euler read:
  NULL](RESULTS.md#L6098 "id:2026-07-26-weight-fft-euler-read-null-for").)
- [REPLICATED] [DEVICE-SCOPED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] Above the
  measured instrument sigma, the birth-precision bracket reproduced on Apple
  and NVIDIA devices; below that fence, the ledger does not claim closure.
  ([scope fence + named retest condition](RESULTS.md#L7226 "id:2026-07-27-amendment-targets-precision-doctrine-closure-2026").)

## The exact stack

- [MECHANISM-CONFIRMED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts] On NVIDIA tensor cores, the
  block-aligned integer-slicing arm removed accumulation rounding and
  reproduced big-integer products exactly. ([Ozaki 2a-v3](RESULTS.md#L3969 "id:2026-07-23-ozaki-2a-v3-zero-rounding-gpu").)
- [SINGLE-SEED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts] At n=1 NVIDIA benchmark,
  stay-in-RNS deferred carries and crossed the measured fp64 chain cost; it is
  an implementation result, not a capability gain. ([Ozaki v5](RESULTS.md#L4019 "id:2026-07-23-ozaki-v5-the-stay-in-rns").)
- [REPLICATED] [DEVICE-SCOPED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] Rational-snap
  parity reproduced on two crystals and Apple/NVIDIA device routes, while the
  sensitivity knee differed by crystal. ([RATIONAL-SNAP
  VERDICT](RESULTS.md#L7613 "id:2026-07-27-rational-snap-verdict-the-crystal-has"); [QUICK EXACT BATTERY
  VERDICT](RESULTS.md#L7819 "id:2026-07-27-quick-exact-battery-verdict-integer-twin").)
- [REPLICATED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] Integer-twin parity was
  reproduced on independent crystal/checkpoint implementations; a shared
  denominator made the tested forward an integer GEMM. ([QUICK EXACT BATTERY
  VERDICT](RESULTS.md#L7819 "id:2026-07-27-quick-exact-battery-verdict-integer-twin").)
- [MECHANISM-CONFIRMED] [TEACHER-FORCED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] A
  causal snap arm localized gate damage to pre-existing near-tie decisions
  amplified by decode horizon, rather than to bulk weight error.
  ([SNAP-ANATOMY VERDICT](RESULTS.md#L7699 "id:2026-07-27-snap-anatomy-verdict-the-sensitivity-wall").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe]
  Born-rational training carried no resolved capability premium across the
  tested two-seed pair; the first apparent win demoted to parity.
  ([BORN-RATIONAL SEED-2](RESULTS.md#L7847 "id:2026-07-28-born-rational-seed-2-2-the").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: deterministic integer battery]
  Rounding error in the exact-integer engine separates into two
  independent regimes, and the precision arms are the causal test:
  Q9, Q32, Q64 and an exact-rational anchor run from identical
  initialization bytes, varying only precision. Ring-grain error is
  fully absorbed at p=32 — de-grained Q32 and Q64 weights are
  bit-identical at all twelve steps at both d8 and d16, so ring
  precision beyond 32 buys nothing. Frozen-carry error, which is the
  softmax carry quantization, is grain-independent by mechanism
  rather than by accident: the anchor's distance to Q32 equals its
  distance to Q64 to the last decimal at every certified step. Grain
  growth itself is super-diffusive and sub-linear at both dims, and
  under a matched estimator the two dims agree closely — least-squares
  log-log slopes 0.800 and 0.817, endpoint exponents 0.714 and 0.729.
  Both unseen cells fired all three registered bars, but two cells
  share one implementation and one device, so this is a mechanism
  reading and not a replication route. ([VERDICT
  EXACT1-SMALL](RESULTS.md#L23852 "id:2026-08-09-verdict-exact1-small-3-3-bars"); [AMENDMENT
  EXACT1-SMALL-EXPONENT](RESULTS.md#L23910 "id:2026-08-10-amendment-exact1-small-exponent-the-two"); [AMENDMENT
  EXACT1-SMALL-EXPONENT-2](RESULTS.md#L23948 "id:2026-08-10-amendment-exact1-small-exponent-2-the").)
- [SINGLE-SEED] [REGIME-SCOPED: deterministic integer battery] The
  frozen-carry floor accumulates linearly in steps and grows with
  model width while staying independent of ring precision: the
  anchor-to-rung distance reads 19.0 then 38.0 at d8 and 44.8 then
  87.2 at d16 across the two anchor-certified steps, against roughly
  528 at d64 in the earlier shakedown. Per step and per unit of
  width that is about 2.4, 2.7 and 8.3, so the floor rises faster
  than width itself. One run per width and not pre-registered, so
  this is a descriptive read; its value is that the carry-ladder arm
  of the next engine pre-registration now has a measured curve to
  beat rather than a guess. ([VERDICT EXACT1-SMALL](RESULTS.md#L23852 "id:2026-08-09-verdict-exact1-small-3-3-bars").)
- [SINGLE-SEED] [REGIME-SCOPED: deterministic integer battery] Exact
  rational arithmetic is a cost wall rather than a correctness one.
  The d8 anchor took 3.9 s for step 1 and 3,335 s for step 2, a
  factor of 845, and was killed 19.34 hours into step 3 against a
  projected multi-week run; the ledger entry's "about 19.5 hours" is
  the loose form of that figure, which is fixed by the interval
  between the step-2 dump and the kill. Profiling attributes 86.6 to
  96.4 percent of a d64 anchor step to gcd inside rational addition. Wall-clocks are descriptive only,
  because the machine carried interactive load during part of the
  window. The abandonment is itself the horizon measurement that the
  follow-on gcd-free design is registered against. ([VERDICT
  EXACT1-SMALL](RESULTS.md#L23852 "id:2026-08-09-verdict-exact1-small-3-3-bars"); [PRE-REG
  ANCHOR-V2](RESULTS.md#L23791 "id:2026-08-09-pre-reg-anchor-v2-the-gcd").)
- [NULL] [REGIME-SCOPED: deterministic integer battery] The structural-tie
  reading of the anchor's near-tie class is refuted for the ambient
  population: across 5,490 censused events the small integer |r| tracks the
  blocking denominator to within 20 bits everywhere (mid-zone gap max 12
  bits), and the co-factor witness rung closed at its pre-registered
  NOT-APPLICABLE gate without a build — the blocking seam's locally-known
  divisors are all powers of two, and the witness mechanism is in tension
  with gcd-freeness itself (a trackable non-reduced co-factor compounds
  through gemm contractions). The step-9 site's own hypothesis stays
  unreached inference; the census dies at the wall it measures, so all
  counts are lower bounds. ([COUNTER-BOOK
  COFACTOR-GATE](RESULTS.md#L24379 "id:2026-08-10-counter-book-cofactor-gate-the-not"); [VERDICT
  COFACTOR-CENSUS](RESULTS.md#L24452 "id:2026-08-10-verdict-cofactor-census-the-r-refutation").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts] The fp32-limb exact GEMM
  oracle (the MPS KEY finally implemented: s=7 slices, block 32, budget
  inequality as a compile-time fence) is exact against big-int across every
  registered adversarial class including K-permutation bit-identity, with
  all fences thrown-errors that survive release builds; the cross-lab build
  sharpened the envelope contract from an exponent-spread condition to a
  lowest-significant-BIT span condition, so registered inputs carry a
  flush-to-zero contract rather than a silent cap. A compile probe settled
  a banked question for free: M-series exposes no integer simdgroup MMA,
  making fp32-limb the only MMA-reaching exact path on Metal.
  ([COUNTER-BOOK FP32LIMB-R1](RESULTS.md#L24981 "id:2026-08-10-counter-book-fp32limb-r1-p-envelope").) The Metal build phase
  settled the hardware question by compile probe — simdgroup_matrix over
  int fails while the float control compiles, so M-series exposes no
  integer simdgroup MMA and the banked int8-MMA Metal port is superseded,
  not deferred; the fast-math pin is runtime-checkable (MTLMathModeSafe)
  and the dispatch interlock was verified refusing without its flag.
  ([RECEIPT FP32LIMB-R2R3-BUILT](RESULTS.md#L25050 "id:2026-08-10-receipt-fp32limb-r2r3-built-the-cpu").) The dispatched
  battery is GREEN: FTZ-PRESENT on device (range restriction required,
  as the envelope's flush-to-zero clause anticipated), bit-identical to
  the CPU oracle across three seeds, and the wall bar passed by an
  order of magnitude — exact fp32-limb GEMM at 0.120x cpu_fp64 and the
  int64-accumulator at 0.004x: the first exact GEMM on Metal is a
  speedup, not a tax.
  ([COUNTER-BOOK FP32LIMB-R2R3-GPU](RESULTS.md#L26138 "id:2026-08-10-counter-book-fp32limb-r2r3-gpu-the").)
- [NULL] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts]
  The naive-portable RNS chain shape has no break-even depth: a scalar
  mulmod-ladder implementation (toolchain-forced — the box's MSVC has no
  __int128) runs ~74x a native fp64 chain, depth-flat from 2 to 12, and a
  flat ratio means no crossover can exist because there is no per-layer
  advantage to amortize. Exactness held throughout (slice kernel equals
  the naive cross-check entrywise on all channels), the two
  independently-authored RNS modules agreed to bit-identical digests
  after the collision rebase, and the booked tensor-core break-even law
  is untested by this run — its counter-book is a Montgomery/tensor-core
  reimplementation. The fused-kernel promotion correctly did not trigger.
  ([COUNTER-BOOK RNSCHAIN-C1](RESULTS.md#L25193 "id:2026-08-10-counter-book-rnschain-c1-chain-oracle"); [VERDICT
  RNSCHAIN-C2C3](RESULTS.md#L25338 "id:2026-08-10-verdict-rnschain-c2c3-c1-re-receipt").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED]
  [REGIME-SCOPED: deterministic integer battery] (d64 12-step anchor
  cell.) Closed-loop precision scheduling works: a proportional
  law driven only by in-run sensors (slack, straddle width, denominator
  bits — the step index never consulted) makes the certified prefix a
  property of (anchor, envelope) instead of (anchor, schedule) — entries
  at 200 and 4000 bits converge to byte-identical schedules and digests
  from step 2, at 53% of the shipped ramp's cost IN BIT-STEPS (2,024 v
  3,840; entry-200 arm — the entry-4000 arm pays its entry bits once and
  amortizes at step 2). Wall clock is FLAT (~162 s/step) across the
  precision range: the dyadic-shadow precision is not the wall lever,
  the RNS ring is. Step 9 defeated a third time with the wall now
  MEASURED: demand 56 to 445 accelerating, then a >=15k-bit cliff; a
  derivative (anticipating) term is structurally unavailable without
  re-introducing history and killing invariance. The cliff then took
  its strongest test: three precision rungs to 2^18 bits all throw at
  the same floor site with lo_bits = paid precision and e = -(prec-42)
  exactly — the shadow narrows to width 1 at ANY precision and the
  throw is rational reconstruction exhausting the fixed 256-prime
  ring. The tie is structural WITH RESPECT TO SHADOW PRECISION AT
  FIXED RING; the ring knob then got its own ladder and the tie
  survived it too: the throw signature is byte-identical at 256,
  512, AND 1024 primes (lo_bits=16384, e=-16342, obeying the
  offset-42 law), all eight prefix digests byte-match the certified
  ladder at every ring size, and the ring-cost slope books at three
  points (162/316/666 s/step — cleanly ~2x per doubling). Neither
  precision nor modulus moves the tie: the reconstruction target
  appears not to exist at any tested budget on either axis, and the
  co-factor/witness line re-elevates as a denominator-ledger design
  gate. The ring is measured as both the cost floor and the
  feasibility ceiling.
  ([VERDICT FUNNEL-PREC](RESULTS.md#L25451 "id:2026-08-10-verdict-funnel-prec-closed-loop-precision"); [VERDICT
  STEP9-CLIFF-SIZE](RESULTS.md#L26105 "id:2026-08-10-verdict-step9-cliff-size-counter-booked"); [COUNTER-BOOK
  NPRIMES-LADDER](RESULTS.md#L26450 "id:2026-08-11-verdict-nprimes-ladder-counter-book-p").)
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals]
  Post-hoc ternary is NOT where trained tolerance lives: quantizing
  the fp-trained d256 crystal one tensor class at a time, the output
  head and norms ternarize for FREE (identical solve dicts), the
  input embedding loses 27 of 65 solves at the same parameter share,
  and the body craters (attention to zero) — inverting the star-bank
  ordering, while ternary-QAT bodies tie fp32 when grown on the
  lattice. Ternary capability is trained-in, never projected-in; the
  eye is precision-hungry, the mouth is not. The 5-width ladder then
  killed the geometric reading (per-param eye sensitivity NON-monotone
  in width, rho -0.4 — the asymmetry is positional) and surfaced the
  real law: WIDTH BUYS TOLERANCE — every class's ternary retention
  rises with width (eye 0% -> 93% of base up the d64->d512 ladder;
  attention's per-param fragility a flat 4x ffn's 1 at every width) —
  holography's scaling face. And 4x quaternionic sharing changes the
  profile by nothing measurable (retention fractions match the
  control within 4 percentage points per class): the
  symmetry and alphabet compression axes are orthogonal tolls.
  ([VERDICT STAR-PROFILE-1](RESULTS.md#L25772 "id:2026-08-10-verdict-star-profile-1-p-gradient"); [VERDICT
  STAR-PROFILE-2](RESULTS.md#L25979 "id:2026-08-10-verdict-star-profile-2-p-surface"); [VERDICT
  ROT-X-TERNARY](RESULTS.md#L26031 "id:2026-08-10-verdict-rot-x-ternary-p-independent").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals]
  The crown tie was birth luck: n=3 fresh paired births resolve the
  production crown to the champion fp32 grow-inherit line (+9/+11/+12
  over the direct ternary tournament line, pooled +10.7, 3/3 positive)
  and the n=1-births fence retires. Scope is line-v-line: ternary still
  TIES fp32 at matched dose and architecture — the ~+10 is the growth-
  inheritance pipeline, which only exists on the fp32 substrate because
  ternary growth is non-preserving. The champion line's totals were
  seed-invariant (73/73/73) while the ternary line carried the birth
  noise (64/62/61). The equilibrium survived its first hunger test:
  a fourth warm epoch at fixed food moved the champion +1 (74 v 73,
  inside the tie band, same dict shape), and the rations question
  then closed the same way: a 20% infusion of NEW food moved it +2
  (75 v 73, still inside the band). The 73-74-75 line is flat within
  resolution — at fixed mass, neither more burning time nor new fuel
  moves the gate; equilibrium is a function of (width, diet-class) — the diet-class
  dependence itself untested (CURRICULUM-FUNNEL territory) —
  and growth remains the only lever with a measured positive at this
  frontier. The width axis got its own ladder the same night: four
  sub-1M births on the 3080 (minutes each, max 546 s) put ignition
  between d32 (0/120) and d48 (10/120 at ~295k params — column
  corrected by AMENDMENT MORNING-SWEEP-0811), with d64 at 30/120 —
  the gate(d) foot is sharp (0/0/10/30; the d48 firing sits exactly
  at the >=10 bar on a single seed, so the ignition LOCATION carries
  a single-seed fence while the d48->d64 tripling is >4 sigma), and
  "births take hours" is a size property, not a pipeline property.
  ([VERDICT REVIVE-CROWN-TIE-BIRTHS](RESULTS.md#L26066 "id:2026-08-10-verdict-revive-crown-tie-births-p"); [VERDICT
  SATURATION-1](RESULTS.md#L26259 "id:2026-08-11-verdict-saturation-1-cell-a-p"); [VERDICT
  SATURATION-1-CELL-B](RESULTS.md#L26420 "id:2026-08-11-verdict-saturation-1-cell-b-p"); [VERDICT
  MICRO-STAR-1](RESULTS.md#L26301 "id:2026-08-11-verdict-micro-star-1-both-bars").)

## Data, diet, and federation

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] The training-loss
  floor decomposes measurably into data and model halves: the warm
  diet's empirical conditional entropy is 0.175 nats given the full
  prefix v a trained floor of 0.348 — ratio 0.502, so ~half the
  floor is the corpus's own ambiguity (irreducible by ANY optimizer
  at this diet; loss-to-0 requires canonicalizing the corpus, one
  continuation per context) and at least ~half is approximation
  error — a LOWER BOUND on headroom (optimization and capacity not
  separated). The
  entropy curve knees at k=32 (32 tokens of context capture nearly
  all corpus structure), and the trained floor sits BETWEEN H_16
  (0.367) and H_32 (0.187): the d512/L12 grown crystal extracts
  essentially all 16-token structure and ~none of the 16-to-32
  marginal despite 512-token attention (arch corrected by AMENDMENT
  LOSS-FLOOR-1-ARCH — a bigger star than first booked, same floor) — an effective-context instrument, and a
  candidate quantitative face for the width ladder (does the floor
  walk down the H_k curve as width grows?).
  ([VERDICT LOSS-FLOOR-1](RESULTS.md#L26376 "id:2026-08-11-verdict-loss-floor-1-mixed-at").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [TEACHER-FORCED]
  [REGIME-SCOPED: specified diet and recipe] A causal row-format arm changed
  determinability while holding the task family fixed; underdetermined rows
  trained confident guessing rather than the intended map. ([Series rung 1:
  form learned instantly, task was ill-posed](RESULTS.md#L3401 "id:2026-07-22-series-rung-1-form-learned-instantly").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] Causal re-spelling arms replaced
  chains with primitive emissions and sharply reduced the rows needed to
  learn the measured task families. ([The decomposition
  discount](RESULTS.md#L3682 "id:2026-07-23-the-decomposition-discount-10x-measured-2026"); [SERIES RUNG 1E](RESULTS.md#L3758 "id:2026-07-23-series-rung-1e-98-0-the").)
- [NULL] [TEACHER-FORCED] [REGIME-SCOPED: house crystals] Greedy decision
  margins do not track problem hardness: on the d256 control crystal over a
  fresh seven-level band, the per-level median minimum margin correlates at
  rho +0.18 against a registered bar of -0.8 or below, and every level's
  median sits at least 20x above the fp16 near-tie zone. A 16.5% tail of
  tight-margin problems exists but is not level-correlated, so at this scale
  data hardness has no inference-side lever on precision demand; the paired
  census puts the diet's choice-free share at 9.65% of states, which sinks
  the registered unique-only training arm on rations grounds before it
  fires. The depth leg closed the same day: greedy chains terminate in one
  to three plies and margins rise rather than compress with depth (rho +0.5
  v -0.8 registered; ply-2 rise is the pre-registered survivor-bias
  signature), so tight decisions are a rare (~0.1% of tokens),
  hardness-uncorrelated, depth-uncorrelated population and the ceiling-swap
  theory's inference-side legs are both closed at this scale.
  ([VERDICT DATA-CEIL-0A](RESULTS.md#L24602 "id:2026-08-10-verdict-data-ceil-0a-p-margin"); [VERDICT
  DATA-CEIL-0B](RESULTS.md#L24698 "id:2026-08-10-verdict-data-ceil-0b-fork-only").)
- [MECHANISM-CONFIRMED] [TEACHER-FORCED] [REGIME-SCOPED: house crystals]
  Near-tie decisions are data-ambiguity sites: on the d256 control crystal
  over 3,995 censused diet states, median minimum margin compresses
  monotonically with the state's legal-successor count (rho -0.9 across
  five buckets, a 3x range), tie-zone incidence rises in proportion, and
  unique-successor states produced not one tie-zone event in 386 states.
  The tie anatomy is coefficient choice, not rule choice (6 of 7 tie-zone
  sites sit at a digit emission mid-expression), reading as the
  inference-side face of the latent-arithmetic determinability law. The
  registered inversion books: determinable data removes tie sites, so
  cleaning data lowers inference precision demand — opposite to the
  ceiling-swap direction. Replicated same-day on a second crystal: d128
  gives rho -1.0 strictly monotone with the tie-zone gradient monotone in
  both thresholds; the weaker crystal shows fatter tie incidence at every
  bucket (~2x median, up to ~3.8x at the choice-free bucket) at a
  compressed absolute scale, so the law is the gradient, capability sets
  the scale. A theory row still waits on a second domain.
  ([VERDICT DATA-CEIL-0C](RESULTS.md#L24793 "id:2026-08-10-verdict-data-ceil-0c-p-ambiguity"); [VERDICT
  DATA-CEIL-0C-R](RESULTS.md#L24849 "id:2026-08-10-verdict-data-ceil-0c-r-the").)
- [MECHANISM-CONFIRMED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals]
  The free-running greedy map has exactly one basin: all 198 censused
  trajectories absorb into answer-form (zero fixed points, cycles, or
  wanderers), median absorption one step, and the absorbing step carries
  2.6x the transit margin — absorption is a confidence event, so the
  crystal's degeneration mode is confident premature answers, not
  repetition loops. The identity attractor the production doctrine fences
  three ways does not exist in this regime, locating the X-to-X attacks in
  the search scaffolding rather than the greedy map. Answer-form is not
  scored for correctness here. The named arm RAN same-day: iterating
  THROUGH answer-form, all 198 terminate inside it (192 true fixed
  points + 6 two-cycles entirely in-class; the "zero cycles" read was
  the stopping rule's shadow), with a ~99%-one-way boundary (2
  trajectories briefly relaunched, then re-absorbed). The absorbing
  confidence is NOT the ambiguity law: median n_succ 7 v 7 at
  absorbing v transit states while the margin gap replicates (2.31 v
  0.88) — separate mechanisms, honest null on the join.
  ([VERDICT ATTRACTOR-0](RESULTS.md#L25286 "id:2026-08-10-verdict-attractor-0-the-raw-map"); [VERDICT
  ATTRACTOR-0B-JOIN](RESULTS.md#L25692 "id:2026-08-10-verdict-attractor-0b-join-answer-form").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe] No
  spontaneous transfer resolved in the tested bridge/desert cells; this does
  not support the former universal claim that nothing transfers.
  ([Desert test v2](RESULTS.md#L4383 "id:2026-07-24-desert-test-v2-no-spontaneous-composition").)
- [MECHANISM-CONFIRMED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] A paired federation-diet arm
  showed that exposure share redistributes resident capability; content alone
  did not identify a winner. ([GEN-9 A/B VERDICT](RESULTS.md#L4283 "id:2026-07-24-gen-9-a-b-verdict-redistribution").)
- [SINGLE-SEED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1, one model held the five
  tested grammars simultaneously; this is a gen-8 diet result, not a general
  federation law. ([GEN-8](RESULTS.md#L4127 "id:2026-07-24-gen-8-the-everything-crystal-all").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe] Width
  did not improve the tested token-light primitive federation.
  ([45M UNION RE-ASK](RESULTS.md#L4414 "id:2026-07-24-45m-union-re-ask-width-does").)
- [REPLICATED] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe]
  The ZX graph-language birth cleared parsing and capability checks across
  n=3 seeds; the paired seed ladder is the replication route.
  ([ZX SEED-3](RESULTS.md#L7416 "id:2026-07-27-zx-seed-3-34-120-the").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe] At the
  tested ZX recipe, the wider arm remained inside the n=3 seed fence; width
  was not a resolved lever in that regime. ([45M UNION
  VERDICT](RESULTS.md#L7740 "id:2026-07-27-45m-union-verdict-math-65-union"); [ZX SEED-3](RESULTS.md#L7416 "id:2026-07-27-zx-seed-3-34-120-the").)

## Learning dynamics

- [REPLICATED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] The packing hole reproduced at
  two widths through an independent CUDA substrate leg; matched-step controls
  located the damage in batch/context composition rather than precision.
  ([d256 SUBSTRATE GATE CLEARS](RESULTS.md#L5321 "id:2026-07-26-d256-substrate-gate-clears-and-packing"); [AMENDMENTS: the
  matched-steps accident separates the packing bundle](RESULTS.md#L5400 "id:2026-07-26-amendments-the-matched-steps-accident-separates").)
- [SINGLE-SEED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1 streaming 2×2, revisits,
  cooldown, and batch diversity separated; the result remains one recipe
  cell. ([STREAMING CLOSES](RESULTS.md#L5549 "id:2026-07-26-streaming-closes-the-2x2-completes-epoch").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math] A verified-RL
  causal arm moved output policy with little representation change; the mined
  corpus, not the final RL weights, carried the durable transferable product.
  ([GRPO run 2b](RESULTS.md#L1594 "id:2026-07-15-grpo-run-2b-the-hill-climbing").)
- [MECHANISM-CONFIRMED] [FREE-RUN-GATED]
  [REGIME-SCOPED: calculus search] Injecting engine demonstrations moved the
  model gate where self-practice did not, and model-discovered walls improved
  the engine in the reverse arm. ([THE EXCHANGE
  CONVERTS](RESULTS.md#L3916 "id:2026-07-23-the-exchange-converts-2-12-6"); [The exchange is bidirectional IN
  FACT](RESULTS.md#L3883 "id:2026-07-23-the-exchange-is-bidirectional-in-fact").)
- [REPLICATED] [REGIME-SCOPED: specified diet and recipe]
  Sub-ULP recovery in fp64-master metabolism was reproduced by an independent
  paired-arm implementation; the short run established committed updates, not
  a capability premium. ([Metabolic v3 paired arms](RESULTS.md#L3711 "id:2026-07-23-metabolic-v3-paired-arms-the-ceiling").)

## Independent implementation and methodology

- [MECHANISM-CONFIRMED] Booking
  became a PROGRAM: one overnight workflow (7 builders + 7 paired
  hazard reviewers) landed the checkpoint catalog (392 rows, 54
  RESULTS-cited, the 33.1 GB uncited pool now enumerated), the
  Parquet result lake (gates schema REQUIRES device + n_seeds +
  weights_sha non-null — the cross-device fence and the books-with-
  sha rule as schema constraints, graduating the RESULTS 13463
  proposal), merge ops that refuse their own killed mechanisms in
  the API (soups-crater, split-law, ternary-growth citations in the
  docstrings), streamed per-step receipts in the axiom row shape,
  and scripts/book.py — which refuses killed runs, dict-sum
  mismatches, sha-less gates, and unfenced n=1 sub-sigma verdicts,
  and booked its own shipping entry as the dogfood. The morning
  review sweep (four reviewers) then caught a wrong arch label in a
  booked entry (d256 -> d512, the catalog's own data was the
  cross-check), a wrong params column, and a fence-bypass class in
  book.py's first cut — all amended same-day.
  ([VERDICT REFACTOR-NIGHT-1](RESULTS.md#L26536 "id:2026-08-11-verdict-refactor-night-1-catalog-lake").)

- [SINGLE-SEED] [REGIME-SCOPED: closed-system math] A string-seeded
  1000-cert sample of the cross-lab Lean certificate corpus missed its
  registered 1000/1000 kernel pass at 703/1000 — and every one of the
  297 failures was a tactic-script defect rather than a wrong verdict:
  269 proofs succeed before their failing trailing token, and the 28
  "tactic gaps" were rediagnosed as 17 hypothesis-match failures, 7
  atom-split statements, and 4 rewriting failures. The sample is 1000
  of 21,914 rows; the corrected compile rate for a re-emitted sidecar
  is a prediction, not a measurement. ([VERDICT
  LEAN-KERNEL-SAMPLE](RESULTS.md#L20365 "id:2026-08-05-verdict-lean-kernel-sample-registered-1000"); [AMENDMENT
  LEAN-KERNEL-SAMPLE-2](RESULTS.md#L20492 "id:2026-08-05-amendment-lean-kernel-sample-2-0").)
- [RETRACTED] [REGIME-SCOPED: closed-system math] The "0 false
  statements in 1000" reading is withdrawn as stated: 0 false raw
  equalities stands, but 7 of 1000 emitted generalized statements are
  false over free atoms — two textually distinct forms of one subterm
  atomize separately — which no kernel can be tricked into certifying.
  The class now has its own counter, "unprovable-by-design
  (atom-split)"; 2 of the 7 carry no division, so it is not a
  division-specific defect. ([AMENDMENT
  LEAN-KERNEL-SAMPLE-2](RESULTS.md#L20492 "id:2026-08-05-amendment-lean-kernel-sample-2-0").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math] A single
  unreproduced test flake, relayed as courtesy rather than dropped,
  resolved into two real defects in the independent implementation: a
  wall-clock search budget whose expiry silently broke determinism,
  and a cache that memoized a budget-aborted rule fire as a permanent
  no-fire — the checkpoint-selection effect's in-process twin.
  Determinism claims for that search are now scoped "modulo observed
  budget expiry" on both ledgers. House verification is diff
  inspection, a rebuild, and a 10x rerun; the stress receipts are the
  other lab's. ([VERDICT BEAM-FLAKE-ROOT-CAUSE](RESULTS.md#L20539 "id:2026-08-05-verdict-beam-flake-root-cause-the");
  [VERDICT LEAN-EMITTER-FIX](RESULTS.md#L20462 "id:2026-08-05-verdict-lean-emitter-fix-axiom-s").)
- [REPLICATED] [REGIME-SCOPED: closed-system math] The cross-lab
  Lean certificate corpus closes at kernel scale with a CLOSED
  failure taxonomy: under the fixed emitter, 21,614 of 21,914
  certificates kernel-check (98.63%; the 1000-row sample's
  registered ~98.9% prediction landed at 98.9% exactly), and every
  one of the 300 failures classifies as either atom-split (222 —
  generalized statement false over free atoms while the raw
  equality stays true; detectable only by semantic equivalence,
  invisible to duplicate-value tests) or open field_simp
  self-refactoring (78), with ZERO residual and no new class. The
  independent-implementation route: axiom's emitter and oracle
  against the lab's own printer, statement-diff, and Mac-local
  kernel; the failure CLASSIFICATION is house-side sympy equivalence,
  since reconciled against axiom's independent count at the same 222
  and 78. The frozen id list and the labeled taxonomy are committed
  as small-text receipts, so the census is re-derivable without
  re-running the kernel pass. ([VERDICT LEAN-SAMPLE-V2](RESULTS.md#L22407 "id:2026-08-07-verdict-lean-sample-v2-p-emitter"); [VERDICT
  LEAN-FULL-V2](RESULTS.md#L22493 "id:2026-08-07-verdict-lean-full-v2-p-corpus"); [RECEIPT
  LEAN-300-LABELS](RESULTS.md#L23777 "id:2026-08-09-receipt-lean-300-labels-target-verdicts").)
- [REPLICATED] [REGIME-SCOPED: house crystals] The hardening sweep
  converts pre-doctrine point estimates into replicated laws and
  scoped fences without retracting any paired claim: the
  eval-in-train exposure class is STRUCTURAL across every legacy
  infix engine diet (22-25 of 120 gate-band expressions verbatim
  prompt-side in each of eight diets — absolute solve counts on
  that band carry a first-ply tailwind fence, paired deltas cancel
  it); the precision-knee sigma-ratio constant holds at n=3
  same-diet births (snap free at ~0.25-0.5 sigma with deltas
  0/-1/0, biting at ~1.0 sigma with -12/-13/-9); the
  fp32-versus-ternary crown tie is real at three fresh paired
  problem-set draws (deltas 0/+2/+2); and the split law's causal
  leg — sparse assignment does not cause expert decorrelation —
  replicates at three soft-routing seeds (correlations
  0.0096/0.0071/0.0062, all in the init-default class), with the
  excision bridge pricing the mandated diet cleanup at zero.
  ([VERDICT HARDENING-P1](RESULTS.md#L22585 "id:2026-08-07-verdict-hardening-p1-the-exclude-union"); [VERDICT
  HARDENING-P2](RESULTS.md#L22658 "id:2026-08-07-verdict-hardening-p2-both-cells-fire"); [VERDICT
  HARDENING-P3-R5](RESULTS.md#L22718 "id:2026-08-08-verdict-hardening-p3-r5-p-init").)
- [REPLICATED] [REGIME-SCOPED: house crystals] The ZX
  scale-lever null is seed-hardened: three same-recipe 45M union
  births score 36/34/32 on the ZX gate (mean 34.0, straddling the
  19M seed-fence mean 32.7), so the original n=1 read of 36 was
  ordinary seed noise and 2.4x capacity buys nothing on the graph
  grammar; the roots-of-unity reopening stays un-fired.
  ([VERDICT HARDENING-P4-2](RESULTS.md#L23459 "id:2026-08-08-verdict-hardening-p4-2-p-null").)
- [REPLICATED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: house crystals] The frozen Phase-3 list completes
  with one real cost and one tie, both at n=3 paired seeds on the
  device of origin. The quaternionic 4x conversion toll is real:
  pooled -17 against the comparator, negative at all three seeds,
  and every heal retrofits fully at anti-mass 0.0007 or less. Its
  replication variable had to change between registration and fire,
  because the registered torch seed measured INERT in that driver —
  three torch-seed arms replayed the original trajectory
  receipt-identically — so the data-order shuffle became the seed
  axis instead, which is a weaker replication route than the one
  registered and is booked as such. Separately, dose-fed ternary
  TIES fp32 at 19M and d384: deltas -1, 0 and -2 for a pooled -3,
  inside the tie band. ([VERDICT
  HARDENING-P3-R7](RESULTS.md#L23168 "id:2026-08-08-verdict-hardening-p3-r7-p-toll"); [AMENDMENT
  HARDENING-P3-R7-ARM](RESULTS.md#L23383 "id:2026-08-08-amendment-hardening-p3-r7-arm-the"); [VERDICT
  HARDENING-P3-R9](RESULTS.md#L23251 "id:2026-08-08-verdict-hardening-p3-r9-p-parity").)
- [NULL] [REGIME-SCOPED: closed-system math] The peeling probe's
  null HARDENS rather than dissolving: the registered suspicion was
  that mid-chain states were out of distribution, so the probe was
  re-run on 119 in-distribution post-step states, each with a known
  valid predecessor in band. Per-candidate validity came out LOWER,
  at 4.3 and 5.0 percent against the original 11 percent, so the
  distribution-artifact explanation is refuted for that row.
  ([VERDICT HARDENING-P4-1](RESULTS.md#L23197 "id:2026-08-08-verdict-hardening-p4-1-p-null").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: house crystals] On one 19M
  vehicle, over-coarse quantization is deletion rather than
  perturbation: snapping a 19M model's weights to
  fractions with denominator <= 4 sends 99.93% of them to exactly
  zero (trained weights sit near sigma 0.034, far under the 1/8
  survival threshold; the mid gate keeps a single 1/4), which is
  why the booked Q=4 gate is 0/120 while the denominator-64 snap
  ties its control exactly.
  ([OBSERVATION Q4-DELETION-RENDER](RESULTS.md#L23428 "id:2026-08-08-observation-q4-deletion-render-the-rational");
  [RATIONAL-SNAP VERDICT](RESULTS.md#L7613 "id:2026-07-27-rational-snap-verdict-the-crystal-has").)
- [REPLICATED] [REGIME-SCOPED: house crystals] The sprint's second
  wave lifts two more n=1 fences and books two honest betweens: the
  ffn-slack anatomy endpoints replicate on their cuda line (pooled
  EMA -4 within the +-6 bar — attention width, not ffn capacity,
  pins capability at d56); the streaming cooldown clause replicates
  at +3/+6/+3 (pooled +12 over the +6 bar); the gravity-tax
  falloff-flip is a 3/3 paired fact while its gate toll (-11
  pooled) sits between the flat and real bars; and the head
  autopsy's sparse critical circuit recurs at every fresh seed
  (single-cell craters -28/-12/-24, 86-92% slack) with the striking
  rider that CELL IDENTITY does not transport — seed-1's
  catastrophic L1h7 is free on all three fresh crystals; the
  addresses are born, not inherited. The revived late-metabolism
  orphan books its first verdict (3/3 negative lean, pooled -10,
  between bars), and the kernel survey closes with no kernel-day
  needed: torch's int64 matmul is bit-identical to the order-free
  sum and the speed riders attach to the plateau-break and MPS-leg
  rungs. ([VERDICT HARDENING-P3-R6](RESULTS.md#L22768 "id:2026-08-08-verdict-hardening-p3-r6-falloff-flip"); [VERDICT
  HARDENING-P3-R3](RESULTS.md#L22867 "id:2026-08-08-verdict-hardening-p3-r3-p-slack"); [VERDICT
  HARDENING-P3-R4](RESULTS.md#L22985 "id:2026-08-08-verdict-hardening-p3-r4-p-cooldown"); [VERDICT
  HARDENING-P3-R2](RESULTS.md#L23044 "id:2026-08-08-verdict-hardening-p3-r2-neither-bar"); [VERDICT
  REVIVE-METAB-LATE](RESULTS.md#L22898 "id:2026-08-08-verdict-revive-metab-late-neither-bar"); [OBSERVATION
  KERNEL-SPEED-SURVEY](RESULTS.md#L22947 "id:2026-08-08-observation-kernel-speed-survey-no-queued").)
- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe] The
  reverse model's verified-candidate choice surface is real but
  thin, and the thinness is mostly a MODEL property: at eight
  samples per problem 4 of 120 problems yield two distinct
  verified predecessors (the forward control yields zero); at
  thirty-two samples the count reaches only 9 of 120 —
  sub-linear widening (the L4 hole cracks to 1/24 at the larger
  budget). The ranking rung of the reverse-propose ladder stays
  gated pending a stronger proposer; and the integer-diet plateau
  is capacity-insensitive in both directions at its anchor
  schedule, leaving joint scaling as the named lever — joint
  scaling subsequently ran and did NOT convert; the measured
  binder at horizon is the optimizer schedule ([VERDICT
  ENGINE-SCALE-1](RESULTS.md#L23673 "id:2026-08-09-verdict-engine-scale-1-neither-bar")).
  ([VERDICT MULT-0](RESULTS.md#L22196 "id:2026-08-07-verdict-mult-0-p-starved-fires"); [VERDICT
  MULT-0-B32](RESULTS.md#L22522 "id:2026-08-07-verdict-mult-0-b32-unresolved-as"); [VERDICT
  P-CAPACITY-2](RESULTS.md#L22163 "id:2026-08-07-verdict-p-capacity-2-does-not").)
- [SINGLE-SEED] [REGIME-SCOPED: toy weight-space subjects] A
  796,550-parameter neuron-token transformer classifies the function
  family of 1-16-16-1 tanh subject MLPs from raw weights at 80.8%
  against a 16.7% chance floor; canonicalized 82.4%,
  permutation-augmented 88.4% — augmentation beat canonicalization,
  the measured basis of the teach-invariance-don't-impose-it rule. One
  seed, one subject architecture, toy scale; the gate is
  classification only, and no run-the-weights gate exists for
  weight-space generation. ([VERDICT
  WEIGHT-READER-0](RESULTS.md#L20747 "id:2026-08-05-verdict-weight-reader-0-back-booked").)
- [NULL] [REGIME-SCOPED: toy weight-space subjects] The
  forward-trained weight reader does not recognize inverse twins:
  0.139 accuracy against the 16.7% chance floor over 345 eligible
  twins, so weight features are direction-specific at toy scale. The
  sin family's 0.692 is flagged as shape resemblance (near-monotone
  draws whose numerical inverse is still sinusoid-shaped), not
  transfer; the registered consequence — that a direction classifier over
  forward and reverse crystals is now expected to succeed — was
  subsequently REFUTED three protocols deep; see the weight-reader
  closure bullet.
  Function-inverse analogy probe — it transfers a question, never a
  conclusion. ([VERDICT TENET-W0](RESULTS.md#L20876 "id:2026-08-05-verdict-tenet-w0-the-null-fires").)
- [SINGLE-SEED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] Backward emission at
  micro scale is prompt-distribution-local — null on the chain-start
  reverse gate (0/120, where the forward control also reads 0) and
  24/120 on the post-step gate against a 1/120 forward control, one
  reversed-token twin, both gates replay-scored at the engine mint.
  The two readings are one finding and do not separate: the twin
  trains in loss exactly like its forward twin, emits nothing at
  prompt shapes it only ever saw as targets, and emits real
  predecessors one step in. L4 reads 0/24 while L3 and L5 score —
  a non-monotone level-local hole, named and open. ([VERDICT
  TENET-R0-REV](RESULTS.md#L20984 "id:2026-08-06-verdict-tenet-r0-rev-the-null"); [VERDICT
  TENET-R0-REV-B](RESULTS.md#L21081 "id:2026-08-06-verdict-tenet-r0-rev-b-backward").)
- [NULL] [REGIME-SCOPED: toy weight-space subjects] Direction is not
  readable from crystal FFN gate weights: over 50 forward/reverse
  birth pairs a neuron-token reader scores exact chance on held-out
  pairs and never fits the training labels, while the same reader
  under the same split separates trained-from-random-init 20/20 —
  a no-signal finding, not a weak instrument. The null fires
  against the toy-scale expectation the W0 rung registered, and it
  sits opposite the function-side measurement: the same pairs
  differ 24-to-1 on the reverse gate. Direction lives in function,
  not sampled gate geometry, at this scale and feature choice.
  Gate tensors only; one classifier seed; 2-epoch births.
  ([VERDICT TENET-W1](RESULTS.md#L21140 "id:2026-08-06-verdict-tenet-w1-the-null-fires"); control rider
  [RESULTS.md#L21169](RESULTS.md#L21169 "id:2026-08-06-rider-on-verdict-tenet-w1-the").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe]
  TENET closes: backward emission exists and is prompt-local, and
  the closed-loop pincer does not bind at this scale because
  verified-candidate multiplicity never appears — not because
  ranking loses. All three matched-budget arms (forward-only,
  reverse-ranked, length-ranked) read an identical 60 of 120 under
  an honest token ledger; the reverse ranker had a rankable moment
  on 8 of 120 problems and flipped none. The 60 itself carries a
  caveat that must travel with it: re-roll headroom alone lifted
  the forward twin from 44 to 60, so 60 is the budgeted-re-roll
  level, not a pincer level. Revival fence: any future pincer case
  measures verified-candidate multiplicity FIRST — at multiplicity
  ~0 a ranking arm is invalid, not negative. Second bar failure
  (R8 under a broken fence, this under a working one); one seed
  pair. ([VERDICT TENET-R1B-MICRO](RESULTS.md#L21236 "id:2026-08-06-verdict-tenet-r1b-micro-the-bar").)

Where axiom is the replication route below, it means an independent
implementation in another language and runtime, sharing no code with what it
checks — and since 2026-08-02 its pinned revisions are public, so those legs
are externally runnable rather than only booked.
[`REPRODUCE.md`](REPRODUCE.md) gives the pinned identity and the command. The
caveat that remains is authorship, not reachability: house and axiom are two
sessions under one operator, not independent investigators. Read
`[REPLICATED]` on those bullets accordingly.

- [REPLICATED] [REGIME-SCOPED: closed-system math] House and axiom oracles
  independently adjudicated the same symbolic rows and exposed errors on both
  sides; the independent implementation is the replication route.
  ([Axiom Phase B adjudicated](RESULTS.md#L2608 "id:2026-07-18-axiom-phase-b-adjudicated-the-generator"); [Qualification:
  443/480](RESULTS.md#L2994 "id:2026-07-20-qualification-443-480-at-5x-sympy").)
- [REPLICATED] [DEVICE-SCOPED]
  [REGIME-SCOPED: deterministic integer battery] The exact decode reproduced
  across Apple/NVIDIA devices and the independent axiom implementation, with
  byte-pinned inputs and zero-tolerance output comparison. ([E3
  VERDICT](RESULTS.md#L9907 "id:2026-07-29-e3-verdict-pass-50-50-the"); [FX-V1-H VERDICT](RESULTS.md#L11468 "id:2026-07-30-fx-v1-h-verdict-cross-lab").)
- [REPLICATED] Paired controls repeatedly overturned attractive headlines and
  found instrument faults; independent strict-encoding and cross-repo E4
  audit routes are named examples rather than a numeric incident count.
  ([The 388 mangled rows](RESULTS.md#L4453 "id:2026-07-25-the-388-mangled-rows-strict-encode"); [E4 AUDIT
  CLOSE-OUT](RESULTS.md#L7492 "id:2026-07-27-e4-audit-close-out-axiom-s").)
- [REPLICATED] [DEVICE-SCOPED] [FREE-RUN-GATED] Gate and probe differences
  reproduced across Apple and NVIDIA devices, establishing that device is
  part of the instrument and cross-device scores cannot be compared raw.
  ([L9 probes are device-dependent at 2x](RESULTS.md#L3213 "id:2026-07-21-l9-probes-are-device-dependent-at"); [VERDICT
  NIGHT-31-CUDA](RESULTS.md#L12697 "id:2026-07-31-verdict-night-31-cuda-controls-the").)

## Calibration and generation

- [MECHANISM-CONFIRMED] [TEACHER-FORCED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals]
  Controlled snap interventions across six house crystals showed that
  flips-per-token predicts gate damage; the causal arm is the applied snap,
  not a post-hoc story. ([CALIBRATION PROBE R1
  VERDICT](RESULTS.md#L7943 "id:2026-07-28-calibration-probe-r1-verdict-pass-flips").)
- [NULL] [TEACHER-FORCED] [REGIME-SCOPED: specified diet and recipe]
  Pick-trained valid-set distributions were already near-deterministic, and a
  matched-dose distribution-row arm did not become a capability lever.
  ([MASS-ON-VALID VERDICT](RESULTS.md#L7976 "id:2026-07-28-mass-on-valid-verdict-valid-mass"); [DISTRIBUTION ROWS 3-ARM
  VERDICT](RESULTS.md#L8078 "id:2026-07-28-distribution-rows-3-arm-verdict-parity").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: deterministic integer battery]
  Judge-collapsed decoding did not improve the tested generation battery;
  near ties were too scarce for the intervention to act.
  ([JUDGE-COLLAPSED DECODING VERDICT](RESULTS.md#L8146 "id:2026-07-28-judge-collapsed-decoding-verdict-null-by").)

## Exact tails, optimizer nulls, and symmetry

- [MECHANISM-CONFIRMED] [DEVICE-SCOPED]
  [REGIME-SCOPED: deterministic integer battery] On the measured Apple/NVIDIA
  endpoint pair, the exact-vs-fp64 causal arm localized all differences to
  latent last-bit casts and found no deployed sign-cell change. ([NIGHT-28
  STAGE 1](RESULTS.md#L8247 "id:2026-07-28-night-28-stage-1-d2-endpoints").)
- [NULL] [REGIME-SCOPED: closed-system math] Independent successor
  implementations were sound on the accepted sample, but exact set parity did
  not resolve because their normal forms differ; adoption is scoped to
  soundness, not identical enumeration. ([SUCCESSORS-BRIDGE
  ACCEPTANCE](RESULTS.md#L8281 "id:2026-07-28-successors-bridge-acceptance-soundness-pass-200").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe] Muon
  remained gate-toxic at every tested schedule; the null stands without the
  withdrawn CE-dissociation story. ([MUON @ 3EP STANDARD
  SCHEDULE](RESULTS.md#L8311 "id:2026-07-28-muon-3ep-standard-schedule-43-120").)
- [RETRACTED] [TEACHER-FORCED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] The fixed-instrument Muon
  CE/gate-dissociation reading is retracted because CE tracked the gate on that
  instrument. ([CE-GATE STUDY](RESULTS.md#L6414 "id:2026-07-26-ce-gate-study-my-hypothesis-fails").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] At n=1 per
  group cell, dense gates retrofitted into the tested complex, quaternion, Z2,
  and C8 commutants with bounded toll; this is a retrofit ladder, not a
  universal symmetry law. ([ROTATIONAL SNAP R3](RESULTS.md#L8610 "id:2026-07-28-rotational-snap-r3-verdict-the-conversion"); [SYMMETRY
  LADDER S4 + S3](RESULTS.md#L8733 "id:2026-07-28-symmetry-ladder-s4-s3-verdict-z2").)
- [NULL] [REGIME-SCOPED: house crystals] No spontaneous commutant structure
  appeared in the tested dense crystal before intervention — a WEIGHT-BASIS
  statement only: the rotation lenses were later shown blind to a confirmed
  activation clock, so representation-level symmetry is unmeasured by this
  instrument. ([SYMMETRY LADDER
  S1 CELL 1 VERDICT](RESULTS.md#L8665 "id:2026-07-28-symmetry-ladder-s1-cell-1-verdict"); [VERDICT TIER-A
  A2+A3](RESULTS.md#L12814 "id:2026-07-31-verdict-tier-a-a2-a3-a").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: house crystals] Projection followed
  by a warm-training arm kept the imposed commutant locally stable, showing
  that SGD accepted imposed symmetry even though it had not selected it.
  ([ROTATIONAL SNAP R3 VERDICT](RESULTS.md#L8610 "id:2026-07-28-rotational-snap-r3-verdict-the-conversion").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] At n=1, Z2
  and C8 cuts with the same deleted mass produced different gate damage;
  functional direction, not mass fraction alone, controlled the result.
  ([SYMMETRY LADDER S4 + S3 VERDICT](RESULTS.md#L8733 "id:2026-07-28-symmetry-ladder-s4-s3-verdict-z2").)
- [MECHANISM-CONFIRMED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] A
  doubled-width causal construction enforced exact rotational symmetry and
  preserved the measured gate, separating existence from at-width toll.
  ([SYMMETRY LADDER S2 VERDICT](RESULTS.md#L8786 "id:2026-07-28-symmetry-ladder-s2-verdict-exactly-65").)

## Chaos, EMA, and nested crystals

- [SINGLE-SEED] [DEVICE-SCOPED] [FORMAT-BOUND] [TEACHER-FORCED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1 NVIDIA perturbation grid,
  trajectories mixed strongly while capability stayed on the same measured
  shell; the claim is device-and-recipe scoped. ([ATLAS-2 LYAPUNOV
  VERDICT](RESULTS.md#L9009 "id:2026-07-28-atlas-2-lyapunov-verdict-chaotic-mixing").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FORMAT-BOUND] [TEACHER-FORCED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1 under the tested simple
  NVIDIA schedules, EMA contracted format-bound disagreement and improved the gate.
  ([NIGHT-28b VERDICT](RESULTS.md#L9135 "id:2026-07-28-night-28b-verdict-ema-tames-the").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe] Under
  the production schedule, EMA was redundant and was not adopted as the
  default. ([A0 VERDICT](RESULTS.md#L9246 "id:2026-07-29-a0-verdict-ema-is-redundant-under").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] At n=1, a
  joint-loss matryoshka tensor carried dense and circulant tiers; nesting
  across unlike compression axes still consumed measured slack. ([MATRYOSHKA
  RUNG 1 VERDICT](RESULTS.md#L9087 "id:2026-07-28-matryoshka-rung-1-verdict-the-nested").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] At n=1 C8
  reconstruction, capability accumulated with retained spectral mass; this is
  one crystal's frequency-axis anatomy. ([SYMMETRY SPECTRUM
  VERDICT](RESULTS.md#L9200 "id:2026-07-29-symmetry-spectrum-verdict-capability-accumulates-linearly").)
- [SINGLE-SEED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1 per grammar-scale cell,
  the C8 sharing toll stayed stable on math but grew on ZX; the result is bound
  to the tested diets and recipes. ([C8-RETROFIT AT 45M
  VERDICT](RESULTS.md#L9113 "id:2026-07-28-c8-retrofit-at-45m-verdict-the").)

## The slack atlas and escalation engine

- [REPLICATED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] The d56 width floor tied d64 on
  n=3 paired NVIDIA seeds and agreed with the independently measured Apple
  line; that paired seed-and-device route is the replication. ([NIGHT-29
  VERDICT 1](RESULTS.md#L9414 "id:2026-07-29-night-29-verdict-1-the-width").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1 NVIDIA recipe, the FFN arm
  remained flat over the measured range; it does not establish global FFN
  irrelevance. ([NIGHT-29 VERDICT 2](RESULTS.md#L9425 "id:2026-07-29-night-29-verdict-2-ffn-is").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1 Apple depth ladder, the
  tested depths tied; depth remains a one-cell flat. ([DEPTH LADDER
  VERDICT](RESULTS.md#L10135 "id:2026-07-29-depth-ladder-verdict-depth-is-slack").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1 NVIDIA dose ladder,
  quarter-cuts were flat; the finding is limited to that diet and recipe.
  ([LEG C VERDICT](RESULTS.md#L10160 "id:2026-07-29-leg-c-verdict-the-marginal-value").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: house crystals] Controlled snap
  sweeps collapsed within each crystal only after adding a per-crystal
  fragility term; a single geometry-only curve was rejected. ([DISTORTION
  COLLAPSE VERDICT](RESULTS.md#L10306 "id:2026-07-29-distortion-collapse-verdict-one-curve-per").)
- [MECHANISM-CONFIRMED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals]
  Causal single-head deletion arms found a sparse set of load-bearing
  layer/head cells rather than uniform head essentiality. ([HEAD AUTOPSY
  VERDICT](RESULTS.md#L10356 "id:2026-07-29-head-autopsy-verdict-essentiality-is-cell").)
- [SINGLE-SEED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] At n=1, immediate-step call spans
  improved the measured gate while end-value spans did not; delegation is
  step-local in this format. ([STEP-LOCAL CALL-SPAN
  VERDICT](RESULTS.md#L9998 "id:2026-07-29-step-local-call-span-verdict-delegation").)
- [SINGLE-SEED] [FREE-RUN-GATED] [REGIME-SCOPED: house crystals] At n=1
  decode battery, tier retry beat the same tensor's dense-only policy; this is
  a controller result for one matryoshka artifact. ([ESCALATION POLICY
  VERDICT](RESULTS.md#L10034 "id:2026-07-29-escalation-policy-verdict-the-ladder-beats").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: specified diet and recipe] The
  reverse model learned inversion but did not produce resolved novel farming
  yield under the tested recipe. ([FARMER PROBE VERDICT](RESULTS.md#L10091 "id:2026-07-29-farmer-probe-verdict-the-reverse-model").)

## The packed-crystal boundary

- [REPLICATED] [FREE-RUN-GATED]
  [REGIME-SCOPED: at-capacity house crystals] Sigma-pack gate parity and
  near-Gaussian code entropy reproduced across n=3 paired d64h8 births; the
  weak width-floor births are the explicit exception. ([C1 AT n=3
  VERDICT](RESULTS.md#L11232 "id:2026-07-30-c1-at-n-3-verdict-h8"); [PACKED CRYSTAL C0+C1
  VERDICT](RESULTS.md#L10406 "id:2026-07-29-packed-crystal-c0-c1-verdict-zero").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: at-capacity house crystals] On the
  matched-bit d64h8 crystal, GPTQ, AWQ, and HQQ did not separate from the
  closed-form calibration-free pack. ([PACKED CRYSTAL C3
  VERDICT](RESULTS.md#L10458 "id:2026-07-29-packed-crystal-c3-verdict-nothing-beats").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FORMAT-BOUND]
  [REGIME-SCOPED: measured deployment artifacts] At n=1 Apple kernel
  benchmark, the bit-packed format executed directly and beat the byte-aligned
  kernel; this is a measured shape/device result. ([PACKED CRYSTAL C2b
  VERDICT](RESULTS.md#L10587 "id:2026-07-29-packed-crystal-c2b-verdict-the-disk").)
- [REPLICATED] [DEVICE-SCOPED]
  [REGIME-SCOPED: deterministic integer battery] Integer-forward hashes
  reproduced across independent Apple and NVIDIA devices; floating logits
  differed even when greedy streams matched. ([PACKED CRYSTAL C4
  VERDICT](RESULTS.md#L10657 "id:2026-07-29-packed-crystal-c4-verdict-claim-3").)
- [SINGLE-SEED] [DEVICE-SCOPED] [TEACHER-FORCED] [REGIME-SCOPED: Qwen2.5-0.5B] At n=1 NVIDIA
  model, per-tensor sigma allocation was 33× worse than HQQ: the house-crystal
  packing law did not transport unchanged. ([PACKED CRYSTAL C6
  VERDICT](RESULTS.md#L10676 "id:2026-07-29-packed-crystal-c6-verdict-the-falsifier").)
- [NULL] [DEVICE-SCOPED] [TEACHER-FORCED] [REGIME-SCOPED: Qwen2.5-0.5B] On that NVIDIA model,
  per-row sigma allocation did not rescue the failure. ([PACKED CRYSTAL C6b
  VERDICT](RESULTS.md#L10709 "id:2026-07-29-packed-crystal-c6b-verdict-per-row").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [TEACHER-FORCED] [REGIME-SCOPED: Qwen2.5-0.5B] On
  that NVIDIA model, the causal sigma/8 arm recovered 11.6×, while
  max-anchored grids still won; the intervention locates the boundary in the
  heavy-tail knee rather than row granularity. ([PACKED CRYSTAL C6c
  VERDICT](RESULTS.md#L10736 "id:2026-07-29-packed-crystal-c6c-verdict-the-sigma").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] At n=1 nested
  artifact, tiered bytes reduced escalation cost but the joint-STE parent did
  not inherit the zero-tax pack. ([PACKED CRYSTAL C5
  VERDICT](RESULTS.md#L10529 "id:2026-07-29-packed-crystal-c5-verdict-the-nested").)

## Deployment artifacts and the capacity meter

- [REPLICATED] [DEVICE-SCOPED] [TEACHER-FORCED]
  [REGIME-SCOPED: deterministic integer battery] Full transformer logit traces
  reproduced bit-identically on independent Apple and NVIDIA GPU paths; the
  floating-point agreement price remains part of the verdict — and the
  ENGINE-EXACT ladder extended the family across compilers and C++
  standard libraries: the pinned Q32/Q64 rung digests reproduce under
  clang/libc++ and gcc/libstdc++ after the fixture RNG (not the engine)
  was caught as stdlib-dependent and re-pinned, receipts four
  reproductions deep. ([P3 VERDICT](RESULTS.md#L11357 "id:2026-07-30-p3-verdict-the-deterministic-decode-lands");
  [COUNTER-BOOK ENGINE-EXACT-1-RECEIPT](RESULTS.md#L23486 "id:2026-08-09-counter-book-engine-exact-1-receipt");
  [AMENDMENT ENGINE-EXACT-1-DIGESTS](RESULTS.md#L23566 "id:2026-08-09-amendment-engine-exact-1-digests-target").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] At n=1 packing
  pass, rANS converted the measured entropy bound into real lossless bytes for
  the sampled house crystals and one production MoE artifact. ([P6-v2
  VERDICT](RESULTS.md#L11297 "id:2026-07-30-p6-v2-verdict-the-entropy-bound").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] At n=1
  artifact census, the capacity meter ordered the measured house groups and
  sampled MoE experts; this is an empirical allocator predicate, not a
  universal codec law. ([CAPACITY METER VERDICT](RESULTS.md#L10808 "id:2026-07-29-capacity-meter-verdict-the-allocator-predicate");
  [EXPERT-SCALE VERDICT](RESULTS.md#L10995 "id:2026-07-29-expert-scale-verdict-artin-s-prediction").)
- [NULL] [DEVICE-SCOPED] [TEACHER-FORCED] [REGIME-SCOPED: measured deployment artifacts] On
  the measured Apple OLMoE KL/perplexity arms and the Qwen boundary, the
  house-crystal zero-tax allocator did not transport; calibrated/max-anchored
  methods retained an advantage. ([C7 VERDICT](RESULTS.md#L10895 "id:2026-07-29-c7-verdict-strong-form-transport-fails"); [N2
  VERDICT](RESULTS.md#L11133 "id:2026-07-30-n2-verdict-dial-pack-recovers-3").)

## MoE mechanisms and the scaffold correction

- [REPLICATED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts] A shipped Kimi-K3 expert
  forward hash-locked across three independent CPU, Apple, and NVIDIA backend
  implementations; those backends are the replication route. ([K3-D1
  VERDICT](RESULTS.md#L11433 "id:2026-07-30-k3-d1-verdict-one-expert-out"); [K3-D2 VERDICT](RESULTS.md#L11513 "id:2026-07-30-k3-d2-verdict-full-expert-chain").)
- [REPLICATED] [DEVICE-SCOPED]
  [REGIME-SCOPED: deterministic integer battery] Axiom independently
  implemented the full deterministic decode and reproduced both house hashes
  across four backends. ([FX-V1-H VERDICT](RESULTS.md#L11468 "id:2026-07-30-fx-v1-h-verdict-cross-lab").)
- [NULL] [DEVICE-SCOPED] [TEACHER-FORCED] [REGIME-SCOPED: tested MoE recipes]
  On two Apple seeds, ablations were unscreened and amplified with depth;
  router-distance bins restored no lawful field. ([GRAV-1 VERDICT](RESULTS.md#L11686 "id:2026-07-30-grav-1-verdict-no-gravity-influence");
  [GRAV-1b VERDICT](RESULTS.md#L11846 "id:2026-07-30-grav-1b-verdict-not-lawful-in").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [TEACHER-FORCED] [FREE-RUN-GATED]
  [REGIME-SCOPED: tested MoE recipes] In one paired Apple cell (n=1), the causal
  contractivity arm flattened epsilon-kick propagation at near-zero gate toll.
  ([GRAV-2 VERDICT](RESULTS.md#L11866 "id:2026-07-30-grav-2-verdict-spacetime-is-trainable").)
- [REPLICATED] [TEACHER-FORCED] [REGIME-SCOPED: specified diet and recipe]
  Calibration quality and error detection reproduced on the original crystal
  and two fresh paired births; those n=3 births are the route. ([CAL-DK-1
  VERDICT](RESULTS.md#L11744 "id:2026-07-30-cal-dk-1-verdict-no-dunning"); [GRAV-2 VERDICT](RESULTS.md#L11866 "id:2026-07-30-grav-2-verdict-spacetime-is-trainable").)
- [MECHANISM-CONFIRMED] [TEACHER-FORCED]
  [REGIME-SCOPED: specified diet and recipe] Target-corruption arms moved
  calibration monotonically toward doubt, establishing diet dilution as the
  cause in the tested recipe. ([CAL-DK-2 VERDICT](RESULTS.md#L11922 "id:2026-07-30-cal-dk-2-verdict-dilution-breaks").)
- [NULL] [REGIME-SCOPED: tested MoE recipes] Neither balance-loss nor
  soft-routing causal arms explained expert decorrelation in the tested MoE
  recipes. ([UMOE-1 VERDICT](RESULTS.md#L11592 "id:2026-07-30-umoe-1-verdict-the-split-law"); [UMOE-2
  VERDICT](RESULTS.md#L11896 "id:2026-07-30-umoe-2-verdict-soft-routing-does").)
### Frontier deploy instruments (V4-Flash)

Systems results on a shipped 304B artifact — deploy/decode
instruments and measurements, not house-recipe MoE laws; the
regime tag on every bullet is the fence.

- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  A 304B frontier MoE's routed expert runs entirely in integers on the vendor's
  own shipped 4-bit weights, with the output trace hash-identical on Apple CPU,
  Apple GPU and NVIDIA GPU — three backends are the route, each having fetched
  the weights independently, and the decode was checked against the vendor's
  own dtype semantics. One expert, one layer, one model: replication is of the
  integer-exactness route, not MoE integer exactness in general. ([VERDICT
  V4-RUNG-A](RESULTS.md#L15884 "id:2026-08-02-verdict-v4-rung-a-a-deepseek"); the NVIDIA leg is a rider —
  [RIDER V4-RUNG-A](RESULTS.md#L15933 "id:2026-08-02-rider-on-verdict-v4-rung-a").)
- [SINGLE-SEED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  A frontier 304B MoE's shipped 4-bit expert codes carry 3.865 bits of entropy,
  and their 8-bit power-of-two block scales carry 0.964 — so the scale stream
  is 5.9% of the bytes but 62% of the losslessly recoverable headroom, on a
  3-layer sample. ([VERDICT V4-RUNG-0/1](RESULTS.md#L15776 "id:2026-08-02-verdict-v4-rung-0-1-all").)
- [SINGLE-SEED] [FORMAT-BOUND] [REGIME-SCOPED: tested MoE recipes]
  The shared component a gravity decomposition looks for is present in a
  frontier MoE's ROUTER GEOMETRY, not its weights: at layer 22 all 32,640
  gate-key pairs are positively aligned and every key shares a common
  direction, while pairs closest in routing space show no more weight
  structure than random ones. ([VERDICT V4-RUNG-R +
  2B-ROUTER](RESULTS.md#L16183 "id:2026-08-02-verdict-v4-rung-r-2b-router"); qualified below.)
- [NULL] [REGIME-SCOPED: measured deployment artifacts]
  An attempt to measure a frontier MoE's router input by inverting its trained
  load-balancing bias FAILED its registered predictions: a shuffled-bias null
  excludes the same inputs the trained bias does, so the exclusion is a
  property of the key geometry and the synthetic input family, not of the
  balancer. The shared direction's share of top-6 selection is bounded to
  7-21% under that family and remains unlocated. ([AMENDMENT
  FINAL-0803](RESULTS.md#L17024 "id:2026-08-03-amendment-final-0803-amends-verdict-v4"); [VERDICT V4-RUNG-D2](RESULTS.md#L16937 "id:2026-08-03-verdict-v4-rung-d2-prediction-1").)
- [SINGLE-SEED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Entropy-coding a frontier MoE's shipped 4-bit experts yields an archive,
  not a runtime: the byte-lossless form saves 8.3% and decodes at 38 MB/s
  single-threaded, 131x under the pipe a streaming design assumes and 90 s
  per token of pure decode for a 43-layer, 6-expert route. ([VERDICT
  V4-RUNG-D + S0](RESULTS.md#L16483 "id:2026-08-03-verdict-v4-rung-d-s0-the"); traffic corrected in [AMENDMENT
  RUNGD-0803](RESULTS.md#L16608 "id:2026-08-03-amendment-rungd-0803-amends-verdict-v4").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  A 304B checkpoint's own parameter census overturned the reason it cannot
  be run locally: the always-on dense path is 9.4 GB, not the 27 GB a
  subtraction implied, because 19 of those "dense" billions are three
  multi-token-prediction blocks each holding a full 256-expert layer.
  ([RECEIPT V4-CENSUS](RESULTS.md#L16816 "id:2026-08-03-receipt-v4-census-the-27b-dense").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  A 304B frontier MoE's entire GPU dependency is six kernels, and a
  pure-torch twin of them passes oracle acceptance on cpu and mps — the
  fp4 decode bit-identical to the certified decoder, every gemm within
  1/128 of an exact fp64 reference on real shipped weights. ([VERDICT
  V4-F1a](RESULTS.md#L17263 "id:2026-08-03-verdict-v4-f1a-the-kernel-twin").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  Under RANDOM weights an untrained 3-layer boot of the same model
  amplifies cross-device bf16 noise ~3x per layer (0.12 to 0.56) while
  each kernel individually sits at 4e-3 — and with TRAINED weights the
  same comparison collapses to ~2e-3 per layer, so end-to-end tolerance
  bars belong to trained networks only. ([VERDICT
  V4-F1b](RESULTS.md#L17303 "id:2026-08-03-verdict-v4-f1b-the-vendor-s"); [VERDICT V4-F1c](RESULTS.md#L17360 "id:2026-08-03-verdict-v4-f1c-real-v4-flash").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  DeepSeek-V4-Flash generated tokens on a 36 GB Mac — vendor code
  unmodified over the kernel twin, 7.13% of routed experts resident
  (785/11,008 measured, fetch-on-miss included; the K=16/256 per-score-layer
  design ratio is 6.25% — same run, two denominators),
  masking done by one write into the aux-loss-free bias — and what
  survives 92.9% expert amputation is fluent CONTEXT-COPYING: the output
  is a pure prompt-echo loop, logged verbatim, no capability claimed.
  ([VERDICT V4-F1d](RESULTS.md#L17401 "id:2026-08-03-verdict-v4-f1d-deepseek-v4-flash").)
- [NULL] [REGIME-SCOPED: measured deployment artifacts]
  Neither making the biggest weights fast (bf16-dequanting the 40x-larger
  dense path: no measurable gain) nor caching the hot ones (774-tensor
  per-token working set thrashed any affordable cap, 5x slower) moved a
  compute-bound MoE decode; making the hot OP cheap did — a [256,2]
  pair-LUT unpack bought 2.2x at zero memory. ([VERDICT
  V4-F1e](RESULTS.md#L17578 "id:2026-08-03-verdict-v4-f1e-2-2x-from").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  Bit-exact batching of the per-layer expert calls (equivalence gate
  0.00e+00 — reproducing the vendor's three per-projection bf16 roundings
  was the contract) bought only 1.22x more, so neither launches nor
  batching bound the decode: the wall is unpack VOLUME per token, which
  only multi-token verification can amortize. ([VERDICT V4-F1e
  ARM5](RESULTS.md#L17674 "id:2026-08-03-verdict-v4-f1e-arm5-bit-exact"); corrections in [AMENDMENT
  F1-REVIEW](RESULTS.md#L17713 "id:2026-08-03-amendment-f1-review-amends-verdicts-v4").)
- [NULL] [FORMAT-BOUND] [REGIME-SCOPED: tested MoE recipes]
  Experts in a 256-expert frontier layer are statistically identical yet
  individually unmatchable: sorted hidden-unit norm profiles agree to 7%, while
  pairing a unit with its counterpart is indistinguishable from pairing it at
  random, so aligning by permutation before differencing buys 0.02 bits/param
  against a 0.2 bar. ([VERDICT V4-RUNG-2B](RESULTS.md#L16033 "id:2026-08-02-verdict-v4-rung-2b-n3-survives").)
- [SINGLE-SEED] [FORMAT-BOUND]
  [REGIME-SCOPED: measured deployment artifacts]
  The sign bit of a symmetric 4-bit weight code is incompressible to five
  decimals (1.00000 bits on all 27 tensors, against a 0.9995 bar), so the
  coding margin sits in the magnitude alphabet. ([VERDICT V4-RUNG-0/1](RESULTS.md#L15776 "id:2026-08-02-verdict-v4-rung-0-1-all").)
- [REPLICATED] [TEACHER-FORCED] [REGIME-SCOPED: deterministic integer battery]
  Consensus pull between experts buys mergeability monotonically: merge damage
  falls with dose and reaches exactly zero at full pull, where experts collapse
  to bit-identical agreement, at all three paired init draws. ([VERDICT
  DIET-COND-SEED](RESULTS.md#L15615 "id:2026-08-02-verdict-diet-cond-seed-the-interior").)
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: deterministic integer battery]
  The best dose is interior at every draw, but its location is not stable: the
  optimum sits at 1/4 for one draw and 1/16 for two others, and the 1/4 dose is
  worse than no gravity at both of the latter, so no dose is recommended.
  ([VERDICT DIET-COND-SEED](RESULTS.md#L15615 "id:2026-08-02-verdict-diet-cond-seed-the-interior").)
- [REPLICATED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: tested MoE recipes] Hebbian-coupled experts merged to one
  dense expert with zero-mean bounded gate cost across n=3 Mac seeds and an
  independent CUDA birth; paired seeds plus device transport are the route.
  ([VERDICT MERGE-CUDA](RESULTS.md#L12679 "id:2026-07-31-verdict-merge-cuda-merge-free-goes").)
- [NULL] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: tested MoE recipes] The stale scaffold capability advantage
  did not transport: on n=3 paired CUDA seeds, gravmoe and baseline means tied
  at 50.7 versus 50.7. The retained recipe is merge-free and
  capability-neutral. ([VERDICT CUDA SEED LADDER](RESULTS.md#L13286 "id:2026-07-31-verdict-cuda-seed-ladder-the-gravmoe").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: house crystals] At d64 micro scale, the average of
  independently born weights is not a worse model, it is not a model: all
  six independent-pair averages
  gated exactly 0/120 with zeros at every level, while the shared-init fork
  merge landed inside the 12-15 parent band and the task-vector child
  cratered to 1/120. Four identical-recipe births spanned 12-30/120 — the
  d64 seed lever dwarfs every diet and schedule lever measured at this
  scale. ([VERDICT MERGE-SPACE-1](RESULTS.md#L26770 "id:2026-08-11-verdict-merge-space-1-r1-independent").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: house crystals] At d64 micro scale, two three-epoch
  trainings that never shared an optimizer step still merged inside the
  parent band when they shared initialization (and epoch-seeded data order —
  the named fence): the basin is chosen at birth, not by the trajectory.
  ([VERDICT MERGE-SPACE-2](RESULTS.md#L26866 "id:2026-08-11-verdict-merge-space-2-r2-p").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: house crystals] The deconfound closed the chain: with data
  order made independent (ORDER_SEED fork), the same-init merge still landed
  in-band — in fact at the top of it. Shared initialization alone keeps two
  never-synchronized d64 trainings mergeable; order moved the gate by one
  solve, init is the address. ([VERDICT MERGE-SPACE-3](RESULTS.md#L26947 "id:2026-08-11-verdict-merge-space-3-r2b-p").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: house crystals] Souping four order twins is free but not
  profitable: the uniform 4-way soup gated exactly at the family max (14),
  nowhere near the +7 profit bar. The greedy-soup effect at d64 is
  damage-free flattening onto the best member, not lift; a byte-identical
  rerun of one inner merge doubled as a merge-determinism receipt.
  ([VERDICT MERGE-SPACE-4](RESULTS.md#L27013 "id:2026-08-11-verdict-merge-space-4-r2c-soup").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: house crystals] The loss floor walks down monotonically
  across a fresh 8x width ladder (0.4364 to 0.3478, d64 to d512) but never
  approaches the k=32 entropy knee: the whole ladder buys roughly one token
  of effective context past the 16-gram wall. Width sets the floor —
  a fresh d512 landed on the grown crown's reference line — while gate
  capability saturates in width long before the floor does.
  ([VERDICT FLOOR-HK-1](RESULTS.md#L27055 "id:2026-08-11-verdict-floor-hk-1-r3-both").)
- [REPLICATED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: house crystals] Init-is-the-address, replicated: at n=3
  paired seeds spanning the family's 11-31 capability range, every
  same-init independent-order merge landed in the parent band and none
  cratered, while every independent-init merge in the same family had gated
  exactly zero. Merges flatten onto the better pair member at every seed.
  ([VERDICT MERGE-SPACE-5](RESULTS.md#L27158 "id:2026-08-11-verdict-merge-space-5-r2d-p").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: house crystals] Substituting a minimal selective state-space
  block for attention at d64 lost on both axes against its paired twin — floor
  0.5675 versus 0.4381 nats, gate 2 versus 38 of 120, at 22.6 times the wall
  clock. The registered prior held: the roughly 16-token effective-context wall
  survives the opposite inductive bias, so it belongs to the diet rather than
  to attention. The arm is near non-functional at this scale, so it licenses
  nothing about state-space models generally.
  ([VERDICT SSM-STAR-1](RESULTS.md#L27282 "id:2026-08-11-verdict-ssm-star-1-the-house").)
- [SINGLE-SEED] [REGIME-SCOPED: house crystals] A truncation probe on trained
  checkpoints — no retraining — found that deep positions do exploit long
  context: at every one of four widths, loss at positions past 128 falls by
  0.90 to 1.25 nats as the visible window grows from 16 tokens to 128. The
  training-loss average could not see this, because it mixes those positions
  with a majority that are locally predictable. The probe's second registered
  bar, that wider models separate further as context grows, did NOT fire: the
  width gap is negative at k=8 and narrows again at k=128, so it does not
  order monotonically in k. One diet, one probe, loss only, no gate.
  ([VERDICT KEFF-PROBE-1](RESULTS.md#L27332 "id:2026-08-11-verdict-keff-probe-1-bar-1").)
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: closed-system math] At n=1 activation probe,
  a small population of digit-periodic neurons showed partial Fourier
  character; this is an in-vivo sighting, not a general representation law.
  ([FOURIER-1 VERDICT](RESULTS.md#L12096 "id:2026-07-30-fourier-1-verdict-amended-instrument-a").)

## The routing crest and domain coalitions

- [RETRACTED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] Masking a resident
  30B-class MoE to the top 45.3% of its per-layer math-demand experts
  (58 of 128) BEAT the paired full model on the 120-item mathgen gate at
  every one of six paired seeds — +14/+14/+16 descriptive, then
  +17/+9/+18 fully registered at three unspent seeds, pooled +14.7
  against a registered +7 bar. **RETRACTED FOR BOTH MOE-GT-1-R4 AND
  MOE-GT-1-R5 (2026-11-30, 2026-12-01):** faithful re-evaluation on
  exact HF revision `d388dead1515f5e085ef7a0431dd8fadf0886c57` and
  `checkpoints/moe_gt1_arm0.json` under the fail-closed oracle inverted
  all 6 paired seeds — `MOE-GT-1-R5` seeds 111/222/333: 39 v 58,
  38 v 54, 38 v 48 (pooled 115/360 vs full 160/360, -15.0/120 vs +7
  bar; solver-syntax emissions 133 vs 66); `MOE-GT-1-R4` seeds
  4242/777/90210: 32 v 54, 43 v 59, 40 v 57 (pooled 115/360 vs full 170/360,
  -18.3/120; solver-syntax emissions 137 vs 55). Combined R4+R5 across
  all 6 seeds: 230/720 masked vs 330/720 full (-16.7/120; solver-syntax
  emissions 270 vs 121).
  ([VERDICT MOE-GT-1-R4](RESULTS.md#L18861 "id:2026-08-04-verdict-moe-gt-1-r4-the");
  [VERDICT MOE-GT-1-R5](RESULTS.md#L18927 "id:2026-08-04-verdict-moe-gt-1-r5-confirmed");
  [AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026");
  [AMENDMENT MOE-GT-1-R5-REPRO-2026-11-30](RESULTS.md#L86702 "id:2026-11-30-amendment-moe-gt-1-r5-repro");
  [AMENDMENT MOE-GT-1-R4-R6-REPRO-2026-12-01](RESULTS.md#L86755 "id:2026-12-01-amendment-moe-gt-1-r4-r6").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] The effect is
  selection, not sparsity: at the identical 45.3% keep fraction, two
  random masks and one anti-demand mask each scored 0/120, so WHICH
  experts are kept separates non-trivial performance from total
  collapse. Generic sparsity contributed nothing measurable at that
  fraction. The three controls ran at seed 1234 and are not seed-paired
  to the R5 arms at seeds 111/222/333 (fence back-booked by AMENDMENT
  FRONT-PAGE-RECEIPTS-2026-10-13). **REPRODUCED WITH NARROWED SCOPE
  (2026-12-01):** faithful re-evaluation under the fail-closed oracle
  reproduced 0/120 for `random:0`, `random:1`, and `anti:0` on seed
  1234 (0 clean solves, 0 solver-syntax bypasses). Narrowed scope:
  non-zero math retention under 45.3% masking requires keeping
  demand-selected experts rather than random or anti-demand experts,
  but demand masking itself degrades performance relative to the full
  model on all 6 paired R4+R5 seeds (230/720 vs 330/720); the 0-vs-82
  unpatched crest contrast is retracted and R6 does not establish
  optimal expert selection or universal expert specialization.
  ([VERDICT MOE-GT-1-R6](RESULTS.md#L19108 "id:2026-08-04-verdict-moe-gt-1-r6-the");
  [AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026");
  [AMENDMENT MOE-GT-1-R4-R6-REPRO-2026-12-01](RESULTS.md#L86755 "id:2026-12-01-amendment-moe-gt-1-r4-r6").)
- [SINGLE-SEED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] At one unspent seed the
  argmax over masked fractions stayed at 45.3% (82/120 against a paired
  full model's 60), so the interior peak's LOCATION did not move the way
  the diet-dose optimum did; the 45.3-versus-50 margin of 7 on that seed
  is about 1.5 sigma on the 120-prompt gate and is not resolved by
  it. ([VERDICT MOE-GT-2-D1](RESULTS.md#L19225 "id:2026-08-04-verdict-moe-gt-2-d1-crest"); [VERDICT
  DIET-COND-SEED](RESULTS.md#L15615 "id:2026-08-02-verdict-diet-cond-seed-the-interior").)
- [SINGLE-SEED] [FORMAT-BOUND]
  [REGIME-SCOPED: measured deployment artifacts] The deployed router is
  domain-organized: decode-only expert coalitions at 45.3% keep have
  Jaccard 0.8013 between mathematics and mechanics and 0.5331 between
  mathematics and code, against same-filter within-domain split-half
  nulls of 0.9205, 0.8670, and 0.6364 — the code coalition sits below its
  own null. The ordering was registered before the runs from corpus
  prompt-token overlap (0.329 mathematics-mechanics versus 0.097
  mathematics-code). One seed per domain; tie-filled keep-set boundaries
  make every cross-domain Jaccard an upper bound. ([VERDICT
  MOE-GT-2-D2](RESULTS.md#L19254 "id:2026-08-04-verdict-moe-gt-2-d2-the"); [VERDICT MOE-GT-2-D3](RESULTS.md#L19294 "id:2026-08-04-verdict-moe-gt-2-d3-the");
  numbers corrected for the prompt-tail phase bug in [AMENDMENT
  GT2-REVIEW-2](RESULTS.md#L19648 "id:2026-08-04-amendment-gt2-review-2-three-seat").)
- [NULL] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] The beats-full crest did
  not transport to mechanics under either mask recipe: the decode-built
  physics mask returned pooled +3 against the +7 bar with signs 2/3, and
  the exclusion-matched pooled-built rescue arm returned pooled -59 with
  signs 3/3. The mechanics baselines spread 24-42 of 120 across seeds, so
  that arm was underpowered to resolve +7 in EITHER direction; the
  registered rescue prediction nonetheless inverted far outside any noise
  reading. ([VERDICT MOE-GT-2-D4-PHYS](RESULTS.md#L19340 "id:2026-08-04-verdict-moe-gt-2-d4-phys"); [VERDICT
  MOE-GT-2-D4-PHYS-B](RESULTS.md#L19528 "id:2026-08-04-verdict-moe-gt-2-d4-phys-b"); power fence in [AMENDMENT
  GT2-REVIEW](RESULTS.md#L19417 "id:2026-08-04-amendment-gt2-review-reviewer-pass-on").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] Coverage and recall do
  not predict the SIGN of masking's capability effect. On matched
  instruments the mechanics rescue mask reproduced the mathematics
  crest's readouts — open recall 0.9013 versus 0.9014, closed recall
  0.8838-0.8848 inside mathematics's 0.8822-0.8891, decode-demand
  coverage 0.8908 versus 0.8811 — while mathematics gained +14.7 and
  mechanics lost -59. Exclusion mass is therefore killed as a sufficient
  mechanism, and what the excluded experts COMPUTE is the remaining
  variable. ([VERDICT MOE-GT-2-D4-PHYS-B](RESULTS.md#L19528 "id:2026-08-04-verdict-moe-gt-2-d4-phys-b"); confound
  removal measured in [AMENDMENT GT2-REVIEW-2](RESULTS.md#L19648 "id:2026-08-04-amendment-gt2-review-2-three-seat");
  exclusion axis in [AMENDMENT GT2-EXCLUSION](RESULTS.md#L19482 "id:2026-08-04-amendment-gt2-exclusion-the-transport-null").)
- [SINGLE-SEED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] Cross-domain masks
  degrade severely without dying: a mathematics mask on the code gate
  scored 21/120 against that gate's 48, and a code mask on the
  mathematics gate 19/120 against 64, at 77.6-80.2% demand coverage —
  between random-45%'s 44.7% coverage and 0/120 and own-domain crest's
  90.1% and 76-87/120. What this establishes is that at least one
  INTERMEDIATE regime exists; the intervals between the measured points
  were never sampled, so no curve shape is claimed, and the surviving
  code rung under the mathematics mask was a lenient-checker artifact,
  leaving functional-versus-topical UNRESOLVED. ([VERDICT
  MOE-GT-2-D4-CROSS](RESULTS.md#L19378 "id:2026-08-04-verdict-moe-gt-2-d4-cross"); both demotions booked in
  [AMENDMENT GT2-REVIEW](RESULTS.md#L19417 "id:2026-08-04-amendment-gt2-review-reviewer-pass-on").)
- [SINGLE-SEED] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] A judge built only from
  readouts available at decision time — per-problem closed-loop recall,
  parse success, completion length, level — predicted which crest
  failures the full model rescues at held-out AUC 0.679 against a
  registered 0.60 bar and a tie-corrected level-only null of 0.450, and
  the two loudest features say the rescuable failures are MASK-CAUSED
  rather than problem-hard. The escalation spend bar is UNRESOLVED, not
  missed: at the single registered budget the judge recovered 31 solves
  against 36 needed, a 4.25-solve gap inside the 120-prompt fence,
  while sitting about 2.1 standard deviations above random escalation.
  ([VERDICT CHURN-JUDGE-1](RESULTS.md#L19614 "id:2026-08-04-verdict-churn-judge-1-auc-bar"); interpretation corrected
  in [AMENDMENT GT2-REVIEW-2](RESULTS.md#L19648 "id:2026-08-04-amendment-gt2-review-2-three-seat").)
- [SINGLE-SEED] [FORMAT-BOUND]
  [REGIME-SCOPED: measured deployment artifacts] The three measured
  coalitions share a core of 37.1 of 58 experts per layer against an
  independence null of 11.9, and the containment is class-like: 92% of
  the mathematics-code intersection also lies in mechanics. This is a
  desk computation on one demand log per domain with no mask arm run, and
  the three corpora share chat template, English prose, and expression
  emission — so the core could have been the generic decoding substrate
  rather than any symbolic or logical one. The discriminating arms have
  since run and killed that reading: the core is symbolic (proofs
  coalition contains 0.90 of it, plain prose 0.25, with prose routing
  through a nearly different expert population at 0.16-0.19 Jaccard).
  ([OBSERVATION GT2-CORE-0](RESULTS.md#L19718 "id:2026-08-04-observation-gt2-core-0-a-three"); [VERDICT
  MOE-GT-3](RESULTS.md#L19852 "id:2026-08-05-verdict-moe-gt-3-the-core").)
- [SINGLE-SEED] [FORMAT-BOUND]
  [REGIME-SCOPED: measured deployment artifacts] A
  second verbal corpus showed the verbal side is its own branch with its
  own shared base (prose-dialog Jaccard 0.72 vs 0.16-0.24 cross-branch,
  including the system-swapped arm;
  verbal core 48.5/58 per layer vs a 26.3 two-way independence null,
  nearly disjoint from the symbolic core at 0.095 Jaccard), and a
  system-prompt swap control priced the shared-prefix confound at
  ~0.05-0.10 Jaccard — too small to generate the branch separation. The
  core alone is dead on the math gate (0/120): necessary, not
  sufficient — and what restores capability above it requires
  verbal-branch residents (necessary, not sufficient; the recall
  reading is corrected in the bullets below).
  ([OBSERVATION GT2-CORE-0](RESULTS.md#L19718 "id:2026-08-04-observation-gt2-core-0-a-three"); [VERDICT
  MOE-GT-3](RESULTS.md#L19852 "id:2026-08-05-verdict-moe-gt-3-the-core"); [VERDICT MOE-GT-4](RESULTS.md#L19953 "id:2026-08-05-verdict-moe-gt-4-the-verbal")
  as corrected by [AMENDMENT MOE-GT-4-REVIEW](RESULTS.md#L20006 "id:2026-08-05-amendment-moe-gt-4-review-corrected");
  [VERDICT MOE-GT-4b](RESULTS.md#L20111 "id:2026-08-05-verdict-moe-gt-4b-the-branch").)
- [REPLICATED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] A structural 61.1% mask
  built as the union of the two branch cores loses to the paired full
  model at every seed tried: 55/48/42 of 120 against full baselines of
  64/73/60 — 3/3 negative, pooled deficit 17.3 solves, above the
  registered 5-15 band, so the first seed's 86% of full capability
  became 66% and 70% at fresh seeds (pooled 73.6%). Which experts are
  kept still costs real capability at 61% keep when the identity is
  wrong. ([VERDICT MOE-GT-5](RESULTS.md#L20179 "id:2026-08-05-verdict-moe-gt-5-neither-prediction"); [VERDICT
  MOE-GT-5b](RESULTS.md#L20267 "id:2026-08-05-verdict-moe-gt-5b-the-union"); ranges per [AMENDMENT
  DAY-CONSOLIDATION-0805](RESULTS.md#L20575 "id:2026-08-05-amendment-day-consolidation-0805-two-numeric").)
- [RETRACTED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] Above the symbolic
  core, what restores capability is demand recall, not expert class:
  matched-size random fills over the dead core (0/120 alone) scored
  51/36/48 at recall 0.749-0.763 against the verbal fill's 55 at
  0.729, killing the reading that the verbal base is specifically
  load-bearing for mathematics. CORRECTION, same day: that random
  pool was ~45% verbal-branch, so "random" fills carried verbal
  experts — clean verbal-EXCLUDED fills at matched 0.72 recall score
  0/120 and 7/120 against 16-55 for verbal-containing fills, and the
  recall ladder over random fills is non-monotone with widening draw
  spread. The verbal population IS load-bearing (necessary, not
  sufficient); recall is not the organizing variable either.
  Fences of the retracted reading: one seed, three draws; the union
  mask's edge over the random band's mean is inside the draw spread
  and unresolved; the registered per-answer degeneracy count was not
  collected. ([VERDICT MOE-GT-5c](RESULTS.md#L20414 "id:2026-08-05-verdict-moe-gt-5c-random-fill"); [AMENDMENT
  MOE-GT-5c-SCOPE](RESULTS.md#L20860 "id:2026-08-05-amendment-moe-gt-5c-scope-the"); [VERDICT
  MOE-GT-6](RESULTS.md#L20793 "id:2026-08-05-verdict-moe-gt-6-the-recall").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] Verbal-branch
  experts are necessary for resurrecting masked mathematics
  capability: fills that exclude the verbal branch at matched 0.72
  recall score 0 and 7 of 120 against 16-55 for fills that include
  it, math-extension coverage without verbal experts does not rescue
  (0.30 set-fraction coverage per the committed re-derivation,
  dead), and a recall ladder over
  random-identity fills is non-monotone with draw spread widening as
  recall rises — a 0.795-recall draw scores 9 while a 0.792 draw
  scores 66, at or above the paired full model's 64. Necessary is
  not sufficient: two arms fail with high coverage on every measured
  lens and stay open. The core-only baseline is 0/120 at three
  seeds. One gate seed, two draws per bin, and the exploratory
  coverage correlations (verbal-only 0.73-class against global
  recall 0.53) carry no causal claim beyond the registered
  exclusion contrast; the original desk Spearmans are demoted to
  unverified and the committed script is the lens authority.
  ([VERDICT MOE-GT-6](RESULTS.md#L20793 "id:2026-08-05-verdict-moe-gt-6-the-recall"); [AMENDMENT
  MOE-GT-6-LENSES](RESULTS.md#L21269 "id:2026-08-06-amendment-moe-gt-6-lenses-the").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] Expert IDENTITY, not
  any aggregate property of the keep-set, determines masked
  mathematics capability: with global recall pinned to the 0.72
  band and verbal-only coverage registered as the ladder variable,
  bin means are non-monotone (3.5 / 34.0 / 29.5 / 28.0 at coverage
  0.00 / 0.15 / 0.30 / 0.45) and within-bin draws matched on BOTH
  recall and coverage differ by 36-49 solves of 120 (15-v-53,
  5-v-54, 46-v-10). Both previously named recall-ladder anomalies
  dissolve into draw identity — fresh draws at the r80 point score
  75 and 48 against the booked 9. Coverage joins recall as a dead
  aggregate lens; the registered survival map forecloses any
  further aggregate-lens ladder and directs the thread to
  excluded-experts anatomy. Distinct-answer degeneracy tracks
  collapse (59-113 distinct of 120 on sub-20 arms against 118-120
  elsewhere) and is descriptive this rung. One gate seed, two draws
  per bin, tie-fill upper bounds travel.
  ([PRE-REG MOE-GT-7](RESULTS.md#L21304 "id:2026-08-06-pre-reg-moe-gt-7-the"); [VERDICT
  MOE-GT-7](RESULTS.md#L21521 "id:2026-08-06-verdict-moe-gt-7-p-null").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] Capability FOLLOWS
  a named expert-identity set under pinned aggregates: a symmetric,
  class-preserving exchange of the top-4-by-demand exclusive experts
  per layer per class (~8 of ~68 kept per layer) between the high
  and low draw of a matched bin — recall within the 0.72 band,
  verbal coverage exactly invariant by construction — moved 23-52
  gate solves per side and largely inverted the pair outcomes
  (low draws 15/5/10 rose to 55/57/59; two high draws fell 53->30
  and 46->11), pooled transfer 176 against a pre-registered bar of
  28 with 2/3 directional consistency. One anomaly is carried
  loudly, not claimed: one swapped high draw rose to 77, above the
  paired full model's 64; the direction later held at 3/3 gate seeds
  (pooled +30) WITHOUT licensing a beats-full claim — see the carrier
  bullet ([VERDICT EX1-C30-REPL](RESULTS.md#L22007 "id:2026-08-07-verdict-ex1-c30-repl-p-third"); [VERDICT
  EX1-C30-REPL-3](RESULTS.md#L22034 "id:2026-08-07-verdict-ex1-c30-repl-3-unresolved")). One gate
  seed; swapped sets derived from the frozen coverage-ladder draws;
  the bisection ladder (k=2, k=1) is the registered follow-up.
  **ORACLE-BYPASS NOTICE (2026-11-29):** full re-scoring confirmed 123
  of 289 booked `EX-ANAT-1` solves (42.6%) were SymPy-solver bypasses;
  booked solve counts do not stand under the restricted oracle.
  ([PRE-REG EX-ANAT-1](RESULTS.md#L21603 "id:2026-08-06-pre-reg-ex-anat-1-the"); [VERDICT
  EX-ANAT-1](RESULTS.md#L21639 "id:2026-08-06-verdict-ex-anat-1-p-follow");
  [AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] The carrier
  mechanism decomposes: named top-demand exclusive experts are
  PORTABLE (adding four per layer per class transforms weak
  keep-sets by +22 to +62 solves over count/class/coverage-matched
  random controls, pooled +113 against a pre-registered bar of 42),
  SATURATING (the same additions change strong keep-sets by -9 to
  +2), and REDUNDANT at depth two (strong sets hold their score
  under top-2-per-class removal even at reduced recall — the
  symmetric-swap "compensation" was genuine redundancy, not
  add-masking). Identity-selected additions are also UNIFORM where
  matched-random additions reproduce the draw lottery (48-73
  versus 8-79). A swapped set derived from two ~0.72-recall draws
  ran above its paired full model at three gate seeds (+13, +13,
  +4; pooled +30) but the third seed missed the per-seed fence and
  the discovery seed contaminates the pool — direction booked,
  beats-full NOT claimed; full-model baselines vary by gate seed
  (64/60/73), so mask-versus-full comparisons stay paired per
  seed. One gate seed for the arm batteries; the symmetric-swap
  claim localizes to the k=4 exchange. **ORACLE-BYPASS NOTICE
  (2026-11-29):** full re-scoring confirmed 188 of 601 `EX-ANAT-1B`
  solves (31.3%) and 385 of 984 `EX-ANAT-2` solves (39.1%) were
  SymPy-solver bypasses; booked solve counts do not stand under the
  restricted oracle.
  ([VERDICT EX-ANAT-1B](RESULTS.md#L21704 "id:2026-08-06-verdict-ex-anat-1b-p-follow"); [VERDICT
  EX-ANAT-2](RESULTS.md#L21943 "id:2026-08-07-verdict-ex-anat-2-p-portable"); [VERDICT
  EX1-C30-REPL](RESULTS.md#L22007 "id:2026-08-07-verdict-ex1-c30-repl-p-third"); [VERDICT
  EX1-C30-REPL-3](RESULTS.md#L22034 "id:2026-08-07-verdict-ex1-c30-repl-3-unresolved"); [DESK
  R-EMISSION-0](RESULTS.md#L21850 "id:2026-08-07-desk-r-emission-0-emission-and");
  [AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026").)
- [RETRACTED] [FORMAT-BOUND] [FREE-RUN-GATED]
  [REGIME-SCOPED: measured deployment artifacts] Two crest claims
  book at three fresh paired gate seeds each (the discovery pool
  quarantined): a keep-set derived by identity surgery from two
  ~0.72-recall draws beats the full model (+53 pooled, 3/3), and
  deleting a NAMED 80-expert carrier set — 1.3% of the bank, 98.7%
  keep — beats the full model (+55 pooled) and beats matched-rank
  random deletion (+27 pooled), 3/3 both. RETRACTED (2026-11-29,
  AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29): full re-scoring of all
  1,440 EX-FRESH answers under the restricted oracle confirmed that 285
  of 892 booked solves (32.0%) were SymPy-solver bypasses executed by
  parse_expr(..., evaluate=True) (diff/limit/integrate/Integral). Clean
  scores invert the swap-crest (112/360 vs full 157/360, -45, worse on
  all three seeds) and collapse the deletion-crest (155/360 vs full
  157/360, -2; loses by -28 to matched-rank random control 183/360).
  ([VERDICT EX-ANAT-3](RESULTS.md#L22353 "id:2026-08-07-verdict-ex-anat-3-neither-bar"); [DESK
  EX-ANAT-3-0](RESULTS.md#L22128 "id:2026-08-07-desk-ex-anat-3-0-the"); [VERDICT
  EX-FRESH](RESULTS.md#L22454 "id:2026-08-07-verdict-ex-fresh-both-crest-claims");
  [AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026").)
- [NULL] [REGIME-SCOPED: toy weight-space subjects] Training
  DIRECTION (forward versus reverse curriculum) is invisible to
  weight readers across every inspected representation while
  remaining loudly visible in function: single-row features from
  five surfaces (FFN gate, attention, up-projection, embeddings,
  norm gains) and cross-layer write-to-read alignment features
  (sampled rows and full spectra) all read at chance on 50 paired
  d64/L8 subjects with a protocol whose positive control reads
  trained-versus-random at ceiling. Weight-reader mining is closed
  pending a hypothesis that names why a new feature family could
  see composition order where the alignment cross-Gram cannot.
  ([VERDICT TENET-W1-S](RESULTS.md#L21574 "id:2026-08-06-verdict-tenet-w1-s-all-four"); [VERDICT
  TENET-W1-R](RESULTS.md#L21901 "id:2026-08-07-verdict-tenet-w1-r-both-arms").)
- [REPLICATED] [REGIME-SCOPED: deterministic integer battery] The
  deterministic integer birth is device-free at full scale: the
  1000-step multi-block anatomy and the real-diet bridge replay
  bit-identically on a second machine (all sixteen milestone
  losses, both final trajectory shas, the 15,909-to-12,518 plateau
  to the token; both machine legs execute on CPU — the same scope
  as the earlier device fence).
  ([VERDICT LOCKSTEP-A1/A2](RESULTS.md#L21460 "id:2026-08-06-verdict-lockstep-a1-a2-pass-on").)
- [SINGLE-SEED] [REGIME-SCOPED: deterministic integer battery] The
  real-diet plateau is mechanistically bracketed, single runs:
  constant learning rate REGRESSES at long horizons (12,518 to
  13,540 at 4000 steps — the decay law at diet scale), window
  count saturates at fixed parameters (32 and 64 windows land
  together near 14,680), and the schedule is the measured
  binder: decay bends the plateau 5.9% at 4,000 steps (11,777) and
  BREAKS it at 16,000 (9,821 = 21.5% below the anchor, bar was
  10%), while const-lr regresses further with horizon
  (15,045-15,320 at s16000) and neither params (31k-110k) nor
  windows moved the top corner toward the bar — joint scaling did
  not convert; the next lever is a decay ladder. Loss-level only,
  no capability reading attaches. ([VERDICT
  PLATEAU-BREAK](RESULTS.md#L21874 "id:2026-08-07-verdict-plateau-break-unresolved-as-registered"); [VERDICT
  P-STEP-BOUND-2](RESULTS.md#L21920 "id:2026-08-07-verdict-p-step-bound-2-the"); [VERDICT
  ENGINE-SCALE-1](RESULTS.md#L23673 "id:2026-08-09-verdict-engine-scale-1-neither-bar").)
- [SINGLE-SEED] [FORMAT-BOUND]
  [REGIME-SCOPED: measured deployment artifacts] With the full router
  available, mathematics routes 2.7%
  of decode demand through verbal-only experts and 75.4% through the
  symbolic core, so the verbal branch is not a normal path for
  mathematics; the masked arms measured a literal fallback that
  appears only once the symbolic extensions are removed. One decode
  trajectory; tie-fill upper bounds; recall shares are not comparable
  across demand-log axes. ([OBSERVATION
  GT-VERBAL-SHARE](RESULTS.md#L20298 "id:2026-08-05-observation-gt-verbal-share-when-free").)

## The clock-placement and deterministic-birth close

- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [TEACHER-FORCED] [FREE-RUN-GATED]
  [REGIME-SCOPED: specified diet and recipe] On Apple training runs, causal
  wide-Mod and digit-sum diet arms separated single-pass competence from
  external rewrite competence: clocks marked where the computation ran, not
  whether the task was solved. ([VERDICT FOURIER-2b](RESULTS.md#L12620 "id:2026-07-31-verdict-fourier-2b-clocks-follow-competence");
  [VERDICT FOURIER-3](RESULTS.md#L12750 "id:2026-07-31-verdict-fourier-3-the-algorithm-substitutes").)
- [SINGLE-SEED] [DEVICE-SCOPED] [FREE-RUN-GATED]
  [REGIME-SCOPED: deterministic integer battery] At n=1 NVIDIA control cell,
  the 120-prompt house gate could not resolve deltas below about five solves;
  this is a house methods fence, not a universal sampling theorem. ([VERDICT
  NIGHT-31-CUDA](RESULTS.md#L12697 "id:2026-07-31-verdict-night-31-cuda-controls-the").)
- [REPLICATED] [DEVICE-SCOPED]
  [REGIME-SCOPED: deterministic integer battery] A 200-step integer training
  trajectory reproduced across Apple CPU, NVIDIA CUDA, and the independent
  axiom C++ implementation; independent devices and implementation are the
  route. ([VERDICT DETERMINISTIC-BIRTH R2](RESULTS.md#L13255 "id:2026-07-31-verdict-deterministic-birth-r2-mini-a"); [RECEIPT R2 C++
  LEG](RESULTS.md#L13502 "id:2026-07-31-receipt-r2-c-leg-axiom-the").)
- [REPLICATED] [REGIME-SCOPED: deterministic integer battery] All sixteen
  pinned gravmoe trajectory hashes reproduced on a second machine; the route
  is an independent machine with a different CPU architecture, and both legs
  ran on CPU, so this is narrower than GPU transport. ([VERDICT
  GRAVMOE-P4-DEVICE](RESULTS.md#L14889 "id:2026-08-01-verdict-gravmoe-p4-device-the-entire"); [AMENDMENT
  P4-DEVICE-SCOPE](RESULTS.md#L15160 "id:2026-08-02-amendment-p4-device-scope-amends-verdict").)
- [REPLICATED] [REGIME-SCOPED: deterministic integer battery] Ten of those
  same pinned hashes reproduced inside axiom's independent C++ engine after
  one rounding-placement fix; the route is an independent implementation.
  ([VERDICT GRAVMOE-P4-LAB](RESULTS.md#L15015 "id:2026-08-01-verdict-gravmoe-p4-lab-the-gravmoe").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: deterministic integer battery] A
  reduce-to-one-expert parity gate cannot see the gate-backward rounding
  placement it was trusted to cover: the folded and pre-rounded forms are
  equal whenever a single expert routes, so only the cross-implementation
  hash pins could expose the defect. ([VERDICT
  GRAVMOE-P4-LAB](RESULTS.md#L15015 "id:2026-08-01-verdict-gravmoe-p4-lab-the-gravmoe").)
- [SINGLE-SEED] [REGIME-SCOPED: deterministic integer battery] At one seed
  and shape pair, every integer primitive in the battery's forward and
  backward chain returned bit-identical results on Apple MPS and on NVIDIA
  CUDA against CPU; this covers primitives only, and no pinned trajectory has
  been run on a GPU. ([RIDER on AMENDMENT
  P4-DEVICE-SCOPE](RESULTS.md#L15210 "id:2026-08-02-rider-on-amendment-p4-device-scope").)
- [SINGLE-SEED] [TEACHER-FORCED]
  [REGIME-SCOPED: deterministic integer battery]
  At n=1 seed and window set, softening only the query and key draws cut
  battery loss from 8883 to 2496; the earlier arm's booked 73% increase
  belonged to four other matrix families softened with them, retiring the
  peaked-attention reading. ([VERDICT QK-RESCOPE](RESULTS.md#L14658 "id:2026-08-01-verdict-qk-rescope-amends-verdict-qk").)
- [REPLICATED] [FREE-RUN-GATED] [REGIME-SCOPED: deterministic integer battery]
  Against a COND-only control on this diet, the softer query/key draw lifted
  TRAIN free-run solves from zero to two or three of eight at all three paired
  init draws on one device, while HELD-OUT solves stayed at zero throughout.
  That is a train-side gain at a low absolute level under one diet, not free-run
  capability. ([VERDICT QK-SEED3](RESULTS.md#L15462 "id:2026-08-02-verdict-qk-seed3-three-paired-init").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: deterministic integer battery]
  What that initialization removes is measurable before training: the share of
  zero attention probabilities at birth is about 0.89 without it and exactly
  zero with it at all three draws, so the train-side gain tracks the diagnostic
  rather than the seed. It leaves the held-out gap untouched, which the
  exposure-bias cells attribute to diet width. ([VERDICT QK-SEED3](RESULTS.md#L15462 "id:2026-08-02-verdict-qk-seed3-three-paired-init").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: deterministic integer battery]
  One-step scheduled sampling halved free-run token accuracy, 56 to 22 of
  140, and doubled teacher-forced loss, so the registered exposure-bias
  treatment missed its bar at this scale. ([NULL
  GRAVMOE-SS](RESULTS.md#L14703 "id:2026-08-01-null-gravmoe-ss-one-step-scheduled").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: deterministic integer battery]
  Four times the training steps and four times the parameters both failed to
  convert: the 825,984-parameter arm solved zero of eight where the
  208,192-parameter baseline solved two, so at this diet the residual
  free-run gap is neither compute nor capacity. ([VERDICT GRAVMOE-BRUTE,
  closing](RESULTS.md#L14986 "id:2026-08-01-verdict-gravmoe-brute-closing-brute-does"); [leg 1](RESULTS.md#L14856 "id:2026-08-01-verdict-gravmoe-brute-leg-1-neither").)
- [NULL] [FREE-RUN-GATED] [REGIME-SCOPED: deterministic integer battery]
  Masking the loss to the answer region removed the solves as well, two of
  eight to zero of eight, while format diagnostics stayed intact —
  parseability flat and termination improved — so the registered
  format-failure branch did not apply and the loss was capability, not
  formatting. ([VERDICT SOL-ADOPTION-1](RESULTS.md#L15081 "id:2026-08-01-verdict-sol-adoption-1-the-sol").)
- [MECHANISM-CONFIRMED] [TEACHER-FORCED]
  [REGIME-SCOPED: deterministic integer battery]
  A paired 8000-step arm diverged at constant learning rate
  and stayed bounded under integer decay, with both arms bit-identical until
  the first decay point; long integer runs measure the schedule unless decay
  is present. ([VERDICT GRAVMOE-BRUTE-B/C](RESULTS.md#L14936 "id:2026-08-01-verdict-gravmoe-brute-b-c-partial").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: deterministic integer battery] The
  activation clamp was an integer overflow guard for the norm's mean-square
  scaling, and the crash a raised clamp produced was an evaluation-order
  artifact: factoring the scale exactly removed it with every pinned
  trajectory unchanged. ([VERDICT GRAVMOE-BRUTE-B/C](RESULTS.md#L14936 "id:2026-08-01-verdict-gravmoe-brute-b-c-partial");
  [AMENDMENT RMS-HEADROOM](RESULTS.md#L15053 "id:2026-08-01-amendment-rms-headroom-amends-verdict-gravmoe").)

## The ignition ladder and diet refinement

- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: specified diet and recipe]
  Across four refinement grades of the same content, only the
  oracle-verified diet ignited on a width ladder at all: ignition width 56
  for the verified grade and none at any tested width for the polluted,
  duplicated, and token-shuffled grades. The vacuum control was the
  best-fed of the four after strict-encode filtering, so it failed for lack
  of structure rather than lack of exposure. One of the two ordering steps
  is resolved — the two degraded grades tie off the ladder, leaving
  pollution versus duplication untested, and the width 56 itself is
  threshold-fragile at a single seed.
  ([VERDICT METALLICITY-1](RESULTS.md#L27523 "id:2026-08-11-verdict-metallicity-1-p-metallicity-fires").)
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: specified diet and recipe]
  A freshly born architecture twin gated between the pre-registered bars,
  narrowing the growth premium to a few solves — under the resolution floor
  at one seed, so the premium is neither confirmed nor refuted by this cell.
  ([VERDICT GROW-DECOMP-1](RESULTS.md#L27494 "id:2026-08-11-verdict-grow-decomp-1-r5-cell").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: specified diet and recipe]
  Widening the logit vector changes sampled gate numbers even when the
  model is bit-identical. A virtual-token harness rebuilt at a wider
  vocabulary reproduced the stock model exactly — zero logit difference,
  identical argmax, every copied tensor equal — and still gated
  differently with no prefix present. The cause is the sampler, not the
  model: the eight appended zero-probability columns leave the
  distribution untouched but change how many random values the
  multinomial draw consumes, so one generator reused down a rollout
  desynchronizes from the second token onward. Single draws from a fresh
  generator agree in all 200 seeds tested; sequential draws do not.
  Neither a weights hash nor a logit comparison detects this, so gate
  numbers are comparable only across runs whose sampler saw the same
  number of categories.
  ([VERDICT SOFT-PROMPT-1](RESULTS.md#L27633 "id:2026-08-11-verdict-soft-prompt-1-instrument-invalid");
  [AMENDMENT SOFT-PROMPT-1-SAMPLER](RESULTS.md#L27693 "id:2026-08-12-amendment-soft-prompt-1-sampler-the").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search]
  The fast wave-verifier's old parity ship bar is retired with cause:
  its 10 "accept flips" are the OLD doit-based oracle falsely
  rejecting ~8% of corpus-true rows it cannot solve, probed directly
  (two flipped rows, old oracle False on both); zero flips in the
  unsound direction, and the fast path runs 31.5x faster (600.4 s ->
  19.1 s, n=1 CPU receipt). Soundness stays held by the vendored
  167/167 Phase D replay. ([VERDICT
  VERIFY-FAST-BAR-RETIRED](RESULTS.md#L27754 "id:2026-08-13-verdict-verify-fast-bar-retired-the").)

- [SINGLE-SEED] [ONE VEHICLE] A 19M birth teed every 900 optimizer
  steps with Adam state on disk shows per-step weight speed decaying
  ~100x monotonically (1.06e-4 -> 1.0e-6 mean ||dW||/step over
  15,420 steps) with a NARROW per-milestone speed distribution — the
  settling is collective, not a fast/slow neuron split, and Adam's
  exp_avg momentum is a visibly different velocity (spikes early,
  decays slower). Schedule-driven by construction (OneCycle);
  portrait-only, no capability read. ([OBSERVATION
  PHASE-PORTRAIT-1](RESULTS.md#L27800 "id:2026-08-13-observation-phase-portrait-1-a-19m").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] At n=1 (the phase19m
  birth, SEED=2, Mac MPS), capability LEADS weight-space settling:
  the standard 120 gate over all 18 step-milestones rises 0 -> 64
  with Spearman rho 0.979 vs step, reaches 90% of final capability
  at step 10,800 while per-step weight speed is still ~10x above its
  floor, and the final decade of speed decay (12,600 -> 15,300) buys
  ~1 solve. Co-movement, not cause (OneCycle drives both).
  Exploratory rider: L4 is strictly the worst gate level at every
  milestone from m001800 on — the generator's intended difficulty
  ladder disagrees with measured difficulty at L4. ([VERDICT
  CAP-V-TRAJ-1](RESULTS.md#L27909 "id:2026-08-13-verdict-cap-v-traj-1-all").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] At n=1 (phase19m
  m015300, Mac MPS), prompt LENGTH does not carry the L4 gate dip:
  L6 problems are 1.4x longer than L4 (median 81.5 vs 57.5 tokens)
  yet score marginally more (8 vs 7), and the pooled within-level
  rho(length, solved) = -0.2997 sits a knife-edge inside the -0.30
  bar (a real but modest length effect, disclosed as such). The L4
  shape family stays under-crystallized relative to its length
  across three lineages (6/24, 8/24, 7/24). ([VERDICT
  LENGTH-VS-L4-1](RESULTS.md#L28050 "id:2026-08-13-verdict-length-vs-l4-1-both").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] The L4 gate dip is a
  first-step recognition failure: on m015300, 16/17 L4 failures
  emit ZERO oracle-valid steps (ply-0 death, no wandering) while
  all 7 solves finish in 1-3 plies from clean f'(g)*fn(g) surfaces
  — all-or-nothing first-ply pattern recognition, not chain
  management or depth exhaustion. ([OBSERVATION
  L4-PLY0-1](RESULTS.md#L28104 "id:2026-08-13-observation-l4-ply0-1-the-l4").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] OneCycle DIRECTION
  is a non-factor at 19M/gen4 (scheduler-law correction, AMENDMENT
  WRITER-INTERVENTION-SCHEDULER-LAW RESULTS.md#L73710: the backward
  birth's SequenceLR also held beta1 at 0.9 where stock OneCycle cycles
  it 0.95 -> 0.85 -> 0.95, so the contrast is LR direction plus beta1
  law): a birth with the lr sequence played
  backwards (anneal-first, warm-last; peak at step 14,957/15,420)
  gates 62/120 vs the standard run's paired 64 — inside 1.5 sigma —
  and reproduces the L4=7 dip exactly (schedule-direction-invariant,
  supporting the structural L4 reading). House prior predicted
  25-50; wrong by ~15 solves. ([VERDICT
  BACKWARD-SCHEDULE-1](RESULTS.md#L28261 "id:2026-08-13-verdict-backward-schedule-1-bar-2").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] Half-schedule
  training is FREE at 19M/gen4: the full OneCycle shape compressed
  to 50% of steps gates 60/120 vs the standard 64 (inside 1.5
  sigma) at half the tokens and wall, and BEATS matched-steps
  truncation (51) by 9 — the anneal tail's shape, not step count,
  does the polishing; 30% compression breaks (49). L4 prints 7/24
  in every full-shape arm across three independent births and drops
  only with exposure (3/24 at 0.3x) — schedule-invariant,
  exposure-sensitive. ([VERDICT
  COMP-LADDER-1](RESULTS.md#L28315 "id:2026-08-13-verdict-comp-ladder-1-bars-1").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] Training has an LR
  ABSORPTION FLOOR (~2-4e-5 at 19M/gen4, ~10% of max_lr): the
  backwards birth's capability curve is DEAD for a full quarter
  (0/120 through step 2,700, lr <= 2.3e-5), takes off once lr
  clears ~4e-5, builds to 48/120 without ever needing peak lr
  (M-STEPS fires), and takes a transient 12-solve dip in the
  highest-lr era that heals by the endpoint. The LLMUE pilot's
  preserved-without-growing null (LR 1e-5) is the same floor from
  the metabolic side. ([VERDICT
  CAP-V-TRAJ-2](RESULTS.md#L28421 "id:2026-08-13-verdict-cap-v-traj-2-bar").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND]
  [REGIME-SCOPED: specified diet and recipe]
  Zero training loss is arithmetically impossible
  on the gen4 diet: it is a one-to-many function — 4,356 prompts
  map to >= 2 distinct valid next steps (25,916 rows, 15.7% of the
  diet), putting an irreducible cross-entropy floor of >= 0.174
  nats/row under any model at any capacity. Plateau detectors must
  trigger on improvement-rate, never absolute loss. ([OBSERVATION
  DIET-AMBIGUITY-1](RESULTS.md#L28562 "id:2026-08-13-observation-diet-ambiguity-1-zero-training").)

- [NULL] [FORMAT-BOUND]
  [REGIME-SCOPED: measured deployment artifacts]
  The uniform-deletion control closes the router over-inclusion
  question the narrow way: neither primary bar fires — deleting 80
  uniform-random experts from the 30B bank is neither consistently
  helpful (+19 and -1 pooled across two independent draws, one in
  the pre-named dead zone) nor cleanly confined, while the
  rank-matched deletion's +28 reproduces exactly and top-80-by-
  demand deletion costs -26 with a booked 9.56% recall confound.
  Over-inclusion stays claimed at the carriers' rank class only;
  draw-to-draw spread missed the variance-dominates bar by one
  solve. **ORACLE-BYPASS NOTICE (2026-11-29):** scored under the
  unpatched SymPy `Problem.check()` oracle; clean re-scoring of the
  single rank-matched draw `ex3_del_rand0` shows closed-form accuracy
  gains/losses of 6 vs 7 (-1 net), with the apparent +26/+28 shift
  driven by solver-string formatting
  ([AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026")).
  ([VERDICT EX4-UNIF](RESULTS.md#L28597 "id:2026-08-13-verdict-ex4-unif-neither-primary-bar").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] Data ORDER at
  birth is not free: a fixed easy-to-hard curriculum (levels
  blocked in the measured capability order) gates 54/120 v the
  shuffled control's 64 at matched init and schedule — a 10-solve
  cost, with validity down 13 points and L4 falling to 3/24, the
  same value the 0.3x-compression arm produced. The plateau-gated
  arm read -1 only because its pinned constants admitted every
  level by step 2,600 (the pre-named "always admits" branch), so
  it was ~83% a stock stream. Schedule direction commutes; data
  order does not. ([VERDICT CURRICULUM-1](RESULTS.md#L28680 "id:2026-08-13-verdict-curriculum-1-p-order-hurts").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND]
  [REGIME-SCOPED: measured deployment artifacts]
  The uniform-draw split in the EX4 battery is not carrier-class
  contamination: both draws overlap the carriers' rank windows
  near-identically (16 v 18 of 1,080 slots, desk-deterministic),
  eliminating that candidate; the draws separate instead on summed
  demand deleted, and battery-wide the demand-vs-gate shape is
  non-monotone (51k demand deleted reads -1, 77k reads +19, the
  rank-matched 117k reads +28, the top-ranked 452k reads -26) — a
  two-draw direction, no claim. ([OBSERVATION
  EX4-COMPOSITION-1](RESULTS.md#L28840 "id:2026-08-14-observation-ex4-composition-1-the-carrier").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] The curriculum
  mirror arm settles the direction question and unsettles the
  mechanism: hard-first level-blocked order gates 37/120 v the
  shuffled control's 64 and easy-first's 54 — order is harmful in
  BOTH directions, with validity falling in the same order
  (62.01 to 49.12 to 32.62). Neither registered mechanism bar
  fired: L3 fell 8 (the lr-placement direction) while L4 stayed
  at 3/24 despite streaming into the high-lr era (the structural-
  scar direction), so each candidate explains one tail and
  neither books. Shuffled interleaving is the measured optimum of
  the three orders tested on this line. ([VERDICT
  REV-LADDER-1](RESULTS.md#L28872 "id:2026-08-14-verdict-rev-ladder-1-neither-mechanism").)

- [NULL] [FORMAT-BOUND] The first checkers instrument cell repeats
  the T-count day-one lesson, now 2-for-2 on new domains: bounded
  search (2,000 nodes) ties greedy material on a win-in-20
  classification over 200 six-piece positions (92.0% v 88.0%,
  inside the registered +-5 null band) — and the anatomy indicts
  the bar itself: the constant predictor scores 90.5% on the
  skewed label, above one arm and within 1.5 points of the other,
  while the arms fail in opposite directions (proof-based search:
  0 false alarms, 3/19 wins proved in budget; material: 18/19
  wins seen, 23 false alarms). Instrument-scoped; no game claim.
  ([VERDICT CHECKERS-0](RESULTS.md#L29048 "id:2026-08-14-verdict-checkers-0-p-greedy-wins").)

- [SINGLE-SEED] [REGIME-SCOPED: house crystals] The one-swap
  discriminator inverts the house prior and names the curriculum
  mechanism: moving L3 from sixth to second in the hard-first
  ladder lifts L5+L6+L7 from 19 to 25 solves at UNCHANGED
  positions for those levels (the registered foundation bar
  fires — early easy data lifts the levels it precedes), while
  L3's own prime schedule placement leaves its cell below the
  placement bar (17 v 21 threshold). Order damage follows what
  PRECEDES a level; the arm still books the third direction of
  order harm (45 v the shuffled 64). ([VERDICT
  SWAP-LADDER-1](RESULTS.md#L29096 "id:2026-08-14-verdict-swap-ladder-1-p-foundation").)

- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe]
  Interleaving 6,000 rule-tagged engine one-ply atoms into the
  stock stream at matched compute lifts the gate 64 to 73 (past
  the 7-solve resolution) and the L4 cell 7 to 12 — a lineage
  record, exactly the cell L4-PLY0-1 located as a first-ply
  recognition deficit. Both bars fired at knife-edge values (73
  v 72 threshold; 12 at threshold); replication and dose ladder
  owed. The constructive inversion of the order arc: supply the
  foundation, don't reorder it. ([VERDICT
  ATOM-DIET-1](RESULTS.md#L29250 "id:2026-08-14-verdict-atom-diet-1-both-bars").)

- [REPLICATED] Axiom's IV6 bindings land bit-exact against their
  registered acceptance: PyRand matches CPython 3.12 random.Random
  element-wise over 16 house seed shapes (string and big-int) and
  all bound methods, count_ops matches sympy 1.14 on 204/204
  identical-sstr expressions, predecessors gains its {rows,
  expired} flag, and compile-time GIT_SHA/BUILD_TIME attrs
  downgrade the dual-.so hazard to a one-attr check. One envelope
  limit: getrandbits(k>64) raises where CPython allows any k.
  ([VERDICT AXIOM-IV6-ACCEPT](RESULTS.md#L29337 "id:2026-08-14-verdict-axiom-iv6-accept-pyrand-count").)

- [REPLICATED] Axiom's IV7 batch exposes all six ranked
  counter-book primitives and every one re-derives exact
  house-side: replay_verify discriminates real from bogus
  histories, RNS/CRT round-trips arbitrary-precision rationals
  against fractions.Fraction with honest ok=False on exhausted
  moduli, the 61-bit prime ladder regenerates, anchor-v2 counters
  read out (ledger correctly fenced to probe builds), wide
  accumulators match big-int references at 81-bit sums with a
  single RoundHalfAway placement, and sha256 matches hashlib. One
  semantics finding relayed: LeanCert eligible=True is a lexical
  pre-filter, not a provability verdict — non-ring identities
  (sin^2+cos^2, exp*exp-negative) emit certs that will fail `by
  ring`; Lean itself must stay the final rejector.
  ([VERDICT AXIOM-IV7-ACCEPT](RESULTS.md#L29417 "id:2026-08-14-verdict-axiom-iv7-accept-all-six").)

- [REPLICATED] [REGIME-SCOPED: specified diet and recipe] The
  one-ply atom diet's gate lift replicates across birth seeds at
  matched 15,420-step horizon: paired stock-v-atoms births at
  seeds 3 and 4 both read 64 v 70 (+6 each, mean +6, zero harms),
  and the atoms arm's L4 cell reads 12 at every seed tried
  (12/12/12 over seeds 2-4) while stock L4 wobbles 7/6/8 — the
  diet pins first-ply recognition, seed-invariantly at this dose.
  Magnitude is one resolution unit from the 7-solve bar so it
  stays modest-confidence; direction is positive at every seed
  with both registered bars firing cleanly (no knife-edge this
  time). Dose and rule generality still unmeasured.
  ([VERDICT ATOM-DIET-LADDER-1](RESULTS.md#L29465 "id:2026-08-14-verdict-atom-diet-ladder-1-the").)

- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe] The
  one-ply atom effect does not transport across emitters at
  matched dose: axiom-emitted atoms (IV7 emit_chain, sympy
  re-verified) deliver +2 and a stock-level L4 where sympy-emitted
  atoms delivered +6 and L4 12, at identical dose, seed, horizon,
  and interleave mechanics — the registered emitter-tie bar missed
  and EMITTER-DIVERGES booked. Within the axiom family the dose
  response is monotone (64/66/72 at 1/3.5/7% nominal) with no
  flooding scar; WHAT the atoms are (rule mix, answer forms,
  survivor censoring) carries a large share of the effect, and the
  rule-ablation rung inherits a ranked hypothesis list.
  ([VERDICT ATOM-DOSE-LADDER-1](RESULTS.md#L29662 "id:2026-08-15-verdict-atom-dose-ladder-1-emitter").)

- [NULL] Attaching the branch distribution to the diet's 15.7%
  conflicted rows (trie soft targets at branch tokens, same rows
  and compute) moved nothing at 19M: valid-set mass +0.0033
  against a +0.05 bar and a within-noise gate reading — the
  pre-registered REFUTED-IF triggered. The model already parks 63%
  of its teacher-forced mass on the valid-answer sets after plain
  one-hot training, so the ambiguity floor is a loss-metric
  property, not a recoverable capability tax at this recipe.
  ([VERDICT SOFT-NEXT-1](RESULTS.md#L29733 "id:2026-08-15-verdict-soft-next-1-refuted-at").)

- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe] The
  heurisch-ablation test of the emitter-divergence suspect list
  fires its carrier bar at exactly the threshold: removing the
  2,782 i_heurisch rows from the frozen sympy atom shard costs 3
  L4 solves against a dose-matched random control (L4 8 v 11, 68
  v 72 total), and the fire lands AGAINST the level-mix gradient
  (the ablated shard is the L4-richer one, 43.85% v 38.81%).
  Direction-grade only: one seed, knife-edge delta on a
  24-problem sub-scale. Rider: 3,218 random sympy rows read 72 —
  at or above the full 6,000-row shard's 70 at this seed.
  Receipt caveat: both receipt rows mislabel the emitter field
  (hardcode inherited from the dose driver); corrections booked
  in the verdict. ([VERDICT RULE-ABLATE-1](RESULTS.md#L29916 "id:2026-08-15-verdict-rule-ablate-1-rule-carrier").)

- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe]
  Collapsing the 25,852 conflicted rows into one weighted
  soft-target row per group (13% diet cut, matched epochs) holds
  the gate as a non-inferiority result (soft 64 v control 62,
  within run noise) while cutting 12.96% of steps — but the
  Python soft-correction loop adds +3.58% per step, so wall-clock
  saved lands 9.84% and the pre-registered 10% AND-bar NO-FIREs
  at knife-edge. Rider with a standing fence attached: mps fp32
  training is run-level NONDETERMINISTIC at fixed seed (paired
  20-step probe, different weight hashes), so cross-RUN weight-sha
  identity is never again a precondition on Mac; paired in-run
  arms remain valid. ([VERDICT SOFT-SPEED-1](RESULTS.md#L30064 "id:2026-08-15-verdict-soft-speed-1-quality-holds");
  amendment L29985.)

- [NULL] [REGIME-SCOPED: specified diet and recipe]
  Shared-prefix (tree) training has no room on the stock diet: an
  exact census puts the reuse ceiling at 4.48% of token-linear
  FLOPs and 1.91% of attention FLOPs (4,274 conflict groups,
  25,588 rows, prompts short and branches whole-answer) — the
  rung dies before implementation, and the idea is parked for
  future tree-shaped data (search trajectories, rollouts) where
  shared prefixes dominate the sequence.
  ([OBSERVATION TREE-CENSUS-0](RESULTS.md#L30033 "id:2026-08-15-observation-tree-census-0-shared-prefix").)

- [NULL] [REGIME-SCOPED: specified diet and recipe]
  The gradient/data-worth atlas (end-of-training signatures,
  frozen 7-metric set) fails its
  pre-registered retrodiction gate: no metric ranks i_heurisch
  above the non-heurisch remainder on the L4-failure column (raw
  cosine 0.244 v 0.287; the R1 sympy-v-axiom leg passes 4 of 5
  metrics), and the pre-declared L6 falsifier fires against the
  atlas — a 0.094 cosine gap between families whose L6 gate cells
  tied 9/9, tracking a 2.9x shard-composition difference. The
  atlas ranks by composition, not capability-worth; instrument
  dead in this metric set, BASICS-DIET runs unshaped. Riders: the
  no-gradient surface-kNN control gets the passing leg WRONG
  (gradient cosine added real signal there); i_heurisch is the
  most internally redundant family measured; forward/backward mps
  signatures repeat at 1.000000 same-process.
  ([VERDICT GRAD-MAP-0](RESULTS.md#L30127 "id:2026-08-15-verdict-grad-map-0-retrodiction-gate").)

- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe]
  The stock diet already states algebra explicitly — 29,988 bare
  symbolic rows, 18.2% of rows and 21.3% of tokens, five named
  families at 6,000 rows each — while arithmetic appears on 12
  incidental rows (0.01%), none of them a division. Held-out
  probing at three frozen checkpoints puts arithmetic at a floor
  (0.00-0.83% pass@1, 1.7-3.3% pass@8) beneath a resident algebra
  family that is itself weak (7.5-10.8% pass@1), and the counted
  failure mode names the mechanism: 68-76% of expand misses carry
  the correct x**2 and constant coefficients with only the cross
  term wrong — the one coefficient that requires arithmetic
  rather than copying. Basics rungs should target arithmetic, not
  algebra.
  ([OBSERVATION BASICS-CENSUS-0](RESULTS.md#L30259 "id:2026-08-15-observation-basics-census-0-basics-probe").)

- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe]
  2,545 one-ply arithmetic rows at 1.54% dose lift standalone
  arithmetic from a 1.67% floor to 61.67% pass@8 (34.17% pass@1
  from zero) at a -2 gate dent that is inside same-seed run noise
  — but the transfer rider is FLAT: the model that now multiplies
  standalone still misses the cross term inside (ax+b)(cx+d) at
  the control rate (72/108 v 79/108), while the near-format
  numeric-sum arm rises 17.5 to 26.67. Learning radiated by
  format distance, not by operation: arithmetic competence is
  format-local at this dose, the first measured datum for the
  format-as-routing frame. Scoped to small-integer operands.
  ([VERDICT BASICS-DIET-1](RESULTS.md#L30467 "id:2026-08-15-verdict-basics-diet-1-both-bars").)

- [NULL] [REGIME-SCOPED: specified diet and recipe] Stating the
  cross-term computation as its own step INSIDE the expand format
  (2,600 xexp/xstep rows, 1.6% dose) does not install it either:
  cross-term repair is zero (conditional ends-right-middle-wrong
  87.9% control v 89.2% treatment, flat; the raw +11 is a
  denominator effect), expand pass@8 moves +2.5 points against a
  +10 bar, the decomposed route is NEVER emitted on expand
  (intermediate-form 0), and the only behavioral change is
  unevaluated-product emission leaking into bare arithmetic
  (canonical arith 2.5% -> 0%). With BASICS-DIET-1's standalone
  arm, both sides of the format edge are now measured and the
  failure survives both — the live variables narrow to
  supervision grain and dose. Gate no-harm holds (70 v 72, inside
  run noise). ([VERDICT XTERM-DIET-1](RESULTS.md#L30682 "id:2026-08-16-verdict-xterm-diet-1-both-primary"); [RIDER XTERM-DIET-1-DECOMP](RESULTS.md#L30656 "id:2026-08-16-rider-xterm-diet-1-decomp-the").)

- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe] Engine
  successors can recover an action label for only 47.58% of stock
  diet rows (4,000-row census, thresholds committed pre-count) —
  the engine-only free-labels premise dies at a knife-edge KILL —
  but the four non-expand algebra families sit at 0-13% solely
  because their ops are outside the engine's move vocabulary
  while carrying their labels verbatim in the think field; the
  union lifts coverage to 65.8%, pricing the policy rung as a
  re-emission pass. Anatomy names a hard floor: some rows
  materialize integration constants from chain context
  (Integral(0, x) -> "+ 4"), so their labels are not computable
  from cur alone — a label-timing violation inside the stock
  diet. Counts are lower bounds (canonical-string match; sample
  sigma ~0.8 points puts 47.58 v 50 in the threshold region).
  ([OBSERVATION RULE-POLICY-0-CENSUS](RESULTS.md#L30806 "id:2026-08-16-observation-rule-policy-0-census-engine").)

- [SINGLE-SEED] [REGIME-SCOPED: specified diet and recipe] The
  emitter divergence has two named, countable mechanisms: on the
  same integrands the two emitters serialize the same mathematics
  differently 75.5% of the time (axiom's ascending-degree order,
  parenthesized unary minus, **-1 for division — a different
  answer dialect; math disagreement 0/261), and the axiom farm's
  8s L4 wall censored a real solvable band, 15.2% of successes
  spread across 8-59s with no gap, refuting the recorded
  bimodality claim — the shard's L4 rule mix is speed-biased by
  construction. Both desk thresholds were committed pre-count; a
  farm-time normalization pass is priced as the ATOM-NORM arm.
  Sample-scoped; censored-band composition unmeasured.
  ([OBSERVATION ANSWER-FORM-0 + CENSOR-0](RESULTS.md#L30869 "id:2026-08-16-observation-answer-form-0-censor-0").)

- [RETRACTED] [REGIME-SCOPED: measured deployment artifacts] A frontier
  MoE expert layer (V4-Flash layer 22, 256 experts, 6.44B weights)
  was compressed from STREAMED WEIGHTS ALONE — ephemeral
  byte-range fetch, disk residence one expert, zero teacher
  forward passes and zero calibration data — but the first
  execution scores NOTHING: two independent auditors found three
  blockers (a revision literal asserted nowhere while fetches
  resolved a moving pointer; two of five arms never serialized,
  with the scalar baseline over budget by its own frozen format;
  and every arm but one decoded at fp32 while billed fp16, which
  for residual VQ means later stages trained on residuals the
  artifact cannot reproduce), so all three registered bars book
  UNRESOLVED. The provisional table is retained as prior only
  (width-32 VQ 0.350 pooled Frobenius v 2-bit scalar 0.770 v
  low-rank 0.81-0.85), with the direction of the precision defect
  named: the low-rank arms were given more precision than they
  paid for and still lost. Repairing the measurement cannot
  rescue the scalar bar, because that arm is structurally
  inadmissible rather than mis-measured.
  ([OBSERVATION STREAM-WDISTILL-0-EXEC1](RESULTS.md#L31394 "id:2026-08-16-observation-stream-wdistill-0-exec1-the");
  [AMENDMENT -REPAIR-SCOPE](RESULTS.md#L31480 "id:2026-08-16-amendment-stream-wdistill-0-repair-scope").)

- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  Low-rank factorization of a frontier MoE expert layer, derived
  from streamed weights alone (zero teacher forwards, zero
  calibration data, disk residence one expert), does not pay at 2x
  compression, and a LACK OF LOW-RANK STRUCTURE is not the reason. Sharing one basis across 256 experts buys 3.6x the
  rank (1075 v 296) for 0.37% less pooled Frobenius error against
  a registered 10% bar. But capture efficiency against a
  uniform-random subspace of equal rank in the same ambient space
  reads 4.678x for PRIVATE per-expert bases at rank 296 — a flat
  spectrum would give 1.0 at every rank, so the experts are
  individually anisotropic. Cross-expert MISALIGNMENT is the
  leading explanation for why sharing then pays so little, but it
  is NOT yet measured: the efficiency statistic is rank-dependent
  (on one fixed spectrum with no coordinate change it falls 9.75x
  to 3.24x between those two ranks), so the shared basis's 1.307x
  at rank 1075 is confounded. The rank-matched C@296 v D@296
  reading, registered and unrun, is what separates them. The
  gauge-control arm's 1.067x is close to the uniform-random
  expectation, consistent with the gauge prediction, and is a
  convergent post-hoc statistic on that same arm rather than
  independent evidence. Capture figures are a PROXY
  (1 - rel_frobenius^2, exact only for an orthogonal projector;
  fp16 bases hold it to ~1e-4). Every low-rank arm has
  higher error than an inadmissible near-budget 2-bit scalar
  reference (19 bytes over, so that comparison is DESCRIPTIVE and
  the registered scalar bar is UNRESOLVED). Weight space only, one
  layer, n=1, no capability claim.
  ([VERDICT STREAM-WDISTILL-0-AUDIT-REPAIR](RESULTS.md#L31908 "id:2026-08-16-verdict-stream-wdistill-0-audit-repair");
  [AMENDMENT -READING-2](RESULTS.md#L32133 "id:2026-08-16-amendment-stream-wdistill-0-reading-2");
  [AMENDMENT -READING-3](RESULTS.md#L32229 "id:2026-08-16-amendment-stream-wdistill-0-reading-3").)

- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] A fair
  scalar baseline erases the apparent width-32 VQ advantage on the
  V4-Flash layer-22 experts, and the ladder attributes the whole
  EXEC1 gap: ternary-in-a-2-bit-field wastes 17.7%, scalar cell
  design buys 42.7%, and vector coding at width 4 buys a further
  13.3% (BAR 2 fires) while wider residual stacks give it all back —
  W32 is indistinguishable from the globally optimal 4-level scalar
  (REFUTED-IF triggers; no locality signal at this rate, natural v
  shuffled indistinguishable). Weight space only, one layer, E8M0
  block-128 convention.
  ([VERDICT STREAM-WDISTILL-0S](RESULTS.md#L32372 "id:2026-08-16-verdict-stream-wdistill-0s-bar-1").)

- [SINGLE-SEED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts]
  The expert-codec ranking measured at V4-Flash layer 22
  is depth-stable: at all five sampled depths {2,12,22,33,42} of 43,
  width-4 VQ beats the optimal scalar, wider stacks lose it back,
  and shuffled twins sit within 2.5e-4 of natural — while layer 42
  is uniformly harder to compress under the same ordering. v2
  prototype instrument, descriptive class, one model/revision;
  licenses building the whole-model pass, claims nothing about it.
  ([OBSERVATION STREAM-WDISTILL-CENSUS-0](RESULTS.md#L32485 "id:2026-08-17-observation-stream-wdistill-census-0-registered").)

- [SINGLE-SEED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts]
  The GPU streaming harness reproduces the Mac instrument at full
  population: across all 11 arms on 256 experts, worst VQ-arm
  disagreement 3.85e-4 relative (13x inside the pre-look bound),
  worst scalar 3.03e-9, at a 7.45x harness-level wall-clock ratio
  (shard cache + CUDA + implementation bundled, never a device
  comparison). Cross-device qualification only; the same-device
  promotion gate remains unrun.
  ([OBSERVATION STREAMWD-V2-QUALIFICATION](RESULTS.md#L32527 "id:2026-08-17-observation-streamwd-v2-qualification-full-256").)

- [SINGLE-SEED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts]
  The width-4 vector-coding advantage is not a V4-expert artifact:
  on Qwen3.8-27B's dense bf16 FFN (layer 32 of 64) W4 beats the
  DP-optimal 4-level scalar by 14.3% relative, the rate-matched
  width inversion and the locality null both transport — while the
  scalar ladder INVERTS (ternary beats 4-level uniform, reverse of
  V4; cause unmeasured). Descriptive, one layer, one model,
  rankings only.
  ([OBSERVATION QWEN-STREAM-PROBE-0](RESULTS.md#L32578 "id:2026-08-17-observation-qwen-stream-probe-0-the").)

- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  Qwen3.8-27B's weight budget closes on a 10GB card: FFN — the
  family where width-4 VQ is measured — is 61.6% of all 27.8B
  parameters, text-only at the 2.0625 bpw payload rate is
  6.56 GiB, and even doubling every non-FFN family's rate lands
  ~8.9 GiB. The binding unknown is the linear-attention family
  (20.0%, no codec measurement). Exact shard-header census, one
  revision, bytes only, no compression or latency measured.
  ([OBSERVATION QWEN-BYTE-CENSUS-0](RESULTS.md#L32618 "id:2026-08-17-observation-qwen-byte-census-0-exact").)

- [SINGLE-SEED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts]
  Scalar alphabet choice is distribution-bound and the DP re-derives
  it automatically: Qwen's dense bf16 weights are zero-concentrated
  under max-anchored block scaling (80%+ of normalized mass below
  1/3; ternary parks 92-94% on its zero level) so ternary beats
  4-level uniform there, while V4's dequantized experts show the
  reverse — and the DP-optimal 4-level alphabet votes for the
  mechanism by placing two near-zero levels itself. Codec ordering
  (W4 best, wider worse) is depth-stable 4/4 sampled Qwen layers.
  Descriptive, rankings and mass fractions only.
  ([OBSERVATION QWEN-FFN-CENSUS-0](RESULTS.md#L32655 "id:2026-08-17-observation-qwen-ffn-census-0-the").)

- [SINGLE-SEED] [DEVICE-SCOPED]
  [REGIME-SCOPED: measured deployment artifacts]
  Qwen3.8-27B weight space is codec-homogeneous: all nine
  representative tensors across linear-attention, full-attention,
  embeddings, and LM head reproduce the FFN pattern (W4 beats the
  optimal scalar by ~11-12% at 2 bits; 4 bits cuts error ~3.2x;
  16-level DP scalar edges stacked VQ at 4 bits on every tensor) —
  no fragile family exists in weight space, so the whole-model rate
  table is a pure allocation decision that only the frozen
  functional eval can refine. Descriptive, one layer per attention
  family, weight space only.
  ([OBSERVATION QWEN-FAMILY-PROBE-0](RESULTS.md#L32729 "id:2026-08-17-observation-qwen-family-probe-0-weight").)

- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  The scalar-alphabet flip between models is a stored-distribution
  effect, measured on both sides: V4's dequantized-MXFP4 experts
  hold 64% of block-normalized mass below 1/3 (17.7% below 0.1)
  where Qwen's raw bf16 holds 80-84% (32-35%) — vendor
  quantization shapes what a fixed alphabet sees, so alphabets are
  re-derived per tensor (S2-DP). Desk census, 8 experts v 9
  tensors, mass fractions only.
  ([OBSERVATION SCALAR-MASS-CENSUS-0](RESULTS.md#L32871 "id:2026-08-17-observation-scalar-mass-census-0-the").)

- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  The v2 streaming harness (shard-cache + two-pass) reproduces the
  v1 evidence receipt on the same device within 5.7e-4 worst-arm
  relative operator error (deterministic arms at 1e-9); v2 is
  promoted as the default harness and the Qwen compilers' loader
  lineage. One layer, one model; v1 receipts remain the evidence
  record for booked 0S numbers.
  ([VERDICT STREAMWD-V2-MAC-GATE](RESULTS.md#L32890 "id:2026-08-17-verdict-streamwd-v2-mac-gate-same").)

- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  A bounded transactional compiler (one source shard resident,
  delete-after-compress, exact key-conservation law) emits three
  complete compressed text-language artifacts of a 27B multimodal
  model on a 10GB-card host: A 6.50 / B 7.09 / C 8.77 GiB, zero
  conservation violations over 1199 keys, and every family's
  pooled op error at 0.97-1.00x its probe-predicted value — the
  probes priced the whole model correctly. Compiler-correctness
  only; whether any artifact talks is MODEL-1's question.
  ([VERDICT QWEN-WHOLE-0T](RESULTS.md#L32933 "id:2026-08-17-verdict-qwen-whole-0t-all-three").)

- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  A "bit-lossless fp16 residency" claim — argued correctly from
  representability for normal floats — was killed by its own
  round-trip oracle on real weights: 0.045% of a 27B model's
  embedding entries (569,841 of 1.27B) sit in the fp16 subnormal
  tail and change under fp32-fp16-fp32. Representability arguments
  are not oracles; the reference runtime now refuses non-identical
  residency and keeps io compressed with exact on-demand decode.
  ([OBSERVATION QWEN-RUNTIME-0R-FP16-RETRACTION](RESULTS.md#L33396 "id:2026-08-17-observation-qwen-runtime-0r-fp16-retraction").)

- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts]
  A 27B model compressed to 6.50 GiB (uniform width-4 VQ at
  2.0625 bpw) reconstructs into an executing language model: full
  64-layer hybrid tower, execution-proven traversal, and a
  coherent factually-correct 32-token reasoning trace ("The
  answer is Paris") through a qualification-gated CPU reference
  decode. Sanity smoke only — fluency is not fidelity, no quality
  metric claimed; the teacher-forced MODEL-1 core remains the
  only functional instrument.
  ([OBSERVATION QWEN-RUNTIME-0R-SMOKE](RESULTS.md#L33429 "id:2026-08-17-observation-qwen-runtime-0r-smoke-first").)
- [SINGLE-SEED] [DEVICE-SCOPED: 3080/WSL] The CUDA
  runtime ladder (rungs 0-3) is green with bit-exact decode parity at
  every rung: artifact A fully VRAM-resident (6.6 GiB u8), full
  64-layer forward 1.6s (v 128s same-process CPU reference, per-layer
  hidden rel err max 6e-6, backend KL 4.2e-8), 32 coherent greedy
  tokens at 0.41s/tok; free VRAM measured 8.86-9.51 GiB so artifact C
  (8.77 GiB) cannot run on this card; on a 700-token QM prompt A
  degrades into a repetition loop — first function-space crack, with
  the greedy-loop confound named (MODEL-1, not chat reads, will
  adjudicate). ([OBSERVATION
  QWEN-CUDA-LADDER-0](RESULTS.md#L33515 "id:2026-08-17-observation-qwen-cuda-ladder-0-rungs").)
- [SINGLE-SEED] [DEVICE-SCOPED: 3080/WSL] The fused CUDA tower
  (FusedW4Linear surgery, decode phase touches only compressed bytes)
  runs artifact A at 8.8 tok/s v 0.41 s/tok for materialize-then-dense,
  with top-5 logits identical to both the rung-3 backend and the CPU
  reference; the 700-token QM repetition loop reproduces exactly across
  both CUDA implementations, so the candidate long-horizon failure
  belongs to the artifact, not a backend. ([OBSERVATION
  QWEN-CUDA-RUNG4](RESULTS.md#L33651 "id:2026-08-17-observation-qwen-cuda-rung4-fused-tower").)
- [SINGLE-SEED] [DEVICE-SCOPED: 3080/WSL] The long-horizon failure
  orders with io precision (qualitative, n=1 prompt, greedy): on the
  same QM derivation, artifact A (W4 io) tight-loops by ~400 tokens
  while artifact B (S16 io, runs at 7.8 tok/s via the adopted S16Rows
  + fused s16 GEMV path) executes the algebra, detects its own >1
  probability, and restart-cycles — the severity shape tree prior T1
  predicted; the pinned teacher under identical greedy prompting is
  the registered adjudicator. ([OBSERVATION
  QWEN-CUDA-S16-B](RESULTS.md#L33695 "id:2026-08-17-observation-qwen-cuda-s16-b-artifact").)
- [SINGLE-SEED] [TEACHER-FORCED] The teacher v2d lock is ACCEPTED
  through the full registered path: commit pin 0ca4151 exact, the
  cached-v-uncached sidecar passes with perfect token equality
  (4722/4722) and max rel L2 2.1e-4 v the 5e-3 bar (fp16-symmetric
  quantization deviation disclosed), and the margin census books with
  the small-n fence LIVE on the scored streams (corpus+prefixes bins
  below 0.2 nats are all under 30 positions) — both auditors ran
  pre-booking and their blockers (uncommitted census producer,
  unfalsifiable sha boolean, pooled-fence overstatement) were fixed
  first. ([VERDICT
  QWEN-TEACHER-0-LOCK](RESULTS.md#L33780 "id:2026-08-17-verdict-qwen-teacher-0-lock-teacher").)
- [SINGLE-SEED] [TEACHER-FORCED] The MODEL-1 tree's first firing books
  INSTRUMENT-ALARM, not an allocation: X_A = 1.061 nats sits 6% over
  the pre-registered 1.0 uniform-damage gate, so no branch may fire —
  while underneath the gate every precision step fires monotone
  (B-over-A rel X 21.4%, C-over-B 70.2%, the LARGEST step is
  attention, opposite in emphasis to the registered io prior, which
  books UNADJUDICATED under the alarm per its own clean-gates clause).
  Large-n corpus strata put A's flips at large margins (32/85 in
  [2,5), 10/125 in [5,inf)) — bulk damage, not boundary near-ties.
  Fences: point readings on 355/92 positions with no sampling
  fence; teacher-distribution fidelity wording only; resolution of
  the alarm fork is amendment-gated. ([VERDICT
  QWEN-MODEL1-TREE](RESULTS.md#L33855 "id:2026-08-17-verdict-qwen-model1-tree-the-tree").)
- [SINGLE-SEED] [TEACHER-FORCED] Attention attribution inside the
  Qwen artifact ladder: linear attention carries the larger total
  share of the B-to-C recovery (R_X 0.949 v full attention's 0.536)
  but the two families are heavily REDUNDANT — single-family
  recoveries sum to 1.49, both near-additive bars miss, so the
  next-grain singleton split is BLOCKED-BY-INTERACTIVE; per byte the
  ordering inverts (full attention 0.802 nat X/GiB, 1.9x linear's
  0.431), and the discretion-free iso-rate arm (A + in_proj_qkv,
  matched to B's io budget within 1.05%) confirms io beats attention
  spend on BOTH metrics at matched bytes. Fences: point readings on
  355/92 positions, no sampling fence; teacher-distribution fidelity
  wording only; floors are numerical-sensitivity multiples, never
  significance. ([VERDICT
  QWEN-ATTN-ATTRIB-1](RESULTS.md#L34115 "id:2026-08-18-verdict-qwen-attn-attrib-1-l").)
- [SINGLE-SEED] [TEACHER-FORCED] The A-to-B io repair splits by
  metric at exactly iso-byte spend (+0.2960 GiB each): the embed
  swap (D) carries the CE recovery (rec_X 0.616 v E's 0.435,
  gap +0.181) while the head swap (E) carries the KL recovery
  (rec_K 0.777 v D's 0.325, gap -0.452, 235 f_K floors), and each
  metric's recoveries sum to ~1 (near-additive: |I_X| 0.052,
  |I_K| 0.102) — the two ends repair DIFFERENT damage. Frozen rule
  reads MIXED/UNRESOLVED; the D>E prior survives on its X-only
  predicate with the K leg opposite. Fences: point readings on
  355/92 positions, no sampling fence; teacher-distribution
  wording; arm contrasts normalized on A, never fidelity claims;
  floors are precision multiples, never significance. ([VERDICT
  QWEN-IO-ATTRIB-1](RESULTS.md#L34643 "id:2026-08-18-verdict-qwen-io-attrib-1-mixed").)
- [SINGLE-SEED] [TEACHER-FORCED] The uniform-2-bit Qwen artifact is
  NOT a faithful channel router for its teacher: teacher |z|-mass
  captured by A's top-1024 FFN channels reads 0.11-0.21 across all
  six sampled layers (bar 0.7, kill line 0.5 crossed everywhere),
  and even oracle top-1024 selection leaves 32-63% reconstruction
  error — the activation is not strongly top-k-compressible at
  that k. Kills the banked resident-draft/hybrid program at one
  CPU afternoon's cost. Fences: 454 positions, no sampling fence;
  single arm; frozen layer set is 4 linear / 2 full attention
  post label correction. ([VERDICT
  QWEN-RK-CENSUS-0](RESULTS.md#L34734 "id:2026-08-18-verdict-qwen-rk-census-0-refuted").)
- [SINGLE-SEED] [TEACHER-FORCED] LBAND-1 books INSTRUMENT-ALARM:
  the late linear-attn band ADDED to the F repair reads 0.0037
  nats WORSE than F on corpus X (96.59 f_X past the monotone-
  repair bracket edge; receipt verified end-to-end — measured
  interference, not a mixup). Every structure/conditioning bar
  fires; the flatness predicate reads 0.506 rec units v its 0.2
  threshold but stays deliberately UNADJUDICATED under the alarm
  (code-frozen precedence, disclosed). Descriptive: repair value
  from B is monotone EARLY-heavy (dX 0.401/0.105/0.028), the F/L
  redundancy is depth-localized early (I_X(e) -0.229), mid is
  mildly synergistic, and BLe beats F on both metrics absolutely
  and per byte. Fences: point readings 355/92 positions, no
  sampling fence; numerical floors never significance; same-commit
  F re-score is the named residual. ([VERDICT
  QWEN-LBAND-1](RESULTS.md#L34907 "id:2026-08-18-verdict-qwen-lband-1-instrument-alarm").)
- [SINGLE-SEED] [TEACHER-FORCED] The third-pick allocation crossover
  HOLDS on a held-out surface, all five bars firing under the first
  registered-JSON precedence adjudication: from the FLe state, the
  next 461MB buys corpus-X with the mid linear band (dX 0.0874 v
  late's 0.0065) and prefix-K with the late band (dK 0.0303 v mid's
  0.0103) at identical bytes — the LBAND F-conditioned table
  transports in sign and magnitude-class (X marginal at 68% of the
  development value, inside its registered band). Unregistered
  two-direction color: the two-band policy beats endpoint C on X
  (0.3806 v 0.3950) while C keeps the best K. Fences: point
  readings on 361/72 positions, no sampling fence; floors are
  numerical sensitivity, never significance; transport bands are
  registered science widths. ([VERDICT
  QWEN-MODEL2-ALLOC-1](RESULTS.md#L35183 "id:2026-08-19-verdict-qwen-model2-alloc-1-all").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] The
  w4 quantization residual of arm A is conditional-mean-optimal
  noise almost everywhere probed (level-1 dequantization ceiling
  0.086% max variance reduction across 402 tensors; no globally
  learnable decode table — leave-one-out family cosine ~ 0.0015),
  with localized structure only in early attention write-back
  projections (o_proj L3 low-rank 9.4% top-16 energy; out_proj L0
  heavy tail 21%); weight-space census only, single artifact, w4
  codec only, any promotion requires held-out X/K. ([VERDICT
  QWEN-RESIDUAL-STRUCTURE-0](RESULTS.md#L35486 "id:2026-08-19-verdict-qwen-residual-structure-0-not").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] [FREE-RUN-GATED]
  On the qcuda-tower runtime (old-v-new equivalence banked), the BLe
  free-generation screen missed both registered bars at zero: 0/30 xhigh
  think blocks closed and 0/60 correct across cells, so the 48-tensor
  early-band s16 repair does not reach the deliberation loop and BLe stays
  a scored reference arm, not promoted toward deployment; single seed,
  greedy, CUDA leg only. ([VERDICT
  QWEN-BLE-FREEGEN-2](RESULTS.md#L35764 "id:2026-08-19-verdict-qwen-ble-freegen-2-both").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] On the frozen
  MODEL-1 surface, arm A's w4 lm_head keeps the teacher's top-1 token inside
  its top-256 candidates at 98.03% of corpus positions (knife-edge over the
  registered 0.98 bar, one-position resolution) and 100% of prefix positions,
  carrying ~96% of teacher mass; the vendor head on identical hidden states
  nets out only 2 of 7 corpus misses at k=256 (no per-position masks, no
  set-inclusion claim; sign flips at k=1024), reading as a small readout
  contribution on top of upstream body-state; level-2 router census unlocked; one artifact, one surface.
  ([VERDICT QWEN-CHEAP-READOUT-0](RESULTS.md#L36036 "id:2026-08-19-verdict-qwen-cheap-readout-0-both").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] [FREE-RUN-GATED]
  An 8-token temperature impulse (T 0.3/0.7) fired on recurrence detection
  escapes BLe's retry loops in 5/18 runs — all on the loose semantic-restart
  item, with the two exact-orbit items locally restoring in 192/192 bursts —
  and never repairs (0/18 correct); the perturbation reshuffles which exact
  cycle the trajectory inhabits (14/18 exact tails, periods 22..352, twice
  tighter than greedy's); adjudicated by offline recomputation from token-ID
  sidecars after the in-run escape field was found inflated by a burst-cap
  artifact. ([VERDICT QWEN-CYCLE-IMPULSE-0](RESULTS.md#L36117 "id:2026-08-20-verdict-qwen-cycle-impulse-0-bar").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] [FREE-RUN-GATED]
  Along BLe's frozen greedy retry loops, pre-head state recurrence is only
  approximate where token recurrence is exact — homologous-cycle cosine
  medians 0.9963 (item 0) and 0.9701 (item 4, below the uncalibrated 0.99
  bar, KNIFE-EDGE), decreasing from k=1 to k=2 with the item-4 variation
  concentrated at high-margin positions — while on the semantic-restart item
  successive retry attempts carry numerically the same distribution (98.4%
  top1 agreement, median full-vocab JS 1.7e-5 nats): correction failure
  there is not unlucky sampling; per-specimen claims only, no
  policy-v-state ranking across specimens.
  ([VERDICT QWEN-LOOP-STATE-0](RESULTS.md#L36345 "id:2026-08-20-verdict-qwen-loop-state-0-bar").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] [FREE-RUN-GATED]
  Swapping the uncompressed vendor lm_head onto BLe's identical captured
  loop states changes almost nothing: 99.6% top1 agreement over all 1409
  captured positions, and the vendor head reproduces the stuck retry
  policy at numerically the same fraction as BLe's own head (0.984375);
  every failing attempt-pair under every top1 basis lies in the FIRST
  retry attempt — static readout replacement is largely measured out as a
  LOCAL explanation on frozen BLe states (trajectory-level readout
  causality stays open, per the -SCOPE amendment); per-specimen,
  off-manifold states, no teacher-behavior claim.
  ([VERDICT QWEN-LOOP-STATE-1-HEADSWAP](RESULTS.md#L36594 "id:2026-08-20-verdict-qwen-loop-state-1-headswap").)
- [SINGLE-SEED] [REGIME-SCOPED: measured deployment artifacts] [FREE-RUN-GATED]
  A single vendor-informed token forced at each of the five measured
  head-disagreement points on BLe's frozen loop trajectories re-enters
  recurrence in 5/5 branches (gaps 33-176 tokens, three NEAR the 32-token
  detector floor) yet rejoins the ORIGINAL orbit in 0/5 — 4/5 land in
  NEW exact periodic tails under the stated census, one tail is
  non-periodic under its caps; none terminates or reaches correctness
  (0/5, cap-limited); recurrence-CLASS robust,
  specific orbit fragile; the registered "cannot redirect" gloss was
  narrowed at booking (CYCLE-IMPULSE precedent); adjudicated by an
  independent offline consumer recomputing everything from token-ID
  sidecars.
  ([VERDICT QWEN-HEADSWAP-IMPULSE-0](RESULTS.md#L36833 "id:2026-08-20-verdict-qwen-headswap-impulse-0-bar").)
- [NULL] [REGIME-SCOPED: measured deployment artifacts]
  The exact-geometric LEVEL-2 route books its registered null: k-means
  balls + Cauchy-Schwarz bounds certify the exact top-256 perfectly
  (1362/1362 query-K cells) but barely prune at d=5120 — corpus q50
  visitation 0.999/0.997/0.989 of the 248320-row vocab at K
  256/1024/4096 (REFUTED-IF fires at >= 0.90 every K, knife-edge 9.87%
  by a conservatively extended fence), and the MODELED byte ratio
  exceeds 1 at every K (1.03-1.50): the index costs more than it
  saves; offline exact counterfactual visitation census under the
  decoded-W4 fp32 scorer, partially unblinded at K 256/1024 (disclosed
  with its exposure receipt), prefix and corpus MEDIAN visitation is
  bit-identical at every K; tail visitation (q90/q95/max) differs by
  a few rows only.
  ([VERDICT QWEN-MIPS-CENSUS-0](RESULTS.md#L37116 "id:2026-08-20-verdict-qwen-mips-census-0-the").)

- [NULL] [qwen] [wsl] [compression] [trajectory-control] A
  one-band precision escalation (BLe -> BLem, +0.4296 GiB mid-band
  s16, the largest dose fitting the 10GB card) has ZERO measured
  authority over the frozen detect-retry loops at their first
  detector-fire events: 0/6 high-arm branches escape the 300-token
  post-event window — HOT (BLem weights on retained BLe state,
  F(W_BLem, S^BLe)) 0/3 and same-prefix REFRESH (BLem-consistent
  reconstructed state) 0/3 alike — and every branch's FIRST
  escalated token is the identical loop-continuing token the frozen
  BLe stream carries, with divergence only 14-157 tokens later; the
  registered refutation fires and the precision actuator DEMOTES at
  this dose (dose-scoped: not a universal precision-control null;
  repair unmeasured — all branches cap-limited; sanity gate 3/3
  exact through the same teacher-forced-prefix + serializer path
  the treatment used).
  ([VERDICT QWEN-HOMEO-ACTUATOR-0](RESULTS.md#L37432 "id:2026-08-20-verdict-qwen-homeo-actuator-0-the").)

- [SINGLE-SEED] [qwen] [wsl] [compression] [trajectory-control] At
  all five frozen near-tie loci of the loop-state program, the
  compressed BLe head's near-top candidate region is COVERED by the
  registered exclusion union (dominated by the vendor-head top-256;
  specials excluded in the same union, per-token attribution not
  persisted — exact overlap goes to the banked census), so the
  registered gap-matched
  non-vendor control token does not exist (best admissible match
  12.18-18.61 logits off, 244-372x the 0.05 gate; controls at
  0-based BLe rank 204-223) and QWEN-ALTTOKEN-CONTROL-0 books CONTROL-MATCH-FAILED
  with zero branches run — consistent with the two heads agreeing
  not only on argmax (HEADSWAP) but broadly on the near-top
  candidate region (these five h only; head-space only; exact
  overlap unmeasured pending the census).
  ([VERDICT QWEN-ALTTOKEN-CONTROL-0](RESULTS.md#L37747 "id:2026-08-20-verdict-qwen-alttoken-control-0-control").)

- [MECHANISM-CONFIRMED] [qwen] [wsl] [runtime] The HOMEO 7x decode
  slowdown is a RESTORED-CACHE x SECOND-TOWER x LENGTH conjunction,
  not state corruption and not the s16 kernel: a cache state
  restored via the CPU serializer onto a tower built after a
  previous tower was freed collapses from ~12 to 0.74 tok/s once
  the cache passes position ~1785-1849 (identical onset for
  cross-tower and roundtripped-native states — values exonerated;
  native-prefill state immune through 3641; s16 GEMV only ~1.5x w4
  per route; first-tower restores flat to ~3072), consistent with
  allocator block-pool degradation but allocator counters not
  captured (phase-5 slot banked; no OOM warnings — distinct from
  the 43x tripwire class); resolves the HOMEO diagnosis-scope
  question to the benign branch, HOT tokens computed correctly,
  slowly.
  ([OBSERVATION QWEN-BLEM-DECODE-PERF-0](RESULTS.md#L37825 "id:2026-08-20-observation-qwen-blem-decode-perf-0").)

- [REPLICATED] [moe] [mac] [capability] The named-80 carrier
  deletion crest replicates: named80 - full is positive in 6/6
  seeds across two INDEPENDENT seed triples (+55 pooled on
  1001/2002/3003; +43 pooled on the virgin 4001/5002/6003, signs
  3/3 each), on the pinned 4-bit instrument with a cell-exact
  qualification. Replication route: second registered seed triple,
  same device, same instrument. **ORACLE-BYPASS NOTICE (2026-11-29):**
  scored under the unpatched SymPy `Problem.check()` oracle; the parent
  1001/2002/3003 named-80 deletion crest collapsed from +55 to -2 (155
  vs 157/360) upon clean re-scoring
  ([AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026")).
  ([VERDICT EX5-LAYERMATCH-0](RESULTS.md#L37996 "id:2026-08-21-verdict-ex5-layermatch-0-carrier-identity").)
- [SINGLE-SEED] [moe] [mac] [mechanism] At fixed layer profile,
  NAMED carrier identity is robust while rank-window membership
  alone is insufficient (wording per AMENDMENT -WORDING; rank
  neither established nor nulled): fresh rank-window masks
  transport 1/3 (sums -12/+25/+10, range 37 — the booked rand0
  +28 was substantially a draw property), layer-only identity
  draws do nothing (0/3, median -3), and named80 beats 2/3 of its
  own rank-window draws. Fences: one mask-set per family, n_mask=3
  is the mechanism unit; rank-window masks also delete ~1.8-2x the
  layer-only demand share (covariate, not matched); no directional
  family claim (median gap +13 sub-resolution, ranges interleave).
  **ORACLE-BYPASS NOTICE (2026-11-29):** scored under the unpatched
  SymPy oracle; clean re-scoring of `ex5_answers.jsonl` collapses fresh
  rank-window draws to an average of 129.3/360 (-16.7 below full 146/360)
  ([AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026")).
  ([VERDICT EX5-LAYERMATCH-0](RESULTS.md#L37996 "id:2026-08-21-verdict-ex5-layermatch-0-carrier-identity").)

- [MECHANISM-CONFIRMED] [moe] [mac] [mechanism] The named-80
  deletion crest is carried by the PROMPT PHASE: masking the
  carriers during prefill + prompt_tail alone recaptures the full
  effect (+47 pooled v ALL's +48, signs 3/3, |gap| 1 descriptive),
  while decode-only masking yields nothing (-2, below the
  resolution floor) — the decode-carry hypothesis booked its
  registered refutation and the pre-named context-assembly
  alternative won; the two phase effects compose additively
  (residual 3). EX5's decode failure enrichment is thereby a
  symptom, not a cause. Fences: one mask, one dose, phase arms
  causally asymmetric (DECODE preserves prompt-built state and
  first-token prediction); crest now 9/9 seeds across three
  triples; single 4-bit instrument, identity by cell-exact
  qualification evidence. **ORACLE-BYPASS NOTICE (2026-11-29):**
  dissects the named-80 deletion crest retracted in `EX-FRESH` using
  the same unpatched SymPy oracle; booked solve counts are subject to
  [AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026").
  ([VERDICT EX6-PHASE-0](RESULTS.md#L38436 "id:2026-08-21-verdict-ex6-phase-0-the-prompt").)

- Expert-reuse temporal structure beyond recency is real offline and
  worthless in-loop at this class: finite-horizon next-use prediction
  (P(T<=H), strict past-only features, prompt holdout) beats an
  age-only hazard by median +0.041 AUC at H=8 (six traces; ~half a
  count-saturating popularity term, the rest joint gap/prev-token/
  phase/layer signal that is LARGEST at short horizons H<=4),
  yet closed-loop learned eviction at K32 loses to warm LRU@K48 on
  6/6 and to same-budget LRU@K32 on 5/6 — the information is real,
  the hazard-argmin policy transform loses it. Both readings
  survived the isolated-stream + protected-eviction rerun
  (AMENDMENT -ISOLATION: median +0.0406 v +0.0407). [SINGLE-SEED]
  [REGIME-SCOPED: measured deployment artifacts] Fences: logistic
  class + per-expert features only; token-event time; deterministic
  even/odd prompt split; original run's holdout was
  stream-entangled (corrected, not load-bearing).
  ([VERDICT ROUTE-TIME-0](RESULTS.md#L39278 "id:2026-08-21-verdict-route-time-0-temporal-structure").)

- The prefill-poisoning crest is a super-additive conjunction, not a
  single-component effect: masking only the prompt batch heals +13
  pooled solves, masking only the first generated token's routing
  heals +21, together +47 (interaction +13; 13+21=34 < 47), with all
  six anchor cells reproduced exactly through the new driver. One
  routing decision on one token carries nearly half the crest — the
  house prior was wrong on all three registered clauses (prefill
  dominant, token1 null, interaction small). [MECHANISM-CONFIRMED]
  [REGIME-SCOPED: measured deployment artifacts] Fences: single
  4-bit instrument, greedy, named-80 keepset, pooled n=3 seeds with
  3/3 sign consistency; TOKEN1_ONLY reads via the corrected
  prompt_tail semantics (it masks generated z1's routing).
  **ORACLE-BYPASS NOTICE (2026-11-29):** dissects the retracted
  `EX-FRESH` named-80 crest under the unpatched SymPy oracle
  ([AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026")).
  ([VERDICT EX6-LOC-0](RESULTS.md#L39826 "id:2026-08-21-verdict-ex6-loc-0-no-single").)

- **The launch step is special, not merely early**: masking the
  SECOND or THIRD generated token's routing (one temporal position
  across all 48 MoE layers, the identical temporal-call dose as token1; realized displacement differs ~2.1x, see AMENDMENT -SCOPE)
  buys nothing — Delta_z2 = -3 pooled (inside the ~7-solve floor),
  Delta_z3 = 0 with the paired per-problem read outcome-identical
  to baseline (0 rescues, 0 breaks in 360) — while z1's +21
  reproduced cell-exact through the new per-module-counter
  instrument (6/6 anchors, recall to four decimals). The early-token
  sensitivity curve alternative is absent: the shape is a step
  function, +21 at z1, nothing after. [MECHANISM-CONFIRMED]
  [REGIME-SCOPED: measured deployment artifacts] Fences: single
  4-bit instrument, greedy, named-80 keepset, pooled n=3 seeds;
  dose-validity clause satisfied at 0/360 zero-dose both arms; the
  bar-5 ordering read books TIE (|gap| < 7); WHY z1 is privileged
  (KV/attention mediation) stays hypothesis. **ORACLE-BYPASS NOTICE
  (2026-11-29):** dissects the retracted `EX-FRESH` named-80 crest
  under the unpatched SymPy oracle
  ([AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026")).
  ([VERDICT EX6-TEMPORAL-0](RESULTS.md#L40150 "id:2026-08-21-verdict-ex6-temporal-0-the-launch").)

- **z1's launch-step healing lives in the LAST 16 MoE layers**:
  band-masked z1 routing (blocks 32-47) alone books +19 of Z1_ALL's
  +21 (signs +6/+8/+5, 3/3) while early/mid bands book -3/+5 (floor
  noise), with pooled additivity residual exactly 0 —
  depth-localized with no registered large pooled NET interaction
  (per-level residuals -6/+1/+5 cancel; difficulty-dependent
  interaction open, see AMENDMENT -SCOPE). The late band is the
  near-pure-rescue arm (20 rescues v 1 break). Registered color:
  the demand map ANTI-aligns (z1's excess carrier demand is
  early-band, 2.56% v 0.50% late) and displacement does not order
  the effect — both cut against a displacement/family-demand
  reading of the locus. [MECHANISM-CONFIRMED] [REGIME-SCOPED:
  measured deployment artifacts] Fences: single 4-bit instrument,
  greedy, named-80 keepset, pooled n=3 seeds 120/seed; band arms =
  one temporal-call position x 16 layers, displacement disclosed
  not matched; DISTRIBUTED house prior refuted as registered;
  KV/attention mediation stays hypothesis. **ORACLE-BYPASS NOTICE
  (2026-11-29):** dissects the retracted `EX-FRESH` named-80 crest
  under the unpatched SymPy oracle
  ([AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026")).
  ([VERDICT EX6-DEPTH-0](RESULTS.md#L40389 "id:2026-08-21-verdict-ex6-depth-0-z1-healing").)

- **MATH-CYBER rung 0 is a wrapper, not a build**: the closed-loop
  MATHWORLD's transition function already exists as the standing
  calculus engine's successors() (declarative rule@locus actions,
  fork-timeboxed, sympy edge-verified, identity rejected by
  construction). Desk census on real states: branching median
  3-3.5 at L4-7 (max 9, 15% single-action) — adequate; L1-3 is
  corridor-thin (median 2, 35% single-action); admission wall
  median 51 ms at L4-7 but p90 2.05 s — the heurisch tail makes
  wall-clock the throughput/safety constraint (per AMENDMENT
  -BUDGET: primary rungs budget by fixed logical decisions with a
  hard wall safety cap — wall-only budgets endogenously confound
  the causal-edge question).
  [DESK-PRICED] [REGIME-SCOPED: this Mac, seed-7001 samples,
  root+depth-1 only] Fences: desk numbers are predictions; the
  contract's own receipts book measured values at rung 0.
  ([OBSERVATION MATHWORLD-DESK-0](RESULTS.md#L40648 "id:2026-08-22-observation-mathworld-desk-0-rung-0").)

- **The launch step is one MoE routing locus**: masking generated
  z1's router call at 0-indexed block-position 43 alone books +20
  pooled (signs 3/3, 20 rescues v 0 breaks) — the entire late-band
  effect — while block 46 books +1 under matched-mean ~12.5%
  displacement, and the {43,46} pair is per-problem
  outcome-identical to the full 16-block late band (0/360 flips).
  The crest's token1 component is now one temporal position x one
  layer's top-8 selection; the displacement-volume account fails
  within the matched pair (unregistered color), but block and
  displaced-expert identity move together, so carrier identity is
  not yet isolated. [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured
  deployment artifacts] Fences: single 4-bit instrument, greedy,
  named-80 keepset, n=3 seeds 120/seed; inertness lemma
  behavioral-not-bit (AMENDMENT -DESK-INERTNESS); demanded-expert
  identity unrecorded — identity census + same-block
  matched-identity intervention are the named next observables.
  **ORACLE-BYPASS NOTICE (2026-11-29):** dissects the retracted
  `EX-FRESH` named-80 crest under the unpatched SymPy oracle
  ([AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026")).
  ([VERDICT EX6-DEPTH-1](RESULTS.md#L40756 "id:2026-08-22-verdict-ex6-depth-1-the-launch").)

- [NULL] [REGIME-SCOPED: tested MoE recipes]
  The matched-rank kept-expert deletion control dies on a desk
  census before implementation: at (block 43, z1) a KEPT expert
  holds rank 0 on 1/360 rows (excluded expert 71 holds it on
  359/360), so "delete the matched-rank kept expert" is undefined
  on 99.7% of the corpus. Promoted instead: the five-arm causal
  component decomposition (NATIVE / DROP71 / RENORM7 /
  SLOT-SUBSTITUTE / FULL-MASK) — outside-top8 count is exactly 1
  and the entrant well-defined on 360/360 (19 identities), and
  with no upstream intervention every arm's local counterfactual
  computes inside one outcome-blind execution (~+0.26% FLOPs,
  expert-FFN cost model). Revival for rank-matching: a locus
  where a kept expert shares the target's rank at comparable
  frequency.
  ([OBSERVATION EX6-B43-CONTROL-DESK-0](RESULTS.md#L41096 "id:2026-08-22-observation-ex6-b43-control-desk-0").)

- [MECHANISM-CONFIRMED] [REGIME-SCOPED: tested MoE recipes]
  The exact activation-component knife at (block 43, z1) books
  the deletion vector as the carrier: adding only
  d_del = -p_71*E_71(h) to the native block output reproduces
  the launch-step rescue class (+17 pooled, signs 3/3, 18
  rescues / 1 break), while the combined entrant+renorm vector
  (46% of |delta| by norm) books +5 — below the pooled carry
  class, sub-instrument, never "inert" — and the additive path
  is per-problem outcome-identical to the direct mask (0/360
  flips). Within this exact measured decomposition, removing
  expert 71's output is sufficient and the co-moving routing
  side-effects are not. Fences: activation-space interventions
  on the shared native h, single 4-bit instrument, greedy,
  named keepset, n=3 seeds x 120, Mac-only; naming fence for
  expert 71 unchanged; dose scope 0.559 of the MoE write /
  0.160 of the normalized MLP input, residual-stream ratio
  unpaid. **ORACLE-BYPASS NOTICE (2026-11-29):** dissects the
  retracted `EX-FRESH` named-80 crest under the unpatched SymPy oracle
  ([AMENDMENT EX-SYMPY-ORACLE-BYPASS-2026-11-29](RESULTS.md#L86624 "id:2026-11-29-amendment-ex-sympy-oracle-bypass-2026")).
  ([VERDICT EX6-B43-KNIFE-0](RESULTS.md#L41427 "id:2026-08-22-verdict-ex6-b43-knife-0-the").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  MATH-CYBER rung 0 lives: the MATHWORLD legal-action contract
  (receipt wrapper over successors(), fixed nine-field
  transition schema, 12-decision logical budget + 60s wall
  safety cap) passes deterministic-replay qualification 101/101
  causal rows identical over 40 L4-7 episodes, 35/40 solved by
  scripted greedy-hce; the replay bar caught two real contract
  bugs before passing (rule names non-unique within a legal set;
  wall_cap termination timing-dependent) — action identity is
  now name#child_hash and replay identity is scoped to the
  causal chain. Measured v desk: branching median 7 v 3-3.5
  (desk was root-only, self-flagged conservative), decision wall
  p90 4.25s v 2.05s (greedy steers into expensive states,
  confirming the fixed-logical-budget ruling). Python
  instrument; the frozen receipt interface is the handoff
  artifact for the axiom C++ replica desk, one rung behind.
  ([OBSERVATION MATH-CYBER-0-RUNG0](RESULTS.md#L41540 "id:2026-08-22-observation-math-cyber-0-rung0-the").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  Rung 1 desk: the MATHWORLD choice structure is real (all 101
  recorded decisions carry n_legal>=2, K median 7 max 22) and a
  choose-among-K frozen-checkpoint policy eval is Mac-minutes
  (725 child scorings); reachability within 12 decisions is
  UNCERTIFIED for the 5 greedy-failed episodes (30s bounded
  search expanded only 5-20 nodes — successors() wall,
  inconclusive both directions). CORRECTED by the -INTERFACE
  amendment (same day): the PERFECT bar stands LITERAL (40/40
  observed ACTIVE-ONLINE solves; reachability is interpretation
  evidence, never a prerequisite), and the full-grain
  encodability figure is 110/725 actions (15.2%) with a THIRD
  char class (`fresnelc(`) beside `I` and `Subs(`/`u_` — no
  closure claim for any fixed atom list. Pair-fit also fails:
  38.2% of encodable scoring sequences exceed ctx=512 (K prices
  compute, not context); conservative fallback leaves the stock
  checkpoint controlling 16/101 decisions — a figure whose booked
  criterion was vocab-completeness only; the -COVERAGE amendment
  measured the registered joint criterion (encodes AND fits
  ctx<=512) at the same 16/101 (corpus co-occurrence, not
  identity; ctx512-only is 66/101), killed the stock checkpoint
  as a primary rung (parked as partial-domain color), marked
  seeds 9100-9109 CALIBRATION (confirmatory PERFECT adjudication
  moves to a fresh post-freeze seed band), and froze the
  learning-signal estimands (reconstruction qualification v
  timing/order v total closed-loop) before any prereg.
  ([OBSERVATION MATH-CYBER-1-DESK-0](RESULTS.md#L41654 "id:2026-08-22-observation-math-cyber-1-desk-0"),
  [AMENDMENT MATH-CYBER-1-DESK-0-INTERFACE](RESULTS.md#L41744 "id:2026-08-22-amendment-math-cyber-1-desk-0"),
  [AMENDMENT MATH-CYBER-1-DESK-0-COVERAGE](RESULTS.md#L41832 "id:2026-08-22-amendment-math-cyber-1-desk-0-b").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  Fresh-substrate desk, no model loaded: a grammar-closed
  tokenizer (existing ATOMS + deterministic single-byte fallback
  per uncovered char — no fixture-conditioned atom additions)
  encodes 100% of the 725 calibration actions, and ctx=4096 is
  the smallest bucket with full coverage (725/725 actions,
  101/101 decisions, 40/40 episodes; ctx=512 covers only 41/101
  decisions). The base training diet (103,595 rows) loses
  nothing and regains its 388 skipped out-of-language rows (all
  <=512 tokens). Demoted PROMOTED -> CANDIDATE by the -SCOPE
  amendment: the diet has zero >512 training exposure (stock max
  501), so a ctx=4096 birth would score the 1.7k-3.9k
  calibration tail OOD — candidate pending long-context exposure
  design (fresh seed bands, never the 9100-9109 fixtures),
  compute/memory pricing, and the frozen overflow law. Same
  amendment: shipped closure law = true UTF-8 byte fallback
  (ASCII corpus makes booked lengths stand), KV-reuse scoring
  priced 1.5x in token positions — CORRECTED by the -KV
  amendment: MicroLM's cached path is causal only at T=1
  (is_causal=False whenever past is set), so cached scoring is a
  CANDIDATE gated on a registered no-trained-model qualification
  (max score delta + 100% argmax agreement), and the
  world-dominates runtime claim is retracted pending a measured
  microbench — and the update law frozen at EPISODE granularity
  (ACTIVE-EPISODIC naming; terminal-success gating cannot claim
  within-episode adaptation).
  ([OBSERVATION MATH-CYBER-1-SUBSTRATE-DESK-0](RESULTS.md#L41920 "id:2026-08-22-observation-math-cyber-1-substrate-desk"),
  [AMENDMENT MATH-CYBER-1-SUBSTRATE-DESK-0-SCOPE](RESULTS.md#L41978 "id:2026-08-22-amendment-math-cyber-1-substrate-desk").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  The axiom semantic interchange corpus is live: a cold exporter
  re-walked the frozen rung-0 receipts with world sources
  byte-asserted to code_commit 620da3bf and emitted sstr
  payloads for 102 state rows + 725 legal-action rows
  (rule/rule_target split from the enumerator's own
  "rule@sstr(target)" labels), every decision row byte-equal to
  its four frozen binding fields (abort-on-mismatch, none
  fired). Evidence-bound, not transport-certified — axiom's
  parse + round-trip admission ladder runs on their side.
  ([OBSERVATION MATH-CYBER-1-EXPORT-0](RESULTS.md#L42050 "id:2026-08-22-observation-math-cyber-1-export-0").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  Rung-1 design frozen before any band generation or outcome:
  seed bands CALIBRATION 9100-9109 / TRAIN sidecar 9200-9249 /
  ADAPT 9300-9309 / HOLDOUT 9400-9409 (pairwise disjoint;
  HOLDOUT never trains); PERFECT operationalized as PRIMARY
  final-policy HOLDOUT 40/40 with acquisition-40/40 separately
  reported; success-gated dose frozen (one AdamW step lr 1e-4
  per SOLVED episode at episode boundary, failed episodes zero
  gradient, child-token mean CE with newline, persistent
  optimizer state); runtime ctx overflow in a primary arm is a
  model-failure instrument event, never silent hce.
  ([AMENDMENT MATH-CYBER-1-DESK-0-DESIGN](RESULTS.md#L42145 "id:2026-08-22-amendment-math-cyber-1-desk-0-b-b").)

- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: calculus search]
  The cached scorer qualifies exactly and loses anyway: T=1
  cached continuation matches full teacher-forced scores to
  9.8e-6 with 16/16 argmax agreement (random weights, scorer
  mechanics only), but runs ~30x SLOWER than full batched
  forwards on mps at every ctx 512-4096 (launch-overhead-bound)
  — execution law = full batched teacher-forced forwards,
  KV-reuse closed-rejected with a named revival condition
  (offset-causal batched prefill, faster device, re-qualified).
  Measured corollaries: world wall (147 s/40 eps) dominates
  scoring (~15-30 s) with a measurement attached now, and 8x4096
  training OOMs without grad checkpointing (10.2 s/step with).
  ([OBSERVATION MATH-CYBER-1-SCOREQAL-0](RESULTS.md#L42207 "id:2026-08-22-observation-math-cyber-1-scoreqal-0").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  Natural long-context exposure exists on the frozen TRAIN band
  (9200-9249, first materialization): 464/2712 legal actions
  (17.1%) exceed 512 tokens across every bin (128/254/61 at
  1024/2048/4096) — the ctx=4096 exposure gate is satisfiable
  without manufacturing from calibration fixtures — and 21
  actions (0.8%) exceed even 4096, making the frozen overflow
  law load-bearing at any context choice ("full coverage at
  4096" is a calibration-trajectory fact only). Exposure is
  greedy-trajectory-conditional. CORRECTED by the -POPULATIONS
  amendment: that population is CANDIDATE-SCORING exposure — the
  success-gated TRAINING population (chosen edges of solved
  episodes) is entirely <=512 tokens (205/205, max 437), the
  >4096 tail is 20/21 concentrated in one failed episode
  (incidence 7/349 decisions, 2/200 episodes), and the substrate
  decision lands: 4096-birth as scoring window, training on
  natural short positive targets, >512 candidate scores
  disclosed as extrapolation at any declared context; theta_0
  liveness bar registered pre-birth (>=1/40 on spent
  CALIBRATION, failure = instrument not live). Same amendment
  measures the timebox fence: legal sets are load-dependent at
  the rule-timebox margin (v1 v v2 differ by 85 actions and one
  flipped episode under concurrent mps load) — parity-grade
  walks need an idle machine.
  ([OBSERVATION MATH-CYBER-1-LONGCTX-0](RESULTS.md#L42271 "id:2026-08-22-observation-math-cyber-1-longctx-0"),
  [AMENDMENT MATH-CYBER-1-LONGCTX-0-POPULATIONS](RESULTS.md#L42322 "id:2026-08-22-amendment-math-cyber-1-longctx-0").)

- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: calculus search]
  Scorer execution law settles on the SIMPLEST form: serial B=1
  full teacher-forced forwards — cached stepping lost 30x
  (SCOREQAL-0) and right-padded microbatching lost 8% (0.92x)
  over the real 101-decision/725-candidate profile at 19M on mps
  (correctness across paths 1.8e-5, argmax 101/101). Real-profile
  scoring wall 55.6 s v ~147 s world (world dominates at ~2.6x,
  measured); one frozen ACTIVE episode-boundary update is
  sub-second. Random-weight mechanics; untrained-boot fence.
  ([OBSERVATION MATH-CYBER-1-EXECBENCH-0](RESULTS.md#L42413 "id:2026-08-22-observation-math-cyber-1-execbench-0").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  theta_0 is LIVE: the one-shot grammar-closed birth (vocab 296,
  ctx 4096 declared, base diet 103,595 rows encoded with 0 cap
  drops, BIRTH_SEED 9001) solves 35/40 CALIBRATION under pure
  choose-among-K teacher-forced scoring with no hce anywhere —
  {L4 9, L5 10, L6 6, L7 10}, bar >=1/40 fires at 35x. COLOR:
  the five failed episodes are greedy-hce's five at the OUTCOME
  level only (mechanisms cross-swap: 3 budget, 1 ctx-overflow
  at the registered law, 1 wall-cap); choice-level equivalence
  unmeasured. Registered prior right on direction, wrong on
  shape (L5/L7 perfect, misses at L4/L6). One-shot, no
  selection; CALIBRATION is instrument-health color, never the
  PERFECT adjudication; ADAPT/HOLDOUT stay ungenerated.
  ([VERDICT MATH-CYBER-1-THETA0-BIRTH-0](RESULTS.md#L42568 "id:2026-08-22-verdict-math-cyber-1-theta0-birth").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  Zero-run choice join: theta_0 matches greedy-hce's exact
  action on 36/48 shared decision states (75%), every divergence
  a different rule FAMILY producing a different child, and the
  identical 35/40 outcome set survives the 25% different choices
  — the diet taught a NEIGHBORHOOD of the engine policy whose
  differences are outcome-neutral on this band; the two runs'
  worlds agree wherever they overlap (0 same-state/different-
  legal-set). Join conditioned on shared prefixes; color only.
  ([OBSERVATION MATH-CYBER-1-THETA0-HCE-JOIN-0](RESULTS.md#L42656 "id:2026-08-23-observation-math-cyber-1-theta0-hce").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search]
  The first closed-loop rung: PERFECT refuted + feedback null.
  ACTIVE
  final policy 36/40 HOLDOUT (the registered PERFECT prediction
  REFUTED at this dose/band/substrate) and an exact tie with
  frozen theta_0 (36 v 36; feedback direction NOT-SUPPORTED —
  the prereg's refutation branch). 38 success-gated lr 1e-4
  episode-boundary updates produced only 6 OBSERVED
  same-state top-1 divergences (2/75 shared ADAPT + 4 HOLDOUT;
  unshared post-divergence states admit no direct comparison),
  all solve/fail-neutral: self-imitation reinforced an
  already-competent policy without moving its failure frontier
  and without solve-count degradation (paths/timing did move). House counter-prior scored half (PERFECT-fails
  right, feedback-positive wrong). Color: the no-model MINLEN
  control solved 37/40 — structural color under NON-PARITY wall
  accounting, never a beats-the-model headline;
  contamination 11/80 roots (birth-diet, all L5/L7), clean
  subset ties 29/33 v 29/33. One dose point; ONLINE-v-REPLAY
  remains untested.
  ([VERDICT MATH-CYBER-1-ACTIVE-EPISODIC-0](RESULTS.md#L42884 "id:2026-08-23-verdict-math-cyber-1-active-episodic").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search] One-deviation
  repairability EXISTS on the theta_0
  failure frontier but is neither universal nor loop-implied:
  of the six FROZEN failed roots, 2 are ONE-DEV-REPAIRABLE
  (L7-s9303 richly — 17/84 rescuing alternatives, min rank 2,
  rank-2 rescues at 4 of 12 sites, giving the single-fork
  top1-v-top2 COUNTERFACTUAL-CREDIT design a counted
  outcome-differing target; L6-s9300 barely — 1/228 at rank 6,
  an already-solved i_heurisch child theta_0 ranked last), 1 is
  cleanly ONE-DEV-NOT-REPAIRABLE despite being a 2-state cycle
  (L4-s9401, 147/147 exhausted, 0 censored), and 3 book
  UNDECIDED (82/172 and 9/58 wall-censored; one
  WORLD-NONCOMPARABLE legal-set mismatch at step 8 — the
  _timeboxed load-dependence fence firing). Desk census, zero
  training, frozen theta_0 continuations, reconstruction
  world-bound 62 states with 53/53 argmax reproduction; bounds
  ONLY the one-deviation + frozen-continuation repair class on
  these six roots.
  ([VERDICT MATH-CYBER-1-FRONTIER-DESK-0](RESULTS.md#L43136 "id:2026-08-23-verdict-math-cyber-1-frontier-desk").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search] The theta_0
  argmax controller misses LEGAL immediate solutions: 21 of 130
  recorded terminal-child decision states (16.2%) chose a
  non-terminal child — every miss at step 0-1, 15/21 with the
  missed terminal at rank 2 (margins min 0.029 / median 8.49),
  and 2 misses cost their episodes (L6-s9103 terminal ranked
  7/7 at margin 3322; L6-s9300 = the FRONTIER rescue, hereby
  reclassified controller defect, not counterfactual signal).
  Desk-exact derivation: a TERMINAL-FIRST override (world
  is_solved predicate before the learned scorer) lifts theta_0
  to 36/40 CALIBRATION and 39/40 FROZEN ADAPT, HOLDOUT 36/40
  unchanged. On-path census only (off-path terminals
  invisible); 6/20 miss episodes are birth-diet-contaminated
  but neither episode-costing miss is; no retroactive rescore
  of booked verdicts.
  ([VERDICT MATH-CYBER-1-TERMINAL-DOMINANCE-0](RESULTS.md#L43378 "id:2026-08-23-verdict-math-cyber-1-terminal-dominance").)

- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] The
  failure-triggered retrospective-credit LABELER is qualified
  6/6 registered bars on outcome-spent data under the frozen
  TERMINAL-FIRST + theta_0 operator: binds the recorded
  L7-s9303 trajectory 12/12, reproduces the FRONTIER rank-2
  outcome-differing fork receipt-to-receipt, emits zero labels
  on the no-rescue root (L4-s9401) and the overflow root
  (L6-s9403), never emits negatives, censored forks emit no
  label (live-label suppression by construction only), and
  L6-s9300 SOLVES live at step 0 under the terminal override.
  Diversity caveat: the 11 qualification labels are ONE forced
  child around a 2-cycle — one corrective fact. Yield pricing
  belongs to the registered LABEL-YIELD-0 band census (bars:
  GO iff >=3 label-bearing failed episodes AND >=5 labels on
  80 fresh sacrificial episodes 9500-9519; house prior NO-GO;
  band NOT generated pending Artin/GPT bar approval).
  ([VERDICT MATH-CYBER-1-RETRO-LABELER-QUAL-0](RESULTS.md#L43575 "id:2026-08-23-verdict-math-cyber-1-retro-labeler").)

- [NULL] [REGIME-SCOPED: calculus search] LABEL-YIELD-0 books
  NO-GO exactly as the registered house prior called: on the
  80-episode sacrificial fresh band (9500-9519, now permanently
  outcome-spent) the TERMINAL-FIRST + theta_0 baseline solves
  76/80 (L5/L6/L7 perfect; all 4 failures L4 budget_exhausted,
  the level consuming 67 decision rows v 20-22 elsewhere), so
  the failure-triggered rank-2 labeler finds only 1
  label-bearing episode (bar >=3) and 4 distinct corrective
  facts under the -DEDUP-B hash-pinned key (bar >=5; 10 raw
  rows = one episode cluster). Scarcity is solve-rate success
  starving the operator, not labeler failure — the priced lever
  is band size (~3x) or hardness. Operator PARKS per
  registration; contamination 19/80 (all birth_diet, none a
  failure); future treatment bands >= 9600; no training or
  treatment prereg until Artin/GPT review.
  ([VERDICT MATH-CYBER-1-LABEL-YIELD-0](RESULTS.md#L43816 "id:2026-08-23-verdict-math-cyber-1-label-yield").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search] CYCLE-ESCAPE
  (exact-repeat-triggered action masking over TERMINAL-FIRST +
  theta_0, zero training, zero added model calls) is a REAL but
  PARTIAL controller lever: it solves 4 of the 15 spent
  argmax-controller failures — both terminal-flips (EXACT d=1)
  plus exactly the two loop episodes whose single-deviation
  escapes were already measured (L7-s9303 d=5, L4-s9507 d=7) —
  and converts NONE of the five open multi-deviation loop cases
  (masking redirects, it does not navigate; theta_0 off its
  argmax path does not find solutions it never ranked first).
  Both frozen bars miss (3/9 loop-class, 4/15 total v >=5), no
  promotion; house prior (5-7) missed low at 4. Recomputed
  divergence color: every firing escape leaves the recorded
  trajectory one step after its first mask (the shipped
  receipts' null divergence field was a flush defect, disclosed
  and recomputed in the entry). Residual spent frontier under
  the best zero-training controller: 11 episodes (3 wall, 2
  overflow, 6 budget).
  ([VERDICT MATH-CYBER-1-CYCLE-ESCAPE-DESK-0](RESULTS.md#L44120 "id:2026-08-24-verdict-math-cyber-1-cycle-escape").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search] REGRET-LDS
  (rank-weighted limited-discrepancy graph search over frozen
  theta_0 sibling rankings, zero training) shows NO OBSERVED
  multi-deviation navigation on the six residual budget
  failures: sole solve = the known L4-s9518 rank-3
  one-deviation rescue rediscovered ([3,1,T], discrepancy 2, 22
  expansions); highest fully observed common ladder rung = 24
  expansions at 1/6; the 96-expansion primary read is PARTIAL
  (3/6 wall-censored at 38-73 expansions, censoring never
  converted to failure). Weakens greedy-control-as-the-plateau
  within observed volume (388 expansions, 4,356 scored
  candidates); representation insufficiency NOT established.
  Instrument result: score cost model held (11.2/expansion v
  ~15.6 priced) but non-model world time is a material
  unbudgeted wall share (censored episodes 2.1-2.7 calls/s v
  4.3-5.2 uncensored) — successor desks budget the world
  separately.
  ([VERDICT MATH-CYBER-1-REGRET-LDS-DESK-0](RESULTS.md#L44369 "id:2026-08-24-verdict-math-cyber-1-regret-lds").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search] The wall-lifted
  closure re-read resolves REGRET-LDS's censored half on the
  PARK branch: all three previously censored roots reach the
  full 96-expansion budget (max wall 898.9 s v the 3600 s
  emergency cap, which never fired) and NONE solves at any
  deviation count — the combined six-root picture is now
  root-level fully observed (502 expansions / 6,308 scores):
  5/6 exhaust 96 unsolved, 1/6 solves via its known
  single-deviation rescue, ZERO multi-deviation solutions.
  Naive theta_0-ranked REGRET-LDS PARKS at the 96-expansion
  scale; next branch = ACTION-BASIS / value-quality. Measured
  time split (superseding the calls/s inference): world
  materialization is 73-89% of search wall — the symbolic
  world, not the 19M model, is the binding cost of MathWorld
  search. Copy-modification defects disclosed (inherited
  provenance head hashing the parent driver — run identity
  established by git; stale docstring; wall_cap_s unreceipted),
  all fixed forward in the booking commit.
  ([VERDICT MATH-CYBER-1-REGRET-WALLLIFT-0](RESULTS.md#L44619 "id:2026-08-24-verdict-math-cyber-1-regret-walllift").)

- [SINGLE-SEED] [REGIME-SCOPED: calculus search] The
  (label, sibling-index) ACTION-BASIS program schema is
  compresses the median action 5.75x (its booked completeness
  claim was UNVERIFIED-as-measured and is corrected by the
  -QUAL amendment; the semantic decoder qualification is the
  bullet below) (program med 28 v child med 161 GCTok
  tokens) — but the desk lands BETWEEN, not promoted: the
  program TAIL stays expression-dense because rule targets are
  serialized sub-expressions (program CV 1.69 > child CV 1.20,
  so the MINLEN length confound is NOT removed), and the frozen
  512-fit bar failed mostly on the PARENT PREFIX (p90 555, 15/
  102 states > 512 before any candidate), which no action basis
  can shrink by construction. Registered revival: schema v2 =
  (rule, target_index, sibling_index) with the target INDEXED
  not serialized — bounded length by construction — under its
  own blind-threshold desk; parent-prefix length is a separate
  state-naming lever.
  ([OBSERVATION MATH-CYBER-1-ACTION-BASIS-DESK-0](RESULTS.md#L44747 "id:2026-08-24-observation-math-cyber-1-action-basis").)

- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] The
  semantic ActionProgram schema (rule, first-occurrence AST
  address, child-key-sorted branch index) decoder-QUALIFIES on
  the frozen corpus: 533/533 decodable actions reconstruct
  their exact child with zero wrong-child/collision/range
  failures and no frozen-row operand — including all 122
  multi-occurrence-target actions (first-occurrence
  canonicalization held; branch indices are tiny: 0/1/2 only).
  The real blocker is UPSTREAM: 26/101 corpus decisions (192
  actions) fail the state-string round-trip
  (sympify(state_before) does not reproduce State.key()) — the
  exported str() serialization under-determines state identity
  for a quarter of decisions, an interchange-contract limit
  (srepr export is the fix) that also bears on the axiom
  corpus. Anatomy only; no lengths measured; v2 length desk
  needs round-trip-complete serialization + blind thresholds
  first.
  ([OBSERVATION MATH-CYBER-1-ACTIONPROG-QUAL-0](RESULTS.md#L44860 "id:2026-08-24-observation-math-cyber-1-actionprog-qual").)
- [MECHANISM-CONFIRMED] [math-cyber] [mac] State serialization identity is
  REPAIRED by the versioned srepr corpus under a per-node adaptive
  inverse (plain sympify canonicalizes the world's unevaluated nodes,
  18/827; blanket evaluate(False) breaks the canonical majority,
  771/827): 101/101 decisions bind (v1 75/101) and 640/725 actions
  decode exactly, zero regressions; the residual 85 failures are all
  target_not_in_parent on the 26 newly-bound unevaluated-parent
  decisions — an encoder ADDRESSING residue, not a schema or corpus
  defect (zero wrong_child / collision / out-of-range).
  RESULTS.md#L45054
- [MECHANISM-CONFIRMED] [math-cyber] [mac] theta0's state observation is
  NOT incomplete on the 26 srepr-blocked decisions: the exact engine
  state prints the frozen visible string verbatim 26/26 (its
  canonicalization prints differently 0/26; sympify is not
  idempotent-under-sstr), and zero visible strings map to two distinct
  states across the population (16 distinct states, two 6x cycle
  repeats) — the evaluation structure was lost by interchange parsers,
  never hidden from the model; STATE-ALIAS bar no-fires vacuously
  (no comparable pair; behavioral half unmeasured) and ACTION-SITE
  qualification proceeds ahead of state naming. RESULTS.md#L45227
- [MECHANISM-CONFIRMED] [math-cyber] [mac] The v3 site-addressed
  ActionProgram (rule, (kind, ordinal-among-atoms), branch) is FULLY
  qualified on the frozen corpus: 101/101 decisions bind, 725/725
  actions decode to the exact frozen child, zero
  wrong_child/collision/out-of-range/unaddressable — closing the
  85-failure label-target residue; branching confined to i_parts (141)
  + i_unprod (1); theta0 str() view == interchange sstr() view 102/102;
  fences: nested multi-limit Integral law qualified VACUOUSLY (0 corpus
  actions), ordinal-tie leg unmeasured, branch_index not yet the
  model-facing representation. RESULTS.md#L45392
- [MECHANISM-CONFIRMED] [math-cyber] [mac] The v4 SEMANTIC
  ActionProgram (rule, (kind, first-preorder ordinal), u_choice |
  branch) is fully qualified: 725/725 exact reconstruction, all 256
  i_parts actions decode from a mathematically meaningful u_choice
  (which factor is u; ordinal among eligible x-dependent factors) with
  ZERO ambiguous-u anywhere; reading-order site coordinate changes
  104/402 ordinals vs v3 with no ambiguity; fences: scoped to sympy
  1.14.0, decode shares in-process regeneration (uniqueness +
  addressability, not a cross-process round-trip), i_unprod stays a
  candidate index, nested leg still vacuous. RESULTS.md#L45570
- [MECHANISM-CONFIRMED] [math-cyber] [mac] The v4 semantic program
  serialization measures med 12 / max 19 GCTok tokens (13.4x median
  compression v the full child; zero action-induced 512 overflows; the
  14 over-512 decisions are parent-prefix-only) but the within-decision
  candidate span FAILS its bar (p90 12 > 8) and the pre-registered
  opcode counterfactual fires exactly at threshold (span p90 12 -> 6,
  reduction 0.500 >= 50%): the length nuisance is TOKENIZER-NAMING —
  rule ids cost med 7 / max 15 tokens against <= 6 for all semantic
  content — so the desk STOPS pre-training; next candidate is an
  action-opcode vocabulary desk; PROMOTE never rescored under the
  hypothetical tokenizer. RESULTS.md#L45758
- [MECHANISM-CONFIRMED] [math-cyber] [mac] ActionGCTok (36 reserved
  rule opcodes appended after the frozen 296-token GCTok, ids 296-331,
  vocab 332) is a drift-free EXTENSION: token-identical to legacy over
  all 207,190 birth-diet strings + 929 frozen MathWorld strings,
  725/725 v4 programs round-trip, and it reproduces the booked opcode
  counterfactual number-for-number (program med/p90/max 5/8/8, span
  p90 6, zero action-induced 512 overflow) — implementation-fidelity
  rung, lengths not a new discovery; fences: future diets must stay
  literal-"<"-free or re-run the legacy bar; paired STATE-v-PROGRAM
  arms must share the extended vocab/init/rows. RESULTS.md#L45932
- [MECHANISM-CONFIRMED] [math-cyber] [mac] REUSE fires on theta0's
  exact 103,595-row birth diet: 70.78% row-weighted / 71.62%
  edge-weighted relabels deterministically into a unique v4
  ActionProgram (micromodel shards 72.0% pooled, step_chains 58.0% —
  inverting the registered prior's source ordering); no_engine_edge
  22.5% (unresolved 13,730 + integration-constant offsets 9,267),
  parent str-round-trip failures 6.71%; matched paired-training subset
  = 73,324 rows; i_unprod branch>0 exposure is MATERIAL in the diet
  (1,002/2,894 pairs on 2-sibling sites) so its semantics decision
  gates the matched-subset prereg; zero ambiguous/target/outside-v4
  classes. RESULTS.md#L46128
- [MECHANISM-CONFIRMED] [math-cyber] [mac] i_unprod's opaque branch is
  replaceable by ONE semantic ordinal: over all 2,894 PDC-matched
  edges (2,888 parents, parity-gated 0 failures against the frozen
  rule), even the minimal scheme S3 = which-additive-term covers
  everything with zero collisions (S1/S2 too); distinct candidates
  per site never exceed 2, so the emission-cap set-order hazard is
  vacuous; the desk's branch-exposed count (981, matched-site raw
  emission) and PDC's (1,002, any-site accepted) differ by definition
  on three axes, both stand; next: term_index qualification rung, then
  the fully semantic program basis gates the paired experiment.
  RESULTS.md#L46337
- [MECHANISM-CONFIRMED] [math-cyber] [mac] The CANONICAL semantic
  ActionProgram — (rule, site) | i_parts +u_choice | i_unprod
  +term_index, site = (kind, first-preorder ordinal) — is fully
  qualified: 725/725 corpus actions decode with zero regression, all
  2,894 PDC i_unprod edges decode exactly from term_index
  (parity-gated), and no opaque child-key branch remains in the decode
  law across the measured legs (accepted-set intersection verified
  never load-bearing, 13/13 corpus term-sets unpruned); vacuity fences
  (nested/definite legs) continue; the representation arc is CLOSED
  and the paired STATE-v-PROGRAM experiment is gated only by its own
  preregs. RESULTS.md#L46519

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The frozen ActionProgram
  interchange fixture for Axiom Tranche A exists and is
  self-qualified: full 101-parent / 725-action corpus with 725/725
  structured-field replay and zero same-program/different-child
  collisions, plus all 2,894 PDC i_unprod stress edges replaying
  exactly from term_index (separate denominator); ActionGCTok
  program_text round-trips everywhere but is a serialization
  diagnostic — structured fields are the semantic identity; program
  keys are a map to children, not a bijection (491/725 distinct);
  the durable relay carries a transparent pre-delivery amendment to
  param_kind none|u_choice|term_index. Delivery stays Artin-manual.
  RESULTS.md#L46685

- [SINGLE-SEED] [math-cyber] [mac] MATCHED-SUBSET materialization
  NO-FIRE at 73,323/73,324: the neutral paired artifact
  reconstructs and exactly replays the FINAL canonical
  ActionProgram on every emitted row (tok round-trip and collision
  bars clean; STATE p50 17 v PROGRAM p50 5 tokens, descriptive),
  but ONE historical i_heurisch edge is engine-irreproducible —
  sp.integrate now emits the expanded-log spelling, byte-identical
  to the i_linear_basis child, so seen-dedup removes the edge (0
  hits in 25 fresh-interpreter samples); artifact stays
  UNQUALIFIED, denominator not shrunk; decision (registered
  censoring class v hold) is Artin/GPT's. RESULTS.md#L47013

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The neutral paired
  artifact is QUALIFIED under the amended censoring ontology with
  K=0: all 73,324 historical PDC-matched rows are paired-eligible
  (59,587 distinct transitions), every row exactly replaying its
  FINAL canonical ActionProgram; the registered prior (one
  engine-irreproducible i_heurisch row) was REFUTED — the row
  decoded in the seed-0 pooled main pass, evidence consistent with
  warm/fork-inherited interpreter state mattering beyond the hash
  seed (factors not separated); censoring law banked untriggered;
  paired STATE-v-PROGRAM now gated only by its own design/loss
  prereg. RESULTS.md#L47241

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The STATE-v-PROGRAM
  causal paired-birth design is frozen and mechanically qualified
  before any weight exists: shared bitwise-pinned init (19.1M,
  build_model(332, ctx=4096)), target-blind deterministic batch
  plan (6,876 steps, 12-row tail retained), zero over-cap rows in
  either arm (max 441 v 223 of cap 512), prefix-masked
  per-row-normalized continuation CE verified against a hand
  loop, and outcome-blind sibling-ranking adjudication on a fresh
  9600-9619 band (McNemar 0.05; 725 corpus demoted to rider);
  continuation-token compute ratio STATE/PROGRAM = 3.63x is
  reported, never equalized; birth/eval/training each need their
  own GO. RESULTS.md#L47520

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The frozen STATE-v-PROGRAM
  primary evaluation band exists and is qualified: 80/80 episodes
  under the exact 101-corpus greedy-hce law (74 solved), 72
  primary-eligible multi-sibling decisions with every candidate
  dual-represented (child_sstr + canonical program) and
  replay-exact, zero training-parent overlap in the primary
  denominator; two live findings booked with it — i_usub emits
  two children at one site on 4 fresh parents (a corpus-vacuous
  leg, excluded-with-count; i_usub semantic parameter = named
  residue) and the eval mixture is u_choice-rich (110/509) v 3
  training rows, a named confound the paired-birth prereg must
  carry; bytes sha-pinned, world never re-enumerated downstream.
  RESULTS.md#L47746

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The paired-birth
  instrument is fully qualified end-to-end: the MPS backward smoke
  passes all 9 bars (both 19M arms resident and updating
  independently through real backward/clip/AdamW/OneCycle on the
  longest real batches, ~1.65 s/paired stress step, 2.48 GB MPS;
  production init byte-unchanged; zero production paths); the
  production hard-assertion chain (full-hash pins, plan sha,
  73,324 unique rows, 0 cap violations) exercised; u_choice/
  term_index diagnostic strata frozen pre-weights (0/72 u_choice
  labels — distractor-only) and NO directional outcome prior was
  supplied before weights, recorded; production 6,876-step birth
  ARMED behind one explicit GO with a single registered pre-launch
  fix candidate (asserts to SystemExit). RESULTS.md#L48019

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The birth instrument is
  HARDENED and requalified: zero executable asserts remain (all
  registered invariants are SystemExit gates that survive
  python -O, optimize_flag receipted), non-finite losses/grads
  abort BEFORE any optimizer mutation (error_if_nonfinite clip),
  production completion gates (6,876 finite losses per arm +
  scheduler terminal law) precede checkpoint writes, and full
  per-arm compute accounting lands in the production receipt; the
  requalifying MPS smoke re-fires all 9 bars with 11/12 values
  bit-identical to the pre-hardening run (single last-value ULP
  divergence = the standing mps nondeterminism); production birth
  stays armed behind the unchanged GO. RESULTS.md#L48188

- [SINGLE-SEED] [math-cyber] [mac] The paired STATE-v-PROGRAM
  production birth COMPLETED under the frozen causal law:
  6,876/6,876 optimizer steps in both arms from the shared
  bitwise-pinned init, all hardened gates clean, checkpoints
  sha-pinned; the padded/continuation token totals recompute
  bit-exactly from the frozen plan (order-certifying), and
  state-v-program weight separation exceeds each arm's drift from
  init (independent trainings); epoch losses are descriptive only
  (different token distributions — never a comparison), the
  9600-9619 eval bytes remain unopened by trained-model scoring,
  and no directional outcome prior exists on either side of the
  weights; adjudication needs its own GO. RESULTS.md#L48263

- [SINGLE-SEED] [math-cyber] [mac] PROMOTE-PROGRAM: under the
  fully pre-registered causal paired design, the canonical
  semantic ActionProgram target beats full-state rewriting at
  sibling ranking on the frozen fresh band — top-1 65/72 v 45/72
  with a strictly one-sided discordant split (20-0, PROGRAM never
  loses a decision STATE wins), exact McNemar p = 1.9e-06, MRR
  0.948 v 0.726, zero score ties and min margin 0.042 (not
  float-fragile), at 3.63x fewer target tokens from identical
  init/data/optimizer exposure; direction+significance are
  within-realization — magnitude unreplicated pending n>=3 paired
  births (RESOLVED 2026-08-26: direction REPLICATED in all three
  paired births, see the REPLICATED bullet at RESULTS.md#L49071);
  scope fences: this-mixture treatment claim only,
  u_choice measured as distractor behavior, sibling ranking not
  solve-rate. RESULTS.md#L48429

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The n=3 replication is
  armed at the design level with zero outcome contamination: seeds
  10001/11001 fixed by the registered deterministic law
  (9001+1000k), both inits frozen and sha-pinned pre-outcome
  (cross-process bit-exact regeneration verified, and the same
  recipe at seed 9001 regenerates the original init bit-exactly —
  one construction, seed the only difference), and the resolution
  language frozen before any second weight: REPLICATED-DIRECTION
  requires PROGRAM > STATE in all three pairs (reversal OR tie
  blocks), per-pair p<.05 not required, magnitude
  descriptive-only at n=3, no pooling of the 216 repeated
  decisions; each birth needs its own GO. RESULTS.md#L48621

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The replication birth
  instrument is armed: SVPBIRTH_SEED plumbing accepts only the
  two law-registered seeds (10001/11001) with full-hash init
  mapping, per-seed refuse-if-exists paths, and bidirectional
  byte-protection of every seed-9001 production artifact; the
  seed-10001 MPS backward smoke re-fires all 9 bars with
  identical structure (batch selection, seq lens, byte-identical
  mps allocation) and init-appropriate different losses; the
  audited diff contains zero seed-dependent changes beyond init
  mapping/output names; each replication birth still needs its
  own explicit GO. RESULTS.md#L48765

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The first replication
  paired birth (seed 10001) completes under the frozen law:
  6,876/6,876 steps both arms, all -HARDEN completion gates
  pass, both token-accounting dicts bit-identical to the
  seed-9001 realization (the batch plan is seed-independent),
  losses and RSS differ only at the realization level, every
  seed-9001 artifact byte-unchanged; the weights stay UNSCORED
  until the seed-11001 birth exists (registered blinding order)
  and no STATE-v-PROGRAM claim is made. RESULTS.md#L48826

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The second replication
  paired birth (seed 11001) completes under the frozen law:
  6,876/6,876 steps both arms, all -HARDEN completion gates
  pass, token accounting bit-identical to seeds 9001 and 10001
  (seed-independent batch plan), realization-level quantities
  (losses, RSS, wall) differ as expected, seed-9001 artifacts
  gate-asserted and seed-10001 externally verified byte-unchanged;
  all three paired births now exist and BOTH replication pairs
  stay unscored pending the scoring GO under the frozen
  72-decision law and the preregistered n=3 resolution.
  RESULTS.md#L48911

- [REPLICATED] [math-cyber] [mac] REPLICATED-DIRECTION: the
  ActionProgram-over-state advantage holds in all three
  independent paired births under one frozen artifact, batch
  plan, eval band, and byte-frozen scoring law — PROGRAM top-1
  65/72 in every realization v STATE 45/43/44 (deltas +27.8 /
  +30.6 / +29.2pp, median +29.2), zero STATE-only discordants in
  any pair, per-pair exact McNemar p 1.9e-06 / 4.8e-07 / 9.5e-07
  (p<.05 not required by the frozen law); cross-birth rider:
  PROGRAM correct in all 3 births on 63/72 decisions v STATE
  38/72, and on 15/72 PROGRAM is right in all three while STATE
  is right in none; magnitude descriptive at n=3, 216 repeated
  decisions never pooled, band/mixture/not-solve-rate and 3.63x
  token-asymmetry fences carry. RESULTS.md#L49071

- [MECHANISM-CONFIRMED] [math-cyber] [mac] A second untouched
  task-sampling evaluation band (seeds 9700-9719, +100 spacing
  law, collision-scanned fresh) qualifies with all 8 registered
  bars: 79 primary decisions of 88 (75/80 episodes solved),
  zero training-parent and zero oldeval-parent visible-cur
  overlap in the denominator (5+1 overlapping rows excluded
  first-cause, edge overlaps reported never merged), the 3
  schema exclusions independently re-derived as the known
  two-child i_usub residue, u_choice distribution shift recurs
  (61/79 decisions carry u_choice candidates, 0 labeled), bytes
  frozen before any trained model saw them, and the
  GENERALIZES-DIRECTION resolution language registered
  pre-materialization. RESULTS.md#L49354

- [REPLICATED] [math-cyber] [mac] GENERALIZES-DIRECTION: the
  replicated ActionProgram advantage carries onto a second,
  never-before-seen task band (79 fresh decisions, zero
  visible-cur overlap with training or the first band) in all
  three frozen births — PROGRAM top-1 74/69/72 v STATE 54/56/50
  of 79 (deltas +25.3/+16.5/+27.8pp, median +25.3), per-pair
  McNemar riders 1.9e-06/4.4e-03/4.8e-07; seed 10001 is the
  honest attenuation case with the program's first nonzero
  STATE-only discordants (3); direction holds in both u_choice
  strata; PROGRAM correct in all 3 births on 66/79 v STATE
  42/79, inspectable failure sets persisted as mathematical
  objects; true target-length asymmetry ~4.8x at median stays
  the named competing mechanism — no "more mechanism" claim;
  magnitudes never pooled across bands. RESULTS.md#L49580

- [MECHANISM-CONFIRMED] [math-cyber] [mac] SCORING-LENGTH-PLAUSIBLE
  (desk, frozen 50% criterion): summed-lp (alpha=0) halves the
  median PROGRAM-STATE top-1 gap in both bands (21 to 9, 20 to 8)
  yet PROGRAM stays strictly ahead in all 30 band x birth x alpha
  cells — evaluation normalization carries roughly half the gap
  MAGNITUDE and none of the DIRECTION; PROGRAM rankings are
  near alpha-invariant (0-6 rank changes) while STATE gains
  monotonically toward alpha=0 (16-23); the advantage persists in
  the modest-length-spread stratum (6/6 cells) and in modest-T
  i_heurisch; PROGRAM's three never-right decisions are the
  longest-by-median STATE targets (trigsimp/together); registered
  house prior on the vocabulary was WRONG (booked); scope:
  evaluation normalization only, training length/entropy still
  confounded; PROGRAM-PAD + OPAQUE-SHORT-ACTION causal controls
  banked, nothing trained. RESULTS.md#L49799

- [MECHANISM-CONFIRMED] [math-cyber] [mac] REDESIGN-REQUIRED
  (coverage desk): the 73,324-row training set collapses to just
  33 distinct whole-action tuples, and ~32% of eval-band scoring
  candidates are whole-action OOV (entire rule families
  cancel/euler/factor/i_apart/trigsimp never appear as training
  targets), with one trigsimp-labeled OOV decision per band — so
  an opaque whole-action categorical control would confound
  compact identity with OOV exposure and is blocked pending
  redesign (full-space or atom-level code assignment;
  renamed-atoms arm inherits coverage exactly); bounding fact:
  zero decisions on either band are decided by coverage alone
  (every covered label faces a covered rival); the
  program_wrong3 trigsimp/together anatomy re-reads as EXPOSURE
  SCARCITY (0- and 7-target rules), and the H(child|state,
  action)->0 schema-history reading is consistent with the
  record (u_choice/term_index added exactly where needed; i_usub
  the measured exception). RESULTS.md#L49993

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The renamed-atoms
  control arm is RETIRED as unidentifiable: ActionGCTok encodes
  each rule as one dedicated action-only opcode ID (15/15 used
  opcodes have zero STATE/prompt occurrences across 73,324 rows)
  and the model trains from scratch, so renaming rule atoms is a
  vocabulary permutation distribution-identical to a seed change;
  cross-channel token sharing is confined to digit/space/newline/
  "u" byte tokens; superseding design banked — a 34-token
  dedicated code alphabet with FACTOR-OPAQUE (per-coordinate
  codes, preserves cross-state reuse) v HASH-OPAQUE (whole-tuple
  sha code, destroys factorization) at matched width 8 (+31%
  target-length v canonical, priced; a reversed-direction draft
  of that delta was caught by the pre-booking audit); the
  H(S'|S,A)=0 framing is refined to the triple sufficiency/
  compactness/reusable-factorization. RESULTS.md#L50090

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The FACTOR/HASH
  causal-control encoding pair qualifies: injective
  factor-boundary payload and 4-round Feistel bijection
  (HASH = P(F(A)), review's injective-permutation construction
  replacing truncated sha) verified collision-free with exact
  inverse over the full 884,736-tuple scoped domain (overflow =
  registered NO-FIRE; >15x headroom over every observed
  coordinate), every training action and band candidate
  encodes/decodes in both arms, base-8 alphabet gives zero
  zero-exposure atoms (FACTOR skew 5,324x disclosed with a
  registered thin-atom rider for the birth prereg; HASH
  near-uniform), fixed width 8 + standing EOS makes the FACTOR
  v HASH contrast alpha-free by construction (mean==sum
  ranking, registered scorer gate), priced at 1.476x canonical
  program target tokens / 2.461x under STATE; three-arm birth
  designed with deterministic order rotation and frozen freeze
  order, nothing launched. RESULTS.md#L50229

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The FACTOR-v-HASH
  mechanism experiment is fully armed under a strict freeze
  order: three-arm birth law (CANONICAL-340/FACTOR/HASH, one
  shared init, seed law 12001+1000k, deterministic order
  rotation), FACTOR-WIN/HASH-WIN/INCONCLUSIVE resolution
  language (with the registered prohibition on reading
  INCONCLUSIVE as "compact identity suffices"), coverage and
  thin-atom riders all frozen at 4b4400ec BEFORE the third
  untouched band existed; the band then qualified with all 11
  bars (69 primary of 75 decisions from seeds 9800-9819, zero
  training/band1/band2 parent overlap, the single exclusion the
  known two-child i_usub residue, zero FACTOR/HASH roundtrip or
  domain failures over all 531 candidates, labeled tuples 69/69
  training-covered with 66/69 decisions carrying OOV
  candidates); yield ran below the registered regime (69 v
  ~75-85, booked); no trained model has touched the bytes;
  triple birth is the next separate GO. RESULTS.md#L50521

- [MECHANISM-CONFIRMED] [math-cyber] [mac] The three-arm
  mechanism birth (CANONICAL-340 / FACTOR / HASH, seed 12001)
  completes in lockstep: 6,876 steps per arm from one
  bit-identical shared vocab-340 init (177 tensor comparisons),
  per-batch optimizer lockstep gated every step, rotation
  exactly 2,292 per order; CANONICAL's continuation-token totals
  are bit-identical to the prior PROGRAM lineage while FACTOR
  and HASH land exactly at the priced fixed-width totals
  (1,979,748, byte-identical to each other); a pre-launch audit
  caught the smoke-created unpinned init AND two hardcoded-true
  bar fields in the first smoke receipt (frozen-as-record,
  superseded by a 9/9 derived-counter smoke); all three
  checkpoints remain UNSCORED pending the single preregistered
  joint scoring GO. RESULTS.md#L50712

- [SINGLE-SEED] [math-cyber] [mac] INCONCLUSIVE (frozen law,
  mechanical): explicit/local action coordinates (FACTOR) did
  not separate from the same whole-action information behind a
  fixed invertible Feistel scrambling (HASH) on the fresh
  69-decision band — 60/69 v 61/69, discordant 3/4, exact
  McNemar p=1.0, MRR .932/.940 — under a normalization-free
  fixed-width contrast (mean/sum full-ordering identity gated
  138/138); CANONICAL-340 bridge 62/69 (descriptive); thin-atom
  and OOV-rival riders show no visible mediation; scope: single
  realization, never an equivalence claim, never "compact
  identity suffices"; live alternatives — 33-tuple training
  support may leave factorization nothing to compress, and
  token-statistics mediation untested; next desks banked
  (larger action support; replication seeds 13001/14001).
  RESULTS.md#L50928

- [MECHANISM-CONFIRMED] [math-cyber] [mac] Support-opportunity
  census (deterministic, auditor-recomputed):
  none of the three scored SVP bands (220 primary decisions)
  tested selection of an unseen whole-action combination —
  labels RECOMBINATION-OOV 0/220; training support is 33 tuples
  with effective support exp(H)=7.94, top-5 mass 83.6%,
  HHI 0.159; recombination-OOV rival mass is 29 and confined to
  the i_parts u_choice family (CORRECTED READING 2026-08-27,
  SEMANTIC-SUPPORT-QUAL-0: under semantic (param_kind,
  param_index) blocks these are NEW-PARAMETER extrapolations,
  not recombinations — the marginal-class count stands, the
  compositional reading does not); frozen decision rule (5%
  threshold, named before counting) resolves B: design a
  prospective OOV-LABEL/RECOMBINATION challenge before spending
  replication seeds 13001/14001; scope: deterministic census of
  the pinned artifacts, primary-eligible decisions only, marginal
  field-support convention, zero model access — prices
  opportunity, never explains the INCONCLUSIVE.
  RESULTS.md#L51045

- [MECHANISM-CONFIRMED] [math-cyber] [mac] Semantic-support
  requalification (amendment, deterministic, auditor-recomputed):
  the marginal RECOMBINATION-OOV class conflated numerically
  identical but semantically conditional parameter values — under
  R/S/P factor blocks all 29 marginal-recombination rivals plus
  band3's NEW-FACTOR-VALUE rival are NEW-PARAMETER, and the
  scored record contains ZERO strict within-rule recombinations
  (label or rival, any band); exactly 3 latent strict challenge
  cells exist (i_parts I1 u_choice0; i_unprod I1 term2/term3 —
  the cleaner pair), matching the registered house expectation;
  frozen rule resolves B: targeted exact-engine construction, a
  natural-generator yield pricing unsupported by the record;
  scope: support-analysis ontology only, prior desk's counts
  valid under its registered marginal convention, engine
  legality/teacher selection of the 3 cells undetermined.
  RESULTS.md#L51192

- [MECHANISM-CONFIRMED] [math-cyber] [mac] Strict-grid
  constructibility pilot (exact-engine, sacrificial, zero model):
  the held-out i_unprod cells (I1 term2/term3) ARE constructible
  as genuine unique teacher-selected labels under the ordinary
  legal-set/hce law — 52 and 32 distinct burned parents, 2
  construction families each, all six covered controls feasible
  from the same families (A CLEAN-GRID-FEASIBLE on the frozen
  SPACE-3+4 union); route required real heurisch blockers
  (op-cap/inner-Integral) plus small non-integrable distractors
  controlling site ordinal via canonical Add order (spaces 1/2
  resolved C, space 3 D on the family-diversity clause);
  i_parts NOT constructible in any of the four spaces (heurisch
  or `together` always outranks); scope: constructibility facts
  only, never difficulty/learnability, all 566 pilot parents
  burned, final challenge + inferential law preregistered later.
  RESULTS.md#L51335

- [MECHANISM-CONFIRMED] [math-cyber] [mac] CHALLENGE NO-FIRE
  (strict-grid final challenge, frozen law): all 240 fresh
  CH-F3/CH-F4 bases qualified with zero block failures (the
  pilot construction recipe is fully robust on fresh
  parameters), but stratum CH-F4|t1 filled only 4 of the frozen
  N=12 — the fresh two-pair bank's term-index distribution
  shifted under the parameter change (CH-F4 t0..t5 =
  24/4/12/20/28/8) exactly where the registered transport
  sentence placed the risk, and the NO-FIRE law did its job; no
  substitution, no pooling, no N revision; zero challenge
  decision bytes exist and the frozen scoring/inferential law is
  unconsumed; scope: instrument-population result, never a
  FACTOR/HASH claim; successor design options booked as
  assessment, each its own GO. RESULTS.md#L51720

- [MECHANISM-CONFIRMED] [math-cyber] [mac] CHALLENGE
  MATERIALIZED (DESIGN-1, frozen law, sealed unscored): all six
  strata filled (CH-F3 28/40/36, CH-F4 114/52/102 v N=12) over
  720/720 qualified fresh bases; 72 matched site-pair blocks /
  144 primary decisions frozen with exact gated structure (48
  held-out I1 t2/t3, 48 matched covered I0, 24+24 t1
  calibration, D balance 6/6 per stratum) + 72 robustness
  states; zero overlap with training/bands/566 pilot/720
  DESIGN-0 burned parents; codeword rider: held-out FACTOR codes
  are Hamming-1/prefix-7 edits of trained codewords, HASH codes
  Hamming-5/prefix-2 (code geometry only, predicts nothing);
  transport caveat proved again per stratum (CH-F4 t1 4.75x its
  pricing, t2 below its registered band); bytes anchored by
  receipt decisions_sha (1.2 MB file untracked per logs
  doctrine); scope: two held-out cells, one frozen HASH
  permutation, scoring is the next GO's single joint run.
  RESULTS.md#L52017

- [SINGLE-SEED] [math-cyber] [mac] MIXED/INCONCLUSIVE (frozen
  joint law, mechanical): the strict-grid challenge did not
  jointly distinguish FACTOR from HASH — held-out 7/48 v 6/48
  (McNemar p=1.0); the matched-transfer sign test fired NEGATIVE
  (0+/6-/42 zero, p=0.03125) but every nonzero-q block is a HASH
  covered-to-heldout gain off a covered-I0 floor of 0/48, and
  the frozen conjunction (needs HELDOUT-HASH-WIN) correctly
  refused STRONG-HASH; the constructor distribution is a FLOOR
  regime for all arms (CANONICAL held-out 4/48; CH-F4 strict
  cells 0 everywhere); descriptive residue: FACTOR is the only
  arm with zero t1 site-shift loss (19/24 both sites) and leads
  CH-F3 t2 6/12; scope: single realization, one frozen HASH
  permutation, two held-out cells, no equivalence from null,
  earlier STATE-v-PROGRAM result untouched; next question banked
  (challenge distribution nearer the natural manifold), own GO.
  RESULTS.md#L52132
- [MECHANISM-CONFIRMED] [math-cyber] [mac] GRID-DIET-DESIGN-0
  split verdict: the balanced covered-grid augmentation FIRED
  (all 12 {family x cell} buckets >= K=128, 1,536 rows, zero
  held-out I1/t2-t3 labels by triple check, batch plan 7,020
  frozen) while the fresh eval pair NO-FIREd on one stratum
  (CH-F4|t2 22 v N=24) — term-index proportions again failed to
  transport between parameter banks, in both directions in one
  run (t2 3.8% v 9.5% priced down, 31.3-31.7% v 27.8% up); the
  frozen fill law refused, no partial eval bytes were sealed,
  and the augmentation stays adoptable under the pre-frozen
  disposition. Fences: constructor-style exposure by design;
  pricing register non-IID; zero model access.
  RESULTS.md#L52476
- [MECHANISM-CONFIRMED] [math-cyber] [mac] GRID-EVAL-DESIGN-1
  materialized the fresh calibration/heldout pair on the first
  successor attempt: all six strata >= N=24 (min CH-F4|t2 74),
  144 matched blocks / 432 states, zero block failures, zero
  overlap against 18,792 burned parents and all 4,536 train-side
  target integrands; the frozen margin law (size every stratum
  to survive the measured 2.5x adverse transport) absorbed this
  run's worst miss (CH-F3 t2 at 1.56x adverse) — the constructor
  recipe stands at 9,672/9,672 qualified bases over five
  materializations. heldout_test.jsonl sealed until the frozen
  calibration gate fires; seed-15001 paired birth unblocked.
  Fences: pricing non-IID; constructor-style scope only.
  RESULTS.md#L52702
- [MECHANISM-CONFIRMED] [math-cyber] [mac] GRID-BIRTH-15001
  sealed: paired FACTOR/HASH birth over the frozen 74,860-row
  balanced-grid diet from one bit-identical seed-15001 init —
  7,020 updates and 2,021,220 continuation tokens per arm
  exactly, per-batch equal-compute gates green on all 7,020
  batches (shapes/lengths/masks/non-pad identical F v H), order
  law 3,510/3,510, zero held-out I1/t2-t3 labels re-gated at
  load; both checkpoints sealed UNSCORED (F 6ef7b85c, H
  3b9da5a7) with zero evaluation-artifact dependency in the
  birth driver. Fences: single realization (15001); loss curves
  descriptive only; calibration gate (72/96 both arms) must fire
  before heldout ever opens. RESULTS.md#L52925
- [SINGLE-SEED] [math-cyber] [mac] CALIBRATION-SCORE-15001:
  SUPPORT-NOT-LEARNED — after 256 balanced constructor-style
  examples per covered whole action, both arms fail the frozen
  competence gate on fresh covered-I0 strict states (FACTOR
  43/96, HASH 42/96 v 72/96), with a family-structured shared
  anatomy (CH-F4 strata 16-19/24, CH-F3 near floor incl. 0/24)
  consistent with parameter-extrapolation distance (eval CH-F3
  banks outside the trained P-degree/frequency ranges); the
  sealed test stays unopened, no compositional claim licensed
  in either direction, max F-H gap 4 solves inside the ~6-solve
  noise fence. Fences: within-support reading only; held-out is
  BY SITE not by base; effective candidate set is n-1 (index 0
  never label, never top-ranked); seed 15001 only.
  RESULTS.md#L53128
- [SINGLE-SEED] [math-cyber] [mac] CH-F3-NUISANCE-DESK-0:
  RANGE-SENSITIVE with the axis inverted from the prior — the
  covered-cell collapse is carried by the P-FORM/DEGREE-CLASS
  axis (CORRECTED in place by IN-SUPPORT-CONFIRMATORY-DESIGN-0:
  P-IN reused exact trained forms while P-OUT used novel
  degree-10 forms, so form identity and degree class are
  confounded and no claim separates them), not trig frequency: pooled accuracy .9889 (trained P, trained c)
  and .9972 (trained P, frequency-extrapolated c 20-25) v .5090
  and .4231 on degree-10 P at either frequency; matched
  templates show no measurable frequency cost on trained forms;
  the P-form/degree-class gap survives legal-K matching
  (unregistered slice); degree-10 P also shifts the teacher's term toward
  t4/t5 (differential censoring, counted). SUPPORT-NOT-LEARNED
  stands; heldout stays sealed AND retired. Banked unclaimed:
  large P-OUT F-H split (D .615 v .231) awaits a preregistered
  paired test. Repair axis for any successor diet =
  polynomial-form coverage. RESULTS.md#L53351
- [MECHANISM-CONFIRMED] [math-cyber] [mac] IN-SUPPORT-
  CONFIRMATORY-DESIGN-0 materialized the successor envelope on
  the first attempt: all four {t2,t3} x {c-IN,c-OUT} strata
  filled hugely (180/180/144/144 v N=24, zero block failures),
  96 matched strict blocks frozen (calibration 96 covered-I0 /
  sealed heldout_test16 192), plus the independent degree-11
  P-OUT robustness artifact (48 primary-t2 + 24 control-t3);
  frequency-stratified competence gate and both confirmatory
  laws frozen for the seed-16001 first realization. Pricing
  lesson booked: engine samples are unrepresentative across
  NOVEL-CLASS product spaces (secondary missed 0.52x/4.75x both
  ways) while the same-scale sample on trained forms priced to
  5%. The nuisance-desk axis language is amended to
  P-form/degree-class (form and degree confounded).
  RESULTS.md#L53641
- [MECHANISM-CONFIRMED] [math-cyber] [mac] GRID-BIRTH-16001
  sealed: first realization of the revised IN-SUPPORT protocol
  — paired F/H from the shared seed-16001 init (pin verified by
  independently rebuilding the init from the seed), every exact
  invariant hit (7,020 updates / 2,021,220 continuation tokens
  per arm, per-batch F/H equality on all 7,020 batches, order
  3,510/3,510, zero held-out labels), init materialized by a
  dedicated pre-step so smoke wrote no production path (the
  15001 deviation closed); checkpoints sealed UNSCORED (F
  c3f7a3e9, H 645fc24f). Fences: single realization; loss
  curves descriptive only; frequency-stratified calibration
  gate must fire before heldout_test16 opens, heldout before
  the secondary P-OUT scorer. RESULTS.md#L53871
- [SINGLE-SEED] [math-cyber] [mac] CALIBRATION-SCORE-16001:
  CALIBRATION FIRED near ceiling — on the in-support envelope
  (trained P forms only, both frequency regimes) FACTOR scores
  47/48 in each regime and HASH 96/96, v the frozen 36/48 +
  12/24 gate; all eight arm x term x regime cells at 23-24/24;
  the frequency-extrapolated c-OUT regime (20-25) costs nothing
  on trained forms at a second seed, cohering with the
  nuisance-desk P-IN result. Heldout authority granted; strict
  heldout scoring precedes the secondary P-OUT scorer. The two
  FACTOR misses share one P form (x^5+x^4, both rank 2) — n=6
  residue, unread. Fences: within-support only; no F-v-H
  reading; sealed-test question untouched. RESULTS.md#L54034
- [SINGLE-SEED] SVP strict-grid heldout STRONG-FACTOR: with polynomial-form support controlled and covered baselines near ceiling (F 94/96, H 96/96), FACTOR completes the two never-trained whole-action combinations at 84/96 v HASH 41/96 (McNemar p=2.6e-12; matched sign 45+/0-, p=5.7e-14; direction survives baseline-miss removal); the split concentrates at I1/t3 (F 37/48 v H 2/48) — the two conjunction legs are near-redundant given the ceiling baselines (one large paired contrast, not two confirmations); seed 16001 only, CH-F3 regime + one frozen HASH permutation bound every claim. RESULTS.md#L54242
- [SINGLE-SEED] SVP secondary P-OUT test REVERSED its prior: on 48 fresh degree-11 covered-I0/t2 states (novel P-form/degree-class), HASH beats FACTOR 33/48 v 15/48 (0 F-only v 18 H-only discordants, McNemar p=7.6e-06) — booked SECONDARY-INCONCLUSIVE under the frozen FACTOR-directional law with the reverse split disclosed; FACTOR's 15 solves come entirely from the two boundary forms (x^11+x, x^11+x^10), 0/32 on interior forms, suggesting factored codes bind to trained coordinate patterns while arbitrary-identity codes degrade uniformly (hypothesis, unregistered); seed-15001 degree-10 desk residue did not transport; same seed-16001 checkpoints as the STRONG-FACTOR heldout result (correlated, different population/question — the strict verdict is untouched). RESULTS.md#L54553
- [SINGLE-SEED] SVP BIRTH-17001 sealed: the init-only replication birth (seed 17001, sole changed variable — 56-line driver diff independently classified zero-substantive, init pin 4384ed98 rebuilt byte-for-byte) hit every exact invariant of the frozen protocol (7,020 updates + 2,021,220 continuation tokens/arm, identical padded/non-pad totals, 3,510/3,510 order, zero held-out labels, wall 3,478.5 s in band); FACTOR 12e19fae / HASH e24237b8 sealed UNSCORED — replication status entirely undetermined until the frozen four-outcome law adjudicates at CALIBRATION/HELDOUT-SCORE-17001. RESULTS.md#L54721
- [SINGLE-SEED] SVP seed-17001 calibration FIRED: the fresh-init arms clear the frozen frequency-stratified gate near ceiling (FACTOR 93/96 = c-IN 46/48 + c-OUT 47/48, three hair-margin rank-2 misses; HASH 96/96; every cell 22-24/24 v the 12/24 floor) — covered competence on trained P forms has now held at two independent inits (16001: F 94/96, H 96/96; per-seed report, never pooled); REPLICATION-NOT-REACHED is off the table and HELDOUT-SCORE-17001 is eligible under the frozen four-outcome law; competence gate only, no F-v-H reading. RESULTS.md#L54872
- [REPLICATED] SVP strict-grid STRONG-FACTOR replicates at a fresh initialization: seed 17001 (init the only changed variable) returns REPLICATES-STRONG-FACTOR under the frozen four-outcome law — F 75/96 v H 63/96 (20/8 discordants, McNemar p=.0357; matched sign 21+/6-, p=.0059; direction survives baseline-miss removal), beside seed 16001's 84/96 v 41/96 (44/1, p=2.6e-12) — two realizations, one fixed dataset/HASH-permutation/population/protocol, per-seed table only, never pooled; effect size is strongly realization-dependent (43 v 12 solve split, the 17001 McNemar one-state sensitive at its alpha bar) and cell-level anatomy does NOT replicate (t3-collapse at 16001 v t3-edge at 17001, descriptive); establishes no seed-population or HASH-permutation generality, and the degree-11 P-OUT reverse split stands booked beside it. RESULTS.md#L55052
- [SINGLE-SEED] SVP HASH-P2 materialized + qualified under the anti-selection law: the first and final realization of the salt-changed Feistel (salt bound to prereg commit 7976613b, first two sha256 bytes big-endian mod 4096) passed every exhaustive bar (884,736/884,736 injectivity + exact roundtrip; P1/FACTOR unchanged; all 74,860 training actions + 963 eval candidate actions covered) and is UNREMARKABLE in every registered census (0 whole-code agreement with P1/FACTOR, prefix agreement within 1.6 sigma of chance at all lengths, P1-like exposure balance) — realization pin 952f332d, independently rebuilt byte-for-byte by a second implementation; zero model/performance evidence exists for P2 (that is the point: selection closed before realization). RESULTS.md#L55538
- [SINGLE-SEED] SVP THREE-ARM BIRTH-18001 sealed: one shared seed-18001 init trained FACTOR / HASH-P1 / HASH-P2 at exactly equal compute (7,020 updates + 2,021,220 continuation tokens per arm, identical padded/non-pad totals across all three, lexicographic six-cycle order census 6x1,170 with every arm 2,340 per execution slot, 21,060 finite losses; P2 realization re-derived pre and post training == its qualification pin 952f332d) — checkpoints ecf5be31 / 1ec2ea43 / 26e4afc3 sealed UNSCORED; no H1-v-H2 or F-v-H comparison of any kind exists yet; permutation-replication status entirely undetermined until the frozen three-arm calibration gate and known-set IUT law adjudicate. RESULTS.md#L55712
- [SINGLE-SEED] SVP three-arm seed-18001 calibration FIRED: FACTOR 96/96, HASH-P1 96/96, HASH-P2 92/96 (min cell 21/24 v the 12/24 floor; H2's four misses all in frequency-extrapolated c-OUT, inside single-seed noise, descriptive only) — the first model ever trained on the P2 code clears the frozen competence gate; covered competence now 7/7 arm-realizations across three seeds and two HASH bijections; KNOWN-SET permutation heldout eligible under the frozen IUT law; gate only, no representation reading. RESULTS.md#L55874
- [SINGLE-SEED] SVP known-set permutation test booked KNOWN-SET-P2-ONLY-STRONG-FACTOR, refuting the naive treatment story: at seed 18001 FACTOR beat the fresh bijection HASH-P2 massively (85/96 v 43/96, McNemar p=4.5e-10, sign 43+/4- p=2.8e-09) but HASH-P1 ALSO completed the withheld combinations (83/96 v 85/96, 2/0 discordants, p=.5 — null, not equivalence); same-init H1-v-H2 sensitivity 46/6 discordants p=1.0e-08 while their covered totals differ by only 4. Per-realization record on one frozen population: FACTOR 84/75/85 stable; HASH-P1 41/63/83 across seeds; HASH-P2 43 — the F-v-H contrast is dominated by CONTROL-ARM variance across seed x bijection realizations, not factorization stability alone; "arbitrary identity cannot complete withheld combinations" is now measured FALSE for at least one realization; which bijection property predicts completion is open and unregistered. Known-set treatment replication only; never pooled; the P-OUT reverse split stands beside it. RESULTS.md#L56104
- [SINGLE-SEED] SVP field-order stage 1 sealed: the causal serialization intervention materialized cleanly — PARAM-FIRST is the literal PERM of the canonical factor payload (884,736/884,736 roundtrips + perm + token-multiset identity in both arms; aggregate exposure exactly equal), and the pre-training structural census matched the prospectively frozen 8->3 prediction from bytes before any model existed (the same 67 late states relocate k=8 -> k=3; the same 29 stay at k=1, group identities gated); the paired seed-19001 birth hit every exact invariant (7,020 updates + 2,021,220 tokens/arm, identical totals, 3,510/3,510); CANONICAL ae0a86e0 / PARAM-FIRST 0fe38f78 sealed UNSCORED — no evidence yet on completion damage/reversal or onset relocation. RESULTS.md#L57071
- [SINGLE-SEED] SVP field-order calibration FIRED: both serializations of the same semantic coordinates learn the covered support near ceiling (CANONICAL 94/96, PARAM-FIRST 93/96; every cell 21-24/24 v the 12/24 floor) — moving the parameter block to the front does not harm covered-support learnability; 9/9 passing arm-realizations of the revised protocol across four seeds, two code laws, two field orders; stage 3 (known-set heldout completion + fresh-run onset relocation) now eligible under the frozen law; competence gate only, no field-order-superiority reading. RESULTS.md#L57246
- [SINGLE-SEED] SVP field-order intervention booked cell B — ORDER-LOAD-BEARING + SOCKET-MOVES: the learned decision step FOLLOWS the relocated semantic coordinate (fresh k_step CANONICAL 8, PARAM-FIRST 3, both matching the structural predictions frozen before training) AND moving it earlier significantly harms completion (85/96 v 78/96, discordants 8/1, exact McNemar p=.0390625) — identity and ordering interact, per the frozen map; PARAM-FIRST's relocated socket fires at k=3 (48/67 of the relocated group immediately) but finishes 49/67 v canonical's 56/67, and it transiently drops 29->11 on the early group while consuming the fronted param block; BOTH endpoints are one-state boundary-adjacent (7/1 discordants would give p=.070; the PF argmax margin is gain 30 v 29), single realization seed 19001, known-set only. RESULTS.md#L57428
- [SINGLE-SEED] FIELD-ORDER replication stage 1 (seed 20001): world + structural 8->3 intervention reproduced exactly from bytes pre-init (per-state maps identical to 19001 census, 96+96; 884,736 roundtrips; 74,860 rows re-gated), init seed sole changed variable (fresh-context semantic diff clean), two-arm birth sealed UNSCORED (7,020 updates/arm, 3,510/3,510 order, all gates green); no calibration/onset/completion evidence exists yet. Scope: Mac/mps, init-only replication, known-set world. RESULTS.md#L57681
- [SINGLE-SEED] FIELD-ORDER replication stage 2 (seed 20001): calibration FIRED — CANONICAL 85/96 (c-IN 42/48, c-OUT 43/48, min cell 18/24), PARAM-FIRST 91/96 (c-IN 47/48, c-OUT 44/48, min cell 20/24), all frozen bars passed both arms; competence gate only, no arm comparison adjudicated, no heldout/onset value computed; joint heldout + onset stage eligible. Scope: Mac/mps, covered support only. RESULTS.md#L57773
- [SINGLE-SEED] FIELD-ORDER replication stage 3 (seed 20001): FAILS-MECHANISM-REPLICATION with significant ORDER-REVERSAL named beside it — PARAM-FIRST k_step=5 not the structural 3 (gain(3) NEGATIVE -12; CANONICAL k_step=8 aligned, margin 17), and completion favors the REORDERED arm (PF 87/96 v C 80/96, discordants 0/7, p=.015625). Across the two realizations (19001 ORDER-DAMAGE p=.039 / 20001 ORDER-REVERSAL p=.016, never pooled) both the decision-step position and the completion direction are initialization-dependent under one frozen world; the 19001 cell-B claim holds only at its registered single-realization scope. Scope: Mac/mps, known-set, two seeds, one world/population/intervention. RESULTS.md#L57839
- [SINGLE-SEED] Field-block credit desk over both FIELD-ORDER realizations (posthoc, descriptive, raw-artifact-only): CANONICAL routes discrimination through the final PARAM block in both seeds (+56/+46 of 96); PARAM-FIRST routes through PARAM at 19001 (+59 at k=3) but through RULE at 20001 (PARAM +17, RULE +70; 70/96 states rescued after trailing at end-of-PARAM, where PARAM still adds positive fixed-rival credit) — initialization-dependent autoregressive credit routing, n=2 seeds, association never causality; SITE top-1-inert all four cells; rescue anatomy names a concrete mechanism by which ranking may overestimate free generation. RESULTS.md#L57971
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: specified diet and recipe] Ranking-to-generation transport FAILS at the maximum possible separation on all four field-order checkpoints: strict-heldout greedy free generation = 0/96 teacher-match everywhere (ranking 85/78/80/87, discordants 85/0-87/0, all p<1e-23) with PERFECT syntax/decode (96/96) and healthy covered generation (67-85/96, though below every ranking reference — the registered calibration fork engages, so the heldout collapse is not attributed purely to strict recombination); the failure is a pure single-field param_index substitution at the withheld coordinate's low digit (first error position 8 canonical / 3 param-first, 96/96 all cells; the model emits the values that co-occurred with that site in training); the desk's rescue validity threat confirmed 70/70 in the central cell. Strict-heldout ranking wins measure the ability to RANK the withheld combination, not to PRODUCE it — one-step greedy scope, four checkpoints, two known populations, no closed-loop claim. RESULTS.md#L58370
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: specified diet and recipe] The 0/96 free-generation collapse is a pure INTERNALIZED-LEGALITY gap, cell A all four checkpoints: legal-trie greedy (hard support only, no teacher signal) lifts strict-heldout generation from 0/96 to 75-87/96 (all p<1e-22) and equals full-sequence ranking state-for-state in 3 of 4 cells (fourth: L 75 v R 80, p=.0625, unresolved; L a strict subset of R everywhere — local legal greedy never beats global scoring); recovery is NOT oracle-forced — zero forced-teacher, every non-early success is the model locally choosing the withheld coordinate among 2-3 legal options while ~99.9% of its unconstrained mass sits on the illegal trained-co-occurrence substitution (teacher token full-vocab rank 3-6, gap ~7-9 nats); calibration ladder repairs identically (67-85 -> 85-94 = R). Scope: four checkpoints, two known populations, one-step; trie is an oracle intervention, never autonomous competence; no closed-loop claim. RESULTS.md#L58795
- [SINGLE-SEED] CLOSED-LOOP-1 assessment: GO — hybrid controller (engine legality + learned preference) is well-posed, leakage-clean (legal sets from successors + program derivation carry no teacher/future signal), and cheap (~4.8 h worst-case, 96 fresh fork-materialized roots); legal-trie greedy dies as an arm (no computational advantage, strict subset of ranking) — nominated arms ENGINE-HCE v MODEL-LEGAL-RANKING v RANDOM-LEGAL, episode-level paired solved endpoint, one inferential contrast; named transport risk: one-step competence was measured on 2-5 designed distractors, natural legal sets run 3-10 median ~7-8 plus generator shift; engine-hce baseline sits at 92% solved (ceiling/power fence); training labels are NOT hce choices (reverse-relabeled lineage), so B-v-A is a genuine policy comparison. Nothing implemented. RESULTS.md#L58969
- [SINGLE-SEED] CLOSED-LOOP-1 population materialized + qualified: 96 roots (24/level L4-L7) frozen at manifest 50c05794, outcome-blind deterministic scan (108 attempts, 12 prior-exposure skips, zero failures/dup/depth-0; the 30 s scan timeout never fired — no construction selection effect) against a 60,697-state exclusion universe; per-category overlap 0/96 in all four frozen categories PLUS 0-hit witnesses against the checkpoint's other two pinned training artifacts; 21/96 roots appear verbatim in non-pinned earlier-lineage data corpora (disclosed — fresh means the frozen categories, nothing broader); sealed and unscored, no checkpoint loaded, no episode run. RESULTS.md#L59428
- [SINGLE-SEED] CLOSED-LOOP-1 fired MODEL-WORSE: the hybrid controller (engine legality + frozen seed-19001 CANONICAL ranking) solves 85/96 v ENGINE-HCE 92/96 (discordants 7/0, exact min-lik McNemar p=.015625; RANDOM-LEGAL 30/96 descriptive — learned preference does large work above bare legality), encoding-confound gate PERMITS preference/transport attribution (2/7 encoder-class) — but the loop was SHALLOW (81/92 A and 78/85 B solves take one decision; i_heurisch legal at depth 0 on 50/96 roots; A/B byte-identical trajectories on 78/96), the firing clears the frozen region by exactly two discordants (dropping the 2 encoder-failure roots gives 5/0 p=.0625), and 4/7 losses are depth-0 expand-choice engine-wall blowups (legal sets 6-8 -> 27-76) whose fate at a larger cap is unmeasured; deep closed-loop transport stays open. Scope: Mac/mps, one checkpoint/seed, one 96-root population, frozen budget. RESULTS.md#L59529
- [SINGLE-SEED] Policy-splice assessment: the 2x2 depth-0 splice desk (AA/BB in-process anchors, BA/AB counterfactuals) is operationally well-defined on the 16 roots with genuine depth-0 A/B choice divergence (6 discordant + 7 concordant-solved controls + 3 concordant-failed; root 93 excluded — B never chose), budget preserved (12 decisions total incl. forced action, 60 s engine wall from root, model wall excluded as registered); AA/BB cannot serve as frozen references (one measured cross-process legal-set nondeterminism instance) so all four cells run in one process with anchor-outcome AND anchor-action nonreproduction as disclosed classes; existing receipts already show the expand externality signature on 6/7 expand roots (depth-1 legal sets 22-76 from 6-8, sstr 1.87-5.7x; root 23 named counter-instance) — enough to nominate branching-factor/expression-length as the cost-proxy family without tuning; encoder det_ambiguous thread stays separate; any splice result is posthoc localization that cannot touch the MODEL-WORSE p=.015625. Nothing executed. RESULTS.md#L59667
- [SINGLE-SEED] Policy-splice desk localizes the CLOSED-LOOP-1 regret to the FIRST ACTION: with 32/32 in-process anchors reproducing the booked depth-0 actions and outcomes exactly, 5 of the 6 causal-eligible discordant roots book FIRST-ACTION-SUFFICIENT (23, 54, 68, 88, 94) and none book TAIL-POLICY-SUFFICIENT — forcing the model's single depth-0 choice defeats the full ENGINE-HCE tail on all four expand focus roots (BA wall-caps 61.9-71.3 s; depth-1 legal sets 37-76 v 7), while handing the model A's first action rescues 5/6 (AB solves in 2) and even wins root 72 where BOTH anchors failed; depth-0 anatomy: hce ranks A's action 1st on all six expand-family roots while the model ranks its own expand/i_sum 1st (A's action 2nd-4th, branching 4.6-12.7x, length 3.9-5.7x) — a preference inversion whose cost lands on the engine; root 78 OVERDETERMINED is encoder-mediated (gloss does not transfer) and the seven ROBUST controls never invoked the model tail. Scope: posthoc desk, 16 known roots, n=6 causal subset, UNRESOLVED tendency, one checkpoint/population/budget; MODEL-WORSE p=.015625 untouched; frontier = depth-0 search-cost preference, cost proxies (branching factor, expression length) nominated unfit. RESULTS.md#L60177
- [SINGLE-SEED] Search-cost-proxy assessment: the first cost instrument should target SEARCH-EXPANSION REGRET only (root 23, the cycle-loss counter-instance, breaks any single search-cost concept and gets a magnitude-criterion negative control, not a blanket rule); deployable family = string-level child measures (log expression-length ratio, log additive-term ratio, Integral-node count — P2/P3 new nominations) computable today from sealed strings for all 687 depth-0 candidates of the 96 development roots (95/96 with full model scores; positional join law mandated, 69/96 roots have duplicate action names); EXACT child branching is DIAGNOSTIC-ONLY — one post-expand stability-law enumeration measures 5.9-21.9 s in the sealed splice raw, so K-candidate online lookahead burns the 60 s budget precisely on the dangerous states; per-candidate hce exists NOWHERE (splice riders carry 16 chosen actions only) and the development desk prices at ~1-3 h queued; lambda is unavoidable (measured top1-top2 S0 gaps median 5.4 nats v log length-ratios ~1.4-1.8, implied lambda ~3-4), development-selected under a frozen rule-shape and transported frozen with the family choice to a fresh sealed population; proxy compute counts against the same 60 s engine wall. Assessment only, nothing computed against outcomes. RESULTS.md#L60346
- [SINGLE-SEED] Search-cost-proxy desk books NO-CLEAN-CHEAP-PROXY, and the failure is the NEGATIVE CONTROL, not focus power: at lambda 4 all three frozen string proxies surgically demote all four expand landmines (first-demote lambda 4 everywhere, collateral 4-5/91, replacement = the i_transcend_div child, zero equal/higher-cost displacements), but root 23's own baseline choice is expand on a 0.086-nat margin, so every expansion penalty flips it at lambda 0.25-0.5 and the frozen conjunction is unsatisfiable — with the descriptive twist that the "failing" flips on roots 23 and 94 land on their engine-solving actions; proxies are valid expansion surrogates (P4 Spearman .70-.87 over 687/687 swept children — P4 itself process-relative, 2/6 replays differ; C2==C3 on 421/687 so ~2.4 independent directions) at microsecond cost (mean 8.7 us/candidate, ~5-6 orders under engine work); confirmation gate BLOCKED mechanically; the conjunction failure hinges on one low-margin root (n=1, no shape claim). Scope: development desk on the known 96-root population, one checkpoint, no rollout, no solve-rate reading; revised control laws are new design needing their own prereg. RESULTS.md#L60820
- [SINGLE-SEED] Residual-path census assessment: the exhaustive 2^8=256 whole-block passthrough cube is exactly implementable on the 8-block pre-norm MicroLM as a runtime loop-skip (verified: blocks in a ModuleList loop, per-block RoPE re-derives positions from 0, final norm/head outside; no weight edit, no cache hazard on the one-forward teacher-forced ranking law); cleanest first census = seed-19001 CANONICAL+PARAM-FIRST same-init pair on the two sealed 96-state populations (booked baselines 85/78 heldout, 94/93 calibration), full cube ~18 min forward compute (svpfoheld20 books 2.1 s per 192 state-batches — an earlier 30.6 s draft figure was svpdcl's wall, caught in audit); near-full tolerance frozen pre-curve at within-2-states with the full k-v-tolerance curve reported; baseline gate shaped as a tolerance coherence check against frozen raws (never a cross-run bit-exact mps precondition); same-init FACTOR/HASH pairs exist at 3+ seeds (single init_pin per receipt) for a second contrast; claim ceiling frozen: inference-time dispensability never implies training necessity. Assessment only, nothing run. RESULTS.md#L60991
- [SINGLE-SEED] Exhaustive 256-mask residual-path census: EFFECTIVE DEPTH IS TASK-DEPENDENT, NOT REPRESENTATION-DEPENDENT, and field order ROUTES computation to different blocks — with perfect baseline coherence (0/96 mismatch all four cells, exact booked totals 85/78/93/94, heldout per-token drift exactly 0.0), strict-heldout ranking is computable at k=1-2 blocks while covered calibration needs k=4-5 (near-full fractions 19-25% v 3.1-3.5%); the C-v-PF depth quantities differ by at most one block and book UNRESOLVED (the multi-signal conjunction fails: min-k direction flips between populations, near-full fractions run opposite), but per-block necessity separates sharply in the frozen paired form — PARAM-FIRST concentrates in BLOCK 1 (deletion -32 calibration / -8 heldout; 31/20 paired-discordant states; singleton 86-87) while CANONICAL runs through BLOCK 3 (deletion -25; 25 discordant; broader singleton profile) — reading E, the depth-axis companion to the booked k_step relocation; the full model is not the envelope maximum in 3/4 cells (best masks 92/86/96-PERFECT/93; heldout PF's k=1 partly weak-baseline artifact since 42 masks beat its full 78). Scope: inference-time facts on two frozen seed-19001 functions, one realization, no training-necessity claim, seed-20001 replication imported as the gate before any architectural claim. RESULTS.md#L61504
- [SINGLE-SEED] Routing-replication assessment: the seed-20001 256-mask cube is runnable with zero regeneration (checkpoints 0a841a5f/b7198ff2, shared init 7c95e77f, frozen scoring raws for both populations 18f27b66/5df6ee83; booked ranking baselines heldout C 80 / PF 87, calibration C 85 / PF 91 — baseline geometry inverts v 19001 on BOTH populations, making the ceiling fence doubly mandatory); full cube recommended over a targeted panel (confirmation-bias hazard, ~10.5 min measured precedent); routing endpoint frozen block-label-agnostic with a four-cell candidate truth table (REPLICATES / NOT-RESOLVED / RECONFIGURES sub-label / SHARED-CONVERGED) and integer floors owed to the prereg; registered mechanism prior = RECONFIGURATION (warranted by an explicitly labeled analogy to the initialization-dependent credit routing, not a layer mapping); task-depth replication law 2/2-arms strict ordering; two-initialization claim ceiling. Assessment only, nothing loaded. RESULTS.md#L61701
- [SINGLE-SEED] Seed-20001 residual-path replication books ROUTING-NOT-RESOLVED at the classifying population — the 19001 representation-routing finding is initialization-specific: 20001 CANONICAL has NO load-bearing calibration block (max deletion cost 6 < the frozen 8 floor; deleting blocks 7/2 GAINS 11/9) while PARAM-FIRST concentrates in BLOCK 0 (deletion -48/-24, 39-state discordance; its dominant block moved {1}->{0}); TASK-DEPTH-PARTIAL 1/2; heldout descriptively REPLICATES routing ({4} v {0}, 15/16 discordant) but at correlated-effective-n ~1-2 (96 states collapse to ~16 signature classes; one 10x-replicated decision type meets the floor alone) and the separating population EXCHANGES roles across seeds. Sharpest cross-seed fact: mask-0 logits are mathematically context-free, exhaustive enumeration over the 7 candidate codes gives an 87/96 problem-blind ceiling in both populations, the 20001 mask-0 sits EXACTLY at it in all four cells (19001: 0/96) and three of four 20001 full models sit at or below it — only calibration PF (91) beats a problem-blind prior, so the min-full-k=0 cells are degenerate and C-v-PF depth books UNRESOLVED (fence ambiguity resolved conservatively). Coherence perfect (0/96 all cells, drift 0.0/<=4.6e-06); receipt prereg-string inherited-literal defect disclosed (prereg_commit correct throughout). Scope: two seeds, no pooling, no mechanism claim; where competence settles (blocks v embedding/head) is itself initialization-dependent, carried as anatomy. RESULTS.md#L62175
- [SINGLE-SEED] Zero-depth-prior assessment explains the 87/96 problem-blind ceiling from evaluation geometry: both sealed 96-state populations are the same seven-code ranking problem (i_unprod term_index 1-5 at one site, i_sum in all 96 states, euler in 44); gold is always term 2 (48) or term 3 (48); the two golds co-occur in 37 states (28 v 9) — the only contradictory precedence pair — so all 144 optimal fixed orderings miss the same 9 gold=term-3 states and 87 = 96-9 is a structural constant (macro-by-signature ceiling 14/16 = 0.875, the misses being two whole cells); mask-0 is an exact first-order Markov action prior (score spread 0.0 C / <=1.4e-06 PF across code recurrences, all 8 cells); the 20001 prior sits at that ceiling and does NOT track first-order training marginals (7-code null) while 19001's i_sum-first prior explains its 0/96; contextual gain/harm over each checkpoint's own prior: 20001 calibration CANONICAL recovers 9/9 of the prior's failures (membership forced, count informative) while harming 11, calibration PF 5/9 v 1, heldout C 0/9 with 7 harms; R = S_full - S0 feasibility: subtracting the 20001 prior costs 22/19/1/15 states. Existing populations hold only 13 matched-conflict states (ceiling 10/13) — a fresh balanced context-discriminating band with a predeclared fixed-ranking ceiling is the next design (GO PRIOR-RESISTANT-EVAL-DESIGN); FACTOR/HASH residual censuses parked until then. Desk census only, nothing loaded or run. RESULTS.md#L62394
- [NULL] [REGIME-SCOPED: calculus search] Prior-resistant band materialization NO-FIRE: the frozen CH-F3 horizon (1,920 bases, all qualified, 5,760 parents burned) fills only 16 of the 48 balanced t2/t3 pairs — the complete legal candidate set nearly determines the HCE-argmin teacher (gold = lowest i_unprod index in 1,728/1,920; 30/36 signatures single-gold; zero t2-and-t3 co-occurrence within a fixed inert-addend count k), and the only 16 fillable states come from identical index sets produced at different k (an inert addend shifts every term index by one; the frozen parity assignment coincided exactly with k, 960/960). Mechanically NO-FIRE under decision D; overlap and ceiling gates never executed; independently verified (zero discrepancies); successor needs a new prereg (vary which i_unprod guess wins while holding the index set fixed). RESULTS.md#L63074
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] Controlled-crossover desk fires: the two-pair skeleton d/dx[x^a sin(cx)] + d/dx[x^b cos(cx)] + Integral(sin(x)/x) + 21x^3 with one pair at exponent 2 produces STRICT state-dependent HCE teacher switches under a FIXED complete legal candidate signature — all 32 classifying primaries qualify, 16 STRICT-A (SIN_LOW) and 16 STRICT-B (COS_LOW) with zero ties and zero mapping violations, one complete cand_sig_id (i_sum + i_unprod term_index 1 + 4), gap exactly 1.0 HCE unit in 32/32 (residual count_ops 17 v 18; the child cancelling the high-degree pair wins), B1-B7 all pass, 0/192 overlap hits, verified by full re-qualification of all 192 burned parents; the e_lo = 1 robustness stratum reproduces the switch at a 3.0 gap. Deterministic construction, one desk, tiny legal set (3 candidates), support-asymmetric targets (A seen 394 times in training, B never) — a scoring confound, not a desk fact. GO V2 PRODUCTION DESIGN; nothing scored. RESULTS.md#L63897
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: calculus search] V2 production band materialized and qualified: 144 fresh bases (e_lo = 1, e_hi {5,6,7,9}, c {29,31,37,41,43,47}, K {33x^3, 27x^4, 35x^3}) burned all 432 parents before qualification, 0 overlap hits, 432/432 qualified, all 72 matched pair keys eligible (FULL-RESERVE) under the exact frozen witness signature (i_sum + I0/t1 + I0/t3 + I0/t5), unique teachers with |gap| 3.0 in 96/96, pair_sha selection of 48 pairs (96 states, 48 A0 / 48 B0), both structural theorems verified over all 24 fixed orders (max top-1 48/96, both-correct pairs 0/48), companion I1/t1-v-t3 available 48/48, verified by full re-qualification. Disclosed: the SIN_LOW prompt is one token longer than its COS_LOW partner in 48/48 pairs (leading unary minus), so a length rule scores 96/96 — the scoring prereg must freeze nuisance-aware baselines and canonical candidate order before any score is read; targets support-substantial (2,267 v 257), never support-matched; I0/t5 unseen-symbol rival present. No model scored. RESULTS.md#L64676
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Raw-view scoring of the V2 matched-pair band (4 frozen checkpoints x FULL / MASK0, exact stored prompts, semantic candidate order, T = 9 total-sum law): state-conditioned ranking observed in 3/4 FULL checkpoints under the registered clause — seed 20001 CANONICAL 96/96 with 48/48 both-correct pairs and 48 correct-direction target flips, seed 20001 PARAM-FIRST 62/96 with 14/48, seed 19001 CANONICAL 29/96 with 0 both-correct but 19 robust top-action-switch pairs in the REVERSED direction (the switch theorem leg; the scorer's coded field counted 2/4, both counts booked), seed 19001 PARAM-FIRST exactly 48/96 predicting B0 everywhere (fixed-ranking class not refuted); all four MASK0 cells are a single fixed action with spread exactly 0.0 and pass every sanity; A0 is never the mask-0 top action (the registered frequency prior was wrong). SEMANTIC-BEYOND-SURFACE NOT IDENTIFIABLE: prompt-length, leading-sign and raw-order rules each score 96/96 on this artifact, so no cell is evidence of mathematical reasoning; deterministic single realizations, no inferential test, companion unscored. RESULTS.md#L65143
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Render-only counterfactual on the SAME 96 frozen states (object, gold, legal candidates, action codes and weights fixed; only the prompt rendering changed, read from the pinned views artifact): the legal-action ranking is causally sensitive to the registered render bundle in all four FULL checkpoints, and the two CANONICAL checkpoints reverse in opposite learned polarities under the same intervention — 20001 CANONICAL collapses 96/96 (48/48 both-correct) -> 48/96 (0/48) under both K-FIRST and LOW-PAIR-FIRST (48 COS_LOW states CUE-FOLLOWING CORRECT-POLARITY), 19001 CANONICAL rises 29/96 -> 48/96 -> 82/96 (34/48 both-correct; 54 states CUE-FOLLOWING REVERSED-POLARITY, 15 whole pairs), 19001 PARAM-FIRST leaves constant B0 for 95/96 (47/48) under K-FIRST (registered render-invariance prior refuted), 20001 PARAM-FIRST 62 -> 47 -> 17/96; RAW replay bit-exact 3,072/3,072 (drift 0.0), MASK0 cross-view spread exactly 0.0 in 4/4, zero SUBNOISE states, zero ties; independently verified. Fences: K-FIRST removes only the registered sign/length cues and still exposes theta (never surface-neutral); LOW-PAIR-FIRST flips a four-feature bundle (never sign alone); which feature is used is unidentified; the frozen SURVIVES reading is degenerate at RAW both-correct 0 and is booked as computed; semantic-beyond-all-surface NOT IDENTIFIABLE by construction; no pooling across seeds or representations; nothing trained. (RESULTS.md#L65490 "id:2026-09-02-verdict-math-cyber-1-prior-resistant-b-b-b")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Exhaustive render atlas: over the complete frozen class of 720 global role-permutation renderings of the same 96 states, each of the four frozen checkpoints (19001 / 20001 x CANONICAL / PARAM-FIRST) reaches the 96/96, 48/48 ceiling under some policy, but NO policy lies within 2 both-correct pairs and 4 top-1 states of all four individual optima simultaneously (near sets 6 / 46 / 91 / 13, intersection empty): finite-class render-preference incompatibility among the four learned solutions, not one weak checkpoint. The lexicographic-maximin discovery render (K, HI_D, LO_D, LO_L, HI_L, W) scores T 78 / 88 / 92 / 96 and B 30 / 40 / 44 / 48 and is the only UNIVERSAL-MAJORITY policy (1/720); UNIVERSAL-STRONG 0/720. RAW replay bit-exact 384/384 on all four; MASK0 spread 0.0; anchors reproduced. Two seeds, seed-correlated cells, discovery not validation, no p-values; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L65657 "id:2026-09-03-verdict-math-cyber-1-prior-resistant")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Fresh-initialization transfer of the atlas-maximin renderer: the renderer (K, HI_D, LO_D, LO_L, HI_L, W) selected by exhaustive 720-policy search on four discovery checkpoints was frozen, then four new seeds (21001 to 24001) were trained as paired CANONICAL / PARAM-FIRST realizations under the identical recipe and scored on the same 96 states under RAW and the frozen renderer only. NO PAIR-MAJORITY TRANSFER (0/4 seeds); the renderer reaches the majority floor (T >= 72, B >= 24) on 1/8 fresh checkpoints and removes 24 to 48 both-correct pairs on the three fresh checkpoints that sit at the ceiling under RAW; RAW itself spans 26/0 to 96/48 across the eight. Five of seven registered priors refuted in the over-optimistic direction. Out-of-sample across training initialization only (same evaluation states; mps realizations, not deterministic seed effects); n = 4 seeds, replication labels, no p-values; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L65784 "id:2026-09-03-verdict-math-cyber-1-prior-resistant-b")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Render-basin incompatibility is prevalent across fresh initialization: the complete 720-policy role-permutation atlas scored on eight fresh seeded checkpoints (seeds 21001 to 24001 x CANONICAL / PARAM-FIRST, same 96 states) shows every checkpoint reaching the 96/96, 48/48 ceiling under some rendering (near-optimal sets of 13 to 59 policies), yet no rendering is near-optimal for all eight, half the pairwise near-set overlaps are empty, and the best worst-case both-correct count achievable by one global rendering over the eight is 1 pair of 48 (fresh maximin render (HI_L, HI_D, LO_L, K, LO_D, W)); no policy is UNIVERSAL-MAJORITY on the eight or STATE-CONDITIONED-CORRECT on all twelve realized checkpoints; the discovery maximin R488 sits in no fresh basin; the discovery cohort's W-first universal-failure family holds on only 863/960 fresh cells. Characterization of twelve realizations of one recipe, no renderer validated, no population rate; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L65859 "id:2026-09-04-verdict-math-cyber-1-prior-resistant")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Cayley-graph render landscape (zero logits): on the adjacent-swap graph of the 720 role permutations, every one of twelve realized checkpoints (four discovery, eight fresh) has a fragmented high-performance region (MAJORITY sets in 2 to 29 components), optimum basins of at most 4.3 % of starts under strict ascent (the booked local-maximum count of 204 to 526 per B field is plateau-inflated: 137 to 494 per field are interior B = 0 floor vertices; corrected by AMENDMENT ...-CAYLEY-LANDSCAPE-0-PLATEAU, RESULTS.md#L65979 "id:2026-09-04-amendment-math-cyber-1-render-atlas"), and no path from the printer's default order to any counterfactual rendering along which no checkpoint loses both-correct pairs (COMMON-MONOTONE PATH ABSENT; RAW's monotone-reachable set is itself alone). The discovery compromise R488 is a local Pareto optimum of the four discovery fields and one swap from an optimum of three checkpoints, but is separated from every 19001 CANONICAL optimum by a both-correct = 0 valley (widest-path barrier 30 pairs); only 3 of 1,800 swaps raise all four discovery checkpoints strictly, 0 of 1,800 raise all eight fresh. Finite Cayley-graph description of these realizations; not a manifold, not circuits, no causal feature; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L65907 "id:2026-09-04-verdict-math-cyber-1-render-atlas")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Plateau quotient of the render-atlas landscapes (zero logits): after contracting tied neighbours, each of the twelve B fields has 10 to 61 quotient local maxima (8 to 51 strictly between floor and ceiling) against 204 to 526 strict-ascent fixed points, and each T field 10 to 59 against 163 to 492, so the T counts were plateau ties as much as the B counts; frozen classes put the four discovery B fields at one RUGGED, one INTERMEDIATE, two FLAT-WITH-FEW-PEAKS; on the discovery B fields quotient ascent carries 78 % to 97 % of starts to a ceiling plateau and the largest ceiling basin holds 77 % to 95 % (the strict-ascent 4.3 % was a floor artefact); every anchor inside a NEAR / MAJORITY / STRONG set and every median optimum sits exactly one adjacent swap from leaving it; both discovery Pareto fronts fall into 11 components; every field is smoother than all 200 relabelings of itself on the Cayley graph and concentrates its energy in low Laplacian modes. Finite description of twelve realizations; not a manifold, not circuits, no causal feature; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L66016 "id:2026-09-04-verdict-math-cyber-1-render-atlas-b")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] State-level decision atlas of the render atlases (zero logits, streams re-hashed): on every one of twelve checkpoints no frozen state keeps its top action across all 720 renderings, the per-state boundary fraction has median 10 % to 19 % of adjacent swaps on the discovery cohort, and a wrong decision is the pair partner's gold (A0 for B0, B0 for A0) in 92.7 % or more of wrong cells on both thetas; COS_LOW states are the hard ones (median renderers correct per state 65.5 to 169.5 of 720 against 545 to 649 for SIN_LOW), and the two members of a pair flip on largely different swaps (partner co-flip Jaccard below the non-partner median on 12 of 12), which is what keeps both-correct sets small; zero-flip edges are 97 % to 99 % of zero-delta-T edges on the discovery cohort, so unchanged T almost never hides compensating flips. Priors on SIN-hardness, partner co-flipping and universal fragmentation refuted. Finite description of twelve realizations; not a manifold, not circuits, no causal feature; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L66073 "id:2026-09-04-verdict-math-cyber-1-render-atlas-b-b")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Role-position census of the render atlases (zero logits, model-free conditioning of booked scores on role order): the only order effects shared by all four discovery checkpoints concern the SIN_LOW negative-bearing role HI_D relative to W: "HI_D before W" is the dominant precedence pair on both-correct pairs with the same sign on 4 of 4 (+5.6 to +16.9 pairs), HI_D last is the worst last role on 4 of 4 (by 0.02 pairs on one), and W last is the best W position on 4 of 4; role positions taken additively explain a minority of the both-correct variance on 3 of 4 (R² 0.33 / 0.46 / 0.84 / 0.38, W alone 0.06 to 0.35); best first role, dominant adjacency and the negative-term asymmetry are checkpoint-specific; the W-first failure family (120 / 120 at T 48, B 0 on discovery) does not extend one swap inward on the two CANONICAL checkpoints (94 and 92 of 120) and is universal on only 4 of 8 fresh checkpoints. Conditional means over a frozen finite class; not a manifold, not circuits, no claim about which surface feature the model reads; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L66121 "id:2026-09-04-verdict-math-cyber-1-render-atlas-b-b-b")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Matched transposition response of the render atlases (zero logits): decomposing the bank-G marginal effect "HI_D before W" exactly into 360 matched in-place swaps, the 120 direct adjacent HI_D<->W transpositions are the weakest of the five gap classes on all four discovery checkpoints (direct mean +0.8 to +10.4 pairs against +8.0 to +20.2 for the 240 non-adjacent swaps; largest gap mean at gap 4 or 5 on all four, up to +46.5), leave B unchanged on 55.8 % to 86.7 % of their contexts, raise B on all four checkpoints on 0 of 120, and are best in slot 0, 1 or 3, never the last; the both-correct changes are carried by the COS_LOW state flipping (COS-only 132 to 1,446 against SIN-only 7 to 46) while the swap lowers SIN_LOW correctness and raises COS_LOW correctness on all four discovery and all eight fresh checkpoints (by more on 11 of the 12). All four registered bars fail 0 / 4 and the fresh cohort reproduces the failures (7 / 8 and 8 / 8). Finite description; not a manifold, not circuits, no claim about which surface feature the model reads; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L66198 "id:2026-09-05-verdict-math-cyber-1-render-atlas")
- [SINGLE-SEED] [TEACHER-FORCED] [REGIME-SCOPED: calculus search] Nested decomposition of the matched HI_D<->W swaps (zero logits; 15 cells of 24 by gap and endpoint slot, sums of squares as partition identities): on 3 of 4 discovery checkpoints the within-cell part, which only the identities and order of the other four roles can carry, holds 57 % to 67 % of the sum of squares of the 360 both-correct deltas, against 21 % on 20001 CANONICAL where the HI_D-first slot dominates (position share 0.79); the gap-5 cell (endpoints 0 and 5, 24 interior orders) is all zero on 19001 C, near-constant at +46.5 on 20001 C, and spread 0 to +48 with 11 to 15 distinct values on the other two; at gap 4 the role placed just after W or just before HI_D separates sub-cell means by up to 31 pairs and interior orders span 0 to 48 within one cell. Three of four registered bars fail on at least 3 of 4; the fresh cohort reproduces the position-share failure (7 / 8) but not the W-last-cell ordering (2 / 8). Finite partition of booked deltas; not a manifold, not circuits, no internal feature inferred from an ordering effect; semantic_beyond_all_surface_identifiable = false. (RESULTS.md#L66247 "id:2026-09-05-verdict-math-cyber-1-render-atlas-b")

## Open checkpoint lifecycles

- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] Zero-training TRAINING-STAGE census of IFM/K2-Horizon-0.9B across eleven pinned tags (instrument qualified: rl-mopd_final v main bit-identical 255 / 255 with identical gate token ids; verifier 0 discrepancies): the `_final` tags are bit-identical relabels of the last numbered tag (pretrain_final = pretrain_600000, mid_1_final = mid_1_75000); the three-specialist merge moves the weights by 1.28e-3 relative and the 249-step distillation by 6.95e-5 (norms untouched in both, MLP layers 9-12 loaded), yet the raw-completion 120-item sympy gate rises 33 / 16 / 32 -> 43 / 23 / 40 at the merge tag (which also switches on YaRN; a one-seed rider attributes +6 of +10 to weights) and 0 / 0 / -1 under distillation; the second context-extension stage lowers the gate by 12 / 8 / 11; the distillation delta is the only strongly localized one (top-16 singular-vector IPR 94x uniform v 3.6x to 8.6x for training pairs). All three registered bars NO-FIRE (+10 / +7 / +7 against a strict +7; stage-profile Spearman 0.854 / 0.533 / 0.269 against at-or-below 0.5 on all three; distillation depth centroid 0.396 against above 0.5) and the registered prior on profile similarity was backwards (pretraining resembles the first context extension, the two context extensions do not resemble each other). One lineage, one device, three shot seeds whose offset (6 to 21, shared by all tags) exceeds most stage deltas in absolute size; no cross-scale reading; no mechanism or data attribution. (RESULTS.md#L66337 "id:2026-09-05-verdict-k2-horizon-stage-delta-census")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] Two residues of the 0.9B stage census, zero training. (A) Exact 2 x 2 weights x rope-config factorial on the frozen gate at three shot seeds, with both booked cells reproduced bit-exactly: the merge-tag gate rise is carried by the YaRN config (rope main effect +6 / +6 / +5.5) more than by the 1.3e-3 weight edit (+4 / +1 / +2.5), and the two are sub-additive (interaction −4 / 0 / −5; the weights add +6 / +1 / +5 without YaRN and +2 / +1 / 0 with it), refuting the additive "+6 weights, +4 config" reading. (B) Along the full published 0.9B chain (27 tags, 26 deltas) consecutive within-stage checkpoint deltas are anti-aligned at lag 1 on 21 of 21 pairs (pretraining median cosine −0.30 on all nine 10k-step pairs, every layer and matrix class; mid stages −0.01 to −0.13 at 5k), null at lag 2, weakly positive at lag 3 and at 50k spacing in pretraining (+0.13), so the effect lives at the published checkpoint period and is not a stage-boundary artefact; norm vectors flip sign across stages (+0.34 pretraining, −0.27 mid). Provenance: the hub re-pointed six 0.9B tags during the run with bit-identical shards, so later rungs fetch by commit and shard sha. One lineage, one device, no mechanism (optimizer, schedule and batch order unpublished). (RESULTS.md#L66404 "id:2026-09-05-verdict-k2-horizon-residues-0-a")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] 3.7B lifecycle signatures of K2 Horizon booked as the DISCOVERY half of a prospective 3.7B -> 7B transport rung (immutable manifests: full commit + per-shard sha256 checked before every open; 17 streamed tags; verifier 0 discrepancies). Of four 0.9B-derived bars two fire and two fail: consecutive 100k-step pretraining deltas are anti-aligned on 9 of 9 pairs with the median cosine growing from −0.004 to −0.212 along training; the pretraining endpoint and the first context extension share a 10-bin depth profile (Spearman 0.976); but the most localized structural edit is the first context extension (left-IPR ratio 12.0), not SFT (3.6), and SFT lowers 3 of the 4 open ladder families, so the 0.9B "post-training is the localized edit" reading is refuted at 3.7B. Centroids drift toward the output across the lifecycle (0.49 to 0.57, one dip) and the SFT profile is uncorrelated with the pretraining profile (−0.03). Under the registered law only four T4 candidate cells exist, so the 7B capability-direction bar books NOT-RESOLVABLE by law before any 7B value is read. One lineage, one device, two shot seeds, bf16 gates; no 7B tensor opened. (RESULTS.md#L66460 "id:2026-09-06-verdict-k2-horizon-transport-0-discovery")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] Prospective cross-scale transport of checkpoint-lifecycle signatures in K2 Horizon: with the 7B outcome sealed by immutable manifests (full commit + per-shard sha256) and five bars registered from the booked 3.7B values before any 7B tensor or logit was opened, the 3.7B signatures predicted the 7B signatures on four of four scorable bars: 10-bin normalized-depth delta profiles agree at Spearman 0.915 to 1.000 on 6 of 6 structural pairs; module-class delta-share vectors at 0.939 to 1.000 on 6 of 6; the six-pair localization orderings at 0.771 (left-IPR ratio) and 0.943 (normalized effective rank); consecutive 100k-step pretraining deltas are anti-aligned on 9 of 9 defined pairs at both sizes with the magnitude growing along training. The first context extension is the largest and most localized boundary edit at both sizes and the SFT profile is uncorrelated with the pretraining profile at both. Capability-direction transport is NOT-RESOLVABLE by the registered law (four candidate cells, six required) and is not claimed; the four descriptive cells are two sign agreements, one zero and one cell closed at 7B by a ceilinged family. The prediction held across two sizes of one family sharing corpus, schedule and config; one lineage per size, one realization each (single-seed by the glossary), one device, bf16 gates, equal depth 36, no mechanism, no data attribution, no scale law. (RESULTS.md#L66521 "id:2026-09-06-verdict-k2-horizon-transport-0-prospective")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: specified diet and recipe] ATOM-DIET-TRAJECTORY-1 (19M, one diet at one dose) ran all six paired stock / atoms births (seeds 5, 6, 7; 17 fixed snapshots each; all 24 gates post hoc after the six trainings) but books NOT-ADJUDICABLE: a documentation-only commit landed on the checkout while birth 2 trained, so births 2 to 5 carry a code_commit different from the launch commit and book NOT-RUN under the sealed abort clause (the instrument is byte-identical at both commits, the verifier's 25 discrepancies are all of the commit-identity class and none numerical, and the sealed text is not reworded after the data). The one adjudicable cell, the seed-5 pair, reads atoms 71 v stock 65 (+6, L4 10 v 8) at n = 1. Every six-birth quantity is reported descriptively as the re-run's comparison target and shows the REFUTED-IF pattern the registered priors predicted (paired lift +6 / +8 / +6, mean +6.67; 8-layer update-energy displacement 0.0156 to 0.0241 inside the within-arm spread 0.0119 to 0.0350, min-over-max 0.447 and never above 1 at any snapshot; treatment-vector cosines 0.92 / 0.26 / 0.08; centroid signs mixed). No bar, prior or claim axis is adjudicated; the lesson booked is no commit of any kind to a live registered checkout and a HEAD-v-launch-commit guard at every receipt write. One device (mps fp32, run-level nondeterministic, arm order counterbalanced 2:1), no WEIGHTS -> FUNCTION, mechanism or scale claim. (RESULTS.md#L66991 "id:2026-09-07-verdict-atom-diet-trajectory-1-not")
- [NULL] [DEVICE-SCOPED] [REGIME-SCOPED: specified diet and recipe] ATOM-DIET-TRAJECTORY-1, adjudicated on the provenance-repaired six-birth evidence set (seeds 5, 6, 7; the two valid seed-5 births retained byte-identical and the four commit-drifted births plus all 24 gates rerun at the original launch commit in a detached worktree; verifier VERIFIED, 0 discrepancies, one code_commit): the 3.5% one-ply atom diet reproduces its paired 120-gate lift at 3 / 3 seeds (+6 / +3 / +10, mean +6.33 against the sealed +5 clause; L4 10 / 11 / 13 v 8 / 7 / 5), so the direction is five-for-five across matched-horizon seeds 3 to 7 while the magnitude stays within one resolution unit of the 7-solve bar; but its paired displacement of the 8-layer normalized update-energy profile (0.0146 to 0.0241) never exceeds the within-arm birth spread (0.0112 to 0.0344; min-over-max 0.425 at 15,420 and never above 1 at any of 16 snapshots), the class-share and centroid bars also no-fire, and only the direction of the treatment vector reproduces (cosines 0.90 / 0.30 / 0.10). Under the sealed law STRUCTURAL no-fires, FUNCTION fires, the REFUTED-IF branch lands as the registered priors predicted, and the K2-derived macro-trajectory-signature-as-data-lever program STOPS at this house scale: at this dose and scale, where the update energy lands does not identify the diet. One device (mps fp32, run-level nondeterministic; same-seed reruns of seeds 6 and 7 moved the per-seed function delta by 5 and 4 solves), n = 3 paired seeds, no WEIGHTS -> FUNCTION, mechanism or scale claim. (RESULTS.md#L67274 "id:2026-09-08-verdict-atom-diet-trajectory-1-repair")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] WRITER-TRAJECTORY-CENSUS-0, zero training on existing checkpoints (verifier VERIFIED, 0 discrepancies): on one byte-identical seed-2 initialization the forward and backward OneCycle writers of the 19M model (both backprop + AdamW; the intervention is the stock OneCycle scheduler, LR cycled with beta1 cycled 0.95 -> 0.85 -> 0.95, versus a backward SequenceLR, the LR sequence reversed with beta1 fixed at 0.9: two optimizer fields differ per step, AMENDMENT WRITER-INTERVENTION-SCHEDULER-LAW RESULTS.md#L73710) diverge in weight-trajectory coordinates far beyond the observed same-writer mps rerun envelope of four nearby specimen pairs: final cumulative cosine 0.211 v null minimum 0.777, relative divergence 1.256 v null maximum 0.668, mid-training velocity-cosine median 0.021 v null minimum 0.304, all 8 blocks below their block-wise null; they land in one gate band (64 / 62; null pair 61 / 64) yet their learned-update DEPENDENCE profiles differ (9-group distance 39.4 v same-writer 9.6; reverting the forward writer's first two blocks costs 32 and 29 solves, the backward writer's 7 and 6, whose last block carries 62), and a block delta moved across writers costs 6 to 31 solves against 0 to 7 within one writer (cross median -11.5 v null worst -7, ranges overlapping at one block). Under the sealed law TRAJECTORY, DEPENDENCE and COMPATIBILITY all fire; the registered D-1 NO-FIRE prior missed. Reading, bounded: writer-contingent dependence structure even between two backprop schedules, incompatibility only (co-adaptation, basis and scaling stay live), no mechanism or algorithm claim; the DFA foreign-writer ladder's GO conditions are met and its STOP clause is comfortably not triggered (the sealed clause needs the null distance within 20% of the writer distance, i.e. at least 0.8 x 39.4; the null is 9.6, about one quarter; reading corrected by AMENDMENT WRITER-TRAJECTORY-CENSUS-0-STOP-READING). One writer pair, one dependence null pair, trajectory coordinates licensed only by the shared W_0, gates at sigma about 5 on mps. (RESULTS.md#L67980 "id:2026-09-09-verdict-writer-trajectory-census-0-trajectory")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] WRITER-DEPENDENCE-NULL-2, null strengthening under the first mechanical live-run interlock (verifier VERIFIED, 0 discrepancies): a second same-writer rerun pair (stock_s7 first run v repair, gates 63 / 61) reads a 9-group learned-update dependence distance of 9.85 and an 8-class distance of 7.81, with same-writer block swaps between -5 and +5 solves, so the WRITER-TRAJECTORY-CENSUS-0 readings stand under their frozen reassessment law (9.85 < 31.5; no swap <= -11.5) and the two-pair same-writer envelope for the foreign-writer rung is 9.85 (depth), 10.34 (class), -7 (worst swap); depth-profile shape varies across seeds within one writer while the paired distance stays near 10. Descriptive, one added pair, mps gates at sigma about 5. (RESULTS.md#L68265 "id:2026-09-09-verdict-writer-dependence-null-2-null")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] WRITER-DFA-1, the first foreign credit-assignment writer, STOPS at its sealed qualification ladder as DFA-UNSTABLE: all four Direct Feedback Alignment cells ((s, lr) in {(1, 3e-4), (1, 1e-4), (0.25, 3e-4), (4, 1e-4)}, seed 21, macro DFA with random feedback after every block, AdamW + OneCycle, the pinned stock stream, 15,420 steps, mps fp32) finish with finite loss at 3.34 to 3.51 (uniform 3.69) and gate 0 / 120 at 0.0% validity, so no cell is STABLE, nothing is selected, no seed-2 birth is licensed and the matched-function mechanism comparison is NOT RUN; accessibility only, no mechanism / dependence / compatibility claim, FUNCTION-BAND prior a miss (band unreachable), five conditional priors unscored (family 5 hits, 2 misses); the writer-integrity smoke (nine invariants, BP parity 0.0) certifies the credit path is the registered one, so the plateau is a property of the sealed DFA regime at this width and horizon, not a known implementation defect. Every process ran under the liverun interlock with no mid-run commit. RESULTS.md#L68802
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] CREDIT-ANCHOR-FRONTIER-1 books FRONTIER-CLOSED: with the top k in {1, 2, 4} blocks (plus head and norm) on exact backprop over a lower stack trained by direct random feedback (the WRITER-DFA-1 B_l law), all six hybrid cells at seed 23 gate 0 / 120 at 0.0% validity (loss 3.15 to 3.29, uniform 3.69), so no candidate exists and DFA-family births STOP by the sealed law; the registered zero-credit controls (same top blocks by backprop, lower stack and emb frozen at W_0) gate 28 / 55 / 62 at k = 1 / 2 / 4 (62 is inside the 61 to 65 of the registered stock births), so by the sealed interpretation the DFA-trained lower stack is actively harmful at every k; priors: k = 1 miss hit, k = 2 and k = 4 reach-the-floor missed, ladder-stops-at-2 missed, band unscored (family 6 hits, 5 misses); every process under the liverun interlock with no mid-run commit; descriptive controls, one seed, no mechanism claim. RESULTS.md#L69409
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] DFA-LOWER-HARM-DESK-0, zero training on the seed-23 frontier specimens: transplanting the DFA-trained lower package (emb + blocks 0..7-k) under a backprop top segment that gated 28 / 55 / 62 on W_0 features drops the gate to 0 / 120 at k = 1, 2, 4, and restoring W_0 below the failed hybrid top recovers nothing (0 / 120 at every k); with the registered support law met (every hybrid's residual stream is rank 1.0 to 1.6 at every block from step 463, the zero controls keep W_0's rank 20 to 23 below the boundary and reach 15 to 63 above it), the rank-collapse reading of the DFA failure is SUPPORTED as an intervention result on one seed: the B_l e lower stack is sufficient to destroy a working top, and a top grown on the collapsed stream does not compute on W_0 features; alignment on the DFA blocks stays under 0.03; descriptive, no bar, no 'necessary' claim. RESULTS.md#L69604
- [REPLICATED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] FROZEN-BACKBONE-1 REPLICATES the seed-23 frozen-random-backbone observation on three fresh paired seeds (24, 25, 26): with the embedding and blocks 0..3 frozen bit-exactly at W_0 and only blocks 4..7 + norm + head trained by the stock backprop recipe (15,420 steps, pinned stream, mps), the frozen arm gates 63 / 61 / 59 against same-W_0 full-backprop controls at 61 / 64 / 62 (delta +2 / -3 / -3, all >= -7, controls adequate at >= 24); registered reading only: at this task / scale, learning the embedding and bottom four blocks is not required to reach full-BP function at the house gate resolution across these specimens; the frozen stack is not called irrelevant and no mechanism is read (RESULTS.md#L70024 "id:2026-09-10-verdict-frozen-backbone-1-replicates-on").
- [REPLICATED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] SG-PREDICTOR-AUDIT-0 (zero main-model training, twelve FROZEN-BACKBONE-1 states on three seeds): the true backprop hidden-error targets delta^BP_l are numerically healthy (0 nonfinite, 0 exact-zero token norms over 190,680 eligible tokens) but five to six decades below unit scale (element RMS 7.5e-7 to 7.8e-6, per-token-norm dynamic range 5.3 to 6.1 decades on trained states), so the registered trigger fires and fixed per-block normalization constants are booked for the synthetic-gradient writer (arena s_4..7 = 5.46e-6 / 4.48e-6 / 3.56e-6 / 2.44e-6; full-stack s_0..7 = 4.28e-6 .. 1.84e-6; BS-32 mean-CE grain only); descriptive, no gate read, no predictor capacity chosen (RESULTS.md#L70301 "id:2026-09-10-observation-sg-predictor-audit-0-true").
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] SYNTHETIC-GRADIENT-WRITER-1 qualification books ACCESSIBILITY-ONLY: at seed 27 over a frozen random backbone (emb + blocks 0..3 at W_0) the paired frozen-BP control gates 59 / 120 and the four sealed synthetic-gradient cells (LINEAR and MLP-256 per-token predictors at predictor LR 3e-4 and 3e-5, fixed audited target constants, same-pre-update teacher targets, elementwise normalized MSE) gate 1 / 0 / 0 / 0 outside the c +- 7 band; the predictors never beat the zero predictor beyond 4 % at any logged step and cos(hat_delta, delta^BP) stays within +-0.23 on every block; no recipe frozen, no full-stack discovery follows; the second foreign credit writer is inaccessible at qualification on this arena (RESULTS.md#L70832 "id:2026-09-10-verdict-synthetic-gradient-writer-1-qualification").
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] SG-FAILURE-DESK-0 (zero main-model training on the retained SYNTHETIC-GRADIENT-WRITER-1 states, 46 model + 36 predictor snapshots, closed-form float64 oracles on an interleaved FIT / HELDOUT probe split): the registered per-token synthetic-gradient input (x_l+1, e_t) does not linearly represent delta_BP even on the healthy frozen-BP control (held-out least-squares ratio 0.31 at step 463, 0.95 to 1.09 from step 3,084 on; a 2048-feature random-feature oracle no better), the online predictors are BAD on all four SG cells with no tracking lag, and the two MLP-256 cells show an SG-only representation collapse (effective rank 1.0 at every credited block by step 463 on the 3e-4 cell) coinciding with the target fall while head / norm norms stay within 9 % of the control; branch C (formulation) and D (self-induced collapse) hold on the MLP cells, A on none; descriptive, no mechanism claim (RESULTS.md#L71182 "id:2026-09-11-observation-sg-failure-desk-0-on").
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] SG-CROSSPOS-REPRESENTABILITY-0 (zero main-model training on the retained seed-27 frozen-BP control, ten snapshots x blocks 4..7, a fixed-capacity reverse-causal sequence predictor reading [x_l+1, e] at the positions j >= i, offline fit on the interleaved FIT half, scored on HELDOUT): BAR-1 NO-FIRE, late median zero-baseline ratio 1.10 (blocks 4..6 0.93 to 1.29 at every late step; block 7 alone 0.10 to 0.12), and the paired same-architecture LOCAL (j == i) arm is indistinguishable (per-cell gap median -0.008, range -0.076 to +0.023), so cross-position access adds nothing; the fits memorize (FIT 0.19 to 0.34 v HELDOUT 0.93 to 1.29); the SG family closes at this arena as sealed; the information-hole hypothesis is refuted within this family and budget, not in general; prior 3 hits 3 misses (RESULTS.md#L71557 "id:2026-09-11-verdict-sg-crosspos-representability-0-bar").
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] SG-BOUNDARY-BLOCK7-1 (seed 28, frozen-random-backbone arena; blocks 4..6 exact BP through the true block-7 Jacobian with detached parameter views, block 7 credited only by a LOCAL synthetic gradient from (x_8, e), one frozen predictor recipe): SG7-MISS, the cell gates 37 / 120 against the paired frozen-BP control's 64 (band 57 to 71) despite ending within 0.015 nats of the control's training CE and a predictor that beats the zero predictor at 64 of 87 logged steps (final MSE ratio 0.58, final cos 0.68); SG credit-writer births close completely as sealed; no writer-invariance or causal-efficacy claim; prior 4 hits 2 misses (RESULTS.md#L71955 "id:2026-09-11-verdict-sg-boundary-block7-1-sg7").
- [NULL] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] MEZO-SIGNAL-DESK-0 (two seeds, one arena; zero training; seed-27 / seed-28 frozen-backbone control states at four steps x two fixed batches; exact BP gradient as diagnostic oracle; 64 fixed Rademacher perturbations per family): the antithetic zeroth-order estimate is faithful at eps 1e-3 (sign agreement 0.995, relative error 2.4e-3) and carries exactly the isotropic SPSA signal, cosine 5.8e-4 to the BP gradient at m = 4 (0.90 of sqrt(m/d), d 9.46M) and 2.6e-3 at m = 64 (1.00 of it); finite differencing costs nothing; the rank-1 tensorwise structured family is indistinguishable from vanilla (cosine ratio 0.95 to 1.02); the line-optimal descent ratio of a practical m = 4 zeroth-order step to a BP step is 1.65e-2 (vanilla) / 1.58e-2 (rank1), six times below the registered 0.1: PARK, the foreign-writer program parks; grid-capped fence on the zeroth-order side stated; prior 7 hits 2 misses (RESULTS.md#L72285 "id:2026-09-12-verdict-mezo-signal-desk-0-park").
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] VERIFIED-ENDOGENOUS-DATA-CROSSFOSTER-1-DONOR (zero training; the seed-2 forward / backward OneCycle specimens as donors, one identical oracle-verified one-step generation law on a fresh 24,000-root population, matched-root matched-dose K = 1 retention): DONOR-HISTORIES-DEGENERATE, the two function-matched donors' verified next steps coincide canonically on 5,588 of 6,000 retained rows (93.1 %, above the registered 90 % stop), no self-preference in cross-model CE beyond 0.003 nats, the union of all verified rows overlaps 89 to 92 %; the four-cell cross-fostered replay rung is NOT BANKED as designed (its data contrast would be 0.24 % of the recipient stream); the identity of a verified one-step history is set by the roots and the oracle, not by this writer contrast; prior 5 hits 1 miss (RESULTS.md#L72632 "id:2026-09-13-observation-verified-endogenous-data-crossfoster-1").
- [NULL] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] VERIFIED-ENDOGENOUS-DATA-CROSSFOSTER-1-CHAIN-DESK (zero training; the same seed-2 forward / backward donors walking paired verified chains from 24,000 fresh roots under common sampling seeds, horizon 12, retained at >= 2 plies, 6,000-row matched projection): CHAIN-DEGENERATE, min-side donor-specific rows 772 of 6,000 (12.9 %) against the registered licensing bar of 3,000; iteration is visible (20.4 % of pairs diverge, divergent fraction 0.076 at ply 1 to 0.176 at ply 2, the one-step 6.9 % row contrast roughly doubles) but chains end within 2 to 4 verified steps on this root generator (no pair reaches the 12-ply horizon), so it cannot compound further; the program is PARKED as sealed; prior 7 hits 2 misses (RESULTS.md#L72990 "id:2026-09-14-verdict-verified-endogenous-data-crossfoster-1").
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] UPDATE-GEOMETRY-CENSUS-0 (zero training; the seed-2 forward / backward OneCycle pair at seven matched times plus a same-writer final-state null; 64 frozen stock batches split FIT 32 / HELD 32; exact trainer-CE gradients over all 18.9 M parameters; Gram algebra; isotropic reference): the FIT-derived top-8 task-gradient subspace reproduces on held-out batches (reliability S_8 0.39 / 0.40) but captures only a median 0.25 / 0.27 of a held gradient's energy at k = 8 and 0.37 at k = 16 (five orders above random, below the 0.5 STABLE-THIN bar): PARTIAL-THIN; centering changes nothing at the finals (mean direction negligible, Q 0.02); the two writers' subspaces on the same batches overlap 0.645 at k = 8, above either writer's cross-batch reliability and below the same-writer rerun pair (0.88): WRITER-SHARED, the leading gradient directions belong to (function, batch) more than to the writer; W_0 is one shared descent direction (C_8 0.94, Q 0.73) that training DIFFUSES (participation ratio 1.7 to 14); descriptively the finals' capture lives in embedding / head / norm (77 to 80 % of gradient energy) while transformer blocks read 0.005 to 0.03, and the checkpoint velocity lies almost entirely outside the top-16 gradient subspace; no projected-gradient rung is licensed; prior 4 hits 7 misses (RESULTS.md#L73446 "id:2026-09-14-verdict-update-geometry-census-0-resolved").
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] OPTIMIZER-GEOMETRY-DESK-0 (zero training; the stock-OneCycle / backward-SequenceLR pair at steps 900 / 7200 / 13500 with their stored Adam state, one counterfactual AdamW step per probe batch on the UGC0 panel): GEOMETRY-NOT-RESOLVED under the sealed gate (the full write's top-8 FIT subspace does not reproduce on HELD, S_8 0.13 to 0.25) because the write is ONE common direction per state (participation ratio 1.1 to 1.7, Q 0.73 to 0.94) set by the carried first moment (the zero-gradient write u_0 is 85 to 96 % of the full write's norm), the batch-sensitive remainder b = u - u_0 is near-random across batches (held C_8 0.01 to 0.08 late, reliability 0.06 to 0.16) and less reusable than the raw gradient it came from, the deformation enters at g -> first moment (D 1.9 to 3.9) not at the preconditioner (D 0.02 to 0.14), and the two writers' write directions are unrelated (S_8 0.002 to 0.005) while their gradients overlap 0.5; the raw gradient reproduced UGC0 exactly; descriptively the chain would have read HISTORY-DOMINATED; no training rung licensed; OPTIMIZER-MEMORY-ABLATION-1 banked unarmed; prior 6 hits 6 misses (RESULTS.md#L74103 "id:2026-09-14-verdict-optimizer-geometry-desk-0-geometry").
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] OPTIMIZER-MEMORY-ABLATION-1 STAGE 0 (native-state resume preconditions on the stock-OneCycle A and backward-SequenceLR B writers at the stored step-7200 state, 900-step legs on the reconstructed future stream: CPU-deterministic C / C' plus two native mps resumes each, against the booked m008100): NOT-ADJUDICABLE as sealed. A PASSES every precondition (C = C' bit-exact at h = 1 / 5 / 20 / 100 / 900; scheduler rows 7200 / 7201 exact; first step v the virtual law 1.05e-3 float32 / 2.1e-12 float64; CPU and both mps resumes reproduce the booked leg to 8.2e-5 / 2.4e-5 of its norm at unchanged held CE). B exceeds the registered mps native-resume envelope: from the same stored state and stream its two independent native mps resumes end 0.217 of the leg apart and 0.259 / 0.205 from the booked state (cap 0.25), the CPU continuation 0.330, all four legs equal in norm with pairwise cosines 0.95 to 0.98 and held CE unchanged to 3e-5: substrate-level numerical sensitivity of this registered continuation in parameter space at nearly unchanged function, source and scheduler cause not established. The two-writer Stage 1 is closed; no Z / E treatment runs under OMA1; B is not moved to a hand-picked anchor (a schedule-phase census across frozen anchors is the pre-registerable follow-up, banked unarmed). Single-writer PRE-REG FIRST-MOMENT-ERASURE-1 on A designed and banked, not run. (RESULTS.md#L74856 "id:2026-09-14-verdict-optimizer-memory-ablation-1-stage")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] FIRST-MOMENT-ERASURE-1 (writer A = stock OneCycle seed 2 only, stored step-7200 state, 900-step CPU-deterministic legs on the reconstructed future stream against the pinned OMA1 Stage-0 control; Z = exp_avg <- 0 with exp_avg_sq / optimizer age / weights / scheduler / batch order preserved; E = 0.99 exp_avg): PERSISTENT-SPECIFIC + FUNCTION-NEUTRAL under the frozen bars. The erasure is reproduced exactly on the first step (n_Z(1) 0.894284643 v the sealed 0.894284653), the Z and E deviations are collinear and proportional through h = 5 (linear response; r 1.000 / 1.000 / 0.991 / 0.890 / 0.280 at h = 1 / 5 / 20 / 100 / 900), the normalized deviation never decays below 0.23 of the control's own displacement (n_Z 0.894 / 0.634 / 0.441 / 0.233 / 0.452), the 1 % twin stays small (n_E(900) 0.016), and the HELD-32 CE is unchanged throughout (dCE_Z(900) -0.0013 v the 0.005 bound; descriptive gate C 53 / Z 56 inside the 7-solve fence): on this writer and anchor, erasing the carried first moment moves the path and not the function. Not settled by the receipts: the h = 900 separation is not attributable to the erased content specifically, since between h = 100 and 900 the twin's deviation grows faster than Z's (6.1x v 4.6x), the two deviations become nearly orthogonal (cos 0.07) with the same group-share profile, a magnitude-independent late growth mode of the leg. Single writer, one anchor, one seed lineage; OMA1 stays NOT-ADJUDICABLE and writer B is untouched; longer-horizon A leg and OPTIMIZER-MEMORY-CROSSFOSTER-1 banked unarmed with a magnitude-ladder control. (RESULTS.md#L75193 "id:2026-09-15-verdict-first-moment-erasure-1-persistent")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] FIRST-MOMENT-ERASURE-LADDER-1 (writer A = stock OneCycle seed 2 only, stored step-7200 state, the registered eps ladder 1e-3 / 1e-2 / 1e-1 / 1 on exp_avg <- (1 - eps) exp_avg with a frozen one-step preflight before any long leg): NOT-ADJUDICABLE (REGIME-UNRESOLVED) exactly as sealed. The preflight refused on the eps = 1e-3 arm (R(1) 1.00126 v the 1e-3 tolerance; cos to the eps = 1 direction 0.99869 v 0.999) while the three larger arms sit on the analytic first-step law (R 1.0000132 / 1.00000033 / 1; cos 0.99999 / 0.9999999 / 1; n_1(1) 0.894284643 = the sealed value to 1e-8; fresh binds reproduce the locked Stage-0 C and FME1 Z / E h = 1 digests bit-exact). No long leg ran: no BAR 0 / 2 / 3 / 4 / 5 value, no regime, no function reading, no substrate readout exists; the rung's one shot is spent, no relaunch without a new prospective amendment. Descriptively, a 1.24e-4-norm first-step perturbation over 18.9M float32 parameters is the scale at which the intervention stops resolving to 1e-3; the ladder is linear in eps down to 1e-2 at the first step (slope 0.99984). Prior 'BAR 1 passes: 0.90' MISSED. FME1 (L75193) untouched. (RESULTS.md#L75795 "id:2026-09-15-verdict-first-moment-erasure-ladder-1")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] FIRST-MOMENT-ERASURE-LADDER-2 (writer A = stock OneCycle seed 2 only, stored step-7200 state, four fresh continuous CPU-deterministic legs 7201..15420: C and exp_avg <- (1 - eps) exp_avg for eps = 1e-2 / 1e-1 / 1, the float32-resolved range; 12-horizon grid): INTERMEDIATE + FUNCTION-NEUTRAL under the frozen bars. Linear, direction-shared response through h = 100 (R within 0.13 of 1 on the two informative arms, both decade slopes in [0.80, 1.20], cosmin 0.90; h_lin = 100), decorrelation and curvature onset by h = 900 (cosmin 0.069, decade slopes 0.958 v 0.489; h_dec = h_curve = 900), then a separation settled in magnitude from the epoch boundary and in direction once the schedule has cooled (self-rotation 0.997+ from h = 7200), to H = 8220: n 0.171 / 0.301 / 0.470, alpha_global 0.220 (v the 0.20 TRAJECTORY-SENSITIVE bound; local slopes 0.246 / 0.194), cosmin 0.191, R(1e-2) 36 (a 100x amplitude difference ends as 2.8x in norm), cooled-tail ratios 0.995..0.999. HELD-32 CE unchanged in every arm (|dCE(H)| <= 4.5e-5; never above 0.0023 at any horizon); descriptive gate C 64 = e1 64 = the booked historical model 64 / 120. Descriptive substrate: the CPU continuation lands 0.031 of the booked model's displacement from the native mps run at 15300 / 15420 with the CE equal to 3.3e-5 and, at 15420, the same gate dict. The registered TRAJECTORY-SENSITIVE cell was missed by 0.020 on alpha_global alone; neither REFUTED-IF fired. Priors 11 / 1. Single writer, one anchor, one seed lineage; eps >= 1e-2 only; no direction control in this family (content specificity not claimed). FMEL1 (L75795) and FME1 (L75193) untouched; matched-norm random-direction control and the schedule-phase census banked unarmed. (RESULTS.md#L76340 "id:2026-09-15-verdict-first-moment-erasure-ladder-2")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] RANDOM-DIRECTION-CONTROL-1 (writer A = stock OneCycle seed 2 only, stored step-7200 state; fresh C plus three seeded random exp_avg directions (2026091501 / 02 / 03) drawn isotropically in exp_avg space and matched per group under the exact first-step write metric to the booked FMEL2 eps = 1e-1 moment-axis write (same norm, same nine-group shares, orthogonal group by group; the booked eps = 1e-1 snapshots as locked comparison vectors); four fresh continuous CPU-deterministic legs 7201..15420, 12-horizon grid): MIXED + DIRECTION-INDEPENDENT-LATE + FUNCTION-NEUTRAL under the frozen bars. Fresh C bit-exact to the locked FMEL2 C at all 12 horizons; construction preflight passed on realized quantities (magnitude within 2.1e-7, |cos| to the moment write <= 1.6e-7, share gap <= 1.6e-7, pairwise |cos| <= 6.3e-5). The random deviations track the moment axis's linear phase through h = 20 (A 1.00 to 1.06), stall at 9.3x over h = 100..300 while the moment axis grows and rotates, reach 10x at h = 900 (moment axis: h = 100), take their large step one grid horizon after the moment axis (h = 1800 v 900) and settle by h = 4500 at 195x / 286x / 210x against the moment axis's 517x: A_r(H) 0.376 / 0.552 / 0.406 (one inside [1/2, 2], two below, all above 1/4; the three within 1.47x of each other), n(H) 0.113 / 0.166 / 0.122 v 0.301, cos to the moment-axis deviation at H 0.18 / 0.24 / 0.22, random-v-random 0.14 to 0.39, self-rotation 0.9999 for every deviation at H, the same late anatomical profile in every arm (BLOCK7 share 0.134 -> 0.04). HELD-32 CE unchanged (|dCE(H)| <= 1.45e-4; <= 2.4e-4 at any horizon); descriptive gate C 64 = R2 64 = R3 64, R1 65. Reading (fenced): late amplification on this arena is largely direction-generic in magnitude (within 2.7x) with a consistent moment-axis excess of 1.8x to 2.7x and an earlier onset; neither REFUTED-IF fired; this concerns late-amplification specificity only, not the FME1 initial-branch claim, and the random exp_avg perturbations are 0.17 of the moment-axis one in state norm (descriptive, not matched), so no unconditional pure-direction claim. Priors 6 / 2 (modal BAR 2 prior DIRECTION-GENERIC missed; h_amp <= 300 missed). Single writer, one anchor, one seed lineage, three directions, one write norm and locus profile. Consequence for MIXED is Artin's decision; nothing launched. (RESULTS.md#L77202 "id:2026-09-17-verdict-random-direction-control-1-mixed")
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: house crystals] PERTURBATION-RESPONSE-GRAM-DESK-0 (zero training on the booked RANDOM-DIRECTION-CONTROL-1 C / R1 / R2 / R3 snapshots and the locked FMEL2 eps = 1e-1 moment-axis snapshots, writer A at anchor 7200, 12 horizons, float64 flats under the 59-tensor law; every sha and state digest asserted; re-derived norms and cosines equal the locked RDC1 values exactly): the four deviations are four independent directions through h = 300 (normalized Gram top / trace 0.25, participation rank 4.00), acquire one shared component from h = 900 (top / trace 0.375) that settles by h = 4500 at 0.431 with participation rank 3.36, uniform across BLOCK0..7 from h = 3080 on (0.425 to 0.435 at H; OUTSIDE 0.464) and earliest in the lower blocks; consecutive-window increments are window-local (every lagged cross-cosine between different windows of different arms |cos| <= 0.09; the registered PRIMARY cell cos(D_M(300 -> 900), D_R(900 -> 1800)) = 0.014 / -0.010 / 0.002 and every lagged alternative within 0.09 of zero in every group), while SAME-window coupling is substantial: sign-indefinite in the moment axis's growth window 300 -> 900 (cos to M -0.34 / -0.38 / +0.28, R1 | R2 0.64; top eigenvector a contrast with eigenvalue 2.07 of 4, the panel's increments 21x to 37x smaller than M's there), near zero in the panel's own growth window 900 -> 1800 (0.02 / 0.10 / 0.07), uniformly positive from 1800 on (0.21 to 0.38 to M, 0.13 to 0.45 among the random arms). Descriptive, no bar, no label; changes no verdict; the moment-axis excess is attributed to neither direction nor magnitude. Expectations 2 HIT / 2 MISS of 4 (the PRIMARY-cell null held; the same-window coupling and the random-only window sharing were both stronger than expected). Recommendation only (Artin decision): a perturbation-phase census over an optimizer-memory cross-foster as the next prospective rung; keep-set proposal recorded, nothing pruned. (RESULTS.md#L77655 "id:2026-09-17-observation-perturbation-response-gram-desk-0")
- [SINGLE-SEED] [TEACHER-FORCED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] QWEN-E0-SPEC-CENSUS-0 (arm C, the 2-bit compiled Qwen3.8-27B tower, read teacher-forced on Mac CPU at the 4,722 teacher-greedy positions of the 24 preserved rollouts; greedy law, recorded token authoritative, fp16 ambiguity marked): top-1 agreement 0.8291 (bar 0.75, FIRE); empirical accepted-prefix replay at k = 4 emits 3.470 tokens per verify block on the concatenated streams, 3.427 per stream (bar 2.5, FIRE); margin-certified fraction 0.2142 of non-ambiguous positions (bar 0.25, NO-FIRE): a 2-bit tower perturbs logits by about 6 nats, so only teacher margins above about 9 nats are provably safe and no position class can skip verification; no throughput measured. RESULTS.md#L79069
- [SINGLE-SEED] [TEACHER-FORCED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] QWEN-HEAD-RESTORE-0 (arm C's S16 lm_head against the vendor's BF16 lm_head on the same frozen arm C final-norm hidden states; E0 4,722 positions as the diagnostic set, the corpus 356 and prefix 98 teacher records as the validation set; float32 products, live vocabulary, no fitting): NULL. E0 agreement 3,915 to 3,913 (53 corrected, 55 broken; bar +1.0 point NO-FIRE); median top-16 slope 0.8747 to 0.8832 (bar +0.03 NO-FIRE); validation agreement net +5 of 454 (+1.10 points, bar FIRE at its threshold, block-bootstrap interval [-0.78, +3.41] includes zero: FIRE-AT-LOW-RESOLUTION, not VALIDATED); validation mean KL +0.36 percent (bar -10 percent NO-FIRE); the registered refutation clause NOT-REFUTED because bar 3 fired, so its consequences are not booked; the registered null held on E0. Controls: hidden rounded to bfloat16 within one position; production fp16 logits one fp16 tie. The S16 head is a 10.8 percent relative-error copy; the opener "The" against the teacher's "We" is body-side (head swap flips 1 of 24; the compressed model opens with "The" on 24 of 24 at 64 to 1,024 filler tokens and 23 of 24 without a system prompt, draft only). Head-only restoration is not shown to recover teacher decisions at the registered resolution and is not refuted; session reading: not worth 2.54 GB resident, the disagreement sits in the compressed body. `RESULTS.md#L81143`
- [SINGLE-SEED] [TEACHER-FORCED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] QWEN-LAYER-RESTORE-0 (layers 22, gated DeltaNet, and 23, full attention, of arm C restored to the vendor BF16 weights as float32 inside the otherwise compressed tower; E0 4,722 positions as the diagnostic set, the corpus 356 and prefix 98 teacher records as the validation set; fresh cache per sequence, GEMM prefill, live vocabulary, no fitting; one-layer oracle against the vendor PyTorch layer within 4.6e-7 relative L2 on the vendor weights; DENSE_C swap control at zero flips): NULL, REFUTED at the registered resolution. E0 agreement 3,915 to 3,907 (63 corrected, 71 broken, -0.17 points, block-bootstrap interval [-0.66, +0.27]; bar +1.0 point NO-FIRE); validation 374 to 376 of 454 (6 corrected, 4 broken, +0.44 points, interval [-0.51, +1.74]; bar +1.0 NO-FIRE); validation mean KL -9.1 percent (bar -10 NO-FIRE; corpus -10.0, prefix -2.4); the registered refutation clause REFUTED, so the pair is not a worthwhile selective-precision target and no further layer is selected from this result. Sensitivity (observation): the compressed pair's weight error is 0.10 to 0.11 relative Frobenius on S16 projections and 0.345 to 0.349 on W4 MLP matrices; the local residual-stream difference at the output of layer 23 is 0.128 relative L2 (row median 0.115), still 0.126 pooled at the final norm (row median at 0.67 of the local one on E0, 0.50 on validation), 192 E0 argmax flips (4.1 percent) with no net gain, top-16 slope 0.8747 to 0.8754, opener unrepaired (2 of 24 against 3). Diagnostic single-layer arms: L22 validation KL -10.5 percent and +0.66 points, L23 -1.8 percent and +0.22; not adjudicated (multiplicity fence). Memory: Metal peak 14.38 GB control to 17.15 GB with the pair as float32; throughput 31.1 to 30.5 tokens per second. Uncertainty kept apart from the mechanical result: the validation interval contains +1.0 (a one-point gain is not excluded there), the E0 interval excludes it; one pair in an otherwise compressed network, no attribution of the body's error. `RESULTS.md#L81586`
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] QWEN-METAL-S16-V5-0 (the S16 v5 Metal kernel: each nibble reads its level from the 32-byte device table instead of a per-lane float array indexed at run time, which the probe placed at half of every S16 launch; same word-to-lane assignment, per-word dot, scale, class accumulation and row reduction, so rows are bit-identical to the shipped kernel; generation 5 dispatches v5 for S16 tiles 1 and 2 and the shipped kernel above, W4 unchanged; control generation 4 in the same process on the same arm C artifact and cache states; A/B of eight rounds per context in ABBA order, 48 greedy steps per round): BARS 1 AND 2 FIRE, NOT-REFUTED. Whole-model cached decode 129.5 to 102.7 ms per token at context 126 (20.7 percent, worst pairing of rounds 12.2 against the 5.0 hurdle) and 134.4 to 105.1 ms at context 1,024 (21.8 percent, worst pairing 18.1); 7.7 to 9.7 tokens per second. Numerics: greedy tokens and per-step logits equal between the versions at every step of both contexts (maximum difference 0.0); the generation 5 census argmax-identical to the CPU rows at 4,722 of 4,722 with margins, top-16 errors and sup errors equal to the generation 4 census at every row; cached decode 256 of 256 argmax equal to the one-forward logits twice (2.1e-4 max abs, the generation 4 values); peak unified memory within 0.002 percent per arm (12.3 to 12.5 GB at 126, 12.8 to 12.9 at 1,024) and equal to the generation 4 peaks at 512 to 2,048 tokens (31.92 against 31.93 GB at 4,096); one-shot fused prefill 8.0 tokens per second against the generation 3 census's 8.3, unpaired and unresolved. The cap-lifted v5 kernel is 1.08 to 1.14 times the shipped kernel at tile 4 and 1.16 to 1.20 at tile 8, hence the tile cap. Default generation stays 4; the flip is Artin's call. One ctx-126 candidate round with a 157 ms maximum step is in the spread; the 2,048-token long-context decode read 130 ms over 16 steps (p90 162) against 105 to 108 at the other contexts and is reported as measured. `RESULTS.md#L82118`
- [SINGLE-SEED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] QWEN-METAL-S16-V5-DEFAULT-0 (the serving-path guard before the default kernel generation flipped from 4 to 5: generation 4 against 5 through prefill_chunked with chunk 256, the GEMM backend, the final-position head and the explicit 2 GiB allocator-cache limit, fresh caches, identical real tokens, 48 teacher-forced steps per round, rounds control, candidate, candidate, control twice per context, one process): BARS 1, 2 AND 3 FIRE, NOT-REFUTED. Cached decode 128.4 to 101.1 ms at context 1,024 (21.2 percent, worst pairing of rounds 20.3) and 129.3 to 102.0 ms at 2,048 (21.1 percent, worst pairing 21.0), p90 20.9 and 21.0 percent; decode-phase peak active memory and the device footprint equal between generations in every round (ratios 1.000); prefill 38.0 to 39.3 tokens per second in both arms; the first rounds of the two generations bit-identical on the final logits, all 128 cache arrays after prefill and all 48 decode steps at both contexts, every later round reproducing its first. The 2,048-token census reading (130 ms median, 162 p90, one-shot fused prefill, unpaired) does not reproduce in either generation on the serving path, where generation 5 shows no regression; the guard does not recreate the census conditions and does not explain that reading. The default is generation 5 from 9f33e767 (QMETAL_VERSION=4 the control; subprocess tests pin the fresh-import default, the fallback and bit identity between them); the release smoke on the promoted build at 512, 1,024 and 2,048 (OBSERVATION QWEN-METAL-S16-V5-RELEASE-0) is bit-identical to the version 4 process at every context with prefill within 0.5 percent, and the decode breakdown under the new default (OBSERVATION QWEN-METAL-DECODE-BREAKDOWN-2) reads 100.2 ms with W4 43.6, S16 body 28.6, head 3.8, DeltaNet core 12.6. The dispatch witness inside the guard is the set resident version and the 27 ms separation in all 16 rounds (the compiled-kernel set is cumulative); the fresh-process release receipts are the per-generation witnesses. `RESULTS.md#L82572`
- [NULL] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] QWEN-METAL-W4-T1-0 (the W4 T = 1 bottleneck probe in the S16 probe's shape on the generation 5 baseline: six real arm C MLP matrices at layers 0 and 32 with captured one-token activations, diagnostic variants and nine candidates compiled from a skeleton that reproduces the shipped v4 kernel's float32 operation sequence, oracle and bit-identity checks, two runs, the second after a receipt audit repaired two diagnostic rows): NULL. The shipped kernel runs at 92 to 96 GB/s of payload (239 to 249 us per 23.0 MB launch; the skeleton 96 to 102 GB/s, 64 to 68 percent of the roofline) and no separately removable stream exceeds about a fifth of it (index 14 to 21 percent, exponent 12 to 15, codebook gathers 7 to 19, activation loads 4 to 12, launch floor 6 to 9; the three removed together 59 to 62). Eight sequence-keeping candidates are bit-identical to the shipped kernel and the 64-bit-load variant is within the parity bound; the best (device codebook reads with staged exponents) is 3 to 5 percent faster on down_proj in both runs and 1 to 4 percent slower on gate and up (pooled within 0.1 percent of the skeleton), float4 staging costs 1.5 to 1.8 times, and the S16 device-table pattern does not transfer in its direct form. Against the GO's hurdle (5 percent whole-model cached decode, about an 11.5 percent uniform W4 kernel gain with the family at 43.6 of the 100.2 ms step) none of the measured candidates reaches it, so no end-to-end hurdle was registered, no A/B or census run, no kernel changed. Between the runs the same ratio moved by up to about 4 points, so deltas under about 3 percent carry no direction. `RESULTS.md#L82977`
- [NULL] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] LOSSLESS-BF16-FEASIBILITY-0 (can the original Qwen3.8-27B BF16 weights be stored reversibly in substantially less than 16 bits per parameter so that the 26.9 B-parameter text model, 53.79 GB in BF16, fits below 28 to 30 GB on the 36 GB Mac; evidence the exact bit patterns of the two retained sha-verified vendor shards, layers 21 to 23 and lm_head, 5.50 GB censused and 4.65 GB benchmarked, no download): NEGATIVE, REFUTED, all three bars NO-FIRE. Every sampled text-model matrix carries 10.47 to 10.54 bits of zeroth-order 16-bit entropy per weight (exponent byte 2.55 to 2.61, sign 1.00, mantissa 6.97 of 7, the previous exponent worth at most 0.001 bits, no block-level structure worth more than 0.005 bits at tiles 256 to 65,536; per-block dictionaries cost 0.9 bits at tile 256), and the best exact coders (static rANS on the 16-bit pattern or on the exponent with sign and mantissa raw; DFloat11-style Huffman within 0.1 bits of them; every method byte-identical on every tensor) achieve 10.51 to 10.64 bits per weight per class, so the text model extrapolates to 35.38 GB class-weighted (35.33 to 36.73 across the sampled classes; 35.25 at the entropy floor; zstd arrangements 38 to 42) against the 30 and 28 GB bars and the 32 GB refutation line; a 28 to 30 GB fit would need the exponent coded in 0.4 to 1.0 bits. A lossless BF16 tower would also read 35 GB per token, a 235 ms traffic floor at the roofline against arm C's 100 ms step. One Lean property proved (scratch/leancheck/BF16Split.lean: the DFloat11 split reconstructs every 16-bit pattern, by bv_decide); Hadamard and lattice transforms are lossy and not entropy coders, banked as a separate idea. Closed for static per-tensor symbol coders; no download, no loader, no Metal decoder. `RESULTS.md#L83153`
- [NULL] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] QWEN-LOSSY-GEOMETRY-0 (a bounded local representation study at arm C's bitrate on layer 22 of the original Qwen3.8-27B: input-basis randomised block-128 Hadamard rotation, a refit codebook, a HIGGS-style data-free Gaussian grid and a development-activation-weighted assignment against the arm C codec on gate_proj and down_proj (W4, 2.06 bits) with in_proj_qkv (S16, 4.06 bits) as comparison; activation-weighted output error on real captured activations of a blocked evaluation split of 12 teacher rollouts, 3,181 positions, bootstrap over prompts; pre-registered before the split was read): NULL, REFUTED, all three bars NO-FIRE. The rotation and the data-free grid cut the W4 output error 11 percent on gate_proj and 4 to 5 percent on down_proj (ratios 0.89 and 0.95 to 0.96), the refit codebook moves it within 1.5 percent, and the activation-weighted assignment cuts gate_proj's error 26 percent (0.744) but does not transfer to down_proj (0.987, per-prompt 0.84 to 1.05, against 0.78 on its fit prompts); best candidate 0.949 against the 0.85 bar; S16 rotation 0.864 (bar 0.85), refit Lloyd-Max worse than arm C's levels (1.195). The rotation is exact in the reals for any orthogonal H (Lean, standard axioms; scratch/leancheck/InputRotation.lean), adds no float32 error beyond evaluation order (1e-6 to 2.3e-6 relative), and costs 6.7 ms per decode step as unfused MLX operations (bar 5 ms; the block-128 batched matmul pipelines at 30 and 14 us per token). HIGGS's isotropic local prediction is within 0 to 12 percent for rotated weights, under-predicts unrotated ones by 2 to 32 percent and over-predicts the activation-weighted one by 7 to 11; the linearity theorem was not tested and nothing extends its 3-to-8-bit regime to 2 bits. Weight-Frobenius ranking disagrees with output-error ranking on the activation-weighted candidate and on control against refit. Recommendation HOLD, no mixed-model test; nothing recompressed, no kernel or default changed; the adjudication receipts sit at an amended path after a contract error in the first adapter run. `RESULTS.md#L83603`
- [NULL] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts] QWEN-MLP-COUPLED-0 (one bounded mechanism experiment: does the activation-weighted W4 gate representation of QWEN-LOSSY-GEOMETRY-0, 0.744 of arm C's gate_proj output error on the old split, survive the complete gated MLP of layer 22, silu, the elementwise product with up_proj's output and down_proj, as at least a 10 percent reduction of the complete-MLP output error against the original BF16 MLP; a new versioned 48-prompt collection across chat, math, code, reasoning, knowledge, long context and degeneration with balanced halves and an eval-only out-of-domain group, inputs captured from the unchanged arm C model in two labelled distributions, the prompt's own tokens and 48 free-running tokens; candidate fit on the development half, bars read once on the evaluation half of 54 prompt-by-distribution blocks, paired bootstrap): NULL, REFUTED. The gate gain reproduces (0.749, interval 0.739 to 0.760) and the coupled operation absorbs it: gated product 0.956, complete output 0.976 (0.972 to 0.980), the same on prefill (0.977) and free-running (0.974) inputs, on every category (0.968 to 0.982) and out of domain (0.976), at unchanged storage; the control's complete-MLP output is already at 0.45 relative RMS from the BF16 MLP and its error is dominated by the up and down branches (candidate-to-control error-direction cosine 0.82; the down projection passes the gated-product change at 0.53 of its RMS gain). The candidate is the existing W4 format and the decoder would consume it unchanged; no mixed-model test is proposed; quantization and representation research closes for now. Evaluation surfaces inventoried in the verdict: MODEL-1 (and E0, its prompts' teacher rollouts) is the development surface, read as diagnostic and validation bars by three restore and census verdicts; MODEL-2 is held out, read once by QWEN-MODEL2-ALLOC-1; every quality bar in the line is teacher agreement, and a mechanically scored usefulness battery is designed, not started. `RESULTS.md#L84000`
- **BOOKED (2026-10-23): the arm C inference entry point is usable and verified; the first functional baseline passes 33 of 46 with the failures in multi-operand arithmetic at thinking off** — OBSERVATION QWEN-INFERENCE-BASELINE-0 (`RESULTS.md#L84293`). Cold load 8.8 s, first token 13.9/27.7/62.6 s at 501/1,008/2,023 prompt tokens (prefill 32 to 36 tokens per second), decode 8.1 to 9.5, peak 11.9 to 12.2 GB; six-turn sessions flat at 9.024 GB active in both modes, incremental reuse token-equal to replay with the measured cache offset equal to the accounting on every turn, parity identical with the direct path. Battery: arithmetic 7/10, JSON 1/8 (structure right in 8 of 8, the aggregate number wrong in 7), code 7/8, instructions 6/8, two-turn 6/6, termination 6/6; zero plumbing failures; one error-row classification defect fixed after the run without rescoring. Next priority: first-token latency (incremental by default, then prefill kernel work); next measurement: the same collection under thinking mode.
- **BOOKED (2026-10-23): incremental cache reuse is the chat default; every bar fired on 32 turns of five conversations** — VERDICT QWEN-CHAT-DEFAULT-0 (`RESULTS.md#L84590`). Token-identical to full replay on every turn, later-turn first token 2.0 to 2.5 s against replay's 3.5 to 12.1 s (median ratio 0.256), zero excess memory growth, the measured KV offset equal to the accounting on all 64 turns, 24 of 24 later thinking-off turns reused; the thinking-on conversation fell back once after a budget-cut think block, as registered, and both modes agreed. Promoted at this commit with --replay as the reference. Side finding: thinking-off multi-turn chat emitted empty completions on three consecutive turns of an eight-turn conversation in both modes (a model behaviour, not a cache one).
- **BOOKED (2026-10-23): thinking recovers 9 of the 10 arithmetic and JSON failures at 768 tokens and loses the code kind to unterminated think blocks** — VERDICT QWEN-THINKING-BATTERY-0 (`RESULTS.md#L84666`), with AMENDMENT QWEN-THINKING-BATTERY-0-RULES registered before any score was read. Honest passes 33 (no thinking), 30 (thinking, 384 tokens, UNRESOLVED by the one-run fence), 36 (768, FIRE); arithmetic plus JSON 8 to 16 of 18 (FIRE); the other kinds 25 to 20 of 28 (NO-FIRE, all of it code: 7 to 2, blocks never closing); tokens 4.7x and 6.6x, time 3.2x and 4.3x, 96 percent of generated tokens reasoning. Part C: the baseline's 13 non-passes classified by mechanism (8 wrong calculations, 1 correct-then-wrong final answer, 4 format, 3 budget, 1 harness classification), scores unchanged. Next: the template's own reasoning_effort low at 768 as its own registered configuration.
- **BOOKED (2026-10-23): reasoning_effort low at 768 tokens fires all five bars; 40 of 46 with code intact at 7 of 8 and half of xhigh's cost; recommended, not flipped** — VERDICT QWEN-EFFORT-0 (`RESULTS.md#L84903`). Honest passes 33 / 36 / 40 / 38 (no thinking, xhigh 768, low 768, medium 768); arithmetic plus JSON 8 / 16 / 15 / 15 of 18; code 7 / 2 / 7 / 4 of 8; unterminated blocks 0 / 8 / 2 / 4 of 52; tokens 2,240 / 14,721 / 7,957 / 12,421; task time 419 / 1,792 / 977 / 1,396 s. Low shortens code reasoning from the budget to a median 226 tokens and keeps the arithmetic recovery; medium misses code and cost. Conditional on greedy decoding on an exposed battery; a default change needs its own GO and a fresh prompt set.
- **BOOKED (2026-10-23): the deep-chat empty completions are the model's decided <|im_end|> stops after a transcript of shrinking replies, not a serving defect** — VERDICT QWEN-DEEPCHAT-0 (`RESULTS.md#L85010`), under AMENDMENT QWEN-DEEPCHAT-0-ADAPTER (`RESULTS.md#L84875`, registered before the receipt was read). The three travel and one debug empties reproduce; stop margins 2.1 to 10.0 logits; hand-built ChatML equals the session prompt on 24 of 24 turns; incremental equals replay on argmax, ids and offsets (logits within 8.6e-5); fused equals GEMM within 6.5e-5; the same prompts alone are answered by 26 to 31 tokens; replies shorten 94, 91, 3, 1, 0, 0, 0 with depth. Classification: mechanism 1 (decided stop) with 5 (deterioration with depth); mechanisms 2 to 4 excluded on this evidence (4 between the two Metal paths only). A quality limitation of thinking-off multi-turn chat under greedy decoding.
- **BOOKED (2026-10-23): low effort passes the fresh quality gate with room and the behavioural reliability gate, and is HELD on one benign re-tokenisation fallback** — VERDICT QWEN-LOW-RELEASE-0 (`RESULTS.md#L85195`), freeze (`RESULTS.md#L85086`), registration (`RESULTS.md#L85160`). Fresh v3 collection (60 tasks, new families): no thinking 384 / no thinking 768 / thinking low 768 = 44 / 45 / 56 of 60; arithmetic plus structured 11 / 12 / 22 of 24; code 10 / 10 / 11 of 12; other kinds 23 in all arms; 3 unclosed blocks of 68; tokens 2,741 / 2,925 / 12,345. Four eight-turn conversations under low: 32 of 32 addressed, no empty turn, the travel transcript answered on all 8 (the no-thinking control again empty on turns 5 to 7, now at 768 tokens), replay token-equal 32 of 32. Eight of nine bars FIRE; bar 9 NO-FIRE on one later turn that fell back after a closed turn because the tokenizer merged two emitted tokens on re-rendering (safe, token-equal). Rule holds the default; no threshold moved. Next GO: re-register bar 9 as the correctness property (no incompatible reuse, replay equality, offsets), then flip.
- **RELEASED (2026-10-23): the chat defaults move to thinking at low effort, 768 tokens, incremental reuse; the operational cache contract fires every bar on a fresh smoke** — VERDICT QWEN-LOW-DEFAULT-1 (`RESULTS.md#L85431`), registration (`RESULTS.md#L85342`), amendment before the read (`RESULTS.md#L85408`). No unsafe reuse on 21 turns against an independent re-rendering; 6 of 6 later turns reused and token-equal to replay; offsets equal everywhere; the planning-turn-7 re-tokenisation fixture reproduced (break at offset 47, replay chosen, 119 tokens equal to the frozen receipt, fallback 48 s against 2 s reused); incompatible changes fell back; 40 release tests passed with no live skip. Explicit modes keep the template's default effort, so research drivers reproduce. The historical HOLD stands; its receipts are prior evidence. Cost documented in the README.
- **BOOKED (2026-10-24): the first-token wall is a 39 tokens per second prefill, half W4 GEMM and a third DeltaNet recurrence; chunk size is a NULL lever** — VERDICT QWEN-PREFILL-WALL-0 (`RESULTS.md#L85637`), registration (`RESULTS.md#L85530`). Baseline 13.0 / 26.2 / 52.6 / 105.0 s at 512 / 1,017 / 2,052 / 4,096 tokens, 98 percent GPU completion, spread under 0.7 percent, peak 11.9 to 12.5 GB. Decomposition at 1,017 tokens by two agreeing methods: W4 MLP projections 48 percent, DeltaNet recurrence 34 percent, S16 body 20 to 25 percent, everything else under 3 percent. Chunk 512 buys 5 percent at every held-out length (parity exact, peak plus 6 percent), chunk 1,024 no more at twice the transient memory, chunk 128 costs 15 percent; the 10 percent bar did not fire; fp16 matmul 0.89 of fp32 at 3.5e-4 relative error. The receipt audit found why: the tower never enters evaluation mode, so mlx-lm's GatedDeltaNet runs its Python reference loop instead of the Metal recurrence kernel it ships (a one-chunk microbenchmark: 2.3 against 42.5 ms per layer, a projected 0.44 against 8.2 s on the 1,017-token prompt; no parity claim, every arm C receipt so far ran the loop). Recommendation: a bounded GO to qualify the existing kernel path on prefill and decode (parity against the census and the held-out prompts), not a new kernel, not a default change. CLI receipts now carry fallback-rate and fallback-latency accounting.
- **BOOKED (2026-10-24): the Metal GatedDeltaNet recurrence kernel qualifies against the Python loop on arm C and cuts first-token latency by a third at every length; recommended for a separate promotion GO, not promoted** — VERDICT QWEN-GDN-KERNEL-0 (`RESULTS.md#L85927`), registration (`RESULTS.md#L85770`). Arm C against arm C through the serving path, the implementation selected by name with the executed implementation counted in every receipt: argmax identical at 4,722 of 4,722 census positions and all 15 near ties (margins under 0.02 logits), identical-input state error 5.2e-5 of the RMS (propagated 6.7e-4 at the deepest layer), both 256-step decode streams equal with a 1.2e-4 teacher-forced logit difference, 9 of 9 chat turns equal under incremental reuse; TTFT ratios 0.673 / 0.674 / 0.666 / 0.668 at 512 / 1,024 / 2,048 / 4,096 tokens (8.9 / 18.1 / 34.9 / 70.0 s against 13.2 / 26.9 / 52.3 / 104.9), peak memory plus 0.8 percent, decode step 0.936 (UNRESOLVED inside its 0.02 fence against a 0.95 bar), a long answer's wall 0.80. One Mac, mlx-lm 0.31.3 under a source guard, single unpadded prompts; the serving default still runs the loop.
- **BOOKED (2026-10-25): the Metal GatedDeltaNet recurrence kernel is the arm C serving default; all eight promotion gates fire on the promoted code and not one token differs from the loop across about 15,000 greedy tokens** — VERDICT QWEN-GDN-PROMOTE-0 (`RESULTS.md#L86397`), registration (`RESULTS.md#L86098`), adapter amendment (`RESULTS.md#L86339`). Selection by name per layer (llmopt/lab/qtower.select_recurrence; the training flag untouched; the kernel refused under an unqualified mlx-lm source or at a chunk other than 256; the loop selectable with --recurrence loop). Dispatch proven by 717,168 kernel and 0 loop executions under the default; nine release suites 92 passed and 0 failed; held-out parity 0 of 36 comparisons differing against the in-process loop and the frozen QWEN-GDN-KERNEL-0 loop rows; 9 of 9 cache turns equal with every eligible turn reused; the frozen v3 battery 56 of 60 with all 60 tasks token-identical to the frozen loop receipt; a fresh 16-task CLI collection token-identical between the arms (15 of 16 pass in both). TTFT 0.672 / 0.674 / 0.667 at 512 / 1,024 / 2,048 tokens, peak memory 1.008, 16-step decode 0.93. One Mac, mlx-lm 0.31.3, chunk 256, single unpadded prompts; one disclosed post-run adapter-floor correction, no threshold moved.
- **BOOKED (2026-10-25): on the promoted serving path the W4 MLP family is two thirds of the first-token wall and its float32 GEMM, at 0.90 to 0.97 of the framework's square-matmul rate, is four fifths of that family; none of the four registered W4 designs can remove more than about a seventh of first-token latency at float32** — VERDICT QWEN-W4-PREFILL-ROOFLINE-0 (`RESULTS.md#L86622`), registration (`RESULTS.md#L86620`), design assessment docs/superpowers/specs/2026-10-25-w4-prefill-roofline-design-assessment.md. Seven of eight prediction bars FIRE, bar 4 NO-FIRE (a warm-pool decode timing contaminated by the allocator state the rates section left behind; the cleared-pool and in-situ decodes run at 105 GB/s). The 1,017-token development prompt prefills in 17.65 s: W4 11.68 s (decode 2.54, GEMM 9.07, the two summing to 0.994 of the family and equal to 768 isolated decode-then-matmul calls within 0.4 percent), S16 body 4.98, DeltaNet core 0.57, everything else under 0.6 percent each. Amdahl ceilings as fractions of TTFT: float16 decode and GEMM 0.147 (changes the served weights), fused dequant-GEMM 0.145 at a fixed float32 GEMM and 0.112 by the vendor's own fused kernel, decoded-weight caching 0.109 and infeasible (68 GB), chunk 512 0.055. No kernel written, no default changed; the next GO (a bounded float16 qualification for at most 15 percent, or the S16 body split) is Artin's decision. One Mac, one session, one development prompt, generation 5, chunk 256; the library and dtype references are timing only.

## Symbolic compression, Lean verification, and weight-space gauge circuitry

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Out-of-sample lossless compression qualification across 11 held-out mathematical, prose, and incompressible corpora (`1,041,128 B`) plus a byte-identical standalone STL-only C++23 port (`ax::marc`) confirmed exact SHA-256 reconstruction on 11 of 11 fixtures (`<= +9 B` incompressible passthrough overhead), beat `lzma -9` and `zstd -19` on derivation chains (`ode_chains` `2,249 B`, `zx_farm1_held_500` `32,706 B`), and surfaced the local adjacent-row window boundary where `bzip2 -9` (`73,155 B` vs `75,305 B`) wins on multi-row repeats. ([VERDICT MARC-HELDOUT-QUAL-0](RESULTS.md#L86888 "id:2026-12-02-verdict-marc-heldout-qual-0-shipped").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Versioned cross-grammar Lean AST projection plus bounded 255-row column-history coding (`MODE_SYNTAX_REWRITE_PPMC = 5`) compressed `lean_certs_500.jsonl` (`75,532 B`) to `3,776 B` (`0.400 bpb`, `20.00x`, `-14.7%` below `bzip2 -9`'s `4,426 B`) and generalized out-of-sample on two blind 500-certificate slices (`11,325 B` vs `12,944 B`; `10,653 B` vs `12,082 B`) with 100% SHA-256 byte identity. ([VERDICT MARC-SYNTAX-AST-0](RESULTS.md#L86955 "id:2026-12-02-verdict-marc-syntax-ast-0-all").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math]
  Clearing rational denominators directly from raw hypotheses via fraction-bubbling `simp` (`with_reducible_and_instances`) plus `try ring_nf` raised independent Lean 4 (`v4.33.0-rc2`) kernel acceptance on `parity_certs_v2.jsonl` from `21,809` to `21,910 / 21,914` (`99.982%`), closing `101 / 101` algebraic failures (including all 5 formerly canonicalizer-collapsed certificates) with verbatim proposition headers, while leaving the 4 `tan(u) = sin(u)/cos(u)` rows rightly rejected under uninterpreted transcendental semantics. ([VERDICT LEAN-COMPLETE-VERIFICATION-0](RESULTS.md#L87064 "id:2026-12-02-verdict-lean-complete-verification-0-21").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Extending `ax::marc` with 64 KiB columnar subtree back-references (`Mode 5`) and the multi-block `MARB` v1 streaming/parallel container (`uint64_t` sizes, per-block and combined IEEE `CRC-32`, `O(N)` high-entropy bailout, `65,536`-node trie cap) compressed full `5.55 MB` `parity_certs_v2.jsonl` to `334,721 B` (`0.483 bpb`, beating `lzma -9` and `zstd -19`), streamed `2.50 MB` `zx_farm1` trajectories to `215,789 B` at `65.2 MB/s` (`8` threads, beating `lzma -9` and `zstd -19`), and raised incompressible `1 MiB` throughput `756x` (`1.25 -> 945 MB/s`, `215.5 -> 12.6 MiB` RSS), while honestly losing to multi-MB cross-block LZ77 on heterogeneous concatenated repeats. ([VERDICT MARC-V2-STREAMING-0](RESULTS.md#L87088 "id:2026-12-02-verdict-marc-v2-streaming-0-c").)
- [REPLICATED] [REGIME-SCOPED: toy weight-space subjects]
  Enforcing exact shared sphere-projected Frobenius/L2 norms across `1-16-16-1` `tanh` MLPs (`n = 3` paired seeds) collapsed scalar norm/spectral readers (`0.814–0.908 -> 0.250–0.286`) and permutation-augmented `WeightReader` (`0.286`, `1.000` prediction agreement on wiring-destroyed networks) to near-chance, while spatial-grid-free hyperoctahedral-gauge-invariant cross-layer contractions (`GaugeCircuitProbe22`) reached `0.697` (`+41.1 pp`, `0.0000` gauge drop on $G$, `0.236` chance on broken wiring $R$), bounded below the `0.85` bar by 3rd-order origin jet truncation on even families (`cos` vs $P_2$). ([VERDICT WEIGHT-CIRCUIT-1](RESULTS.md#L87121 "id:2026-12-02-verdict-weight-circuit-1-bars-1"); audit basis in [AMENDMENT AUDIT-HISTORICAL-FAMILIES-2026-12-02](RESULTS.md#L86972 "id:2026-12-02-amendment-audit-historical-families-2026-12").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math]
  On analytically solvable Hilbert normal systems $H_n^\top H_n$ ($n \in \{4, 6, 8\}$), fixed-order `fp32` elimination is 100% bit-deterministic yet suffers `80.7%` error at $n=4$, `853%` error at $n=6$, and loses positive-definiteness at $n=8$, while exact rational elimination (`28, 57, 88` max intermediate bits — crossing 64-bit integer width at $n=8$) followed by a single terminal `fp32` cast recovers the exact solution with `0.0` error. ([VERDICT EXACT-OPT-HILBERT-0](RESULTS.md#L87147 "id:2026-12-02-verdict-exact-opt-hilbert-0-both").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math]
  Adding opt-in `LeanMode::kMathlibRealTrig` (`Real.sin`, `Real.cos`, `Real.tan` over `ℝ`, attempting pure rational clearing before unfolding `Real.tan_eq_sin_div_cos` with zero added domain hypotheses while keeping default `kAlgebraic` byte-unchanged) closed all 4 remaining trigonometric certificates (`e6026, m6029, e25994, e70190`), rejected 5 of 5 negative controls (including `tan(x)*cos(x) = sin(x)` at the totalized $x = \pi/2$ pole), and reached `21,914 / 21,914` (`100.000%`) independent Lean 4 (`v4.33.0-rc2`) kernel acceptance on `parity_certs_v2.jsonl`. ([VERDICT LEAN-TYPED-TRIG-0](RESULTS.md#L87257 "id:2026-12-03-verdict-lean-typed-trig-0-all").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Shared immutable dictionaries, Order-1 PPM-C `copy_params` compression, and `BMF2` footer-indexed `std::istream` random access (`MARB v2.1`, `16 / 16` `t=1 == t=8` deterministic, `4.25 GiB` verified at `102.3 MB/s` decode and `97.1 MiB` RSS) reduced `256 KiB` multi-block `parity_certs_v2` archives from `447,750 B` to `419,222 B` (`-6.37%` at `57.0 MB/s`, partial vs the `-10%` bar at `256 KiB`), cleared the `<= 402,975 B` bar at `1024 KiB` (`388,666 B`, `-13.20%`, `53.7 MB/s`), and beat single-frame `MARC v2` out-of-sample on `2.50 MB` `zx_farm1` (`196,381 B` vs `202,918 B`) and `lean_certs_held_500_v3` (`10,450 B` vs `10,619 B`). ([VERDICT MARB-V21-SHARED-DICT-0](RESULTS.md#L87279 "id:2026-12-03-verdict-marb-v21-shared-dict-0").)
- [REPLICATED] [REGIME-SCOPED: calculus search]
  Independent C++23 replication via pure-native `axiom_sym` (`heurisch=None, equivalence=None`, fork-isolated SymPy answer verification) verified `193 / 194` parsed step transitions (`96.5%` of `200`), replayed `172 / 200` historical SymPy rule chains verbatim (`199 / 200` with native search), solved `326 / 360` stratified `L1..L8` integrals (`100%` SymPy-verified, `15` `axiom`-only rescues, Spearman `0.643` on `log1p(nodes)`, isolating `L6` quartic rational partial fractions as `axiom`'s primary gap), and solved 2 of the 5 historical `router_autopsy` neither-solved rows at `budget=200` (`127 / 130` union; `128 / 130` at `budget=1000`). ([VERDICT AXIOM-NATIVE-DIFFICULTY-REPRO-0](RESULTS.md#L87320 "id:2026-12-03-verdict-axiom-native-difficulty-repro-0").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [REGIME-SCOPED: measured deployment artifacts]
  On Apple M3 Pro (`133 GB/s` MLX stream, `4.0 GB/s` NVMe), content-addressed SHA-256 block deduplication (`64 B .. 64 KiB`) found `0.000%` duplicates across standalone and multi-seed dense/LoRA/MoE checkpoints (`-0.07%` to `-68.8%` net after digest/index bytes) versus `+24.95%` on 50%-frozen fine-tune pairs; bijective BF16 exponent-plane splitting reached `1.51x` lossless and bitwise XOR-delta coding compressed `6.95e-5` post-training deltas to `0.232 bpb` marginal (`2.90x` pair total incl. base), `MarbRandomReader` decoded `64 KiB` tensor row-blocks reading `0.78%` of archive bytes in `3.66 ms` warm (`1.73 MiB` RSS), and the exact break-even law $D^\star = B_{\text{src}} / (1 - r)$ (`548.6 GB/s` in-RAM vs `16.5 GB/s` NVMe at `1.32x`) separated offline/delta archival from online GPU-fused `W4` inference. ([VERDICT HASH-NUMERICAL-STORAGE-AND-ROOFLINE-0](RESULTS.md#L87351 "id:2026-12-03-verdict-hash-numerical-storage-and-roofline").)
- [REPLICATED] [REGIME-SCOPED: toy weight-space subjects]
  Exact 4th- and 5th-order origin Maclaurin jet contractions ($c_4 = \frac{1}{24}f^{(4)}(0)$ verified to `1.24e-14` against `float64` autograd) reproduced `WEIGHT-CIRCUIT-1` (`0.6972`) identically across `n = 3` paired seeds on sphere-projected Regime `N` and lifted gauge-invariant accuracy to `0.7111` / `0.7222` (`0.0000` gauge drop), refuting the `> 0.90` pointwise-jet conjecture because $L^2$-fitted `tanh` MLPs preserve $c_1, c_2$ (`r = 0.996, 0.910`) while $\omega^k$ knot-ripple amplification drives $c_3, c_4$ to `6.25x` and `26.1x` relative RMSE. ([VERDICT WEIGHT-CIRCUIT-2](RESULTS.md#L87392 "id:2026-12-03-verdict-weight-circuit-2-analytical-4th"); extends [VERDICT WEIGHT-CIRCUIT-1](RESULTS.md#L87121 "id:2026-12-02-verdict-weight-circuit-1-bars-1").)
- [REPLICATED] [REGIME-SCOPED: calculus search]
  Native C++23 Horowitz-Ostrogradsky squarefree rational reduction, Descartes cubic-resolvent quartic factorization, and deterministic `i_usub` rational/transcendental guards in `axiom` (`8157a7305c`, zero SymPy slots) raised stratified `L1..L8` solves from `326 / 360` to `342 / 360` (`100.0%` fork-SymPy verified, surpassing SymPy's `334 / 360`), lifted `L6` from `30 / 45` to `40 / 45` while cutting `L6` mean wall `7.07x` (`2,302 -> 326 ms`, `5` non-rational sum misses remaining), reached `199 / 200` on `Leg A` and `200 / 200` on `Leg B`, and solved `128 / 130` `router_autopsy` rows at `budget = 200`. ([VERDICT AXIOM-RATIONAL-INT-1](RESULTS.md#L87484 "id:2026-12-03-verdict-axiom-rational-int-1-native"); extends [VERDICT AXIOM-NATIVE-DIFFICULTY-REPRO-0](RESULTS.md#L87320 "id:2026-12-03-verdict-axiom-native-difficulty-repro-0").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Normalized two-mask 64-bit Gear rolling-hash content-defined chunking with local forward newline snapping (`MARB v2.2 --cdc`, `100%` wire-compatible with `MARB v2`, `8 / 8` `t=1 == t=8` SHA-256 archive identity) recovered shift-invariant deduplication on `multi_math_stream_10mb` (`859,668 -> 724,729 B`, `-15.70%`, `4` hits at `256 KiB` / `27` hits at `64 KiB`), preserved `22` dedup hits across `+1 B`, `+137 B`, and `+99,991 B` byte-shift insertions where fixed chunking got `0`, and improved single-pass `parity_certs_v2_full` (`432,846 -> 420,761 B`). ([VERDICT MARB-V22-CDC-0](RESULTS.md#L87497 "id:2026-12-03-verdict-marb-v22-cdc-0-gear"); extends [VERDICT MARB-V21-SHARED-DICT-0](RESULTS.md#L87279 "id:2026-12-03-verdict-marb-v21-shared-dict-0").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math]
  A three-valued (`SAT` / `UNSAT` / `UNKNOWN`) formal equivalence and refutation suite verified `GL_H(Q)^2` and disjoint-rank linear nets, degree-11 grid-vanishing polynomial traps, rational cell-LP ReLU nets (monomial and non-monomial identities), Sussmann-reducible and `mpmath.iv`-fenced `tanh` MLPs, Tseitin+DPLL 8/12-bit adders, and `8 / 8` Lean 4 (`v4.33.0-rc2`, `0` `sorry`) theorems, while exact hyperoctahedral coset coding (`120.50` bits, bit-exact across `128 / 128` MLPs) proved zero byte-exact savings on isolated continuous orbits versus `6.35x` `zlib` and `14.00x` `MARC v2` collapse on multi-copy gauge ensembles. ([VERDICT FORMAL-EQUIV-SAT-SMT-0](RESULTS.md#L87507 "id:2026-12-03-verdict-formal-equiv-sat-smt-0").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math]
  Controlled `256 KiB` information-theory, look-elsewhere, and numerical-conditioning experiments separated conditional syntactic compressibility (`MARC v2` `0.645 -> 5.514 bpb` under byte shuffle at fixed $\hat{H}_1 = 4.918\text{ bpb}$) from Kolmogorov complexity ($\pi$ `8.001 bpb` vs cubic mod `256` `0.009 bpb`), verified `-48.79%` singleton-prefix MLE downward bias (`LOSS-FLOOR-1` fence), showed `6` canonical constants cover `50.0%` of `[0.60, 0.72]` at $\pm 0.005$ (`p = 0.9781` look-elsewhere hit rate across `20` draws), and demonstrated binary64 Householder QR (`4.30e-9`) and SVD (`8.69e-10`) beat Normal Equations (`4.24e-1`) by `9.85e7x` and `4.87e8x` at $n = 12$. ([VERDICT INFO-THEORY-RATIOS-AND-QR-0](RESULTS.md#L87518 "id:2026-12-03-verdict-info-theory-ratios-and-qr"); extends [VERDICT EXACT-OPT-HILBERT-0](RESULTS.md#L87147 "id:2026-12-02-verdict-exact-opt-hilbert-0-both").)
- [REPLICATED] [REGIME-SCOPED: toy weight-space subjects]
  Under a strict zero-spatial-point fence across `n = 3` paired seeds on sphere-projected `1-16-16-1` `tanh` MLPs, pure zero-`tanh` algebraic SVD/knot moments nulled at `0.4361` and raw Taylor Gaunt suffered secular $\delta^3 \to \delta$ bleed (`0.5389`, $P_1$ `r = 0.316`), whereas closed-form polylogarithmic Legendre modes $\operatorname{Li}_{1..5}(-e^{-2|z|})$ contracted via MacKay-damped Wiener-Hermite chaos recovered $P_{1..4}$ at `r = 0.953–0.985` and lifted Regime `N` accuracy from `0.7222` to `0.9528` (`0.0000` gauge drop, `0.2333` broken-wiring chance), closing `WEIGHT-CIRCUIT-1`'s `0.85` bar across `3 / 3` seeds. ([VERDICT WEIGHT-CIRCUIT-3-SPECTRAL-INVARIANTS](RESULTS.md#L87529 "id:2026-12-03-verdict-weight-circuit-3-spectral-invariants"); extends [VERDICT WEIGHT-CIRCUIT-2](RESULTS.md#L87392 "id:2026-12-03-verdict-weight-circuit-2-analytical-4th").)
- [REPLICATED] [REGIME-SCOPED: toy weight-space subjects]
  Independent mathematical qualification of `WEIGHT-CIRCUIT-3` across `n = 3` paired seeds showed dropping noisy cross-layer singular values lifts 5-mode $\hat{f}_{0..4}$ accuracy from `0.9528` to `0.9833`, isolated MacKay saturation (`+35.3 pp`, `0.525 -> 0.878`) from chaos orthogonalization (`+7.5 pp`), lifted `M = 4` to `0.9694` via non-Gaussian empirical kurtosis ($\mu_{4,j}/\sigma_j^2$, mean kurtosis `1.83 < 3.0`) and unaliased `M = 6` to `0.9861`, bounded Bessel truncation tail energy ($R_{j,>4}$ mean `2.68%`, max `59.92%` across `1,920` units), separated origin-jet blindspots (`x` vs `x + 0.45 x^5`: jet `0.531`, spectral `0.900`) from degree-4 Nyquist blindspots (`x` vs `x + 0.45 P_5`: `M=4` `0.513`, `M=6` `0.944`), and extended zero-grid closed-form 2D polylogarithmic contractions (`3.5e-15` vs `mpmath`) to `2 -> 16 -> 16 -> 1` `tanh` circuits at `0.9950` (`0.0000` gauge drop, `0.2500` broken-wiring chance), while documenting the $\sin(4\pi u)$ high-frequency counterexample (`156%` `M=4` error vs `0.0` canonical orbit). ([VERDICT WEIGHT-CIRCUIT-4-QUALIFICATION-AND-2D](RESULTS.md#L87590 "id:2026-12-04-verdict-weight-circuit-4-qualification-and"); extends [VERDICT WEIGHT-CIRCUIT-3-SPECTRAL-INVARIANTS](RESULTS.md#L87529 "id:2026-12-03-verdict-weight-circuit-3-spectral-invariants").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Static operator census and `float64` / exact-`Fraction` verification on `Qwen/Qwen3.8-27B` (`851` text-tower keys = `26,895,998,464` params, `48` Gated DeltaNet + `16` Gated Full Attention layers; vendor `BF16` vs `W4` `2.0625 bpw` 4D VQ and `S16` `4.0625 bpw` 16-level DP scalar) proved exact functional gauge invariance under SwiGLU $S_{d_{\text{ff}}}$ + nonzero `up`/`down` rescaling (breaking `gate` sign/scale and $O(d_{\text{ff}})$), Full-Attention $S_6^4 \rtimes S_4$ GQA wreath + $SO(2)^{32} \times O(192)$ Partial-RoPE + monomial $V/O$ (breaking classical $GL(d_h)$ via QK-norm and sigmoid output gating), and Gated DeltaNet post-`conv1d` $O(d_k)$ key orthogonality (breaking pre-`conv1d` $O(d_k)$ and non-orthogonal $GL(d_k)$), while 3 pairwise-disjoint rational datasets ($N \in \{4,3,5\}$) produced `0/1` exact OLS difference and disjoint full-support vs restricted-support `tanh` trainings separated identifiable in-support function (`0.977` spectral cosine) from unidentifiable sample identity and out-of-support behavior (`130x` RMSE divergence). ([VERDICT QWEN38-OPERATOR-GAUGE-AND-IDENTIFIABILITY-0](RESULTS.md#L87608 "id:2026-12-04-verdict-qwen38-operator-gauge-and-identifiability").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Normalizing 6 tokenizers plus `MARC v2` / `MARB v2.3` to bits per original raw byte (`bpb`) across 4 mathematical corpora confirmed raw per-token bits increase on larger vocabularies (`4.92 -> 8.37 bits/tok`) while normalized `bpb` drops (`4.92 -> 2.94 bpb` `Qwen3.8 BPE`, `0.345–0.692 bpb` `MARC v2`, `0.462–0.740 bpb` `MARB v2.3`, exposing `ByteBPE_1024`'s `0.17–0.26 bpb` trigram collapse as `36–50%` singleton memorization); `axiom` v3 (`2dbeec47cc`, zero `double` verify fallback, Rothstein-Trager resultant rational integration) solved `22 / 22` `deg 3..8` rational/linear-product integrals (`100%` fork-SymPy verified, `0` false positives), `MARB v2.3` sub-block CDC cut `step_chains` `-16.55%` below single-frame `MARC v2` (`21,134 B` vs `25,325 B`) and `lean_certs_held_500_v3` `-8.66%` (`global`) with `+0.14%` on `multi_math_stream_10mb`, and historical re-verification confirmed `0` flipped verdicts while reconciling `multi_math_stream_10mb` `zstd` (`567,037 B` monolithic `8 MiB` `zstd -19` vs `1,018,398 B` `wlog=18` and `1,125,882 B` independent `256 KiB` blocks). ([VERDICT TOKENIZATION-ENTROPY-AND-AXIOM-V3-0](RESULTS.md#L87623 "id:2026-12-04-verdict-tokenization-entropy-and-axiom-v3"); [AMENDMENT HISTORICAL-CORRECTNESS-REVERIFY-2026-12-04](RESULTS.md#L87637 "id:2026-12-04-amendment-historical-correctness-reverify-2026-12").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Read-only operator verification on actual retained `Qwen/Qwen3.8-27B` tensors (vendor `BF16` shards `7` and `18` `L21–L23` + `mtp.0`, all `64` layers of `raw` `BF16` norms/gates, `WHOLE-0T` Arm `C` `L2, L3, L22, L23, L62, L63`, and captured Layer-22 activations) proved learned 1D `q_norm`/`k_norm` vectors (`51..138` distinct `|g_q * g_k|` levels) break generic unrotated $O(192)$ (`max_abs = 0.229–1.655` even after optimal 1D projection) while preserving $\mathbb{Z}_2^{192} \rtimes S_{192}$, continuous $O(m)$ block rotations inside equal-$|g_q g_k|$ `BF16` tie sets (`6.2e-15`), and plane-isotropic RoPE + free unrotated reciprocal scaling (`3.2e-16..9.0e-16`); in Gated DeltaNet, shared `linear_attn.norm.weight` (`[128]`) breaks single-head value permutations (`0.0074–3.360`) while preserving simultaneous 48-head value permutations + pre-`conv1d` $S_{128}^{16}$ (`<= 1.3e-15` output, `<= 2.1e-16` state conjugacy, vs runtime-only post-`conv1d` $O(128)$); and in `WHOLE-0T` `W4`, arbitrary $S_{17408}$ permutations scramble 4D VQ / block-128 exponents (`0.753–1.132` error) whereas block-128 permutations $S_{136}$ commute losslessly (`2.4e-14`). ([VERDICT QWEN38-REAL-TENSOR-SYMMETRY-1](RESULTS.md#L87704 "id:2026-12-05-verdict-qwen38-real-tensor-symmetry-1"); extends [VERDICT QWEN38-OPERATOR-GAUGE-AND-IDENTIFIABILITY-0](RESULTS.md#L87608 "id:2026-12-04-verdict-qwen38-operator-gauge-and-identifiability").)
- [REPLICATED] [REGIME-SCOPED: toy weight-space subjects]
  Prospective `5`-seed qualification across `3,000` norm-matched `1-16-16-1` `tanh` MLPs (`1,000` held-out test subjects, `1.28%` failed-fit rate with unfiltered zero-resampling control matching at `0.980–0.985`) confirmed frozen spectral contractions beat `Circuit26_OriginJet5` (`0.7660`) by `+20.3` to `+22.3 pp` across `5 / 5` seeds (`WC3_Full15d_M4 = 0.9750`, `PureSpec5d_M4 = 0.9840`, `Unaliased19d_M6 = 0.9850`, `PureSpec7d_M6 = 0.9890`, `0.0000` gauge drop; `EmpiricalKurtosis15d_M4 = 0.9690` `-0.6 pp` parity), demonstrated `+17.50 pp` OOD parameter-extrapolation advantage (`Unaliased19d_M6 = 0.915` vs `DirectSpatialGrid_32pt = 0.740`), and priced scalar Python polylog extraction at `1,163 us`/net vs `18.7 us`/net for direct 8-point spatial evaluation (`62.3x`), while amending `WC4`'s $x^5 = \frac{8 P_5 + 28 P_3 + 27 P_1}{63}$ (`P_3` coeff `4/9`, not `28/45`) and non-strict Bessel lower-bound wording. ([VERDICT WEIGHT-CIRCUIT-5-PROSPECTIVE](RESULTS.md#L87719 "id:2026-12-05-verdict-weight-circuit-5-prospective-3"); [AMENDMENT WC4-POLYNOMIAL-AND-BESSEL-WORDING-2026-12-05](RESULTS.md#L87760 "id:2026-12-05-amendment-wc4-polynomial-and-bessel-wording").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Exact Sussmann rational `tanh` reduction (`-81.1%` to `-85.7%` params, `5 / 5` Lean 4 `v4.33.0-rc2` theorems with `0` `sorry`, `SAT` interval refutations on `1.00` vs `1.02` near-collinear controls) and rank-2 rational linear factorization (`403 -> 25` params, `-93.8%`) separated lossless structural reduction from fingerprint similarity (`Spearman` with $\|f-g\|_{L^2}$: `RawParamL2 = 0.070`, `CanonL2 = 0.542`, `OriginJet4 = 0.772`, `WienerLegendreM4 = 0.848`, `M8 = 0.876`), multi-network sharing (Objective A dual-output `0%` to `-50.0%` nonlinear ops, Objective B `f + g` `-56.1%` params, Objective C multi-start hyperoctahedral Git Re-Basin `0.0000` RMSE on gauge twins vs `0.445` cross-basin barrier vs `0.009` $L^2$ distillation), and self-decoding `WCRD` rate-distortion (`1,315 B` bit-exact coset vs `656 B` `BF16` vs `26–66 B` spectral `int16` vs `518 B` `MARC v2` on `64` symbolic nets); in `axiom` (`29ec28bb`), Lazard-Rioboo-Trager `RootSum` + Cramer-degree Newton-Girard trace solved and double-verified `12 / 12` non-radical algebraic integrals, and `MARB v2.4 --dict-mode auto` improved all `5` mathematical panel corpora (`parity` `407,990 B` / `0.588 bpb`, `magic` `56,234 B` / `0.365 bpb`, `multi_math` `718,913 B`). ([VERDICT STRUCTURAL-REDUCTION-FINGERPRINT-RD-0](RESULTS.md#L87740 "id:2026-12-05-verdict-structural-reduction-fingerprint-rd-0").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Proving $|\tanh(a) - \tanh(b)| \le |a - b|$ and $|\tanh(z)| \le 1$ from first principles in Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`) certified `7 / 7` global real supremum bounds across a 6-rung $\varepsilon$-reduction ladder (`73 -> 52` params `-28.8%` at `iv` sup `0.0094` / Lean `0.0335`; `73 -> 40` params `-45.2%` at `iv` sup `0.0203` / Lean `0.141`) plus a rationalized trained 24-unit MLP while refuting an 8-point grid blindspot (`sampled_err = 0.0` vs `iv` sup `[0.754, 0.784]`) and pricing multi-layer Lipschitz looseness growth across depth $K = 1 \to 4$ (`1.99x -> 16.90x -> 38.86x -> 178.69x`); in parallel, `llmopt/rootsum_lean.py` certified `24 / 24` Lean 4 integer Bézout/bivariate-quotient/companion-trace and real rational-derivative theorems across all `12 / 12` `axiom` algebraic `RootSum` integrals (`3.07 s`), `collapse_and_factor_rational_linear_mlp` proved the exact $r < \frac{d_{\text{in}} d_{\text{out}}}{d_{\text{in}} + d_{\text{out}}}$ dense linear crossover (`15` direct vs `17` factored on `4 -> 3` rank 2; `54` factored vs `130` direct on `12 -> 10` rank 2), within-class Spearman (`SussmannCanonPadL2` `0.907` pooled -> `0.513` macro within-class, `0.024` on local perturbations) plus `20 / 20` interval-caught zero-defect Vandermonde/Legendre collisions separated local metrics from equivalence, and reversible `@D` ray-CSE + `MARC v2` compressed `128` rational `tanh` nets `26.92x` (`35,555 -> 1,321 B`, `10.32 B`/net). ([VERDICT EPSILON-REDUCTION-CERT-1](RESULTS.md#L87803 "id:2026-12-06-verdict-epsilon-reduction-cert-1-7"); extends [VERDICT STRUCTURAL-REDUCTION-FINGERPRINT-RD-0](RESULTS.md#L87740 "id:2026-12-05-verdict-structural-reduction-fingerprint-rd-0").)
- [REPLICATED] [REGIME-SCOPED: toy weight-space subjects]
  Across `5` fresh zero-filtered seeds (`3,300` `1-16-16-1` `tanh` MLPs, `100%` retained) and `4` strictly disjoint OOD shifts (`Amplitude`, `Frequency`, `Phase`, `DomainWidth`), a matched-7D `2x2x2` factorial attributed OOD generalization to sign-and-scale normalization $|v|/\|v\|_2$ (`AbsNormSpatial_7pt = 0.7260` vs `RawSpatial_7pt = 0.4038`, `+32.22 pp`, `5 / 5` seeds; unit-norm alone `0.4119`) and orthogonal Legendre projection (`GridLegendre_NormAbs_7d = 0.8341`, `+10.81 pp` over `AbsNormSpatial_7pt`, `+10.22 pp` over `AbsNormSpatial_16pt`, and `+10.37 pp` over non-periodic `GridFourier_NormAbs_7d`, `5 / 5` seeds), while zero-grid weight extraction trailed quadrature by `-1.05 pp` (`WeightWiener_NormAbs_7d = 0.8235`, `95% CI [-2.54, +0.43] pp`) at `56.6x` higher Python latency (`1,528` vs `27.0 us`) and `11.9x` higher reconstruction RMSE (`0.0690` vs `0.0058`) and classifier $C$-sweeps moved `< 1.5 pp`; across `9` standalone `50–56 B` `WCRD` bases on `6` function classes, `Chebyshev_M16` won analytic non-periodic (`2.7e-5`), `Fourier_H8` won smooth periodic (`1.1e-5`, `272x`), `AdaptivePWLinear_K9` (`1.5e-5` kinks, `0.0168` narrow spike) and `Haar`/`D4` wavelets (`0.0207`/`0.0295` spike) won localized singularities, `SymbolicExpr_WCRD` (`39–71 B`) hit `0.0` everywhere, and Dirichlet Green's operator $(-\Delta)^{-1}$ proved Hilbert $\dim = \aleph_0$, discretized rank $= 256$, PR effective rank $= 2.488$ (limit `2.5`), Shannon rank $= 4.987$, `99%` truncation $= 49$, and manifold intrinsic $\dim = 1$ are distinct. ([VERDICT WEIGHT-CIRCUIT-6](RESULTS.md#L87827 "id:2026-12-06-verdict-weight-circuit-6-5-seed"); extends [VERDICT WEIGHT-CIRCUIT-5-PROSPECTIVE](RESULTS.md#L87719 "id:2026-12-05-verdict-weight-circuit-5-prospective-3").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math]
  Exact Frobenius decomposition $W = W_c + W_a$ (`0.0` Pythagorean residual) unified `ComplexFFN` (`anti_mass = 0.561` unrestricted real boundary maps around interior $\mathbb{C}^{f_2}$ multiplication; historical `g5_quantize` non-idempotence `s2/s1 = 0.8311` explaining `66` vs `62`, `B6` `k=8` Fisher $p = 0.1513$, `ROT-X-TERNARY` `gate.weight` in `FFN`) with `Qwen3.8-27B` Partial-RoPE ($Z(J_{\text{NeoX}})$, `anti_mass = 0.0`), anisotropic 1D `q_norm` conjugate-linear fraction $\frac{\sum (g_{1,r}-g_{2,r})^2}{2\sum g_i^2}$ (`0.0` formula error; signed vs unsigned `q_norm * k_norm` tie distinction in `L31, L47, L59`), GDN $O(16)$ vs broken $GL(16)$ state conjugacy, and `WHOLE-0T` codec automorphisms (`W4` preserving whole-128-block and intra-block 4-tuple permutations + dyadic $2^k$ scales at `0.0` error while breaking intra-4-tuple swaps `30.7%`; `S16` preserving intra-128-block permutations + cutting scattered-outlier MSE `11.78x` via column sorting); on `DIMENSION-PRECISION-INFORMATION`, linear associative recall hit an exact rank cliff at $N > d_k = 16$ (`0.0 -> 0.996` `FP64` RMSE) while modular parity held `100%` to $N = 65,536$ (`217,706` sequence bits) in `3` state bits, and fixed `B = 256`-bit `(M, b)` optima shifted monotonically from `M=4 x 64b` (`0.0` deg-3 poly) to `M=16 x 16b` (`9.72e-6` analytic) to `M=32 x 8b` (`3.04e-3` kinks, `14.1x` over `4x64b`). ([VERDICT COMPLEX-COMMUTANT-CODEC-AND-DIMPREC-0](RESULTS.md#L87842 "id:2026-12-06-verdict-complex-commutant-codec-and-dimprec"); [AMENDMENT REPORT-CHALLENGES-AND-HISTORICAL-CPLX-2026-12-06](RESULTS.md#L87860 "id:2026-12-06-amendment-report-challenges-and-historical-cplx").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Across `n = 3` seeds on `1 -> 32 -> 1` `tanh` networks, raw `FP32` (`388 B`) and lossless `zlib -9` weight bytes (`399.0 B`) stay strictly flat throughout training on every task, whereas standalone Chebyshev `WCRD` bytes ($D_{L^2} \le 0.03$) and two-part Gaussian MDL separate smooth generalization (`446 -> 208 bits` deg-3 poly, `467 -> 288` trig, `459 -> 352` compositional, `447 -> 416` spike) from random-label memorization (`471 -> 752 bits` as held-out MSE worsens `0.624 -> 0.801`); on `(a + b) mod 17`, AdamW weight-decay grokking (`train_acc = 1.00` at step `60`, `heldout_acc = 0.465 -> 0.847` at step `7500`) compresses embedding DFT `k_95` from `16.0` to `10.67` modes; a shared `2 -> 16 -> 1` scalar bottleneck cuts 4-task RMSE `7.82x` (`0.0265` vs `0.2072`, `|corr(h, r^2)| = 0.9855` vs bloated-trunk `0.1776`); retained `scaffold-moe` separates expert collapse (`umoe_gravmoe_s1` `|cos| = 0.9665`) from load-balanced specialization (`umoe_lb_s1` `0.0199`); and reversible `@D` ray-CSE + native C++ `MARC v2` compresses `128` rational `tanh` nets `46.34x` (`28,407 -> 613 B`, `-33.8%` below `zlib -9`, `0` false compression on `os.urandom`). ([VERDICT FUNCTIONAL-CIRCUIT-COMPLEXITY-1](RESULTS.md#L87921 "id:2026-12-06-verdict-functional-circuit-complexity-1-functional").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: house crystals]
  Analytical momentum roots ($|r_{\pm}| = \sqrt{\beta}$ on $(1-\sqrt{\beta})^2 < \eta\lambda < (1+\sqrt{\beta})^2$, ceiling $2(1+\beta)$, `FP16`/`BF16` step-1 update starvation at $\frac{1}{2}\operatorname{ulp}(1)/(\eta\lambda)$) and conservative RK4 double-pendulum chaos (`15.987` order ratio, $|\Delta E/E_0| \le 4.3\times 10^{-10}$, regular 1D Poincaré curve `FTLE = 0.039/s` vs chaotic scatter `FTLE = +1.873/s`) contrast symplectic phase conservation with dissipative neural optimization, where macroscopic parameter divergence coexists with invariant learned function: on `1-16-16-1` `tanh` nets (`n = 3` seeds), exact gauge twins hold `d_param = 7.11 -> 7.65` at `d_gauge <= 7.2e-15` / `d_func <= 3.3e-16`, `BF16` diverges `d_param = 0.57–0.92` from `FP64` while matching held-out MSE (`3.04e-4` vs `3.03e-4`), full-batch Edge-of-Stability GD (`eta = 0.14`) sharpens $\lambda_{\max}(H_t)$ to `16.78` and hovers at `13.83–14.55` around $2/\eta = 14.29$ (`4.0x` lower held-out MSE than laminar `eta = 0.025`), and retained 19M transformer receipts (`OMA1` `33.0%` CPU-vs-MPS drift at `|dCE| = 2.58e-5`; `FMEL2`/`RDC1`/`PRGD0` `195x–517x` write gain, `11.3%–47.0%` leg drift, `PR: 4.000 -> 3.363`, `|dCE| <= 1.45e-4`, `64/120` gate) confirm the same separation at transformer scale. ([VERDICT LEARNING-DYNAMICS-AND-STABILITY-1](RESULTS.md#L87942 "id:2026-12-06-verdict-learning-dynamics-and-stability-1").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Under strict `128`-bit `WCRD` header-inclusive budgets (`B_total in {192, 320, 512, 1024}` bits), orthonormal Legendre ($\sqrt{2m+1} P_m$, $\kappa = 1.000$ vs monomial $5.29\times 10^{10}$) satisfies Parseval's identity to `8.78e-17`, Chebyshev decay on $e^{1.4u}/(1+2u^2)$ matches the Bernstein-ellipse complex-pole rate $\ln\frac{1+\sqrt{3}}{\sqrt{2}}$ within `0.55%`, and Analytic Runge optima shift from `5x6b` (`192b`) to mixed-precision `8x16b + 5x6b` (`320b`, `2.43e-4` beating uniform `2.88e-4`) to `24x16b` (`512b`) to `28x32b` (`1024b`, `9.21e-9`) while Fourier (`951x`) and adaptive splines (`111x`) win periodic and kinked targets; pullback metric $G(\theta) = \mathbb{E}[J^\top J]$ separates globally exact `dw2` Sussmann null directions (`<= 7.3e-17` error) from $O(t^2)$ local-only `(dw1, db1)` tangent null directions (`100.1x` 10x-step ratio) and proves $\delta\theta^\top G \delta\theta$ invariance (`0.0`) under `20.8x` trace rescaling; and `SharedAffineZonotope` (`N_sub = 128`) collapses $K = 1..4$ multilayer `tanh` certification looseness from `1.99x, 16.90x, 38.86x, 178.69x` to `1.004x, 1.068x, 1.038x, 1.195x` (`149.5x` tighter at `K=4`, `100%` sound across spike/cancellation controls) alongside `3 / 3` 2-layer pathwise Lean 4 (`v4.33.0-rc2`, `0` `sorry`) theorems and Lane-Emden $\Gamma_{\text{crit}} = 4/3$ (`n = 3`) reference checks. ([VERDICT DIMPREC-2-INFOGEOM-AND-MULTILAYER-CERT-2](RESULTS.md#L87958 "id:2026-12-06-verdict-dimprec-2-infogeom-and-multilayer"); extends [VERDICT EPSILON-REDUCTION-CERT-1](RESULTS.md#L87803 "id:2026-12-06-verdict-epsilon-reduction-cert-1-7").)
- [NULL] [REGIME-SCOPED: measured deployment artifacts]
  Read-only `QWEN38-S16-OUTLIER-PERM-0` across `6` actual retained `Qwen3.8-27B` `S16` matrices (`L22` GDN `in_proj_qkv, out_proj`; `L23` Attn `q, k, v, o_proj`) falsified transport of the synthetic `11.78x` scattered-column fixture: row-wise 128-blocks are homogeneous (`2.91–3.21` crest), unrestricted column-$L_\infty$ sorting buys only `1.0055x–1.1277x` weight MSE (`1.0194x` real Layer-22 activation RMSE), and operator-symmetry-legal shared-norm GDN value-head permutations $P_v \in S_{128}$ stay inside each 128-block (`1.0000x`, `0.0%` gain); in parallel, native STL-only C++23 `ax::sym::to_lean_rootsum` (`39hops/axiom#10`, `a57f60eb53`, CI `47719272253` green) passed `602/602` `ctest` suites and `34 / 34` Lean 4 (`0` `sorry`) theorems, and `AMENDMENT REPORT-CHALLENGES-2A-2H-2026-12-06B` reconciled source formulas, associative-memory controls, $\mathbb{R}\mathbb{P}^{d-1}$ vs $|v|/\|v\|_2$, `B6` / `complex_model.py` / `quat_convert.py` citations, exact-`Fraction` fingerprints, opposite-sign `QK-norm` Laws I & II, and reducible $x^5 + x + 1 = (x^2+x+1)(x^3-x^2+1)$ vs non-radical $S_5/S_6$ integrals (`0` flipped verdicts). ([VERDICT QWEN38-S16-OUTLIER-PERM-0-AND-CHALLENGES](RESULTS.md#L87973 "id:2026-12-06-verdict-qwen38-s16-outlier-perm-0"); [AMENDMENT REPORT-CHALLENGES-2A-2H-2026-12-06B](RESULTS.md#L87983 "id:2026-12-06-amendment-report-challenges-2a-2h-2026").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Across `n = 4` seeds (`FCC-REG-0`), $L_2$ weight decay shrinks $\|W\|_2$ (`6.49 -> 5.79`) while retaining `31.75` active units (`14.5` $\varepsilon$-reduced), whereas $L_1$-path and group-ray sparsity collapse $\varepsilon$-reduced circuits to `2.0` units (`26 B` `WCRD`, `8` FLOPs/pt) and direct `H = 4` births suffer a `50%` (`2 / 4` seed) optimization lottery failure (`0.457` vs `1.66e-5` MSE) on compositional $\cos(\pi\tanh(1.2x))$ that `H >= 8` eliminates ($C_{\text{learn}} > C_{\text{represent}}$); executable bit-exact `WMDL` two-part codes (`n = 3` seeds) drop `270.0 -> 105.3 B` (`2.56x`) on cubic polynomials, select `0.0 B` of model structure (`268.33 B` flat) on random-label memorization, and grow `wmdl_model_bytes` `0 -> 16 -> 38.7 -> 66.0 B` (`total: 275.0 -> 217.7 B`) on multiscale targets; and on `(a + b) mod 17`, `100%` of the step-60 `50.2%` plateau is commutative mirror leakage (`1.000` mirror vs `0.000` unseen coset), while strict `0%`-mirror unordered-coset splits fail at `50.3%` orbit coverage (`0.0%`) and grok cleanly to `76.59%` (`k_95: 16.0 -> 10.0`) at matched `75.2%` (`115 / 153`) $\mathbb{Z}_{17}^2 / S_2$ coverage. ([VERDICT FCC-REG-0-AND-FUNCTIONAL-MDL-2](RESULTS.md#L88081 "id:2026-12-07-verdict-fcc-reg-0-and-functional"); [AMENDMENT PHASE-B-CHALLENGES-2A-2K-2026-12-07](RESULTS.md#L88062 "id:2026-12-07-amendment-phase-b-challenges-2a-2k").)
- [REPLICATED] [REGIME-SCOPED: toy weight-space subjects]
  Replicating multi-task radial abstraction across `n = 5` independent seeds and splits against depth-and-parameter-matched 2-layer independent baselines (`176` params: `0.1364 ± 0.0279` RMSE; wide `420` params: `0.1291 ± 0.0474`) confirmed a `2 -> 16 -> 1` shared scalar bottleneck (`165` params) cuts held-out RMSE `2.74x` (`0.0499 ± 0.0302`) via direct $SO(2)$ orbit invariance (`0.0936`, `Spearman = 0.942`), whereas widening $k = 1 \to 2 \to 4 \to 8$ leaks angular nuisance coordinates (`SO(2)` non-invariance `0.0936 -> 0.7790`, RMSE `0.0499 -> 0.0861/0.0746`) and negative-control task suites requiring $\ge 2\text{D}$ sufficient statistics break $k = 1$ as predicted (`0.4976` vs `0.0359` at $k = 2$ on conflicting tasks; `0.2995` vs `0.0361` at $k = 2$ on mixed radial+angular). ([VERDICT SHARED-INVARIANT-2](RESULTS.md#L88096 "id:2026-12-07-verdict-shared-invariant-2-5-seed"); extends [VERDICT FUNCTIONAL-CIRCUIT-COMPLEXITY-1](RESULTS.md#L87921 "id:2026-12-06-verdict-functional-circuit-complexity-1-functional").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: closed-system math]
  Exact `193 x 193` symmetric Hessian eigendecompositions (`torch.linalg.eigh`, `n = 3` seeds) tracked $\lambda_{\max}(H_t)$ hovering at $2/\eta = 7.143$ (`7.57 -> 7.19`) and exact saddle relaxation $\lambda_{\min}: -1.108 \to -0.136$ (`1.95%` 25-step power-iteration underestimation at near-degenerate hover) while showing matched-displacement laminar GD (`2100 * 0.08 = 168`) reaches lower MSE (`0.00387` vs `0.01132`) at higher sharpness ($\lambda_{\max} = 19.39$ vs $7.19$); and `SINGULAR-LEARNING-GEOMETRY-0` proved Watanabe's RLCT $\lambda$, regular $d/2$, half algebraic rank $\operatorname{rank}(J)/2$, and pullback `PR` are four distinct invariants — on $f(x) = abx$ at $f^\star = 0$ ($d = 2$), exact $\lambda = 0.500$ ($m = 2$, MC $\hat{\lambda} = 0.516$) differs from both $d/2 = 1.0$ and $\operatorname{rank}(J)/2 = 0.0$, while three bit-identical realizations of the same nonzero `tanh` function ($L_\infty = 1.1\times 10^{-16}$) carry $(d, \operatorname{rank}(J), \text{PR}) = (7, 7, 2.20)$ vs $(19, 10, 1.84)$ vs $(19, 11, 1.89)$. ([VERDICT LEARNING-DYNAMICS-2-AND-SLT-0](RESULTS.md#L88109 "id:2026-12-07-verdict-learning-dynamics-2-and-slt"); extends [VERDICT LEARNING-DYNAMICS-AND-STABILITY-1](RESULTS.md#L87942 "id:2026-12-06-verdict-learning-dynamics-and-stability-1").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Byte-aligned multi-band `WCRD` containers (`12 B` header + `6 B`/band descriptor + packed payload across `{36, 52, 72, 104} B`) exposed a concrete `+6 B` band-metadata crossover (`0.832x–0.947x` multi-band RMSE win on smooth Legendre decay and `0.968x–0.993x` at `52–72 B` on piecewise cusps vs `1.54x–33.46x` 1-band sub-16-bit uniform win on mode-hungry oscillatory/narrow-bump functions), matched theoretical Bernstein pole-distance rates $-\ln\rho(\alpha)$ within `0.08%–0.13%` ($\alpha \in \{1, 2, 4\}$, shifting `<= 64 B` optima `(7,16b) -> (13,16b) -> (23,16b) -> (29,12b)` while RBF 8-bit RMSE exploded to `2,367` at $\kappa_2 = 6.58\times 10^{16}$), certified `6 / 6` 1D traps and `15.75x–32.44x` 2D priority-queue adaptive zonotope tightening (`1.88x` on `|W|~6.5` cancellation) in `100%` outward-rounded `mpmath.iv`, and verified `3 / 3` Lean 4 2D pathwise theorems plus `24 / 24` C++23 `axiom` (`9a77c9b012`) mixed `RootSum` + $\exp/\sin/\cos$ antiderivative theorems (`0` `sorry`). ([VERDICT DIMPREC-3-AND-MULTILAYER-CERT-2D-0](RESULTS.md#L88122 "id:2026-12-07-verdict-dimprec-3-and-multilayer-cert"); extends [VERDICT DIMPREC-2-INFOGEOM-AND-MULTILAYER-CERT-2](RESULTS.md#L87958 "id:2026-12-06-verdict-dimprec-2-infogeom-and-multilayer").)
- [NULL] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Exhaustive `65,536`-pattern IEEE `BF16` verification proved naive `FP32` polar fails bit-reversibility on `46,473 / 65,536` patterns whereas `ExpSignMant_Split`, `Wirtinger_XORResidual`, `Paired_MonotoneLift`, and `LowRank16_XORResidual` achieve `0 / 65,536` bit errors (`100.000%` bit-exact); while `Wirtinger_XORResidual` compressed synthetic exact complex-linear `BF16` weights `2.88x` (`5.550 bpw` vs `11.046 bpw` `ExpSignMant_Split`, `444 MB/s` decode) and pinned the exact lossless crossover at `anti_mass` $\tau^\star \approx 0.06$, all `13 / 13` stratified held-out `Qwen3.8-27B` `BF16` slices (including `L23` `q_proj`/`k_proj` `25%` Partial-RoPE 64d slices at `0.5009`/`0.4995`, `GDN`, `SwiGLU`, and `lm_head`) sit at isotropic `anti_mass = 0.4985–0.5014` so `0 / 13` slices beat `ExpSignMant_Split` (`11.381` vs `11.071 bpw` `zlib-9` and `10.648 bpw` `MARC v2`, closing custom Metal complex-decode kernels as `NOT_TRIGGERED`), alongside an explicit `43.72x` four-contract symbolic archive factorization (`35,152 -> 804 B` vs `os.urandom` `0.9997x`). ([VERDICT COMPLEX-REPRESENTATION-0-AND-DECODE](RESULTS.md#L88135 "id:2026-12-07-verdict-complex-representation-0-and-decode"); extends [VERDICT COMPLEX-COMMUTANT-CODEC-AND-DIMPREC-0](RESULTS.md#L87842 "id:2026-12-06-verdict-complex-commutant-codec-and-dimprec").)
- [REPLICATED] [REGIME-SCOPED: closed-system math]
  Across `n = 5` disjoint zero-mirror splits (`QUOTIENT-COVERAGE-1`), modular-addition grokking transitions smoothly with symmetry-orbit coverage across `(a + b) mod 17` (`153` unordered orbits: `1.4% ± 2.2%` at `49.7%` -> `55.3% ± 10.0%` at `73.9%` / `49.5% ± 8.8%` equal-exposure -> `73.3% ± 4.0%` at `75.2%` -> `90.2% ± 10.9%` at `85.0%`, `k_95: 14.8 -> 9.6`), `(a + b) mod 19` (`190` orbits: `2.8% -> 70.7% -> 95.1%`), and non-commutative `(2a + b) mod 17` (`289` ordered orbits: `36.2%` at `50.2%` -> `92.3%` at `65.1%` -> `98.6%` at `85.1%`); after validating localized tempered SGLD against exact Watanabe RLCTs (`ax + b`: `1.037 ± 0.092` vs `1.00`; singular `abx` `(1,1)`: `0.616 ± 0.041` / `0.546 ± 0.014` vs `0.50`; `abx` `(0,0)`: `0.368 ± 0.056` vs `0.50`), `SLT-LLC-1` (`n = 3` seeds) showed $\hat{\lambda}(\theta_t)$ spikes at step-60 memorization (`27.60 -> 39.65`) and drops `4.80x` (`39.65 -> 8.27`) during grokking (`unseen: 0.0% -> 87.7%`, `Func-MDL: 153.0 -> 41.0 B`), while non-generalizing `50%`-orbit and `WD = 0` controls also reduce $\hat{\lambda}(\theta_t)$ (`22.95 -> 4.59`, `35.12 -> 12.14`) without functional MDL collapse (`161.3 B`, `114.7 B`), isolating $\hat{\lambda}$ as local parameter flatness and functional MDL as input-output rule compression. ([VERDICT QUOTIENT-COVERAGE-1-AND-SLT-LLC-1](RESULTS.md#L88211 "id:2026-12-07-verdict-quotient-coverage-1-and-slt"); [AMENDMENT PHASE-C-RECEIPT-AND-PROSE-RECONCILIATION-2A-2J-2026-12-07D](RESULTS.md#L88151 "id:2026-12-07-amendment-phase-c-receipt-and-prose").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Typed hash-consed `MathIR` DAGs (`PYIR`/`AXIR` CRC-32 bytecode, `_KIND_MATH_IR_DAG = 17`, C++23 `axiom_sym` `IV = 11` `69c6c0babf`) agree across `6` fail-closed execution contracts (`int64` overflow, `Fraction` poles, `axiom_sym` `CONDITIONAL_IDENTITY` / `NOT_EQUIVALENT`, `mpmath` arbitrary precision, `float64`, and `mpmath.iv` pole rejection), cut 4-output 2D radial representation to `15` ops / `122 B` standalone (`374 B` +prim, `3.46e-16` OOD RMSE, `3.35e-16` $SO(2)$ non-invariance vs `257 B` trees and `468 B` / `0.423` OOD neural trunk), and recover `8 / 8` ground-truth laws (`Arm A`, `0.0` OOD RMSE) and `6 / 8` neural-teacher laws (`Arm B`, queried strictly from a 32-unit `tanh` MLP, `0.0` OOD RMSE plus `83.4x`/`57.9x` OOD cuts on the remaining `2`, `0 B` false gain on random noise, and explicit $N=16..128$ Chebyshev vanishing-polynomial framing crossover), while `FUNCTIONAL-MDL-3` separates conditional $L(Y_\Delta \mid X)$ (`1,389 -> 92 B`, `15.1x`), joint $L(X_\Delta, Y_\Delta)$ (`1,659 -> 390 B`), standalone $L(f)$ (`1,298 -> 58 B` / `45 B` Legendre), and exact $\theta_{\text{orig}}$ storage (`1,269 B` `zlib-9`). ([VERDICT EXECUTABLE-MATH-IR-0-DISCOVERY-0-AND-FMDL-3](RESULTS.md#L88224 "id:2026-12-07-verdict-executable-math-ir-0-discovery").)
- [REPLICATED] [REGIME-SCOPED: toy weight-space subjects]
  Compositional `MathIR` DAGs represent $x^{2^L}$ ($L=1..4$) in $L$ `MUL` ops (`43..58 B` vs $2^L-1$ tree ops), 2-layer $k=2$ hidden bottlenecks recover $u=r^2$ up to $GL_2$ gauge (`R^2 = 0.816 ± 0.130` vs `0.110` control), a 7-parameter `{ADD, SUB, MUL, ID}` gate selects `MUL` on `8 / 8` seeds and extrapolates $x_0 x_1$ to $3\times$ OOD $[-4.5, 4.5]^2$ at `2.69e-7` RMSE vs `4.351` for a 65-param `tanh` MLP (`1.62e7x` lower), and `LEARNING-BASINS-0` (`n = 16` seeds + `41 x 41` `H = 2` phase portrait) locates small-birth compositional lottery failures on an exact $S_2$ neuron-permutation saddle separatrix (`0 / 41 = 0.0%` diagonal success at `MSE = 0.3535`, $\lambda_{\min} = -0.00432 < 0$, trapping `87.5%` of `H = 2` and `56.2%` of `H = 4` seeds at $\sigma_{\text{init}} = 0.15$ while `H >= 8`, $\sigma_{\text{init}} = 0.85..1.25$, or `L-BFGS` hit `100%` success and `FP64 == FP32 << masterless BF16`). ([VERDICT COMPOSITIONAL-0-LEARN-RETAIN-EXECUTE-1-AND-BASINS-0](RESULTS.md#L88241 "id:2026-12-07-verdict-compositional-0-learn-retain-execute"); extends [VERDICT FCC-REG-0-AND-FUNCTIONAL-MDL-2](RESULTS.md#L88081 "id:2026-12-07-verdict-fcc-reg-0-and-functional").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Read-only `QWEN38-BILINEAR-QK-0` across all `24` Layer-23 query heads (`4` KV groups, `+1.0`-shifted `q_norm`/`k_norm`, `32` NeoX Partial-RoPE planes) showed the full `256`-d joint bilinear operator $\frac{1}{16}W_Q^\top D_q R_\Delta D_k W_K$ and `RMSNorm`-coupled attention scores remain genuinely high-rank (`k_95 = 190.2` vs `224.0` Gaussian, rank-`64` softmax KL `0.999` nats), yet evaluating the $O(5120)$-basis-invariant $2 \times 2$ plane cross-gram $(D_{q,r}W_{Q,h,r})(D_{k,r}W_{K,g,r})^\top$ drops Wirtinger `anti_mass` from `0.4985` (single-matrix `0.500`) to `0.2876` unweighted and `0.1349` energy-weighted (`86.5%` complex-linear phase locking; `0.0898` on unrotated pairs, `1.54x` intra-GQA Grassmann sharing; lossless `BF16` codec gate stays CLOSED); in parallel, `MULTILAYER-CERT-TAYLOR-0` combined Stage-1 hash-consed Exact-DAG + odd-parity cancellation (`0.000000` in `0` boxes on identical and gauge-twin 3L MLPs) with Stage-2 outward-rounded `mpmath.iv` 2nd-order quadratic Taylor models, tightening high-weight 2D cancellation looseness from `32.68x` (`1.180x` 1st-order Exact-DAG) to `1.00001x` (`0.152267` vs `0.152265`), radial peak reduction to `1.00000x` (`47` boxes), and cross-family `Trained 2D Tanh MLP` vs discovered `MathIR` bounds `11.56x` (`2.665x` vs `30.80x`). ([VERDICT QWEN38-BILINEAR-QK-0-AND-CERT-TAYLOR-0](RESULTS.md#L88255 "id:2026-12-07-verdict-qwen38-bilinear-qk-0-and"); extends [VERDICT DIMPREC-3-AND-MULTILAYER-CERT-2D-0](RESULTS.md#L88122 "id:2026-12-07-verdict-dimprec-3-and-multilayer-cert") and [VERDICT COMPLEX-REPRESENTATION-0-AND-DECODE](RESULTS.md#L88135 "id:2026-12-07-verdict-complex-representation-0-and-decode").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Closed-form / FFT / matrix-free structured operator calculus (`18–32 B` `MathIR` operator rules vs `524,288–1,065,024 B` dense matrices; `1,048,576 -> 4,096 B` Horner workspace) accelerated degree-`48` polynomial application $u = p(T)x$ by `90.0x–322.4x` at $n = 256$ (`<= 2.22e-15` max abs diff; `322.4x` on $J_{256}$, `271.0x` on $C_{256}$, `145.4x` on $M_u$, `97.9x` on $R(\theta)^k = R(k\theta)$ with `0.0` `FP64` and `6.91e-9` `FP32` 50-dps error, `90.0x` on $\operatorname{Circ}(a)$, `41.6x` sparse Horner on $S_{258}$; scaling to `5,156.1x` / `1,379.8x` at $n = 1024, m = 32$) while 3-term Chebyshev Clenshaw recurrence on Runge $1/(1+9u^2)$ held Gram $\kappa_2 \le 9.76$ (`8`-bit RMSE `0.00162` vs monomial Vandermonde $\kappa_2 = 4.94\times 10^{17}$ / `8`-bit `253.44`, and `n = 2304` raw $S^{i+3j} e_0 = s^i (\varepsilon\tau)^j g_{ij}$ underflowing IEEE `float64` $\|S^m e_0\|_2^2$ at $m = 251$ and vector entries at $m = 502 \ll 2304$); deconfounding finite coupled-block nilpotent Krylov subspaces (`arXiv:2612.05491v1`, `hexagon:2612.00240v1`) across `7` arms (`n = 324 = 18x18`, `5` paired 50% masks) proved unit upper-triangularity of $G$ makes $\mathcal{K}_m(S, e_0) \equiv \mathcal{K}_m(J_n, e_0) \equiv \operatorname{span}_{\mathbb{R}}\{e_0, \dots, e_m\}$ bit-identical to direct low-pass 2D DCT (`0.0280` missing-pixel RMSE at `rank = 64/324 = 19.8%`, `0.0%` from ISP perturbation $\varepsilon R$), proved complex Gaussian seeds fail until `100%` rank (`0.5048` / `0.5101` at `96.3%` rank $\to$ `0.0445` at `324/324`) via Kac unit-disk root inversion in $\mathbb{C}[z]/(z^n)$ (`Arm 6` outer seed $\tilde{x}_k = 0.5^k$ restores `0.0303` at `rank = 64`, `Arm 7` inner seed $1-2z$ loses `float64` cyclicity at `rank = 323/324` with missing RMSE `0.4680`, and $\ker(S^{10})\setminus\ker(S^9)$ halts at `rank = 10`), verified exact $\mathbb{Q}/\mathbb{Q}[i]$ blocks + `5 / 5` Lean 4 (`v4.33.0-rc2`, `0` `sorry`) theorems (including impossibility of real Lemma 3.1 multipliers for $d \ge 3$), and qualified `11` full `(T, x, c)` byte-budgeted arms (`ClaudeBlock` `76 B` seeded / `2,136 B` raw complex `x` failing at `0.43–1.36` vs `Shift+e_0/0.5^k 1D DCT` `62–66 B` `7.5e-4..9.6e-4`, `Fourier 50 B` `7.53e-6`, `Legendre 49 B` `1.67e-5`, `Padé [4/4] WPAD 36 B` `4.40e-6` on Runge, `Spline 60 B` `2.41e-4` on kinks, and `Executable MathIR DAG` `67–143 B` exact `0.0` across `5 / 5` structured targets). ([VERDICT KRYLOV-REPRESENTATION-0-AND-STRUCTURED-OPERATOR-COST-0](RESULTS.md#L88287 "id:2026-12-07-verdict-krylov-representation-0-and-structured"); extends [VERDICT EXECUTABLE-MATH-IR-0-DISCOVERY-0-AND-FMDL-3](RESULTS.md#L88224 "id:2026-12-07-verdict-executable-math-ir-0-discovery") and [VERDICT DIMPREC-3-AND-MULTILAYER-CERT-2D-0](RESULTS.md#L88122 "id:2026-12-07-verdict-dimprec-3-and-multilayer-cert").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase D & Krylov source-vs-receipt reconciliation hardened the 5-op (`{ADD, SUB, MUL, PROJ0, PROJ1}`, `7`-param) arithmetic selector to real `MathIRProgram` (`PYIR`/`WCRD` `50 B`) execution (`0.0` `float64` OOD RMSE, `8 / 8` `axiom_sym` `EXACT_IDENTITY` on $x_0 x_1$ vs `3.05e-7` legacy `float32`-tensor rounding) with **`100%` (`8 / 8` seeds $\times$ `4 / 4` targets) out-of-grammar abstention** via two-part `WMDL` + residual gating (`8 / 8` fail-closed abstention on under-converged `ADD`), separated `LEARNING-BASINS-0`'s `0.432829` constant training-mean predictor from `0.353514` (`37 / 41` single-`tanh` half-well fits + `4 / 41` constant cells on the $S_2$ diagonal), distinguished smooth codimension-2 Morse-Bott `(1, 1, 1, -1)` ($\operatorname{rank}(J) = 2, \lambda_{\text{loc}} = 1.00$, `53.38 : 1` transverse conditioning) from higher-order `tanh` singularity `(0, 0, 1, -1)` ($\operatorname{rank}(J) = 1$, exact Watanabe blowup $\lambda = 2/3$), proved `Arm 7` ($1 - 2z$, $n = 324$) `323 / 324` rank stop was an Arnoldi `tol = 1e-12` threshold artifact (`2.534e-98` step-323 residual; `tol <= 1e-120` or `0.0` recovers `324 / 324` rank at `8.93e-18` `e_0` error in pure `float64`, vs true `float64` subnormal underflow $2^{-1099} == 0.0$ at $n = 1100 > 1074$), and machine-checked **`9 / 9` end-to-end Lean 4 (`v4.33.0-rc2`, `4.57 s`, `0` `sorry`, `0` `native_decide`) rational & transcendental Taylor-model certificates** across `8` specs (including pole-straddle rejection on $[\frac{1}{2}, \frac{3}{2}]$ and `20.57x` tighter $|\tanh(x/2) - x/2| \le \frac{7}{576}$ enclosure). ([VERDICT PHASE-E-RECONCILIATION-0-AND-LEAN-TAYLOR-0](RESULTS.md#L88363 "id:2026-12-08-verdict-phase-e-reconciliation-0-and"); [AMENDMENT PHASE-D-AND-KRYLOV-RECONCILIATION-2026-12-08](RESULTS.md#L88348 "id:2026-12-08-amendment-phase-d-and-krylov-reconciliation").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  `FINITE-INFORMATION-LEARNING-0` (`10` fixtures + `2` ambiguity controls, `n = 3` shared-prefix seeds) separated the exact algebraic identifiability threshold ($d + 1 = 5$ rational samples for degree-4 polynomials; $N = 6$ for `97 B` order-2 recurrence `F7`, while clustered sampling on $[-0.10, 0.10]$ inflates degree-8 Vandermonde $\kappa_2$ to `3.30e11` vs `790.3` Chebyshev and narrow $[-0.15, 0.15]$ windows leave $\cos(2x)$, Padé `[2/2]`, and Taylor-4 within `1.50e-6` vs `1.30–4.27` wide OOD) from the discontinuous two-part `WMDL` payback threshold **$N_{\text{MDL}} = 64$** (`0 B` abstention at $N \le 32 \to 59\text{--}86\text{ B}$ `WCRD` `100%` exact `axiom_sym` recovery at $N \ge 64$; fixed-$N = 8$ `10x` optimization dead at `0.191–37.35` OOD; `SplitMix64` PRNG and i.i.d. Gaussian `0 B` null through $N = 1024$; zero-leakage active disagreement halving $N_{\text{disc}}$ `128 -> 64` vs clustered on `F1, F4` and reaching `66.7%` exact on noisy `F10` at $N = 256$ while lagging passive Chebyshev at $N = 128$); in parallel, `STRUCTURAL-GROKKING-0` (`15` checkpoints `0..7500`, `n = 3` seeds) showed registered `T1` (`80%` $\mathbb{Z}_{17}^2/S_2$ orbits) reached `0.7305` (`0 / 3` grok bar) while `T1b` (`85%` orbits) fired **`3 / 3` delayed-grokking seeds** (`t_certify_output = 20` on memorized grid before generalization, `t_memorize <= 40`, hidden Fourier probe $R^2: 0.061 \to 0.291$ at step `80` at `0.0%` unseen acc, top-3 DFT exclusion collapsing `0.9238 -> 0.1069`, matched-exposure orbit scaling `0.010 -> 0.462 -> 0.890`, continuous `T4..T6` `MathIR` emergence at steps `300, 800, 2000`, and `100%` round-trip `IntArithEncoder` prequential blocks inflating `[18 -> 36 -> 40 -> 43] B` during memorization before collapsing to `[20, 8, 4] B`, plus `43 / 40 / 38 B` on retained `MicroLM` crystals). ([VERDICT FINITE-INFORMATION-LEARNING-0-AND-STRUCTURAL-GROKKING-0](RESULTS.md#L88376 "id:2026-12-08-verdict-finite-information-learning-0-and"); extends [VERDICT QUOTIENT-COVERAGE-1-AND-SLT-LLC-1](RESULTS.md#L88211 "id:2026-12-07-verdict-quotient-coverage-1-and-slt") and [VERDICT EXECUTABLE-MATH-IR-0-DISCOVERY-0-AND-FMDL-3](RESULTS.md#L88224 "id:2026-12-07-verdict-executable-math-ir-0-discovery").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Shifted-resolvent Rational Krylov $q(A)^{-1}\mathcal{K}_m(A, b)$ (`WRKR` CRC-32 container, `84–184 B` amortized / `396–496 B` unamortized, exact $\mathbb{Q}$ resolvent identity & 4-sample Prony pole recovery verified alongside $O(n)$ internal similarity non-uniqueness) outperformed polynomial Lanczos and 3-term Chebyshev by **`1,170x` to `2.5e10x`** at $m = 16$ on stiff $e^{-0.02 A}b$ and fractional $A^{-1/2}b$ across $n = 256$ SPD and nonnormal operators (while direct $O(n)$ Thomas / banded $LDL^\top$ / $O(n\log n)$ 2D-DST won single-query $(A + 2.5 I)^{-1}b$), with shared $m = 10$ resolvent bases crossing per-query $m = 24$ Lanczos wall time at **`Q*_wall = 8`** (`21.6x` faster, `614x` lower error at $Q = 128$) and dense output bytes at **`Q*_bytes = 16`** (`Q* = 1` for `444 B` on-demand `WRKR`); across `24` frozen held-out expression tasks (`MATH-IR-DISCOVERY-GENERALIZATION-1`), modular 2-atom DAG composition more than doubled direct exact recovery over monolithic search (**`14 / 24` vs `6 / 24` `EXACT_TARGET_IDENTITY`**, `5 / 24` `CORRECT_ABSTENTION`), while neural-teacher scaffolding (`5 / 24` exact, `5 / 24` approx) hurt clean 2D exact recovery yet cut moderate-noise `G17` ($\sigma = 0.04$) OOD RMSE **`215x`** (`0.3733 -> 0.00174`); and across the `10`-class `REPRESENTATION-PORTFOLIO-0` registry (`16–312 B` explicit unamortized decoder costs), deterministic `Arm D` and label-free observation-feature `Arm E` (`5 / 6` native structured matches) achieved `2 / 2` `WABS` abstention on noise/chaos and shifted optimal Runge choice from `Rational_Pade_WPAD` (`32 / 166 B`) to `MathIR_DAG_WCRD` (`65 / 317 B`) when requiring `exact_symbolic` verification. ([VERDICT RATIONAL-KRYLOV-0-DISCOVERY-GEN-1-AND-PORTFOLIO-0](RESULTS.md#L88387 "id:2026-12-08-verdict-rational-krylov-0-discovery-gen"); extends [VERDICT KRYLOV-REPRESENTATION-0-AND-STRUCTURED-OPERATOR-COST-0](RESULTS.md#L88287 "id:2026-12-07-verdict-krylov-representation-0-and-structured") and [VERDICT EXECUTABLE-MATH-IR-0-DISCOVERY-0-AND-FMDL-3](RESULTS.md#L88224 "id:2026-12-07-verdict-executable-math-ir-0-discovery").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Empirical phase-space divergence + symplectic-curl screening (`MATH-IR-PHYSICS-DISTILL-1`) rejected `2 / 2` dissipative controls (`D5` damped oscillator, `D6` Van der Pol: `0 B`, where forced `HNN` suffered `1.92–1.93` $T = 100$ trajectory error) while recovering **`4 / 4` exact `axiom_sym` scalar Hamiltonians** (`74–202 B` `WCRD` vs `2,394–2,720 B` MLPs/HNNs, `0.0` OOD VF & $T = 100$ symplectic midpoint trajectory RMSE, **`5.0e-10` to `1.40e-4` energy drift** vs `0.396–2,492.9` VF-MLP and `0.028–14.56` `HNN`); across `8` controlled symbolic sources (`LANGUAGE-COMPRESSION-BRIDGE-0`, `100%` lossless `IntArithEncoder` round-trip), compact executable grammars/stack automata (`14–32 B`) hit `1 B` unseen-512 stream on periodic/modular/FSM sources (`Tiny_MicroLM` `5 B` winning out-of-grammar Thue-Morse `S4`), `80 B` (`KL = 0.0`) on `S5` Dyck-2 stack (`80.0 B` floor vs `103 B` `PPM-3`), and `49 B` (`KL -> 0.0024`) on `S7` mixed grammar + random terminals (`48.0 B` irreducible floor); and read-only `QWEN38-BILINEAR-ATLAS-1` across all `16` Full-Attention layers (`L3..L63`, `12,288` RoPE planes) of `WHOLE-0T` Arm `C` + vendor `BF16` `L23`/`mtp.0` (`0.0001` Arm C diff, `BF16` complex codec permanently CLOSED) measured **`75.35%` pooled energy-weighted `QK` RoPE complex-linear share** (`12.35%` skew-rotational $J_2$, only `27.99%` SPD, rising from `L3` `52.87%` to `L23` `86.50%`) vs **`0.28%` skew on unrotated `QK` (`44x` lower, `77.32%` SPD) and `0.18%`/`0.19%` skew on `OV` (`69x` lower)**, uncovered a fast-to-slow RoPE band transition (`33.6% -> 1.68%` skew, `4.4% -> 65.9%` SPD), and localized `L23` alignment to GQA-paired `W_Q, W_K` row directions (`82.10%` unit-norm, `83.26%` gain-ablated vs `54.68%` GQA-shuffled and `47.99%` left-$O(64)$ null). ([VERDICT PHYSICS-DISTILL-1-LANG-BRIDGE-0-AND-QWEN38-ATLAS-1](RESULTS.md#L88401 "id:2026-12-08-verdict-physics-distill-1-lang-bridge"); extends [VERDICT QWEN38-BILINEAR-QK-0-AND-CERT-TAYLOR-0](RESULTS.md#L88255 "id:2026-12-07-verdict-qwen38-bilinear-qk-0-and").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase E reconciliation (`AMENDMENT PHASE-E-RECONCILIATION-2026-12-09`, `0` flipped verdicts, historical `logs/research_2026_12_08/*.json` untouched) proved $N_{\text{alg}} < N_{\text{MDL}}$ is non-universal (`51 B` `2*x0` beats null `WMDL` at **$N_{\text{MDL}} = 16 < N_{\text{alg}}(\mathcal{P}_{20}) = 21$**), pinned fine-grid crossovers at $N = 40$ (`F5`) and $N = 52$ (`F1`) with `WABS` (`12 / 28 B`) strictly separated from `0 B`, showed under a single `CachedNoisyObservationOracle` ($\sigma = 0.01$ on `F10`) that active disagreement lags Chebyshev at $Q = 128$ (`0.0212` vs `0.00144`) before winning at $Q = 256$ (`0.000455` vs `0.01023`) while genuine 2D active disagreement beats `Symmetry_Paired_SO2_2D` `2.73x` (`0.0556` vs `0.1520` on a 25-center rational/RBF probe), verified `100%` (`16/16` + `512`-tok Thue-Morse) independent decoder-side causal probability regeneration (`0` shared CDFs; `4/16` finite sequences realizing $\hat{H}_N < H(P) = 1.50$ while exact $\operatorname{KL} = 0.03819$ bits/tok), matched `SINDy` (`26–36 B`) and blind `MathIR` (`113–124 B`) against dictionary Hamiltonians (`74–85 B`) under both `RK4` and symplectic midpoint ($T = 100$), and machine-checked **`8 / 8` AST-compiled Lean 4 (`v4.33.0-rc2`, `2.86 s`, `0` `sorry`, `0` `native_decide`) Hamiltonian, quartic midpoint non-conservation ($\Delta H = 2 \ne 0$) + $|\Delta H| \le \frac{1}{4000}$ drift, dissipative `D5` impossibility, and discrete Grönwall theorems** alongside the living `docs/MATHEMATICAL-FOUNDATION-LEDGER.md` (Foundations A–F). ([VERDICT PHASE-F-RECONCILIATION-0-FOUNDATIONS-0-AND-LEAN-HAMILTONIAN-0](RESULTS.md#L88488 "id:2026-12-09-verdict-phase-f-reconciliation-0-foundations"); [AMENDMENT PHASE-E-RECONCILIATION-2026-12-09](RESULTS.md#L88475 "id:2026-12-09-amendment-phase-e-reconciliation-2026-12").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Cold fresh-subprocess `WMRK` deserialization (`0` shared memory/closures; `Q = 1`: `404 B` unamortized / `92 B` amortized at `3.38e-4` err; `Q = 16`: `854 B` unamortized / `542 B` amortized at `3.88e-4` e2e err, `3.39e-5` quant diff, `5.11e-13` solve residual; `64x` `C @ V` sensor compression `176 B` vs `11,264 B`) beat **matched Shared Polynomial Krylov (`WMQK`, $m = 10$)** by **`110x`–`4.6e5x`** on stiff multi-query `F1, F3, F5` (`0.00018–0.00793` vs `0.094–1.000`, where `WMQK` is faster in raw $m = 10$ warm $\mu\text{s}$ yet requires $m = 72..192$ at `5.7x–22.4x` slower wall time for `<= 1e-3`, vs $m = 16$ on mild `F4` $\kappa \approx 103$); exact `Fraction` Hankel $H = \mathcal{O}\mathcal{K}$ proofs + `6`-interface Ho–Kalman/Matrix-Pencil probing showed `10.7x` longer passive scalar streams ($N = 24 \to 256$) stay trapped at `rank = 2` (`3` dark modes permanently hidden) while active 2-in/2-out MIMO (`52` reads) recovers all `5 / 5` physical poles (`0.0` transfer err, $\|A_{\text{hat}} - A_{\text{phys}}\|_F = 1.881$ $GL_5$ gauge; balanced truncation strictly obeying $2\sum_{i>r}\sigma_i$); and 2-mode Mori–Zwanzig rational resolvent closure (`state = 4`, `80 B`, **`0 B` history buffer**) cut slow-bath `MZ2` rollout RMSE **`33.3x`** (`0.0140` vs `0.4658` memoryless and `0.2154` 20-lag FIR `320 B` buffer, while honoring `0.0` zero-memory `MZ3` and `0.4001` hidden-$z_0$ `MZ4` controls). ([VERDICT RATIONAL-KRYLOV-SHARED-1-HANKEL-0-AND-PROJECTION-MEMORY-0](RESULTS.md#L88497 "id:2026-12-09-verdict-rational-krylov-shared-1-hankel"); extends [VERDICT RATIONAL-KRYLOV-0-DISCOVERY-GEN-1-AND-PORTFOLIO-0](RESULTS.md#L88387 "id:2026-12-08-verdict-rational-krylov-0-discovery-gen").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Across 4 multi-regime dynamical systems (`logistic` 4-regime, `simple pendulum`, `double pendulum` with $\Delta t$-halving, and `Lorenz-63` QR spectrum sum `-13.6666` vs `-13.6667`) and `5` arithmetic precisions (`bf16`..`mpmath-30` vs `mpmath-120`), chaotic prediction horizon scaled at **`1.0366` steps/bit** on $r = 4.0$ (theory `1.0000`) and **`1.4786` steps/bit** on $r = 3.9$ (theory `1.4003`) while firing **all 3 Foundation D breakdown regimes** (learned `Tanh` MLP `0.0052` 1-step floor freezing `fp16 == fp32 == fp64` at `3.25` steps = `0.0` gain; $\varepsilon = 1.05$ attractor saturation; $x_0 = 0.5$ critical folding); domain-excited governing-law complexity stayed strictly invariant at **`60 B` `WCRD`** (`0.0` OOD RMSE) across $r = 2.8 \to 4.0$ (`17 -> 211 B` itinerary `zlib`), whereas from a **single post-transient orbit** regular $r = 2.8, 3.5$ abstained (`1, 4` sites) while chaotic $r = 3.9, 4.0$ ergodically self-excited `96 / 96` sites to recover the exact `60 B` law; and while closed 3D Koopman observables (`52 B`) hit `0.0` 20-step error on a quadratic-manifold ODE, chaotic $r = 4.0$ broke all finite EDMD dictionaries (`0.303–0.680` RMSE, `poly_deg8` $\rho = 1.1356$) and expanded degree-$2^k$ polynomials blew up `float64` Horner evaluation at $k \ge 5$ (`3.90e5` -> `>= 1e30` RMSE at `deg = 256`, `645`-bit coeffs) whereas iterated $O(k)$ `MathIR` composition DAGs (`60 -> 165 B`) held **`0.0` `float64` RMSE**. ([VERDICT CHAOS-PRECISION-HORIZON-0-AND-KOOPMAN-0](RESULTS.md#L88510 "id:2026-12-09-verdict-chaos-precision-horizon-0-and").)
- [REPLICATED] [REGIME-SCOPED: house crystals]
  On `(a + b) mod 17`, step-`0` direct $\mathbb{F}_{17}$ degree-2 polynomial solving hit **`1.0000` unseen-orbit accuracy across `50%..90%` orbits**, strict orbit-disjoint random-orthogonal (`128 -> 16`) ridge probing removed legacy full-grid $R^2$ inflation (`-0.107..-0.042` vs `+0.214..+0.264` at step `250`), exact **L2-energy-matched** non-top-3 DFT ablations (`0.6503` / `0.7600` vs `0.1244` / `0.1694` top-3 exclusion and `0.0314` / `0.0962` random-$O(17)$) proved frequency-specific causal necessity, and frozen prospective unseen-seed prediction (`15` trajectories: `6` grokked, `9` right-censored) caught **`6 / 6` grokkers (`100%` TPR, `2,783`-step lead, `60.0%` acc vs `26.7%` `train_loss`) yet suffered `6 / 9` (`66.7%`) false alarms** on borderline `75%–85%` right-censored runs that built partial circulant Hankel structure (`0.773–0.878`) without crossing `0.85` by step `7500` (replicated at `step_150_early` `max_acc = 0.095 < 0.20`); in parallel, a 6-checkpoint `L=8, d=64` `MicroLM` JVP Jacobian atlas showed `Grav2_Contract` damps 8-layer amplification `3.7x` (`5.85x` vs `21.75x`), high output entropy (`5.09` bits on `W_0`) coexists with non-chaotic `1.31x` 8-layer stretch, and `W = 12` greedy rollouts enter exact finite-state limit cycles (`periods 1, 12, 20, 29`). ([VERDICT STRUCTURAL-GROKKING-PREDICT-1-AND-DYNAMICAL-ATLAS-0](RESULTS.md#L88522 "id:2026-12-09-verdict-structural-grokking-predict-1-and"); extends [VERDICT FINITE-INFORMATION-LEARNING-0-AND-STRUCTURAL-GROKKING-0](RESULTS.md#L88376 "id:2026-12-08-verdict-finite-information-learning-0-and").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Across `6` exact Bayesian HMM/OOM fixtures, multi-resolution box-covering separated `0D` (`0.00`), `1D` (`1.00`), **`Mess3` fractal belief simplex (`1.4018`, CI `[1.386, 1.397]`, $R^2 = 0.99988$ coexisting with exact linear sequence-Hankel rank `3`!)**, and `2D` (`1.865`), verified dimension-free $O(N^{-1/2})$ empirical Hankel concentration ($\sqrt{N}\|\widehat{H}_N - H\|_2 \in [1.96, 2.26]$), and showed `Tiny_MicroLM` (`40,960` online `Mess3` tokens) encodes beliefs linearly ($R^2 = 0.8867$, directional belief-patch KL `0.0470 -> 0.0397` vs `0.0501` random) while retaining `41.5%` multi-token self-attention history bypass; across an extended `19`-entry multi-domain registry (`12` held-out tasks), **Pre-Fit Top-1 Learned Routing (`Arm E_pre_K1`)** matched **`12 / 12` native families** under supplied modality metadata (`9.78x` / `7.02x` ratios reclassified 2026-12-10 as mixed component/counterfactual estimates and superseded by `3.42x–4.06x` measured end-to-end selective dispatch with `0` unused-fitter calls) and avoided `HT05` in-domain Legendre OOD blowup (`0.0695` vs `4.2508`); and `100%`-independently-decoded discrete generator discovery separated compact existence from search accessibility on `G4_LFSR_Deg11` (**`36 B` Berlekamp–Massey vs `57 B` brute-search fallback**) while mapping the 7-threshold $(N, \sigma, C_{\text{dep}})$ phase grid ($N_{\text{alg}} = 5$, $N_{\text{MDL,amort}} = 48$, $N_{\text{MDL,unamort}} = 256$). ([VERDICT BELIEF-GEOMETRY-0-PORTFOLIO-LEARNED-1-AND-MDL-FRONTIER-1](RESULTS.md#L88533 "id:2026-12-09-verdict-belief-geometry-0-portfolio-learned"); [AMENDMENT PHASE-F-RECONCILIATION-2026-12-10](RESULTS.md#L88601 "id:2026-12-10-amendment-phase-f-reconciliation-2026-12"); extends [VERDICT RATIONAL-KRYLOV-0-DISCOVERY-GEN-1-AND-PORTFOLIO-0](RESULTS.md#L88387 "id:2026-12-08-verdict-rational-krylov-0-discovery-gen") and [VERDICT PHYSICS-DISTILL-1-LANG-BRIDGE-0-AND-QWEN38-ATLAS-1](RESULTS.md#L88401 "id:2026-12-08-verdict-physics-distill-1-lang-bridge").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase F reconciliation (`logs/research_2026_12_09/*.json` untouched) reclassified Phase F's `9.78x`/`7.02x` routing figures as mixed measured-component/counterfactual estimates (`12/12` family match under supplied metadata preserved), decomposed cold-subprocess $Q = 16$ latency (`127.6 ms` spawn, `471.8 ms` import, `23.3 ms` `WMRK` regen, `83.0 us` `WOBS`, `9.0 us` dense materialization; `312 B`/`132 B` scoped as within-runtime decoder allowances) and frozen-domain `[0.001, 0.25]` equal-error scaling (`m = 96` `WMQK` `INFEASIBLE_UNDER_CONTRACT` at `err = 0.0643`; equal-error `m = 128` `WMQK` `33,998 B` / `132.7 ms` vs shared rational `m = 11` `WMRK` **`4,214 B` (`8.07x` smaller) / `3.37 ms` (`39.4x` faster)** and 4-sensor `WOBS` **`1,362 B` (`25.0x` smaller)** at $Q = 128$), proved over exact `Fraction` that period-4 ($r = 3.5$) logistic's `4 >= N_alg(P_2) = 3` orbit points uniquely recover `(0, 7/2, -7/2)` with `0` algebraic error (showing Phase F's `0 B` `WABS` was `WMDL` header overhead), benchmarked step-250 binary grokking (`PPV = 50.0%`, `Spec = 33.3%`, `Acc = 60.0%`) against the `60.0%` `Always_No_Event` tie, derived exact multinomial replacement thinning $\mathbb{E}[N_{\text{boot}}(g)] = \sum(1-(1-c_b/N)^N)$ (`36.8%` singleton loss explaining the `-0.0068..-0.0103` `Mess3` bootstrap shift, resolved via 16-block contiguous jackknife `1.4076 -> 1.4242` across $N = 4\text{k}..64\text{k}$), certified balanced-truncation $H_\infty$ via bilinear Tustin + Hamiltonian bisection, formalized **Foundations G–K**, and compiled transcendental pendulum $H_3(q,p) = \frac{1}{2}p^2 + 1 - \cos q$ directly to **`8 / 8` Lean 4 (`v4.33.0-rc2`, `14.24 s`, `0` `sorry`, `0` `native_decide`) theorems** ($\varepsilon$-$\delta$ `HasRealDerivAt`, continuous conservation, $\det(DM) = 1$, rational-step witness $\Delta H_3 = 2\sin(1)(\sin(1)-1) \ne 0$, exact residual $\sin\bar{q}(2\sin(h\bar{p}/2)-h\bar{p})$, and $|\Delta H_3| \le \frac{20003}{480000000} \le \frac{403}{9600000}$) alongside `17 / 17` re-verified Hamiltonian & Taylor theorems (**`25 / 25` total**). ([VERDICT PHASE-G-RECONCILIATION-0-FOUNDATIONS-GK-AND-LEAN-TRANSCENDENTAL-1](RESULTS.md#L88610 "id:2026-12-10-verdict-phase-g-reconciliation-0-foundations"); [AMENDMENT PHASE-F-RECONCILIATION-2026-12-10](RESULTS.md#L88601 "id:2026-12-10-amendment-phase-f-reconciliation-2026-12").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Exact nested Hilbert $L^2$ (`Pythagoras residual <= 3.74e-13` across `7` 4D Linear-Gaussian SSM interfaces at $L \in \{1, 5\}$ + dyadic-quadrature uncertain-IC chaotic $r = 4.0$ `4.45e4x` precision expansion) and exact discrete prefix-distribution log-loss (`identity residual <= 1.11e-15`, `0` empirical entropy bias across `Mess3`, `Even Process`, `HMM4` 4->2 lumpable, and `HMM5`) verified Foundations G & H: extra-sensor placement along the top eigenvector of **unresolved conditional predictive covariance** beat unconditional PCA (`1.9070` vs `1.9788` MSE, `1.090x` reduction; $L = 5$ alignment `cos = 0.6216`), infinite-Markov `Even Process` collapsed `143` histories (`6.877 bits`) to `3` belief states (`1.123 bits`, `1 B` at `2-bit`) at **`I(Y; H | S) = 0.0`** (whereas `k = 4` suffix truncation lost `0.0499 bits` at `3.355 bits` rate), zero-bin support mismatch diverged to `+Infinity` KL/log-loss, and **`HMM5` separated 1-step from multi-step predictive sufficiency**: $S = P(Y_{t+1} \mid H)$ achieved `I(Y_{t+1}; H | S) = 0.0` at $L = 1$ yet lost **`0.396716 bits` at $L = 2$**, where `10`-state `Exact_Predictive_Belief` (`2.892 < 5.400 bits`) held **`0.0`**. ([VERDICT HILBERT-PREDICTIVE-PROJECTION-0-AND-PREDICTIVE-RD-0](RESULTS.md#L88618 "id:2026-12-10-verdict-hilbert-predictive-projection-0-and"); extends [VERDICT BELIEF-GEOMETRY-0-PORTFOLIO-LEARNED-1-AND-MDL-FRONTIER-1](RESULTS.md#L88533 "id:2026-12-09-verdict-belief-geometry-0-portfolio-learned").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Across `16` held-out multi-domain workloads (`14` solvable + `2` unsolvable noise/`64 B`-cap traps) with self-decoding observable-only `WOBS` (`C @ V`, `2,888 B` peak workspace vs `25,544 B` `WMRK`), **all `7` selective dispatch arms recorded `unused_fitter_invocations == 0`** against genuine `Fit-All` (`211` calls, `206.95 ms`): `Always_Direct` solved `1/14`, `Fixed_Modality_Rule` `4/14`, `Always_Reduced` `9/14` (`0/2` abstentions), **`Bounded_Search_Fallback_Planner` (`25` calls) solved `12/14` + `2/2` clean `WABS` abstentions at `3.42x` measured end-to-end speedup (`60.51 ms`)**, **`Genuine_Learned_Top1/Top2` (`0` supplied metadata cheat flags, `2.34 ms` disjoint training charged) handled `10/14 + 2/2` at `3.88x`/`3.85x` speedup incl. training (`4.06x`/`4.02x` excl.)**, and immutable guarded warm caching hit **`4.58x`** (`5.64 -> 1.23 ms`); in parallel, precision-and-guard-aware mathematical rewrite search (`8` strategies $\times$ `10` fixtures, `100%` `P08` pole-straddle rejection) separated `EXACT_REAL` algebra from `float64` stability (`P01` $\sqrt{x+1}-\sqrt{x}$ `5.83e-3 -> 2.12e-16`; `P04` Citardauq `1.0 -> 1.77e-16`; `P05` $(x-1)^7$ `1.78e13 -> 0.0`; `P06` $F^{(5)}$ deg-32 Horner `7.44e7`/`272 B` vs 5-step DAG `2.29e-13`/`24 B`; `P09` $1-\cos x$ `1.0 -> 2.49e-16`), with **`Bounded_EqSat_FloatAware` solving `9 / 9` at tight `budget = 2`** (`Best_First_DetCost`/`Beam_Width2`/`IDDFS` `7/9`, `LearnedHeuristic` `6/9` vs `Flat`/`BFS` `5/9`). ([VERDICT ADAPTIVE-OPERATOR-RUNTIME-0-SEARCH-EVAL-0-AND-STABILITY-0](RESULTS.md#L88631 "id:2026-12-10-verdict-adaptive-operator-runtime-0-search"); extends [VERDICT RATIONAL-KRYLOV-SHARED-1-HANKEL-0-AND-PROJECTION-MEMORY-0](RESULTS.md#L88497 "id:2026-12-09-verdict-rational-krylov-shared-1-hankel").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Stationary linear rational Mori–Zwanzig closure (`80 B`, `6` floats) achieved `0.00299` OOD RMSE (`213x` below memoryless `0.6349`) in weak-nonlinear `R1` ($\beta = 0.005$) **yet collapsed under strong cubic bath stiffening + `2.4x` OOD amplitude shift (`R2`, $\beta = 2.2$: `Stationary_Rational = 2.0982`, `HiPPO_Linear = 2.5305`, `FIR = 2.5962` — all worse than memoryless `0.6393`!) where `Nonlinear_Auxiliary_Closure_ODE` (`156 B`) achieved `0.1056` (`19.87x` gain; `0.0817` vs `2.2885` in slow-bath `R3`; `0.0793` vs `1.2725` in noisy `R5`)**; matched-`r = 6` (`24 B`) online state projection established a **double dissociation** on `T3`, with `HiPPO_LegS` winning 48-step past reconstruction **`61.2x` (`0.0144` vs `0.8819`)** and `Hankel_Predictive` winning 16-step future prediction **`5.26x` (`0.00215` vs `0.01133`)**; IEEE `float64` Ulam–von Neumann conjugacy $\sin^2(2^k\arcsin\sqrt{x})$ lost ~1 bit/step alongside direct iteration (`0.421` err at $k = 53$, exact `0.0` dyadic turn collapse at $k \ge 56$ vs `mp120 <= 8.77e-104`, while blind chart discovery hit `5/5` incl. cubic abstention); and under a `48`-query shared `CachedNoisyObservationOracle` ($\sigma = 0.01$), non-chaotic pre-attractor transients ($r = 2.6$, `rank = 6`) identified degree-5 laws (`0.0` clean, `0.00762` noisy) while non-chaotic **`Chebyshev_Lobatto` ($\sigma_{\min} = 2.055$, `0.00324`) and `Active_Variance` ($\sigma_{\min} = 2.189$, `0.00315`) beat `Chaotic_Single_Orbit` ($\sigma_{\min} = 1.899$, `0.00447`)**. ([VERDICT MORI-ZWANZIG-NONLINEAR-1-HIPPO-0-CONJUGACY-0-AND-EXCITATION-0](RESULTS.md#L88646 "id:2026-12-10-verdict-mori-zwanzig-nonlinear-1-hippo"); extends [VERDICT CHAOS-PRECISION-HORIZON-0-AND-KOOPMAN-0](RESULTS.md#L88510 "id:2026-12-09-verdict-chaos-precision-horizon-0-and").)
- [NULL] [REGIME-SCOPED: house crystals]
  Across `24` held-out runs on additive `(a + b) mod 17` and unseen OOD quadratic `(a^2 + b^2) mod 17` (`8` additive calibration runs, `probe_step = 180`, `T_max = 2,400`), `STRUCTURAL-MATURITY-0` unmasked a critical dataset-regime confound: while the 8-feature internal structural maturity index (`NoCovPrior`) beat `Train_Loss_Alone` (`C-index = 0.5561` vs `0.2634` pooled; `0.6458` vs `0.2708` OOD quadratic) and `Weight_Norm_Alone` (`0.3756`), **it was strictly dominated across every metric by `Dataset_Orbit_Coverage_Prior_Alone` (`C-index = 0.7683` pooled, `0.90625` OOD quadratic, `Brier = 0.1627` vs `0.2899`) and collapsed to `C-index = 0.2020 < 0.50` within fixed transitional coverages ($c \in \{0.70, 0.80\}$)** — proving multi-coverage grokking predictability is driven primarily by symmetry-orbit coverage $c$ rather than seed-specific pre-grokking internal maturity, while `Step0_Direct_F17_Algebraic_Discovery` solved **`24 / 24 = 100.0%` at step `0`**. ([VERDICT STRUCTURAL-MATURITY-0-AND-QWEN38-JACOBIAN-PROBE-0](RESULTS.md#L88660 "id:2026-12-10-verdict-structural-maturity-0-and-qwen38"); extends [VERDICT STRUCTURAL-GROKKING-PREDICT-1-AND-DYNAMICAL-ATLAS-0](RESULTS.md#L88522 "id:2026-12-09-verdict-structural-grokking-predict-1-and").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Strictly read-only `QWEN38-JACOBIAN-PROBE-0` on retained `Qwen3.8-27B` `L22` Gated DeltaNet & `L23` Full-Attention (`capture_prefix0_in22.npy`, `WHOLE-0T` Arm `C` JVP cosine `0.9865`/`0.9780` vs vendor `BF16`, `FP64` vs `FP32` `1.000000`) uncovered near-unit isotropic residual gain (`0.983..1.015`) coexisting with **`31.00x` (`L22` $\sigma_1 = 6.647$) and `20.41x` (`L23` $\sigma_1 = 3.021$) top-singular anisotropy** (`L23` sigmoid output-gate lead direction `0.6158` = `3.87x` random) and **`5.56x` selective active-key memory erasure in `L22` DeltaNet recurrent state (`0.054412` vs exact $\prod_{t=0}^{13} g_t = 0.302581$ key-orthogonal retention)**. ([VERDICT STRUCTURAL-MATURITY-0-AND-QWEN38-JACOBIAN-PROBE-0](RESULTS.md#L88660 "id:2026-12-10-verdict-structural-maturity-0-and-qwen38"); extends [VERDICT PHYSICS-DISTILL-1-LANG-BRIDGE-0-AND-QWEN38-ATLAS-1](RESULTS.md#L88401 "id:2026-12-08-verdict-physics-distill-1-lang-bridge").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Formalized **Foundations L–O** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§14–17, `mpmath-80` residuals `<= 1.08e-78`) and extended `MathIRProgram` -> Lean 4 Fréchet compilation with guarded quotient-rule `OP_DIV` (`v != 0`) on double-pendulum $H_0(q, p) = \frac{p_1^2 - 2\cos(q_1-q_2)p_1 p_2 + 2p_2^2}{2(2-\cos^2(q_1-q_2))}$, machine-checking **`10 / 10` new Phase H Lean 4 (`v4.33.0-rc2`, `3.01 s`, `0` `sorry`, `0` `native_decide`, `[Classical.choice, Quot.sound, propext]` only) theorems** ($1 \le 2-\cos^2\Delta \le 2$, `HasRealDerivAt` partials & $\{H_0, p_1+p_2\} = 0$, $H(q, R P)/R^2 = H_0(q, P) + V(q)/R^2$, exact relative reduction $\frac{D}{2I}\dot{\Delta}^2 + \frac{J^2}{2I} = H_0$, $\Delta = 0$ separatrix rays $p_2 = 0 \lor p_2 = 4p_1$ disjoint off origin from $p_1 = p_2, 2p_2 = p_1$, forward spatial parity vs anti-symplectic time reversal, $P_{\pm}$ Koopman sector commutation & orthogonality, complex mass-matrix poles $2 - \cos^2(\alpha \pm i\beta) = 0$ at $\cosh\beta = \sqrt{2}$, holomorphic Schwarz conjugation $F_{\mathbb{C}}(\bar{z}) = \overline{F_{\mathbb{C}}(z)}$, and $O(h^2)$ complex-step remainder $-a_3 v^3 h^2$) alongside `25 / 25` re-verified transcendental, Hamiltonian, & Taylor theorems (**`35 / 35` total**). ([VERDICT PHASE-H-FOUNDATIONS-LO-AND-LEAN-DOUBLE-PENDULUM-0](RESULTS.md#L88710 "id:2026-12-10-verdict-phase-h-foundations-lo-and"); extends [VERDICT PHASE-G-RECONCILIATION-0-FOUNDATIONS-GK-AND-LEAN-TRANSCENDENTAL-1](RESULTS.md#L88610 "id:2026-12-10-verdict-phase-g-reconciliation-0-foundations").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  High-momentum double-pendulum rescaling ($p = R P, \tau = R t$) converged to $g = 0$ at exponent **`-2.00506`** at fixed $\tau = 2.5$ (while breaking down to $O(1)$ `2.42..55.23` at fixed physical $t = 8.0$ near the separatrix), 48-pt turning-point-regularized elliptic quadrature (`arXiv:2104.13211`) achieved **`398.5x–498.1x` speedup** over 4,000-step RK4 (`3.30e-13..4.70e-11` away from $E_{\text{sep}}$, `1.005e-8` near $E_{\text{sep}}$), and momentum-plane arms across `3` angle slices aligned to **`0.00°–0.04°` with the gravity-free separatrices** (`0°, 75.964°` at $\Delta_0 = 0$, FTLE/`\tau` `0.349`) rather than stationary-arm lines (`45°, 26.565°`, FTLE/`\tau` `0.023–0.079`) while thinning monotonically in **both** angular FWHM (`slope -1.7053`) and physical transverse width $R\Delta\phi$ (`slope -0.7053`) without universal chaos disappearance; 2D Lissajous–Chebyshev single-curve sampling (`N in {35, 70, 117}`) achieved `cond 2.12–2.23` vs `29.7–121.0` random (`1.85x–3.49x` lower RMSE); fixed-slice central inversion $p \mapsto -p$ was exact at $q_0 = (0,0)$ (`1.34e-12`, `1.417x` half-grid speedup) and decayed as **exact $O(g/R^2)$ (`0.6056 -> 0.0397 -> 0.00250` across $R = 2, 8, 32$)** at aligned $q_0 = (0.6, 0.6)$; and parity-split $P_+ \oplus P_-$ Koopman halved workspace (`6,272 -> 3,136 B`), cut odd Gram $\kappa_2$ **`262.1x`** (`2.59e6 -> 9,886.8`), eliminated cross-parity leakage (`1,828 -> 0.0`), and cut OOD even-observable RMSE **`4.18x`** (`0.0652 -> 0.0156`). ([VERDICT PENDULUM-MOMENTUM-0-LISSAJOUS-0-AND-SYMMETRY-KOOPMAN-0](RESULTS.md#L88723 "id:2026-12-10-verdict-pendulum-momentum-0-lissajous-0"); extends [VERDICT CHAOS-PRECISION-HORIZON-0-AND-KOOPMAN-0](RESULTS.md#L88510 "id:2026-12-09-verdict-chaos-precision-horizon-0-and").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Holomorphic ODE complexification preserved Schwarz conjugation (`0.0`) while analytic single-pendulum slices refuted both naive extremes — pure-imaginary $q = i y$ stayed **globally bounded** ($y_{\max} = 1.180287370$ vs exact $\operatorname{arcosh}(1 + v_0^2/2g) = 1.180287372$) whereas $q = \pi + i y$ suffered **certified finite-time real-$t$ elliptic blowup at $T_\star = 1.959828\text{ s}$ ($y = 10.0$ at $1.946352\text{ s}$) at conserved complex energy $1.21875 + 0i$**; cancellation-free complex-step $\operatorname{Im}\Phi_t(x + i h v)/h$ reached **`5.92e-16`** ($h = 10^{-10}$) vs `2.45e-7` real FD floor (`0.338` at $h = 10^{-15}$; `7.85e-17` holomorphic $\sum z^2$ vs `0.0651` non-holomorphic $\sum |z|^2$ `RMSNorm`), while escape-time slopes matched hyperbolic saddle $\lambda_u = 1.8478$ (`1.8467`, $R^2 = 1.0000$) and chaotic FTLE (`0.5791`) yet right-censored on regular tori and biased 16-IC ensemble medians `2.15x`; complex mass-matrix poles $\Delta = k\pi \pm 0.88137359i$ governed Bernstein Chebyshev decay, **`4.2e3x`–`1.6e7x`** `Rational [4/4]` / Froissart-cleaned `AAA` (`7 / 7` spurious doublets rejected) gains on non-periodic boxes ($L \le 2.2$, vs `Fourier` winning full period $L = \pi$), and the finite nonlinear Lie-series convergence disk $\tau_{\text{conv}} \approx 0.5493\text{ s}$ (`Lie_Pade_[8/8]` **`6.63e-12`** at $t = 0.25$, **`154.87x`** `32x6` multi-query jet speedup vs `2.11e7` post-radius polynomial blowup at $t = 1.60$ rescued by 8-step `Lie_K8` composition `5.55e-5`). ([VERDICT COMPLEX-PHASESPACE-0-LYAPUNOV-0-POLES-0-AND-LIE-0](RESULTS.md#L88739 "id:2026-12-10-verdict-complex-phasespace-0-lyapunov-0"); extends [VERDICT DIMPREC-3-AND-MULTILAYER-CERT-2D-0](RESULTS.md#L88122 "id:2026-12-07-verdict-dimprec-3-and-multilayer-cert") and [VERDICT RATIONAL-KRYLOV-SHARED-1-HANKEL-0-AND-PROJECTION-MEMORY-0](RESULTS.md#L88497 "id:2026-12-09-verdict-rational-krylov-shared-1-hankel").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Constant-energy symplectic Poincaré sections $\Sigma_E$ ($\det DP = 1.000527$ at $E = -1.8$) separated smooth low-energy KAM boundaries (`E1 = -2.55`: $\alpha = 1.151 \implies D_{\text{box}} = 1.000$) from mixed chaotic homoclinic tangles (`E2 = 0.50`: **$\alpha = 0.4470 \implies D_{\text{box}} = 1.5530$**, `dt`-invariant `0.7559 == 0.7559` across `dt: 0.008 -> 0.004` yet horizon-sharpening `1.523 -> 0.756 -> 0.251` across $T: 8 \to 14 \to 20\text{ s}$ without holomorphic Julia/Misiurewicz conformal renormalization `corr = 0.99969`); across `18` held-out dynamical workloads (`12` plans, **`unused_plan_invocations == 0`** in all selective arms), `Bounded_TwoTry_Verified_Planner` (`20` calls, `399.85 ms`) satisfied **`18 / 18` (`100%`) contracts (`4.49x` faster than `Fit_All` `216` calls / `1,794.84 ms`, `2.31x` vs `Always_Fine_RK4` `15/18`)** and 1-shot oracle-free `Joint_Regime_Precision_Horizon_Router` (`18` calls, `345.66 ms`) satisfied **`16 / 18` (`5.19x` faster than `Fit_All`, routing post-53-bit pointwise chaos `H17` to `WABS` and ergodic `H18` to distributional summary)**; and both the $g = 0$ double-pendulum separatrix ($E = J^2/2 + \delta$: slope **`0.4867` vs `0.5000`**, $R^2 = 0.9979$) and Schwarzschild $r_{\text{ph}} = 3M, b_c = 3\sqrt{3}M$ photon-sphere null geodesics (slope **`0.9919` vs `1.0000`**, $R^2 = 0.99992$) followed universal 1D quadratic-barrier logarithmic delay $\frac{1}{\gamma_u}\ln(1/|\delta|)$ despite opposite integrability and ray-vs-disk geometry. ([VERDICT FRACTAL-RETURN-0-REGIME-ROUTER-0-AND-SCHWARZSCHILD-0](RESULTS.md#L88754 "id:2026-12-10-verdict-fractal-return-0-regime-router"); extends [VERDICT ADAPTIVE-OPERATOR-RUNTIME-0-SEARCH-EVAL-0-AND-STABILITY-0](RESULTS.md#L88631 "id:2026-12-10-verdict-adaptive-operator-runtime-0-search") and [VERDICT HILBERT-PREDICTIVE-PROJECTION-0-AND-PREDICTIVE-RD-0](RESULTS.md#L88618 "id:2026-12-10-verdict-hilbert-predictive-projection-0-and").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Formalized **Foundations P–S** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§18–21, separating 8 complexity/stability axes, finite-sample vanishing-ideal non-identifiability & data-processing transform limits, Coifman–Wickerhauser dyadic best-basis DP & Welch frame coherence, guarded relational backward search & continuous/discrete tangent–adjoint conservation, and complex-time Laplace-resolvent shared spectral calculus & low-precision gradient starvation, with `mpmath-80` scalar Laplace-resolvent residual `0.0`, dyadic cut counts `[1, 2, 5, 26, 677, 458330]`, and Welch bound `0.361158` at $(p=24, m=6)$) and machine-checked **`10 / 10` new Phase I Lean 4 (`v4.33.0-rc2`, `2.45 s`, `0` `sorry`, `0` `native_decide`, `[Classical.choice, Quot.sound, propext]` only; first-principles `HasRealDerivAt` on `PI_CERT_3, 7, 9`) theorems** (`PI_CERT_1` 4-node vanishing non-identifiability, `PI_CERT_2` $\sqrt{(-1)^2} \ne -1$ vs guarded $\sqrt{x^2} = x$ & 2-branch $u^2 = y$ pre-image, `PI_CERT_3` continuous $\frac{d}{dt}\langle a, \eta \rangle = 0$, `PI_CERT_4` 3-step 2D reverse VJP vs forward JVP duality [`no axioms`], `PI_CERT_5` 5-cut dyadic DP global optimality, `PI_CERT_6` frame interference & coherence crosstalk, `PI_CERT_7` Laplace-resolvent antiderivative & positive tail remainder, `PI_CERT_8` imaginary-time spectral-gap contraction vs inverse blowup, `PI_CERT_9` quadratic gradient-flow dissipation & $|1 - \eta\lambda| < 1 \leftrightarrow 0 < \eta < 2/\lambda$, and `PI_CERT_10` `Fin M` point-query indistinguishability) alongside `35 / 35` re-verified Phase E–H suites (**`45 / 45` total**). ([VERDICT PHASE-I-FOUNDATIONS-PS-AND-LEAN-ADAPTIVE-ADJOINT-SPECTRAL-0](RESULTS.md#L88814 "id:2026-12-10-verdict-phase-i-foundations-ps-and"); extends [VERDICT PHASE-H-FOUNDATIONS-LO-AND-LEAN-DOUBLE-PENDULUM-0](RESULTS.md#L88710 "id:2026-12-10-verdict-phase-h-foundations-lo-and").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Coifman & Wickerhauser (1992) $O(N\log N)$ dyadic Haar–Walsh best-basis DP matched all **`677 / 677`** exhaustive orthogonal tree cuts on $N = 16$ (`2.22e-16` max entropy gap, `2.67e-15` Parseval error); across `16` held-out tasks with hard invocation counters, 1-shot `PreFit_9Diag_Geometry_Top1` (`0` unused calls, `17.53 ms`, `4.10x` faster than `Genuine_Fit_All_Portfolio` `71.85 ms` / `114` unused calls) suffered an honest accuracy loss (`5/12 = 41.7%` pass, `0.2301` RMSE, `0/2` pre-fit PRNG abstentions), whereas **`PreFit_9Diag_TwoTry_SelfChecked` (`26` calls, `22.25 ms`, `3.23x` faster than `Fit_All`, `0` unused calls on `14` supported/aliased tasks + `4` post-fit calls on `2/2 = 100%` abstained unsupported controls) recovered `9/12 = 75.0%` pass and achieved the lowest clean-12 mean OOD RMSE (`0.05138` vs `0.06230–0.07115` single-family/1-diag)**; `Sparse_MultiFamily_OMP_BIC` (`96` atoms, full $\kappa_2 = 5.09\times 10^{17}$) solved mixed `S2, S3` in `2` atoms (`22 B`, `0.0` RMSE, $\kappa_2 \le 1.36$) while losing honestly on grid-misaligned `S1` cubic+step (`0.2199` vs `0.0757` `Dense_OLS`), classical frame superposition ($p = 24$) hit **`100%` OMP support (`0.0` RMSE) at $m = 12, s = 2$ ($\mu = 0.2673$) and $m = 18, s = 5$** vs `0%` on dense ($s = 20$) and correlated ($\rho = 0.995$) controls, and `+0`-query multiview transforms (`V2`, $N = 32$) cut extrapolation RMSE **`16.1x` (`M2`), to `0.0` (`M4`), and `3,260x` (`M5`)** while failing as predicted by the data-processing inequality on Nyquist-aliased `M3` (solved to `0.0` by `V3` $N = 64$) and nodal-vanishing `M6` (`0.0` diff on 32 nodes, `557,788` OOD, exposed by `V3` off-grid queries & `V4` derivative gap `138,851.0`). ([VERDICT ADAPTIVE-GEOMETRY-0-SPARSE-SUPERPOSITION-0-AND-MULTIVIEW-0](RESULTS.md#L88821 "id:2026-12-10-verdict-adaptive-geometry-0-sparse-superposition"); extends [VERDICT ADAPTIVE-OPERATOR-RUNTIME-0-SEARCH-EVAL-0-AND-STABILITY-0](RESULTS.md#L88631 "id:2026-12-10-verdict-adaptive-operator-runtime-0-search").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Domain-guarded relational `Bidirectional_MeetInMiddle_BFS` (`u^2 \twoheadleftarrow \{\pm\sqrt{y}\}` on $y \ge 0$) solved **`11 / 11` valid equivalence & `float64`-stabilization tasks (`11/11` exact shortest paths, `0` unsound accepts on negative control `B02` $\sqrt{x^2}\mapsto x$ on $[-2, 2]$) in `15.64` mean nodes (`4.36x` fewer than `Forward_BFS` `68.18`; `36` vs `136` at depth `6`)**, `Bidirectional_BestFirst_SharedTT` cut peak search memory **`2.58x`** (`60.73` vs `156.45` entries), and `Specialized_PolyNorm_Oracle` solved `2/2` polynomial tasks in `2.0` nodes (`0.091 ms`) while cleanly abstaining on `9/11`; in parallel, discrete RK4 `Discrete_Reverse_VJP` conserved $\langle a(T), \eta(T) \rangle = \langle a(0), \eta(0) \rangle$ to **`3.88e-16 .. 5.50e-15`** across regular, near-separatrix, and chaotic (`FTLE = +0.440`) double-pendulum flows (vs `1.42e-5 .. 9.42e-2` midpoint-interpolated continuous adjoint drift), beat forward/FD/complex-step **`2.5x–21.4x`** at $(n, m) = (48, 1)$ while losing **`6.7x–98.3x`** at $(1, 48)$ (`mpmath-70` agreement `2.58e-16`), achieved **`0.0` relative gradient error at `25.6x` (`K = 1024`) and `16.0x` (`K = 400`) smaller workspace** via `Checkpointed_Reverse_SqrtK` without naive chaotic backward state inversion (`grad_rel_err = 1.7e-5` on $T = 16$ double pendulum), and cut 12-stage `tanh` quantization RMSE **`6.68x`** (`0.00234` vs `0.01564`) at matched `8.0` bits/param via adjoint water-filling (`[13..3]` bits/stage). ([VERDICT BIDIRECTIONAL-SEARCH-0-AND-TANGENT-ADJOINT-DUALITY-0](RESULTS.md#L88829 "id:2026-12-10-verdict-bidirectional-search-0-and-tangent"); extends [VERDICT COMPLEX-PHASESPACE-0-LYAPUNOV-0-POLES-0-AND-LIE-0](RESULTS.md#L88739 "id:2026-12-10-verdict-complex-phasespace-0-lyapunov-0").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Semicircular complex-time detour integration analytically continued $\dot{u} = u^2$ past its real blowup $t_\star = 0.8$ to $u(1.6) = -1.25$ at **`1.17e-10` error** (`[1/1]` pre-blowup Padé: pole `8.88e-16`, post-pole `7.11e-15`; movable complex-IC $\tan$ pole `4.94e-7`; double-pendulum imaginary-time pole modulus shrinking `1.0759 -> 0.5228` across $R = 1 \to 3$), 128-node rational-Möbius quadrature verified $(A + \mu I)^{-1} = \int_0^\infty e^{-\mu\tau} e^{-\tau A}\,d\tau$ ($n = 256, \kappa = 10^3$) to **`1.02e-14 .. 3.15e-14`**, and one shared $m = 24$ **`Shared_Rational_Krylov_WOBS` (`3,434 B`, `4.13x` faster build & `4.68x` smaller than `Per_Function_Rebuild` `16,070 B`, `158x` smaller than dense `542,720 B`) achieved `1.21e-12` (`F3` resolvent), `3.11e-8` (`F2` heat), `1.80e-7` (`F4` shifted inv-sqrt), and `4.91e-3` (`F5` rational filter) while honestly losing on oscillatory `F1` unitary wave $e^{-i t A}b` (`0.2180` vs polynomial Lanczos `0.1641`)**; imaginary-time controls verified 2D degenerate projection (`1.26e-6`), $v_0 \perp \mathcal{E}_0$ excited-state trapping (`6.01e-15` ground cos), inverse $e^{+2A}$ `1e-12`-noise blowup (`8.25e-4`), and $\lambda_{\min} \ne \text{MDL}$ (`523 B` ground vs `17 B` highest eigenstate = **`30.8x` shorter**); and masterless quadratic GD ($\kappa = 2000$) **stalled completely by slow-mode ULP starvation at step `23` in `bfloat16` (`rel_err = 0.7170`) and step `169` in `float16` (`0.4997`)** vs `0.0642` in `float32`/`float64` (while non-convex `tanh` saddle escape broke fixed-$H(w_0)$ flow by `2.57e18`). ([VERDICT SHARED-SPECTRAL-0-COMPLEX-TIME-0-IMAGINARY-PROJ-0-AND-GRADFLOW-0](RESULTS.md#L88836 "id:2026-12-10-verdict-shared-spectral-0-complex-time"); extends [VERDICT RATIONAL-KRYLOV-SHARED-1-HANKEL-0-AND-PROJECTION-MEMORY-0](RESULTS.md#L88497 "id:2026-12-09-verdict-rational-krylov-shared-1-hankel").)
- [REPLICATED] [REGIME-SCOPED: house crystals]
  On `(a + b) mod 17`, a constructive 4-neuron zero-bias ReLU circuit proved minimum expression width **`d_expr = 4` (`544 B`, `100.0%` on `289/289`, margin `1.0`)** and step-0 $\mathbb{F}_{17}$ affine interpolation solved from **`4` observations in `0.038 ms` (`32 B`)**, yet across `15` `ModSymmetricMLP` cells $\times$ `3` paired orbit-disjoint seeds = `45` runs (`2,400` steps), **all `12` depth-`L = 1` cells grokked `0 / 3` (`2.22% -> 65.40%` across $d = 6 \to 64$)** whereas **`L = 2` (`AdamW fp32, c = 0.85`) ignited cleanly from `0 / 3` at $d = 12$ (`2,948 B`) to `2 / 3` (`66.7%`, step `1,340`) at $d = 24$ (`8,132 B`) and `3 / 3` (`100%`, step `693.3`, `100%` acc) at $d = 64$ (`31,684 B`), distilling `100%` into the `42 B` `MathIR` rule (`754.4x` I/O functional compression, without preserving original weights)**; on the `96`-candidate energy landscape (`18` 4D Pareto-optimal), **`Diagonal_Hamiltonian_ImaginaryTime` required all `96 / 96` candidate evaluations (`provides_shortcut_over_exhaustive = false`)** vs `28` evals for `Best_First_Graph` (`3/4` connected optima) and `31–32` evals for teleporting `Simulated_Annealing` (`4/4` incl. disconnected `L4`, paying back at $Q \ge 100..1000$); and across `5` formal symbolic sources $\times$ `6` causal predictors (**`30 / 30` bit-exact independent decoder `IntArithEncoder` round-trips**), `Executable_Stack_Rule_DSL` won complete lossless 2-part bytes on **`5 / 5` sources (`17 B` `S1`, `32 B` `S2`, `13 B` `S3` Thue-Morse, `55 B` `S4` Dyck-2 stack at `KL = 0.00314` bpt, `27 B` `S5` noisy grammar)** while 2-state `Predictive_Belief_Automaton` won predictive cross-entropy on infinite-Markov `S2_EvenProcess_HMM` (**`0.66556` vs $h_\mu = 0.66667$ bpt, `36 B`**). ([VERDICT GROKKING-CAPACITY-0-ENERGY-LANDSCAPE-0-AND-LANG-BRIDGE-1](RESULTS.md#L88844 "id:2026-12-10-verdict-grokking-capacity-0-energy-landscape"); extends [VERDICT STRUCTURAL-MATURITY-0-AND-QWEN38-JACOBIAN-PROBE-0](RESULTS.md#L88660 "id:2026-12-10-verdict-structural-maturity-0-and-qwen38") and [VERDICT HILBERT-PREDICTIVE-PROJECTION-0-AND-PREDICTIVE-RD-0](RESULTS.md#L88618 "id:2026-12-10-verdict-hilbert-predictive-projection-0-and").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase I reconciliation (`AMENDMENT PHASE-I-RECONCILIATION-2026-12-11`, `62 / 62` historical December JSON receipts untouched), **Foundations T–W** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§22–25, `mpmath-80` Foundation W residuals `0.0`), the Consolidated Research Registry (`docs/MATHEMATICAL-RESEARCH-REGISTRY.md`, `71` rows / `82` study IDs + `7` banked follow-ups), and **`10 / 10` new Phase J Lean 4 (`v4.33.0-rc2`, `3.25 s`, `0` `sorry`, `0` `native_decide`, `[Classical.choice, Quot.sound, propext]` only) theorems** (`PJ_CERT_1` universal $\forall p \ge 2$ 3-neuron biased-readout ReLU exactness & `(r - c)^2 >= 1` margin, `PJ_CERT_2` universal $\forall p \ge 2$ width-1 monotone-activation impossibility, `PJ_CERT_3` purely-linear residue-class barycenter invariance, `PJ_CERT_4` $2\times 2$ centered-Gram $O(2)$ equivalence, `PJ_CERT_5` Jacobian pullback $G_A = Q^\top G_B Q$ & 3-class softmax Fisher PSD + nullspace, `PJ_CERT_6` universal $\forall K$ $\Sigma\Delta$ error-feedback telescoping, `PJ_CERT_7` realified conjugate complex resolvent equations, `PJ_CERT_8` shared-overhead DAG breakdown of tree-DP, `PJ_CERT_9` first-principles $\varepsilon$-$\delta$ `HasRealDerivAt` projective 2D Riccati lift $u = x/y \implies \dot{u} = a + bu + cu^2$, and `PJ_CERT_10` $\mathbb{Z}_n$ vs $\mathbb{Z}$ pigeonhole monodromy & $[A_5, A_5] \ne \{e\}$) lifted cumulative formal verification to **`55 / 55` theorems** while confirming strictly disjoint `(36/14/97)` 2-try routing (`10/12` pass, `0.04567` RMSE, `3.51x` faster than `Fit_All`), isolating all `4` `cosh(22*pi*0.55) = 1.614e16` 32-pt Cauchy-FFT aliasing factors on `M3`, verifying **`30 / 30` cold-decoded `WSEQ\x01` causal round-trips (`0` training tokens passed to decoder; `Executable_Stack_Rule_DSL` winning `4 / 5` exact step-wise `KL` while `Belief_Automaton` wins `S2` `0.00146` bpt & short-stream `S4` `77` vs `90 B`)**, and realizing explicit rank-2 $A = I - 0.9 u u^\top + 9 v v^\top$ (`523 B` ground state vs `17 B` top state). ([VERDICT PHASE-J-RECONCILIATION-0-FOUNDATIONS-TW-AND-LEAN-55](RESULTS.md#L88910 "id:2026-12-11-verdict-phase-j-reconciliation-0-foundations"); [AMENDMENT PHASE-I-RECONCILIATION-2026-12-11](RESULTS.md#L88855 "id:2026-12-11-amendment-phase-i-reconciliation-2026-12"); extends [VERDICT PHASE-I-FOUNDATIONS-PS-AND-LEAN-ADAPTIVE-ADJOINT-SPECTRAL-0](RESULTS.md#L88814 "id:2026-12-10-verdict-phase-i-foundations-ps-and").)
- [REPLICATED] [REGIME-SCOPED: measured deployment artifacts]
  GPT's `d = 3` biased-readout ReLU (`ModSymmetricMLP(p=17, d=3, L=1)` `289/289 = 100%`, `524 B` full / `476 B` collapsed) and `d = 2` zero-bias `$(\cos, \sin)$` achieved `100.0%` across `7 / 7` moduli $p \in \{2..31\}$, while 1-layer width `d = 2` ReLU was **proved unconditionally impossible for all rank-1 $p \ge 3$ (`117,649 / 117,649` order-type tables; $d_{\min}(2) = 2$ on XOR)** and certified infeasible in exact `Fraction` arithmetic across **`25,776 / 26,565` (`97.03%`)** unordered $3 \times 3$ ReLU cones on 1-layer $p = 3$ (`34` bilinear orbits `0/13,600` rays, `8/9` 1L ceiling vs **`9/9` and `16/16` exact 2-layer separate-embedding $d = 2$ witnesses on $p = 3, 4$**; $p \ge 5$ fenced `UNRESOLVED` $2 \le d_{\min} \le 3$); on trained 8-stage networks (`n = 3` seeds, disjoint `96` cal / `128` eval, equal **`379.0 B`** `WQPK\x01` payloads), `Adjoint_Pullback_WaterFill` won **`11.59x` (`0.00782` vs `0.09065` Uniform 4-bit)** and `WalshHadamard` (`4 B` seed) **`9.89x` (`0.00917`)**, **whereas honestly charging a `128 B` shared $8 \times 8$ `fp16` basis $Q$ inside `379.0 B` collapsed $G$-eigenbasis quantization from `15.42x` (`0.00588` uncharged) to `0.045x` (`2.0126` charged = `257x` worse!; softmax Fisher `8.36x` KL reduction at `157 B`)**; strictly read-only `QWEN38-ADJOINT-BIT-ALLOC-0` on retained `Qwen3.8-27B` (`52` cal vs disjoint `46` eval tokens, block-128 `fp16` scales + headers charged) cut **`L23` Full-Attention+SwiGLU (`34.3x` `v_proj/q_proj` skew) held-out rel-L2 `1.2115x` (`0.1866 -> 0.1540`) and top-4 singular error `1.85x` (`3.29x` under `Top4_VJP`) while returning an honest `0.9623x` null (`0.1648 -> 0.1712`) on near-isotropic `L22` GDN (`5` projections)**; and $\Sigma\Delta$ `bf16+int8-shared-exp` (`97 B`, `2.58e-5`), `bf16+bf16` (`128 B`, `2.10e-5`), & stochastic rounding (`68 B`, `1.35e-5`) cured step-82 masterless `bf16` starvation (`4.73e-3`, while top-4 subspace `336 B` stalled on uncompensated intermediate modes) alongside $\mathbb{Z}_{17}$ (`16.06x`), $D_4$ (`256 -> 36` params = `7.11x` via $3\times 3$/$4\times 4$ Schur multiplicity blocks), and $SU(2)$ `fp16` quaternion (`4.83x` lower 200-step drift) group adaptations. ([VERDICT MODULAR-MIN-WIDTH-0-TASK-GEOMETRY-0-QWEN38-ALLOC-0-AND-RESIDUAL-0](RESULTS.md#L88922 "id:2026-12-11-verdict-modular-min-width-0-task"); extends [VERDICT BIDIRECTIONAL-SEARCH-0-AND-TANGENT-ADJOINT-DUALITY-0](RESULTS.md#L88829 "id:2026-12-10-verdict-bidirectional-search-0-and-tangent") and [VERDICT GROKKING-CAPACITY-0-ENERGY-LANDSCAPE-0-AND-LANG-BRIDGE-1](RESULTS.md#L88844 "id:2026-12-10-verdict-grokking-capacity-0-energy-landscape").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Exact observable spectral factorization $C f(A) b = \sum_{j=1}^n f(\lambda_j)(C v_j)(v_j^\top b)$ (`2,064–34,832 B` `fp32` across $p \in \{1..32\}$, **`10,256 B` at $p = 8$ vs `542,720 B` dense `fp64`**; projected `WOBS` `688–2,672 B` = `3.00x–13.04x` smaller) strictly dominated `5x` specialized per-function Krylov bases (`10,416 B`, `4.31 ms`, `<= 1.17e-7` `fp32` err across all 5 families vs `11,059 B`, `36.97 ms`, `0.0989` `F1` err), `Left_Observable_Krylov` beat blind `Right_Krylov` **`> 6.38e9x` (`2.37e-14` vs `1.51e-4`) at dark-mode rank $r_{\text{obs}} = 10 \le m = 12$ before reversing to `0.146–0.179` at $r_{\text{obs}} \in \{32, 256\} \gg m$** (3 shifts/row block-budget dilution), two-sided sensitivity-guided Petrov–Galerkin cut $W_{\text{out}}$-weighted target error **`1.63x–4.44x` across `3 / 3` localized SPD, isotropic SPD, & non-normal advection-diffusion operators** (where state POD diverged to `3.635` and 1-sided joint Galerkin lost on `3/3`, while degrading `4.27x` on $C_\perp$ and `27.7x` on $W_{\text{out}}^{-1}$ on localized SPD), and **`18 / 18` fresh cold-subprocess `WMOB\x01` executions (`cold_vs_inproc_max_diff == 0.0`, `1` conjugate pair = `2` real dims at $m_{\text{real}} = 24$)** showed `Mixed_Real_Plus_Conjugate_WMOB24` (`2,351 B` `fp32`, `4.43x` smaller than exact observable factors) achieved the lowest single-basis 5-family mean error (`0.04316` vs `0.04458` real-shift & `0.06249` Lanczos) with a modest **`1.108x` broadband wave gain (`0.2180 -> 0.1968`; `1.243x` Helmholtz, still trailing Lanczos `0.1641` on `F1`)**. ([VERDICT OBSERVABILITY-KRYLOV-0-SENSITIVITY-SUBSPACE-0-AND-WOBS-CONJUGATE-1](RESULTS.md#L88933 "id:2026-12-11-verdict-observability-krylov-0-sensitivity-subspace"); extends [VERDICT SHARED-SPECTRAL-0-COMPLEX-TIME-0-IMAGINARY-PROJ-0-AND-GRADFLOW-0](RESULTS.md#L88836 "id:2026-12-10-verdict-shared-spectral-0-complex-time").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Across controlled 2-view worlds (`n = 3` seeds, pair supervision charged), `Whitened_GoodView_JEPA` (`arXiv:2610.39302`) lifted deterministic nuisance-heavy World-1 shared-latent $R^2$ to **`0.363 -> 0.799`** ($N = 48 \to 192$, vs `0.046 -> 0.145` next-obs generative & `-0.013` raw AE) **yet collapsed to conditional mean `0` on symmetric forking World 2 (`NLL = 4.381 nats`), where `Hybrid_Whitened_JEPA_Plus_MixtureHead` hit BOTH World-1 $R^2 = 0.812$ AND World-2 `NLL = 0.341 nats` (`4.04 nats` gain)**; centered-Gram $O(d)$ Procrustes (`4.98e-16`, `det = -1` vs `0.819` $SO(d)$) verified `6` missing-information/OOD regimes (`unobserved_2d = -0.0205`), while output-Jacobian alignment (`arXiv:2611.33304`) cut pullback error **`2.26x` (`0.815 -> 0.361`)** and lifted cross-model causal steering **`0.827 -> 0.906` vs `1.0e-6` steering on mismatched-head Control C (`1.000` activation $R^2$!; `0` byte savings for $K = 2$ dense operators once $16,384\text{ B}$ $Q$ is charged)**; homogeneous $\mathbb{R}P^1$ Riccati lifts integrated autonomous (`0.0` err) & Airy-Riccati $\dot{u} = t + u^2$ (`7.64e-13` vs `mpmath-70`) across poles while Levi-Civita cut $e = 0.999$ Kepler energy error **`1.17e17x`** and finite $K(2M) = 0.75$ separated Schwarzschild's horizon from $K(0.05M) = 3.07\times 10^9$; double-pendulum complex-time singularities ($\Delta_0 = 0.5$) were qualified as **off-axis conjugate square-root branch points** (`<= 0.93%` `[6/6]` vs `[8/8]` Padé gap, $|\tau_\star(R)|: 0.365 \to 1.104$ approaching `1.14428` $g = 0$ `mpmath-50` limit); and monodromy verified `[0, 1, 2, \infty]` minimal continuation bits and separated solvable $C_4, S_4$ (`[24,12,4,1]`), $C_5$ from Bring–Jerrard $z^5 - z - t$ (**`[120, 60, 60]` stuck at $A_5$**, `917.5 ms` structural certificate routing to `16 B` `WIMP\x01` at `1.11e-15` residual vs `0.0174` radical floor). ([VERDICT JEPA-PLATONIC-JACOBIAN-0-PROJECTIVE-LIFT-0-AND-MONODROMY-GALOIS-0](RESULTS.md#L88941 "id:2026-12-11-verdict-jepa-platonic-jacobian-0-projective"); extends [VERDICT COMPLEX-PHASESPACE-0-LYAPUNOV-0-POLES-0-AND-LIE-0](RESULTS.md#L88739 "id:2026-12-10-verdict-complex-phasespace-0-lyapunov-0").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Under genuine dynamic 18-rule domain-guarded AST neighbor generation (`0` preconstructed graphs, **`0 / 2` unsound accepts** across all 6 arms), **`Forward_Structural_BestFirst` solved `8 / 8` valid Mode-A tasks in `13.12` mean nodes (`7.09 ms`, `4.18x` fewer than `Forward_Dynamic_BFS` `54.88` nodes)** and `Bounded_Equality_Saturation` solved `7 / 8` (`20.50` nodes), whereas **`Bidirectional_MeetInMiddle` reversed Phase I's preconstructed-graph advantage (`7 / 8` in `80.12` nodes = `0.685x`, `1.46x` MORE nodes; pure backward `1/8` in `394.8` nodes)** due to identity-expansion pre-image blowup around 1-node normal-form goals, while Mode B stabilized `6 / 6` target-unknown `float64` tasks (`4.2e-17..1.9e-16`); across `12` unseen laws (**`60 / 60` cold `WGEN\x01` binary decodes**, `0` supplied templates), blind extraction recovered **`17 B` `WMOD_POLY2` (`100.0%` acc, `710.8x–822.8x` smaller than `12.1–14.0 kB` teachers)** even when quadratic/low-coverage teachers failed (`0.0%–52.6%`), demonstrated **`1.557x` neural-teacher denoising on outlier-corrupted `T10` Runge (`0.0394 -> 0.0253` OOD RMSE, `44 B`)**, exposed `T09` nodal non-identifiability (`0.0041` teacher vs `0.2855` true OOD), and abstained `5 / 5` (`10 B` `WABS`) on `SplitMix64`; `Exact_SharedState_Bitmask_DP` (`312` transitions = **`149.5x` fewer than `46,656` exhaustive**) hit `100%` global optima where `Naive_Independent_Tree_DP` overpaid **`1.566x` (`W1`) and `1.397x` (`W2`)**; and continuous `VarPro` (`32 / 32` cold `WSPR\x01` decodes) cut off-grid OOD RMSE **`246,047x` (`C2`), `34.2x` (`C4`), `10.4x` (`C3`), `1.71x` (`C5`), and `1.50x` (`C1` partial recovery `0.1672 -> 0.1111` at `36 B` vs `88 B`)** while revealing `C7` ($\rho = 0.996$) collinear support non-identifiability (`0.0127` RMSE with non-true frequencies). ([VERDICT DYNAMIC-BIDIR-SEARCH-1-BLIND-EXTRACTION-1-DAG-DP-0-AND-CONTINUOUS-OMP-1](RESULTS.md#L88952 "id:2026-12-11-verdict-dynamic-bidir-search-1-blind"); extends [VERDICT ADAPTIVE-GEOMETRY-0-SPARSE-SUPERPOSITION-0-AND-MULTIVIEW-0](RESULTS.md#L88821 "id:2026-12-10-verdict-adaptive-geometry-0-sparse-superposition") and [VERDICT BIDIRECTIONAL-SEARCH-0-AND-TANGENT-ADJOINT-DUALITY-0](RESULTS.md#L88829 "id:2026-12-10-verdict-bidirectional-search-0-and-tangent").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase J reconciliation (`AMENDMENT PHASE-J-RECONCILIATION-2026-12-11K`, all `67 / 67` prior December JSON receipts verified bit-identical, strictly disjoint `(32/14)` `WREC_ORD2` recurrence split `<= 8.72e-15` RMSE), **Foundations X–AA** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§26–29, `mpmath-80` residuals `<= 8.43e-81`), and **`12 / 12` new Phase K Lean 4 (`v4.33.0-rc2`, `9.69 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, standard Lean axioms only; `PK_CERT_10` `[propext]` only) theorems** lifted cumulative formal verification to **`67 / 67` machine-checked theorems** (`PK_CERT_1` double-pendulum numerator cancellation & cusp momenta, **`PK_CERT_2, PK_CERT_3` universal $\forall p \ge 3$ continuous-embedding rank-1 width-2 ReLU impossibility with `0` integer-grid sampling**, `PK_CERT_4` $d=1$ phase-cosine parity injectivity, `PK_CERT_5..7` AM–GM rectangle/precision equalization, hyperbolic coordinates, & $2\times 2$ Schur–Horn hierarchy, `PK_CERT_8` certified lower-bound search termination, `PK_CERT_9` minimal-polynomial quotient resolvent, **`PK_CERT_10` `[A_5, A_5] = A_5` perfection over all 60 elements**, `PK_CERT_11` `HasRealDerivAt` quintic root-error bound, `PK_CERT_12` $k$-step dynamical conjugacy); on Carbon's double-pendulum fixture ($\Delta_0 = 0.5, J = 1.4$), numerator cancellation produces a **cube-root `(2/3)` Puiseux branch** at exact $g = 0$ quadrature **`|tau_*| = 1.147660457877030592659`** (explaining Phase J's `1.14428013` `-0.29454%` convexity undershoot on $D^2 \sim (\tau-\tau_\star)^{4/3}$ vs `1.147735` on $D^{3/2}$ and unbiased `[5/5]` $\dot{D}/D$ Padé `1.147064, \alpha = 0.633`), `u^2` covering-chart integration passes through $u = 0$ (`1.25e-12`), odd sheet $k = 1$ admits real-IC holomorphic cancellation at $E/J^2 = (3+2\sqrt{2})/2$ (`1-loop err = 5.33e-11`) while even sheets forbid it, **$\mathbb{Z}_3$ 3-loop monodromy persists across all `6 / 6` $g = 0$ and $g > 0$ ($R \in \{16..1\}$) regimes (`8.86e-12..2.20e-11` vs `0.37–0.89` 1/2-loop)**, charging 16-pt Cauchy pole probes makes `Adaptive_RK45` (`1.21–3.38 ms`) beat single-trajectory Lie–Padé (`5.21–14.51 ms`, vs `5.206x` 32-query complex near-pole ray gain), and oriented Poincaré sections $\dot{q}_1 > 0$ break $z \mapsto -z$ (`0.509` odd-only fail) where stroboscopic flow cuts odd Gram $\kappa_2$ **`29.56x`** (`0.3678 == 0.3678` RMSE). ([VERDICT PHASE-K-RECONCILIATION-0-PUISEUX-MONODROMY-1-LIE-POINCARE-1-AND-LEAN-67](RESULTS.md#L89014 "id:2026-12-11-verdict-phase-k-reconciliation-0-puiseux"); [AMENDMENT PHASE-J-RECONCILIATION-2026-12-11K](RESULTS.md#L88961 "id:2026-12-11-amendment-phase-j-reconciliation-2026-12"); extends [VERDICT JEPA-PLATONIC-JACOBIAN-0-PROJECTIVE-LIFT-0-AND-MONODROMY-GALOIS-0](RESULTS.md#L88941 "id:2026-12-11-verdict-jepa-platonic-jacobian-0-projective").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  GPT's $d = 1$ phase-shifted cosine modular-addition construction (`mpmath-80` diff `<= 1.84e-81`) obeys exact minimum logit margin **$\Delta_{\min}(p) = 4\sin^2(\frac{\pi}{p})\sin^2(\frac{\pi}{2p}) = \Theta(p^{-4})$** (`8.859e-11` at $p = 1024$, **`212,486x` smaller than $d = 2$ circular `$(\cos, \sin)$` `1.882e-5`**), causing frozen-scale breakdown in **`BF16` at $p = 17$ (`89.62%`), `FP16` at $p = 31$ (`90.32%`), and `FP32` at $p = 257$ (`99.22%`)** where $d = 2$ $(\cos,\sin)$ holds **`100.0%` through $p = 31$ `BF16`, $p = 127$ `FP16`, and $p = 1024$ `FP32`** (`18`-bit explicit $\mathbb{Z}_{257}$ holds `100.0%` in `156.2 us`), while on $p = 17$ (`n = 6` seeds, 100% full-table training) **`Cos_Periodic` discovers `0 / 6` exact seeds at $d = 1$ (`67.65%`) vs `6 / 6 = 100.0%` at all $d \ge 2$** and `ReLU_Piecewise` discovers `0 / 6` at $d = 3..8$ (`20.5% -> 70.8%`) vs `5 / 6` at $d = 16$; constructive $O(p)$ continuous rank-1 extraction verified **`1,000 / 1,000` ties/alternating quadruples** across $p \in \{3..127\}$, convex-hull endpoint Farkas LP certified **`7 / 34` new bilinear 1-layer $p = 3$ orbits (`25,899 / 26,565 = 97.4929%` exact-`Fraction` cones, `298 / 325` orbits, `0` strict witnesses)** while isolating the **1D zero-margin weak-tie (`>=`) algebraic locus** on `25 / 27` remaining boundary orbits, cold-decoded `WRLU\x01` verified a new **`120 B` 2-layer *shared*-embedding (`margin = 1.9466`) and `176 B` 3-layer separate-embedding (`margin = 2.1120`) $p = 3$ `9 / 9 = 100%` exact-`Fraction` width-2 ReLU witness** ($p \ge 5$ remaining `< 100%` and fenced `UNRESOLVED` $2 \le d_{\min} \le 3$), and 1D$\to$2D projective Riccati (`1e30 -> 1.83e-7`) + `96`-bit poly+step hybrid (`9.14e-5` = `113x–1,097x` over `INT8` dyadic / `FP32` Chebyshev) mapped the 6-axis width–precision–operator trade-off. ([VERDICT PERIODIC-WIDTH1-0-RELU-RANK2-1-AND-WIDTH-PRECISION-TRADEOFF-0](RESULTS.md#L89028 "id:2026-12-11-verdict-periodic-width1-0-relu-rank2"); extends [VERDICT MODULAR-MIN-WIDTH-0-TASK-GEOMETRY-0-QWEN38-ALLOC-0-AND-RESIDUAL-0](RESULTS.md#L88922 "id:2026-12-11-verdict-modular-min-width-0-task").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Weighted AM–GM precision allocation (`D_unif / D_opt = AM_w(s^2) / GM_w(s^2)`, residual spread `<= 1.69e-15`) paired with integer-rounding + metadata accounting matched empirical net break-even on **`8 / 8` profiles** (catching `P8` small-tensor metadata collapse `1.109x -> 0.207x`), hyperbolic coordinates hit `12.0` perimeter in `0` steps (vs `599` PGD; non-convex `(3,3)` $d^2F/dt^2 = -96$ symmetry-breaking counterexample), Walsh–Hadamard collapsed $64 \times 64$ SPD diagonal `AM/GM` `4.1051 -> 1.0175`, and `+4 B`-seeded **`QuaRot` (`arXiv:2404.00456`, Role B operand outlier equalization) cut heavy-tailed `W4A4` error `2.9956x` (`0.09921 -> 0.03312` at `8,452 B` vs `41,216 B` charged dense `Q`) whereas all structured butterfly/Hadamard/Kronecker/FFT operators failed honestly (`0.909–1.176`) as Role-A direct approximations of Haar-random orthogonal `T4`**; strictly read-only on retained `Qwen3.8-27B` (`0` writes, `BF16` complex codec closed), full-layer `L22` (`14` tensors) and `L23` (`11` tensors) verified **`5.86e-7` and `5.89e-7` vendor MLX parity across all `454` real tokens (`7` contexts)** with **`0.0` cold `WQPK\x01` bitstream diff (`4.125 bpw`)**, `5_AMGM_Heterogeneity_Routed` **automatically abstained to `Uniform 4-Bit` on `B1 L22 GDN` (preventing `0.931x` VJP loss & `0.526` col-energy degradation), `B2 L22 SwiGLU`, `B3 L22 Full`, and `B5 L23 SwiGLU` while winning `1.7704x` (`0.2342 -> 0.1323` 46-tok; `1.5030x` 356-tok `corpus`) on `B4 L23 Attention` (`58.16x` un-interleaved `v_proj/q_raw` skew) and `1.2322x` (`1.1793x` `corpus`) on `B6 L23 Full`**, composed `L22 -> L23` Jacobians proved strongly submultiplicative (`ratio = 0.3814`, `0.950–0.982` `L23` gain on `L22` top-3 directions), and **holomorphic $\sum z_j^2$ complex-step hit `2.07e-15` (`L22`) and `2.03e-15` (`L23`) JVP accuracy at $h = 10^{-15}$** vs `15.30 / 15.05` real FD blow-up and `0.0279 / 0.0177` naive $|z|^2$ RMSNorm failure. ([VERDICT AMGM-ISOPERIMETRIC-0-BUTTERFLY-0-AND-QWEN38-PARITY-HYBRID-HOLO-1](RESULTS.md#L89043 "id:2026-12-11-verdict-amgm-isoperimetric-0-butterfly-0"); extends [VERDICT MODULAR-MIN-WIDTH-0-TASK-GEOMETRY-0-QWEN38-ALLOC-0-AND-RESIDUAL-0](RESULTS.md#L88922 "id:2026-12-11-verdict-modular-min-width-0-task") and [VERDICT STRUCTURAL-MATURITY-0-AND-QWEN38-JACOBIAN-PROBE-0](RESULTS.md#L88660 "id:2026-12-10-verdict-structural-maturity-0-and-qwen38").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Exact `Fraction` / $\mathbb{Q}(\sqrt{2})$ / outward-`mpmath.iv` (`1.15e-41`) operator calculus unified powers, resolvents, and exponentials inside cold-decoded **`WQOT\x01` minimal-polynomial quotients $\mathbb{F}[t]/(m_{A,C,b}(t))$** (`254 B` at $n = 64 \to d = 6$ = **`129.0x` vs dense `fp64` and `12.09x` vs full observable spectral factors**, `1.41e-10` resolvent, `1.32e-11` exp; **`5.50e-14` confluent Hermite exp on defective Jordan $J_3(1.2)\oplus J_2(2.8)$** where naive eigenvector $\kappa_2(V) = 4.12\times 10^{10}$ explodes); **`3 / 3` fresh cold-subprocess `WMOB\x01` executions (`cold_vs_inproc_max_abs_diff == 0.0`)** proved naive two-sided oblique Petrov–Galerkin $(W^\top V)^{-1}W^\top A V$ loses accretivity at grazing angles ($\min\operatorname{Re}\lambda \in [-13301, -9.34] < 0$), whereas **accretivity-preserving one-sided Adjoint-Tangential `IRKA` (`414 B`, `24.8x` smaller than exact observable factors) won `537.77x` (`3.28e-5` vs `0.01765`) when $r_{\text{obs}} = 6 \ll r_{\text{ctrl}} = 256$ (`C1`) and lost honestly to single-input Right Rational `WMOB` (`0.000186`, `15.31 ms` = `43.3x` faster than `663.0 ms` $n = 1024$ dense eigendecomposition, `123.77x` smaller) when $r_{\text{ctrl}} = 1 < r_{\text{obs}}$ (`C2, C3`)**; and autonomous symmetry screening discovered `|D_4| = 8` in `0.422 ms` with the full **`36`-D non-diagonal Schur multiplicity intertwiner (`1.33e-15` in `108 B` discovered vs `0.9073` naive 16-param diagonalization)**, recovered $SO(2)$ Lie generator $J_2$ at `cosine = 1.0000`, and pinned noisy $N = 24$ symmetry-breaking regularization crossover between $\varepsilon = 0.01$ (`0.00960 < 0.01246`) and $\varepsilon = 0.03$ (`0.02770 > 0.01246`). ([VERDICT EXACT-OPERATOR-QUOTIENT-0-IRKA-TANGENTIAL-1-AND-COMMUTANT-DISCOVERY-1](RESULTS.md#L89057 "id:2026-12-11-verdict-exact-operator-quotient-0-irka"); extends [VERDICT OBSERVABILITY-KRYLOV-0-SENSITIVITY-SUBSPACE-0-AND-WOBS-CONJUGATE-1](RESULTS.md#L88933 "id:2026-12-11-verdict-observability-krylov-0-sensitivity-subspace").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Native `6 Encoders x 6 Prediction Heads = 36-cell` factorial training across `5` worlds (`W1` determ, `W2` `50/50`, `W3` `80/20`, `W4` `93/07`, `W5` heteroscedastic+partial-obs) revealed **`20.68%–43.86%` encoder $\times$ head ANOVA interaction** (`45.85%–71.19%` encoder, `8.13%–14.13%` head) with **unsupplied `H4_Unsupplied_BIC_EM_MDN_Mixture` (`0` symmetry prior) auto-selecting $K = 1$ on `W1` (`-5.1593 nats`) and $K = 2$ on `W2–W5`, beating supplied symmetric 2-Gaussian `H3` by `+6.089 nats` on `W3 80/20` (`-3.3839` vs `+2.7055`) and `+4.740 nats` on `W4 93/07` (`-3.6781` vs `+1.0617`)**, while 4-level alignment proved passive static fit (`1.08e-14`) & exact static $Q$ fail 5-step rollout (`0.7285 / 0.8958`) until multi-step + interventional excitation collapses $Q$/conjugacy/5-step error to **`0.0`**; across `300–450+`-state dynamic rewrite graphs (`0 / 2` unsound reductions), **`S07_Contraction_Hierarchy_Highway_AStar_CertifiedLB` solved `6 / 6` (`6 / 6` certified lower-bound global-optimality stops) in `2.50` mean expanded states (`140.53x` fewer than `351.33` for `Dijkstra`/`BFS`/`12-Feat Heuristic NoLB`)** alongside `6 / 6` exact 5-way epistemic outcomes; real measured `WMOB\x01` payloads broke even in bytes at **`K* = 3` consumers (`727` vs `729 B`; `3.82x` at $K = 12$) while honestly not breaking even in wall time at $n = 192, K \le 12$ (`1.70` vs `1.51 ms`)**; and cold-decoded arbitrary-polynomial `WIMP\x02` (`97–133 B`, Sturm + IVT + Interval-Newton) isolated & certified **all `3 / 3` coexisting real branches of $z^5 - z - \frac{3}{20} = 0$ and degree-7 $z^7 - 3z^2 - z + \frac{1}{2} = 0$ (`certified root error <= 4.76e-17`)** while rejecting wide fold slabs (`Sturm count = 3`). ([VERDICT FACTORIAL-JEPA-1-PREDICTIVE-OP-0-CERTIFIED-SEARCH-1-DAG-1-AND-WIMP-1](RESULTS.md#L89070 "id:2026-12-11-verdict-factorial-jepa-1-predictive-op"); extends [VERDICT DYNAMIC-BIDIR-SEARCH-1-BLIND-EXTRACTION-1-DAG-DP-0-AND-CONTINUOUS-OMP-1](RESULTS.md#L88952 "id:2026-12-11-verdict-dynamic-bidir-search-1-blind") and [VERDICT JEPA-PLATONIC-JACOBIAN-0-PROJECTIVE-LIFT-0-AND-MONODROMY-GALOIS-0](RESULTS.md#L88941 "id:2026-12-11-verdict-jepa-platonic-jacobian-0-projective").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase K reconciliation (`AMENDMENT PHASE-K-RECONCILIATION-2026-12-12L`, all `72 / 72` prior December JSON receipts bit-identical; `A = [[2,1],[1,2]]` $\exp(-0.5 A)_{0,1} = -0.191700 < 0$ enclosed to `1.34e-51`, nonsymmetric circulant `T2` FFT convention repaired to `1.92e-16`, continuous rank-1 extractor upgraded to $O(p\log p)$ through $p = 4,099$), **Foundations AB–AE** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§30–33, `mpmath-80` residuals `<= 8.43e-81`), and **`13 / 13` new Phase L Lean 4 (`v4.33.0-rc2`, `13.52 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, `[Classical.choice, Quot.sound, propext]` only) theorems** lifted cumulative formal verification to **`80 / 80` machine-checked theorems** (`PL_CERT_1..13`); continuous unequal-group distortion obeyed $D_{\text{unif}}/D_{\text{opt}}^{\text{cont}} = \exp(\operatorname{KL}(w \| q))$ (`1.69e-80`) and 6-level Data-Processing Partition Monotonicity (`0.0 -> 1.0116 nats`), peaking under metadata penalty at **`L2_Channel_Group_32Grp` (`1.3513x` empirical vs `0.0` per-coord collapse)** with **`Principled_KL_Discrete_DP_Router` scoring `10 / 10` vs `9 / 10` for Phase K's fixed heuristic** (`H03` discrete-rounding stall caught), while automated dominant-balance Puiseux discovery separated generic `(2/3)` 3-sheet collisions from codimension-1 `(1/1)` odd-sheet holomorphic cancellation (`1%` energy perturbation splitting back to `0.6673`), 2-term Puiseux improved near-branch accuracy **`83.42x`**, $R = 3$ 3-loop $\mathbb{Z}_3$ return decayed at 4th-order **`16.09x / 16.02x`** (`9.68e-8`), and regularized covering-chart switching at `99.6%` of $|\tau_\star|$ delivered **`7,660.77x` lower error (`7.51e-9` vs `5.75e-5`)**. ([VERDICT PHASE-L-RECONCILIATION-0-KL-ALLOC-0-PUISEUX-CLASS-0-AND-LEAN-80](RESULTS.md#L89141 "id:2026-12-12-verdict-phase-l-reconciliation-0-kl"); [AMENDMENT PHASE-K-RECONCILIATION-2026-12-12L](RESULTS.md#L89083 "id:2026-12-12-amendment-phase-k-reconciliation-2026-12"); extends [VERDICT PHASE-K-RECONCILIATION-0-PUISEUX-MONODROMY-1-LIE-POINCARE-1-AND-LEAN-67](RESULTS.md#L89014 "id:2026-12-11-verdict-phase-k-reconciliation-0-puiseux").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Distinct Voronoi-cell twin tensors $Q(W_1) == Q(W_2)$ degraded **`3.28x` (`0.01169 -> 0.03829`)** under `Arm 1` blind POCS recovery while `Arm 2` side-information tracked the analytical conditional-variance floor $\mathbb{E}[\operatorname{tr}\operatorname{Cov}(E \mid Z)] = 12.3009$ (`12.3259` MC), and across `8` matched-byte fixtures (`2,197 B` 4-bit vs `2,709 B` 5-bit vs `2,595 B` cold-decoded `WRPR\x01`), blind POCS (`+0 B`) cut 4-bit Contract-A parameter error **only** on genuine low-rank/bandlimited subspaces (`F2` `3.078x` and `F3` `2.251x` vs 4-bit, beating 5-bit on both) while degrading on unstructured/misleading priors (`F1` `0.532x`, `F4` `0.496x`), whereas under Contract B task error **cold `WRPR_TaskLowRank3` (`2,595 B < 2,709 B` 5-bit) beat matched-byte 5-bit across all `8 / 8` fixtures (`1.406x–3.422x`)**; at `<= 2,709 B`, **`Two-Sided (G, C_x)-Weighted Eckart-Young-Mirsky WRPR` (`2,595 B`) cut held-out task error `4.9507x` below matched-byte 5-bit (`0.01102` vs `0.05455`; `Hybrid KL+SVD` `2,532 B` `4.5849x`; Tikhonov OOD `tanh` damping `0.2787 -> 0.1826`)**; Frobenius-orthogonal $D_4$ Reynolds averaging $A = A_{\text{sym}} + E_{\text{break}}$ (`8.88e-16` orthogonality, `158 B`) cut error **`694x` ($\varepsilon = 0$) to `2.34x` ($\varepsilon = 0.15$; `1.015x` at $\varepsilon = 0.35$)** vs `162 B` dense 4-bit with clean Haar abstention; and 4-stage progressive refinement saved **`1.176x` bytes at `1.2174x` faster discovery**. ([VERDICT STRUCTURAL-RECOVERY-0-TASK-REPAIR-0-SYM-DECOMP-0-AND-PORTFOLIO-0](RESULTS.md#L89154 "id:2026-12-12-verdict-structural-recovery-0-task-repair"); extends [VERDICT MODULAR-MIN-WIDTH-0-TASK-GEOMETRY-0-QWEN38-ALLOC-0-AND-RESIDUAL-0](RESULTS.md#L88922 "id:2026-12-11-verdict-modular-min-width-0-task").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Strictly read-only multi-layer `Qwen3.8-27B` qualification (`0` writes, `BF16` complex codec closed) verified **`9.23e-7` (`L22`) and `9.83e-7` (`L23`) maximum individual per-token vendor parity across all `454` real tokens (`7` contexts)**, censusing **all `64` decoder layers (`496` tower projections)** of retained `WHOLE-0T` Arm `C` uncovered **`13.34x` higher Tier-0 weight-norm $\operatorname{KL}(w \| q_W)$ in Full-Attention (`0.032281 nats`, surging to `0.08883` in `L48..L63` and `0.12416` in Shard-18 `mtp.0`) than SwiGLU MLPs (`0.002419 nats`)**, the 3-tier `Tier-0 -> Tier-1 -> Tier-2` cascade **skipped `4 / 10` isotropic GDN/SwiGLU boundaries at `0.00–0.01 ms` zero backward cost** while routing and improving all `6 / 6` Full-Attention & MTP boundaries (`M03 L23 Attn` `1.683x`, `M04 L23 Full` `1.228x`, `M07 L27 Attn` `1.085x`, `M08 L31 Attn` `1.135x`, `M09 MTP0 Attn` `1.285x`, `M10 MTP0 Full` `1.221x`), **cold two-sided `WRPR\x01` (`4-bit + rank-32 INT8` = `2,900,119 B`) on real vendor `L23 v_proj` cut 356-token attention error `2.8980x` vs Uniform 4-bit (`0.207015 -> 0.071433`) AND beat Uniform 5-bit (`0.088596`, `3,358,741 B`) while saving `13.65%` bytes**, converged Block Subspace SVD across the 6-layer causal chain `L22 -> L23 -> L24 -> L25 -> L26 -> L27` measured **`69.85°–89.89°` adjacent principal angles** and **`405.8x` submultiplicative Jacobian damping ($\sigma_1(J_{22\to 27}) = 6.58482$ vs naive product `2,672.446`, ratio `0.002464`)** with recursive downstream pullback $G_{22\to 23}$ improving `L23`-output 3-bit allocation, and **holomorphic $\sum z_j^2$ complex-step hit `1.22e-16 .. 6.33e-15` across all `21` 7-context/cross-token probes, `5` direction classes (incl. pure radial), and `10` sub-operator boundaries (`S01..S10`)** vs `0.653–0.836` naive $|z|^2$ failure up to exact branch radius $h_\star = 1.00000055$. ([VERDICT QWEN38-MULTILAYER-KL-ATLAS-0-SUBSPACE-TRANSPORT-0-AND-HOLO-ATLAS-1](RESULTS.md#L89166 "id:2026-12-12-verdict-qwen38-multilayer-kl-atlas-0"); extends [VERDICT AMGM-ISOPERIMETRIC-0-BUTTERFLY-0-AND-QWEN38-PARITY-HYBRID-HOLO-1](RESULTS.md#L89043 "id:2026-12-11-verdict-amgm-isoperimetric-0-butterfly-0").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Exact `Fraction` **Simplicial CAD + Bernstein–Farkas Positivstellensatz** (`2,366` boxes + `1,749` affine-dual Bernstein triangles) certified **`19 / 34` Stage-3 bilinear 1-layer $p = 3$ width-2 ReLU orbits (`26,268 / 26,565 = 98.8820%` total cones, `310 / 325` orbits, `0` strict witnesses)** while re-verifying the cold `120 B` 2-layer shared-embedding `WRLU\x01` witness (`9/9`) and isolating the exact **projective blow-up corner obstruction ($w_1 = 0, w_2 = 0, w_1 = w_2, \det[w_1, w_2] = 0$ where $z^\star = 0$)**; 7-family $p = 17$ embedding separated `80 B` 2D circular (`kappa = 1.0`, `100%` disc), **`6-bit` noise-immune `F4b` 16D Hadamard/Simplex ECC (`margin = 8.5`, `100%` at $\sigma = 0.05$)**, and `3 B` $\mathbb{Z}_{17}$ from `0%`-discoverable 1D phase-cosine & width-3 ReLU (`kappa = 26,636.3`); root-clustering-free **Companion-Matrix Quotient `WQOT\x02`** (`1.00x` byte parity = `254 B` framed / `240 B` raw vs active-mode spectral, exact Yun `[2, 3]`, `mpmath.iv` Jordan width `1.915e-32`) beat `WQOT\x01` **`127,974x` at $\Delta\lambda = 4\times 10^{-4}$ (`1.34e-14` vs `1.72e-9`)** and hit **`6.51e-15`** at defective $\Delta\lambda = 0$ ($\kappa_2(V) = 3.45\times 10^{31}$); **$n = 8{,}192$ sparse Jacobi-BiCGSTAB Adjoint-Tangential `IRKA`** (`863 B` cold `WMOB\x01` = **`379.7x` compression**, `2.0` iters/solve, `0.0` cold diff) beat Primal RK **`1.47x`** at **`97.4x` per-query speedup** with **finite wall break-evens `Q*_wall = 43` and `K*_wall = 6`** and strict `Sym` accretivity `0.3580 >= 0.33 > 0` (`||exp(-tau T_red)||_2 <= 0.9309` vs `17.158x` Hurwitz transient growth); and autonomous coprime $\mathbb{Q}[x, a]$-GCD degree lower bounds + exact Sturm pole guards achieved **`11.67x` fewer expansions and `4.71x` net wall speedup over Dijkstra** while catching inter-grid pole $24x - 25 = 0$ and degree-25 nodal aliases. ([VERDICT CAD-MOD3-2-ROBUST-EMBED-0-EXACT-QUOTIENT-0-LARGE-IRKA-0-AND-BOUNDS-0](RESULTS.md#L89180 "id:2026-12-12-verdict-cad-mod3-2-robust-embed"); extends [VERDICT PERIODIC-WIDTH1-0-RELU-RANK2-1-AND-WIDTH-PRECISION-TRADEOFF-0](RESULTS.md#L89028 "id:2026-12-11-verdict-periodic-width1-0-relu-rank2") and [VERDICT EXACT-OPERATOR-QUOTIENT-0-IRKA-TANGENTIAL-1-AND-COMMUTANT-DISCOVERY-1](RESULTS.md#L89057 "id:2026-12-11-verdict-exact-operator-quotient-0-irka").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Across `12` tasks (`100%` of blind probe costs charged: live-timed discovery probes on `T01..T03, T05..T07` and modeled `1.05x–1.35x` probe multipliers on `T04, T08..T10`), observation-inferred **law-induced optimization geometry** discovered FFT (`15.9x`), log-coordinate AM–GM KKT (`21.5x`, `8.88e-16` err), **$S_{32} \to 1\text{D}$ quotient (`274.9x` over L-BFGS)**, pullback $J^\top W J$ Gauss–Newton (`12.8x`), Kronecker (`19.5x`), and Walsh–Hadamard (`81.5x`) solvers while **auto-abstaining to CG on well-conditioned dense `T05` (`r_q = 1.02`, avoiding `2.45x` $O(n^3)$ Newton loss)** and **escaping spontaneous $S_4$ symmetry-breaking saddles via $\lambda_\perp = -0.6154 < 0$ (`T12`)**, alongside $M = 1..4$ metric amortization and `6 / 6` limit counterexamples; port-Hamiltonian `(J - R) grad H` preserved $R = 0$ quartic energy (`0.00174` vs `2.93e15` Euler), accelerated $\kappa = 100$ heavy-ball **`2.38x`** (`252` vs `600+` steps) at critical $\gamma_\star = 2\sqrt{\lambda_{\min}}$, and established the rank-deficient $R$ LaSalle limit-cycle fence (`1.000` undamped norm); under a shared noisy oracle, **14-query D-optimal Fisher beat random `49.8x` (`0.01039` vs `0.51738` RMSE)**, 10-query disagreement hit `100%` Runge-vs-`Poly4` ID, and **`153`-query active `mod 17` orbit completion (`100%` vs `76.1%` cosets) lifted unobserved-pair accuracy `67.06% -> 85.00%`**; enforcing a shared common-observable contract (`raw x_{t+1} in R^8`, `0` target rescaling, `0` directional EM seed) shifted raw-$x_{t+1}$ NLL ANOVA variance to **`99.72%–99.96%` head calibration** while `common_z_next` probe RMSE ranked encoder sufficiency; and `64 B` local Horner beat a `16 MB` DRAM LUT **`2.63x`** alongside **`13.0x` Hong–Kung GEMM traffic reduction**. ([VERDICT LAW-GEOMETRY-0-PORT-HAMILTONIAN-0-ACTIVE-ID-0-JEPA-2-AND-SCALING-0](RESULTS.md#L89193 "id:2026-12-12-verdict-law-geometry-0-port-hamiltonian"); extends [VERDICT FACTORIAL-JEPA-1-PREDICTIVE-OP-0-CERTIFIED-SEARCH-1-DAG-1-AND-WIMP-1](RESULTS.md#L89070 "id:2026-12-11-verdict-factorial-jepa-1-predictive-op").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Scoped Phase L reconciliation (`AMENDMENT PHASE-L-RECONCILIATION-2026-12-12M`, all `77 / 77` prior December JSON receipts bit-identical, universal "iff" narrowed to a cost-charged decision synthesis), **Foundations AF–AI** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§34–37, `mpmath-80` residuals `<= 3.37e-80`), and **`16 / 16` new Phase M Lean 4 (`v4.33.0-rc2`, `14.67 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, standard Lean axioms only) theorems** (`PM_CERT_1..16`) lifted cumulative formal verification to **`96 / 96` machine-checked propositions**; repairing nonmonic linear `|c_1| == 1` and multi-fiber rational AST lower bounds (`1 - x` actual cost `4` vs Phase L `LB 7 -> 4`; `(1-x)/x`, `2+1/x`, `x+1/x` `11`) achieved **`0` admissibility violations across all `423,968` exhaustively enumerated AST trees up to cost `<= 11`** (vs `25` violations at cost `<= 9` in Phase L), joint 2D bivariate Bernstein patch subdivision + boundary/cross-hair Sturm certification caught the parameter-moving pole `x - a + 1` missed by both 25-pt sampling and fixed-`a = 2` Sturm while delivering **`3.08x` net search wall speedup (`5 / 6` certified stops)**, unequal-group `[n=(2,3), s^2=(5,4), B=3]` verified marginal-greedy suboptimality (`14.5` vs `13.0` exact DP) alongside an equal-error Horner-vs-LUT frontier (`3.40x–512.06x` byte savings, crossing over to L1 LUT latency at `<= 1e-7`), and `FUNCTIONAL-INFORMATION-QUOTIENT-0` proved strictly injective full-rank ranking reversals (`||e1|| = 0.5 < 5.0` yet `||J e1|| = 10.0 > 1.0`), a `24 B` quotient representation beating `32 B` full-param `INT8` by **`152,447x`** on task error despite `88.86%` parameter error, and Shannon separation ($I(\Theta; Q_1) = 1.0 < 4.0 = I(\Theta; Q_2)$ with $I(T(\Theta); Q_1) = 1.0 > 0.0 = I(T(\Theta); Q_2)$). ([VERDICT PHASE-M-RECONCILIATION-0-FUNC-QUOTIENT-0-BOUNDS-1-AND-LEAN-96](RESULTS.md#L89264 "id:2026-12-12-verdict-phase-m-reconciliation-0-func"); [AMENDMENT PHASE-L-RECONCILIATION-2026-12-12M](RESULTS.md#L89207 "id:2026-12-12-amendment-phase-l-reconciliation-2026-12"); extends [VERDICT PHASE-L-RECONCILIATION-0-KL-ALLOC-0-PUISEUX-CLASS-0-AND-LEAN-80](RESULTS.md#L89141 "id:2026-12-12-verdict-phase-l-reconciliation-0-kl").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Hierarchical partition refinement obeyed the **Weighted KL Partition Chain Rule** $\operatorname{KL}(w_{\text{fine}} \| q_{\text{fine}}) = \operatorname{KL}(W \| Q) + \sum_g W_g \operatorname{KL}(w(\cdot|g) \| q(\cdot|g))$ (`2.22e-16` `fp64` / `1.32e-81` `mpmath-80`), where across all **`677` variable-depth dyadic trees** Bottom-Up Bellman Tree-DP (`38.5625` distortion, `b_net = 1.076564`) matched the exhaustive continuous global optimum identically and **beat Myopic 1-Step Top-Down Greedy (`496.40`) by `12.87x`** on symmetric bimodal hides while `LCB95` suppressed `N_cal = 4` noise false splits (`0.0` vs `0.05` plugin); cold-subprocess **`WPOL\x01`** (`100%` policy bytes charged) separated `Qwen3.8-27B`'s `24.35B`-parameter `3,968`-subslice weight-norm atlas (`290 B` `P08` RLE+Deflate `0.000%` oracle gap, `1.0129x` mild global weight-norm anisotropy) from `4,096`-block (`65,536`-param) 2D $D_4$-symmetric and broken-symmetry operators where **`48 B` `P03` Chebyshev deg-4 spectral policy won `1.9046x` and `2.1708x` (`0.77% / 1.35%` oracle gap)** while `4,112 B` explicit coordinate maps consumed `12.55%` of the 4-bit budget (`0.937x` degradation on $D_4$!); cold-subprocess **`WRPR\x02`** (`0.0` diff) proved `+7.18 pp` base-to-spectrum non-separability, matched the **`3,509`-candidate exhaustive global optimum to `0.0%` (`2.2476x` task error cut while Frobenius parameter error rose `13.63 -> 15.96`)**, and ran **`3.623x` faster factorized** (`2048 x 2048 r = 16`, `64x` less temporary buffer traffic); and `Y = W X` operator identifiability verified `< 1%` OLS-to-Cramér–Rao match (`11.11x` Tikhonov MSE cut at $\kappa = 500$) plus `89.12%` unexcited 256D parameter non-identifiability from `52` `Qwen3.8 L23 v_proj` calibration tokens. ([VERDICT KL-CHAIN-RULE-0-POLICY-COMPRESS-0-AND-JOINT-PRECISION-RANK-0](RESULTS.md#L89282 "id:2026-12-12-verdict-kl-chain-rule-0-policy"); extends [VERDICT STRUCTURAL-RECOVERY-0-TASK-REPAIR-0-SYM-DECOMP-0-AND-PORTFOLIO-0](RESULTS.md#L89154 "id:2026-12-12-verdict-structural-recovery-0-task-repair").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Strictly read-only `Qwen3.8-27B` causal propagation across `L24..L63` Arm C (`0` writes, `0` `/Volumes/` symlinks dereferenced) matched retained Metal post-`final_norm` dumps to **`3.0e-6` (`98` prefix) and `4.0e-6` (`356` corpus)**, reconstructing Shard-18's native `mtp.fc(concat(pre_fc_norm_emb(e_{t+1}), pre_fc_norm_hid(out_63)))` (`[5120, 10240]`) lifted `MTP0` Tier-2 VJP KL `0.650 -> 0.985` nats and `356`-token mixed-precision gain **`1.2547x -> 1.3264x`**, and **offline forced-VJP counterfactuals across all `14` boundaries (`B01..B14`) proved all `7` previously abstaining `GDN`/`SwiGLU` boundaries max at `1.0167x` (`0.8522x..1.0167x`, degrading on `6 / 7`!) while all `7 / 7` Full-Attention boundaries won (`1.0449x..1.5433x`, geomean `1.2594x`, peaking at `1.5433x` on `L63`)**, allowing `G3/G5/G6` (`Arch-Role`, `Joint Tier-0+Role`, `Uncertainty-LCB95`) to hit **`1.1223x` 14-boundary geomean (`0` false positives, `0` missed wins, `0.118%` regret) in `18.93 s` (`2.75x` faster than Phase L's Tier-1-charged cascade `51.98 s`)**; cold task-weighted `WRPR` (`r = 32`, `2.90 MB` vs `3.36 MB` 5-bit) re-verified **`2.9016x` `356`-token gain on pristine Vendor `L23 v_proj` (beating 5-bit)**, beat 4-bit (`1.237x..1.672x`) and Frobenius SVD across Arm C late **`L51, L55, L59, L63`** and Vendor `MTP0` at **`1.525x` factorized speedup**, and **cut end-to-end downstream `L59..L63 -> final_norm -> Shard-18 lm_head` (`V = 248,077`, `402` tokens) next-token logit KL by `3.9012x` (`6.203e-4 -> 1.590e-4` nats, top-1 agreement `99.254% -> 99.502%`)** while honestly trailing 5-bit (`4.748e-5` nats) on already-W4-floored Arm C layers; and homogeneous all-Arm-C `L58..L63` Two-Sided Golub–Kahan Block Lanczos (`k = 80`) certified **both** forward (`<= 1.27e-14`) and adjoint (`1.62e-5..3.42e-3`) residuals (`60.08°..81.37°` principal angles, near-orthogonal 5-layer interference `joint/diag = 0.9694..1.0172`, joint `r = (26, 22)` `WRPR` cutting `lm_head` KL `3.76x`). ([VERDICT QWEN38-FORCED-ROUTER-1-LATE-WRPR-1-AND-MULTILAYER-INTERFERENCE-0](RESULTS.md#L89297 "id:2026-12-12-verdict-qwen38-forced-router-1-late"); extends [VERDICT QWEN38-MULTILAYER-KL-ATLAS-0-SUBSPACE-TRANSPORT-0-AND-HOLO-ATLAS-1](RESULTS.md#L89166 "id:2026-12-12-verdict-qwen38-multilayer-kl-atlas-0").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Exact `Fraction` **Polar Sector Blow-Up Positivstellensatz** (`195` polar sector blow-up triangles + `900` Euclidean Bernstein triangles, factoring radial $\rho \in (0, 1]$ out of $V_1$-vanishing Cycle-Farkas rows) resolved **all `15 / 15` remaining Stage-3 bilinear orbits (`297 / 297` cones)**, achieving **`26,565 / 26,565` (`100.0%`, `0` uncertified cones remaining) exact-`Fraction` impossibility closure** for 1-layer unrestricted rank-2 width-2 ReLU modular addition on $p = 3$ alongside the `120 B` 2-layer shared-embedding cold `WRLU\x01` positive witness (`9 / 9` exact; $p \ge 5$ fenced); zero-hint blinded ODE singularity analysis matched **`11 / 14` (`78.6%`)** systems (incl. dominant & subleading Fuchsian `t ln t` logarithmic resonances, Airy-Riccati, codim-1 cancellation, Froissart filtering, and `S03` automated $w$-chart continuation **`7.94e-3 -> 8.32e-15` = `9.54e11x`**) while documenting 3 finite-window limits (`S06, S11, S13`); cold **`WMOD\x01`** across 8 modular families on $p \in \{17, 31\}$ proved the **Complete Real Fourier Simplex (`559 / 1,875 B`, margin $p/(p-1)$) achieves near-unit output-logit Fisher conditioning $\kappa_2 = 1.00025$ ($p = 17$) and $1.00085$ ($p = 31$)** with `92.33% / 98.32%` $\sigma = 0.45$ noisy accuracy (vs binary Walsh `6.30 / 39.93`, BCH `16.55 / 627.76`, learned MLP `106.15 / 585,056.8`, and `13 B` symbolic $\mathbb{Z}_p$); and $n = 10$ **Maiorana–McFarland bent functions (`1,024 / 1,024` flat Walsh modes `1/32`, `top-16` Walsh RMSE `0.9922` vs `24 B` exact DAG!)** separated `31.5 us` $O(n 2^n)$ FWHT from Walsh sparsity alongside `5 / 5` blind `64 x 64` structured operator recovery (`2,048.5x` Hadamard/$S_n$). ([VERDICT POLAR-BLOWUP-MOD3-3-BLIND-SINGULARITY-0-FOURIER-SIMPLEX-0-AND-WALSH-0](RESULTS.md#L89311 "id:2026-12-12-verdict-polar-blowup-mod3-3-blind"); extends [VERDICT CAD-MOD3-2-ROBUST-EMBED-0-EXACT-QUOTIENT-0-LARGE-IRKA-0-AND-BOUNDS-0](RESULTS.md#L89180 "id:2026-12-12-verdict-cad-mod3-2-robust-embed").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Under a **`100%` live-timed (`0` modeled multipliers, `0` task IDs) black-box `(f, grad, Hv)` oracle** across 14 tasks vs live CG, L-BFGS, and Dense Newton, `BLIND-LAW-OPTIMIZER-QUALIFICATION-1` discovered `Circulant FFT` (`0.266 ms`, **`16.15x` vs Dense Newton, `22.79x` vs CG, `26.59x` vs L-BFGS**), **cleanly rejected both `eps = 0.05` and micro `eps = 1e-4` broken circulants**, discovered `S_n` black-box projected Newton (`13.33x` vs Dense Newton) & `Jacobi-PCG` (`8.15x`), and **escaped the `f = 64.0` $S_n$ symmetry-breaking saddle (`B05`, where CG and L-BFGS stalled at `grad = 0`) down to `f = 0.2493`** while documenting double-well (`B11`) and non-equivariant stationary saddle (`B14`) limits; across `5 Geometries (incl. Dual Mirror) x 3 Dynamics`, **Structured Woodbury + Critically-Damped Port-Hamiltonian achieved global minimum charged wall time (`0.745 ms`, `10.53x` faster than Dense Cholesky `7.846 ms`)**, cut nonlinear 2L `tanh` MSE **`339.6x` vs GD (`2.28e-4` vs `7.74e-2`)**, and crossed unamortized CG at **$M^\star = 1.87$ (`1.066x` at $M = 2 \to 6.162x$ at $M = 16$, vs Dense `< 0.08x`)**; break-even $Q^\star \approx 6.1 / 12.4 / 24.7$ ($r = 6, 12, 24$) proved **dimension-invariant across $n = 512..8,192$ (`16.25x / 8.02x / 4.03x` at $Q = 100$)** while 2D Kronecker `O(m^3)` Sylvester (`0.525 ms`) beat sparse CG (`17.64x`) and general RKR (`2.95x`); `uint64[8]` `512`-hypothesis version spaces selected `Cost-Normalized InfoGain` (`2.938` vs `5.869` random), symmetric noisy tests exposed `[2/2]` rational CV over-selection on noisy deg-4 polynomials, and **common-mask untied `mod 17` acquisition + 6-pair blind commutativity verification lifted known-orbit transpose accuracy `76.56% -> 100.0%` and unseen-orbit generalization `4.69% -> 59.38%` (`+54.69 pp`)**; and `LOCAL`/ergodic $T^2$-alternation fences (`2.83%` vs `0.049%`, DAG cut rank `9 << 289`) paired with 5-level Wolpert (`physics/0004057`) meta-selection showed **bounded meta-selection wins (`L1` 2-probe `32.93` overall, `L2` VoI-stopping `26.50` OOD World 4 vs `51.14` zero-meta `L0` and `63.88` unbounded `L4`)**. ([VERDICT BLIND-LAW-OPT-1-PORT-HAM-1-AMORT-SCALING-0-VERSIONSPACE-0-AND-LOCAL-GLOBAL-0](RESULTS.md#L89325 "id:2026-12-12-verdict-blind-law-opt-1-port"); extends [VERDICT LAW-GEOMETRY-0-PORT-HAMILTONIAN-0-ACTIVE-ID-0-JEPA-2-AND-SCALING-0](RESULTS.md#L89193 "id:2026-12-12-verdict-law-geometry-0-port-hamiltonian").)

- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase M reconciliation (`AMENDMENT PHASE-M-RECONCILIATION-2026-12-13N`, all `82 / 82` prior December JSON receipts bit-identical), **Foundations AJ–AM** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§38–41, `mpmath-80` residuals `<= 2.53e-80`), and **`16 / 16` new Phase N Lean 4 (`v4.33.0-rc2`, `12.94 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, `[Classical.choice, Quot.sound, propext]` only) theorems** (`PN_CERT_1..16`) lifted cumulative formal verification to **`112 / 112` machine-checked propositions**; packaging the complete exact-rational witness container **`WCRT\x01` (`58,418 B`, SHA-bound)** and replaying **`26,565 / 26,565` unordered 1-layer $p = 3$ width-2 ReLU cones (`17,026` Stage-0 + `9,539` $G_{72}$-mapped across `325 / 325` orbits: `264` Stage-1, `27` Stage-2, `34` Stage-3 with `22,254` boxes, `403` Euclidean Bernstein & `693` polar blow-up triangles) in a standalone cold pure-`Fraction`/integer subprocess (`0` `numpy`, `0` `float`, `0` LP, `8 / 8` adversarial mutations rejected fail-closed)** settled **$d_{\min}(3) = 3$** under `h(a,b) = ReLU(u_a + v_b) in R^2 + W h + b` (`PN_CERT_14, PN_CERT_16`), while streamed Burnside $|G_{400}| = 400$ orbit counting on $p = 5$ enumerated **`329,462` realizable $5\times 5$ patterns (`54,272,769,453` pairs, `96.2630%` Stage-0 kill $\to$ `10,148,453` exact $G_{400}$ orbits, `1,743` 1D/bypass orbits proved impossible, `0` counterexamples at `19/25 = 76.0%`, `2 <= d_min(5) <= 3` honestly open)**; predictive forward-KL obeyed $\min_D \mathbb{E}[\operatorname{KL}(p(\cdot\mid X) \| D(Q(X)))] = I(Y; X \mid Z)$ (`<= 5.27e-82`, `PN_CERT_4`), explicit-basis-charged **`WFQT\x01`** lost honestly to precomputed output at $K \in \{1, 4\}$ (`825 B` vs `157 B` at $K=1$) before **crossing over and amortizing at $K = 16$ (`1,185` vs `2,077 B`) and $K = 64$ (`2,337` vs `8,221 B` precomputed & `65,536 B` FP32 = `28.04x` smaller, `11.84x` speedup; depth-4 quotient chain `1.76e-13`, `14.49x`, `PN_CERT_5`)**, and centered regular-simplex group equivariance enforced exact positive-spectrum Fisher isotropy $F = \frac{1-(\alpha-\beta)^2}{p-1}I_{p-1}$ (`<= 5.60e-82`, `PN_CERT_6`, Schur $\mathbb{R}/\mathbb{C}/\mathbb{H}$ $m=1$ $\kappa_+ = 1.000$ vs $m=2$ `1.1494`, skewed prior `2.0238`, and off-lattice partial Fourier `20.48`). ([VERDICT PHASE-N-RECONCILIATION-0-MOD3-REPLAY-1-FUNC-RD-0-AND-LEAN-112](RESULTS.md#L89398 "id:2026-12-13-verdict-phase-n-reconciliation-0-mod3"); [AMENDMENT PHASE-M-RECONCILIATION-2026-12-13N](RESULTS.md#L89340 "id:2026-12-13-amendment-phase-m-reconciliation-2026-12"); extends [VERDICT PHASE-M-RECONCILIATION-0-FUNC-QUOTIENT-0-BOUNDS-1-AND-LEAN-96](RESULTS.md#L89264 "id:2026-12-12-verdict-phase-m-reconciliation-0-func") and [VERDICT POLAR-BLOWUP-MOD3-3-BLIND-SINGULARITY-0-FOURIER-SIMPLEX-0-AND-WALSH-0](RESULTS.md#L89311 "id:2026-12-12-verdict-polar-blowup-mod3-3-blind").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Upgrading `WPOL\x01` to zero-mutation **`WPOL\x02`** (`0` post-decode sensitivity edits) achieved **`0 / 121,600` cold-subprocess group mismatches, `30 / 30` strict budget compliance, and `0.0` distortion drift** across `24.35B`-param `Qwen3.8-27B` (`3,968` subslices) and `4,096`-block 2D $D_4$/spiky operators (`211–220 B` `P08` RLE `1.852x / 2.125x` & `69–84 B` `P03` Chebyshev `1.815x / 2.021x` vs `4,110 B` explicit map `0.938x / 1.074x`) alongside **`0 / 825` unscreened `WRPR\x02` Eckart–Young–Mirsky lower-bound violations**; across `12` held-out Family-B symbolic tasks (`4` bivariate, `4` rational, `4` deceptive traps) and `10` search arms (`100%` of disjoint univariate Family-A `86.17 ms` training + `877.62 ms` neural inference wall time charged), **disjoint-trained policy+value + admissible `[L, U]` Branch-and-Bound (`S10`, `PN_CERT_10, PN_CERT_12`) solved and certified `12 / 12` (`at_termination = 0`, tighter $n=25$ anytime gap `1.50` vs `2.50`, `4 / 4` deceptive traps in `123.0` vs `650.0` greedy Best-First expansions = `5.28x` fewer)** while sharp analytical $A^\star$ (`S05`, `93.83` exp, `2,213.0 ms`) slightly beat `S10` (`97.50` exp, `2,778.7 ms`) in aggregate wall time on `cost <= 12` ASTs (`1,494,823,560` syntactic ASTs at `cost <= 18`, `13.22x` DAG collapse at `cost <= 9`, and **`210,066,388,901` depth-6 partition trees covered in `127` DP nodes in `385.04 us` = `1.654e9x` ratio**); `[LCB, UCB]` KL intervals separated **`3 / 3` epistemic split regimes** (`NO_STRUCTURAL_ADVANTAGE`, `ADVANTAGE_UNMEASURED_NEEDS_CAL` at $N=4 \to$ certified at $N=64$, `ADVANTAGE_UNECONOMICAL_AFTER_META`); and **`100%` live-timed & cold-byte-charged meta-selection (`M4` Sequential VoI Stopping)** achieved minimum combined time+bandwidth cost (`1.1510` at $Q=1$, `46.12 B` vs `76.75 B` fixed Chebyshev `M1`, `1.58x` faster than Fit-All `M6`). ([VERDICT WPOL-COLD-PARITY-1-LEARNED-SEARCH-0-KL-UNCERT-1-AND-LIVE-META-1](RESULTS.md#L89416 "id:2026-12-13-verdict-wpol-cold-parity-1-learned"); extends [VERDICT KL-CHAIN-RULE-0-POLICY-COMPRESS-0-AND-JOINT-PRECISION-RANK-0](RESULTS.md#L89282 "id:2026-12-12-verdict-kl-chain-rule-0-policy").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Locally optimal 4-bit quantization of ill-conditioned factors $B A$ (`10.2% / 10.3%` local errors) collapsed to **`76.87%` composed task error (`PN_CERT_7`)** whereas **zero-overhead absorbed `G7_Task_Weighted_Hadamard_Joint` (`2,304 B`, `0` extra FLOPs) cut composed error `8.922x` (`8.62%`; `400 B` Kronecker generator `0.0375%`)**, nonlinear transformer gauge tests verified `RMSNorm`/`RoPE` $SO(2)$/SwiGLU/`GQA`/residual-stream admissibility, and byte-charged shared generators won **`2.822x` (`C1`) and `1.679x` (`C2` permuted twins) while losing honestly (`0.792x`) on `C3` parameter-close Jacobian-opposite traps**; exact 24-layer VJP pullback on locally cached `Qwen2.5-0.5B-Instruct` (`84` groups across `L2, L12, L22`) across 4 input families + rare spikes found **`95.535%` rank-1 $G_{\text{shared}}$ energy (`98.727%` on `Qwen3.8 L23`)** with **static `Minimax_DRO` maximizing worst-family gain (`3.5969x`)**; right-closed $(80, 88)$ Two-Sided Golub–Kahan Lanczos drove `Qwen3.8 L59, L60, L63` **adjoint singular residuals to `5.21e-15 .. 1.08e-14`**, the **complete `5 x 5` unnormalized `L59..L63` error Gram matrix $K_{ij}$** verified `PN_CERT_8` coupling-cut bounds (`|cos_ij| <= 0.0594`), isolated `L23 v_proj` execution across $T \in \{1..356\}$ confirmed **factorized `W_q x + U(V x)` (`2.90 MB`, `0.935%` err) beats `Packed 5-bit` (`3.36 MB`, `1.181%`) at `1.060x–1.089x` single-GEMM latency and `1.580x–11.006x` faster / `460x–163,840x` smaller workspace than `20.97 MB` dense rematerialization**, identical-layer `L23` full-layer `WRPR r=32` beat 5-bit on **BOTH pristine Vendor `BF16` (`0.887% < 1.134%`) AND Arm `C` (`0.750% < 0.952%`)** (absent Vendor `L51..L63` shards kept banked), and uniform architectural `1.0 + w` `Qwen3NextRMSNorm` cut `MTP0` token-$t+2$ NLL **`2.4476 -> 1.6854` nats (`63.84% -> 66.67%` top-1)**. ([VERDICT COMPOSITIONAL-GAUGE-0-INPUT-GEOM-0-ERROR-GRAM-0-AND-QWEN-PROV-2](RESULTS.md#L89432 "id:2026-12-13-verdict-compositional-gauge-0-input-geom"); extends [VERDICT QWEN38-FORCED-ROUTER-1-LATE-WRPR-1-AND-MULTILAYER-INTERFERENCE-0](RESULTS.md#L89297 "id:2026-12-12-verdict-qwen38-forced-router-1-late").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Blind unsupplied-family discovery across `11` cold executable families compressed all `5` structured archetypes **`12.37x–136.93x` vs `2,054 B` FP16 table** (`15 B` Boolean bilinear circuit on 10-bit bent vs `>= 0.8995` spectral RMSE, `58 B` Padé, `20 B` iterated DAG, `18 B` $\mathbb{Z}_{31}$ character, `166 B` Kronecker) while **honestly abstaining (`1.0x`) on `SplitMix64` PRNG**, and verified $I(\Theta; Z) = I(T(\Theta); Z) + I(\Theta; Z \mid T(\Theta))$ (`PN_CERT_13`, `0.0` residual across `5` contracts $\times$ `3` regimes over `2,048` instances: **`8 B` discovered executable law generator retains `6.0 b` task understanding + `0.0 b` nuisance with `0.0` ID/OOD/counterfactual RMSE** vs `11.0 b` / `0.727` OOD on tables and `1,330.8` OOD on deg-6 poly); **zero-analytical-init, zero-hardcoded-RHS chain-rule ODE chart switching** $w_{\text{sw}} = (\sigma y_{\text{num}}(t_{\text{sw}}))^{1/\hat{\alpha}}$ (`PN_CERT_15`) delivered **`793,730.99x` gain on `CS3` (`S03`), `70,156x` on `CS2`, `23,856x` on `CS1`, and `527.8x` on subleading-perturbed `CS5`** while flagging wrong-exponent `CS6` (`7.98x` stiffness) and abstaining on regular `CS7/CS8`, and reciprocal-rate curvature $\dot{\tau}_{\text{inv}} = 1 - y y''/(y')^2$ + derivative-reversal blow-up step rejection achieved **`18 / 18` (`100.0%`) exact blinded singularity classification** (resolving `S06` double-pendulum canonical momentum $C^{0, 1/3}$, `S11/S18` essential blow-up, and `S13/S16` coupled $q=5,3$ Puiseux); 1-HVP Secant/VoI triggers beat every-step rebuild & stale PCG across Davis–Kahan $\delta_{\text{gap}} \to 0$ crossings & shocks, reconciled `B05` `(32,32)` `f=0.0` global vs `(31,33)` `0.2493` local min, `B14` Lanczos `f=0 -> -2.0` saddle escape, & randomly permuted `LOCAL` cycle IDs (`0.0%` zero-conflict at $n\ge 16$), and proved exact minimal probe counts $k_{\min}(\mathcal{F})$ (`PN_CERT_11`) across `8 / 8` families including the **3D Cayley–Hamilton centralizer kernel raising `I_4 ox B + A ox I_4` (`31` DOFs on $\mathbb{R}^{16}$) from naive `2` to $k_{\min} = 3$** alongside `1 JVP + 1 VJP` rank-1 outer-product recovery (`4.06e-15`) and active competing-hypothesis boundary probing (`3.679` vs `0.0` passive). ([VERDICT BASIS-VS-COMP-0-BLIND-CHART-1-COUPLED-ODE-1-CURV-TRACK-0-AND-GEN-0](RESULTS.md#L89449 "id:2026-12-13-verdict-basis-vs-comp-0-blind"); extends [VERDICT POLAR-BLOWUP-MOD3-3-BLIND-SINGULARITY-0-FOURIER-SIMPLEX-0-AND-WALSH-0](RESULTS.md#L89311 "id:2026-12-12-verdict-polar-blowup-mod3-3-blind") and [VERDICT BLIND-LAW-OPT-1-PORT-HAM-1-AMORT-SCALING-0-VERSIONSPACE-0-AND-LOCAL-GLOBAL-0](RESULTS.md#L89325 "id:2026-12-12-verdict-blind-law-opt-1-port").)
- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  Under bounded selective HTTP-`Range` tensor slice acquisition (**`1,097.04 MiB = 53.566%` of the `2.0 GiB` ceiling, `155` SHA-256-logged slices in gitignored `checkpoints/kimi_phase_n_2026_12_13/`, `0` complete Kimi shards, `0` remote code execution, fenced strictly to analyzed operator slices**), cross-scale analysis across `SmolLM2-135M`, `Qwen2.5-0.5B`, `Qwen3.8-27B`, `Qwen3-30B-A3B`, `Kimi-K3 (2.8T)`, and `Kimi-K3.1-Pro (2.8T)` (`30` operators) demonstrated that spectral concentration and sensitivity KL follow **architectural factorization and quantization provenance rather than scale alone**: `Kimi-K3 L44` factorized KDA forget gate `f_b @ f_a` (`0.457%` normalized stable rank, `0.6056 nats` block-128 KL), `Kimi-K3 L43` factorized `MLA kv_b @ kv_a` (`6.239%` rank, `0.1537 nats` KL), MoE routers (`Qwen3-30B`: `1.692%` rank, `5.749x` Hadamard-128 crest cut; `Kimi-K3 [896, 7168]`: `2.531%` rank, `2.080x` crest cut), and `K3.1-Pro DSA Indexer` (`wq_b: 3.936%` rank; `weights_proj [32, 7168]`: `4.007x` Hadamard crest cut, `1.635x` `WRPR` gain) exhibit sharp low-rank/outlier anisotropy, whereas **`Kimi-K3`'s `LatentMoE` bottleneck (`routed_expert_down_proj [3584, 7168]`: `25.735%` stable rank vs `24.983%` Marchenko–Pastur Gaussian) pre-extracts the shared cross-expert projection architecturally**, leaving all `12` complete QAT OCP `MXFP4` (`E2M1 + E8M0`) routed experts (`36` matrices across `w1, w2, w3`: `23.42%–24.91%` sub-1024 rank across `L3/L43` [`23.61%–24.54%` full `L43 e0`] vs `10.96%–14.10%` late `L92 w1` specialization, **`3.749–3.769 / 4.0` bits `E2M1` nibble entropy**, `0.94–1.00x` Hadamard crest ratio) with only **`1.182x` (`w1`) / `1.303x` (`w2`) same-layer and `1.044x` cross-layer top-32 overlap above random (vs `3.696x` in full-dim `Qwen3-30B-A3B`), causing post-hoc byte-charged shared-factor decomposition to lose honestly (`0.5571x`)**; paired `K3 -> K3.1-Pro` comparison confirmed **`0.9945–0.9985` `BF16` cosine (`0.9979–0.9985` on routers) and `94.03%–94.56%` `E8M0` scale / `69.89%–70.41%` `E2M1` nibble bit-identity** alongside `DSA Indexer` depth specialization (`wk` rank `21.95 -> 25.53 -> 43.03`), and 6-tier provenance controls verified **`0.0` OCP `MXFP4` round-trip idempotence on native QAT `MXFP4` vs `11.55%` cross-lattice (`MXFP4 -> INT4`) mismatch and `1.46x–1.53x` double-requantization error inflation on `BF16`**. ([VERDICT CROSS-ARCH-ATLAS-0-KIMI-K3-K31-EXPERTS-0-AND-PROVENANCE-0](RESULTS.md#L89464 "id:2026-12-13-verdict-cross-arch-atlas-0-kimi"); extends [VERDICT COMPOSITIONAL-GAUGE-0-INPUT-GEOM-0-ERROR-GRAM-0-AND-QWEN-PROV-2](RESULTS.md#L89432 "id:2026-12-13-verdict-compositional-gauge-0-input-geom").)

- [MECHANISM-CONFIRMED] [REGIME-SCOPED: measured deployment artifacts]
  **Foundations AN–AP** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§42–44, all `87 / 87` prior December JSON receipts bit-identical) and **`12 / 12` new Phase N Addendum Lean 4 (`v4.33.0-rc2`, `3.42 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, `[Classical.choice, Quot.sound, propext]` only) theorems** (`PNA_CERT_1..12`) lifted cumulative formal verification to **`124 / 124` machine-checked theorems**; sweeping 10 arithmetic precision rungs (`BF16 -> 1,024-bit` & exact Kulisch dyadic $\mathbb{Z}[2^{-1}]$) across 6 retained `Qwen3.8-27B` / `Kimi-K3` (`2.8T`) / `Kimi-K3.1-Pro` / `MXFP4` / `SmolLM2-135M` projections measured **`4.66%–10.10%` sequential `BF16` accumulation error** (`10.10%` on `Kimi-K3 LatentMoE K=7168`, `8.01%` on `K3.1-Pro DSA weights_proj K=7168`) collapsing to **`0.0` at `>= 113-bit (Binary128)`** (`49–60` peak Kulisch bits), separated **genuine algebraic nullspace decay** on factorized `Kimi-K3 L44 KDA f_b @ f_a` (rank `8` in `24 x 24`: phantom $\sigma_9 = 4.76\times 10^{-6}$ under `FP32 Gram` $W^\top W$ and $3.15\times 10^{-10}$ under `FP64 Gram` collapsing to **`3.71e-48` at `128b`, `1.25e-86` at `256b`, and `1.03e-163` at `512b` Jacobi**, `PNA_CERT_5`) and `0.0` irrational `RoPE SO(2)` symmetry defect (`>= 53b`, vs `7.20e-6` broken-gauge plateau) from **full-rank `Qwen3.8` `BF16` lattice floors** ($\sigma_{24} = 1.389397971505269\times 10^{-4}$ invariant across `FP64..256b`) and **`0.0`-bit unobserved pre-`BF16` weight recovery at `1,024` bits (`PNA_CERT_7`)**, documented **`16 / 24` `BF16` and `5 / 24` `FP16` (`0 / 24` `FP32/FP64`) near-tie argmax flips** on `Qwen3.8`'s `248,320`-vocab `lm_head` (`min exact dyadic margin = 0.002253`), and verified **GCD-free Kulisch superaccumulation** (`46–56` bits = `6–7 B` on neural rows, `71` bits = `9 B` on `±2^60`, `0.0` diff vs `Fraction`, **`7.37x–15.26x` faster**, `Dot2` `0.0` recovery on `±2^28`, `11`-bit `int32` block-32 `MXFP4` exactness) against **read-only `axiom` C++23 (`69c6c0babffb`, `IV = 11`, `0` writes): `6 / 6` bit-exact `ax::bigint`, `6 / 6` `axiom_sym`, `24 / 24` outward `ax::dyi` (`128..1,024b`), and `16 / 16` `mpmath.iv` nonlinear enclosures (`PNA_CERT_8`)**. ([VERDICT EXTENDED-PRECISION-ORACLE-0-EXACT-DYADIC-0-AND-LEAN-124](RESULTS.md#L89507 "id:2026-12-13-verdict-extended-precision-oracle-0-exact"); extends [VERDICT CROSS-ARCH-ATLAS-0-KIMI-K3-K31-EXPERTS-0-AND-PROVENANCE-0](RESULTS.md#L89464 "id:2026-12-13-verdict-cross-arch-atlas-0-kimi").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Exact task-metric Hilbert error decomposition $\|E_{\text{tot}}\|_G^2 = \|E_{\text{repr}}\|_G^2 + \|E_{\text{exec}}\|_G^2 + 2\langle E_{\text{repr}}, E_{\text{exec}}\rangle_G$ (`<= 3.46e-16` residual across `21` cells, `PNA_CERT_6`) and 5-stage execution telescoping (`0.0` residual) on retained `Qwen3.8-27B` Vendor `L23` confirmed **`BF16 * BF16 -> FP32` elementary product rounding is identically `0.0` (`PNA_CERT_2`)**, proved `BF16` accumulation dominates 2-layer execution error (`4.362%` of `5.263%`, collapsing **`272,980x` to `1.60e-7`** and cutting total execution error **`42.34x` to `0.1243%`** when accumulated in `FP32`), showed `FP32` accumulation saturates `W4` within **`3.00e-8`** of `Exact_Dyadic` (with within-projection 40-block `KL_Waterfill_4Bit` tying `Uniform_4Bit` at `0.155345` and `WRPR_v2_4Bit_Plus_r6` beating `Uniform_5Bit` `0.086015 < 0.087332` in `FP32_Seq` before `BF16_Seq` starvation degrades `WRPR_v2` to `0.108068`) while `BF16_Seq` starvation flips `W8` to `EXECUTION_DOMINATED` (`6.99% > 3.47%`) and degrades `Vendor_BF16` (`7.80%`) **`5.58x` worse than `W8 + FP32_Seq` (`1.40%`)** alongside `1.53%` `L22 GDN` $T = 256$ `BF16` recurrent state drift (`PNA_CERT_12`); and arbitrary-precision holomorphic complex-step (`113..1,024b` vs `1,100b` & `axiom_sym` / 340-digit `SymPy`) eliminated `complex64` ($10^{-45}$) & `complex128` ($10^{-300}..10^{-330}$) subnormal underflow cliffs (**`8.66e-303` at $h = 10^{-400}$ in `mpc-1024b`**), overcame the $O(u_p / h^k)$ higher-order Cauchy root-of-unity contour wall at $k = 10$ (`3.78e-6` `complex128` $\to$ **`5.18e-44` `256b`, `3.22e-91` `512b`, `4.73e-186` `1,024b`**, `PNA_CERT_10`), recovered Phase N `S06`'s double-pendulum $C^{0, 1/3}$ Puiseux `+1/3` exponent to **`1.46e-30` at $t_\star - t = 10^{-20}$** (where `complex128` collapses at $10^{-14}$), and proved `1,024-bit` precision repairs neither $h > R_\star$ branch-cut crossings, algebraic $\frac{1}{2}(z+\sqrt{z^2})$ ReLU branch-cut straddling (`0.37497 != 0.0` at $h = 10^{-6} > |x| = 10^{-10}$, `1.0 != 0.0` at $x = 0$), nor non-holomorphic `|z|^2` radial Cauchy–Riemann defects (**`1.8187215686786795` at `1,024b` vs `1.8187215686786797` `complex128`, `PNA_CERT_11`**). ([VERDICT NUMERICAL-INFO-LOSS-DECOMP-0-AND-ARBPREC-COMPLEX-STEP-ATLAS-2](RESULTS.md#L89522 "id:2026-12-13-verdict-numerical-info-loss-decomp-0"); extends [VERDICT QWEN38-MULTILAYER-KL-ATLAS-0-SUBSPACE-TRANSPORT-0-AND-HOLO-ATLAS-1](RESULTS.md#L89166 "id:2026-12-12-verdict-qwen38-multilayer-kl-atlas-0").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  **Foundations AQ–AT** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§45–48, all `89 / 89` prior December JSON receipts bit-identical, `mpmath-100` residuals `<= 2.86e-101`) and **`14 / 14` new Phase N Precision Addendum II Lean 4 (`v4.33.0-rc2`, `3.084 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, `[Classical.choice, Quot.sound, propext]` only; `PNB_CERT_8` noncommutative-ring Basic Perturbation Lemma and `PNB_CERT_9` 2-term Schur-BPL equivalence depending ONLY on `[propext]`) theorems** (`PNB_CERT_1..14`) lifted cumulative formal verification to **`138 / 138` machine-checked propositions**; lifting arithmetic into dual $\mathbb{A}[\varepsilon]/(\varepsilon^2)$ and hyper-dual $\mathbb{A}[\varepsilon_1,\varepsilon_2]/(\varepsilon_1^2,\varepsilon_2^2)$ rings extracted exact bivariate rational curvature **`3945/13718` (`0.0` diff vs `SymPy`, certified `EXACT` by read-only `axiom_sym` C++23 `IV = 11`)**, hit **`1.453e-16` step-free `FP64` (`12.67 us`) and `3.986e-79` `256-bit` mixed-curvature error** (failing closed at the `ReLU(0)` kink where `Central-FD` diverges `1e4 -> 1e8`), and proved on retained `Qwen3.8-27B L23 SwiGLU` that while scalar task Hessian $H_{\mathcal{L}}$ and Gauss–Newton transported error-Gram $G_{\text{GN}}$ coincide at $\nabla\phi = 0$ (`0.0` diff), under $\nabla\phi \ne 0$ and $J u \perp J v$ (`G_GN = 6.35e-22`) hyper-dual mixed curvature (`0.00249407`, matching `PyTorch HVP` to **`1.739e-16`**, and `-0.05551910` across `L22 GDN -> L23 Attention` to **`4.999e-16`**) cuts finite joint-perturbation ($\varepsilon = 0.18$) loss-prediction error **`287.76x` (`57.17% -> 0.199%`)**; root-of-unity **Cauchy-FFT** verified Bornemann's conditioning-vs-aliasing U-curve ($N = 16 \to 64$ cutting interior $r / R_\star = 0.50$ $k = 10$ error to **`1.432e-14`**, `mpc-256b` rescuing $r / R_\star = 0.01$ to **`3.306e-64`**) and extracted $k = 0..10$ simultaneously **`2,255.82x` faster than repeated PyTorch higher-order autograd (`0.1065 ms` vs `240.24 ms`; `TruncatedTaylorJet` `2.504e-15` in `0.0517 ms`; `Qwen3.8 L23 SwiGLU` `0.386 ms`)**; 1D complex analytic probing verified **`Qwen3.8 L23 RMSNorm`'s direction-invariant branch circle $|z_\pm| = 9.812962572059192$ (`0.0` spread across 5 directions, `PNB_CERT_5`)**, `SiLU`'s **`16.0x` ($= \sqrt{256}$) Hadamard-over-coordinate pole expansion**, composed pole cancellation (`8.88e-16` across $z = 1$, `PNB_CERT_6`), SVD-Padé removal of **`5` spurious Froissart doublets (`6 -> 1`)**, and **`1,722,741.0x`** `[6/6]` Padé improvement over degree-12 Taylor outside $R_\star$; and polymorphic lifting of **cold `PYIR\x01` `MathIR` bytecode (`0` `axiom` edits) across `12` execution algebras** passed `6 / 6` fail-closed domain guards, exposed the `1,024-bit` `0.0`-sample vs `0.08789`-derivative black-box fence, and routed **`16 / 16` (`100.0%`)** queries to minimum-cost valid algebras. ([VERDICT HYPERDUAL-0-CAUCHY-FFT-0-SINGULARITY-ATLAS-0-MULTIALGEBRA-0-AND-LEAN-138](RESULTS.md#L89568 "id:2026-12-13-verdict-hyperdual-0-cauchy-fft-0"); extends [VERDICT NUMERICAL-INFO-LOSS-DECOMP-0-AND-ARBPREC-COMPLEX-STEP-ATLAS-2](RESULTS.md#L89522 "id:2026-12-13-verdict-numerical-info-loss-decomp-0") and [VERDICT COMPOSITIONAL-GAUGE-0-INPUT-GEOM-0-ERROR-GRAM-0-AND-QWEN-PROV-2](RESULTS.md#L89432 "id:2026-12-13-verdict-compositional-gauge-0-input-geom").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Exact-`Fraction` ($\mathbb{Q}$) **Homological Perturbation Theory (`Basic Perturbation Lemma`, `PNB_CERT_8`)** contracted unimodular-$GL(n_k,\mathbb{Z})$-conjugated 4-term chain complexes `dim C = 39 -> dim H = 5` (**`38.75x` sparse rational byte reduction `1,085 B -> 28 B`**, bit-exact SDR & Betti transfer `[1,1,0,1] -> [0,0,0,1]`) and `dim C = 92 -> dim H = 8` (**`32 / 32` exact Maurer–Cartan Betti matches in `0.331 ms` vs `205.018 ms` ambient RREF = `618.84x` per-query speedup, `4.80x` faster including `42.357 ms` SDR build**), while rejecting $(d+\delta)^2 \ne 0$ and singular $I + h\delta$ fail-closed and separating $\rho(h\delta) = 1.35 > 1$ 20-term Neumann divergence (`20,037.68`) from exact direct rational BPL; on 2-term block operators $D = \begin{pmatrix} A & B \\ C & E \end{pmatrix}$, **`(h_0 delta)^2 === 0` unified BPL transfer, Schur complements $A - B E^{-1} C$, and Woodbury updates identically over $\mathbb{Q}$ (`PNB_CERT_9`, plus `9.80x` 32-shift Rational Krylov Schur speedup at `1.964e-3` error)** while proving homology preservation **does NOT preserve Euclidean singular values (`7.66%` $\sigma_1$ shift) or Frobenius norms (`52.30%` shift)**; on a double-punctured planar cell complex (`(35, 58, 22)`, $\chi = -1, \beta = (1, 2, 0)$, Hodge orthogonality `6.66e-16`), **exact Algebraic Discrete Morse / HPT contracted `(35, 58, 22) -> (1, 2, 0)` (`100%` Betti preservation) and low-spectrum Hodge retained $\beta_1 = 2$ (`1.185e-15` harmonic error), whereas Top-SVD truncation of $L_1$ discarded $\ker(L_1)$ and destroyed both topological holes ($\beta_1 : 2 \to 0$, `100.0%` harmonic error)** alongside the `Qwen3.8` $W_{23,q} W_{22,o} \ne 0$ (`0.1252`) non-chain-complex fence; **Boolean-lattice Möbius inversion** (`PNB_CERT_11, PNB_CERT_12`) detected finite nonsmooth `ReLU` 3-way threshold interactions (`+0.10`) invisible to all local derivatives (`0.0` through $K = 10$), recovered all `4,096` subsets of an $n = 12$ quartic FPUT network across all 3 pre-registered sieves (**`33` known-graph clique queries = `124.12x` at `4.44e-16` err, `83` blind downward-closed queries = `49.35x` at `3.89e-16` err, and `99` blind hyper-dual pairwise-graph calls = `41.37x` at `3.89e-16` err**, plus the `1,586`-probe degree-6 parity lower bound), and decomposed retained `Qwen3.8-27B L23`'s `2^5 = 32`-subset 4-bit distortion (`0.022655` = `+0.024521` Order-1 `- 0.001857` Order-2 `- 8.024e-6` Order-3..5, `0.0` residual, with `v_proj x o_proj = -0.002026` `94.84%` linear `ERROR-GRAM` + `-1.045e-4` nonlinear curvature); and the **7-action verification-gated perturbation runtime (`PNB_CERT_14`)** certified **`21 / 21` (`100.0%`, max err `2.84e-5 <= 1e-4`, vs `14.3%` Stale and `28.6%` Unchecked Taylor) at `5.07x` fewer update bytes (`158,808 B` [`155.1 KiB`] vs `804,864 B` [`786.0 KiB`]) and `13.32x` structural 6-regime speedup (`0.251 ms` vs `3.341 ms`; `0.26x` aggregate when uncompiled Python `Dot2` `12.88 ms` is paired against C-BLAS `np.dot`)**. ([VERDICT HOMOLOGICAL-PERTURBATION-0-SCHUR-BRIDGE-0-HODGE-MORSE-0-MOBIUS-0-AND-RUNTIME-0](RESULTS.md#L89588 "id:2026-12-13-verdict-homological-perturbation-0-schur-bridge"); extends [VERDICT HYPERDUAL-0-CAUCHY-FFT-0-SINGULARITY-ATLAS-0-MULTIALGEBRA-0-AND-LEAN-138](RESULTS.md#L89568 "id:2026-12-13-verdict-hyperdual-0-cauchy-fft-0") and [VERDICT BASIS-VS-COMP-0-BLIND-CHART-1-COUPLED-ODE-1-CURV-TRACK-0-AND-GEN-0](RESULTS.md#L89449 "id:2026-12-13-verdict-basis-vs-comp-0-blind").)

- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase N & Precision Addenda I–II reconciliation (`AMENDMENT PHASE-N-RECONCILIATION-2026-12-14O`, all `91 / 91` prior December JSON receipts bit-identical), **Foundations AU–AZ** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§49–54, `mpmath-100` residuals `0.0 .. 5.71e-101`), and **`20 / 20` new Phase O Lean 4 (`v4.33.0-rc2`, `13.99 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, `20 / 20` `#print axioms` checked using `[Classical.choice, Quot.sound, propext]` only) theorems** (`PO_CERT_1..20`) lifted cumulative formal verification to **`158 / 158` machine-checked propositions** — led by **`PO_CERT_1` (general invertible Basic Perturbation Lemma over ANY noncommutative associative unital `[Ring R]` proving all 8 perturbed SDR laws without nilpotency bounds, deriving $\phi = 1 - \delta\psi h$ automatically)** and **`PO_CERT_2` (arbitrary-$N$ inductive nilpotent inverse)**; standalone pure-`Fraction`/integer Modulo-3 replay (`58,418 B` `WCRT\x01`, `26,565 / 26,565` cones, `325 / 325` $G_{72}$ orbits, scoped strictly to 1-hidden-layer additive-embedding ReLU $d_{\min}^{\text{1L-add-ReLU}}(3) = 3$ vs `2L ReLU d=2` `1.0` & `1L cos d=1` `1.0`) verified explicit `G(0,0,0,0) == 0`, `rank_Q == 5` pointedness, **`1,056 / 1,056` direct ray-free $\mathbb{R}^5$ Carathéodory Farkas duals**, and rejected **`12 / 12` adversarial mutations** (`M01..M12`); and charging complete contraction state (`7,622 B` for `d_H + i + p + h` vs `5,673 B` ambient `d`) on `dim C = 92 -> dim H = 8` ($Q = 32$, $h_0\delta_1 \ne 0$) separated **`771.45x` pre-projected reduced updates (`0.274 ms` vs `211.06 ms`) and `49.18x` sparse ambient BPL transfers (`4.291 ms`, `32 / 32` Betti matches) from `0.90x` non-amortizing dense unstructured ambient BPL transfers (`234.50 ms`, $Q^\star = \text{null}$)**. ([VERDICT PHASE-O-SUITE-1-RECONCILIATION-GENERAL-BPL-MOD3-HARDENED-AND-LEAN-158](RESULTS.md#L89665 "id:2026-12-14-verdict-phase-o-suite-1-reconciliation"); [AMENDMENT PHASE-N-RECONCILIATION-2026-12-14O](RESULTS.md#L89606 "id:2026-12-14-amendment-phase-n-reconciliation-2026-12"); extends [VERDICT PHASE-N-RECONCILIATION-0-MOD3-REPLAY-1-FUNC-RD-0-AND-LEAN-112](RESULTS.md#L89398 "id:2026-12-13-verdict-phase-n-reconciliation-0-mod3") and [VERDICT HOMOLOGICAL-PERTURBATION-0-SCHUR-BRIDGE-0-HODGE-MORSE-0-MOBIUS-0-AND-RUNTIME-0](RESULTS.md#L89588 "id:2026-12-13-verdict-homological-perturbation-0-schur-bridge").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Isolated C++23 (`clang++ -std=c++23 -O3 -mcpu=native -framework Accelerate`, read-only `axiom` C++23 `ax::bigint` linked, `0` `axiom` edits) superaccumulator microbenchmarks across 11 fixtures accelerated **`Stack 640b Kulisch` `70.96x` over Python Kulisch (`96.22 us` vs `6,827.83 us` on `Qwen3.8 K=5120`) and `Pre-Validated __int128` `155.56x` over Python `Fraction` (`77.34 us` vs `12,031.25 us` on `Kimi-K3 K=7168`), with `Compiled FMA Dot2` hitting `0.0` RNE error `18.76x` faster (`5.130 us`) than `640b Kulisch`**, caught the zero-final-sum intermediate-overflow trap `[+1, -1, 2^126, 2^126, -2^127] = 0` (`131` bound bits -> `__int128` precheck escalated cleanly to `640b Kulisch`, `PO_CERT_3`) + `253b` subnormal + `803b` dynamic fallback + halfway-even RNE tie + `Inf` fail-closed rejection, and verified **`4 / 4` exact multi-prime signed CRT reconstructions (`0`-bit mismatch, `4 / 4` 1-ULP corruptions caught, insufficient `62`-bit modulus wrap-around rejected, `PO_CERT_4`)**; `Certified_Decision_Margin` achieved `0` false negatives at `2.78x` lower cost than `Always_Exact_Kulisch`, while across **all `402` held-out `Qwen3.8-27B` post-`final_norm` tokens and all `248,077` live (`248,320` physical) `lm_head` rows (`99,726,954` competitors)** Stage-1 outward IEEE bounds excluded **`99,726,543` (`99.999588%`, `242,644.66x` exact-query reduction)**, escalating **`411` total contenders (`1.0224` mean / `2` max per token, `0` tokens requiring `> 2`)** to Stage-2 Kulisch (`154.65 ms`) and **uniquely certifying `402 / 402` global argmax tokens** (`0` ties, `0` `FP32` BLAS flips, `393 / 402` invariant under $\|\delta h_t\|_2 \le 10^{-4}$, `PO_CERT_5`); and discrete B&B (`20 / 168` configs evaluated) matched the exact `<= 210,000 B` optimum (`9.93x` `BF16_Mul_FP32_FMA` over `BF16_Seq`, `PO_CERT_7` `3 -> 16b` optimal-decoding monotonicity, over-budget continuous rounding `210,480 B` caught) alongside `24..1024b` $e_{\text{struct}}$ separation and `113b` outward `IntervalHyperDual` enclosures (`1.25e-33` width, `3.99x` CSE+8-box tightening, `[3.666e-4, 4.822e-4]` enclosing `4.261e-4` Taylor remainder, `4 / 4` domain/kink guards, `PO_CERT_12`). ([VERDICT PHASE-O-SUITE-2-COMPILED-EXACT-ACC-LOGIT-MARGINS-JOINT-ALLOC-AND-CRT](RESULTS.md#L89678 "id:2026-12-14-verdict-phase-o-suite-2-compiled"); extends [VERDICT EXTENDED-PRECISION-ORACLE-0-EXACT-DYADIC-0-AND-LEAN-124](RESULTS.md#L89507 "id:2026-12-13-verdict-extended-precision-oracle-0-exact") and [VERDICT NUMERICAL-INFO-LOSS-DECOMP-0-AND-ARBPREC-COMPLEX-STEP-ATLAS-2](RESULTS.md#L89522 "id:2026-12-13-verdict-numerical-info-loss-decomp-0").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Flagship A **`CertifiedAdaptiveMathEngine` + cold-subprocess CLI `scripts/adaptive_math_engine_cli.py`** (`0` regime labels in interface; forbidden `"regime"` key rejected non-zero) exercised **all `14 / 14` actions (`A01..A14`, selecting ordinary `FP64` `50.38 us` and conventional dense LU `2.723 ms` when economical) with `14 / 14` (`100%`) sound prospective error bounds** and **`0` false accepts across all `5 / 5` adversarial traps** (`T1` nonnormal unit-eigenvalue matrix concealing `10,050.38` error behind `1e-9` residual & `1e-9` eigenvalue bound -> caught prospectively via $\sigma_{\min}(A)$ SVD bound & solved to `0.0`, `PO_CERT_18`; `T2` 4-probe-orthogonal rank-1 spike; `T3` `C_perp` observable leak; `T4` positive-diagonal $\lambda_{\min} = -0.45 < 0$; `T5` $\rho(h\delta) = \sqrt{2} > 1$ divergent Neumann solved via invertible BPL); passive electrical resistor Kron/Schur reduction (`PO_CERT_19`) across $N \in \{64, 256, 625\}$ ($|T| \in \{4, 8, 16\}$) compressed boundary operators **`256.0x..1,525.88x` (`3.125 MB -> 2,048 B`)**, sped up 64-query sweeps **`14.82x..19.49x` including build (`1,115x..54,491x` eval-only, $Q^\star = 4..5$, Woodbury 16 local edits `1.97x` at `2.45e-15` diff)**, preserved terminal currents, Joule power, and $R_{\text{eff}}$ to `<= 1.39e-14` (`2.22e-16` vs exact `Fraction` `80130468442057/63404779704258`, enclosed in `iv113`), and failed closed on disconnected internal islands; and dynamic 4-hole punctured cubical mesh HPT (`dim C = [48, 82, 35] = 165 -> dim H = [1, 4, 4] = 9`, `3,236 B` full contraction charged) matched **`16 / 16` Betti trajectories and `16 / 16` closed harmonic 1-cycle embeddings** while honestly reporting `0.09x` wall ratio vs direct sparse `165`-D ambient RREF (`936.1 ms` vs `82.6 ms`) due to dense `82 x 82` rational $(I+h\delta)^{-1}$ inversion (whereas Hodge $L_1$ retained `4 / 4` zero-mode holes vs Top-8 SVD `0 / 4`). ([VERDICT PHASE-O-SUITE-3-CERTIFIED-ADAPTIVE-ENGINE-RESIDUAL-RUNTIME-RESISTOR-AND-MESH-HPT](RESULTS.md#L89693 "id:2026-12-14-verdict-phase-o-suite-3-certified"); extends [VERDICT HOMOLOGICAL-PERTURBATION-0-SCHUR-BRIDGE-0-HODGE-MORSE-0-MOBIUS-0-AND-RUNTIME-0](RESULTS.md#L89588 "id:2026-12-13-verdict-homological-perturbation-0-schur-bridge").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Exact conditional predictive information repair $I(Y; X \mid Z) - I(Y; X \mid Z, S) = I(Y; S \mid Z)$ (`PO_CERT_6`, **`0.0` bit residual**, `0.0` bits from redundant/$0$-byte deterministic post-processing) proved across 8 `Qwen3.8-27B L23` side-information mechanisms (`128` empirical tokens, `20 dB` task channel) that **task-projected `WRPR r=3` (`15.12 KiB`) achieves highest byte efficiency (`2.8905 bits/KiB`, `43.70 bits`), beating matched-byte Frobenius SVD (`1.3385 bits/KiB`, `20.23 bits`) by `2.16x` and uniform 5th weight bit (`2.6937 bits/KiB`), while task-nullspace $\ker C_{\text{obs}}$ repair (`15.12 KiB`) recovers `0.0` predictive bits**; Boolean Möbius multi-bit utility (`PO_CERT_8`) verified **`5.30x` pure-XOR synergy gain over 1-bit greedy** (`1.000` vs `0.1887 bit`), **`23,459.12x` rare-spike (`0.78%`) high-exponent MSE criticality** over 3 mantissa LSBs, `+0.5286` `Qwen3.8 L23` `Sign x MSB` synergy, and **`+2.5775 bits` positive Weight$\times$Accumulator Möbius synergy in Shannon predictive log-SNR capacity vs `-0.0006` (`~0`) additive linear MSE**; 3-stage deterministic refinement chains telescoped to **`0.0` bit gap** (`PO_CERT_9`) whereas nonlinear layers exhibited both sub-additive cancellation (`0.000569 < 0.030214`) and super-additive amplification (`0.060265 > 0.030214`, `Transported [3,4,5]` `0.006812` beating `Uniform [4,4,4]` `1.63x` & `Naive LocalNorm [5,4,3]` `7.57x`); the `6 x 6` black-box identifiability frontier (`PO_CERT_14`) verified `0.0` value+1st-derivative Hermite indistinguishability (`3.20` `HyperDual` $D^2$ separation) and `4.90e-16` all-tier black-box gauge unidentifiability; and `Qwen3.8 L23 RMSNorm` paired **`0.0` radial/tangential branch-radius diff (`10.1333757671`) with `401,114.47x` Jacobian sensitivity skew (`PO_CERT_15`)** while `SiLU` paired `0.5 == 0.5` Jacobian norm with `16.0x` Hadamard pole-radius expansion (`1.501e8x` deg-6 Taylor cut, **`20 / 20` prospective Cauchy Taylor selections** `PO_CERT_16`, and the **$\kappa(S)=400$ counterexample where `20x` larger local analytic radius worsens W4 operator error `6.05x`**). ([VERDICT PHASE-O-SUITE-4-CONDITIONAL-INFO-REPAIR-BIT-SYNERGY-BLACKBOX-AND-ANALYTIC-ATLAS](RESULTS.md#L89705 "id:2026-12-14-verdict-phase-o-suite-4-conditional"); extends [VERDICT HYPERDUAL-0-CAUCHY-FFT-0-SINGULARITY-ATLAS-0-MULTIALGEBRA-0-AND-LEAN-138](RESULTS.md#L89568 "id:2026-12-13-verdict-hyperdual-0-cauchy-fft-0").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  Flagship B controlled `75`-run 2-layer `mod 19` transformer emergence laboratory (`d_model = 48`, `L = 2`, `600` steps; `4` task families $\times$ `6` architectures $\times$ `3` paired string-derived seeds `{101, 202, 303}` + `3` random-label memorization controls `97.72%` train / `5.25%` eval vs `5.26%` chance, **strict `exclude=` `0` train/eval prompt overlap** across 3-operand `19^3 = 6,859` triples/task) showed `Joint_Dense` (`0.3412–0.8295` across A–D; `0.6069–0.8295` on shared-alphabet B–D) and `Shared_Trunk_Dual_Head` (`0.4013–0.9975` across A–D; `0.9586–0.9975` on shared-alphabet B–D, lifting anti-aligned `(a+b+c)` vs `-(a+b+c) mod 19` Family-D eval `0.2433` vs `0.1817` `Separate` & `0.1044` `Joint_Dense`) develop **`1.82x–5.33x` (`3.27x–5.33x` on shared-alphabet B–D vs `1.82x–2.14x` on disjoint-alphabet A)** higher cross-task Layer-1 subspace overlap than `Separate_Transformers` (`0.1854–0.1875`, `Matched_MLP` `0.0167–0.0550` eval), and **causally from matched initialization on shared-structure Families A & B, `Shared_Latent_MoE` reduced inter-expert subspace redundancy from `2.1092x` over Haar (`Standard_FullDim_MoE`) down to `1.7477x` (`2.0947x -> 1.6170x` on Family D)**; exact $32$-subset / $24$-permutation chronological replay in `float64` (`PO_CERT_13`) separated **`Contract R1` stateful AdamW (`0.533605` permutation loss spread, Order-2/3 Möbius energies `3.8999 / 2.7020 > 1.4590` Order-1) from `Contract R2` frozen-vector commutativity (`3.0e-15`)** alongside noncommutative `MatrixHyperDual` (`PO_CERT_11`, `2.46e-16` assoc, `0.8017` step-swap commutator, `3.88e-15` 4-step recurrent match); 9-regime interaction mapping (`PO_CERT_10`) verified Error-Gram blindness up to $\rho = 10^{12}$ (`R4` orthogonal tangents `0.00353` `HyperDual` vs `1.0` Gram; `R5` saddle `0.0` `HyperDual`; honest `R6/R9` large-step Taylor remainder `63.35 / 173.19`; `R8` `ReLU` threshold `+0.20` recovered only by Tier-4 Finite Möbius, `1.98x` hierarchy cost cut); and a square-zero cochain complex $d^1 \circ d^0 \equiv 0$ over $\mathbb{Q}$ (`[5, 7, 2]`, $\beta = [1, 1, 0]$) certified `12.28%` harmonic cyclic ordering frustration (fenced against direct Yates Möbius for symmetric subsets). ([VERDICT PHASE-O-SUITE-5-TRANSFORMER-EMERGENCE-LAB-OPT-MOBIUS-AND-INTERACTION-ATLAS](RESULTS.md#L89717 "id:2026-12-14-verdict-phase-o-suite-5-transformer"); extends [VERDICT CROSS-ARCH-ATLAS-0-KIMI-K3-K31-EXPERTS-0-AND-PROVENANCE-0](RESULTS.md#L89464 "id:2026-12-13-verdict-cross-arch-atlas-0-kimi").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Cold-decoded `WRPR\x02` W4 gauge optimization (`PO_CERT_17`) across 8 gauge families on retained `Kimi-K3 L44 KDA` (`r=128`) and `L43 MLA` (`r=512`) proved **pretrained `Kimi-K3` low-rank bottlenecks are already near-optimally gauge-balanced (`1.0066x` & `1.0097x` max gain vs `RightSVD` degradation `0.1393 -> 0.1857` and $\kappa=1600$ adversarial explosion `1,305.7x` to `181.85` at `4.0e-15` unquantized equivalence)** alongside exact `RMSNorm` (`7.50e-16` orthogonal vs `0.7775` `2x`-scale near-$\varepsilon$ break) and `SwiGLU` (`4.14e-16` `up/down` vs `0.0210` `gate/down` break) fences; isolated C++23 packed-nibble `PackedW4(x) + INT8_U(INT8_V^T x)` on `Qwen3.8 Vendor L23 v_proj` read **`2.98 MB` live RAM traffic (`7.03x` less than `20.97 MB` dense `FP32` `BLAS`, `0 B` dense buffer)** and ran **`8.23x` faster than per-call dense rematerialization + BLAS at $T=1$ (`1.251 ms` vs `10.298 ms`, `1.91x` over `PackedW5`)** while crossing over to pre-decoded Accelerate AMX `BLAS` (`0.246..3.276 ms` after `10.54 ms` decode) at larger batches; bounded HTTP-`Range` slice acquisition (**`282.4323 MiB = 13.79%` of Phase O's `2.0 GiB` cap, `0` complete shards**, gitignored SHA-256 manifest) showed late `Qwen3.8` Vendor `BF16` `L51, L55, L59, L63` `v_proj` `WRPR\x02` (`2.98 MB`) cuts `v_proj -> o_proj` 356-token error `19.8%–21.0%` below `W4` while **honestly trailing `W5` (`3.44 MB`) on single-projection `98`-token calibration**, verified **Block-128 Hadamard + W4 improves `Kimi-K3.1-Pro DSA Indexer` (`L3, L43, L92`) top-32 `Recall@32` across all `6 / 6` synthetic probe regimes**, and completed matched-window Kimi audits (`3.3902x` full-matrix `DSA weights_proj` & `1.7385x` `RouterGate` Hadamard crest cuts, `29.67%` full `[1536, 7168]` `MLA q_a_proj` stable rank vs `19.99%` truncated, and `0.1640 > 0.1161` matched-byte cold-`INT8` `LatentMoE` sharing loss); and compiled C++23 Mod-5 screening (`0.363 s`) verified `rank_Q == 9` across **all `329,462` realizable `5 x 5` patterns**, closed **`1,199 / 1,200` (`99.92%`) stratified non-Stage-0 $G_{400}$ orbits at Stage-1 (`24 / 24` re-proved in Python `Fraction` 19-row Bland Simplex, `0` float trust)**, and proved 1D convex-staircase impossibility across all `14,400` $S_5 \times S_5$ permutations (`2 <= d_min^{1L-add-ReLU}(5) <= 3` via `PJ_CERT_1`, within the receipt's `<= 5` empirical width-3..5 envelope, kept strictly honest). ([VERDICT PHASE-O-SUITE-6-COMPOSITIONAL-GAUGE-PACKED-EXEC-KIMI-QWEN-AND-MOD5](RESULTS.md#L89731 "id:2026-12-14-verdict-phase-o-suite-6-compositional"); extends [VERDICT COMPOSITIONAL-GAUGE-0-INPUT-GEOM-0-ERROR-GRAM-0-AND-QWEN-PROV-2](RESULTS.md#L89432 "id:2026-12-13-verdict-compositional-gauge-0-input-geom") and [VERDICT CROSS-ARCH-ATLAS-0-KIMI-K3-K31-EXPERTS-0-AND-PROVENANCE-0](RESULTS.md#L89464 "id:2026-12-13-verdict-cross-arch-atlas-0-kimi").)

- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase O reconciliation (`AMENDMENT PHASE-O-RECONCILIATION-2026-12-15P`, all `97 / 97` prior December JSON receipts bit-identical), **Foundations BA–BF** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§55–60, `mpmath-100` residuals `0.0 .. 1.0001e-100`), and **`16 / 16` new Phase P Lean 4 (`v4.33.0-rc2`, `6.809 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, `16 / 16` `#print axioms` checked using `[Classical.choice, Quot.sound, propext]` only) theorems** (`PP_CERT_1..16`) lifted cumulative formal verification to **`174 / 174` machine-checked propositions** — led by **`PP_CERT_1` (`pp_cert_1_typed_distinct_module_graded_bpl_all_8_sdr_laws`, proving all 8 graded perturbed SDR laws using `R →ₗ[R]` linear maps across 7 distinct left $R$-modules `{C0, C1, C2, C3, H0, H1, H2}` over any noncommutative `[Ring R]` without nilpotency caps, verified over $\mathbb{Q}$ on `[17, 29, 20, 9] -> [1, 3, 2, 1]` with `273` nonzeros in `(h0*del1)^4`)**; repaired `Dot2` (`PP_CERT_5`) via IEEE hardware `fma` (`-ffp-contract=off`) and FMA-free **Dekker–Veltkamp `TwoProd` ($2^{27} + 1$) splitting** recovered `(1 + 2^-27)(1 - 2^-27) - 1 = -2^-54` to **`0.0` error** (`4.91e14x` 64-D cancellation cut `1.332e-15 -> 2.712e-30`) while `CertifiedAdaptiveMathEngineV2` (`CAME_v2` + `scripts/adaptive_math_engine_cli.py`) with exact-dyadic/outward residuals and Varah $\|I - R A\|_\infty \le \eta_{\text{up}} < 1$ inverse defect bounds (`PP_CERT_3, PP_CERT_4`) passed **all `8 / 8` adversarial traps (`0` false certificates, including `3x = 1` with `fl(3 * fl(1/3)) == 1.0` caught at `1.8504e-17` and escalated to `A13` `"1/3"`)** and `11 / 11` decision-atlas cells; and compiled C++23 `FE_UPWARD` outward IEEE bounds (`1/(1 - gamma_5120)_down = 1.00030526894` + subnormal `7.177e-42`, `0 / 64` spot-check violations) across all `402` held-out `Qwen3.8-27B` states and `248,077` live `lm_head` rows (`99,726,954` competitors) excluded **`99,726,543` (`99.999588%`)** at Stage-1, leaving `411` total contenders = **`393` single-survivor tokens (`0` Kulisch dots) + `9` two-survivor tokens (`18` actual exact Kulisch dot products executed in `115.70 ms`)** to uniquely certify **`402 / 402` global argmax tokens** (strictly fenced to fixed-$h_t$ `lm_head` projection fidelity). ([VERDICT PHASE-P-SUITE-1-RECONCILIATION-TYPED-BPL-LEAN-174-CAME2-AND-248K-SOUND](RESULTS.md#L89801 "id:2026-12-15-verdict-phase-p-suite-1-reconciliation"); [AMENDMENT PHASE-O-RECONCILIATION-2026-12-15P](RESULTS.md#L89745 "id:2026-12-15-amendment-phase-o-reconciliation-2026-12"); extends [VERDICT PHASE-O-SUITE-1-RECONCILIATION-GENERAL-BPL-MOD3-HARDENED-AND-LEAN-158](RESULTS.md#L89665 "id:2026-12-14-verdict-phase-o-suite-1-reconciliation"), [VERDICT PHASE-O-SUITE-2-COMPILED-EXACT-ACC-LOGIT-MARGINS-JOINT-ALLOC-AND-CRT](RESULTS.md#L89678 "id:2026-12-14-verdict-phase-o-suite-2-compiled"), and [VERDICT PHASE-O-SUITE-3-CERTIFIED-ADAPTIVE-ENGINE-RESIDUAL-RUNTIME-RESISTOR-AND-MESH-HPT](RESULTS.md#L89693 "id:2026-12-14-verdict-phase-o-suite-3-certified").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Flagship A's exact 4-term predictive excess-loss decomposition $\hat{D}_{\mathcal{F}}(Z) - H(Y\mid X) = I(Y;X\mid Z) + [D_{\mathcal{F}}^\star(Z) - H(Y\mid Z)] + [\hat{D}_{\mathcal{F}}(Z) - D_{\mathcal{F}}^\star(Z)]$ (`PP_CERT_8, PP_CERT_9`, verified to **`4.44e-16` bits across all `63 / 63` = `9` frozen-$Z$ decoders $\times$ `7` regimes** with 100% of decoder bytes `16..2,060 B`, sample count, discovery wall, and evaluation wall charged) separated **irreducible missing information** (`R1`: `1.9994 bits` unrescuable by any decoder `D1..D9`), **decoder-family mismatch** (`R4_XOR`: `0.0` bits lost, `2.000 bits` linear/quadratic/Padé gap unlocked to **`0.0072 bits` by `54 B` `Walsh` and `0.0480 bits` by `42 B` `MathIR`** at $N=64..256$), and **computational discovery hardness** (`R6_LFSR`: `0.0` bits lost yet `1.615..1.732 bits` inaccessible to bounded algebraic decoders vs `0.0958 bits` MLP at $N=2048$), proved **Retention vs. Interpretation dominance and `+1.999637 bits` positive Retention $\times$ Decoder Möbius synergy** (`Linear -> Walsh` `2.000 -> 0.000363 bits` at `0` side bits/query when $Z$ is sufficient vs `+2` missing bits cutting `Linear` to `0.001133 bits` when $Z$ is starved), and showed on **strictly disjoint `Qwen3.8-27B L23` tokens (`180` calibration vs. `222` held-out separated by a `52`-token buffer, `0` overlap, discrete top-1 MIs `3.116..4.836 bits < 7.7944-bit` finite-source ceiling)** that unregularized calibration pseudoinverse `S2a` overfits out-of-sample (`0.08727` cal $\to$ `0.10456` held-out rel-L2) whereas **Tikhonov-regularized task-covariance `S2c` (`+15,468 B`) hits `0.08504` held-out rel-L2 (`0.001775` MSE, `33.39` proxy bits)** — beating Frobenius `S3` (`0.09764`), outliers `S4` (`0.11179`), block-32 `S5` (`0.10179`), frozen-$Z$ linear post-decoder `S6` (`0.69344`), `W4` `S0` (`0.12441`), and $\ker C_{\text{obs}}$ `S7` (`0.0` gain), while honestly trailing `+20,480 B` uniform `W5` `S1` (`0.05500`). ([VERDICT PHASE-P-SUITE-2-COMPUTATIONAL-INFO-ACCESSIBILITY-AND-DISJOINT-CMI-REPAIR](RESULTS.md#L89815 "id:2026-12-15-verdict-phase-p-suite-2-computational"); extends [VERDICT PHASE-O-SUITE-4-CONDITIONAL-INFO-REPAIR-BIT-SYNERGY-BLACKBOX-AND-ANALYTIC-ATLAS](RESULTS.md#L89705 "id:2026-12-14-verdict-phase-o-suite-4-conditional").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Flagship C isolated Apple M3 Pro C++23/ARM64 NEON + MLX `0.31.2` Metal GPU prototypes (`0` production kernel edits, read-only `axiom` `ax::bigint` oracle, `__attribute__((noinline))`/volatile sinks & `mx.eval` on every timed iteration) accelerated **hierarchical block-exponent-bucketed NEON exact superaccumulation `3.19x` pre-packed (`10.415 us` after `5.447 us/row` 1-time scan) and `2.39x` cold (`13.915 us`) over scalar Kulisch (`33.205 us`)** (`64 / 64` bit-exact `Qwen3.8` matches, `11 / 11` adversarial traps), sped up `3.15 MB` (`6.67x` smaller live RAM than `20.97 MB` `FP32`) **ARM64 NEON register-tiled packed `WRPR v3` `2.51x–2.54x` over Phase O scalar C++ (`0.4016 ms` at $T=1$, `5.37x` over per-call remat)** with MLX Metal GPU packed `WRPR` (`0.5115..8.4707 ms`) beating CPU NEON `5.16x–16.95x` at $T \ge 8$ (**while pre-decoded Accelerate AMX `BLAS` `0.2129..3.5126 ms` and native MLX `quantized_matmul` `0.3869..1.4393 ms` honestly retain raw latency leadership**), delivered **`4.44x` CPU NEON fused `RMSNorm` (`1.4658` vs `6.5040 ms`), `1.59x` Metal fused `RMSNorm` (`0.5791` vs `0.9179 ms`), and `2.24x` Metal fused `SwiGLU` (`0.4919` vs `1.1018 ms`; CPU scalar `FP64` `SwiGLU` `0.68x` honest)** fwd+VJP on `[356, 5120]` `Qwen3.8` activations while **orthogonal-split `RMSNorm` VJP (`PP_CERT_11`) cut `PureRadial_Collinear` relative error from `1,890.02` (`189,002%` unfused `BF16`, abs `0.03659` vs `1.936e-5`) to `4.75e-11` (`FP64`) / `0.01715` (Metal `FP32`)** (`<=1.14e-13` adjoint pairing, finite $x=0$ guard) and **tail-safe `SwiGLU` (`PP_CERT_12, PP_CERT_13`) hit `2.37e-66` $z=-120$ derivative error** (`113b` `IntervalHyperDual` 4-jet enclosed, `ReLU` fail-closed), and separated physical pre-loss representation$\times$arithmetic coupling $\Delta_{WA} = y_{11} - y_{10} - y_{01} + y_{00}$ (`PP_CERT_10`, `<=1.11e-16` residual) across near-zero `FP64` linear (`3.32e-6`), moderate `Qwen W4 x BF16_Acc` (`0.1978`), and **super-additive rounding-threshold jumps (`1.5822x > 1.0`)**. ([VERDICT PHASE-P-SUITE-3-FUSED-KERNELS-HIERARCHICAL-SIMD-EXACT-PACKED-WRPR3-AND-COUPLING](RESULTS.md#L89828 "id:2026-12-15-verdict-phase-p-suite-3-fused"); extends [VERDICT PHASE-O-SUITE-2-COMPILED-EXACT-ACC-LOGIT-MARGINS-JOINT-ALLOC-AND-CRT](RESULTS.md#L89678 "id:2026-12-14-verdict-phase-o-suite-2-compiled") and [VERDICT PHASE-O-SUITE-6-COMPOSITIONAL-GAUGE-PACKED-EXEC-KIMI-QWEN-AND-MOD5](RESULTS.md#L89731 "id:2026-12-14-verdict-phase-o-suite-6-compositional").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  Flagship B deconfounded `4,000`-step $\times$ `3`-seed (`{101, 202, 303}`, `n_train = 2,200 / 6,859`, strict `exclude=` `0` overlap) `mod 19` emergence runs across matched unseen triples separated coordinate alignment from functional structure (`Ctrl1` `V_k = 1.0000` false pos at `CKA = 0.0274`; `Ctrl2` `V_k = 0.0812` false neg at `CKA = 1.0000` & `0.9625` Procrustes readout; `Ctrl5` untrained `CKA = 0.9937`; `Ctrl6` `100%`-memorized `RandomLUT` `CKA = 0.8779, V_k = 0.8643` at `3.25%` eval & `0.1125` Procrustes readout; `Separate` diverging to `CKA = 0.2316 / 0.1186` even from identical init while cross-readout jumped `0.1625` direct $\to$ `0.4500` Procrustes [`0.2125 -> 0.7375` s101], vs `Joint_Dense` `CKA = 0.9507` and **`Shared_Latent_MoE` `99.94% ± 0.09%` cutting 3-seed inter-expert overlap `2.850x -> 2.756x` on `B` [`2.988x -> 2.605x` on s101; `3.392x -> 3.164x` at step `2,400`], `4.558x -> 3.083x` on `A`, and `4.470x -> 2.791x` on `D` [vs `1.633x -> 3.648x` on non-grokked unrelated `C`] while re-expanding post-grokking stable rank `11.32 -> 4.02 -> 5.99`**), proved causal discovery of $T_{0,1}(a,b,c) = (a+b)^2 \pm c \pmod{19}$ (`PP_CERT_14`) across the **7-Level Hierarchy** on `Joint_Dense` (**`L1 = L2 = L3 = 1.0000`, honest `L4 = 0.0475` 3-slot $S_{19}$ SA barrier, `L5 = 83.25%` joint counterfactual `(a+b)^2 -> (a+b)^2 + delta` shift across BOTH `T_0` and `T_1` vs `0.50%` random = `166.5x` & `0.00% / 0.25%` `FamilyC` / `MemLUT`, `L6` `P_z` ablation `1.000 -> 0.1275` vs `0.5775` `P_perp`, and `L7` exact `93 B` factored `MathIR` `13,718 / 13,718 = 100.0%`, `2,116.1x` compression**; vs `Shared_Latent_MoE` `L5 = 0.0` at Layer-1 output because `(a+b)^2` forms in Layer-2's `LatentMoE` bottleneck), **closed the 5-link precision feedback loop by showing naive cancelled `RMSNorm` backward (`P5`) prevents grokking across `0 / 3` seeds (`4.23%` eval, `0 / 3` `MathIR`) whereas fused orthogonal-split backward (`P6`) rescues `3 / 3` seeds to `99.23%` (`+95.00 pp`), `78.33%` `L5`, `3 / 3` `MathIR`, and lowest `3.40%` `W4` drop** (while `33.22%`-starved masterless `BF16` `P3` still groks `95.77%`), and verified exact `0.99999936`-cosine / **`3.0033`-slope $O(\eta^3)$ SGD Lie-bracket non-commutativity** (`PP_CERT_15`, vs `0.0191` zero-Hessian stateful Adam) alongside **$\binom{5}{k}$ Möbius normalization inverting raw `k=2 / k=1` sum ratio `1.4374` to `0.7187` per-subset mean (`0.5537 -> 0.3979 -> 0.2294 -> 0.1234 -> 0.0026`)**. ([VERDICT PHASE-P-SUITE-4-CAUSAL-LAW-EMERGENCE-4K-GROKKING-PRECISION-AND-LIE-MOBIUS](RESULTS.md#L89841 "id:2026-12-15-verdict-phase-p-suite-4-causal"); extends [VERDICT PHASE-O-SUITE-5-TRANSFORMER-EMERGENCE-LAB-OPT-MOBIUS-AND-INTERACTION-ATLAS](RESULTS.md#L89717 "id:2026-12-14-verdict-phase-o-suite-5-transformer") and [VERDICT PHASE-P-SUITE-3-FUSED-KERNELS-HIERARCHICAL-SIMD-EXACT-PACKED-WRPR3-AND-COUPLING](RESULTS.md#L89828 "id:2026-12-15-verdict-phase-p-suite-3-fused").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Under bounded HTTP-`Range` slice acquisition (**`98.0957 MiB = 4.79%` of Phase P's `2.0 GiB` ceiling, `0` complete shards, `0` remote code**, gitignored SHA-256 manifest, prior caches read-only) completing `Kimi-K3` & `Kimi-K3.1-Pro` `L43` `LatentMoE` (`post_attention_layernorm -> routed_expert_down_proj -> routed_expert_norm -> MXFP4 Expert -> routed_expert_up_proj [7168, 3584]` + `mlp_res`), climbing the **Compositional Visibility Ladder (`Levels 0 -> 5`)** proved that at **exact byte parity (`4,792,594 B == 4,792,594 B`)**, **`Level 3` complete `7168`-D pathway-weighted `3b + r48` beats `Level 0` unweighted `3b + r48` (`0.18234` vs `0.18476`) and pure `3b` (`0.19391`) on end-to-end `7168`-D block output error DESPITE higher isolated `3584`-D `w2` Frobenius error (`0.20664` vs `0.19811`)** (`up_proj` $\sigma_0/\sigma_{3500} = 5.063$, latent $z_{\text{cal}}$ $\sigma_0/\sigma_{180} = 5.716$; `Level 2` linear `MLA kv_b @ kv_a` `3.97e-15` vs nonlinear `SiLU` fence `0.8995`; `Level 5` `890 / 896` unacquired experts & `2.8T` hidden states fenced); charging `24 B` conditional table headers in $C(A,B) = C(A) + C(B\mid A) + C_{\text{meta}}$ proved **single-checkpoint intra-expert `w1 -> w3` and inter-expert `e0 -> e1` `MXFP4` conditional coding loses honestly (`-53.36%`, `-5.50%`, `-53.56%` net `B` saving, $I \le 0.0035\text{ bits}$)** whereas **cross-version `Kimi-K3 -> Kimi-K3.1-Pro` conditional coding wins `+43.10%` net `B` bytes on `E8M0` scales (`44,764 -> 25,473 B`), `+52.34%` on `E2M1` nibbles (`5,217,607 -> 2,486,872 B`), and `+16.35%` on `up_proj` `BF16`**; and replacing native QAT `MXFP4` (`4.25 bpw`, `17,547,264 B`, `0.0` self-error) with matched-byte uniform `INT4` degraded `Level 3` pathway error to **`0.22410`** (`0.09662` even at `21.68 MB` `INT5`). ([VERDICT PHASE-P-SUITE-5-KIMI-COMPOSITIONAL-VISIBILITY-AND-CONDITIONAL-REDUNDANCY](RESULTS.md#L89855 "id:2026-12-15-verdict-phase-p-suite-5-kimi"); extends [VERDICT PHASE-O-SUITE-6-COMPOSITIONAL-GAUGE-PACKED-EXEC-KIMI-QWEN-AND-MOD5](RESULTS.md#L89731 "id:2026-12-14-verdict-phase-o-suite-6-compositional") and [VERDICT CROSS-ARCH-ATLAS-0-KIMI-K3-K31-EXPERTS-0-AND-PROVENANCE-0](RESULTS.md#L89464 "id:2026-12-13-verdict-cross-arch-atlas-0-kimi").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Charging actual elimination-tree Cholesky fill-in (`nnz(L) = 2.95x..10.90x` lower-$A$) and `12–24 B/nnz` CSR graph storage across `7` passive resistor regimes ($N \in \{64..1024\}$, $|T| \in \{4..160\}$, incl. `|T| = 48`; `CAME_v2` `A10` certified bound `3.365e-16` on `N = 64`) mapped **both sides of the boundary-reduction amortization crossover**: at small $|T|$ (`N = 1024, |T| = 16`), dense Kron (`2,048 B`, `1,193.1 us` at $Q = 500$, `<= 1.12e-14` err) beat `12 B/nnz` CSR (`64,004 B`) and Sparse Cholesky (`397,688 B`, `27,299.7 us`) by **`194.2x` storage and `22.88x` amortized time** (`441.4x` over Jacobi-PCG, while Sparse Cholesky won single-shot $Q = 1$ `291.3` vs `1,171.5 us`), whereas at large $|T|$ (**`N = 256, |T| = 160`**, with **`N = 64, |T| = 48`** also losing storage `18,432 B` vs `3,716 B` CSR & `6,488 B` Cholesky and trailing Cholesky through $Q = 50$ `94.5 > 66.4 us` before crossing over at $Q = 500$ `363.7 < 646.0 us`), dense $|T|\times |T|$ Kron (`204,800 B`, `7,215.2 us` at $Q = 500$) **lost storage to both `12 B/nnz` CSR (`15,620 B`) and Sparse Cholesky (`50,360 B`) and lost $Q = 1..500$ runtime to Sparse Cholesky (`3,799.8 us`), while rank-2 observable terminal rows (`2,560 B`, `0.0732 us/query`, `1,362.9 us` total) restored economy**; and an 8-thread C++23 Mod-5 screener (`0.7358 s`, `rank_Q == 9` across all `329,462` patterns) streamed **`100,000` distinct canonical interior $G_{400}$ orbits (`~40M` pairs)** in `10` SHA-256-sealed `10k` chunks, closing **`99,829 / 100,000` (`99.829%`, `171` Stage-1 survivors)** with **`32 / 32` exported witnesses and all `171 / 171` survivors independently audited in pure Python `Fraction` (`0` float trust, `171 / 171` suffering 2D class-convex-hull collisions `PP_CERT_16` at their central rational ray)** alongside exact `25 / 25` verification of the biasless 3-neuron `(a+b) mod 5` formula while preserving strictly honest **`2 <= d_min^{1L-add-ReLU}(5) <= 3`** (`full ~10.15M-orbit Stage-3 CAD closure for d != 2 explicitly OPEN`). ([VERDICT PHASE-P-SUITE-6-SPARSE-KRON-OBSERVABLE-AMORTIZATION-AND-STREAMED-MOD5-CENSUS](RESULTS.md#L89866 "id:2026-12-15-verdict-phase-p-suite-6-sparse"); extends [VERDICT PHASE-O-SUITE-3-CERTIFIED-ADAPTIVE-ENGINE-RESIDUAL-RUNTIME-RESISTOR-AND-MESH-HPT](RESULTS.md#L89693 "id:2026-12-14-verdict-phase-o-suite-3-certified") and [VERDICT PHASE-O-SUITE-6-COMPOSITIONAL-GAUGE-PACKED-EXEC-KIMI-QWEN-AND-MOD5](RESULTS.md#L89731 "id:2026-12-14-verdict-phase-o-suite-6-compositional").)

- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Additive Phase P reconciliation (`AMENDMENT PHASE-P-RECONCILIATION-2026-12-15Q`, all `103 / 103` prior December JSON receipts & `1,228` locked receipts bit-identical), **Foundations BG–BL** (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§61–66, `mpmath-100` residuals `<= 7.14e-102`), primary-source qualification of `openai/math` (`d8a83e95f2784780115951f4e26343f0de305676`, `783` preprints / `385` families) and MIT `lean4lean --fresh` verification ledgers (`0a7d702ba75d`, `14 / 14` Schanuel + `24 / 24` Leopoldt), and **`18 / 18` new Phase Q Lean 4 (`v4.33.0-rc2`, `19.7145 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, `[Classical.choice, Quot.sound, propext]` only) theorems** (`PQ_CERT_1..18`) lifted cumulative formal verification to **`192 / 192` machine-checked propositions**; shared-index planar half-perimeter $w(I) = \frac{1}{2}\operatorname{perim}(\operatorname{conv}(I))\log_2 d$ (`PQ_CERT_1, PQ_CERT_2, PQ_CERT_4`) matched `16k`-pt Cauchy–Crofton to **`<= 9.805e-8` across all `8 / 8` fixtures** (`0.0 b` interior collinear copy, `24.0 b` square AM–GM minimum vs `1.228x` physical DRAM stride asymmetry, and `6.33985 > 5.0 b` collinear direct-sum counterexample), **Theorem 2.1 finite two-error cut-rank persistence** (`PQ_CERT_3`) held across `6 / 6` Euclidean+$2$-adic decompositions (`|det B| = 1,024 >= 2^6 = 64` while single-metric controls collapsed to rank `0`) alongside Coppersmith–Winograd $U_d$ vs. $D_{\{x,w,y\}}(d)$ single-cut blindness (`[d, d, d]` across a `0.792..1.500`-bit power gap), geometry-guided contraction won **`6.485x` (`W1` rank-48 cut), `1.302x` (`W2` interior copy), and `3.745x` (`W3` 6-expert `LatentMoE` shared-`W_up`) while finite-size Strassen $n = 512$ (`W4`) honestly lost `0.331x` to contiguous Apple AMX `BLAS` (`1.481x` higher error)**, integer `d = 3` ReLU realized `25 / 25` $\mathbb{Z}_5$ cells via a **rank-1 linear / rank-2 affine logit matrix jumping across `argmax` to rank `5` (`PQ_CERT_5`)**, and adelic reciprocity (`PQ_CERT_6, PQ_CERT_7`), Simultaneous Adelic Smith bounds (`[1, 3, 30]`), and isolated `CONDITIONAL_ON_AlgIndEPi` $\mathbb{Q}(e, \pi)$ normal forms (`PQ_CERT_8`, `0` `axiom` runtime edits, `1,024b` `10^-135.14` sign certification) closed all `3 / 3` single-metric blind spots. ([VERDICT PHASE-Q-SUITE-1-ARITHMETIC-TENSOR-GEOMETRY-LOWER-BOUNDS-MULTISPACE-AND-LEAN-192](RESULTS.md#L89980 "id:2026-12-15-verdict-phase-q-suite-1-arithmetic"); [AMENDMENT PHASE-P-RECONCILIATION-2026-12-15Q](RESULTS.md#L89877 "id:2026-12-15-amendment-phase-p-reconciliation-2026-12"); extends [VERDICT PHASE-P-SUITE-1-RECONCILIATION-TYPED-BPL-LEAN-174-CAME2-AND-248K-SOUND](RESULTS.md#L89801 "id:2026-12-15-verdict-phase-p-suite-1-reconciliation").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Replacing `(1 - K u32)_down` with outward-rounded `(1 - gamma_K_up)_down` (`PQ_CERT_9`, `delta = 9.316e-8`) and qualifying a **standalone BLAS-free C++23 `-ffp-contract=off` explicit 16-lane IEEE tree Stage-1 kernel** (`gamma_324 = 1.931e-5`, `401 / 402` single-survivor tokens + `2` exact Kulisch dots on `1` token, `6` top-5 Kulisch dots, fail-closed `NaN` guard) achieved **`402 / 402` exact top-1 AND `402 / 402` exact top-5 parity** against repaired Accelerate (`393` single-survivor + `18` Kulisch dots) across `99,726,954` `Qwen3.8` `248,077`-vocab competitors; **deconfounding Phase P's `P5` vs. `P6` `RMSNorm` feedback loop across `11` arms $\times$ `3` seeds (`{101, 202, 303}`) under bit-identical forward, complete nonzero-$\varepsilon$ gain derivative $g\odot(\frac{\varepsilon}{s^3}v_\parallel + \frac{1}{s}v_\perp)$ (`PQ_CERT_12`, `dx` diff `2.98e-8`, `dg` diff `0.0`, finite $x = 0$), and frozen schedule proved clean orthogonal-split vs. clean standard backward is an HONEST NULL across `FP32` (`+0.07 pp`, `98.53%` vs `98.46%`), `BF16` (`+0.06 pp`, `98.46%` vs `98.40%`), and `Mant4` (`+0.25 pp`, `98.65%` vs `98.40%`) while matched `4x` radial contamination collapses BOTH arms (`4.04%` vs `4.74%`)** — isolating Phase P's `+95.00 pp` contrast to `P5`'s asymmetric radial stress injection — alongside `3 / 3`-seed `13,718`-input 3-way `MathIR` execution (`872 B` charged, `100%` `MathIR vs Target`, `98.27%` 3-seed `Neural vs MathIR`); `ProvenanceLedgerDAG` (`PQ_CERT_10`) caught **`4 / 4` precision-contamination traps** while `24b..4,096b` sweeps separated Jacobi artifacts (`10^{15.7} -> 0`) from genuine **`53/9 * 2^-180` (`10^-53.415`) plateaus & `18 x 18` Hilbert (`4.38e-53` at `256b`)**; quadratic exact-$\mathbb{Q}$ MLP training hit **`206,224` denominator bits (`1,073.9 ms`) at step 6** vs `128b` outward `mpmath.iv` transcendental enclosures (`8.08e-38` CE width); C++23 `1,024 -> 2,048b` widening multiply (`PQ_CERT_11`) ran in **`325.47 ns` (`3.58x` CPython, `1.59x` `ax::bigint`)** alongside **`9.1959 us/row` NEON `SuperAcc v3` (`1.13x` Phase P)**; and 18-action `CAME_v3` sped up sparse $n = 80$ (`11.14x`) and cached-inverse $n = 36$ (`9.00x`) certification. ([VERDICT PHASE-Q-SUITE-2-RECONCILIATION-EXACT-INTEGRITY-PROVENANCE-AND-ALGEBRAIC-KERNELS](RESULTS.md#L89997 "id:2026-12-15-verdict-phase-q-suite-2-reconciliation"); extends [VERDICT PHASE-P-SUITE-1-RECONCILIATION-TYPED-BPL-LEAN-174-CAME2-AND-248K-SOUND](RESULTS.md#L89801 "id:2026-12-15-verdict-phase-p-suite-1-reconciliation") and [VERDICT PHASE-P-SUITE-4-CAUSAL-LAW-EMERGENCE-4K-GROKKING-PRECISION-AND-LIE-MOBIUS](RESULTS.md#L89841 "id:2026-12-15-verdict-phase-p-suite-4-causal").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  Across `8` model/baseline families and `8` semantically collision-free compositional partitions (`A–H`, `PQ_CERT_14, PQ_CERT_15`, `512`-probe audit `0` collisions), neural transformers and recurrent GRUs generalized above memorization on unseen operand tuples (`Part A` `33.33%–36.67%`), seen-pair combinations (`Part B` `Joint_Dense` `31.25%`), and explicit stack intermediate reuse (`Part H` `Recurrent_Stack_GRU` `100.0%`, `47.50%` `Part A` intermediate), **yet dropped to near-chance (`0.83%–11.46%`) on zero-shot novel expression trees (`Part C` `4.17%–7.81%`), depth-4 nesting (`Part D`), symbol relabeling (`Part F`), and $\mathbb{F}_{19} \to \mathbb{F}_{23}$ prime transfer (`Part G`)** where `Explicit_Symbolic_RPN_Interpreter` scored `100.0%` (`A–E, G, H`); across the `7` non-forgetting matched-budget $\mathbb{Z}_7$ recombination curricula (`C1–C4, C6–C8`; out of `8` total `C1–C8`), **hidden intermediate $z_f = f(a,b,c)$ linear decodability reached `83.75%–100.0%` while zero-shot neural invocation $g(f(a,b,c), d)$ lagged at `9.58%–32.92%` (`+58.75..+85.42 pp` accessibility-minus-invocation gap, vs `74.58%` explicit `C1` external piping and `C5` sequential forgetting `-80.00 pp` on $f$ dropping `C5` decodability to `33.75%` / `+10.83 pp` gap)**; and unsupplied-grammar active-probe CSE DAG synthesis (`53 B` grammar + `920 B` interpreter charged) cleanly abstained on memorized neural, SHA-256, and biased-probe nodal-alias controls while extracting **`500 / 500` exact typed CSE DAGs** for grokked neural $(a+b)^2 - c$ (`99 B` raw / `1,072 B` charged), degree-4 $((a+b)c+d)^2$ (`125 B`), rational $a(b^2+1)^{-1}+c$ (`90 B`), and **4-op Horner-factored CSE $(a+b)(a+b+d) - c$ (`128 B`)**. ([VERDICT PHASE-Q-SUITE-3-COMPOSITIONAL-MATHEMATICAL-LEARNING-RECOMBINATION-AND-SYMBOLIC-EXTRACTION](RESULTS.md#L90015 "id:2026-12-15-verdict-phase-q-suite-3-compositional"); extends [VERDICT PHASE-P-SUITE-4-CAUSAL-LAW-EMERGENCE-4K-GROKKING-PRECISION-AND-LIE-MOBIUS](RESULTS.md#L89841 "id:2026-12-15-verdict-phase-p-suite-4-causal").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  End-to-end `FP64` compositional GRU training (`46.25%` matched-step / `45.83%` matched-time) booked a **clean NULL over `FP32` (`46.25% / 46.25%`)** on well-conditioned $\mathbb{F}_{19}$ modular composition while **`128b..1,024b` and exact `Fraction` uniquely recovered all 3 scales of $(x_1+x_2)^2 + 2^{-32}(x_1-x_2)^3 + 2^{-75}(x_1^2-x_2)^2$ to `0.0` rounded error** (where `24b` missed both $2^{-32}$ `142.2%` & $2^{-75}$ and `53b` missed $2^{-75}$); verified 8-step linearized stateful Jacobian recursion (`0.0` rel err, `PQ_CERT_13`) paired with `1,800`-step `Family B` grokking trajectories where **`FP32` vs. `FP64` diverged macroscopically by `8.50%` in parameter $L_2$ norm while converging to `100.0%` (`1.0000`) held-out functional agreement**; **25-checkpoint lifecycle dissection (`steps 0..3,600`)** reproduced `Shared_Latent_MoE` weight stable-rank compression-then-specialization (**`11.6721 -> 4.2845 @ step 450 -> 6.1949`** at `99.04%` eval acc & `94.62%` final [`96.35%` peak] `W4` acc, alongside `EQ` activation rank `3.9064 -> 9.7422 -> 7.4229` and `final_norm` Layer-2 $z$-probe `12.0% -> 48.0%` peak [`33.0%` final], **vs. flat `10.29` weight rank on the `4.62%`-eval Random-Label Memorization Control**, fenced strictly as singular-value concentration); and the 6-stage `(C_disc, C_repr, C_exec)` triad compressed `827,136 B` discovery working state (`206,784 B` `FP32` / `51,760 B` `INT8`) to **`872 B` charged shared-CSE `MathIR` (`237.14x` smaller than `FP32`, `3` ops/query = `172,320.0x` fewer operations)**. ([VERDICT PHASE-Q-SUITE-4-HIGH-PRECISION-LEARNING-TRAJECTORY-DIVERGENCE-AND-PHASE-TRANSITIONS](RESULTS.md#L90028 "id:2026-12-15-verdict-phase-q-suite-4-high"); extends [VERDICT PHASE-P-SUITE-4-CAUSAL-LAW-EMERGENCE-4K-GROKKING-PRECISION-AND-LIE-MOBIUS](RESULTS.md#L89841 "id:2026-12-15-verdict-phase-p-suite-4-causal").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  Sweeping all **9 internal sites (`S1..S9`, `0.0%` false hits across all 27 negative-control cells)** of grokked `Shared_Latent_MoE` (`100.0%` clean acc, `0.0%` corrupt acc) solved Phase P's Layer-1 `0.0%` puzzle: Layer 1 (`S1`: `14.37%` decode, `0.0%` restoration) and Layer-2 pre-attn (`S2`: `0.0%`) carry zero causal $z = (a+b)^2$, **whereas Layer-2 post-attention `EQ` residual `S3` jumps to `81.25%` clean-into-corrupted $P_z$ joint Task-0/1 restoration (`S4` `norm2` `80.63%` linear decode & `63.75%` restoration)** before splitting across the residual stream and `24-D` `Shared_Latent_MoE` bottleneck (`S5`: `64.38%` decode, `23.75%` restoration) and recombining at `S9` (`55.00%`); active single-slot + bilinear cross-probes (`PQ_CERT_16`) broke Phase P's `5.0%` $(19!)^3 \approx 1.784\times 10^{51}$ 3-slot unknown symbol permutation barrier to **`100.0%` (`6,859 / 6,859`) in `380` queries** (vs `55.12%` single-slot-only), isolated the exact **`512`-element sign fiber** on $(a+b)^2 - c^2 \bmod 19$, and aligned non-abelian dihedral $D_8$ (`4,096 / 4,096 = 100.0%`) in `48` queries; and C++23/ARM64 NEON fused `Residual + CompleteOrthRMSNorm + dg` ran **`2.34x` faster (`1,331.5 vs 3,116.0 us`, `1.798x` modeled buffer reduction)**, tail-safe Hyper-Dual `SwiGLU` hit **`1.008e-16` 2nd-order parity** vs `mpmath-80`, and shared-index multi-query `WRPR v4` won **`3.62x` (`186.2 vs 674.3 us/tok`)** while preserving AMX `BLAS` (`19.11 us/tok`) & Metal `quantized_matmul` (`7.44 us/tok`) speed leadership. ([VERDICT PHASE-Q-SUITE-5-LAYER2-LATENT-MOE-SINGLE-SLOT-ALIGNMENT-AND-GEOMETRY-FUSED-KERNELS](RESULTS.md#L90042 "id:2026-12-15-verdict-phase-q-suite-5-layer2"); extends [VERDICT PHASE-P-SUITE-3-FUSED-KERNELS-HIERARCHICAL-SIMD-EXACT-PACKED-WRPR3-AND-COUPLING](RESULTS.md#L89828 "id:2026-12-15-verdict-phase-p-suite-3-fused") and [VERDICT PHASE-P-SUITE-4-CAUSAL-LAW-EMERGENCE-4K-GROKKING-PRECISION-AND-LIE-MOBIUS](RESULTS.md#L89841 "id:2026-12-15-verdict-phase-p-suite-4-causal").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  With **`0 B` newly downloaded external model data** (strictly read-only retained `Kimi-K3` & `Kimi-K3.1-Pro` `L43` slices), `LatentMoE`'s `7168 -> 3584` shared cut reduced full-layer routed parameters **`1.9919x` (`12.735B` vs `25.367B`)** and top-8 shared-index activation reads **`5.333x`** while shared-input operators exhibited **`19.486x` (`K3`) & `20.096x` (`K3.1`) top-32 right-singular subspace enrichment over Haar on `MLA` `(q_a_proj, kv_a_proj)` and `4.578x–5.993x` on intra-expert `(w1, w3)`** (synthetic router-cone `W4` error `0.2058 -> 0.2024` explicitly fenced from unmeasured native 1T hidden states); cold-decoded `16 KiB` block-indexed **`WKDL\x01`** (`PQ_CERT_17`, `100%` cold SHA-256 bit-exact across `24` tensors = `27.30 MB` raw in `568.5 ms`, **`785.46 us` $O(1)$ single-block random access**) cut **marginal `K3 -> K3.1-Pro` update size `41.724%` below standalone `lzma` (`12.40 MB` vs `21.28 MB`), 2-checkpoint archive storage `20.866%` (`33.66 MB` vs `42.53 MB`), and 3-checkpoint lineage storage `41.05%` (`10.75 MB` vs `18.23 MB`)** while **honestly losing single-target cold storage (`33.66 MB > 21.28 MB`) once `B(W_K3)` is charged** and losing all gain under shuffled references (`24.85 MB`); and Mod-5 Stage-3 bilinear box-Farkas CAD (`PQ_CERT_18`) across all `171` Stage-1 survivors (`99,829 / 100,000` Stage-1 closed) certified **`483` dyadic sub-boxes in C++23 float Simplex** (`0` full-orbit trees exported to `Fraction` because `0 / 171` full orbits closed under naive box intervals due to the $\alpha_r = \alpha_c$ diagonal interval-dependency barrier; `16 / 16` survivor interior cones verified in `Fraction`), preserving **`2 <= d_min^{1L-add-ReLU}(5) <= 3`**. ([VERDICT PHASE-Q-SUITE-6-KIMI-VISIBILITY-GEOMETRY-EXACT-DELTA-AND-MOD5-STAGE3-CAD](RESULTS.md#L90054 "id:2026-12-15-verdict-phase-q-suite-6-kimi"); extends [VERDICT PHASE-P-SUITE-5-KIMI-COMPOSITIONAL-VISIBILITY-AND-CONDITIONAL-REDUNDANCY](RESULTS.md#L89855 "id:2026-12-15-verdict-phase-p-suite-5-kimi") and [VERDICT PHASE-P-SUITE-6-SPARSE-KRON-OBSERVABLE-AMORTIZATION-AND-STREAMED-MOD5-CENSUS](RESULTS.md#L89866 "id:2026-12-15-verdict-phase-p-suite-6-sparse").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Additive Phase Q reconciliation (`AMENDMENT PHASE-Q-RECONCILIATION-2026-12-17R`, all `109 / 109` prior December JSON receipts & `1,234` lock entries bit-identical, manifest `ecb8798574...`), deleting the heuristic `1e-4` threshold in favor of **sound outward pairwise interval ordering $L_i > U_j$ (`FE_DOWNWARD`/`FE_UPWARD`, `0` subnormals, `min nonzero product frexp exp = -59 >> -1021`)** across all `402 x 248,077` `Qwen3.8` logits achieved **`402 / 402` exact top-1 & top-5 order parity** (`m = 324` explicit IEEE tree: `395` 0-dot + `6` `|C5|==5` internal + `1` `|C5|>5` boundary = **`14` exact/directed-`FP64` dot products, `0` Stage-2 Kulisch after Stage-1.5** vs `m = 5,120` Accelerate: `296 + 73 + 33` = `233` dots), **exhaustive `19^4 = 130,321`-input 4-operand `MathIR` verification** (`d` varied `0..18`) confirmed `130,321 / 130,321` on `g` (`4` ops, `1,098 B`), `rational` (`2` bundled `RINV1` / `5` elementary field ops, `1,063 B`), and **`+34 B`-hinted `h_cse` (`1,135 B`, `81,461` evals) while disclosing `0` zero-hint discoveries across `337,647` depth-4/5 evals** (plus 3-seed `6,859`-triple neural census: `0, 235, 66` diffs vs `100%` extracted `MathIR`), and direct reading of `Kimi-K3/K3.1` `config.json["text_config"]` verified **`896` routed experts, `top-16` active, `2` shared, and `SiTU` (`beta = 4.0, lin_beta = 25.0`), giving `1.996534x` `L43` routed param reduction (`29.646B` vs `59.190B`) and `10.6667x` modeled top-16 fanout read reduction (`PR_CERT_20`)**; complete **`128..8,192`-bit end-to-end forward + gradient + stateful `AdamW` reference execution** converged from `1.02e-39` (`128b`) to `10^-1233.47` (`4,096b`, enclosed by `512b` outward ball width `1.482e-153` and matched beyond `10^-2400` by closed `Fraction` loss, whereas an `FP64` source-literal taint froze `2,048b` at `5.273e-17`); exhaustive **`2^7 = 128`-subset 7-region precision demotion** (`4.34e-19` Möbius residual) paired smooth order-1/2 interior decay (`Weights x OptimizerStates = -0.001116` / `0.7134x`) with a **certified rounding-boundary 2-region micro-update lock (`accumulator x master` `0.0, 0.0, 0.0 -> 1.0`, pure Boolean Möbius synergy `+1.0` invisible to smooth derivatives)** and `15`-probe (`vs 65,536`) 16-stage binary localization; and **Lagrangian KKT precision allocation (`PR_CERT_8..10`, `2.90e-24` equalization residual, ceiling `7.57e-9 <= 1e-8`, `28`-bit Wilkinson-vs-dyadic gap)** paired `190 / 117,649`-node cast-aware hardware B&B (`[FP64, FP64, FP64, FP32, FP64, FP64]`, `1.0219x`) with **2nd-order stationary-point $f'(0) = 0$ remainder escalation (`PR_CERT_22`, rescuing `0.01218` `BF16` failure to `2.84e-12 <= 1e-6` in `FP32`)**. ([VERDICT PHASE-R-SUITE-1-RECONCILIATION-EXTREME-REF-8192B-DEMOTION-MOBIUS-AND-GLOBAL-ALLOC](RESULTS.md#L90160 "id:2026-12-17-verdict-phase-r-suite-1-reconciliation"); [AMENDMENT PHASE-Q-RECONCILIATION-2026-12-17R](RESULTS.md#L90067 "id:2026-12-17-amendment-phase-q-reconciliation-2026-12"); extends [VERDICT PHASE-Q-SUITE-2-RECONCILIATION-EXACT-INTEGRITY-PROVENANCE-AND-ALGEBRAIC-KERNELS](RESULTS.md#L89997 "id:2026-12-15-verdict-phase-q-suite-2-reconciliation") and [VERDICT PHASE-Q-SUITE-3-COMPOSITIONAL-MATHEMATICAL-LEARNING-RECOMBINATION-AND-SYMBOLIC-EXTRACTION](RESULTS.md#L90015 "id:2026-12-15-verdict-phase-q-suite-3-compositional").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Benchmarking isolated C++23 widening schoolbook, Karatsuba, and 3-prime NTT exact integer multiplication head-to-head against linked C `GMP` (`mpz_mul`, pure & conversion-charged), `MPFR` (`2b` exact), read-only `axiom` `ax::bigint`, and `CPython` across **`11` widths `{64..65,536}` bits** mapped both sides of the library crossover: inline fixed-width C++23 beat conversion-charged `GMP` below `~256` bits (**`64b`: `8.12 ns` vs `8.17 / 40.67 ns` `GMP` & `29.91 ns` `CPython`; `128b`: `13.18` vs `16.99 / 54.74 ns`; `256b`: `38.91 ns` schoolbook [`1.241x`] / `36.62 ns` Karatsuba [`1.319x`] vs `48.30 ns`**), **whereas from `512b` through `65,536b` assembly-optimized C `GMP` (`62.356 us` pure / `64.508 us` charged, `MPFR` `63.945 us` at `65,536b`) honestly dominated custom C++23 Karatsuba (`254.050 us`), `CPython` (`1,267.671 us`), and scalar 3-prime NTT (`4,780.026 us`, `76.66x` slower)**, while base-$2^{56}$ **ARM64 NEON delayed carry-save (`PR_CERT_13`) accelerated `200 x 4,096`-bit inner-product accumulation `9.3216x` (`0.970` vs `9.042 us`)**; stay-in-residue multi-prime RNS + 1-exit CRT (`PR_CERT_14, PR_CERT_15`, `120b > 77b` certified) accelerated a 4-matrix `24 x 24` exact chain **`1.8838x` (`0.723` vs `1.362 ms`, `576 / 576` exact)**, evaluated a 3-layer `40`-bit polynomial DAG with `0` wide materializations, reconstructed exact rational gradient `2374/539`, and failed closed on non-coprime denominators and $M \le 2 B$; **4-limb `FP64x4` Priest/Shewchuk expansions** recovered 4-scale $2^{80} + 1 + 2^{-45} - 2^{80} - 1 + 2^{-95}$ to **`0.0` error** (vs `FP64` `3.52e13`, `FP64x2` `8.88e-16`), charged multiscale `Outlier + LowRank + INT4` (`10,592 B`) beat matched `5`-bit (`10,496 B`) **`2.464x` (`0.0331` vs `0.0816`) on structured operators while losing honestly `0.5106x` (`0.1085` vs `0.0554`) on isotropic Haar** (and complex-step could not recover lost $2^{-40}$ input bits, `6.88e-13`); and Regimes `A–D` cleanly separated **`50 / 50` discrete lattice recoveries**, `12.0`-$L_2$ readout kernel twins (`0.0` obs diff), `128b` `0.0` working-precision rescue of `13`-bit exact states (`vs 2.63e9` `FP32`), and `Q4`-quantized state floors (`0.13917882 == 0.13917882`). ([VERDICT PHASE-R-SUITE-2-BITWISE-65536B-RESIDUE-NATIVE-MULTISCALE-RESIDUAL-AND-STATE-VS-OBS](RESULTS.md#L90176 "id:2026-12-17-verdict-phase-r-suite-2-bitwise"); extends [VERDICT PHASE-Q-SUITE-2-RECONCILIATION-EXACT-INTEGRITY-PROVENANCE-AND-ALGEBRAIC-KERNELS](RESULTS.md#L89997 "id:2026-12-15-verdict-phase-q-suite-2-reconciliation").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  Training all `6 / 6` $\mathbb{F}_{11}$ primitives (`ADD, SUB, MUL, SQ, AFF, DIVS` with fail-closed zero guard) and `SPEC_F_heldout` to **`100.0%` standalone mastery across all `3 / 3` paired seeds (`{101, 202, 303}`, `0 / 512` semantic collisions, `arity = 4` repaired `EV_D3_repaired_H_reuse_z`)** eliminated primitive undertraining and isolated compositional invocation across **`12` architectures $\times$ `3` seeds and `7` novel depth `2..5` compositions**: monolithic sequence models (`A01..A04`) collapsed to **`12.29%–18.75%` on depth-4 `EV_D4_gf_sequential` (`7.29%–10.42%` nested `SUB`, `8.75%–10.83%` depth-5 `DIVS`, `9.17%–12.71%` `arity=4` `H`, despite `66.94%` linear / `64.44%` MLP hidden-$z$ decodability on `A02`)**, unwired (`A05: 16.04%`) and unaligned latent-pipe (`A06: 14.17%`) specialists collapsed, linear-adapter piping (`A07`) reached `66.88%`, wired specialists (`A11`) reached `94.79%`, and **equipping learned neural primitive modules with explicit or learned variable-slot binding (`A08` Differentiable Register Slot Machine, `A09` Learned Pointer Binding, `A10` Typed Op Router, matching `A12` Symbolic RPN) achieved `100.0% ± 0.0%` across ALL `7 / 7` novel depth `2..5` families** (`O3..O6 = 100.0%`, fenced to supplied RPN program schedules); matching cross-specialist interface width to the **zero-nullspace Rank–Nullity dimension $d_z = p - 1 = 18$** on $\mathbb{F}_{19}$ (`9` nontrivial 2D $\mathbb{Z}_{19}$ real Fourier irreps) lifted **`Fourier_Group_Adapted` across $N_{\text{cal}} \in \{4..152\}$ to `24.50% -> 43.75% -> 47.00% -> 73.25% -> 79.75% -> 96.75%`** (`+40.00 pp` over unconstrained `LowRank_MLP_r8` `56.75%` & `+41.75 pp` over `Linear` `55.00%`, `96.75% / 96.50%` `f1 -> g1, g2` hub transfer); and dissecting `Shared_Latent_MoE` Layer-2 proved `RMSNorm` (`S3 -> S4`) compresses token-norm CV **`0.1821 -> 0.0448`** (`z`-decode `57.81% -> 75.94%`) while bifurcating causal flow across `S4` (`I2` FFN-only `45.00%`) and the unnormalized skip (`I3` skip-only `0.00%` -> **`I4` dual `S4 + skip` `58.75% >= I1` `58.13%`**), alongside **`+72.62 pp` (`27.38% -> 100.0% ± 0.0%`) 3-seed uplift** on 2-intermediate `((a+b)^2 +- c*d) mod 11`. ([VERDICT PHASE-R-SUITE-3-PRIMITIVE-MASTERY-VARIABLE-BINDING-INTERFACES-AND-LAYER2-BIFURCATION](RESULTS.md#L90192 "id:2026-12-17-verdict-phase-r-suite-3-primitive"); extends [VERDICT PHASE-Q-SUITE-3-COMPOSITIONAL-MATHEMATICAL-LEARNING-RECOMBINATION-AND-SYMBOLIC-EXTRACTION](RESULTS.md#L90015 "id:2026-12-15-verdict-phase-q-suite-3-compositional") and [VERDICT PHASE-Q-SUITE-5-LAYER2-LATENT-MOE-SINGLE-SLOT-ALIGNMENT-AND-GEOMETRY-FUSED-KERNELS](RESULTS.md#L90042 "id:2026-12-15-verdict-phase-q-suite-5-layer2").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Blind `Tier 3` unsupplied-structure multiscale peeling (`PR_CERT_11`) on the 4-layer mixed polynomial + rational + CSE law $(x+y)^2 + 2^{-32}\frac{x}{y^2+1} + 2^{-128}(x-2y)(x+y) + 2^{-512}\frac{xy}{x^2+y^2+1}$ recovered **`1 / 4` (`53b`) -> `2 / 4` (`128b`) -> `3 / 4` (`256b`) -> `4 / 4` (`600b` & `1,100b`) exact laws via Modified Gram–Schmidt joint active-set orthogonal refitting**, **whereas naive unrefitted single-law greedy projection stalled permanently at `1 / 4` even at `1,100` bits** due to finite-sample non-orthogonal cross-projection leakage and **pre-rounded `FP64` inputs stalled permanently at `2 / 4` at `1,200` bits** (`7 / 7` blind two-law recoveries across $k \in \{8..1,024\}$ bits at $k + 64$ working bits, `0` false positives on absent weak law, `5.890e9` misidentified-dominant $2^{75}$ blow-up, `1e18` naive `90b` vs `1.51e-9` conditioning-aware `180b` on $2^{-35}$-collinear bases, and `x* = 6/7` active break of passive nodal vanishing); prime-exponent **`FactoredRationalExactState` (`PR_CERT_12`) tracked $t = 12$ iterated cubic steps ($3^{12} = 531{,}441$) in `48 B` (`18.04 us`, exact $v_2 = -531{,}441$, $\log_2 = -1{,}118{,}920.49$)** where $t = 9$ materialized `Fraction` already swelled to `135,027` bits (`1,418.88 us`), while `LazyRationalDAG` (`72` CSE nodes, `1,087 B`) answered 6-step quadratic neural `128b` ball queries **`6.10x` faster (`0.1388` vs `0.910 ms` `48,937`-bit `Fraction`, `0.0143 ms` mod residue, auto-escalating `53b -> 128b -> 256b` on $2^{-240}$ cancellation)**; and promoting reusable macros `M1=(a+b)^2, M2=cd` synthesized 4-operand degree-4 `((a+b)^4 - c^2 d^2) mod 19` in **`27,190` evaluations (`89.28 ms`) — `54.93x` fewer evaluations than `1,493,520` flat primitive enumeration failing at `5,061.73 ms`** — alongside `7 -> 4`-op e-graph Horner-CSE reduction. ([VERDICT PHASE-R-SUITE-4-MULTISCALE-LAW-DISCOVERY-1024B-SYMBOLIC-EXACT-STATE-AND-LIBRARY-CSE](RESULTS.md#L90208 "id:2026-12-17-verdict-phase-r-suite-4-multiscale"); extends [VERDICT PHASE-Q-SUITE-3-COMPOSITIONAL-MATHEMATICAL-LEARNING-RECOMBINATION-AND-SYMBOLIC-EXTRACTION](RESULTS.md#L90015 "id:2026-12-15-verdict-phase-q-suite-3-compositional") and [VERDICT PHASE-Q-SUITE-4-HIGH-PRECISION-LEARNING-TRAJECTORY-DIVERGENCE-AND-PHASE-TRANSITIONS](RESULTS.md#L90028 "id:2026-12-15-verdict-phase-q-suite-4-high").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  4-point mixed difference cancellation $\Delta_{a_0,b_0}(a,b) = 2(A(a)-A(a_0))(B(b)-B(b_0))$ (`PR_CERT_1..3`) broke Phase Q's $O(p^2)$ quadratic symbol alignment to **exact linear `5p - 5` black-box queries, succeeding on `30 / 30` (`100%`) random triple-permutation trials at `100%` exhaustive $p^3$ parity across every tested odd prime $p \in \{3(10\text{q}), 5(20\text{q}), 7(30\text{q}), 19(90\text{q vs }380\text{q = 4.222x}), 23(110\text{q vs }552\text{q = 5.018x}), 31(150\text{q vs }992\text{q = 6.613x})\}$** (against `3p - 5` DOF & entropy lower bounds and exact $2p$ dihedral fibers `6 / 216` at $p=3$ & `10 / 1,728,000` at $p=5$), while characterizing $\mathbb{Z}_8$'s `0` invertible anchors, rescuing composite $\mathbb{Z}_{15}$ from `14 / 30` naive to **`30 / 30` via adaptive unit-anchor search**, lifting `3%`-corrupted $p=19$ neural recovery from `19.39%` to **`99.9854%` (`6,858 / 6,859`) via `7`-anchor majority consensus**, and aligning non-abelian $S_4$ (`576 / 576`) in `2|G| - 1 = 47` queries; Yao functional quotient communication (`PR_CERT_4..7`) lowered `(a+b)^2 - c mod 19` across `(a,b) | c` from `N = 19` (`4.2479 b`, `5 b`) to **`N = 10` quadratic-residue classes (`3.321928 b`, `4 b`)**, verified `32 / 32` power-map $1 + (p-1)/\gcd(k, p-1)$ cardinalities, $S_4$ (`24`) vs $A_4$ (`2`), & coprime multi-receiver $(u^2, u^3) \bmod 19$ (`10, 7 -> 19`), and established the **2D Jung equilateral-triangle pairwise-vs-common-ball gap (`1.9 eps < 2 eps` pairwise yet `1.097 eps > eps` common radius)**; 9-metric trajectory comparison (`PR_CERT_17`) proved a **positive-diagonal ReLU rescaling gauge twin (`1.475` raw param $L_2$, `0.0` logit/Jacobian diff & `100%` `6,859` agreement at $t_0$) diverges by `0.03711` after `40` identical Euclidean GD steps** (`11.3988 -> 4.2589 @ step 450 -> 5.6429` 3-seed lifecycle reproduced); and `24`-action `CAME_v4` (`PR_CERT_16`) delivered **`4.373x` selective precision replay** (`2.358` vs `10.312 ms` uniform `1,024b` ball) and **`1.677e15x` dual-adjoint observable bound tightening (`1.765e-6 -> 1.053e-21`, `15 / 16` adjoint cache hits)**. ([VERDICT PHASE-R-SUITE-5-LINEAR-QUERY-5PM5-QUOTIENT-COMMS-TRAJECTORY-STABILITY-AND-CAME-V4](RESULTS.md#L90222 "id:2026-12-17-verdict-phase-r-suite-5-linear"); extends [VERDICT PHASE-Q-SUITE-4-HIGH-PRECISION-LEARNING-TRAJECTORY-DIVERGENCE-AND-PHASE-TRANSITIONS](RESULTS.md#L90028 "id:2026-12-15-verdict-phase-q-suite-4-high") and [VERDICT PHASE-Q-SUITE-5-LAYER2-LATENT-MOE-SINGLE-SLOT-ALIGNMENT-AND-GEOMETRY-FUSED-KERNELS](RESULTS.md#L90042 "id:2026-12-15-verdict-phase-q-suite-5-layer2").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  With **`0 B` newly downloaded external model data** (strictly read-only `Kimi-K3/K3.1-Pro` `L43`, `896` experts, `top-16`, `SiTU`), cold shared-input-subspace **`F6_Shared64+Outlier8+INT4` (`9.19 MB`, `0.09911` structured / `0.09799` isotropic err) and `F4_Shared96+INT4` (`9.65 MB`, `0.09932`) beat `F3_Indep48+INT4` (`9.46 MB`, `0.10181`, `PR_CERT_21`) and `F2_Indep_INT4` (`7.90 MB`, `0.10826`)** on coupled `MLA (q_a, kv_a)` (`30.28 MB` `BF16`, `F7` gain-absorbed `RMSNorm` orthogonal gauge `0.07807 -> 4.14e-15`), **whereas inside `LatentMoE` `expert0 (w1, w3)` native QAT `OCP MXFP4` (`11.70 MB`, `4.25 b/w`) honestly dominated post-hoc `Shared64+INT3` (`9.46 MB`, `29.61%` `SiTU` pathway err)**; uncapped fixed-stride binary **`WKDL\x02`** packed all `24` uncapped `K3 -> K3.1` tensors (**`206,211,584 B = 196.66 MiB` raw, up to `49.00 MiB`/tensor, `6,300` `32 KiB` blocks, `100%` cold SHA-256 bit-exact**), delivered **true $O(1)$ cold single-block random access (`0 B` JSON parsed on block read: `141.63 us` at `24` tensors vs `63.40 us` at `2,400` tensors, ratio `0.448x`)**, rejected **`4 / 4` corruptions/wrong-refs** fail-closed, ran unmaterialized block-streamed `BF16` matvecs on `49.00 MiB` `routed_expert_up_proj` at **`1,568.0x` lower peak target RAM (`32 KiB` vs `49.00 MiB`, `4.28e-16` parity)**, and cut marginal updates `28.41%` vs `lzma-1` (`112.80` vs `157.56 MB`, `14.21%` 2-ckpt savings, honest single-target loss, `0` synthetic 3rd checkpoint conflated); **eliminating box anti-symmetry gauge escape ($\inf_B(v) + \inf_B(-v) = -\operatorname{width}_B(v) < 0$) via exact diagonal hyperplane branching ($v_{ij} \le 0$ vs $v_{ij} \ge 0$) + integer $\{-1,0,+1\}$ ray-decomposed Weyl-Farkas duals (`PR_CERT_18, PR_CERT_19`, `29.62 s` 8-thread C++23, `139,255` nodes, `69,713` leaves) closed ALL `171 / 171` (`100.0%`, `0` open) Modulo-5 Stage-1 survivors over $\operatorname{cl}(\operatorname{Cone}(s_1)) \times \operatorname{cl}(\operatorname{Cone}(s_2)) \times \mathbb{R}^{10}$ (`100,000 / 100,000` sampled $G_{400}$ cohort closed, `25`-node witness `orbit_idx = 19236` `100%` verified in Python `Fraction`, global `2 <= d_min^{1L-add-ReLU}(5) <= 3` preserved across unsampled orbits)** alongside `2,048b` `CONDITIONAL_ON_AlgIndEPi` `Q(e,pi)` `-1` sign certification (`540` CF steps); and **`22 / 22` new Lean 4 (`v4.33.0-rc2`, `5.0024 s`, `0` `sorry`, `0` `native_decide`, `0` warnings, standard axioms only) theorems (`PR_CERT_1..22`) + `192 / 192` re-verified suites lifted cumulative formal verification to `214 / 214` propositions**. ([VERDICT PHASE-R-SUITE-6-KIMI-SHARED-SUBSPACE-WKDL-V2-MOD5-DIAGONAL-BLOWUP-AND-LEAN-214](RESULTS.md#L90236 "id:2026-12-17-verdict-phase-r-suite-6-kimi"); extends [VERDICT PHASE-Q-SUITE-1-ARITHMETIC-TENSOR-GEOMETRY-LOWER-BOUNDS-MULTISPACE-AND-LEAN-192](RESULTS.md#L89980 "id:2026-12-15-verdict-phase-q-suite-1-arithmetic") and [VERDICT PHASE-Q-SUITE-6-KIMI-VISIBILITY-GEOMETRY-EXACT-DELTA-AND-MOD5-STAGE3-CAD](RESULTS.md#L90054 "id:2026-12-15-verdict-phase-q-suite-6-kimi").)


- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Side-by-side Phase R audit reproduction (`AMENDMENT PHASE-R-AUDIT-ERRATA-2026-12-18S`, all `115 / 115` prior December JSON receipts & `1,240` lock entries bit-identical, manifest `3daf7102...`) confirmed `CAME v4` Action `A23` missed its pre-rounding `~1e-21` bound on **`16 / 16` returned `binary64` floats** against exact `Fraction` $c^\top A^{-1} b$ (`Q0`: `2.67214e-17` vs `1.05275e-21`, inside `1e-10` target tol, masked by `float(true_y0)`) and repaired it in **`CertifiedAdaptiveMathEngineV5` (`PS_CERT_1`, `16 / 16` outward `mpmath.iv` + `binary64` half-ULP enclosures, `0` misses, `Q0` bound `2.67225e-17 >= 2.67214e-17`, plus cryptographic `SHA-256(A, c)` stale-cache rejection catching `4.56e-8` poisoning)**, replaced floating `1 + ceil(log2(B+1))` (`229 / 771` power-of-two neighbor failures incl. $2^{59}+777: 60$) with exact integer **`1 + B.bit_length()` (`PS_CERT_2`, `0 / 771` failures, `61b`)**, verified `512` & `513 x 1/4` summation thresholds (`PS_CERT_3..4`: sequential RNE `p=8` stalls at `64.0`, `p=9` hits `128.0` on `N=512` and stalls at `128.0` on `N=513` where `p=10` hits `128.25`, while balanced pairwise tree uses **`p=1` significand bit** on `exp [-2, 7]`), showed `Householder_QR` (`140b`: `1.037e-8`, $\kappa_2(\Phi)=4.66\times 10^{11}$) saves `~40` bits over `Normal_Equations` (`180b`: `1.510e-9`, $\kappa_2(\Phi^\top\Phi)=2.17\times 10^{23}$) on `Suite R4`'s rank-`8` `8x12` dictionary, recorded `Suite R3`'s complete `A01..A04` seen-primitive table (`42.50%..53.61%`), true `TC1..TC5` `A08..A10` `1.0` (`vs 0.9583`), live-retrained monolithic 2-inter `9.72%` (`vs 27.38%`), & `calls_to_z` `2 -> 1`, and verified `Suite R2` full `64`-bit-word `4,224`-bit (`66`-limb) exact equality (`resident base-2^56` **`5.2933x` speedup** `1.831` vs `9.692 us` vs one-shot `base-2^64` unpack+sum+repack `21.812 us = 0.4443x`); **`6 / 6` randomized blinded real 8-stage numerical DAGs** with planted `(0,0,0,1)` rounding locks + cancellation recovered exact minimum `FP64` subsets in **`9` top-down demotion probes (`0`-stage gap vs `0 / 6` bottom-up)**, holomorphic complex-step flagged **`5 / 5` non-analytic breaks** (`ReLU`, `conj`, `|z|^2` `RMSNorm`, quantization, `argmax`), and **Gauge-Covariant Riemannian `SGD(wd=0.2)` (`7.32e-16` / `7.96e-16`) & Transformed-State `AdamW(wd=0.2)` (`9.75e-16` / `9.60e-16`, `PS_CERT_5`) restored `100.0%` (`6,859 / 6,859`) 40-step trajectory invariance** across both `1,400`-step Phase R base (`22.67%`) and `1,800`-step `100.0%`-grokked ReLU gauge twins (`vs 0.0313–0.1257` Euclidean divergence). ([VERDICT PHASE-S-SUITE-1-AUDIT-REPRO-CAME-V5-AND-ALGORITHM-PRECISION-GEOMETRY](RESULTS.md#L90364 "id:2026-12-18-verdict-phase-s-suite-1-audit"); [AMENDMENT PHASE-R-AUDIT-ERRATA-2026-12-18S](RESULTS.md#L90251 "id:2026-12-18-amendment-phase-r-audit-errata-2026"); extends [VERDICT PHASE-R-SUITE-1-RECONCILIATION-EXTREME-REF-8192B-DEMOTION-MOBIUS-AND-GLOBAL-ALLOC](RESULTS.md#L90160 "id:2026-12-17-verdict-phase-r-suite-1-reconciliation") and [VERDICT PHASE-R-SUITE-5-LINEAR-QUERY-5PM5-QUOTIENT-COMMS-TRAJECTORY-STABILITY-AND-CAME-V4](RESULTS.md#L90222 "id:2026-12-17-verdict-phase-r-suite-5-linear").)
- [NULL] [FORMAT-BOUND] [REGIME-SCOPED: toy weight-space subjects]
  Replicating `fractal_decoder.py` (`seeds 4400..4407`) to **`0.00%` deviation** (`11.10%, 23.25%, 38.32%, 33.73%` own emb; `22.03%, 24.43%, 37.29%, 33.73%` shared Gaussian emb; `21 / 41` distinct symbol rows, `10 / 10` distinct digit rows; exact `0.0` `'8'`-vs-`'9'` cardioid readout tie on `"what is a black hole?"`) and evaluating **once** on `8` fresh confirmation seeds (`5500..5507`, after strict `4500..4503` dev tuning) across `12` matrix families and `4` matched-trainable-parameter regimes (`R1` `0`, `R2` `2,624`, `R3` rank-4 LoRA `6,208`, `R4` full `38,016` text params, generator bytecode + seed bits charged) **refuted escape-time fractal weight priors decisively**: `Mandelbrot_Original` (`11.30% ± 0.83%`), `Mandelbrot_DevBest` (`18.48% ± 1.87%`), `Sierpinski_Kronecker` (`21.44% ± 1.38%`), and `Julia_Dendrite` (`22.52% ± 1.05%`) lost to **`Entry_Shuffled` (`33.35% ± 4.56%`), `Random_Orthogonal` (`33.97% ± 3.71%`), `Dense_Gaussian` (`34.64% ± 5.54%`), and `Fourier_DCT` (`45.48% ± 2.46%` own / `68.65% ± 4.20%` shared emb)** and trailed on `docs/THEORY.md` BPC across `R2` (`4.371 / 4.327` vs `3.761`), `R3` LoRA (`4.340 / 4.139` vs `3.646` `Fourier_DCT` & `3.648` `Random_Orthogonal`), and `R4` full training (`4.067 / 4.103` vs **`3.430` `Random_Orthogonal`, `-0.637 bits/char` better**), because 2D image smoothness (`0.9749` neighbor autocorrelation) collapses singular spectra (`stable rank 1.533`, `top-1 65.23%`, attention entropy `0.398 nats`, `98%` ReLU saturation) while coupled hidden-unit permutations (`PS_CERT_6`) preserve logits to **`3.55e-15`** while destroying 2D image smoothness (`0.9749 -> 0.4066`). ([VERDICT PHASE-S-SUITE-2-FRACTAL-WEIGHT-PRIOR-SPECTRAL-INVARIANCE-AND-MATCHED-CONTROLS](RESULTS.md#L90377 "id:2026-12-18-verdict-phase-s-suite-2-fractal").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  1D quartic gradient descent $f_\eta(w) = w - 2\eta w(w^2 - 1)$ (`PS_CERT_7..8`, stable on $(0, 0.5)$, flip at $\eta = 0.5$) reproduced `0.45 -> 1`, `0.58 -> 2`, `0.63 -> 4`, positive-Lyapunov `0.69` ($\lambda_{300} = +0.3553$), and period-3 `0.73` (`3` values, $\lambda_{300} = -0.0298$, `79 / 2,800` periodic-window columns above `0.67`) against chaos-free convex quadratic and globally bounded `tanh` controls; across `3` paired deterministic seeds (`{701, 702, 703}`) on `48 x 48` 2D `(lr_attn, lr_ffn)` modular decoder grids (`bit-exact` kernel verified), 4-class boundary box-counting slope read **`1.3986 ± 0.0439` (`95% CI [1.3599, 1.4463]`, $d=20$ control `1.3905`) vs. `0.7617 / 0.8749` discretized smooth line/circle nulls**, while **post-hoc adaptive max-disagreement zoom inflated slope to `1.5432` (`17.38%` $T=300\to 600$ horizon flips) vs. `0.0` single-horizon slope on `3 / 3` pre-registered unselected zoom windows** (fenced strictly against claiming infinite fractal self-similarity from finite grids); and at the Misiurewicz tip $c = -2 - 2^{-d}$ ($Q'_{-2}(2) = 4 \implies 2\text{ bits/step}$, `PS_CERT_9`), `53b` and `512b`-upcast `float64` missed escape completely whereas exact-source `256b` `mpmath.iv` certified escape at **`step 52`** on $d = 100$ (`|z_52| >= 5.3145 > 4`) and selective `4,096b` interval escalation certified $d = 1500$ at **`step 752` (`1.391x` transect speedup over uniform `4,096b`)**. ([VERDICT PHASE-S-SUITE-3-TRAINABILITY-BOUNDARY-ZOOM-2D-DECODER-AND-MISIUREWICZ-PRECISION](RESULTS.md#L90392 "id:2026-12-18-verdict-phase-s-suite-3-trainability").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Compiled C++23 contiguous stride-1 Sierpiński subset-sum butterfly $S_k = \begin{bmatrix}1&0\\1&1\end{bmatrix}^{\otimes k}$ (`PS_CERT_10..12`, `k * 2^{k-1} = 24,576` additions & `4,096 / 4,096` exact integer parity at $k = 12$, popcount bound $\le 2^k \|x\|_\infty$) beat strided outer butterfly `1.80x–2.20x`, **$3^k$-nnz CSR sparse matvec `21.99x` at $k = 12$ (`4.825` vs `106.124 us`) & `31.91x` at $k = 13$ (`9.964` vs `317.936 us`)**, and $4^k$ dense GEMV **`958.73x` ($k = 12$) & `1,863.94x` ($k = 13$)**; on native 24-layer `Qwen2.5-0.5B-Instruct-4bit` (`0 B` downloads, `12` cal vs `12` disjoint held-out prompts), coupled `L11` SwiGLU hidden permutations preserved `FP64` outputs to **`9.33e-15` (`0` 24-layer token flips)** so spatial repeated-block tiling explained **`0.012%`** of withheld bottom-half variance (`0.3649` vs `0.3675` `INT3`, `Kronecker` `0.3670`), naive unregularized sample covariance ($N_{\text{cal}} < d_{\text{in}}$) overfit (`L21` `0.4284` vs `0.0812` unweighted SVD), and **Ledoit–Wolf shrinkage-whitened oblique real-activation projection cut `L21` held-out error `43.18%` (`0.04615` vs `0.08121`)** and improved `L11` 24-layer KL over `SyntheticGaussian` (`0.01415` vs `0.01566` nats) while unweighted SVD won under `5,120`-D `Qwen3.8-27B` OOD domain shift (`0.2629` vs `0.2754`); fixed-sequence 22-layer perturbation gain stayed bounded (`3.46x–3.76x` for $\epsilon \ge 10^{-4}$), separating discrete argmax margin flips (`step 14` at $\epsilon = 0.05$) from continuous chaos; and streamed `WKDL\x02` (`17.43 MB` `L10 -> L11`) hit **`0.0` matvec error** with 6-part memory/time accounting (`32,768 B` workspace, `17,294 B` index, `3.04 MB` acts, `3.98 MB` peak stream heap vs `34.87 MB` `FP64` avoided, `299.47 ms`). ([VERDICT PHASE-S-SUITE-4-MULTISCALE-OPERATOR-REUSE-SIERPINSKI-NATIVE-QWEN-AND-WKDL2](RESULTS.md#L90405 "id:2026-12-18-verdict-phase-s-suite-4-multiscale"); extends [VERDICT PHASE-R-SUITE-6-KIMI-SHARED-SUBSPACE-WKDL-V2-MOD5-DIAGONAL-BLOWUP-AND-LEAN-214](RESULTS.md#L90236 "id:2026-12-17-verdict-phase-r-suite-6-kimi").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  With **`100%` of RPN program tokens, operator labels, and DAG depths hidden at evaluation** (`3` paired seeds `{101, 202, 303}`, matched `B_eval <= 2,500` DAG checks & `<= 50 ms/task`; scoped by `AMENDMENT PHASE-S-AUDIT-ERRATA-2026-12-18T` after `T1` uncovered `L961` Round-4 scorer bypass and `10 / 12` Cohort B training collisions while confirming `0` collisions on Cohorts A, C, D and `2 / 2` clean Cohort B), **`M4`'s symbolic `expand + 1-op target inversion + MITM + CSE` verifier hybrid** achieved **`75.00%` Cohort A held-out `D2..D5` semantic accuracy across all `3 / 3` seeds (`50.00%` on deep `4..5`-op compositions vs. `0.00%` for `M1` forward enumerative `33.33%` overall, `M2` random MCTS `13.89%`, and `M3` pure neural greedy `0.00%`)**, **`100.00%` canonical algebraic equivalence** (`2 / 2` clean Cohort B + `16 / 16` zero-collision fresh `F2`), **`100.00%` (`16 / 16`) Cohort C fail-closed ambiguity abstention recall & `100.00%` precision** (`vs 0.00%` pure neural `M3`), and **`100.00%` (`12 / 12`) Cohort D shared-intermediate diamond accuracy with `91.67%` (`11 / 12`) compiled to single-evaluation register reuse `calls_to_z == 1` (`4.667` mean active ops, `PS_CERT_13`)** — **with `T1` controlled ablation proving `100%` of `M4`'s lift over `M1` came from algebraic 1-step inversion + MITM pair intersection rather than the neural scorer (`neural-free first_K ties M4 64 / 64 per-task`)**. ([VERDICT PHASE-S-SUITE-5-END-TO-END-LEARNED-DAG-BINDING-FROM-OBSERVATIONS](RESULTS.md#L90419 "id:2026-12-18-verdict-phase-s-suite-5-end"); [AMENDMENT PHASE-S-AUDIT-ERRATA-2026-12-18T](RESULTS.md#L90448 "id:2026-12-18-amendment-phase-s-audit-errata-2026"); scoped by [VERDICT PHASE-T-STUDY-T1-NEURAL-ATTRIBUTION-AND-MACRO-INDUCTION](RESULTS.md#L90568 "id:2026-12-18-verdict-phase-t-study-t1-neural"); extends [VERDICT PHASE-R-SUITE-3-PRIMITIVE-MASTERY-VARIABLE-BINDING-INTERFACES-AND-LAYER2-BIFURCATION](RESULTS.md#L90192 "id:2026-12-17-verdict-phase-r-suite-3-primitive").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Passing all `4` pre-stream gates before streaming — exact stabilizer double-coset zero-gap partition (`PS_CERT_14..16`) of all $\binom{329462 + 1}{2} = 54{,}272{,}769{,}453$ Mod-5 pattern pairs (`329,462` `rank_Q == 9` patterns, `1,742` $G_{200}$ orbits) into **`52,244,574,011` Stage-0 dead-origin pairs** + **`2,028,195,442` live pairs** (`10,148,453` live $G_{400}$ orbits = `10,146,710` interior + `1,743` boundary/linear/equal, `0` cross-shard collisions), automated 20-shard `--resume` crash/corruption recovery self-test (`SHA-256` manifest bit-identical), `5 / 5` adversarial `Fraction` checker rejections, and `171 / 171` Phase P/Q/R survivor reconciliation — **exhaustive 20-shard C++23 `__int128` Bareiss rational Farkas streaming (`560.01 s`, `18,118.8` orbits/s, `3,606,554` CAD nodes, `1,809,818` exact rational Farkas leaves, `20 / 20` shard witness trees + `83`-node boundary witness verified in pure Python `Fraction`, `0` float LP trust) closed `1,743 / 1,743` (`100.0%`) boundary/linear/equal orbits and `10,146,352 / 10,146,710` (`99.996472%`) interior $G_{400}$ orbits** (`10,131,683` Stage-1 + `14,669 / 15,027` Stage-3; `Shard 12` `513,754 / 513,754 = 100%`), while uncovering **`358` (`0.003528%`)** symmetric aligned-Weyl (`inv_pi == inv_sig`) orbits where unlinked 4-ray Weyl cone relaxation leaves linear Farkas duals incomplete (`primal <= 17 / 25`), strictly retaining **`2 <= d_min^{1L-add-ReLU}(5) <= 3`** alongside **`16 / 16` new Lean 4 (`v4.33.0-rc2`, `2.1235 s`, `0` `sorry`, `0` `native_decide`) theorems (`PS_CERT_1..16`) + `214 / 214` re-verified suites = `230 / 230` cumulative machine-checked propositions**. ([VERDICT PHASE-S-SUITE-6-MOD5-EXHAUSTIVE-10146710-ORBIT-CENSUS-AND-LEAN-230](RESULTS.md#L90431 "id:2026-12-18-verdict-phase-s-suite-6-mod5"); extends [VERDICT PHASE-R-SUITE-6-KIMI-SHARED-SUBSPACE-WKDL-V2-MOD5-DIAGONAL-BLOWUP-AND-LEAN-214](RESULTS.md#L90236 "id:2026-12-17-verdict-phase-r-suite-6-kimi") and [VERDICT PHASE-N-RECONCILIATION-0-MOD3-REPLAY-1-FUNC-RD-0-AND-LEAN-112](RESULTS.md#L89398 "id:2026-12-13-verdict-phase-n-reconciliation-0-mod3").)

- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Independent Phase S numerical audit and repair (`AMENDMENT PHASE-S-AUDIT-ERRATA-2026-12-18T`, all `121 / 121` prior December JSON receipts & `1,246` lock entries bit-identical) proved `Suite S1` §1.1's hardcoded `1.35 * 2^65` (`4.98e19`) underestimated exact rational observable sensitivity $G = \sqrt{c^\top(\Phi^\top\Phi)^{-1}c}$ on the $6 \times 4$ benchmark ($G^2 = \frac{35163354183929342559713672979571675776911734187}{56}$, $G = 2.50583\times 10^{22}$) by **`503.11544221x`** (`4 / 4` float bounds `< true_err`) and repaired it in **`CertifiedObservableLeastSquaresVerifier` (`PT_CERT_1`: squared rational $G^2$ / inconsistent $H^2 = \|(\Phi^\top\Phi)^{-1}c\|_2^2$ + outward `mpmath.iv` + `math.nextafter` binary64 rounding + `SHA-256(Phi, c)` cache binding, keeping `106b` QR / `160b` NormalEq at `1e-8`, rejecting `106b -> 128b` QR at `5e-11`, and failing closed on non-dyadic `-17/12` below binary64 ULP at `1e-17`; `CAME_v5` `16 / 16` square $40 \times 40$ unaffected)**, separated $5 \times 2$ (`139b` first / **`141b` monotone `<= 1e-8`** QR vs `176b / 178b` NormalEq; `140b = 1.03695e-8`) from $6 \times 4$ (`106b`), formally withdrew unbacked Phase S report L99 timings (`0.339/0.145/0.422/0.618 ms`, `LazyFactored`), split conflated `L2158` into two mutation-tested gates, and enforced **`38 / 38` machine-checked receipt bindings in `docs/phase_s_t_claim_ledger.json` (`5 / 5` adversarial claim mutations failing CI)**. ([VERDICT PHASE-T-STUDY-T0-NUMERICAL-ERRATA-AND-CLAIM-LEDGER](RESULTS.md#L90556 "id:2026-12-18-verdict-phase-t-study-t0-numerical"); [AMENDMENT PHASE-S-AUDIT-ERRATA-2026-12-18T](RESULTS.md#L90448 "id:2026-12-18-amendment-phase-s-audit-errata-2026"); amends [VERDICT PHASE-S-SUITE-1-AUDIT-REPRO-CAME-V5-AND-ALGORITHM-PRECISION-GEOMETRY](RESULTS.md#L90364 "id:2026-12-18-verdict-phase-s-suite-1-audit").)
- [NULL] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  Holding `M4`'s symbolic `expand + 1-op inversion + MITM + CSE` skeleton fixed across `6` beam policies $\times$ `3` seeds (`{101, 202, 303}`) $\times$ `7` evaluation/wall caps (`T1`) **refuted both positive neural DAG-scorer uplift and unconditional training-mined macro expansion**: at `B_eval = 2,500`, **neural-free `first_K` tied `unchanged_S_hybrid` and `corrected_ranking_both` on `64 / 64` tasks per seed (`18/24` Cohort A, `2/2` clean / `12/12` full Cohort B, `16/16` Cohort C, `12/12` Cohort D with `11/12` `calls_to_z == 1`) while running `2.44x` faster (`7.77` vs `18.95 ms/task`; beating neural arms `7/24` vs `4-6/24` under a strict `50 ms` cap)**, slightly **outperformed** both neural arms on **`72` zero-collision fresh $\mathbb{F}_{11}$ tasks `F1..F4` (`unchanged_S - first_K = -1.235 pp`, `95% CI [-4.938, +1.867]`; `corrected - first_K = -4.938 pp`)** while pool-aware 2-witness ambiguity search lifted subtle `F4` ($N_{\text{obs}} = 16$) recall `83.33% -> 100.0%`, and **unconditionally appending top-`6` training-mined 2-op macros (`PT_CERT_2`) degraded fresh identifiable accuracy by `-35.185 pp` (`34.57%` vs `69.75%`) at matched `2,500` primitive-op evaluations** due to `6 -> 12` per-layer branching inflation. ([VERDICT PHASE-T-STUDY-T1-NEURAL-ATTRIBUTION-AND-MACRO-INDUCTION](RESULTS.md#L90568 "id:2026-12-18-verdict-phase-t-study-t1-neural"); amends [VERDICT PHASE-S-SUITE-5-END-TO-END-LEARNED-DAG-BINDING-FROM-OBSERVATIONS](RESULTS.md#L90419 "id:2026-12-18-verdict-phase-s-suite-5-end").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Constructive odd-integer verification (`PT_CERT_3`, `|u_r + v_c| >= 1`) of all **`329,462 / 329,462` realizable $5 \times 5$ masks**, zero-gap `54,272,769,453`-pair partition audit, `358 / 358` degenerate face closure, and division-guarded `__int128` Shard 12 replay (`513,754 / 513,754`, unrestricted **`1,215`-node `Fraction` witness verified**) paired with a proof that $2 \times 2$ minor equations fail without non-negative shared-ray cone orientation (`PT_CERT_5`, antiparallel & out-of-cone counterexamples; `6 / 6` checker mutations rejected; 900-run primal search `<= 18 / 25`) and **Stage-4 Simplex-Surjection Shared-Ray Bisection (`PT_CERT_4`, `cap = 750`, `90.26 s` 10-thread C++23 + `34.64 s` pure-Python `Fraction` check) closing and `Fraction`-verifying `244 / 358` (`68.16%`) open Mod-5 orbits (`47,100 / 68,000` pairs, `12,736` leaves)** — lifting cumulative exact-$\mathbb{Q}$ live-orbit closure to **`10,148,339 / 10,148,453 = 99.998877%`** while preserving **`2 <= d_min^{1L-add-ReLU}(5) <= 3`** honestly across `114` high-ray open orbits (`mean R_1 + R_2 = 39.45`, calibrated `~1.5-4.5` CPU-h deep-cap estimate). ([VERDICT PHASE-T-STUDY-T2-MOD5-STAGE4-AUDIT-AND-SIMPLEX-SURJECTION-CAD](RESULTS.md#L90580 "id:2026-12-18-verdict-phase-t-study-t2-mod5"); extends [VERDICT PHASE-S-SUITE-6-MOD5-EXHAUSTIVE-10146710-ORBIT-CENSUS-AND-LEAN-230](RESULTS.md#L90431 "id:2026-12-18-verdict-phase-s-suite-6-mod5").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Under neutral syntax prompting (`0` of `16` target/name tokens, `122` local MLX calls across `Qwen2.5-0.5B-Instruct-4bit` & `Qwen3-30B-A3B-4bit`, `n = 4..16` synthesis tested once across sealed `n = 64..4096`), `Model_Only` (`0` verifier calls) scored **`0 / 6` (`0.5B`) and `1 / 6` (`30B`)** on fresh Track B recurrences and flat bit-loop grammar $G_0$ solved `2 / 6`, whereas **recursive $2 \times 2$ block divide-and-conquer grammar $G_1$ + exact verifier (`Symbolic_G1` & `LLM_CEGIS`) discovered ALL `6 / 6` fresh $O(n \log n)$ / $O(n^{\log_2 3})$ recurrences (`AND superset`, `OR subset`, `FWHT XOR`, `3-way ternary`, `2D bivariate prefix`, `Pascal mod 2`) across `100%` of sizes `64..4096` and abstained `6 / 6` on dense/ambiguous/out-of-grammar controls** (`30B` cutting vector evals `33%-71%` on 4 tasks at `37.9x` higher wall time), lowering directly to **`28 / 28` `axiom_sym` (`IV=11`) identities, `5 / 5` AST-emitted Lean 4 $\forall k$ theorems (`PT_CERT_6..7`), and `3.883 us` C++23 `-O3` (`1.011x` hand butterfly, `1,265.15x` over dense [`Q* = 1,786` incl. `8.77 s` full discovery+Lean+clang setup], `73.48x` over $3^k$ submask)**; forking equal compute (`1,100` evals/task) at a Round-10 operational plateau (`10/16` dev, 3 flat rounds) lifted **stationary compositional transfer (`2/8` `5_Combined` vs `0/8` continued search; `3/8` `4a_Small_Scorer` vs `1/8` shuffled from Round-2 fork) yet collapsed under family shift (`0/6` vs `4/6` continued search)** while live `0.5B` MLX LoRA (`1.10M` params) overfit 10 traces (`7/10` pre-fork tasks forgotten); and self-applying the discovered `FWHT + diag` operator to `TorchTinyCausalDecoder` `W_o` (`0.0` fp64 diff, `0 / 512` flips) **lost honestly at `d = 64` (`0.124x` AMX BLAS) before winning `3.50x` (`67.11 MB` saved, `160`-batch break-even) at `d = 4096`**. ([VERDICT PHASE-T-STUDY-T3-ALGORITHM-DISCOVERY-PLATEAU-FORKS-AND-SELF-APPLICATION](RESULTS.md#L90592 "id:2026-12-18-verdict-phase-t-study-t3-algorithm"); extends [VERDICT PHASE-S-SUITE-4-MULTISCALE-OPERATOR-REUSE-SIERPINSKI-NATIVE-QWEN-AND-WKDL2](RESULTS.md#L90405 "id:2026-12-18-verdict-phase-s-suite-4-multiscale") and [VERDICT PHASE-T-STUDY-T1-NEURAL-ATTRIBUTION-AND-MACRO-INDUCTION](RESULTS.md#L90568 "id:2026-12-18-verdict-phase-t-study-t1-neural").)
- [REPLICATED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: toy weight-space subjects]
  Verifying **`7 / 7` bit-exact (`0.0`-diff) standalone tensor generator scripts (`153-348 B` `zlib`)** on 1-block `TorchTinyCausalDecoder` (`8` tensors) and sweeping a `3 x 3 x 4`-seed positional $\times$ task factorial proved Phase S's `68.65%` frozen `Fourier_DCT` digit-probe reading was a **fragile sinusoidal-positional $\times$ `(L=6, delay=2)` phase resonance (`67.11%` dropping `-30.35 pp` to `36.77%` under learned/random positions and `-42.26 pp` to `24.85%` at `L=12, delay=4` with sinusoidal positions intact)**; across `3` paired seeds on **two** local corpora (`docs/THEORY.md` prose + local Python code) under structured `diag_plus_lowrank_r4` (`PT_CERT_8`), `Walsh_Hadamard` (`3.637 / 3.174` BPC), `Random_Orthogonal` (`3.647 / 3.157`), `Kronecker_Butterfly` (`3.658 / 3.161`), `Fourier_DCT` (`3.665 / 3.173`), and `Haar_Wavelet` (`3.671 / 3.181`) clustered within `0.034` BPC (`all beating Mandelbrot 4.049 / 3.974`), while fused C++23 `-O3` $O(d \log d + d r)$ kernels crossed Accelerate AMX BLAS from **`0.201x-0.477x` at `d = 64`** to **`13.45x-16.17x` (`batch 64`) and `109.21x-132.01x` (`batch 1`, `409.6x` weight reduction) at `d = 4096`**. ([VERDICT PHASE-T-STUDY-T4-STRUCTURED-1BLOCK-TRANSFORMERS-RESONANCE-AND-FAST-KERNELS](RESULTS.md#L90606 "id:2026-12-18-verdict-phase-t-study-t4-structured"); extends [VERDICT PHASE-S-SUITE-2-FRACTAL-WEIGHT-PRIOR-SPECTRAL-INVARIANCE-AND-MATCHED-CONTROLS](RESULTS.md#L90377 "id:2026-12-18-verdict-phase-s-suite-2-fractal").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Under **strict byte parity across all `6 / 6` covariance estimators (`5,580,832 B` `0.5B` / `9,699,360 B` `27B` fixed-stride raw; `5,326,518 B` / `4,760,388 B` fixed-size padded envelope, `0 B` target-domain metadata, `PT_CERT_9`)**, whole-domain Leave-One-Domain-Out (`LODO`) cross-validation across all `4` held-out native `Qwen2.5-0.5B-Instruct-4bit` domains (`L2+L11+L21` simultaneously compressed) showed **`LODO_Validation_Mixture` achieved lowest 24-layer held-out KL `0.035212 nats` and `0.0` worst-domain regret** (beating `Fixed_0p15` `0.05714`, `Analytical_LedoitWolf` `0.09032`, `Isotropic_Identity` `0.11202`, and `Unregularized_Sample` `0.12978`), while across **`8` whole held-out `5,120`-D native `Qwen3.8-27B` domains (`n_cal = 896 << d = 5,120`)** where single-domain `Analytical_LedoitWolf` (`alpha_LW ~ 0.021`, `0.27648` err, `0.01495` worst regret) still under-shrank cross-domain shift, **`LabelFree_Spectral_Fallback` (`0` validation labels) achieved best `0.26500` mean `L63` error and `0.0` worst-domain regret (`LODO` cutting worst regret `4.05x` to `0.00343`)**. ([VERDICT PHASE-T-STUDY-T5-DOMAIN-ROBUST-SHRINKAGE-SHARED-SUBSPACE](RESULTS.md#L90618 "id:2026-12-18-verdict-phase-t-study-t5-domain"); extends [VERDICT PHASE-S-SUITE-4-MULTISCALE-OPERATOR-REUSE-SIERPINSKI-NATIVE-QWEN-AND-WKDL2](RESULTS.md#L90405 "id:2026-12-18-verdict-phase-s-suite-4-multiscale").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Pure-Python $O(H^3)$ potentials-based Hungarian matching (`"scipy_imported": false`) on scale-invariant bi-directional cosine similarity recovered **`100.0%` (`96 / 96`) blind hidden permutations across `4 / 4` seeds under `400x` positive-diagonal scale skew ($D \in [0.05, 20]$) on both clean (`<= 2.53e-16` scale err) and `1%`-noisy (`0.00159` scale err) ReLU checkpoints**, restoring **`3.11e-16` (`SGD+mom`) and `4.44e-16` (`AdamW`, `PT_CERT_10`) 40-step covariant trajectory parity (`vs 3.974 / 1.412` untransformed-state divergence)**, while zero-overhead closed-form neuron-norm equalization on **`2,048` unseen $\mathbb{R}^{16}$ inputs** delivered modest honest continued-training gains (`+1.63..+3.06 pp`) alongside decisive **`+71.23 pp` per-tensor `INT4` accuracy (`14.72% -> 85.95%`, `12.90x` lower logit error)**, **`+13.69 pp` rank-6 SVD (`59.47% -> 73.16%`)**, and **`+47.05 pp` specialist 50/50 weight merging (`36.98%` naive / `76.29%` perm-only -> `84.03%`, surpassing both `81.47% / 81.34%` single specialists)**. ([VERDICT PHASE-T-STUDY-T6-OPTIMIZER-GAUGE-GEOMETRY-INFERENCE-AND-NOVEL-VALUE](RESULTS.md#L90629 "id:2026-12-18-verdict-phase-t-study-t6-optimizer"); extends [VERDICT PHASE-S-SUITE-1-AUDIT-REPRO-CAME-V5-AND-ALGORITHM-PRECISION-GEOMETRY](RESULTS.md#L90364 "id:2026-12-18-verdict-phase-s-suite-1-audit").)
- [REPLICATED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Across `3` paired seeds (`{701, 702, 703}`), **unbiased random boundary-straddling `32 x 32` zoom windows (`n = 18`, `100.0%` hit rate from independent `36 x 36` coarse detection)** measured finite-scale box-counting slope **`1.4889` at $T = 300$ (`95% CI [1.4252, 1.5589]`, `1.4070` at $T = 150$, `0.0` $\tau \in \{0.12, 0.25\}$ shift, settling to `1.2590` at $T = 600$ with `18.67%` late horizon flips)** — strictly above smooth 1D $C^\infty$ parametric curves (`0.8681` circle, `0.9196` sine) and unconditioned random area windows (`0.5323`, `38.89%` hit rate) and below post-hoc max-roughness selection (`1.5696`); block-checkpointed trajectory-adaptive `mpmath.iv` escalation locked steps **`52`** ($-2 - 2^{-100}$) and **`752`** ($-2 - 2^{-1500}$) at **`32 / 32` orbit parity, `4.882x` fewer bit-steps, and `2.458x` wall speedup (`49.83` vs `122.49 ms` uniform `4,096b` & `55.13 ms` Phase S restart)** while separating finite-time separatrix sensitivity (`90.0` bits at $\lambda_{\text{tail}} = -0.9163 < 0$) from bounded asymptotic chaos (Ulam $c=-2, z_0=1/3$: $|z_t| \le 2, \lambda_{\text{tail}} = +0.6944 \approx \ln 2 > 0$); and **`10 / 10` new Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`, `0` warnings) theorems (`PT_CERT_1..10`) + `230 / 230` live-reverified suites reached `240 / 240` cumulative machine-checked propositions**. ([VERDICT PHASE-T-STUDY-T7-UNBIASED-BOUNDARY-SAMPLING-ADAPTIVE-PRECISION-AND-LEAN-240](RESULTS.md#L90644 "id:2026-12-18-verdict-phase-t-study-t7-unbiased"); extends [VERDICT PHASE-S-SUITE-3-TRAINABILITY-BOUNDARY-ZOOM-2D-DECODER-AND-MISIUREWICZ-PRECISION](RESULTS.md#L90392 "id:2026-12-18-verdict-phase-s-suite-3-trainability") and [VERDICT PHASE-S-SUITE-6-MOD5-EXHAUSTIVE-10146710-ORBIT-CENSUS-AND-LEAN-230](RESULTS.md#L90431 "id:2026-12-18-verdict-phase-s-suite-6-mod5").)
- [MECHANISM-CONFIRMED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Replaying **all `20 / 20` historical Phase S interior shards (`10,146,710` orbits) + `1,743` boundary/linear/equal orbits (`10,148,453` live $G_{400}$ orbits)** under pre-multiplication `58`-bit division + `__builtin_*_overflow` guards recorded **`0` overflow triggers**, **`20 / 20` `cert_stream_fnv64` digest parity**, and **`100.0%` independent pure-Python arbitrary-precision rational verification across ALL `16,379 / 16,379` unrestricted Stage-3 trees (`1,797,766` leaves, including `10,803` trees `> 85` nodes up to `1,911` nodes in Shard `04`, `21 / 21` unrestricted hardest Gauss-Jordan trees, `8 / 8` mutations rejected) + `8,132` Stage-1 quadrant duals**; read-only `--resume` Stage-4 escalation (`15,000 -> 50,000` nodes, preserving all `9` core Phase T receipts bit-identical) closed and `Fraction`-verified **`13` additional orbits at `cap = 15,000` (`244 -> 257 / 358 = 71.79%`, `10,148,352 / 10,148,453 = 99.999005%` live orbits, `99.9999659%` of all `54.27B` pairs)** and **`0 / 101` at `cap = 50,000` (`3,119,325` nodes)**, found **`0` width-2 (`25 / 25`) counterexamples across `13,400` restarts (`<= 21 / 25`)**, proved in exact `Fraction` on `orbit 52` (`s1=57075, s2=32471070`) that boundary extreme-ray pairs collapse **all `5` Mod-5 residue classes `{0,1,2,3,4}`** onto one 2D hidden point `(0, 2)` (weak margin `0`, vertex-incident tangent-cone hyperplane asymptote), and strictly retained **`2 <= d_min^{1L-add-ReLU}(5) <= 3`** across **`101` remaining open orbits (`18,500` pairs)**. ([VERDICT MOD5-DEEP-114-ESCALATION-AND-20SHARD-GUARDED-REPLAY-5](RESULTS.md#L90669 "id:2026-12-18-verdict-mod5-deep-114-escalation-and"); extends [VERDICT PHASE-T-STUDY-T2-MOD5-STAGE4-AUDIT-AND-SIMPLEX-SURJECTION-CAD](RESULTS.md#L90580 "id:2026-12-18-verdict-phase-t-study-t2-mod5") and [VERDICT PHASE-S-SUITE-6-MOD5-EXHAUSTIVE-10146710-ORBIT-CENSUS-AND-LEAN-230](RESULTS.md#L90431 "id:2026-12-18-verdict-phase-s-suite-6-mod5").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: measured deployment artifacts]
  Reproducing Phase T4 `L827`'s batch-64 Haar `y == scratch` buffer-aliasing corruption (`[1,2,3,4]` & `64 x d` identity/LR4 failures), enforcing disjoint workspaces + fail-closed pointer-overlap rejection (`PU_CERT_1`), formally withdrawing `225.368 us / 16.174x` via `WITHDRAWN_ERRATA` in `docs/phase_s_t_claim_ledger.json`, and verifying all **`524,160` `mt19937(77)` coefficients (`max_abs_err = 5.042783e-7`), `7` signal suites, live alias-restoration mutation failure, and `< 7.2e-7` exported synthesis checkpoint parity** requalified uncontended 5-process `d = 4096` Haar synthesis + diag + LR4 at **`155.468 ± 1.020 us` vs `3,570.945 us` materialized Accelerate BLAS (`22.969x` batch-64 speedup; `5.815 us` vs `792.646 us` = `136.311x` batch-1; honest loss `0.106x–0.434x` at `d = 64..256`, `1.947x` crossover at `d = 1024`)**. ([VERDICT PHASE-U-STUDY-U0-HAAR-REPAIR-AND-ORIENTATION-REQUALIFICATION](RESULTS.md#L90703 "id:2026-12-19-verdict-phase-u-study-u0-haar"); [AMENDMENT PHASE-T4-HAAR-ALIASING-AND-ORIENTATION-ERRATA-2026-12-19U](RESULTS.md#L90694 "id:2026-12-19-amendment-phase-t4-haar-aliasing-and"); amends [VERDICT PHASE-T-STUDY-T4-STRUCTURED-1BLOCK-TRANSFORMERS-RESONANCE-AND-FAST-KERNELS](RESULTS.md#L90606 "id:2026-12-18-verdict-phase-t-study-t4-structured").)
- [REPLICATED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: specified diet and recipe]
  Training 4-block pre-norm causal butterfly language models (`RMSNorm`, `RoPE`, causal `SDPA`, `GELU` MLP, tied embeddings, `ctx = 256`) on SHA-256-deduplicated, whole-document-split prose + code (`3.71M` train / `557k` dev / `616k` `sealed_test` tokens, reversible ByteLevel BPE `V = 2048` trained strictly on `train`, `4 / 4` `axiom_sym` `IV = 11` `EXACT_IDENTITY`, `PU_CERT_2..4`) proved **learned phases carry `+2.13..+2.98 nats/token` of shuffle-sensitive causal representation beyond fixed FWHT, quarter-turn signed permutations (`support = 1.0`), diagonals, and `r = 4` residuals** (`r = 0` `Real_Givens_Indep_r0` `4.8139 nats` beating `Fixed_FWHT_r0` `5.2326`, `SignedPerm_r0` `5.2798`, `Diagonal_Only_r0` `5.3077`, and `Fixed_FWHT_r4` `4.8684`; complex QAT roots monotonic across $M = 2 \to 4 \to 8 \to 16 \to \text{Cont}$: `5.5702 -> 5.4331 -> 5.2290 -> 5.1784 -> 5.1102`); across **`3` paired seeds (`101, 202, 303`) on `129` `sealed_test` documents**, `AllLinear_Real_Givens_Indep_r4` (`692 KB` = `3.03x` total compression, `4.1414` vs `4.6179 nats` `Dense_d128`) and `AllLinear_Complex_QAT_M16_r4` (`654 KB` = `3.21x`, `4.4162 nats`) passed Holm–Bonferroni promotion at `d = 128`, **zero-residual 2-bit `AllLinear_Complex_QAT_M4_r0` (`1.11 MB` = `6.63x` compression, `4.7243` vs `5.0462` `Dense_d256` & `4.8517` byte-matched `Dense_d96`) and `M16_r4` (`1.31 MB` = `5.61x`, `4.2438 nats`) passed Holm–Bonferroni promotion at `d = 256`**, and `M16_r4` scaled to **`4.0693 nats` (`2.4721 BPB`) at `d = 512` (`10.40x` compression)** under fixed tokens — while unfused Python/MLX multi-stage butterfly dispatch lost honestly on `d = 128` decode (`129.8–132.3` vs `965.4–1031.4 tok/s`) and matched-wall training throughput until `d >= 1024..4096` C++23 CPU crossover (`up to 29.97x` Givens / `28.26x` packed 2-bit $M = 4$ batch-1). ([VERDICT PHASE-U-STUDY-U1-PHASE-CONTROLLED-RECURSIVE-BUTTERFLY-LM](RESULTS.md#L90756 "id:2026-12-19-verdict-phase-u-study-u1-phase"); extends [VERDICT PHASE-T-STUDY-T4-STRUCTURED-1BLOCK-TRANSFORMERS-RESONANCE-AND-FAST-KERNELS](RESULTS.md#L90606 "id:2026-12-18-verdict-phase-t-study-t4-structured").)
- [MECHANISM-CONFIRMED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Uncontended `U2–U7` execution and formal verification (`250 / 250` Lean 4 propositions, `PU_CERT_5..10`) established six bounded results: (1) **Hardware & Amdahl (`U2`):** unfused Alman–Rao requires $N > 2^{48}$ (`PU_CERT_5`), register-blocked radix-4 FWHT reaches **`10.609x` vs `6.198x` classical FWHT** at `d = 4096, batch = 64` (repaired Haar `24.949x` warm / `25.820x` 16-layer streaming; runtime-trig Givens **loses at `0.837x`**), `Fixed_FWHT_r4` crosses over to **`1.466x` faster MLX e2e decode at `d = 2048` (`204.68` vs `139.66 tok/s`, `39.56x` compression)**, and projection share $f_{\text{proj}} = 0.642..0.887$ caps Amdahl e2e speedup from an isolated `132x` kernel at **`2.76x..8.37x`**; (2) **Mod-5 H-cone (`U3`):** exact $\mathbb{Z}^9 \times \mathbb{Z}^9$ H-cone Farkas hyperplane splitting (`PU_CERT_6`, C++23 `BigInt` Jordan–Bareiss + pure-Python `int` verification, `6 / 6` mutations rejected) **closed `96 / 101` open orbits (`17,750 / 18,500` pairs, Orbit 52 in `3` nodes), leaving `5` open orbits (`750` pairs) and retaining `2 <= d_min(5) <= 3`**; (3) **Grammar induction (`U4`):** training-only recurrence schema induction (`310` bits charged) with relevance gating + reserved $L_0$ fallback (`PU_CERT_7`) **doubled sealed transfer on `52` zero-collision tasks (`13/52 -> 26/52 = 50.0%`, `0` false transfers vs `12/52` ungated)** while experience replay lifted post-fork unseen solves `6/32 -> 11/32`; (4) **Native Qwen (`U5`):** 24-layer untouched `Qwen2.5-0.5B` SwiGLU reciprocal balancing (`PU_CERT_8`, `0.0%` float flips; `2.43x` median natural skew) cut `INT4` KL **`-0.1512 nats` (`per_channel_row`) and `-0.0461 nats` (`group64`, `-2.95 pp` flips)**, qualified Phase T5's `Qwen3.8-27B` unseen-domain continuous-$\alpha^\star$ worst regret at **`0.004342` (`mean 0.001227`, strictly inductive)**, and beat matched-byte `SVD_r9` (`0.0466` vs `0.0616` e2e KL) on `L21 v_proj` (`12.34x` compression, trailing `3.28x`-larger `INT4_Group64` `0.0012`); (5) **Phase powers & memory (`U6`):** `256`-bit Payne–Hanek held $B(\theta)^{10^{15}}$ (`PU_CERT_9`) to **`5.55e-17`** (`vs 6.15e-2` naive `fp64`), position-free multiscale banks generalized across unseen length/offset/relabeling at short lags (`41.4%–43.8%`) while blurring at `delay = 8..32`, and `3`-bank + `1`-attention achieved lowest `ctx = 512` LM loss (`5.2045 nats`); and (6) **Dynamics & `(R, A, p)` (`U7`):** $\lambda e^z$ exposed `367` magnitude-only misclassifications (`PU_CERT_10`), fresh-seed (`801..803`) random boundary slopes exceeded uniform area across `T = 150..1200` (`1.4210 -> 1.1228` vs `0.6790 -> 0.6012`), and joint `(R, A, p)` solved **`12 / 12` certified observable targets (`0` false accepts)** via `Exact_Fraction` switching on non-dyadic sub-ULP targets (`-17/12 @ 1e-17`). ([VERDICT PHASE-U-STUDIES-U2-TO-U7-AND-LEAN-250](RESULTS.md#L90773 "id:2026-12-19-verdict-phase-u-studies-u2-to"); extends [VERDICT MOD5-DEEP-114-ESCALATION-AND-20SHARD-GUARDED-REPLAY-5](RESULTS.md#L90669 "id:2026-12-18-verdict-mod5-deep-114-escalation-and"), [VERDICT PHASE-T-STUDY-T3-ALGORITHM-DISCOVERY-PLATEAU-FORKS-AND-SELF-APPLICATION](RESULTS.md#L90592 "id:2026-12-18-verdict-phase-t-study-t3-algorithm"), [VERDICT PHASE-T-STUDY-T5-DOMAIN-ROBUST-SHRINKAGE-SHARED-SUBSPACE](RESULTS.md#L90618 "id:2026-12-18-verdict-phase-t-study-t5-domain"), [VERDICT PHASE-T-STUDY-T6-OPTIMIZER-GAUGE-GEOMETRY-INFERENCE-AND-NOVEL-VALUE](RESULTS.md#L90629 "id:2026-12-18-verdict-phase-t-study-t6-optimizer"), and [VERDICT PHASE-T-STUDY-T7-UNBIASED-BOUNDARY-SAMPLING-ADAPTIVE-PRECISION-AND-LEAN-240](RESULTS.md#L90644 "id:2026-12-18-verdict-phase-t-study-t7-unbiased").)
- [REPLICATED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Closing all `20 / 20` independent PR #33 and Phase U audit items in `V0` (`0` blocked, `139 / 139` prior December receipts bit-identical, unified fail-closed Mod-5 bijection validator, `343 / 343` UBSan/`-O3` checked `__int128` vectors, `0 / 10` true MLX LoRA forgetting withdrawing `7 / 10`, `22.671x` partial-overlap-checked Haar synthesis vs LAPACK QR, `U1` `M=4` `64.0` support vs `1` component, and `U5` bias-aware `0.0%`-flip `Qwen2.5-0.5B` GQA gauges) and executing `V1–V9` (`260 / 260` cumulative Lean 4 propositions, `PV_CERT_1..10`) established seven representation-cost laws: (1) **Fused Apple Metal & Paley-12 (`V1`):** threadgroup-staged Metal phase-butterfly kernels accelerate trained 4-block `d = 256` `M16_r4` KV-cached decode **`9.356x` vs eager MLX (`115.3 -> 1,079.2 tok/s`, `0 / 48` flips)** and reversible $O(1)$-activation LM training **`5.026x` (`7,814 -> 39,271 tok/s`)**, trailing materialized dense FP16 GEMV at `d = 256` (`0.770x`) before crossing over from `1.30x` (`d = 1024, b = 64`) to `3.76x–3.92x` (`d = 4096`), while exact-width `d = 192` Paley-12 $H_{12} \otimes H_{16}$ (`H_{12}^T != H_{12}`, `PV_CERT_2`) beats `Exact_Dense_d192`, `Fixed_Paley12`, and `Padded_Crop_256_to_192` (`4.5618` vs `5.1231 / 4.5939 / 4.5798 nats`); (2) **Zero-materialization token table & single-artifact triad (`V2–V3`):** tied FP16 embeddings occupy `94.6614%` of `d = 256` `M4/r0` bytes (`364,916 B` actual INT4 `.v1bfly`), zero-materialization `Tied_INT4_Group64` (`PV_CERT_6`, `13.21x` compression) loses only `+0.0118 nats` vs `+0.5734 nats` for byte-matched `LowRank_r64` (`effective spectral rank 230.21 / 256`, Tammes angular crowding), and across `5` paired seeds on a near-duplicate-purged confirmation split (`Jaccard < 0.25`) the single SHA-locked `572,809 B` `.v1bfly` artifact (**`12.8314x` smaller**) beats `Tuned_Dense_d256` (`-0.3900 nats`, `5 / 5` seeds) and `Fixed_FWHT_r4` (`-0.3543 nats`, `5 / 5` seeds) and runs **`9.1484x` faster than eager MLX**, while reaching **`0.9447x` (`95% CI [0.9123, 0.9656]`)** against SLC-resident `Dense_d256` FP16 GEMV across `6` interleaved fresh subprocess pairs — so **the joint 3-way win over same-width dense GEMV at `d = 256` is explicitly NOT claimed**; (3) **Complete Stage-4 Mod-5 closure (`V4`):** skipping dead $\ker(P_1)$ columns on the $4 \times 4$ subgrid mask `s1 = 507375` (`rank(P_1) = 7`), splitting on cross-class collisions, and applying unimodular $M_g \in GL_9(\mathbb{Z})$ $G_{200}$-stabilizer proof transport (`PV_CERT_7`, `1.8947x` speedup) **closed and pure-Python-`int`-verified all `5 / 5` final Stage-4 survivors (`750 / 750` pairs -> `358 / 358` Stage-4 complete, `68,000 / 68,000` pairs, `0` remaining Stage-4 open keys)** while strictly retaining `2 <= d_min(5) <= 3` pending external PR #33 review and Stage-1 stream replay; (4) **Blinded subgoal synthesis (`V5`):** 2-stage subgoal propagation lifts `U4` `26/52 -> 33/52` (`Cohort B: 0/12 -> 4/12`) and solves **`16 / 36` (`18 / 36` with replay, matching hand-authored `18 / 36` vs `4 / 36` fixed $L_0$, `0` false accepts)** while preserving all witnesses on ambiguous graph decks; (5) **Certified chart switching (`V6`):** gain-aware projective/log-time/ETD + precision selection (`PV_CERT_3`) certifies **`8 / 8` finite enclosures + `2 / 2` singular abstentions (`0` misses, `5.36x` lower bit-cost than precision alone)** and tames `413.86x` nonnormal shear transient growth; (6) **Self-similar Navier–Stokes (`V7`):** verifies 3D $\delta^{-1/4}$ gradient $L^2$ scaling (`PV_CERT_4`), blindly recovers `(x_0, T=1.0, S=log 4, Rz_90)` (`0.0` held-out error), and **rejects the divergence-free rotating fake via pressure-free momentum curl `118 + 2.4*pi/log(4) = 123.43883217` (`PV_CERT_5`)**; and (7) **Analytic continuation & checkable proof map (`V8–V9`):** domain-guarded outward intervals enclose $\zeta(s)$/$\xi(s)$, Flint Hills $S(2000)$, `> 2^53` $\pi$-convergents, $10^{15}$ $SO(3)$ powers (`PV_CERT_10`), and `144` late Mandelbrot escapes (`T = 100..2400`), while a standalone `16.9 KB` second checker reconstructs `orbit 329`'s `4`-chamber `30,078`-leaf compressed witness (`1.918x` smaller incl. decoder, `0.268 s` replay, `9 / 9` mutations rejected, `PV_CERT_8..9`). ([VERDICT PHASE-V-REPRESENTATION-METAL-NAVIER-STOKES-AND-MOD5-CLOSURE-2026-12-19V](RESULTS.md#L90826 "id:2026-12-19-verdict-phase-v-representation-metal-navier"); [AMENDMENT PR33-INDEPENDENT-AUDIT-CLOSURE-2026-12-19V](RESULTS.md#L90793 "id:2026-12-19-amendment-pr33-independent-audit-closure-2026"); [AMENDMENT PHASE-U-V0-INTEGRATION-AND-EXIT-GATE-2026-12-19V](RESULTS.md#L90810 "id:2026-12-19-amendment-phase-u-v0-integration-and"); extends [VERDICT PHASE-U-STUDY-U1-PHASE-CONTROLLED-RECURSIVE-BUTTERFLY-LM](RESULTS.md#L90756 "id:2026-12-19-verdict-phase-u-study-u1-phase") and [VERDICT PHASE-U-STUDIES-U2-TO-U7-AND-LEAN-250](RESULTS.md#L90773 "id:2026-12-19-verdict-phase-u-studies-u2-to").)
- [REPLICATED] [DEVICE-SCOPED] [FORMAT-BOUND] [REGIME-SCOPED: closed-system math]
  Executing all `17` tracks (`W0–W16`) of *Phase W | What can we forget and still verify?* alongside `8` new Lean 4 formal certificates (`PW_CERT_1..PW_CERT_8`, `268 / 268` cumulative propositions, `0` `sorry`, `0` `native_decide`, `3 / 3` negative formal mutations rejected) established six verified-forgetting laws: (1) **Standalone Mod-5 Stage-1 stream replay (`W0`, `MOD5-STAGE1-FULL-STREAM-REPLAY-0`):** a `0`-solver-import pure-Python verifier independently reconstructed all `329,462` masks & `54,272,769,453` pairs and checked **all `10,131,716` Stage-1 closed $G_{400}$ orbits (`40,526,864` quadrants at `474,583.4 orbits/s` across `82` `.ws1b` chunks = `1.06 GB`) + `16,379` Stage-3 + `358` Stage-4 = `10,148,453 / 10,148,453` live $G_{400}$ orbits (`skipped = missing = duplicate = extra = rejected = unparseable = 0`, `7 / 7` restart mutations rejected)** while keeping `2 <= d_min^{1L-add-ReLU}(5) <= 3` ON HOLD pending external PR #33 source audit; (2) **Single-artifact Metal butterfly 3-way triad crossover (`W13`, `METAL-BUTTERFLY-TRIAD-D512-0`):** on fresh zero-overlap confirmation documents (`Jaccard < 0.25` vs all V3 splits, `5` paired seeds + `6` interleaved fresh subprocess pairs), single SHA-locked `.v1bfly` checkpoints **earn the full 3-way joint quality + size + batch-1 E2E decode speed win against `Tuned_Dense_FP16` at BOTH `d = 512` (`1,131,854 B`, `24.10x` smaller, `-1.0369 nats`, `1.2172x` speed `[1.0963, 1.2787]`) and mixed-radix Paley-12 `d = 768` (`1,689,453 B`, `35.39x` smaller, `-1.4372 nats`, `1.4763x` speed `[1.3756, 1.5212]`)**, while honestly leaving `d = 1024` unclaimed on quality upper CI (`+0.1355 > +0.02` despite `46.55x` smaller & `1.6369x` faster) and publishing `Quantized_Dense_INT4g64` separately (`6.79x–9.96x` larger & `+1.04..+1.44 nats` worse quality, `0.8761x` speed at `d = 512`, `1.0125x` tie at `d = 768`); (3) **Live Qwen skipping, winner certificates & usable next states (`W4, W5, W6, W10, W14`):** on frozen `Qwen2.5-0.5B-Instruct-4bit` (`0` unexplained non-tie divergences), 0-parameter `Prompt_Lookup_Ngram_k4` + causal block verification + KV rollback avoided **`28.83 / 63` serial target steps (`2.147` emitted/block) for `1.0575x` live E2E speedup (`1.21x–1.27x` on math & recall)**, whereas `Parallel_Koopman_Forecast_k4` avoided `6.08 / 63` steps and **lost live wall time (`0.4434x` on `0.5B`, `0.7772x` on `Qwen3-30B-A3B-4bit`)**; spherical covering certificates (`PW_CERT_2, PW_CERT_3`) pruned `53.95%` clustered rows (`0` false certs) vs `0%` on dispersed Qwen `d = 896`; explicit prefix collisions (`PW_CERT_5`) proved sliding-window & EMA shortcuts cannot answer arbitrary late queries (`U6_V3_3Bank_1Attn_Hybrid` `73.96%–85.94%` vs `32.29%` pure EMA on delayed recall; `Speculative_Verification_With_Rollback` required for exact `KV + recurrent + conv + pos` continuity); (4) **Continuous latent reasoning, Koopman answer evolution & bimodal survival (`W7–W9, W14.4`):** `Tied_Continuous_Latent_JointLoss` (`87.50%`, `85.8k` verified answers/s) beat `VQ_Latent` `K=16/64/256` (`15.6%–25.0%`) and equal-wall `Untied_Transformer` (`40.94%`, `32.2k` answers/s) while trailing tiny-`V=19` `Discrete_Scratchpad` (`87.81%`, `163.2k` answers/s), low-dim Koopman lift `[y - x^2, k, 1]` (`PW_CERT_4`) certified **`100.0%` answers through unseen `h = 16` at `> 5.3M` verified answers/s** despite `0.5407` full-state MSE, and `Weighted_M4_Hypothesis_Set` preserved `> 98%` on bimodal $x^2 \equiv a \pmod{23}$ (`PW_CERT_8`, vs `0%` single-mean midpoint collapse); (5) **Fast-forwarding, switching, kEDMD & 3D nonlinear flow (`W1–W3, W11–W12, W15`):** $10^9$-step error propagation (`PW_CERT_1`) paired honest 19-fold Alpöge–Buckmaster phase-drift abstention (`165.35 rad`) with `0.0 ms`-regret W2 hysteresis switching (`4` switches, cached precondition reuse), $d = 1000$ `167,668,501`-monomial implicit cubic kernels (`1.25 ms`), SVD-factored kEDMD Axiom distillation (`Residual DMD < 1e-12`, `Q* = 1,823`), and solver-gated `Sparse_Quadratic_Fourier_Triad` cutting 3D Navier–Stokes FFT RHS calls **`64 -> 25` (`2.56x` fewer calls, `2.23x` faster wall)** at `1.36e-3` intervening error while rejecting unseen $\mathbf{k}_{\text{new}} = (3,2,1)$ (`16 / 16` fallbacks) and V7's `123.4388` curl fake; and (6) **Unassisted clean-room ECA structure discovery (`W16`, `PW_CERT_6, PW_CERT_7`):** an isolated `python3 -I` proposer (`1d40e4f8...`, run **before** `evaluator_only/` extraction) synthesized cyclic segment multisets + CEGIS uniform-flag repair without hints, rediscovered exact Rule 136 horizon forgetting `[0, 1, 4, 16, 64]`, switched autonomously to dual `0`-runs on OR/`254`, transferred `4 / 4` to 4-input rules, exposed string-gate collapse (`80/338 -> 0/338` on `'any_add' -> 'minkowski_sum_equiv'` vs `80/338` semantic check), and achieved **`149.88` bits vs `74`-bit exact partition lower bound at `n = 1024, h = 16` (`668x` faster than `Paths` at `Q = 1`, `13.55x` faster than bit-parallel direct at `Q = 1000`)**. ([VERDICT PHASE-W-FORGET-AND-VERIFY-2026-12-20W](RESULTS.md#L90875 "id:2026-12-20-verdict-phase-w-forget-and-verify"); extends [VERDICT PHASE-V-REPRESENTATION-METAL-NAVIER-STOKES-AND-MOD5-CLOSURE-2026-12-19V](RESULTS.md#L90826 "id:2026-12-19-verdict-phase-v-representation-metal-navier"), [AMENDMENT PR33-INDEPENDENT-AUDIT-CLOSURE-2026-12-19V](RESULTS.md#L90793 "id:2026-12-19-amendment-pr33-independent-audit-closure-2026"), and [VERDICT PHASE-U-STUDY-U1-PHASE-CONTROLLED-RECURSIVE-BUTTERFLY-LM](RESULTS.md#L90756 "id:2026-12-19-verdict-phase-u-study-u1-phase").)
