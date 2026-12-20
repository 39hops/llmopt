# Session Handoff — `2026-12-19-1-phase-v-representation-metal-and-navier-stokes`

- **Date / Machine:** `2026-12-19`, Mac (`Apple M3 Pro`, 36 GB unified memory, `applegpu_g15s`).
- **Active Branch:** `feat/phase-v-representation-metal-and-navier-stokes` (local only; PR #33 local repair branch `feat/phase-t-discovery-search-controls-and-errata` @ `0c5eff37a481862459a5c8ba9883a1502343b018` preserved unmerged and unpushed per relay governance; `llmopt/lab/qserve.py` and `/Users/artin/code/axiom` @ `69c6c0babffb` `IV=11` untouched).
- **RESULTS.md Anchors:**
  - `AMENDMENT PR33-INDEPENDENT-AUDIT-CLOSURE-2026-12-19V` (`RESULTS.md` L90793)
  - `AMENDMENT PHASE-U-V0-INTEGRATION-AND-EXIT-GATE-2026-12-19V` (`RESULTS.md` L90810)
  - `VERDICT PHASE-V-REPRESENTATION-METAL-NAVIER-STOKES-AND-MOD5-CLOSURE-2026-12-19V` (`RESULTS.md` L90826)

## Summary of Completed Work (`V0` through `V9` + `260 / 260` Lean 4)

1. **`V0` (Complete Audit Closure & Exit Gate — `20/20` rows, `0` blocked):**
   - Unified fail-closed Mod-5 Stage-3 (`16,379` identities) & Stage-4 bijection validator (`llmopt/weightspace/mod5_bijection_validator.py`); checked `__int128` C++23 lowering on `TASK_B05` (`-17,509,995,351,216,488,448` across `343/343` UBSan & `-O3` vectors); monotonic-deadline `16/16`-retention plateau fork (`0/10` true MLX LoRA forgetting, withdrawing `7/10`); partial-overlap-checked Haar synthesis (`22.671x` b64 / `131.763x` b1 vs LAPACK QR); `U1` `M=4` `64.0` real-row support separated from `2 -> 1` parity connectivity; `U5` bias-aware 24-layer `Qwen2.5-0.5B` `v_proj + v_bias` GQA gauge (`0.0%` token flips); all `139/139` prior December receipts preserved bit-identical.
2. **`V1` (Fused Apple Metal Phase & Paley-12 Butterflies):**
   - `llmopt/kernels/phase_butterfly_metal.py` threadgroup-staged Metal kernels accelerated trained 4-block `d=256` `M16_r4` KV-cached decode **`9.356x` vs eager MLX (`115.34 -> 1,079.18 tok/s`, `0/48` flips)** and reversible $O(1)$-activation LM training **`5.026x` (`7,813.6 -> 39,271.0 tok/s`)**, trailing dense GEMV at `d=256` (`0.770x`) and crossing over at `d >= 1024` (`1.30x` to `3.92x` at `d=4096`). Exact-width `d=192` Paley-12 $H_{12} \otimes H_{16}$ ($H_{12}^\top \ne H_{12}$) achieved **`4.5618 nats`**, beating `Exact_Dense_d192` (`5.1231`), `Fixed_Paley12` (`4.5939`), and `Padded_Crop_256_to_192` (`4.5798`).
3. **`V2` & `V3` (Zero-Materialization Token Table & Single-Artifact Triad):**
   - Confirmed `94.6614%` tied FP16 table share on `d=256` `M4/r0` (`364,916 B` actual INT4 `.v1bfly`); zero-materialization `Tied_INT4_Group64` (`13.21x` vs `Dense_d256`) lost `+0.0118 nats` vs `+0.5734 nats` for byte-matched `LowRank_r64` (`effective spectral rank 230.21/256`, Tammes crowding).
   - Single SHA-locked `v3_promoted_d256_m16_r4_int4g64_s101.v1bfly` (`572,809 B`, `12.8314x` smaller) beat `Tuned_Dense_d256` (`-0.3900 nats`, `5/5` paired seeds) and `Fixed_FWHT_r4` (`-0.3543 nats`, `5/5` seeds) on near-duplicate-purged confirmation docs (`Jaccard < 0.25`) and ran **`9.1484x` faster than eager MLX**, while reaching **`0.9447x` (`95% CI [0.9123, 0.9656]`)** vs SLC-resident `Tuned_Dense_d256` FP16 GEMV across `6` interleaved fresh subprocess pairs -> **joint 3-way win over same-width dense GEMV at `d=256` honestly NOT claimed**. `hybrid_3bank_1attn_4L` won fresh `ctx=768` matched-state LM (`5.6391` vs `6.1574 nats` sliding-window).
4. **`V4` (Final Five Mod-5 Survivors — `358 / 358` Stage-4 Complete):**
   - Explained `s1 = 507375` as the $4 \times 4$ active subgrid (`|Stab_{G200}| = 8`, `rank(P_1) = 7`, 2D kernel `{u_4 <= 0, v_4 <= 0}`, explicit integer 5-class collision ray); dead-column removal + cross-class splits + unimodular $GL_9(\mathbb{Z})$ orbit transport (`1.8947x` speedup) closed and pure-Python-`int`-verified **all `5/5` final orbits (`319, 320, 327, 328, 329` = `750/750` pairs -> `358 / 358` Stage-4 complete, `68,000 / 68,000` pairs, `0` remaining Stage-4 open keys)** while strictly retaining `2 <= d_min(5) <= 3` pending external PR #33 review and Stage-1 stream replay.
5. **`V5–V9` (Subgoal Synthesis, Chart Switching, Self-Similar Navier–Stokes, Analytic Continuation & Proof Maps):**
   - `V5`: Blinded 2-stage subgoal synthesis lifted `U4` `26/52 -> 33/52` (`Cohort B: 0/12 -> 4/12`) and solved **`16/36` (`18/36` w/ replay, `0` false accepts)**; superpermutation coverage and ambiguous graph-deck controls passed 100%.
   - `V6`: Gain-aware projective/ETD chart switching (`0 in [v]` refused) certified **`8/8` finite + `2/2` singular abstentions (`5.36x` lower bit-cost than precision alone)** and tamed `413.86x` nonnormal shear transient growth.
   - `V7`: Self-similar Navier–Stokes verified 3D $\delta^{-1/4}$ gradient $L^2$ scaling (`sqrt(2)` per `S = log 4`), blindly recovered `(x_0, T=1.0, S=log 4, Rz_90)` (`0.0` held-out err), and **rejected the divergence-free rotating fake via pressure-free momentum curl `118 + 2.4*pi/log(4) = 123.43883217`**.
   - `V8`: Domain-guarded outward intervals enclosed $\zeta(s)$/$\xi(s)$, Flint Hills $S(2000)$, `> 2^53` $\pi$-convergents, $10^{15}$ $SO(3)$ Rodrigues powers, and `144` late ($T = 100..2400$) Mandelbrot escapes.
   - `V9`: Standalone `16.9 KB` second checker verified `orbit 329`'s `1.918x`-compressed `30,078`-leaf witness (`0.2678 s`, `9/9` mutations rejected, `3/3` rewrites passed), verified Whitehead (`4`-constraint minimal core) & Banks-vs-Kerr (`3.81x/15.69x` Lean compression) patterns and `10.04x` self-discovered lemma text compression, and live-compiled **`260 / 260` cumulative Lean 4 propositions (`PV_CERT_1..10`, `0 sorry`, `0 native_decide`, `0 warnings`)**.

## Queue & Machine State

- **Nothing armed or running.** Both `feat/phase-t-discovery-search-controls-and-errata` (`0c5eff37`) and `feat/phase-v-representation-metal-and-navier-stokes` are clean, local, and ready for Artin's review / push GO.
