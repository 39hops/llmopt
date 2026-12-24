# Session Handoff — 2026-12-23-5 (`Carbon_AD215Q` Billion-Horizon Independent Replication, Lean 4 Proofs, Signed-Counter Extensions, & Pre-Frozen `AD2.16-Q`)

- **Branch:** `feat/phase-ad215q-billion-horizon-replication-and-ad216q`
- **Chronological Pre-Inspection Freeze (Commit 1, Strictly Before Unpacking `Carbon_AD215Q.zip` Code or Results):** `0a0b92e9adb2b23fadd4867959fd72a29f96c4ea`
  - `logs/research_2026_12_23ad_q/phase_ad_followup17a_ad215q_preinspection_derivation0.json` (`SHA-256 = 71b32cc264ff9badf34958bf25dffbadb3af690c7f5579f309616f8b7df9ffea`)
  - `logs/research_2026_12_23ad_q/phase_ad_followup19_ad216q_frozen_protocol0.json` (`SHA-256 = 6a3ae2244dc3059e1e55f492b5ae8914ce7f6301f3224e94259e213ca17a2ca9`)
  - `logs/research_2026_12_23ad_q/phase_ad_followup19_ad216q_priced_redundant_state_reuse0.json` (`SHA-256 = 26d7ee343532d70de899fae13d33ad701a91893f9e979120e076a3cb5e223c05`)
  - `scratch/leancheck/PhaseAD215QSignedCountersAndPeriodicPeaks.lean` (`3,006` jobs, `0` `sorry`, `0` custom `axiom`)
- **Governance:** PR #33 remains `OPEN` and unmerged (`autoMergeRequest: null`); Mod-5 promotion hold and `AD2.13-Q` covering-optimality hold active; zero private `.zip`/`.npz`/`.npy` archives tracked in Git; all prior review branches (`afe17424`, `d5dee9a8`), Carbon's `AD2.4–AD2.8` bank, `qserve.py`, and `../axiom` untouched.

---

## 1. Pre-Inspection Derivation (`Commit 1 = 0a0b92e9`) & Byte-for-Byte Packet Replay (`phase_ad_followup17a`, `18`)

1. **Pre-Inspection Blind Agreement & Continuation Non-Identifiability (Item 1):**
   - Derived from the 22-line `Carbon_AD215Q.md` contract before opening any `.py`/`.json`/`AD215Q_Findings.md` file, Commit 1 (`0a0b92e9`) independently recovered all **`18` representative splits (`len = 10`)** and **`6` further within-group splits (`len = 11`)** (`24/24` shortest product-BFS witnesses matching `witness.json`), proved an off-dictionary rule agrees across all `265,719` probes of lengths `1..11` before diverging at `len = 12` (refusing any unconditional continuation claim), and matched `Carbon_AD215Q` with **`0` mismatches across all `6` packet JSONs** (`finite.json`, `signed.json`, `reversal.json`, `fresh.json`, `plateau.json`, `answers.json`; standalone `replay.sh` verified `9/9` `results.sha256` files byte-for-byte).
2. **Exact-Length Equivalence, Nontrivial Cycles, Pair-Distinguishability, & Plateaus (Item 2):**
   - Verified invariance across two distinct raw Moore constructions (`sliding-buffer` up to `339` states in Commit 1 vs `KMP-absorbing` up to `63` states in Follow-Up 18): all `6,774` bounded rules (`42` with nontrivial exact-length backward cycles `p_bwd > 1`, `150` with `p_fwd > 1`) stabilize permanently by **`H = 19` (`final`, ID `825`: `28` at `18` -> `30` at `19..10^9`, median `30`, range `3..63`)**, **`H = 21` (`return`: median `9`, range `1..31`, ID `67`; `odd`: median `13`, range `1..33`, ID `133`)**, **`H = 22` (`flip` across all `7,112`: median `27`, range `1..134`, `max raw = 403`, `3,264` rules with `flip > final` at `10^9`, ID `825`)**, and **`H = 22` (`fresh_110` across `6,774`: median `10`, range `1..33`, ID `133`, completing `AD215Q_Findings.md`'s `"Only four lengths measured"` cell!)**.
   - Verified via independent `|Q| x |Q|` boolean pair-distinguishability recurrence, compressed periodic $10^9$-length distinguishing suffix witnesses, and terminal/phase/clipping mutation detections.

---

## 2. Signed-Counter Challenge, Lean 4 Proofs, & `338/338` Path-Monitor Extension (Items 3 & 4)

1. **Lean 4 Proofs (`PhaseAD215QSignedCountersAndPeriodicPeaks.lean`, `0` `sorry`) & Extreme Saturated-Cut Challenges:**
   - Machine-checked `generic_equal_residue_threshold_separation`, `generic_cross_residue_below_separation`, `three_cycle_saturated_cross_residue_collision` (`6 -> 3` cross-residue saturation merge), `transposition_saturated_never_collides_across_saturation` (`6` saturated endpoint states preserved), `transposition_endpoint_fixed_point_equal_residue_collision`, `joint_orbit_periodicity_in_interior`, and `periodic_peak_and_first_depth_captured_in_bounded_window`.
   - Verified **`690,624` + `31,360` layer-width checks (`0` mismatches)** against unnormalized exact `(s, c)`-DP across `H = 1..105` and extreme cuts `{-40, -5, 0, 1, 8, 25, 60, 120}` across both sign polarities (`signed2`: `1,499,999,990..1,500,000,000`; `signed3`: `999,999,995..1,000,000,002` at `10^9`), 3-cycles, and transpositions (`43` vs `45` states at `H=100, k=80, cut=2`).
2. **Closed All Three Open Signed-Counter Path-Monitor Questions (`338 / 338` at `10^9`, C++17 Literal Verified):**
   - Proved that on `x_i = digitsum_3(i) mod 3`, aligned triples have uniform weight drift $w_0 + w_1 + w_2 \in \{-1, 0, +1\}$ (`0` bounds $C_t \in [-1, +1]$ forever; $\pm 1$ permanently saturates $[C_t \ge \text{cut}]$ by step $\le 36$), yielding exact `10^9`-step counts across all `338` signed counters: **`18` `return` ones (`1,139 + 18 = 1,157` across `7,112`)**, **`46` `odd` ones (`1,935 + 46 = 1,981`)**, and **`58` `fresh_110` ones (`1,164 + 58 = 1,222`)**, alongside `{0: 1632, 1: 3854, 2: 1626}` `final` and `2,664` `flip` — **spot-checked `48 / 48` (`0` mismatches) by a compiled C++17 literal `1,000,000,000`-step loop (`11.37 s`)**! Also measured all-inputs linear $O(H)$ peaks on `12` signed counters across `H in {9, 50, 100}` (`74 / 98 / 51` for 3-cycles vs `220 / 294 / 196` for transpositions at `H = 100`).

---

## 3. Unrelated Substitution Grammars (`G1..G4`) & Pre-Frozen `AD2.16-Q` Priced State Retention (Items 5 & 6)

- **Matched-Cache Grammar & Literal Benchmarks (`phase_ad_followup18`):** Across `G1` (3-uniform `10^9`), `G2` (non-uniform Fibonacci `0->02, 1->210, 2->10` truncated to `10^9`), and `G3` (asymmetric 5-uniform `10^9`), exact-horizon layered minimal machines (`153..4,031 B`) lose query speed (`Q* = None` on `856, 1334, 2000`) due to phase-fragmented layer tables, **whereas 1-table time-homogeneous Hopcroft minimal** (e.g., Net `1334` `flip`: keeping **`1` extra state `134 -> 135`**, same `8` bits, cutting table bytes `4,031 -> 540 B` vs `1,612 B` raw `403`-state teacher) **wins across all 3 grammars (`Q* = 9.1, 8.3, 8.3`) and on `100k` random literals (`G4`, `Q* = 2.69`)**!
- **Pre-Frozen `AD2.16-Q` (`phase_ad_followup19`, `2,880` Unseen Decisions, `6a3ae224...`):** With `5.993 us` mean charged decision fee (`1.881%` median total regret), hindsight oracle spends `+1..2` redundant live bits for reusable `R2/R3` on `288` episodes (plus `1,324` 1-table `R2` wins at tied bits); the frozen selector matches exact oracle representation on **`1,800 / 2,880` (`62.50%`)** and beats exact horizon-minbit `R0/R1` on **`2,504 / 2,880` (`86.94%`, e.g., Net `3036` `H=10^6`: `5 -> 7` live bits cuts table bytes `291 -> 33 B` and total cost `460x`)**, while honestly reporting **`169 / 2,880` (`5.87%`) over-compilation losses** vs uncompiled `R4` and `1,667` cold/short episodes where `R4` is rightly chosen so the `5.99 us` decision fee is pure overhead.
