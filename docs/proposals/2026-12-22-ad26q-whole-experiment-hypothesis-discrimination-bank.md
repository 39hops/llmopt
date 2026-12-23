# Banked Investigation `AD2.6-Q` — Learned Whole-Experiment Construction & Adaptive Hypothesis Discrimination (Unarmed)

- **Date Banked:** 2026-12-22
- **Status:** `BANKED_UNARMED_FOR_NEXT_PHASE` (no external publication; PR #33 and Mod-5 computational census promotion hold remain unchanged; private packet archives remain outside Git)
- **Track Separation:** Preserves Carbon's existing `AD2.4–AD2.8` weightspace/readout/isotopy research bank (`docs/proposals/2026-12-22-ad24-to-ad28-next-phase-research-bank.md`) intact as a separate track. Following the local naming convention from `AD25_Findings.md`, **`AD2.4-L`** denotes sparse law discovery, **`AD2.5-Q`** denotes single-cell refutation question learning, and **`AD2.6-Q`** denotes learned multi-query whole-experiment construction and adaptive hypothesis discrimination.

---

## 1. Empirical Motivation from `AD2.4-L`, `AD2.5-Q`, and Fresh Generator Trials

1. **Why Myopic Single-Cell Acquisition (`AD2.5-Q`) Beats Random Cells Yet Ties/Trails Random Whole Equations:**
   - In `AD2.5-Q` (`600` primary tables across `24`-element uniform 1-switch, identity-preserving 1-switch, and identity-preserving 3-switch families at `cap = 45`), the learned 14-feature single-cell policy
     $$4l + g - 4p + v + 5\mathbf{1}[h > 0] - \mathbf{1}[f > 0] + 5\mathbf{1}[v > 0] + \mathbf{1}[v > 1]$$
     exposed **`290 / 600`** false tables (`48.33%`) versus **`107 / 600`** (`17.83%`) for random single cells (`+30.50 pp`, paired 95% interval `[+25.83, +35.17]`), **`219 / 600`** for observed degree tension, and **`252 / 600`** for most-votes.
   - However, post-initial controls revealed an honest null/negative result against two simpler comparators:
     - **Dropping output-frequency features (`no_output`):** **`309 / 600`** (`-3.17 pp`, `[-8.00, +1.67]`),
     - **Sampling random whole equations (`triple`):** **`310 / 600`** (`-3.33 pp`, `[-8.67, +2.17]`).
2. **Touch Rate vs Witness-Completion Decomposition:**
   - Every direct refutation requires two distinct capabilities: **(A) touching at least one edited/violating cell** and **(B) completing all four lookups of a violating equation `((a * b) * c) != ((a * c) * b)`**.
   - Random single-cell sampling touches edited cells frequently (`350 / 600`) but rarely closes an equation (`107 / 350 = 30.6%` witness-given-touch).
   - `AD2.5-Q`'s learned single-cell rule achieves near-perfect proof completion once a region is touched (`290 / 298 = 97.3%` witness-given-touch), yet its neighborhood-clustering bias explores fewer distinct regions (`298 / 600` touches; `302 / 310` misses never touch an edited cell).
   - Random whole-equation sampling (`(a, b, c)`) naturally couples exploration (`337 / 600` touches) with equation closure (`310 / 337 = 92.0%` witness-given-touch) by purchasing complete `<= 4`-cell prospective tests.

---

## 2. Pre-Registrable `AD2.6-Q` Protocol (Unarmed — Awaits Explicit Next-Phase GO)

### `AD2.6-Q1` — Acquisition Over Complete Prospective Multi-Cell Experiments
- **Action Space Shift:** Replace myopic single-cell scoring `(i, j)` with scoring over **complete prospective equation experiments** $E = (r, \sigma)$, where $r \in \mathcal{R}$ is a candidate algebraic law from the frozen `AD2.4-L` discovery grammar and $\sigma : \text{Vars}(r) \to \{0, \dots, n-1\}$ is a variable assignment whose missing lookup chain $\Delta(E \mid T) \subseteq \{0, \dots, n-1\}^2 / S_2$ costs $1 \le |\Delta(E \mid T)| \le 4$ new unordered purchases.
- **Experiment-Level Features (Zero Corruption-Family Leakage):**
  1. Incremental purchase cost $c(E \mid T) = |\Delta(E \mid T)|$ (rewarding reuse of already-purchased intermediate cells `(a * b)` or `(a * c)` across intersecting equations),
  2. Novel symbol/neighborhood coverage per marginal purchase (`unseen_rows_touched / c(E | T)`, counteracting the `298 / 600` hub over-concentration of `AD2.5-Q`),
  3. Cross-equation overlap count (how many *other* partially observed equation instances become `1`-query testable if $\Delta(E \mid T)$ is purchased),
  4. Contradiction-vote tension (whether two partially evaluated equations already predict conflicting values for an unpurchased target cell in $\Delta(E \mid T)$).
- **Mandatory Paired Controls (Non-Negotiable):**
  1. **`random_whole_equations`** (independent random triples purchasing missing cells with observation reuse — the `310 / 600` `AD2.5-Q` benchmark),
  2. **`shuffled_order_of_same_final_queries`** (presenting the exact final unordered query set purchased by the learned policy in a uniformly shuffled order, isolating genuine adaptive sequential value from static final-subgraph geometry),
  3. **Frozen `AD2.5-Q` single-cell rule** (`[4, 0, 0, 1, -4, 1, 0, 0, 5, -1, 0, 0, 5, 1]`) and its **`no_output` ablation**,
  4. **`random_cells`** and **`most_votes`**.

### `AD2.6-Q2` — Adaptive Multi-Hypothesis Discrimination Across Competing Algebraic Theories
- **Beyond Single-Law Refutation:** Given an anonymous partial binary operation under strict `15%` unordered query cap (`floor(0.15 * n(n+1)/2)`) with **hidden family labels**, discriminate among multiple competing candidate theories extracted by `AD2.4-L`:
  - $\mathcal{H}_{\text{AbelianGroup}}$: commutative + associative (`(a * b) * c = a * (b * c)`),
  - $\mathcal{H}_{\text{MedialQuasigroup}}$: medial / entropic (`(a * b) * (c * d) = (a * c) * (b * d)`, satisfied by affine non-associative quasigroups such as $2(a + b) \bmod 19$ where associativity fails!),
  - $\mathcal{H}_{\text{MoufangOrBol}}$: weak loop/alternativity identities (`(a * a) * b = a * (a * b)`),
  - $\mathcal{H}_{\text{UnstructuredLatin}}$: symmetric/general Latin square violating all low-arity algebraic laws (including newly generated identity-preserving $2 \times 2$ switches, order-3 $3 \times 3$ coset trades, and multi-factor product corruptions).
- **Strict Epistemic & Verification Fences:**
  1. Only directly purchased (or explicitly promised mirror) entries may witness a refutation; **no conditional deduction is ever recorded as an observation or training label**.
  2. Absence of a refutation within budget yields **`SURVIVING_HYPOTHESIS_SET_UNREFUTED` (`UNKNOWN`)**, never a `"verified clean"` certificate.
  3. Every episode must pass a **standalone zero-import transcript verifier** auditing budget caps, move legality, and witness evaluations solely from serialized logs.
