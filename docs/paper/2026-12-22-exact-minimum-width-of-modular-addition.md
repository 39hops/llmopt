# The Exact Minimum Hidden Width of One-Layer ReLU Modular Addition

**Status:** Internal Preprint Draft — Do Not Publish Externally (Pending Independent Source Review)  
**Date:** 22 December 2026  
**Formal Verification:** Dual independent Lean 4 (`v4.33.0-rc2`) developments + bidirectional specification-equivalence bridge, replayed via `leanchecker` with standard axioms `{propext, Classical.choice, Quot.sound}` only.

---

## Abstract

We determine the exact minimum hidden width required for a one-hidden-layer ReLU neural network with arbitrary learned operand embeddings and an affine multiclass readout (without direct input-to-score skip connections) to compute modular addition $(a, b) \mapsto (a + b) \bmod n$ on $(\mathbb{Z}/n\mathbb{Z})^2$:

$$d_{\min}(n) = 3 \qquad \text{for every integer } n \ge 3,$$

while $d_{\min}(2) = 2$. Both the constructive upper bound at width $3$ and the impossibility of width $d \le 2$ hold uniformly over **every linearly ordered commutative ring** $R$ (in particular $\mathbb{Z}$, $\mathbb{Q}$, and $\mathbb{R}$): three hidden ReLU neurons with exact integer parameters strictly separate the true sum from all $n - 1$ competing residues on every input cell, whereas two hidden ReLU neurons cannot do so even with unrestricted real embeddings, shared or unshared lookup tables, hidden biases, and class-dependent readout biases.

We further characterize the exact sensitivity of $d_{\min}(n)$ to tie-breaking rules and architectural relaxations. Replacing strict argmax classification by **deterministic fixed-priority tie-breaking** (such as lowest-index `argmax`, or any fixed integer ranking) preserves $d_{\min}(n) = 3$ for all $n \ge 3$ over $\mathbb{R}$ and $\mathbb{Z}$, whereas **weak maximizer membership** ($a + b \in \arg\max_c L_c(a,b)$) collapses trivially to width $0$ without yielding a unique prediction. Moreover, every structural hypothesis of the main theorem is **individually load-bearing**, with distinct exact minima once relaxed:
- relaxing $n \ge 3$ to $n = 2$ lowers the strict minimum width to **$2$**;
- replacing ReLU by $\cos$ under the **same affine readout** ($\beta_c$ free) lowers the strict minimum width to **$1$** for every $n \ge 2$ (and to **$2$** for $n \ge 3$ if zero output bias $\beta_c \equiv 0$ is additionally imposed);
- adding a **second ReLU hidden layer** (still no skip connections) lowers the minimum *maximum hidden-layer width* $\max(d_1, d_2)$ to **$2$** for every $n \ge 3$ (matching $2$ at $n = 2$, while width-$1$ scalar chains fail at every depth for all $n \ge 2$);
- permitting **direct additive input-to-score skip connections** $A_{c,a} + B_{c,b}$ lowers the strict minimum nonlinear width to **$1$** at $n \in \{2, 3\}$ (even with tied $U = V$ and $A = B$) and to **$2$** whenever $4 \mid n$ (with width $2$ sufficient for every $n \ge 1$).

Every theorem in the declaration map (Table 5.2 and `docs/mod_add_width_claim_registry.json`) is verified inside the Lean 4 kernel and replayed via `leanchecker` without external computational certificates.

---

## 1. Introduction

Modular addition $(a, b) \mapsto (a + b) \bmod n$ on a finite cyclic group $\mathbb{Z}/n\mathbb{Z}$ is the canonical benchmark for mechanistic interpretability, grokking dynamics, and algebraic feature emergence in neural networks. When trained with weight decay or margin-maximizing implicit bias at moderate overparameterization, single-hidden-layer networks organize into Fourier ("clock") or piecewise-linear ("pizza") circuits whose width scales with the number of active frequencies.

A sharper foundational question concerns **exact representational capacity** rather than gradient-descent dynamics: *when both operand embedding tables and the multiclass affine readout are completely unconstrained, how many ReLU hidden units are strictly necessary and sufficient to compute $(a + b) \bmod n$ exactly on all $n^2$ input pairs?*

At first glance, two contrasting intuitions pull in opposite directions:

1. **Unconstrained embeddings vs. fixed interpolation.** In standard piecewise-affine approximation on $\mathbb{R}^d$, lower bounds count hyperplane kinks of a fixed continuous function. Here, however, only the discrete winning class on the finite grid $(\mathbb{Z}/n\mathbb{Z})^2$ is prescribed, and the network may map residues $a, b \in \mathbb{Z}/n\mathbb{Z}$ to *arbitrary* points $U_a, V_b \in R^d$ in any order.
2. **Periodic wrap-around vs. convex ReLU hinges.** With a periodic activation such as $\cos$, two hidden units implement exact angle addition for every modulus $n \ge 2$ via $\cos(\frac{2\pi}{n}(a + b - c)) = \cos(\frac{2\pi}{n}c)\cos(\frac{2\pi}{n}(a+b)) + \sin(\frac{2\pi}{n}c)\sin(\frac{2\pi}{n}(a+b))$. Whether two piecewise-linear ReLU units can exploit clever non-monotone embeddings to emulate wrap-around on small or prime moduli is far less obvious—especially since width $2$ *does* suffice at $n = 2$ (XOR) and, as we prove in Section 3, width $2$ *also* suffices for every $n \ge 2$ as soon as two ReLU hidden layers are allowed.

### Main Contributions

1. **Universal Exact Width Spectrum ($d_{\min}(n) = 3$ for all $n \ge 3$ over Ordered Rings).** Theorem 2.2 proves that a one-hidden-layer additive ReLU network over any linearly ordered commutative ring $R$ strictly computes modular addition on $(\mathbb{Z}/n\mathbb{Z})^2$ at hidden width $d$ if and only if $d \ge 3$ (for $n \ge 3$). In particular, exact integer weights ($R = \mathbb{Z}$) achieve width $3$ with uniform score margin $1$, while no real-weighted network ($R = \mathbb{R}$) exists at width $2$.
2. **Division-Free, Perturbation-Free Combinatorial Geometry Proof.** Appendix A presents a standalone, self-contained proof combining five ingredients:
   - *Direct strictness injectivity* on all active embedding and readout coordinates without perturbing parameters or assuming a field;
   - *Division-free $2 \times 2$ readout determinants* turning opposite-shift active comparisons into translation-invariant order edges;
   - *Maximal-chain translation tiling* of $\mathbb{Z}/p\mathbb{Z}$ by an inclusion-maximal agreement clique $C$ and Pareto-minimal source antichain $S$ ($|C| \cdot |S| = p$), forcing monochromatic shift types at prime $p$;
   - *Anchor reflection counting* around the maximum-$Y$ full anchor cell $m$, bounding $p \le 1 + 2|\text{bad}|$ in one step (immediately ruling out Type A for all $p \ge 4$ and Type B for all $p \ge 6$);
   - *Subgroup restriction* reducing arbitrary composite $n \ge 3$ to $\{3, 4, 5\}$ or primes $p \ge 7$, together with self-contained closures at $n \in \{3, 4, 5\}$.
3. **Tie-Breaking Taxonomy & Fixed-Priority Argmax Invariance.** Section 2.3 and Theorems 2.4–2.6 separate strict classification, deterministic fixed-priority tie-breaking (`argmax` with fixed class order), weak maximizer membership, input-dependent tie rules, and finite-precision rounding. Fixed class priorities preserve $d_{\min}(n) = 3$ over $\mathbb{R}$, $\mathbb{Q}$, and $\mathbb{Z}$ via an affine readout-bias shift that leaves all hidden representations untouched.
4. **Complete Individual Hypothesis Sharpness.** Section 3 proves that **every** structural assumption of Theorem 2.2 ($n \ge 3$, single hidden layer, absence of direct input-to-score skip connections, ReLU vs. periodic activation, and deterministic vs. weak tie handling) is individually necessary: relaxing any single one permits strict width $\le 2$.
5. **Dual Independent Lean 4 Formalizations & Zero-Shortcut Equivalence Bridge.** Section 5 documents two independently written Lean 4 proofs (`ModAddMinWidth` and `AB12_Universal` / `FiniteWidth` / `RealWidth` / `PriorityWidth`) and a third verification module (`ModAddWidthBridge`) proving bidirectional network and logit translations across all model interfaces without invoking either width theorem.

---

## 2. Architecture, Assumptions, and Main Theorems

### 2.1 Explicit Model Specification

Let $n \ge 1$ and $d \ge 0$ be integers, and let $(R, +, \cdot, 0, 1, \le)$ be a **linearly ordered commutative ring**: a commutative ring equipped with a total order $\le$ such that $x \le y \implies x + z \le y + z$ and $0 < x,\ 0 < y \implies 0 < xy$ (with $0 < 1$). Examples include $\mathbb{Z}$, $\mathbb{Q}$, $\mathbb{R}$, and lexicographically ordered polynomial rings such as $\mathbb{Z}[t]$. Define the ReLU activation $\operatorname{relu} : R \to R$ by

$$\operatorname{relu}(x) = (x)_+ = \max(x, 0) = \begin{cases} x & \text{if } 0 \le x, \\ 0 & \text{if } x < 0. \end{cases}$$

**Definition 2.1 (One-Hidden-Layer Additive ReLU Network).** A width-$d$ network $\mathcal{N} = (U, V, W, \beta)$ on $\mathbb{Z}/n\mathbb{Z}$ over $R$ consists of:
- two unconstrained operand lookup tables $U, V : (\mathbb{Z}/n\mathbb{Z}) \to R^d$,
- a multiclass linear readout table $W : (\mathbb{Z}/n\mathbb{Z}) \to R^d$, and
- a class-dependent readout bias $\beta : (\mathbb{Z}/n\mathbb{Z}) \to R$.

On input $(a, b) \in (\mathbb{Z}/n\mathbb{Z})^2$, the network assigns to each candidate class $c \in \mathbb{Z}/n\mathbb{Z}$ the score (logit)

$$L_c(a, b) \;=\; \beta_c + \sum_{k=0}^{d-1} W_{c,k}\,\operatorname{relu}(U_{a,k} + V_{b,k}).$$

**Remark 2.1 (Equivalent Parameterizations: One-Hot Concatenation and Hidden Biases).**
1. *Concatenated one-hot linear layer:* Writing $e_a, e_b \in R^n$ for standard basis vectors, any linear map $R^{2n} \to R^d$ applied to $(e_a, e_b)$ evaluates to $U_a + V_b$, where $U_a$ and $V_b$ are the $a$-th and $(n+b)$-th columns of the first-layer weight matrix.
2. *Shared hidden bias:* Allowing an explicit hidden bias $h \in R^d$ inside the activation, $\operatorname{relu}(\tilde{U}_{a,k} + \tilde{V}_{b,k} + h_k)$, does not enlarge the function class at any width $d$: setting $U_{a,k} = \tilde{U}_{a,k} + h_k$ and $V_{b,k} = \tilde{V}_{b,k}$ (or folding $h_k$ into $V$) preserves every score $L_c(a, b)$ identically.
3. *Shared vs. distinct operand tables:* Our lower bound forbids solutions even when $U$ and $V$ are completely independent, while our width-$3$ integer upper bound uses a single shared integer embedding $E(x) = (x, x, x) \in \mathbb{Z}^3$ together with a hidden-bias vector $h = (0, 1 - n, -n) \in \mathbb{Z}^3$. Thus $d_{\min}(n) = 3$ holds identically whether operand embeddings are tied or untied and whether hidden biases are present or folded.

### 2.2 Universal Strict Minimum-Width Theorem

**Definition 2.2 (Strict Argmax Classification).** A network $\mathcal{N}$ **strictly computes** modular addition on $\mathbb{Z}/n\mathbb{Z}$ if for every $(a, b) \in (\mathbb{Z}/n\mathbb{Z})^2$ and every competing class $c \in \mathbb{Z}/n\mathbb{Z}$ with $c \ne (a + b) \bmod n$,

$$L_c(a, b) \;<\; L_{(a+b)\bmod n}(a, b).$$

**Theorem 2.2 (Universal Strict Minimum Width over Ordered Commutative Rings).** *Let $n \ge 3$ and $d \ge 0$ be integers, and let $R$ be any linearly ordered commutative ring. There exists a width-$d$ network over $R$ of the form in Definition 2.1 that strictly computes modular addition on $\mathbb{Z}/n\mathbb{Z}$ if and only if $d \ge 3$.*

*Specifically:*
1. *(Integer Upper Bound at $d = 3$, valid for all $n \ge 1$):* Identify $\mathbb{Z}/n\mathbb{Z}$ with $\{0, 1, \dots, n-1\}$. Setting $s(a,b) = a + b \in \{0, \dots, 2n-2\} \subset R$, the width-$3$ sawtooth feature
   $$r(a, b) \;=\; (s)_+ - n\,(s + 1 - n)_+ + n\,(s - n)_+$$
   equals $(a + b) \bmod n$ in $R$ on all $n^2$ grid points, and the affine readout
   $$L_c(a, b) \;=\; 2c\,r(a, b) - c^2$$
   satisfies $L_y(a,b) - L_c(a,b) = (y - c)^2 \ge 1$ for $y = (a+b)\bmod n$ and every $c \ne y$.
2. *(Universal Lower Bound at $d \le 2$, valid for all $n \ge 3$):* For every $n \ge 3$ and every linearly ordered commutative ring $R$ (including $R = \mathbb{R}$), no width-$d$ network with $d \in \{0, 1, 2\}$ strictly computes modular addition on $\mathbb{Z}/n\mathbb{Z}$.
3. *(Sharp Boundary at $n = 2$):* At $n = 2$, width $d = 2$ strictly computes addition on $\mathbb{Z}/2\mathbb{Z}$ over $\mathbb{Z}$ (with margin $1$): taking $r(a,b) = (a+b)_+ - 2(a+b-1)_+ \in \{0, 1\}$ and $L_0 = 0$, $L_1 = 2r - 1$ gives $L_y - L_{1-y} = 1$ on all four pairs.

### 2.3 Tie-Breaking Taxonomy and Fixed-Priority Argmax

In deployed inference implementations (such as `torch.argmax`, NumPy `argmax`, or C index scans), ties at the maximum logit are resolved deterministically rather than rejected. Care is needed to distinguish four inequivalent predicates on a score tensor $L_c(a, b)$:

| Classification Semantics | Formal Winning Condition ($\forall c \ne y = a+b$) | Unique Prediction? | Minimum Width ($n \ge 3$) | Formal / Scope Evidence |
| :--- | :--- | :---: | :---: | :--- |
| **Strict argmax** | $L_c(a,b) < L_y(a,b)$ | Yes | **$3$** (any ordered ring $R$) | `FiniteWidth.spectrum`, `min_width_modular_addition_ordered_ring` |
| **Fixed priority over $\mathbb{R}$** ($r : \mathbb{Z}/n\mathbb{Z} \to \mathbb{R}$; total tie rule iff $r$ injective) | $L_c(a,b) < L_y(a,b)$ or $\bigl(L_c = L_y \land r(c) < r(y)\bigr)$ | Yes iff $r$ injective (`existsUnique_hasLexWin_of_injective`) | **$3$** (over $\mathbb{R}$; hand proof over any ordered field $F$) | `PriorityWidth.spectrum`, `PriorityWidth.first_spectrum`, `carbon_priority_spectrum` |
| **Fixed integer priority over $\mathbb{Z}$** ($r : \mathbb{Z}/n\mathbb{Z} \to \mathbb{Z}$) | $L_c(a,b) < L_y(a,b)$ or $\bigl(L_c = L_y \land r(c) < r(y)\bigr)$ | Yes iff $r$ injective | **$3$** (over $\mathbb{Z}$) | `ModAddSharpness.carbon_int_arbitrary_priority_spectrum`, `carbon_int_first_index_spectrum` |
| **Weak maximizer membership** | $L_c(a,b) \le L_y(a,b)$ | **No** ($L \equiv 0$ ties all $n$ classes; `weak_maximizer_ambiguous`) | **$0$** ($U = V = W = 0,\ \beta = 0$) | `PriorityWidth.zero_weak`, `carbon_weak_maximizer_width_zero` |
| **Input-dependent tie-breaker** $r(a,b,c)$ | Lexicographic in $(L_c(a,b), r(a,b,c))$ | Yes (via oracle in $r$) | **$0$** ($L \equiv 0,\ r(a,b,c) = \mathbf{1}_{c=a+b}$) | `input_dependent_priority_collapses_to_width_zero` |
| **Bit-level / quantized execution** (IEEE binary64, fixed-point, floor vs. nearest) | Depends on format, midpoint tie rule, dynamic range | Format-dependent | Separate arithmetic model (Remark 2.6) | `floor_vs_nearest_three_quarter_step`, `floor_negative_shift_drops_bin` |

**Definition 2.3 (Fixed-Priority Lexicographic Classification).** Let $r : \mathbb{Z}/n\mathbb{Z} \to R$ be an input-independent class priority function. A network $\mathcal{N}$ **computes modular addition under priority $r$** if for all $a, b, c \in \mathbb{Z}/n\mathbb{Z}$ with $c \ne y := (a + b)\bmod n$,

$$L_c(a, b) < L_y(a, b) \quad\text{or}\quad \bigl(L_c(a, b) = L_y(a, b) \;\text{and}\; r(c) < r(y)\bigr).$$

When $r$ is **injective** (for instance $r(c) = -c$, which selects the **first / lowest-index** maximum in $\{0, 1, \dots, n-1\}$), the lexicographic order on $(L_c(a,b), r(c))$ is a strict total order on classes for every input $(a,b)$, so every network produces a unique deterministic prediction $\hat{y}(a,b) \in \mathbb{Z}/n\mathbb{Z}$ (`ModAddWidthBridge.existsUnique_hasLexWin_of_injective`), and $\hat{y}(a,b) = (a+b)\bmod n$ everywhere if and only if Definition 2.3 holds. If $r$ is **not** injective, equal priorities $r(c) = r(y)$ cannot break a score tie in favor of $y$; when $r$ is constant, Definition 2.3 reduces identically to Definition 2.2 (`isPrioritySolution_const_iff_isStrictSolution`).

**Theorem 2.4 (Fixed-Priority Invariance over $\mathbb{R}$ and Ordered Fields).** *Let $n \ge 3$ and let $r : \mathbb{Z}/n\mathbb{Z} \to F$ be any fixed class priority function over a linearly ordered field $F$ (mechanically formalized in Lean 4 for $F = \mathbb{R}$ in `PriorityWidth.bias_only` and `PriorityWidth.spectrum`, with the identical ratio proof valid over any ordered field $F$ such as $\mathbb{Q}$). If $\mathcal{N} = (U, V, W, \beta)$ computes modular addition at width $d$ under priority $r$, then there exists $\delta \in F$ with $\delta > 0$ such that for every $0 < \varepsilon < \delta$, the bias-shifted network $\mathcal{N}_\varepsilon = (U, V, W, \beta + \varepsilon r)$ (preserving hidden width $d$, embeddings $U, V$, and readout weights $W$) **strictly** computes modular addition. Consequently, $d_{\min}^{(r)}(n) = 3$ for every $n \ge 3$.*

**Theorem 2.5 (Division-Free Integer Strictification for Arbitrary Fixed Integer Priorities).** *Let $n \ge 3$ and suppose $\mathcal{N} = (U, V, W, \beta)$ is an **integer-weighted** network ($R = \mathbb{Z}$) of width $d$ that computes modular addition under an arbitrary fixed integer priority $r : \mathbb{Z}/n\mathbb{Z} \to \mathbb{Z}$. Let $M = 1 + \max_c r(c) - \min_c r(c) \ge 1$ (if only the priority order matters, rank-compressing $r$ into $\{0, \dots, n-1\}$ first sets $M = n$, matching $\beta'_c = n\beta_c - c$ for first-index `argmax`). Then the integer-weighted network $\mathcal{N}' = (U, V, MW, M\beta + r)$ has the same hidden width $d$ and **strictly** computes modular addition over $\mathbb{Z}$ (`ModAddSharpness.strictifyArbitraryPriorityInt_isStrictSolution`). This scaling is sufficient (no necessity of multiplier $M$ is claimed) and expands score dynamic range by $M$ plus offset $|r(c)|$. Hence $d_{\min}^{(r)}(\mathbb{Z}, n) = 3$ for all $n \ge 3$ (`ModAddSharpness.carbon_int_arbitrary_priority_spectrum`).*

**Remark 2.6 (Exact Arithmetic vs. Floor and Round-to-Nearest Floating-Point Execution).** Theorem 2.4 is an exact-real statement, and distinct finite-precision rounding modes behave differently near grid points:
1. *Floor binning vs. negative shifts:* On a uniform step-$q$ grid ($q > 0$) at $\beta_c = m q$, floor binning $\lfloor x / q \rfloor q$ maps $\beta_c + \delta$ back to $m q$ for non-negative shifts $0 \le \delta < q$ (`quantized_floor_erases_small_priority_shift`), whereas any small **negative** shift $-q \le \delta < 0$ drops immediately to $(m - 1) q$ (`ModAddSharpness.floor_negative_shift_drops_bin`).
2. *Round-to-nearest (IEEE 754 binary64 / binary32 / binary16):* Nearest-grid rounding erases perturbations strictly below the **half-ulp midpoint** ($|\delta| < q / 2$; `ModAddSharpness.nearest_erases_below_half_step`), whereas for $q / 2 < \delta < q$ floor and nearest diverge! Concretely, in IEEE `binary64` at $\beta = 1$ ($q = \operatorname{ulp}(1.0) = 2^{-52}$) with $\delta = \tfrac{3}{4} q = 3 \cdot 2^{-54}$, floor returns $1$, whereas round-to-nearest-even returns $1 + 2^{-52} > 1$ (`ModAddSharpness.floor_vs_nearest_three_quarter_step`). At exact midpoints $|\delta| = q / 2$, ties-to-even depends on the least-significant significand bit; across binade boundaries ($2^e$, where negative spacing is $q / 2$ and positive spacing is $q$), subnormal ranges, fused/unfused accumulation, and overflow/saturation, bit-level execution must be verified in the target format rather than inferred from exact-ring theorems.

---

## 3. Complete Individual Necessity of Architectural Hypotheses

Every structural assumption of Theorem 2.2 is individually load-bearing. Importantly, certifying an exact *minimum* width $k$ under a relaxed hypothesis requires **both** a construction at width $k$ and an adjacent impossibility theorem excluding every width $d \le k - 1$ under the identical conventions:

| Relaxed Hypothesis | Conventions Kept Fixed | Objective | Exact Minimum | Upper & Lower Formal Declarations |
| :--- | :--- | :--- | :---: | :--- |
| **1. Modulus $n \ge 3 \;\to\; n = 2$** | 1-layer ReLU, affine readout ($\beta$ free), no skip, strict argmax, $R = \mathbb{Z}, \mathbb{R}$ | Hidden width $d$ | **$2$** | Upper: `exists_width_two_strict_solution_mod_two_real`, `Universal.binary_ok`; Lower ($d \le 1$): `not_exists_monotone_scalar_feature`, `not_exists_act_width_zero` |
| **2a. ReLU $\;\to\;$ smooth periodic $\cos$ (affine readout)** | 1 hidden layer, **$\beta$ free** (same readout as Def. 2.1), no skip, strict argmax, $n \ge 2$, $\mathbb{R}$ | Hidden width $d$ | **$1$** | `CosineModAdd.affine_minimum` (`IsLeast = 1` via $\varphi = \frac{\pi}{2n}$, $L_c = 2x_c h - x_c^2$; excludes $d = 0$ via `not_exists_act_width_zero`) |
| **2b. ReLU $\;\to\;$ $\cos$ AND zero output bias ($\beta \equiv 0$)** | 1 hidden layer, **$\beta \equiv 0$** (two changes), no skip, strict argmax, $\mathbb{R}$ | Hidden width $d$ | **$2$** ($n \ge 3$), **$1$** ($n = 2$) | `CosineModAdd.zeroBias_minimum_ge_three` (`IsLeast = 2`, using `not_exists_zeroBias_width_one_any_activation`), `CosineModAdd.zeroBias_minimum_two` (`IsLeast = 1`) |
| **3. 1 hidden layer $\;\to\;$ 2 ReLU hidden layers** | ReLU, affine readout, no skip, strict argmax, $F \in \{\mathbb{Q}, \mathbb{R}\}$, $n \ge 3$ (and $n = 2$) | Max layer width $\max(d_1, d_2)$ | **$2$** (drops $3 \to 2$ for $n \ge 3$) | `ModAddSharpness.two_layer_max_width_minimum` (`IsLeast = 2`: upper `(2,2)` via Prop. 3.1; lower excludes $\max(d_1,d_2) \le 1$ via `not_exists_two_layer_max_width_le_one`) |
| **4a. No skip $\;\to\;$ direct additive skip $A_{c,a} + B_{c,b}$ ($n \in \{2, 3\}$)** | 1-layer ReLU, strict argmax, ordered ring $R$ ($\mathbb{Z}, \mathbb{R}$), even tied $U=V,\ A=B$ at $n=3$ | Nonlinear hidden width $d$ | **$1$** | `SkipOne.minimum` & `ModAddSharpness.skip_mod_three_minimum_real` ($n=3$), `ModAddSharpness.skip_mod_two_minimum` ($n=2$); excludes $d=0$ via `not_exists_skip_width_zero` |
| **4b. No skip $\;\to\;$ direct additive skip $A_{c,a} + B_{c,b}$ ($4 \mid n$)** | 1-layer ReLU, strict argmax, ordered ring $R$ ($\mathbb{Z}, \mathbb{R}$), independent tables | Nonlinear hidden width $d$ | **$2$** (and $\le 2$ for all $n \ge 1$) | `SkipFour.minimum` & `skip_multiple_four_minimum_real` (`IsLeast = 2` for $n = 4(k+1)$, excluding $d=1$ via `SkipFour.no_one`); `SkipFour.upper` ($d = 2$ for all $n \ge 1$) |
| **5. Strict / fixed-priority $\;\to\;$ weak maximizer $\ge$** | 1-layer ReLU, no skip, all $n \ge 1$ | Hidden width $d$ | **$0$** | `PriorityWidth.zero_weak`, `carbon_weak_maximizer_width_zero` |

### Proposition 3.1 (Two-Layer ReLU Exact Maximum-Width Minimum $\max(d_1, d_2) = 2$ and Scalar-Chain Obstruction)

*1. (Upper bound at $(d_1, d_2) = (2, 2)$ for all $n \ge 2$): For every integer $n \ge 2$ and every linearly ordered field $F$ (in particular $\mathbb{Q}$ and $\mathbb{R}$), there exists a two-hidden-layer ReLU network of layer widths $(2, 2)$ with no skip connections that strictly computes modular addition on $(\mathbb{Z}/n\mathbb{Z})^2$ with uniform margin $1$ (`exists_two_hidden_layer_width_two_strict_solution`).*
*2. (Arbitrary-depth scalar-chain lower bound for all $n \ge 2$): Over any linearly ordered commutative ring $R$, no composition of $L \ge 1$ width-$1$ ReLU layers followed by an affine multiclass readout can strictly compute modular addition on $(\mathbb{Z}/n\mathbb{Z})^2$ for any $n \ge 2$ (`ModAddSharpness.not_exists_arbitrary_depth_width_one_relu_chain`). In particular, $\max(d_1, d_2) = 2$ is the exact minimum maximum hidden-layer width of a two-hidden-layer ReLU network for every $n \ge 2$ (`ModAddSharpness.two_layer_max_width_minimum`), representing a strict drop from $3$ to $2$ for all $n \ge 3$. (Note: excluding scalar chains rules out $(0,0), (0,1), (1,0), (1,1)$; unequal width profiles such as $(2, 1)$ and $(1, 2)$ have $\max(d_1, d_2) = 2$ and are analyzed separately under total-neuron objectives.)*

*Proof.*
- **Part 1 (Folded-ray $(2, 2)$ construction):** Identify $\mathbb{Z}/n\mathbb{Z}$ with $\{0, 1, \dots, n-1\}$ and let $s = a + b \in \{0, \dots, 2n-2\} \subset F$.
  - *First ReLU layer (width $2$):* $U_a = (a, a)$, $V_b = (b,\ b - n + \tfrac{1}{2})$, giving $h^{(1)}(a, b) = \bigl(s,\ (s - n + \tfrac{1}{2})_+\bigr)$.
  - *Second ReLU layer (width $2$):* Let $z(s) = h^{(1)}_0 - 2n\,h^{(1)}_1 = s - 2n\,(s - n + \tfrac{1}{2})_+$ and $h^{(2)}(a, b) = \bigl((z(s))_+,\ (-z(s))_+\bigr)$. For $s = y < n$, $z(s) = y \ge 0$ so $h^{(2)} = (y, 0)$; for $s = n + y \ge n$ ($y \in \{0, \dots, n-2\}$), $z(n + y) = -(2n - 1)y \le 0$ so $h^{(2)} = \bigl(0,\ (2n - 1)y\bigr)$.
  - *Affine readout:* $L_c(u, v) = 2c\,u + \frac{2c}{2n - 1}\,v - c^2$ evaluates identically to $2cy - c^2$ on both rays, yielding $L_y - L_c = (y - c)^2 \ge 1$ for all $c \ne y$.
- **Part 2 (Monotone scalar-chain obstruction):** Any composition $f : R \to R$ of $1$D affine maps and ReLUs is either nondecreasing (`Monotone`) or nonincreasing (`Antitone`); replacing $(U, V, f)$ by $(-U, -V, x \mapsto f(-x))$ if antitone reduces to $f$ nondecreasing. Let $a_{\min} = \arg\min_a U_a$ and $a_{\max} = \arg\max_a U_a$. If $U_{a_{\min}} = U_{a_{\max}}$, then $U$ is constant, so $(0, 0)$ and $(1, 0)$ share the exact same scalar feature and cannot have distinct strict winners $0 \ne 1$. Otherwise $U_{a_{\min}} < U_{a_{\max}}$ and $d := a_{\max} - a_{\min} \ne 0$. Choose $c_{\max} = \arg\max_c w_c$ and set $b = c_{\max} - a_{\min}$, so $a_{\min} + b = c_{\max}$ and $a_{\max} + b = c_{\max} + d \ne c_{\max}$. Adding the strict wins at $(a_{\min}, b)$ and $(a_{\max}, b)$ gives $0 < (w_{c_{\max}+d} - w_{c_{\max}})\bigl(f(U_{a_{\max}} + V_b) - f(U_{a_{\min}} + V_b)\bigr)$, contradicting $w_{c_{\max}+d} \le w_{c_{\max}}$ and $f(U_{a_{\min}} + V_b) \le f(U_{a_{\max}} + V_b)$. $\square$

### Proposition 3.2 (Exact Nonlinear Width Spectrum with Direct Input-to-Score Skip Connections)

*Consider the skip-augmented architecture $L_c(a, b) = \sum_{k=0}^{d-1} W_{c,k}(U_{a,k} + V_{b,k})_+ + A_{c,a} + B_{c,b}$ over any linearly ordered commutative ring $R$, where $A, B \in R^{n \times n}$ are direct additive input-to-class tables:*
1. *(Universal zero-width impossibility for all $n \ge 2$; `not_exists_skip_width_zero`):* At width $d = 0$, no strict solution exists for any $n \ge 2$, because summing $L_{a+b}(a,b)$ and $L_{a+b+1}(a,b)$ over $(a,b) \in (\mathbb{Z}/n\mathbb{Z})^2$ re-indexes identically ($\sum_{a,b} [A_{a+b,a} + B_{a+b,b}] = \sum_{a,b} [A_{a+b+1,a} + B_{a+b+1,b}]$), contradicting termwise strict inequality.
2. *(Universal width-$2$ upper bound for all $n \ge 1$; `SkipFour.upper`):* Identifying $\mathbb{Z}/n\mathbb{Z}$ with $\{0, \dots, n-1\}$ and setting $s = a + b$, only the two wrap hinges $h_0 = (s + 1 - n)_+$ and $h_1 = (s - n)_+$ are needed when $A_{c,a} = 2ca - c^2$ and $B_{c,b} = 2cb$ carry the linear $2cs - c^2$ part: taking $W_c = (-2nc,\ 2nc)$ gives $L_c(a, b) = 2c(s - nh_0 + nh_1) - c^2 = 2cy - c^2$ over $\mathbb{Z}$ with margin $\ge 1$. (The historical unstructured width-$2$ integer witness at $n = 3$, `skipWidthTwoModThreeWitness`, is retained as an additional valid width-$2$ upper witness.)
3. *(Exact minimum $d_{\min}^{\text{skip}}(2) = d_{\min}^{\text{skip}}(3) = 1$; `ModAddSharpness.skip_mod_two_minimum`, `SkipOne.minimum`):*
   - *At $n = 2$:* One hinge $h = (a + b - 1)_+$ with $L_0 = 0$ and $L_1 = (2a - 1) + 2b - 4h$ achieves margin $1$.
   - *At $n = 3$:* Even with shared operand embeddings $U = V = (-5, -4, 5)$, readout $w = (4, 5, -5)$, and shared skip tables $A = B = T$ given by
     $$T \;=\; \begin{pmatrix} 5 & 2 & 1 \\ 4 & 4 & -3 \\ 2 & 5 & 5 \end{pmatrix},$$
     the single-ReLU network $L_c(a, b) = w_c(U_a + U_b)_+ + T_{c,a} + T_{c,b}$ achieves strict winning margin $\ge 1$ across all $18$ comparisons (the single ReLU activates only on cells $(1,2), (2,1), (2,2)$). Combined with (1), $d_{\min}^{\text{skip}}(3) = 1$ over every linearly ordered commutative ring $R$ (saving nonlinear hidden units while paying $O(n^2)$ skip-table parameters and reads).
4. *(Exact minimum $d_{\min}^{\text{skip}}(n) = 2$ whenever $4 \mid n$; `SkipFour.no_one`, `SkipFour.minimum`):* At $n = 4$, suppose width $1$ worked. On each $2 \times 2$ parity rectangle $\{i, i+2\} \times \{j, j+2\}$ ($t = i + j$ vs. $t + 2$), adding the two diagonal wins and two off-diagonal losses cancels $A$ and $B$ completely, leaving
   $$(w_t - w_{t+2})\Bigl((U_i + V_j)_+ + (U_{i+2} + V_{j+2})_+ - (U_i + V_{j+2})_+ - (U_{i+2} + V_j)_+\Bigr) \;>\; 0.$$
   By supermodularity of $(\cdot)_+$, the alternating ReLU sum is nonzero and has strict sign $\operatorname{sign}(U_i - U_{i+2})\operatorname{sign}(V_j - V_{j+2})$. Letting $r_t = \operatorname{sign}(w_t - w_{t+2}) \in \{\pm 1\}$, $x_i = \operatorname{sign}(U_i - U_{i+2}) \in \{\pm 1\}$, and $z_j = \operatorname{sign}(V_j - V_{j+2}) \in \{\pm 1\}$ gives $r_{i+j} = x_i z_j$ on $\{0, 1\}^2$, forcing $r_0 r_2 = (x_0 z_0)(x_1 z_1) = (x_0 z_1)(x_1 z_0) = r_1^2 = +1$, contradicting $r_2 = \operatorname{sign}(w_2 - w_0) = -r_0 \implies r_0 r_2 = -1$! Subgroup embedding $x \mapsto kx$ extends the width-$1$ impossibility to every multiple $n = 4k$, matching (2) to give $d_{\min}^{\text{skip}}(4k) = 2$.

### Proposition 3.3 (Exact Minimum Width for Cosine Activation: Affine Readout vs. Zero Output Bias)

*Consider one-hidden-layer networks over $\mathbb{R}$ with activation $\sigma = \cos$ and no skip connections:*
1. *(Affine readout, $\beta_c$ free — exact minimum $1$ for every $n \ge 2$; `CosineModAdd.affine_minimum`):* Set $\varphi = \frac{\pi}{2n}$, $U_a = \frac{2\pi a}{n} + \frac{\varphi}{2}$, $V_b = \frac{2\pi b}{n} + \frac{\varphi}{2}$, and $x_c = \cos(\frac{2\pi c}{n} + \varphi) = \cos(\frac{(4c+1)\pi}{2n})$. By $2\pi$-periodicity of $\cos$, the single hidden unit outputs $h(a, b) = x_y$ for $y = (a + b) \bmod n$. If $x_c = x_d$ for $c, d \in \{0, \dots, n-1\}$, folding $\theta_c = \frac{(4c+1)\pi}{2n} \in (0, 2\pi)$ into $[0, \pi]$ via $\theta \mapsto \min(\theta, 2\pi - \theta)$ and applying strict monotonicity of $\cos$ on $[0, \pi]$ forces either $4c + 1 = 4d + 1$ ($c = d$) or $4c + 1 = 4n - (4d + 1) \implies 4(c + d) + 2 = 4n$, which is impossible modulo $4$ (`ModAddSharpness.folded_cos_grid_injective`). Scoring class $c$ by $L_c = 2x_c h - x_c^2$ yields $L_y - L_c = (x_y - x_c)^2 > 0$ for all $c \ne y$, while width $0$ has input-independent scores (`not_exists_act_width_zero`). (Note that $\min_{c \ne y}(x_y - x_c)^2 = \Theta(n^{-4})$ as $n \to \infty$, creating a sharp numerical-conditioning trade-off in finite-precision arithmetic relative to width-$2$ circle features.)
2. *(Zero output bias, $\beta_c \equiv 0$ — exact minimum $2$ for $n \ge 3$ and $1$ for $n = 2$; `CosineModAdd.zeroBias_minimum_ge_three`, `CosineModAdd.zeroBias_minimum_two`):* With $\beta_c \equiv 0$, any width-$1$ scalar feature $h(a,b)$ produces homogeneous scores $w_c h(a,b)$, which can strictly select only $\arg\max w$ when $h > 0$, $\arg\min w$ when $h < 0$, and no winner when $h = 0$—at most two classes in total (`ModAddSharpness.not_exists_zeroBias_width_one_any_activation`). Thus $d \ge 2$ for all $n \ge 3$, matched by the width-$2$ circle construction $L_c(a,b) = \cos\frac{2\pi c}{n}\cos\frac{2\pi(a+b)}{n} + \sin\frac{2\pi c}{n}\cos(\frac{2\pi(a+b)}{n} - \frac{\pi}{2}) = \cos\frac{2\pi(a+b-c)}{n}$ (margin $1 - \cos\frac{2\pi}{n}$), while at $n = 2$ one unit $\cos(\pi(a+b)) \in \{\pm 1\}$ with $w = (+1, -1)$ achieves margin $2$.

---

## 4. Related Work and Prior-Art Positioning

We situate Theorem 2.2 relative to five intersecting threads in neural network expressivity, mechanistic interpretability, and combinatorics:

1. **Sinusoidal vs. ReLU Expressivity on Modular Addition.** Huang and Li (*Provable Benefits of Sinusoidal Activation for Modular Addition*, arXiv:2511.23443, 2025) contrast width-$2$ sinusoidal realizations of $m$-operand modular addition $\sum_{i=1}^m s_i \bmod p$ with a ReLU width lower bound $d \ge (m - p)/(p + 2)$ (their Theorem 4.3) in a shared-embedding scalar-interpolation setting. At $m = 2$ operands and $p \ge 3$, the bound $(2 - p)/(p + 2)$ is strictly negative and therefore vacuous; conversely, in our multiclass argmax setting with two operands, the true ReLU threshold does *not* grow linearly with $p$—it is the universal constant $d_{\min}(p) = 3$ for all $p \ge 3$.
2. **Grokking, Max-Margin Fourier Circuits, and Latin Squares.** Mechanistic and implicit-bias analyses of modular addition—including Nanda et al. (ICLR 2023), Chughtai et al. (ICML 2023), Zhong et al. (*The Clock and the Pizza*, NeurIPS 2023), Gromov (2023), Morwani et al. (*Feature Emergence via Margin Maximization*, ICLR 2024), and *Mapping the Solution-Set Structure of Grokking on Latin Squares* (arXiv:2610.35036)—characterize minimum-norm or maximum-margin solutions at widths $d = \Omega(p)$ or $d = q^2$. Those works ask *which representations gradient descent or $\ell_2$-margin maximization selects at ample capacity*, whereas Theorem 2.2 resolves the *hard feasibility threshold* $d_{\min}(n) = 3$ across the entire unconstrained parameter space. Notably, the width-$3$ integer sawtooth construction is purely piecewise-linear (non-Fourier) and uses fixed width $3$ as $n \to \infty$.
3. **Constructive ReLU Modular Adders in Transformers and CoT Internalization.** Studies constructing explicit ReLU circuits for modular arithmetic or robust step simulation—such as *Learning through Internalization* (Tsilivis et al., arXiv:2606.20937, Lemma 2, using $O(N)$ hidden units for input-robust scalar modular addition)—address stronger continuous-margin or scalar-regression specifications rather than discrete grid argmax with learned embeddings.
4. **Minimal Shallow ReLU Representations and Deep Narrow Universal Approximators.** Dereich and Kassing (*On Minimal Representations of Shallow ReLU Networks*, *Neural Networks*, 2022; arXiv:2108.05643) determine minimal neuron counts ($k, k+1,$ or $k+2$ for $k$ break hyperplanes) to represent a *fixed* continuous piecewise-affine scalar function $f : \mathbb{R}^d \to \mathbb{R}$. Because Definition 2.1 allows arbitrary re-embeddings $a \mapsto U_a,\ b \mapsto V_b$ and constrains only discrete argmax inequalities on $n^2$ points, continuous kink-counting on a pre-selected interpolation cannot rule out non-monotone embeddings at width $2$. Meanwhile, deep narrow universal approximation theorems (Hanin & Sellke 2017; Park, Yun, Lee, & Shin, ICLR 2021) study arbitrary depth: Proposition 3.1 shows that increasing depth from $1$ to $2$ hidden layers already drops the exact modular-addition width on $(\mathbb{Z}/n\mathbb{Z})^2$ from $3$ to $2$ for every $n \ge 2$.
5. **Comparability Graphs on Cyclic Groups.** Step 3 of our width-$2$ impossibility proof connects naturally to the clique–coclique bound $\omega(G)\alpha(G) \le |V(G)|$ on vertex-transitive graphs: two linear orders on $\mathbb{Z}/p\mathbb{Z}$ define a complementary pair of comparability graphs (agreement vs. disagreement), and translation invariance of the edge colors turns their clique and antichain sizes into exact divisors of $p$, forcing monochromaticity when $p$ is prime. Appendix A.4 gives a direct maximal-chain translation tiling proof requiring no external graph-theory prerequisites.

> **Novelty Caveat.** Targeted literature and citation-chain searches uncovered no prior proof establishing $d_{\min}(n) = 3$ for all $n \ge 3$ for two-input one-hidden-layer ReLU networks with unconstrained embeddings and affine multiclass readout (under either strict or fixed-priority argmax). Because equivalent two-unit bilinear-hinge obstructions could exist under alternative terminology in communication complexity, threshold-circuit theory, or discrete geometry, specialist review should precede any priority claim.

---

## 5. Dual Independent Formalizations and Bidirectional Equivalence Bridge

Two Lean 4 formalizations of Theorem 2.2 were developed independently from a shared mathematical proof outline before any cross-inspection, both compiled under `leanprover/lean4:v4.33.0-rc2` (`commit d8b18978322de05a8f3dba51ef03cf5461676c17`) with Mathlib4 at `v4.33.0-rc2`:

| Attribute | Development I (`ModAddMinWidth.lean`) | Development II (`AB12_Universal` + `FiniteWidth` + `RealWidth` + `PriorityWidth`) | Equivalence Bridge (`ModAddWidthBridge.lean`) |
| :--- | :--- | :--- | :--- |
| **Frozen SHA-256** | `f5edf897505ac49e...` (`4,396` lines) | `e42f60b2...` (`3,045` L), `90fdd0a3...` (`94` L), `0cedf016...` (`97` L), `783d2c71...` (`129` L) | `96793cf997ed0692...` (`1,118` lines) |
| **Library Base** | Mathlib4 (`ZMod`, `Finset.sum`, `linarith`, `ring`) | Lean `Std` + `Lean.Grind` (`AB12_Universal`, `FiniteWidth`); Mathlib `Real.Basic` (`RealWidth`, `PriorityWidth`) | Imports both `ModAddMinWidth` and `PriorityWidth` |
| **Scalar Domain** | Linearly ordered fields (`ℝ`, `ℚ`, `[Field F]`) | Linearly ordered commutative rings (`ℤ`, `ℚ`, `ℝ`, `[OrderedRing R]`) | Lifts `ModAddNet` to `[CommRing R] [LinearOrder R] [IsStrictOrderedRing R]` & `ℤ` |
| **Index & Sum Type** | `ZMod n`, `∑ k : Fin m, ...`, `max x 0` | `Fin p`, `List.finRange` / `Nat` recursion, `if 0 ≤ x` & `max 0 x`, explicit hidden bias `h` | Additive isomorphism `finToZMod`/`zmodToFin`, folds `h` into `U` or `V`, proves pointwise score equality |
| **Degeneracy Handling** | Constructive finite single-entry perturbation $\delta_m = \varepsilon/(m+2)$ | Direct strictness injectivity (`differences`); $0$-preactivations absorbed into $\neg\text{full}$ | Verified equivalent at the specification boundary |
| **Prime Monochromaticity** | Erdős–Szekeres ending-at-$x$ injection ($p \le RS$) + difference map ($RS \le p$) | Inclusion-maximal clique $C$ $\times$ Pareto-minimal source antichain $S$ tiling $\text{Fin } p$ | Both yield monochromatic shift types for prime $p \ge 3$ |
| **Large-Prime Exclusion** | Step-$2$ / step-$3$ cyclic order clashes | Reflection around max-$Y$ full anchor cell $m$: $p \le 1 + 2|\text{bad}|$ | Reflection bound eliminates Type A ($p \ge 4$) and Type B ($p \ge 6$) uniformly |
| **Kernel Axioms & Replay** | `{propext, Classical.choice, Quot.sound}`; `leanchecker -v` PASS | `{propext, Classical.choice, Quot.sound}`; `leanchecker -v` PASS | `{propext, Classical.choice, Quot.sound}`; `0` width-theorem shortcuts in bridge; `leanchecker -v` PASS |

In `ModAddWidthBridge.lean` (Sections I–III), bidirectional parameter translations are proved for **every** $p \ge 1$ and **every** width $d \ge 0$ (`exists_carbon_strict_real_iff_exists_realWidth_wins`, `exists_carbon_strict_ring_iff_exists_finiteParams_wins`, `exists_carbon_strict_ring_iff_exists_universalModel_correctAt`), preserving every individual logit before deriving equivalence of the classification predicates. Because these equivalences hold at $p \in \{1, 2\}$ and at all $d \in \mathbb{N}$ without referencing either minimum-width theorem—a property verified both lexically and across all `7,572` elaborated kernel constants in the transitive closure by `BridgeDepAudit.lean`—specification agreement is certified independently of the truth of Theorem 2.2.

### Table 5.2: Complete Theorem-to-Declaration Verification Map

| Paper Statement | Module (`scratch/leancheck/`) | Kernel-Verified Lean 4 Declaration(s) |
| :--- | :--- | :--- |
| Theorem 2.2 ($d_{\min}(n) = 3$, ordered rings $R$, $n \ge 3$) | `AB12_Universal.lean`, `FiniteWidth.lean`, `ModAddWidthBridge.lean` | `Universal.universal_width`, `FiniteWidth.spectrum`, `ModAddWidthBridge.min_width_modular_addition_ordered_ring`, `min_width_modular_addition_int_iff` |
| Theorem 2.2 ($d_{\min}(n) = 3$ over $\mathbb{R}, \mathbb{Q}$, shared table) | `ModAddMinWidth.lean`, `RealWidth.lean` | `ModAddMinWidth.isLeast_width_modular_addition_real`, `min_width_modular_addition_rat_eq_three`, `RealWidth.spectrum`, `RealWidth.shared_spectrum` |
| Theorem 2.2(3) ($d_{\min}(2) = 2$, 1-layer ReLU) | `ModAddMinWidth.lean`, `AB12_Universal.lean`, `ModAddSharpness.lean` | `ModAddMinWidth.exists_width_two_strict_solution_mod_two_real`, `Universal.binary_ok`, `ModAddSharpness.not_exists_monotone_scalar_feature` |
| Theorem 2.4 (Fixed priority over $\mathbb{R}$, $d_{\min}^{(r)}(n) = 3$) | `PriorityWidth.lean`, `ModAddWidthBridge.lean` | `PriorityWidth.strictify`, `PriorityWidth.bias_only`, `PriorityWidth.spectrum`, `PriorityWidth.first_spectrum`, `ModAddWidthBridge.carbon_priority_spectrum` |
| Theorem 2.5 (Arbitrary integer priority over $\mathbb{Z}$) | `ModAddSharpness.lean`, `ModAddWidthBridge.lean` | `ModAddSharpness.strictifyArbitraryPriorityInt_isStrictSolution`, `ModAddSharpness.carbon_int_arbitrary_priority_spectrum`, `ModAddWidthBridge.carbon_int_first_index_spectrum` |
| Remark 2.6 (Floor vs. nearest vs. negative shift) | `ModAddWidthBridge.lean`, `ModAddSharpness.lean` | `ModAddWidthBridge.quantized_floor_erases_small_priority_shift`, `ModAddSharpness.floor_negative_shift_drops_bin`, `nearest_erases_below_half_step`, `floor_vs_nearest_three_quarter_step` |
| Proposition 3.1 (2-layer ReLU $\max(d_1,d_2)$ `IsLeast = 2` & scalar chains) | `ModAddWidthBridge.lean`, `ModAddSharpness.lean` | `ModAddWidthBridge.exists_two_hidden_layer_width_two_strict_solution`, `ModAddSharpness.not_exists_arbitrary_depth_width_one_relu_chain`, `ModAddSharpness.two_layer_max_width_minimum` |
| Proposition 3.2 (Direct skip $d_{\min}^{\text{skip}}$ at $n=2,3$ and $4 \mid n$) | `SkipOne.lean`, `SkipFour.lean`, `ModAddSharpness.lean`, `ModAddWidthBridge.lean` | `SkipOne.minimum`, `ModAddSharpness.skip_mod_three_minimum_real`, `ModAddSharpness.skip_mod_two_minimum`, `SkipFour.upper`, `SkipFour.no_one`, `SkipFour.minimum`, `ModAddWidthBridge.not_exists_skip_width_zero` |
| Proposition 3.3 (Cosine affine `IsLeast = 1` vs. $\beta=0$ `IsLeast = 2`) | `CosineModAdd.lean`, `ModAddSharpness.lean` | `CosineModAdd.affine_minimum`, `CosineModAdd.zeroBias_minimum_ge_three`, `CosineModAdd.zeroBias_minimum_two`, `ModAddSharpness.not_exists_zeroBias_width_one_any_activation` |
| Bidirectional specification equivalence (`0` width shortcuts) | `ModAddWidthBridge.lean`, `BridgeDepAudit.lean` | `exists_carbon_strict_real_iff_exists_realWidth_wins`, `exists_carbon_strict_ring_iff_exists_finiteParams_wins`, `exists_carbon_strict_ring_iff_exists_universalModel_correctAt`, `BridgeDepAudit.collectTransitiveHits` |

---

## Appendix A. Standalone Self-Contained Mathematical Proof

This appendix gives a complete, self-contained, division-free, and perturbation-free proof of Theorems 2.2, 2.4, and 2.5 over any linearly ordered commutative ring $R$.

### A.1 Width-$3$ Upper Bound and Subgroup Reduction

**Proof of Theorem 2.2(1) (Upper Bound over Any Linearly Ordered Commutative Ring $R$).**
Let $n \ge 1$, identify $\mathbb{Z}/n\mathbb{Z}$ with $\{0, 1, \dots, n-1\}$, and embed integers into $R$ via the canonical ring homomorphism $\mathbb{Z} \to R$ (which is strictly order-preserving since $0 < 1$ in $R$). For $a, b \in \{0, \dots, n-1\}$, let $s = a + b \in \{0, \dots, 2n-2\}$. Since $s \ge 0$, $(s)_+ = s$. Define

$$r(a, b) \;=\; (s)_+ - n\,(s + 1 - n)_+ + n\,(s - n)_+.$$

- If $a + b < n$, then $s \le n - 1$, so $s + 1 - n \le 0$ and $s - n < 0$. Both shifted hinges vanish, giving $r(a, b) = s = (a + b) \bmod n$.
- If $a + b \ge n$, write $s = n + y$ with $y = (a + b) \bmod n \in \{0, \dots, n-2\}$. Then $s - n = y \ge 0$ and $s + 1 - n = y + 1 \ge 1 > 0$, so
  $$r(a, b) \;=\; (n + y) - n(y + 1) + ny \;=\; y \;=\; (a + b) \bmod n.$$

Now define $L_c(a, b) = 2c\,r(a, b) - c^2$ for each $c \in \{0, \dots, n-1\}$. For $y = (a + b)\bmod n$ and any $c \ne y$,

$$L_y(a, b) - L_c(a, b) \;=\; (2y^2 - y^2) - (2cy - c^2) \;=\; (y - c)^2 \;>\; 0$$

because $y \ne c$ in $\{0, \dots, n-1\}$ implies $y - c \ne 0$ in $R$, and the square of any nonzero element in a linearly ordered commutative ring is strictly positive. $\square$

**Lemma A.1 (Padding and Subgroup Restriction).**
1. *(Width padding):* Any strict width-$d$ network with $d \le 2$ extends to a strict width-$2$ network with identical scores by padding missing hidden coordinates with zeros.
2. *(Subgroup restriction):* If $q \ge 2$ divides $n$ ($n = kq$ with $k \ge 1$), the map $\iota : \mathbb{Z}/q\mathbb{Z} \to \mathbb{Z}/n\mathbb{Z}$ given by $\iota(x) = kx \bmod n$ is an injective group homomorphism ($\iota(a + b) = \iota(a) + \iota(b)$). Restricting any strict width-$2$ network $\mathcal{N} = (U, V, W, \beta)$ on $\mathbb{Z}/n\mathbb{Z}$ along $\iota$ via $U'_x = U_{\iota(x)}$, $V'_x = V_{\iota(x)}$, $W'_x = W_{\iota(x)}$, $\beta'_x = \beta_{\iota(x)}$ yields a strict width-$2$ network on $\mathbb{Z}/q\mathbb{Z}$.
3. *(Divisor dichotomy):* Every integer $n \ge 3$ is divisible either by $4$ or by an odd prime $p \ge 3$ (if $n$ has an odd prime factor $p$, then $p \ge 3$ divides $n$; otherwise $n$ is a power of $2$ with $n \ge 3$, so $4 \mid n$).

By Lemma A.1, to prove Theorem 2.2(2) for all $n \ge 3$, it suffices to rule out strict width-$2$ networks on $\mathbb{Z}/n\mathbb{Z}$ for $n = 4$ and for every odd prime $n = p \ge 3$.

---

### A.2 Direct Strictness Injectivity (No Perturbation Required)

Fix $n \ge 3$ and suppose for contradiction that a width-$2$ network over $R$ strictly computes modular addition on $I = \mathbb{Z}/n\mathbb{Z}$. Write its two hidden units on cell $(a, b) \in I^2$ as

$$\text{raw}_X(a, b) = X_{0,a} + X_{1,b}, \qquad \text{raw}_Y(a, b) = Y_{0,a} + Y_{1,b},$$

$$x(a, b) = (\text{raw}_X(a, b))_+, \qquad y(a, b) = (\text{raw}_Y(a, b))_+,$$

and write the score of class $c \in I$ as

$$L_c(a, b) \;=\; w_c\,x(a, b) + z_c\,y(a, b) + \beta_c.$$

**Lemma A.2 (ReLU Sign Inheritance).** *For any $\alpha, \beta, u, v \in R$, if $(\alpha - \beta)\bigl((u)_+ - (v)_+\bigr) > 0$, then $(u < v \land \beta < \alpha)$ or $(v < u \land \alpha < \beta)$.*

*Proof.* By monotonicity of $(\cdot)_+$, $u \le v \implies (u)_+ \le (v)_+$ and $v \le u \implies (v)_+ \le (u)_+$. If $u = v$ or $\alpha = \beta$, the product is $0$. In the remaining cases, $(u)_+ - (v)_+$ is nonzero and therefore has the same strict sign as $u - v$, so $\alpha - \beta$ must share that strict sign. $\square$

**Lemma A.3 (Paired Alternating Comparisons).** *For every $a, b \in I$ and every nonzero shift $d \in I \setminus \{0\}$, letting $c = a + b$,*

$$(w_c - w_{c+d})\bigl(x(a, b) - x(a+d, b)\bigr) + (z_c - z_{c+d})\bigl(y(a, b) - y(a+d, b)\bigr) \;>\; 0.$$

*Proof.* On cell $(a, b)$ the winning class $c = a + b$ strictly beats $c + d \ne c$:

$$w_c\,x(a, b) + z_c\,y(a, b) + \beta_c \;>\; w_{c+d}\,x(a, b) + z_{c+d}\,y(a, b) + \beta_{c+d}.$$

On cell $(a + d, b)$ the winning class is $c + d$, which strictly beats $c \ne c + d$:

$$w_{c+d}\,x(a+d, b) + z_{c+d}\,y(a+d, b) + \beta_{c+d} \;>\; w_c\,x(a+d, b) + z_c\,y(a+d, b) + \beta_c.$$

Adding the two strict inequalities cancels $\beta_c + \beta_{c+d}$ and rearranges to the stated positivity. $\square$

**Proposition A.4 (Direct Coordinatewise Injectivity).** *Without any perturbation of parameters, all six coordinate tables $X_0, X_1, Y_0, Y_1, w, z : I \to R$ are strictly injective on $I$:*
1. *For all $a \in I$ and $d \ne 0$: $X_{0,a} \ne X_{0,a+d}$, $Y_{0,a} \ne Y_{0,a+d}$, $X_{1,a} \ne X_{1,a+d}$, and $Y_{1,a} \ne Y_{1,a+d}$.*
2. *For all $c \in I$ and $d \ne 0$: $w_c \ne w_{c+d}$ and $z_c \ne z_{c+d}$.*

*Proof.*
- To prove $X_{0,a} \ne X_{0,a+d}$ for fixed $a \in I$ and $d \ne 0$: choose $c_{\max}, c_{\min} \in I$ maximizing and minimizing $z_c$ on the finite set $I$ ($z_{c_{\min}} \le z_c \le z_{c_{\max}}$ for all $c \in I$). Set $b_1 = c_{\max} - a$ and $b_2 = c_{\min} - a$.
  - Applying Lemma A.3 at $(a, b_1)$ (where $a + b_1 = c_{\max}$) shows that at least one of $(w_{c_{\max}} - w_{c_{\max}+d})(x(a,b_1) - x(a+d,b_1))$ or $(z_{c_{\max}} - z_{c_{\max}+d})(y(a,b_1) - y(a+d,b_1))$ is $> 0$. If the first is $> 0$, Lemma A.2 gives $\text{raw}_X(a, b_1) \ne \text{raw}_X(a+d, b_1)$, hence $X_{0,a} \ne X_{0,a+d}$. Otherwise the second is $> 0$, and since $z_{c_{\max}} \ge z_{c_{\max}+d}$, Lemma A.2 forces $z_{c_{\max}} > z_{c_{\max}+d}$ and $\text{raw}_Y(a, b_1) > \text{raw}_Y(a+d, b_1)$, hence $Y_{0,a} > Y_{0,a+d}$.
  - Symmetrically, applying Lemma A.3 at $(a, b_2)$ (where $a + b_2 = c_{\min}$ with $z_{c_{\min}} \le z_{c_{\min}+d}$) gives either $X_{0,a} \ne X_{0,a+d}$ or $Y_{0,a} < Y_{0,a+d}$.
  - Because $Y_{0,a} > Y_{0,a+d}$ and $Y_{0,a} < Y_{0,a+d}$ cannot both hold, $X_{0,a} \ne X_{0,a+d}$ in every case.
- Swapping $(X, w) \leftrightarrow (Y, z)$ proves $Y_{0,a} \ne Y_{0,a+d}$; swapping first and second operands $(a, X_0, Y_0) \leftrightarrow (b, X_1, Y_1)$ proves $X_{1,b} \ne X_{1,b+d}$ and $Y_{1,b} \ne Y_{1,b+d}$.
- Finally, for fixed $c \in I$ and $d \ne 0$, choose $a_{\max}, a_{\min} \in I$ maximizing and minimizing $Y_{0,a}$. Applying Lemma A.3 at $(a_{\max}, c - a_{\max})$ (where $Y_{0,a_{\max}} > Y_{0,a_{\max}+d}$) and at $(a_{\min}, c - a_{\min})$ (where $Y_{0,a_{\min}} < Y_{0,a_{\min}+d}$) forces $w_c \ne w_{c+d}$ at one of the two cells; swapping $(X, w) \leftrightarrow (Y, z)$ gives $z_c \ne z_{c+d}$. $\square$

---

### A.3 Division-Free $2 \times 2$ Readout Determinants and Shift Types

Fix a class $c \in I$ and a nonzero shift $d \in I \setminus \{0\}$. By Proposition A.4(2), $\Delta w := w_c - w_{c+d} \ne 0$ and $\Delta z := z_c - z_{c+d} \ne 0$.

**Definition A.5 (Shift Type and Full Cells).**
- Shift $d \ne 0$ at anchor class $c$ has:
  - **Type B** (same-sign readout differences) if $(w_c - w_{c+d})(z_c - z_{c+d}) > 0$;
  - **Type A** (opposite-sign readout differences) if $(w_c - w_{c+d})(z_c - z_{c+d}) < 0$.
  Notice that replacing $(c, d)$ by $(c + d, -d)$ negates both factors and preserves the product, so Type A/B of an undirected pair $\{c, c+d\}$ is symmetric. Furthermore, if we sum $(w_c - w_{c+d})$ over all $c \in I$, $\sum_{c \in I} (w_c - w_{c+d}) = 0$, so $w_c - w_{c+d}$ takes both positive and negative values as $c$ ranges over $I$.
- An input cell $(a, b) \in I^2$ is **full** if $\text{raw}_X(a, b) > 0$ and $\text{raw}_Y(a, b) > 0$ (both hidden neurons are strictly active). Consequently, $(a, b)$ is **non-full** ($\neg\text{full}(a,b)$) iff $\text{raw}_X(a,b) \le 0$ or $\text{raw}_Y(a,b) \le 0$; note that boundary cells with $\text{raw}_X = 0$ or $\text{raw}_Y = 0$ are non-full and still satisfy $(\text{raw})_+ = 0$.

**Lemma A.6 (Opposite-Quadrant Exclusion and Global Shift Coloring).**
*For every nonzero shift $d \in I \setminus \{0\}$, every $a, c \in I$, and each operand axis $t \in \{0, 1\}$, define $\operatorname{rising}(f, d, i) \iff f(i) < f(i + d)$ and $\operatorname{same}(f, g, d, i) \iff \bigl(\operatorname{rising}(f, d, i) \leftrightarrow \operatorname{rising}(g, d, i)\bigr)$. Then:*

$$\operatorname{same}(X_t, Y_t, d, a) \;\iff\; \neg\,\operatorname{same}(w, z, d, c).$$

*In particular, for a fixed shift $d \ne 0$, $\operatorname{same}(w, z, d, c)$ has the **same Boolean truth value for all $c \in I$** (every shift $d$ is globally either Type A across all $c \in I$ or Type B across all $c \in I$), and $\operatorname{same}(X_t, Y_t, d, a)$ takes the opposite truth value across all $a \in I$ and $t \in \{0, 1\}$.*

*Proof.* By Lemma A.3 and Lemma A.2, for every $i, j \in I$ at least one of the two equivalences

$$\operatorname{rising}(X_t, d, i) \leftrightarrow \operatorname{rising}(w, d, j) \qquad\text{or}\qquad \operatorname{rising}(Y_t, d, i) \leftrightarrow \operatorname{rising}(z, d, j)$$

holds. By Proposition A.4, each of the four injective tables $X_t, Y_t, w, z$ attains a global minimum (where $\operatorname{rising}(\cdot, d, \cdot)$ is true) and a global maximum (where $\operatorname{rising}(\cdot, d, \cdot)$ is false). Suppose $\operatorname{same}(X_t, Y_t, d, a)$ and $\operatorname{same}(w, z, d, c)$ had the same truth value—say both true (so $\operatorname{rising}(X_t,d,a) \leftrightarrow \operatorname{rising}(Y_t,d,a)$ and $\operatorname{rising}(w,d,c) \leftrightarrow \operatorname{rising}(z,d,c)$). Choosing $j_1$ with $\operatorname{rising}(w,d,j_1)$ opposite to $\operatorname{rising}(X_t,d,a)$ forces $\operatorname{rising}(Y_t,d,a) \leftrightarrow \operatorname{rising}(z,d,j_1)$, etc.; testing $(a, c)$ against the four witnesses where each of $X_t, Y_t, w, z$ rises and falls forces $\operatorname{same}(X_t,Y_t,d,a) \leftrightarrow \neg\operatorname{same}(w,z,d,c)$ purely propositionally (`Universal.boolean_colors`). Since the left-hand side does not depend on $c$ and the right-hand side does not depend on $(t, a)$, both sides are constant across $I$. $\square$

**Lemma A.7 (Division-Free $2 \times 2$ Readout Determinant Test).**
*Fix an anchor class $c \in I$ and two distinct rival classes $p, q \in I \setminus \{c\}$. Suppose there exists a sign $\sigma \in \{+1, -1\}$ such that for each $k \in \{p, q\}$:*
- *$\alpha_k := \sigma\,(w_c - w_k) > 0$ and $\gamma_k := z_c - z_k > 0$, and*
- *if $\sigma = -1$ (Type A), then additionally $\beta_c - \beta_k > 0$.*

*Let $(a, b)$ and $(u, v)$ be two **full** anchor cells of class $c$ ($a + b = u + v = c$, with $\text{raw}_X > 0$ and $\text{raw}_Y > 0$ on both cells) such that the off-diagonal cells satisfy $u + b = p$ and $a + v = q$. Define the $2 \times 2$ readout determinant*

$$D_\sigma(c; p, q) \;:=\; \alpha_q \gamma_p - \alpha_p \gamma_q \;=\; \sigma\bigl((w_c - w_q)(z_c - z_p) - (w_c - w_p)(z_c - z_q)\bigr) \in R.$$

*Then:*

$$D_\sigma(c; p, q)\,\bigl(Y_{0,a} - Y_{0,u}\bigr) \;>\; 0 \qquad\text{and}\qquad D_\sigma(c; q, p)\,\bigl(Y_{1,b} - Y_{1,v}\bigr) \;>\; 0.$$

*In particular, taking $p = c + d$ and $q = c - d$ for any shift $d$ with $2d \ne 0$ (so $p \ne q$): if both $(a, c - a)$ and $(a + d, c - (a + d))$ are full anchor cells of class $c$, then $D_\sigma(c; c+d, c-d)\bigl(Y_{0,a} - Y_{0,a+d}\bigr) > 0$. Since $D_\sigma(c; c+d, c-d)$ depends only on $(c, d)$ and never on $a$, all full transitions $a \to a + d$ along matching $c$ have the **exact same strict $Y_0$-direction**!*

*Proof.*
1. **Unclipped loss bound on off-diagonal cells.** On cell $(u, b)$ (whose true sum is $u + b = p$), class $p$ strictly beats $c$:
   $$(w_c - w_p)(\text{raw}_X(u,b))_+ + (z_c - z_p)(\text{raw}_Y(u,b))_+ + (\beta_c - \beta_p) \;<\; 0.$$
   - If $\sigma = +1$ (Type B), then $w_c - w_p = \alpha_p > 0$ and $z_c - z_p = \gamma_p > 0$. Since $\text{raw}_X \le (\text{raw}_X)_+$ and $\text{raw}_Y \le (\text{raw}_Y)_+$, replacing $(\cdot)_+$ by unclipped preactivations only decreases the left-hand side:
     $$\alpha_p\,\text{raw}_X(u, b) + \gamma_p\,\text{raw}_Y(u, b) + (\beta_c - \beta_p) \;<\; 0.$$
   - If $\sigma = -1$ (Type A), then $w_c - w_p = -\alpha_p < 0$, $\gamma_p > 0$, and $\beta_c - \beta_p > 0$. Note first that $\text{raw}_X(u, b) > 0$: if $\text{raw}_X(u, b) \le 0$, then $(\text{raw}_X(u,b))_+ = 0$, leaving $\gamma_p(\text{raw}_Y(u,b))_+ + (\beta_c - \beta_p) > 0$, a contradiction! Hence $(\text{raw}_X(u,b))_+ = \text{raw}_X(u,b)$ holds with equality, and $\text{raw}_Y \le (\text{raw}_Y)_+$ with $\gamma_p > 0$ yields
     $$\alpha_p\bigl(-\text{raw}_X(u, b)\bigr) + \gamma_p\,\text{raw}_Y(u, b) + (\beta_c - \beta_p) \;<\; 0.$$
2. **Cancellation of the shared column $b$ and bias gap.** On the full anchor cell $(a, b)$ of class $c$, $(\text{raw}_X(a,b))_+ = \text{raw}_X(a,b)$ and $(\text{raw}_Y(a,b))_+ = \text{raw}_Y(a,b)$, so $L_c(a,b) - L_p(a,b) > 0$ reads
   $$\alpha_p\bigl(\sigma\,\text{raw}_X(a, b)\bigr) + \gamma_p\,\text{raw}_Y(a, b) + (\beta_c - \beta_p) \;>\; 0.$$
   Subtracting the off-diagonal inequality from the anchor inequality cancels $X_{1,b}$, $Y_{1,b}$, and $(\beta_c - \beta_p)$, leaving
   $$\alpha_p(\sigma X_{0,u}) + \gamma_p Y_{0,u} \;<\; \alpha_p(\sigma X_{0,a}) + \gamma_p Y_{0,a}.$$
3. **Clearing denominators across the opposite corner $(a, v)$.** Repeating Steps 1–2 for anchor $(u, v)$ against off-diagonal $(a, v)$ (whose true sum is $a + v = q$) cancels $X_{1,v}$, $Y_{1,v}$, and $(\beta_c - \beta_q)$, yielding
   $$\alpha_q(\sigma X_{0,a}) + \gamma_q Y_{0,a} \;<\; \alpha_q(\sigma X_{0,u}) + \gamma_q Y_{0,u}.$$
   Multiplying the first strict inequality by $\alpha_q > 0$, multiplying the second by $\alpha_p > 0$, and adding cancels the $\alpha_p \alpha_q \sigma (X_{0,a} - X_{0,u})$ terms identically, leaving
   $$0 \;<\; (\alpha_q \gamma_p - \alpha_p \gamma_q)(Y_{0,a} - Y_{0,u}) \;=\; D_\sigma(c; p, q)(Y_{0,a} - Y_{0,u}).$$
   Swapping operand axes swaps $(p, q)$ and gives $D_\sigma(c; q, p)(Y_{1,b} - Y_{1,v}) > 0$. $\square$

---

### A.4 Prime Monochromaticity via Maximal-Chain Translation Tiling

**Proposition A.8 (Maximal-Chain Translation Tiling).** *Let $p \ge 2$ be prime, and let $f, g : \mathbb{Z}/p\mathbb{Z} \to R$ be two injective functions such that the agreement relation*

$$\operatorname{red}(i, j) \;\iff\; \bigl(f(i) < f(j) \leftrightarrow g(i) < g(j)\bigr)$$

*is translation-invariant: $\operatorname{red}(i, j) \iff \operatorname{red}(i + t, j + t)$ for all $i, j, t \in \mathbb{Z}/p\mathbb{Z}$. Then either $\operatorname{red}(i, j)$ holds for all $i, j$ ($f$ and $g$ induce the **same** total order on $\mathbb{Z}/p\mathbb{Z}$), or $\neg\operatorname{red}(i, j)$ holds for all $i \ne j$ ($f$ and $g$ induce **exact opposite** total orders on $\mathbb{Z}/p\mathbb{Z}$).*

*Proof.* Notice that $\operatorname{red}(i, i)$ holds trivially and $\operatorname{red}(i, j) \iff \operatorname{red}(j, i)$.
1. Choose an **inclusion-maximal agreement clique** $C \subseteq \mathbb{Z}/p\mathbb{Z}$ containing $0$ (so $\operatorname{red}(a, a')$ holds for all $a, a' \in C$, and every $x \notin C$ disagrees with at least one element of $C$).
2. Define the **Pareto-minimal source set**
   $$S \;:=\; \bigl\{\, b \in \mathbb{Z}/p\mathbb{Z} \;\big|\; \forall j \in \mathbb{Z}/p\mathbb{Z},\ f(j) < f(b) \implies \neg(g(j) < g(b)) \,\bigr\}.$$
   Observe that $S$ is nonempty (the global minimum of $f$ lies in $S$) and is a disagreement **antichain**: if $b_1, b_2 \in S$ with $b_1 \ne b_2$, WLOG $f(b_1) < f(b_2)$; then $b_2 \in S$ gives $\neg(g(b_1) < g(b_2))$, so $g(b_2) < g(b_1)$, i.e., $\neg\operatorname{red}(b_1, b_2)$.
3. We claim that the difference map $\Phi : C \times S \to \mathbb{Z}/p\mathbb{Z}$ given by $\Phi(a, b) = b - a$ is a **bijection**:
   - *Injectivity:* Suppose $b_1 - a_1 = b_2 - a_2 =: t$ with $(a_1, b_1), (a_2, b_2) \in C \times S$. Then $b_1 = a_1 + t$ and $b_2 = a_2 + t$. Since $a_1, a_2 \in C$, $\operatorname{red}(a_1, a_2)$ holds, so by translation invariance $\operatorname{red}(b_1, b_2)$ holds! Since $S$ is a disagreement antichain, $b_1 = b_2$, and hence $a_1 = b_1 - t = b_2 - t = a_2$.
   - *Surjectivity:* Given any $t \in \mathbb{Z}/p\mathbb{Z}$, choose $a \in C$ minimizing $f(a + t)$ over the nonempty finite set $C$, and set $b = a + t$ (so $b - a = t$). To see $b \in S$: let any $j \in \mathbb{Z}/p\mathbb{Z}$ satisfy $f(j) < f(b)$ and suppose for contradiction that $g(j) < g(b)$. Write $j = x + t$; then $f(x + t) < f(a + t)$, so $x \notin C$ by minimality of $a$. For every $u \in C$:
     - if $f(a + t) \le f(u + t)$, then since $a, u \in C \implies \operatorname{red}(a+t, u+t)$ and $f, g$ are injective, $g(a + t) \le g(u + t)$, so $f(x + t) < f(u + t)$ and $g(x + t) < g(u + t)$, giving $\operatorname{red}(x + t, u + t)$, hence $\operatorname{red}(x, u)$;
     - if $f(u + t) < f(a + t)$, that contradicts minimality of $f(a + t)$ over $u \in C$!
     Thus $\operatorname{red}(x, u)$ holds for every $u \in C$, contradicting inclusion-maximality of $C$ (as $x \notin C$). Hence $b \in S$.
4. Bijectivity of $\Phi$ yields $|C| \cdot |S| = p$. Since $p$ is prime, either:
   - $|C| = p$ (and $|S| = 1$), so $C = \mathbb{Z}/p\mathbb{Z}$ and $\operatorname{red}(i, j)$ holds for all $i, j$; or
   - $|S| = p$ (and $|C| = 1$), so $S = \mathbb{Z}/p\mathbb{Z}$ is an antichain and $\neg\operatorname{red}(i, j)$ holds for all $i \ne j$. $\square$

Applying Proposition A.8 to $(f, g) = (w, z)$ (whose agreement relation is translation-invariant by Lemma A.6: $\operatorname{red}_{w,z}(i, j) \iff \neg\operatorname{same}(X_0, Y_0, j - i, 0) \iff \operatorname{red}_{w,z}(i+t, j+t)$) proves that for **every prime modulus $p \ge 3$**, either:
- **Global Type A (`Aorder`):** $w$ and $z$ are strictly oppositely ordered ($w_i < w_j \iff z_j < z_i$), while $X_t$ and $Y_t$ are strictly identically ordered ($X_{t,a} < X_{t,u} \iff Y_{t,a} < Y_{t,u}$) for both $t \in \{0, 1\}$; or
- **Global Type B (`Border`):** $w$ and $z$ are strictly identically ordered ($w_i < w_j \iff z_i < z_j$), while $X_t$ and $Y_t$ are strictly oppositely ordered ($X_{t,a} < X_{t,u} \iff Y_{t,u} < Y_{t,a}$) for both $t \in \{0, 1\}$.

---

### A.5 Anchor Reflection Bound: Ruling Out All Primes $p \ge 7$ (and Type A for All $n \ge 4$)

**Lemma A.9 (Anchor Reflection Bound).** *Fix an anchor class $c \in I = \mathbb{Z}/n\mathbb{Z}$ and sign $\sigma \in \{+1, -1\}$ such that every rival class $j \ne c$ satisfies the hypotheses of Lemma A.7 against $c$. Let $B \subseteq I$ be any subset containing all non-full first coordinates along matching $c$ (i.e., $\{a \in I : \neg\operatorname{full}(a, c - a)\} \subseteq B$). Then*

$$n \;\le\; 1 + 2|B|.$$

*Proof.* If no anchor cell $(a, c - a)$ is full, then $I = B$ and $n = |B| \le 1 + 2|B|$. Otherwise, among all $a \in I$ such that $(a, c - a)$ is full, choose $m$ maximizing $Y_{0,m}$. Define the reflection map $\rho : I \to I$ by $\rho(x) = 2m - x$. We claim that $I \subseteq \{m\} \cup B \cup \rho(B)$:
- Let $x \in I$. If $x = m$ or $x \in B$, we are done.
- Otherwise $x \ne m$ and $(x, c - x)$ is full. Let $d = m - x \ne 0$. Note that $x + d = m$ and $m + d = 2m - x = \rho(x)$. Suppose for contradiction that $(\rho(x), c - \rho(x))$ were **also** full. Notice that $2d$ could only vanish if $\rho(x) = x$, which would mean $Y_{0,x} = Y_{0,\rho(x)}$; in fact, if $2d = 0$ then $m + d = x$, and even more directly, if $c + d = c - d$ the determinant $D_\sigma(c; c+d, c-d) = 0$, whereas Lemma A.7 applied to the two full cells $(x, c-x)$ and $(m, c-m)$ already gives $0 < D_\sigma(c; c+d, c-d)(Y_{0,x} - Y_{0,m})$ (contradicting $0 < 0$, so $2d \ne 0$ automatically!). Applying Lemma A.7 to $x \to m$ and to $m \to \rho(x)$ (both of step $d$) gives
  $$D_\sigma(c; c+d, c-d)(Y_{0,x} - Y_{0,m}) > 0 \qquad\text{and}\qquad D_\sigma(c; c+d, c-d)(Y_{0,m} - Y_{0,\rho(x)}) > 0.$$
  Thus $Y_{0,x} - Y_{0,m}$ and $Y_{0,m} - Y_{0,\rho(x)}$ have the **same strict sign**: either $Y_{0,x} > Y_{0,m} > Y_{0,\rho(x)}$ (contradicting maximality of $Y_{0,m}$ against full $x$) or $Y_{0,x} < Y_{0,m} < Y_{0,\rho(x)}$ (contradicting maximality of $Y_{0,m}$ against full $\rho(x)$)!
- Hence $(\rho(x), c - \rho(x))$ is non-full, so $\rho(x) \in B$, and therefore $x = \rho(\rho(x)) \in \rho(B)$.

Taking cardinalities gives $n = |I| \le 1 + |B| + |\rho(B)| \le 1 + 2|B|$. $\square$

**Proposition A.10 (Exclusion of Global Type A for All $n \ge 4$).** *No strict width-$2$ network on $\mathbb{Z}/n\mathbb{Z}$ with $n \ge 4$ can satisfy Global Type A (`Aorder`).*

*Proof.* Let $c_{\min} = \arg\min_i w_i$ and $c_{\max} = \arg\max_i w_i$ ($c_{\min} \ne c_{\max}$ since $n \ge 2$). Note that swapping the two hidden neurons $(X, w) \leftrightarrow (Y, z)$ preserves `Aorder` and turns $c_{\max} = \arg\max w = \arg\min z$ into $\arg\min w^{\text{flip}}$. Because either $\beta_{c_{\max}} \le \beta_{c_{\min}}$ or $\beta_{c_{\min}} \le \beta_{c_{\max}}$, after possibly swapping the two hidden neurons we obtain an anchor class $c$ with a rival $p \ne c$ satisfying $\beta_p \le \beta_c$ and $w_c < w_j,\ z_j < z_c$ for **every** $j \ne c$.

1. **Bias dominance ($\beta_j < \beta_c$ for all $j \ne c$):** We first find an anchor cell $(a^*, c - a^*)$ with $\text{raw}_Y(a^*, c - a^*) \le 0$. Let $g(b) = (w_c - w_p)X_{1,b} + (z_c - z_p)Y_{1,b}$, pick $v \in I$ maximizing $g(b)$, and set $a^* = p - v$. On cell $(a^*, v)$ (sum $p$), $L_c(a^*, v) < L_p(a^*, v)$; if $\text{raw}_X(a^*, v) \le 0$, then $(z_c - z_p)(\text{raw}_Y(a^*, v))_+ + (\beta_c - \beta_p) < 0$ is impossible since $z_c > z_p$ and $\beta_c \ge \beta_p$. Thus $\text{raw}_X(a^*, v) > 0$, giving $(w_c - w_p)\text{raw}_X(a^*, v) + (z_c - z_p)\text{raw}_Y(a^*, v) + (\beta_c - \beta_p) < 0$. If $\text{raw}_Y(a^*, c - a^*) > 0$ held as well, then $(w_c - w_p)\text{raw}_X(a^*, c - a^*) + (z_c - z_p)\text{raw}_Y(a^*, c - a^*) + (\beta_c - \beta_p) > 0$ (using $w_c - w_p < 0$ and $\text{raw}_X \le (\text{raw}_X)_+$), which contradicts $g(c - a^*) \le g(v)$! Hence $\text{raw}_Y(a^*, c - a^*) \le 0$. Evaluating $L_c(a^*, c - a^*) > L_j(a^*, c - a^*)$ for any $j \ne c$ now has $(\text{raw}_Y)_+ = 0$ and $(w_c - w_j)(\text{raw}_X)_+ \le 0$, forcing $\beta_c - \beta_j > 0$ for **all** $j \ne c$!
2. **At most one non-full anchor cell ($|B| \le 1$):** Let $e = \arg\min_a X_{0,a}$. For every $a \ne e$, we have $X_{0,e} < X_{0,a}$ and (by `Aorder`) $Y_{0,e} < Y_{0,a}$. Comparing anchor cell $(a, c - a)$ against cell $(e, c - a)$ (whose true sum is $j := e + c - a \ne c$, with $\beta_c > \beta_j$, $w_c < w_j$, $z_c > z_j$): Step 1 of Lemma A.7 on $(e, c-a)$ gives $0 < \text{raw}_X(e, c-a) < \text{raw}_X(a, c-a)$. If $\text{raw}_Y(a, c-a) \le 0$, then $\text{raw}_Y(e, c-a) < 0$ too, so $Y$ vanishes on both cells; adding $L_c(a, c-a) > L_j(a, c-a)$ and $L_j(e, c-a) > L_c(e, c-a)$ gives $(w_c - w_j)(\text{raw}_X(a, c-a) - \text{raw}_X(e, c-a)) > 0$, contradicting $w_c < w_j$ and $\text{raw}_X(a, c-a) > \text{raw}_X(e, c-a)$! Thus $(a, c - a)$ is **full** for every $a \ne e$.
3. Applying Lemma A.9 with $\sigma = -1$ and $B = \{e\}$ yields $n \le 1 + 2(1) = 3$, contradicting $n \ge 4$. $\square$

**Proposition A.11 (Exclusion of Global Type B for All $n \ge 6$).** *No strict width-$2$ network on $\mathbb{Z}/n\mathbb{Z}$ with $n \ge 6$ can satisfy Global Type B (`Border`).*

*Proof.* Choose the top readout class $c = \arg\max_i w_i$. By `Border`, $w_c > w_j$ and $z_c > z_j$ for every $j \ne c$, so every $j \ne c$ satisfies Lemma A.7 with $\sigma = +1$. Let $a_{\min} = \arg\min_a X_{0,a}$ and $a_{\max} = \arg\max_a X_{0,a}$. We claim every $a \notin \{a_{\min}, a_{\max}\}$ gives a **full** anchor cell $(a, c - a)$:
- Since $a \ne a_{\min}$, $X_{0,a_{\min}} < X_{0,a}$, and by `Border` ($X_0, Y_0$ oppositely ordered) $Y_{0,a} < Y_{0,a_{\min}}$. Comparing $(a, c - a)$ (sum $c$) with $(a_{\min}, c - a)$ (sum $j_1 \ne c$): if $\text{raw}_X(a, c - a) \le 0$, then $\text{raw}_X(a_{\min}, c - a) < 0$, so $X$ vanishes on both cells; adding $L_c(a, c-a) > L_{j_1}(a, c-a)$ and $L_{j_1}(a_{\min}, c-a) > L_c(a_{\min}, c-a)$ gives $(z_c - z_{j_1})((\text{raw}_Y(a,c-a))_+ - (\text{raw}_Y(a_{\min},c-a))_+) > 0$, contradicting $z_c > z_{j_1}$ and $\text{raw}_Y(a, c-a) < \text{raw}_Y(a_{\min}, c-a)$! Thus $\text{raw}_X(a, c - a) > 0$.
- Symmetrically, comparing $(a, c - a)$ with $(a_{\max}, c - a)$ (where $X_{0,a} < X_{0,a_{\max}}$ and $Y_{0,a_{\max}} < Y_{0,a}$) proves $\text{raw}_Y(a, c - a) > 0$.

Thus $B = \{a_{\min}, a_{\max}\}$ contains all non-full anchor cells of class $c$, and Lemma A.9 gives $n \le 1 + 2(2) = 5$, contradicting $n \ge 6$. $\square$

Combining Propositions A.8, A.10, and A.11 **eliminates every prime modulus $p \ge 7$**! Only the three small moduli $n \in \{3, 4, 5\}$ remain.

---

### A.6 Small-Modulus Closures ($n = 4$, $n = 5$, and $n = 3$)

#### Case 1: Modulus $n = 4$

By Lemma A.6, each nonzero shift $d \in \{1, 2, 3\}$ on $\mathbb{Z}/4\mathbb{Z}$ has a global type (and shift $3 = -1$ has the same type as shift $1$). Also Proposition A.10 already excludes `Aorder` (both shift $1$ and shift $2$ of Type A) since $4 \ge 4$! Only two cases remain:

1. **Shift $2$ is Type B ($\operatorname{same}(w, z, 2, c)$ true for all $c$, and $\operatorname{same}(X_t, Y_t, 2, a)$ false for all $t, a$):**
   For any $x_0, x_1, v_0, v_1 \in R$, piecewise-linear supermodularity of $(\cdot)_+$ gives:
   - if $(x_0 < x_1) \leftrightarrow (v_0 < v_1)$, then $(x_0 + v_0)_+ + (x_1 + v_1)_+ - (x_0 + v_1)_+ - (x_1 + v_0)_+ \ge 0$;
   - if $(x_0 < x_1) \leftrightarrow (v_1 < v_0)$, then $(x_0 + v_0)_+ + (x_1 + v_1)_+ - (x_0 + v_1)_+ - (x_1 + v_0)_+ \le 0$.
   For any $(a, b) \in (\mathbb{Z}/4\mathbb{Z})^2$ with $c = a + b$, summing the strict winning inequalities on the $2 \times 2$ parity rectangle $\{(a, b), (a+2, b+2)\}$ (both of sum $c$) against $\{(a, b+2), (a+2, b)\}$ (both of sum $c + 2$) cancels biases and yields
   $$(w_c - w_{c+2})\,\Delta_X(a, b) + (z_c - z_{c+2})\,\Delta_Y(a, b) \;>\; 0,$$
   where $\Delta_X(a, b) = x(a,b) + x(a+2,b+2) - x(a,b+2) - x(a+2,b)$ and similarly for $\Delta_Y$. Because $\operatorname{same}(X_t, Y_t, 2, \cdot)$ is false on both axes, $\operatorname{rising}(X_0, 2, a) \leftrightarrow \neg\operatorname{rising}(Y_0, 2, a)$ and $\operatorname{rising}(X_1, 2, b) \leftrightarrow \neg\operatorname{rising}(Y_1, 2, b)$, so $\operatorname{rising}(X_0, 2, a) \leftrightarrow \operatorname{rising}(X_1, 2, b)$ holds iff $\operatorname{rising}(Y_0, 2, a) \leftrightarrow \operatorname{rising}(Y_1, 2, b)$! Thus $\Delta_X(a, b)$ and $\Delta_Y(a, b)$ have the **same non-strict sign**, and since $w_c - w_{c+2}$ and $z_c - z_{c+2}$ have the **same strict sign** (shift $2$ is Type B), positivity forces that sign to match:
   $$\bigl(\operatorname{rising}(X_0, 2, a) \leftrightarrow \operatorname{rising}(X_1, 2, b)\bigr) \;\iff\; \operatorname{rising}(w, 2, a + b).$$
   Evaluate this equivalence around the $4$-cycle $(a, b) \in \{(0, 1), (1, 1), (1, 0), (2, 0)\}$:
   - At $(0, 1)$ (sum $1$) and $(1, 0)$ (sum $1$), the RHS is $\operatorname{rising}(w, 2, 1)$, so $\operatorname{rising}(X_0, 2, 0) \leftrightarrow \operatorname{rising}(X_1, 2, 1)$ and $\operatorname{rising}(X_0, 2, 1) \leftrightarrow \operatorname{rising}(X_1, 2, 0)$ share the same truth value $\tau_1$.
   - At $(1, 1)$ (sum $2$) and $(2, 0)$ (sum $2$), the RHS is $\operatorname{rising}(w, 2, 2)$, so $\operatorname{rising}(X_0, 2, 1) \leftrightarrow \operatorname{rising}(X_1, 2, 1)$ and $\operatorname{rising}(X_0, 2, 2) \leftrightarrow \operatorname{rising}(X_1, 2, 0)$ share the same truth value $\tau_2$.
   XOR-ing (chaining equivalences across) all four pairs forces $\operatorname{rising}(X_0, 2, 0) \leftrightarrow \operatorname{rising}(X_0, 2, 2)$! Yet $2 + 2 \equiv 0 \pmod 4$, so $\operatorname{rising}(X_0, 2, 2)$ is $X_{0,2} < X_{0,0}$, the exact negation of $X_{0,0} < X_{0,2}$—contradiction!

2. **Shift $1$ is Type B and Shift $2$ is Type A:**
   Since shift $1$ is Type B, $\operatorname{same}(X_t, Y_t, 1, a)$ is false ($X_t$ and $Y_t$ move oppositely on every unit step $a \to a + 1$), while since shift $2$ is Type A, $\operatorname{same}(X_t, Y_t, 2, a)$ is true ($X_t$ and $Y_t$ move together on every step $a \to a + 2$).
   - *Unit steps alternate:* If $\operatorname{rising}(X_t, 1, a)$ and $\operatorname{rising}(X_t, 1, a+1)$ were both true, then $X_{t,a} < X_{t,a+1} < X_{t,a+2}$ while $Y_{t,a} > Y_{t,a+1} > Y_{t,a+2}$, contradicting $\operatorname{same}(X_t, Y_t, 2, a)$! The same holds if both were false. Hence $\operatorname{rising}(X_t, 1, a) \iff \neg\operatorname{rising}(X_t, 1, a+1)$, which implies $\operatorname{rising}(X_t, 1, a) \iff \operatorname{rising}(X_t, 1, a+2)$!
   - Pick $a_0$ with $\operatorname{rising}(X_0, 1, a_0)$ (so $\operatorname{rising}(X_0, 1, a_0 + 2)$ also holds!) and $b_0$ with $\operatorname{rising}(X_1, 1, b_0)$.
   - For any $(a, b)$ with $\operatorname{rising}(X_0, 1, a)$ and $\operatorname{rising}(X_1, 1, b)$: we have $X_{0,a} < X_{0,a+1}$, $X_{1,b} < X_{1,b+1}$, $Y_{0,a} > Y_{0,a+1}$, and $Y_{1,b} > Y_{1,b+1}$. Comparing cell $(a, b)$ (sum $c = a+b$) with cell $(a+1, b+1)$ (sum $c + 2$): here $\text{raw}_X(a,b) < \text{raw}_X(a+1,b+1)$ and $\text{raw}_Y(a,b) > \text{raw}_Y(a+1,b+1)$. Adding $L_c(a,b) > L_{c+2}(a,b)$ and $L_{c+2}(a+1,b+1) > L_c(a+1,b+1)$ gives $(w_c - w_{c+2})(x(a,b) - x(a+1,b+1)) + (z_c - z_{c+2})(y(a,b) - y(a+1,b+1)) > 0$. Because shift $2$ is Type A ($w_c - w_{c+2}$ and $z_c - z_{c+2}$ have opposite signs) while $x(a,b) \le x(a+1,b+1)$ and $y(a,b) \ge y(a+1,b+1)$, this forces $w_c < w_{c+2}$ (and $z_c > z_{c+2}$)!
   - Applying this at $(a_0, b_0)$ (sum $c_0 = a_0 + b_0$) gives $w_{c_0} < w_{c_0+2}$; applying it at $(a_0 + 2, b_0)$ (sum $c_0 + 2$) gives $w_{c_0+2} < w_{c_0+4} = w_{c_0}$, contradiction!

#### Case 2: Modulus $n = 5$

Since $5$ is prime and $5 \ge 4$, Propositions A.8 and A.10 leave only **Global Type B (`Border`)** on $\mathbb{Z}/5\mathbb{Z}$. Relabeling residue classes by an affine automorphism $(a, b, c) \mapsto (\delta a + s_1,\ \delta b + s_2,\ \delta c + s_1 + s_2)$ ($\delta \in (\mathbb{Z}/5\mathbb{Z})^\times$) sets the top readout class $c_{\text{top}} = \arg\max w = \arg\max z$ to $0$, sets the unique non-full corner $(a_{\min}, -a_{\min})$ or $(a_{\max}, -a_{\max})$ structure so that $X_{1,0} < X_{1,1} < X_{1,2} < X_{1,3} < X_{1,4}$ with $X_{0,0}$ and $X_{0,1}$ as the two $X_0$-extremes (`{a_min, a_max} = {0, 1}`). By Proposition A.11's proof (`top_boundary`), any non-full anchor cell $(e, -e)$ of class $0$ must place BOTH $e$ at an extreme of $X_0$ AND $-e$ at the same extreme of $X_1$:
- Lower-left corner: $X_{0,e} = \min X_0$ and $X_{1,-e} = \min X_1 = X_{1,0} \implies -e = 0 \implies e = 0$;
- Upper-right corner: $X_{0,e} = \max X_0$ and $X_{1,-e} = \max X_1 = X_{1,4} \implies -e = 4 \implies e = 1$!

Hence $X_{0,0} = \min X_0$, $X_{0,1} = \max X_0$, and the three interior anchor cells $(2, 3), (3, 2), (4, 1)$ of class $0$ are **all full**.
- If at most one of $\{(0, 0), (1, 4)\}$ were non-full, then $|B| \le 1$, and Lemma A.9 would give $5 \le 1 + 2(1) = 3$, a contradiction. Thus **both** $(0, 0)$ and $(1, 4)$ are non-full: $\text{raw}_X(0, 0) \le 0$ and $\text{raw}_Y(1, 4) \le 0$.
- On the three full interior cells $a \in \{2, 3, 4\}$ of class $0$, step $d = 1$ connects $2 \to 3 \to 4$, so Lemma A.7 forces $Y_{0,2}, Y_{0,3}, Y_{0,4}$ (and hence $X_{0,2}, X_{0,3}, X_{0,4}$) to be strictly monotone. Reversing orientation $(a, b) \mapsto (1 - b, 1 - a)$ with $(X, Y) \leftrightarrow (Y, X)$ if needed pins the two coordinate orders uniquely to
  $$X_0:\ 0 < 2 < 3 < 4 < 1, \qquad X_1:\ 0 < 1 < 2 < 3 < 4.$$
- Now let $c_{\text{sec}} = \arg\max_{j \ne 0} w_j \in \{1, 2, 3, 4\}$ be the second-highest readout class ($w_{c_{\text{sec}}} > w_j$ and $z_{c_{\text{sec}}} > z_j$ for all $j \notin \{0, c_{\text{sec}}\}$). Which cell $(a^*, b^*)$ of class $c_{\text{sec}}$ ($a^* + b^* = c_{\text{sec}} \ne 0$) can fail to be full?
  - If $\text{raw}_X(a^*, b^*) \le 0$, then for every $u \ne a^*$ with $X_{0,u} < X_{0,a^*}$, $\text{raw}_X(u, b^*) < 0$. Comparing $(a^*, b^*)$ against $(u, b^*)$ as in Proposition A.11 shows this is impossible whenever $c_{\text{sec}}$ dominates $u + b^*$, i.e., unless $u + b^* = 0$. The same holds along $X_1$. Thus $\{u : X_{0,u} < X_{0,a^*}\} \subseteq \{-b^*\}$ and $\{v : X_{1,v} < X_{1,b^*}\} \subseteq \{-a^*\}$. Since $(0, 0)$ has sum $0 \ne c_{\text{sec}}$, the only nonzero-sum cells satisfying both inclusions are $(2, 0)$ (sum $2$) and $(0, 1)$ (sum $1$).
  - Symmetrically, $\text{raw}_Y(a^*, b^*) \le 0$ requires $\{u : X_{0,u} > X_{0,a^*}\} \subseteq \{-b^*\}$ and $\{v : X_{1,v} > X_{1,b^*}\} \subseteq \{-a^*\}$, whose only nonzero-sum solutions are $(4, 4)$ (sum $3$) and $(1, 3)$ (sum $4$).
- Those four candidate non-full cells $(0, 1), (2, 0), (4, 4), (1, 3)$ have **four distinct nonzero sums** $1, 2, 3, 4$. Consequently, $c_{\text{sec}}$ has **at most one** non-full cell $(e, c_{\text{sec}} - e)$, while its other **four** anchor cells are all full.
- Pick a shift $d \in \{1, 2, 3, 4\}$ with $c_{\text{sec}} + d \ne 0$ and $c_{\text{sec}} - d \ne 0$. Because both rivals $c_{\text{sec}} \pm d$ lie strictly below $c_{\text{sec}}$ in $(w, z)$, Lemma A.7 applies to all three consecutive transitions along the $4$-element full chain $(e + d, e + 2d, e + 3d, e + 4d)$, forcing their $X_0$-ranks (under $0 \mapsto 0,\ 2 \mapsto 1,\ 3 \mapsto 2,\ 4 \mapsto 3,\ 1 \mapsto 4$) to be strictly monotone. Every row fails monotonicity:
  - $c_{\text{sec}} = 1$, $e = 0$, $d = 2$: chain $(2, 4, 1, 3)$ has $X_0$-ranks $(1, 3, 4, 2)$;
  - $c_{\text{sec}} = 2$, $e = 2$, $d = 1$: chain $(3, 4, 0, 1)$ has $X_0$-ranks $(2, 3, 0, 4)$;
  - $c_{\text{sec}} = 3$, $e = 4$, $d = 1$: chain $(0, 1, 2, 3)$ has $X_0$-ranks $(0, 4, 1, 2)$;
  - $c_{\text{sec}} = 4$, $e = 1$, $d = 2$: chain $(3, 0, 2, 4)$ has $X_0$-ranks $(2, 0, 1, 3)$.

#### Case 3: Modulus $n = 3$

Since $3$ is prime, Proposition A.8 gives either **Global Type A (`Aorder`)** or **Global Type B (`Border`)** on $\mathbb{Z}/3\mathbb{Z}$.

1. **Mod $3$, Global Type A (`Aorder`):**
   As in Proposition A.10, after possibly swapping $(X, w) \leftrightarrow (Y, z)$ we obtain an anchor class $c$ with $w_c < w_j$, $z_j < z_c$, and $\beta_j < \beta_c$ for both rivals $j \ne c$. Up to affine relabeling on $\mathbb{Z}/3\mathbb{Z}$, set $c = 0$, $X_{0,0} < X_{0,1} < X_{0,2}$ (so $Y_{0,0} < Y_{0,1} < Y_{0,2}$), and $X_{1,0} < X_{1,1} < X_{1,2}$ (so $Y_{1,0} < Y_{1,1} < Y_{1,2}$; note that in $\mathbb{Z}/3\mathbb{Z}$ every cyclic or anti-cyclic monotone matching of class $0$ reduces to the standard addition table after permuting labels by an affine automorphism, and here $(0,0), (1,2), (2,1)$ are the class-$0$ cells).
   - Write $\alpha_k = w_k - w_0 > 0$ and $\gamma_k = z_0 - z_k > 0$ for $k \in \{1, 2\}$. By Proposition A.10 Step 2, both $(1, 2)$ and $(2, 1)$ are **full** anchor cells of class $0$, and Step 1 of Lemma A.7 guarantees $\text{raw}_X(a, b) > 0$ on every cell of classes $1$ and $2$.
   - Applying Lemma A.7 to $(1, 2) \to (2, 1)$ (whose off-diagonal cells are $(2, 2)$ of sum $1$ and $(1, 1)$ of sum $2$, with $Y_{0,1} < Y_{0,2}$) gives $D_{-1}(0; 1, 2)(Y_{0,1} - Y_{0,2}) > 0$, hence
     $$D_{-1}(0; 1, 2) \;=\; \alpha_2 \gamma_1 - \alpha_1 \gamma_2 \;<\; 0 \quad\implies\quad \alpha_2 \gamma_1 \;<\; \alpha_1 \gamma_2.$$
   - Adding the two full anchor inequalities $(L_0 - L_1)(1, 2) > 0$ and $(L_0 - L_1)(2, 1) > 0$ to the unclipped loss $-(-\alpha_1 \text{raw}_X(2,2) + \gamma_1 \text{raw}_Y(2,2) + \beta_0 - \beta_1) > 0$ on $(2, 2)$ (sum $1$) cancels one set of coordinates and yields $-\alpha_1 \text{raw}_X(1,1) + \gamma_1 \text{raw}_Y(1,1) + (\beta_0 - \beta_1) > 0$. Since $\text{raw}_X(1,1) > 0$ and $(\text{raw}_Y(1,1))_+ \ge \text{raw}_Y(1,1)$, class $0$ strictly beats class $1$ at $(1, 1)$: $(L_0 - L_1)(1, 1) > 0$.
   - Compare $(1, 1)$ (sum $2$) with $(1, 0)$ (sum $1$). Let $\Delta x = X_{1,1} - X_{1,0} > 0$ (as $\text{raw}_X > 0$ on both cells) and $\Delta y = y(1, 1) - y(1, 0) \ge 0$ (as $Y_{1,1} > Y_{1,0}$).
     - Since $(L_0 - L_1)(1, 1) > 0 > (L_0 - L_1)(1, 0)$, subtracting gives $-\alpha_1 \Delta x + \gamma_1 \Delta y > 0$, so $\gamma_1 \Delta y > \alpha_1 \Delta x > 0$ (in particular $\Delta y > 0$).
     - Since $(L_2 - L_1)(1, 1) > 0 > (L_2 - L_1)(1, 0)$ and $L_2 - L_1 = (L_0 - L_1) - (L_0 - L_2)$, subtracting gives $(\alpha_2 - \alpha_1)\Delta x + (\gamma_1 - \gamma_2)\Delta y > 0$.
     - If $\alpha_1 \le \alpha_2$, then by `Aorder` ($w_1 \le w_2 \implies z_2 \le z_1$) we also have $\gamma_1 \le \gamma_2$. Multiplying $(\alpha_2 - \alpha_1)\Delta x > (\gamma_2 - \gamma_1)\Delta y$ by $\gamma_1 > 0$ and substituting $\gamma_1 \Delta y > \alpha_1 \Delta x$ (with $\gamma_2 - \gamma_1 \ge 0$) gives $\gamma_1(\alpha_2 - \alpha_1)\Delta x \ge (\gamma_2 - \gamma_1)\alpha_1 \Delta x$ with strict inequality if $\gamma_2 > \gamma_1$ (and if $\alpha_1 = \alpha_2$, Proposition A.4 forbids $w_1 = w_2$). Cancelling $\Delta x > 0$ yields $\alpha_2 \gamma_1 > \alpha_1 \gamma_2$, contradicting $\alpha_2 \gamma_1 < \alpha_1 \gamma_2$. Hence **$\alpha_2 < \alpha_1$**.
   - Repeating the identical argument with the roles of classes $1$ and $2$ exchanged—combining the two full anchor wins $(L_0 - L_2)(1, 2) > 0$ and $(L_0 - L_2)(2, 1) > 0$ with the unclipped loss on $(1, 1)$ (sum $2$) to obtain $(L_0 - L_2)(2, 2) > 0$, then stepping $(2, 2) \to (2, 0)$ (sum $1 \to$ sum $2$, where $X_{1,2} > X_{1,0}$ and $Y_{1,2} > Y_{1,0}$)—symmetrically forces **$\alpha_1 < \alpha_2$**, contradicting $\alpha_2 < \alpha_1$.

2. **Mod $3$, Global Type B (`Border`):**
   Relabel the top readout class $c_{\text{top}} = \arg\max w = \arg\max z$ to $0$, and sort $X_1$ so $X_{1,0} < X_{1,1} < X_{1,2}$ (hence $Y_{1,0} > Y_{1,1} > Y_{1,2}$). Up to reversing $(a, b) \mapsto (-a, -b)$ with $(X, w) \leftrightarrow (Y, z)$, the $X_0$-order falls into one of two orientations:
   - **Cyclic orientation ($X_{0,0} < X_{0,1} < X_{0,2}$):** By Proposition A.11 (`top_boundary`), a non-full anchor cell $(e, -e)$ of class $0$ must satisfy either $(e = \arg\min X_0 = 0 \land -e = \arg\min X_1 = 0)$ — giving $(0, 0)$ — or $(e = \arg\max X_0 = 2 \land -e = \arg\max X_1 = 2)$, which has **no solution** since $-2 \equiv 1 \ne 2 \pmod 3$. Thus **both** $(1, 2)$ and $(2, 1)$ are full. Write $\alpha_k = w_0 - w_k > 0$ and $\gamma_k = z_0 - z_k > 0$ ($k \in \{1, 2\}$). Since $Y_{0,1} > Y_{0,2}$, Lemma A.7 on $(1, 2) \to (2, 1)$ gives $\alpha_2 \gamma_1 > \alpha_1 \gamma_2$. Adding the full wins on $(1, 2), (2, 1)$ against the unclipped loss on $(2, 2)$ gives $(L_0 - L_1)(1, 1) > 0$. Stepping $(1, 1) \to (1, 0)$ with $\Delta x = x(1,1) - x(1,0) \ge 0$ and $\Delta y' = y(1,0) - y(1,1) \ge 0$ yields $\alpha_1 \Delta x - \gamma_1 \Delta y' > 0$ (from $L_0 - L_1$, so $\alpha_1 \Delta x > \gamma_1 \Delta y' \ge 0$ and $\Delta x > 0$) and $(\alpha_1 - \alpha_2)\Delta x - (\gamma_1 - \gamma_2)\Delta y' > 0$ (from $(L_2 - L_1)(1,1) > 0 > (L_2 - L_1)(1,0)$, since $L_2 - L_1 = (L_0 - L_1) - (L_0 - L_2)$). If $\alpha_1 < \alpha_2$, then by `Border` ($w_2 < w_1 \iff z_2 < z_1$) we have $\gamma_1 < \gamma_2$; multiplying $(\gamma_2 - \gamma_1)\Delta y' > (\alpha_2 - \alpha_1)\Delta x$ by $\gamma_1 > 0$ and using $\alpha_1 \Delta x > \gamma_1 \Delta y'$ gives $(\gamma_2 - \gamma_1)\alpha_1 \Delta x > (\alpha_2 - \alpha_1)\gamma_1 \Delta x$, hence $\alpha_1 \gamma_2 > \alpha_2 \gamma_1$, contradicting $\alpha_2 \gamma_1 > \alpha_1 \gamma_2$. Thus **$\alpha_2 < \alpha_1$**; stepping $(2, 2) \to (2, 0)$ symmetrically forces **$\alpha_1 < \alpha_2$**, a contradiction (`ThreePlus.plus_order`).
   - **Anti-cyclic orientation ($X_{0,0} < X_{0,2} < X_{0,1}$ with $X_{1,0} < X_{1,1} < X_{1,2}$):** Here $(2, 1)$ is full on class $0$, while $(0, 0)$ and $(1, 2)$ are the two extreme corners. By the involutive symmetry $(a, b) \mapsto (1 - b, 2 - a)$ with $(X, Y) \leftrightarrow (Y, X)$ (which preserves both coordinate orders and swaps classes $1 \leftrightarrow 2$), assume WLOG $w_0 > w_1 > w_2$ and $z_0 > z_1 > z_2$.
     - Compare cell $(1, 0)$ (sum $1$) against $(2, 0)$ (sum $2 < 1$): since $X_{0,2} < X_{0,1}$, Proposition A.11's axis comparison gives $\text{raw}_X(1, 0) > 0$.
     - If $(1, 0)$ is **not** full, then $\text{raw}_Y(1, 0) \le 0$. Because $Y_{1,0} > Y_{1,1} > Y_{1,2}$, we also have $\text{raw}_Y(1, 1) < 0$ and $\text{raw}_Y(1, 2) < 0$, so $Y$ vanishes identically across row $a = 1$. Along row $a = 1$, $x(1, 0) \le x(1, 1) \le x(1, 2)$ is nondecreasing and the winning classes at $b = 0, 1, 2$ are $1, 2, 0$ in order. Strict 1D affine dominance $L_1(1,0) > L_2(1,0)$ and $L_2(1,1) > L_1(1,1)$ gives $(w_2 - w_1)(x(1,1) - x(1,0)) > 0$, forcing $w_2 > w_1$, contradicting $w_1 > w_2$!
     - Therefore $(1, 0)$ **is** full. Consider the crossed rectangle $\{2, 1\} \times \{1, 0\}$: its diagonal cells $(2, 1)$ (sum $0$) and $(1, 0)$ (sum $1$) are both full, and **both** off-diagonal cells $(1, 1)$ and $(2, 0)$ have sum $2$ (which lies strictly below both $0$ and $1$ in $w$ and $z$). Subtracting off-diagonal unclipped losses from the full diagonal wins cancels column coordinates along rows and row coordinates along columns, yielding via the $2 \times 2$ determinant $D = (w_1 - w_2)(z_0 - z_2) - (w_0 - w_2)(z_1 - z_2)$:
       $$D\,(Y_{0,2} - Y_{0,1}) \;>\; 0 \qquad\text{and}\qquad D\,(Y_{1,1} - Y_{1,0}) \;>\; 0.$$
       Yet $X_{0,2} < X_{0,1} \implies Y_{0,2} > Y_{0,1}$ (forcing $D > 0$) whereas $X_{1,0} < X_{1,1} \implies Y_{1,1} < Y_{1,0}$ (forcing $D < 0$), an immediate contradiction (`Universal.Net.crossed`).

Every case $n \in \{3, 4, 5\}$ and every prime $p \ge 7$ is now closed, completing the proof of Theorem 2.2. $\square$

---

### A.7 Fixed-Priority Strictification Proofs (Theorems 2.4 and 2.5)

**Proof of Theorem 2.4 (Ordered-Field Fixed-Priority Strictification).**
Let $S(a, b, c) = L_c(a, b) \in F$ satisfy Definition 2.3 for priority $r : I \to F$. For each triple $(a, b, c) \in I^3$ with $c \ne y := a + b$:
- If $S(a, b, c) = S(a, b, y)$, Definition 2.3 gives $r(c) < r(y)$, so for **every** $\varepsilon > 0$, $S(a,b,c) + \varepsilon r(c) < S(a,b,y) + \varepsilon r(y)$ (set $\delta_{a,b,c} = 1$).
- If $S(a, b, c) < S(a, b, y)$ and $r(c) \le r(y)$, then $(r(y) - r(c))\varepsilon \ge 0$ for all $\varepsilon > 0$, so $S(a,b,c) + \varepsilon r(c) < S(a,b,y) + \varepsilon r(y)$ for all $\varepsilon > 0$ (set $\delta_{a,b,c} = 1$).
- If $S(a, b, c) < S(a, b, y)$ and $r(c) > r(y)$, set
  $$\delta_{a,b,c} \;=\; \frac{S(a, b, y) - S(a, b, c)}{r(c) - r(y)} \;>\; 0.$$
  Then $0 < \varepsilon < \delta_{a,b,c} \implies \varepsilon(r(c) - r(y)) < S(a,b,y) - S(a,b,c) \implies S(a,b,c) + \varepsilon r(c) < S(a,b,y) + \varepsilon r(y)$.

Taking $\delta = \min_{(a,b,c): c \ne a+b} \delta_{a,b,c} > 0$ over the finite set of triples (`PriorityWidth.strictify`) and replacing $\beta_c$ by $\beta'_c = \beta_c + \varepsilon r(c)$ for any $0 < \varepsilon < \delta$ (`PriorityWidth.bias_only`) shifts $L_c(a,b)$ to $L_c(a,b) + \varepsilon r(c)$, yielding a strict width-$d$ solution. By Theorem 2.2, $d \ge 3$ whenever $n \ge 3$; conversely, every strict width-$3$ solution already satisfies Definition 2.3. $\square$

**Proof of Theorem 2.5 (Integer First-Index Strictification).**
Let $\mathcal{N} = (U, V, W, \beta)$ over $\mathbb{Z}$ satisfy Definition 2.3 with $r(c) = -c$ ($c \in \{0, \dots, n-1\}$). Define $\mathcal{N}' = (U, V, nW, \beta')$ with $\beta'_c = n\beta_c - c \in \mathbb{Z}$. Its scores are $L'_c(a, b) = n\,L_c(a, b) - c$. For any $(a, b)$ and $c \ne y := (a + b)\bmod n$:
- If $L_c(a, b) < L_y(a, b)$, integrality gives $L_y(a, b) - L_c(a, b) \ge 1$, while $y - c \le (n - 1) - 0 = n - 1$, so
  $$L'_y(a, b) - L'_c(a, b) \;=\; n\bigl(L_y(a, b) - L_c(a, b)\bigr) - (y - c) \;\ge\; n - (n - 1) \;=\; 1 \;>\; 0.$$
- If $L_c(a, b) = L_y(a, b)$, lowest-index tie-breaking requires $y < c$, so $L'_y(a, b) - L'_c(a, b) = c - y \ge 1 > 0$.

Thus $\mathcal{N}'$ strictly computes modular addition over $\mathbb{Z}$ at width $d$, forcing $d \ge 3$ by Theorem 2.2 ($R = \mathbb{Z}$). $\square$

