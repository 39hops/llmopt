# Mathematical Foundation Ledger (`MATHEMATICAL-FOUNDATION-LEDGER-0`)

**Status:** Living mathematical reference (`Phase F §4`, inaugurated `2026-12-09`).  
**Scope:** Formal statements, operational cost and task contracts, explicit assumptions, complete proofs or verified literature references, sharp counterexamples when assumptions are dropped, numerical/exact test fixtures, machine-checked verification status, and epistemic classification across `llmopt` and `axiom`.

---

## 1. Operational Cost Accounting & Task Contract

### 1.1 Extended Nine-Quantity Operational Cost Tuple

Across `llmopt` and `axiom`, representations and learning procedures are evaluated under nine explicitly separated operational quantities:

| Symbol | Operational Name | Units / Contract | Distinction & Scope |
| :--- | :--- | :--- | :--- |
| $C_{\text{data}}$ | Observation / Acquisition Cost | Unique oracle queries $N_{\text{oracle}}$, payload bytes | Counts **every** oracle query (including active-learning acquisition and repeated noisy draws), distinct from repeated optimizer passes over cached samples. |
| $C_{\text{learn}}$ | Discovery / Optimization Cost | CPU/GPU wall time (`ms`/`s`), candidate fits or gradient steps | Includes router inference, feature extraction, candidate fitting, and failed search branches. |
| $C_{\text{repr}}$ | Representation & Dependency Cost | Serialized bytes (`amortized` container vs `unamortized` container + shared runtime $C_{\text{dep}}$) | Self-decoding container bytes (`WCRD`, `PYIR`, `WKRY`, `WPAD`, `WRKR`, `WMQK`, `WMRK`, `WABS`) reported both with and without shared interpreter/solver code. Abstention (`WABS`, `12 B` / `28 B`) is an explicit status token, never a `0 B` accurate model. |
| $C_{\text{exec}}$ | Execution & Materialization Cost | Wall time (`us`), arithmetic operations | Separates compressed generator evaluation from $\Omega(n)$ dense vector or trajectory materialization. |
| $C_{\text{ver}}$ | Independent Verification Cost | Verification wall time (`ms`/`s`) and epistemic tier | Distinguishes uncertified grid RMSE (`NUMERICALLY_VALIDATED_APPROX`), outward interval enclosure (`Contract 6` `mpmath.iv`), exact $\mathbb{Q}$ / `axiom_sym` (`IV=11`) algebra (`CONDITIONAL_IDENTITY` vs `EXACT_IDENTITY`), and Lean 4 kernel theorems (`0` `sorry`, `0` `native_decide`). |
| $C_{\text{state}}(\varepsilon, T)$ | Predictive / Initial-State Cost | Bits or bytes of state specification required to achieve horizon-$T$ observable tolerance $\varepsilon$ | Separates the size of the **governing law** ($C_{\text{repr}}$) from the precision required on the **initial or latent predictive state** ($b \approx (\lambda T - \ln\varepsilon)/\ln 2$ under local exponential stretching). |
| $C_{\text{memory}}$ | Retained History / Closure Cost | Bytes of past trajectory buffer or auxiliary Markovian memory modes | Quantifies the state-vs-memory exchange when projecting out unobserved degrees of freedom (Foundation E). |
| $C_{\text{uncertainty}}$ | Conditional Predictive Coding Cost | Lossless prequential / arithmetic code bits beyond known structure ($\approx N H(P) + N \operatorname{KL}(P \| Q)$) | Separates structural model mismatch from irreducible stochastic source entropy rate $H(P)$. |
| $C_{\text{workspace}}$ | Peak Temporary Workspace | Peak transient RAM bytes allocated during basis build, shifted solves, or decoding | Prevents hiding $O(n m)$ or $O(n^2)$ runtime buffers inside a compact generator byte count. |

> **Methodological Fence:** These nine quantities are **task-bound operational accounting definitions**, not universally equivalent measures of unrestricted Kolmogorov complexity $K(\cdot)$. No representation is claimed globally optimal independent of the task contract below.

### 1.2 Nine-Tuple Task Contract

Every representation comparison is scoped to an explicit task tuple:

$$\mathcal{T} = \bigl(\mathcal{S}_{\text{sys}},\; \mathcal{O}_{\text{obs}},\; \mathcal{I}_{\text{int}},\; \mathcal{Y}_{\text{target}},\; d_{\text{err}},\; T,\; \text{prec},\; \mathcal{L}_{\text{repr}},\; \mathcal{B}_{\text{res}}\bigr)$$

specifying: (1) underlying system family $\mathcal{S}_{\text{sys}}$, (2) observation interface $\mathcal{O}_{\text{obs}}$, (3) permitted input/query interventions $\mathcal{I}_{\text{int}}$, (4) target observables $\mathcal{Y}_{\text{target}}$, (5) error metric and tolerance $d_{\text{err}} \le \varepsilon$, (6) prediction or query horizon $T$, (7) execution/storage arithmetic precision $\text{prec}$, (8) candidate representation language $\mathcal{L}_{\text{repr}}$, and (9) discovery/runtime resource budget $\mathcal{B}_{\text{res}}$.

---

## 2. Foundation A — Observational Equivalence & Structural Non-Identifiability

- **Epistemic Status:** Established Mathematics (Kalman 1963; Ljung 1999) + Project-Specific Proposition (finite-sample vanishing-ideal vs infinite-stream dark-mode separation).
- **Definitions:** Let $\mathcal{M}_1, \mathcal{M}_2$ be dynamical or functional models and $\mathcal{E}$ a class of permitted experiments (input sequences $u_{0:T-1} \in \mathcal{I}_{\text{int}}$, initial-state preparations, and readout maps $\mathcal{O}_{\text{obs}}$). We write $\mathcal{M}_1 \sim_{\mathcal{E}} \mathcal{M}_2$ (*observationally equivalent relative to $\mathcal{E}$*) iff for every $e \in \mathcal{E}$, $\mathcal{M}_1$ and $\mathcal{M}_2$ induce identical observable outputs (deterministic) or identical joint observation distributions $\mathbb{P}_{\mathcal{M}_1}(Y_e) = \mathbb{P}_{\mathcal{M}_2}(Y_e)$ (stochastic).
- **Statement (Proposition FA.1 — Non-Identifiability & Linear Realization Gauge):**
  1. *Universal Inference Barrier:* No deterministic or statistical learning procedure observing only outcomes of $\mathcal{E}$ can distinguish $\mathcal{M}_1$ from $\mathcal{M}_2$ when $\mathcal{M}_1 \sim_{\mathcal{E}} \mathcal{M}_2$. Identifiability holds at most on the quotient space $\mathcal{M} / {\sim_{\mathcal{E}}}$.
  2. *Infinite-Observation Linear Mechanisms:* For discrete linear time-invariant (LTI) systems $x_{k+1} = A x_k + B u_k$, $y_k = C x_k + D u_k$ initialized at $x_0 = b$ (or $x_0 = 0$ under impulse/input probing), distinct internal matrices $(A, B, C)$ yield identical outputs for **all** horizons $k \ge 0$ under three distinct mechanisms:
     - **(a) Similarity Gauge:** $(T A T^{-1}, T B, C T^{-1}, D)$ for any $T \in GL_n(\mathbb{R})$ satisfies $C T^{-1}(T A T^{-1})^k T B = C A^k B$ $\forall k \ge 0$.
     - **(b) Unexcited (Unreachable) Modes:** Eigenmodes in $\ker([B, AB, \dots, A^{n-1}B]^\top)$ (or orthogonal to $x_0 = b$ under autonomous evolution $u_k \equiv 0$) never enter the state trajectory $x_k$, regardless of their eigenvalues $\lambda_{\text{dark}}$.
     - **(c) Unobservable Modes:** Eigenmodes in $\ker(\mathcal{O}) = \bigcap_{k=0}^{n-1} \ker(C A^k)$ evolve internally with arbitrarily large or unstable eigenvalues $\lambda_{\text{unobs}}$ while contributing identically `0` to $y_k$ $\forall k \ge 0$.
  3. *Finite-Observation Vanishing-Ideal Ambiguity:* When $\mathcal{E} = \{x_1, \dots, x_N\} \subset \mathbb{R}^d$ consists of $N$ point evaluations without regularity/complexity bounds, $g(x) = f(x) + h(x)\prod_{i=1}^N \|x - x_i\|_2^2$ (or $\prod_{i=1}^N (x - x_i)$ in 1D) satisfies $g \sim_{\mathcal{E}} f$ for every smooth $h$.
- **Assumptions & Domain:** Exact field arithmetic ($\mathbb{Q}, \mathbb{R}, \mathbb{C}$) for exact equivalence; under IEEE floating-point arithmetic, similarity transforms $T$ with $\kappa_2(T) \gg 1$ remain mathematically equivalent over $\mathbb{R}$ while breaking bitwise/numerical equivalence.
- **Proof & Literature Reference:** Kalman canonical four-subspace decomposition (R. E. Kalman, *"Mathematical description of linear dynamical systems"*, J. SIAM Control Ser. A 1(2):152–192, 1963); L. Ljung, *System Identification: Theory for the User*, 2nd ed., Prentice Hall, 1999. Direct algebraic telescoping for (a)–(c) and polynomial ideal membership for (3).
- **Counterexamples When Assumptions Are Removed:**
  - *Enlarging $\mathcal{E}$ breaks equivalence:* An unexcited mode under single autonomous initial condition $x_0 = e_1$ ($\mathcal{E}_{\text{passive}}$) becomes immediately identifiable when $\mathcal{E}$ is enlarged to allow multi-direction input pulses $B = I_n$ ($\mathcal{E}_{\text{active}}$).
  - *Bounded-degree / minimal-realization quotient restores uniqueness:* Restricting polynomials to degree $\le d$ with $N \ge d+1$ distinct points collapses the vanishing ideal to $\{0\}$; restricting LTI systems to minimal realizations ($n = n_{\min}$) collapses eigenvalue ambiguity while leaving $GL_{n_{\min}}$ internal coordinate gauge intact.
- **Test Fixtures & Verification Status:** Exact `Fraction` verification of 4-state systems with 2 minimal modes + 1 unreachable dark mode + 1 unobservable dark mode and $O(n)$ similarity twins in `llmopt/weightspace/hankel_realization.py` and `tests/test_phase_f_foundations_krylov_hankel_chaos_grokking.py`; vanishing-ideal controls `G19..G21` in `study_math_ir_generalization_and_portfolio.py`.

---

## 3. Foundation B — Finite Linear Realization, Hankel Factorization & Generating Functions

- **Epistemic Status:** Established Mathematics (Kronecker 1881; Ho & Kalman 1966).
- **Definitions:** For $x_{k+1} = A x_k$ ($x_0 = b \in \mathbb{F}^n$) and scalar or vector readout $y_k = C A^k b \in \mathbb{F}^p$ (or impulse Markov parameters $M_k = C A^k B \in \mathbb{F}^{p \times q}$), the $(r \times s)$ block **Hankel matrix** is $[H_{r,s}]_{i,j} = M_{i+j}$ for $0 \le i < r$, $0 \le j < s$. The observability and reachability (Krylov) matrices are:
  $$\mathcal{O}_r = \begin{bmatrix} C \\ C A \\ \vdots \\ C A^{r-1} \end{bmatrix}, \qquad \mathcal{K}_s = \begin{bmatrix} B & A B & \cdots & A^{s-1} B \end{bmatrix}.$$
- **Statement (Theorem FB.1 — Hankel Factorization, Rank & Rational Generating Function):**
  1. *Exact Factorization:* For all $r, s \ge 1$, $H_{r,s} = \mathcal{O}_r \mathcal{K}_s$, since block $(i, j)$ is $(C A^i)(A^j B) = C A^{i+j} B = M_{i+j}$.
  2. *Rank Inequality & Minimal Realization Order:* $\operatorname{rank}(H_{r,s}) \le \min\bigl(\operatorname{rank}(\mathcal{O}_r), \operatorname{rank}(\mathcal{K}_s)\bigr) \le n_{\min} \le n$, where $n_{\min}$ is the minimal state dimension of any LTI realization of $\{M_k\}_{k \ge 0}$. Equality $\operatorname{rank}(H_{r,s}) = n_{\min}$ holds for all $r, s \ge n_{\min}$ iff $(C_{\min}, A_{\min})$ is observable and $(A_{\min}, B_{\min})$ is reachable (Ho–Kalman realization: $A_{\min} = \Sigma^{-1/2} U^\top H_{r,s}^{\uparrow} V \Sigma^{-1/2}$ from the shifted Hankel matrix $[H_{r,s}^{\uparrow}]_{i,j} = M_{i+j+1}$).
  3. *Kronecker–Cayley–Hamilton Equivalence:* For SISO sequences $\{y_k\}_{k \ge 0}$, $\operatorname{rank}(H) = d < \infty$ iff $\{y_k\}$ satisfies a minimal order-$d$ linear recurrence $y_{k+d} = \sum_{m=0}^{d-1} \alpha_m y_{k+m}$ $\forall k \ge 0$, iff its formal generating function is a proper rational function of degree $d$. For $|z| < 1/\rho(A)$ (where $\rho(A)$ is the spectral radius), the power series converges analytically to the resolvent transfer function:
     $$G(z) = \sum_{k=0}^{\infty} y_k z^k = C \left(\sum_{k=0}^{\infty} (z A)^k\right) b = C (I - z A)^{-1} b = \frac{p(z)}{q(z)}, \qquad \deg q = n_{\min}.$$
     Repeated eigenvalues with a size-$m_J$ Jordan block produce poles $(1 - \lambda z)^{-m_J}$ and polynomial-exponential modes $k^{j}\lambda^k$ ($0 \le j < m_J$), contributing full rank $m_J$ to $H_{r,s}$ whenever the cyclic Jordan generator is both excited and observed.
- **Assumptions & Domain:** Field $\mathbb{F} \in \{\mathbb{Q}, \mathbb{R}, \mathbb{C}\}$; window sizes $r, s \ge n_{\min}$ required to witness full rank; analytic convergence requires $|z| < 1/\rho(A)$ ($\rho(A) = 0$ gives entire polynomial $G(z)$ for nilpotent $A$).
- **Proof & Literature Reference:** L. Kronecker, *"Zur Theorie der Elimination einer Variabeln aus zwei algebraischen Gleichungen"*, Monatsber. Königl. Preuss. Akad. Wiss. Berlin, 1881; B. L. Ho & R. E. Kalman, *"Effective construction of linear state-variable models from input/output functions"*, Regelungstechnik 14(12):545–548, 1966; S. Y. Kung (1978) for SVD realization.
- **Counterexamples When Assumptions Are Removed:**
  - *Short window $r < n_{\min}$ or $s < n_{\min}$:* $y_k = 0, 0, 0, 1, \dots$ (4-step delay nilpotent shift $J_4$) has $H_{2,2} = 0$ ($\operatorname{rank} = 0 \ne 4$)! Finite-window Hankel rank is only a lower bound unless $r, s \ge n_{\min}$ is known.
  - *Numerical Hankel ill-conditioning:* Real-exponential modes $\lambda_j \in [0.5, 0.95]$ yield positive-definite Vandermonde/Cauchy-like Hankel matrices whose singular values decay exponentially ($\sigma_k / \sigma_1 \sim e^{-\pi^2 k / \ln(4\kappa)}$; Beckermann & Townsend 2017), causing `float64` SVD at noise $\sigma = 10^{-6}$ to under-estimate true algebraic rank.
  - *Arbitrary flattened data matrices:* Flattening unordered `(x, y)` regression rows into a matrix and calling it a "Hankel matrix" is mathematically invalid unless indices satisfy shift-additivity $H_{i,j} = f(i \oplus j)$ along a semigroup/group action.
- **Test Fixtures & Verification Status:** Exact `Fraction` $H = \mathcal{O}\mathcal{K}$ rank tests across diagonal, $2\times 2$ Jordan block $(1 - \lambda z)^{-2}$, nilpotent shift, and dark-mode systems + Ho–Kalman SVD recovery in `llmopt/weightspace/hankel_realization.py`.

---

## 4. Foundation C — Shared Operator Approximation & First Resolvent Identity

- **Epistemic Status:** Established Mathematics (Dunford–Schwartz functional calculus; Saad 1992; Güttel 2013 rational Krylov survey) + Project-Specific Multi-Query Cost Proposition.
- **Statement (Theorem FC.1 — First Resolvent Identity, Hermitian Spectral Bound & Exact Invariant Subspaces):**
  1. *First Resolvent Identity:* Let $A \in \mathbb{C}^{n \times n}$ and let $\mu_1, \mu_2 \notin -\operatorname{spec}(A)$. Then:
     $$(A + \mu_1 I)^{-1} - (A + \mu_2 I)^{-1} = (\mu_2 - \mu_1)(A + \mu_1 I)^{-1}(A + \mu_2 I)^{-1}.$$
     *Proof:* Multiply on the left by $(A + \mu_1 I)$ and on the right by $(A + \mu_2 I)$: $(A + \mu_2 I) - (A + \mu_1 I) = (\mu_2 - \mu_1)I$, and commute since $(A+\mu_1 I)(A+\mu_2 I) = (A+\mu_2 I)(A+\mu_1 I)$.
  2. *Exact Shared Subspace under Finite Excited Support:* Suppose $V \in \mathbb{C}^{n \times m}$ has orthonormal columns ($V^\ast V = I_m$), $b \in \operatorname{ran}(V)$, and $\operatorname{ran}(V)$ is $A$-invariant ($A \operatorname{ran}(V) \subseteq \operatorname{ran}(V)$, e.g. $b$ excites $m \le n$ eigenvectors of $A$). Then $A V = V (V^\ast A V)$, so for **every** analytic/defined function $f_\theta$ on $\operatorname{spec}(V^\ast A V)$, the single shared basis $V$ is **exact**:
     $$V f_\theta(V^\ast A V) V^\ast b = f_\theta(A) b \qquad \forall \theta.$$
  3. *Hermitian Direct Scalar Approximation Bound:* If $A = A^\ast$ is Hermitian and $r(\lambda) = p(\lambda)/q(\lambda)$ is any rational (or polynomial) function finite on $\operatorname{spec}(A)$, unitary diagonalization $A = Q \Lambda Q^\ast$ immediately gives:
     $$\bigl\|(f(A) - r(A)) b\bigr\|_2 \le \max_{\lambda \in \operatorname{spec}(A)} |f(\lambda) - r(\lambda)|\,\|b\|_2.$$
     Furthermore, for rational Krylov $\mathcal{V}_m = q(A)^{-1}\mathcal{K}_m(A, b)$ with orthonormal basis $V$ and Hermitian $A$, Rayleigh–Ritz projection $V f(V^\ast A V) V^\ast b$ is exact whenever $f \in q^{-1}\mathcal{P}_{m-1}$, yielding near-best uniform rational error bounded by $2 \min_{r \in \mathcal{P}_{m-1}/q} \max_{\lambda \in [\lambda_{\min}, \lambda_{\max}]} |f(\lambda) - r(\lambda)|\,\|b\|_2$ when $V^\ast A V$ inherits spectrum in $[\lambda_{\min}, \lambda_{\max}]$ (Beckermann & Reichel 2009; Güttel 2013).
- **Counterexamples When Assumptions Are Removed:**
  - *Nonnormal Operators Violate the Eigenvalue Bound:* For nonnormal $A$ (e.g. Jordan/convection-diffusion $A = \Lambda + N$), $\|f(A) - r(A)\|_2$ is governed by pseudospectra / numerical range $W(A)$ (Crouzeix's theorem: $\|g(A)\|_2 \le (1+\sqrt{2})\sup_{z \in W(A)} |g(z)|$), NOT $\max_{\lambda \in \operatorname{spec}(A)} |g(\lambda)|$! Indeed, for $A = \begin{pmatrix} 1 & M \\ 0 & 1 \end{pmatrix}$ ($\operatorname{spec}(A) = \{1\}$) and $r(\lambda) \equiv f(1)$, $\max_{\lambda \in \operatorname{spec}(A)} |f(\lambda) - r(\lambda)| = 0$, yet $(f(A) - r(A))e_2 = M f^\prime(1) e_1$ is arbitrarily large as $M \to \infty$!
  - *Projected Rayleigh-Ritz vs Direct $r(A)b$:* For non-convex functions or indefinite $A$ where Ritz values of $V^\ast A V$ fall near a pole of $f$ outside $\operatorname{spec}(A)$, $V f(V^\ast A V) V^\ast b$ can blow up even if a direct rational interpolant on $\operatorname{spec}(A)$ is small.
- **Test Fixtures & Verification Status:** Exact $\mathbb{Q}$ first resolvent identity (`0` discrepancy), excited-support exactness, nonnormal Jordan counterexample, and matched shared-polynomial (`WMQK`) vs shared-rational (`WMRK`) cold-process deserialization in `llmopt/weightspace/hankel_realization.py`.

---

## 5. Foundation D — State Precision,Rigorous Error Propagation & Prediction Horizon

- **Epistemic Status:** Rigorous Finite-Step Inequality = Established Mathematics + **Lean 4 Machine-Checked Theorem** (`lean_hamiltonian_cert.py`); Linearized Precision–Horizon Formula = Conditional Heuristic Approximation.
- **Statement (Theorem FD.1 — Rigorous Nonuniform Finite-Step Error Propagation vs Conditional Lyapunov Heuristic):**
  1. *Rigorous Discrete Nonuniform Grönwall Bound (Machine-Checked in Lean 4):* Let true evolution satisfy $x_{k+1} = F_k(x_k)$ and approximate finite-precision/learned evolution satisfy $\hat{x}_{k+1} = \widetilde{F}_k(\hat{x}_k)$ with state error $e_k = \|\hat{x}_k - x_k\|$. Suppose along the tube containing $\{x_k, \hat{x}_k\}$, $\|F_k(\hat{x}_k) - F_k(x_k)\| \le L_k e_k$ ($L_k \ge 0$) and $\|\widetilde{F}_k(\hat{x}_k) - F_k(\hat{x}_k)\| \le \eta_k = \eta_{k,\text{law}} + \eta_{k,\text{arith}}$ ($\eta_k \ge 0$). Then $e_{k+1} \le L_k e_k + \eta_k$, and by induction for all horizons $K \ge 0$:
     $$e_K \le \left(\prod_{j=0}^{K-1} L_j\right) e_0 + \sum_{m=0}^{K-1} \left(\prod_{j=m+1}^{K-1} L_j\right) \eta_m.$$
     In particular, when $L_k \equiv L > 1$ and $\eta_k \equiv \eta$, $e_K \le L^K e_0 + \frac{L^K - 1}{L - 1}\eta$.
  2. *Conditional Exponential Precision–Horizon Exchange (Heuristic Model Only):* Under the **stipulated local assumption** that $\eta_k \ll e_0$ and perturbation growth obeys $\delta(T) \approx \delta_0 e^{\lambda T}$ with $\lambda > 0$ and $b$-bit state quantization $\delta_0 \approx 2^{-b}$, keeping $\delta(T) \le \varepsilon$ gives:
     $$T(\varepsilon, b) \approx \frac{\ln(\varepsilon / \delta_0)}{\lambda} \approx \frac{b \ln 2 + \ln\varepsilon}{\lambda}, \qquad b(\varepsilon, T) \approx \frac{\lambda T - \ln\varepsilon}{\ln 2}, \qquad \frac{\partial T}{\partial b} \approx \frac{\ln 2}{\lambda}.$$
- **Counterexamples Where the Conditional Heuristic Breaks:**
  1. *Model-Error Floor ($\eta_{\text{law}} \gg \delta_0$):* When a learned neural or approximate law has one-step defect $\eta_{\text{law}} = 10^{-3}$, increasing state/arithmetic precision from `float32` ($b=24$) to `mpmath` 100-digit ($b=332$) yields **zero** horizon gain beyond $T_{\max} \approx \frac{1}{\lambda}\ln\bigl(1 + \frac{(e^\lambda - 1)\varepsilon}{\eta_{\text{law}}}\bigr)$ because the second term in Theorem FD.1 dominates $e_0$!
  2. *Compact Attractor Saturation:* For tolerance $\varepsilon \ge \operatorname{diam}(\mathcal{A})$ (e.g. $\varepsilon > 1$ on logistic map $[0, 1]$), $\delta(T) \le 1 < \varepsilon$ for **all** $T \to \infty$, whereas the linearized formula predicts a finite horizon.
  3. *Non-Uniform Local Stretching / Intermittent Folding:* Near critical points ($x = 1/2$ on $4x(1-x)$ where $F^\prime(1/2) = 0$), local derivative $L_k \approx 0$ shrinks errors by orders of magnitude in a single step, causing large trajectory-dependent variance around the ergodic mean $\lambda = \ln 2$.
- **Test Fixtures & Verification Status:** Theorem FD.1 proved in Lean 4 (`lean_foundation_d_nonuniform_error_prop` in `llmopt/weightspace/lean_hamiltonian_cert.py`, `0` `sorry`); empirical precision sweep (`fp16`, `bf16`, `fp32`, `fp64`, `mpmath` `dps=100`) and all 3 breakdown counterexamples measured in `scripts/study_chaos_precision_horizon_and_koopman.py`.

---

## 6. Foundation E — Linear Mori–Zwanzig Projection & Resolvent Memory Kernel

- **Epistemic Status:** Established Mathematics (Mori 1965; Zwanzig 1973; Chorin, Hald & Kupferman, PNAS 97(7):2968–2973, 2000; Wang, Ripamonti & Hesthaven, J. Comput. Phys. 410:109402, 2020; Lin & Lu, J. Comput. Phys. 424:109864, 2021). *(Bibliographic Audit Note: `10.1016/j.jcp.2020.109398` is Wang & Qian 2020 on structural topology optimization, and `PMC5627381` is not an active Mori–Zwanzig record; neither is cited for Mori–Zwanzig.)*
- **Statement (Theorem FE.1 — Exact Block-Linear Elimination & Resolvent Kernel):**
  Consider the partitioned linear dynamical system on resolved state $x(t) \in \mathbb{R}^{n_x}$ and unresolved/bath state $z(t) \in \mathbb{R}^{n_z}$:
  $$\frac{dx}{dt} = A x(t) + B z(t), \qquad \frac{dz}{dt} = C x(t) + D z(t), \qquad (x(0), z(0)) = (x_0, z_0).$$
  1. *Exact Generalized Langevin / Integro-Differential Form:* Solving the second ODE via variation of constants yields $z(t) = e^{t D} z_0 + \int_0^t e^{(t-s)D} C x(s)\,ds$. Substituting into the first ODE gives for all $t \ge 0$:
     $$\frac{dx}{dt}(t) = \underbrace{A x(t)}_{\text{Markovian streaming}} + \underbrace{B e^{t D} z_0}_{\text{unobserved-init transient } F_{\text{orth}}(t)} + \underbrace{\int_0^t K(t - s) x(s)\,ds}_{\text{non-Markovian memory}}, \qquad K(\tau) := B e^{\tau D} C.$$
  2. *Laplace-Domain Resolvent Transfer Function:* Let $\alpha(D) := \max_{\lambda \in \operatorname{spec}(D)} \operatorname{Re}(\lambda)$ be the spectral abscissa of $D$. For every $s \in \mathbb{C}$ with $\operatorname{Re}(s) > \alpha(D)$, the Laplace transform $\widehat{K}(s) = \int_0^\infty e^{-s\tau} K(\tau)\,d\tau$ converges absolutely to the rational matrix resolvent:
     $$\widehat{K}(s) = B (s I - D)^{-1} C.$$
  3. *Exact State-vs-Memory Duality:* Approximating (or realizing) $\widehat{K}(s) \approx \sum_{j=1}^r R_j (s I + \mu_j I)^{-1}$ by an order-$r$ rational resolvent introduces $r$ auxiliary Markovian memory variables $m_j(t) = \int_0^t e^{-\mu_j(t-s)} C_j x(s)\,ds$ satisfying $\dot{m}_j = -\mu_j m_j + C_j x(t)$, **eliminating history storage $O(T)$ in favor of $O(r)$ auxiliary state coordinates** when $z_0 = 0$.
- **Counterexamples When Assumptions Are Removed:**
  - *Nonzero Unobserved Initial Condition $z_0 \ne 0$:* Even if $K(\tau)$ is known **exactly**, an observer seeing only $x(0) = x_0$ with unknown $z_0 \notin \ker(\mathcal{O}_{B,D})$ suffers persistent error from the forcing term $F_{\text{orth}}(t) = B e^{t D} z_0$ unless $D$ is strongly Hurwitz ($\alpha(D) \ll 0$, fast transient decay) or a warm-up observation window estimates $z_0$ via observability!
  - *Laplace Half-Plane Divergence:* For unstable bath $\alpha(D) > 0$ at $\operatorname{Re}(s) \le \alpha(D)$, $\int_0^\infty e^{-s\tau} B e^{\tau D} C\,d\tau$ diverges even though $(sI - D)^{-1}$ exists algebraically away from $\operatorname{spec}(D)$ (analytic continuation $\ne$ convergent improper integral).
- **Test Fixtures & Verification Status:** Verified analytically and numerically across fast-bath, slow-resonant-bath, sufficient-state ($B=0$ or $C=0, z_0=0$), and unknown-$z_0$ controls in `llmopt/weightspace/hankel_realization.py` and `scripts/study_rational_krylov_shared1_hankel_and_memory.py`.

---

## 7. Foundation F — Predictive Sufficiency & Belief-State Geometry

- **Epistemic Status:** Established Mathematics (Blackwell 1953; Jaeger 2000 Observable Operator Models; Shalizi & Crutchfield, J. Stat. Phys. 104:817–879, 2001; Denis, Gybels & Habrard, JMLR 17(14):1–32, 2016; Shai et al., NeurIPS 2024 `arXiv:2405.15943`).
- **Definitions:** For a discrete stochastic process $\{Y_t\}_{t \ge 1}$ over finite alphabet $\Sigma$, two observed histories $u, u^\prime \in \Sigma^\ast$ are **multi-step predictively equivalent** ($u \sim_{\infty} u^\prime$) iff $\mathbb{P}(Y_{t+1:t+L} = v \mid Y_{1:t} = u) = \mathbb{P}(Y_{t+1:t+L} = v \mid Y_{1:t^\prime} = u^\prime)$ for **all** finite future continuations $v \in \Sigma^L$ ($L \ge 1$). They are **one-step equivalent** ($u \sim_1 u^\prime$) iff equality holds for $L = 1$ ($v \in \Sigma$).
- **Statement (Proposition FF.1 — Five-State Separation, Bayesian Belief Filtering & Sequence Hankel Rank):**
  1. *Bayesian Row-Vector Belief Update:* For an HMM with $d$ hidden states, initial row distribution $\pi_0 \in \Delta^{d-1}$, and symbol-labeled substochastic transition matrices $\{T_a\}_{a \in \Sigma}$ ($\sum_{a \in \Sigma} T_a$ row-stochastic, $[T_a]_{i,j} = \mathbb{P}(Y_{t+1} = a, S_{t+1} = j \mid S_t = i)$), the observer's posterior belief row vector $b_t \in \Delta^{d-1}$ after prefix $u = a_1 \dots a_t$ updates deterministically via:
     $$\mathbb{P}(Y_{t+1} = a \mid b_t) = b_t T_a \mathbf{1}, \qquad b_{t+1} = \frac{b_t T_a}{b_t T_a \mathbf{1}} \quad (\text{whenever } b_t T_a \mathbf{1} > 0),$$
     and string probability factorizes linearly as $P(a_1 \dots a_L) = \pi_0 T_{a_1} T_{a_2} \cdots T_{a_L} \mathbf{1}$.
  2. *Sequence Hankel Matrix & Linear Realization Dimension:* Define the infinite prefix–suffix probability Hankel matrix $H \in \mathbb{R}^{\Sigma^\ast \times \Sigma^\ast}$ by $H_{u, v} = P(u v)$. Under the HMM/WFA factorization $H_{u, v} = (\pi_0 T_u)(T_v \mathbf{1})$, $\operatorname{rank}(H) = d_{\text{lin}} \le d$ equals the minimal weighted finite automaton (Observable Operator Model) dimension.
  3. *Strict Separation of Five Notions of State Complexity:*
     - **Physical hidden state count $d_{\text{phys}}$** (e.g. $4$ redundant states before lumping),
     - **Minimal linear WFA / Hankel rank $d_{\text{lin}} = \operatorname{rank}(H)$** (e.g. $3$ on Mess3),
     - **Reachable nonlinear belief-state cardinality $|\mathcal{B}| = |\Sigma^\ast / {\sim_\infty}|$** (can be **countably infinite** with fractional Hausdorff/box-counting dimension $d_{\text{box}} \in (1, 2)$ on the 2-simplex $\Delta^2$ even when $d_{\text{phys}} = d_{\text{lin}} = 3$, as in Mess3 Iterated Function Systems!),
     - **Internal neural residual dimension $d_{\text{model}}$** (e.g. $d = 24$ or $64$ embedding $\Delta^{d_{\text{lin}}-1}$ linearly up to affine gauge), and
     - **One-step predictive distribution $\mathbb{P}(Y_{t+1} \mid u) \in \Delta^{|\Sigma|-1}$** (which is **NOT** predictively sufficient for multi-step updating!).
- **Counterexamples When Assumptions Are Removed:**
  - *One-Step Sufficiency $\ne$ Multi-Step Sufficiency ($u \sim_1 u^\prime \not\Rightarrow u \sim_\infty u^\prime$):* Let hidden state $S=1$ emit $0/1$ equally ($1/2, 1/2$) then transition deterministically to constant-$0$ state $S=3$, while hidden state $S=2$ emits $0/1$ equally ($1/2, 1/2$) then transitions to constant-$1$ state $S=4$. Histories reaching $S=1$ vs $S=2$ have **identical** one-step distributions $(1/2, 1/2)$ ($u \sim_1 u^\prime$), yet completely disjoint two-step distributions ($P(00)=1/2$ vs $P(00)=0$)! Thus storing only next-token logits loses multi-step predictive sufficiency.
  - *Linear Probe $R^2$ $\ne$ Causal Mechanism:* A residual stream retaining window $y_{t-k:t}$ linearly decodes $b_t$ on low-entropy prefixes without executing the recursive rational update $b T_a / (b T_a \mathbf{1})$ when perturbed off-manifold.
- **Test Fixtures & Verification Status:** Verified across 6 controlled HMM/OOM processes (observable FSM, infinite-Markov Even Process, fractal-simplex Mess3 with analytical IFS contraction ratio vs multi-resolution box-covering + i.i.d. simplex negative control, lumpable 4->2 HMM, and the explicit 1-step-equal / 2-step-disjoint counterexample) in `llmopt/weightspace/belief_and_generators.py` and `scripts/study_belief_geometry_portfolio_learned1_and_mdl_frontier.py`.


---

## 8. Phase G Cost-Subcomponent Refinement & Foundations G–K (`2026-12-10`)

### 8.0 Non-Redundant Subcomponent Accounting inside $C_{\text{learn}}$ and $C_{\text{exec}}$

When evaluating search-guided discovery and adaptive runtime planners (`Phase G §§5–9`), $C_{\text{learn}}$ and $C_{\text{exec}}$ admit additive, non-overlapping sub-decompositions:

$$C_{\text{learn}} = C_{\text{feature}} + C_{\text{route/search}} + C_{\text{fit}}, \qquad C_{\text{exec}} = C_{\text{plan}} + C_{\text{retrieve}} + C_{\text{regen}} + C_{\text{eval}} + C_{\text{materialize}}.$$

- **Non-redundancy rule:** Every wall-clock microsecond and byte allocation is charged to **at most one** sub-term (e.g. cold subprocess basis reconstruction is reported in $C_{\text{regen}}$ separately from OS interpreter startup $C_{\text{spawn}}$, projection $C_{\text{eval}}$, and optional $\Omega(n)$ dense vector writeout $C_{\text{materialize}}$; unamortized shared runtime allowances $C_{\text{dep}}$ are reported alongside, never conflated with, standalone serialized container bytes $C_{\text{container}}$ or full OS/Python/BLAS binaries).

---

## 9. Foundation G — Nested Hilbert Predictive Projections

- **Epistemic Status:** Established Mathematics (Kolmogorov 1933 $L^2$ conditional expectation projection; Doob 1953) + Project-Specific Diagnostic Decomposition (`HILBERT-PREDICTIVE-PROJECTION-0`).
- **Definitions:** Let $(\Omega, \mathcal{A}, \mathbb{P})$ be a probability space, $Y \in L^2(\Omega, \mathcal{A}, \mathbb{P}; \mathbb{R}^p)$ a square-integrable target observable ($\mathbb{E}[\|Y\|_2^2] < \infty$), $\mathcal{F} \subseteq \mathcal{A}$ the $\sigma$-algebra generated by the **complete available observation interface**, and $\mathcal{G} \subseteq \mathcal{F}$ the sub-$\sigma$-algebra generated by a **retained / compressed predictive state** $S$. Let $L^2(\mathcal{G}) \subseteq L^2(\mathcal{F}) \subseteq L^2(\mathcal{A})$ denote the nested closed Hilbert subspaces under inner product $\langle U, V \rangle := \mathbb{E}[U^\top V]$, and define the $L^2$-orthogonal projections:
  $$m_{\mathcal{F}} := \mathbb{E}[Y \mid \mathcal{F}] \in L^2(\mathcal{F}), \qquad m_{\mathcal{G}} := \mathbb{E}[Y \mid \mathcal{G}] \in L^2(\mathcal{G}).$$
- **Statement (Theorem FG.1 — Three-Way Nested Hilbert Predictive Error Decomposition):**
  For **every** $\mathcal{G}$-measurable square-integrable predictor $g \in L^2(\mathcal{G})$:
  $$\mathbb{E}\bigl[\|Y - g\|_2^2\bigr] = \underbrace{\mathbb{E}\bigl[\|Y - m_{\mathcal{F}}\|_2^2\bigr]}_{\text{(1) Unavailable information}} + \underbrace{\mathbb{E}\bigl[\|m_{\mathcal{F}} - m_{\mathcal{G}}\|_2^2\bigr]}_{\text{(2) Discarded state/history info}} + \underbrace{\mathbb{E}\bigl[\|m_{\mathcal{G}} - g\|_2^2\bigr]}_{\text{(3) Imperfect predictor approximation}}.$$
  *Proof:* Write $Y - g = (Y - m_{\mathcal{F}}) + (m_{\mathcal{F}} - m_{\mathcal{G}}) + (m_{\mathcal{G}} - g)$.
  1. Since $m_{\mathcal{F}} = \mathbb{E}[Y \mid \mathcal{F}]$ is the orthogonal projection of $Y$ onto the closed subspace $L^2(\mathcal{F})$, $Y - m_{\mathcal{F}} \perp Z$ for every $Z \in L^2(\mathcal{F})$. Because $\mathcal{G} \subseteq \mathcal{F}$, both $m_{\mathcal{F}} - m_{\mathcal{G}} \in L^2(\mathcal{F})$ and $m_{\mathcal{G}} - g \in L^2(\mathcal{G}) \subseteq L^2(\mathcal{F})$, so $\mathbb{E}[(Y - m_{\mathcal{F}})^\top (m_{\mathcal{F}} - g)] = 0$.
  2. By the tower property for $\mathcal{G} \subseteq \mathcal{F}$, $\mathbb{E}[m_{\mathcal{F}} \mid \mathcal{G}] = \mathbb{E}[\mathbb{E}[Y \mid \mathcal{F}] \mid \mathcal{G}] = \mathbb{E}[Y \mid \mathcal{G}] = m_{\mathcal{G}}$, so $m_{\mathcal{G}}$ is the orthogonal projection of $m_{\mathcal{F}}$ onto $L^2(\mathcal{G})$. Since $m_{\mathcal{G}} - g \in L^2(\mathcal{G})$, $(m_{\mathcal{F}} - m_{\mathcal{G}}) \perp (m_{\mathcal{G}} - g)$, i.e. $\mathbb{E}[(m_{\mathcal{F}} - m_{\mathcal{G}})^\top (m_{\mathcal{G}} - g)] = 0$. All three cross terms vanish identically. $\square$
  - *Conditional Covariance Corollary:* $\mathbb{E}[(Y - m_{\mathcal{F}})(Y - m_{\mathcal{F}})^\top] = \mathbb{E}[\operatorname{Cov}(Y \mid \mathcal{F})]$; for linear observation maps $Y = C X_{t+L} + \xi$, directions maximizing $v^\top C \mathbb{E}[\operatorname{Cov}(X_{t+L} \mid \mathcal{F})] C^\top v$ isolate the dominant unresolved predictive uncertainty.
- **Assumptions & Domain:** Requires $\mathbb{E}[\|Y\|_2^2] < \infty$ and exact nesting $\mathcal{G} \subseteq \mathcal{F}$.
- **Counterexamples When Assumptions Are Removed:**
  - *Non-nested interfaces ($\mathcal{G} \not\subseteq \mathcal{F}$):* If $S$ depends on external noise or unshared side channels not in $\mathcal{F}$, $\mathbb{E}[(Y - m_{\mathcal{F}})^\top (m_{\mathcal{F}} - m_{\mathcal{G}})] \ne 0$ and the three terms no longer sum to $\mathbb{E}[\|Y - g\|_2^2]$.
  - *Finite-sample empirical probes $\ne$ exact $L^2(\mathbb{P})$ projections:* Ridge or neural regression $\hat{m}_N$ fitted on $N$ samples can exhibit non-zero sample cross-terms and overfitting ($\frac{1}{N}\sum \|y_i - \hat{m}_N\|^2 < \mathbb{E}[\|Y - m_{\mathcal{F}}\|_2^2]$ in-sample while OOD error exceeds it).
  - *Heavy-tailed targets ($\mathbb{E}[Y^2] = \infty$, e.g. Cauchy):* $L^2$ projection is undefined even when conditional medians exist.
- **Test Fixtures & Verification Status:** Exact Kalman-filter Linear-Gaussian SSMs, exact finite HMMs, and uncertain-IC dynamical ensembles verified with cross-term orthogonality checks in `llmopt/weightspace/hilbert_projection.py` and `scripts/study_hilbert_predictive_projection_and_rate_distortion.py`.

---

## 10. Foundation H — Predictive Information & Log-Loss Decomposition

- **Epistemic Status:** Established Mathematics (Shannon 1948; Cover & Thomas 2006; Tishby, Pereira & Bialek 1999).
- **Definitions:** Let $H$ be an observed history, $S = \phi(H)$ a deterministic (or Markov-kernel $S \perp Y \mid H$) compressed state, and $Y \in \mathcal{Y}$ a discrete future observable (single token $Y_{t+1}$ or multi-step block $Y_{t+1:t+L} \in \Sigma^L$) with finite entropy $H(Y) < \infty$. Let $q(\cdot \mid S)$ be any normalized probabilistic predictor ($\sum_{y \in \mathcal{Y}} q(y \mid s) = 1$, $q(y \mid s) \ge 0$).
- **Statement (Theorem FH.1 — Three-Way Predictive Log-Loss & Conditional Mutual Information Identity):**
  1. *Predictive Information Loss from Compression:* Since $S = \phi(H)$ is $H$-measurable, $H(Y \mid H, S) = H(Y \mid H)$, whence:
     $$H(Y \mid S) - H(Y \mid H) = H(Y \mid S) - H(Y \mid H, S) = I(Y; H \mid S) \ge 0,$$
     with $I(Y; H \mid S) = 0$ iff $S$ is a **sufficient statistic** of $H$ for predicting $Y$ ($P(Y \mid H) = P(Y \mid S)$ $\mathbb{P}$-a.s.).
  2. *Exact Three-Term Cross-Entropy Decomposition:* If $P(Y = y \mid S = s) > 0 \implies q(y \mid s) > 0$ ($P(\cdot \mid s) \ll q(\cdot \mid s)$ for $\mathbb{P}_S$-a.e. $s$), then:
     $$\mathbb{E}_{H, Y}\bigl[-\log_2 q(Y \mid S)\bigr] = \underbrace{H(Y \mid H)}_{\text{(1) Irreducible aleatoric entropy}} + \underbrace{I(Y; H \mid S)}_{\text{(2) Compressed-away predictive info}} + \underbrace{\mathbb{E}_S\bigl[\operatorname{KL}\bigl(P(Y \mid S) \,\|\, q(Y \mid S)\bigr)\bigr]}_{\text{(3) Predictor distributional mismatch}}.$$
     *Support-Mismatch Clause:* Whenever $\exists (s, y)$ with $\mathbb{P}(S = s, Y = y) > 0$ and $q(y \mid s) = 0$, both $\mathbb{E}[-\log_2 q(Y \mid S)] = +\infty$ and $\mathbb{E}_S[\operatorname{KL}(P(Y \mid S) \| q(Y \mid S))] = +\infty$, so equality holds in $[0, +\infty]$.
- **Relationship & Non-Equivalence to Foundation G:** Foundations G ($L^2$ Brier/MSE) and H (logarithmic scoring) are **both** proper scoring rules inducing 3-way `(unavailable, compression, approximation)` decompositions, **but they are NOT equivalent**: a zero-probability support miss $q(y^\star \mid s) = 0$ on a rare event $\mathbb{P}(y^\star) = 10^{-4}$ incurs bounded $L^2$ penalty $\le 2 \times 10^{-4}$ while incurring **infinite** log-loss ($+\infty$ bits), and optimal quantized state partitions under MSE vs KL generally differ.
- **Test Fixtures & Verification Status:** Verified to machine precision (`< 1e-14` identity residual) across 1-step and multi-step $Y_{t+1:t+L}$ horizons, support-mismatch controls, and predictive rate-distortion $\min I(H; S)$ s.t. $I(Y; H \mid S) \le \varepsilon$ on controlled HMMs in `llmopt/weightspace/hilbert_projection.py`.

---

## 11. Foundation I — Representability, Computability, Conditioning & Discoverability

- **Epistemic Status:** Established Mathematics (Turing 1936; Rice 1953; Richardson 1968; Chaitin/Kolmogorov/Solomonoff 1964–65; Tarski 1951) + Project-Specific Nine-Property Separation.
- **Statement (Proposition FI.1 — Nine Distinct Axes & Restricted Decidable Subtheories):**
  For mathematical objects and computational graphs, nine properties are strictly distinct and pairwise non-implying:
  (1) *Mathematical existence* of $f$, (2) *Existence of a terminating algorithm*, (3) *Decidability of equivalence* $f \equiv g$, (4) *Description length* $C_{\text{repr}}$, (5) *Execution complexity* $C_{\text{exec}}$, (6) *Intrinsic problem conditioning* $\kappa_{\text{prob}}(f, x) = \frac{\|x\|\,\|Df(x)\|}{\|f(x)\|}$, (7) *Algorithmic numerical stability* (forward/backward error in precision $p$), (8) *Bounded-budget discoverability* under search $(S, B_{\max})$, and (9) *Formal verifiability* in a fixed axiom system.
  - *General Undecidability Fences:* For general Turing-complete programs, termination (Turing 1936), non-trivial semantic equivalence (Rice 1953), unrestricted Kolmogorov complexity $K(x)$ (incomputable), and elementary transcendental zero-equivalence with $|\cdot|$ (Richardson 1968) are undecidable.
  - *Tractable Restricted Decidable / Certifiable Subclasses Used in `llmopt` / `axiom`:*
    1. Multivariate polynomial identity over $\mathbb{Q}[x_1,\dots,x_d]$ (decidable by canonical expansion; randomized coRP via Schwartz–Zippel),
    2. Domain-guarded rational equivalence $p_1/q_1 \equiv p_2/q_2$ on $\{q_1 \ne 0 \land q_2 \ne 0\}$ (decidable via $p_1 q_2 - p_2 q_1 \equiv 0$ in $\mathbb{Q}[x]$ + interval non-vanishing proof),
    3. Deterministic finite automaton / minimal WFA equivalence over $\mathbb{Q}$ (decidable in polynomial time via Schützenberger–Tzeng Hankel rank minimization!),
    4. Bounded acyclic `MathIR` DAG evaluation (guaranteed termination in $O(|\text{instrs}|)$ ops),
    5. Certified compact-box inequality $|f(x) - g(x)| \le \varepsilon$ via outward interval Taylor models / Lean 4 rational bounds (semi-decidable / sound: `CERTIFIED_APPROX` when proved, `UNRESOLVED` when interval wrapping is too loose).
- **Epistemic Outcome Taxonomy:** Absence of discovery within search budget $B_{\max}$ is classified strictly as `BUDGET_EXHAUSTED` or `UNRESOLVED`, **never** as proof of non-existence (`PROVEN_IMPOSSIBLE` requires an algebraic/rank/divergence refutation witness such as `H_CERT_7` or short-Hankel rank bound).
- **Counterexamples:** Degree-11 GF(2) LFSR (`G4_LFSR_Deg11`) has a tiny `35 B` terminating generator with $O(1)$-per-bit execution, yet fails `256`-step brute tap search (`BUDGET_EXHAUSTED`) while succeeding in $O(N^2)$ under Berlekamp–Massey; expanded $(x - 1)^8$ and factored $(x - 1)^8$ are `EXACT_IDENTITY` over $\mathbb{Q}[x]$ yet diverge by $> 10^8$ ULPs near $x = 1$ in `float64`.

---

## 12. Foundation J — Mathematical Equivalence vs Finite-Precision Numerical Execution

- **Epistemic Status:** Established Numerical Analysis (Wilkinson 1963; Higham 2002 *Accuracy and Stability of Numerical Algorithms*; Herbie / Panchekha et al. PLDI 2015) + Project-Specific Seven-Contract Hierarchy.
- **Statement (Proposition FJ.1 — Non-Collapse of Real Equivalence into Floating-Point Equivalence):**
  Define seven distinct binary/unary relations on executable expressions $E_1, E_2$ over domain $D$:
  1. `EXACT_REAL_EQUIV`: $\forall x \in D \subseteq \mathbb{R}^d,\; \llbracket E_1 \rrbracket_{\mathbb{R}}(x) = \llbracket E_2 \rrbracket_{\mathbb{R}}(x)$,
  2. `CONDITIONAL_REAL_EQUIV(G)`: $\forall x \in D,\; G(x) \implies \llbracket E_1 \rrbracket_{\mathbb{R}}(x) = \llbracket E_2 \rrbracket_{\mathbb{R}}(x)$ (e.g. $G(x): x \ne 1$),
  3. `EXACT_RATIONAL_SEMANTICS`: pole-free agreement under exact $\mathbb{Q}$ evaluation (`Contract 2`),
  4. `BIT_EXACT_FLOAT(fmt)`: identical IEEE-754 bit patterns $\forall x \in D_{\text{fmt}}$ under format `fmt` $\in \{\text{bf16}, \text{fp16}, \text{fp32}, \text{fp64}\}$,
  5. `CERTIFIED_FORWARD_ERR(fmt, eps)`: proved uniform bound $|\llbracket E \rrbracket_{\text{fmt}}(x) - f(x)| \le \varepsilon$ on $D$,
  6. `BACKWARD_STABLE(fmt)`: $\forall x \in D_{\text{fmt}}, \exists \tilde{x}$ with $\|\tilde{x} - x\| / \|x\| = O(u_{\text{fmt}})$ such that $\llbracket E \rrbracket_{\text{fmt}}(x) = f(\tilde{x})$,
  7. `SAMPLE_NUMERICAL_AGREEMENT(X_N, tol)`: $\max_{x \in X_N} |\llbracket E_1 \rrbracket_{\text{fmt}}(x) - \llbracket E_2 \rrbracket_{\text{fmt}}(x)| \le \text{tol}$.
  - *Strict Hierarchy & Non-Merging Law:* `EXACT_REAL_EQUIV` **does NOT imply** `BIT_EXACT_FLOAT`, `CERTIFIED_FORWARD_ERR`, or `BACKWARD_STABLE`; `SAMPLE_NUMERICAL_AGREEMENT` **does NOT imply** any of (1)–(6). Therefore, an equality-saturation or transposition cache optimizing numerical execution **must never quotient or discard representations solely by `EXACT_REAL_EQUIV`**.
- **Canonical Counterexamples (Verified in `MATHEMATICAL-SEARCH-EVAL-0` & `REPRESENTATION-STABILITY-FRONTIER-0`):**
  1. *Catastrophic Subtractive Cancellation:* $E_1(x) = \sqrt{x + 1} - \sqrt{x}$ vs $E_2(x) = \frac{1}{\sqrt{x + 1} + \sqrt{x}}$ on $x \in [10^8, 10^{16}]$: `EXACT_REAL_EQUIV` holds on $[0, \infty)$ with **well-conditioned** underlying function ($\kappa_{\text{prob}}(x) = \frac{x}{2\sqrt{x(x+1)}} \approx \frac{1}{2}$!), yet in IEEE `float64` $E_1(10^{16}) = 0.0$ (`100%` relative forward error, algorithmically unstable!) while $E_2(10^{16}) = 5 \times 10^{-9}$ (`< 1` ULP error!).
  2. *Overflow / Underflow Asymmetry:* $\sqrt{x^2 + y^2}$ overflows `float64` at $x = 10^{200}$ (`inf`), whereas $|x|\sqrt{1 + (y/x)^2}$ (`hypot`) returns `1e200` accurately.
  3. *Composition DAG vs Expanded Polynomial:* Iterated logistic $F^{(6)}(x)$ ($18$ DAG ops) and its degree-$64$ expanded polynomial are `EXACT_REAL_EQUIV` over $\mathbb{Q}[x]$, yet at $x \in [0.1, 0.9]$ expanded `float64` Horner incurs $> 10^{29}$ error due to $2^{158}$-scale alternating coefficients while the DAG stays accurate to machine epsilon.

---

## 13. Foundation K — Resource-Dependent Execution Plans & Lower-Envelope Frontiers

- **Epistemic Status:** Established Algorithm-Selection & Amortization Theory (Rice 1976; Tarjan 1985) + Project-Specific Multi-Resource Lower-Envelope Proposition (`ADAPTIVE-OPERATOR-RUNTIME-0`).
- **Definitions:** Under task contract $\mathcal{T}$ with query workload $\mathcal{Q} = \{q_1, \dots, q_Q\}$ (or stochastic query count $Q \sim \Pi_Q$), let $\mathcal{P}_{\text{feas}}(\mathcal{T})$ denote the set of execution plans $p$ satisfying all correctness, precision, verification, and workspace constraints ($d_{\text{err}}(p) \le \varepsilon$, $C_{\text{workspace}}(p) \le W_{\max}$, $\text{tier}(p) \ge \text{tier}_{\text{req}}$). Suppose plan $p$ has one-time setup/construction cost $B_p \ge 0$ and per-query marginal execution cost $c_p > 0$ (or query-dependent $c_p(q_j)$).
- **Statement (Proposition FK.1 — Elementary Reuse Crossover, Nonuniform Generalization & Concave Lower Envelope):**
  1. *Two-Plan Reuse Threshold:* Between two feasible plans $p_d$ (direct, $B_d = 0, c_d > 0$) and $p_r$ (reduced/cached, $B_r = B > 0, c_r \ge 0$) both in $\mathcal{P}_{\text{feas}}(\mathcal{T})$, total execution cost $T_p(Q) = B_p + Q c_p$ satisfies $T_r(Q) < T_d(Q)$ iff $c_r < c_d$ and:
     $$Q > Q^\star := \frac{B}{c_d - c_r}.$$
     Under uncertain reuse $Q \sim \Pi_Q$ (prior to observing $Q$) and risk-neutral expected cost, $\mathbb{E}[T_r(Q)] < \mathbb{E}[T_d(Q)] \iff \mathbb{E}[Q] > Q^\star$; under cache-miss probability $\alpha \in [0, 1]$ requiring rebuild $B$, effective marginal cost becomes $c_r + \alpha B$, so $p_r$ can win only if $c_r + \alpha B < c_d$.
  2. *Piecewise-Linear Concave Lower Envelope:* Over any finite portfolio $\mathcal{P}_{\text{feas}}(\mathcal{T})$, the optimal cumulative cost $T^\star(Q) := \min_{p \in \mathcal{P}_{\text{feas}}(\mathcal{T})} (B_p + Q c_p)$ is a **concave, piecewise-linear, non-decreasing** function of $Q \ge 0$ whose active plans are ordered by strictly increasing setup cost $B_{p_1} < B_{p_2} < \dots < B_{p_k}$ and strictly decreasing marginal cost $c_{p_1} > c_{p_2} > \dots > c_{p_k}$ (dominated plans outside the lower convex hull of $(c_p, B_p)$ are never optimal at any $Q$).
  3. *Feasibility-First Fence:* If $p \notin \mathcal{P}_{\text{feas}}(\mathcal{T})$ (e.g. shared polynomial Krylov `WMQK` $m=10$ with $99.6\%$ error when $\varepsilon = 10^{-3}$, or cached dense basis exceeding $W_{\max}$), $T_p(Q) = +\infty$ regardless of how small $B_p + Q c_p$ is.
- **Counterexamples to Universal Curve Shapes:**
  - *Query-horizon drift across $Q$:* If increasing $Q$ simultaneously widens the physical parameter domain (e.g. $t_{\max}(Q)$ growing from $10^{-3}$ to $0.25$), required basis rank $m(Q, \varepsilon)$ grows with $Q$, making $B_p(Q)$ non-constant and violating linear $B + Q c_r$ scaling (explaining Phase F's `WMQK` $m=96$ error jump at $Q = 128$).
  - *Non-J-shaped monotone dominance:* When $B_r < c_d - c_r$ (e.g. fast $O(n)$ algebraic rewrite or $Q^\star < 1$), reduced/rewritten execution dominates already at $Q = 1$ with zero initial deficit.

---

## 14. Foundation L — Asymptotic Hamiltonian Momentum Scaling, Liouville Integrability & Separatrix Geometry

- **Epistemic Status:** Established Classical & Celestial Mechanics (Arnold 1989 *Mathematical Methods of Classical Mechanics*; Mandelshtam / Rafat et al. `arXiv:2104.13211` on the gravity-free double pendulum) + Project-Specific Separatrix vs Kinematic Ray Theorem (`PENDULUM-ASYMPTOTIC-MOMENTUM-0`, Lean-verified in `DP_CERT_1`..`DP_CERT_5`).
- **Definitions:** For the ideal normalized ($m_1 = m_2 = L_1 = L_2 = 1$) planar double pendulum in absolute angles $q = (q_1, q_2) \in \mathbb{T}^2$, let $\Delta := q_1 - q_2$, $c := \cos\Delta$, $s := \sin\Delta$, $D(\Delta) := 2 - c^2 \in [1, 2]$, mass matrix $M(\Delta) = \begin{pmatrix} 2 & c \\ c & 1 \end{pmatrix}$, canonical momenta $p = M(\Delta)\dot{q} \in \mathbb{R}^2$ (strictly distinct from angular velocities $\dot{q} = M(\Delta)^{-1} p$), kinetic Hamiltonian $H_0(\Delta, p) = \frac{p_1^2 - 2c p_1 p_2 + 2p_2^2}{2 D(\Delta)}$, and gravitational potential $V(q) = -g(2\cos q_1 + \cos q_2)$, so $H(q, p) = H_0(\Delta, p) + V(q)$.
- **Statement (Theorem FL.1 — High-Momentum Scaling, Zero-Gravity Reduction & Separatrix vs Stationary-Arm Rays):**
  1. *High-Momentum Rescaling & Finite-Rescaled-Time Convergence:* Under $p = R P$ ($R > 0$) and rescaled time $\tau = R t$, Hamilton's equations for $H(q, p)$ transform identically into Hamilton's equations in $(q, P; \tau)$ for
     $$H_R(q, P) := \frac{1}{R^2} H(q, R P) = H_0(\Delta, P) + \frac{1}{R^2} V(q).$$
     On any compact regular region $\mathcal{K} \subset \mathbb{T}^2 \times \mathbb{R}^2$ and fixed finite rescaled horizon $\tau \in [0, \mathcal{T}]$, Grönwall Lipschitz stability yields $\sup_{\tau \in [0, \mathcal{T}]} \|Z_R(\tau) - Z_\infty(\tau)\| = O(R^{-2})$. *Fence:* Over a fixed physical horizon $t \in [0, T_{\text{phys}}]$, $\tau = R T_{\text{phys}}$ grows linearly with $R$, so uniform $O(R^{-2})$ trajectory convergence does **not** extend across $t \to \infty$ or across Melnikov-split separatrices.
  2. *Zero-Gravity Liouville Integrability & Exact Relative-Coordinate Reduction:* At $g = 0$, $H_0(\Delta, p)$ is invariant under simultaneous rotation $(q_1, q_2) \mapsto (q_1 + \theta, q_2 + \theta)$, conserving total canonical angular momentum $J := p_1 + p_2$ ($\{H_0, J\} = \partial_{q_1} H_0 + \partial_{q_2} H_0 \equiv 0$, with $dH_0 \wedge dJ \ne 0$ off relative equilibria). Defining total moment of inertia $I(\Delta) := 3 + 2\cos\Delta \in [1, 5]$ and relative angular velocity $\dot{\Delta} = \dot{q}_1 - \dot{q}_2 = \frac{(1+c)p_1 - (2+c)p_2}{D(\Delta)}$, the exact polynomial identity
     $$H_0(\Delta, p) = \frac{D(\Delta)}{2 I(\Delta)}\dot{\Delta}^2 + \frac{J^2}{2 I(\Delta)}$$
     holds identically for all $(q, p) \in \mathbb{R}^4$, yielding the 1D quadrature $\frac{dt}{d\Delta} = \pm\sqrt{\frac{D(\Delta)}{2 E I(\Delta) - J^2}}$ (Liouville-integrable via elliptic/hyperelliptic integrals, not elementary closed-form trigonometric functions for generic $(E, J)$).
  3. *Gravity-Free Separatrix Rays vs Kinematic Zero-Velocity Lines:* For $J \ne 0$, the effective potential $U_{\text{eff}}(\Delta) = \frac{J^2}{2(3 + 2\cos\Delta)}$ attains its unstable maximum at $\Delta = \pi$ with $E_{\text{sep}} = \frac{J^2}{2}$. On any fixed initial-angle slice $\Delta_0$ ($c = \cos\Delta_0 > -1$), $H_0(\Delta_0, p) = \frac{1}{2}(p_1 + p_2)^2$ factors into **two exact linear rays through the origin** in $(p_1, p_2)$:
     $$(1 + c)p_1 - (2 + c)p_2 = \pm\sqrt{2(1 + c)(2 - c^2)}\,(p_1 + p_2)$$
     (at $\Delta_0 = 0$: $p_2 = 0$ and $p_2 = 4p_1$), which are algebraically distinct from the initial stationary-arm lines $\dot{q}_1(0) = 0 \iff p_1 = c p_2$ and $\dot{q}_2(0) = 0 \iff 2p_2 = c p_1$ (at $\Delta_0 = 0$: $p_1 = p_2$ and $p_2 = \frac{1}{2}p_1$) and from the turning-point-free counter-rotation line $J = p_1 + p_2 = 0$. Under $g > 0$, gravitational potential variation $|\Delta V| \le 6 g$ perturbs $E_0 - \frac{1}{2}J^2 = O(R^2\,\delta\phi)$ by $O(g)$, predicting **angular separatrix-layer width $\Delta\phi(R) = O(R^{-2})$ and transverse physical momentum thickness $w_\perp(R) = R\,\Delta\phi(R) = O(R^{-1})$**.

---

## 15. Foundation M — Symplectic Equivariance vs Time Reversal & Parity-Split Koopman/Krylov Sectors

- **Epistemic Status:** Established Geometric Mechanics & Equivariant Operator Theory (Marsden & Ratiu 1999; Mezić 2005) + Project-Specific Fixed-Slice Central-Symmetry Theorem (`HAMILTONIAN-SYMMETRY-QUOTIENT-0`, `SYMMETRY-KOOPMAN-KRYLOV-0`, Lean-verified in `DP_CERT_6`, `DP_CERT_7`).
- **Statement (Proposition FM.1 — Spatial Parity vs Time Reversal & Parity Sector Orthogonality):**
  1. *Forward Spatial Equivariance vs Time-Reversal Involution:* On $H(q, p) = H_0(q_1 - q_2, p) - g(2\cos q_1 + \cos q_2)$:
     - Spatial parity $\mathcal{P}(q, p) = (-q, -p)$ is **symplectic** ($D\mathcal{P}^\top \Omega D\mathcal{P} = \Omega$) and preserves $H$, so $F(-z) = -F(z)$ and the **forward-time** flow satisfies $\Phi_t(-z) = -\Phi_t(z)$ for all $t \in \mathbb{R}$.
     - Momentum reversal $\Theta(q, p) = (q, -p)$ is **anti-symplectic** ($D\Theta^\top \Omega D\Theta = -\Omega$) and preserves $H$, so $D\Theta\,F(z) = -F(\Theta z)$ and $\Theta \circ \Phi_t = \Phi_{-t} \circ \Theta$ (reversing time $t \mapsto -t$, **not** commuting with $\Phi_{+t}$).
  2. *Fixed-Angle Momentum-Slice Consequence:* On a fixed-angle slice $S_{q_0} = \{(q_0, p) : p \in \mathbb{R}^2\}$, central momentum inversion $p \mapsto -p$ coincides with $\mathcal{P}$ on $\mathbb{T}^2 \times \mathbb{R}^2$ **iff** $q_0 \equiv -q_0 \pmod{2\pi}$ ($q_0 \in \{0, \pi\}^2$), where every parity-even observable $O(-z) = O(z)$ satisfies $O(\Phi_t(q_0, -p)) = O(\Phi_t(q_0, p))$ identically (`2x` half-plane quotient simulation). When $q_0 \notin \{0, \pi\}^2$ with $\Delta_0 = 0$ ($q_1(0) = q_2(0) = \alpha$), $g = 0$ rotational invariance restores central $p \mapsto -p$ symmetry up to uniform shift, leaving an $O(g/R^2)$ central-inversion defect at finite $R$.
  3. *Parity-Split Koopman & Krylov Block-Diagonalization:* Let $(R g)(z) := g(-z)$ and $P_{\pm} := \frac{1}{2}(I \pm R)$. Then $P_+^2 = P_+$, $P_-^2 = P_-$, $P_+ P_- = P_- P_+ = 0$, $P_+ + P_- = I$; under $\Phi_t(-z) = -\Phi_t(z)$, $[K_t, R] = 0$ and $[K_t, P_{\pm}] = 0$; and under any $\mathcal{P}$-invariant measure $\mu(-A) = \mu(A)$, $L^2(\mu) = \mathcal{H}_+ \oplus_\perp \mathcal{H}_-$, decoupling $K_t = K_t^+ \oplus K_t^-$ into orthogonal invariant sectors (`2x` lower dense Gram/Krylov memory and `4x` per-sector solve reduction).

---

## 16. Foundation N — Holomorphic Flows, Complex-Step Variational Equivalence & Five-Class Singularity Taxonomy

- **Epistemic Status:** Established Complex ODE & Numerical Analysis (Coddington & Levinson 1955; Squire & Trapp 1998 *SIAM Rev.* complex-step differentiation; Bernstein 1912) + Project-Specific Complex-Pendulum Escape & Singularity Taxonomy (`COMPLEXIFIED-HAMILTONIAN-PHASESPACE-0`, `COMPLEX-LYAPUNOV-BRIDGE-0`, `COMPLEX-POLE-REPRESENTATION-0`, Lean-verified in `DP_CERT_8`..`DP_CERT_10`).
- **Statement (Theorem FN.1 — Schwarz Flow Reflection, Cancellation-Free Complex-Step Sensitivity & Singularity Classes):**
  1. *Conjugation Equivariance & Non-Implication of Boundedness from Complex Energy:* If $F : U_{\mathbb{C}} \to \mathbb{C}^n$ is holomorphic and real on $U_{\mathbb{C}} \cap \mathbb{R}^n$ ($F(\bar{z}) = \overline{F(z)}$), any unique solution $\Phi_t(z_0)$ on $[0, T]$ satisfies $\Phi_t(\overline{z_0}) = \overline{\Phi_t(z_0)}$. Conservation of complex energy $H_{\mathbb{C}}(z(t)) = H_{\mathbb{C}}(z_0) \in \mathbb{C}$ does **not** confine trajectories to compact sets because level sets in $\mathbb{C}^{2d}$ are non-compact: on the single pendulum $\ddot{q} = -(g/L)\sin q$, the imaginary slice $q = i y$ ($\ddot{y} = -(g/L)\sinh y$, $\frac{1}{2}\dot{y}^2 + \frac{g}{L}(\cosh y - 1) = E_{\text{im}}$) is **globally bounded** for all $v_0 \in \mathbb{R}$, whereas the inverted imaginary slice $q = \pi + i y$ ($\ddot{y} = +(g/L)\sinh y$) diverges to $\infty$ in **finite real time** $T_\star(v_0) = \int_0^\infty \frac{dy}{\sqrt{v_0^2 + (2g/L)(\cosh y - 1)}} < \infty$.
  2. *Exact Third-Order Complex-Step Variational Expansion:* For $x_0 \in U_{\mathbb{C}} \cap \mathbb{R}^n$, $v \in \mathbb{R}^n$, and fixed $t \in [0, T]$ where $\Phi_s(x_0) \in U_{\mathbb{C}}$, holomorphic power-series expansion in $i h$ ($h \in \mathbb{R} \setminus \{0\}$ sufficiently small) gives:
     $$\frac{\operatorname{Im}\Phi_t(x_0 + i h v)}{h} = D\Phi_t(x_0) v - \frac{h^2}{6}\,D^3\Phi_t(x_0)[v, v, v] + O(h^4),$$
     eliminating the $O(u_{\text{fmt}}/h)$ subtractive-cancellation floor of real finite differences. Imaginary threshold escape time $T_{\text{leave}}(h; \delta) := \inf\{t > 0 : \|\operatorname{Im}\Phi_t(x_0 + i h v)\| \ge \delta\}$ obeys $T_{\text{leave}}(h; \delta) \approx \frac{\ln(\delta/h)}{\lambda_{\text{dir}}}$ **only** when (a) $h \ll \delta$ stays within the linear tangent regime until threshold crossing and (b) directional tangent growth is exponential ($\|D\Phi_t v\| \asymp e^{\lambda_{\text{dir}} t}$); it measures finite-time directional amplification rather than $\lambda_\infty$ and breaks under bounded oscillation, polynomial shear ($\|D\Phi_t v\| \asymp c t \implies T_{\text{leave}} \propto \delta/h$), or pre-threshold complex-pole blowup.
  3. *Five Non-Interchangeable Singularity Classes:* (i) *Hamiltonian poles* ($D(\Delta) = 2 - \cos^2\Delta = 0 \iff \Delta = k\pi \pm i\ln(\sqrt{2}+1)$, $\operatorname{arcosh}\sqrt{2} \approx 0.8813735870$), (ii) *Vector-field poles* ($D(\Delta)^{-2}$ at the same $\Delta$-locus), (iii) *Movable complex-time solution singularities* $t_\star(z_0) \in \mathbb{C}$, (iv) *Fixed-horizon complex-IC flow singularities* $\{z_0 \in \mathbb{C}^n : t_\star(z_0) = T\}$, and (v) *Coordinate-chart singularities* (polar/branch-cut artifacts where the underlying flow remains smooth). On real intervals $\Delta \in [-L, L]$, proximity $\beta_\star / L$ of class-(i)/(ii) poles governs Bernstein-ellipse polynomial decay $\rho(L) = \frac{\beta_\star}{L} + \sqrt{1 + (\beta_\star/L)^2}$ vs rational Padé/barycentric pole capture.

---

## 17. Foundation O — Lie-Series Koopman Generators, Symplectic Return-Map Fractals & Joint Regime Execution

- **Epistemic Status:** Established Dynamical Systems & Geometric Integration Theory (Gröbner 1960 *Die Lie-Reihen*; Hairer, Lubich & Wanner 2006; Douady & Hubbard 1985; Tan Lei 1990; Grebogi, McDonald, Ott & Yorke 1983 *Phys. Lett. A* fractal basin uncertainty exponent) + Project-Specific Joint Regime-Precision-Horizon Routing (`LIE-SERIES-OPERATOR-REPRESENTATION-0`, `FRACTAL-RETURN-MAP-0`, `HAMILTONIAN-REGIME-ROUTER-0`).
- **Statement (Proposition FO.1 — Lie-Series Closure Fence, Holomorphic Renormalization vs Symplectic Uncertainty Exponents, & Joint Execution Selection):**
  1. *Lie-Series Generator & Closure Fence:* Along $\dot{z} = F(z) = \Omega\nabla H(z)$, the Koopman generator acts on analytic observables via $(L_F g)(z) = F(z)\cdot\nabla g(z) = \{g, H\}(z)$, with $g(\Phi_t(z)) = \sum_{k=0}^\infty \frac{t^k}{k!}(L_F^k g)(z)$ for $|t| < \tau_{\text{conv}}(z)$ (distance to nearest complex-time singularity of $t \mapsto g(\Phi_t(z))$). Finite-dimensional span closure $\dim\operatorname{span}\{L_F^k g\}_{k \ge 0} < \infty$ holds for linear Hamiltonians (quadratic $H$, degree-$m$ polynomial sectors invariant) **but fails generically** for nonlinear transcendental Hamiltonians due to combinatorial degree/term growth and finite $\tau_{\text{conv}}(z) < \infty$, confining single-origin truncated Lie–Taylor series to $|t| \ll \tau_{\text{conv}}(z)$ (where intermediate jet reuse amortizes multi-time/multi-observable queries).
  2. *Holomorphic Polynomial-Like Renormalization vs Real Symplectic Basin Fractals:* Self-similar baby-Mandelbrot copies and asymptotic parameter-to-Julia similarity arise from **1D complex-holomorphic conformal** polynomial-like renormalization ($f_c(z) = z^2 + c$, Douady–Hubbard / Tan Lei). By contrast, a constant-energy double-pendulum **Poincaré return map** on $\Sigma_E = \{q_1 = 0, p_1(q_2, p_2; E) > 0\}$ is a **real 2D area-preserving ($\det DP = 1$) non-conformal symplectic map**: its mixed KAM islands and homoclinic tangles generate fractal outcome-basin boundaries quantified by the uncertainty fraction $f(\varepsilon) = \mathbb{P}_{x}[\text{outcome}(x) \ne \text{outcome}(x + \varepsilon u)] \sim C\,\varepsilon^\alpha$ ($0 < \alpha < 1$, box codimension $\alpha$, $D_{\text{box}} = d - \alpha$, approaching $\alpha = 1$ on smooth integrable tori), without implying conformal Mandelbrot renormalization.
  3. *Joint `(Regime, Precision, Horizon)` Execution Feasibility:* For chaotic or near-separatrix Hamiltonian queries under contract $(T, \varepsilon_{\text{tol}}, \text{contract\_kind})$, required arithmetic bit-width $b \gtrsim \frac{T\,\hat{\lambda}_{\text{dir}}(z_0) + \ln(1/\varepsilon_{\text{tol}})}{\ln 2}$ couples execution-plan selection, step/order selection, and precision/abstention selection: when $T > T_{\max}(b_{\max}, \varepsilon_{\text{tol}})$, pointwise trajectory contracts are infeasible (`WABS`), whereas ergodic/distributional or invariant-observable contracts remain feasible.

