# Computational Correctness & Exactness Policy (`llmopt`)

This policy establishes the durable computational correctness, numerical exactness, formal equivalence, and measurement hygiene rules for `llmopt` (paired with `axiom`'s `docs/COMPUTATIONAL_CORRECTNESS_POLICY.md`).

---

## 1. Seven Distinct Guarantees (Never Conflated)

Every module, pre-registration (`docs/preregs/`), and `RESULTS.md` verdict MUST distinguish:

1. **Arithmetic Exactness:** Zero-rounding-error computation over $\mathbb{Z}$ (`int`, `int64` within verified headroom), $\mathbb{Q}$ (`fractions.Fraction`, `sympy.Rational`, `axiom` `rational`), $\mathbb{F}_p$, or exact integer bitstream coding (`llmopt/archive.py`).
2. **Deterministic Reproducibility:** Same inputs + string-keyed seeds (`random.Random(f"kind-{level}-{seed}")`, `zlib.crc32`, CPU-drawn initializations, `intmath.py`) yield identical trajectories. **Determinism is NOT accuracy**: early rounding in ill-conditioned normal equations (`EXACT-OPT-HILBERT-0`) is 100% bit-identical across runs while incurring `100%` relative solution error.
3. **Floating-Point Rounding Error:** Finite-mantissa representation error (`bf16` 7 bits, `fp16` 10 bits, `tf32` 10 bits, `fp32` 23 bits, `fp64` 52 bits), overflow (`inf`), underflow/FTZ (`qmetal.py` subnormal bands), catastrophic cancellation (`1 - tanh(x)^2` vs `sech(x)^2`, `1 - exp(x)` vs `-expm1(x)`), and non-associative parallel reductions.
4. **Mathematical Approximation Error:** Operator truncation or discretization error (Taylor/Maclaurin jets, finite Legendre mode cutoffs, finite optimization steps, piecewise-linear approximations), which remains nonzero even under exact rational arithmetic.
5. **Statistical Uncertainty:** Seed-to-seed birth variance ($\sigma_{\text{diff}} = \sqrt{2}\,\sigma$), finite-sample plug-in entropy bias (Miller-Madow / singleton-prefix collapse when $\bar{n} \approx 1.5$), right-censoring at search budgets (`nodes >= 200`), and look-elsewhere multiple-hypothesis testing when comparing empirical ratios against mathematical constants.
6. **Algorithmic Correctness:** Soundness of parsers (`_ast_safe_math`), loop termination, subprocess isolation (`os.fork` / `subprocess.Popen` + `SIGKILL`, **never `SIGALRM` on SymPy**), and absence of silent type-cast wraparound (`np.inf` or $\ge 2^{63}$ cast to `int64`, `uint32` bit-packing wrap).
7. **Formal Mathematical Verification:** Machine-checked proof over explicit types and hypotheses (`Lean 4` kernel in `scratch/leancheck`, exact rational linear/simplex certificates, or sound Boolean CNF `UNSAT`). **Multi-precision floating-point evaluation (`evalf(100)`, `mpmath.mpf`, `float64`) is NEVER labeled "formal exactness".**

---

## 2. Five Guarantee Classes Across `llmopt`

| Class | Definition & Required Verification | Representative `llmopt` Paths |
| :--- | :--- | :--- |
| **`Exact`** | Exact integer, rational, symbolic polynomial, or bijective integer entropy coding with explicit overflow guards. | `llmopt/archive.py`, `llmopt/lab/metrics.py` (`Fraction` fence), `llmopt/lab/prereg.py`, `llmopt/equivalence_formal.py` (rational linear / ReLU exact LP / Boolean SAT), `llmopt/intmath.py` (within `int64` bounds) |
| **`Formally Bounded`** | Certified outward-rounded interval arithmetic (`mpmath.iv`), symbolic confirmation (`sp.simplify == 0` / `axiom_sym.equivalent`), or explicit IEEE ULP/relative bounds with fail-closed `NaN`/`Inf` refusal. | `llmopt/lab/verify.py` (symbolic accept), `llmopt/search/axiom_slots.py` (`mpmath.iv` enclosure), `llmopt/lab/qmetal.py`, `llmopt/eval/equivalence.py`, `llmopt/eval/stats.py` (`spearman_midrank`, `roc_auc_tie_aware`) |
| **`Empirically Validated Approximation`** | Floating-point inference, quantized forward passes, or bootstrap estimators validated against an exact/fp64 oracle on held-out batteries within pre-registered fences. | `llmopt/lab/gate.py`, `llmopt/lab/qscore.py`, `llmopt/weightspace/circuits.py` |
| **`Heuristic`** | Learned difficulty estimators, search proposals, and roofline models. Must never be treated as ground-truth labels without oracle verification. | `llmopt/search/rules.py` (pre-verifier), `scripts/train_magic_estimator.py`, `llmopt/quantize/meter.py` |
| **`Unresolved` / `UNDECIDED`** | Mandatory return state whenever numerical conditioning, interval zero-straddling, branch cuts, solver limits, or fence bands prevent a sound `True`/`False` (`SAT`/`UNSAT`, `EQUIVALENT`/`NOT_EQUIVALENT`, `FIRE`/`NO-FIRE`) verdict. | `metrics.adjudicate -> "UNRESOLVED"`, `axiom_slots -> "UNDECIDED"`, `equivalence_formal -> "UNKNOWN"` |

---

## 3. Five Notions of Equivalence (Never Interchanged)

1. **Parameter Identity:** $W^{(1)} = W^{(2)}$ coordinate-for-coordinate.
2. **Functional Equivalence (over $\mathbb{Q}$ or $\mathbb{R}$):** $\forall x \in \mathcal{D},\ f_{W^{(1)}}(x) = f_{W^{(2)}}(x)$ in exact real/rational arithmetic (e.g., $G \in GL_H(\mathbb{Q})$ on linear nets, $(\mathbb{Z}_2^H \rtimes S_H)^2$ on odd `tanh` nets, positive monomial rescaling or degenerate unit splitting on ReLU nets).
3. **Numerical Equivalence:** $\forall x \in \mathcal{D}_{\text{adm}},\ \| \tilde{f}_1(x) - \tilde{f}_2(x) \| \le \varepsilon_{\text{abs}} + \varepsilon_{\text{rel}} \| \tilde{f}_1(x) \|$ under a declared IEEE-754 evaluation contract (with non-finite outputs explicitly refused).
4. **Bitwise Equivalence:** Identical output bit-patterns (`uint16`/`uint32`/`int64`/token IDs) across implementations (`assert_tokens_equal`, `intbirth_native` parity, `MARC` byte-exact round-trip).
5. **Observational Equivalence:** Agreement on a finite sample $\{x_1, \dots, x_N\}$. **Observational agreement on random points can refute equivalence (via one verified counterexample $x^\star$), can upper-bound polynomial non-identity error via Schwartz-Zippel over exact fields, and can NEVER by itself prove global functional equivalence of general nonlinear functions.**

---

## 4. Standing Implementation Rules

1. **Fail-Closed `NaN` / `Inf` & Integer-Cast Hygiene:**
   - Tolerance comparators (`assert_logits_close`), rank/AUC statistics (`spearman_midrank`, `roc_auc_tie_aware`), and pre-reg adjudicators (`metrics.py`) MUST reject `NaN` and `Inf` explicitly (`inf <= inf` in `abs(ref - opt) <= atol + rtol * abs(ref)` is a forbidden IEEE-754 trap).
   - Exact integer boundaries (`intbirth_native._as_i64`, `intmath.IntAdamW`, `quantize/pack.py`) MUST verify `isfinite` and exact `[INT64_MIN, INT64_MAX]` / `uint64` bit-width bounds before casting or shifting; never rely on platform-dependent float-to-int overflow behavior.
2. **Certified Intervals (`mpmath.iv`) & Exact Rational Points for Transcendental Spot-Checks:**
   - Never feed binary64 `sp.Float("0.7183")` literals into multi-digit `evalf(30)` (the 53-bit rounding error enters before high-precision evaluation). Always substitute exact `sp.Rational(p, q)` points chosen strictly inside principal analyticity domains (e.g., $|k x| < 1$ for `asin(k*x)` / `sqrt(1 - k^2 x^2)`).
   - Any numerical disproof (`NOT_EQUIVALENT`) of a transcendental expression MUST evaluate outward-rounded interval enclosures (`mpmath.iv`) and verify `0 not in delta_interval`; if the enclosure contains `0`, encounters a branch cut/pole, or fails to evaluate finitely, return `UNDECIDED`.
3. **Subprocess Timeboxing & Process-Independent Hashing:**
   - Every SymPy evaluation on model-generated or L4+ expressions MUST run in a `fork`/`Popen` child with `SIGKILL` wall + RSS caps (`lab/oracle.py`, `lab/verify.py`), never `SIGALRM`.
   - Never use Python's `PYTHONHASHSEED`-randomized `hash(str)` for deterministic edge sampling or split assignment; use `zlib.crc32` or `hashlib.sha256` on UTF-8 bytes and string-seeded `random.Random`.
4. **Exact Symbolic Replay on Search Paths:**
   - Any symbolic search engine (`derivation.beam_search`) using fast numerical zero-screens during expansion MUST run `replay_verify(..., exact=True)` on the winning derivation before returning `solved=True`, regardless of whether `verify_p < 1.0` or `verify_p == 1.0`.
5. **Information-Theoretic & Archive Accounting:**
   - Always report whether an entropy figure is discrete marginal $H(X)$, conditional $H(X_t \mid X_{<t})$, continuous differential $h(X)$ (which is scale-dependent and unbounded below), or operational serialized archive rate (`total_archive_bytes * 8 / raw_bytes`, charging 100% of headers, dictionaries, schemas, and indexes). Explicitly note downward plug-in bias whenever mean samples per context $\bar{n} < 20$.
