import Mathlib.Tactic

/-!
# Phase AD2.11-Q: Formal Lean 4 Proofs of Positive Equivalence Identities and the `4 ∣ n` Adversarial Failure Theorem

Machine-checks both sides of `Carbon_AD211Q.md` Item 2:
1. **Positive Equivalence Identities (`certify.py`)**:
   - Equivalence of the two rank index formulas `(n * q + 3) / 4 - 1 = (n * q - 1) / 4` (`worlds.py` vs `learner.py`/`audit.py`).
   - Reversing ternary label order `[0, 1, 2] -> [2, 1, 0]` (`S' = 2n - S`) swaps floor and ceiling of the ternary mean.
   - Two-threshold pooling at cut points `[4, 8]` (`4S ≥ 4n` and `4S ≥ 8n`) is algebraically identical to floor of the ternary mean `S / n` for all `n > 0` and `0 ≤ S ≤ 2n`.
2. **Exact Number-Theoretic Explanation of All 12 Panel-2 Width-Four Failures (`195 -> 183`)**:
   - **9 `rank` failures**: Under reversed ternary order, `quantile(o, 1)` (ascending index `(n - 1) / 4`) and `quantile(o.reverse, 3)` (ascending index `n - 1 - (3n - 1) / 4`) coincide **if and only if `¬ (4 ∣ n)`**, and diverge by `1` rank step whenever `4 ∣ n` (`n = 4, 8, 12, ...`). Because Panel 2's test suite `[10, 17, 33, 65]` contained only widths `10 ≡ 2` and `17, 33, 65 ≡ 1 (mod 4)`, it was algebraically impossible for any test at `[10, 17, 33, 65]` to detect those 9 wrong forecasts.
   - **3 `threshold` failures**: For any odd cut `c` (`c % 2 = 1`, e.g. `c ∈ {1, 3, 5, 7}`) and any width `n` not divisible by `4` (`n % 4 ∈ {1, 3}` or `n % 4 = 2`), `4 * S ≠ c * n` holds on odd `n` (and for `c ∈ {1, 3, 5, 7}`, `4 ∣ c * n ↔ 4 ∣ n`), so weak inequality `4 * S ≥ c * n` and strict inequality `4 * S > c * n` (produced by reversed-order complement cuts) are **100% identical whenever `¬ (4 ∣ n)`** and separate **only when `4 ∣ n`** (`S = (c * n) / 4`).

Zero `sorry`, zero `axiom`.
-/

namespace PhaseAD211QQuantileIdentities

/-- `worlds.py` index `(m + 3) / 4 - 1` equals `learner.py` / `audit.py` index `(m - 1) / 4` for all `m ≥ 1`. -/
theorem rank_index_formula_equiv (m : ℤ) :
    (m + 3) / 4 - 1 = (m - 1) / 4 := by
  omega

/-- Reversing ternary values `v_i ↦ 2 - v_i` (`S' = 2n - S`) maps ceiling-average `((2n - S) + (n - 1)) / n`
    to flipped floor-average `2 - (S / n)` for all `n > 0`. -/
theorem reversed_ceil_mean_eq_flipped_floor_mean (n S : ℤ) (hn : 0 < n) :
    ((2 * n - S) + (n - 1)) / n = 2 - (S / n) := by
  have hmod0 : 0 ≤ S % n := Int.emod_nonneg S (by omega)
  have hmod1 : S % n < n := Int.emod_lt_of_pos S hn
  have hdef : S % n = S - n * (S / n) := Int.emod_def S n
  let q := S / n
  let r := S % n
  have hrew : (2 * n - S) + (n - 1) = (n - 1 - r) + n * (2 - q) := by
    change (2 * n - S) + (n - 1) = (n - 1 - S % n) + n * (2 - S / n)
    linarith [hdef]
  rw [hrew, Int.add_mul_ediv_left _ _ (by omega)]
  have hzero : (n - 1 - r) / n = 0 := by
    apply Int.ediv_eq_zero_of_lt
    · change 0 ≤ n - 1 - S % n; omega
    · change n - 1 - S % n < n; omega
  rw [hzero, zero_add]

/-- Positive Identity (`certify.py`): Two-threshold pooling at cuts `[4, 8]` equals `S / n` (floor of ternary mean)
    for all `n > 0` and `0 ≤ S ≤ 2n`. -/
theorem threshold_4_8_eq_floor_mean (n S : ℤ) (hn : 0 < n) (hS0 : 0 ≤ S) (hS2 : S ≤ 2 * n) :
    (if 4 * S ≥ 4 * n then (1 : ℤ) else 0) + (if 4 * S ≥ 8 * n then (1 : ℤ) else 0) = S / n := by
  by_cases h2 : S ≥ 2 * n
  · have hEq : S = 2 * n := by omega
    subst hEq
    have hdiv : (2 * n) / n = 2 := by
      have : (2 * n) / n = (n * 2) / n := by ring_nf
      rw [mul_comm 2 n, Int.mul_ediv_cancel_left 2 (by omega)]
    simp [hdiv]
    omega
  · by_cases h1 : S ≥ n
    · have hlt2 : S < 2 * n := by omega
      have hdiv1 : S / n = 1 := by
        have hrew : S = (S - n) + n * 1 := by ring
        rw [hrew, Int.add_mul_ediv_left _ _ (by omega)]
        have hz : (S - n) / n = 0 := Int.ediv_eq_zero_of_lt (by omega) (by omega)
        omega
      rw [hdiv1]
      split_ifs <;> omega
    · have hlt1 : S < n := by omega
      have hdiv0 : S / n = 0 := Int.ediv_eq_zero_of_lt hS0 hlt1
      rw [hdiv0]
      split_ifs <;> omega

/-- **Adversarial Quartile Failure Theorem (explaining all 9 downgraded `rank` forecasts in Panel 2)**:
    `quantile(o, 1)` (ascending index `(n - 1) / 4`) and `quantile(o.reverse, 3)`
    (ascending index `n - 1 - (3 * n - 1) / 4`) are equal **if and only if `¬ (4 ∣ n)`**! -/
theorem reversed_quartile_coincides_iff_not_dvd_four (n : ℤ) (_hn : 1 ≤ n) :
    (n - 1) / 4 = n - 1 - (3 * n - 1) / 4 ↔ ¬ ((4 : ℤ) ∣ n) := by
  rw [Int.dvd_iff_emod_eq_zero]
  let q := n / 4
  have hdecomp : n = 4 * q + n % 4 := by
    have hd := Int.emod_def n 4
    change n = 4 * (n / 4) + n % 4
    omega
  have hcases : n % 4 = 0 ∨ n % 4 = 1 ∨ n % 4 = 2 ∨ n % 4 = 3 := by omega
  rcases hcases with h0 | h1 | h2 | h3 <;> omega

/-- At every multiple of 4 (`n = 4 * k`, `k ≥ 1`), `quantile(o, 1)` and `quantile(o.reverse, 3)` differ by `1`. -/
theorem reversed_quartile_gap_at_mul_four (k : ℤ) (_hk : 1 ≤ k) :
    ((4 * k - 1) - (3 * (4 * k) - 1) / 4) - ((4 * k - 1) / 4) = 1 := by
  omega

/-- Explicitly check Panel 2's four test widths `[10, 17, 33, 65]`: none is divisible by 4, so the indices coincide on all four! -/
theorem panel2_test_widths_miss_quartile_reversal :
    ((10 - 1) / 4 = 10 - 1 - (3 * 10 - 1) / 4) ∧
    ((17 - 1) / 4 = 17 - 1 - (3 * 17 - 1) / 4) ∧
    ((33 - 1) / 4 = 33 - 1 - (3 * 33 - 1) / 4) ∧
    ((65 - 1) / 4 = 65 - 1 - (3 * 65 - 1) / 4) ∧
    ((4 - 1) / 4 ≠ 4 - 1 - (3 * 4 - 1) / 4) := by
  decide

/-- **Adversarial Odd-Cut Threshold Failure Theorem (explaining all 3 downgraded `threshold` forecasts in Panel 2)**:
    For any odd cut `c = 2 * m + 1`, `4 ∣ c * n ↔ 4 ∣ n`. Hence whenever `¬ (4 ∣ n)`, `4 * S = c * n` has no
    integer solution `S`, making weak threshold `4 * S ≥ c * n` and reversed complement strict threshold
    `4 * S > c * n` identical on all inputs of width `n`! -/
theorem odd_cut_tie_impossible_when_not_dvd_four (m n S : ℤ) (hndvd : ¬ ((4 : ℤ) ∣ n)) :
    (4 * S ≥ (2 * m + 1) * n) ↔ (4 * S > (2 * m + 1) * n) := by
  constructor
  · intro hge
    by_contra hnotgt
    have heq : 4 * S = (2 * m + 1) * n := by omega
    apply hndvd
    -- Direct Bezout identity: (2m + 1)^2 - 4(m^2 + m) = 1
    refine ⟨(2 * m + 1) * S - (m * m + m) * n, ?_⟩
    calc
      n = (2 * m + 1) * ((2 * m + 1) * n) - 4 * (m * m + m) * n := by ring
      _ = (2 * m + 1) * (4 * S) - 4 * (m * m + m) * n := by rw [← heq]
      _ = 4 * ((2 * m + 1) * S - (m * m + m) * n) := by ring
  · intro hgt
    omega

end PhaseAD211QQuantileIdentities
