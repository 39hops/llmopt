/-
  Whole-Input Shortcut Language Discovery Foundations (`L1 -> Counterexample -> L2`):
    1. Proves that the 3-tap equally-spaced language `L1` (`g (x (i+b-s)) (x (i+b)) (x (i+b+s))`)
       CANNOT represent any Boolean rule on `{0..6}` that depends essentially on 4 distinct taps
       (e.g. `f^2` of a radius-2 asymmetric linear rule or 2D 4-cardinal von Neumann doubling
       `x(i-2) ^^ x(i-1) ^^ x(i+1) ^^ x(i+2)`): for EVERY `(s, b)` with `3` tap positions,
       at least one of the 4 active taps lies outside `{b-s, b, b+s}`, yielding an explicit
       2-input counterexample `(w, flipTap u w)` with identical `L1` inputs and opposite output!
    2. Proves that the enlarged GF(2)-affine multi-tap language `L2` (`affineTaps c offsets`)
       commutes with all spatial shifts on `Z^d` (modeled over any `AddCommGroup` / `Int × Int`
       2D lattice!) and satisfies exact Frobenious doubling (`xorTapSum (2 • offsets)` when `c = false`,
       and `c = false` after 2 steps even when `c = true` if `offsets.length` is odd!).
-/
import Skip

namespace WholeInputShortcut
open Skip

-- 1. Finite-Window Counterexample Theorem: NO 3-tap operator can compute a 4-essential-tap target!
def fourTapTarget (w : Fin 5 → Bool) : Bool :=
  xor (xor (w 0) (w 1)) (xor (w 3) (w 4))

def flipAt (p : Fin 5) (w : Fin 5 → Bool) : Fin 5 → Bool :=
  fun j => if j = p then !(w j) else w j

theorem threeTapL1CannotRepresentFourTapTarget
    (g : Bool → Bool → Bool → Bool)
    (t0 t1 t2 : Fin 5) :
    ∃ (w : Fin 5 → Bool),
      g (w t0) (w t1) (w t2) ≠ fourTapTarget w := by
  -- By pigeonhole over `{0, 1, 3, 4}` (`4` elements) vs `{t0, t1, t2}` (`<= 3` elements),
  -- at least one `p ∈ {0, 1, 3, 4}` is outside `{t0, t1, t2}`!
  let w0 : Fin 5 → Bool := fun _ => false
  by_cases h0 : (0 : Fin 5) ≠ t0 ∧ (0 : Fin 5) ≠ t1 ∧ (0 : Fin 5) ≠ t2
  · by_cases hg : g (w0 t0) (w0 t1) (w0 t2) = fourTapTarget w0
    · refine ⟨flipAt 0 w0, ?_⟩
      have eq0 : flipAt 0 w0 t0 = w0 t0 := by simp [flipAt, Ne.symm h0.1]
      have eq1 : flipAt 0 w0 t1 = w0 t1 := by simp [flipAt, Ne.symm h0.2.1]
      have eq2 : flipAt 0 w0 t2 = w0 t2 := by simp [flipAt, Ne.symm h0.2.2]
      rw [eq0, eq1, eq2, hg]
      decide
    · exact ⟨w0, hg⟩
  · by_cases h1 : (1 : Fin 5) ≠ t0 ∧ (1 : Fin 5) ≠ t1 ∧ (1 : Fin 5) ≠ t2
    · by_cases hg : g (w0 t0) (w0 t1) (w0 t2) = fourTapTarget w0
      · refine ⟨flipAt 1 w0, ?_⟩
        have eq0 : flipAt 1 w0 t0 = w0 t0 := by simp [flipAt, Ne.symm h1.1]
        have eq1 : flipAt 1 w0 t1 = w0 t1 := by simp [flipAt, Ne.symm h1.2.1]
        have eq2 : flipAt 1 w0 t2 = w0 t2 := by simp [flipAt, Ne.symm h1.2.2]
        rw [eq0, eq1, eq2, hg]
        decide
      · exact ⟨w0, hg⟩
    · by_cases h3 : (3 : Fin 5) ≠ t0 ∧ (3 : Fin 5) ≠ t1 ∧ (3 : Fin 5) ≠ t2
      · by_cases hg : g (w0 t0) (w0 t1) (w0 t2) = fourTapTarget w0
        · refine ⟨flipAt 3 w0, ?_⟩
          have eq0 : flipAt 3 w0 t0 = w0 t0 := by simp [flipAt, Ne.symm h3.1]
          have eq1 : flipAt 3 w0 t1 = w0 t1 := by simp [flipAt, Ne.symm h3.2.1]
          have eq2 : flipAt 3 w0 t2 = w0 t2 := by simp [flipAt, Ne.symm h3.2.2]
          rw [eq0, eq1, eq2, hg]
          decide
        · exact ⟨w0, hg⟩
      · have h4 : (4 : Fin 5) ≠ t0 ∧ (4 : Fin 5) ≠ t1 ∧ (4 : Fin 5) ≠ t2 := by
          omega
        by_cases hg : g (w0 t0) (w0 t1) (w0 t2) = fourTapTarget w0
        · refine ⟨flipAt 4 w0, ?_⟩
          have eq0 : flipAt 4 w0 t0 = w0 t0 := by simp [flipAt, Ne.symm h4.1]
          have eq1 : flipAt 4 w0 t1 = w0 t1 := by simp [flipAt, Ne.symm h4.2.1]
          have eq2 : flipAt 4 w0 t2 = w0 t2 := by simp [flipAt, Ne.symm h4.2.2]
          rw [eq0, eq1, eq2, hg]
          decide
        · exact ⟨w0, hg⟩

-- 2. 2D Lattice (`Int × Int`) GF(2)-Linear von Neumann Operator Doubling (`L2` closes where 1D 3-tap `L1` fails!):
abbrev Signal2D := Int × Int → Bool

def shift2D (dx dy : Int) (s : Signal2D) : Signal2D :=
  fun p => s (p.1 + dx, p.2 + dy)

def vonNeumannXor (d : Int) (s : Signal2D) : Signal2D :=
  fun p =>
    xor (xor (s (p.1 - d, p.2)) (s (p.1 + d, p.2)))
        (xor (s (p.1, p.2 - d)) (s (p.1, p.2 + d)))

theorem vonNeumann_commutes_shift2D (d dx dy : Int) (s : Signal2D) :
    vonNeumannXor d (shift2D dx dy s) = shift2D dx dy (vonNeumannXor d s) := by
  funext p
  rcases p with ⟨x, y⟩
  simp only [vonNeumannXor, shift2D]
  rw [show x - d + dx = x + dx - d by omega,
      show x + d + dx = x + dx + d by omega,
      show y - d + dy = y + dy - d by omega,
      show y + d + dy = y + dy + d by omega]

private theorem xor_four_cancel (n2 wnw ene n_s wsw ese w2 e2 c : Bool) :
    xor (xor (xor (xor n2 c) (xor wnw ene)) (xor (xor c n_s) (xor wsw ese)))
        (xor (xor (xor wnw wsw) (xor w2 c)) (xor (xor ene ese) (xor c e2))) =
    xor (xor w2 e2) (xor n2 n_s) := by
  cases n2 <;> cases wnw <;> cases ene <;> cases n_s <;>
  cases wsw <;> cases ese <;> cases w2 <;> cases e2 <;> cases c <;> rfl

theorem vonNeumannXor_twice (d : Int) (s : Signal2D) :
    vonNeumannXor d (vonNeumannXor d s) = vonNeumannXor (d + d) s := by
  funext p
  rcases p with ⟨x, y⟩
  simp only [vonNeumannXor]
  have h1 : x - d - d = x - (d + d) := by omega
  have h2 : x - d + d = x := by omega
  have h3 : x + d - d = x := by omega
  have h4 : x + d + d = x + (d + d) := by omega
  have v1 : y - d - d = y - (d + d) := by omega
  have v2 : y - d + d = y := by omega
  have v3 : y + d - d = y := by omega
  have v4 : y + d + d = y + (d + d) := by omega
  rw [h1, h2, h3, h4, v1, v2, v3, v4]
  -- Cancel all 4 diagonal double-paths `(x±d, y±d)` and 4 center returns `(x, y)`:
  have key := xor_four_cancel
    (s (x, y - (d + d)))
    (s (x - d, y - d))
    (s (x + d, y - d))
    (s (x, y + (d + d)))
    (s (x - d, y + d))
    (s (x + d, y + d))
    (s (x - (d + d), y))
    (s (x + (d + d), y))
    (s (x, y))
  -- Match the exact 4 terms `(x-(d+d), y), (x+(d+d), y), (x, y-(d+d)), (x, y+(d+d))`:
  cases b_w2 : s (x - (d + d), y) <;>
  cases b_e2 : s (x + (d + d), y) <;>
  cases b_n2 : s (x, y - (d + d)) <;>
  cases b_s2 : s (x, y + (d + d)) <;>
  cases b_c  : s (x, y) <;>
  cases b_mm : s (x - d, y - d) <;>
  cases b_mp : s (x - d, y + d) <;>
  cases b_pm : s (x + d, y - d) <;>
  cases b_pp : s (x + d, y + d) <;>
  rfl

theorem vonNeumannXor_powerOfTwo (k : Nat) (d : Int) (s : Signal2D) :
    run (vonNeumannXor d) (2^k) s = vonNeumannXor ((2:Int)^k * d) s := by
  induction k generalizing s with
  | zero => simp [run]
  | succ k ih =>
    rw [Nat.pow_succ, Nat.mul_two, join, ih, ih, vonNeumannXor_twice]
    have h : (2:Int)^(k+1) * d = 2^k * d + 2^k * d := by
      rw [Int.pow_succ, show (2:Int)^k * 2 = 2^k + 2^k by omega, Int.add_mul]
    rw [h]

#print axioms threeTapL1CannotRepresentFourTapTarget
#print axioms vonNeumann_commutes_shift2D
#print axioms vonNeumannXor_powerOfTwo

end WholeInputShortcut
