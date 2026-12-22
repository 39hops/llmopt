import ModAddMinWidth
import PriorityWidth

/-!
# Bidirectional Equivalence Bridge, Priority-Argmax Audit, Ordered-Ring Extension, and Architectural Sharpness

This module imports **both** independent Lean 4 developments of the universal modular-addition
minimum-width theorem without modifying either frozen source file:
* **Carbon:** `ModAddMinWidth` (`ModAddMinWidth.ModAddNet`, `ZMod p` indexing, `Finset.univ` sum)
* **Astra:** `AB12_Universal`, `FiniteWidth`, `RealWidth`, `PriorityWidth` (`Fin p` indexing,
  `List.finRange` / recursive `Nat` sums, ordered-ring polymorphism, fixed-priority tie-breaking)

## Critical Specification-Equivalence Invariant
In Sections I–III and the predicate equivalences of Section IV, **neither final minimum-width
theorem is ever referenced**. Every equivalence (`IsStrictSolution ↔ RealWidth.wins ↔
FiniteWidth.Params.wins ↔ Universal.Model.CorrectAt`, and `IsPrioritySolution ↔
PriorityWidth.priorityWins`) is established constructively for **all** `p ≥ 1` and **all**
widths `d : ℕ` by translating network parameters in both directions, folding any shared hidden
bias into an operand table, and proving pointwise equality of every class score/logit.
-/

namespace ModAddWidthBridge

open scoped BigOperators
open ModAddMinWidth

/-! ## Section I: Explicit Additive Index Isomorphism (`Fin p ≃+ ZMod p` for `[NeZero p]`) -/

/-- Total map `Fin p → ZMod p`, definitionally the identity for `p = k + 1`. -/
def finToZMod : {p : ℕ} → Fin p → ZMod p
  | 0, x => Fin.elim0 x
  | _ + 1, x => x

/-- Total inverse map `ZMod p → Fin p` for `p ≠ 0`, definitionally the identity for `p = k + 1`. -/
def zmodToFin : {p : ℕ} → [NeZero p] → ZMod p → Fin p
  | 0, h, _ => False.elim (h.out rfl)
  | _ + 1, _, x => x

@[simp] theorem zmodToFin_finToZMod {p : ℕ} [NeZero p] (x : Fin p) :
    zmodToFin (finToZMod x) = x := by
  cases p with
  | zero => exact Fin.elim0 x
  | succ _ => rfl

@[simp] theorem finToZMod_zmodToFin {p : ℕ} [NeZero p] (x : ZMod p) :
    finToZMod (zmodToFin x) = x := by
  cases p with
  | zero => exact False.elim (NeZero.ne 0 rfl)
  | succ _ => rfl

theorem finToZMod_injective {p : ℕ} [NeZero p] :
    Function.Injective (finToZMod (p := p)) := by
  intro x y h
  have h' := congrArg zmodToFin h
  simpa using h'

theorem zmodToFin_injective {p : ℕ} [NeZero p] :
    Function.Injective (zmodToFin (p := p)) := by
  intro x y h
  have h' := congrArg finToZMod h
  simpa using h'

@[simp] theorem finToZMod_add {p : ℕ} (a b : Fin p) :
    finToZMod (a + b) = finToZMod a + finToZMod b := by
  cases p with
  | zero => exact Fin.elim0 a
  | succ _ => rfl

@[simp] theorem zmodToFin_add {p : ℕ} [NeZero p] (a b : ZMod p) :
    zmodToFin (a + b) = zmodToFin a + zmodToFin b := by
  cases p with
  | zero => exact False.elim (NeZero.ne 0 rfl)
  | succ _ => rfl

/-- Canonical `ℕ` representative of `ZMod p` (`Fin.val` for `p = k + 1`, `Int.natAbs` for `p = 0`). -/
def zmodVal : {p : ℕ} → ZMod p → ℕ
  | 0, x => x.natAbs
  | _ + 1, x => x.val

@[simp] theorem finToZMod_zmodVal {p : ℕ} (x : Fin p) :
    zmodVal (finToZMod x) = x.val := by
  cases p with
  | zero => exact Fin.elim0 x
  | succ _ => rfl

@[simp] theorem zmodToFin_val {p : ℕ} [NeZero p] (x : ZMod p) :
    (zmodToFin x).val = zmodVal x := by
  cases p with
  | zero => exact False.elim (NeZero.ne 0 rfl)
  | succ _ => rfl

/-! ## Section II: Finite-Sum and Hinge Conversions -/

lemma sum_univ_eq_list_finRange {M : Type*} [AddCommMonoid M] (d : ℕ) (f : Fin d → M) :
    (∑ i : Fin d, f i) = ((List.finRange d).map f).sum := by
  have huniv : (Finset.univ : Finset (Fin d)) = (List.finRange d).toFinset := by
    ext i
    simp
  rw [huniv, List.sum_toFinset f (List.nodup_finRange d)]

lemma list_foldl_add_eq {M : Type*} [AddCommMonoid M] (l : List (Fin d)) (f : Fin d → M) (x : M) :
    l.foldl (fun s i => s + f i) x = x + (l.map f).sum := by
  induction l generalizing x with
  | nil => simp
  | cons i l ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih, add_assoc]

lemma foldl_finRange_eq_sum_add {M : Type*} [AddCommMonoid M] (d : ℕ) (f : Fin d → M) (x : M) :
    (List.finRange d).foldl (fun s i => s + f i) x = (∑ i : Fin d, f i) + x := by
  rw [list_foldl_add_eq, ← sum_univ_eq_list_finRange, add_comm]

lemma max_zero_eq_carbon_relu {R : Type*} [Zero R] [LinearOrder R] (x : R) :
    max 0 x = ModAddMinWidth.relu x :=
  max_comm 0 x

lemma ite_nonneg_eq_carbon_relu {R : Type*} [Zero R] [LinearOrder R] (x : R) :
    (if 0 ≤ x then x else 0) = ModAddMinWidth.relu x := by
  unfold ModAddMinWidth.relu
  by_cases h : 0 ≤ x
  · rw [if_pos h, max_eq_left h]
  · rw [if_neg h, max_eq_right (le_of_not_ge h)]

lemma universal_relu_eq_carbon_relu {R : Type} [CommRing R] [LinearOrder R] (x : R) :
    Universal.relu x = ModAddMinWidth.relu x :=
  ite_nonneg_eq_carbon_relu x

/-! ## Section III: Bidirectional Network & Logit Equivalence Bridges (Zero Width Theorems Used) -/

/-! ### III.A: `ModAddMinWidth.ModAddNet ℝ p d` ↔ `RealWidth` (`score` and `wins`) -/

def carbonToRealU {p d : ℕ} (net : ModAddNet ℝ p d) : Fin p → Fin d → ℝ :=
  fun a i => net.U (finToZMod a) i

def carbonToRealV {p d : ℕ} (net : ModAddNet ℝ p d) : Fin p → Fin d → ℝ :=
  fun b i => net.V (finToZMod b) i

def carbonToRealW {p d : ℕ} (net : ModAddNet ℝ p d) : Fin p → Fin d → ℝ :=
  fun c i => net.w (finToZMod c) i

def carbonToRealβ {p d : ℕ} (net : ModAddNet ℝ p d) : Fin p → ℝ :=
  fun c => net.β (finToZMod c)

def realToCarbon {p d : ℕ} [NeZero p]
    (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) : ModAddNet ℝ p d where
  U a i := U (zmodToFin a) i
  V b i := V (zmodToFin b) i
  w c i := W (zmodToFin c) i
  β c := β (zmodToFin c)

@[simp] theorem realToCarbon_carbonToReal {p d : ℕ} [NeZero p] (net : ModAddNet ℝ p d) :
    realToCarbon (carbonToRealU net) (carbonToRealV net)
      (carbonToRealW net) (carbonToRealβ net) = net := by
  cases net
  simp [realToCarbon, carbonToRealU, carbonToRealV, carbonToRealW, carbonToRealβ]

theorem carbonToReal_score_eq {p d : ℕ} (net : ModAddNet ℝ p d) (a b c : Fin p) :
    RealWidth.score (carbonToRealU net) (carbonToRealV net)
      (carbonToRealW net) (carbonToRealβ net) a b c =
      net.score (finToZMod c) (finToZMod a) (finToZMod b) := by
  unfold RealWidth.score ModAddNet.score carbonToRealU carbonToRealV carbonToRealW carbonToRealβ
  simp only [max_zero_eq_carbon_relu]
  rw [← sum_univ_eq_list_finRange, add_comm]

theorem realToCarbon_score_eq {p d : ℕ} [NeZero p]
    (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) (c a b : ZMod p) :
    (realToCarbon U V W β).score c a b =
      RealWidth.score U V W β (zmodToFin a) (zmodToFin b) (zmodToFin c) := by
  unfold RealWidth.score ModAddNet.score realToCarbon
  simp only [max_zero_eq_carbon_relu]
  rw [sum_univ_eq_list_finRange, add_comm]

theorem carbonToReal_wins_iff {p d : ℕ} [NeZero p] (net : ModAddNet ℝ p d) :
    RealWidth.wins (carbonToRealU net) (carbonToRealV net)
      (carbonToRealW net) (carbonToRealβ net) ↔ net.IsStrictSolution := by
  constructor
  · intro h a b c hne
    have hne' : zmodToFin c ≠ zmodToFin a + zmodToFin b := by
      intro heq
      apply hne
      have h1 := congrArg finToZMod heq
      simpa [finToZMod_add] using h1
    have hwin := h (zmodToFin a) (zmodToFin b) (zmodToFin c) hne'
    rw [carbonToReal_score_eq, carbonToReal_score_eq] at hwin
    simpa [finToZMod_add] using hwin
  · intro h a b c hne
    have hne' : finToZMod c ≠ finToZMod a + finToZMod b := by
      intro heq
      apply hne
      apply finToZMod_injective
      simpa [finToZMod_add] using heq
    have hwin := h (finToZMod a) (finToZMod b) (finToZMod c) hne'
    rw [carbonToReal_score_eq, carbonToReal_score_eq, finToZMod_add]
    exact hwin

theorem realToCarbon_isStrictSolution_iff {p d : ℕ} [NeZero p]
    (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) :
    (realToCarbon U V W β).IsStrictSolution ↔ RealWidth.wins U V W β := by
  constructor
  · intro h a b c hne
    have hne' : finToZMod c ≠ finToZMod a + finToZMod b := by
      intro heq
      apply hne
      apply finToZMod_injective
      simpa [finToZMod_add] using heq
    have hwin := h (finToZMod a) (finToZMod b) (finToZMod c) hne'
    rw [realToCarbon_score_eq, realToCarbon_score_eq] at hwin
    simpa [← finToZMod_add] using hwin
  · intro h a b c hne
    have hne' : zmodToFin c ≠ zmodToFin a + zmodToFin b := by
      intro heq
      apply hne
      have h1 := congrArg finToZMod heq
      simpa [finToZMod_add] using h1
    have hwin := h (zmodToFin a) (zmodToFin b) (zmodToFin c) hne'
    rw [realToCarbon_score_eq, realToCarbon_score_eq, zmodToFin_add]
    exact hwin

/-- Specification equivalence over `ℝ` for ALL `p ≥ 1` and ALL widths `d : ℕ`
(proved purely via network translation and pointwise score equality, with zero use of
either minimum-width theorem). -/
theorem exists_carbon_strict_real_iff_exists_realWidth_wins (p d : ℕ) [NeZero p] :
    (∃ net : ModAddNet ℝ p d, net.IsStrictSolution) ↔
      (∃ (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ), RealWidth.wins U V W β) := by
  constructor
  · rintro ⟨net, hnet⟩
    exact ⟨carbonToRealU net, carbonToRealV net, carbonToRealW net, carbonToRealβ net,
      (carbonToReal_wins_iff net).mpr hnet⟩
  · rintro ⟨U, V, W, β, hwins⟩
    exact ⟨realToCarbon U V W β, (realToCarbon_isStrictSolution_iff U V W β).mpr hwins⟩

/-! ### III.B: `ModAddMinWidth.ModAddNet R p d` ↔ `FiniteWidth.Params p d R` Over Any Ordered Ring -/

def carbonToFiniteParams {R : Type} {p d : ℕ} (net : ModAddNet R p d) :
    FiniteWidth.Params p d R where
  U a i := net.U (finToZMod a) i
  V b i := net.V (finToZMod b) i
  W c i := net.w (finToZMod c) i
  β c := net.β (finToZMod c)

def finiteParamsToCarbon {R : Type} {p d : ℕ} [NeZero p] (P : FiniteWidth.Params p d R) :
    ModAddNet R p d where
  U a i := P.U (zmodToFin a) i
  V b i := P.V (zmodToFin b) i
  w c i := P.W (zmodToFin c) i
  β c := P.β (zmodToFin c)

@[simp] theorem finiteParamsToCarbon_carbonToFiniteParams {R : Type} {p d : ℕ} [NeZero p]
    (net : ModAddNet R p d) :
    finiteParamsToCarbon (carbonToFiniteParams net) = net := by
  cases net
  simp [finiteParamsToCarbon, carbonToFiniteParams]

@[simp] theorem carbonToFiniteParams_finiteParamsToCarbon {R : Type} {p d : ℕ} [NeZero p]
    (P : FiniteWidth.Params p d R) :
    carbonToFiniteParams (finiteParamsToCarbon P) = P := by
  cases P
  simp [finiteParamsToCarbon, carbonToFiniteParams]

theorem carbonToFiniteParams_score_eq {R : Type} [CommRing R] [LinearOrder R]
    {p d : ℕ} (net : ModAddNet R p d) (a b c : Fin p) :
    (carbonToFiniteParams net).score a b c =
      net.score (finToZMod c) (finToZMod a) (finToZMod b) := by
  unfold FiniteWidth.Params.score ModAddNet.score carbonToFiniteParams
  simp only [ite_nonneg_eq_carbon_relu]
  exact foldl_finRange_eq_sum_add d
    (fun i => net.w (finToZMod c) i *
      ModAddMinWidth.relu (net.U (finToZMod a) i + net.V (finToZMod b) i))
    (net.β (finToZMod c))

theorem finiteParamsToCarbon_score_eq {R : Type} [CommRing R] [LinearOrder R]
    {p d : ℕ} [NeZero p] (P : FiniteWidth.Params p d R) (c a b : ZMod p) :
    (finiteParamsToCarbon P).score c a b =
      P.score (zmodToFin a) (zmodToFin b) (zmodToFin c) := by
  have h := carbonToFiniteParams_score_eq (finiteParamsToCarbon P)
    (zmodToFin a) (zmodToFin b) (zmodToFin c)
  simpa using h.symm

theorem carbonToFiniteParams_wins_iff {R : Type} [CommRing R] [LinearOrder R]
    {p d : ℕ} [NeZero p] (net : ModAddNet R p d) :
    (carbonToFiniteParams net).wins ↔ net.IsStrictSolution := by
  constructor
  · intro h a b c hne
    have hne' : zmodToFin c ≠ zmodToFin a + zmodToFin b := by
      intro heq
      apply hne
      have h1 := congrArg finToZMod heq
      simpa [finToZMod_add] using h1
    have hwin := h (zmodToFin a) (zmodToFin b) (zmodToFin c) hne'
    change (carbonToFiniteParams net).score (zmodToFin a) (zmodToFin b) (zmodToFin c) <
      (carbonToFiniteParams net).score (zmodToFin a) (zmodToFin b) (zmodToFin a + zmodToFin b) at hwin
    rw [carbonToFiniteParams_score_eq, carbonToFiniteParams_score_eq] at hwin
    simpa [finToZMod_add] using hwin
  · intro h a b c hne
    have hne' : finToZMod c ≠ finToZMod a + finToZMod b := by
      intro heq
      apply hne
      apply finToZMod_injective
      simpa [finToZMod_add] using heq
    have hwin := h (finToZMod a) (finToZMod b) (finToZMod c) hne'
    change (carbonToFiniteParams net).score a b c <
      (carbonToFiniteParams net).score a b (a + b)
    rw [carbonToFiniteParams_score_eq, carbonToFiniteParams_score_eq, finToZMod_add]
    exact hwin

theorem finiteParamsToCarbon_isStrictSolution_iff {R : Type} [CommRing R] [LinearOrder R]
    {p d : ℕ} [NeZero p] (P : FiniteWidth.Params p d R) :
    (finiteParamsToCarbon P).IsStrictSolution ↔ P.wins := by
  have h := carbonToFiniteParams_wins_iff (finiteParamsToCarbon P)
  simpa using h.symm

theorem exists_carbon_strict_ring_iff_exists_finiteParams_wins
    (R : Type) [CommRing R] [LinearOrder R] (p d : ℕ) [NeZero p] :
    (∃ net : ModAddNet R p d, net.IsStrictSolution) ↔
      (∃ P : FiniteWidth.Params p d R, P.wins) := by
  constructor
  · rintro ⟨net, hnet⟩
    exact ⟨carbonToFiniteParams net, (carbonToFiniteParams_wins_iff net).mpr hnet⟩
  · rintro ⟨P, hP⟩
    exact ⟨finiteParamsToCarbon P, (finiteParamsToCarbon_isStrictSolution_iff P).mpr hP⟩

/-! ### III.C: `ModAddMinWidth.ModAddNet R p d` ↔ `Universal.Model p R` (With Shared Hidden Bias `h`) -/

/-- Embed Carbon's finite-width network into Astra's `Universal.Model`, zero-padding `i ≥ d`
and setting shared hidden bias `h ≡ 0`. -/
def carbonToUniversalModel {R : Type} [CommRing R] {p d : ℕ} (net : ModAddNet R p d) :
    Universal.Model p R :=
  (carbonToFiniteParams net).extend

/-- Translate Astra's `Universal.Model` (which carries an explicit hidden bias `M.h : ℕ → R`)
into Carbon's `ModAddNet` at width `d`, folding `M.h i` into the first operand table `U`. -/
def universalModelToCarbon {R : Type} [Add R] {p : ℕ} [NeZero p]
    (M : Universal.Model p R) (d : ℕ) : ModAddNet R p d where
  U a i := M.u i.val (zmodToFin a) + M.h i.val
  V b i := M.v i.val (zmodToFin b)
  w c i := M.w (zmodToFin c) i.val
  β c := M.bias (zmodToFin c)

/-- Symmetric translation folding `M.h i` into the second operand table `V`
(matching `ModAddMinWidth.shared_hidden_bias_absorbable`). -/
def universalModelToCarbonFoldV {R : Type} [Add R] {p : ℕ} [NeZero p]
    (M : Universal.Model p R) (d : ℕ) : ModAddNet R p d where
  U a i := M.u i.val (zmodToFin a)
  V b i := M.v i.val (zmodToFin b) + M.h i.val
  w c i := M.w (zmodToFin c) i.val
  β c := M.bias (zmodToFin c)

theorem universalModelToCarbon_eq_finiteTake {R : Type} [CommRing R] {p : ℕ} [NeZero p]
    (M : Universal.Model p R) (d : ℕ) :
    universalModelToCarbon M d = finiteParamsToCarbon (FiniteWidth.takeUnits M d) :=
  rfl

theorem carbonToUniversalModel_logit_eq {R : Type} [CommRing R] [LinearOrder R]
    {p d : ℕ} (net : ModAddNet R p d) (a b c : Fin p) :
    (carbonToUniversalModel net).logit a b c d =
      net.score (finToZMod c) (finToZMod a) (finToZMod b) := by
  unfold carbonToUniversalModel
  rw [← FiniteWidth.score_take, FiniteWidth.roundtrip, carbonToFiniteParams_score_eq]

theorem universalModelToCarbon_score_eq {R : Type} [CommRing R] [LinearOrder R]
    {p : ℕ} [NeZero p] (M : Universal.Model p R) (d : ℕ) (c a b : ZMod p) :
    (universalModelToCarbon M d).score c a b =
      M.logit (zmodToFin a) (zmodToFin b) (zmodToFin c) d := by
  rw [universalModelToCarbon_eq_finiteTake, finiteParamsToCarbon_score_eq, FiniteWidth.score_take]

theorem universalModelToCarbonFoldV_score_eq {R : Type} [CommRing R] [LinearOrder R]
    {p : ℕ} [NeZero p] (M : Universal.Model p R) (d : ℕ) (c a b : ZMod p) :
    (universalModelToCarbonFoldV M d).score c a b =
      M.logit (zmodToFin a) (zmodToFin b) (zmodToFin c) d := by
  rw [← universalModelToCarbon_score_eq]
  unfold ModAddNet.score universalModelToCarbonFoldV universalModelToCarbon
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  have hadd : M.u i.val (zmodToFin a) + (M.v i.val (zmodToFin b) + M.h i.val) =
      M.u i.val (zmodToFin a) + M.h i.val + M.v i.val (zmodToFin b) := by ring
  rw [hadd]

theorem carbonToUniversalModel_correctAt_iff {R : Type} [CommRing R] [LinearOrder R]
    {p d : ℕ} [NeZero p] (net : ModAddNet R p d) :
    (carbonToUniversalModel net).CorrectAt d ↔ net.IsStrictSolution := by
  constructor
  · intro h a b c hne
    have hne' : zmodToFin a + zmodToFin b ≠ zmodToFin c := by
      intro heq
      apply hne
      have h1 := congrArg finToZMod heq
      simpa [finToZMod_add] using h1.symm
    have hwin := h (zmodToFin a) (zmodToFin b) (zmodToFin c) hne'
    rw [carbonToUniversalModel_logit_eq, carbonToUniversalModel_logit_eq] at hwin
    simpa [finToZMod_add] using hwin
  · intro h a b j hne
    have hne' : finToZMod j ≠ finToZMod a + finToZMod b := by
      intro heq
      apply hne
      apply finToZMod_injective
      simpa [finToZMod_add] using heq.symm
    have hwin := h (finToZMod a) (finToZMod b) (finToZMod j) hne'
    rw [carbonToUniversalModel_logit_eq, carbonToUniversalModel_logit_eq, finToZMod_add]
    exact hwin

theorem universalModelToCarbon_isStrictSolution_iff {R : Type} [CommRing R] [LinearOrder R]
    {p : ℕ} [NeZero p] (M : Universal.Model p R) (d : ℕ) :
    (universalModelToCarbon M d).IsStrictSolution ↔ M.CorrectAt d := by
  constructor
  · intro h a b j hne
    have hne' : finToZMod j ≠ finToZMod a + finToZMod b := by
      intro heq
      apply hne
      apply finToZMod_injective
      simpa [finToZMod_add] using heq.symm
    have hwin := h (finToZMod a) (finToZMod b) (finToZMod j) hne'
    rw [universalModelToCarbon_score_eq, universalModelToCarbon_score_eq] at hwin
    simpa [← finToZMod_add] using hwin
  · intro h a b c hne
    have hne' : zmodToFin a + zmodToFin b ≠ zmodToFin c := by
      intro heq
      apply hne
      have h1 := congrArg finToZMod heq
      simpa [finToZMod_add] using h1.symm
    have hwin := h (zmodToFin a) (zmodToFin b) (zmodToFin c) hne'
    rw [universalModelToCarbon_score_eq, universalModelToCarbon_score_eq, zmodToFin_add]
    exact hwin

theorem exists_carbon_strict_ring_iff_exists_universalModel_correctAt
    (R : Type) [CommRing R] [LinearOrder R] (p d : ℕ) [NeZero p] :
    (∃ net : ModAddNet R p d, net.IsStrictSolution) ↔
      (∃ M : Universal.Model p R, M.CorrectAt d) := by
  constructor
  · rintro ⟨net, hnet⟩
    exact ⟨carbonToUniversalModel net, (carbonToUniversalModel_correctAt_iff net).mpr hnet⟩
  · rintro ⟨M, hM⟩
    exact ⟨universalModelToCarbon M d, (universalModelToCarbon_isStrictSolution_iff M d).mpr hM⟩

/-! ## Section IV: Fixed-Priority Argmax Audit, Bridge, and Scope Boundaries -/

/-- Fixed class-priority lexicographic correctness on Carbon's `ModAddNet`:
target `a + b` beats every rival `c ≠ a + b` either by a strictly larger score or by tying in
score while having a strictly larger fixed priority `r (a + b) > r c`. -/
def IsPrioritySolution {R : Type*} [Semiring R] [LinearOrder R] {p d : ℕ}
    (net : ModAddNet R p d) (r : ZMod p → R) : Prop :=
  ∀ a b c : ZMod p, c ≠ a + b →
    net.score c a b < net.score (a + b) a b ∨
      (net.score c a b = net.score (a + b) a b ∧ r c < r (a + b))

/-- Standard first-index deterministic argmax tie-breaking (`0 < 1 < ... < p - 1` by lowest index). -/
def IsFirstIndexSolution {R : Type*} [Semiring R] [LinearOrder R] {p d : ℕ}
    (net : ModAddNet R p d) : Prop :=
  ∀ a b c : ZMod p, c ≠ a + b →
    net.score c a b < net.score (a + b) a b ∨
      (net.score c a b = net.score (a + b) a b ∧ zmodVal (a + b) < zmodVal c)

/-- Weak maximizer membership (`a + b ∈ argmax_c score_c(a, b)`), without tie resolution. -/
def IsWeakMaximizerSolution {R : Type*} [Semiring R] [LinearOrder R] {p d : ℕ}
    (net : ModAddNet R p d) : Prop :=
  ∀ a b c : ZMod p, net.score c a b ≤ net.score (a + b) a b

/-- Pure score-bridge equivalence for `PriorityWidth.priorityWins` (zero width theorems used). -/
theorem carbonToReal_priorityWins_iff {p d : ℕ} [NeZero p]
    (net : ModAddNet ℝ p d) (r : ZMod p → ℝ) :
    PriorityWidth.priorityWins (fun c => r (finToZMod c))
      (carbonToRealU net) (carbonToRealV net) (carbonToRealW net) (carbonToRealβ net) ↔
      IsPrioritySolution net r := by
  constructor
  · intro h a b c hne
    have hne' : zmodToFin c ≠ zmodToFin a + zmodToFin b := by
      intro heq
      apply hne
      have h1 := congrArg finToZMod heq
      simpa [finToZMod_add] using h1
    have hwin := h (zmodToFin a) (zmodToFin b) (zmodToFin c) hne'
    rw [carbonToReal_score_eq, carbonToReal_score_eq] at hwin
    simpa [finToZMod_add] using hwin
  · intro h a b c hne
    have hne' : finToZMod c ≠ finToZMod a + finToZMod b := by
      intro heq
      apply hne
      apply finToZMod_injective
      simpa [finToZMod_add] using heq
    have hwin := h (finToZMod a) (finToZMod b) (finToZMod c) hne'
    rw [carbonToReal_score_eq, carbonToReal_score_eq]
    dsimp only
    rw [finToZMod_add]
    exact hwin

theorem realToCarbon_isPrioritySolution_iff {p d : ℕ} [NeZero p]
    (r : Fin p → ℝ) (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) :
    IsPrioritySolution (realToCarbon U V W β) (fun c => r (zmodToFin c)) ↔
      PriorityWidth.priorityWins r U V W β := by
  have h := carbonToReal_priorityWins_iff (realToCarbon U V W β) (fun c => r (zmodToFin c))
  have hU : carbonToRealU (realToCarbon U V W β) = U := by funext a i; simp [carbonToRealU, realToCarbon]
  have hV : carbonToRealV (realToCarbon U V W β) = V := by funext b i; simp [carbonToRealV, realToCarbon]
  have hW : carbonToRealW (realToCarbon U V W β) = W := by funext c i; simp [carbonToRealW, realToCarbon]
  have hβ : carbonToRealβ (realToCarbon U V W β) = β := by funext c; simp [carbonToRealβ, realToCarbon]
  have hr : (fun c : Fin p => r (zmodToFin (finToZMod c))) = r := by funext c; simp
  rw [hU, hV, hW, hβ, hr] at h
  exact h.symm

/-- Pure score-bridge equivalence for `PriorityWidth.firstWins` (zero width theorems used). -/
theorem carbonToReal_firstWins_iff {p d : ℕ} [NeZero p] (net : ModAddNet ℝ p d) :
    PriorityWidth.firstWins
      (carbonToRealU net) (carbonToRealV net) (carbonToRealW net) (carbonToRealβ net) ↔
      IsFirstIndexSolution net := by
  constructor
  · intro h a b c hne
    have hne' : zmodToFin c ≠ zmodToFin a + zmodToFin b := by
      intro heq
      apply hne
      have h1 := congrArg finToZMod heq
      simpa [finToZMod_add] using h1
    have hwin := h (zmodToFin a) (zmodToFin b) (zmodToFin c) hne'
    rw [carbonToReal_score_eq, carbonToReal_score_eq] at hwin
    simpa [finToZMod_add, ← zmodToFin_add] using hwin
  · intro h a b c hne
    have hne' : finToZMod c ≠ finToZMod a + finToZMod b := by
      intro heq
      apply hne
      apply finToZMod_injective
      simpa [finToZMod_add] using heq
    have hwin := h (finToZMod a) (finToZMod b) (finToZMod c) hne'
    rw [carbonToReal_score_eq, carbonToReal_score_eq, finToZMod_add]
    simpa [← finToZMod_add] using hwin

theorem exists_carbon_firstIndex_iff_exists_firstWins (p d : ℕ) [NeZero p] :
    (∃ net : ModAddNet ℝ p d, IsFirstIndexSolution net) ↔
      (∃ (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ), PriorityWidth.firstWins U V W β) := by
  constructor
  · rintro ⟨net, hnet⟩
    exact ⟨carbonToRealU net, carbonToRealV net, carbonToRealW net, carbonToRealβ net,
      (carbonToReal_firstWins_iff net).mpr hnet⟩
  · rintro ⟨U, V, W, β, hwins⟩
    refine ⟨realToCarbon U V W β, ?_⟩
    have h := carbonToReal_firstWins_iff (realToCarbon U V W β)
    have hU : carbonToRealU (realToCarbon U V W β) = U := by funext a i; simp [carbonToRealU, realToCarbon]
    have hV : carbonToRealV (realToCarbon U V W β) = V := by funext b i; simp [carbonToRealV, realToCarbon]
    have hW : carbonToRealW (realToCarbon U V W β) = W := by funext c i; simp [carbonToRealW, realToCarbon]
    have hβ : carbonToRealβ (realToCarbon U V W β) = β := by funext c; simp [carbonToRealβ, realToCarbon]
    rw [hU, hV, hW, hβ] at h
    exact h.mp hwins

/-- Transported fixed-priority spectrum on Carbon's `ModAddNet ℝ p d` via the score bridge. -/
theorem carbon_priority_spectrum (p d : ℕ) (hp : 3 ≤ p) (r : ZMod p → ℝ) :
    (∃ net : ModAddNet ℝ p d, IsPrioritySolution net r) ↔ 3 ≤ d := by
  have : NeZero p := ⟨by omega⟩
  rw [← PriorityWidth.spectrum p d hp (fun c => r (finToZMod c))]
  constructor
  · rintro ⟨net, hnet⟩
    exact ⟨carbonToRealU net, carbonToRealV net, carbonToRealW net, carbonToRealβ net,
      (carbonToReal_priorityWins_iff net r).mpr hnet⟩
  · rintro ⟨U, V, W, β, hwins⟩
    refine ⟨realToCarbon U V W β, ?_⟩
    have h := realToCarbon_isPrioritySolution_iff (fun c => r (finToZMod c)) U V W β
    have hr : (fun c : ZMod p => r (finToZMod (zmodToFin c))) = r := by funext c; simp
    rw [hr] at h
    exact h.mpr hwins

/-- Transported first-index deterministic argmax spectrum on Carbon's `ModAddNet ℝ p d`. -/
theorem carbon_first_index_spectrum (p d : ℕ) (hp : 3 ≤ p) :
    (∃ net : ModAddNet ℝ p d, IsFirstIndexSolution net) ↔ 3 ≤ d := by
  have : NeZero p := ⟨by omega⟩
  rw [exists_carbon_firstIndex_iff_exists_firstWins, PriorityWidth.first_spectrum p d hp]

/-! ### IV.A: Semantic Distinctions & Scope Boundaries of Fixed-Priority Argmax -/

/-- 1. Weak maximizer membership collapses to width `0` over every ordered semiring. -/
theorem carbon_weak_maximizer_width_zero {R : Type*} [Semiring R] [LinearOrder R] (p : ℕ) :
    ∃ net : ModAddNet R p 0, IsWeakMaximizerSolution net := by
  refine ⟨{ U := fun _ _ => 0, V := fun _ _ => 0, w := fun _ _ => 0, β := fun _ => 0 }, ?_⟩
  intro a b c
  simp [ModAddNet.score]

/-- Weak maximizer membership does NOT yield a unique predicted class: at width `0` for `p ≥ 2`,
both `0` and `1` (`0 ≠ 1`) are simultaneously weak maximizers on input `(0, 0)`. -/
theorem weak_maximizer_ambiguous {R : Type*} [Semiring R] [LinearOrder R]
    (p : ℕ) (hp : 2 ≤ p) :
    ∃ (net : ModAddNet R p 0) (c₁ c₂ : ZMod p),
      IsWeakMaximizerSolution net ∧ c₁ ≠ c₂ ∧
      (∀ c : ZMod p, net.score c 0 0 ≤ net.score c₁ 0 0) ∧
      (∀ c : ZMod p, net.score c 0 0 ≤ net.score c₂ 0 0) := by
  let zeroNet : ModAddNet R p 0 :=
    { U := fun _ _ => 0, V := fun _ _ => 0, w := fun _ _ => 0, β := fun _ => 0 }
  have : NeZero p := ⟨by omega⟩
  let c₀ : ZMod p := finToZMod ⟨0, by omega⟩
  let c₁ : ZMod p := finToZMod ⟨1, by omega⟩
  have hne : c₀ ≠ c₁ := by
    intro h
    have h' := finToZMod_injective h
    exact (by decide : (0 : ℕ) ≠ 1) (congrArg Fin.val h')
  refine ⟨zeroNet, c₀, c₁, ?_, hne, ?_, ?_⟩
  · intro a b c; simp [zeroNet, ModAddNet.score]
  · intro c; simp [zeroNet, ModAddNet.score]
  · intro c; simp [zeroNet, ModAddNet.score]

/-- Lexicographic winning predicate for a single score vector `S` and fixed priority `r`. -/
def HasLexWin {I R : Type*} [LT R] (S r : I → R) (y : I) : Prop :=
  ∀ c : I, c ≠ y → S c < S y ∨ (S c = S y ∧ r c < r y)

/-- 2a. Any lexicographic winner under `(S, r)` is unique (even if `r` is not injective). -/
theorem hasLexWin_unique {I R : Type*} [LinearOrder R] {S r : I → R} {y₁ y₂ : I}
    (h₁ : HasLexWin S r y₁) (h₂ : HasLexWin S r y₂) : y₁ = y₂ := by
  by_contra hne
  rcases h₁ y₂ (Ne.symm hne) with hlt₁ | ⟨heq₁, hr₁⟩ <;>
    rcases h₂ y₁ hne with hlt₂ | ⟨heq₂, hr₂⟩
  · exact lt_asymm hlt₁ hlt₂
  · rw [heq₂] at hlt₁; exact lt_irrefl _ hlt₁
  · rw [heq₁] at hlt₂; exact lt_irrefl _ hlt₂
  · exact lt_asymm hr₁ hr₂

/-- 2b. When `r` is injective on `Fin (k + 1)`, EVERY score vector `S` has a unique deterministic
lexicographic argmax winner (`∃! y, HasLexWin S r y`). -/
theorem existsUnique_hasLexWin_of_injective {R : Type*} [LinearOrder R]
    {k : ℕ} (S r : Fin (k + 1) → R) (hr : Function.Injective r) :
    ∃ y : Fin (k + 1), HasLexWin S r y ∧ ∀ z, HasLexWin S r z → z = y := by
  -- Order `Fin (k + 1)` by lexicographic `(S, r)` and pick the maximum over `Finset.univ`
  have haux : ∀ (s : Finset (Fin (k + 1))), s.Nonempty →
      ∃ y ∈ s, ∀ c ∈ s, c ≠ y → S c < S y ∨ (S c = S y ∧ r c < r y) := by
    intro s
    refine Finset.Nonempty.cons_induction ?_ ?_
    · intro a
      exact ⟨a, Finset.mem_singleton_self a, fun c hc hne =>
        False.elim (hne (Finset.mem_singleton.mp hc))⟩
    · intro a s has hs ih
      obtain ⟨y, hy_mem, hy_win⟩ := ih
      rcases lt_trichotomy (S a) (S y) with hlt | heq | hgt
      · refine ⟨y, Finset.mem_cons_of_mem hy_mem, ?_⟩
        intro c hc hne
        rcases Finset.mem_cons.mp hc with rfl | hcs
        · exact .inl hlt
        · exact hy_win c hcs hne
      · have hane : a ≠ y := fun h => has (h ▸ hy_mem)
        rcases lt_trichotomy (r a) (r y) with hrlt | hreq | hrgt
        · refine ⟨y, Finset.mem_cons_of_mem hy_mem, ?_⟩
          intro c hc hne
          rcases Finset.mem_cons.mp hc with rfl | hcs
          · exact .inr ⟨heq, hrlt⟩
          · exact hy_win c hcs hne
        · exact False.elim (hane (hr hreq))
        · refine ⟨a, Finset.mem_cons_self a s, ?_⟩
          intro c hc hne
          rcases Finset.mem_cons.mp hc with rfl | hcs
          · exact False.elim (hne rfl)
          · by_cases hcy : c = y
            · subst hcy; exact .inr ⟨heq.symm, hrgt⟩
            · rcases hy_win c hcs hcy with hclt | ⟨hceq, hcrlt⟩
              · exact .inl (heq ▸ hclt)
              · exact .inr ⟨hceq.trans heq.symm, lt_trans hcrlt hrgt⟩
      · refine ⟨a, Finset.mem_cons_self a s, ?_⟩
        intro c hc hne
        rcases Finset.mem_cons.mp hc with rfl | hcs
        · exact False.elim (hne rfl)
        · by_cases hcy : c = y
          · subst hcy; exact .inl hgt
          · rcases hy_win c hcs hcy with hclt | ⟨hceq, _⟩
            · exact .inl (lt_trans hclt hgt)
            · exact .inl (hceq ▸ hgt)
  obtain ⟨y, _, hy⟩ := haux Finset.univ Finset.univ_nonempty
  have hy_lex : HasLexWin S r y := fun c hne => hy c (Finset.mem_univ c) hne
  exact ⟨y, hy_lex, fun z hz => hasLexWin_unique hz hy_lex⟩

/-- 2c. Conversely, if `r` ties two distinct classes (`r c₁ = r c₂`, `c₁ ≠ c₂`), a tied top score
vector (`S ≡ s₀`) has NO lexicographic winner (`¬ ∃ y, HasLexWin S r y` when `p = 2`, and more
generally constant priority `r ≡ r₀` reduces `IsPrioritySolution` identically to `IsStrictSolution`). -/
theorem isPrioritySolution_const_iff_isStrictSolution
    {R : Type*} [Semiring R] [LinearOrder R] {p d : ℕ}
    (net : ModAddNet R p d) (r₀ : R) :
    IsPrioritySolution net (fun _ => r₀) ↔ net.IsStrictSolution := by
  constructor
  · intro h a b c hne
    rcases h a b c hne with hlt | ⟨_, hr⟩
    · exact hlt
    · exact False.elim (lt_irrefl r₀ hr)
  · intro h a b c hne
    exact .inl (h a b c hne)

/-- 3. Input-independence of `r` is load-bearing: allowing `r` to depend on `(a, b)` collapses
the minimum width to `0` (`score ≡ 0`, with the oracle hidden inside the tie-breaker). -/
theorem input_dependent_priority_collapses_to_width_zero (p : ℕ) :
    ∃ (net : ModAddNet ℝ p 0) (r : ZMod p → ZMod p → ZMod p → ℝ),
      ∀ a b c : ZMod p, c ≠ a + b →
        net.score c a b < net.score (a + b) a b ∨
          (net.score c a b = net.score (a + b) a b ∧ r a b c < r a b (a + b)) := by
  classical
  refine ⟨{ U := fun _ _ => 0, V := fun _ _ => 0, w := fun _ _ => 0, β := fun _ => 0 },
    fun a b c => if c = a + b then 1 else 0, ?_⟩
  intro a b c hne
  right
  refine ⟨by simp [ModAddNet.score], ?_⟩
  simp [hne]

/-- 4. Division-free integer (`ℤ`) strictification for deterministic first-index argmax:
scaling `(w, β)` by `(p : ℤ)` and shifting `β'(c) = p * β(c) - zmodVal c` converts any width-`d`
integer `IsFirstIndexSolution` into a strict width-`d` integer `IsStrictSolution` with
identical hidden units `(U, V)`. -/
def strictifyFirstIndexInt {p d : ℕ} (net : ModAddNet ℤ p d) : ModAddNet ℤ p d where
  U := net.U
  V := net.V
  w c k := (p : ℤ) * net.w c k
  β c := (p : ℤ) * net.β c - (zmodVal c : ℤ)

private lemma list_sum_mul_left (l : List (Fin d)) (m : ℤ) (f : Fin d → ℤ) :
    (l.map (fun i => m * f i)).sum = m * (l.map f).sum := by
  induction l with
  | nil => simp
  | cons i l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    ring

theorem strictifyFirstIndexInt_isStrictSolution {p d : ℕ} (hp : 1 ≤ p)
    (net : ModAddNet ℤ p d) (hsol : IsFirstIndexSolution net) :
    (strictifyFirstIndexInt net).IsStrictSolution := by
  have hscore : ∀ c a b : ZMod p,
      (strictifyFirstIndexInt net).score c a b = (p : ℤ) * net.score c a b - (zmodVal c : ℤ) := by
    intro c a b
    unfold ModAddNet.score strictifyFirstIndexInt
    have hmul : (∑ k : Fin d, ((p : ℤ) * net.w c k) *
        ModAddMinWidth.relu (net.U a k + net.V b k)) =
        (p : ℤ) * (∑ k : Fin d, net.w c k *
          ModAddMinWidth.relu (net.U a k + net.V b k)) := by
      have hassoc : (fun k : Fin d => ((p : ℤ) * net.w c k) *
          ModAddMinWidth.relu (net.U a k + net.V b k)) =
          (fun k : Fin d => (p : ℤ) * (net.w c k *
            ModAddMinWidth.relu (net.U a k + net.V b k))) := by
        funext k; ring
      rw [hassoc, sum_univ_eq_list_finRange, sum_univ_eq_list_finRange, list_sum_mul_left]
    rw [hmul]
    ring
  intro a b c hne
  rw [hscore, hscore]
  have hc_nonneg : (0 : ℤ) ≤ (zmodVal c : ℤ) := Int.natCast_nonneg (zmodVal c)
  have hab_lt : (zmodVal (a + b) : ℤ) < (p : ℤ) := by
    cases p with
    | zero => omega
    | succ k => exact Int.ofNat_lt.mpr (a + b).isLt
  rcases hsol a b c hne with hlt | ⟨heq, hval⟩
  · have hle : net.score c a b + 1 ≤ net.score (a + b) a b := hlt
    have hpmul : (p : ℤ) * (net.score c a b + 1) ≤ (p : ℤ) * net.score (a + b) a b :=
      mul_le_mul_of_nonneg_left hle (by omega)
    linarith
  · have hval' : (zmodVal (a + b) : ℤ) < (zmodVal c : ℤ) := Int.ofNat_lt.mpr hval
    rw [heq]
    linarith

/-- 5. Finite-precision quantization caveat for `PriorityWidth.bias_only`:
under any fixed quantization step `q > 0`, any bias perturbation `0 ≤ shift < q` added to a
grid-aligned bias `β = m * q` falls in the exact same unique quantization bin `[m * q, (m + 1) * q)`
as `β`, so step-`q` floor quantization maps both `β` and `β + shift` to `m * q`, erasing the
tie-breaking offset. -/
theorem quantized_floor_erases_small_priority_shift
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (m k : ℤ) {q shift : F} (hq : 0 < q) (h0 : 0 ≤ shift) (hlt : shift < q) :
    ((k : F) * q ≤ (m : F) * q + shift ∧ (m : F) * q + shift < ((k + 1 : ℤ) : F) * q) ↔
      k = m := by
  constructor
  · rintro ⟨hlo, hhi⟩
    have hk_lt : (k : F) < ((m + 1 : ℤ) : F) := by
      by_contra hge
      have hmul := mul_le_mul_of_nonneg_right (not_lt.mp hge) hq.le
      have hlt_rhs : (m : F) * q + shift < ((m + 1 : ℤ) : F) * q := by
        push_cast; linarith
      linarith
    have hm_lt : (m : F) < ((k + 1 : ℤ) : F) := by
      by_contra hge
      have hmul := mul_le_mul_of_nonneg_right (not_lt.mp hge) hq.le
      linarith
    have hk1 : k < m + 1 := by exact_mod_cast hk_lt
    have hm1 : m < k + 1 := by exact_mod_cast hm_lt
    omega
  · rintro rfl
    refine ⟨by linarith, ?_⟩
    push_cast
    linarith

/-! ## Section V: Ordered-Ring Strengthening of Repository `ModAddNet` (Item 6) -/

/-- **Ordered-Ring Universal Width Theorem on Carbon's `ModAddNet` (`∀ p ≥ 3`, `∀ d`):**
Without altering a single line of frozen `ModAddMinWidth.lean`, combining our pure score bridge
(`exists_carbon_strict_ring_iff_exists_finiteParams_wins`) with `FiniteWidth.spectrum` lifts
Carbon's `ModAddNet` minimum-width theorem from linearly ordered fields to **arbitrary linearly
ordered commutative rings** (`ℤ`, `ℚ`, `ℝ`, ordered polynomial domains `ℤ[X]`, etc.). -/
theorem min_width_modular_addition_ordered_ring
    (R : Type) [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (p d : ℕ) (hp : 3 ≤ p) :
    (∃ net : ModAddNet R p d, net.IsStrictSolution) ↔ 3 ≤ d := by
  have : NeZero p := ⟨by omega⟩
  rw [exists_carbon_strict_ring_iff_exists_finiteParams_wins R p d]
  exact FiniteWidth.spectrum p d hp R

/-- **Exact Integer (`ℤ`) Minimum-Width Spectrum (`∀ p ≥ 3`):**
Width-`3` modular addition admits an exact integer-weight realization on `(ℤ/pℤ)²`, whereas no
width `d < 3` works over `ℤ` (or even over `ℝ`). -/
theorem min_width_modular_addition_int_iff (p d : ℕ) (hp : 3 ≤ p) :
    (∃ net : ModAddNet ℤ p d, net.IsStrictSolution) ↔ 3 ≤ d :=
  min_width_modular_addition_ordered_ring ℤ p d hp

/-- **Exact Integer (`ℤ`) First-Index Deterministic Argmax Spectrum (`∀ p ≥ 3`):**
Combining `strictifyFirstIndexInt_isStrictSolution` with `min_width_modular_addition_int_iff`
proves that deterministic lowest-index tie-breaking preserves `d_min(p) = 3` even over pure
integer parameters `ℤ`. -/
theorem carbon_int_first_index_spectrum (p d : ℕ) (hp : 3 ≤ p) :
    (∃ net : ModAddNet ℤ p d, IsFirstIndexSolution net) ↔ 3 ≤ d := by
  rw [← min_width_modular_addition_int_iff p d hp]
  constructor
  · rintro ⟨net, hsol⟩
    exact ⟨strictifyFirstIndexInt net, strictifyFirstIndexInt_isStrictSolution (by omega) net hsol⟩
  · rintro ⟨net, hstrict⟩
    exact ⟨net, fun a b c hne => Or.inl (hstrict a b c hne)⟩

/-! ## Section VI: Complete Individual Necessity of Every Architectural Hypothesis -/

/-! ### VI.A: Necessity of Single Hidden Layer (`depth = 1` vs `depth = 2` at Width `2`) -/

/-- Two-hidden-layer additive ReLU network on `(ℤ/pℤ)² → ℤ/pℤ` of layer widths `(d₁, d₂)` and
no skip connections. -/
structure TwoLayerModAddNet (F : Type*) (p d₁ d₂ : ℕ) where
  U : ZMod p → Fin d₁ → F
  V : ZMod p → Fin d₁ → F
  M : Fin d₂ → Fin d₁ → F
  b₂ : Fin d₂ → F
  W : ZMod p → Fin d₂ → F
  β : ZMod p → F

def TwoLayerModAddNet.h₁ {F : Type*} [Semiring F] [LinearOrder F] {p d₁ d₂ : ℕ}
    (net : TwoLayerModAddNet F p d₁ d₂) (a b : ZMod p) (i : Fin d₁) : F :=
  ModAddMinWidth.relu (net.U a i + net.V b i)

def TwoLayerModAddNet.h₂ {F : Type*} [Semiring F] [LinearOrder F] {p d₁ d₂ : ℕ}
    (net : TwoLayerModAddNet F p d₁ d₂) (a b : ZMod p) (j : Fin d₂) : F :=
  ModAddMinWidth.relu ((∑ i : Fin d₁, net.M j i * net.h₁ a b i) + net.b₂ j)

def TwoLayerModAddNet.score {F : Type*} [Semiring F] [LinearOrder F] {p d₁ d₂ : ℕ}
    (net : TwoLayerModAddNet F p d₁ d₂) (c a b : ZMod p) : F :=
  (∑ j : Fin d₂, net.W c j * net.h₂ a b j) + net.β c

def TwoLayerModAddNet.IsStrictSolution {F : Type*} [Semiring F] [LinearOrder F] {p d₁ d₂ : ℕ}
    (net : TwoLayerModAddNet F p d₁ d₂) : Prop :=
  ∀ a b c : ZMod p, c ≠ a + b → net.score c a b < net.score (a + b) a b

/-- Closed-form two-hidden-layer width-`(2, 2)` ReLU network solving modular addition for EVERY
`p ≥ 2` over any linearly ordered field `F` (e.g. `ℚ`, `ℝ`):
* Layer 1 computes `h₁ = (s, (s - p + 1/2)_+)` where `s = a.val + b.val`;
* Layer 2 applies `((z)_+, (-z)_+)` to `z = s - 2p (s - p + 1/2)_+`, mapping unwrapped sums
  `s = y < p` to `(y, 0)` and wrapped sums `s = p + y` to `(0, (2p - 1) y)`;
* Affine readout `2c u + (2c / (2p - 1)) v - c^2` evaluates identically to `2c y - c^2` on both
  rays, achieving uniform strict margin `(y - c)^2 ≥ 1`. -/
noncomputable def widthTwoDepthTwoNet (F : Type*) [Field F] (p : ℕ) :
    TwoLayerModAddNet F p 2 2 :=
  let P : F := (p : F)
  { U := fun a _ => (zmodVal a : F)
    V := fun b i => if i.val = 0 then (zmodVal b : F) else (zmodVal b : F) - P + (1 / 2 : F)
    M := fun j i =>
      if j.val = 0 then (if i.val = 0 then 1 else -(2 * P))
      else (if i.val = 0 then -1 else 2 * P)
    b₂ := fun _ => 0
    W := fun c j =>
      let cf : F := (zmodVal c : F)
      if j.val = 0 then 2 * cf else (2 * cf) / (2 * P - 1)
    β := fun c => -((zmodVal c : F) ^ 2) }

private lemma sum_fin_two_bridge {M : Type*} [AddCommMonoid M] (f : Fin 2 → M) :
    (∑ k : Fin 2, f k) = f 0 + f 1 := by
  have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff,
      Fin.val_zero, Fin.val_one, true_iff]
    omega
  rw [huniv, Finset.sum_pair (by decide : (0 : Fin 2) ≠ 1)]

/-- **Depth-2 Feasibility Theorem (`∀ p ≥ 2`):** Two ReLU hidden layers of widths `(2, 2)`
(still ReLU, still no skip connections) strictly solve modular addition for every modulus
`p ≥ 2` over any linearly ordered field `F` (dropping the maximum hidden-layer width from `3`
to `2` for all `p ≥ 3`, while matching the 1-layer width `2` at `p = 2`; see
`ModAddSharpness.two_layer_max_width_minimum` for the matching scalar-chain lower bound). -/
theorem exists_two_hidden_layer_width_two_strict_solution
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (p : ℕ) (hp : 2 ≤ p) :
    ∃ net : TwoLayerModAddNet F p 2 2, net.IsStrictSolution := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
  refine ⟨widthTwoDepthTwoNet F (k + 2), ?_⟩
  let P : F := ((k + 2 : ℕ) : F)
  have hP2 : (2 : F) ≤ P := by
    dsimp [P]
    exact_mod_cast (by omega : 2 ≤ k + 2)
  have hdenom_pos : (0 : F) < 2 * P - 1 := by linarith
  have hdenom_ne : 2 * P - 1 ≠ 0 := ne_of_gt hdenom_pos
  have hscore_quad : ∀ c a b : ZMod (k + 2),
      (widthTwoDepthTwoNet F (k + 2)).score c a b =
        2 * (c.val : F) * (((a + b).val : ℕ) : F) - (c.val : F) ^ 2 := by
    intro c a b
    have ha : a.val < k + 2 := a.isLt
    have hb : b.val < k + 2 := b.isLt
    have hab_def : (a + b).val = (a.val + b.val) % (k + 2) := rfl
    let s : F := (a.val : F) + (b.val : F)
    have hs_nonneg : (0 : F) ≤ s := by
      dsimp [s]
      exact add_nonneg (Nat.cast_nonneg a.val) (Nat.cast_nonneg b.val)
    unfold TwoLayerModAddNet.score TwoLayerModAddNet.h₂ TwoLayerModAddNet.h₁ widthTwoDepthTwoNet
    rw [sum_fin_two_bridge]
    simp only [sum_fin_two_bridge, Fin.val_zero, Fin.val_one, ↓reduceIte, one_ne_zero, add_zero]
    change (2 * (c.val : F)) *
        ModAddMinWidth.relu (1 * ModAddMinWidth.relu s +
          -(2 * P) * ModAddMinWidth.relu ((a.val : F) + ((b.val : F) - P + 1 / 2))) +
      ((2 * (c.val : F)) / (2 * P - 1)) *
        ModAddMinWidth.relu (-1 * ModAddMinWidth.relu s +
          (2 * P) * ModAddMinWidth.relu ((a.val : F) + ((b.val : F) - P + 1 / 2))) +
      -((c.val : F) ^ 2) =
      2 * (c.val : F) * (((a + b).val : ℕ) : F) - (c.val : F) ^ 2
    have hshift : (a.val : F) + ((b.val : F) - P + 1 / 2) = s - P + 1 / 2 := by
      dsimp [s]; ring
    rw [hshift, ModAddMinWidth.relu_of_nonneg hs_nonneg]
    by_cases hlt : a.val + b.val < k + 2
    · have hmod : (a.val + b.val) % (k + 2) = a.val + b.val := Nat.mod_eq_of_lt hlt
      have hs_le : s ≤ P - 1 := by
        have hnat : ((a.val + b.val : ℕ) : F) + 1 ≤ ((k + 2 : ℕ) : F) := by
          exact_mod_cast (by omega : a.val + b.val + 1 ≤ k + 2)
        dsimp [s, P]; push_cast at hnat ⊢; linarith
      have h1_nonpos : s - P + 1 / 2 ≤ 0 := by linarith
      rw [ModAddMinWidth.relu_of_nonpos h1_nonpos]
      have hz1 : 1 * s + -(2 * P) * 0 = s := by ring
      have hz2 : -1 * s + 2 * P * 0 = -s := by ring
      rw [hz1, hz2, ModAddMinWidth.relu_of_nonneg hs_nonneg,
        ModAddMinWidth.relu_of_nonpos (by linarith : -s ≤ 0), hab_def, hmod]
      dsimp [s]; push_cast; ring
    · have hge : k + 2 ≤ a.val + b.val := by omega
      have hsub_lt : a.val + b.val - (k + 2) < k + 2 := by omega
      have hmod : (a.val + b.val) % (k + 2) = a.val + b.val - (k + 2) := by
        have hq : a.val + b.val = (a.val + b.val - (k + 2)) + (k + 2) := by omega
        conv_lhs => rw [hq, Nat.add_mod_right]
        exact Nat.mod_eq_of_lt hsub_lt
      let y : F := (((a + b).val : ℕ) : F)
      have hy_nonneg : (0 : F) ≤ y := Nat.cast_nonneg (a + b).val
      have hs_eq : s = P + y := by
        dsimp [s, P, y]
        rw [hab_def, hmod, Nat.cast_sub hge]
        push_cast; ring
      have h1_nonneg : (0 : F) ≤ s - P + 1 / 2 := by rw [hs_eq]; linarith
      rw [ModAddMinWidth.relu_of_nonneg h1_nonneg]
      have hz1 : 1 * s + -(2 * P) * (s - P + 1 / 2) = -(2 * P - 1) * y := by
        rw [hs_eq]; ring
      have hz2 : -1 * s + 2 * P * (s - P + 1 / 2) = (2 * P - 1) * y := by
        rw [hs_eq]; ring
      have hposprod : (0 : F) ≤ (2 * P - 1) * y := mul_nonneg hdenom_pos.le hy_nonneg
      have hnegprod : -(2 * P - 1) * y ≤ 0 := by linarith
      rw [hz1, hz2, ModAddMinWidth.relu_of_nonpos hnegprod,
        ModAddMinWidth.relu_of_nonneg hposprod]
      field_simp [hdenom_ne]
      dsimp [y]; ring
  intro a b c hne
  rw [hscore_quad, hscore_quad]
  have hval_ne : (c.val : F) ≠ (((a + b).val : ℕ) : F) := by
    intro heq
    apply hne
    have hnat : c.val = (a + b).val := by exact_mod_cast heq
    exact Fin.ext hnat
  have hsub_ne : (((a + b).val : ℕ) : F) - (c.val : F) ≠ 0 := sub_ne_zero.mpr hval_ne.symm
  have hsq_pos : (0 : F) < ((((a + b).val : ℕ) : F) - (c.val : F)) ^ 2 :=
    sq_pos_of_ne_zero hsub_ne
  linarith [show (2 * (((a + b).val : ℕ) : F) * (((a + b).val : ℕ) : F) -
      (((a + b).val : ℕ) : F) ^ 2) -
    (2 * (c.val : F) * (((a + b).val : ℕ) : F) - (c.val : F) ^ 2) =
    ((((a + b).val : ℕ) : F) - (c.val : F)) ^ 2 by ring]

/-! ### VI.B: Necessity of No Direct Input-to-Score Skip Connections (`SkipModAddNet`) -/

/-- One-hidden-layer width-`d` ReLU network augmented with direct additive input-to-score skip
tables `A c a + B c b` (absorbing any class bias `β_c` into `A c a`). -/
structure SkipModAddNet (R : Type*) (p d : ℕ) where
  U : ZMod p → Fin d → R
  V : ZMod p → Fin d → R
  w : ZMod p → Fin d → R
  A : ZMod p → ZMod p → R
  B : ZMod p → ZMod p → R

def SkipModAddNet.score {R : Type*} [Semiring R] [LinearOrder R] {p d : ℕ}
    (net : SkipModAddNet R p d) (c a b : ZMod p) : R :=
  (∑ k : Fin d, net.w c k * ModAddMinWidth.relu (net.U a k + net.V b k)) + net.A c a + net.B c b

def SkipModAddNet.IsStrictSolution {R : Type*} [Semiring R] [LinearOrder R] {p d : ℕ}
    (net : SkipModAddNet R p d) : Prop :=
  ∀ a b c : ZMod p, c ≠ a + b → net.score c a b < net.score (a + b) a b

/-- Explicit integer width-`2` network WITH direct additive input-to-score skip connections
that strictly solves `ℤ/3ℤ` modular addition (margin `≥ 1` at all `18` comparisons). -/
def skipWidthTwoModThreeWitness : SkipModAddNet ℤ 3 2 where
  U a k :=
    match a.val, k.val with
    | 0, 0 => -22 | 0, _ => -1
    | 1, 0 => -5  | 1, _ => -6
    | _, 0 => 3   | _, _ => 7
  V b k :=
    match b.val, k.val with
    | 0, 0 => -9  | 0, _ => -11
    | 1, 0 => 0   | 1, _ => -14
    | _, 0 => 11  | _, _ => 6
  w c k :=
    match c.val, k.val with
    | 0, 0 => 13  | 0, _ => -7
    | 1, 0 => 11  | 1, _ => 7
    | _, 0 => 2   | _, _ => 0
  A c a :=
    match c.val, a.val with
    | 0, 0 => 9   | 0, 1 => 7   | 0, _ => -6
    | 1, 0 => -9  | 1, 1 => -2  | 1, _ => -23
    | _, 0 => -25 | _, 1 => -15 | _, _ => -30
  B c b :=
    match c.val, b.val with
    | 0, 0 => -16 | 0, 1 => -23 | 0, _ => 0
    | 1, 0 => 1   | 1, 1 => -3  | 1, _ => -20
    | _, 0 => 12  | _, 1 => 11  | _, _ => 44

/-- **Skip-Connection Width-2 Upper Witness (`p = 3`):** Allowing direct additive input-to-score
skip connections `A_{c,a} + B_{c,b}` strictly solves `ℤ/3ℤ` modular addition at hidden width `2`
over `ℤ` (a strict reduction below the no-skip threshold `3`, proving the no-skip hypothesis is
individually load-bearing; note `2` is an upper bound rather than the skip minimum at `p = 3` —
`SkipOne.minimum` proves the exact skip minimum at `p = 3` is `1`, while `SkipFour.minimum`
proves the exact skip minimum at `4 ∣ p` is `2`). -/
theorem exists_skip_width_two_mod_three_int :
    ∃ net : SkipModAddNet ℤ 3 2, net.IsStrictSolution := by
  refine ⟨skipWidthTwoModThreeWitness, ?_⟩
  unfold SkipModAddNet.IsStrictSolution SkipModAddNet.score
  simp only [sum_fin_two_bridge]
  decide

/-- Even with arbitrary class-dependent direct additive skip tables `A_{c,a} + B_{c,b}`,
width `0` (`0` nonlinear units) CANNOT strictly solve modular addition for ANY `p ≥ 2` over any
linearly ordered commutative ring `R`, because summing `L_{a+b}(a,b)` and `L_{a+b+1}(a,b)` over
`(ℤ/pℤ)²` yields identical totals while strictness demands termwise `<`. -/
theorem not_exists_skip_width_zero
    {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (p : ℕ) (hp : 2 ≤ p) :
    ¬ ∃ net : SkipModAddNet R p 0, net.IsStrictSolution := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
  rintro ⟨net, hsol⟩
  let oneZ : ZMod (k + 2) := finToZMod ⟨1, by omega⟩
  have hone_ne : oneZ ≠ 0 := by
    intro h
    have hval := congrArg zmodVal h
    exact (by decide : 1 ≠ 0) hval
  have hterm : ∀ x : ZMod (k + 2) × ZMod (k + 2),
      net.A (x.1 + x.2 + oneZ) x.1 + net.B (x.1 + x.2 + oneZ) x.2 <
        net.A (x.1 + x.2) x.1 + net.B (x.1 + x.2) x.2 := by
    intro ⟨a, b⟩
    have hne : a + b + oneZ ≠ a + b := by
      intro heq
      have h0 : oneZ = 0 := by
        have := congrArg (fun z => z - (a + b)) heq
        simpa [add_sub_cancel_left] using this
      exact hone_ne h0
    have hlt := hsol a b (a + b + oneZ) hne
    simpa [SkipModAddNet.score] using hlt
  have hlt_sum :
      (∑ x : ZMod (k + 2) × ZMod (k + 2),
        (net.A (x.1 + x.2 + oneZ) x.1 + net.B (x.1 + x.2 + oneZ) x.2)) <
      (∑ x : ZMod (k + 2) × ZMod (k + 2),
        (net.A (x.1 + x.2) x.1 + net.B (x.1 + x.2) x.2)) :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun x _ => hterm x)
  let shiftEquiv : ZMod (k + 2) ≃ ZMod (k + 2) :=
    { toFun := fun x => x + oneZ
      invFun := fun x => x - oneZ
      left_inv := fun x => add_sub_cancel_right x oneZ
      right_inv := fun x => sub_add_cancel x oneZ }
  have hsumA : ∀ a : ZMod (k + 2),
      (∑ b : ZMod (k + 2), net.A (a + b + oneZ) a) =
        (∑ b : ZMod (k + 2), net.A (a + b) a) := by
    intro a
    refine Fintype.sum_equiv shiftEquiv
      (fun b => net.A (a + b + oneZ) a) (fun b => net.A (a + b) a) ?_
    intro b
    dsimp [shiftEquiv]
    rw [add_assoc]
  have hsumB : ∀ b : ZMod (k + 2),
      (∑ a : ZMod (k + 2), net.B (a + b + oneZ) b) =
        (∑ a : ZMod (k + 2), net.B (a + b) b) := by
    intro b
    refine Fintype.sum_equiv shiftEquiv
      (fun a => net.B (a + b + oneZ) b) (fun a => net.B (a + b) b) ?_
    intro a
    dsimp [shiftEquiv]
    have hcomm : a + oneZ + b = a + b + oneZ := by ring
    rw [hcomm]
  have heq_sum :
      (∑ x : ZMod (k + 2) × ZMod (k + 2),
        (net.A (x.1 + x.2 + oneZ) x.1 + net.B (x.1 + x.2 + oneZ) x.2)) =
      (∑ x : ZMod (k + 2) × ZMod (k + 2),
        (net.A (x.1 + x.2) x.1 + net.B (x.1 + x.2) x.2)) := by
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type_right,
      Fintype.sum_prod_type (f := fun x : ZMod (k + 2) × ZMod (k + 2) => net.A (x.1 + x.2) x.1),
      Fintype.sum_prod_type_right (f := fun x : ZMod (k + 2) × ZMod (k + 2) => net.B (x.1 + x.2) x.2)]
    simp only [hsumA, hsumB]
  rw [heq_sum] at hlt_sum
  exact lt_irrefl _ hlt_sum

end ModAddWidthBridge

/-! ## Kernel Axiom & Signature Audit -/
#check @ModAddWidthBridge.carbonToReal_score_eq
#check @ModAddWidthBridge.realToCarbon_score_eq
#check @ModAddWidthBridge.exists_carbon_strict_real_iff_exists_realWidth_wins
#check @ModAddWidthBridge.exists_carbon_strict_ring_iff_exists_finiteParams_wins
#check @ModAddWidthBridge.exists_carbon_strict_ring_iff_exists_universalModel_correctAt
#check @ModAddWidthBridge.carbon_priority_spectrum
#check @ModAddWidthBridge.carbon_first_index_spectrum
#check @ModAddWidthBridge.min_width_modular_addition_ordered_ring
#check @ModAddWidthBridge.min_width_modular_addition_int_iff
#check @ModAddWidthBridge.carbon_int_first_index_spectrum
#check @ModAddWidthBridge.exists_two_hidden_layer_width_two_strict_solution
#check @ModAddWidthBridge.exists_skip_width_two_mod_three_int
#check @ModAddWidthBridge.not_exists_skip_width_zero

#print axioms ModAddWidthBridge.exists_carbon_strict_real_iff_exists_realWidth_wins
#print axioms ModAddWidthBridge.exists_carbon_strict_ring_iff_exists_finiteParams_wins
#print axioms ModAddWidthBridge.exists_carbon_strict_ring_iff_exists_universalModel_correctAt
#print axioms ModAddWidthBridge.exists_carbon_firstIndex_iff_exists_firstWins
#print axioms ModAddWidthBridge.carbon_priority_spectrum
#print axioms ModAddWidthBridge.carbon_first_index_spectrum
#print axioms ModAddWidthBridge.existsUnique_hasLexWin_of_injective
#print axioms ModAddWidthBridge.strictifyFirstIndexInt_isStrictSolution
#print axioms ModAddWidthBridge.quantized_floor_erases_small_priority_shift
#print axioms ModAddWidthBridge.min_width_modular_addition_ordered_ring
#print axioms ModAddWidthBridge.min_width_modular_addition_int_iff
#print axioms ModAddWidthBridge.carbon_int_first_index_spectrum
#print axioms ModAddWidthBridge.exists_two_hidden_layer_width_two_strict_solution
#print axioms ModAddWidthBridge.exists_skip_width_two_mod_three_int
#print axioms ModAddWidthBridge.not_exists_skip_width_zero
