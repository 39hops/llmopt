import Strict
import Recovery

/-!
# AD2.22-Q — General Stream-to-Local Reduction & Full-History Bridge for `Strict.lean`

Bridges `Strict.Separates` (the local two-tick game over arbitrary alphabet `A : Type` and reply
type `R : Type`) to a full infinite-stream theorem over arbitrary clean prefixes, initial reset
`(zero, zero)`, both onset parities (`b % 2 = 0` and `(b + 1) % 2 = 0`), and all nominal-legal
alternative histories (`≥ 2` clean packets between nominal faults, reusing `Recovery.cooldown`):

1. `atMostOneFaultInTwo`: any fault schedule obeying `Recovery.cooldown` spacing has at most one
   fault in any two consecutive ticks `{t, t + 1}`.
2. `oldestSymbolFixedAtOnset`: for **every** onset `b : Nat` (`b = 0`, `b = 1`, or `b ≥ 2`), initial
   reset `(zero, zero)` together with the clean prefix `< b` fixes `Y b = y b` in every nominal-legal
   explanation `(Y, wAlt)` matching the delivered prefix.
3. `sharedPulseTriplesFixed`: combining `oldestSymbolFixedAtOnset` with `atMostOneFaultInTwo` on the
   two pulse ticks `{b, b + 1}` forces `Y b = y b ∧ Y (b + 1) = y (b + 1) ∧ Y (b + 2) = cBad` in
   every nominal-legal explanation through `b + 1`.
4. `strictLeadFullHistory_iff_separates`: exact bidirectional `↔` equivalence between full-history
   strict-lead (`t = b + 1`) warning and `Strict.Separates q`, lifting `threeEnough`, `noBinary`,
   `staticPair`, and `staticInjection` to full infinite-stream theorems without `sorry` or custom
   axioms.
-/

namespace StrictHistoryBridge
open Strict Recovery
set_option autoImplicit false

def trueTriple {A : Type} (y : Nat → A) (t : Nat) : P A :=
  ⟨y t, y (t + 1), y (t + 2)⟩

def pulseStream {A : Type} (y : Nat → A) (b : Nat) (cBad : A) (t : Nat) : P A :=
  if t = b then ⟨y b, y (b + 1), cBad⟩
  else if t = b + 1 then ⟨y (b + 1), cBad, y (b + 3)⟩
  else trueTriple y t

def ValidHistory {A : Type} (Y : Nat → A) (w : Nat → P A) : Prop :=
  ∃ f : Nat → Bool,
    (∀ n : Nat, f n = true → cooldown f n = 0) ∧
    (∀ n : Nat, f n = false → w n = trueTriple Y n)

def EvenProbesAgreeThrough {A R : Type} (T : Nat) (q : P A → P A → R)
    (w : Nat → P A) (y Y : Nat → A) : Prop :=
  ∀ t : Nat, t ≤ T → t % 2 = 0 → q (w t) (trueTriple Y t) = q (w t) (trueTriple y t)

def StrictLeadFullHistoryGuarantee {A R : Type} (zero : A) (q : P A → P A → R) : Prop :=
  ∀ (y : Nat → A) (b : Nat) (cBad : A) (Y : Nat → A) (wAlt : Nat → P A),
    y 0 = zero → y 1 = zero →
    Y 0 = zero → Y 1 = zero →
    cBad ≠ y (b + 2) →
    ValidHistory Y wAlt →
    (∀ t : Nat, t ≤ b + 1 → wAlt t = pulseStream y b cBad t) →
    EvenProbesAgreeThrough (b + 1) q (pulseStream y b cBad) y Y →
    False

theorem atMostOneFaultInTwo (f : Nat → Bool)
    (spacing : ∀ n : Nat, f n = true → cooldown f n = 0) (t : Nat) :
    f t = false ∨ f (t + 1) = false := by
  cases ht : f t with
  | false => exact Or.inl rfl
  | true =>
    have hcd : cooldown f (t + 1) = 2 := by
      simp [cooldown, update, ht]
    cases ht1 : f (t + 1) with
    | false => exact Or.inr rfl
    | true =>
      have hs := spacing (t + 1) ht1
      rw [hcd] at hs
      contradiction

theorem oldestSymbolFixedAtOnset {A : Type} (zero : A)
    (y Y : Nat → A) (wAlt : Nat → P A) (b : Nat) (cBad : A)
    (hy0 : y 0 = zero) (hy1 : y 1 = zero)
    (hY0 : Y 0 = zero) (hY1 : Y 1 = zero)
    (f : Nat → Bool)
    (spacing : ∀ n : Nat, f n = true → cooldown f n = 0)
    (honest : ∀ n : Nat, f n = false → wAlt n = trueTriple Y n)
    (hPre : ∀ t : Nat, t ≤ b + 1 → wAlt t = pulseStream y b cBad t) :
    Y b = y b := by
  match b with
  | 0 =>
    rw [hY0, hy0]
  | 1 =>
    rw [hY1, hy1]
  | k + 2 =>
    rcases atMostOneFaultInTwo f spacing k with hfk | hfk1
    · have hwY : wAlt k = ⟨Y k, Y (k + 1), Y (k + 2)⟩ := honest k hfk
      have hwk : wAlt k = pulseStream y (k + 2) cBad k := hPre k (by omega)
      have hne0 : k ≠ k + 2 := by omega
      have hne1 : k ≠ k + 2 + 1 := by omega
      have hp : pulseStream y (k + 2) cBad k = ⟨y k, y (k + 1), y (k + 2)⟩ := by
        unfold pulseStream
        rw [if_neg hne0, if_neg hne1]
        rfl
      rw [hwY, hp] at hwk
      injection hwk with _ _ hz
    · have hwY : wAlt (k + 1) = ⟨Y (k + 1), Y (k + 1 + 1), Y (k + 1 + 2)⟩ :=
        honest (k + 1) hfk1
      have hwk1 : wAlt (k + 1) = pulseStream y (k + 2) cBad (k + 1) :=
        hPre (k + 1) (by omega)
      have hne0 : k + 1 ≠ k + 2 := by omega
      have hne1 : k + 1 ≠ k + 2 + 1 := by omega
      have hp : pulseStream y (k + 2) cBad (k + 1) =
          ⟨y (k + 1), y (k + 1 + 1), y (k + 1 + 2)⟩ := by
        unfold pulseStream
        rw [if_neg hne0, if_neg hne1]
        rfl
      rw [hwY, hp] at hwk1
      injection hwk1 with _ hy _

theorem sharedPulseTriplesFixed {A : Type} (zero : A)
    (y Y : Nat → A) (wAlt : Nat → P A) (b : Nat) (cBad : A)
    (hy0 : y 0 = zero) (hy1 : y 1 = zero)
    (hY0 : Y 0 = zero) (hY1 : Y 1 = zero)
    (f : Nat → Bool)
    (spacing : ∀ n : Nat, f n = true → cooldown f n = 0)
    (honest : ∀ n : Nat, f n = false → wAlt n = trueTriple Y n)
    (hPre : ∀ t : Nat, t ≤ b + 1 → wAlt t = pulseStream y b cBad t) :
    Y b = y b ∧ Y (b + 1) = y (b + 1) ∧ Y (b + 2) = cBad := by
  have hYb : Y b = y b :=
    oldestSymbolFixedAtOnset zero y Y wAlt b cBad hy0 hy1 hY0 hY1 f spacing honest hPre
  rcases atMostOneFaultInTwo f spacing b with hfb | hfb1
  · have hwY : wAlt b = ⟨Y b, Y (b + 1), Y (b + 2)⟩ := honest b hfb
    have hwb : wAlt b = pulseStream y b cBad b := hPre b (by omega)
    have hp : pulseStream y b cBad b = ⟨y b, y (b + 1), cBad⟩ := by
      unfold pulseStream
      rw [if_pos rfl]
    rw [hwY, hp] at hwb
    injection hwb with _ hYb1 hYb2
    exact ⟨hYb, hYb1, hYb2⟩
  · have hwY : wAlt (b + 1) = ⟨Y (b + 1), Y (b + 1 + 1), Y (b + 1 + 2)⟩ :=
      honest (b + 1) hfb1
    have hwb1 : wAlt (b + 1) = pulseStream y b cBad (b + 1) :=
      hPre (b + 1) (by omega)
    have hne : b + 1 ≠ b := by omega
    have hp : pulseStream y b cBad (b + 1) = ⟨y (b + 1), cBad, y (b + 3)⟩ := by
      unfold pulseStream
      rw [if_neg hne, if_pos rfl]
    rw [hwY, hp] at hwb1
    injection hwb1 with hYb1 hYb2 _
    have hidx : b + 1 + 1 = b + 2 := by omega
    rw [hidx] at hYb2
    exact ⟨hYb, hYb1, hYb2⟩

theorem separates_implies_strictLeadFullHistory {A R : Type} (zero : A)
    (q : P A → P A → R) (hSep : Strict.Separates q) :
    StrictLeadFullHistoryGuarantee zero q := by
  intro y b cBad Y wAlt hy0 hy1 hY0 hY1 hcBad hVal hPre hPr
  rcases hVal with ⟨f, spacing, honest⟩
  obtain ⟨hYb, hYb1, hYb2⟩ :=
    sharedPulseTriplesFixed zero y Y wAlt b cBad hy0 hy1 hY0 hY1 f spacing honest hPre
  have hpar : b % 2 = 0 ∨ (b + 1) % 2 = 0 := by omega
  rcases hpar with heven | hodd
  · have hp0 : pulseStream y b cBad b = ⟨y b, y (b + 1), cBad⟩ := by
      unfold pulseStream
      rw [if_pos rfl]
    have hq := hPr b (by omega) heven
    rw [hp0] at hq
    have htY : trueTriple Y b = ⟨y b, y (b + 1), cBad⟩ := by
      unfold trueTriple
      rw [hYb, hYb1, hYb2]
    have hty : trueTriple y b = ⟨y b, y (b + 1), y (b + 2)⟩ := rfl
    rw [htY, hty] at hq
    let r : P A := ⟨y b, y (b + 1), cBad⟩
    exact hSep.1 r (y (b + 2)) (Ne.symm hcBad) hq.symm
  · have hne : b + 1 ≠ b := by omega
    have hp1 : pulseStream y b cBad (b + 1) = ⟨y (b + 1), cBad, y (b + 3)⟩ := by
      unfold pulseStream
      rw [if_neg hne, if_pos rfl]
    have hq := hPr (b + 1) (by omega) hodd
    rw [hp1] at hq
    have hidx11 : b + 1 + 1 = b + 2 := by omega
    have hidx12 : b + 1 + 2 = b + 3 := by omega
    have htY : trueTriple Y (b + 1) = ⟨y (b + 1), cBad, Y (b + 3)⟩ := by
      unfold trueTriple
      rw [hidx11, hidx12, hYb1, hYb2]
    have hty : trueTriple y (b + 1) = ⟨y (b + 1), y (b + 2), y (b + 3)⟩ := by
      unfold trueTriple
      rw [hidx11, hidx12]
    rw [htY, hty] at hq
    let r : P A := ⟨y (b + 1), cBad, y (b + 3)⟩
    exact hSep.2 r (y (b + 2)) (Y (b + 3)) (Ne.symm hcBad) hq.symm

theorem strictLeadFullHistory_implies_separates {A R : Type} (zero : A)
    (q : P A → P A → R) (hFull : StrictLeadFullHistoryGuarantee zero q) :
    Strict.Separates q := by
  constructor
  · intro r z hz heq
    rcases r with ⟨rx, ry, rz⟩
    let y : Nat → A := fun t =>
      if t = 2 then rx else if t = 3 then ry else if t = 4 then z else zero
    let Y : Nat → A := fun t =>
      if t = 2 then rx else if t = 3 then ry else if t = 4 then rz else zero
    have hcBad : rz ≠ y 4 := by
      show rz ≠ z
      exact Ne.symm hz
    have hVal : ValidHistory Y (trueTriple Y) :=
      ⟨fun _ => false, fun _ h => Bool.noConfusion h, fun _ _ => rfl⟩
    have hPre : ∀ t : Nat, t ≤ 3 → trueTriple Y t = pulseStream y 2 rz t := by
      intro t hle
      match t with
      | 0 | 1 | 2 | 3 => rfl
      | n + 4 => omega
    have hPr : EvenProbesAgreeThrough 3 q (pulseStream y 2 rz) y Y := by
      intro t hle hev
      match t with
      | 0 => rfl
      | 1 | 3 => simp at hev
      | 2 =>
        change q ⟨rx, ry, rz⟩ ⟨rx, ry, rz⟩ = q ⟨rx, ry, rz⟩ ⟨rx, ry, z⟩
        exact heq.symm
      | n + 4 => omega
    exact hFull y 2 rz Y (trueTriple Y) rfl rfl rfl rfl hcBad hVal hPre hPr
  · intro r yVal u hy heq
    rcases r with ⟨rx, ry, rz⟩
    let y : Nat → A := fun t =>
      if t = 4 then rx else if t = 5 then yVal else if t = 6 then rz else zero
    let Y : Nat → A := fun t =>
      if t = 4 then rx else if t = 5 then ry else if t = 6 then u else zero
    let wAlt : Nat → P A := fun t =>
      if t = 4 then pulseStream y 3 ry 4 else trueTriple Y t
    have hcBad : ry ≠ y 5 := by
      show ry ≠ yVal
      exact Ne.symm hy
    have hVal : ValidHistory Y wAlt := by
      refine ⟨fun n => decide (n = 4), ?_, ?_⟩
      · intro n hn
        have hn4 : n = 4 := of_decide_eq_true hn
        subst n
        rfl
      · intro n hfn
        have hne4 : n ≠ 4 := fun h => by
          subst n
          simp at hfn
        simp [wAlt, hne4]
    have hPre : ∀ t : Nat, t ≤ 4 → wAlt t = pulseStream y 3 ry t := by
      intro t hle
      match t with
      | 0 | 1 | 2 | 3 | 4 => rfl
      | n + 5 => omega
    have hPr : EvenProbesAgreeThrough 4 q (pulseStream y 3 ry) y Y := by
      intro t hle hev
      match t with
      | 0 | 2 => rfl
      | 1 | 3 => simp at hev
      | 4 =>
        change q ⟨rx, ry, rz⟩ ⟨rx, ry, u⟩ = q ⟨rx, ry, rz⟩ ⟨rx, yVal, rz⟩
        exact heq.symm
      | n + 5 => omega
    exact hFull y 3 ry Y wAlt rfl rfl rfl rfl hcBad hVal hPre hPr

theorem strictLeadFullHistory_iff_separates {A R : Type} (zero : A)
    (q : P A → P A → R) :
    StrictLeadFullHistoryGuarantee zero q ↔ Strict.Separates q :=
  ⟨strictLeadFullHistory_implies_separates zero q,
   separates_implies_strictLeadFullHistory zero q⟩

theorem threeEnough_fullHistory {A : Type} [DecidableEq A] (zero : A) :
    StrictLeadFullHistoryGuarantee zero (@Strict.classify A _) :=
  separates_implies_strictLeadFullHistory zero (@Strict.classify A _) Strict.threeEnough

theorem noBinary_fullHistory {A : Type} (zero b : A) (diff : b ≠ zero)
    (q : P A → P A → Bool) :
    ¬ StrictLeadFullHistoryGuarantee zero q := by
  intro hFull
  exact Strict.noBinary zero b diff q (strictLeadFullHistory_implies_separates zero q hFull)

theorem staticPair_fullHistory {A : Type} (zero : A) :
    StrictLeadFullHistoryGuarantee zero (fun (_ : P A) (t : P A) => (t.y, t.z)) :=
  separates_implies_strictLeadFullHistory zero _ Strict.staticPair

theorem staticInjection_from_fullHistory {A R : Type} (zero : A) (q : P A → R)
    (hFull : StrictLeadFullHistoryGuarantee zero (fun _ t => q t)) (x : A) :
    ∀ p s : A × A, q ⟨x, p.1, p.2⟩ = q ⟨x, s.1, s.2⟩ → p = s :=
  Strict.staticInjection q (strictLeadFullHistory_implies_separates zero _ hFull) x

#print axioms strictLeadFullHistory_iff_separates
#print axioms threeEnough_fullHistory
#print axioms noBinary_fullHistory
#print axioms staticPair_fullHistory
#print axioms staticInjection_from_fullHistory
end StrictHistoryBridge
