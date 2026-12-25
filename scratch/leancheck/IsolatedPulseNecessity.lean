import Warning

/-!
# AD2.21-Q — Complete Three-Question Classification & Necessity for the Isolated Two-Packet Pulse

Formalizes the complete sufficiency, global infinite-stream necessity across all `256` Boolean
questions `q : Packet → Bool` (`128` up to complement), 5-state controller deadline failure, and
universal strict-early-warning impossibility for the AD2.21-Q isolated two-packet pulse:

1. `pulseControllerFailsAtDeadline`: after any clean prefix (`y 0 = false`, `y 1 = false`) and any
   onset `b`, flipping `z` at tick `b` and `y` at tick `b + 1` causes the 5-state recovery
   controller to emit `!(y (b + 2))` at deadline tick `b + 2`.
2. `sensCharacterization`: a Boolean question `q : Packet → Bool` satisfies universal middle-bit
   sensitivity together with universal first-bit or last-bit sensitivity iff `q` is one of the
   six functions `{x ⊕ y, ¬(x ⊕ y), y ⊕ z, ¬(y ⊕ z), x ⊕ y ⊕ z, ¬(x ⊕ y ⊕ z)}` (`3` of `128`
   questions up to complement).
3. `threeQuestionsDeadlineVeto`: every `q` in `isAllowedThree` refutes all nominal-legal
   explanations by deadline `b + 2` across all truth streams `y` and all onsets `b : Nat`.
4. `notAllowed_has_infinite_valid_twin`: for every `q` outside `isAllowedThree`, there exist an
   explicit truth stream `y` (`y 0 = false`, `y 1 = false`), onset `b ∈ {2, 3}`, and a globally
   nominal-legal alternative `Y` (`Y 0 = false`, `Y 1 = false`, `Warning.Valid Y (pulseWire y b)`)
   matching `q` on **every** even tick `t : Nat` forever while the 5-state controller errs at `b + 2`.
5. `deadlineGuarantee_iff_isAllowedThree`: exact `↔` equivalence between deadline detection and
   `isAllowedThree q`.
6. `noQuestionGuaranteesStrictEarlyWarning`: for **every** `q : Packet → Bool` (all `256`
   questions), there exist `y`, `b ∈ {2, 3}`, `Y`, and a nominal-legal wire `wAlt` (`Valid Y wAlt`)
   whose packets and even-tick probe answers match `(pulseWire y b, y)` on all ticks `t ≤ b + 1`.
-/

namespace IsolatedPulseNecessity
open Recovery Warning
set_option autoImplicit false

def truePacket (y : Nat → Bool) (t : Nat) : Packet :=
  ⟨y t, y (t + 1), y (t + 2)⟩

def pulseWire (y : Nat → Bool) (b t : Nat) : Packet :=
  if t = b then ⟨y b, y (b + 1), !(y (b + 2))⟩
  else if t = b + 1 then ⟨y (b + 1), !(y (b + 2)), y (b + 3)⟩
  else truePacket y t

def sensX (q : Packet → Bool) : Prop :=
  ∀ x y z : Bool, q ⟨!x, y, z⟩ = !(q ⟨x, y, z⟩)

def sensY (q : Packet → Bool) : Prop :=
  ∀ x y z : Bool, q ⟨x, !y, z⟩ = !(q ⟨x, y, z⟩)

def sensZ (q : Packet → Bool) : Prop :=
  ∀ x y z : Bool, q ⟨x, y, !z⟩ = !(q ⟨x, y, z⟩)

def isAllowedThree (q : Packet → Bool) : Prop :=
  (∀ p : Packet, q p = xor p.x p.y) ∨
  (∀ p : Packet, q p = !(xor p.x p.y)) ∨
  (∀ p : Packet, q p = xor p.y p.z) ∨
  (∀ p : Packet, q p = !(xor p.y p.z)) ∨
  (∀ p : Packet, q p = xor (xor p.x p.y) p.z) ∨
  (∀ p : Packet, q p = !(xor (xor p.x p.y) p.z))

theorem cleanPrefixTrajectory (y : Nat → Bool) (b k : Nat) (hk : k ≤ b) :
    trajectory (.pair (y 0) (y 1)) (pulseWire y b) k = .pair (y k) (y (k + 1)) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hlt : k < b := Nat.lt_of_succ_le hk
    have hne0 : k ≠ b := Nat.ne_of_lt hlt
    have hne1 : k ≠ b + 1 := by omega
    have hw : pulseWire y b k = ⟨y k, y (k + 1), y (k + 2)⟩ := by
      simp [pulseWire, truePacket, hne0, hne1]
    simp [trajectory, ih (Nat.le_of_lt hlt), hw, step]

theorem pulseControllerFailsAtDeadline (y : Nat → Bool) (b : Nat) :
    output (trajectory (.pair (y 0) (y 1)) (pulseWire y b) (b + 2))
      (pulseWire y b (b + 2)) = !(y (b + 2)) := by
  have hb : trajectory (.pair (y 0) (y 1)) (pulseWire y b) b = .pair (y b) (y (b + 1)) :=
    cleanPrefixTrajectory y b b (Nat.le_refl b)
  have hw0 : pulseWire y b b = ⟨y b, y (b + 1), !(y (b + 2))⟩ := by
    simp [pulseWire]
  have hb1 : trajectory (.pair (y 0) (y 1)) (pulseWire y b) (b + 1) =
      .pair (y (b + 1)) (!(y (b + 2))) := by
    simp [trajectory, hb, hw0, step]
  have hne : b + 1 ≠ b := by omega
  have hw1 : pulseWire y b (b + 1) = ⟨y (b + 1), !(y (b + 2)), y (b + 3)⟩ := by
    unfold pulseWire
    rw [if_neg hne, if_pos rfl]
  have hb2 : trajectory (.pair (y 0) (y 1)) (pulseWire y b) (b + 2) =
      .pair (!(y (b + 2))) (y (b + 3)) := by
    change step (trajectory (.pair (y 0) (y 1)) (pulseWire y b) (b + 1)) (pulseWire y b (b + 1)) = _
    simp [hb1, hw1, step]
  rw [hb2]
  rfl

theorem atMostOneFaultInThree (f : Nat → Bool)
    (spacing : ∀ n, f n = true → cooldown f n = 0) (b : Nat) :
    (f b = false ∧ f (b + 1) = false) ∨
    (f b = false ∧ f (b + 2) = false) ∨
    (f (b + 1) = false ∧ f (b + 2) = false) := by
  cases hb : f b with
  | true =>
    have hcd1 : cooldown f (b + 1) = 2 := by
      simp [cooldown, update, hb]
    have hb1 : f (b + 1) = false := by
      cases h1 : f (b + 1) with
      | false => rfl
      | true =>
        have := spacing (b + 1) h1
        rw [hcd1] at this
        contradiction
    have hcd2 : cooldown f (b + 2) = 1 := by
      change update (cooldown f (b + 1)) (f (b + 1)) = 1
      simp [hcd1, hb1, update]
    have hb2 : f (b + 2) = false := by
      cases h2 : f (b + 2) with
      | false => rfl
      | true =>
        have := spacing (b + 2) h2
        rw [hcd2] at this
        contradiction
    exact Or.inr (Or.inr ⟨hb1, hb2⟩)
  | false =>
    cases hb1 : f (b + 1) with
    | false => exact Or.inl ⟨rfl, rfl⟩
    | true =>
      have hcd2 : cooldown f (b + 2) = 2 := by
        change update (cooldown f (b + 1)) (f (b + 1)) = 2
        simp [hb1, update]
      have hb2 : f (b + 2) = false := by
        cases h2 : f (b + 2) with
        | false => rfl
        | true =>
          have := spacing (b + 2) h2
          rw [hcd2] at this
          contradiction
      exact Or.inr (Or.inl ⟨rfl, hb2⟩)

theorem sensCharacterization (q : Packet → Bool) :
    (sensY q ∧ (sensX q ∨ sensZ q)) ↔ isAllowedThree q := by
  constructor
  · rintro ⟨hy, hxz⟩
    rcases hxz with hx | hz
    · have h_tf : ∀ z, q ⟨true, false, z⟩ = !(q ⟨false, false, z⟩) := fun z => hx false false z
      have h_ft : ∀ z, q ⟨false, true, z⟩ = !(q ⟨false, false, z⟩) := fun z => hy false false z
      have h_tt : ∀ z, q ⟨true, true, z⟩ = q ⟨false, false, z⟩ := by
        intro z
        have h1 := hx false true z
        rw [h_ft z, Bool.not_not] at h1
        exact h1
      cases h0 : q ⟨false, false, false⟩ <;> cases h1 : q ⟨false, false, true⟩
      · refine Or.inl (fun p => ?_)
        rcases p with ⟨x, y, z⟩
        cases x <;> cases y <;> cases z <;> simp [h_tf, h_ft, h_tt, h0, h1]
      · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (fun p => ?_)))))
        rcases p with ⟨x, y, z⟩
        cases x <;> cases y <;> cases z <;> simp [h_tf, h_ft, h_tt, h0, h1]
      · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (fun p => ?_)))))
        rcases p with ⟨x, y, z⟩
        cases x <;> cases y <;> cases z <;> simp [h_tf, h_ft, h_tt, h0, h1]
      · refine Or.inr (Or.inl (fun p => ?_))
        rcases p with ⟨x, y, z⟩
        cases x <;> cases y <;> cases z <;> simp [h_tf, h_ft, h_tt, h0, h1]
    · have h_ff_t : ∀ x, q ⟨x, false, true⟩ = !(q ⟨x, false, false⟩) := fun x => hz x false false
      have h_ft_f : ∀ x, q ⟨x, true, false⟩ = !(q ⟨x, false, false⟩) := fun x => hy x false false
      have h_ft_t : ∀ x, q ⟨x, true, true⟩ = q ⟨x, false, false⟩ := by
        intro x
        have h1 := hz x true false
        rw [h_ft_f x, Bool.not_not] at h1
        exact h1
      cases h0 : q ⟨false, false, false⟩ <;> cases h1 : q ⟨true, false, false⟩
      · refine Or.inr (Or.inr (Or.inl (fun p => ?_)))
        rcases p with ⟨x, y, z⟩
        cases x <;> cases y <;> cases z <;> simp [h_ff_t, h_ft_f, h_ft_t, h0, h1]
      · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (fun p => ?_)))))
        rcases p with ⟨x, y, z⟩
        cases x <;> cases y <;> cases z <;> simp [h_ff_t, h_ft_f, h_ft_t, h0, h1]
      · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (fun p => ?_)))))
        rcases p with ⟨x, y, z⟩
        cases x <;> cases y <;> cases z <;> simp [h_ff_t, h_ft_f, h_ft_t, h0, h1]
      · refine Or.inr (Or.inr (Or.inr (Or.inl (fun p => ?_))))
        rcases p with ⟨x, y, z⟩
        cases x <;> cases y <;> cases z <;> simp [h_ff_t, h_ft_f, h_ft_t, h0, h1]
  · intro hall
    rcases hall with h | h | h | h | h | h
    · refine ⟨fun x y z => ?_, Or.inl (fun x y z => ?_)⟩
      · cases x <;> cases y <;> simp [h]
      · cases x <;> cases y <;> simp [h]
    · refine ⟨fun x y z => ?_, Or.inl (fun x y z => ?_)⟩
      · cases x <;> cases y <;> simp [h]
      · cases x <;> cases y <;> simp [h]
    · refine ⟨fun x y z => ?_, Or.inr (fun x y z => ?_)⟩
      · cases y <;> cases z <;> simp [h]
      · cases y <;> cases z <;> simp [h]
    · refine ⟨fun x y z => ?_, Or.inr (fun x y z => ?_)⟩
      · cases y <;> cases z <;> simp [h]
      · cases y <;> cases z <;> simp [h]
    · refine ⟨fun x y z => ?_, Or.inl (fun x y z => ?_)⟩
      · cases x <;> cases y <;> cases z <;> simp [h]
      · cases x <;> cases y <;> cases z <;> simp [h]
    · refine ⟨fun x y z => ?_, Or.inl (fun x y z => ?_)⟩
      · cases x <;> cases y <;> cases z <;> simp [h]
      · cases x <;> cases y <;> cases z <;> simp [h]

def ValidThrough (T : Nat) (Y : Nat → Bool) (p : Nat → Packet) : Prop :=
  ∃ f : Nat → Bool, (∀ n, f n = true → cooldown f n = 0) ∧
    (∀ n, n ≤ T → f n = false → p n = ⟨Y n, Y (n + 1), Y (n + 2)⟩)

def ProbeAgreesThrough (T : Nat) (q : Packet → Bool) (y Y : Nat → Bool) : Prop :=
  ∀ t, t ≤ T → t % 2 = 0 → q (truePacket Y t) = q (truePacket y t)

def ProbeAgreesForever (q : Packet → Bool) (y Y : Nat → Bool) : Prop :=
  ∀ t : Nat, t % 2 = 0 → q (truePacket Y t) = q (truePacket y t)

theorem bool_ne_not (c : Bool) : (!c) ≠ c := by
  cases c <;> decide

theorem threeQuestionsDeadlineVeto (q : Packet → Bool) (hq : isAllowedThree q)
    (y : Nat → Bool) (b : Nat) (Y : Nat → Bool)
    (hVal : ValidThrough (b + 2) Y (pulseWire y b))
    (hPr : ProbeAgreesThrough (b + 2) q y Y) : False := by
  rcases hVal with ⟨f, hsp, hhon⟩
  have hne10 : b + 1 ≠ b := by omega
  have hne20 : b + 2 ≠ b := by omega
  have hne21 : b + 2 ≠ b + 1 := by omega
  have hw0 : pulseWire y b b = ⟨y b, y (b + 1), !(y (b + 2))⟩ := by
    unfold pulseWire
    rw [if_pos rfl]
  have hw1 : pulseWire y b (b + 1) = ⟨y (b + 1), !(y (b + 2)), y (b + 3)⟩ := by
    unfold pulseWire
    rw [if_neg hne10, if_pos rfl]
  have hw2 : pulseWire y b (b + 2) = ⟨y (b + 2), y (b + 3), y (b + 4)⟩ := by
    unfold pulseWire
    rw [if_neg hne20, if_neg hne21]
    rfl
  have h3 := atMostOneFaultInThree f hsp b
  rcases h3 with ⟨hf0, hf1⟩ | ⟨hf0, hf2⟩ | ⟨hf1, hf2⟩
  · have e0 := hhon b (by omega) hf0
    rw [hw0] at e0
    injection e0 with hYb hYb1 hYb2
    have e1 := hhon (b + 1) (by omega) hf1
    rw [hw1] at e1
    injection e1 with _ _ hYb3
    have hidx11 : b + 1 + 1 = b + 2 := by omega
    have hidx12 : b + 1 + 2 = b + 3 := by omega
    have hidx21 : b + 2 + 1 = b + 3 := by omega
    rw [hidx12] at hYb3
    have hpar : b % 2 = 0 ∨ (b + 1) % 2 = 0 := by omega
    rcases hpar with heven | hodd
    · have heven2 : (b + 2) % 2 = 0 := by omega
      have hp0 := hPr b (by omega) heven
      have hp2 := hPr (b + 2) (by omega) heven2
      unfold truePacket at hp0 hp2
      rw [hidx21] at hp2
      rw [← hYb, ← hYb1, ← hYb2] at hp0
      rw [← hYb2, ← hYb3] at hp2
      rcases (sensCharacterization q).mpr hq with ⟨hy, hxz⟩
      rcases hxz with hx | hz
      · rcases hq with h | h | h | h | h | h
        · rw [h, h] at hp2
          simp at hp2
        · rw [h, h] at hp2
          simp at hp2
        · have hz' : sensZ q := fun u v w => by cases v <;> cases w <;> simp [h]
          rw [hz' (y b) (y (b + 1)) (y (b + 2))] at hp0
          exact bool_ne_not _ hp0
        · have hz' : sensZ q := fun u v w => by cases v <;> cases w <;> simp [h]
          rw [hz' (y b) (y (b + 1)) (y (b + 2))] at hp0
          exact bool_ne_not _ hp0
        · have hz' : sensZ q := fun u v w => by cases u <;> cases v <;> cases w <;> simp [h]
          rw [hz' (y b) (y (b + 1)) (y (b + 2))] at hp0
          exact bool_ne_not _ hp0
        · have hz' : sensZ q := fun u v w => by cases u <;> cases v <;> cases w <;> simp [h]
          rw [hz' (y b) (y (b + 1)) (y (b + 2))] at hp0
          exact bool_ne_not _ hp0
      · rw [hz (y b) (y (b + 1)) (y (b + 2))] at hp0
        exact bool_ne_not _ hp0
    · have hp1 := hPr (b + 1) (by omega) hodd
      unfold truePacket at hp1
      rw [hidx11, hidx12] at hp1
      rw [← hYb1, ← hYb2, ← hYb3] at hp1
      rcases (sensCharacterization q).mpr hq with ⟨hy, _⟩
      rw [hy (y (b + 1)) (y (b + 2)) (y (b + 3))] at hp1
      exact bool_ne_not _ hp1
  · have e0 := hhon b (by omega) hf0
    rw [hw0] at e0
    injection e0 with _ _ hYb2a
    have e2 := hhon (b + 2) (by omega) hf2
    rw [hw2] at e2
    injection e2 with hYb2b _ _
    rw [← hYb2b] at hYb2a
    exact bool_ne_not (y (b + 2)) hYb2a
  · have e1 := hhon (b + 1) (by omega) hf1
    rw [hw1] at e1
    injection e1 with _ hYb2a _
    have e2 := hhon (b + 2) (by omega) hf2
    rw [hw2] at e2
    injection e2 with hYb2b _ _
    rw [← hYb2b] at hYb2a
    exact bool_ne_not (y (b + 2)) hYb2a

theorem notSens_exists (P : Bool → Bool → Bool → Prop)
    (h : ¬ ∀ x y z : Bool, P x y z) :
    ∃ x y z : Bool, ¬ P x y z := by
  by_cases h000 : P false false false
  · by_cases h001 : P false false true
    · by_cases h010 : P false true false
      · by_cases h011 : P false true true
        · by_cases h100 : P true false false
          · by_cases h101 : P true false true
            · by_cases h110 : P true true false
              · by_cases h111 : P true true true
                · exfalso
                  apply h
                  intro x y z
                  cases x <;> cases y <;> cases z <;> assumption
                · exact ⟨true, true, true, h111⟩
              · exact ⟨true, true, false, h110⟩
            · exact ⟨true, false, true, h101⟩
          · exact ⟨true, false, false, h100⟩
        · exact ⟨false, true, true, h011⟩
      · exact ⟨false, true, false, h010⟩
    · exact ⟨false, false, true, h001⟩
  · exact ⟨false, false, false, h000⟩

theorem bool_eq_of_ne_not {u v : Bool} (h : ¬ (u = !v)) : u = v := by
  cases u <;> cases v <;> simp at h ⊢

theorem notAllowed_has_infinite_valid_twin (q : Packet → Bool) (hnot : ¬ isAllowedThree q) :
    ∃ (y : Nat → Bool) (b : Nat) (Y : Nat → Bool),
      y 0 = false ∧ y 1 = false ∧
      Y 0 = false ∧ Y 1 = false ∧
      Valid Y (pulseWire y b) ∧
      ProbeAgreesForever q y Y ∧
      output (trajectory (.pair false false) (pulseWire y b) (b + 2))
        (pulseWire y b (b + 2)) = !(y (b + 2)) := by
  have hns : ¬ (sensY q ∧ (sensX q ∨ sensZ q)) := fun hs =>
    hnot ((sensCharacterization q).mp hs)
  by_cases hy : sensY q
  · have hnx : ¬ sensX q := fun hx => hns ⟨hy, Or.inl hx⟩
    have hnz : ¬ sensZ q := fun hz => hns ⟨hy, Or.inr hz⟩
    obtain ⟨c1, d, e, hnx'⟩ := notSens_exists _ hnx
    obtain ⟨a, b1, c0, hnz'⟩ := notSens_exists _ hnz
    have eqX : q ⟨true, d, e⟩ = q ⟨false, d, e⟩ := by
      have h' := bool_eq_of_ne_not hnx'
      cases c1
      · exact h'
      · exact h'.symm
    have eqZ : q ⟨a, b1, true⟩ = q ⟨a, b1, false⟩ := by
      have h' := bool_eq_of_ne_not hnz'
      cases c0
      · exact h'
      · exact h'.symm
    let y : Nat → Bool := fun t =>
      if t = 2 then a else if t = 3 then b1 else if t = 5 then d else if t = 6 then e else false
    let Y : Nat → Bool := fun t => if t = 4 then true else y t
    refine ⟨y, 2, Y, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
    · refine ⟨fun n => decide (n = 4), ?_, ?_⟩
      · intro n hn
        have : n = 4 := of_decide_eq_true hn
        subst n
        rfl
      · intro n hn
        match n with
        | 0 | 1 | 2 | 3 | 5 | 6 => rfl
        | 4 => contradiction
        | n + 7 => simp [pulseWire, truePacket, Y, y]
    · intro t heven
      match t with
      | 0 => rfl
      | 1 | 3 | 5 => simp at heven
      | 2 => exact eqZ
      | 4 => exact eqX
      | n + 6 =>
        have h1 : n + 6 ≠ 4 := by omega
        have h2 : n + 7 ≠ 4 := by omega
        have h3 : n + 8 ≠ 4 := by omega
        simp [truePacket, Y, h1, h2, h3]
    · exact pulseControllerFailsAtDeadline y 2
  · obtain ⟨b1, c, d, hny'⟩ := notSens_exists _ hy
    have eqY : q ⟨b1, !c, d⟩ = q ⟨b1, c, d⟩ := bool_eq_of_ne_not hny'
    let y : Nat → Bool := fun t =>
      if t = 4 then b1 else if t = 5 then c else if t = 6 then d else false
    let Y : Nat → Bool := fun t => if t = 5 then !c else y t
    refine ⟨y, 3, Y, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
    · refine ⟨fun n => decide (n = 5), ?_, ?_⟩
      · intro n hn
        have : n = 5 := of_decide_eq_true hn
        subst n
        rfl
      · intro n hn
        match n with
        | 0 | 1 | 2 | 3 | 4 | 6 => rfl
        | 5 => contradiction
        | n + 7 => simp [pulseWire, truePacket, Y, y]
    · intro t heven
      match t with
      | 0 | 2 => rfl
      | 1 | 3 | 5 => simp at heven
      | 4 => exact eqY
      | n + 6 =>
        have h1 : n + 6 ≠ 5 := by omega
        have h2 : n + 7 ≠ 5 := by omega
        have h3 : n + 8 ≠ 5 := by omega
        simp [truePacket, Y, h1, h2, h3]
    · exact pulseControllerFailsAtDeadline y 3

def GuaranteesDeadlineVeto (q : Packet → Bool) : Prop :=
  ∀ (y : Nat → Bool) (b : Nat) (Y : Nat → Bool),
    y 0 = false → y 1 = false →
    Y 0 = false → Y 1 = false →
    ValidThrough (b + 2) Y (pulseWire y b) →
    ProbeAgreesThrough (b + 2) q y Y → False

theorem valid_implies_validThrough (T : Nat) (Y : Nat → Bool) (p : Nat → Packet)
    (h : Valid Y p) : ValidThrough T Y p := by
  rcases h with ⟨f, hsp, hhon⟩
  exact ⟨f, hsp, fun n _ hfn => hhon n hfn⟩

theorem deadlineGuarantee_iff_isAllowedThree (q : Packet → Bool) :
    GuaranteesDeadlineVeto q ↔ isAllowedThree q := by
  constructor
  · intro hG
    by_cases hA : isAllowedThree q
    · exact hA
    · obtain ⟨y, b, Y, hy0, hy1, hY0, hY1, hVal, hPrF, _⟩ :=
        notAllowed_has_infinite_valid_twin q hA
      exfalso
      exact hG y b Y hy0 hy1 hY0 hY1
        (valid_implies_validThrough (b + 2) Y (pulseWire y b) hVal)
        (fun t _ hev => hPrF t hev)
  · intro hA y b Y _ _ _ _ hVal hPr
    exact threeQuestionsDeadlineVeto q hA y b Y hVal hPr

theorem noQuestionGuaranteesStrictEarlyWarning (q : Packet → Bool) :
    ∃ (y : Nat → Bool) (b : Nat) (Y : Nat → Bool) (wAlt : Nat → Packet),
      y 0 = false ∧ y 1 = false ∧
      Y 0 = false ∧ Y 1 = false ∧
      Valid Y wAlt ∧
      (∀ t, t ≤ b + 1 → wAlt t = pulseWire y b t) ∧
      ProbeAgreesThrough (b + 1) q y Y := by
  by_cases h01 : q ⟨false, false, true⟩ = q ⟨false, false, false⟩
  · let y : Nat → Bool := fun _ => false
    let Y : Nat → Bool := fun t => decide (t = 4)
    refine ⟨y, 2, Y, pulseWire y 2, rfl, rfl, rfl, rfl, ?_, fun _ _ => rfl, ?_⟩
    · refine ⟨fun n => decide (n = 4), ?_, ?_⟩
      · intro n hn
        have : n = 4 := of_decide_eq_true hn
        subst n
        rfl
      · intro n hn
        match n with
        | 0 | 1 | 2 | 3 => rfl
        | 4 => contradiction
        | n + 5 => simp [pulseWire, truePacket, Y, y]
    · intro t hle hev
      match t with
      | 0 => rfl
      | 1 | 3 => simp at hev
      | 2 => exact h01
      | n + 4 => omega
  · by_cases h10 : q ⟨false, true, false⟩ = q ⟨false, false, false⟩
    · let y : Nat → Bool := fun _ => false
      let Y : Nat → Bool := fun t => decide (t = 5)
      refine ⟨y, 3, Y, pulseWire y 3, rfl, rfl, rfl, rfl, ?_, fun _ _ => rfl, ?_⟩
      · refine ⟨fun n => decide (n = 5), ?_, ?_⟩
        · intro n hn
          have : n = 5 := of_decide_eq_true hn
          subst n
          rfl
        · intro n hn
          match n with
          | 0 | 1 | 2 | 3 | 4 => rfl
          | 5 => contradiction
          | n + 6 => simp [pulseWire, truePacket, Y, y]
      · intro t hle hev
        match t with
        | 0 | 2 => rfl
        | 1 | 3 => simp at hev
        | 4 => exact h10
        | n + 5 => omega
    · have heq : q ⟨false, true, false⟩ = q ⟨false, false, true⟩ := by
        cases h00 : q ⟨false, false, false⟩ <;>
        cases hA : q ⟨false, false, true⟩ <;>
        cases hB : q ⟨false, true, false⟩ <;>
        simp [h00, hA, hB] at h01 h10 ⊢
      let y : Nat → Bool := fun t => decide (t = 6)
      let Y : Nat → Bool := fun t => decide (t = 5)
      let wAlt : Nat → Packet := fun t =>
        if t ≤ 4 then pulseWire y 3 t else truePacket Y t
      refine ⟨y, 3, Y, wAlt, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
      · refine ⟨fun n => decide (n = 4), ?_, ?_⟩
        · intro n hn
          have : n = 4 := of_decide_eq_true hn
          subst n
          rfl
        · intro n hn
          match n with
          | 0 | 1 | 2 | 3 => rfl
          | 4 => contradiction
          | n + 5 =>
            have hgt : ¬ (n + 5 ≤ 4) := by omega
            simp [wAlt, hgt, truePacket]
      · intro t hle
        simp [wAlt, hle]
      · intro t hle hev
        match t with
        | 0 | 2 => rfl
        | 1 | 3 => simp at hev
        | 4 => exact heq
        | n + 5 => omega

#print axioms pulseControllerFailsAtDeadline
#print axioms sensCharacterization
#print axioms deadlineGuarantee_iff_isAllowedThree
#print axioms noQuestionGuaranteesStrictEarlyWarning
end IsolatedPulseNecessity
