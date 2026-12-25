import Recovery

namespace Warning
open Recovery
set_option autoImplicit false

/- The real sequence is all false. The alternative has one true answer at 2.
The wire predicts it twice and reports false at 2. Both worlds have the same
first two answers. A single nominal error explains this entire wire. -/
def alt (t : Nat) : Bool := decide (t = 2)
def wire (t : Nat) : Packet :=
  if t = 0 then ⟨false,false,true⟩ else
  if t = 1 then ⟨false,true,false⟩ else ⟨false,false,false⟩

def Valid (y : Nat → Bool) (p : Nat → Packet) : Prop :=
  ∃ f : Nat → Bool, (∀ n, f n = true → cooldown f n = 0) ∧
    (∀ n, f n = false → p n = ⟨y n,y (n+1),y (n+2)⟩)

theorem twin : Valid alt wire := by
  refine ⟨alt, ?_, ?_⟩
  · intro n hn
    have : n = 2 := of_decide_eq_true hn
    subst n
    rfl
  · intro n hn
    match n with
    | 0 | 1 => rfl
    | 2 => contradiction
    | n+3 =>
      simp [wire, alt]

theorem twoFaults (n : Nat) :
    wire n = ⟨false,false,false⟩ ↔ 2 ≤ n := by
  match n with
  | 0 | 1 => decide
  | n+2 => simp [wire]

-- Even access to all future reports does not rescue a sound packet-only alarm.
theorem noWarning (alarm : (Nat → Packet) → Nat → Bool)
    (sound : ∀ y p, y 0 = false → y 1 = false → Valid y p → ∀ i, alarm p i = false) :
    (∀ i, alarm wire i = false) ∧
    output (trajectory (.pair false false) wire 2) (wire 2) = true := by
  exact ⟨sound alt wire rfl rfl twin, rfl⟩

/- Local parity certificate. True triples abc, bcd, cde. Only the
reported copies of c in packets zero and one are flipped. An admissible
explanation must agree on two of three packets. The probe at local
tick 0 or 1 returns equality of the last two true answers. -/
def agrees (a b c d e A B C D E : Bool) : Prop :=
  let p := (A = a ∧ B = b ∧ C = !c)
  let q := (B = b ∧ C = !c ∧ D = d)
  let r := (C = c ∧ D = d ∧ E = e)
  (p ∧ q) ∨ (p ∧ r) ∨ (q ∧ r)

theorem parityVeto (a b c d e A B C D E : Bool)
    (h : agrees a b c d e A B C D E)
    (trusted : (B == C) = (b == c) ∨ (C == D) = (c == d)) : False := by
  unfold agrees at h
  dsimp only at h
  rcases h with ⟨⟨_, hb, hc⟩, _, _, hd⟩ | ⟨⟨_, _, hc⟩, h', _⟩ | ⟨⟨_, hc, _⟩, h', _⟩
  · subst B C D
    cases b <;> cases c <;> cases d <;> simp at trusted
  · subst C
    cases c <;> contradiction
  · subst C
    cases c <;> contradiction

#print axioms noWarning
#print axioms parityVeto
end Warning
