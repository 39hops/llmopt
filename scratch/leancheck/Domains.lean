import Std

namespace Domains

-- A button can have many possible local effects. Each observation constrains
-- only the effect of the button used on that observation, conditional on a code.
variable {B E C O : Type}

def Fits (base : C → B → E → Prop) (button : O → B) (ok : C → O → E → Prop)
    (c : C) (obs : List O) (b : B) (e : E) : Prop :=
  base c b e ∧ ∀ q ∈ obs, button q = b → ok c q e

theorem update (base : C → B → E → Prop) (button : O → B) (ok : C → O → E → Prop)
    (c : C) (obs : List O) (q : O) (b : B) (e : E) :
    Fits base button ok c (q :: obs) b e ↔
    Fits base button ok c obs b e ∧ (button q = b → ok c q e) := by
  constructor
  · rintro ⟨hb,ha⟩
    exact ⟨⟨hb, fun x hx => ha x (List.mem_cons_of_mem q hx)⟩, ha q (by simp)⟩
  · rintro ⟨⟨hb,ha⟩,hq⟩
    refine ⟨hb, ?_⟩
    intro x hx
    rcases List.mem_cons.mp hx with h|h
    · subst x
      exact hq
    · exact ha x h

theorem survives (base : C → B → E → Prop) (button : O → B) (ok : C → O → E → Prop)
    (c : C) (obs : List O) :
    (∃ f : B → E, (∀ b, base c b (f b)) ∧ ∀ q ∈ obs, ok c q (f (button q))) ↔
    (∀ b, ∃ e, Fits base button ok c obs b e) := by
  constructor
  · rintro ⟨f,hb,ha⟩ b
    refine ⟨f b,hb b,?_⟩
    intro q hq h
    rw [← h]
    exact ha q hq
  · intro h
    let f := fun b => Classical.choose (h b)
    have hf : ∀ b, Fits base button ok c obs b (f b) := fun b => Classical.choose_spec (h b)
    exact ⟨f, fun b => (hf b).1, fun q hq => (hf (button q)).2 q hq rfl⟩

#print axioms update
#print axioms survives
end Domains
