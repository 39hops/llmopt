import RealWidth

/-!
# Fixed class priorities preserve the minimum width

The comparison is lexicographic in (score, priority), with larger better.
Priorities are fixed across inputs. Equal priorities cannot resolve a tie.
All statements use exact real arithmetic.
-/
namespace PriorityWidth
open RealWidth

private theorem common {n : ℕ} (P : Fin n → ℝ → Prop)
    (h : ∀ i, ∃ b : ℝ, 0 < b ∧ ∀ e, 0 < e → e < b → P i e) :
    ∃ b : ℝ, 0 < b ∧ ∀ e, 0 < e → e < b → ∀ i, P i e := by
  suffices H : ∀ l : List (Fin n), ∃ b : ℝ, 0 < b ∧
      ∀ e, 0 < e → e < b → ∀ i ∈ l, P i e by
    obtain ⟨b,hb,k⟩ := H (List.finRange n)
    exact ⟨b,hb,fun e he lt i => k e he lt i (List.mem_finRange i)⟩
  intro l
  induction l with
  | nil => exact ⟨1, one_pos, by simp⟩
  | cons i l ih =>
    obtain ⟨b,hb,k⟩ := h i
    obtain ⟨c,hc,r⟩ := ih
    refine ⟨min b c,lt_min hb hc,?_⟩
    intro e he lt j hj
    obtain ⟨u,v⟩ := lt_min_iff.mp lt
    rcases List.mem_cons.mp hj with eq|mem
    · subst j; exact k e he u
    · exact r e he v j mem

private theorem one_comparison (x y u v : ℝ)
    (ok : x < y ∨ (x = y ∧ u < v)) :
    ∃ b : ℝ, 0 < b ∧ ∀ e, 0 < e → e < b → x + e*u < y + e*v := by
  rcases ok with h|⟨rfl,h⟩
  · by_cases p : v < u
    · have pos := sub_pos.mpr p
      refine ⟨(y-x)/(u-v),div_pos (sub_pos.mpr h) pos,?_⟩
      intro e _ he
      have k := (lt_div_iff₀ pos).mp he
      rw [mul_sub] at k
      grind
    · exact ⟨1,one_pos,fun _ he _ => add_lt_add_of_lt_of_le h
        (mul_le_mul_of_nonneg_left (le_of_not_gt p) he.le)⟩
  · exact ⟨1,one_pos,fun _ he _ => add_lt_add_right (mul_lt_mul_of_pos_left h he) _⟩

/-- One uniform perturbation works across an arbitrary finite score table.
The only modification is adding the same offset to a given class everywhere. -/
theorem strictify {n m p : ℕ} (S : Fin n → Fin m → Fin p → ℝ)
    (T : Fin n → Fin m → Fin p) (r : Fin p → ℝ)
    (ok : ∀ a b c, c ≠ T a b → S a b c < S a b (T a b) ∨
      (S a b c = S a b (T a b) ∧ r c < r (T a b))) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ e, 0 < e → e < δ → ∀ a b c, c ≠ T a b →
      S a b c + e*r c < S a b (T a b) + e*r (T a b) := by
  apply common
  intro a
  apply common
  intro b
  apply common
  intro c
  by_cases eq : c = T a b
  · exact ⟨1,one_pos,fun _ _ _ ne => False.elim (ne eq)⟩
  obtain ⟨δ,hδ,h⟩ := one_comparison _ _ _ _ (ok a b c eq)
  exact ⟨δ,hδ,fun e he k _ => h e he k⟩

variable {p d : ℕ}

def priorityWins (r : Fin p → ℝ) (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) : Prop :=
  ∀ a b c : Fin p, c ≠ a+b →
    score U V W β a b c < score U V W β a b (a+b) ∨
    (score U V W β a b c = score U V W β a b (a+b) ∧ r c < r (a+b))

/-- Preserve the hidden representation, width and readout weights exactly. -/
theorem bias_only (r : Fin p → ℝ) (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ)
    (h : priorityWins r U V W β) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ e, 0 < e → e < δ →
      wins U V W (fun c => β c + e*r c) := by
  obtain ⟨δ,pos,k⟩ := strictify (score U V W β) (fun a b => a+b) r h
  refine ⟨δ,pos,?_⟩
  intro e he le a b c ne
  have z := k e he le a b c ne
  unfold score at z ⊢
  rw [add_right_comm (β c) (e*r c),add_right_comm (β (a+b)) (e*r (a+b))]
  exact z

theorem spectrum (p d : ℕ) (hp : 3 ≤ p) (r : Fin p → ℝ) :
    (∃ (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ), priorityWins r U V W β) ↔ 3 ≤ d := by
  rw [← RealWidth.spectrum p d hp]
  constructor
  · rintro ⟨U,V,W,β,h⟩
    obtain ⟨δ,pos,k⟩ := bias_only r U V W β h
    exact ⟨U,V,W,_,k (δ/2) (half_pos pos) (half_lt_self pos)⟩
  · rintro ⟨U,V,W,β,h⟩
    exact ⟨U,V,W,β,fun a b c ne => .inl (h a b c ne)⟩

/-- First maximum in increasing class-index order. -/
def firstWins (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) : Prop :=
  ∀ a b c : Fin p, c ≠ a+b →
    score U V W β a b c < score U V W β a b (a+b) ∨
    (score U V W β a b c = score U V W β a b (a+b) ∧ (a+b).val < c.val)

theorem first_spectrum (p d : ℕ) (hp : 3 ≤ p) :
    (∃ (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ), firstWins U V W β) ↔ 3 ≤ d := by
  simpa only [firstWins,priorityWins,neg_lt_neg_iff,Nat.cast_lt] using
    spectrum p d hp (fun c => -(c.val : ℝ))

/-- A weak maximum is always available at width zero. -/
theorem zero_weak (p : ℕ) :
    ∃ (U V W : Fin p → Fin 0 → ℝ) (β : Fin p → ℝ),
      ∀ a b c, score U V W β a b c ≤ score U V W β a b (a+b) := by
  let Z : Fin p → Fin 0 → ℝ := fun _ _ => 0
  exact ⟨Z,Z,Z,(fun _ => 0),fun _ _ _ => le_refl _⟩

/-- Identical architecture, now with the lowest-index rule. -/
theorem no_zero_first (p : ℕ) (hp : 3 ≤ p) :
    ¬ ∃ (U V W : Fin p → Fin 0 → ℝ) (β : Fin p → ℝ), firstWins U V W β :=
  fun h => (by decide : ¬ 3 ≤ (0 : ℕ)) ((first_spectrum p 0 hp).mp h)

end PriorityWidth
#print PriorityWidth.firstWins
#check PriorityWidth.spectrum
#check PriorityWidth.first_spectrum
#print axioms PriorityWidth.strictify
#print axioms PriorityWidth.bias_only
#print axioms PriorityWidth.spectrum
#print axioms PriorityWidth.first_spectrum
#print axioms PriorityWidth.zero_weak
#print axioms PriorityWidth.no_zero_first
