import ClockWidth

namespace ClockWidth
set_option autoImplicit false

variable {A S : Type}

def walkA (d : Nat → S → A → S) : Nat → S → List A → S
  | _, s, [] => s
  | t, s, x::xs => walkA d (t+1) (d t s x) xs

def TimedA (n : Nat) (F : List A → Bool) (w : Nat) : Prop :=
  ∃ (Q : Type) (_ : Fits Q w) (d : Nat → Q → A → Q) (s : Q) (out : Q → Bool),
    ∀ x : List A, x.length = n → out (walkA d 0 s x) = F x

def FixedA (n : Nat) (F : List A → Bool) (m : Nat) : Prop :=
  ∃ (Q : Type) (_ : Fits Q m) (d : Q → A → Q) (s : Q) (out : Q → Bool),
    ∀ x : List A, x.length = n → out (x.foldl d s) = F x

def project (π : A → Bool) (F : Task) (xs : List A) := F (xs.map π)

theorem decode (π : A → Bool) (e : Bool → A) (he : ∀ b, π (e b) = b)
    (F : Task) (xs : List Bool) : project π F (xs.map e) = F xs := by
  have idmap : π ∘ e = id := funext he
  simp [project, List.map_map, idmap]

theorem timedBudget (π : A → Bool) (e : Bool → A) (he : ∀ b, π (e b) = b)
    (F : Task) (n w : Nat) : TimedA n (project π F) w ↔ Timed n F w := by
  constructor
  · rintro ⟨Q, fits, d, s, out, h⟩
    let b := fun t q x => d t q (e x)
    have sim (t : Nat) (q : Q) (xs : List Bool) :
        walk b t q xs = walkA d t q (xs.map e) := by
      induction xs generalizing t q with
      | nil => rfl
      | cons x xs ih => exact ih (t+1) (b t q x)
    refine ⟨Q, fits, b, s, out, ?_⟩
    intro xs hx
    rw [sim, h _ (by simpa using hx), decode π e he]
  · rintro ⟨Q, fits, d, s, out, h⟩
    let a := fun t q x => d t q (π x)
    have sim (t : Nat) (q : Q) (xs : List A) :
        walkA a t q xs = walk d t q (xs.map π) := by
      induction xs generalizing t q with
      | nil => rfl
      | cons x xs ih => exact ih (t+1) (a t q x)
    refine ⟨Q, fits, a, s, out, ?_⟩
    intro xs hx
    rw [sim]
    exact h _ (by simpa using hx)

theorem fixedBudget (π : A → Bool) (e : Bool → A) (he : ∀ b, π (e b) = b)
    (F : Task) (n m : Nat) : FixedA n (project π F) m ↔ Fixed n F m := by
  constructor
  · rintro ⟨Q, fits, d, s, out, h⟩
    let b := fun q x => d q (e x)
    have sim (q : Q) (xs : List Bool) : run b q xs = (xs.map e).foldl d q := by
      induction xs generalizing q with
      | nil => rfl
      | cons x xs ih => exact ih (b q x)
    refine ⟨Q, fits, b, s, out, ?_⟩
    intro xs hx
    rw [sim, h _ (by simpa using hx), decode π e he]
  · rintro ⟨Q, fits, d, s, out, h⟩
    let a := fun q x => d q (π x)
    have sim (q : Q) (xs : List A) : xs.foldl a q = run d q (xs.map π) := by
      induction xs generalizing q with
      | nil => rfl
      | cons x xs ih => exact ih (a q x)
    refine ⟨Q, fits, a, s, out, ?_⟩
    intro xs hx
    rw [sim]
    exact h _ (by simpa using hx)

theorem extendedWitness (π : A → Bool) (e : Bool → A) (he : ∀ b, π (e b) = b)
    (n w : Nat) (hw : 2 ≤ w) :
    ∃ F : List A → Bool, TimedA n F w ∧ ∀ m, FixedA n F m → n+1 ≤ 3*m := by
  obtain ⟨F, h, lo⟩ := (questionThree n w hw).1
  exact ⟨project π F, (timedBudget π e he F n w).mpr h,
    fun m t => lo m ((fixedBudget π e he F n m).mp t)⟩

#print axioms timedBudget
#print axioms fixedBudget
#print axioms extendedWitness
end ClockWidth
