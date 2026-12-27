-- Synthesis 10 & 11 Record-Local Certainty, Empty-Support Refusal, and History-Set Soundness
-- Core Lean 4 (`0` `sorry`, `0` custom axioms; verified on Lean `4.19.0` & `4.33.0-rc2`).

namespace Synthesis10RecordCertainty

variable {X R Y : Type}

/-- Value `y` is realizable on record `z` under `(record, f)` iff some history `x` maps to `z` with `f x = y`. -/
def PossibleOnRecord (record : X → R) (f : X → Y) (z : R) (y : Y) : Prop :=
  ∃ x : X, record x = z ∧ f x = y

/-- Exact singleton certainty on record `z`: nonempty support AND unique answer across fiber `{x | record x = z}`. -/
def RecordCertainSingleton (record : X → R) (f : X → Y) (z : R) : Prop :=
  ∃ y : Y, PossibleOnRecord record f z y ∧ ∀ b : Y, PossibleOnRecord record f z b → b = y

/-- Theorem 1: Singleton certainty holds iff `z` is reachable AND `f` is constant on fiber `z`. -/
theorem singleton_iff_nonempty_and_fiber_const
    (record : X → R) (f : X → Y) (z : R) :
    RecordCertainSingleton record f z ↔
      (∃ x : X, record x = z) ∧
      (∀ u v : X, record u = z → record v = z → f u = f v) := by
  constructor
  · rintro ⟨y, ⟨x, hx, _⟩, huniq⟩
    refine ⟨⟨x, hx⟩, ?_⟩
    intro u v hu hv
    have hyu : f u = y := huniq (f u) ⟨u, hu, rfl⟩
    have hyv : f v = y := huniq (f v) ⟨v, hv, rfl⟩
    exact hyu.trans hyv.symm
  · rintro ⟨⟨x0, hx0⟩, hconst⟩
    refine ⟨f x0, ⟨x0, hx0, rfl⟩, ?_⟩
    rintro b ⟨u, hu, rfl⟩
    exact hconst u x0 hu hx0

/-- Theorem 2: Any record-local collision (`record u = z`, `record v = z`, `f u ≠ f v`) refutes certainty at `z`. -/
theorem local_collision_refutes_singleton
    (record : X → R) (f : X → Y) (z : R)
    (u v : X) (hu : record u = z) (hv : record v = z) (hne : f u ≠ f v) :
    ¬ RecordCertainSingleton record f z := by
  intro hsing
  have hconst := (singleton_iff_nonempty_and_fiber_const record f z).mp hsing |>.2
  exact hne (hconst u v hu hv)

/-- Theorem 3: An unreachable record (`¬ ∃ x, record x = z`) is NEVER certain — even for constant `f = 0`! -/
theorem unreachable_record_not_singleton_even_for_const_zero
    (record : X → R) (z : R) (hunreach : ¬ ∃ x : X, record x = z) :
    ¬ RecordCertainSingleton record (fun _ => (0 : Nat)) z := by
  intro hsing
  exact hunreach ((singleton_iff_nonempty_and_fiber_const record (fun _ => (0 : Nat)) z).mp hsing |>.1)

/-- Theorem 4: A global collision on ANOTHER record `z_other ≠ z_queried` does NOT witness ambiguity on `z_queried`! -/
theorem global_collision_insufficient_for_local_ambiguity :
    ∃ (record : Fin 3 → Bool) (f : Fin 3 → Bool) (u v : Fin 3),
      record u = record v ∧
      f u ≠ f v ∧
      record u ≠ true ∧
      RecordCertainSingleton record f true := by
  let recFn : Fin 3 → Bool
    | ⟨0, _⟩ => false
    | ⟨1, _⟩ => false
    | ⟨2, _⟩ => true
  let qFn : Fin 3 → Bool
    | ⟨0, _⟩ => false
    | ⟨1, _⟩ => true
    | ⟨2, _⟩ => true
  refine ⟨recFn, qFn, ⟨0, by decide⟩, ⟨1, by decide⟩, rfl, by decide, by decide, ?_⟩
  refine ⟨true, ⟨⟨2, by decide⟩, rfl, rfl⟩, ?_⟩
  intro b hb
  rcases hb with ⟨w, hw, rfl⟩
  match w with
  | ⟨0, _⟩ => cases hw
  | ⟨1, _⟩ => cases hw
  | ⟨2, _⟩ => rfl

/-- Restricted possibility predicate over a candidate history subset `S : X → Prop`. -/
def PossibleInSet (S : X → Prop) (record : X → R) (f : X → Y) (z : R) (y : Y) : Prop :=
  ∃ x : X, S x ∧ record x = z ∧ f x = y

def SingletonInSet (S : X → Prop) (record : X → R) (f : X → Y) (z : R) : Prop :=
  ∃ y : Y, PossibleInSet S record f z y ∧ ∀ b : Y, PossibleInSet S record f z b → b = y

/-- Theorem 5: Omitting true histories (`S_sub ⊆ S_true`) can manufacture FALSE certainty! -/
theorem subset_histories_can_manufacture_false_certainty :
    ∃ (S_sub S_true : Bool → Prop) (record : Bool → Unit) (f : Bool → Bool),
      (∀ x, S_sub x → S_true x) ∧
      SingletonInSet S_sub record f () ∧
      ¬ SingletonInSet S_true record f () := by
  let sSub : Bool → Prop := fun x => x = false
  let sTrue : Bool → Prop := fun _ => True
  let recU : Bool → Unit := fun _ => ()
  let fId : Bool → Bool := fun x => x
  refine ⟨sSub, sTrue, recU, fId, ?_, ?_, ?_⟩
  · intro _ _; trivial
  · refine ⟨false, ⟨false, rfl, rfl, rfl⟩, ?_⟩
    rintro b ⟨x, hx, _, rfl⟩
    exact hx
  · rintro ⟨y, _, huniq⟩
    have h0 : false = y := huniq false ⟨false, trivial, rfl, rfl⟩
    have h1 : true = y := huniq true ⟨true, trivial, rfl, rfl⟩
    have hfalse : false = true := h0.trans h1.symm
    cases hfalse

/-- Theorem 6: A sound superset (`S_true ⊆ S_sup`) cannot change a singleton answer on a true-reachable record! -/
theorem superset_histories_singleton_is_sound
    (S_true S_sup : X → Prop) (record : X → R) (f : X → Y) (z : R)
    (hsub : ∀ x : X, S_true x → S_sup x)
    (x_true : X) (hx_true : S_true x_true) (hrec_true : record x_true = z)
    (y_cert : Y)
    (hsup_uniq : ∀ b : Y, PossibleInSet S_sup record f z b → b = y_cert) :
    f x_true = y_cert ∧ SingletonInSet S_true record f z := by
  have hfx : f x_true = y_cert :=
    hsup_uniq (f x_true) ⟨x_true, hsub x_true hx_true, hrec_true, rfl⟩
  refine ⟨hfx, ⟨y_cert, ⟨x_true, hx_true, hrec_true, hfx⟩, ?_⟩⟩
  rintro b ⟨u, hu_true, hu_rec, rfl⟩
  exact hsup_uniq (f u) ⟨u, hsub u hu_true, hu_rec, rfl⟩

end Synthesis10RecordCertainty
