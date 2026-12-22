import Std
/-!
# Exact hidden width of modular addition for every modulus at least three

Public theorem  Universal.universal_width
Model           Universal.Model, Universal.Model.CorrectAt
Scalar domain   Any linearly ordered commutative ring as specified below

The first namespace includes the previously proved independent Fin 5 argument.
The Universal namespace proves prime rigidity by a tiling, a reflection count,
the Fin 4 and Fin 3 cases, subgroup restriction, and the uniform construction.
Only Lean's standard library is needed.
-/


/- ========== AB12_Mod5 ========== -/

/-!
# AB12 • Exact width of one-hidden-layer modular addition at modulus five
Lean 4.33.0-rc2. Only the Lean standard library is used.

Read Model.CorrectAt and minimum_width_five for the public statement.
Net.Correct is the equivalent two-unit formulation, with hidden biases folded in.
The generic projection proof is at the beginning. Finite step witnesses for both
orientations are in the Cases section. The proof requires no external data.
-/

/- ========== Projection ========== -/

/-!
The projected ordering lemma over any linearly ordered commutative ring.
No ratios are required. The coefficient of the first coordinate is positive
after choosing the sign of that coordinate uniformly for the given anchor.
-/
namespace AB12
open Std Lean.Grind
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

/-- The normalized version from Section 2, with both signs explicit. -/
theorem reverse_shift (x y u v lp lm s eta : R)
    (f : 0 < eta * ((x - lp*s*y) - (u - lp*s*v)))
    (g : 0 < eta * ((u - lm*s*v) - (x - lm*s*y))) :
    0 < eta * (lp - lm) * s * (v - y) := by
  grind

/-- Clear denominators. x,y are the old endpoint, u,v the new.
The two inequalities concern the same edge viewed in reverse directions. -/
theorem determinant (a b c d x y u v : R) (p : 0 < a) (q : 0 < c)
    (f : a*u + b*v < a*x + b*y) (g : c*x + d*y < c*u + d*v) :
    0 < (c*b-a*d)*(y-v) := by
  have hf := OrderedRing.mul_lt_mul_of_pos_left f q
  have hg := OrderedRing.mul_lt_mul_of_pos_left g p
  grind

/-- Two steps with a common determinant have identical strict orientation.
A tied determinant is impossible even for a single eligible step. -/
theorem common_sign {D y v z w : R}
    (p : 0 < D*(y-v)) (q : 0 < D*(z-w)) :
    (v < y ∧ w < z) ∨ (y < v ∧ z < w) := by
  have h := OrderedRing.mul_pos_iff.mp p
  have i := OrderedRing.mul_pos_iff.mp q
  grind

theorem nonzero_det {D y v : R} (p : 0 < D*(y-v)) : D ≠ 0 := by
  have h := OrderedRing.mul_pos_iff.mp p
  grind

/-- The unchanged operand and the bias cancel in one comparison. -/
theorem cancel_fixed {a b x y u v r t bias : R}
    (ha : 0 < a*(x+r) + b*(y+t) + bias)
    (hb : a*(u+r) + b*(v+t) + bias < 0) :
    a*u + b*v < a*x + b*y := by
  grind

variable [DecidableLE R]

def relu (x : R) : R := if 0 ≤ x then x else 0

theorem le_relu (x : R) : x ≤ relu x := by unfold relu; split <;> grind
omit [IsLinearOrder R] [OrderedRing R] in
theorem relu_pos_eq {x : R} (p : 0 < x) : relu x = x := by
  simp [relu, le_of_lt p]
omit [LawfulOrderLT R] [LT R] [OrderedRing R] in
theorem relu_zero {x : R} (p : x ≤ 0) : relu x = 0 := by
  unfold relu; split <;> grind

theorem relu_mono {x y : R} (p : x ≤ y) : relu x ≤ relu y := by
  unfold relu; split <;> split <;> grind

/-- Type B. The higher class beats a lower one on the full anchor.
On a losing cell the unclipped affine score is no larger. -/
theorem typeB_loss {a b x y t : R} (pa : 0 < a) (pb : 0 < b)
    (h : a*relu x+b*relu y+t < 0) : a*x+b*y+t < 0 := by
  have p := OrderedRing.mul_le_mul_of_nonneg_left (le_relu x) (le_of_lt pa)
  have q := OrderedRing.mul_le_mul_of_nonneg_left (le_relu y) (le_of_lt pb)
  grind

/-- Type A. The first readout weight of the anchor is smaller, so
we use -X. A positive bias gap forces X > 0 on each rival cell. -/
theorem typeA_loss {a b x y t : R} (pb : 0 < b) (pt : 0 < t)
    (h : a*(-relu x)+b*relu y+t < 0) :
    0 < x ∧ a*(-x)+b*y+t < 0 := by
  have q := OrderedRing.mul_le_mul_of_nonneg_left (le_relu y) (le_of_lt pb)
  have hy : 0 ≤ relu y := by unfold relu; split <;> grind
  have hp := OrderedRing.mul_nonneg (le_of_lt pb) hy
  by_cases hx : 0 < x
  · rw [relu_pos_eq hx] at h
    grind
  · rw [relu_zero (show x ≤ 0 by grind)] at h
    grind
end AB12

/- ========== Network ========== -/

namespace AB12
open Std Lean.Grind

/-- Axis false selects the row table, true selects the column table. -/
structure Net (I R : Type) where
  X : Bool → I → R
  Y : Bool → I → R
  w : I → R
  z : I → R
  bias : I → R

namespace Net
variable {I R : Type} [Add I]
  [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]
  [DecidableLE R] (N : Net I R)

def rawX (t : Bool) (a b : I) := N.X t a + N.X (!t) b
def rawY (t : Bool) (a b : I) := N.Y t a + N.Y (!t) b
def full (t : Bool) (a b : I) := 0 < N.rawX t a b ∧ 0 < N.rawY t a b
def score (t : Bool) (a b j : I) :=
  N.w j * relu (N.rawX t a b) + N.z j * relu (N.rawY t a b) + N.bias j
def Correct : Prop := ∀ a b j : I, a+b ≠ j →
  N.score false a b j < N.score false a b (a+b)

def higher (c j : I) := N.w j < N.w c ∧ N.z j < N.z c
/-- rev=true is Type A (anchor has smaller w and larger bias).
rev=false is Type B (anchor has both larger weights). -/
def eligible (rev : Bool) (c j : I) : Prop :=
  if rev then N.w c < N.w j ∧ N.z j < N.z c ∧ N.bias j < N.bias c
  else N.higher c j

def A (rev : Bool) (c j : I) := if rev then N.w j - N.w c else N.w c - N.w j
def B (c j : I) := N.z c - N.z j
def xx (rev t : Bool) (a : I) := if rev then - N.X t a else N.X t a
def G (rev : Bool) (c j : I) (t : Bool) (a b : I) :=
  N.A rev c j * (N.xx rev t a + N.xx rev (!t) b) +
  N.B c j * (N.Y t a + N.Y (!t) b) + (N.bias c - N.bias j)
def det (r : Bool) (c j k : I) := N.A r c k * N.B c j - N.A r c j * N.B c k

omit [Add I] [DecidableLE R] in
theorem gap_pos {r : Bool} {c j : I} (e : N.eligible r c j) : 0 < N.A r c j := by
  cases r <;> simp [eligible,higher,A] at * <;> grind

omit [Add I] in
theorem win_full {r t : Bool} {a b c j : I} (hf : N.full t a b)
    (h : N.score t a b j < N.score t a b c) : 0 < N.G r c j t a b := by
  unfold score at h
  rw [relu_pos_eq hf.1, relu_pos_eq hf.2] at h
  unfold rawX rawY at h
  cases r <;> simp [G,A,B,xx] <;> grind

omit [Add I] in
theorem loss_raw {r t : Bool} {a b c j : I} (e : N.eligible r c j)
    (h : N.score t a b c < N.score t a b j) : N.G r c j t a b < 0 := by
  unfold score at h
  cases r
  · change N.higher c j at e
    have hw : 0 < N.w c - N.w j := by have := e.1; grind
    have hz : 0 < N.z c - N.z j := by have := e.2; grind
    have g := typeB_loss (x := N.rawX t a b) (y := N.rawY t a b)
      (t := N.bias c - N.bias j) hw hz (by grind)
    exact g
  · change N.w c < N.w j ∧ N.z j < N.z c ∧ N.bias j < N.bias c at e
    have hz : 0 < N.z c - N.z j := by grind
    have hb : 0 < N.bias c - N.bias j := by grind
    have g := (typeA_loss (a := N.w j - N.w c) (x := N.rawX t a b) (y := N.rawY t a b)
      hz hb (by grind)).2
    unfold rawX rawY at g
    simp [G,A,B,xx]
    grind

omit [Add I] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem score_swap (a b j : I) : N.score true a b j = N.score false b a j := by
  simp [score,rawX,rawY,Semiring.add_comm]

omit [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem wins (ok : N.Correct) (comm : ∀ a b : I, a+b = b+a)
    {t : Bool} {a b c j : I} (eq : a+b=c) (ne : c ≠ j) :
    N.score t a b j < N.score t a b c := by
  subst c
  cases t
  · exact ok a b j ne
  · rw [score_swap, score_swap, comm a b]
    exact ok b a j (by rw [comm b a]; exact ne)

omit [Add I] [DecidableLE R] in
theorem eligible_ne {r : Bool} {c j : I} (e : N.eligible r c j) : c ≠ j := by
  intro h
  subst j
  cases r <;> simp [eligible,higher] at e <;> grind

/-- A rectangle of two full anchor cells and two rival cells forces a
signed determinant. The same det is used on either operand. -/
theorem edge (ok : N.Correct) (comm : ∀ a b : I, a+b = b+a)
    {r t : Bool} {a u b v c j k : I}
    (ej : N.eligible r c j) (ek : N.eligible r c k)
    (ab : a+b=c) (uv : u+v=c) (ub : u+b=j) (av : a+v=k)
    (ha : N.full t a b) (hu : N.full t u v) :
    0 < N.det r c j k * (N.Y t a - N.Y t u) := by
  have cj := N.eligible_ne ej
  have ck := N.eligible_ne ek
  have f := cancel_fixed (N.win_full (r := r) ha (N.wins ok comm ab cj))
    (N.loss_raw ej (N.wins ok comm ub (Ne.symm cj)))
  have g := cancel_fixed (N.win_full (r := r) hu (N.wins ok comm uv ck))
    (N.loss_raw ek (N.wins ok comm av (Ne.symm ck)))
  exact determinant _ _ _ _ _ _ _ _ (N.gap_pos ej) (N.gap_pos ek) f g

end Net
end AB12

/- ========== Five ========== -/

namespace AB12
open Std Lean.Grind
abbrev I5 := Fin 5
theorem comm5 : ∀ a b : I5, a+b=b+a := by decide
theorem diff5 : ∀ a u b : I5, u ≠ a → u+b ≠ a+b := by decide

/-- Shape of the first coordinate as a rank table. false,false is
the normalized row order. true,true is the reflected column order. -/
def rank (mirror t : Bool) (i : I5) : Nat :=
  match mirror,t with
  | false,false => (#[0,4,1,2,3] : Array Nat)[i.val]!
  | false,true  => i.val
  | true,false  => (#[0,4,3,2,1] : Array Nat)[i.val]!
  | true,true   => (#[0,3,2,1,4] : Array Nat)[i.val]!

def last (t : Bool) : I5 := if t then 4 else 1

/-- A cell has an earlier or later neighbor with a nonzero label. -/
def neighbor (m t : Bool) (a b : I5) (earlier : Bool) : Prop :=
  (∃ u : I5, u+b ≠ 0 ∧
    (if earlier then rank m t u < rank m t a else rank m t a < rank m t u)) ∨
  (∃ v : I5, a+v ≠ 0 ∧
    (if earlier then rank m (!t) v < rank m (!t) b else rank m (!t) b < rank m (!t) v))
instance (m t : Bool) (a b : I5) (earlier : Bool) : Decidable (neighbor m t a b earlier) := by
  unfold neighbor; infer_instance

def safe (m t : Bool) (a b : I5) : Prop :=
  neighbor m t a b true ∧ neighbor m t a b false
instance (m t : Bool) (a b : I5) : Decidable (safe m t a b) := by unfold safe; infer_instance

/-- For each of the four cases, search for two opposite steps with identical
rival labels. A step is represented by its starting residue. -/
def step (m t : Bool) (c d a : I5) : Prop :=
  safe m t a (c-a) ∧ safe m t (a+d) (c-(a+d))
instance (m t : Bool) (c d a : I5) : Decidable (step m t c d a) := by unfold step; infer_instance

def clash (m t : Bool) (c d i j : I5) : Prop :=
  c+d ≠ 0 ∧ c-d ≠ 0 ∧ c+d ≠ c ∧ c-d ≠ c ∧
  step m t c d i ∧ step m t c d j ∧
  rank m t i < rank m t (i+d) ∧ rank m t (j+d) < rank m t j
instance (m t : Bool) (c d i j : I5) : Decidable (clash m t c d i j) := by
  unfold clash; infer_instance

def ranks4 (m t : Bool) (e d : I5) : List Nat :=
  [rank m t (e+d),rank m t (e+d+d),rank m t (e+d+d+d),rank m t (e+d+d+d+d)]

theorem four_lists :
    ranks4 false false 2 1 = [2,3,0,4] ∧
    ranks4 false false 0 2 = [1,3,4,2] ∧
    ranks4 false false 4 1 = [0,4,1,2] ∧
    ranks4 false false 1 2 = [2,0,1,3] := by decide

theorem shifts5 : ∀ (a c d : I5),
    a+(c-a)=c ∧ (a+d)+(c-(a+d))=c ∧
    (a+d)+(c-a)=c+d ∧ a+(c-(a+d))=c-d := by decide

namespace Net
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R] (N : Net I5 R)

def opposites : Prop := ∀ t a u, N.X t a < N.X t u ↔ N.Y t u < N.Y t a
def frame : Prop := ∀ t a, (a ≠ 0 → N.X t 0 < N.X t a) ∧
  (a ≠ last t → N.X t a < N.X t (last t))
def top : Prop := ∀ j, j ≠ 0 → N.higher 0 j
def second (c : I5) : Prop := c ≠ 0 ∧ ∀ j, j ≠ 0 → j ≠ c → N.higher c j
def ranked (m : Bool) : Prop :=
  ∀ t i j, rank m t i < rank m t j → N.X t i < N.X t j

omit [DecidableLE R] in
theorem higher_ne {c j : I5} (h : N.higher c j) : c ≠ j :=
  N.eligible_ne (r := false) h

theorem axis_full (ok : N.Correct) (opp : N.opposites)
    {t : Bool} {a b u : I5} (dom : N.higher (a+b) (u+b)) :
    (N.X t u < N.X t a → 0 < N.rawX t a b) ∧
    (N.X t a < N.X t u → 0 < N.rawY t a b) := by
  have ne := N.higher_ne dom
  have ha : N.score t a b (u+b) < N.score t a b (a+b) := N.wins ok comm5 rfl ne
  have hu : N.score t u b (a+b) < N.score t u b (u+b) := N.wins ok comm5 rfl (Ne.symm ne)
  unfold score at ha hu
  constructor
  · intro le
    have y := (opp t u a).mp le
    by_cases hh : 0 < N.rawX t a b
    · exact hh
    have xx : N.rawX t u b ≤ 0 := by unfold rawX at *; grind
    have yy := relu_mono (show N.rawY t a b ≤ N.rawY t u b by unfold rawY; grind)
    have hh' : N.rawX t a b ≤ 0 := by grind
    rw [relu_zero hh'] at ha
    rw [relu_zero xx] at hu
    have := OrderedRing.mul_nonneg (show 0 ≤ N.z (a+b)-N.z (u+b) by have := dom.2; grind)
      (show 0 ≤ relu (N.rawY t u b)-relu (N.rawY t a b) by grind)
    grind
  · intro le
    have y := (opp t a u).mp le
    by_cases hh : 0 < N.rawY t a b
    · exact hh
    have yy : N.rawY t u b ≤ 0 := by unfold rawY at *; grind
    have xx := relu_mono (show N.rawX t a b ≤ N.rawX t u b by unfold rawX; grind)
    have hh' : N.rawY t a b ≤ 0 := by grind
    rw [relu_zero hh'] at ha
    rw [relu_zero yy] at hu
    have := OrderedRing.mul_nonneg (show 0 ≤ N.w (a+b)-N.w (u+b) by have := dom.1; grind)
      (show 0 ≤ relu (N.rawX t u b)-relu (N.rawX t a b) by grind)
    grind

theorem safe_full (ok : N.Correct) (opp : N.opposites) {m : Bool} (rk : N.ranked m)
    {t : Bool} {a b : I5} (next : N.second (a+b)) (h : safe m t a b) :
    N.full t a b := by
  have left (u : I5) (ne : u+b ≠ 0) (diff : u ≠ a) :=
    N.axis_full ok opp (t := t) (next.2 _ ne (diff5 a u b diff))
  have right (v : I5) (ne : a+v ≠ 0) (diff : v ≠ b) :=
    N.axis_full ok opp (t := !t) (a := b) (b := a) (u := v)
      (show N.higher (b+a) (v+a) by
        rw [comm5 b a,comm5 v a]
        exact next.2 _ ne (by rw [comm5 a v,comm5 a b]; exact diff5 b v a diff))
  constructor
  · rcases h.1 with ⟨u,ne,p⟩ | ⟨v,ne,p⟩
    · simp only [if_true] at p
      exact (left u ne (by intro e; subst u; omega)).1 (rk t _ _ p)
    · simp only [if_true] at p
      have q := (right v ne (by intro e; subst v; omega)).1 (rk (!t) _ _ p)
      simpa [rawX,Semiring.add_comm] using q
  · rcases h.2 with ⟨u,ne,p⟩ | ⟨v,ne,p⟩
    · simp at p
      exact (left u ne (by intro e; subst u; omega)).2 (rk t _ _ p)
    · simp at p
      have q := (right v ne (by intro e; subst v; omega)).2 (rk (!t) _ _ p)
      simpa [rawY,Semiring.add_comm] using q
end Net
end AB12

/- ========== Cases ========== -/

namespace AB12
open Std Lean.Grind

-- Theorem names give (mirror flag, runner-up label). The second Boolean
-- selects rows or columns. Every comparison is recomputed by the kernel.
theorem witness01 : clash false false 1 2 2 1 := by decide
theorem witness02 : clash false false 2 1 0 4 := by decide
theorem witness03 : clash false false 3 1 0 1 := by decide
theorem witness04 : clash false false 4 2 0 3 := by decide
theorem witness11 : clash true false 1 2 4 1 := by decide
theorem witness12 : clash true true 2 1 3 2 := by decide
theorem witness13 : clash true true 3 1 0 1 := by decide
theorem witness14 : clash true false 4 2 0 1 := by decide

theorem five_values : ∀ c : I5, c ≠ 0 → c = 1 ∨ c = 2 ∨ c = 3 ∨ c = 4 := by decide

theorem all_cases (m : Bool) (c : I5) (ne : c ≠ 0) :
    ∃ t d i j, clash m t c d i j := by
  cases m
  · rcases five_values c ne with rfl|rfl|rfl|rfl
    · exact ⟨_, _, _, _, witness01⟩
    · exact ⟨_, _, _, _, witness02⟩
    · exact ⟨_, _, _, _, witness03⟩
    · exact ⟨_, _, _, _, witness04⟩
  · rcases five_values c ne with rfl|rfl|rfl|rfl
    · exact ⟨_, _, _, _, witness11⟩
    · exact ⟨_, _, _, _, witness12⟩
    · exact ⟨_, _, _, _, witness13⟩
    · exact ⟨_, _, _, _, witness14⟩

def middle (t : Bool) (i : I5) := i ≠ 0 ∧ i ≠ last t
instance (t : Bool) (i : I5) : Decidable (middle t i) := by unfold middle; infer_instance

/-- After the extreme corners are fixed, all comparisons in either rank
table are generated by the two end conditions and at most two inner steps. -/
def link (m t : Bool) (i j : I5) :=
  middle t i ∧ middle t j ∧ (if m then i = j+1 else j = i+1)
instance (m t : Bool) (i j : I5) : Decidable (link m t i j) := by
  unfold link; infer_instance
theorem rank_cover : ∀ (m t : Bool) (i j : I5), rank m t i < rank m t j →
    (i=0 ∧ j ≠ 0) ∨ (j=last t ∧ i ≠ last t) ∨ link m t i j ∨
    (∃ k, link m t i k ∧ link m t k j) := by decide

namespace Net
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R] (N : Net I5 R)

/-- A shift argument on Fin 5. Both endpoints have the anchor label.
The other two cells have c+d and c-d. -/
theorem transfer (ok : N.Correct) {r t : Bool} {c d i : I5}
    (e : N.eligible r c (c+d)) (f : N.eligible r c (c-d))
    (hi : N.full t i (c-i)) (hj : N.full t (i+d) (c-(i+d))) :
    0 < N.det r c (c+d) (c-d) * (N.Y t i - N.Y t (i+d)) := by
  obtain ⟨ab,uv,ub,av⟩ := shifts5 i c d
  exact N.edge ok comm5 e f ab uv ub av hi hj

theorem exclude_ranked (ok : N.Correct) (opp : N.opposites)
    {m : Bool} (rk : N.ranked m) {c : I5} (runner : N.second c) : False := by
  obtain ⟨t,d,i,j,ne₁,ne₂,diff₁,diff₂,si,sj,up,down⟩ := all_cases m c runner.1
  have ep : N.eligible false c (c+d) := runner.2 _ ne₁ diff₁
  have em : N.eligible false c (c-d) := runner.2 _ ne₂ diff₂
  have force (a : I5) (h : safe m t a (c-a)) : N.full t a (c-a) :=
    N.safe_full ok opp rk (by rw [(shifts5 a c d).1]; exact runner) h
  have hi := N.transfer ok ep em (force _ si.1) (force _ si.2)
  have hj := N.transfer ok ep em (force _ sj.1) (force _ sj.2)
  have pos := (opp t i (i+d)).mp (rk t _ _ up)
  have neg := (opp t (j+d) j).mp (rk t _ _ down)
  have h := common_sign hi hj
  grind

theorem top_full (ok : N.Correct) (opp : N.opposites) (fr : N.frame) (ht : N.top)
    {t : Bool} {a : I5} (ha : middle t a) : N.full t a (0-a) := by
  have dom (u : I5) (ne : u ≠ a) : N.higher (a+(0-a)) (u+(0-a)) := by
    have h := diff5 a u (0-a) ne
    rw [(shifts5 a 0 1).1] at h ⊢
    exact ht _ h
  exact ⟨(N.axis_full ok opp (t := t) (dom 0 (Ne.symm ha.1))).1 ((fr t a).1 ha.1),
    (N.axis_full ok opp (t := t) (dom (last t) (Ne.symm ha.2))).2 ((fr t a).2 ha.2)⟩

omit [DecidableLE R] [CommRing R] [OrderedRing R] in
theorem rank_from_links (fr : N.frame) (m : Bool)
    (h : ∀ t i j, link m t i j → N.X t i < N.X t j) : N.ranked m := by
  intro t i j hij
  rcases rank_cover m t i j hij with ⟨rfl,ne⟩ | ⟨rfl,ne⟩ | edge | ⟨k,l,r⟩
  · exact (fr t j).1 ne
  · exact (fr t i).2 ne
  · exact h _ _ _ edge
  · exact lt_trans (h _ _ _ l) (h _ _ _ r)

/-- The first anchor forces a common orientation on both interior chains. -/
theorem forced_rank (ok : N.Correct) (opp : N.opposites) (fr : N.frame)
    (ht : N.top) : ∃ m, N.ranked m := by
  have inc (t : Bool) (i : I5) (hi : middle t i) (hj : middle t (i+1)) :=
    N.transfer ok (c := 0) (d := 1) (r := false) (ht _ (by decide)) (ht _ (by decide))
      (N.top_full ok opp fr ht hi) (N.top_full ok opp fr ht hj)
  by_cases hp : 0 < N.det false 0 (0+1) (0-1)
  · refine ⟨false, N.rank_from_links fr false ?_⟩
    intro t i j h
    rcases h with ⟨hi,hj,eq⟩
    change j=i+1 at eq
    subst j
    apply (opp _ _ _).mpr
    have s := OrderedRing.mul_pos_iff.mp (inc t i hi hj)
    grind
  · refine ⟨true, N.rank_from_links fr true ?_⟩
    intro t i j h
    rcases h with ⟨hi,hj,eq⟩
    change i=j+1 at eq
    subst i
    apply (opp _ _ _).mpr
    have s := OrderedRing.mul_pos_iff.mp (inc t j hj hi)
    grind

/-- Type B, two normalized extreme corners at (0,0) and (1,4).
No rank list, activation mask, exceptional runner-up cell or normalized
orientation is assumed. The second-highest label is arbitrary. -/
theorem mod5_two_corners (opp : N.opposites) (fr : N.frame) (ht : N.top)
    {c : I5} (runner : N.second c) : ¬ N.Correct := by
  intro ok
  obtain ⟨m,rk⟩ := N.forced_rank ok opp fr ht
  exact N.exclude_ranked ok opp rk runner
end Net
end AB12

/- ========== Anchor ========== -/

namespace AB12
open Std Lean.Grind
theorem cycle5 : ∀ e : I5, ∃ a b c d : I5,
    a ≠ e ∧ b ≠ e ∧ c ≠ e ∧ d ≠ e ∧
    a+1=b ∧ b+1=c ∧ c+1=d ∧ a+2=c ∧ d+2=a := by decide

theorem no_turn {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
    [IsLinearOrder R] [OrderedRing R] (D E a b c d : R)
    (p : 0 < D*(a-b)) (q : 0 < D*(b-c)) (r : 0 < D*(c-d))
    (s : 0 < E*(a-c)) (t : 0 < E*(d-a)) : False := by
  have i := common_sign p q
  have j := common_sign q r
  have k := common_sign s t
  grind

theorem move5 : ∀ (c : I5), c+1 ≠ c ∧ c-1 ≠ c ∧ c+2 ≠ c ∧ c-2 ≠ c := by decide
theorem col5 : ∀ (c a : I5), (c-a)+a=c := by decide
theorem sub5 : ∀ (c a u : I5), a ≠ u → c-a ≠ c-u := by decide

namespace Net
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R] (N : Net I5 R)

/-- A single exception anywhere in any anchor matching is insufficient.
Neither a row order nor the index of the exception is fixed here. -/
theorem more_than_one (ok : N.Correct) {r : Bool} {c : I5}
    (all : ∀ j, j ≠ c → N.eligible r c j) (e : I5) :
    ∃ a, a ≠ e ∧ ¬N.full false a (c-a) := by
  by_cases h : ∃ a, a ≠ e ∧ ¬N.full false a (c-a)
  · exact h
  exfalso
  have live (a : I5) (ne : a ≠ e) : N.full false a (c-a) := by
    apply Classical.byContradiction; intro off
    exact h ⟨a,ne,off⟩
  obtain ⟨a,b,i,j,na,nb,ni,nj,ab,bi,ij,ai,ja⟩ := cycle5 e
  have run (d x y : I5) (p : c+d ≠ c) (q : c-d ≠ c)
      (nx : x ≠ e) (ny : y ≠ e) (xy : x+d=y) :
      0 < N.det r c (c+d) (c-d)*(N.Y false x - N.Y false y) := by
    subst y
    exact N.transfer ok (all _ p) (all _ q) (live _ nx) (live _ ny)
  obtain ⟨p,q,s,t⟩ := move5 c
  exact no_turn _ _ _ _ _ _ (run 1 a b p q na nb ab)
    (run 1 b i p q nb ni bi) (run 1 i j p q ni nj ij)
    (run 2 a i s t na ni ai) (run 2 j a s t nj na ja)

theorem two_bad (ok : N.Correct) {r : Bool} {c : I5}
    (all : ∀ j, j ≠ c → N.eligible r c j) :
    ∃ a u, a ≠ u ∧ ¬N.full false a (c-a) ∧ ¬N.full false u (c-u) := by
  obtain ⟨u,_,hu⟩ := N.more_than_one ok all 0
  obtain ⟨a,ne,ha⟩ := N.more_than_one ok all u
  exact ⟨a,u,ne,ha,hu⟩

def strictX : Prop := ∀ t a b, a ≠ b → N.X t a ≠ N.X t b
def aligned : Prop := ∀ t a u, N.X t a < N.X t u ↔ N.Y t a < N.Y t u

/-- For Type A the lowest class keeps winning if the inactive second
coordinate stays inactive and the first coordinate decreases. -/
theorem a_full (ok : N.Correct) (al : N.aligned) {a b u : I5}
    (earlier : N.X false u < N.X false a)
    (elig : N.eligible true (a+b) (u+b)) : N.full false a b := by
  have ne := N.eligible_ne elig
  have ha := N.wins ok comm5 (t := false) (a := a) (b := b) rfl ne
  have hu := N.wins ok comm5 (t := false) (a := u) (b := b) rfl (Ne.symm ne)
  change N.w (a+b) < N.w (u+b) ∧ N.z (u+b) < N.z (a+b) ∧ N.bias (u+b) < N.bias (a+b) at elig
  have ex := (al false u a).mp earlier
  have xr : N.rawX false u b < N.rawX false a b := by unfold rawX; grind
  have yr : N.rawY false u b < N.rawY false a b := by unfold rawY; grind
  unfold score at hu ha
  have low : 0 < N.rawX false u b :=
    (typeA_loss (a := N.w (u+b)-N.w (a+b)) (b := N.z (a+b)-N.z (u+b))
      (x := N.rawX false u b) (y := N.rawY false u b) (t := N.bias (a+b)-N.bias (u+b))
      (by grind) (by grind) (by grind)).1
  refine ⟨lt_trans low xr, ?_⟩
  by_cases p : 0 < N.rawY false a b
  · exact p
  rw [relu_zero (show N.rawY false a b ≤ 0 by grind),relu_pos_eq (lt_trans low xr)] at ha
  rw [relu_zero (show N.rawY false u b ≤ 0 by grind),relu_pos_eq low] at hu
  have := OrderedRing.mul_pos (show 0 < N.w (u+b)-N.w (a+b) by grind)
    (show 0 < N.rawX false a b - N.rawX false u b by grind)
  grind

/-- Type A once the extremal readout and bias order have been identified. -/
theorem mod5_A_anchor (al : N.aligned) (sx : N.strictX) {c : I5}
    (all : ∀ j, j ≠ c → N.eligible true c j) : ¬ N.Correct := by
  intro ok
  obtain ⟨a,u,ne,ha,hu⟩ := N.two_bad ok all
  have force (i j : I5) (ij : i ≠ j) (earlier : N.X false j < N.X false i) :
      N.full false i (c-i) := by
    apply N.a_full ok al earlier
    have h := diff5 i j (c-i) (Ne.symm ij)
    rw [(shifts5 i c 1).1] at h ⊢
    exact all _ h
  rcases lt_trichotomy (N.X false a) (N.X false u) with lt|eq|gt
  · exact hu (force _ _ (Ne.symm ne) lt)
  · exact sx false _ _ ne eq
  · exact ha (force _ _ ne gt)
end Net
end AB12

/- ========== Corners ========== -/

namespace AB12
open Std Lean.Grind

def rename5 (c d i : I5) := c+d*i
theorem ren0 : ∀ c d, rename5 c d 0 = c := by decide
theorem ren1 : ∀ a u, rename5 a (u-a) 1 = u := by decide
theorem ren4 : ∀ c a u, rename5 (c-a) (u-a) 4 = c-u := by decide
theorem renNZ : ∀ a u : I5, a ≠ u → u-a ≠ 0 := by decide
theorem ren_inj : ∀ c d : I5, d ≠ 0 → ∀ i j, i ≠ j → rename5 c d i ≠ rename5 c d j := by decide
theorem ren_onto : ∀ c d : I5, d ≠ 0 → ∀ k, ∃ j, rename5 c d j=k := by decide
set_option maxHeartbeats 1000000 in
theorem ren_sum : ∀ c a d i j, rename5 a d i + rename5 (c-a) d j = rename5 c d (i+j) := by decide

namespace Net
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R] (N : Net I5 R)

def corner (c a : I5) (lo : Bool) := ∀ t u,
  let j := if t then c-a else a
  u ≠ j → if lo then N.X t j < N.X t u else N.X t u < N.X t j

theorem top_boundary (ok : N.Correct) (opp : N.opposites) (sx : N.strictX)
    {c : I5} (high : ∀ j, j ≠ c → N.higher c j) {a : I5}
    (off : ¬N.full false a (c-a)) : N.corner c a true ∨ N.corner c a false := by
  have extreme (t : Bool) (i j : I5) (add : i+j=c) (u : I5) (ne : u ≠ i) :
      (N.rawX t i j ≤ 0 → N.X t i < N.X t u) ∧
      (N.rawY t i j ≤ 0 → N.X t u < N.X t i) := by
    have diff := diff5 i u j ne
    have dom : N.higher (i+j) (u+j) := by rw [add] at diff ⊢; exact high _ diff
    have p := N.axis_full ok opp (t := t) dom
    have := sx t u i ne
    grind
  by_cases h : 0 < N.rawX false a (c-a)
  · have hy : N.rawY false a (c-a) ≤ 0 := by
      have nh : ¬ 0 < N.rawY false a (c-a) := fun q => off ⟨h,q⟩
      grind
    right
    intro t u
    cases t
    · exact fun ne => (extreme false a (c-a) (shifts5 a c 1).1 u ne).2 hy
    · exact fun ne => (extreme true (c-a) a (col5 c a) u ne).2
        (by simpa [rawY,Semiring.add_comm] using hy)
  · have hx : N.rawX false a (c-a) ≤ 0 := by grind
    left
    intro t u
    cases t
    · exact fun ne => (extreme false a (c-a) (shifts5 a c 1).1 u ne).1 hx
    · exact fun ne => (extreme true (c-a) a (col5 c a) u ne).1
        (by simpa [rawX,Semiring.add_comm] using hx)

omit [DecidableLE R] [CommRing R] [OrderedRing R] in
theorem distinct {c a u : I5} {lo : Bool} (ne : a ≠ u) (ha : N.corner c a lo)
    (hu : N.corner c u lo) : False := by
  have p := ha false u (Ne.symm ne)
  have q := hu false a ne
  cases lo <;> simp at p q <;> grind

def reindex (c a d : I5) : Net I5 R where
  X t i := N.X t (rename5 (if t then c-a else a) d i)
  Y t i := N.Y t (rename5 (if t then c-a else a) d i)
  w i := N.w (rename5 c d i)
  z i := N.z (rename5 c d i)
  bias i := N.bias (rename5 c d i)

omit [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem rename_correct (ok : N.Correct) (c a d : I5) (nz : d ≠ 0) :
    (N.reindex c a d).Correct := by
  intro i j k nk
  have h := ok (rename5 a d i) (rename5 (c-a) d j) (rename5 c d k)
    (by rw [ren_sum]; exact ren_inj _ _ nz _ _ nk)
  rw [ren_sum] at h
  exact h

omit [DecidableLE R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] [CommRing R] [LE R] in
theorem normalized {c a u : I5} (ne : a ≠ u) (lo : N.corner c a true) (hi : N.corner c u false) :
    (N.reindex c a (u-a)).frame := by
  have nz := renNZ a u ne
  intro t i
  cases t
  · constructor
    · intro h
      simpa [reindex,ren0] using lo false (rename5 a (u-a) i)
        (by simpa [ren0] using ren_inj a (u-a) nz i 0 h)
    · intro h
      simpa [reindex,last,ren1] using hi false (rename5 a (u-a) i)
        (by simpa [ren1] using ren_inj a (u-a) nz i 1 h)
  · constructor
    · intro h
      simpa [reindex,ren0] using lo true (rename5 (c-a) (u-a) i)
        (by simpa [ren0] using ren_inj (c-a) (u-a) nz i 0 h)
    · intro h
      simpa [reindex,last,ren4] using hi true (rename5 (c-a) (u-a) i)
        (by simpa [ren4] using ren_inj (c-a) (u-a) nz i 4 h)

theorem mod5_B (opp : N.opposites) (sx : N.strictX) {c k : I5}
    (high : ∀ j, j ≠ c → N.higher c j) (kc : k ≠ c)
    (next : ∀ j, j ≠ c → j ≠ k → N.higher k j) : ¬ N.Correct := by
  intro ok
  have impossible (a u : I5) (ne : a ≠ u) (lo : N.corner c a true)
      (hi : N.corner c u false) : False := by
    have nz := renNZ a u ne
    have fr := N.normalized ne lo hi
    let M := N.reindex c a (u-a)
    have op : M.opposites := fun t i j => opp t _ _
    have nc (j : I5) (h : j ≠ 0) : rename5 c (u-a) j ≠ c := by
      simpa [ren0] using ren_inj c (u-a) nz j 0 h
    have ht : M.top := by
      intro j h
      change N.higher (rename5 c (u-a) 0) (rename5 c (u-a) j)
      rw [ren0]
      exact high _ (nc j h)
    obtain ⟨l,hl⟩ := ren_onto c (u-a) nz k
    have runner : M.second l := by
      constructor
      · intro e; subst l; rw [ren0] at hl; exact kc hl.symm
      · intro j h neq
        change N.higher (rename5 c (u-a) l) (rename5 c (u-a) j)
        have hj := ren_inj c (u-a) nz j l neq
        rw [hl] at hj ⊢
        exact next _ (nc j h) hj
    exact M.mod5_two_corners op fr ht runner (N.rename_correct ok _ _ _ nz)
  obtain ⟨a,u,ne,ha,hu⟩ := N.two_bad ok (r := false) (c := c) high
  rcases N.top_boundary ok opp sx high ha with la|ua <;>
    rcases N.top_boundary ok opp sx high hu with lu|uu
  · exact N.distinct ne la lu
  · exact impossible a u ne la uu
  · exact impossible u a (Ne.symm ne) lu ua
  · exact N.distinct ne ua uu
end Net
end AB12

/- ========== Rigidity ========== -/

namespace AB12
open Std Lean.Grind
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R]

def agree (x u w v : R) := (x<u ∧ w<v) ∨ (u<x ∧ v<w)

omit [DecidableLE R] in
theorem concord {x u w v : R} (h : 0 < (x-u)*(w-v)) : agree x u w v := by
  have := OrderedRing.mul_pos_iff.mp h
  unfold agree
  grind

theorem before_relu {x u w v b : R}
    (h : 0 < (relu (x+b) - relu (u+b)) * (w-v)) : agree x u w v := by
  have p := concord h
  unfold agree at *
  have l (e : x ≤ u) := relu_mono (show x+b ≤ u+b by grind)
  have r (e : u ≤ x) := relu_mono (show u+b ≤ x+b by grind)
  rcases p with ⟨p,q⟩ | ⟨p,q⟩
  · exact .inl ⟨by by_cases g : u ≤ x; · have := r g; grind
                   · grind, q⟩
  · exact .inr ⟨by by_cases g : x ≤ u; · have := l g; grind
                   · grind, q⟩

omit [DecidableLE R] [OrderedRing R] [CommRing R] in
theorem max5 (f : I5 → R) : ∃ i : I5, ∀ j, f j ≤ f i := by
  have grow (a b : I5) : ∃ i, f a ≤ f i ∧ f b ≤ f i := by
    by_cases h : f a ≤ f b
    · exact ⟨b,h,by grind⟩
    · exact ⟨a,by grind,by grind⟩
  obtain ⟨a,ha,hb⟩ := grow 0 1
  obtain ⟨b,hc,hd⟩ := grow 2 3
  obtain ⟨c,he,hf⟩ := grow a b
  obtain ⟨i,hg,hh⟩ := grow c 4
  refine ⟨i,?_⟩
  intro j
  by_cases j0 : j=0
  · subst j; grind
  rcases five_values j j0 with rfl|rfl|rfl|rfl <;> grind

omit [DecidableLE R] in
theorem min5 (f : I5 → R) : ∃ i : I5, ∀ j, f i ≤ f j := by
  obtain ⟨i,h⟩ := max5 (fun j => -f j)
  exact ⟨i,fun j => by have p : -f j ≤ -f i := h j; grind⟩

/- Strictness rules out ties using just the maximum and minimum of
the OTHER readout coordinate. -/
omit [DecidableLE R] in
theorem strict_step {x u y v : R} (w z : I5 → R) (d : I5)
    (h : ∀ c, agree x u (w c) (w (c+d)) ∨ agree y v (z c) (z (c+d))) : x ≠ u := by
  intro e
  obtain ⟨i,hi⟩ := max5 z
  obtain ⟨j,hj⟩ := min5 z
  have a := h i
  have b := h j
  have c := hi (i+d)
  have f := hj (j+d)
  unfold agree at a b
  grind

def rising (f : I5 → R) (d i : I5) := f i < f (i+d)
def same (f g : I5 → R) (d i : I5) := rising f d i ↔ rising g d i

omit [DecidableLE R] in
theorem both_ways (f : I5 → R) (d : I5) (ne : ∀ i, f i ≠ f (i+d)) :
    (∃ i, rising f d i) ∧ (∃ i, ¬rising f d i) := by
  obtain ⟨i,hi⟩ := max5 f
  obtain ⟨j,hj⟩ := min5 f
  have c := hi (i+d)
  have h := hj (j+d)
  have := ne j
  unfold rising
  exact ⟨⟨j,by grind⟩,⟨i,by grind⟩⟩

theorem boolean_colors {P Q S T : I5 → Prop}
    (pp : (∃ i, P i) ∧ (∃ i, ¬ P i)) (qq : (∃ i, Q i) ∧ (∃ i, ¬ Q i))
    (ss : (∃ i, S i) ∧ (∃ i, ¬ S i)) (tt : (∃ i, T i) ∧ (∃ i, ¬ T i))
    (h : ∀ i j, (P i ↔ S j) ∨ (Q i ↔ T j)) (a c : I5) :
    (P a ↔ Q a) ↔ ¬(S c ↔ T c) := by
  obtain ⟨⟨p,hp⟩,⟨p',hp'⟩⟩ := pp
  obtain ⟨⟨q,hq⟩,⟨q',hq'⟩⟩ := qq
  obtain ⟨⟨s,hs⟩,⟨s',hs'⟩⟩ := ss
  obtain ⟨⟨t,ht⟩,⟨t',ht'⟩⟩ := tt
  have a1 := h a s
  have a2 := h a s'
  have a3 := h a t
  have a4 := h a t'
  have b1 := h p c
  have b2 := h p' c
  have b3 := h q c
  have b4 := h q' c
  grind

theorem change5 : ∀ a c d : I5, a + (c-a) = c ∧ (a+d)+(c-a)=c+d := by decide
theorem add_ne5 : ∀ a d : I5, d ≠ 0 → a ≠ a+d := by decide

namespace Net
variable (N : Net I5 R)
theorem paired (ok : N.Correct) (t : Bool) (d : I5) (nz : d ≠ 0) (a c : I5) :
    agree (N.X t a) (N.X t (a+d)) (N.w c) (N.w (c+d)) ∨
    agree (N.Y t a) (N.Y t (a+d)) (N.z c) (N.z (c+d)) := by
  obtain ⟨h,e⟩ := change5 a c d
  have ne := add_ne5 c d nz
  have u := N.wins ok comm5 (t:=t) h ne
  have v := N.wins ok comm5 (t:=t) e (Ne.symm ne)
  unfold score at u v
  by_cases q : 0 < (relu (N.rawX t a (c-a))-relu (N.rawX t (a+d) (c-a)))*(N.w c-N.w (c+d))
  · exact .inl (before_relu q)
  · have g : 0 < (relu (N.rawY t a (c-a))-relu (N.rawY t (a+d) (c-a)))*(N.z c-N.z (c+d)) := by grind
    exact .inr (before_relu g)

theorem differences (ok : N.Correct) (t : Bool) (d : I5) (nz : d ≠ 0) :
    (∀ a, N.X t a ≠ N.X t (a+d)) ∧ (∀ a, N.Y t a ≠ N.Y t (a+d)) ∧
    (∀ c, N.w c ≠ N.w (c+d)) ∧ (∀ c, N.z c ≠ N.z (c+d)) := by
  have h := N.paired ok t d nz
  refine ⟨fun a => strict_step N.w N.z d (h a),
    fun a => strict_step N.z N.w d (fun c => (h a c).symm),?_,?_⟩
  · intro c
    apply strict_step (y:=N.z c) (v:=N.z (c+d)) (N.X t) (N.Y t) d
    intro a
    have := h a c
    unfold agree at *
    grind
  · intro c
    apply strict_step (y:=N.w c) (v:=N.w (c+d)) (N.Y t) (N.X t) d
    intro a
    have := h a c
    unfold agree at *
    grind

theorem color (ok : N.Correct) (t : Bool) (d : I5) (nz : d ≠ 0) (a c : I5) :
    same (N.X t) (N.Y t) d a ↔ ¬ same N.w N.z d c := by
  obtain ⟨x,y,w,z⟩ := N.differences ok t d nz
  apply boolean_colors (both_ways _ d x) (both_ways _ d y) (both_ways _ d w) (both_ways _ d z) _ a c
  intro i j
  have := N.paired ok t d nz i j
  unfold rising agree at *
  grind
end Net
end AB12

/- ========== Orders ========== -/

namespace AB12
open Std Lean.Grind

theorem two_steps : ∀ a : I5, a+1+1=a+2 := by decide
theorem short_pair : ∀ a b : I5, a ≠ b → b=a+1 ∨ b=a+2 ∨ a=b+1 ∨ a=b+2 := by decide
theorem offset5 : ∀ a b : I5, a ≠ b → b-a ≠ 0 ∧ a+(b-a)=b := by decide

/-- A binary sign cannot alternate around the five-cycle. -/
theorem adjacent_sign (P : I5 → Prop) : ∃ a, (P a ↔ P (a+1)) := by
  apply Classical.byContradiction
  intro h
  have step (a : I5) : ¬(P a ↔ P (a+1)) := fun q => h ⟨a,q⟩
  have p0 : ¬(P 0 ↔ P 1) := step 0
  have p1 : ¬(P 1 ↔ P 2) := step 1
  have p2 : ¬(P 2 ↔ P 3) := step 2
  have p3 : ¬(P 3 ↔ P 4) := step 3
  have p4 : ¬(P 4 ↔ P 0) := step 4
  grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R]

omit [DecidableLE R] [CommRing R] [OrderedRing R] in
theorem double_rise (f : I5 → R) (a : I5) (ne : ∀ i, f i ≠ f (i+1))
    (con : rising f 1 a ↔ rising f 1 (a+1)) :
    rising f 2 a ↔ rising f 1 a := by
  have p := ne a
  have q := ne (a+1)
  unfold rising at *
  rw [← two_steps]
  grind

namespace Net
variable (N : Net I5 R)
theorem distinct_values (ok : N.Correct) (t : Bool) (a b : I5) (ne : a ≠ b) :
    N.X t a ≠ N.X t b ∧ N.Y t a ≠ N.Y t b ∧ N.w a ≠ N.w b ∧ N.z a ≠ N.z b := by
  obtain ⟨nz,e⟩ := offset5 a b ne
  obtain ⟨x,y,w,z⟩ := N.differences ok t (b-a) nz
  have h := And.intro (x a) (And.intro (y a) (And.intro (w a) (z a)))
  rw [e] at h
  exact h

/-- On five points, two consecutive steps of sign agreement force the
same color for step two. This replaces the general clique argument. -/
theorem same_color (ok : N.Correct) : same N.w N.z 1 0 ↔ same N.w N.z 2 0 := by
  obtain ⟨a,adj⟩ := adjacent_sign (rising (N.X false) 1)
  have p := N.color ok false 1 (by decide) a 0
  have q := N.color ok false 1 (by decide) (a+1) 0
  have r := N.color ok false 2 (by decide) a 0
  obtain ⟨x,y,_,_⟩ := N.differences ok false 1 (by decide)
  have h := double_rise _ a x adj
  have j := double_rise _ a y (by unfold same at p q; grind)
  unfold same at *
  grind

theorem global_order (ok : N.Correct) :
    (N.aligned ∧ ∀ i j, N.w i < N.w j ↔ N.z j < N.z i) ∨
    (N.opposites ∧ ∀ i j, N.w i < N.w j ↔ N.z i < N.z j) := by
  let P := same N.w N.z 1 0
  have step (t : Bool) (a d : I5) (hd : d=1 ∨ d=2) :
      ((N.X t a < N.X t (a+d) ↔ N.Y t a < N.Y t (a+d)) ↔ ¬P) ∧
      ((N.w a < N.w (a+d) ↔ N.z a < N.z (a+d)) ↔ P) := by
    have nz : d ≠ 0 := by rcases hd with rfl|rfl <;> decide
    have q := N.color ok t d nz a 0
    have r := N.color ok t d nz a a
    have p : P ↔ same N.w N.z d 0 := by
      rcases hd with rfl|rfl
      · exact Iff.rfl
      · exact N.same_color ok
    change (same (N.X t) (N.Y t) d a ↔ ¬P) ∧ (same N.w N.z d a ↔ P)
    grind
  have every (t : Bool) (a b : I5) (h : a ≠ b) :
      ((N.X t a < N.X t b ↔ N.Y t a < N.Y t b) ↔ ¬P) ∧
      ((N.w a < N.w b ↔ N.z a < N.z b) ↔ P) := by
    obtain ⟨x,y,w,z⟩ := N.distinct_values ok t a b h
    rcases short_pair a b h with e|e|e|e
    · rw [e]; exact step t a 1 (.inl rfl)
    · rw [e]; exact step t a 2 (.inr rfl)
    · have p := step t b 1 (.inl rfl); rw [← e] at p; grind
    · have p := step t b 2 (.inr rfl); rw [← e] at p; grind
  by_cases hp : P
  · right
    constructor
    · intro t a b
      by_cases e : a=b
      · subst b; grind
      have p := (every t a b e).1
      have q := (N.distinct_values ok t a b e).2.1
      grind
    · intro i j
      by_cases e : i=j
      · subst j; grind
      exact (every false i j e).2.mpr hp
  · left
    constructor
    · intro t a b
      by_cases e : a=b
      · subst b; grind
      exact (every t a b e).1.mpr hp
    · intro i j
      by_cases e : i=j
      · subst j; grind
      have p := (every false i j e).2
      have q := (N.distinct_values ok false i j e).2.2.2
      grind
end Net
end AB12

/- ========== ModFive ========== -/

namespace AB12
open Std Lean.Grind
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R]

omit [DecidableLE R] in
theorem runner_exists (f : I5 → R) (c : I5) (inj : ∀ a b, a ≠ b → f a ≠ f b) :
    ∃ k, k ≠ c ∧ ∀ j, j ≠ c → j ≠ k → f j < f k := by
  let g := fun i : I5 => if i=c then c+1 else i
  obtain ⟨a,h⟩ := max5 (fun i => f (g i))
  have nc : g a ≠ c := by unfold g; split; exact Ne.symm (add_ne5 c 1 (by decide)); assumption
  refine ⟨g a,nc,?_⟩
  intro j nj nk
  have q : f j ≤ f (g a) := by simpa only [show g j = j by simp [g,nj]] using h j
  have := inj j (g a) nk
  grind

namespace Net
variable (N : Net I5 R)
def flip : Net I5 R := ⟨N.Y,N.X,N.z,N.w,N.bias⟩

omit [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] in
theorem flip_ok (ok : N.Correct) : N.flip.Correct := by
  intro a b j ne
  have eq (k : I5) : N.flip.score false a b k = N.score false a b k := by
    simp [score,rawX,rawY,flip,Semiring.add_comm]
  rw [eq,eq]
  exact ok a b j ne

/-- On the matching of the lowest first weight c, there must be a cell
where the second activation vanishes. Compare with the other extreme p
at a maximizing column of the raw score gap. This avoids sums of matching scores. -/
theorem inactive (ok : N.Correct) {c p : I5} (w : N.w c < N.w p)
    (z : N.z p < N.z c) (b : N.bias p ≤ N.bias c) :
    ∃ a, N.rawY false a (c-a) ≤ 0 := by
  let proj := fun i => (N.w c-N.w p)*N.X true i + (N.z c-N.z p)*N.Y true i
  obtain ⟨v,hv⟩ := max5 proj
  let a := p-v
  have ne : c ≠ p := by intro e; subst p; grind
  have h := N.wins ok comm5 (t := false) (shifts5 a c 1).1 ne
  have g := N.wins ok comm5 (t := false) (col5 p v) (Ne.symm ne)
  change N.score false a v c < N.score false a v p at g
  unfold score at g h
  have xpos : 0 < N.rawX false a v := by
    apply Classical.byContradiction
    intro nx
    rw [relu_zero (show N.rawX false a v ≤ 0 by grind)] at g
    have hy : 0 ≤ relu (N.rawY false a v) := by unfold relu; split <;> grind
    have := OrderedRing.mul_nonneg (show 0 ≤ N.z c-N.z p by grind) hy
    grind
  refine ⟨a,?_⟩
  apply Classical.byContradiction
  intro bad
  have ypos : 0 < N.rawY false a (c-a) := by grind
  rw [relu_pos_eq ypos] at h
  rw [relu_pos_eq xpos] at g
  have dx := OrderedRing.mul_nonneg (show 0 ≤ N.w p-N.w c by grind)
    (show 0 ≤ relu (N.rawX false a (c-a)) - N.rawX false a (c-a) by
      have := le_relu (N.rawX false a (c-a)); grind)
  have dy := OrderedRing.mul_nonneg (show 0 ≤ N.z c-N.z p by grind)
    (show 0 ≤ relu (N.rawY false a v) - N.rawY false a v by
      have := le_relu (N.rawY false a v); grind)
  have cp : 0 < (N.w c-N.w p)*N.rawX false a (c-a) +
      (N.z c-N.z p)*N.rawY false a (c-a) + (N.bias c-N.bias p) := by grind
  have pc : (N.w c-N.w p)*N.rawX false a v +
      (N.z c-N.z p)*N.rawY false a v + (N.bias c-N.bias p) < 0 := by grind
  have q := hv (c-a)
  unfold proj at q
  simp only [rawX,rawY,Bool.not_false] at cp pc
  grind

theorem lowest_fails (ok : N.Correct) (al : N.aligned)
    {c p : I5} (ne : p ≠ c) (b : N.bias p ≤ N.bias c)
    (low : ∀ j, j ≠ c → N.w c < N.w j ∧ N.z j < N.z c) : False := by
  obtain ⟨a,off⟩ := N.inactive ok (low p ne).1 (low p ne).2 b
  have sx : N.strictX := fun t i j e => (N.distinct_values ok t i j e).1
  refine N.mod5_A_anchor al sx (c := c) ?_ ok
  intro j nj
  obtain ⟨w,z⟩ := low j nj
  have h := N.wins ok comm5 (t := false) (shifts5 a c 1).1 (Ne.symm nj)
  unfold score at h
  rw [relu_zero off] at h
  have hx : 0 ≤ relu (N.rawX false a (c-a)) := by unfold relu; split <;> grind
  have := OrderedRing.mul_nonneg (show 0 ≤ N.w j-N.w c by grind) hx
  exact ⟨w,z,by grind⟩

theorem no_width_two : ¬N.Correct := by
  intro ok
  have inj (a b : I5) (ne : a ≠ b) := (N.distinct_values ok false a b ne).2.2.1
  obtain ⟨p,hp⟩ := max5 N.w
  have high (j : I5) (ne : j ≠ p) : N.w j < N.w p := by
    have := hp j
    have := inj j p ne
    grind
  rcases N.global_order ok with ⟨al,rev⟩ | ⟨opp,eq⟩
  · obtain ⟨c,hc⟩ := min5 N.w
    have low (j : I5) (ne : j ≠ c) : N.w c < N.w j := by
      have := hc j
      have := inj j c ne
      grind
    have ne : p ≠ c := by
      intro e
      subst p
      have n := Ne.symm (add_ne5 c 1 (by decide))
      have := high (c+1) n
      have := low (c+1) n
      grind
    by_cases b : N.bias p ≤ N.bias c
    · exact N.lowest_fails ok al ne b (fun j h => ⟨low j h,(rev c j).mp (low j h)⟩)
    · have flipAl : N.flip.aligned := fun t a u => (al t a u).symm
      exact N.flip.lowest_fails (N.flip_ok ok) flipAl (Ne.symm ne)
        (show N.bias c ≤ N.bias p by grind)
        (fun j h => ⟨(rev j p).mp (high j h),high j h⟩)
  · obtain ⟨k,kp,next⟩ := runner_exists N.w p inj
    have sx : N.strictX := fun t i j h => (N.distinct_values ok t i j h).1
    exact N.mod5_B opp sx (c := p) (k := k)
      (fun j h => ⟨high j h,(eq j p).mp (high j h)⟩) kp
      (fun j h e => ⟨next j h e,(eq j k).mp (next j h e)⟩) ok
end Net
end AB12

/- ========== Width ========== -/

namespace AB12
open Std Lean.Grind

/-- Only indices strictly below the chosen width contribute.
Both operand tables are free. A hidden bias may be added separately. -/
structure Model (R : Type) where
  u : Nat → I5 → R
  v : Nat → I5 → R
  h : Nat → R
  w : I5 → Nat → R
  bias : I5 → R

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R]

namespace Model
variable (M : Model R)

def contribution (a b c : I5) (i : Nat) :=
  M.w c i * relu (M.u i a + M.v i b + M.h i)

def logit (a b c : I5) : Nat → R
  | 0 => M.bias c
  | n+1 => logit a b c n + M.contribution a b c n

def CorrectAt (n : Nat) := ∀ a b j : I5, a+b ≠ j →
  M.logit a b j n < M.logit a b (a+b) n

def pack (n : Nat) : Net I5 R where
  X t i := if t then M.v 0 i else M.u 0 i + M.h 0
  Y t i := if t then M.v 1 i else M.u 1 i + M.h 1
  w c := if 0 < n then M.w c 0 else 0
  z c := if 1 < n then M.w c 1 else 0
  bias := M.bias

omit [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] [LT R] in
theorem packed (n : Nat) (small : n ≤ 2) (a b c : I5) :
    (M.pack n).score false a b c = M.logit a b c n := by
  have h : n=0 ∨ n=1 ∨ n=2 := by omega
  rcases h with rfl|rfl|rfl <;>
    simp [Net.score,Net.rawX,Net.rawY,pack,logit,contribution,
      (show M.u 0 a + M.h 0 + M.v 0 b = M.u 0 a + M.v 0 b + M.h 0 by grind),
      (show M.u 1 a + M.h 1 + M.v 1 b = M.u 1 a + M.v 1 b + M.h 1 by grind),Semiring.zero_mul] <;> grind

theorem lower_bound (n : Nat) (ok : M.CorrectAt n) : 3 ≤ n := by
  by_cases h : 3 ≤ n
  · exact h
  have small : n ≤ 2 := by omega
  exfalso
  apply (M.pack n).no_width_two
  intro a b c ne
  rw [M.packed n small,M.packed n small]
  exact ok a b c ne
end Model

def num (a : I5) : R :=
  match a.val with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | _ => 4

def residue (s : R) : R := relu s - 5*relu (s-4) + 5*relu (s-5)

def construction (R : Type) [CommRing R] : Model R where
  u _ i := num i
  v _ i := num i
  h k := match k with
    | 0 => 0
    | 1 => -4
    | _ => -5
  w c k := match k with
    | 0 => 2*num c
    | 1 => -(2*num c*5)
    | _ => 2*num c*5
  bias c := -(num c*num c)

omit [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] [LT R] in
theorem construction_score (a b c : I5) :
    (construction R).logit a b c 3 =
    2*num c*residue (num a+num b) - num c*num c := by
  have h0 (s : R) : s + 0 = s := by grind
  have h4 (s : R) : s + -4 = s - 4 := by grind
  have h5 (s : R) : s + -5 = s - 5 := by grind
  simp only [Model.logit, Model.contribution, construction, residue,h0,h4,h5]
  grind

theorem grid_residue (a b : I5) : residue (R := R) (num a + num b) = num (a+b) := by
  have v3 : (3 : I5).val = 3 := rfl
  have v4 : (4 : I5).val = 4 := rfl
  have p : 0 < (1 : R) := OrderedRing.zero_lt_one
  have cases5 : ∀ i : I5, i=0 ∨ i=1 ∨ i=2 ∨ i=3 ∨ i=4 := by decide
  rcases cases5 a with rfl|rfl|rfl|rfl|rfl <;>
    rcases cases5 b with rfl|rfl|rfl|rfl|rfl <;>
      simp [residue, relu, num, Fin.add_def, v3, v4] <;> grind

omit [DecidableLE R] in
theorem num_ne (a b : I5) (ne : a ≠ b) : (num a : R) ≠ num b := by
  have p : 0 < (1 : R) := OrderedRing.zero_lt_one
  have cases5 : ∀ i : I5, i=0 ∨ i=1 ∨ i=2 ∨ i=3 ∨ i=4 := by decide
  rcases cases5 a with rfl|rfl|rfl|rfl|rfl <;>
    rcases cases5 b with rfl|rfl|rfl|rfl|rfl <;> simp [num] at * <;> grind

theorem upper_bound : (construction R).CorrectAt 3 := by
  intro a b j ne
  rw [construction_score,construction_score,grid_residue]
  have p := num_ne (R := R) _ _ ne
  have q : 0 < (num (a+b)-num j : R)*(num (a+b)-num j) := by
    apply OrderedRing.mul_pos_iff.mpr
    grind
  grind

theorem minimum_width_five (R : Type) [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
    [IsLinearOrder R] [OrderedRing R] [DecidableLE R] :
    (∃ M : Model R, M.CorrectAt 3) ∧
    (∀ (M : Model R) (n : Nat), M.CorrectAt n → 3 ≤ n) :=
  ⟨⟨construction R,upper_bound⟩,fun M n h => M.lower_bound n h⟩

end AB12

/- ========== Subgroup ========== -/

namespace AB12
open Std Lean.Grind

def embed {q : Nat} (k : Nat) (hk : 0 < k) (i : Fin q) : Fin (k*q) :=
  ⟨k*i.val,Nat.mul_lt_mul_of_pos_left i.isLt hk⟩

theorem embed_inj {q k : Nat} (hk : 0 < k) {i j : Fin q}
    (eq : embed k hk i = embed k hk j) : i=j :=
  Fin.ext (Nat.eq_of_mul_eq_mul_left hk (congrArg Fin.val eq))

theorem embed_add {q k : Nat} (hk : 0 < k) (a b : Fin q) :
    embed k hk (a+b) = embed k hk a + embed k hk b := by
  apply Fin.ext
  change k*((a.val+b.val)%q) = (k*a.val + k*b.val)%(k*q)
  rw [← Nat.mul_add,Nat.mul_mod_mul_left]

namespace Net
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R]
  {q k : Nat} (N : Net (Fin (k*q)) R)

def restrictTo (hk : 0 < k) : Net (Fin q) R where
  X t i := N.X t (embed k hk i)
  Y t i := N.Y t (embed k hk i)
  w i := N.w (embed k hk i)
  z i := N.z (embed k hk i)
  bias i := N.bias (embed k hk i)

omit [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem restrict_correct (hk : 0 < k) (ok : N.Correct) : (N.restrictTo hk).Correct := by
  intro a b j ne
  have diff : embed k hk a + embed k hk b ≠ embed k hk j := by
    rw [← embed_add]
    exact fun eq => ne (embed_inj hk eq)
  have h := ok _ _ _ diff
  rw [← embed_add] at h
  exact h

theorem no_two_multiple_of_five (hk : 0 < k) (M : Net (Fin (k*5)) R) : ¬ M.Correct :=
  fun ok => (M.restrictTo hk).no_width_two (M.restrict_correct hk ok)
end Net
end AB12

/- ========== Projection ========== -/

/-!
The projected ordering lemma over any linearly ordered commutative ring.
No ratios are required. The coefficient of the first coordinate is positive
after choosing the sign of that coordinate uniformly for the given anchor.
-/
namespace Universal
open Std Lean.Grind
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

/-- The normalized version from Section 2, with both signs explicit. -/
theorem reverse_shift (x y u v lp lm s eta : R)
    (f : 0 < eta * ((x - lp*s*y) - (u - lp*s*v)))
    (g : 0 < eta * ((u - lm*s*v) - (x - lm*s*y))) :
    0 < eta * (lp - lm) * s * (v - y) := by
  grind

/-- Clear denominators. x,y are the old endpoint, u,v the new.
The two inequalities concern the same edge viewed in reverse directions. -/
theorem determinant (a b c d x y u v : R) (p : 0 < a) (q : 0 < c)
    (f : a*u + b*v < a*x + b*y) (g : c*x + d*y < c*u + d*v) :
    0 < (c*b-a*d)*(y-v) := by
  have hf := OrderedRing.mul_lt_mul_of_pos_left f q
  have hg := OrderedRing.mul_lt_mul_of_pos_left g p
  grind

/-- Two steps with a common determinant have identical strict orientation.
A tied determinant is impossible even for a single eligible step. -/
theorem common_sign {D y v z w : R}
    (p : 0 < D*(y-v)) (q : 0 < D*(z-w)) :
    (v < y ∧ w < z) ∨ (y < v ∧ z < w) := by
  have h := OrderedRing.mul_pos_iff.mp p
  have i := OrderedRing.mul_pos_iff.mp q
  grind

theorem nonzero_det {D y v : R} (p : 0 < D*(y-v)) : D ≠ 0 := by
  have h := OrderedRing.mul_pos_iff.mp p
  grind

/-- The unchanged operand and the bias cancel in one comparison. -/
theorem cancel_fixed {a b x y u v r t bias : R}
    (ha : 0 < a*(x+r) + b*(y+t) + bias)
    (hb : a*(u+r) + b*(v+t) + bias < 0) :
    a*u + b*v < a*x + b*y := by
  grind

variable [DecidableLE R]

def relu (x : R) : R := if 0 ≤ x then x else 0

theorem le_relu (x : R) : x ≤ relu x := by unfold relu; split <;> grind
omit [IsLinearOrder R] [OrderedRing R] in
theorem relu_pos_eq {x : R} (p : 0 < x) : relu x = x := by
  simp [relu, le_of_lt p]
omit [LawfulOrderLT R] [LT R] [OrderedRing R] in
theorem relu_zero {x : R} (p : x ≤ 0) : relu x = 0 := by
  unfold relu; split <;> grind

theorem relu_mono {x y : R} (p : x ≤ y) : relu x ≤ relu y := by
  unfold relu; split <;> split <;> grind

/-- Type B. The higher class beats a lower one on the full anchor.
On a losing cell the unclipped affine score is no larger. -/
theorem typeB_loss {a b x y t : R} (pa : 0 < a) (pb : 0 < b)
    (h : a*relu x+b*relu y+t < 0) : a*x+b*y+t < 0 := by
  have p := OrderedRing.mul_le_mul_of_nonneg_left (le_relu x) (le_of_lt pa)
  have q := OrderedRing.mul_le_mul_of_nonneg_left (le_relu y) (le_of_lt pb)
  grind

/-- Type A. The first readout weight of the anchor is smaller, so
we use -X. A positive bias gap forces X > 0 on each rival cell. -/
theorem typeA_loss {a b x y t : R} (pb : 0 < b) (pt : 0 < t)
    (h : a*(-relu x)+b*relu y+t < 0) :
    0 < x ∧ a*(-x)+b*y+t < 0 := by
  have q := OrderedRing.mul_le_mul_of_nonneg_left (le_relu y) (le_of_lt pb)
  have hy : 0 ≤ relu y := by unfold relu; split <;> grind
  have hp := OrderedRing.mul_nonneg (le_of_lt pb) hy
  by_cases hx : 0 < x
  · rw [relu_pos_eq hx] at h
    grind
  · rw [relu_zero (show x ≤ 0 by grind)] at h
    grind
end Universal

/- ========== Network ========== -/

namespace Universal
open Std Lean.Grind

/-- Axis false selects the row table, true selects the column table. -/
structure Net (I R : Type) where
  X : Bool → I → R
  Y : Bool → I → R
  w : I → R
  z : I → R
  bias : I → R

namespace Net
variable {I R : Type} [Add I]
  [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]
  [DecidableLE R] (N : Net I R)

def rawX (t : Bool) (a b : I) := N.X t a + N.X (!t) b
def rawY (t : Bool) (a b : I) := N.Y t a + N.Y (!t) b
def full (t : Bool) (a b : I) := 0 < N.rawX t a b ∧ 0 < N.rawY t a b
def score (t : Bool) (a b j : I) :=
  N.w j * relu (N.rawX t a b) + N.z j * relu (N.rawY t a b) + N.bias j
def Correct : Prop := ∀ a b j : I, a+b ≠ j →
  N.score false a b j < N.score false a b (a+b)

def higher (c j : I) := N.w j < N.w c ∧ N.z j < N.z c
/-- rev=true is Type A (anchor has smaller w and larger bias).
rev=false is Type B (anchor has both larger weights). -/
def eligible (rev : Bool) (c j : I) : Prop :=
  if rev then N.w c < N.w j ∧ N.z j < N.z c ∧ N.bias j < N.bias c
  else N.higher c j

def A (rev : Bool) (c j : I) := if rev then N.w j - N.w c else N.w c - N.w j
def B (c j : I) := N.z c - N.z j
def xx (rev t : Bool) (a : I) := if rev then - N.X t a else N.X t a
def G (rev : Bool) (c j : I) (t : Bool) (a b : I) :=
  N.A rev c j * (N.xx rev t a + N.xx rev (!t) b) +
  N.B c j * (N.Y t a + N.Y (!t) b) + (N.bias c - N.bias j)
def det (r : Bool) (c j k : I) := N.A r c k * N.B c j - N.A r c j * N.B c k

omit [Add I] [DecidableLE R] in
theorem gap_pos {r : Bool} {c j : I} (e : N.eligible r c j) : 0 < N.A r c j := by
  cases r <;> simp [eligible,higher,A] at * <;> grind

omit [Add I] in
theorem win_full {r t : Bool} {a b c j : I} (hf : N.full t a b)
    (h : N.score t a b j < N.score t a b c) : 0 < N.G r c j t a b := by
  unfold score at h
  rw [relu_pos_eq hf.1, relu_pos_eq hf.2] at h
  unfold rawX rawY at h
  cases r <;> simp [G,A,B,xx] <;> grind

omit [Add I] in
theorem loss_raw {r t : Bool} {a b c j : I} (e : N.eligible r c j)
    (h : N.score t a b c < N.score t a b j) : N.G r c j t a b < 0 := by
  unfold score at h
  cases r
  · change N.higher c j at e
    have hw : 0 < N.w c - N.w j := by have := e.1; grind
    have hz : 0 < N.z c - N.z j := by have := e.2; grind
    have g := typeB_loss (x := N.rawX t a b) (y := N.rawY t a b)
      (t := N.bias c - N.bias j) hw hz (by grind)
    exact g
  · change N.w c < N.w j ∧ N.z j < N.z c ∧ N.bias j < N.bias c at e
    have hz : 0 < N.z c - N.z j := by grind
    have hb : 0 < N.bias c - N.bias j := by grind
    have g := (typeA_loss (a := N.w j - N.w c) (x := N.rawX t a b) (y := N.rawY t a b)
      hz hb (by grind)).2
    unfold rawX rawY at g
    simp [G,A,B,xx]
    grind

omit [Add I] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem score_swap (a b j : I) : N.score true a b j = N.score false b a j := by
  simp [score,rawX,rawY,Semiring.add_comm]

omit [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem wins (ok : N.Correct) (comm : ∀ a b : I, a+b = b+a)
    {t : Bool} {a b c j : I} (eq : a+b=c) (ne : c ≠ j) :
    N.score t a b j < N.score t a b c := by
  subst c
  cases t
  · exact ok a b j ne
  · rw [score_swap, score_swap, comm a b]
    exact ok b a j (by rw [comm b a]; exact ne)

omit [Add I] [DecidableLE R] in
theorem eligible_ne {r : Bool} {c j : I} (e : N.eligible r c j) : c ≠ j := by
  intro h
  subst j
  cases r <;> simp [eligible,higher] at e <;> grind

/-- A rectangle of two full anchor cells and two rival cells forces a
signed determinant. The same det is used on either operand. -/
theorem edge (ok : N.Correct) (comm : ∀ a b : I, a+b = b+a)
    {r t : Bool} {a u b v c j k : I}
    (ej : N.eligible r c j) (ek : N.eligible r c k)
    (ab : a+b=c) (uv : u+v=c) (ub : u+b=j) (av : a+v=k)
    (ha : N.full t a b) (hu : N.full t u v) :
    0 < N.det r c j k * (N.Y t a - N.Y t u) := by
  have cj := N.eligible_ne ej
  have ck := N.eligible_ne ek
  have f := cancel_fixed (N.win_full (r := r) ha (N.wins ok comm ab cj))
    (N.loss_raw ej (N.wins ok comm ub (Ne.symm cj)))
  have g := cancel_fixed (N.win_full (r := r) hu (N.wins ok comm uv ck))
    (N.loss_raw ek (N.wins ok comm av (Ne.symm ck)))
  exact determinant _ _ _ _ _ _ _ _ (N.gap_pos ej) (N.gap_pos ek) f g

end Net
end Universal

/- ========== Tiling ========== -/

namespace Universal
open Std Lean.Grind
variable {n : Nat} [NeZero n]

def PrimeSize (n : Nat) : Prop := ∀ a b : Nat, n=a*b → a=1 ∨ b=1

omit [NeZero n] in
theorem maximal (E : Fin n → Fin n → Prop) (ref : ∀ i, E i i)
    (sym : ∀ i j, E i j → E j i) (l : List (Fin n)) :
    ∃ P : Fin n → Prop, (∀ i j, P i → P j → E i j) ∧
    ∀ i ∈ l, (∀ j, P j → E i j) → P i := by
  classical
  induction l with
  | nil => exact ⟨fun _ => False, by simp, by simp⟩
  | cons x l ih =>
    obtain ⟨P,cl,m⟩ := ih
    by_cases g : ∀ j, P j → E x j
    · refine ⟨fun j => j=x ∨ P j, ?_, ?_⟩
      · intro i j h k
        rcases h with rfl|a <;> rcases k with rfl|b
        · apply ref
        · exact g _ b
        · exact sym _ _ (g _ a)
        · exact cl _ _ a b
      · intro i he f
        rcases List.mem_cons.mp he with rfl|hi
        · exact .inl rfl
        · exact .inr (m i hi (fun j h => f _ (.inr h)))
    · refine ⟨P,cl,?_⟩
      intro i he f
      rcases List.mem_cons.mp he with rfl|hi
      · exact False.elim (g f)
      · exact m _ hi f

def tiles (C S : List (Fin n)) := C.flatMap fun a => S.map fun b => b-a

omit [NeZero n] in
theorem tile_count (C S : List (Fin n)) : (tiles C S).length = C.length*S.length := by
  induction C with
  | nil => simp [tiles]
  | cons a C ih =>
    simp only [tiles,List.flatMap_cons,List.length_append,List.length_map,List.length_cons] at *
    rw [ih,Nat.add_mul]; omega

theorem tiling (C S : List (Fin n)) (nc : C.Nodup) (ns : S.Nodup)
    (un : ∀ t i j : Fin n, i ∈ C → j ∈ C → i+t ∈ S → j+t ∈ S → i=j) :
    (tiles C S).Nodup := by
  induction C with
  | nil => simp [tiles]
  | cons a C ih =>
    obtain ⟨na,nc⟩ := List.nodup_cons.mp nc
    refine List.nodup_append.mpr ⟨?_, ih nc (fun t i j hi hj => un t i j
      (List.mem_cons_of_mem _ hi) (List.mem_cons_of_mem _ hj)),?_⟩
    · exact List.Pairwise.map _ (by intro i j ne; change i ≠ j at ne; grind) ns
    · intro x hx y hy eq
      obtain ⟨b,hb,rfl⟩ := List.mem_map.mp hx
      obtain ⟨j,hj,h⟩ := List.mem_flatMap.mp hy
      obtain ⟨k,hk,rfl⟩ := List.mem_map.mp h
      have e := un (b-a) a j (by simp) (by simp [hj])
        (by rw [show a+(b-a)=b by grind]; exact hb) (by rw [show j+(b-a)=k by grind]; exact hk)
      exact na (e.symm ▸ hj)

variable {R : Type} [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]

theorem minimum_on {I : Type} (f : I → R) (P : I → Prop) (l : List I) :
    (∃ i ∈ l, P i) → ∃ i, P i ∧ ∀ j ∈ l, P j → f i ≤ f j := by
  classical
  induction l with
  | nil => simp
  | cons x l ih =>
    intro ex
    by_cases e : ∃ i ∈ l, P i
    · obtain ⟨i,hi,h⟩ := ih e
      by_cases b : P x ∧ f x < f i
      · refine ⟨x,b.1,?_⟩
        intro j hj pj
        rcases List.mem_cons.mp hj with rfl|q
        · grind
        · exact le_trans (le_of_lt b.2) (h _ q pj)
      · refine ⟨i,hi,?_⟩
        intro j hj pj
        rcases List.mem_cons.mp hj with rfl|q
        · grind
        · exact h _ q pj
    · have px : P x := by obtain ⟨i,hi,p⟩ := ex; rcases List.mem_cons.mp hi with rfl|m; exact p; exact False.elim (e ⟨i,m,p⟩)
      refine ⟨x,px,?_⟩
      intro j hj pj
      rcases List.mem_cons.mp hj with rfl|q
      · grind
      · exact False.elim (e ⟨_,q,pj⟩)

omit [NeZero n] in
theorem minAt (f : Fin n → R) (P : Fin n → Prop) (ex : ∃ i, P i) :
    ∃ i, P i ∧ ∀ j, P j → f i ≤ f j := by
  obtain ⟨i,pi⟩ := ex
  obtain ⟨a,pa,h⟩ := minimum_on f P (List.finRange n) ⟨i,List.mem_finRange _,pi⟩
  exact ⟨a,pa,fun j => h j (List.mem_finRange _)⟩

def red (f g : Fin n → R) (i j : Fin n) := f i < f j ↔ g i < g j
def source (f g : Fin n → R) (i : Fin n) := ∀ j, f j < f i → ¬ g j < g i

/-- Each translate of an inclusion-maximal chain meets the minimal elements
exactly once. Counting the translates tiles the cyclic group. -/
theorem prime_rigidity (p : PrimeSize n) (f g : Fin n → R)
    (fi : ∀ i j, i ≠ j → f i ≠ f j) (gi : ∀ i j, i ≠ j → g i ≠ g j)
    (inv : ∀ i j t, red f g i j ↔ red f g (i+t) (j+t)) :
    (∀ i j, red f g i j) ∨ (∀ i j, i ≠ j → ¬ red f g i j) := by
  classical
  have sym (i j : Fin n) (e : red f g i j) : red f g j i := by
    by_cases h : i=j
    · subst i; exact e
    have := fi _ _ h
    have := gi _ _ h
    unfold red at *
    grind
  have avoid (x y) (hx : source f g x) (hy : source f g y) (e : red f g x y) : x=y := by
    rcases lt_trichotomy (f x) (f y) with lt|eq|gt
    · exact False.elim (hy _ lt (e.mp lt))
    · exact Classical.byContradiction (fun ne => fi x y ne eq)
    · exact False.elim (hx _ gt ((sym _ _ e).mp gt))
  obtain ⟨P,cl,m⟩ := maximal (red f g) (fun i => by unfold red; grind) sym (List.finRange n)
  have mx (i) := m i (List.mem_finRange _)
  have non : ∃ i, P i := by
    apply Classical.byContradiction; intro h
    exact h ⟨0,mx 0 (fun j hj => False.elim (h ⟨_,hj⟩))⟩
  have hit (t : Fin n) : ∃ i, P i ∧ source f g (i+t) := by
    obtain ⟨a,ha,lo⟩ := minAt (fun i => f (i+t)) P non
    refine ⟨a,ha,?_⟩
    intro j lt gt
    have mem : P (j-t) := by
      apply mx
      intro k hk
      apply (inv _ _ t).mpr
      rw [show j-t+t=j by grind]
      have h : f (a+t) ≤ f (k+t) := lo k hk
      have e := (inv a k t).mp (cl _ _ ha hk)
      have r : g (a+t) ≤ g (k+t) := by
        by_cases eq : a+t=k+t
        · rw [eq]; grind
        have := fi _ _ eq
        unfold red at e
        grind
      exact iff_of_true (lt_of_lt_of_le lt h) (lt_of_lt_of_le gt r)
    have l : f (a+t) ≤ f (j-t+t) := lo _ mem
    rw [show j-t+t=j by grind] at l
    grind
  let C := (List.finRange n).filter (fun i => decide (P i))
  let S := (List.finRange n).filter (fun i => decide (source f g i))
  have mc (i) : i ∈ C ↔ P i := by simp [C,List.mem_finRange]
  have ms (i) : i ∈ S ↔ source f g i := by simp [S,List.mem_finRange]
  have cover (t) : ∃ i ∈ C, i+t ∈ S := by
    obtain ⟨i,hi,h⟩ := hit t
    exact ⟨i,(mc _).mpr hi,(ms _).mpr h⟩
  have unique (t i j : Fin n) (hi : i ∈ C) (hj : j ∈ C) (x : i+t ∈ S) (y : j+t ∈ S) : i=j := by
    apply Classical.byContradiction; intro ne
    have e := (inv _ _ t).mp (cl i j ((mc _).mp hi) ((mc _).mp hj))
    have bad := avoid _ _ ((ms _).mp x) ((ms _).mp y) e
    exact ne (show i=j by grind)
  have nd := tiling C S ((List.nodup_finRange n).sublist List.filter_sublist)
    ((List.nodup_finRange n).sublist List.filter_sublist) unique
  have perm : (tiles C S).Perm (List.finRange n) := by
    apply (List.perm_ext_iff_of_nodup nd (List.nodup_finRange n)).mpr
    intro t
    obtain ⟨i,hi,hs⟩ := cover t
    exact iff_of_true (List.mem_flatMap.mpr ⟨i,hi,List.mem_map.mpr ⟨i+t,hs,by grind⟩⟩) (List.mem_finRange _)
  have eq := perm.length_eq
  rw [tile_count,List.length_finRange] at eq
  rcases p _ _ eq.symm with h|h
  · obtain ⟨a,ha⟩ := List.length_eq_one_iff.mp h
    have every (j) : source f g j := by
      obtain ⟨i,hc,hs⟩ := cover (j-a)
      rw [ha,List.mem_singleton] at hc
      rw [hc,show a+(j-a)=j by grind] at hs
      exact (ms _).mp hs
    right
    intro i j ne e
    exact ne (avoid i j (every i) (every j) e)
  · obtain ⟨a,ha⟩ := List.length_eq_one_iff.mp h
    have every (j) : P j := by
      obtain ⟨i,hc,hs⟩ := cover (a-j)
      rw [ha,List.mem_singleton] at hs
      have e : i=j := by grind
      exact e ▸ (mc i).mp hc
    exact .inl (fun i j => cl i j (every i) (every j))
end Universal

/- ========== Base ========== -/

namespace Universal
open Std Lean.Grind
variable {n : Nat} [NeZero n]

theorem index_comm (a b : Fin n) : a+b=b+a := by grind
theorem index_diff (a u b : Fin n) (h : u ≠ a) : u+b ≠ a+b := by grind
theorem change_label (a c d : Fin n) : a+(c-a)=c ∧ (a+d)+(c-a)=c+d := by grind
theorem shift_ne (a d : Fin n) (nz : d ≠ 0) : a ≠ a+d := by grind
theorem index_offset (a b : Fin n) (ne : a ≠ b) : b-a ≠ 0 ∧ a+(b-a)=b := by grind
theorem shifted_labels (a c d : Fin n) : a+(c-a)=c ∧ (a+d)+(c-(a+d))=c ∧
    (a+d)+(c-a)=c+d ∧ a+(c-(a+d))=c-d := by grind
theorem recover_col (c a : Fin n) : (c-a)+a=c := by grind
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R]
def agree (x u w v : R) := (x<u ∧ w<v) ∨ (u<x ∧ v<w)

omit [DecidableLE R] in
theorem concord {x u w v : R} (h : 0 < (x-u)*(w-v)) : agree x u w v := by
  have := OrderedRing.mul_pos_iff.mp h
  unfold agree
  grind

theorem before_relu {x u w v b : R}
    (h : 0 < (relu (x+b) - relu (u+b)) * (w-v)) : agree x u w v := by
  have p := concord h
  unfold agree at *
  have l (e : x ≤ u) := relu_mono (show x+b ≤ u+b by grind)
  have r (e : u ≤ x) := relu_mono (show u+b ≤ x+b by grind)
  rcases p with ⟨p,q⟩ | ⟨p,q⟩
  · exact .inl ⟨by by_cases g : u ≤ x; · have := r g; grind
                   · grind, q⟩
  · exact .inr ⟨by by_cases g : x ≤ u; · have := l g; grind
                   · grind, q⟩


omit [DecidableLE R] in
theorem maxN (f : Fin n → R) : ∃ i, ∀ j, f j ≤ f i := by
  obtain ⟨i,_,h⟩ := minAt (fun j => -f j) (fun _ => True) ⟨0,trivial⟩
  exact ⟨i,fun j => by have p : -f i ≤ -f j := h j trivial; grind⟩

omit [DecidableLE R] in
theorem minN (f : (Fin n) → R) : ∃ i : (Fin n), ∀ j, f i ≤ f j := by
  obtain ⟨i,h⟩ := maxN (fun j => -f j)
  exact ⟨i,fun j => by have p : -f j ≤ -f i := h j; grind⟩

/- Strictness rules out ties using just the maximum and minimum of
the OTHER readout coordinate. -/
omit [DecidableLE R] in
theorem strict_step {x u y v : R} (w z : (Fin n) → R) (d : (Fin n))
    (h : ∀ c, agree x u (w c) (w (c+d)) ∨ agree y v (z c) (z (c+d))) : x ≠ u := by
  intro e
  obtain ⟨i,hi⟩ := maxN z
  obtain ⟨j,hj⟩ := minN z
  have a := h i
  have b := h j
  have c := hi (i+d)
  have f := hj (j+d)
  unfold agree at a b
  grind

def rising (f : (Fin n) → R) (d i : (Fin n)) := f i < f (i+d)
def same (f g : (Fin n) → R) (d i : (Fin n)) := rising f d i ↔ rising g d i

omit [DecidableLE R] in
theorem both_ways (f : (Fin n) → R) (d : (Fin n)) (ne : ∀ i, f i ≠ f (i+d)) :
    (∃ i, rising f d i) ∧ (∃ i, ¬rising f d i) := by
  obtain ⟨i,hi⟩ := maxN f
  obtain ⟨j,hj⟩ := minN f
  have c := hi (i+d)
  have h := hj (j+d)
  have := ne j
  unfold rising
  exact ⟨⟨j,by grind⟩,⟨i,by grind⟩⟩

omit [NeZero n] in
theorem boolean_colors {P Q S T : (Fin n) → Prop}
    (pp : (∃ i, P i) ∧ (∃ i, ¬ P i)) (qq : (∃ i, Q i) ∧ (∃ i, ¬ Q i))
    (ss : (∃ i, S i) ∧ (∃ i, ¬ S i)) (tt : (∃ i, T i) ∧ (∃ i, ¬ T i))
    (h : ∀ i j, (P i ↔ S j) ∨ (Q i ↔ T j)) (a c : (Fin n)) :
    (P a ↔ Q a) ↔ ¬(S c ↔ T c) := by
  obtain ⟨⟨p,hp⟩,⟨p',hp'⟩⟩ := pp
  obtain ⟨⟨q,hq⟩,⟨q',hq'⟩⟩ := qq
  obtain ⟨⟨s,hs⟩,⟨s',hs'⟩⟩ := ss
  obtain ⟨⟨t,ht⟩,⟨t',ht'⟩⟩ := tt
  have a1 := h a s
  have a2 := h a s'
  have a3 := h a t
  have a4 := h a t'
  have b1 := h p c
  have b2 := h p' c
  have b3 := h q c
  have b4 := h q' c
  grind

namespace Net
variable (N : Net (Fin n) R)
theorem paired (ok : N.Correct) (t : Bool) (d : (Fin n)) (nz : d ≠ 0) (a c : (Fin n)) :
    agree (N.X t a) (N.X t (a+d)) (N.w c) (N.w (c+d)) ∨
    agree (N.Y t a) (N.Y t (a+d)) (N.z c) (N.z (c+d)) := by
  obtain ⟨h,e⟩ := change_label a c d
  have ne := shift_ne c d nz
  have u := N.wins ok index_comm (t:=t) h ne
  have v := N.wins ok index_comm (t:=t) e (Ne.symm ne)
  unfold score at u v
  by_cases q : 0 < (relu (N.rawX t a (c-a))-relu (N.rawX t (a+d) (c-a)))*(N.w c-N.w (c+d))
  · exact .inl (before_relu q)
  · have g : 0 < (relu (N.rawY t a (c-a))-relu (N.rawY t (a+d) (c-a)))*(N.z c-N.z (c+d)) := by grind
    exact .inr (before_relu g)

theorem differences (ok : N.Correct) (t : Bool) (d : (Fin n)) (nz : d ≠ 0) :
    (∀ a, N.X t a ≠ N.X t (a+d)) ∧ (∀ a, N.Y t a ≠ N.Y t (a+d)) ∧
    (∀ c, N.w c ≠ N.w (c+d)) ∧ (∀ c, N.z c ≠ N.z (c+d)) := by
  have h := N.paired ok t d nz
  refine ⟨fun a => strict_step N.w N.z d (h a),
    fun a => strict_step N.z N.w d (fun c => (h a c).symm),?_,?_⟩
  · intro c
    apply strict_step (y:=N.z c) (v:=N.z (c+d)) (N.X t) (N.Y t) d
    intro a
    have := h a c
    unfold agree at *
    grind
  · intro c
    apply strict_step (y:=N.w c) (v:=N.w (c+d)) (N.Y t) (N.X t) d
    intro a
    have := h a c
    unfold agree at *
    grind

theorem color (ok : N.Correct) (t : Bool) (d : (Fin n)) (nz : d ≠ 0) (a c : (Fin n)) :
    same (N.X t) (N.Y t) d a ↔ ¬ same N.w N.z d c := by
  obtain ⟨x,y,w,z⟩ := N.differences ok t d nz
  apply boolean_colors (both_ways _ d x) (both_ways _ d y) (both_ways _ d w) (both_ways _ d z) _ a c
  intro i j
  have := N.paired ok t d nz i j
  unfold rising agree at *
  grind
theorem distinct_values (ok : N.Correct) (t : Bool) (a b : (Fin n)) (ne : a ≠ b) :
    N.X t a ≠ N.X t b ∧ N.Y t a ≠ N.Y t b ∧ N.w a ≠ N.w b ∧ N.z a ≠ N.z b := by
  obtain ⟨nz,e⟩ := index_offset a b ne
  obtain ⟨x,y,w,z⟩ := N.differences ok t (b-a) nz
  have h := And.intro (x a) (And.intro (y a) (And.intro (w a) (z a)))
  rw [e] at h
  exact h

def strictX : Prop := ∀ t a b, a ≠ b → N.X t a ≠ N.X t b
def aligned : Prop := ∀ t a u, N.X t a < N.X t u ↔ N.Y t a < N.Y t u

def opposites : Prop := ∀ t a u, N.X t a < N.X t u ↔ N.Y t u < N.Y t a
end Net
end Universal

/- ========== Global ========== -/

namespace Universal
open Std Lean.Grind
variable {n : Nat} [NeZero n]
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R]
namespace Net
variable (N : Net (Fin n) R)

theorem identity_color (ok : N.Correct) (t : Bool) (a b c : Fin n) (ne : a ≠ b) :
    red (N.X t) (N.Y t) a b ↔ ¬ red N.w N.z c (c+(b-a)) := by
  obtain ⟨nz,eq⟩ := index_offset a b ne
  have h := N.color ok t _ nz a c
  unfold same rising at h
  rw [eq] at h
  exact h

theorem invariant (ok : N.Correct) (i j t : Fin n) :
    red N.w N.z i j ↔ red N.w N.z (i+t) (j+t) := by
  by_cases h : i=j
  · subst j; unfold red; grind
  obtain ⟨nz,e⟩ := index_offset i j h
  have a := N.color ok false _ nz 0 i
  have b := N.color ok false _ nz 0 (i+t)
  unfold same rising at a b
  rw [e] at a
  rw [show i+t+(j-i)=j+t by grind] at b
  unfold red; grind

def Aorder : Prop := N.aligned ∧ ∀ i j, N.w i < N.w j ↔ N.z j < N.z i
def Border : Prop := N.opposites ∧ ∀ i j, N.w i < N.w j ↔ N.z i < N.z j

theorem uniform (ok : N.Correct)
    (uni : (∀ i j, red N.w N.z i j) ∨ (∀ i j, i ≠ j → ¬ red N.w N.z i j)) :
    N.Aorder ∨ N.Border := by
  rcases uni with pos|neg
  · right
    refine ⟨?_,pos⟩
    intro t a b
    by_cases h : a=b
    · subst b; grind
    have neq := (N.distinct_values ok t a b h).2.1
    have e : ¬red (N.X t) (N.Y t) a b :=
      fun k => (N.identity_color ok t a b a h).mp k (pos _ _)
    unfold red at e
    grind
  · left
    constructor
    · intro t a b
      by_cases h : a=b
      · subst b; grind
      apply (N.identity_color ok t a b a h).mpr
      rw [(index_offset a b h).2]
      exact neg a b h
    · intro i j
      by_cases h : i=j
      · subst j; grind
      have neq := (N.distinct_values ok false i j h).2.2.2
      have e := neg i j h
      unfold red at e
      grind

theorem prime_order (ok : N.Correct) (p : PrimeSize n) : N.Aorder ∨ N.Border := by
  exact N.uniform ok (prime_rigidity p _ _
    (fun i j h => (N.distinct_values ok false i j h).2.2.1)
    (fun i j h => (N.distinct_values ok false i j h).2.2.2) (N.invariant ok))
theorem transfer (ok : N.Correct) {r t : Bool} {c d i : (Fin n)}
    (e : N.eligible r c (c+d)) (f : N.eligible r c (c-d))
    (hi : N.full t i (c-i)) (hj : N.full t (i+d) (c-(i+d))) :
    0 < N.det r c (c+d) (c-d) * (N.Y t i - N.Y t (i+d)) := by
  obtain ⟨ab,uv,ub,av⟩ := shifted_labels i c d
  exact N.edge ok index_comm e f ab uv ub av hi hj

omit [NeZero n] [DecidableLE R] in
theorem higher_ne {c j : (Fin n)} (h : N.higher c j) : c ≠ j :=
  N.eligible_ne (r := false) h

theorem axis_full (ok : N.Correct) (opp : N.opposites)
    {t : Bool} {a b u : (Fin n)} (dom : N.higher (a+b) (u+b)) :
    (N.X t u < N.X t a → 0 < N.rawX t a b) ∧
    (N.X t a < N.X t u → 0 < N.rawY t a b) := by
  have ne := N.higher_ne dom
  have ha : N.score t a b (u+b) < N.score t a b (a+b) := N.wins ok index_comm rfl ne
  have hu : N.score t u b (a+b) < N.score t u b (u+b) := N.wins ok index_comm rfl (Ne.symm ne)
  unfold score at ha hu
  constructor
  · intro le
    have y := (opp t u a).mp le
    by_cases hh : 0 < N.rawX t a b
    · exact hh
    have xx : N.rawX t u b ≤ 0 := by unfold rawX at *; grind
    have yy := relu_mono (show N.rawY t a b ≤ N.rawY t u b by unfold rawY; grind)
    have hh' : N.rawX t a b ≤ 0 := by grind
    rw [relu_zero hh'] at ha
    rw [relu_zero xx] at hu
    have := OrderedRing.mul_nonneg (show 0 ≤ N.z (a+b)-N.z (u+b) by have := dom.2; grind)
      (show 0 ≤ relu (N.rawY t u b)-relu (N.rawY t a b) by grind)
    grind
  · intro le
    have y := (opp t a u).mp le
    by_cases hh : 0 < N.rawY t a b
    · exact hh
    have yy : N.rawY t u b ≤ 0 := by unfold rawY at *; grind
    have xx := relu_mono (show N.rawX t a b ≤ N.rawX t u b by unfold rawX; grind)
    have hh' : N.rawY t a b ≤ 0 := by grind
    rw [relu_zero hh'] at ha
    rw [relu_zero yy] at hu
    have := OrderedRing.mul_nonneg (show 0 ≤ N.w (a+b)-N.w (u+b) by have := dom.1; grind)
      (show 0 ≤ relu (N.rawX t u b)-relu (N.rawX t a b) by grind)
    grind

theorem a_full (ok : N.Correct) (al : N.aligned) {a b u : (Fin n)}
    (earlier : N.X false u < N.X false a)
    (elig : N.eligible true (a+b) (u+b)) : N.full false a b := by
  have ne := N.eligible_ne elig
  have ha := N.wins ok index_comm (t := false) (a := a) (b := b) rfl ne
  have hu := N.wins ok index_comm (t := false) (a := u) (b := b) rfl (Ne.symm ne)
  change N.w (a+b) < N.w (u+b) ∧ N.z (u+b) < N.z (a+b) ∧ N.bias (u+b) < N.bias (a+b) at elig
  have ex := (al false u a).mp earlier
  have xr : N.rawX false u b < N.rawX false a b := by unfold rawX; grind
  have yr : N.rawY false u b < N.rawY false a b := by unfold rawY; grind
  unfold score at hu ha
  have low : 0 < N.rawX false u b :=
    (typeA_loss (a := N.w (u+b)-N.w (a+b)) (b := N.z (a+b)-N.z (u+b))
      (x := N.rawX false u b) (y := N.rawY false u b) (t := N.bias (a+b)-N.bias (u+b))
      (by grind) (by grind) (by grind)).1
  refine ⟨lt_trans low xr, ?_⟩
  by_cases p : 0 < N.rawY false a b
  · exact p
  rw [relu_zero (show N.rawY false a b ≤ 0 by grind),relu_pos_eq (lt_trans low xr)] at ha
  rw [relu_zero (show N.rawY false u b ≤ 0 by grind),relu_pos_eq low] at hu
  have := OrderedRing.mul_pos (show 0 < N.w (u+b)-N.w (a+b) by grind)
    (show 0 < N.rawX false a b - N.rawX false u b by grind)
  grind

def corner (c a : (Fin n)) (lo : Bool) := ∀ t u,
  let j := if t then c-a else a
  u ≠ j → if lo then N.X t j < N.X t u else N.X t u < N.X t j

theorem top_boundary (ok : N.Correct) (opp : N.opposites) (sx : N.strictX)
    {c : (Fin n)} (high : ∀ j, j ≠ c → N.higher c j) {a : (Fin n)}
    (off : ¬N.full false a (c-a)) : N.corner c a true ∨ N.corner c a false := by
  have extreme (t : Bool) (i j : (Fin n)) (add : i+j=c) (u : (Fin n)) (ne : u ≠ i) :
      (N.rawX t i j ≤ 0 → N.X t i < N.X t u) ∧
      (N.rawY t i j ≤ 0 → N.X t u < N.X t i) := by
    have diff := index_diff i u j ne
    have dom : N.higher (i+j) (u+j) := by rw [add] at diff ⊢; exact high _ diff
    have p := N.axis_full ok opp (t := t) dom
    have := sx t u i ne
    grind
  by_cases h : 0 < N.rawX false a (c-a)
  · have hy : N.rawY false a (c-a) ≤ 0 := by
      have nh : ¬ 0 < N.rawY false a (c-a) := fun q => off ⟨h,q⟩
      grind
    right
    intro t u
    cases t
    · exact fun ne => (extreme false a (c-a) (shifted_labels a c 1).1 u ne).2 hy
    · exact fun ne => (extreme true (c-a) a (recover_col c a) u ne).2
        (by simpa [rawY,Semiring.add_comm] using hy)
  · have hx : N.rawX false a (c-a) ≤ 0 := by grind
    left
    intro t u
    cases t
    · exact fun ne => (extreme false a (c-a) (shifted_labels a c 1).1 u ne).1 hx
    · exact fun ne => (extreme true (c-a) a (recover_col c a) u ne).1
        (by simpa [rawX,Semiring.add_comm] using hx)

def flip : Net (Fin n) R := ⟨N.Y,N.X,N.z,N.w,N.bias⟩

omit [NeZero n] [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] in
theorem flip_ok (ok : N.Correct) : N.flip.Correct := by
  intro a b j ne
  have eq (k : (Fin n)) : N.flip.score false a b k = N.score false a b k := by
    simp [score,rawX,rawY,flip,Semiring.add_comm]
  rw [eq,eq]
  exact ok a b j ne

/-- On the matching of the lowest first weight c, there must be a cell
where the second activation vanishes. Compare with the other extreme p
at a maximizing column of the raw score gap. This avoids sums of matching scores. -/
theorem inactive (ok : N.Correct) {c p : (Fin n)} (w : N.w c < N.w p)
    (z : N.z p < N.z c) (b : N.bias p ≤ N.bias c) :
    ∃ a, N.rawY false a (c-a) ≤ 0 := by
  let proj := fun i => (N.w c-N.w p)*N.X true i + (N.z c-N.z p)*N.Y true i
  obtain ⟨v,hv⟩ := maxN proj
  let a := p-v
  have ne : c ≠ p := by intro e; subst p; grind
  have h := N.wins ok index_comm (t := false) (shifted_labels a c 1).1 ne
  have g := N.wins ok index_comm (t := false) (recover_col p v) (Ne.symm ne)
  change N.score false a v c < N.score false a v p at g
  unfold score at g h
  have xpos : 0 < N.rawX false a v := by
    apply Classical.byContradiction
    intro nx
    rw [relu_zero (show N.rawX false a v ≤ 0 by grind)] at g
    have hy : 0 ≤ relu (N.rawY false a v) := by unfold relu; split <;> grind
    have := OrderedRing.mul_nonneg (show 0 ≤ N.z c-N.z p by grind) hy
    grind
  refine ⟨a,?_⟩
  apply Classical.byContradiction
  intro bad
  have ypos : 0 < N.rawY false a (c-a) := by grind
  rw [relu_pos_eq ypos] at h
  rw [relu_pos_eq xpos] at g
  have dx := OrderedRing.mul_nonneg (show 0 ≤ N.w p-N.w c by grind)
    (show 0 ≤ relu (N.rawX false a (c-a)) - N.rawX false a (c-a) by
      have := le_relu (N.rawX false a (c-a)); grind)
  have dy := OrderedRing.mul_nonneg (show 0 ≤ N.z c-N.z p by grind)
    (show 0 ≤ relu (N.rawY false a v) - N.rawY false a v by
      have := le_relu (N.rawY false a v); grind)
  have cp : 0 < (N.w c-N.w p)*N.rawX false a (c-a) +
      (N.z c-N.z p)*N.rawY false a (c-a) + (N.bias c-N.bias p) := by grind
  have pc : (N.w c-N.w p)*N.rawX false a v +
      (N.z c-N.z p)*N.rawY false a v + (N.bias c-N.bias p) < 0 := by grind
  have q := hv (c-a)
  unfold proj at q
  simp only [rawX,rawY,Bool.not_false] at cp pc
  grind

end Net
end Universal

/- ========== Large ========== -/

namespace Universal
open Std Lean.Grind
variable {n : Nat} [NeZero n]

omit [NeZero n] in
theorem cover_size (l : List (Fin n)) (h : ∀ i, i ∈ l) : n ≤ l.length := by
  have sub (s : List (Fin n)) (nd : s.Nodup) (u : List (Fin n)) (inc : ∀ i ∈ s, i ∈ u) :
      s.length ≤ u.length := by
    induction s generalizing u with
    | nil => simp
    | cons a s ih =>
      obtain ⟨na,ns⟩ := List.nodup_cons.mp nd
      have ha := inc a (by simp)
      have hh := ih ns (u.erase a) (by
        intro b hb
        rw [List.mem_erase_of_ne (show b≠a by intro e; subst b; contradiction)]
        exact inc _ (by simp [hb]))
      have hn : u ≠ [] := by intro e; subst u; simp at ha
      have := List.length_pos_iff.mpr hn
      rw [List.length_erase_of_mem ha] at hh
      simp; omega
  simpa using sub (List.finRange n) (List.nodup_finRange _) l (fun i _ => h i)

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R]
namespace Net
variable (N : Net (Fin n) R)

/-- Choose a largest full Y. For each nonzero displacement at least one of
its two neighbors is missing. Reflecting the missing set covers the rest. -/
theorem reflection_bound (ok : N.Correct) {r : Bool} {c : Fin n}
    (all : ∀ j, j ≠ c → N.eligible r c j)
    (bad : List (Fin n)) (off : ∀ i, ¬N.full false i (c-i) → i ∈ bad) :
    n ≤ 1+2*bad.length := by
  classical
  by_cases ex : ∃ a, N.full false a (c-a)
  · obtain ⟨m,hm,max⟩ := minAt (fun a => -N.Y false a) (fun a => N.full false a (c-a)) ex
    let refl := fun x : Fin n => m+(m-x)
    have cover : ∀ x, x ∈ m :: (bad ++ bad.map refl) := by
      intro x
      by_cases e : x=m
      · simp [e]
      by_cases hx : N.full false x (c-x)
      · have hv : ¬N.full false (refl x) (c-refl x) := by
          intro hr
          have e1 := all (c+(m-x)) (by grind)
          have e2 := all (c-(m-x)) (by grind)
          have left := N.transfer ok (d:=m-x) e1 e2 hx (by rw [show x+(m-x)=m by grind]; exact hm)
          rw [show x+(m-x)=m by grind] at left
          have right := N.transfer ok (d:=m-x) e1 e2 hm hr
          change 0 < _ * (N.Y false m - N.Y false (refl x)) at right
          have a : -N.Y false m ≤ -N.Y false x := max _ hx
          have b : -N.Y false m ≤ -N.Y false (refl x) := max _ hr
          have k := common_sign left right
          grind
        exact List.mem_cons_of_mem _ (List.mem_append_right _ (List.mem_map.mpr ⟨refl x,off _ hv,by unfold refl; grind⟩))
      · exact List.mem_cons_of_mem _ (List.mem_append_left _ (off _ hx))
    have h := cover_size _ cover
    simp only [List.length_cons,List.length_append,List.length_map] at h
    omega
  · have h := cover_size bad (fun i => off i (fun a => ex ⟨i,a⟩))
    omega

def Aext (c : Fin n) : Prop :=
  N.Aorder ∧ ∀ j, j ≠ c → N.eligible true c j

theorem get_anchor (ok : N.Correct) (al : N.Aorder)
    {c p : Fin n} (ne : p ≠ c) (b : N.bias p ≤ N.bias c)
    (low : ∀ j, j ≠ c → N.w c < N.w j ∧ N.z j < N.z c) : N.Aext c := by
  obtain ⟨a,off⟩ := N.inactive ok (low p ne).1 (low p ne).2 b
  refine ⟨al,?_⟩
  intro j nj
  obtain ⟨w,z⟩ := low j nj
  have h := N.wins ok index_comm (t := false) (shifted_labels a c 1).1 (Ne.symm nj)
  unfold score at h
  rw [relu_zero off] at h
  have hx : 0 ≤ relu (N.rawX false a (c-a)) := by unfold relu; split <;> grind
  have := OrderedRing.mul_nonneg (show 0 ≤ N.w j-N.w c by grind) hx
  exact ⟨w,z,by grind⟩

theorem get_A (ok : N.Correct) (al : N.Aorder) (h : 2 ≤ n) :
    (∃ c, N.Aext c) ∨ ∃ c, N.flip.Aext c := by
  obtain ⟨c,hc⟩ := minN N.w
  obtain ⟨p,hp⟩ := maxN N.w
  have low (j) (ne : j ≠ c) : N.w c < N.w j := by
    have := hc j; have := (N.distinct_values ok false j c ne).2.2.1; grind
  have high (j) (ne : j ≠ p) : N.w j < N.w p := by
    have := hp j; have := (N.distinct_values ok false j p ne).2.2.1; grind
  have ne : p ≠ c := by
    intro e; subst p
    have d : c+1 ≠ c := Ne.symm (shift_ne c 1 (by simp; omega))
    have := high _ d; have := low _ d; grind
  by_cases b : N.bias p ≤ N.bias c
  · exact .inl ⟨c,N.get_anchor ok al ne b (fun j q => ⟨low j q,(al.2 _ _).mp (low j q)⟩)⟩
  · have flipAl : N.flip.Aorder := ⟨fun t i j => (al.1 t i j).symm, fun i j => (al.2 j i).symm⟩
    exact .inr ⟨p,N.flip.get_anchor (N.flip_ok ok) flipAl (Ne.symm ne)
      (show N.bias c ≤ N.bias p by grind)
      (fun j q => ⟨(al.2 _ _).mp (high j q),high j q⟩)⟩

theorem A_bound (ok : N.Correct) {c} (a : N.Aext c) : n ≤ 3 := by
  obtain ⟨e,he⟩ := minN (N.X false)
  apply N.reflection_bound ok a.2 [e]
  intro i off
  by_cases ne : i=e
  · simp [ne]
  have lt : N.X false e < N.X false i := by
    have := he i; have := (N.distinct_values ok false i e ne).1; grind
  exfalso
  apply off
  apply N.a_full ok a.1.1 lt
  have h := index_diff i e (c-i) (Ne.symm ne)
  rw [(shifted_labels i c 1).1] at h ⊢
  exact a.2 _ h

theorem exclude_A (ok : N.Correct) (al : N.Aorder) (h : 4 ≤ n) : False := by
  rcases N.get_A ok al (by omega) with ⟨_,a⟩|⟨_,a⟩
  · have := N.A_bound ok a; omega
  · have := N.flip.A_bound (N.flip_ok ok) a; omega

theorem get_top (ok : N.Correct) (bo : N.Border) :
    ∃ c, ∀ j, j ≠ c → N.higher c j := by
  obtain ⟨p,hp⟩ := maxN N.w
  refine ⟨p,?_⟩
  intro j ne
  have lt : N.w j < N.w p := by
    have := hp j; have := (N.distinct_values ok false j p ne).2.2.1; grind
  exact ⟨lt,(bo.2 _ _).mp lt⟩

theorem B_bound (ok : N.Correct) (bo : N.Border) : n ≤ 5 := by
  obtain ⟨c,h⟩ := N.get_top ok bo
  obtain ⟨lo,l⟩ := minN (N.X false)
  obtain ⟨hi,u⟩ := maxN (N.X false)
  have sx : N.strictX := fun t i j e => (N.distinct_values ok t i j e).1
  apply N.reflection_bound ok (r:=false) (c:=c) h [lo,hi]
  intro i off
  rcases N.top_boundary ok bo.1 sx h off with a|a
  · by_cases ne : lo=i
    · simp [ne]
    have gt : N.X false i < N.X false lo := a false lo ne
    have := l i; grind
  · by_cases ne : hi=i
    · simp [ne]
    have gt : N.X false hi < N.X false i := a false hi ne
    have := u i; grind

theorem large (p : PrimeSize n) (h : 6 ≤ n) : ¬N.Correct := by
  intro ok
  rcases N.prime_order ok p with a|b
  · exact N.exclude_A ok a (by omega)
  · have := N.B_bound ok b; omega
end Net
end Universal

/- ========== Four ========== -/

namespace Universal
open Std Lean.Grind
abbrev F4 := Fin 4
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R]

theorem hinge_super {x y u v : R} (h : x < u ↔ y < v) :
    relu (x+v) + relu (u+y) ≤ relu (x+y) + relu (u+v) := by
  unfold relu
  split <;> split <;> split <;> split <;> grind

def rect (f : Bool → F4 → R) (a b : F4) : R :=
  relu (f false a+f true b) + relu (f false (a+2)+f true (b+2)) -
  relu (f false a+f true (b+2)) - relu (f false (a+2)+f true b)

theorem rect_pos (f : Bool → F4 → R) (a b : F4)
    (h : rising (f false) 2 a ↔ rising (f true) 2 b) : 0 ≤ rect f a b := by
  have p := hinge_super h
  unfold rect
  grind

theorem rect_neg (f : Bool → F4 → R) (a b : F4)
    (h : ¬(rising (f false) 2 a ↔ rising (f true) 2 b))
    (ne : f true b ≠ f true (b+2)) : rect f a b ≤ 0 := by
  unfold rising at h
  have p := hinge_super (show f false a < f false (a+2) ↔ f true (b+2) < f true b by grind)
  unfold rect
  grind

omit [OrderedRing R] [CommRing R] [DecidableLE R] in
theorem alternate {a b c x y z : R} (ab : a < b ↔ ¬ x < y)
    (bc : b < c ↔ ¬ y < z) (ac : a < c ↔ x < z)
    (_na : a≠b) (_nb : b≠c) (_nx : x≠y) (_ny : y≠z) :
    (a<b ↔ ¬b<c) := by grind

theorem cyc4 : ∀ a b : F4, a+2+(b+2)=a+b ∧ a+2+b=a+b+2 ∧ a+(b+2)=a+b+2 ∧
    a+1+(b+1)=a+b+2 ∧ a+1+1=a+2 := by decide

namespace Net
variable (N : Net F4 R)

theorem rect_strict (ok : N.Correct) (a b : F4) :
    0 < (N.w (a+b)-N.w (a+b+2))*rect N.X a b +
        (N.z (a+b)-N.z (a+b+2))*rect N.Y a b := by
  have ne := shift_ne (a+b) 2 (by decide)
  obtain ⟨q,r,s,_,_⟩ := cyc4 a b
  have p1 := N.wins ok index_comm (t:=false) (a:=a) (b:=b) rfl ne
  have p2 := N.wins ok index_comm (t:=false) q ne
  have p3 := N.wins ok index_comm (t:=false) r (Ne.symm ne)
  have p4 := N.wins ok index_comm (t:=false) s (Ne.symm ne)
  simp only [score,rawX,rawY,Bool.not_false] at p1 p2 p3 p4
  unfold rect
  grind

theorem rect_rule (ok : N.Correct) (same2 : same N.w N.z 2 0) (a b : F4) :
    (rising (N.X false) 2 a ↔ rising (N.X true) 2 b) ↔ ¬rising N.w 2 (a+b) := by
  have x := N.color ok false 2 (by decide) a 0
  have y := N.color ok true 2 (by decide) b 0
  have z := N.color ok true 2 (by decide) b (a+b)
  have rev : (rising (N.X false) 2 a ↔ rising (N.X true) 2 b) ↔
      (rising (N.Y false) 2 a ↔ rising (N.Y true) 2 b) := by unfold same at *; grind
  have ww : rising N.w 2 (a+b) ↔ rising N.z 2 (a+b) := by unfold same at *; grind
  have pos := N.rect_strict ok a b
  constructor
  · intro h t
    have u := ww.mp t
    unfold rising at u t
    have := OrderedRing.mul_nonpos_of_nonpos_of_nonneg
      (show N.w (a+b)-N.w (a+b+2) ≤ 0 by grind) (rect_pos _ _ _ h)
    have := OrderedRing.mul_nonpos_of_nonpos_of_nonneg
      (show N.z (a+b)-N.z (a+b+2) ≤ 0 by grind) (rect_pos _ _ _ (rev.mp h))
    grind
  · intro h
    apply Classical.byContradiction; intro t
    have u : ¬ rising N.z 2 (a+b) := fun p => h (ww.mpr p)
    unfold rising at u h
    obtain ⟨i,j,_,_⟩ := N.differences ok true 2 (by decide)
    have := OrderedRing.mul_nonpos_of_nonneg_of_nonpos
      (show 0 ≤ N.w (a+b)-N.w (a+b+2) by grind) (rect_neg _ _ _ t (i b))
    have := OrderedRing.mul_nonpos_of_nonneg_of_nonpos
      (show 0 ≤ N.z (a+b)-N.z (a+b+2) by grind) (rect_neg _ _ _ (fun k => t (rev.mpr k)) (j b))
    grind

theorem not_B2 (ok : N.Correct) : ¬same N.w N.z 2 0 := by
  intro h
  have p := N.rect_rule ok h 0 1
  have q := N.rect_rule ok h 1 0
  have r := N.rect_rule ok h 1 1
  have s := N.rect_rule ok h 2 0
  rw [show (0: F4)+1=1 by decide] at p
  rw [show (1: F4)+0=1 by decide] at q
  rw [show (1: F4)+1=2 by decide] at r
  rw [show (2: F4)+0=2 by decide] at s
  have e : rising (N.X false) 2 0 ↔ rising (N.X false) 2 2 := by grind
  have ne := (N.differences ok false 2 (by decide)).1 0
  unfold rising at e
  rw [show (2:F4)+2=0 by decide,show (0:F4)+2=2 by decide] at e
  rw [show (0:F4)+2=2 by decide] at ne
  grind

theorem alt (ok : N.Correct) (h : same N.w N.z 1 0) (t : Bool) (a : F4) :
    rising (N.X t) 1 a ↔ ¬rising (N.X t) 1 (a+1) := by
  have neg := N.not_B2 ok
  have once (i : F4) : rising (N.X t) 1 i ↔ ¬ rising (N.Y t) 1 i := by
    have p := N.color ok t 1 (by decide) i 0
    unfold same at *
    grind
  have twice : rising (N.X t) 2 a ↔ rising (N.Y t) 2 a :=
    (N.color ok t 2 (by decide) a 0).mpr neg
  unfold rising at twice
  rw [← (cyc4 a a).2.2.2.2] at twice
  obtain ⟨i,j,_,_⟩ := N.differences ok t 1 (by decide)
  exact alternate (once a) (once (a+1)) twice (i a) (i _) (j a) (j _)

theorem cross (ok : N.Correct) (h : same N.w N.z 1 0) (a b : F4)
    (x : rising (N.X false) 1 a) (y : rising (N.X true) 1 b) : rising N.w 2 (a+b) := by
  have neg := N.not_B2 ok
  have d := N.color ok false 1 (by decide) a 0
  have e := N.color ok true 1 (by decide) b 0
  have w := N.color ok false 2 (by decide) a 0
  have z := N.color ok false 2 (by decide) a (a+b)
  have zz : ¬same N.w N.z 2 (a+b) := by grind
  unfold same rising at *
  have lx := relu_mono (show N.rawX false a b ≤ N.rawX false (a+1) (b+1) by
    simp only [rawX,Bool.not_false]; grind)
  have ly := relu_mono (show N.rawY false (a+1) (b+1) ≤ N.rawY false a b by
    simp only [rawY,Bool.not_false]; grind)
  have ne := shift_ne (a+b) 2 (by decide)
  have p := N.wins ok index_comm (t:=false) (a:=a) (b:=b) rfl ne
  have q := N.wins ok index_comm (t:=false) (cyc4 a b).2.2.2.1 (Ne.symm ne)
  unfold score at p q
  apply Classical.byContradiction
  intro f
  have l := OrderedRing.mul_nonneg (show 0 ≤ N.w (a+b)-N.w (a+b+2) by grind)
    (show 0 ≤ relu (N.rawX false (a+1) (b+1))-relu (N.rawX false a b) by grind)
  have k := OrderedRing.mul_nonneg (show 0 ≤ N.z (a+b+2)-N.z (a+b) by grind)
    (show 0 ≤ relu (N.rawY false a b)-relu (N.rawY false (a+1) (b+1)) by grind)
  grind

theorem four : ¬ N.Correct := by
  intro ok
  have neg := N.not_B2 ok
  by_cases h : same N.w N.z 1 0
  · have get (t : Bool) := (both_ways (N.X t) 1 (N.differences ok t 1 (by decide)).1).1
    obtain ⟨a,ha⟩ := get false
    obtain ⟨b,hb⟩ := get true
    have ha' : rising (N.X false) 1 (a+1+1) :=
      Classical.byContradiction fun no => (N.alt ok h _ a |>.mp ha) ((N.alt ok h _ (a+1)).mpr no)
    have p := N.cross ok h _ _ ha hb
    have q := N.cross ok h _ _ ha' hb
    unfold rising at p q
    rw [show a+1+1+b=a+b+2 by grind,show a+b+2+2=a+b by grind] at q
    grind
  · have all (i j : F4) (ne : i ≠ j) : ¬red N.w N.z i j := by
      rw [N.invariant ok i j (0-i),show i+(0-i)=0 by grind]
      have val : j+(0-i)=1 ∨ j+(0-i)=2 ∨ j+(0-i)=3 := (by decide : ∀ a b : F4, a ≠ b → b+(0-a)=1 ∨ b+(0-a)=2 ∨ b+(0-a)=3) i j ne
      have z : ¬red N.w N.z 0 1 := h
      have y : ¬red N.w N.z 0 2 := neg
      have x : ¬red N.w N.z 0 3 := by
        rw [N.invariant ok 0 3 1,show (0:F4)+1=1 by decide,show (3:F4)+1=0 by decide]
        obtain ⟨_,_,w,k⟩ := N.distinct_values ok false 0 1 (by decide)
        unfold red at *
        grind
      rcases val with e|e|e <;> rw [e] <;> assumption
    rcases N.uniform ok (.inr all) with al|bo
    · exact N.exclude_A ok al (by decide)
    · exact all 0 1 (by decide) (bo.2 _ _)
end Net
end Universal

/- ========== ThreeTools ========== -/

namespace Universal
open Std Lean.Grind
abbrev F := Fin 3
theorem either3 : ∀ x i j : F, i≠x → j≠x → i≠j → ∀ a : F, a=x ∨ a=i ∨ a=j := by decide
theorem third3 : ∀ x : F, ∃ i j : F, i ≠ x ∧ j ≠ x ∧ i ≠ j := by decide
theorem prime3 : PrimeSize 3 := by
  intro a b eq
  have h : 0 < a ∧ 0 < b := by
    have t : a*b ≠ 0 := by omega
    simp [Nat.mul_eq_zero] at t
    omega
  by_cases p : a=1
  · exact .inl p
  by_cases q : b=1
  · exact .inr q
  have := Nat.mul_le_mul (show 2≤a by omega) (show 2≤b by omega)
  omega

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R]

omit [DecidableLE R] in
theorem raw_separation (f g : F → R) (c j : F)
    (p : ∀ a b, a+b=c → 0 < f a+g b) (q : ∀ a b, a+b=j → f a+g b < 0) : False := by
  obtain ⟨b,h⟩ := maxN g
  have x := q _ _ (recover_col j b)
  have y := p _ _ (shifted_labels (j-b) c 1).1
  have := h (c-(j-b))
  grind

omit [DecidableLE R] in
theorem growth {a b c d x y : R} (ha : 0<a) (_hc : 0<c)
    (move : 0<a*x+b*y) (rel : c*x+d*y < a*x+b*y)
    (sign : (c*b-a*d)*y ≤ 0) : c < a := by
  apply Classical.byContradiction
  intro h
  have := OrderedRing.mul_nonneg (show 0 ≤ c-a by grind) (le_of_lt move)
  have := OrderedRing.mul_lt_mul_of_pos_left rel ha
  grind

omit [DecidableLE R] in
theorem det_nonpos {D x y : R} (p : 0 < D*x)
    (h : (0<x ∧ y≤0) ∨ (x<0 ∧ 0≤y)) : D*y ≤ 0 := by
  have := OrderedRing.mul_pos_iff.mp p
  rcases h with h|h
  · exact OrderedRing.mul_nonpos_of_nonneg_of_nonpos (by grind) h.2
  · exact OrderedRing.mul_nonpos_of_nonpos_of_nonneg (by grind) h.2

namespace Net
variable (N : Net F R)

omit [DecidableLE R] in
theorem raw_impossible {r : Bool} {c j : F}
    (p : ∀ a b, a+b=c → 0 < N.G r c j false a b)
    (q : ∀ a b, a+b=j → N.G r c j false a b < 0) : False := by
  apply raw_separation
    (fun i => N.A r c j * N.xx r false i + N.B c j * N.Y false i + (N.bias c - N.bias j))
    (fun i => N.A r c j * N.xx r true i + N.B c j * N.Y true i) c j
  · intro a b e; have h := p a b e; simp only [G,Bool.not_false] at h; grind
  · intro a b e; have h := q a b e; simp only [G,Bool.not_false] at h; grind

theorem B_off (ok : N.Correct) {c j : F} (h : N.higher c j) :
    ∃ a, ¬ N.full false a (c-a) := by
  apply Classical.byContradiction
  intro all
  have ne := N.higher_ne h
  apply N.raw_impossible (r:=false) (c:=c) (j:=j)
  · intro a b e
    have p : N.full false a (c-a) := Classical.byContradiction (fun q => all ⟨a,q⟩)
    rw [show c-a=b by grind] at p
    exact N.win_full p (N.wins ok index_comm e ne)
  · intro a b e
    exact N.loss_raw (r:=false) h (N.wins ok index_comm e (Ne.symm ne))

theorem axis_col (ok : N.Correct) (opp : N.opposites)
    {a b v : F} (dom : N.higher (a+b) (a+v)) :
    (N.X true v < N.X true b → 0 < N.rawX false a b) ∧
    (N.X true b < N.X true v → 0 < N.rawY false a b) := by
  have h := N.axis_full ok opp (t:=true) (a:=b) (b:=a) (u:=v)
    (by rw [index_comm b a,index_comm v a]; exact dom)
  simpa [rawX,rawY,Semiring.add_comm] using h

theorem A_active (ok : N.Correct) {a b c j : F} (e : a+b=j)
    (h : N.eligible true c j) : 0 < N.rawX false a b := by
  have w := N.wins ok index_comm (t:=false) e (Ne.symm (N.eligible_ne h))
  unfold score at w
  change N.w c < N.w j ∧ N.z j < N.z c ∧ N.bias j < N.bias c at h
  exact (typeA_loss (a := N.w j-N.w c) (b := N.z c-N.z j)
    (x := N.rawX false a b) (y := N.rawY false a b) (t:=N.bias c-N.bias j)
    (by grind) (by grind) (by grind)).1

theorem A_y (ok : N.Correct) {a b c j : F} (e : a+b=c)
    (w : N.w c < N.w j) (z : N.z j < N.z c)
    {u v : F} (f : u+v=j) (x : N.rawX false u v ≤ N.rawX false a b)
    (y : N.rawY false u v ≤ N.rawY false a b) : 0 < N.rawY false a b := by
  have ne : c ≠ j := by intro p; subst j; grind
  have p := N.wins ok index_comm (t:=false) e ne
  have q := N.wins ok index_comm (t:=false) f (Ne.symm ne)
  unfold score at p q
  apply Classical.byContradiction
  intro bad
  rw [relu_zero (show N.rawY false a b ≤ 0 by grind)] at p
  rw [relu_zero (show N.rawY false u v ≤ 0 by grind)] at q
  have := OrderedRing.mul_nonneg (show 0 ≤ N.w j-N.w c by grind)
    (show 0 ≤ relu (N.rawX false a b)-relu (N.rawX false u v) by have := relu_mono x; grind)
  grind

/-- Crossed rectangle. Diagonal anchors may be different classes.
Both off-diagonal labels lose to their own correct class on the diagonal. -/
theorem crossed (ok : N.Correct) {r : Bool} {a b u v c j h k : F}
    (p : N.eligible r c j) (q : N.eligible r h k)
    (p' : N.eligible r c k) (q' : N.eligible r h j)
    (ab : a+b=c) (uv : u+v=h) (ub : u+b=j) (av : a+v=k)
    (ha : N.full false a b) (hu : N.full false u v)
    (de : N.A r h k * N.B c j - N.A r c j * N.B h k =
          N.A r h j * N.B c k - N.A r c k * N.B h j)
    (x : N.Y false a < N.Y false u) (y : N.Y true v < N.Y true b) : False := by
  have f := cancel_fixed (N.win_full (r:=r) ha (N.wins ok index_comm ab (N.eligible_ne p)))
    (N.loss_raw p (N.wins ok index_comm ub (Ne.symm (N.eligible_ne p))))
  have g := cancel_fixed (N.win_full (r:=r) hu (N.wins ok index_comm uv (N.eligible_ne q)))
    (N.loss_raw q (N.wins ok index_comm av (Ne.symm (N.eligible_ne q))))
  have t := determinant _ _ _ _ _ _ _ _ (N.gap_pos p) (N.gap_pos q) f g
  have hb : N.full true b a := by simpa [full,rawX,rawY,Semiring.add_comm] using ha
  have hv : N.full true v u := by simpa [full,rawX,rawY,Semiring.add_comm] using hu
  have f' := cancel_fixed (N.win_full (r:=r) hb (N.wins ok index_comm ((index_comm b a).trans ab) (N.eligible_ne p')))
    (N.loss_raw p' (N.wins ok index_comm ((index_comm v a).trans av) (Ne.symm (N.eligible_ne p'))))
  have g' := cancel_fixed (N.win_full (r:=r) hv (N.wins ok index_comm ((index_comm v u).trans uv) (N.eligible_ne q')))
    (N.loss_raw q' (N.wins ok index_comm ((index_comm b u).trans ub) (Ne.symm (N.eligible_ne q'))))
  have t' := determinant _ _ _ _ _ _ _ _ (N.gap_pos p') (N.gap_pos q') f' g'
  rw [de] at t
  have := common_sign t t'
  grind
end Net
end Universal

/- ========== ThreePlus ========== -/

namespace Universal
open Std Lean.Grind
namespace Net
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R] (N : Net F R)

def gap (c q a b : F) := N.score false a b c - N.score false a b q

theorem plus_order (ok : N.Correct) {r : Bool} {c q k i j b u v : F}
    (eq : N.eligible r c q) (ek : N.eligible r c k) (ne : q ≠ k)
    (iv : i+v=c) (ju : j+u=c) (jv : j+v=q) (iu : i+u=k) (ib : i+b=q)
    (fi : N.full false i v) (fj : N.full false j u)
    (active : r=true → 0 < N.rawX false i u)
    (ord : (N.Y false j < N.Y false i ∧ N.Y true u ≤ N.Y true b) ∨
      (N.Y false i < N.Y false j ∧ N.Y true b ≤ N.Y true u)) :
    N.A r c k < N.A r c q := by
  have det := N.edge ok index_comm eq ek iv ju jv iu fi fj
  have cq := N.eligible_ne eq
  have a := N.win_full (r:=r) fi (N.wins ok index_comm iv cq)
  have b' := N.win_full (r:=r) fj (N.wins ok index_comm ju cq)
  have l := N.loss_raw eq (N.wins ok index_comm (t:=false) jv (Ne.symm cq))
  have raw : 0 < N.G r c q false i u := by
    unfold G at a b' l ⊢
    grind
  have center : 0 < N.gap c q i u := by
    have yy := le_relu (N.rawY false i u)
    have xx := le_relu (N.rawX false i u)
    have hz : N.z q < N.z c := by cases r <;> simp [eligible,higher] at eq <;> grind
    have y := OrderedRing.mul_nonneg (show 0 ≤ N.z c-N.z q by grind)
      (show 0 ≤ relu (N.rawY false i u)-N.rawY false i u by grind)
    have x : 0 ≤ (N.w c-N.w q)*(relu (N.rawX false i u)-N.rawX false i u) := by
      cases r
      · exact OrderedRing.mul_nonneg (le_of_lt (show 0 < N.w c-N.w q from N.gap_pos eq)) (by grind)
      · rw [relu_pos_eq (active rfl)]; grind
    unfold gap score
    simp only [rawX,rawY] at x y ⊢
    cases r <;> simp only [G,A,B,Net.xx,if_true,Bool.false_eq_true,if_false] at raw <;> grind
  let dy := relu (N.rawY false i u) - relu (N.rawY false i b)
  let dx := relu (N.rawX false i u) - relu (N.rawX false i b)
  let s := if r then -dx else dx
  have delta (d : F) : N.gap c d i u-N.gap c d i b = N.A r c d*s+N.B c d*dy := by
    cases r <;> simp [gap,score,A,B,s,dx,dy] <;> grind
  have sign : (N.A r c k*N.B c q-N.A r c q*N.B c k)*dy ≤ 0 := by
    apply det_nonpos det
    rcases ord with ⟨p,h⟩|⟨p,h⟩
    · have z := relu_mono (show N.rawY false i u ≤ N.rawY false i b by simp only [rawY,Bool.not_false]; grind)
      unfold dy; exact .inl ⟨by grind,by grind⟩
    · have z := relu_mono (show N.rawY false i b ≤ N.rawY false i u by simp only [rawY,Bool.not_false]; grind)
      unfold dy; exact .inr ⟨by grind,by grind⟩
  apply growth (x:=s) (ha:=N.gap_pos eq) (_hc:=N.gap_pos ek) (sign:=sign)
  · rw [←delta]
    have h := N.wins ok index_comm (t:=false) ib (Ne.symm cq)
    unfold gap at center ⊢
    grind
  · rw [←delta,←delta]
    have h := N.wins ok index_comm (t:=false) ib ne
    have g := N.wins ok index_comm (t:=false) iu (Ne.symm ne)
    unfold gap
    grind

theorem plus_A (ok : N.Correct) {c q k a i j b u v : F} (A : N.Aext c)
    (cq : c≠q) (ck : c≠k) (qk : q≠k)
    (ai : N.X false a < N.X false i) (ij : N.X false i < N.X false j)
    (bu : N.X true b < N.X true u) (uv : N.X true u < N.X true v)
    (ib : i+b=q) (au : a+u=q) (jv : j+v=q)
    (av : a+v=k) (iu : i+u=k) (jb : j+b=k) (iv : i+v=c) (ju : j+u=c) : False := by
  have eq := A.2 q (Ne.symm cq)
  have ek := A.2 k (Ne.symm ck)
  have fi := N.a_full ok A.1.1 ai (b:=v) (by rw [iv,av]; exact ek)
  have fj := N.a_full ok A.1.1 ij (b:=u) (by rw [ju,iu]; exact ek)
  have p := N.plus_order ok eq ek qk iv ju jv iu ib fi fj (fun _ => N.A_active ok iu ek)
    (.inr ⟨(A.1.1 _ _ _).mp ij,le_of_lt ((A.1.1 _ _ _).mp bu)⟩)
  have w : N.w k < N.w q := by simp [Net.A] at p; grind
  have z := (A.1.2 _ _).mp w
  apply N.raw_impossible (r:=true) (c:=k) (j:=q)
  · intro x y e
    have h := N.wins ok index_comm (t:=false) e (Ne.symm qk)
    have xp := N.A_active ok e ek
    have yp : 0 < N.rawY false x y := by
      have g := (A.1.1 _ _ _).mp uv
      have f := (A.1.1 _ _ _).mp bu
      have r := (A.1.1 _ _ _).mp ij
      have aa : i≠a := by intro t; subst i; grind
      have bb : j≠a := by intro t; subst j; grind
      have cc : i≠j := by intro t; subst j; grind
      rcases either3 a i j aa bb cc x with ex|ex|ex <;> subst x
      · have ey : y=v := by grind
        subst y; apply N.A_y ok e w z au <;> simp only [rawX,rawY,Bool.not_false] <;> grind
      · have ey : y=u := by grind
        subst y; apply N.A_y ok e w z ib <;> simp only [rawX,rawY,Bool.not_false] <;> grind
      · have ey : y=b := by grind
        subst y; apply N.A_y ok e w z ib <;> simp only [rawX,rawY,Bool.not_false] <;> grind
    exact N.win_full ⟨xp,yp⟩ h
  · intro x y e
    have h := N.wins ok index_comm (t:=false) e qk
    have xp := N.A_active ok e eq
    unfold score at h
    rw [relu_pos_eq xp] at h
    have yy := OrderedRing.mul_nonneg (show 0 ≤ N.z k-N.z q by grind)
      (show 0 ≤ relu (N.rawY false x y)-N.rawY false x y by have := le_relu (N.rawY false x y); grind)
    unfold rawX rawY at yy h
    simp [G,Net.A,Net.B,xx]; grind

theorem plus_B (ok : N.Correct) {c q k a i j b u v : F} (B : N.Border)
    (top : ∀ s, s≠c → N.higher c s) (cq : c≠q) (ck : c≠k) (qk : q≠k)
    (ai : N.X false a < N.X false i) (ij : N.X false i < N.X false j)
    (bu : N.X true b < N.X true u) (uv : N.X true u < N.X true v)
    (ib : i+b=q) (au : a+u=q) (jv : j+v=q)
    (av : a+v=k) (iu : i+u=k) (jb : j+b=k) (iv : i+v=c) (ju : j+u=c) : False := by
  have eq := top q (Ne.symm cq)
  have ek := top k (Ne.symm ck)
  have fi : N.full false i v :=
    ⟨(N.axis_full ok B.1 (t:=false) (a:=i) (b:=v) (u:=a) (by rw [iv,av]; exact ek)).1 ai,
     (N.axis_full ok B.1 (t:=false) (a:=i) (b:=v) (u:=j) (by rw [iv,jv]; exact eq)).2 ij⟩
  have fj : N.full false j u :=
    ⟨(N.axis_col ok B.1 (a:=j) (b:=u) (v:=b) (by rw [ju,jb]; exact ek)).1 bu,
     (N.axis_col ok B.1 (a:=j) (b:=u) (v:=v) (by rw [ju,jv]; exact eq)).2 uv⟩
  have p := N.plus_order ok (r:=false) (c:=c) (q:=q) (k:=k) eq ek qk iv ju jv iu ib fi fj
    (by simp) (.inl ⟨(B.1 _ _ _).mp ij,le_of_lt ((B.1 _ _ _).mp bu)⟩)
  have w : N.w q < N.w k := by simp [Net.A] at p; grind
  have h : N.higher k q := ⟨w,(B.2 _ _).mp w⟩
  obtain ⟨x,off⟩ := N.B_off ok h
  have aa : i≠a := by intro t; subst i; grind
  have bb : j≠a := by intro t; subst j; grind
  have cc : i≠j := by intro t; subst j; grind
  apply off
  rcases either3 a i j aa bb cc x with ex|ex|ex <;> subst x
  · rw [show k-a=v by grind]
    exact ⟨(N.axis_col ok B.1 (a:=a) (b:=v) (v:=u) (by rw [av,au]; exact h)).1 uv,
      (N.axis_full ok B.1 (t:=false) (a:=a) (b:=v) (u:=j) (by rw [av,jv]; exact h)).2 (lt_trans ai ij)⟩
  · rw [show k-i=u by grind]
    refine ⟨(N.axis_col ok B.1 (a:=i) (b:=u) (v:=b) (by rw [iu,ib]; exact h)).1 bu,?_⟩
    have := (B.1 _ _ _).mp uv
    have hp := fi.2
    simp only [rawY,Bool.not_false] at hp ⊢
    grind
  · rw [show k-j=b by grind]
    exact ⟨(N.axis_full ok B.1 (t:=false) (a:=j) (b:=b) (u:=i) (by rw [jb,ib]; exact h)).1 ij,
      (N.axis_col ok B.1 (a:=j) (b:=b) (v:=v) (by rw [jb,jv]; exact h)).2 (lt_trans bu uv)⟩
end Net
end Universal

/- ========== Three ========== -/

namespace Universal
open Std Lean.Grind

/- The two possible orientations of a 3-by-3 addition table. -/
set_option maxHeartbeats 800000 in
theorem tables : ∀ a i j b u v : F, a≠i → i≠j → a≠j → b≠u → u≠v → b≠v →
    (a+u=i+b ∧ j+v=i+b ∧ a+v=j+b ∧ i+u=j+b ∧ i+v=a+b ∧ j+u=a+b) ∨
    (a+v=i+b ∧ j+u=i+b ∧ a+u=j+b ∧ i+v=j+b ∧ i+u=a+b ∧ j+v=a+b) := by decide

namespace Net
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R] (N : Net F R)

theorem minus_A (ok : N.Correct) {c q k a i j u v : F} (A : N.Aext c)
    (cq : c≠q) (ck : c≠k)
    (ai : N.X false a < N.X false i) (ij : N.X false i < N.X false j)
    (uv : N.X true u < N.X true v)
    (au : a+u=k) (ju : j+u=q) (iv : i+v=k) (iu : i+u=c) (jv : j+v=c) : False := by
  have e := A.2 q (Ne.symm cq)
  have f := A.2 k (Ne.symm ck)
  have fi := N.a_full ok A.1.1 ai (b:=u) (by rw [iu,au]; exact f)
  have fj := N.a_full ok A.1.1 ij (b:=v) (by rw [jv,iv]; exact f)
  have p := N.edge ok index_comm e f iu jv ju iv fi fj
  have tv : N.full true v j := by simpa [full,rawX,rawY,Semiring.add_comm] using fj
  have tu : N.full true u i := by simpa [full,rawX,rawY,Semiring.add_comm] using fi
  have r := N.edge ok index_comm e f ((index_comm v j).trans jv) ((index_comm u i).trans iu)
    ((index_comm u j).trans ju) ((index_comm v i).trans iv) tv tu
  have := common_sign p r
  have := (A.1.1 _ _ _).mp ij
  have := (A.1.1 _ _ _).mp uv
  grind

theorem minus_B (ok : N.Correct) {c q k a i j b u v : F} (B : N.Border)
    (top : ∀ s, s≠c → N.higher c s) (cq : c≠q) (ck : c≠k) (qk : q≠k)
    (ai : N.X false a < N.X false i) (ij : N.X false i < N.X false j)
    (bu : N.X true b < N.X true u) (uv : N.X true u < N.X true v)
    (ib : i+b=q) (ju : j+u=q) (av : a+v=q)
    (au : a+u=k) (iv : i+v=k) (jb : j+b=k) (iu : i+u=c) : False := by
  have e := top q (Ne.symm cq)
  have f := top k (Ne.symm ck)
  have mid : N.full false i u :=
    ⟨(N.axis_full ok B.1 (t:=false) (a:=i) (b:=u) (u:=a) (by rw [iu,au]; exact f)).1 ai,
     (N.axis_full ok B.1 (t:=false) (a:=i) (b:=u) (u:=j) (by rw [iu,ju]; exact e)).2 ij⟩
  rcases lt_trichotomy (N.w q) (N.w k) with l|l|l
  · have h : N.higher k q := ⟨l,(B.2 _ _).mp l⟩
    have low : N.full false j b :=
      ⟨(N.axis_full ok B.1 (t:=false) (a:=j) (b:=b) (u:=i) (by rw [jb,ib]; exact h)).1 ij,
       (N.axis_col ok B.1 (a:=j) (b:=b) (v:=u) (by rw [jb,ju]; exact h)).2 bu⟩
    exact N.crossed ok (r:=false) (c:=k) (h:=c) (j:=q) (k:=q) h e h e jb iu ib ju low mid rfl
      ((B.1 _ _ _).mp ij) ((B.1 _ _ _).mp bu)
  · exact (N.distinct_values ok false q k qk).2.2.1 l
  · have h : N.higher q k := ⟨l,(B.2 _ _).mp l⟩
    have low : N.full false a v :=
      ⟨(N.axis_col ok B.1 (a:=a) (b:=v) (v:=u) (by rw [av,au]; exact h)).1 uv,
       (N.axis_full ok B.1 (t:=false) (a:=a) (b:=v) (u:=i) (by rw [av,iv]; exact h)).2 ai⟩
    exact N.crossed ok (r:=false) (c:=c) (h:=q) (j:=k) (k:=k) f h f h iu av au iv mid low rfl
      ((B.1 _ _ _).mp ai) ((B.1 _ _ _).mp uv)

theorem sorted3 (ok : N.Correct) (t : Bool) (a : F)
    (lo : ∀ i, i ≠ a → N.X t a < N.X t i) :
    ∃ i j, N.X t a < N.X t i ∧ N.X t i < N.X t j := by
  obtain ⟨i,j,ia,ja,ne⟩ := third3 a
  rcases lt_trichotomy (N.X t i) (N.X t j) with h|h|h
  · exact ⟨i,j,lo _ ia,h⟩
  · exact False.elim ((N.distinct_values ok t i j ne).1 h)
  · exact ⟨j,i,lo _ ja,h⟩

theorem min_corner (ok : N.Correct) {c a : F} (corner : N.corner c a true)
    (ord : N.Aext c ∨ (N.Border ∧ ∀ j, j≠c → N.higher c j)) : False := by
  let b := c-a
  have ab : a+b=c := (shifted_labels a c 1).1
  obtain ⟨i,j,ai,ij⟩ := N.sorted3 ok false a (corner false)
  obtain ⟨u,v,bu,uv⟩ := N.sorted3 ok true b (corner true)
  have e1 : a≠i := by intro e; subst i; grind
  have e2 : i≠j := by intro e; subst j; grind
  have e3 : a≠j := by intro e; subst j; grind
  have e4 : b≠u := by intro e; subst u; grind
  have e5 : u≠v := by intro e; subst v; grind
  have e6 : b≠v := by intro e; subst v; grind
  have cq : c ≠ i+b := by rw [←ab]; exact index_diff i a b e1
  have ck : c ≠ j+b := by rw [←ab]; exact index_diff j a b e3
  have qk := index_diff j i b e2
  rcases tables a i j b u v e1 e2 e3 e4 e5 e6 with ⟨au,jv,av,iu,iv,ju⟩|⟨av,ju,au,iv,iu,jv⟩
  · rcases ord with h|⟨h,g⟩
    · exact N.plus_A ok h cq ck qk ai ij bu uv rfl au jv av iu rfl (iv.trans ab) (ju.trans ab)
    · exact N.plus_B ok h g cq ck qk ai ij bu uv rfl au jv av iu rfl (iv.trans ab) (ju.trans ab)
  · rcases ord with h|⟨h,g⟩
    · exact N.minus_A ok h cq ck ai ij uv au ju iv (iu.trans ab) (jv.trans ab)
    · exact N.minus_B ok h g cq ck qk ai ij bu uv rfl ju av au iv rfl (iu.trans ab)

theorem three_A (ok : N.Correct) {c : F} (h : N.Aext c) : False := by
  let p := c+1
  have e := h.2 p (Ne.symm (shift_ne c 1 (by decide)))
  change N.w c < N.w p ∧ N.z p < N.z c ∧ N.bias p < N.bias c at e
  obtain ⟨a,off⟩ := N.inactive ok e.1 e.2.1 (le_of_lt e.2.2)
  apply N.min_corner ok (c:=c) (a:=a) _ (.inl h)
  have test (i j u : F) (ij : i+j=c) (ne : u ≠ i) :=
    h.2 (u+j) (by rw [←ij]; exact index_diff i u j ne)
  intro t u
  cases t
  · change u ≠ a → N.X false a < N.X false u
    intro ne
    have neq := (N.distinct_values ok false u a ne).1
    apply Classical.byContradiction; intro no
    have lt : N.X false u < N.X false a := by change ¬N.X false a < N.X false u at no; grind
    have bad := (N.a_full ok h.1.1 (a:=a) (u:=u) (b:=c-a) lt (by
      have elig := test a (c-a) u (shifted_labels a c 1).1 ne
      rw [(shifted_labels a c 1).1]; exact elig)).2
    grind
  · change u ≠ c-a → N.X true (c-a) < N.X true u
    intro ne
    change u ≠ c-a at ne
    change N.X true (c-a) < N.X true u
    apply Classical.byContradiction; intro no
    have neq := (N.distinct_values ok true u (c-a) ne).1
    have lt : N.X true u < N.X true (c-a) := by grind
    have elig := test (c-a) a u (recover_col c a) ne
    have yy := (h.1.1 _ _ _).mp lt
    change N.w c < N.w (u+a) ∧ N.z (u+a) < N.z c ∧ N.bias (u+a) < N.bias c at elig
    have bad := N.A_y ok (shifted_labels a c 1).1 elig.1 elig.2.1 (index_comm a u)
      (by simp only [rawX,Bool.not_false]; grind) (by simp only [rawY,Bool.not_false]; grind)
    grind

theorem three : ¬N.Correct := by
  intro ok
  rcases N.prime_order ok prime3 with A|B
  · rcases N.get_A ok A (by decide) with ⟨_,a⟩|⟨_,a⟩
    · exact N.three_A ok a
    · exact N.flip.three_A (N.flip_ok ok) a
  obtain ⟨c,top⟩ := N.get_top ok B
  obtain ⟨a,h⟩ := N.B_off ok (top (c+1) (Ne.symm (shift_ne c 1 (by decide))))
  have sx : N.strictX := fun t i j ne => (N.distinct_values ok t i j ne).1
  rcases N.top_boundary ok B.1 sx top h with minc|maxc
  · exact N.min_corner ok minc (.inr ⟨B,top⟩)
  · have fb : N.flip.Border := ⟨fun t i j => (B.1 t j i).symm,fun i j => (B.2 i j).symm⟩
    have ft : ∀ j, j≠c → N.flip.higher c j := fun j e => ⟨(top _ e).2,(top _ e).1⟩
    have fc : N.flip.corner c a true := fun t u ne => (B.1 t u _).mp (maxc t u ne)
    exact N.flip.min_corner (N.flip_ok ok) fc (.inr ⟨fb,ft⟩)
end Net
end Universal

/- ========== Lower ========== -/

namespace Universal
open Std Lean.Grind

def embed {q : Nat} (k : Nat) (hk : 0 < k) (i : Fin q) : Fin (k*q) :=
  ⟨k*i.val,Nat.mul_lt_mul_of_pos_left i.isLt hk⟩

theorem embed_inj {q k : Nat} (hk : 0 < k) {i j : Fin q}
    (eq : embed k hk i = embed k hk j) : i=j :=
  Fin.ext (Nat.eq_of_mul_eq_mul_left hk (congrArg Fin.val eq))

theorem embed_add {q k : Nat} (hk : 0 < k) (a b : Fin q) :
    embed k hk (a+b) = embed k hk a + embed k hk b := by
  apply Fin.ext
  change k*((a.val+b.val)%q) = (k*a.val + k*b.val)%(k*q)
  rw [← Nat.mul_add,Nat.mul_mod_mul_left]

namespace Net
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R]
  {q k : Nat} (N : Net (Fin (k*q)) R)

def restrictTo (hk : 0 < k) : Net (Fin q) R where
  X t i := N.X t (embed k hk i)
  Y t i := N.Y t (embed k hk i)
  w i := N.w (embed k hk i)
  z i := N.z (embed k hk i)
  bias i := N.bias (embed k hk i)

omit [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem restrict_correct (hk : 0 < k) (ok : N.Correct) : (N.restrictTo hk).Correct := by
  intro a b j ne
  have diff : embed k hk a + embed k hk b ≠ embed k hk j := by
    rw [← embed_add]
    exact fun eq => ne (embed_inj hk eq)
  have h := ok _ _ _ diff
  rw [← embed_add] at h
  exact h

/-- The same two-table model, with the earlier Mod-5 implementation
embedded by definitional equality. No census data are imported. -/
theorem five (M : Net (Fin 5) R) : ¬ M.Correct := by
  let W : AB12.Net (Fin 5) R := ⟨M.X,M.Y,M.w,M.z,M.bias⟩
  exact W.no_width_two

theorem factor {n : Nat} (big : 6 ≤ n) (p : ¬PrimeSize n) :
    ∃ a b, n=a*b ∧ 0<a ∧ 3≤b ∧ b<n := by
  apply Classical.byContradiction
  intro h
  apply p
  intro a b e
  by_cases ha : a=1
  · exact .inl ha
  by_cases hb : b=1
  · exact .inr hb
  have pos : a*b ≠ 0 := by omega
  simp [Nat.mul_eq_zero] at pos
  have bl : b<n := by have := Nat.mul_lt_mul_of_pos_right (show 1<a by omega) (show 0<b by omega); omega
  have al : a<n := by have := Nat.mul_lt_mul_of_pos_left (show 1<b by omega) (show 0<a by omega); omega
  by_cases l : 3≤b
  · exact False.elim (h ⟨a,b,e,by omega,l,bl⟩)
  have eq : b=2 := by omega
  subst b
  exact False.elim (h ⟨2,a,by rw [Nat.mul_comm]; exact e,by decide,by omega,al⟩)

theorem no_two {n : Nat} (hn : 3 ≤ n) (M : Net (Fin n) R) : ¬ M.Correct := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases t : n=3
    · subst n; exact M.three
    by_cases u : n=4
    · subst n; exact M.four
    by_cases v : n=5
    · subst n; exact M.five
    have big : 6 ≤ n := by omega
    by_cases p : PrimeSize n
    · letI : NeZero n := ⟨by omega⟩
      exact M.large p big
    obtain ⟨a,b,e,ha,hb,lt⟩ := factor big p
    subst n
    exact fun ok => ih b lt hb (M.restrictTo ha) (M.restrict_correct ha ok)
end Net
end Universal

/- ========== Exact ========== -/

namespace Universal
open Std Lean.Grind

/-- Only indices strictly below the chosen width contribute.
Both operand tables are free. A hidden bias may be added separately. -/
structure Model (p : Nat) (R : Type) where
  u : Nat → (Fin p) → R
  v : Nat → (Fin p) → R
  h : Nat → R
  w : (Fin p) → Nat → R
  bias : (Fin p) → R

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R]

namespace Model
variable {p : Nat} (M : Model p R)

def contribution (a b c : (Fin p)) (i : Nat) :=
  M.w c i * relu (M.u i a + M.v i b + M.h i)

def logit (a b c : (Fin p)) : Nat → R
  | 0 => M.bias c
  | n+1 => logit a b c n + M.contribution a b c n

def CorrectAt (n : Nat) := ∀ a b j : (Fin p), a+b ≠ j →
  M.logit a b j n < M.logit a b (a+b) n

def pack (n : Nat) : Net (Fin p) R where
  X t i := if t then M.v 0 i else M.u 0 i + M.h 0
  Y t i := if t then M.v 1 i else M.u 1 i + M.h 1
  w c := if 0 < n then M.w c 0 else 0
  z c := if 1 < n then M.w c 1 else 0
  bias := M.bias

omit [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] [LT R] in
theorem packed (n : Nat) (small : n ≤ 2) (a b c : (Fin p)) :
    (M.pack n).score false a b c = M.logit a b c n := by
  have h : n=0 ∨ n=1 ∨ n=2 := by omega
  rcases h with rfl|rfl|rfl <;>
    simp [Net.score,Net.rawX,Net.rawY,pack,logit,contribution,
      (show M.u 0 a + M.h 0 + M.v 0 b = M.u 0 a + M.v 0 b + M.h 0 by grind),
      (show M.u 1 a + M.h 1 + M.v 1 b = M.u 1 a + M.v 1 b + M.h 1 by grind),Semiring.zero_mul] <;> grind

theorem lower_bound (hp : 3 ≤ p) (n : Nat) (ok : M.CorrectAt n) : 3 ≤ n := by
  by_cases h : 3 ≤ n
  · exact h
  have small : n ≤ 2 := by omega
  exfalso
  apply Net.no_two hp (M.pack n)
  intro a b c ne
  rw [M.packed n small,M.packed n small]
  exact ok a b c ne
end Model

attribute [local instance] Semiring.natCast
variable {p : Nat}

/-- Integer representatives embedded in the scalar ring. -/
def code (a : Fin p) : R := (a.val : R)
def saw (m s : R) : R := relu s - m*relu (s+1-m) + m*relu (s-m)

def solution (p : Nat) (R : Type) [CommRing R] : Model p R where
  u _ a := code a
  v _ b := code b
  h k := match k with
    | 0 => 0
    | 1 => 1-(p : R)
    | _ => -(p : R)
  w c k := match k with
    | 0 => 2*code c
    | 1 => -(2*code c*(p : R))
    | _ => 2*code c*(p : R)
  bias c := -(code c*code c)

omit [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] [LT R] in
theorem scores (a b c : Fin p) :
    (solution p R).logit a b c 3 =
    2*code c*saw (p:R) (code a+code b) - code c*code c := by
  have h0 (s : R) : s + 0 = s := by grind
  have h1 (s : R) : s + (1-(p:R)) = s+1-(p:R) := by grind
  have h2 (s : R) : s + -(p:R) = s-(p:R) := by grind
  simp only [Model.logit,Model.contribution,solution,saw,h0,h1,h2]
  grind

theorem grid (a b : Fin p) :
    saw (p:R) (code a+code b) = code (a+b) := by
  let s := a.val + b.val
  unfold code
  rw [← Semiring.natCast_add]
  change saw (p:R) (s:R) = ((s%p : Nat) : R)
  have ss : 0 ≤ (s:R) := OrderedRing.natCast_nonneg
  have sr : relu (s:R) = (s:R) := if_pos ss
  by_cases h : s < p
  · rw [Nat.mod_eq_of_lt h]
    have g : (s:R)+1 ≤ (p:R) := by
      rw [← Semiring.natCast_succ]
      exact OrderedRing.natCast_le_natCast_of_le _ _ h
    unfold saw
    rw [sr,relu_zero (show (s:R)+1-(p:R) ≤ 0 by grind),
      relu_zero (show (s:R)-(p:R) ≤ 0 by have := OrderedRing.natCast_lt_natCast_of_lt (R:=R) _ _ h; grind)]
    grind
  · have ps : p ≤ s := by omega
    have small : s-p < p := by unfold s at *; omega
    rw [Nat.mod_eq_sub_mod ps,Nat.mod_eq_of_lt small]
    have h1 := OrderedRing.natCast_le_natCast_of_le (R:=R) p s ps
    have h2 : (s-p : Nat)+p = s := Nat.sub_add_cancel ps
    have h3 : ((s-p : Nat):R) + (p:R) = (s:R) := by rw [← Semiring.natCast_add,h2]
    have h4 : (0:R)<1 := OrderedRing.zero_lt_one
    have hz : relu ((s:R)-(p:R)) = (s:R)-(p:R) := if_pos (by grind)
    unfold saw
    rw [sr,hz,relu_pos_eq (show (0:R)<(s:R)+1-(p:R) by grind)]
    grind

omit [DecidableLE R] in
theorem code_injective (a b : Fin p) (ne : a ≠ b) : (code a : R) ≠ code b := by
  intro h
  unfold code at h
  have x := OrderedRing.le_of_natCast_le_natCast (R:=R) a.val b.val (by rw [h]; grind)
  have y := OrderedRing.le_of_natCast_le_natCast (R:=R) b.val a.val (by rw [h]; grind)
  exact ne (Fin.ext (by omega))

theorem upper_bound (p : Nat) : (solution p R).CorrectAt 3 := by
  intro a b j ne
  rw [scores,scores,grid]
  have h := code_injective (R:=R) _ _ ne
  have pos : 0 < (code (a+b)-code j : R)*(code (a+b)-code j) := by
    apply OrderedRing.mul_pos_iff.mpr
    grind
  grind

/-- Exact minimum hidden width, uniformly in the modulus and scalar ring. -/
theorem universal_width (p : Nat) (hp : 3 ≤ p) (R : Type) [CommRing R]
    [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] [DecidableLE R] :
    (∃ M : Model p R, M.CorrectAt 3) ∧
    (∀ (M : Model p R) (n : Nat), M.CorrectAt n → 3 ≤ n) :=
  ⟨⟨solution p R, upper_bound p⟩,fun M n h => M.lower_bound hp n h⟩
end Universal

namespace Universal

/-- Sharp edge of the range. Two units can classify addition modulo two. -/
def binary : Model 2 Int where
  u _ a := a.val
  v _ b := b.val
  h i := if i = 0 then 0 else -1
  w c i := if c.val = 0 then 0 else if i = 0 then 2 else -4
  bias c := if c.val = 0 then 0 else -1

theorem binary_ok : binary.CorrectAt 2 := by
  unfold Model.CorrectAt
  decide

example (p : Nat) (hp : 3 ≤ p) :
    (∃ M : Model p Rat, M.CorrectAt 3) ∧
    ∀ (M : Model p Rat) (n : Nat), M.CorrectAt n → 3 ≤ n :=
  universal_width p hp Rat
end Universal

/- ========== Audit ========== -/
#print Universal.Model.contribution
#print Universal.Model.logit
#print Universal.Model.CorrectAt
#check @Universal.universal_width
#print axioms AB12.Net.no_width_two
#print axioms Universal.determinant
#print axioms Universal.Net.edge
#print axioms Universal.prime_rigidity
#print axioms Universal.Net.prime_order
#print axioms Universal.Net.reflection_bound
#print axioms Universal.Net.large
#print axioms Universal.Net.three
#print axioms Universal.Net.four
#print axioms Universal.Net.five
#print axioms Universal.Net.restrict_correct
#print axioms Universal.Net.no_two
#print axioms Universal.Model.lower_bound
#print axioms Universal.upper_bound
#print axioms Universal.binary_ok
#print axioms Universal.universal_width
