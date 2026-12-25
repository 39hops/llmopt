import Std

/- Fixed-length binary classification. Standalone Lean 4.19, Std only. -/
namespace ClockWidth
set_option autoImplicit false

def tm (n : Nat) : Bool :=
  if n = 0 then false else if n % 2 = 0 then tm (n/2) else !(tm (n/2))
termination_by n
decreasing_by all_goals omega

theorem even (n : Nat) : tm (2*n) = tm n := by
  by_cases h : n = 0
  · subst n; rfl
  rw [tm, if_neg (by omega), if_pos (by omega), show 2*n/2 = n by omega]

theorem odd (n : Nat) : tm (2*n+1) = !(tm n) := by
  rw [tm, if_neg (by omega), if_neg (by omega), show (2*n+1)/2 = n by omega]

theorem flip (a : Nat) (h : a%2 = 0) : tm (a+1) = !(tm a) := by
  rw [show a = 2*(a/2) by omega, odd, even]

theorem halve (a b : Nat) (h : a%2 = b%2) (e : tm a = tm b) :
    tm (a/2) = tm (b/2) := by
  by_cases ha : a%2 = 0
  · rw [show a = 2*(a/2) by omega, show b = 2*(b/2) by omega, even, even] at e
    exact e
  rw [show a = 2*(a/2)+1 by omega, show b = 2*(b/2)+1 by omega, odd, odd] at e
  simpa using e

theorem noCube (p s : Nat) (hp : 0 < p)
    (h : ∀ j, j < 2*p → tm (s+j) = tm (s+j+p)) : False := by
  induction p using Nat.strongRecOn generalizing s with
  | ind p ih =>
    by_cases he : p%2 = 0
    · apply ih (p/2) (by omega) (s/2) (by omega)
      intro j hj
      have e := halve (s+2*j) (s+2*j+p) (by omega) (h (2*j) (by omega))
      rwa [show (s+2*j)/2 = s/2+j by omega,
        show (s+2*j+p)/2 = s/2+j+p/2 by omega] at e
    have step (i : Nat) (hi : i < p) : tm (s+i+1) = !(tm (s+i)) := by
      by_cases hs : (s+i)%2 = 0
      · exact flip _ hs
      rw [Nat.add_assoc, h (i+1) (by omega), h i (by omega),
        show s+(i+1)+p = s+i+p+1 by omega]
      exact flip _ (by omega)
    have alt (i : Nat) (hi : i ≤ p) :
        tm (s+i) = if i%2=0 then tm s else !(tm s) := by
      induction i with
      | zero => simp
      | succ i it =>
        rw [← Nat.add_assoc, step i (by omega), it (by omega)]
        split <;> split <;> first | omega | simp
    have e := alt p (by omega)
    rw [if_neg he, ← show tm s = tm (s+p) from h 0 (by omega)] at e
    revert e; cases tm s <;> decide

def word (n : Nat) := List.ofFn (fun i : Fin n => tm i.val)
@[simp] theorem wordLen (n : Nat) : (word n).length = n := by simp [word]

theorem segment {n : Nat} {a b c : List Bool} (e : word n = a ++ (b ++ c))
    (i : Nat) (hi : i < b.length) : tm (a.length+i) = b[i] := by
  have hn : a.length+i < (word n).length := by rw [e]; simp; omega
  have eq : (word n)[a.length+i]? = some (tm (a.length+i)) := by
    rw [List.getElem?_eq_getElem hn]; simp [word]
  rw [e, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left,
    List.getElem?_append_left hi, List.getElem?_eq_getElem hi] at eq
  exact (Option.some.inj eq).symm

theorem rotation {n : Nat} {l a b r : List Bool}
    (ha : 0 < a.length) (hab : 2*a.length ≤ b.length)
    (e : word n = l ++ (a ++ (b ++ r))) (g : word n = l ++ (b ++ (a ++ r))) : False := by
  rw [← List.append_assoc l a] at e
  apply noCube a.length l.length ha
  intro j hj
  have eg := segment e j (by omega)
  rw [List.length_append, show l.length+a.length+j = l.length+j+a.length by omega] at eg
  exact (segment g j (by omega)).trans eg.symm


def hits (f : Nat → Nat) (v : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => hits f v n + if f n = v then 1 else 0

def total (f : Nat → Nat) (n : Nat) : Nat → Nat
  | 0 => 0
  | m+1 => total f n m + hits f m n

theorem totalStep (f : Nat → Nat) (n m : Nat) :
    total f (n+1) m = total f n m + if f n < m then 1 else 0 := by
  induction m with
  | zero => simp [total]
  | succ m ih =>
    simp only [total, hits, ih]
    split <;> split <;> split <;> omega

theorem totalEq (f : Nat → Nat) (n m : Nat) (hf : ∀ i, i < n → f i < m) :
    total f n m = n := by
  induction n with
  | zero =>
    clear hf
    induction m with
    | zero => rfl
    | succ m ih => simp [total, hits, ih]
  | succ n ih =>
    rw [totalStep, ih (fun i h => hf i (by omega)), if_pos (hf n (by omega))]

theorem lastHit {f : Nat → Nat} {v k n : Nat} (h : k < hits f v n) :
    ∃ i, i < n ∧ f i = v ∧ k ≤ hits f v i := by
  induction n with
  | zero => simp [hits] at h
  | succ n ih =>
    rw [hits] at h
    by_cases e : f n = v
    · rw [if_pos e] at h
      exact ⟨n, by omega, e, by omega⟩
    rw [if_neg e] at h
    obtain ⟨i, hi, h1, h2⟩ := ih (by omega)
    exact ⟨i, by omega, h1, h2⟩

theorem countBound (f : Nat → Nat) (n m : Nat) (hf : ∀ i, i < n → f i < m)
    (no : ∀ i j k l, i < j → j < k → k < l → l < n →
      f i = f j → f j = f k → f k = f l → False) : n ≤ 3*m := by
  have cap (v : Nat) : hits f v n ≤ 3 := by
    apply Nat.le_of_not_lt
    intro h
    obtain ⟨l, hl, el, sl⟩ := lastHit h
    obtain ⟨k, hk, ek, sk⟩ := lastHit (show 2 < hits f v l by omega)
    obtain ⟨j, hj, ej, sj⟩ := lastHit (show 1 < hits f v k by omega)
    obtain ⟨i, hi, ei, _⟩ := lastHit (show 0 < hits f v j by omega)
    exact no i j k l hi hj hk hl (ei.trans ej.symm) (ej.trans ek.symm) (ek.trans el.symm)
  have ub (t : Nat) : total f n t ≤ 3*t := by
    induction t with
    | zero => simp [total]
    | succ t ih => rw [total]; have := cap t; omega
  exact (totalEq f n m hf) ▸ ub m

def run {S : Type} (d : S → Bool → S) (q : S) (x : List Bool) := x.foldl d q
@[simp] theorem runApp {S : Type} (d : S → Bool → S) (q : S) (x y : List Bool) :
    run d q (x ++ y) = run d (run d q x) y := by simp [run, List.foldl_append]

def piece (x : List Bool) (i j : Nat) := (x.drop i).take (j-i)
theorem splitTake (x : List Bool) {i j : Nat} (h : i ≤ j) :
    x.take j = x.take i ++ piece x i j := by
  unfold piece
  rw [← List.take_add, Nat.add_sub_of_le h]

theorem lower {S : Type} (n m : Nat) (code : S → Nat) (bd : ∀ q, code q < m)
    (inj : ∀ {a b}, code a = code b → a = b) (d : S → Bool → S) (start : S)
    (unique : ∀ x : List Bool, x.length = n → run d start x = run d start (word n) → word n = x) :
    n+1 ≤ 3*m := by
  let x := word n
  have hx : x.length = n := wordLen n
  let path := fun i => run d start (x.take i)
  apply countBound (fun i => code (path i)) (n+1) m (fun _ _ => bd _)
  intro i j k l hij hjk hkl hl e1 e2 e3
  have p1 : path i = path j := inj e1
  have p2 : path i = path k := p1.trans (inj e2)
  have p3 : path i = path l := p2.trans (inj e3)
  let q := path i
  let u := piece x i j
  let v := piece x j k
  let w := piece x k l
  have loop (a b : Nat) (h : a ≤ b) (ea : path a = q) (eb : path b = q) :
      run d q (piece x a b) = q := by
    rw [← ea, show path a = run d start (x.take a) by rfl, ← runApp, ← splitTake x h]
    exact eb.trans ea.symm
  have eu : run d q u = q := loop i j (by omega) rfl p1.symm
  have ev : run d q v = q := loop j k (by omega) p1.symm p2.symm
  have ew : run d q w = q := loop k l (by omega) p2.symm p3.symm
  have hu : u.length = j-i := by simp [u, piece, hx]; omega
  have hv : v.length = k-j := by simp [v, piece, hx]; omega
  have hw : w.length = l-k := by simp [w, piece, hx]; omega
  have rep (a b : List Bool) (len : a.length+b.length = l-i)
      (ea : run d q a = q) (eb : run d q b = q) :
      word n = x.take i ++ (a ++ (b ++ x.drop l)) := by
    apply unique
    · simp [hx]; omega
    have tend : run d q (x.drop l) = run d start x := by
      rw [show q = run d start (x.take l) from p3, ← runApp, List.take_append_drop]
    rw [runApp, show run d start (x.take i) = q by rfl, runApp, ea, runApp, eb]
    exact tend
  have bad (a b : List Bool) (ha : 0 < a.length) (hab : 2*a.length ≤ b.length)
      (len : a.length+b.length = l-i) (ea : run d q a = q) (eb : run d q b = q) : False :=
    rotation ha hab (rep a b len ea eb) (rep b a (by omega) eb ea)
  by_cases h1 : 2*u.length ≤ v.length+w.length
  · exact bad u (v++w) (by omega) (by rw [List.length_append]; omega)
      (by rw [List.length_append]; omega) eu (by rw [runApp, ev, ew])
  by_cases h2 : 2*v.length ≤ u.length+w.length
  · exact bad v (u++w) (by omega) (by rw [List.length_append]; omega)
      (by rw [List.length_append]; omega) ev (by rw [runApp, eu, ew])
  exact bad w (u++v) (by omega) (by rw [List.length_append]; omega)
    (by rw [List.length_append]; omega) ew (by rw [runApp, eu, ev])


abbrev Task := List Bool → Bool

def walk {S : Type} (d : Nat → S → Bool → S) : Nat → S → List Bool → S
  | _, q, [] => q
  | t, q, x::xs => walk d (t+1) (d t q x) xs

def Fits (S : Type) (w : Nat) : Prop :=
  ∃ code : S → Nat, (∀ q, code q < w) ∧ ∀ {a b}, code a = code b → a = b

def Timed (n : Nat) (F : Task) (w : Nat) : Prop :=
  ∃ (S : Type) (_ : Fits S w) (d : Nat → S → Bool → S) (s : S) (out : S → Bool),
    ∀ x : List Bool, x.length = n → out (walk d 0 s x) = F x

def Fixed (n : Nat) (F : Task) (m : Nat) : Prop :=
  ∃ (S : Type) (_ : Fits S m) (d : S → Bool → S) (s : S) (out : S → Bool),
    ∀ x : List Bool, x.length = n → out (run d s x) = F x

def singleton (n : Nat) : Task := fun x => decide (x = word n)
def checkBit (t : Nat) (ok x : Bool) := ok && (x == tm t)

theorem matchAll (t : Nat) (ok : Bool) (x : List Bool) :
    walk checkBit t ok x = true ↔ ok = true ∧ ∀ j : Nat, ∀ h : j < x.length, x[j] = tm (t+j) := by
  induction x generalizing t ok with
  | nil => simp [walk]
  | cons a x ih =>
    rw [walk, ih]
    simp only [checkBit, Bool.and_eq_true, beq_iff_eq]
    constructor
    · rintro ⟨⟨ho, ha⟩, hx⟩
      refine ⟨ho, ?_⟩
      intro j h
      cases j with
      | zero => exact ha
      | succ j =>
        rw [List.getElem_cons_succ, show t+j.succ = t+1+j by omega]
        exact hx j _
    · rintro ⟨ho, hx⟩
      refine ⟨⟨ho, hx 0 (by simp)⟩, ?_⟩
      intro j hj
      rw [show t+1+j = t+j.succ by omega]
      exact hx (j+1) (by simpa)

theorem timedTwo (n w : Nat) (hw : 2 ≤ w) : Timed n (singleton n) w := by
  refine ⟨Bool, ⟨Bool.toNat, ?_, ?_⟩, checkBit, true, id, ?_⟩
  · intro q; cases q <;> simp <;> omega
  · intro a b; cases a <;> cases b <;> decide
  intro x hx
  apply Bool.eq_iff_iff.mpr
  simp only [id, matchAll, true_and, singleton, decide_eq_true_eq, Nat.zero_add]
  constructor
  · intro h
    apply List.ext_getElem (by simp [hx])
    intro i hi _
    simp [h i hi, word]
  · rintro rfl i hi
    simp [word]

theorem fixedLower (n m : Nat) (h : Fixed n (singleton n) m) : n+1 ≤ 3*m := by
  obtain ⟨S, ⟨code, bd, inj⟩, d, s, out, ok⟩ := h
  apply lower n m code bd inj d s
  intro x hx he
  have a := ok x hx
  rw [he, ok _ (wordLen n)] at a
  simp [singleton] at a
  exact a.symm

def tick {S : Type} (n : Nat) (d : Nat → S → Bool → S)
    (q : Fin (n+1) × S) (x : Bool) : Fin (n+1) × S :=
  (⟨min n (q.1.val+1), by omega⟩, d q.1.val q.2 x)

theorem simClock {S : Type} (n : Nat) (d : Nat → S → Bool → S)
    (q : Fin (n+1) × S) (x : List Bool) (h : q.1.val + x.length ≤ n) :
    (run (tick n d) q x).2 = walk d q.1.val q.2 x := by
  induction x generalizing q with
  | nil => rfl
  | cons a x ih =>
    simp only [List.length_cons] at h
    change (run (tick n d) (tick n d q a) x).2 = _
    rw [ih _ (by simp [tick]; omega), walk]
    simp [tick, Nat.min_eq_right (show q.1.val+1 ≤ n by omega)]

theorem upper (n w : Nat) (F : Task) (h : Timed n F w) : Fixed n F ((n+1)*w) := by
  obtain ⟨S, ⟨code, bd, inj⟩, d, s, out, ok⟩ := h
  let enc := fun q : Fin (n+1) × S => q.1.val*w + code q.2
  have lt (a b : Fin (n+1) × S) (h : a.1.val < b.1.val) : enc a < enc b := by
    have e := Nat.mul_le_mul_right w (show a.1.val+1 ≤ b.1.val from h)
    rw [Nat.succ_mul] at e
    have := bd a.2
    unfold enc
    omega
  refine ⟨Fin (n+1) × S, ⟨enc, ?_, ?_⟩, tick n d, (0,s), fun q => out q.2, ?_⟩
  · intro q
    have e := Nat.mul_le_mul_right w (show q.1.val+1 ≤ n+1 from q.1.isLt)
    rw [Nat.succ_mul] at e
    have := bd q.2
    unfold enc
    omega
  · intro a b e
    have t : a.1.val = b.1.val := by
      have := lt a b
      have := lt b a
      omega
    apply Prod.ext (Fin.ext t)
    apply inj
    unfold enc at e
    rw [t] at e
    omega
  · intro x hx
    change out (run (tick n d) (0,s) x).2 = F x
    rw [simClock n d (0,s) x (by simp [hx])]
    exact ok x hx

theorem questionThree (n w : Nat) (hw : 2 ≤ w) :
    (∃ F, Timed n F w ∧ ∀ m, Fixed n F m → n+1 ≤ 3*m) ∧
    (∀ F, Timed n F w → Fixed n F ((n+1)*w)) :=
  ⟨⟨singleton n, timedTwo n w hw, fixedLower n⟩, upper n w⟩

#print axioms questionThree
end ClockWidth

namespace ClockWidth
theorem billion :
    (∃ F, Timed 1000000000 F 2 ∧ ∀ m, Fixed 1000000000 F m → 333333334 ≤ m) := by
  obtain ⟨F, h, lo⟩ := (questionThree 1000000000 2 (by decide)).1
  exact ⟨F, h, fun m t => by have := lo m t; omega⟩

#print axioms billion
end ClockWidth
