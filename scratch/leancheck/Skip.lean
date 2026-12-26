/- Independent mathematical foundations for the two permitted shortcuts.
The signal may be periodic with any period. No dependence on C++ word length. -/
namespace Skip
def run {X : Type} (f : X → X) : Nat → X → X
  | 0, x => x
  | k+1, x => f (run f k x)

theorem join {X : Type} (f : X → X) (a b : Nat) (x : X) :
    run f (a+b) x = run f b (run f a x) := by
  induction b with
  | zero => rfl
  | succ b ih => rw [Nat.add_succ, run, ih]; rfl

theorem commutes {X : Type} (f r : X → X) (h : ∀ x, f (r x) = r (f x))
    (a b : Nat) (x : X) : run f a (run r b x) = run r b (run f a x) := by
  have e (z : X) : f (run r b z) = run r b (f z) := by
    induction b with
    | zero => rfl
    | succ b ih => rw [run, h, ih]; rfl
  induction a with
  | zero => rfl
  | succ a ih => rw [run, ih, e]; rfl

theorem movingRepeat {X : Type} (f r : X → X) (h : ∀ x, f (r x) = r (f x))
    (x : X) (lag : Nat) (hit : run f lag x = r x) (q extra : Nat) :
    run f (lag*q + extra) x = run f extra (run r q x) := by
  have step : run f (lag*q) x = run r q x := by
    induction q with
    | zero => simp [run]
    | succ q ih =>
      rw [Nat.mul_succ, join, ih, commutes f r h, hit]
      simpa only [Nat.add_comm, Nat.one_add, run] using (join r 1 q x).symm
  rw [join, step]

abbrev Signal := Int → Bool
def localRule (g : Bool → Bool → Bool → Bool) (a b : Int) (x : Signal) : Signal :=
  fun j => g (x (j+b-a)) (x (j+b)) (x (j+b+a))
def shift (k : Int) (x : Signal) : Signal := fun j => x (j+k)
theorem shiftOK (g : Bool → Bool → Bool → Bool) (a b k : Int) (x : Signal) :
    localRule g a b (shift k x) = shift k (localRule g a b x) := by
  funext i
  simp only [localRule, shift]
  congr 2 <;> omega

def neighbors (d : Int) (x : Signal) : Signal :=
  fun i => xor (x (i-d)) (x (i+d))
theorem duplicate (x y z : Bool) :
    xor (xor x y) (xor y z) = xor x z := by
  cases x <;> cases y <;> cases z <;> rfl

theorem twice (d : Int) (x : Signal) :
    neighbors d (neighbors d x) = neighbors (d+d) x := by
  funext i
  simp only [neighbors]
  rw [show i - d - d = i - (d + d) by omega,
      show i - d + d = i by omega, show i + d - d = i by omega,
      show i + d + d = i + (d + d) by omega, duplicate]

theorem powerOfTwo (k : Nat) (d : Int) (x : Signal) :
    run (neighbors d) (2^k) x = neighbors ((2:Int)^k * d) x := by
  induction k generalizing x with
  | zero => simp [run]
  | succ k ih =>
    rw [Nat.pow_succ,Nat.mul_two,join,ih,ih,twice]
    have h : (2:Int)^(k+1)*d = 2^k*d + 2^k*d := by
      rw [Int.pow_succ, show (2:Int)^k * 2 = 2^k + 2^k by omega, Int.add_mul]
    rw [h]
#print axioms movingRepeat
#print axioms shiftOK
#print axioms powerOfTwo
end Skip
