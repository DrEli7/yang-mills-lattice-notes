import Init

/-!
# A finite estimate for two spectral errors

A list may contain repetitions. Each term has weight w at delay zero,
w*q at the chosen delay and w*q^2 at twice that delay. The delayed
weight may increase. The finite argument isolates the pair projection,
the outer fold, and the comparison of the remaining terms.
-/

open Lean.Grind Std
namespace TwoCuts

variable {R : Type} [Field R] [LE R] [LT R]
  [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

structure Term (R : Type) where
  weight : R
  ratio : R

def valid (xs : List (Term R)) : Prop :=
  ∀ x ∈ xs, 0 ≤ x.weight ∧ 0 ≤ x.ratio

def initial (xs : List (Term R)) : R :=
  (xs.map (fun x => x.weight)).sum

def delayed (xs : List (Term R)) : R :=
  (xs.map (fun x => x.weight*x.ratio)).sum

def twice (xs : List (Term R)) : R :=
  (xs.map (fun x => x.weight*x.ratio^2)).sum

omit [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem cons_valid {x : Term R} {xs : List (Term R)} (h : valid (x::xs)) :
    (0 ≤ x.weight ∧ 0 ≤ x.ratio) ∧ valid xs := by
  exact List.forall_mem_cons.mp h

theorem masses {xs : List (Term R)} (h : valid xs) :
    0 ≤ initial xs ∧ 0 ≤ delayed xs ∧ 0 ≤ twice xs := by
  induction xs with
  | nil => simp [initial, delayed, twice]
  | cons x xs ih =>
    obtain ⟨⟨hw,hq⟩,hs⟩ := cons_valid h
    have b := ih hs
    have hp := OrderedRing.mul_nonneg hw hq
    have hp' := OrderedRing.mul_nonneg hw (OrderedRing.sq_nonneg (a := x.ratio))
    simp only [initial, delayed, twice, List.map_cons, List.sum_cons] at b ⊢
    grind

/-- Compare with any fixed ratio c by accumulating w * (q-c)^2. -/
theorem centered {xs : List (Term R)} (h : valid xs) (c : R) :
    0 ≤ twice xs - 2*c*delayed xs + c^2*initial xs := by
  induction xs with
  | nil => simp only [initial, delayed, twice, List.map_nil, List.sum_nil]; grind
  | cons x xs ih =>
    obtain ⟨⟨hw,_⟩,hs⟩ := cons_valid h
    have b := ih hs
    have hp := OrderedRing.mul_nonneg hw (OrderedRing.sq_nonneg (a := x.ratio-c))
    simp only [initial, delayed, twice, List.map_cons, List.sum_cons] at b ⊢
    grind

theorem interpolation {xs : List (Term R)} (h : valid xs) :
    delayed xs ^ 2 ≤ initial xs * twice xs := by
  induction xs with
  | nil => simp only [initial, delayed, twice, List.map_nil, List.sum_nil]; grind
  | cons x xs ih =>
    obtain ⟨⟨hw,_⟩,hs⟩ := cons_valid h
    have b := ih hs
    have hp := OrderedRing.mul_nonneg hw (centered hs x.ratio)
    simp only [initial, delayed, twice, List.map_cons, List.sum_cons] at hp b ⊢
    grind

theorem damped {xs : List (Term R)} {q : R} (h : valid xs)
    (hd : ∀ x ∈ xs, x.ratio ≤ q) :
    delayed xs ≤ q * initial xs := by
  induction xs with
  | nil => simp only [initial, delayed, List.map_nil, List.sum_nil]; grind
  | cons x xs ih =>
    obtain ⟨⟨hw,_⟩,hs⟩ := cons_valid h
    obtain ⟨hx,ht⟩ := List.forall_mem_cons.mp hd
    have b := ih hs ht
    have hp := OrderedRing.mul_le_mul_of_nonneg_left hx hw
    simp only [initial, delayed, List.map_cons, List.sum_cons] at b ⊢
    grind

theorem unsquare {x e : R} (he : 0 ≤ e) (hs : x^2 ≤ e^2) : x ≤ e := by
  by_cases hn : x ≤ e
  · exact hn
  have hlt : e < x := by grind
  have h1 : 0 < x-e := by grind
  have h2 : 0 < x+e := by grind
  have hp := OrderedRing.mul_pos h1 h2
  grind

open scoped Classical

/-- Outer probability loss when a small cutoff is used on the retained list. -/
noncomputable def discard (xs : List R) (e : R) : R :=
  (xs.map (fun p => if p < e then p else 0)).sum

def allowance (xs : List R) (e : R) : R :=
  (xs.map (fun _ => e)).sum

theorem discard_bound {xs : List R} {e : R} (he : 0 ≤ e) :
    discard xs e ≤ allowance xs e := by
  induction xs with
  | nil => simp [discard, allowance]
  | cons p xs ih =>
    simp only [discard, allowance, List.map_cons, List.sum_cons] at ih ⊢
    split <;> grind

/-- Summing over the two projected coordinates requires the product of the ranks.
The two bounds may differ. -/
theorem projected {xs : List (Term R)} {u v gain cap error : R}
    (hv : valid xs) (hr : initial xs ≤ u*v*gain)
    (hc : twice xs ≤ cap) (he : 0 ≤ error) (hbudget : u*v*gain*cap ≤ error^2) :
    delayed xs ≤ error := by
  obtain ⟨hi,_,ht⟩ := masses hv
  have h1 := interpolation hv
  have h2 := OrderedRing.mul_le_mul_of_nonneg_right hr ht
  have hn : 0 ≤ u*v*gain := by grind
  have h3 := OrderedRing.mul_le_mul_of_nonneg_left hc hn
  exact unsquare he (by grind)

/-- The hypotheses supply the finite rank estimate and the squared folded bound.
Small is the rank rectangle, bad is the contribution of discarded outer indices,
and rest retains only the damped pairs. -/
theorem combined {small rest : List (Term R)} {outer : List R}
    {e tail fold bad u v gain cap errSmall errBad q base : R}
    (vs : valid small) (vr : valid rest)
    (hr : initial small ≤ u*v*gain) (hc : twice small ≤ cap)
    (hs : 0 ≤ errSmall) (hbudget : u*v*gain*cap ≤ errSmall^2)
    (he : 0 ≤ e) (hf : 0 ≤ fold)
    (hb : bad^2 ≤ (tail+discard outer e)*fold)
    (ho : 0 ≤ errBad) (hbudget' : (tail+allowance outer e)*fold ≤ errBad^2)
    (hq : 0 ≤ q) (hd : ∀ x ∈ rest, x.ratio ≤ q)
    (hbase : initial rest ≤ base) :
    delayed small + bad + delayed rest ≤ q*base + errSmall + errBad := by
  have hs' := projected vs hr hc hs hbudget
  have hdisc : tail+discard outer e ≤ tail+allowance outer e := by
    have hc' := discard_bound (xs := outer) he
    grind
  have hp := OrderedRing.mul_le_mul_of_nonneg_right hdisc hf
  have hb' : bad ≤ errBad := unsquare ho (by grind)
  have hdr := damped vr hd
  have hp' := OrderedRing.mul_le_mul_of_nonneg_left hbase hq
  grind

/-- A delay can increase the projected sum. The interpolation constant is sharp. -/
theorem increasing :
    let xs : List (Term Rat) := [⟨1/32,4⟩, ⟨3/32,4⟩]
    initial xs = 1/8 ∧ delayed xs = 1/2 ∧ twice xs = 2 ∧
    initial xs < delayed xs ∧ delayed xs ^ 2 = initial xs * twice xs := by
  decide +kernel

/-- Unequal ratios can make the same inequality strict. -/
theorem mixed :
    let xs : List (Term Rat) := [⟨1/3,2⟩, ⟨2/3,1/2⟩]
    initial xs = 1 ∧ delayed xs = 1 ∧ twice xs = 3/2 ∧
    delayed xs ^ 2 < initial xs * twice xs := by
  decide +kernel

#print axioms increasing
#print axioms mixed
#print axioms interpolation
#print axioms discard_bound
#print axioms projected
#print axioms combined

end TwoCuts
