import Init

/-!
# Thermal doubling and growth along the four axes

The moment estimates use finite nonnegative lists. The recurrence is
proved from directional inequalities and also from compatible finite
spectra. The general arguments work over a linearly ordered field.
An exact rational example tests the four-axis bound.
-/
open Lean.Grind Std
namespace Doubling

variable {R : Type} [Field R]

/-- Sum of p-th powers, retaining the multiplicity of every entry. -/
def S (p : Nat) (rs : List R) : R := (rs.map (fun x => x ^ p)).sum

/-- Unordered index pairs. The head pairs once with each entry of the tail. -/
def A (p : Nat) : List R → R
  | [] => 0
  | x :: xs => x ^ p * S p xs + A p xs

theorem S_cons (p : Nat) (x : R) (xs : List R) :
    S p (x :: xs) = x ^ p + S p xs := by
  simp only [S, List.map_cons, List.sum_cons]

theorem sq_sum (p : Nat) (rs : List R) :
    S p rs ^ 2 = S (p+p) rs + 2 * A p rs := by
  induction rs with
  | nil => simp only [S, A, List.map_nil, List.sum_nil]; grind
  | cons x xs ih =>
    rw [S_cons, S_cons, A, Semiring.pow_add]
    grind

/-- Every two-entry list saturates the moment inequality. -/
theorem two_entries (x y : R) :
    2 * S 2 [x,y] ^ 2 = 2 * S 4 [x,y] + (S 1 [x,y] ^ 2 - S 2 [x,y])^2 := by
  simp only [S, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem first_nonneg {rs : List R} (hr : ∀ x ∈ rs, 0 ≤ x) :
    0 ≤ S 1 rs ∧ 0 ≤ A 1 rs := by
  induction rs with
  | nil => simp only [S, A, List.map_nil, List.sum_nil]; grind
  | cons x xs ih =>
    obtain ⟨hx, hxs⟩ := List.forall_mem_cons.mp hr
    obtain ⟨hs, ha⟩ := ih hxs
    have hp := OrderedRing.mul_nonneg hx hs
    rw [S_cons, A, Semiring.pow_one]
    grind

theorem pair_bound {rs : List R} (hr : ∀ x ∈ rs, 0 ≤ x) :
    A 2 rs ≤ A 1 rs ^ 2 := by
  induction rs with
  | nil => simp only [A]; grind
  | cons x xs ih =>
    obtain ⟨hx, hxs⟩ := List.forall_mem_cons.mp hr
    obtain ⟨hs, ha⟩ := first_nonneg hxs
    have hpair := ih hxs
    have hcross := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hx hs) ha
    have hgap := OrderedRing.mul_nonneg (OrderedRing.sq_nonneg (a := x)) ha
    have hsq : S 1 xs ^ 2 = S 2 xs + 2 * A 1 xs := sq_sum 1 xs
    have hmul := congrArg (fun z => x^2 * z) hsq
    clear hr hxs ih
    rw [A, A, Semiring.pow_one]
    grind

/-- Denominator-cleared second-to-fourth moment estimate. -/
theorem moment_bound {rs : List R} (hr : ∀ x ∈ rs, 0 ≤ x) :
    2 * S 2 rs ^ 2 ≤ 2 * S 4 rs + (S 1 rs ^ 2 - S 2 rs)^2 := by
  have hsq : S 1 rs ^ 2 = S 2 rs + 2 * A 1 rs := sq_sum 1 rs
  have hsq' : S 2 rs ^ 2 = S 4 rs + 2 * A 2 rs := sq_sum 2 rs
  have hpair := pair_bound hr
  rw [hsq, hsq']
  grind

/-- Sharp multiplier at a ratio below two. -/
def F (u : R) : R := 2 / (2 - (u-1)^2)

theorem denominator {u : R} (hlo : 1 ≤ u) (hhi : u ≤ 2) :
    0 < 2 - (u-1)^2 := by
  have hprod := OrderedRing.mul_nonneg (OrderedAdd.sub_nonneg_iff.mpr hlo)
    (OrderedAdd.sub_nonneg_iff.mpr hhi)
  grind

theorem even_nonneg (rs : List R) (p : Nat) :
    0 ≤ S (p+p) rs ∧ 0 ≤ A (p+p) rs := by
  induction rs with
  | nil => simp only [S, A, List.map_nil, List.sum_nil]; grind
  | cons x xs ih =>
    have hsq : 0 ≤ x ^ (p+p) := by
      rw [Semiring.pow_add, ← Semiring.pow_two]
      exact OrderedRing.sq_nonneg
    have hp := OrderedRing.mul_nonneg hsq ih.left
    rw [S_cons, A]
    grind

theorem ratio_bound {rs : List R} {u v : R}
    (hr : ∀ x ∈ rs, 0 ≤ x) (hs : 0 < S 2 rs) (ht : 0 < S 4 rs)
    (hu : u * S 2 rs = S 1 rs ^ 2) (hv : v * S 4 rs = S 2 rs ^ 2)
    (hhi : u ≤ 2) : 1 ≤ u ∧ 1 ≤ v ∧ v ≤ F u := by
  have hlu : 1 ≤ u := by
    have hA := (first_nonneg hr).right
    have hsq : S 1 rs ^ 2 = S 2 rs + 2 * A 1 rs := sq_sum 1 rs
    apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right hs).mp
    grind
  have hlv : 1 ≤ v := by
    have hA : 0 ≤ A 2 rs := (even_nonneg rs 1).right
    have hsq : S 2 rs ^ 2 = S 4 rs + 2 * A 2 rs := sq_sum 2 rs
    apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right ht).mp
    grind
  refine ⟨hlu, hlv, ?_⟩
  have hd := denominator hlu hhi
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right hd).mp
  unfold F
  rw [Field.div_mul_cancel (Ne.symm (Std.ne_of_lt hd))]
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right ht).mp
  have horder := moment_bound hr
  have heq : (S 1 rs ^ 2 - S 2 rs)^2 = (u-1)^2 * (v * S 4 rs) := by
    rw [← hu, hv]
    grind
  rw [heq, ← hv] at horder
  grind

/-- A scaled excess x-1 ≤ k t with 0 ≤ M t ≤ 1. -/
theorem excess_bounds {M k t x : R} (hM : 0 < M) (ht : 0 ≤ t)
    (hs : M * t ≤ 1) (hk : 0 ≤ k) (hkM : k ≤ M) (hx : 1 ≤ x)
    (hb : x-1 ≤ k*t) :
    x ≤ 2 ∧ (x-1)^2 ≤ k^2*t^2 ∧ M*(x-1)^2 ≤ k^2*t ∧ M^2*(x-1)^2 ≤ k^2 := by
  have hp := OrderedRing.mul_le_mul_of_nonneg_right hkM ht
  have hsq : (x-1)^2 ≤ k^2*t^2 := by
    have hfirst := OrderedRing.mul_le_mul_of_nonneg_right hb (OrderedAdd.sub_nonneg_iff.mpr hx)
    have hsecond := OrderedRing.mul_le_mul_of_nonneg_left hb (OrderedRing.mul_nonneg hk ht)
    grind
  have hsmall : M*(x-1)^2 ≤ k^2*t := by
    have hfirst := OrderedRing.mul_le_mul_of_nonneg_left hsq (Std.le_of_lt hM)
    have hsecond := OrderedRing.mul_le_mul_of_nonneg_left hs
      (OrderedRing.mul_nonneg (OrderedRing.sq_nonneg (a := k)) ht)
    grind
  have hfirst := OrderedRing.mul_le_mul_of_nonneg_left hsmall (Std.le_of_lt hM)
  have hsecond := OrderedRing.mul_le_mul_of_nonneg_left hs (OrderedRing.sq_nonneg (a := k))
  grind

/-- One transverse enlargement, with an integer-friendly condition on
the old slope k and the new slope j. -/
theorem grow {M k j t x y : R} (hM : 0 < M) (ht : 0 ≤ t)
    (hs : M*t ≤ 1) (hk : 0 ≤ k) (hkM : k ≤ M) (hj : 0 ≤ j)
    (hadm : 4*k*M^2 + 3*k^2*M ≤ j*(2*M^2 - k^2))
    (hx : 1 ≤ x) (hb : x-1 ≤ k*t) (hy : y ≤ x^2 * F x) :
    y-1 ≤ j*t := by
  obtain ⟨hhi, _, hsmall, hcap⟩ := excess_bounds hM ht hs hk hkM hx hb
  have hd := denominator hx hhi
  have hsq := OrderedRing.sq_pos (Ne.symm (Std.ne_of_lt hM))
  have hnum := OrderedRing.mul_le_mul_of_nonneg_left hb (Std.le_of_lt hsq)
  have hlin := OrderedRing.mul_le_mul_of_nonneg_left hsmall (Std.le_of_lt hM)
  have hden := OrderedRing.mul_le_mul_of_nonneg_left hcap (OrderedRing.mul_nonneg hj ht)
  have hc := OrderedRing.mul_le_mul_of_nonneg_right hadm ht
  have hy' := OrderedRing.mul_le_mul_of_nonneg_right hy (Std.le_of_lt hd)
  unfold F at hy'
  rw [Semiring.mul_assoc, Field.div_mul_cancel (Ne.symm (Std.ne_of_lt hd))] at hy'
  have hy'' := OrderedRing.mul_le_mul_of_nonneg_left hy' (Std.le_of_lt hsq)
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right hd).mp
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_left hsq).mp
  grind

/-- At the last axis the gain is quadratic. -/
theorem last_axis {M k c t x y : R} (hM : 0 < M) (ht : 0 ≤ t)
    (hs : M*t ≤ 1) (hk : 0 ≤ k) (hkM : k ≤ M) (hc : 0 ≤ c)
    (hadm : M^2*k^2 ≤ c*(2*M^2 - k^2))
    (hx : 1 ≤ x) (hb : x-1 ≤ k*t) (hy : y ≤ F x) :
    y-1 ≤ c*t^2 := by
  obtain ⟨hhi, hsmall, _, hcap⟩ := excess_bounds hM ht hs hk hkM hx hb
  have hd := denominator hx hhi
  have hsq := OrderedRing.sq_pos (Ne.symm (Std.ne_of_lt hM))
  have hnum := OrderedRing.mul_le_mul_of_nonneg_left hsmall (Std.le_of_lt hsq)
  have hden := OrderedRing.mul_le_mul_of_nonneg_left hcap
    (OrderedRing.mul_nonneg hc (OrderedRing.sq_nonneg (a := t)))
  have hgain := OrderedRing.mul_le_mul_of_nonneg_right hadm (OrderedRing.sq_nonneg (a := t))
  have hy' := OrderedRing.mul_le_mul_of_nonneg_right hy (Std.le_of_lt hd)
  unfold F at hy'
  rw [Field.div_mul_cancel (Ne.symm (Std.ne_of_lt hd))] at hy'
  have hy'' := OrderedRing.mul_le_mul_of_nonneg_left hy' (Std.le_of_lt hsq)
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right hd).mp
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_left hsq).mp
  grind

/-- Hypotheses for a four-axis step, all before taking logarithms. -/
structure FourAxes (u x₀ x₁ x₂ x₃ v : R) : Prop where
  base : 1 ≤ x₀
  start : x₀ ≤ u
  small : 50 * (u-1) ≤ 1
  one : 1 ≤ x₁
  two : 1 ≤ x₂
  three : 1 ≤ x₃
  first : x₀ ≤ 2 → x₁ ≤ x₀^2 * F x₀
  second : x₁ ≤ 2 → x₂ ≤ x₁^2 * F x₁
  third : x₂ ≤ 2 → x₃ ≤ x₂^2 * F x₂
  last : x₃ ≤ 2 → v ≤ F x₃

/-- Rounding the successive slopes up to multiples of 1/200 suffices. -/
theorem four_axes {u x₀ x₁ x₂ x₃ v : R} (h : FourAxes u x₀ x₁ x₂ x₃ v) :
    v-1 ≤ 41 * (u-1)^2 := by
  let t := (u-1)/200
  have ht' : t * 200 = u-1 := Field.div_mul_cancel (by grind)
  have hu := Std.le_trans h.base h.start
  have ht : 0 ≤ t := by grind
  have hs : 10000*t ≤ 1 := by have := h.small; grind
  have hb : x₀-1 ≤ 200*t := by have := h.start; grind
  have cut : ∀ {x k : R}, k ≤ 10000 → x-1 ≤ k*t → x ≤ 2 := by
    intro x k hk hx
    have := OrderedRing.mul_le_mul_of_nonneg_right hk ht
    grind
  have h₁ := grow (k := 200) (j := 407) (by grind) ht hs
    (by grind) (by grind) (by grind) (by grind) h.base hb (h.first (cut (by grind) hb))
  have h₂ := grow (k := 407) (j := 840) (by grind) ht hs
    (by grind) (by grind) (by grind) (by grind) h.one h₁ (h.second (cut (by grind) h₁))
  have h₃ := grow (k := 840) (j := 1793) (by grind) ht hs
    (by grind) (by grind) (by grind) (by grind) h.two h₂ (h.third (cut (by grind) h₂))
  have h₄ := last_axis (k := 1793) (c := 1640000) (by grind) ht hs
    (by grind) (by grind) (by grind) (by grind) h.three h₃ (h.last (cut (by grind) h₃))
  rw [← ht']
  grind

theorem four_axes_42 {u x₀ x₁ x₂ x₃ v : R} (h : FourAxes u x₀ x₁ x₂ x₃ v) :
    v-1 ≤ 42 * (u-1)^2 := by
  have hsq := OrderedRing.sq_nonneg (a := u-1)
  have hbound := four_axes h
  grind

/-- A finite transfer spectrum at the shortest time t. The list can
have repeated entries. The two positive sums rule out the zero spectrum. -/
structure Row (R : Type) [Field R] [LE R] [LT R] where
  rs : List R
  nonneg : ∀ x ∈ rs, 0 ≤ x
  second : 0 < S 2 rs
  fourth : 0 < S 4 rs

namespace Row

def X (a : Row R) : R := S 1 a.rs ^ 2 / S 2 a.rs
def Y (a : Row R) : R := S 2 a.rs ^ 2 / S 4 a.rs

omit [IsLinearOrder R] [OrderedRing R] in
theorem X_mul (a : Row R) : a.X * S 2 a.rs = S 1 a.rs ^ 2 :=
  Field.div_mul_cancel (Ne.symm (Std.ne_of_lt a.second))

omit [IsLinearOrder R] [OrderedRing R] in
theorem Y_mul (a : Row R) : a.Y * S 4 a.rs = S 2 a.rs ^ 2 :=
  Field.div_mul_cancel (Ne.symm (Std.ne_of_lt a.fourth))

theorem X_lower (a : Row R) : 1 ≤ a.X := by
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right a.second).mp
  rw [a.X_mul, sq_sum]
  have h := (first_nonneg a.nonneg).right
  grind

theorem Y_upper (a : Row R) (ha : a.X ≤ 2) : a.Y ≤ F a.X :=
  (ratio_bound a.nonneg a.second a.fourth a.X_mul a.Y_mul ha).right.right

/-- Matching the partition functions under one spatial doubling. In
the transverse direction, the same two numerators are S₁ and S₂.
The time-4t denominator is the next row's time-2t denominator. -/
structure Match (a b : Row R) : Prop where
  square : S 4 a.rs = S 2 b.rs
  transverse : ∃ w : List R, (∀ x ∈ w, 0 ≤ x) ∧
    S 1 w = S 1 a.rs ∧ S 2 w = S 1 b.rs

theorem Match.space {a b : Row R} (h : Match a b) :
    S 1 b.rs ≤ S 1 a.rs ^ 2 := by
  obtain ⟨w, hw, hw₁, hw₂⟩ := h.transverse
  have hA := (first_nonneg hw).right
  rw [← hw₁, ← hw₂, sq_sum]
  grind

theorem Match.growth {a b : Row R} (h : Match a b) : b.X ≤ a.X^2 * a.Y := by
  have h₁ := OrderedRing.mul_le_mul_of_nonneg_right h.space (first_nonneg b.nonneg).left
  have h₂ := OrderedRing.mul_le_mul_of_nonneg_left h.space
    (OrderedRing.sq_nonneg (a := S 1 a.rs))
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right b.second).mp
  rw [b.X_mul, ← h.square, Semiring.mul_assoc, a.Y_mul]
  have h₃ : a.X^2 * S 2 a.rs ^ 2 = (S 1 a.rs ^ 2)^2 := by
    rw [← a.X_mul]
    grind
  rw [h₃]
  grind

theorem Match.next {a b : Row R} (h : Match a b) (ha : a.X ≤ 2) :
    b.X ≤ a.X^2 * F a.X :=
  Std.le_trans h.growth (OrderedRing.mul_le_mul_of_nonneg_left
    (a.Y_upper ha) OrderedRing.sq_nonneg)

/-- Complete one-step implication from four time spectra and the three
intervening transverse trace identities. -/
theorem double_cube {a b c d : Row R} (ab : Match a b) (bc : Match b c)
    (cd : Match c d) (hs : 50 * (a.X-1) ≤ 1) :
    d.Y-1 ≤ 41 * (a.X-1)^2 := by
  apply four_axes (x₀ := a.X) (x₁ := b.X) (x₂ := c.X) (x₃ := d.X)
  exact ⟨a.X_lower, Std.le_refl _, hs, b.X_lower, c.X_lower, d.X_lower,
    ab.next, bc.next, cd.next, d.Y_upper⟩

end Row

/-- The smallness condition propagates at each stage. Here n counts
doublings of the physical length, starting with n = 0. -/
theorem iterate {u : Nat → R}
    (hlo : ∀ n, 1 ≤ u n) (hs : 50*(u 0-1) ≤ 1)
    (hstep : ∀ n, 50*(u n-1) ≤ 1 → u (n+1)-1 ≤ 41*(u n-1)^2) (n : Nat) :
    50*(u n-1) ≤ 1 ∧ 41*(u n-1) ≤ (41*(u 0-1))^(2^n : Nat) := by
  induction n with
  | zero =>
    rw [Nat.pow_zero, Semiring.pow_one]
    exact ⟨hs, Std.le_refl _⟩
  | succ n ih =>
    obtain ⟨hsmall, hpower⟩ := ih
    have hbound := hstep n hsmall
    have hnonneg := OrderedAdd.sub_nonneg_iff.mpr (hlo n)
    have h₀ : 0 ≤ 41*(u n-1) := by grind
    have h₁ := OrderedRing.mul_le_mul_of_nonneg_left hsmall hnonneg
    have h₂ := OrderedRing.mul_le_mul_of_nonneg_left hpower h₀
    have h₃ := OrderedRing.mul_le_mul_of_nonneg_right hpower (Std.le_trans h₀ hpower)
    rw [Nat.pow_succ, Nat.mul_two, Semiring.pow_add]
    grind

theorem Row.chain (a b c d : Nat → Row R)
    (ab : ∀ n, Row.Match (a n) (b n)) (bc : ∀ n, Row.Match (b n) (c n))
    (cd : ∀ n, Row.Match (c n) (d n)) (link : ∀ n, (a (n+1)).X = (d n).Y)
    (hs : 50*((a 0).X-1) ≤ 1) (n : Nat) :
    50*((a n).X-1) ≤ 1 ∧ 41*((a n).X-1) ≤ (41*((a 0).X-1))^(2^n : Nat) := by
  apply iterate (u := fun m => (a m).X) (fun m => (a m).X_lower) hs _ n
  intro m h
  rw [link m]
  exact Row.double_cube (ab m) (bc m) (cd m) h

theorem square_below_max {rs : List R} {m : R}
    (hn : ∀ x ∈ rs, 0 ≤ x) (hm : ∀ x ∈ rs, x ≤ m) :
    S 2 rs ≤ m * S 1 rs := by
  induction rs with
  | nil => simp only [S, List.map_nil, List.sum_nil]; grind
  | cons x xs ih =>
    obtain ⟨hx, hxs⟩ := List.forall_mem_cons.mp hn
    obtain ⟨hx', hxs'⟩ := List.forall_mem_cons.mp hm
    have htail := ih hxs hxs'
    have hhead := OrderedRing.mul_le_mul_of_nonneg_right hx' hx
    clear hn hm ih hxs hxs'
    rw [S_cons, S_cons, Semiring.pow_one]
    grind

/-- After removing one leading entry m, the sum of all other entries
in the row is at most m times the excess of the ratio over one. -/
theorem Row.excited {a : Row R} {m : R} {xs : List R}
    (hrow : a.rs = m :: xs) (hm : ∀ x ∈ a.rs, x ≤ m) :
    S 1 xs ≤ m*(a.X-1) := by
  have hfirst : 0 < S 1 a.rs := by
    have hn := (first_nonneg a.nonneg).left
    have hsecond := a.second
    have hs := square_below_max a.nonneg hm
    by_cases hz : S 1 a.rs = 0
    · rw [hz, Semiring.mul_zero] at hs
      grind
    · grind
  have hx : 0 ≤ a.X := by have := a.X_lower; grind
  have hp := OrderedRing.mul_le_mul_of_nonneg_left (square_below_max a.nonneg hm) hx
  rw [a.X_mul] at hp
  have hcap : S 1 a.rs ≤ a.X * m := by
    apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right hfirst).mp
    grind
  rw [hrow, S_cons, Semiring.pow_one] at hcap
  grind

/-- Decay of the whole excited trace in a chain of compatible rows. -/
theorem Row.chain_excited (a b c d : Nat → Row R)
    (ab : ∀ n, Row.Match (a n) (b n)) (bc : ∀ n, Row.Match (b n) (c n))
    (cd : ∀ n, Row.Match (c n) (d n)) (link : ∀ n, (a (n+1)).X = (d n).Y)
    (hs : 50*((a 0).X-1) ≤ 1) (n : Nat) {m : R} {xs : List R}
    (hrow : (a n).rs = m :: xs) (hm : ∀ x ∈ (a n).rs, x ≤ m) :
    41 * S 1 xs ≤ m * (41*((a 0).X-1))^(2^n : Nat) := by
  have hn := (a n).nonneg
  rw [hrow] at hn
  have hpos := hn m List.mem_cons_self
  have hex := Row.excited hrow hm
  have hg := OrderedRing.mul_le_mul_of_nonneg_left
    (Row.chain a b c d ab bc cd link hs n).right hpos
  clear hn hm ab bc cd link
  grind

/-- Sharpness test for the scalar envelope alone. At u = 51 / 50,
always taking the largest allowed next value forces a coefficient
above 40.5499. No realization by transfer matrices is asserted. -/
theorem endpoint :
    ∃ u a b c v : Rat, FourAxes u u a b c v ∧
      50*(u-1) = 1 ∧ 405499*(u-1)^2 < 10000*(v-1) := by
  refine ⟨51/50, 5202/4999, 54121608/49938793, 5858296905011328/4970270151269473,
    49407170753200540035746923395458/48618579237839242852502944554433,
    ?_, ?_, ?_⟩
  · constructor <;> decide +kernel
  all_goals decide +kernel

#print axioms sq_sum
#print axioms pair_bound
#print axioms moment_bound
#print axioms two_entries
#print axioms ratio_bound
#print axioms four_axes
#print axioms four_axes_42
#print axioms Row.double_cube
#print axioms iterate
#print axioms Row.chain
#print axioms Row.excited
#print axioms Row.chain_excited
#print axioms endpoint

end Doubling
