import Init

/-!
# The scalar Schur test for a conditional four-link heat bath

This file formalizes the algebra in the heat-bath manuscript. The inputs
from the operators are explicit hypotheses. The general results use
linearly ordered fields, and the nine original rows use exact rationals.
-/
open Lean.Grind Std
namespace Heatbath

variable {R : Type} [Field R]

-- C,D denote the upper corner. A collects the terms independent of c,d.
def room (h c d : R) : R := 1 - h*(1+c) - d

def loss (θ A c d : R) : R := d + θ*c + A - (c+d)^2/(1+c)

def reserve (h γ κ θ A c d : R) : R := room h c d * (γ-h) - κ * loss θ A c d

def marginC (h γ κ θ r : R) : R := h*(γ-h) - κ*(2*r - r^2 - θ)

def marginD (h γ κ r : R) : R := γ-h - κ*(2*r - 1)

/-- Exact remainder for a tangent plane to the quadratic-over-linear term. -/
theorem perspective (x y r : R) (hx : x ≠ 0) :
    y^2/x = 2*r*y - r^2*x + (y - x*r)^2/x := by
  rw [Field.add_div hx]
  congr 1
  grind

theorem tangent_equality (X Y : R) (hX : X ≠ 0) :
    Y^2/X = 2*(Y/X)*Y - (Y/X)^2*X := by
  rw [perspective X Y (Y/X) hX, CommSemiring.mul_comm X (Y/X), Field.div_mul_cancel hX]
  grind

/-- The tangent plane is taken at the upper corner. Its linear increments
are the negative partial derivatives there, multiplied by displacements
toward smaller c and d. Only the last term is nonlinear. -/
theorem difference (h γ κ θ A c d C D : R) (hc : 1+c ≠ 0) (hC : 1+C ≠ 0) :
    let r := (C+D)/(1+C)
    reserve h γ κ θ A c d - reserve h γ κ θ A C D =
      (C-c) * marginC h γ κ θ r +
      (D-d) * marginD h γ κ r + κ * (((c+d) - (1+c)*r)^2/(1+c)) := by
  dsimp [reserve, room, loss, marginC, marginD]
  rw [perspective (1+c) (c+d) ((C+D)/(1+C)) hc, tangent_equality (1+C) (C+D) hC]
  grind

theorem corner_slope (h γ κ θ C D : R) (hC : 1+C ≠ 0) :
    marginC h γ κ θ ((C+D)/(1+C)) =
      h*(γ-h) - κ*(1 - θ - (1-D)^2/(1+C)^2) := by
  have hx := Field.mul_inv_cancel hC
  unfold marginC
  rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv]
  have he : (1+C)^2 = (1+C)*(1+C) := by grind
  rw [he, Field.inv_mul]
  grind

theorem corner_slope_d (h γ κ C D : R) :
    marginD h γ κ ((C+D)/(1+C)) =
      γ-h - κ*(2*(C+D)/(1+C)-1) := by
  unfold marginD
  rw [Field.mul_div]

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

/-- The corner bounds allow equality in either slope check. The only
restriction below the upper corner is positivity of the denominator. -/
theorem reserve_lower {h γ κ θ A c d C D : R}
    (hk : 0 ≤ κ) (hc : 0 < 1+c) (hcC : c ≤ C) (hdD : d ≤ D)
    (slopeC : κ*(1 - θ - (1-D)^2/(1+C)^2) ≤ h*(γ-h))
    (slopeD : κ*(2*(C+D)/(1+C)-1) ≤ γ-h) :
    reserve h γ κ θ A C D ≤ reserve h γ κ θ A c d := by
  have hC : 0 < 1+C := Std.lt_of_lt_of_le hc (OrderedAdd.add_le_right 1 hcC)
  have neC := Ne.symm (Std.ne_of_lt hC)
  rw [← OrderedAdd.sub_nonneg_iff, difference h γ κ θ A c d C D (Ne.symm (Std.ne_of_lt hc)) neC]
  rw [corner_slope _ _ _ _ _ _ neC, corner_slope_d]
  have hpart := OrderedRing.mul_nonneg (OrderedAdd.sub_nonneg_iff.mpr hcC)
    (OrderedAdd.sub_nonneg_iff.mpr slopeC)
  have hpart' := OrderedRing.mul_nonneg (OrderedAdd.sub_nonneg_iff.mpr hdD)
    (OrderedAdd.sub_nonneg_iff.mpr slopeD)
  have sqterm : 0 ≤ ((c+d) - (1+c)*((C+D)/(1+C)))^2/(1+c) := by
    rw [Field.div_eq_mul_inv]
    exact OrderedRing.mul_nonneg OrderedRing.sq_nonneg
      (Field.IsOrdered.inv_nonneg_iff.mpr (Std.le_of_lt hc))
  have result := OrderedAdd.add_le_add (OrderedAdd.add_le_add hpart hpart') (OrderedRing.mul_nonneg hk sqterm)
  rw [Semiring.add_zero, Semiring.add_zero] at result
  exact result

theorem room_lower {h c d C D : R} (hh : 0 ≤ h) (hcC : c ≤ C) (hdD : d ≤ D) :
    room h C D ≤ room h c d := by
  have h' := OrderedRing.mul_le_mul_of_nonneg_left
    (OrderedAdd.add_le_right 1 hcC) hh
  unfold room
  grind

theorem compensation {h κ η c d C D : R}
    (hh : 0 ≤ h) (hκ : κ ≤ 1) (hη : 0 ≤ η) (hcC : c ≤ C) (hdD : d ≤ D)
    (hcorner : (1-κ)*(1+C) ≤ η * room h C D) :
    (1-κ)*(1+c) ≤ η * room h c d := by
  exact Std.le_trans (OrderedRing.mul_le_mul_of_nonneg_left
    (OrderedAdd.add_le_right 1 hcC) (OrderedAdd.sub_nonneg_iff.mpr hκ))
    (Std.le_trans hcorner (OrderedRing.mul_le_mul_of_nonneg_left
      (room_lower hh hcC hdD) hη))

/-- The upper bound on the mixed term and a lower bound on the high
diagonal give a lower bound on the actual two-by-two determinant. -/
theorem determinant_lower {h γ κ θ A c d η u w : R}
    (hk : 0 ≤ κ) (hc : 0 < 1+c) (he : 0 ≤ room h c d)
    (hr : (1-κ)*(1+c) ≤ η * room h c d)
    (hcross : u^2 ≤ loss θ A c d)
    (hhigh : η * u^2 ≤ (1+c)*(w-(γ-h))) :
    reserve h γ κ θ A c d ≤ room h c d * w - u^2 := by
  have t₁ := OrderedRing.mul_le_mul_of_nonneg_left hhigh he
  have t₂ := OrderedRing.mul_le_mul_of_nonneg_right hr (OrderedRing.sq_nonneg (a := u))
  have t₃ := OrderedRing.mul_le_mul_of_nonneg_left hcross
    (OrderedRing.mul_nonneg (Std.le_of_lt hc) hk)
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_left hc).mp
  unfold reserve
  grind

theorem positive_form {e w u x y : R} (he : 0 < e) (hdet : 0 < e*w-u^2)
    (hxy : x ≠ 0 ∨ y ≠ 0) :
    0 < e*x^2 - 2*u*x*y + w*y^2 := by
  by_cases hy : y = 0
  · have hx := hxy.resolve_right (fun h => h hy)
    have hp := OrderedRing.mul_pos he (OrderedRing.sq_pos hx)
    rw [hy]
    grind
  · have hfst := OrderedRing.sq_nonneg (a := e*x-u*y)
    have hsnd := OrderedRing.mul_pos hdet (OrderedRing.sq_pos hy)
    apply (Field.IsOrdered.mul_lt_mul_iff_of_pos_left he).mp
    grind

/-- The parameter η here is the coefficient of the gain from projection,
unrelated to the weights used earlier in the heat-bath manuscript.
It is zero in the first test and 1/a in the second test. -/
structure Corner (h γ κ θ A η C D : R) : Prop where
  level : 0 ≤ h
  discount : 0 ≤ κ
  cap : κ ≤ 1
  boost : 0 ≤ η
  compatible : (1-κ)*(1+C) ≤ η*room h C D
  low : 0 < room h C D
  slopeC : κ*(1 - θ - (1-D)^2/(1+C)^2) ≤ h*(γ-h)
  slopeD : κ*(2*(C+D)/(1+C)-1) ≤ γ-h
  strict : 0 < reserve h γ κ θ A C D

/-- Strict positivity on each nonzero pair of coordinates. The signed
off-diagonal entry is -u, and w is the high diagonal after subtraction. -/
theorem schur {h γ κ θ A η C D c d u w : R}
    (cert : Corner h γ κ θ A η C D)
    (hc : 0 < 1+c) (hcC : c ≤ C) (hdD : d ≤ D)
    (hcross : u^2 ≤ loss θ A c d)
    (hhigh : η * u^2 ≤ (1+c)*(w-(γ-h))) :
    ∀ x y : R, x ≠ 0 ∨ y ≠ 0 → 0 < room h c d*x^2 - 2*u*x*y + w*y^2 := by
  have he := Std.lt_of_lt_of_le cert.low (room_lower cert.level hcC hdD)
  have hr := compensation cert.level cert.cap cert.boost hcC hdD cert.compatible
  have hdet := determinant_lower cert.discount hc (Std.le_of_lt he) hr hcross hhigh
  have hres := reserve_lower (A := A) cert.discount hc hcC hdD cert.slopeC cert.slopeD
  have pos := Std.lt_of_lt_of_le cert.strict (Std.le_trans hres hdet)
  intro x y hxy
  exact positive_form he pos hxy

/-- The scalar cubic approximation after clearing the factor of four. -/
theorem cubic {x p : R} (hx : 0 ≤ x) (hp : x ≤ p) :
    -(p^3) ≤ 4*x^3-3*p^2*x ∧ 4*x^3-3*p^2*x ≤ p^3 := by
  have h₁ := OrderedRing.mul_nonneg (OrderedAdd.sub_nonneg_iff.mpr hp)
    (OrderedRing.sq_nonneg (a := p+2*x))
  have hadd : 0 ≤ p+x := by grind
  have h₂ := OrderedRing.mul_nonneg hadd (OrderedRing.sq_nonneg (a := p-2*x))
  grind

/-- Retaining the component along the chosen low vector yields a
positive correction to the lower bound on the high diagonal. -/
theorem complement {a S u c h : R} (ha : 0 < a) (hc : 0 < 1 + c)
    (hp : S^2 + u^2/(1+c) ≤ a*S) :
    (1/a) * u^2 ≤ (1+c)*((4-S-h)-((4-a)-h)) := by
  have hsq := OrderedRing.sq_nonneg (a := a-S)
  have h₁ : u^2/(1+c) ≤ a * (a-S) := by grind
  have h₂ := OrderedRing.mul_le_mul_of_nonneg_right h₁ (Std.le_of_lt hc)
  rw [Field.div_mul_cancel (Ne.symm (Std.ne_of_lt hc))] at h₂
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_right ha).mp
  rw [CommSemiring.mul_comm (1/a), Semiring.mul_assoc (u^2), Field.div_mul_cancel (Ne.symm (Std.ne_of_lt ha))]
  grind

def tilt (p : R) : R := 3*p^2/4

def constantTerm (p s : R) : R := 3*(1-tilt p)*s^2 + 3*p^3/4

/-- Rationally checkable hypotheses in the first test. The square roots
are handled by checking positive upper bounds and the quadratic itself. -/
structure Basic (b q r s t h p w γ : R) : Prop where
  ranges : 0 < b ∧ 0 ≤ q ∧ 0 ≤ r ∧ 0 ≤ s ∧ 0 ≤ t ∧ 0 < p ∧ p < 1
  small : 3*r < 1 ∧ t < 1 ∧ h < γ ∧ 5 < 6*h
  boundP : b^2 ≤ 12*p^2
  boundW : 0 ≤ w ∧ s^2 + p^2 + q^2 ≤ w^2
  rootSide : 1+3*p ≤ 2*(4-γ)
  boundGamma : (1+3*p)*(4-γ) + 2*(1-p)*(1+4*q+w) ≤ (4-γ)^2
  corner : Corner h γ 1 (tilt p) (constantTerm p s) 0 (3*r) (t^2)

theorem root_bound {S v z M : R}
    (hS : S^2 ≤ z*S+M) (hv : z*v+M ≤ v^2) (hz : z ≤ 2*v) :
    S ≤ v := by
  by_cases h : S ≤ v
  · exact h
  · have left : 0 < S-v := by grind
    have right : 0 < S+v-z := by grind
    have hp := OrderedRing.mul_pos left right
    grind

/-- Apply the first test starting from the high-block quadratic bound. -/
theorem basic_form {b q r s t h p w γ c d u S : R}
    (test : Basic b q r s t h p w γ)
    (hc : -(3*r) ≤ c) (hcC : c ≤ 3*r) (hdD : d ≤ t^2)
    (hcross : u^2 ≤ loss (tilt p) (constantTerm p s) c d)
    (hS : S^2 ≤ (1+3*p)*S + 2*(1-p)*(1+4*q+w)) :
    ∀ x y : R, x ≠ 0 ∨ y ≠ 0 → 0 < room h c d*x^2 - 2*u*x*y + (4-S-h)*y^2 := by
  have hsmall := test.small.left
  have hc' : 0 < 1+c := by grind
  have hw := root_bound hS test.boundGamma test.rootSide
  have hu : 0 ≤ 4-S-h-(γ-h) := by grind
  apply schur test.corner hc' hcC hdD hcross
  rw [Semiring.zero_mul]
  exact OrderedRing.mul_nonneg (Std.le_of_lt hc') hu

/-- The prescribed value of κ saturates the corner compatibility test. -/
theorem projected_compatibility {a h C D : R} (hC : 0 < 1+C) :
    (1-(1-room h C D/(a*(1+C))))*(1+C) = (1/a)*room h C D := by
  rw [Field.div_eq_mul_inv, Field.inv_mul, Field.div_eq_mul_inv]
  have := Field.mul_inv_cancel (Ne.symm (Std.ne_of_lt hC))
  grind

/-- Apply the second test starting from the projected high-block bound. -/
theorem projected_form {a h κ θ A C D c d u S : R}
    (test : Corner h (4-a) κ θ A (1/a) C D)
    (ha : 0 < a) (hc : 0 < 1+c) (hcC : c ≤ C) (hdD : d ≤ D)
    (hcross : u^2 ≤ loss θ A c d)
    (hS : S^2 + u^2/(1+c) ≤ a*S) :
    ∀ x y : R, x ≠ 0 ∨ y ≠ 0 → 0 < room h c d*x^2 - 2*u*x*y + (4-S-h)*y^2 :=
  schur test hc hcC hdD hcross (complement ha hc hS)

/-- The first six columns use units of 10⁻⁵. The final three use 10⁻¹².
The extra columns p,w,γ are rational witnesses, checked below. -/
def RowUnits (b q r s t h p w γ : Rat) : Prop :=
  Basic (b/100000) (q/100000) (r/100000) (s/100000) (t/100000) (h/100000)
    (p/(10 : Rat)^12) (w/(10 : Rat)^12) (γ/(10 : Rat)^12)

/-- Inputs q,r,s,t are taken from the table, conditional on their
analytic estimates. The arithmetic assertions in Basic are proved here. -/
theorem nineRows :
    RowUnits 10000  500  110  500  2600 99500  28867513460  29720924168 1928951220333 ∧
    RowUnits 20000 1300  310 1300  5100 98400  57735026919  60591528561 1851086801078 ∧
    RowUnits 30000 2700  910 2700  7600 95800  86602540379  94646711513 1759578349479 ∧
    RowUnits 40000 4500 1710 4500 10200 92200 115470053838 131845869611 1661280285984 ∧
    RowUnits 45000 5400 2210 5400 11600 90000 129903810568 150688420259 1613658180430 ∧
    RowUnits 50000 6400 2810 6400 13000 87500 144337567298 170368228651 1564668245511 ∧
    RowUnits 55000 7500 3510 7500 14900 84500 158771324028 190940653958 1514467896644 ∧
    RowUnits 56000 7700 3610 7750 15250 83950 161658075374 195111720134 1504934712411 ∧
    RowUnits 57000 7860 3735 7940 15580 83425 164544826720 198890220978 1496393564353 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    constructor
    case corner => constructor <;> decide +kernel
    all_goals decide +kernel

/-- Strict reserve above the displayed rounded lower bound at b = 0.57. -/
theorem lastMargin :
    let p : Rat := 164544826720 / (10 : Rat)^12
    let s : Rat := 7940 / 100000
    743/10000000 < reserve (83425/100000) (1496393564353/(10 : Rat)^12) 1
      (tilt p) (constantTerm p s) (3*(3735/100000)) (((15580 : Rat)/100000)^2) := by
  decide +kernel

#print axioms difference
#print axioms reserve_lower
#print axioms schur
#print axioms cubic
#print axioms basic_form
#print axioms projected_form
#print axioms projected_compatibility
#print axioms nineRows
#print axioms lastMargin

end Heatbath
