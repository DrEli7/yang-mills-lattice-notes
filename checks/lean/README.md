# Lean checks

See [the four-axis doubling argument](DOUBLING.md) for the finite purity recursion.

## Four-link Schur estimate

[Schur.lean](Schur.lean) formalizes the scalar argument in [the heat-bath paper](../../notes/heatbath.tex), under the displayed hypotheses on the two blocks and their interaction.

## Reproduce

Run from the repository root with Lean 4.34.1.

```sh
lean -DwarningAsError=true checks/lean/Schur.lean
```

The file imports only `Init`. It needs no Lake project or Mathlib checkout. The nine `#print axioms` reports should each list only `propext`, `Classical.choice`, and `Quot.sound`. The rational tests use `decide +kernel`.

## What the proof covers

* `cubic` proves the two scalar inequalities for the cubic approximation on $0\le x\le p$, with the denominator four cleared.
* `difference` expresses the change in the determinant bound $B$ from the upper corner $(C,D)$ as two linear terms and a square. With $r=(C+D)/(1+C)$ the square term is $\kappa(c+d-(1+c)r)^2/(1+c)$. Thus `reserve_lower` needs only $-1<c\le C$, $d\le D$, $\kappa\ge0$ and the two slope inequalities at the corner.
* `schur` proves strict positivity of the resulting quadratic form on every nonzero coordinate pair. `basic_form` uses the first high-block estimate. `projected_form` uses the stronger estimate $S^2+u^2/(1+c)\le a S$. Here $u$ denotes the signed mixed term. The local parameter $\eta$ in `Corner` equals zero or $1/a$, independently of the weight parameter used for harmonic estimates in the paper.
* The general results hold over linearly ordered fields. `nineRows` instantiates the **rational arithmetic** in `Basic` for the nine rows through $b=0.57$ in [certify_face.py](../heatbath/certify_face.py). Each row gives $b,q,r,s,t,h$ in units of $10^{-5}$ and the outward witnesses $p,w,\gamma$ in units of $10^{-12}$. The witnesses satisfy the squared bounds and the correct branch of the quadratic. `lastMargin` checks $B(C,D)>0.0000743$ for the last row.

## Limits

The analytic estimates for $q,r,s,t$, the Hilbert space reductions, the interval subdivisions, the numerical extensions beyond $0.57$, and the passage to the physical transfer spectrum remain outside this Lean file. No continuum statement follows from the arithmetic checks alone.
