# Lean check of the four-axis doubling estimate

[Doubling.lean](Doubling.lean) proves the finite moment inequality, its application to four compatible transfer spectra and a bound on the excited trace along a dyadic sequence. The hypotheses include smallness at the first scale.

## Reproduce

Run from the repository root with Lean 4.34.1.

```sh
lean -DwarningAsError=true checks/lean/Doubling.lean
```

The only import is `Init`. No Lake project or Mathlib installation is needed. Each of the thirteen `#print axioms` reports should list only `propext`, `Classical.choice` and `Quot.sound`. The general theorems work over linearly ordered fields. The rational endpoint test uses `decide +kernel`.

## Finite moment bound

For a finite list of nonnegative entries $r_i$, including multiplicities, define

$$
S_p=\sum_i r_i^p,\qquad A_p=\sum_{i<j}(r_i r_j)^p .
$$

`sq_sum` gives $S_p^2=S_{2p}+2A_p$. `pair_bound` proves $A_2\le A_1^2$ by induction on the list. The resulting inequality in `moment_bound` is

$$
2S_2^2\le 2S_4+(S_1^2-S_2)^2 .
$$

`two_entries` proves equality for a list of length two. Suppose $S_2,S_4>0$ and write $u=S_1^2/S_2$, $v=S_2^2/S_4$. The theorem `ratio_bound` gives $u,v\ge1$ and, if $u\le2$,

$$
v\le F(u),\qquad F(u)=\frac{2}{2-(u-1)^2}.
$$

## Four directions

At time $t$, take four rows indexed by $j=0,1,2,3$. The spatial sides are $j$ copies of $4t$ and $3-j$ copies of $2t$. Each row contains a finite list whose first, second and fourth power sums represent the three partition functions at times $t,2t,4t$ with these same spatial sides. The entries are unnormalized so that different rows give compatible partition functions.

Write $N_j$ for the first sum, $D_j$ for the second and $D_{j+1}$ for the fourth. `Row.Match` requires equality where the latter two labels of successive rows coincide. It also requires that $N_j$ and $N_{j+1}$ are the first and second power sums of a nonnegative transverse list. Hence $N_{j+1}\le N_j^2$. Setting $X_j=N_j^2/D_j$ and $Y_j=D_j^2/D_{j+1}$ gives

$$
X_{j+1}\le X_j^2Y_j,\qquad Y_j\le F(X_j)\quad\text{when }X_j\le2 .
$$

`Row.double_cube` proves $Y_3-1\le41(X_0-1)^2$ when $50(X_0-1)\le1$. Here $X_0$ is the original ratio and $Y_3$ the ratio with all lengths doubled.

## Scalar estimate and a sharpness check

The structure `FourAxes` also lets the argument start directly from $1\le X_0\le u$, $50(u-1)\le1$, $X_j\ge1$ and the three upper bounds $X_{j+1}\le X_j^2F(X_j)$ followed by $v\le F(X_3)$. Each upper bound is required only when its input is at most two. The proof checks these cutoffs in sequence.

With $\tau=(u-1)/200$ and $M=10000$, an excess $0\le d=X_j-1\le k\tau$ leads to

$$
X_{j+1}-1\le\frac{4d+3d^2}{2-d^2}\le k'\tau,
\qquad
4kM^2+3k^2 M\le k'(2M^2-k^2).
$$

`grow` verifies this implication. The successive choices of $k$ are $200,407,840,1793$. For the last axis the numerator is just $d^2$. The theorem `four_axes` concludes $v-1\le41(u-1)^2$. The weaker coefficient $42$ follows in `four_axes_42`.

At $u=51/50$, choosing equality in all four upper bounds gives $(v-1)/(u-1)^2>40.5499$. The exact rational witness in `endpoint` rules out the integer $40$ for this scalar argument. Whether all the bounds can be saturated by one physical system is a separate question.

## Iteration and scope

`iterate` propagates $50(u_n-1)\le1$ and proves

$$
41(u_n-1)\le[41(u_0-1)]^{2^n}.
$$

`Row.chain` uses $u_n=X_0$ of stage $n$ and identifies $Y_3$ with the next stage's $X_0$. If $m$ is the leading entry in that stage's first row, `Row.excited` bounds the sum of the remaining entries by $m(u_n-1)$. The combined estimate is `Row.chain_excited`.

The file does not construct a Wilson transfer operator or establish that its partition functions satisfy the hypotheses. Passing from finite sums to trace-class operators requires a separate limiting argument. The small initial ratio, its uniformity along any ultraviolet trajectory and the passage to a continuum mass gap all remain outside this formalization.
