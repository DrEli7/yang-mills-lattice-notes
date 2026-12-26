# Two-cut estimates in Lean

[TwoCuts.lean](TwoCuts.lean) uses only Lean's `Init` library. It checks finite scalar arguments from Section 3 and Corollary 3.1 of [the two-cut note](../../notes/cuts.tex).

```sh
lean -DwarningAsError=true checks/lean/TwoCuts.lean
```

## What is proved

A term has a nonnegative initial weight $w$ and a nonnegative ratio $q$. Its weights at the three delays are $w,wq,wq^2$. Center and pair probabilities may be absorbed into the initial weights. The ratio can exceed one. Repeated terms in a list are counted separately.

* `centered` sums the squares $w(q-c)^2$. Induction using that estimate gives `interpolation`, the bound $(\sum wq)^2\le(\sum w)(\sum wq^2)$.
* `projected` assumes that the total initial weight of the low rectangle is bounded by $u v g$, and its twice-delayed weight by $C$. Here $u,v$ can bound two different ranks, and $g$ represents a Gram operator bound times the probability per center configuration. If $uvgC\le e_1^2$ and $e_1\ge0$, the delayed weight is at most $e_1$.
* `discard_bound` charges at most one threshold per retained outer index whose probability falls below the threshold. The function `allowance` adds that threshold once for every retained index.
* `combined` adds the projected estimate, the outer error and the damped remainder. For the outer error one supplies the square bound from a folded trace. If the omitted mass plus the allowance, times the folded moment, is at most $e_2^2$, the contribution is at most $e_2$ for $e_2\ge0$. For the remaining pairs one supplies an upper bound $q_*$ for each ratio and an upper bound $C_0$ for their initial mass. The result is at most $q_* C_0+e_1+e_2$.
* `increasing` and `mixed` give exact rational lists. The first attains equality while its delayed weight increases fourfold. The second gives a strict inequality.

## Proof boundary

The rank estimate, folded bound and ratio comparison are explicit hypotheses. The file does not construct the transfer operator or the partition of index pairs. It does not formalize spatial reflection, the complex shift argument, infinite sums, reconstruction, or any of the required estimates along a Yang–Mills trajectory. The source prints the axioms used by the main declarations.
