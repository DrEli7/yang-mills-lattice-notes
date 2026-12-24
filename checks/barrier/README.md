# Checks for the stretched exponential lower bound

The [English article](../../notes/barrier.tex) studies a directional test
for the Wilson transfer spectrum. Its inputs include the [planar path
construction](../../notes/fan.tex) and the [Gaussian factor estimates](../../notes/packet.tex).
The examples below use only the Python standard library. Run them from
the repository root with Python 3.10 or later.

```sh
python -B -X utf8 checks/barrier/check_geometry.py
python -B -X utf8 checks/barrier/check_moments.py
```

Both scripts reject optimized Python mode. They use assertions and
fixed examples or fixed random seeds. These computations test
individual formulas and combinatorial steps. They do not prove the
uniform estimates for all volumes or any continuum statement.

## Ordered paths, averages and purity

`check_geometry.py` labels every edge by its endpoints and its
transverse side. It performs free reduction of the ordered words, with
adjacent inverses canceled only when the side agrees. A single cell
move is compared with the loop made of reflected halves, up to cyclic
permutation and reversal. The other loop compares two transports on
opposite sides of a single edge. The cases include four choices of
mesh and displacement and every four-column height list in
$\{1,2,3,4\}^4$. Each column here consists of a pair of horizontal
segments. These are test grids for the deformation argument. The
actual height law is checked separately under [fan](../fan/).

The orientation counterexample assigns two different noncommuting
permutations to the two versions of a shared vertical edge. Each
individual cell has identity holonomy with its prescribed inward
edges. The path across both cells disagrees with the baseline.
The additional comparison of opposite sides detects the failure.

The same script checks finite-window estimates against separable
transfer correlations. For nonnegative $q\le1$ and integer period
$N$, the one-direction sequence is
$(q^i+q^{N-i})/(1+q^N)$. The weighted one-step bound uses a row sum
in the transverse direction. It also checks the telescoping identity
for dyadic averages and the estimate for the average of the squared
increments up to a given distance. The purity check uses decreasing
lists of rational weights. The projection check sums fourth roots of
unity for all triples of characters of the cyclic group of order
four, including projection by the full center as a case with no
remaining nontrivial charge.

| Quantity | Cases |
| --- | ---: |
| Ordered paths | 1,024 |
| One-cell changes | 10,240 |
| Comparison with reflected cell halves | 64 |
| Opposite sides of one vertical edge | 64 |
| Windows and nontrivial dyadic comparisons | 384 and 348 |
| Lower bounds on inverse purity | 3,843 |
| Center projections | 192 |

## Conditional moments and derivative energies

`check_moments.py` uses exact rational probabilities and vectors.
The two halves are independent after conditioning on wall data.
The script checks the variance identity for their inner product,
the monotone ratio inequality for the moment cutoff and the bound
after mixing two wall configurations with additional bad half
states. Separate tests cover a nonnegative weight depending on
one half, including zero values. An antipodal deterministic pair
shows why independence cannot simply be discarded.

The derivative examples use a word with a repeated argument.
The script constructs its composite polynomial by direct
multiplication and by Taylor expansion at the test point,
then compares weighted derivative energies. The activation
test uses small integer degrees and integrates the polynomial
derivative exactly. The exponent comparisons include the general
Gaussian bound through $a=1/32768$ and the smaller operations in
the companion corollary through $a=1/1024$.

| Quantity | Cases |
| --- | ---: |
| Low and high conditional means | 18 and 12 |
| Weighted reflection inequalities | 60 |
| Moment ratio tests | 270 |
| Power inequalities for derivatives | 204 |
| Taylor coefficient inequalities | 240 |
| Repeated-variable words | 36 |
| Activation losses | 750 |
