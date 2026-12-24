# Finite checks of the leading Coulomb estimates

The [article](../../notes/leading.tex) combines weighted path counts,
Gaussian precision allocation and conditional rotations. The checks
below use the Python 3.10+ standard library. Run them from the repository
root with assertions enabled.

```sh
python -B -X utf8 checks/leading/check_currents.py
python -B -X utf8 checks/leading/check_information.py
python -B -X utf8 checks/leading/check_cuts.py
```

## Currents

The first script checks the three coordinate averages of a divergence
residual, summation by parts for the repaired flow, directed cycle
removal and decomposition into simple paths in small boxes. It also
pairs two copies conditional on a common terminal and checks both
marginals. The potentials are finite test functions. Estimates for
the infinite Green kernel require separate analysis.

The script tests the integer sum underlying the energy of a uniform
line of terminal points. A negative control keeps a failed alternative
construction. At $K=8$, an ordered return through an intermediate
square concentrates too much current on the last run for the tested
bound. The construction in the article sends the corrected flow
directly to a line of terminals. Six small periodic Fourier sums
check the normalization $E_1=(1-L^{-3})/6$ with the zero mode omitted.

## Derivatives and scores

The second script checks an explicit normal derivative correction
for circle characters and the two tensor actions of the Pauli
generators in the normalized metric. A matrix of two scores on four
points tests the projection inequality, including the role of the
off-diagonal entry. It also compares the exact second variation
of a plaquette under two endpoint rotations with a centered finite
difference in unit quaternions. The latter and the periodic Fourier
sums use floating point with explicit tolerances.

## Diagonal cuts

The third script checks the two support wedges and the ordered
products in the reflection calculation with extra time links.
The cases include zero extension and extension larger than the
separation. It checks the exponent margins and the elementary
bounds for continuing a rectangle beyond the stated length scale.

The three scripts test selected finite computations. They do not
supply the reflection or transfer hypotheses of the article and
do not certify its asymptotic conclusions.
