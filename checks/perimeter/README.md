# Checking the perimeter estimate

The [research draft](../../notes/perimeter.tex) studies periodic Wilson rectangles in four dimensions. The three scripts below test parts of the argument on finite examples. None can establish a bound uniform in the side lengths, a claim about string tension at infinite volume or a continuum mass gap.

Run these commands from the repository root. The tested environment uses Python 3.13 and NumPy 2.3.5. The scripts use no network access or external data. A failed comparison raises an exception.

```sh
python -B -X utf8 checks/perimeter/check_transfer.py
python -B -X utf8 checks/perimeter/check_paths.py
python -B -X utf8 checks/perimeter/check_insertions.py
```

To rebuild the article independently, run `python -B -X utf8 build.py perimeter` with the repository's TeX dependencies installed.

## Transfer, Gaussian differentiation and conditional rotations

[check_transfer.py](check_transfer.py) tests Sections 2, 3, 5 and 8.

* The finite layer has two parallel links taking values in the fifth roots of unity. Its vertex action is a simultaneous shift. For periods four and five, direct integration of the relative time link, axial fixing with a single seam and the two spectral sums must agree to within `3e-12`. The eigensystems are computed on the invariant and charged orbit subspaces. Each lifted basis must reconstruct the full transfer matrix. The code checks positivity, log convexity, the one-step factor of two and the quadratic form comparison. Omitting the seam projection must change the adjacent-layer law in total absolute difference by more than `1e-5`. The finite group only models the operator identities.
* A mixed polynomial of degree four in two real coordinates tests the Gaussian calculation. The derivative sum uses the exact finite joint law. The squared difference of the operator and its Gaussian adjoint is evaluated separately by 34-point Gauss–Hermite quadrature in each active frequency. The resulting identity must agree within `3e-11`. Reversing the contraction sign in the adjoint recurrence must give a discrepancy above `1e-3`.
* The conditional rotation test uses two continuous U(1) spins with a fixed boundary, nonzero offsets and a 96 by 96 angular quadrature. It checks the score mean, the score covariance against the averaged Hessian, the orientation of the insertion derivative and both one-pole and dipole contraction bounds.
* A three-state spectator link adds an untouched vertex action. In strips of lengths two and three, projecting just that action must preserve the tilted trace. Both traces obey the bound with the complement ratio. Projecting the touched action at every step must change the trace by more than `1e-4`.
* A three-level spectral model makes the trial state overlap only partly with the straight probe. The edge difference is 0.3 and the trial cost is 0.021. Dividing by the squared overlap gives an upper bound of 0.336. Dropping the overlap denominator would fail on this input.

## Signed currents and periodic geometry

[check_paths.py](check_paths.py) tests Sections 4 and 7 with integer arithmetic and seed `20261224`. The averaging identities are cleared of denominators before comparison.

* Twelve projections cover three orientations at four scales, including grids in which some spacings have already doubled. The code expands both sides to signed unit-edge currents. Reversing the rectangle sign would change a nonzero current in every sample.
* On 18 independent projection histories of nine steps, block face sums computed from the initial fine current are checked against successive pushforwards. A residual circulation is rebuilt from rooted loops both before and after expanding the last grid. The return must reverse the very same root path. Choosing a new ordered route back leaves a spurious circulation in the control examples.
* Exhaustive enumeration of 4,096 two-scale choices checks the grid offset conditional on the position in a block, the probability that a fine edge lies in the grid and the connector divergence. For displacement `(3,-2,4)`, the squared norm of the mean signed current is about 0.70416, while that of the mean unsigned load is about 0.96099. Only the latter controls errors before cancellation.
* Each of the six ascent kernels must coincide with its translated copy. Convolution with the absolute values of signed masses on cubes of side 4 and 8 tests the sum, supremum and squared norm bounds for the destination correction.
* Two rectangles cross the chosen coordinate seam but fit in injective lifted boxes. After trimming the corners no plaquette may meet two distinct sets of variable links. Restoring the corner steps must produce mixed incidences.

## Tangent cost and repeated visits

[check_insertions.py](check_insertions.py) tests Sections 2–6 with SU(2) matrices and seed `20261224`. It imports the directed path helpers from [check_paths.py](check_paths.py).

* A cubic extension obtained from the quaternionic span has derivative equal to the orthogonal tangent projection. Its squared first derivative has cost 3. The identity on the entire real ambient space has cost 8. The test also checks the second variation of a moving plaquette with noncommuting endpoint velocities. The finite difference tolerance is `2e-7`, and changing the bracket sign must cause a discrepancy above 0.1.
* A family of 16 signed paths includes repeated loops, backward steps, signed destination masses and different axial offsets giving the same translated line. A nonconstant random frame tests both endpoint gauge derivatives, their exact cross term and the completed square. Changing the sign of the final generator must alter the pairing by more than 0.1.
* The summed reference insertion energy at each end must also agree with a separate signed pair evaluation within `5e-12`. The analytic error from replacing the original insertions by reference insertions still needs the local path estimates in the draft.
* Exact first and second product derivatives are compared with central differences along simultaneous group rotations, with tolerances `2e-7` and `3e-6`. The absolute pair overlap computed with visit multiplicities equals the squared norm of the unsigned load. It is 318 for this example. Counting only distinct common edges gives 259.

The tolerances above are numerical regression checks for these inputs. They supply no interval enclosures for the analytic estimates.
