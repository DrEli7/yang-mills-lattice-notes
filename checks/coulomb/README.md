# Finite checks for Coulomb energy and Wilson rectangles

The [research draft](../../notes/coulomb.tex) studies external sources in
lattice units. Independent review is pending. Run the four scripts from
the repository root with assertions enabled. The trial calculation uses
NumPy from [requirements.txt](../../requirements.txt). The other scripts use
the Python standard library.

~~~sh
python -B -X utf8 checks/coulomb/check_paths.py
python -B -X utf8 checks/coulomb/check_witnesses.py
python -B -X utf8 checks/coulomb/check_trial.py
python -B -X utf8 checks/coulomb/check_secants.py
~~~

## Paths and witness counts

The path script checks 44,508 single-edge reductions and rounds 86,733
lengths to at most four regular or optional segments. It enumerates
30,752 draws for the extensions from the square, computing edge counts
with integer weights. For the example $N=2$, $K=64$, the squared sum for
the radial return after averaging over heights is approximately 0.0442362.
Returning in coordinate order gives 0.3702148. The script also enumerates
16,627 pairs of connectors at a common height and checks both marginal
counts. The simple initial paths in these pairs deliberately allow overlap
with the extension to distinguish expected counts from probabilities of
use. The [earlier current checks](../leading/README.md) cover cycle
removal and simple path decomposition.

The witness script builds spatial and time plaquettes at three consecutive
times, including the two outer boundary faces for each spatial direction.
It checks all 100,962 cells against their transfer walls and verifies
distinctness of the matching unoriented links in each group. It exercises
485 pigeonhole and rounding cases. A two-point law distinguishes
simultaneously large conditional means from simultaneous threshold
crossings in the underlying sample. The entropy comparison uses floating
point logarithms.

## Endpoint currents, Gaussian factors and restoration

The trial script first uses a periodic Fourier model of side $16N+1$,
omitting the zero mode, for $N=1,2,3,4$. It checks the energy of the
square distribution by summing squared differences, cuts off the
point-minus-square potential and repairs its divergence along three
axes. The resulting currents have zero seam flux to numerical precision.
Before cycle removal, the values of $N$ times the energy at $z\ge N$
are approximately 0.172941, 0.130259, 0.114719 and 0.106486. The
infinite-lattice argument in the draft uses decay and Plancherel.

The script then allocates rational precisions on a seven-vertex graph
with shared inputs. It checks that redistribution leaves the extra raw
reserve and both requested roots intact. On four finite Gaussian laws it
expands 108 polynomials in real coordinates through degree ten. The test
uses a circle probe with zero normal derivative, a repeated raw link,
a reversed traversal and two roots. Raw and root variables remain
separate formal arguments even when evaluated on the same link. Keeping
full precision everywhere while adding the same root factors gives a
negative principal minor in the example.

An exact two-sign calculation controls the second and 48th moments by
the integral error between probability densities. Taking the corresponding
root before adding the error can fail. The script checks 1,600 pairs of
matrices for variance, product loss, clipping, covariance and the Lipschitz
bound. Dropping the dimension from the restoration threshold fails on
a five-dimensional example. The Gaussian matrices, Taylor coefficients
and singular value calculations use floating point with explicit tolerances.

## Secants and powers

The last script checks the exponents as rational numbers, including the
second path-length moment and the 24th power used to restore the trial.
It tests 228 pairs of extrapolations with extremal endpoint errors and
1,104 evaluations of separately concave functions. The examples allow
the shorter side to exceed the first midpoint $B/2$. A pure area residual
shows why these concavity estimates alone permit growth proportional
to $r/B$ beyond $B$.

The scripts test finite identities and bounds. The infinite-lattice
Green estimates, state properties, approximation by Gaussian kernels at
every scale and limiting potential require the analytic arguments in the
draft and its references. These checks give no vacuum mass-gap estimate.
