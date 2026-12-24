# Weak-coupling spectral tests

Run in this directory with NumPy and SymPy installed.

```sh
python -B -X utf8 identities.py
python -B -X utf8 scaling.py
```

[The manuscript](../../notes/weak.tex) uses a smeared square based at one vertex. The two programs check different ingredients.

* `identities.py` constructs the relative coboundary matrices on small four-dimensional cubes and checks the Hodge inverse over the rationals. It compares the flat determinant formula with 512 complex matrix calculations, checks the angular constants and an exact noncommuting SU(2) plaquette polynomial, and evaluates the loop current by walking the four sides.
* `scaling.py` tests the transverse trapezoidal weights, including the failure of uniform endpoint weights. It computes the rational part of the iterated small-energy limit. A separate numerical check compares the continuum and lattice **free** Green integrals on the same rescaled cube of momenta, with a smooth product bump supported in $[9/8,15/8]^3$. The cube is $[-20,20]^3$ and the sample times are 0, 1, 2.

The numerical regression tolerances apply to these examples. They do not bound the error outside the cube. Neither program verifies the chart, nonlinear mean estimates, uniform convergence or the effect of taking the continuum limit.
