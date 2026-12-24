# Finite tests for center phases and local observations

Run these commands from the repository root with the dependencies from [requirements.txt](../../requirements.txt).

```sh
python -B -X utf8 checks/averages/check_threshold.py
python -B -X utf8 checks/averages/check_sector.py
python -B -X utf8 checks/averages/check_local.py
python -B -X utf8 checks/averages/check_orbits.py
```

- `check_threshold.py` compares 4,480 exact Taylor coefficients obtained by expanding binomial probabilities and by taking forward differences of the Bernstein coefficients. It also tests binomial tails, the shifted product estimate with shared inputs, and Gaussian exponential moments for positive semidefinite cofactors. Omitting the shared-input factor or allowing an indefinite cofactor gives a detectable failure.
- `check_sector.py` uses finite reversible Markov chains with cubic groups of orders 8 and 27. It checks the nearest-root assignment, correlation comparison, low eigenvalue count and radial splitting on vectors of very different sizes. A separate tensor-product model checks compression of a non-self-adjoint local operator onto a slightly perturbed band and detects a support violation. Other examples use a reversed phase, a rapidly mixing label and a discontinuous radial cutoff.
- `check_local.py` uses exact finite conditional laws to test prediction from a single half, including equality cases. It tests the Gaussian factor for the opposite wall of an odd period, the translation polynomial and the positive-energy momentum window. A spatial Poisson-density example checks the folded moments and filtering of atoms at zero and half a reciprocal period. This test addresses one spatial momentum only. It also checks asymptotic exponent arithmetic at the upper endpoint for the parameter. An asymmetric test can violate the prediction inequality. The filter support calculation includes a period where the final correction term reaches two sites beyond the opposite wall.
- `check_orbits.py` enumerates signed permutation orbits on even spatial cubes through side 32, checks both constructions of an additional low direction, and tests normalized trace reduction in dimensions 2 through 5. The two-dimensional case includes a deliberately omitted inverse.

All examples are deterministic or use fixed seeds. The finite chains, trigonometric examples and matrix identities test parts of [the argument](../../notes/averages.tex). They do not simulate a Wilson gauge field or prove any asymptotic, spectral-limit or continuum claim.
