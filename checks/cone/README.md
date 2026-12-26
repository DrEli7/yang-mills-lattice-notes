# Finite checks for the lattice spectral cone

From the repository root, run the following with the Python standard library.

```sh
python -B -X utf8 checks/cone/check_cone.py
```

The script checks 3,568 two-point fibres of the diagonal frequency map on even grids. It reconstructs complex data from the original and phase-weighted pushforwards. Averaging the two inverse images without the extra data fails on these examples.

A discontinuous momentum mask on two classes separated by half a period produces a signed transfer variable. Exact rational moments and a scaled Stieltjes jump test keep its two signs distinct, including atoms at zero and minus one. Replacing the signed variable by its absolute value changes every odd moment in the example.

The script also checks 320 points inside, on and outside the boundary of the complex strip. For a scalar free field it compares direct Fourier quadrature with the dispersion law and checks that the continuum inequality with unit slope would fail at fixed spacing.

The checks exercise finite identities in [the note](../../notes/cone.tex). They do not establish the analytic continuations, reflection positivity of an infinite-volume law or any continuum limit.
