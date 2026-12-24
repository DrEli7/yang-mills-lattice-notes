# Checks for the running-coupling note

The [manuscript](../../notes/running.tex) states conditional implications of four blocking hypotheses. Its use of the external one-step estimates is specified separately in Section 3. This check needs Python, NumPy and SciPy as listed in the [repository requirements](../../requirements.txt).

Run from the repository root with assertions enabled.

```sh
python -B -X utf8 checks/running/check_running.py
```

The examples use the fixed NumPy seed 7397.

* On two open four-dimensional boxes, two choices of spanning tree give the same curl covariance as the Moore–Penrose inverse of the full link precision. The metric acts on the squares. A separate quaternion calculation checks the first-order curvature formula and the order-sensitive quadratic correction with a genuinely noncommutative group.
* At three momenta, a two-step covariance recursion using finite Fourier sums is compared with its cumulative formula using sine ratios. The checks include the transverse inverse, curl projection, independent block noise and square-filter normalization.
* Finite Fourier coefficients verify the temporal support of the propagated noise at three lengths. Nine quadratures compare the time integral with its Laplace form. They use order-32 Gauss–Legendre quadrature on each unit interval through 256 and a separate bound on the remaining tail. Arithmetic with fractions checks the leading two-particle energy factor.
* Nine integrals in polar coordinates check the volume inside an energy shell at fixed total momentum. Three finite Gaussian covariance examples and eighteen rank comparisons check the matrix estimates.

The covariance examples, trigonometric sums and quadratures are floating-point tests. The quadrature tail estimate gives no guarantee about roundoff or discretization on the finite integration interval. These computations cannot certify the blocking hypotheses, the entropy or trace-norm limits, the passage to large spatial tori, or the continuum mass gap.
