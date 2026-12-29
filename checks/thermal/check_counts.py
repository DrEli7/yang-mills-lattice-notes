"""Free coefficients, exponential tilting and the role of the vacuum factor."""

from math import exp, factorial, log, pi

import numpy as np
import sympy as sp
from scipy.special import logsumexp

if not __debug__:
    raise SystemExit("Assertions must be enabled.")


def density_coefficients():
    # Average monomials on the sphere by normalizing Gaussian moments.
    def odd(m):
        return sp.factorial2(2 * m - 1)

    def avg(i, j, k):
        return odd(i) * odd(j) * odd(k) / odd(i+j+k+1)

    def series(n):
        return sp.binomial(2*n, n) / 4**n

    x = sp.symbols("x")
    y = sp.sinh(x / 2)
    angle = 0
    for n in range(4):
        coefficient = 0
        for i in range(n+1):
            for j in range(n-i+1):
                k = n - i - j
                coefficient += series(i)*series(j)*series(k)*avg(i, j, k)
        angle += coefficient * y**(2*n)
    jac = sp.series(4*y**2 * sp.cosh(x/2) * angle, x, 0, 10).removeO().expand()
    out = []
    for n in range(4):
        h = jac.coeff(x, 2*n+2)
        term = h * factorial(2*n+2) * sp.zeta(2*n+4) / sp.pi**(2*n+4)
        out.append(sp.simplify(45 * term))
    assert out[:3] == [1, sp.Rational(8, 21), sp.Rational(5, 21)]
    print("Pressure coefficients in powers of (pi/t)^2:", out)
    return [float(v) for v in out]


def quadrature(coefs):
    # Integrate the original dispersion directly, with no density polynomial.
    nodes, weights = np.polynomial.legendre.leggauss(90)
    k = (nodes + 1) * (pi / 2)
    w = weights / 2
    z = np.sin(k/2)**2
    freq = 2 * np.arcsinh(np.sqrt(z[:, None, None] + z[None, :, None] + z[None, None, :]))
    ww = w[:, None, None] * w[None, :, None] * w[None, None, :]
    for t in (10, 14, 20):
        target = (-np.log(-np.expm1(-t*freq)) * ww).sum() * (90*t**3/pi**2)
        series = np.cumsum([c * (pi/t)**(2*i) for i, c in enumerate(coefs)])
        errors = np.abs(target - series)
        assert np.all(errors[1:] < errors[:-1])
        assert errors[-1] < 2 * (pi/t)**8
        print(f"t={t}, scaled integral {target:.10f}, residual {errors[-1]:.3g}")


def toy_count():
    # Positive finite transfer spectra with an explicit microcanonical rate.
    # Coarse bins x = t^4 energy/V, S = V/t^3. Log multiplicities are
    # rounded down to log integers. The enormous common factor tests centering.
    a = 3 * pi**2 / 45
    x = np.linspace(0, 15*a, 3001)
    entropy = (4/3) * (3*a)**0.25 * x**0.75
    peak = 3*a
    for S in (10, 40, 200):
        mults = np.array([log(int(exp(v))) if v < 35 else v
                          for v in S*entropy])
        # Above 35, the effect of integer rounding is below double precision.
        for base in (0.0, (S**3) * log(2) + log(7)):
            logz = lambda h: logsumexp(base + mults - h*S*x)
            norm = logz(1)
            assert abs((norm-base)/S - a) < 8/S
            assert abs(x[np.argmax(mults - S*x)] - peak) < 1e-6
            for sign in (-1, 1):
                h = 1 + sign/10
                assert abs((logz(h)-norm)/S - a*(h**-3 - 1)) < 2/S
            strict = x < peak
            count = logsumexp(base + mults[strict])
            assert count <= norm + S*peak
            assert abs((count-base)/S - 4*a) < 8/S + 0.01
            prob = exp(logsumexp((base+mults-S*x)[np.abs(x-peak) > a]) - norm)
            assert prob < {10: 0.55, 40: 0.20, 200: 0.003}[S], (S, prob)
    print("Finite tilted distributions concentrated with common multiplicities removed.")


if __name__ == "__main__":
    quadrature(density_coefficients())
    toy_count()
