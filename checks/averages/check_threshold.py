"""Exact threshold polynomials and numerical finite Gaussian factorizations."""

from fractions import Fraction as Q
from math import comb, factorial

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom


def binomial_power(n, m):
    """Expand P(Bin(n,v) >= m) into powers of v, with integer coefficients."""
    a = [0] * (n + 1)
    for j in range(m, n + 1):
        for i in range(n - j + 1):
            a[i + j] += comb(n, j) * (-1)**i * comb(n - j, i)
    return a


def taylor(a, v, order):
    return sum(a[j] * comb(j, order) * v**(j - order) for j in range(order, len(a)))


def forward(n, m, v, order):
    """Compute the same coefficient using Bernstein differences."""
    diffs = [int(j >= m) for j in range(n + 1)]
    for _ in range(order):
        diffs = [b - a for a, b in zip(diffs, diffs[1:])]
    degree = n - order
    return comb(n, order) * sum(
        d * comb(degree, j) * v**j * (1 - v)**(degree - j)
        for j, d in enumerate(diffs)
    )


def thresholds():
    count = 0
    for n in range(1, 15):
        for m in range(1, n + 1):
            coeff = binomial_power(n, m)
            assert sum(coeff) == 1 and coeff[0] == 0
            for v in (Q(0), Q(1), Q(1, 3), Q(7, 10)):
                for order in range(n + 1):
                    value = taylor(coeff, v, order)
                    assert value == forward(n, m, v, order)
                    assert abs(value) <= (2*n)**order
                    count += 1
    h = 1/8
    for n in (192, 384, 768):
        for u in (1/4, 1/2, 3/4, 1):
            m = int(np.ceil(n*(u - h/2)))
            assert binom.sf(m - 1, n, u - h) <= np.exp(-n*h*h/2)
            assert binom.cdf(m - 1, n, u) <= np.exp(-n*h*h/2)
            for order in range(1, int(n*h/4) + 1):
                tail = binom.sf(m - order - 1, n - order, u - h)
                assert tail <= np.exp(-n*h*h/8)
    return count


def multiply(a, b):
    """Bivariate power series in a displacement from a fixed point."""
    c = {}
    for (i, j), v in a.items():
        for (k, m), w in b.items():
            index = (i + k, j + m)
            c[index] = c.get(index, Q(0)) + v*w
    return c


def energy(poly, t):
    return sum(
        v*v*factorial(i)*factorial(j)*t**(i + j)
        for (i, j), v in poly.items() if i + j > 0
    )


def products():
    # Shift x^2+y^3 around (x,y) and subtract the value there.
    for x, y in ((Q(1, 2), Q(1, 3)), (Q(-1), Q(3, 4)), (Q(0), Q(0))):
        base = {(1, 0): 2*x, (2, 0): 1, (0, 1): 3*y*y, (0, 2): 3*y, (0, 3): 1}
        poly = {(0, 0): Q(1)}
        for order in range(1, 7):
            poly = multiply(poly, base)
            for t in (Q(1, 50), Q(1, 3), Q(2)):
                assert energy(poly, t) <= energy(base, order*t)**order
    # Omitting the shared-input factor makes even the squared coordinate fail.
    linear = {(1, 0): Q(1)}
    assert energy(multiply(linear, linear), Q(1)) > energy(linear, Q(1))**2


def mgf():
    rng = np.random.default_rng(7743)
    count = 0
    for dimension in (2, 3, 8, 12):
        q = rng.normal(size=dimension)
        delta = q[:, None] - q[None, :]
        for t in (0.01, 0.5, 1.0, 4.0):
            v = rng.uniform(0.2, 2, size=(dimension, 4))
            logw = np.log(v @ v.T) - delta**2/(2*t)
            logw -= logsumexp(logw)
            for s in np.linspace(-6, 6, 31):
                assert logsumexp(logw + s*delta) <= t*s*s/2 + 1e-13
                count += 1
    # A two-state off-diagonal cofactor is nonnegative and fails positivity.
    bad = np.array([[0., 1.], [1., 0.]])
    assert np.linalg.eigvalsh(bad)[0] < 0
    # q=(-1,1), t=s=1, normalized off-diagonal law.
    assert np.cosh(2) > np.exp(0.5)
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    print("Exact Bernstein coefficients", thresholds())
    products()
    print("Shifted product checks passed")
    print("Gaussian moment bounds", mgf())
