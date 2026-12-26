"""Numerical tests for padding, the exterior projection and a weight example."""

from fractions import Fraction
import math

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def schatten(a, p):
    return np.linalg.norm(np.linalg.svd(a, compute_uv=False), ord=p)


def check_matrix(rng, p, singular, scalar):
    # Diagonal transfer in an energy basis. The eigenvalue 1 is repeated
    # so commuting projections need not be diagonal in this basis.
    rho = np.array([1.0, 1.0, 0.9991, 0.97, 0.6, 0.03, 0.0 if singular else 0.2])
    m, q, gap = 2048, 5, 47
    z = np.sum(rho**m)
    n = len(rho)
    if scalar:
        rho[:] = 1
        z = n
    d = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    if scalar:
        d = np.eye(n)

    def power(a):
        assert a > 0
        return np.diag(rho**a)

    theta = 1 / (p - 1)
    pair = np.trace(power(m - 2*q - 2*gap) @ d @ power(2*gap) @ d.conj().T) / z
    assert abs(pair.imag) < 1e-12 and pair.real >= 0
    left = schatten(power(m/(2*p) - q) @ d, 2*p) / z**(1/(2*p))
    right = schatten(power(m/2 - q - gap) @ d @ power(gap), 2) / math.sqrt(z)
    assert abs(right**2 - pair) < 2e-11
    mid = power(m/p - q - theta*gap) @ d @ power(theta*gap)
    lhs = schatten(mid, p) / z**(1/p)
    rhs = left**(1-theta) * right**theta
    assert lhs <= rhs + 2e-11
    if scalar:
        assert abs(lhs - rhs) < 2e-12

    v = np.array([1, 1j, 0, 0, 0, 0, 0]) / math.sqrt(2)
    proj = np.outer(v, v.conj())
    proj[2, 2] = 1
    for operator in (proj, np.eye(n) - proj, np.eye(n), np.zeros_like(proj)):
        mass = np.trace(operator @ power(m)) / z
        value = np.trace(operator @ power(m-q) @ d) / z
        x = operator @ power(m/2)
        y = power(m/2-q-gap) @ d @ power(gap)
        assert abs(np.trace(x @ y)/z - value) < 1e-12
        assert abs(np.trace(x @ x.conj().T)/z - mass) < 1e-12
        assert abs(value)**2 <= (mass * pair).real + 2e-11
        if scalar and np.array_equal(operator, np.eye(n)):
            assert abs(abs(value)**2 - mass * pair) < 2e-12


def check_counts():
    # u = log(2) permits exact integer counts for integer R.
    for side in (24, 48, 96, 192):
        n = 2**side
        p0, p1 = Fraction(1, 4), Fraction(3, 4*n)
        assert p0 + n*p1 == 1 and p1 <= Fraction(1, n)
        assert p0 >= Fraction(1, 4) and 1 < side**3
        missed = (n - side**3 + 1)*p1
        assert Fraction(74, 100) < missed <= Fraction(3, 4)
    # The gain at l=3 is visible if the product of the ranks is R^8.
    assert min(l for l in range(1, 5) if 3*l > 8) == 3
    assert min(l for l in (1, 2, 4) if 3*l > 8) == 4


def main():
    rng = np.random.default_rng(80417)
    total = 0
    for p in (4, 8, 16, 32):
        for singular in (False, True):
            for trial in range(13):
                check_matrix(rng, p, singular, trial == 0)
                total += 1
    check_counts()
    print(f"{total} interpolation cases and {4*total} exterior trace checks passed.")
    print("Exact partial-weight example and integer versus dyadic thresholds passed.")


if __name__ == "__main__":
    main()
