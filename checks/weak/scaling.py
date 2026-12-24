"""Test interpolation weights and the free scaling integral on a fixed momentum cube."""

from fractions import Fraction as Q
from math import pi

import numpy as np
from numpy.polynomial.legendre import leggauss


def endpoint_mass(n, uniform=False):
    if uniform:
        return [Q(1, n + 1)] * (n + 1)
    return [Q(1, 2 * n)] + [Q(1, n)] * (n - 1) + [Q(1, 2 * n)]


def push(fine):
    coarse = fine[::2]
    for i in range(len(coarse) - 1):
        for j in (i, i + 1):
            coarse[j] += fine[2 * i + 1] / 2
    return coarse


def dyadic():
    for n in (1, 2, 3, 4, 7, 8, 16, 32):
        assert push(endpoint_mass(2 * n)) == endpoint_mass(n)
        assert 2 * Q(1, 2 * n) == Q(1, n)
        if n > 1:
            assert push(endpoint_mass(2 * n, True)) != endpoint_mass(n, True)
    beta44 = sum(Q(c, j + 4) for j, c in enumerate((1, -3, 3, -1)))
    assert beta44 == Q(1, 140)
    assert Q(1, 6)**2 * beta44 / 8 == Q(1, 40320)
    print("Trapezoidal pushforwards and low-energy rational factors verified.")


def quad(n, lo, hi):
    x, w = leggauss(n)
    return (hi + lo + (hi - lo) * x) / 2, w * (hi - lo) / 2


def bump(p, R):
    if R:
        x = np.arange(R, 2 * R + 1) / R
        x = x[np.abs(x - 1.5) < 0.375]
        w = np.ones_like(x)
    else:
        x, w = quad(192, 1.125, 1.875)
    w *= np.exp(-1 / (1 - ((x - 1.5) / 0.375) ** 2))
    return abs(np.exp(-1j * np.outer(p, x)) @ (w / w.sum())) ** 2


def integrals(R=None, nodes=64, bound=20.0):
    p, w = quad(nodes, 0, bound)
    if R:
        assert bound < pi * R
        side = np.exp(-1j * np.outer(p, np.arange(R) / R)).mean(axis=1)
        lap = np.sin(p / (2 * R)) ** 2
    else:
        side = np.sinc(p / (2 * pi))
        lap = p**2
    side2 = abs(side)**2
    jump2 = 4 * np.sin(p / 2)**2
    circulation2 = side2[:, None] * jump2 + jump2[:, None] * side2
    root = np.sqrt(lap[:, None, None] + lap[None, :, None] + lap)
    if R:
        omega = 2 * np.arcsinh(root)
        energy = R * omega
        den = 2 * R * np.sinh(omega)
    else:
        energy = root
        den = 2 * root
    # The squared current is even in each coordinate for this choice of phi.
    g = w * bump(p, R) / pi
    base = circulation2[:, :, None] * g[:, None, None] * g[None, :, None] * g / den
    return np.array([np.sum(base * np.exp(-t * energy)) for t in (0, 1, 2)])


def scaling():
    target = integrals()
    assert np.max(abs(integrals(nodes=88) / target - 1)) < 2e-6
    print("Continuum cube integrals for t=0,1,2:", target)
    last = None
    for R in (32, 64, 128, 256, 512):
        diff = abs(integrals(R) / target - 1)
        print(f"R={R:3}  absolute relative errors", diff)
        if last is not None and R >= 128:
            assert np.max(diff) < 0.30 * np.max(last)
        last = diff
    assert np.max(last) < 4e-5


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    dyadic()
    scaling()
