"""Finite checks for the one-scale and record arguments in stressrate.tex.

The synthetic arrays are tests of scalar implications only. In particular
neither a Ward identity nor a continuum Yang--Mills bound is modelled.
"""

from math import exp, expm1, factorial, log2

from functools import lru_cache

import numpy as np


if not __debug__:
    raise RuntimeError("Run without -O.")


def kernel(y):
    return np.exp(-y) * np.expm1(-y)**2


@lru_cache(maxsize=None)
def weighted(y, q):
    # Variable z = v*y resolves the short-time end even at large y.
    x, w = np.polynomial.legendre.leggauss(112)
    end = min(120., y)
    z = end * (x + 1.) / 2
    return (end / (2 * y)) * (w @ ((z / y)**(2*q - 1) * kernel(z)))


def tests_kernel():
    for q in (5, 7, 10):
        gamma = factorial(2*q - 1)
        dyadic = 2.**(-np.arange(101.))
        for y in np.geomspace(1.e-4, 1.e4, 25):
            exact = weighted(y, q)
            disc = dyadic**(2*q) @ kernel(y * dyadic)
            assert max(exact / disc, disc / exact) < 2.e3
            if y <= 1:
                assert exp(-3) * y**2 / (2*q + 2) <= exact <= y**2 / (2*q + 2)
            else:
                assert exp(-3) / (2*q + 2) <= y**(2*q) * exact <= gamma
            # The near-maximum band can lie above the inverse reading time.
            for ratio in (1., 2., 50., 700.):
                for energy in (0.4, 1., 3.):
                    floor = exp(-3) * (-expm1(-0.2))**2 * (1. - 2.**(-2*q)) / (2*q)
                    assert weighted(energy * ratio, q) * ratio**(2*q) >= floor
            if y >= 120.:
                limit = gamma * (1 - 2 / (2**(2*q)) + 1 / (3**(2*q)))
                assert abs(y**(2*q) * exact / limit - 1.) < 1.e-9


def records():
    rng = np.random.default_rng(401)
    n = np.arange(-20, 401)
    q = 9
    for _ in range(12):
        jumps = rng.choice([0., 0.25, 2., 13., 36.], len(n), p=[.45, .15, .24, .11, .05])
        # B(e_n) nonincreasing and log_2 B(e_n) >= -4n for n >= 0.
        b = np.maximum(1. - jumps.cumsum(), -4.*n)
        assert np.all(np.diff(b) <= 0)
        raw = b + q * n
        envelope = np.maximum.accumulate(raw)
        rec = raw == envelope
        incr = np.diff(envelope)
        assert np.max(incr) <= q
        assert np.all(rec[1:] | (incr == 0))
        assert rec[n > 0].sum() * q >= (q - 4) * n[-1] - envelope[n == 0].item()
        for i in range(len(n)):
            assert np.all(b <= envelope[i] - q*n[i] + q*np.maximum(n[i] - n, 0))
            if rec[i]:
                assert np.all(b - b[i] <= q*np.maximum(n[i] - n, 0))
        # Sample to the right of a sparse reading time.
        for j in range(10):
            tlog = 30. * j + 4.2
            k = np.flatnonzero(rec & (n >= tlog))[0]
            v = 2.**(tlog - n[k])
            assert v**8 * kernel(2. * v) >= 4. * exp(-6.) * v**10


def mixtures():
    weights = np.array([.2, .3, .5])
    masses = np.array([.4, 1., 2.])
    constants = np.array([22., 4., 3.])
    for t in (.25, 1., 2., 8.):
        g = [weights @ (constants + np.exp(-j * masses * t)) for j in (1, 2, 3)]
        assert abs(g[0] - 2*g[1] + g[2] - weights @ kernel(masses * t)) < 2.e-14
    # A continuum of strictly positive mass parameters with no uniform gap.
    # m has density p*m^(p-1), 0 < m < 1, and readings m^8*k(t*m).
    p = 2
    x, w = np.polynomial.legendre.leggauss(120)
    m = (x + 1) / 2
    values = []
    for t in (64., 128., 256.):
        mixed = p * w @ (m**(p+7) * kernel(m*t)) / 2
        values.append(t**(8+p) * mixed)
    assert abs(log2(values[-1] / values[0])) < 1.e-9
    assert (1/256.)**p > 0


if __name__ == "__main__":
    tests_kernel()
    records()
    mixtures()
    print("Checked positive kernels, record envelopes and mixed spectral readings.")
