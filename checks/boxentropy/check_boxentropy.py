"""Finite checks of the two-box comparison and its hypotheses.

All arrays here are abstract positive transfers or scalar examples. The
tests do not estimate the entropy of the continuum Wilson ensemble.
"""

from fractions import Fraction as Fr
from itertools import product
from math import exp, fsum, log, log1p, prod

import numpy as np


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def sharpness():
    # Log partition functions in units of log(2). At all transverse
    # lengths >= n the rank is 2**(n*D), and the eigenvalue is 2**(-D).
    cases = 0
    for n, m, offset in product((3, 4, 7), (2, 3, 5, 13), (0, 1, 11, 119)):
        side = n * m
        full = side + offset

        def f(*lengths):
            assert min(lengths) >= n
            d = prod(x - n for x in lengths[1:])
            return n * d - lengths[0] * d

        q = Fr(n**4, full**4) * (Fr(full, n) * f(n, full, full, full) - f(*([full] * 4)))
        a = f(n, side, side, side) - Fr(f(*([side] * 4)), m)
        h = f(side, n, n, n) - Fr(f(*([side] * 4)), m**3)
        s2 = 2 * f(n, side, side, side) - f(2*n, side, side, side)
        r = Fr(m * (full - n), (m - 1) * full)
        assert q == r**4 * a / m**3 == r**4 * h / m
        assert q == Fr(full - n, full)**4 * s2 / (m - 1)**3
        # Replacing the fourth power by a smaller exponent can fail.
        if offset:
            assert q > r**3 * a / m**3
        cases += 1
    return cases


def positive_traces():
    # Independent two-state chains in every lattice direction. A sum of
    # sectors keeps positive spectra in every axis, with integer ranks.
    cases = 0
    for laws in (((1, 0., .08),), ((2, 0., .19), (7, .003, .04)),
                 ((1, .001, .13), (4, .021, .005), (3, .008, .65))):
        def line(x, decay):
            return log1p(exp(-x * decay)) / x

        def p(*lengths):
            v = prod(lengths)
            z = [log(rank) / v - bulk + fsum(line(x, decay) for x in lengths)
                 for rank, bulk, decay in laws]
            peak = max(z)
            return peak + log(fsum(exp((y - peak)*v) for y in z)) / v

        def p0(x):
            return max(3 * line(x, decay) - bulk for _, bulk, decay in laws)

        def cube(x):
            return p(*([x] * 4))

        def f(*lengths):
            return prod(lengths) * p(*lengths)

        b = 3
        seed = (2*b)**4 * (cube(b) - cube(2*b))
        star = -min(bulk for _, bulk, _ in laws)
        tol = 3.e-8
        assert 0 <= cube(b) - star <= seed / b**4 + tol
        for n, m, ratio in product((4, 6, 10), (2, 4, 8), (1, 2, 5, 10)):
            side = n*m
            full = side*ratio
            q = n**4 * (p(n, full, full, full) - cube(full))
            a = f(n, side, side, side) - f(*([side]*4)) / m
            h = f(side, n, n, n) - f(*([side]*4)) / m**3
            sm = (m*f(n, side, side, side) - f(*([side]*4))) / (m-1)
            s2 = 2*f(n, side, side, side) - f(2*n, side, side, side)
            r = m * (1 - n/full) / (m - 1)
            assert min(q, a, h, sm, s2) >= -tol
            assert q <= r**4*a/m**3 + tol and a/m**3 <= h/m + tol
            assert abs(r**4*a/m**3 - (1 - n/full)**4 * sm/(m-1)**3) < tol
            assert sm <= s2 + tol and s2 <= 2*sm + tol

            # Compare with exact mixed infinite-length limits.
            g = n**4*(max(line(n, decay) - bulk for _, bulk, decay in laws) - star)
            d = n**4*(p0(n) - p0(2*n))
            assert g <= n**4*(p0(n) - star) + tol <= 8*d + 2*tol
            assert abs(q - g) <= 4*seed*n**4 / (full*b**3) + tol
            assert abs(a/m**3 - g) <= 4*seed*(n/b)**3 / m + tol

            # Same total number of sites before and after the side swap.
            u = f(n, full, full, full) - f(2*n, full//2, full, full)
            half = f(n, full, full, full) - f(2*n, full, full, full) / 2
            assert q/2 - tol <= (n/full)**3*half <= q + tol
            assert -tol <= (n/full)**3*(half-u) <= seed*n**4/(b**3*(full-b)) + tol
            cases += 1
        for n, root in product((4, 6, 8), (2, 3, 4)):
            side, middle = n * root**4, n * root**3
            assert n * side**3 == middle**4
            error = middle**4 * (cube(middle) - cube(side))
            assert -tol <= error <= 4*seed*(middle/b)**3 + tol
    return cases


def opposite_cuts():
    rng = np.random.default_rng(12345)
    cases = 0
    for dim, n in product((4, 10, 16), (4, 6, 12)):
        # Positive semidefinite and entrywise positive transfer commuting
        # with an involution represented by a half-period permutation.
        shift = np.roll(np.eye(dim), dim//2, axis=0)
        a = rng.random((dim, dim)) + 3*np.eye(dim)
        k = a @ a.T
        k += shift @ k @ shift
        k /= np.linalg.eigvalsh(k)[-1]
        power = np.linalg.matrix_power(k, n)
        rho = power / np.trace(power)
        joint = np.linalg.matrix_power(k, n//2)**2 / np.trace(power)
        root = np.sqrt(joint)
        np.testing.assert_allclose(root @ root, rho, atol=1.e-12)
        c = np.sum(root * (root @ shift))
        assert abs(c - np.trace(rho @ shift)) < 1.e-12
        assert 0 < c <= 1. + 1.e-12

        marginal = joint.sum(axis=1)
        independent = np.outer(marginal, marginal)
        aff = np.sum(np.sqrt(joint * independent))
        info = np.sum(joint * np.log(joint / independent))
        assert -2*log(aff) <= info + 1.e-12
        weights = np.linalg.eigvalsh(rho)
        assert aff**2 <= weights[-1] + 1.e-12
        for m in (2, 3, 11):
            entropy = log(np.sum(weights**m)) / (1-m)
            assert entropy <= -2*m/(m-1)*log(aff) + 1.e-12
            # Noncommuting rank-k projection.
            for rank in (1, dim//2):
                vectors = np.linalg.qr(rng.standard_normal((dim, rank)))[0]
                w = np.trace(rho @ vectors @ vectors.T)
                assert entropy <= log(rank) - m/(m-1)*log(w) + 1.e-12
            cases += 1
    return cases


def translated_seam():
    # Massive Gaussian determinant in both choices of time direction.
    # Angles solve the period constraints in the shifted and straight tori.
    def free(n, side, mass, orientation):
        if orientation == 0:
            i, j, k, l = np.indices((n, side, side, side), sparse=True)
            angles = ((i - .5*j) / n, j/side, k/side, l/side)
        elif orientation == 1:
            i, j, k, l = np.indices((2*n, side//2, side, side), sparse=True)
            angles = (i/(2*n), (j - .5*i)/(side//2), k/side, l/side)
        else:
            dims = ((n, side, side, side) if orientation == 2
                    else (2*n, side//2, side, side))
            angles = tuple(k/d for k, d in zip(np.indices(dims, sparse=True), dims))
        return -0.5 * np.log(mass**2 + sum(4*np.sin(np.pi*x)**2 for x in angles)).sum()

    cases = 0
    for n, m, mass in product((4, 6), (2, 4), (.08, .4)):
        shifted, exchanged, short, long = (free(n, n*m, mass, j) for j in range(4))
        assert abs(shifted-exchanged) < 1.e-8
        assert shifted < min(short, long)
        assert short-long <= short-shifted + 1.e-8
        cases += 1
    return cases


def failed_inferences():
    # Exact integer multiplicity 2**R**3, in log(2) units. The equal-volume
    # differences and the vacuum drops are zero at every mesh.
    for period in (16, 64, 256):
        n, full = 4, 4*period
        f = period**3
        assert f-f == 0 and 16*f - f == 15*period**3
        pressure = Fr(f, period**3) * (1 - Fr(n, full))
        assert pressure == 1 - Fr(1, period) and pressure >= Fr(15, 16)
    # Two admissible mesh tails can minimize different readings.
    alternating = np.array([[0., 1.], [1., 0.]])
    assert np.min(alternating.sum(axis=1)) > np.sum(alternating.min(axis=0))


if __name__ == "__main__":
    print(f"{sharpness()} exact saturation and {positive_traces()} positive trace cases.")
    print(f"{opposite_cuts()} cut entropy and {translated_seam()} shifted determinant cases.")
    failed_inferences()
    print("Checked common multiplicity and incompatible lower-limit witnesses.")
