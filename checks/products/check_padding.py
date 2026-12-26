"""Noncommuting finite examples for the padded trace estimates in products.tex."""

from math import comb
from fractions import Fraction as Q

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def adj(a):
    return a.conj().T


def schatten(a, p):
    return np.linalg.norm(np.linalg.svd(a, compute_uv=False), ord=p)


def trial(seed):
    rng = np.random.default_rng(seed)
    n = 8
    rho = np.sort(rng.random(n))[::-1]
    rho[:2] = 1
    rho[2:4] = (0.995, 0.98)
    rho[-1] = 0
    m = 127 + seed % 5

    def power(s):
        return np.diag(rho ** float(s))

    def z(s):
        return sum(rho ** float(s))

    def sample():
        return (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / 3

    d = sample()
    q = 3
    for p in (2, 4, 8, 16, 32):
        pad = Q(m, p) - q
        for b in (d, adj(d)):
            lhs = schatten(power(pad) @ b, p) ** p
            rhs = np.trace(
                np.linalg.matrix_power(b @ adj(b), p // 2) @ power(m - p * q)
            )
            assert abs(rhs.imag) < 1e-10 * rhs.real
            assert lhs <= (1 + 2e-12) * rhs.real
            if p == 2:
                assert abs(lhs - rhs) < 1e-10
    # Two slabs with outward padding and a moving insertion.
    p = 8
    pad = Q(m, p) - q
    x = sample() @ power(pad)
    y = power(pad) @ sample()
    for r in (1, 2, 3, 6):
        h = 2
        t = 15
        u = Q(19)
        v = m - Q(2 * m, p) - u - r * h
        assert v >= t >= r * h
        diff = sum(
            (-1) ** j
            * comb(r, j)
            * np.trace(y @ power(u + j * h) @ x @ power(v + (r - j) * h))
            for j in range(r + 1)
        )
        left = np.eye(n) - power(h)
        right = -left

        # (R-L)^r, with L,R left and right multiplication by T^h.
        def term(j):
            a = np.linalg.matrix_power(left, j) @ power(t)
            b = power(t) @ np.linalg.matrix_power(right, r - j)
            return a, b

        factored = sum(
            comb(r, j)
            * np.trace(y @ power(u - t) @ term(j)[0] @ x @ term(j)[1] @ power(v - t))
            for j in range(r + 1)
        )
        assert abs(diff - factored) < 1e-11
        order = Q(m, 1) / (t + Q(r * h, 2))
        assert 2 * Q(1, p) + 2 / order + (u + v - 2 * t) / m == 1
        assert order * t / 2 >= Q(m, 3)
        bound = 0
        for j in range(r + 1):
            a, b = term(j)
            for factor, deg in ((a, j), (b, r - j)):
                c = (2 * deg / np.e) ** deg if deg else 1
                assert (
                    schatten(factor, float(order))
                    <= c * (h / t) ** deg * z(order * t / 2) ** float(1 / order) + 1e-12
                )
            bound += comb(r, j) * schatten(a, float(order)) * schatten(b, float(order))
        bound *= schatten(x, p) * schatten(y, p) * z(m) ** float((u + v - 2 * t) / m)
        assert abs(diff) <= bound + 1e-12


if __name__ == "__main__":
    for i in range(30):
        trial(i)
    print(
        "Checked 300 one-sided padding estimates and 120 moving-slab trace comparisons."
    )
