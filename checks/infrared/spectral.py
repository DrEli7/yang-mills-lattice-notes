"""Exact counting and constants plus numerical tests of the slab inequality."""

from fractions import Fraction as F
from itertools import combinations, product

import numpy as np


if not __debug__:
    raise RuntimeError("Enable assertions for this check.")


def constants():
    c = F(9, 41)
    # LHS decreases and RHS increases on [0,c].
    assert 2 * (1 - 2 * c**2) > (1 + c) ** 2
    assert 3 * c < 1 + c
    assert c < F(2, 9)
    # (1+x-3x/2)^2+(3x/2)^2 - (1-2x^2) = -x + 9x^2/2.
    assert 9 * c**2 / 4 < F(109, 1000) < F(1, 9)
    assert 17 * c**2 / 4 < F(205, 1000)
    x = F(23, 100)
    assert (1 + x + x**2 / 2 + x**3 / 6 + x**4 / 24) * F(795, 1000) > 1
    print("Band constants 0.205, 0.109 and 0.23 verified rationally.")


def incidence():
    planes = list(combinations(range(4), 2))
    for n in range(1, 6):
        h = n**3
        # Symmetric test weights, invariant under inversion and permutations.
        w = [1 + min(j, n - j) for j in range(n)]
        base = np.prod(w).item() ** 6
        outside = [0] * 4
        temporal, spatial = [0] * 4, [0] * 4
        total = 0
        count = 0
        for a in product(range(n), repeat=6):
            if not any(a):
                continue
            count += 1
            mass = base
            for v in a:
                mass //= w[v]
            total += mass
            possible = [all(j in ij or z == 0 for ij, z in zip(planes, a)) for j in range(4)]
            assert sum(possible) <= 2
            for i, keep in enumerate(possible):
                if not keep:
                    outside[i] += mass
            k = sum(v != 0 for v in a)
            if possible[0]:
                temporal[k] += mass
            if not any(a[:3]):
                spatial[k] += mass
        assert count == h**2 - 1 and len(set(outside)) == 1
        assert total <= 2 * outside[0] and sum(temporal) <= outside[0]
        assert spatial[1:3] == temporal[1:3]
        assert 3 * spatial[3] <= (n - 1) ** 2 * temporal[1]
        assert 3 * sum(spatial) <= (3 + (n - 1)**2) * sum(temporal)
    print("All four axis incidences and spatial/temporal counts for orders 1 to 5.")


def matrix_folding():
    rng = np.random.default_rng(243196)
    count = 0
    max_ratio = 0
    for n in (1, 2, 5, 9):
        for p in (2, 4, 8, 16):
            for trial in range(20):
                q = 1 + trial % 3
                m = p * q + 4
                # Eigenbasis of K, Q and U. D is general and need not commute.
                spectrum = rng.uniform(0.3, 1.0, size=n)
                spectrum[0] = 1
                keep = rng.integers(0, 2, size=n)
                if trial % 2 == 0:
                    keep[0] = 1
                phase = np.exp(2j * np.pi * rng.random(n))
                d = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
                d /= np.linalg.norm(d, ord=2)
                lhs = abs(np.dot(d.diagonal(), phase * keep * spectrum ** (m - q)))
                folded = d
                times = 1
                while times < p:
                    folded = folded.conj().T @ folded
                    times *= 2
                cost = np.dot(folded.diagonal(), spectrum ** (m - p * q))
                assert abs(cost.imag) < 2e-14 and cost.real >= 0
                rhs = np.sum(keep * spectrum**m)**(1 - 1 / p) * cost.real**(1 / p)
                if rhs > 0:
                    max_ratio = max(max_ratio, lhs / rhs)
                assert lhs <= rhs * (1 + 5e-13)
                count += 1
    assert abs(max_ratio - 1) < 5e-13  # includes one-dimensional equality
    print(count, "matrix folding checks, maximum ratio", max_ratio)


def spectra():
    rng = np.random.default_rng(514)
    for eta in np.geomspace(1e-10, 1, 200):
        x = 9 * np.sqrt(eta) / 41
        # Boundary case for the square-sum constraint at fixed sum.
        disc = 1 - 2 * x - 5 * x * x
        tail = (4 * x + 6 * x**2) / (1 + x + np.sqrt(disc)) / 2
        y = np.array([1 + x - tail, tail])
        assert abs(y @ y - (1 - 2 * x * x)) < 2e-15
        for test in (y, np.r_[1, rng.dirichlet(np.ones(8)) * x]):
            assert max(test) <= 1 + 1e-15
            assert sum(test) <= 1 + x + 2e-15
            assert test @ test >= 1 - 2 * x**2 - 2e-15
            assert test[0] ** 2 >= 1 - 0.205 * eta - 1e-15
            assert test[1:] @ test[1:] < 0.109 * eta
    print("400 two-level and longer spectrum tests.")


if __name__ == "__main__":
    constants()
    incidence()
    spectra()
    matrix_folding()
