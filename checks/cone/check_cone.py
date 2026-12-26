"""Finite diagnostics for the lattice cone. Standard library only."""

import cmath
import math
from collections import defaultdict
from fractions import Fraction
from itertools import product


def check_covering():
    # Finite even sampling grids retain the two distinct inverse images.
    count = 0
    for size in range(4, 36, 2):
        half = size // 2
        angle = math.tau / size
        fibres = defaultdict(list)
        for i, j in product(range(size), repeat=2):
            fibres[(i + j) % size, (i - j) % size].append((i, j))
        assert len(fibres) == size**2 // 2
        for pair in fibres.values():
            (i, j), other = pair
            assert other == ((i + half) % size, (j + half) % size)
            a, b = complex(1 + i, -j), complex(-2 - j, i)
            projected = a + b
            shifted = sum(
                value * cmath.exp(1j * angle * index)
                for (index, _), value in zip(pair, (a, b))
            )
            recovered = (projected + cmath.exp(-1j * angle * i) * shifted) / 2
            assert abs(recovered - a) < 1e-12
            assert abs(projected / 2 - a) > 1  # dropping the second projection
            count += 1
    return count


def check_one_sided_moments():
    # Momentum classes 0 and 1 differ by pi. The mask is discontinuous.
    f = Fraction
    law = [(f(0), 0, f(2)), (f(3, 5), 1, f(4)), (f(1), 0, f(1))]
    mask = (0, 1)
    measure = [
        (lam * sign, weight * mask[p ^ shift] / 2)
        for lam, p, weight in law
        for shift, sign in enumerate((1, -1))
    ]
    for m in range(18):
        moment = sum(x**m * w for x, w in measure)
        raw = sum(
            weight * lam**m * (mask[p] + (-1)**m * mask[p ^ 1])
            for lam, p, weight in law
        ) / 2
        assert moment == raw
        if m % 2:
            assert raw != sum(abs(x)**m * w for x, w in measure)

    # A rational Stieltjes transform. Only the matching positive atom
    # contributes to the scaled jump in the small-height limit.
    delta = f(1, 10**7)
    for t, expected in [(f(3, 5), 2), (f(1), 0), (f(-1), f(1, 2))]:
        jump = sum(w * delta**2 / ((t - x)**2 + delta**2) for x, w in measure)
        assert abs(jump - expected) <= f(1, 10**11)
    assert sum(w for x, w in measure if x == 1) == 0
    assert sum(w for x, w in measure if abs(x) == 1) > 0


def check_strip_and_free_field():
    count = 0
    for k in range(1, 65):
        p = math.pi * k / 64
        bound = 2 * math.asinh(math.sin(p / 2))
        for factor in (0.2, 0.99, 1.0, 1.01, 1.8):
            y = factor * bound
            values = []
            for theta in (p, math.tau - p):
                z = theta + 1j * y
                w = cmath.log(cmath.tan(z / 4))
                assert abs(4 * cmath.atan(cmath.exp(w)) - z) < 2e-13
                ratio = math.sinh(y / 2) / math.sin(theta / 2)
                assert abs(w.imag - math.atan(ratio)) < 2e-13
                values.append(abs(w.imag))
            diff = sum(values) - math.pi / 2
            if factor == 1:
                assert abs(diff) < 2e-13
            else:
                assert diff * (factor - 1) > 0
            count += 1

        for mass in (0, 0.125, 1.0):
            eta = 2 * math.asinh(math.hypot(mass / 2, math.sin(p / 2)))
            lam = math.exp(-eta)
            margin = (1 - lam)**2 - 4 * lam * math.sin(p / 2)**2
            assert abs(margin - mass**2 * lam) < 1e-14
            assert mass or eta < p  # replacing the lattice bound by p fails
            if mass:
                # Direct quadrature of the original Euclidean covariance.
                n = k % 9
                points = 512
                integral = sum(
                    math.cos(n * w) /
                    (mass**2 + 4 * math.sin(p / 2)**2 + 4 * math.sin(w / 2)**2)
                    for w in (math.tau * j / points for j in range(points))
                ) / points
                assert abs(integral - lam**n / (2 * math.sinh(eta))) < 5e-14
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    fibres = check_covering()
    check_one_sided_moments()
    points = check_strip_and_free_field()
    print(f"Cone checks passed for {fibres} fibres, signed moments and {points} strip points.")
