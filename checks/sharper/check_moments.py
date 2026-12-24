"""Exact finite prediction, derivative and activation tests."""

from fractions import Fraction as Q
from itertools import product
from math import comb, factorial
from random import Random

import numpy as np


def column(data):
    return sum(t**2 for t in data)


def distance(x, y):
    return sum((a - b) ** 2 for a, b in zip(x, y, strict=True)) / 4


def test_value(z, p, r):
    return z * (1 - (1 - z) ** p) ** r


def prediction():
    rng = Random(881)
    count = 0
    for dim in [1, 2, 3]:
        for atoms in (2, 3, 5):
            for _ in range(4):
                samples = [
                    [Q(rng.randint(-5, 5), 9) for _ in range(dim)] for _ in range(atoms)
                ]
                assert max(map(column, samples)) <= 1
                masses = [rng.randint(1, 12) for _ in samples]
                prob = [Q(m, sum(masses)) for m in masses]
                mean = [
                    sum(p * v[j] for v, p in zip(samples, prob, strict=True))
                    for j in range(dim)
                ]
                centered = [[x[j] - mean[j] for j in range(dim)] for x in samples]
                cov = [
                    sum(p * v[i] * v[j] for v, p in zip(centered, prob, strict=True))
                    for i, j in product(range(dim), repeat=2)
                ]
                radial = [column(x) for x in centered]
                average = sum(a * p for a, p in zip(radial, prob, strict=True))
                spread = sum(
                    (a - average) ** 2 * p for a, p in zip(radial, prob, strict=True)
                )
                y = [[distance(x, z) for z in samples] for x in samples]
                y2 = sum(
                    prob[i] * prob[j] * y[i][j] ** 2
                    for i, j in product(range(atoms), repeat=2)
                )
                assert y2 - (average / 2) ** 2 == spread / 8 + column(cov) / 4
                for p, r in [(1, 1), (3, 5), (5, 2)]:
                    f = [[test_value(z, p, r) for z in row] for row in y]
                    predictor = [
                        sum(a * p0 for a, p0 in zip(row, prob, strict=True))
                        for row in f
                    ]
                    expected = sum(z * q for z, q in zip(predictor, prob, strict=True))
                    second = sum(
                        prob[i] * prob[j] * f[i][j] ** 2
                        for i, j in product(range(atoms), repeat=2)
                    )
                    error = second - sum(
                        z**2 * q for z, q in zip(predictor, prob, strict=True)
                    )
                    assert second * (average / 2) ** 2 >= y2 * expected**2
                    assert second <= (2 + 2 * dim) * error
                    count += 1
    # Pairing the two opposite signs deterministically instead of independently
    # has both marginals uniform but makes the squared distance one identically.
    opposite = [([Q(-1)], [Q(1)]), ([Q(1)], [Q(-1)])]
    assert [test_value(distance(x, y), 3, 4) for x, y in opposite] == [1, 1]
    return count


def derivative():
    count = 0
    # A scalar toy model of Y=|P+ - P-|^2/4.
    for p, r in [(3, 2), (4, 2), (7, 2), (8, 3)]:
        for x in [Q(0), Q(1, 8), Q(1, 2), Q(7, 8), Q(1)]:
            y = x * x
            g = 1 - (1 - y) ** p
            lam = min(Q(p), 1 / y) if y else Q(p)
            # Coefficients of f(y+z) by an independent binomial expansion.
            poly = [Q(0)] * (p * r + 2)
            for t in range(r + 1):
                for j in range(p * t + 1):
                    a = (
                        (-1) ** (t + j)
                        * comb(r, t)
                        * comb(p * t, j)
                        * (1 - y) ** (p * t - j)
                    )
                    poly[j] += a * y
                    poly[j + 1] += a
            assert poly[0] == test_value(y, p, r)
            for i, c in enumerate(poly[1:], 1):
                if i <= r:
                    assert abs(c) <= y * comb(i + r, i) * lam**i * g ** (r - i)
                else:
                    bound = comb(p * r + 1, i)
                    if 2 * i < p:
                        bound *= (1 - y) ** (p - i)
                    assert abs(c) <= bound
            for order in range(1, len(poly)):
                # Weighted squared derivatives for ((x+z)^2-x^2)^order at z=0.
                omega = Q(1, 10**5)
                power = sum(
                    factorial(order + k)
                    * omega ** (order + k)
                    * (comb(order, k) * (2 * x) ** (order - k)) ** 2
                    for k in range(order + 1)
                )
                bound = (4 * order * omega * y + 2 * (order * omega) ** 2) ** order
                assert 0 < power <= bound
                count += 1
    return count


def convolution(a, b):
    result = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i + j] += x * y
    return result


def evaluate(poly, x):
    return sum(c * x**i for i, c in enumerate(poly))


def activation():
    count = 0
    for n, k in product((3, 4, 6, 9), (1, 2, 3)):
        # Use U_{n-1}(x)=sum_j (-1)^j binomial(n-1-j,j) (2x)^{n-1-2j}.
        cheby = [Q(0)] * n
        for j in range((n + 1) // 2):
            i = n - 1 - 2 * j
            cheby[i] = Q((-1) ** j * comb(n - 1 - j, j) * 2**i, n)
        fourth = convolution(cheby, cheby)
        fourth = convolution(fourth, fourth)
        assert evaluate(fourth, Q(1)) == 1
        integral = sum(c / (i + 1) for i, c in enumerate(fourth))
        assert 0 < integral <= Q(2, n * n)
        factor = [-c for c in fourth]
        factor[0] += 1
        deriv = [Q(1)]
        for _ in range(k):
            deriv = convolution(deriv, factor)
        norm = sum(c / (i + 1) for i, c in enumerate(deriv))
        assert max(0, 1 - k * integral) <= norm <= 1
        assert norm > 0
        phi = [Q(0)] + [c / ((i + 1) * norm) for i, c in enumerate(deriv)]
        assert not any(phi[::2])
        assert len(phi) - 1 == 4 * k * (n - 1) + 1
        assert evaluate(phi, Q(1)) == 1
        for order in range(k):
            assert sum(c * comb(i, order) for i, c in enumerate(deriv)) == 0
        for x in [Q(0), Q(1, 2), Q(7, 8), Q(99, 100), Q(999, 1000), Q(1)]:
            value = evaluate(phi, x)
            assert 0 <= value <= 1 and 0 <= evaluate(deriv, x) <= 1
            assert 1 - value**2 <= 2 / norm * (8 * n * n) ** k * (1 - x) ** (k + 1)
            count += 1
    return count


def tensor():
    rng = np.random.default_rng(1283)
    count = 0
    for n, d in product((2, 3, 4), (1, 2, 3)):
        for _ in range(6):
            x, y = [
                a / (1.1 * np.linalg.norm(a, 2))
                for a in rng.normal(size=(2, d, d)) + 1j * rng.normal(size=(2, d, d))
            ]
            z = np.trace(x @ y.conj().T) / d
            a, b = x, y
            for _ in range(n - 1):
                a, b = np.kron(a, x), np.kron(b, y)
            measured = np.linalg.norm(a - b, "fro") ** 2 / (2 * d**n)
            loss = 1 - (
                np.linalg.norm(a, "fro") ** 2 + np.linalg.norm(b, "fro") ** 2
            ) / (2 * d**n)
            assert abs(1 - (z**n).real - loss - measured) < 1e-13
            assert abs((np.exp(2j * np.pi / n) * z) ** n - z**n) < 1e-13
            count += 1
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions before running these checks.")
    print("One-sided prediction laws", prediction())
    print("Taylor and weighted derivative comparisons", derivative())
    print("Chebyshev restoration points", activation())
    print("Tensor consistency tests", tensor())
