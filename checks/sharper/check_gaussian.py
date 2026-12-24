"""Check the completed square and the coordinate cutoff with exact coefficients."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import factorial
from random import Random

import numpy as np


def sumsq(x):
    return sum(t * t for t in x)


def dot(x, y):
    return sum(t * u for t, u in zip(x, y, strict=True))


def square():
    rng = Random(1201)
    count = 0
    for k in (3, 4, 5, 9):
        r = Q(1, k)
        delta = r**2
        for _ in range(72):
            x, y, a = (
                (Q(rng.randint(-9, 9), 25), Q(rng.randint(-9, 9), 25)) for _ in range(3)
            )
            assert sumsq(a) <= (1 - 2 * delta) ** 2
            u = [r * t for t in x]
            v = [r * t for t in y]
            j, j_other = (z[0] ** 2 / 2 - z[0] * z[1] for z in (u, v))
            original = (1 - delta) * dot(x, y) - (dot(a, x) + j) * (dot(a, y) + j_other)
            linear = (1 - 3 * delta) * dot(x, y) - dot(a, x) * dot(a, y)
            sq = dot(
                [u[i] - a[i] * j / r for i in range(2)],
                [v[i] - a[i] * j_other / r for i in range(2)],
            )
            remainder = -(1 + sumsq(a) / delta) * j * j_other
            assert original == linear + sq + dot(u, v) + remainder
            if remainder != 0:
                assert original != linear + sq + dot(u, v) - remainder
            count += 1
    return count


def expand(exponent, m):
    """Direct exponential with degree m per coordinate in each argument."""
    result = defaultdict(Q)
    result[(0, 0, 0, 0)] = Q(1)
    term = dict(result)
    for step in range(1, 2 * m + 1):
        nxt = defaultdict(Q)
        for powers, coeff in term.items():
            for alpha, weight in exponent.items():
                index = tuple(i + j for i, j in zip(powers, alpha, strict=True))
                if max(index) <= m:
                    nxt[index] += Q(coeff * weight, step)
        for index, value in nxt.items():
            result[index] += value
        term = nxt
        if not term:
            break
    return {k: v for k, v in result.items() if v}


def pd(a):
    """Exact elimination of a symmetric matrix with positive pivots."""
    while a:
        assert [list(row) for row in zip(*a, strict=True)] == a
        if a[0][0] <= 0:
            return False
        tail = a[0][1:]
        a = [
            [x - row[0] * y / a[0][0] for x, y in zip(row[1:], tail, strict=True)]
            for row in a[1:]
        ]
    return True


def polynomial(m):
    # U has two coordinates. The nonlinear output has one coordinate.
    # Choose delta=1/16, L=(1/3,1/4) and J(U)=(U1^2 + U1 U2 - 2 U2^2)/10^4.
    factor = 1 + 16 * (Q(1, 9) + Q(1, 16))
    j = {(2, 0): Q(1, 10000), (1, 1): Q(1, 10000), (0, 2): Q(-2, 10000)}
    d = {a + b: -factor * x * y for a, x in j.items() for b, y in j.items()}
    assert sum(map(abs, d.values())) * (100 * m) ** 2 < Q(1, 2)
    bilinear = {(1, 0, 1, 0): 1, (0, 1, 0, 1): 1}
    coeff = expand(bilinear | d, m)
    extra = expand(d, m)
    indices = list(product(range(m + 1), repeat=2))

    def matrix(c):
        return [[c.get(i + j, Q(0)) for j in indices] for i in indices]

    assert pd(matrix(coeff))
    assert not pd(matrix(expand({z: -v for z, v in bilinear.items()}, m)))
    assert (m, m, m, m) in coeff  # A total-degree cutoff would drop this term.
    shifts = defaultdict(Q)
    for alpha, c in extra.items():
        a, b = alpha[:2], alpha[2:]
        k = [max(i, j) for i, j in zip(a, b, strict=True)]
        for r in range(m - k[0] + 1):
            for s in range(m - k[1] + 1):
                index = a[0] + r, a[1] + s, b[0] + r, b[1] + s
                fac = factorial(r) * factorial(s)
                shifts[index] += c / fac
                for x, y in (a, b):
                    assert factorial(x + r) * factorial(y + s) <= fac * m ** (x + y)
    assert all(isinstance(c, Q) for c in shifts.values())
    assert coeff == {z: c for z, c in shifts.items() if c}
    # Evaluate the shifted exponential formula independently with rational numbers.
    x = Q(1, 41), Q(-1, 35)
    y = Q(-1, 40), Q(-1, 46)

    def at(alpha):
        return x[0] ** alpha[0] * x[1] ** alpha[1] * y[0] ** alpha[2] * y[1] ** alpha[3]

    def partial(i, degree):
        return sum((x[i] * y[i]) ** s / factorial(s) for s in range(degree + 1))

    direct = sum(at(alpha) * value for alpha, value in coeff.items())
    grouped = sum(
        value
        * at(alpha)
        * partial(0, m - max(alpha[0], alpha[2]))
        * partial(1, m - max(alpha[1], alpha[3]))
        for alpha, value in extra.items()
    )
    assert direct == grouped and direct > 0
    return len(indices)


def cutoff_control():
    def partial(x, m):
        return sum(x**i / factorial(i) for i in range(m + 1))

    for m in (3, 5, 9, 63, 127, 255):
        assert partial(Q(-2 * m), m) < 0
        assert partial(Q(-m, 1024), m) > 0


def allocation():
    # Inputs 0 and 1 are used by overlapping blocks. Blocks have two pieces of
    # reserve. The mean at 5 consumes conditional averages 3 and 4 exactly.
    graph = [
        {},
        {},
        {0: 1, 1: 1},
        {0: Q(1, 3), 2: 1},
        {1: Q(2, 3), 2: 1},
        {3: Q(1, 2), 4: Q(1, 2)},
        {5: Q(21, 20)},
    ]
    t = np.zeros((len(graph), 2), dtype=object)
    t[:2] = np.eye(2, dtype=int)
    for v in range(2, len(graph)):
        t[v] = sum(x * t[c] for c, x in graph[v].items())
    d = np.array([Q(1, 50), Q(1, 60), Q(1, 70), 0, 0, 0, Q(1, 10)], dtype=object)
    a = np.eye(2, dtype=int) - t.T @ np.diag(d) @ t
    assert pd(a.tolist())
    det = a[0, 0] * a[1, 1] - a[1, 0] * a[0, 1]
    r = t @ np.array([a[1, 1] - a[0, 1], a[0, 0] - a[1, 0]], dtype=object) / det
    z = d * r
    budget = {}
    for v in reversed(range(len(graph))):
        for c, x in graph[v].items():
            z[c] += x * z[v]
            budget[v, c] = z[v] * x / r[c]
    lam = z / r
    assert all(0 < x <= 1 for x in lam[:2])
    for c in range(3):
        keys = [key for key in budget if key[1] == c]
        d[c] /= 2
        for key in keys:
            budget[key] += d[c] / len(keys)
    for c in range(len(graph)):
        assert lam[c] == d[c] + sum(x for (_, j), x in budget.items() if j == c)
    assert d[-1] == Q(1, 10)
    ratios = [
        lam[v] * sum(x * x / budget[v, c] for c, x in graph[v].items())
        for v in range(2, len(graph))
    ]
    assert all(0 < x <= 1 for x in ratios)
    assert min(ratios) < 1 and max(ratios) == 1
    assert not pd((np.eye(2, dtype=int) - 20 * t.T @ np.diag(d) @ t).tolist())
    return len(budget)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions before running these checks.")
    cutoff_control()
    print("Six negative total-degree controls passed")
    print("Exact square identities", square())
    print("Positive box coefficient matrices", [polynomial(m) for m in (2, 3, 4, 5)])
    print("Nonuniform Gaussian allocation edges", allocation())
