"""Exact finite checks for prediction and nonuniform precision in onewall.tex."""

from fractions import Fraction as Q
from itertools import product
from random import Random

TAU = Q(1, 128)


def mean(values, weights):
    return sum(v * p for v, p in zip(values, weights, strict=True))


def conditional(table, weights, predictor):
    """Both arguments are independent draws under one conditional law."""
    expected = [mean(row, weights) for row in table]
    avg = mean(expected, weights)
    n = len(table)
    var = sum(
        weights[i] * weights[j] * (table[i][j] - avg) ** 2
        for i, j in product(range(n), repeat=2)
    )
    projected = mean([(v - avg) ** 2 for v in expected], weights)
    error = sum(
        weights[i] * weights[j] * (table[i][j] - predictor[i]) ** 2
        for i, j in product(range(n), repeat=2)
    )
    assert all(table[i][j] == table[j][i] for i, j in product(range(n), repeat=2))
    assert var >= 2 * projected
    assert error == var - projected + mean(
        [(a - b) ** 2 for a, b in zip(predictor, expected, strict=True)], weights
    )
    assert 2 * error >= var
    return avg, var, error


def wall_checks():
    weights = [Q(2, 11), Q(3, 11), Q(6, 11)]
    # The factor two is sharp even with a nonconstant predictor.
    data = [Q(-2), Q(0), Q(3)]
    table = [[x + y for y in data] for x in data]
    _, var, error = conditional(table, weights, [x + mean(data, weights) for x in data])
    assert var == 2 * error > 0
    # A nonsymmetric table F(x,y)=x would have zero prediction error.
    assert mean([x * x for x in data], weights) > mean(data, weights) ** 2

    # Each half is a product of four good scalar contractions, with
    # an additional bad state discarded by the good-half event.
    points = [(Q(1), Q(0)), (Q(3, 5), Q(4, 5)), (Q(0), Q(-1))]
    counts = [0, 0]
    for same, p, r in product((True, False), (1, 3, 6), (1, 2, 5)):
        states = []
        for i, point in enumerate(points):
            x, y = points[0] if same else point
            radius = Q(1) - TAU * i / 8
            assert 1 - radius**2 < TAU
            states.append((radius**4 * x, radius**4 * y))
        masses = [Q(5, 6) * w for w in weights] + [Q(1, 6)]
        good = [True, True, True, False]
        probability = sum(
            masses[i] * masses[j]
            for i, j in product(range(4), repeat=2)
            if good[i] and good[j]
        )
        assert probability == Q(25, 36)
        restricted = [
            [masses[i] * masses[j] / probability for j in range(3)] for i in range(3)
        ]
        assert restricted == [[v * w for w in weights] for v in weights]
        assert min(x**2 + y**2 for x, y in states) >= 1 - 4 * TAU
        defects = [[1 - x * z - y * t for z, t in states] for x, y in states]
        mu, variance, _ = conditional(defects, weights, data)

        def cutoff(value):
            return value * (1 - (1 - value / 2) ** p) ** r

        tests = [[cutoff(value) for value in row] for row in defects]
        best = [mean(row, weights) for row in tests]
        first, second, mse = conditional(tests, weights, best)
        counts[int(mu >= 8 * TAU)] += 1
        if mu >= 8 * TAU:
            assert variance >= mu**2 / 8
            assert second * mu**2 >= variance * first**2
            assert second + first**2 <= 9 * second
        else:
            assert second + first**2 <= 5 * second + 2 * cutoff(16 * TAU) ** 2
        assert second + first**2 <= 18 * mse + 2 * cutoff(16 * TAU) ** 2
    assert min(counts) > 0
    return sum(counts)


def reflections_and_windows():
    for s in (1, 2, 16, 256):

        def theta(x, z):
            return 4 * s - z, 4 * s - x

        for x in range(-2 * s, 2 * s + 1):
            assert theta(*theta(x, 0)) == (x, 0)
            assert theta(x, 0)[0] > 0
            assert x < 4 * s < x + 8 * s
            assert sum(theta(x, 8 * s)) < 4 * s
    # A rank-one reflection form can approach the factor two.
    for t in (Q(-1, 2), Q(0), Q(1, 2), Q(999, 1000)):
        a, b = t**2, Q(1)
        assert a * b == t**2 and 1 - a <= 2 * (1 - t)
    assert 1 - a > Q(199, 100) * (1 - t)
    for rho, period in product((Q(0), Q(2, 5), Q(9, 10), Q(1)), (2, 4, 8, 16)):
        # C(k)=rho^k. Both site and link second differences are positive.
        c = [rho**i for i in range(2 * period + 3)]
        for i in range(2 * period + 1):
            assert c[i] - 2 * c[i + 1] + c[i + 2] >= 0
            assert 1 - c[i] <= i * (1 - c[1])
        for j in range(2 * period):
            left = sum(c[abs(i - j)] for i in range(period)) / period
            right = sum(c[abs(i - j)] for i in range(period, 2 * period)) / period
            large = sum(c[abs(i - j)] for i in range(2 * period)) / (2 * period)
            assert right == 2 * large - left
        n = 2 * period
        energy = sum(c[abs(i - j)] for i, j in product(range(n), repeat=2)) / n**2
        increments = [2 * (c[0] - value) for value in c]
        assert c[0] - energy == sum((n - i) * increments[i] for i in range(1, n)) / n**2
        assert c[0] - energy >= increments[period] / 8
        small = (
            sum(c[abs(i - j)] for i, j in product(range(period), repeat=2)) / period**2
        )
        diff = [Q(1 if i < period else -1, n) for i in range(n)]
        loss = sum(
            diff[i] * diff[j] * c[abs(i - j)] for i, j in product(range(n), repeat=2)
        )
        assert loss == small - energy
    axes = set()
    for x, z in (("x", "z"), ("z", "x")):
        for y, t in (("y", "t"), ("t", "y")):
            axes.update(product((x, y), (z, t)))
    assert axes == {(x, y) for x, y in product("xyzt", repeat=2) if x != y}


def precision_checks():
    rng = Random(455)
    checked = 0
    for n in range(4, 14):
        graph = [{}, {}]
        rows = [(Q(1), Q(0)), (Q(0), Q(1))]
        for v in range(2, n):
            children = {v - 1, rng.randrange(v - 1)}
            edges = {c: Q(rng.randrange(1, 8), 5) for c in children}
            graph.append(edges)
            rows.append(
                tuple(sum(w * rows[c][k] for c, w in edges.items()) for k in range(2))
            )
        squares = [x * x + y * y for x, y in rows]
        for root in (0, n // 2, n - 1):
            keep = [Q(1, 16) / sum(squares)] * n
            keep[root] += Q(1, 4) / squares[root]
            a = sum(w * x * x for w, (x, y) in zip(keep, rows, strict=True))
            b = sum(w * x * y for w, (x, y) in zip(keep, rows, strict=True))
            c = sum(w * y * y for w, (x, y) in zip(keep, rows, strict=True))
            assert a * c >= b**2 and a + c < Q(1, 2)
            # A budget larger than the inverse root norm already fails
            # on the root's own row direction.
            v0, v1 = rows[root]
            test_energy = sum(
                (w if i != root else 2 / squares[root]) * (v0 * x + v1 * y) ** 2
                for i, (w, (x, y)) in enumerate(zip(keep, rows, strict=True))
            )
            assert test_energy > squares[root]
            det = (1 - a) * (1 - c) - b**2
            r0, r1 = (1 - c + b) / det, (1 - a + b) / det
            radii = [x * r0 + y * r1 for x, y in rows]
            reverse = [w * r for w, r in zip(keep, radii, strict=True)]
            pieces = {}
            for v in reversed(range(2, n)):
                for child, p in graph[v].items():
                    pieces[v, child] = reverse[v] * p / radii[child]
                    reverse[child] += reverse[v] * p
            assert reverse[:2] == [r0 - 1, r1 - 1]
            lam = [w / r for w, r in zip(reverse, radii, strict=True)]
            assert all(0 < x <= 1 for x in lam[:2])
            for v in range(n):
                assert lam[v] == keep[v] + sum(
                    s for (_, j), s in pieces.items() if j == v
                )
                if v >= 2:
                    assert all(
                        pieces[v, j] >= lam[v] * p**2 for j, p in graph[v].items()
                    )
                    assert (
                        lam[v] * sum(p**2 / pieces[v, j] for j, p in graph[v].items())
                        == 1
                    )
            checked += 1
    return checked


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    walls = wall_checks()
    reflections_and_windows()
    graphs = precision_checks()
    print(
        f"Checked {walls} wall examples, diagonal and window identities, 12 axis pairs"
    )
    print(
        f"Checked {graphs} nonuniform precision allocations with exact rational arithmetic"
    )
