"""Exact checks for splitting Gaussian exponents across a directed acyclic graph."""

from fractions import Fraction as Q
from random import Random


def solve(matrix, rhs):
    """Solve a nonsingular rational system by elimination."""
    rows = [row + [r] for row, r in zip(matrix, rhs, strict=True)]
    n = len(rows)
    for i in range(n):
        pivot = next(j for j in range(i, n) if rows[j][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for j in range(n):
            if j != i:
                rows[j] = [a - rows[j][i] * b for a, b in zip(rows[j], rows[i], strict=True)]
    return [row[-1] for row in rows]


def dot(xs, ys):
    return sum(x * y for x, y in zip(xs, ys, strict=True))


def allocation(graph, n_inputs):
    assert n_inputs > 0
    assert all(not row for row in graph[:n_inputs])
    assert all(row and all(c < v and p > 0 for c, p in row.items())
               for v, row in enumerate(graph) if v >= n_inputs)

    # T by forward recurrence, followed by an independent enumeration of paths.
    t = [[Q(i == j) for j in range(n_inputs)] for i in range(n_inputs)]
    for row in graph[n_inputs:]:
        t.append([sum(p * t[c][i] for c, p in row.items()) for i in range(n_inputs)])
    for v in range(len(graph)):
        masses = [Q(0)] * n_inputs
        stack = [(v, Q(1))]
        while stack:
            c, weight = stack.pop()
            if c < n_inputs:
                masses[c] += weight
            else:
                stack.extend((j, weight * p) for j, p in graph[c].items())
        assert masses == t[v]

    cols = list(zip(*t, strict=True))
    gram = [[dot(x, y) for y in cols] for x in cols]
    # The maximum absolute row sum bounds the spectral radius here.
    b0 = 2 * max(map(sum, gram))
    keep = 1 / b0
    matrix = [[Q(i == j) - g / b0 for j, g in enumerate(row)]
              for i, row in enumerate(gram)]
    raw = solve(matrix, [Q(1)] * n_inputs)
    assert all(x >= 1 and dot(row, raw) == b0 * (x - 1)
               for x, row in zip(raw, gram, strict=True))

    r = [dot(row, raw) for row in t]
    w = [keep * x for x in r]
    shares = {}
    for v in reversed(range(n_inputs, len(graph))):
        for c, p in graph[v].items():
            shares[v, c] = w[v] * p / r[c]
            w[c] += w[v] * p
    assert w[:n_inputs] == [keep * dot(col, r) for col in cols]
    lam = [y / x for x, y in zip(r, w, strict=True)]
    assert all(keep <= x <= 1 for x in lam[:n_inputs])
    for c, total in enumerate(lam):
        assert total == keep + sum(x for (_, i), x in shares.items() if i == c)
    for v in range(n_inputs, len(graph)):
        row = graph[v]
        assert all(shares[v, c] >= lam[v] * p**2 for c, p in row.items())
        # The dual norm identity verifies sharp weighted Cauchy for each row.
        assert lam[v] * sum(p**2 / shares[v, c] for c, p in row.items()) == 1
        u = {c: Q((-1) ** c * (c + 1), 5) for c in row}
        assert lam[v] * sum(p * u[c] for c, p in row.items()) ** 2 <= sum(
            shares[v, c] * u[c] ** 2 for c in row
        )
    return keep, shares


def check_powers():
    """Check strict exponent margins at the largest value of a."""
    a = Q(1, 32768)
    assert 500 + 260 < 1000                   # rescaled Taylor series
    assert 150 * a - Q(1, 2) + 260 * a < -600 * a
    assert 2000 * a + 150 * a - Q(1, 2) < -2 * a
    assert 2 * (2000 + 101 + 151) == 4504
    assert 4504 + 352 == 4856
    assert -Q(1, 2) + 4856 * a < -Q(1, 3)
    assert -1 + 9008 * a < -Q(1, 3)
    assert (300 - 2) * a > max(200 * a, 8 * a, 2 * a)
    assert Q(1, 5) - 120 * a > max(200 * a, 4 * a)
    # log(2) > 2/3 by Jensen's inequality for the integral of 1/x.
    assert Q(2, 3) - 5 * Q(1, 32)**2 > Q(1, 2)


def check_small_operations():
    """Reconstruct the special exponents from the input and graph data."""
    a = Q(1, 1024)
    graph, n, weight, keep, smooth, word = 2, 45, 70, 120, 3, 50
    delta, error, tail = 2, 8, 4
    # These are powers of beta^a. Strict comparisons absorb fixed constants.
    assert 100 < keep                        # allocation on the inputs
    assert smooth > delta                    # differentiated activation
    word_expanded = word + smooth + 1
    raw = word_expanded + 1
    assert (word_expanded, raw) == (54, 55)
    inverse_scale = (keep + 2 * weight) // 2
    assert 2 * inverse_scale == keep + 2 * weight
    saved = inverse_scale - weight
    scaled = raw + inverse_scale
    assert (inverse_scale, saved, scaled) == (130, 60, 185)
    # Check both coefficients of the affine majorant in Taylor degree j.
    for j in (2, 3):
        assert raw * j + weight + inverse_scale * (j - 1) == scaled * j - saved

    degree = 48
    radius = degree // 2
    assert 2 * radius == degree
    half = Q(1, 2)
    assert (radius + inverse_scale + 180) * a < half
    assert (scaled + radius) * a < half
    derivative_shift = 2 * scaled - saved
    assert derivative_shift == 310
    assert (derivative_shift + radius + delta) * a < half

    shifted = scaled + 1
    s0 = radius + 1
    row = 24
    assert (shifted, s0) == (186, 25)
    assert Q(n + delta, 2) < row
    ratio = shifted + row + s0
    assert ratio * a < half
    remainder = 2 * ratio - saved
    linear = n + delta // 2 + s0
    cross, square = remainder + linear, 2 * remainder
    assert (remainder, linear, cross, square) == (410, 71, 481, 820)
    margins = (half - cross * a - Q(1, 64), 1 - square * a - Q(1, 64))
    assert margins == (Q(15, 1024), Q(188, 1024))
    assert min(margins) > 0
    # Charging all inverse scales at the worst rate destroys this estimate.
    assert -half + (cross + saved) * a > 0
    assert degree - delta > max(n, graph, error)
    assert Q(1, 5) - keep * a > max(n, graph, tail) * a
    assert error > tail
    print(f"Special packet margins at a={a}: {margins[0]}, {margins[1]}.")


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    check_powers()
    check_small_operations()
    # Two later operations cannot both claim the entire same input Gaussian.
    graph = [{}, {0: Q(1)}, {0: Q(1)}]
    assert sum(row.get(0, 0)**2 for row in graph[1:]) > 1
    keep, shares = allocation(graph, 1)
    assert 2 * keep == sum(shares.values()) and 3 * keep <= 1

    rng = Random(30127)
    cases = edges = 0
    for n_inputs in range(1, 6):
        for _ in range(20):
            graph = [{} for _ in range(n_inputs)]
            for v in range(n_inputs, n_inputs + rng.randint(4, 11)):
                subset = rng.sample(range(v), rng.randint(1, min(v, 4)))
                graph.append({c: Q(rng.randint(1, 10), 8) for c in subset})
            _, shares = allocation(graph, n_inputs)
            cases += 1
            edges += len(shares)
    print(f"Exact exponent allocation: {cases} seeded graphs, {edges} edges.")
    print("Shared-input control and rational exponent comparisons passed.")


if __name__ == "__main__":
    main()
