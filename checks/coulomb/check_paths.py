"""Check geometry of the paths and the use of a shared random height."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import prod
from random import Random


def move(point, direction):
    values = list(point)
    values[abs(direction) - 1] += 1 if direction > 0 else -1
    return tuple(values)


def ordered(point):
    return [
        axis if value > 0 else -axis
        for axis, value in enumerate(point, 1)
        for _ in range(abs(value))
    ]


def ordered_reduction(radius):
    # Append one edge. Track both the individual swaps and whole straight runs.
    count = 0
    for vertex in product(range(-radius, radius + 1), repeat=3):
        for last in (-3, -2, -1, 1, 2, 3):
            target = move(vertex, last)
            if max(map(abs, target)) > radius:
                continue
            path = ordered(vertex) + [last]
            i = len(path) - 1
            crossed = Counter()
            while i and abs(path[i - 1]) > abs(last):
                crossed[path[i - 1]] += 1
                path[i - 1], path[i] = path[i], path[i - 1]
                i -= 1
                cursor = (0, 0, 0)
                for direction in path:
                    cursor = move(cursor, direction)
                    assert max(map(abs, cursor)) <= radius
                assert cursor == target
            if i and path[i - 1] == -last:
                del path[i - 1 : i + 1]
            assert len(crossed) <= 2 and all(v <= radius for v in crossed.values())
            assert path == ordered(target)
            count += 1
    assert count == 12 * radius * (2 * radius + 1) ** 2
    return count


def pieces(n, b, levels):
    assert 1 <= n <= b**levels and b >= 2 and b % 2 == 0
    if n == b**levels:
        return [(n, 1)]
    s = 1
    while s * b <= n:
        s *= b
    step = max(1, s // b)
    length = ((n + step - 1) // step) * step
    main, tail = divmod(length, s)
    assert tail % step == 0
    parts = []
    for size, digit in ((s, main), (step, tail // step)):
        if digit % 2:
            parts.append((size, 1))
        if digit >= 2:
            parts.append((size, digit - digit % 2))
    return parts


def rounding():
    rng = Random(31229)
    count = 0
    maximum = 0
    for b, levels in ((4, 7), (6, 5), (8, 5), (16, 4), (2**19, 16)):
        end = b**levels
        lengths = set(range(1, min(end, 20000) + 1))
        lengths.update(rng.randint(1, end) for _ in range(1200))
        lengths.update(end - i for i in range(10))
        for j in range(levels + 1):
            lengths.update(v for v in (b**j - 1, b**j, b**j + 1) if 1 <= v <= end)
        for n in lengths:
            parts = pieces(n, b, levels)
            assert 1 <= len(parts) <= 4
            length = sum(size * digit for size, digit in parts)
            assert n <= length <= end and b * (length - n) <= n
            for size, digit in parts:
                assert digit == 1 or (2 <= digit <= b and digit % 2 == 0)
                while size > 1:
                    size, rem = divmod(size, b)
                    assert not rem
            maximum = max(maximum, len(parts))
            count += 1
    assert maximum == 4
    # A single rounded-up even digit can miss the required relative spacing.
    b = 16
    n = b + 1
    assert b * (2 * b - n) > n
    return count


def positive_edges(left, right):
    x, y, z = left
    a, b, h = right
    assert x <= a <= x + 1 and y <= b <= y + 1 and z <= h <= z + 1
    if a > x:
        yield (x, y, z, 1)
    if b > y:
        yield (a, y, z, 2)
    if h > z:
        yield (a, b, z, 3)


def energy(counts, mass):
    return Q(sum(v * v for v in counts.values()), mass * mass)


def extension(n, k):
    assert 1 <= n < k
    fan = Counter()
    endpoints = Counter()
    law = [range(1, n + 1)] * 2 + [range(1, k + 1)] * 2
    mass = prod(map(len, law))
    for a, b, x, y in product(*law):
        v = (a, b, n)
        for i in range(1, k + 1):
            w = (a + i * x // k, b + i * y // k, n + i)
            fan.update(positive_edges(v, w))
            v = w
        assert v == (a + x, b + y, n + k)
        endpoints[v[:2]] += 1
    assert max(endpoints.values()) * k**2 <= mass
    layers = Counter()
    for (_, _, z, _), value in fan.items():
        assert n <= z < n + k and value * z**2 <= 16 * mass
        layers[z] += value
    assert max(layers.values()) <= 3 * mass
    assert energy(fan, mass) <= Q(12, n)

    up = Counter()
    radial = Counter()
    ordered_return = Counter()
    for (x, y), value in endpoints.items():
        for z in range(n + k, 3 * k - 1):
            heights = 3 * k - max(z + 1, 2 * k)
            assert 1 <= heights <= k
            up[x, y, z, 3] += heights * value
        # Both returns are computed on one plane, before averaging in h.
        a, b = x, y
        seen = set()
        for i in reversed(range(n + k)):
            xx, yy = i * x // (n + k), i * y // (n + k)
            assert 0 <= a - xx <= 1 and 0 <= b - yy <= 1
            if xx != a:
                seen.add((xx, b, 1))
            if yy != b:
                seen.add((xx, yy, 2))
            a, b = xx, yy
        assert a == b == 0 and len(seen) == x + y
        for edge in seen:
            radial[edge] += value
        for i in range(x):
            ordered_return[i, y, 1] += value
        for i in range(y):
            ordered_return[0, i, 2] += value

    assert energy(up, mass * k) <= Q(2, k)
    conditional = Counter()
    for (x, y, axis), value in radial.items():
        radius = max(x + (axis == 1), y + (axis == 2))
        assert 1 <= radius <= n + k and radius * value <= 16 * mass
        conditional[radius] += 1
    assert all(number <= 4 * radius for radius, number in conditional.items())
    last = energy(radial, mass) / k
    assert last <= Q(16 * (n + k).bit_length(), k)
    # The ordered return alone can cost a constant even after averaging.
    bad = energy(ordered_return, mass) / k
    assert bad >= Q(1, 3)
    return mass, last, bad


def connector(n, k, h, start, a, b, x, y):
    # A simple initial path deliberately retraces one edge in the extension
    # when both first horizontal shifts vanish. It tests geometry only.
    v = (0, 0, 0)
    vertices = [v]
    for direction in [3] * (n + 1) + ordered((a, b, 0)) + [-3]:
        v = move(v, direction)
        vertices.append(v)
    assert len(set(vertices)) == len(vertices)
    assert max(max(map(abs, p)) for p in vertices) <= 8 * n
    first = len(vertices) - 1
    targets = [(a + i * x // k, b + i * y // k, n + i) for i in range(1, k + 1)]
    targets.append((a + x, b + y, h))
    targets.extend(
        (i * (a + x) // (n + k), i * (b + y) // (n + k), h)
        for i in reversed(range(n + k))
    )
    for target in targets:
        for direction in ordered(tuple(t - p for t, p in zip(target, v, strict=True))):
            v = move(v, direction)
            vertices.append(v)
        assert v == target
    assert v == (0, 0, h) and len(vertices) - 1 - first <= 9 * k
    assert all(z >= n and 0 <= i <= n + k for i, _, z in vertices[first:])
    # The right source points inwards, the left one along positive x.
    sign = -1 if start else 1
    vertices = [(start + sign * i, j, z) for i, j, z in vertices]
    edges = [tuple(sorted(edge)) for edge in zip(vertices, vertices[1:])]
    assert len(set(edges[first:])) == len(edges) - first
    repeats = set(edges[:first]).intersection(edges[first:])
    assert all(min(v[2] for v in edge) >= n for edge in repeats)
    assert max(Counter(edges).values()) <= 2
    return edges


def paired(n, k):
    length = 2 * max(8 * n, n + k) + 1
    square, fan = range(1, n + 1), range(1, k + 1)
    draws = list(product(square, square, fan, fan))
    marginals = Counter()
    counts = Counter()
    used = Counter()
    for h in range(2 * k, 3 * k):
        left = [connector(n, k, h, 0, *args) for args in draws]
        right = [connector(n, k, h, length, *args) for args in draws]
        for path in left + right:
            marginals.update(path)
        for p, q in product(left, right):
            assert p[-1][0] == (0, 0, h)
            assert (length, 0, h) in q[-1]
            assert not set(p).intersection(q)
            counts.update(p + q)
            used.update(set(p + q))
    assert all(counts[e] == len(draws) * value for e, value in marginals.items())
    assert counts.keys() == used.keys() and any(counts[e] > used[e] for e in counts)
    mass = k * len(draws) ** 2
    # Horizontal raw edges in the selected planes cost twice the other ones.
    planar = Counter(
        {e: v for e, v in counts.items() if 2 * k <= e[0][2] == e[1][2] < 3 * k}
    )
    assert planar and all(v <= mass // k for v in planar.values())
    assert energy(counts, mass) == energy(marginals, k * len(draws))
    assert energy(counts, mass) + energy(planar, mass) > energy(used, mass)
    return mass


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions before running these checks.")
    print(
        "Single-edge ordered reductions", sum(map(ordered_reduction, (1, 2, 4, 6, 8)))
    )
    print("Lengths rounded to at most four roots", rounding())
    cases = [(1, 4), (2, 8), (3, 12), (4, 20), (2, 40), (2, 64)]
    results = [extension(*case) for case in cases]
    assert results[-1][1] * 3 < results[-1][2]
    print("Initial draws for plane connectors", sum(x[0] for x in results))
    print("Return energies at K=64", *(round(float(v), 7) for v in results[-1][1:]))
    print("Pairs sharing the same height", paired(1, 3) + paired(2, 4))
