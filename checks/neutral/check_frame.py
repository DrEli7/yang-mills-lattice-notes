"""Deterministic integer geometry for the neutral trial and its rotation fields."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod


def leg(a, b):
    x = list(a)
    for i, end in enumerate(b):
        while x[i] != end:
            step = 1 if x[i] < end else -1
            start = tuple(x)
            x[i] += step
            yield (start if step == 1 else tuple(x), i), step


def at(x, i, length):
    y = list(x)
    y[i] += length
    return tuple(y)


def rectangle(z, i, scale):
    a = at(z, 0, 6 * scale)
    b = at(a, 1, 4 * i * scale)
    c = at(z, 1, 4 * i * scale)
    for u, v in ((z, a), (a, b), (b, c), (c, z)):
        yield from leg(u, v)


def profile(x, column, scale):
    def tent(t, a, b):
        return Fraction(max(0, scale - max(0, a * scale - t, t - b * scale)), scale)

    return (
        tent(x[0], 4, 4)
        * tent(x[1], 4 * column + 1, 4 * column + 2)
        * prod(tent(u, 1, 2) for u in x[2:-1])
        * tent(x[-1], 0, 0)
    )


def check_rectangle(scale, m, k):
    # Time is frozen at zero on the sampled spatial rectangles.
    probabilities = [Counter() for _ in range(k)]
    for z0 in product(range(scale, 2 * scale), repeat=m):
        z = z0 + (0,)
        for i in range(1, k + 1):
            signed = [Fraction(0)] * k
            visited = set()
            for edge, direction in rectangle(z, i, scale):
                assert edge not in visited
                visited.add(edge)
                probabilities[i - 1][edge] += Fraction(1, scale**m)
                x, axis = edge
                if axis == 0:
                    for j in range(1, k + 1):
                        signed[j - 1] += direction * profile(x, j, scale)
            assert signed == [-scale * int(j == i) for j in range(1, k + 1)]
    for i, p in enumerate(probabilities, start=1):
        assert sum(p.values()) == (12 + 8 * i) * scale
        assert max(p.values()) <= Fraction(1, scale ** (m - 1))
        assert sum(v * v for v in p.values()) <= Fraction(12 + 8 * i, scale ** (m - 2))


def check_stems(scale, m):
    levels = [2**j for j in range(scale.bit_length() - 1)] + [scale]
    old = [(0,) * m]
    probabilities = Counter()
    for radius in levels:
        new = list(product(range(radius, 2 * radius), repeat=m))
        stage = Counter()
        weight = Fraction(1, len(old) * len(new))
        for a, b in product(old, new):
            for edge, direction in leg(a, b):
                assert direction == 1
                stage[edge] += weight
                assert edge[0][1] < 2 * scale
        # Consecutive waypoint scales are at most a factor of four apart.
        assert max(stage.values()) <= Fraction(4 ** (m - 1), radius ** (m - 1))
        probabilities.update(stage)
        old = new
    assert sum(probabilities.values()) == Fraction(m * (3 * scale - 1), 2)
    assert max(probabilities.values()) <= 1
    return float(sum(p * p for p in probabilities.values()))


def rounded(x, r, offset):
    h = 2**r
    return ((x + offset) // h) * h


def check_rounding():
    # Couple nearest grid rounding by a common uniform integer shift, also
    # for negative inputs and pairs that straddle a multiple of the mesh.
    for x in range(-13, 14):
        for r in range(7):
            h = 2**r
            a = [rounded(x, r, offset) for offset in range(h)]
            b = [rounded(x + 1, r, offset) for offset in range(h)]
            assert sum(a) == h * x and sum(b) == h * (x + 1)
            assert sum(s != t for s, t in zip(a, b)) == 1
            if h >= 4:
                # Independent rounding can have a much larger disagreement.
                bad = sum(s != t for s, t in product(a, b))
                if x == h // 2:
                    assert bad > h


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    check_rounding()
    cases = [(3, 2), (4, 3), (2, 4)]
    for scale, dimensions in cases:
        check_rectangle(scale, dimensions, 3)
        overlap = check_stems(scale, dimensions)
        print(f"Spatial dimension {dimensions}, L={scale}, stem overlap {overlap:.7f}")
    print("Signed shifts and shared rounding checked")


if __name__ == "__main__":
    main()
