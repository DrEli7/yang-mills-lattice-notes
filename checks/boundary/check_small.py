"""Exact rational margins for SU(4), SU(5) and finite wall geometry.

Uses only Python's standard library. This file also checks the small-grid
crossing implication used to remove the finite-period error.
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import factorial


def trig_interval(x, start):
    """Taylor polynomial through degree 16 with a signed-independent error."""
    assert isinstance(x, Q) and start in (0, 1)
    value = sum((-1)**(k // 2) * x**k / factorial(k) for k in range(start, 17, 2))
    radius = abs(x)**17 / factorial(17)
    return value - radius, value + radius


def cos(x):
    return trig_interval(x, 0)


def sin(x):
    return trig_interval(x, 1)


def g4_lower(x):
    return 4 - cos(x)[1] - 3 * cos(x / 3)[1]


def g4_prime(x, side):
    return sin(x)[side] + sin(x / 3)[side]


def path_margins():
    lo, hi = Q(157, 50), Q(22, 7)
    eps = Q(1, 1000)
    # SU(5): the quadratic minorant and its two supporting lines.
    c = (Q(1, 2) - Q(10, 384)) / 4
    assert Q(11, 24) + c > Q(4, 7)
    assert Q(5, 6) + 2 * c > 1
    for slope in (Q(1), Q(1, 2)):
        intercept = 7 * slope**2 / 16
        assert 2 + c * lo**2 > slope * hi - intercept
    assert 4 * lo / 5 - Q(7, 16) - 3 * Q(7, 64) > Q("1.74")
    assert (5 - 4 * Q("0.692"))**2 < 5
    assert 5 * (1 + eps) * Q("0.692") / 2 < Q("1.74")

    # SU(4): the first interval ends before G'' changes sign.
    end = Q("1.82")
    assert g4_lower(end) > Q("1.78")
    assert Q("1.78") * 8 / 7 > Q("2.002")
    assert cos(end)[0] + cos(end / 3)[0] / 3 > Q("0.027")
    m = Q("1.59")
    h = (Q("4.71") - 2 * m) / 3
    assert h == Q("0.51") and 3 * lo / 2 == Q("4.71")
    assert Q(24, 7) * g4_lower(h) + g4_lower(m) > Q("2.015")
    for side in (0, 1):
        derivative = g4_prime(m, side) - Q(16, 7) * g4_prime(h, 1 - side)
        assert abs(derivative) < Q("0.003")
    assert Q("2.015") - Q("0.003") * m > Q("2.002")

    # For a <= m <= b, use the minimum vertical cost at a and
    # the heavy terms evaluated at b. Compare before taking square roots.
    rows = [
        ("1.82", "1.87", "1.776", "0.237"),
        ("1.87", "1.94", "1.855", "0.174"),
        ("1.94", "2.05", "1.923", "0.094"),
    ]
    left = end
    for row in rows:
        a, b, vertical, heavy = map(Q, row)
        assert a == left
        left = b
        a_lo, a_hi = -cos(a)[1], -cos(a)[0]
        b_hi = cos(a / 3)[1]
        assert a_lo > 0 and (a_hi + b_hi)**3 < a_lo * (4 - vertical)**2
        assert Q(24, 7) * g4_lower((Q("4.71") - 2 * b) / 3) > heavy
        assert vertical + heavy > Q("2.002")
    assert left == Q("2.05")
    a_lo, a_hi = -cos(left)[1], -cos(left)[0]
    assert a_lo > 0 and a_hi + cos(left / 3)[1] < 4 * a_lo * Q("0.82")**2
    assert cos((hi - left) / 3)[0] > Q("0.93")
    assert (Q(7, 2) + g4_lower(2 * left - hi)) / 2 > Q("2.03")
    print("SU(4) path lower bounds exceed 2.002, SU(5) exceeds 1.74.")


def recovery():
    lam = Q(8, 7)
    r = 2 + 3 / lam
    assert r == Q(37, 8)
    # SU(4) endpoint, SU(5) endpoint and nonzero index cases.
    assert (2 + 3 * (1 - Q(1, 2))) / 4 == Q(7, 8)
    assert 2 < ((6 - 5 * Q("0.634")) / 2)**2
    assert 2 > ((6 - 5 * Q("0.65")) / 2)**2
    assert (5 - 4 * Q("0.65"))**2 > 5
    assert Q("0.634") > Q(4, 5) * Q("0.692")
    assert Q(1001, 1000) * Q("0.692") / 2 < Q("0.347")
    bound = Q("0.292")
    assert r * (Q("0.5005") - Q(7, 16)) < bound
    assert r * (Q("0.347") - Q("0.317")) < Q("0.14")
    assert Q(8, 27) * bound < Q("0.42")**2 * (1 - bound)**2
    assert Q(2, 3) - Q("0.3") < Q("0.42")
    assert 1 - Q("0.21") * r == Q(23, 800)
    assert Q(800, 23) / 1000 < Q(1, 20)
    # Squared triangle comparison using Cauchy-Schwarz.
    assert 4 * (Q(1, 20) + 3 * Q(1, 2000)) < Q(4, 5)
    print("Both center-cost recoveries and vertical label margins verified.")


def charge_counts(size):
    """Count every donor face and link on a periodic xy wall."""
    assert size % 6 == 0
    charges = Counter()
    local = Counter()

    def pay(kind, x, y, units=2):
        # One unit is half of a plaquette or link cost.
        charges[kind, x % size, y % size] += units
        local[kind, x % size, y % size] += units

    def circuit(i, j):
        vertices = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1), (i, j)]
        for (a, b), (c, d) in zip(vertices, vertices[1:]):
            yield ("x" if a != c else "y", min(a, c) % size, min(b, d) % size)

    for x, row in product(range(size), range(size // 3)):
        local.clear()
        y = 3 * row + 1
        pay("xy0", x, y)
        for i in (x, x + 1):
            pay("Vy", i, y, 1)
            pay("yk", i, y, 1)
        for j in (y, y + 1):
            pay("Vx", x, j)
            pay("xk", x, j)
        pay("xy1", x, y)
        for j, outer in [(y - 1, y - 1), (y + 1, y + 2)]:
            pay("xy0", x, j)
            pay("Vx", x, outer, 1)
            for i in (x, x + 1):
                pay("Vy", i, j, 1)
        # Independent local check by walking the actual square boundaries.
        expected = Counter({("xy0", x, y): 2, ("xy1", x, y): 2})
        core = set(circuit(x, y))
        for axis, i, j in core:
            units = 2 if axis == "x" else 1
            expected["V" + axis, i, j] += units
            expected[axis + "k", i, j] += units
        for delta in (-1, 1):
            expected["xy0", x, (y + delta) % size] += 2
            neighbors = set(circuit(x, y + delta)) - core
            assert len(neighbors) == 3
            for axis, i, j in neighbors:
                expected["V" + axis, i, j] += 1
        assert local == expected
    assert all(v == 2 for v in charges.values())
    for kind, x, y in product(("xy0", "Vx", "Vy"), range(size), range(size)):
        assert charges[kind, x, y] == 2
    assert sum(Q(1, c) for c in (1, Q(1, 2), Q(1, 2), Q(1, 2))) == 7
    assert sum(Q(1, c) for c in (1, 1, 1, Q(1, 2), Q(1, 2))) == 7


def small_crossings():
    """Test the crossing alternative directly for every coloring of a 4 by 4 box."""
    full = (1 << 16) - 1
    top, bottom, left, right = 0x000F, 0xF000, 0x1111, 0x8888

    def reaches(occupied, start, end, diagonal):
        reached = start & occupied
        while reached:
            if reached & end:
                return True
            horizontal = ((reached & ~left) >> 1) | ((reached & ~right) << 1)
            vertical_source = reached | horizontal if diagonal else reached
            grown = (reached | horizontal | (vertical_source << 4) | (vertical_source >> 4)) & occupied
            if grown == reached:
                return False
            reached = grown
        return False

    for good in range(full + 1):
        good_crossing = reaches(good, top, bottom, False)
        bad_crossing = reaches(full ^ good, left, right, True)
        assert good_crossing != bad_crossing
    print("All 65536 colorings pass the planar 4 by 4 crossing test.")


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    path_margins()
    recovery()
    for size in (6, 12, 18, 30):
        charge_counts(size)
    print("Periodic donor counts checked at four sizes.")
    small_crossings()


if __name__ == "__main__":
    main()
