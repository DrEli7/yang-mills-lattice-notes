"""Exact vertex and constant certificate for the sign-gauge bound in dual.tex."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations
from math import comb

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


@dataclass(frozen=True)
class Field:
    """a + b sqrt(2), with rational coefficients."""

    a: Q = Q(0)
    b: Q = Q(0)

    def __post_init__(self):
        object.__setattr__(self, "a", Q(self.a))
        object.__setattr__(self, "b", Q(self.b))

    def __add__(self, other):
        v = convert(other)
        return Field(self.a + v.a, self.b + v.b)

    __radd__ = __add__

    def __neg__(self):
        return Field(-self.a, -self.b)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        v = convert(other)
        return Field(self.a * v.a + 2 * self.b * v.b, self.a * v.b + self.b * v.a)

    __rmul__ = __mul__

    def __truediv__(self, other):
        v = convert(other)
        return self * Field(v.a, -v.b) * (1 / (v.a**2 - 2 * v.b**2))

    def __pow__(self, n):
        assert isinstance(n, int) and n >= 0
        value = Field(1)
        for _ in range(n):
            value *= self
        return value

    def sign(self):
        a, b = self.a, self.b
        if a * b < 0:
            return 1 if (a * a > 2 * b * b) == (a > 0) else -1
        return int(a + b > 0) - int(a + b < 0)


def convert(number):
    return number if isinstance(number, Field) else Field(number)


A = Field(-1, 1)
ROWS = [
    (1, 0, 0, 0),
    (-1, 0, 0, A),
    (0, 0, 1, 0),
    (0, 1, -1, 0),
    (-2 * A, 1, 0, A**2),
    (-3 * A**2, 0, 1, 2 * A**3),
    (-3, 0, -1, A**3 + 3 * A),
    (-Q(1, 4), -1, 0, A**2 + A / 4),
]
ROWS = [tuple(map(convert, r)) for r in ROWS]
TABLE = {
    "457": (587, 368, 276, 130, 2649),
    "478": (597, 356, 278, 168, 2667),
    "148": (512, 237, 353, 440, 2722),
    "368": (553, 365, 254, 314, 2724),
    "356": (500, 390, 288, 207, 2741),
    "138": (477, 301, 301, 477, 2760),
    "345": (450, 388, 314, 217, 2773),
    "134": (353, 353, 353, 353, 2824),
}


def det(matrix):
    (a, b, c), (d, e, f), (g, h, i) = matrix
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def vertex(triple):
    rows = [ROWS[int(i) - 1] for i in triple]
    divisor = det([r[:3] for r in rows])
    if not divisor.sign():
        return None
    point = tuple(
        det([r[:j] + (-r[3],) + r[j + 1 : 3] for r in rows]) / divisor for j in range(3)
    )
    signs = [
        sum(x * y for x, y in zip(point + (1,), r, strict=True)).sign() for r in ROWS
    ]
    assert all(signs[int(i) - 1] == 0 for i in triple)
    return point if min(signs) >= 0 else None


def probabilities(point):
    x, y, z = point
    p = tuple(
        v / 8
        for v in (
            1 + 3 * x + 3 * y + z,
            1 + x - y - z,
            1 - x - y + z,
            1 - 3 * x + 3 * y - z,
        )
    )
    assert all(v.sign() > 0 for v in p)
    assert sum(comb(3, j) * v for j, v in enumerate(p)) == Field(1)
    return p


def check_vertices():
    triples = list(combinations("12345678", 3))
    points = {u for t in triples if (u := vertex(t)) is not None}
    assert len(triples) == 56
    assert points == {vertex(t) for t in ["256", *TABLE]} and len(points) == 9
    first = vertex("256")
    assert first == (A, A**2, A**3)
    for j, p in enumerate(probabilities(first)):
        assert p == (1 + A) ** (3 - j) * (1 - A) ** j / 8
    for t, row in TABLE.items():
        for p, k in zip(probabilities(vertex(t)), row[:4], strict=True):
            assert (10**6 * p - k * k).sign() >= 0
        assert sum(comb(3, j) * row[j] for j in range(4)) == row[4] >= 2649
    print(
        f"Checked {len(triples)} triples, {len(points)} vertices and 32 square comparisons."
    )


def check_constants():
    assert (A - Q(1, 4)).sign() > 0 and (Q(1, 4) - A**2).sign() > 0
    assert 2 * A + 5 * A**4 + 2 * A**5 == 4 * (1 + A) * A**2 + A**4 == Field(1)
    assert (3 - (2 + 8 * A**3 + 10 * A**4)).sign() > 0
    assert (A**3 + 3 * (A - Q(1, 4)) - Q(1, 4)).sign() > 0
    assert ((1 - 3 * A + 2 * A**2) / 8 - Q(1, 80)).sign() > 0
    # Enclose sqrt(1-A^2) directly with dyadic rational endpoints.
    lo, hi = Q(0), Q(1)
    for _ in range(36):
        mid = (lo + hi) / 2
        if (1 - A**2 - mid**2).sign() > 0:
            lo = mid
        else:
            hi = mid
    floor = Q(69698, 10000)
    assert floor < (1 + lo) ** 3 < (1 + hi) ** 3 < Q(697, 100) < Q(2649, 1000) ** 2
    # Positive terms of log((1+z)/(1-z)) give a strict lower bound.
    b = Q(102, 100)
    z = (floor - b) / (floor + b)
    assert 0 < z < 1
    bound = 2 * sum(z**j / j for j in range(1, 60, 2))
    assert bound > 192 * Q(316, 1000) ** 4
    assert 2 * 12 * 8 == 12 * 16 == 192 and 192 * 2**4 == 3072
    assert 41 * (b - 1) ** 2 == Q(41, 2500) < b - 1
    print("Certified 6.9698 < B < 6.97, sector floor, window and stability constants.")


if __name__ == "__main__":
    check_constants()
    check_vertices()
