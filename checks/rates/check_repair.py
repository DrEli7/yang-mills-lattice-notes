"""Check the two-exponential repair of the logarithmic secant bounds."""

from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
from itertools import combinations

if not __debug__:
    raise SystemExit("Run with assertions enabled.")

getcontext().prec = 120


def det(a):
    x, y, z = a
    return x * z - y * y


def correction():
    kappa, err, a, b = Q(19, 20), Q(9, 5), Q(11, 10), Q(6, 5)
    assert 4 * kappa > 2 * kappa > err
    assert kappa + err == Q(11, 4) > a + b == Q(23, 10)
    assert kappa < 1 < a < b < err
    # An independent finite sum with unequal weights and a repeated atom.
    nodes = [(7, Q(1, 2)), (3, Q(1, 3)), (5, Q(1, 2)), (2, Q(4, 5))]
    for n in range(3, 33):
        actual = det([sum(w * r**j for w, r in nodes) for j in (n - 1, n, n + 1)])
        pairs = sum(
            v * w * (r * s) ** (n - 1) * (r - s) ** 2
            for (v, r), (w, s) in combinations(nodes, 2)
        )
        assert actual == pairs and pairs > 0
    # Set exp(-M)=r^10. The uncorrected density has the opposite convexity.
    r = D("0.91")

    def y(n):
        return (1 + r ** (10 * n)).ln()

    def h(n):
        return y(n) + r ** (11 * n) + r ** (12 * n)

    m = -10 * r.ln()
    for t in range(5, 65):
        raw = [y(i) for i in (t - 1, t, t + 1)]
        repaired = [h(i) for i in (t - 1, t, t + 1)]
        assert det(raw) < 0 < det(repaired)
        lower_pair = (r**11 - r**12) ** 2 * r ** (23 * (t - 1))
        assert det(repaired) > lower_pair
        assert -(h(2 * t) / h(t)).ln() / t >= m
    print(
        "Verified the strict exponent margins, 30 exact determinants and 60 secant bounds."
    )


if __name__ == "__main__":
    correction()
