"""Exact Taylor checks for the marked pair estimate in Section 7.

Use two scalar paths sharing one edge, V = x0*(p*x1 + (1-p)*x2).
At x_i in {-1,1}, every path value is a real orthogonal matrix.
"""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb, factorial, prod

ZERO = (0, 0, 0)


def shifted_link(value, i):
    return {ZERO: Q(value), tuple(int(k == i) for k in range(3)): Q(1)}


def add(*terms):
    out = defaultdict(Q)
    for coeff, poly in terms:
        for key, value in poly.items():
            out[key] += coeff * value
    return {a: b for a, b in out.items() if b}


def mul(a, b):
    out = defaultdict(Q)
    for key, c in a.items():
        for other, d in b.items():
            out[tuple(x + y for x, y in zip(key, other))] += c * d
    return {a: b for a, b in out.items() if b}


def score(poly):
    # An alpha Taylor coefficient contributes alpha! times its square.
    out = defaultdict(Q)
    for key, value in poly.items():
        if sum(key):
            out[sum(key)] += prod(map(factorial, key)) * value**2
    return out


def bounds(p, k):
    # A tuple of length n chooses the first path u times. Its pairing
    # with an independent tuple gives overlaps 2 if equal, 1 otherwise.
    n = 2 * k
    probs = [comb(n, u) * p**u * (1 - p) ** (n - u) for u in range(n + 1)]
    assert sum(probs) == 1
    scale = sum(Q(comb(2 * j, j), 4**j) for j in range(k)) ** 2
    sums = defaultdict(Q)
    for u, v in product(range(n + 1), repeat=2):
        same = u * v + (n - u) * (n - v)
        total = n * n + same
        sum_sq = n * n + 3 * same
        distinct = total**2 - sum_sq
        assert distinct > 0
        for m in range(2, 4 * k - 1):
            sums[m] += (
                scale
                * probs[u]
                * probs[v]
                * distinct
                * total ** (m - 2)
                / factorial(m - 2)
            )
    return sums


def check(p, k, signs, marked):
    links = [shifted_link(sign, i) for i, sign in enumerate(signs)]
    v = mul(links[0], add((p, links[1]), (1 - p, links[2])))
    v0 = v.get(ZERO, Q(0))
    defect = add((1, {ZERO: Q(1)}), (-1, mul(v, v)))
    phi = {}
    derivative = Q(0)
    # Horner's rule for the polynomial. The scalar derivative is
    # obtained independently by direct differentiation of each power.
    for j in reversed(range(k)):
        c = Q(comb(2 * j, j), 4**j)
        phi = add((1, mul(phi, defect)), (c, v))
        derivative += c * (1 - v0 * v0) ** j
        if j:
            derivative -= 2 * j * c * v0 * v0 * (1 - v0 * v0) ** (j - 1)
    assert derivative**2 <= 4 * k
    remainder = add((1, phi), (-derivative, v))
    rs = score(remainder)
    assert rs[1] == 0 and (k == 1 or sum(rs.values()) > 0)
    for m, cost in rs.items():
        assert cost <= marked[m]
    full, linear = score(phi), score(v)
    for m, cost in full.items():
        assert cost <= 2 * derivative**2 * linear[m] + 2 * rs[m]
    # The shared link and the distinction between a sum of squares
    # and the square of an average both affect the first two orders.
    assert linear[1] == v0**2 + p**2 + (1 - p) ** 2
    assert linear[2] == p**2 + (1 - p) ** 2
    return len(full)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    count = 0
    for k in range(1, 5):
        for p in (Q(1, 2), Q(1, 4)):
            marked = bounds(p, k)
            for signs in product((-1, 1), repeat=3):
                count += check(p, k, signs, marked)
    print(f"64 scalar path averages, {count} exact derivative scores checked.")


if __name__ == "__main__":
    main()
