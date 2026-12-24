"""Exact normal-order checks for sections 2 and 3 of the flux note.

Polynomials act on a plane wave in the variables v_j=i xi_j / beta,
with t=1/beta kept formal.  The code implements differentiation directly.
The expected commutator uses ordinary polynomial derivatives in x.
"""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import factorial, prod

# Two real coordinates followed by the degree of t.
ONE = {(0, 0, 0): Q(1)}


def combine(*terms):
    ans = defaultdict(Q)
    for coefficient, poly in terms:
        for key, value in poly.items():
            ans[key] += coefficient * value
    return {key: value for key, value in ans.items() if value}


def step(poly, y, j, adjoint):
    # D_j = y_j + t partial_{v_j}. D_j^* adds multiplication by v_j.
    ans = defaultdict(Q)
    for key, coeff in poly.items():
        ans[key] += y[j] * coeff
        if key[j]:
            power = list(key)
            power[j] -= 1
            power[2] += 1
            ans[tuple(power)] += coeff * key[j]
        if adjoint:
            power = list(key)
            power[j] += 1
            ans[tuple(power)] += coeff
    return {key: value for key, value in ans.items() if value}


def operator(f, poly, y, adjoint=False):
    terms = []
    for powers, coeff in f.items():
        val = poly
        for j, count in enumerate(powers):
            for _ in range(count):
                val = step(val, y, j, adjoint)
        terms.append((coeff, val))
    return combine(*terms)


@cache
def moment(m, shift):
    # Formal Gaussian with mean shift = X_j-Y_j and variance -t.
    return {
        j: (-1) ** j
        * factorial(m)
        * shift ** (m - 2 * j)
        / (2**j * factorial(j) * factorial(m - 2 * j))
        for j in range(m // 2 + 1)
    }


def kernel(poly, x, y):
    # Divide out the undifferentiated plane-wave inner product.
    ans = defaultdict(Q)
    for (m, n, degree), coeff in poly.items():
        for a, u in moment(m, x[0] - y[0]).items():
            for b, v in moment(n, x[1] - y[1]).items():
                ans[a + b + degree] += coeff * u * v
    return {key: value for key, value in ans.items() if value}


def derivative(f, x, alpha=(0, 0)):
    return sum(
        c
        * prod(
            factorial(n) // factorial(n - a) * t ** (n - a)
            for n, a, t in zip(powers, alpha, x)
        )
        for powers, c in f.items()
        if all(a <= n for a, n in zip(alpha, powers))
    )


def commutator(f, x, y):
    direct = combine(
        (1, operator(f, operator(f, ONE, y, True), y)),
        (-1, operator(f, operator(f, ONE, y), y, True)),
    )
    expected = defaultdict(Q)
    maxima = [max(k[j] for k in f) for j in range(2)]
    for alpha in product(*(range(m + 1) for m in maxima)):
        deg = sum(alpha)
        if deg:
            expected[deg] += (
                derivative(f, x, alpha)
                * derivative(f, y, alpha)
                / prod(map(factorial, alpha))
            )
    expected = {j: c for j, c in expected.items() if c}
    assert kernel(direct, x, y) == expected
    return expected


def feature(f, x, order):
    # Powers already include the inverse factorial.
    result = [ONE]
    for p in range(1, order + 1):
        prev = result[-1]
        result.append(
            combine(
                (derivative(f, x) / p, prev),
                (-Q(1, 2 * p), operator(f, prev, x)),
                (-Q(1, 2 * p), operator(f, prev, x, True)),
            )
        )
    return result


def product_conjugate(left, right):
    # v is purely imaginary on the real Fourier contour.
    ans = defaultdict(Q)
    for (m, n, d), a in left.items():
        for (k, j, e), b in right.items():
            ans[m + k, n + j, d + e] += (-1) ** (m + n) * a * b
    return {key: value for key, value in ans.items() if value}


def compare(f, x, y, order):
    rhs = commutator(f, x, y)
    u, v = feature(f, x, order), feature(f, y, order)
    delta = derivative(f, x) - derivative(f, y)
    tested = 0
    for p in range(order + 1):
        entries = [
            kernel(product_conjugate(u[p - j], v[j]), x, y) for j in range(p + 1)
        ]
        mixed = combine(*[((-1) ** j, entry) for j, entry in enumerate(entries)])
        expected = delta**p / factorial(p)
        assert mixed == ({0: expected} if expected else {})
        gram = combine(*[(1, entry) for entry in entries])
        if p == 0:
            assert gram == {0: 1}
        else:
            assert all(2 * degree >= p for degree in gram)
            if p == 1:
                assert not gram
            if p == 2:
                assert gram == {degree: c / 2 for degree, c in rhs.items()}
        tested += 1
    return tested


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    cases = [
        {(1, 0): Q(3), (0, 1): -Q(4), (0, 0): Q(5)},
        {(1, 1): Q(3, 4), (0, 1): Q(1, 4), (1, 0): -Q(1, 3)},
        {(2, 0): Q(1, 2), (0, 2): -Q(1), (1, 1): Q(1, 5)},
        {(1, 2): Q(2), (2, 1): Q(1), (0, 1): Q(1, 2)},
    ]
    x, y = (Q(1, 3), Q(-1, 7)), (Q(2, 5), Q(3, 2))
    count = sum(compare(f, x, y, 6) for f in cases)
    # Repeated coordinates must see the second-order commutator term.
    assert commutator({(2, 0): Q(1)}, x, y)[2] == 2
    print(
        f"{len(cases)} polynomial kernels, {count} exact coefficients through degree 6."
    )
    print("Cross terms, minimum inverse-beta powers and commutators verified.")


if __name__ == "__main__":
    main()
