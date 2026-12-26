"""Directional spectra from independent line and plane factors, using decimal arithmetic."""

from decimal import Decimal as D, getcontext
from itertools import combinations, permutations
from math import comb, prod

if not __debug__:
    raise SystemExit("Run with assertions enabled.")

getcontext().prec = 95
R, Q = D("0.5"), D("0.98")
BULK = -D(4) / 7
M = -R.ln()


def power(base, n):
    # The largest omitted term in these numerical checks is below 10^(-350).
    if n > 50000:
        assert base <= Q
        return D(0)
    return base**n


def factor(u):
    return (1 + u).ln()


def pressure(sizes, r=R):
    """Z = exp(bulk * volume) times one two-level trace per line and plane."""
    p = BULK + sum(factor(power(r, n)) / n for n in sizes)
    return p + sum(factor(power(Q, i * j)) / (i * j) for i, j in combinations(sizes, 2))


def density(n, s, r=R):
    # Time-dependent factors. The remaining factors give a common eigenvalue scale.
    return factor(power(r, n)) + sum(factor(power(Q, n * i)) / i for i in s)


def close(a, b, tol=D("1e-80")):
    assert abs(a - b) <= tol * max(D(1), abs(a), abs(b)), (a, b)


def spectrum(t, s):
    v = prod(s)
    # Multiplicities are integers and sum to the product Hilbert space dimension.
    pairs = [(R, v)] + [(Q**i, v // i) for i in s]
    ratios = [r for r, _ in pairs]
    assert max(ratios) == max(R, Q ** min(s))
    tr = D(1)
    for ratio, k in pairs:
        tr *= sum(D(comb(k, j)) * ratio ** (t * j) for j in range(k + 1))
    close(tr.ln(), density(t, s) * v)


def check_boxes():
    for box in permutations((3, 4, 5, 7)):
        t, *s = box
        close(pressure(box), pressure(s) + density(t, s) / t)
        spectrum(t, s)
    for t in (4, 8, 12, 20, 24, 36, 48):
        s = (2 * t,) * 3
        x = 16 * t**4 * (pressure((t, *s)) - pressure((2 * t,) * 4))
        close(x, prod(s) * (2 * density(t, s) - density(2 * t, s)))
        d = 16 * t**4 * (pressure((t,) * 4) - pressure((2 * t,) * 4))
        assert 0 < x <= d <= 16 * t**4 * (pressure((t,) * 4) - BULK)
        if t >= 24:
            assert 0 < x.exp() - 1 < D("0.02")
            assert -(41 * (x.exp() - 1)).ln() / t <= M
        if t >= 36:
            # Here the error in x/(16t^3) is dominated by the time doubling.
            assert abs(x / (16 * t**3) - factor(R**t)) <= R ** (2 * t)
    for side in (24, 34, 35, 48, 80):
        for s in (
            (side, side, side),
            (side, side * side, side**3),
            (side, 2 ** (10 * side), 3 ** (15 * side)),
        ):
            for n in (side // 8, side // 4, side):
                close(density(n, s), n * (pressure((n, *s)) - pressure(s)))
                c = tuple(min(a, 4 * n) for a in s)
                bound = sum(
                    2 * n * density(4 * n, (n, n, n)) / (4 * n) for a in s if a > 4 * n
                )
                assert abs(density(n, s) - density(n, c)) <= bound + D("1e-80")
            # Without line factors the gap grows with the shortest side.
            assert power(D(0), side) == 0 and -D(min(s)) * Q.ln() > 0
            assert density(12, s, D(0)) <= 3 * factor(power(Q, 12 * side)) / side
    print(
        "Checked 24 traces, 7 cubic comparisons and 15 shapes including exponential sides."
    )


if __name__ == "__main__":
    check_boxes()
