"""Exact path-order, support and parameter checks for leading.tex."""

from fractions import Fraction as Q
from itertools import product


def adjoint(word):
    return [(tag, end, start) for tag, start, end in reversed(word)]


def reflected(word, mapping):
    return [(tag, mapping(start), mapping(end)) for tag, start, end in word]


def cyclic(a, b):
    return len(a) == len(b) and any(a == b[i:] + b[:i] for i in range(len(b)))


def cuts(s, d):
    def up(x, low, high):
        return [("link", (x, t), (x, t + 1)) for t in range(low, high)]

    def horizontal(t):
        return [("link", (x, t), (x + 1, t)) for x in range(s)]

    def theta(v):
        x, t = v
        return (t, x)

    def psi(v):
        x, t = v
        return s - t, s - x

    def endpoint(t):
        return [("trial", (0, t), (s, t))]

    for x in range(-d, s + d + 1):
        assert -d <= x and x - d <= s
        assert s + d >= x and x + s + d >= s
        assert sum(theta((x, -d))) <= s <= sum(theta((x, s + d)))
    # One extra unit of spill invalidates a wedge condition.
    assert sum(theta((s + d + 1, -d))) > s

    bm = adjoint(up(0, -d, 0)) + endpoint(-d) + up(s, -d, 0)
    bp = up(0, s, s + d) + endpoint(s + d) + adjoint(up(s, s, s + d))
    p = up(0, 0, s) + bp
    q = bm + up(s, 0, s)
    for word, sign in ((p, 1), (q, -1)):
        for tag, a, b in word:
            assert sign * (a[1] - a[0]) >= 0 and sign * (b[1] - b[0]) >= 0
    correlation = endpoint(-d) + up(s, -d, s + d)
    correlation += adjoint(endpoint(s + d)) + adjoint(up(0, -d, s + d))
    assert cyclic(adjoint(p) + q, correlation)
    a = adjoint(horizontal(0)) + up(0, 0, s)
    first = adjoint(reflected(p, theta)) + p
    second = adjoint(reflected(q, theta)) + q
    assert cyclic(first, a + bp + adjoint(reflected(bp, theta)))
    assert cyclic(second, adjoint(reflected(bm, theta)) + bm + reflected(a, psi))
    bare = horizontal(0) + up(s, 0, s)
    bare += adjoint(horizontal(s)) + adjoint(up(0, 0, s))
    assert cyclic(adjoint(reflected(a, psi)) + a, adjoint(bare))


def powers():
    n, k, beta = 16, 36, 1024
    assert 40 - 120 < -n  # all nonraw retained precisions
    assert n + 2 - k <= -n  # independent planar rows averaged over K heights
    assert 2 * n <= k  # flow energy errors
    assert 12 * k + n <= beta // 2  # norm cost in a square
    one_degree = 9 * k + n + 2
    assert 2 * one_degree + n < beta  # mixed derivatives starting at degree two
    assert 4 * n - beta // 4 < -n  # conditional Hessian
    assert beta // 2 > 4 * n  # suppress the bad-step count
    assert 14 * n <= beta // 2  # thin rectangles
    assert k * 3 < beta // 2


def extension_costs():
    count = 0
    for budget in range(1, 10):
        for end in (2, 8, 16):
            for n in range(end, 5 * end + 1):
                base = Q(end, budget)
                # Worst-case residuals at B and B/2 after the affine subtraction.
                residual = base + 2 * Q(n - end, end) * (base + base)
                assert residual <= 4 * Q(n, budget)
                for r in range(end, n + 1):
                    low = -Q(n, budget)
                    continued = residual + 2 * Q(r - end, end) * (residual - low)
                    assert continued <= 10 * Q(n * r, end * budget)
                    # An affine perimeter term must continue with no drift.
                    right = r + end
                    middle = r + Q(end, 2)
                    assert right + 2 * Q(n - end, end) * (right - middle) == r + n
                    count += 1
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    powers()
    examples = list(product(range(1, 15), range(8)))
    for s, d in examples:
        cuts(s, d)
    count = extension_costs()
    print(
        f"Checked {len(examples)} pairs of diagonal cuts and {count} two-stage secant inequalities"
    )
