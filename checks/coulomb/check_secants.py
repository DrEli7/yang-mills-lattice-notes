"""Exact checks of exponents and separate concavity in the Coulomb estimates."""

from fractions import Fraction as Q
from itertools import product


def powers():
    # Powers of beta, keeping logarithmic corrections out of equality cases.
    w, n, eps = Q(1, 18), Q(1, 10), -Q(2, 5)
    k = 2 * w + n
    assert 1 + 2 * eps == 2 * n  # Gaussian witness cost versus thinning
    assert 3 * n + eps == -n  # framing and Dirichlet Poincare
    assert 3 * w > n and 2 * n < k < Q(1, 2)
    assert max(3 * n, k) < 1 and 2 * k + n < 1  # higher derivatives
    assert k == Q(19, 90) and n + 4 * k == Q(17, 18)
    assert 24 * (n + 4 * k - 1) == -Q(4, 3)  # restored loss
    assert 5 * n == Q(1, 2)  # short trial cross term
    assert Q(3, 2) * n - Q(1, 2) <= -n
    # Replacing the second length moment by the square of the worst length
    # would not even guarantee a small threshold probability by this argument.
    assert n + 2 * k + 2 * (3 * n) > 1


def secant(value_at_end, value_at_half, end, target):
    assert end % 2 == 0 and target >= end
    return value_at_end + Q(2 * (target - end), end) * (value_at_end - value_at_half)


def extremes():
    count = 0
    for budget in (1, 2, 5, 13):
        end = 2 * budget**5
        values = (end, end + 1, 2 * end, 5 * end, 10**8 * end + 1)
        error = Q(end, budget)
        for n in values:
            # Continue a residual bounded above at B and below at B/2.
            first = secant(error, -error, end, n)
            assert first <= 4 * Q(n, budget)
            for r in (*values, n - 1):
                if not end <= r <= n:
                    continue
                second = secant(first, -Q(n, budget), end, r)
                assert second <= 10 * Q(r * n, budget * end)
                for slope in (Q(0), Q(2, 5), Q(33, 7)):
                    # Check exact cancellation if the perimeter is kept.
                    upper = slope * (end + end) + error
                    lower = slope * (end + end // 2) - error
                    extended = secant(upper, lower, end, n)
                    assert extended == slope * (end + n) + first
                    midpoint = slope * (n + end // 2) - Q(n, budget)
                    assert (
                        secant(extended, midpoint, end, r) == slope * (r + n) + second
                    )
                    count += 1
    return count


def rectangles():
    # An explicitly separately concave family with a kink, an area term
    # and a nonzero perimeter. The two directions have distinct coefficients.
    count = 0
    for budget in (1, 2, 3):
        cutoff = budget**5
        end = 2 * cutoff
        half = end // 2
        sizes = sorted({budget, cutoff, end - 1, end, end + 1, 3 * end, 1000 * end})
        for a, b, c, d in product((0, 1), repeat=4):

            def residual(r, n):
                return (-a * r - b * n + c * min(r, n) + d * Q(r * n, end)) / budget

            for r, n in product(sizes, repeat=2):
                if n < max(r, cutoff):
                    continue
                actual = residual(r, n)
                assert actual >= -2 * Q(n, budget)
                if n <= end:
                    assert actual <= 2 * Q(n, budget)
                elif r <= end:
                    # r can exceed B/2, so the larger side there can be r.
                    assert max(r, half) >= cutoff
                    assert residual(r, half) >= -2 * Q(end, budget)
                    upper = secant(residual(r, end), residual(r, half), end, n)
                    assert actual <= upper <= 8 * Q(n, budget)
                else:
                    first = secant(residual(end, end), residual(end, half), end, n)
                    assert residual(end, n) <= first
                    second = secant(first, residual(half, n), end, r)
                    assert actual <= second <= 20 * Q(r * n, budget * end)
                count += 1
        # A pure area residual saturates the growth factor for r > B.
        r, n = 100 * end, 1000 * end
        assert Q(r * n, end * budget) > 10 * Q(n, budget)
        # Replacing the lower midpoint bound by an upper one need not work.
        assert secant(1, 1, end, 2 * end) < secant(1, 0, end, 2 * end)
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions before running these checks.")
    powers()
    print("Two-step secants with extremal errors", extremes())
    print("Separately concave rectangle evaluations", rectangles())
