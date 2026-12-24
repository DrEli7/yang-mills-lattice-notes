"""Exact path reductions, short windows and transfer colors in barrier.tex."""

from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from functools import cache


def rev(word):
    return [(b, a, side) for a, b, side in reversed(word)]


def reduced(word):
    # Free reduction with an explicit transverse side on every edge.
    assert all(first[1] == second[0] for first, second in zip(word, word[1:]))
    stack = []
    for a, b, side in word:
        if stack and stack[-1] == (b, a, side):
            stack.pop()
        else:
            stack.append((a, b, side))
    return stack


def equivalent_cells(word, other):
    if len(word) != len(other):
        return False
    for trial in (other, rev(other)):
        if any(word == trial[i:] + trial[:i] for i in range(len(word))):
            return True
    return False


def path_tests():
    paths = steps = cells = butterflies = 0
    for mesh, shift in ((1, 0), (4, 0), (4, 1), (4, 3)):
        def point(column, row):
            return column * mesh, row * mesh + (shift if row else 0)

        def across(i, row):
            return [
                (point(col, row), point(col + 1, row), "+y")
                for col in (2 * i, 2 * i + 1)
            ]

        def up(i, low, high, side=None):
            if high < low:
                return rev(up(i, high, low, side))
            # Fix one common version on each vertical line.
            side = side or ("+x" if i % 2 == 0 else "-x")
            return [
                (point(2 * i, h), point(2 * i, h + 1), side)
                for h in range(low, high)
            ]

        def columns(heights):
            path = []
            for i, height in enumerate(heights):
                path += (
                    up(i, 0, height)
                    + across(i, height)
                    + up(i + 1, height, 0)
                )
            return path

        def route(heights):
            path = []
            last = 0
            for i, height in enumerate(heights):
                path += up(i, last, height) + across(i, height)
                last = height
            return path + up(len(heights), last, 0)

        def image(word, cx):
            def flip(pt):
                return 2 * cx - pt[0], pt[1]

            swap = {"+x": "-x", "-x": "+x", "+y": "+y"}
            return [(flip(x), flip(y), swap[side]) for x, y, side in word]

        for i, upper in product(range(4), range(1, 5)):
            lower = upper - 1
            mid = (2 * i + 1) * mesh
            right = (
                across(i, lower)[1:]
                + up(i + 1, lower, upper, "-x")
                + rev(across(i, upper)[1:])
            )
            left = image(right, mid)
            cell = right + rev(left)
            assert len(reduced(cell)) == 6
            assert all(x[0] >= mid for x, _, _ in right)
            # The tested cell uses opposite inward sides on its vertical edges.
            replacement = (
                up(i, upper, lower, "+x")
                + across(i, lower)
                + up(i + 1, lower, upper, "-x")
            )
            assert equivalent_cells(across(i, upper) + rev(replacement), cell)
            cells += 1

            plus = up(i, lower, upper, "+x")
            minus = up(i, lower, upper, "-x")
            assert image(plus, 2 * i * mesh) == minus
            assert len(reduced(plus + rev(minus))) == 2
            assert reduced(plus + rev(plus)) == []
            butterflies += 1

        for initial in product(range(1, 5), repeat=4):
            heights = list(initial)
            assert reduced(columns(heights)) == route(heights)
            for i in range(len(heights)):
                while heights[i]:
                    before = heights[i]
                    local = (
                        up(i, 0, before)
                        + up(i, before, before - 1)
                        + across(i, before - 1)
                        + up(i + 1, before - 1, before)
                        + up(i + 1, before, 0)
                    )
                    heights[i] -= 1
                    assert reduced(local) == (
                        up(i, 0, before - 1)
                        + across(i, before - 1)
                        + up(i + 1, before - 1, 0)
                    )
                    assert reduced(columns(heights)) == route(heights)
                    steps += 1
            assert route(heights) == sum((across(i, 0) for i in range(4)), [])
            paths += 1
    return paths, steps, cells, butterflies


def orientation_counterexample():
    # Elements of S_3 act by composition. These permutations do not commute.
    one, a, b = (0, 1, 2), (1, 0, 2), (0, 2, 1)

    def mul(x, y):
        return tuple(x[j] for j in y)

    def inv(x):
        return tuple(x.index(j) for j in one)

    assert mul(a, b) != mul(b, a)
    # Horizontal edges are identities. Inward vertical pairs of the left
    # and right cells are (a,a) and (b,b). The shared edge has two versions.
    for p, q in ((a, a), (b, b)):
        assert mul(p, inv(q)) == one
    raised = mul(a, inv(b))
    baseline = one
    assert raised != baseline
    assert mul(b, inv(a)) != one  # The extra one-edge test detects it.


@cache
def corr(N, q):
    return tuple((q**i + q ** (N - i)) / (1 + q**N) for i in range(N + 1))


def mean_corr(c, r, s):
    return sum(c[abs(i - j)] for i in range(r) for j in range(s)) / (r * s)


def window_tests():
    # Separable correlations on the z,t torus. All weights are rational.
    # Upper-bound the two weighted increment forms by their row sums.
    cases = dyadic = 0
    for L, qz, qt in product(
        (6, 10, 16), (Q(0), Q(2, 3), Q(1)), (Q(0), Q(1, 4), Q(8, 9), Q(1))
    ):
        z, t = corr(L, qz), corr(2 * L + 1, qt)
        for c in (z, t):
            assert all(c[i] + c[i + 2] >= 2 * c[i + 1] for i in range(len(c) - 2))
            assert all(1 - v <= i * (1 - c[1]) for i, v in enumerate(c))
        budget_t = 2 * (1 - t[1]) * sum(z[:-1])
        budget_z = 2 * (1 - z[1]) * sum(t[:-1])
        budget = max(budget_t, budget_z)

        for w in range(1, L + 1):
            k = 1 << (w.bit_length() - 1)
            assert k <= w < 2 * k
            hw = mean_corr(z, w, w)
            hk = mean_corr(z, k, k)
            wk = mean_corr(z, w, k)
            ht = mean_corr(t, k, k)
            assert 2 * (1 - t[1]) * hw <= budget / w
            for h in (hk, hw):
                assert h * (1 + ht - 2 * mean_corr(t, 1, k)) <= budget
            assert ht * (hw + hk - 2 * wk) <= 2 * budget
            assert hw + hk - 2 * wk <= 12 * budget
            if 2 * k <= L:
                h2k = mean_corr(z, 2 * k, 2 * k)
                inner = mean_corr(z, k, 2 * k)
                assert hk - h2k == hk + h2k - 2 * inner
                assert hk - h2k <= 12 * budget
            increments = [2 * (1 - z[i]) for i in range(k)]
            assert 1 - hk == sum(
                (k - i) * d for i, d in enumerate(increments)
            ) / k**2
            if k > 1:
                short = sum(increments[1 : k // 2 + 1])
                assert sum(increments) <= 8 * short <= 16 * k * (1 - hk)
                assert 1 + hk - 2 * mean_corr(z, 1, k) <= 16 * (1 - hk)
                dyadic += 1
            cases += 1
    return cases, dyadic


def purity_tests():
    count = 0
    for n in range(1, 6):
        for suffix in combinations_with_replacement(range(8), n):
            xs = [Q(1)] + [Q(i, 7) for i in reversed(suffix)]
            if xs[1] == 0:
                continue
            old = Q(1)
            for j in range(2, len(xs) + 1):
                new = sum(x**2 for x in xs[:j]) / sum(xs[:j]) ** 2
                assert new <= old
                old = new
            for y in (xs[1], xs[1] / 2, xs[1] / 3):
                assert 1 / old >= 1 + 2 * y / (1 + y**2)
                count += 1
    # The second state matters. A unique state has purity one.
    assert Q(1) > (1 + Q(1, 4)) / (1 + Q(1, 2)) ** 2
    return count


def character_tests():
    # Z_c = Z/4. Orders 1, 2 and 4 include full projection as a negative case.
    count = 0
    roots = (1, 1j, -1, -1j)
    for order in (1, 2, 4):
        subgroup = range(0, 4, 4 // order)
        surviving = 0
        for charge in product(range(4), repeat=3):
            coeff = sum(
                roots[sum(a * b for a, b in zip(charge, cut)) % 4]
                for cut in product(subgroup, repeat=3)
            )
            neutral = all(j % order == 0 for j in charge)
            assert coeff == (order**3 if neutral else 0)
            surviving += int(neutral and any(charge))
            count += 1
        assert surviving == (4 // order) ** 3 - 1
    return count


def main():
    if not __debug__:
        raise SystemExit("Run without -O and with PYTHONOPTIMIZE unset.")
    paths, steps, cells, pairs = path_tests()
    orientation_counterexample()
    print(f"Ordered paths {paths}, cell moves {steps}, paired cells {cells}, edge pairs {pairs}")
    print("The shared-side counterexample passes both cell tests and fails the extra edge test.")
    windows, halves = window_tests()
    print(f"Transfer windows {windows}, nontrivial dyadic comparisons {halves}")
    print(f"Purity lower bounds {purity_tests()}, center projections {character_tests()}")


if __name__ == "__main__":
    main()
