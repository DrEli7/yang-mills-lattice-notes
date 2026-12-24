"""Integer and rational checks for parallel Wilson transports in cloud.tex."""

from collections import Counter
from fractions import Fraction as Q
from itertools import permutations, product


def nodes(k, h, a, b, right):
    for i in range(h + 1):
        numerator, denominator = (i, k) if i <= k else (h - i, h - k)
        x, y = (a * numerator) // denominator, (b * numerator) // denominator
        yield (k - x if right else x, y, i)


def connector(k, h, a, b, right):
    points = list(nodes(k, h, a, b, right))
    assert points[0] == (k * right, 0, 0)
    assert points[-1] == (k * right, 0, h)
    word = []
    for before, after in zip(points, points[1:]):
        for axis in range(3):
            step = after[axis] - before[axis]
            assert abs(step) <= 1
            if step:
                word.append((axis, step))
    assert len(word) <= 3 * h
    return word


def advance(start, step, k, h):
    axis, sign = step
    result = list(start)
    result[axis] += sign
    x, y, z = result
    assert 0 <= x <= k and 0 <= y <= k and 0 <= z <= h
    return tuple(result)


def edges(k, h, right, word):
    start = (k * right, 0, 0)
    uses = []
    for step in word:
        target = advance(start, step, k, h)
        uses.append((min(start, target), step[0]))
        start = target
    assert start == (k * right, 0, h)
    assert len(uses) == len(set(uses))
    return uses


def check_sort(k, h, right, path):
    # Insertion sort, updating just the vertex affected by each interchange.
    word = list(path)
    points = [(k * right, 0, 0)]
    for step in word:
        points.append(advance(points[-1], step, k, h))
    steps = 0
    for j in range(1, len(word)):
        while j and word[j - 1][0] > word[j][0]:
            word[j - 1], word[j] = word[j], word[j - 1]
            points[j] = advance(points[j - 1], word[j - 1], k, h)
            assert advance(points[j], word[j], k, h) == points[j + 1]
            j -= 1
            steps += 1
    reduced = []
    for axis, sign in word:
        if reduced and reduced[-1] == (axis, -sign):
            reduced.pop()
        else:
            reduced.append((axis, sign))
    assert reduced == [(2, 1)] * h
    assert steps <= 9 * h * h
    return steps


def squared(counts):
    return sum(v**2 for v in counts.values())


def heights(k):
    # Separation l=K includes maximal overlap of the two endpoint boxes.
    roots = Counter()
    planar = Counter()
    totals = [Counter(), Counter()]
    tests = 0
    swaps = 0
    for h in range(2 * k, 3 * k):
        # A unit row on each of K distinct edges. Successive planes
        # are disjoint, but a later stem may cross a plane.
        row = [((a, 0, h), 0) for a in range(k)]
        planar.update(row)
        fixed = [Counter(), Counter()]
        for a, b in product(range(1, k + 1), repeat=2):
            roots.update(row)
            for right in (0, 1):
                path = connector(k, h, a, b, right)
                used = edges(k, h, right, path)
                fixed[right].update(used)
                totals[right].update(used)
                roots.update(used)
                swaps += check_sort(k, h, right, path)
                tests += 1
        for counts in fixed:
            layer = Counter()
            for ((x, y, i), axis), count in counts.items():
                d = min(i, h - 1 - i)
                assert 0 <= d and count <= k**2
                if d > 0:
                    assert count * d**2 <= 2 * (d + 2 * k) ** 2
                layer[i] += count
            assert all(k**2 <= layer[i] <= 3 * k**2 for i in range(h))
            assert squared(counts) <= 128 * k**4
    for counts in totals:
        assert squared(counts) <= 128 * k**6
    assert squared(planar) == k**2
    expanded = totals[0] + totals[1]
    expanded.update({edge: k**2 * count for edge, count in planar.items()})
    assert roots == expanded
    if k >= 4:
        assert set(planar) & set(totals[0])
    assert squared(roots) <= 3 * (squared(totals[0]) + squared(totals[1]) + k**6)
    return tests, swaps, Q(squared(roots), k**6)


def assumptions():
    for x, t in permutations(range(4), 2):
        spare = set(range(4)) - {x, t}
        assert any(len({x, y} & {0, 1}) == 1 for y in spare)
    # At a=1/1024 even one activation power has a strict margin
    # in the base of the final small factor.
    a = Q(1, 1024)
    k = 1024
    assert 3 * a * k + (-Q(2, 5) + 4 * a) * (k + 1) < -4
    row_power = 2 + 2 + 3 * 12
    connector_power = 3 * 2
    assert row_power < 100
    assert max(12 + 2 * 16, connector_power) < 45
    assert max(12 + 3 * 16, connector_power) < 70


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    assumptions()
    results = [heights(k) for k in range(1, 9)]
    cases = sum(n for n, _, _ in results)
    crossings = sum(x for _, x, _ in results)
    highest = max(cost for _, _, cost in results)
    print(f"Checked {cases} connectors and {crossings} plaquette interchanges")
    print(f"Largest squared row in the reduced examples: {highest}")
