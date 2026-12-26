"""Transfer walls, witness multiplicities and the bad-step exponent."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, log


def move(point, axis, sign=1):
    result = list(point)
    result[axis] += sign
    return tuple(result)


def witnesses(radius):
    """Enumerate spatial cells and time cells incident to selected links."""
    interval = range(-radius, radius + 1)
    for base in product(interval, repeat=3):
        for a, b in combinations(range(3), 2):
            if base[a] < radius and base[b] < radius:
                yield a, b, base
        for a in range(3):
            yield a, 3, base
            if base[a] == -radius:
                yield a, 3, move(base, a, -1)


def geometry(radius):
    cells = list(witnesses(radius))
    assert len(cells) == len(set(cells))
    # Form the time plaquettes independently, once from each incident vertex.
    selected = set(product(range(-radius, radius + 1), repeat=3))
    incident = {
        (axis, 3, origin)
        for p in selected
        for axis in range(3)
        for origin in (p, move(p, axis, -1))
    }
    assert incident == {p for p in cells if p[1] == 3}
    # Looking only at bases in the box loses the three negative boundary faces.
    size = 2 * radius + 1
    assert len(incident) - 3 * len(selected) == 3 * size**2
    counts = Counter((a, b, p[a]) for a, b, p in cells)
    assert len(counts) == 6 * size
    for (a, b, offset), number in counts.items():
        if b == 3:
            assert -radius - 1 <= offset <= radius
            assert number == size**2
        else:
            assert a < b and -radius <= offset < radius
            assert number == size * (size - 1)

    # Use endpoints as unoriented link IDs, including consecutive time edges.
    seen = defaultdict(set)
    for time in (-1, 0, 1):
        for a, b, p in cells:
            x = (*p, time)
            y = move(x, a)
            group = a, b, p[a]
            for side, v in enumerate((x, y)):
                link = (v, move(v, b))
                assert all(z[a] == p[a] + side for z in link)
                assert link not in seen[group]
                seen[group].add(link)
    assert all(len(seen[g]) == 6 * count for g, count in counts.items())
    return 3 * len(cells)


def ceiling(x, y):
    return (x + y - 1) // y


def pigeonhole():
    cases = 0
    for n in (1, 2, 3, 5, 8, 17, 64, 1000, 2**40):
        size = 16 * n + 1
        groups = 6 * size
        assert groups <= 102 * n and size**2 <= 289 * n**2
        for factor in (1, 2, 9, 17, 1234, 10**12):
            for unit in (n, groups * n, 102 * n**2):
                for steps in (unit * factor - 1, unit * factor, unit * factor + 1):
                    if not steps:
                        continue
                    minimum_bad = steps // n + 1
                    guaranteed = ceiling(minimum_bad, groups)
                    m = ceiling(steps, 102 * n**2)
                    assert 1 <= m <= guaranteed <= steps
                    assert steps <= 102 * m * n**2
                    assert (m - 1) * groups < minimum_bad
                    if steps <= 20000:
                        assert comb(steps, m) <= Q(3 * steps, m) ** m
                    cases += 1

    # At beta=N^10 the squared-defect exponent is exactly N^2/4.
    # Sample the entropy bound after replacing n_steps/m by 102 N^2.
    for dimension, n in product((1, 2, 8, 16), (64, 128, 512, 4096)):
        entropy = 1 + log(102 * n**2) + 2 * log(16 * n + 1) + dimension**2 * log(2)
        assert entropy < n**2 / 8
    return cases


def conditional_means():
    # Two plaquettes can have large conditional means without ever both
    # exceeding the threshold in a single underlying configuration.
    defects = ((Q(0), Q(2)), (Q(2), Q(0)))
    means = tuple(sum(values) / 2 for values in zip(*defects, strict=True))
    assert all(v > Q(3, 4) for v in means)
    assert not any(all(v > Q(3, 4) for v in row) for row in defects)
    # Check the first 24 terms of the joint exponential Jensen comparison.
    for order in range(1, 25):
        lhs = sum(v**2 for v in means) ** order
        rhs = sum(sum(v**2 for v in row) ** order for row in defects) / 2
        assert lhs < rhs


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions before running these checks.")
    print("Plaquette witnesses across three times", sum(map(geometry, (1, 2, 4, 8))))
    print("Pigeonhole and rounding cases", pigeonhole())
    conditional_means()
    print("Checked the conditional-mean control and 24 exponential terms")
