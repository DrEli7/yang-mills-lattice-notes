"""Finite grid and translation checks for the dyadic calculation in sharper.tex."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import sqrt
from random import Random


def dyadic(start, stop):
    """Return maximal aligned intervals in [start,stop), allowing negative starts."""
    if not isinstance(start, int) or not isinstance(stop, int) or stop <= start:
        raise ValueError("expected a nonempty integer run")
    result = []
    while start < stop:
        n = 1
        while start % (2 * n) == 0 and start + 2 * n <= stop:
            n *= 2
        result.append((start, n))
        start += n
    return result


def intervals():
    seen = 0
    for start in range(-65, 66):
        for length in range(1, 130):
            blocks = dyadic(start, start + length)
            assert max(Counter(n for _, n in blocks).values()) <= 2
            assert [k for i, n in blocks for k in range(i, i + n)] == list(
                range(start, start + length)
            )
            for i, n in blocks:
                assert i % n == 0 and n & (n - 1) == 0
                bigger = i // (2 * n) * (2 * n)
                assert bigger < start or bigger + 2 * n > start + length
                if n >= 2:
                    assert (i + n // 2) % (n // 2) == 0
            seen += 1
    for a, b in [(2, 2), (4, 3), (1, 2.5)]:
        try:
            dyadic(a, b)
        except ValueError:
            continue
        raise AssertionError("invalid interval accepted")
    # All intervals of a given length are disjoint after alignment.
    # Arbitrary offsets can cover the same column many times.
    bad = [(i, 16) for i in range(-15, 1)]
    assert sum(i <= 0 < i + n for i, n in bad) == 16
    return seen


def schedule():
    """Use the actual stage parameters, without enumerating the entire graph."""
    totals = []
    for log_u in range(4, 18):
        u = 2**log_u
        q, b = u**3, 16 * u**3
        last = b // (128 * u)
        assert last == u**2 // 8 and b // (2 * q) == 8
        widths = []
        for log_m in range(2 * log_u - 2):
            m = 2**log_m
            power = min(log_u // 2, (2 * log_u - 3 - log_m) // 2)
            slope = Q(2**power, u)
            length = m / slope
            assert length.denominator == 1 and length >= 4 and length % 2 == 0
            assert Q(1, u) <= slope and slope * slope <= Q(1, u)
            widths.append((m, slope, int(length)))
        assert widths[-1][0] == last
        assert sum(d for _, _, d in widths) < b // 64
        assert sum(1 / slope for _, slope, _ in widths) <= 10 * u
        assert sum(sqrt(m * slope) for m, slope, _ in widths) <= 8 * sqrt(last / u)
        assert sum(sqrt(d) for _, _, d in widths) <= sqrt(b)
        assert 5 < b // q
        assert 2 * last + 2 + Q(1, 8) <= b // u
        totals.append(len(widths))
    return sum(totals)


def shifted_blocks():
    """Enumerate translated blocks in toy grids with both kinds of displacement."""
    q, b, s, m = 4, 64, 24, 4
    by_block = defaultdict(set)
    by_point = defaultdict(set)
    for eta in range(0, s, s // (2 * q)):
        at_eta = defaultdict(set)
        y = [0] + [2 * i * s + 2 * eta for i in range(1, m + 1)]
        for x in range(0, b * s + 1, 2 * s):
            for i in range(1, m):
                for j in range(i + 1, m + 1):
                    # A vertical run is built from standard steps starting at y[i].
                    residue = y[i] % s
                    for first, n in dyadic(y[i] // s, y[j] // s):
                        at_eta[n].add((1, x, first * s + residue))
            if eta == 0:
                # Only end pairs interact with the baseline.
                if x in [0, b * s]:
                    at_eta[2].add((1, x, 0))
        for row in y[1:]:
            for lo in range(0, b, 2):
                for hi in range(lo + 2, b + 1, 2):
                    for first, n in dyadic(lo, hi):
                        at_eta[n].add((0, first * s, row))
        for n, blocks in at_eta.items():
            assert len(blocks) * n <= 4 * b * m
            for axis, x0, y0 in blocks:
                assert x0 % s == 0 or y0 % s == 0
                assert x0 % (s // (2 * q)) == y0 % (s // (2 * q)) == 0
                by_block[n, axis, x0, y0].add(eta)
                for offset in range(n):
                    x = x0 + (1 - axis) * offset * s
                    y_here = y0 + axis * offset * s
                    by_point[n, axis, x, y_here].add((x0, y0))
    assert max(map(len, by_block.values())) == 2
    assert max(map(len, by_point.values())) == 1
    return len(by_block), len(by_point)


def folded(a, axis, period):
    values = Counter()
    for z, v in a.items():
        key = list(z)
        key[axis] %= period
        values[tuple(key)] += v
    return sum(value**2 for value in values.values())


def gram():
    # Counts need not be traversal probabilities to check the Gram identity.
    rng = Random(403)
    count = 0
    for s, q in [(16, 4), (32, 4), (32, 8), (64, 8)]:
        support = list(product(range(s + 1), range(s // 4 + 1), range(2)))
        a = Counter({p: rng.randrange(10) for p in support})
        mesh = s // (2 * q)
        for axis in [0, 1]:
            gram_sum = 0
            for i in range(-2 * q, 2 * q + 1):
                for point, value in a.items():
                    shifted = list(point)
                    shifted[axis] += i * mesh
                    gram_sum += value * a[tuple(shifted)]
            assert gram_sum == folded(a, axis, mesh)
            assert gram_sum <= 2 * folded(a, axis, 2 * mesh)
            count += 1
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions before running these checks.")
    print("Maximal dyadic decompositions", intervals())
    print("Stages at u=2^4 through 2^17", schedule())
    print("Displaced blocks and aligned memberships", *shifted_blocks())
    print("Exact folded Gram identities", gram())
