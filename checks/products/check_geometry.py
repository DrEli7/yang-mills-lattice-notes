"""Reflected placements, near collisions, rank projection and exponent margins."""

from fractions import Fraction as Q
from itertools import combinations
from math import ceil

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def intervals(n, copies):
    step = n // (32 * copies)
    radius = step // 4
    blocks = [((step - radius, step + radius), 1)]
    while len(blocks) < copies:
        m = len(blocks)
        wall = 2 * m * step
        assert all(wall - n // 2 < a <= b < wall for (a, b), _ in blocks)
        blocks += [
            ((2 * wall - b, 2 * wall - a), -sign) for (a, b), sign in reversed(blocks)
        ]
    for i, ((a, b), sign) in enumerate(blocks):
        assert (a, b) == ((2 * i + 1) * step - radius, (2 * i + 1) * step + radius)
        assert sign == (-1) ** i
    for ((_, b), _), ((a, _), _) in combinations(blocks, 2):
        assert a - b >= step
    assert blocks[-1][0][1] < n // 8


def bins(n, denom):
    # Two distinct bin labels for different indices must separate even across tuples.
    w = n // (4 * denom)
    assert w >= 1
    centers = range(n // 8 + 1)
    count = 0
    for i, j in combinations(centers, 2):
        if (j - i) * denom < n:
            count += 2
        else:
            left_end = (i // w + 1) * w - 1
            right_start = j // w * w
            assert 2 * denom * (right_start - left_end) >= n
    bad = Q(count + len(centers), len(centers) ** 2)
    assert bad <= Q(16, denom) + Q(8, n)
    return ceil(len(centers) / w)


def gram(seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(23, 37)) + 1j * rng.normal(size=(23, 37))
    x = rng.normal(size=(23, 5)) + 1j * rng.normal(size=(23, 5))
    basis = np.linalg.qr(x)[0]
    proj = basis @ basis.conj().T
    g = v.conj().T @ v
    upper = np.linalg.eigvalsh(g)[-1] * basis.shape[1]
    assert np.linalg.norm(proj @ v, "fro") ** 2 <= upper
    # If all translates are equal the Gram norm grows with the count.
    v[:] = v[:, 0, None]
    assert np.linalg.eigvalsh(v.conj().T @ v)[-1] > 36 * np.linalg.norm(v[:, 0]) ** 2


def margins():
    count = 0
    for d in (1, 3):
        for b in (0, 1, 4, 19, 101, Q(711, 7)):
            for c in (Q(1, 4), Q(2), Q(5, 3)):
                for precision in (2, 100, 10000):
                    target = d / c * (1 - Q(1, precision))
                    copies = 1
                    while (d * copies - 2 * b) / c <= target * copies:
                        copies *= 2
                    delta = target * copies
                    lower = (d * copies - 2 * b) / c
                    eps = (lower - delta) / 3
                    inner = delta + eps
                    r = ceil(d * copies + b) + 3
                    assert eps > 0 and c * (inner + eps) + 2 * b < d * copies
                    assert inner - eps >= delta and r - b > d * copies
                    assert copies & (copies - 1) == 0
                    count += 1
    return count


if __name__ == "__main__":
    for copies in (1, 2, 4, 8, 16, 32, 64):
        for n in (32000, 41111, 100001):
            intervals(n, copies)
    for n in (1025, 2027, 4096):
        for denom in (32, 65, 127):
            assert bins(n, denom) > 1
    for seed in range(20):
        gram(seed)
    print(
        f"Checked 21 interval systems, 9 bin partitions, 20 rank bounds and {margins()} margins."
    )
