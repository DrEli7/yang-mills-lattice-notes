"""Exact fourth differences and finite Fourier projections in window.tex."""

from fractions import Fraction as Q
from itertools import product

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def fourth():
    checks = 0
    for m, w, h in product((41, 60, 89), (2, 4), (1, 2)):
        for n in range(2 * w + 7, m // (2 * h) + 1):
            for x, y in product((Q(1), Q(4, 5), Q(2, 3)), repeat=2):
                b = m - 2 * w * h

                def term(i):
                    return x ** ((i - w) * h) * y ** (m - (i + w) * h)

                d = sum(
                    c * term(n + j)
                    for c, j in zip((1, -4, 6, -4, 1), range(-2, 3), strict=True)
                )
                r = (min(x, y) / max(x, y)) ** h
                exponent = h * (n - w - 2) if x <= y else m - h * (n + w + 2)
                assert (
                    d
                    == max(x, y) ** b
                    * (min(x, y) / max(x, y)) ** exponent
                    * (1 - r) ** 4
                )
                # For a=n-w-2, max u^a(1-u)^4 occurs at u=a/(a+4).
                a = n - w - 2
                assert d <= max(x, y) ** b * Q(4, a + 4) ** 4
                checks += 1
    return checks


def example(m, step):
    # A periodic product of three one-dimensional reflection-positive correlations.
    x = np.arange(m)
    g = (0.78**x + 0.78 ** (m - x)) / (1 + 0.78**m)
    full = np.einsum("i,j,k->ijk", g, g, g)
    masses = np.fft.fftn(full).real / full.size
    assert masses.min() > -1e-15 and abs(masses.sum() - 1) < 1e-12
    counts = 0
    for d in (1, 2, 3):
        # First push the measure forward under p -> step*p modulo 2 pi, including aliases.
        marginal = masses.sum(axis=tuple(range(d, 3)))
        shape = marginal.shape
        indices = np.indices(shape)
        expected = np.zeros(shape)
        np.add.at(expected, tuple(step * indices % m), marginal)
        for axis in range(d):
            expected *= (2 - 2 * np.cos(2 * np.pi * indices[axis] / m)) ** 2
        # Compute the same measure by central fourth differences on the original torus.
        corr = full[(slice(None),) * d + (0,) * (3 - d)]
        for axis in range(d):
            corr = sum(
                c * np.roll(corr, step * j, axis=axis)
                for c, j in zip((1, -4, 6, -4, 1), range(-2, 3), strict=True)
            )
        measured = np.fft.fftn(corr[tuple(step * indices % m)]) / m**d
        assert np.max(abs(expected - measured)) < 2e-12 and measured.real.min() > -2e-12
        n = m // (4 * step)
        freq = np.unravel_index(np.argmax(expected), shape)
        sample = np.arange(1 - n, n)
        t = np.indices((len(sample),) * d) + 1 - n
        window = np.prod(1 - np.abs(t) / n, axis=0)
        phase = sum(freq[j] * t[j] for j in range(d))
        kernel = window * np.exp(-2j * np.pi * phase / m)
        total = np.sum(corr[tuple(step * t % m)] * kernel)
        assert abs(total.imag) < 1e-10 and total.real + 1e-9 >= n**d * expected[freq]
        counts += 1
    return counts


if __name__ == "__main__":
    checks = fourth()
    trials = sum(example(m, h) for m, h in ((25, 1), (32, 2), (43, 3), (48, 4)))
    print(
        f"Checked {checks} rational endpoint formulas and {trials} Fourier and Fejer comparisons."
    )
