"""Finite transfer traces, reversed outer weights and power counting in window.tex."""

from fractions import Fraction as Q
from math import exp, log

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def trial(n, m, q, k, seed):
    rng = np.random.default_rng(seed)
    a = 0.25
    lam = np.sort(rng.uniform(0.72, 0.99, n))[::-1]
    lam[0] = lam[1] = 1
    energy = -np.log(lam) / a
    t = np.diag(lam)
    z = sum(lam**m)
    y = log(sum(lam**k))
    x = 2 * y - log(sum(lam ** (2 * k)))
    assert y <= x <= 2 * y
    d = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    # Use a nonsymmetric kernel to detect swapped inner and outer indices.
    d[0, 3] += 12
    eps = 0.24
    inner = 0.60
    high = energy >= eps
    low = energy <= inner

    def power(i):
        return np.linalg.matrix_power(t, i)

    w0 = abs(d) ** 2 * (lam[None, :] ** (m - 2 * q)) / z
    for s in (0, 1, 4, 8):
        width = 2 * q + s
        assert 2 * width < m
        b = d.conj().T @ power(s) @ d
        weights = abs(d) ** 2 * lam[:, None] ** s * lam[None, :] ** (m - width) / z
        actual = np.trace(b @ power(m - width)) / z
        assert abs(actual - weights.sum()) < 1e-10
        assert (
            np.max(
                abs(w0 * np.exp(-a * s * (energy[:, None] - energy[None, :])) - weights)
            )
            < 1e-10
        )
        mass = sum(lam[high] ** m) / z
        fold = np.trace(b.conj().T @ b @ power(m - 2 * width)).real / z
        assert weights[:, high].sum() ** 2 <= mass * fold + 1e-10
        assert mass <= exp(y - (m - k) * a * eps)
        light = weights[low, :][:, ~high].sum()
        assert light <= w0.max() * exp(a * s * eps + a * k * (inner + eps) + 2 * y)
        rest = weights[~low, :][:, ~high].sum()
        assert rest <= w0.sum() * exp(-s * a * (inner - eps)) + 1e-11
        # Cross-pairing in a second transfer direction.
        p = rng.normal(size=d.shape) + 1j * rng.normal(size=d.shape)

        def pair(g, h):
            return np.trace(g @ power(s) @ h @ power(m - width)) / z

        assert (
            abs(pair(p, d)) ** 2
            <= pair(p, p.conj().T).real * pair(d.conj().T, d).real + 1e-10
        )


def exponents():
    steps = 0
    for dim in (1, 2, 3):
        for b in (Q(0), Q(1, 5), Q(1, 2), Q(1), Q(149, 100)):
            if 2 * b >= dim:
                continue
            for c in (Q(1, 2), Q(1), Q(7, 3)):
                limit = (dim - 2 * b) / c
                for j in (2, 10, 100, 10000):
                    delta = limit * (1 - Q(1, j))
                    eps = (limit - delta) / 3
                    inner = delta + eps
                    assert c * (inner + eps) + 2 * b < dim and inner - eps >= delta
                    assert (dim - c * limit) / 2 == b
                    steps += 1
    return steps


if __name__ == "__main__":
    for i in range(24):
        trial(9 + i % 5, 96 + 2 * i, 8, 19, i)
    print(
        f"Checked 96 folded and crossed traces and {exponents()} strict exponent margins."
    )
