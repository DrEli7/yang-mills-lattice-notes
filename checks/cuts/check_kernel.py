"""Two-cut densities, best approximations, analytic shifts and delayed weights."""

from math import comb, factorial, log

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def close(x, y):
    assert np.allclose(x, y, atol=3e-11, rtol=3e-11)


def kernels(seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform(size=(7, 7))
    t = a.T @ a + np.diag(np.arange(1, 8))
    t /= np.linalg.eigvalsh(t)[-1]
    m = 12
    half = np.linalg.matrix_power(t, m // 2)
    full = np.linalg.matrix_power(t, m)
    p = np.linalg.eigvalsh(full / np.trace(full))[::-1]
    joint = half**2 / np.trace(full)
    marginal = joint.sum(axis=1)
    close(marginal.sum(), 1)
    root = np.sqrt(joint)
    close(root @ root, full / np.trace(full))
    # Represent the matrix on the spaces of the two marginal laws.
    new_density = joint / np.outer(marginal, marginal)
    changes = np.diag(marginal**0.5)
    close(changes @ np.sqrt(new_density) @ changes, root)
    left, s, right = np.linalg.svd(root)
    close(s**2, p)
    for n in range(1, 7):
        residual = root - (left[:, :n] * s[:n]) @ right[:n]
        close(np.linalg.norm(residual, 2) ** 2, p[n])
        close(np.linalg.norm(residual, "fro") ** 2, p[n:].sum())
    # Interpolate a sum of weights even with negative energy differences.
    pair = rng.uniform(size=(7, 7))
    ratio = p[:, None] / p[None, :]
    assert p.min() > 0
    for frac in (0.01, 0.03, 0.13):
        g0 = pair.sum()
        g1 = (pair * ratio**frac).sum()
        g2 = (pair * ratio ** (2 * frac)).sum()
        assert g1**2 <= g0 * g2 + 1e-10


def analytic(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    a /= np.linalg.norm(a, 2)
    b /= np.linalg.norm(b, 2)
    rho = np.array([1.0, 0.99, 0.92, 0.8])
    h, r = 2, 4
    m = 320
    denom = sum(rho**m)

    def trace(w):
        first = m // 2 + (w - r / 2) * h
        x = np.diag(rho**first)
        y = np.diag(rho ** (m - first))
        return np.trace(a @ x @ b @ y) / denom

    radius = 60
    for center in range(r + 1):
        for j in range(32):
            w = center + radius * np.exp(2j * np.pi * j / 32)
            assert abs(trace(w)) <= 1 + 1e-12
    diff = sum((-1) ** j * comb(r, j) * trace(j) for j in range(r + 1))
    assert abs(diff) <= factorial(r) / radius**r + 1e-12
    # The commuting exponentials can be differenced entry by entry.
    ratio = rho[None, :] / rho[:, None]
    base = a * b.T * (rho[None, :] * rho[:, None]) ** (m // 2) * ratio ** (-r * h / 2)
    close(diff, (base * (1 - ratio**h) ** r).sum() / denom)


def abstract_tail():
    # N=ceil(exp(2*u*R)) levels share total probability 1/R.
    for r in (20, 50, 100, 500, 1000):
        u = 0.5
        log_count = 2 * u * r  # A lower bound on log ceil(exp(2*u*r)).
        log_small = -log(r) - log_count
        assert log_small <= -u * r
        assert -log(r) < 0
        assert log_count + (log(r) / r) * log_small > r / 2


if __name__ == "__main__":
    for seed in range(20):
        kernels(seed)
        analytic(seed)
    abstract_tail()
    print(
        "Checked 120 rank truncations, 60 delayed sums, 3200 complex shifts and 5 diffuse tails."
    )
