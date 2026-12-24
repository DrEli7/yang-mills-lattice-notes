"""Algebraic checks for layer reconstruction and marked Gaussian kernels."""

from itertools import permutations, product

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def adj(x):
    return x.conj().swapaxes(-1, -2)


def trace(x):
    return np.trace(x, axis1=-2, axis2=-1)


def crossing(g):
    p, q, r, s, x, y = g[np.array(list(product(range(len(g)), repeat=6))).T]
    a = adj(p) @ r
    b = adj(q) @ s
    left = p @ x @ adj(q)
    right = r @ y @ adj(s)
    assert np.array_equal(left @ adj(right), p @ (x @ b @ adj(y) @ adj(a)) @ adj(p))
    assert np.array_equal(trace(adj(right) @ left), trace(adj(y) @ adj(a) @ x @ b))
    assert np.any(trace(left @ adj(right)) != trace(x @ b @ y @ adj(a)))
    # A crossing orientation error on only one side must be detectable.
    assert np.any(trace(left @ adj(right)) != trace(adj(y) @ a @ x @ b))
    print("Two half-link changes and transported products", len(x))


def layer(k, rng):
    c = np.kron(k, k)
    n = len(c)
    vals = np.linalg.eigvalsh(c)
    assert 0 < vals[0] < vals[-1]
    for _ in range(20):
        # Test conditional integration with a fixed second patch parameter.
        m = np.exp(-rng.uniform(0, 3, n))
        f = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        integral = np.sum(c * f * m[None, :], axis=1)
        g = np.linalg.solve(c, integral) / m
        assert np.max(abs(c @ (m * g) - integral)) < 1e-12
        assert np.max(abs(c @ g - integral)) > 0.1
        # The matching edge at zero coupling has no dense convolution range.
        assert np.linalg.matrix_rank(np.ones_like(c)) == 1
        # A common wall weighted by m is integrated before the comparison.
        j = (c * m[None, :]) @ c
        assert np.linalg.eigvalsh(j - m.min() * (c @ c))[0] > -1e-12
        rel = np.linalg.norm(f, 2) / (m.min() * vals[0] ** 2)
        block = np.block([[j, f / rel], [adj(f) / rel, j]])
        assert np.linalg.eigvalsh(block)[0] > -1e-12
    print("Paired S3 edge convolutions", 20, "dimension", n)


def gaussian(g, k, rng):
    # Use real orthonormal matrix coordinates for the normalized norm.
    x = g.reshape(len(g), -1) / np.sqrt(3)
    beta = 3 * np.log(2)
    pair = x[:, None, :] + x[None, :, :]
    mean = pair / 2
    # The Gaussian expectation of the product of the two half factors.
    calc = np.exp(-2 * beta + beta / 2 * np.sum(pair * pair, axis=2))
    assert np.allclose(calc, k, rtol=1e-13, atol=0)
    # At zero, the density of the shifted helper relative to its reference.
    divisor = np.exp(-2 * beta * np.sum(mean * mean, axis=2))
    assert np.max(abs(k * divisor * np.exp(2 * beta) - 1)) < 1e-13
    assert np.linalg.eigvalsh(1 / k)[0] < -0.1
    for _ in range(30):
        features = rng.random((len(g), 3))
        r = features @ features.T
        joint = k * r
        old = np.inf
        for t in (1e-1, 1e-2, 1e-3, 1e-4):
            # Symmetric point probes of the conditional Gaussian density.
            factors = np.cosh(4 * beta * t * mean).mean(axis=2)
            recovered = joint * divisor * np.exp(2 * beta) * factors
            assert np.linalg.eigvalsh(recovered)[0] > -1e-12
            error = np.max(abs(recovered - r))
            assert error < old
            old = error
        assert old < 1e-5
    print("Localized Gaussian products", 30 * 4, "and negative quotient control")


def main():
    g = np.eye(3, dtype=np.int64)[list(permutations(range(3)))]
    k = 2.0 ** (trace(g[:, None] @ adj(g[None, :])) - 3)
    rng = np.random.default_rng(641)
    crossing(g)
    layer(k, rng)
    gaussian(g, k, rng)


if __name__ == "__main__":
    main()
