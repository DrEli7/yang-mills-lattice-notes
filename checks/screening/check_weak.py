"""Weak-coupling checks on a circle kernel and on SU(2) coefficient blocks."""

import math

import numpy as np
from scipy.linalg import expm
from scipy.special import ive


def circle(beta, size):
    x = np.arange(size) * (2 * math.pi / size)
    modes = np.fft.fftfreq(size) * size
    c = np.exp(beta * (np.cos(x) - 1))
    coeff = np.fft.fft(c).real / size
    keep = modes**2 <= 12 * beta
    np.testing.assert_allclose(
        coeff[keep], ive(np.abs(modes[keep]), beta), rtol=2e-10, atol=1e-14
    )

    # H(x,y) is the sum of two positive rank-one kernels. Both features
    # concentrate at a third-order zero of F as beta grows.
    u = np.array([0.7, 1.5])[:, None]
    v = np.array([0.2, 0.1])[:, None]
    potential = u * (np.cos(x) - 1) + v * (np.cos(2 * x) - 1)
    h = np.exp(beta * potential)
    dh = -beta * (u * np.sin(x) + 2 * v * np.sin(2 * x)) * h
    f = np.sin(x) ** 3
    df = 3 * np.sin(x) ** 2 * np.cos(x)
    psi = f * h
    spectral = np.fft.fft(psi, axis=1) / size
    mass = np.sum(np.abs(spectral) ** 2, axis=0)
    j = np.sum(mass)
    assert j > 0
    energy = np.sum((df * h + f * dh) ** 2) / size
    np.testing.assert_allclose(energy, np.dot(modes**2, mass), rtol=1e-11)
    force_sq = np.sum((2 * f * dh) ** 2) / size
    hessian_bound = 2 * beta * float(np.max(u + 4 * v))
    assert (
        force_sq**0.5
        <= (hessian_bound * j) ** 0.5 + 2 * np.linalg.norm(df * h) / size**0.5
    )
    assert energy < 6 * beta * j and np.sum(mass[keep]) >= 0.5 * j

    def convolve(g):
        return np.fft.ifft(np.fft.fft(g, axis=1) * coeff, axis=1).real

    r1 = np.sum(psi * convolve(psi)) / size
    r0 = np.sum((f**2 * h) * convolve(h)) / size
    z = np.sum(h * convolve(h)) / size
    np.testing.assert_allclose(r1, np.dot(coeff, mass), rtol=1e-11)
    assert r1 >= 0.5 * min(coeff[keep]) * j
    assert 0 < r1 < r0 <= 3 * coeff[0] * j
    return r1 / r0, r0 / z


def spin_block(beta, n):
    # The integer n is twice the spin. The metric is tr(X*X)/2.
    indices = np.arange(1, n + 1)
    raising = np.diag(np.sqrt(indices * (n + 1 - indices)), 1)
    matrices = np.array(
        [
            1j * (raising + raising.T),
            raising - raising.T,
            1j * np.diag(n - 2 * np.arange(n + 1)),
        ]
    ) / math.sqrt(beta)
    square = sum(a @ a for a in matrices)
    np.testing.assert_allclose(square, -np.eye(n + 1) * n * (n + 2) / beta, atol=1e-12)
    y = np.array([0.7, -0.4, 1.3])
    u, v, w = y[:, None, None] * matrices
    ordered = expm(u) @ expm(v) @ expm(w)
    error = np.linalg.norm(expm(u + v + w) - ordered, 2)
    bound = sum(np.linalg.norm(a @ b - b @ a, 2) for a, b in ((u, v), (v, w), (u, w)))
    assert 0 < error <= 0.5 * bound + 1e-12


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    ratios = []
    sizes = []
    for beta in (1, 4, 16, 64, 256, 1024):
        ratio, size = circle(beta, 2048)
        np.testing.assert_allclose((ratio, size), circle(beta, 4096), rtol=1e-10)
        ratios.append(ratio)
        sizes.append(size)
        cutoff = math.floor(math.sqrt(1 + 8 * beta) - 1)
        for n in range(cutoff + 1):
            # SU(2) normalized Wilson coefficients from Weyl integration.
            exact = ive(n + 1, beta) / ive(1, beta)
            assert math.exp(-6) < exact <= 1.0
        spin_block(beta, min(cutoff, 24))
    assert min(ratios) > 0.01 and sizes[-1] < 1e-8 * sizes[0]
    # With H constant and beta fixed, moving the Fourier label to infinity
    # invalidates a bound uniform over all coefficient spaces.
    assert ive(32, 4) / ive(0, 4) < 1e-20
    print(f"Circle minimum one-step ratio {min(ratios):.9f}")
    print(f"Circle final zero-step expectation {sizes[-1]:.9e}")
    print("Six SU(2) cutoffs and ordered exponential bounds checked")


if __name__ == "__main__":
    main()
