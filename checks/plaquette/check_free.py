"""Check shell cancellation on a torus by an independent difference implementation,
and estimate the infinite-lattice Fourier integral by octant subdivision.
Floating-point checks only. Requires NumPy.
"""

from itertools import combinations
import numpy as np
from numpy.polynomial.legendre import leggauss

indices = [list(combinations(range(4), r)) for r in range(5)]


def diff(x, i):
    return np.roll(x, -1, axis=i) - x


def codiff(x, i):
    return np.roll(x, 1, axis=i) - x


def exterior(f, r):
    out = np.zeros((len(indices[r + 1]), *f.shape[1:]))
    for m, p in enumerate(indices[r + 1]):
        for j, axis in enumerate(p):
            q = p[:j] + p[j + 1 :]
            out[m] += (-1) ** j * diff(f[indices[r].index(q)], axis)
    return out


def adjoint(f, r):
    out = np.zeros((len(indices[r - 1]), *f.shape[1:]))
    for m, p in enumerate(indices[r]):
        for j, axis in enumerate(p):
            q = p[:j] + p[j + 1 :]
            out[indices[r - 1].index(q)] += (-1) ** j * codiff(f[m], axis)
    return out


def shell_test():
    n = 20
    axes = (1, 2, 3, 4)
    shape = (n,) * 4
    dist = np.fft.fftfreq(n) * n
    k = 4 * np.sin(np.pi * dist / n) ** 2
    energy = sum(np.ix_(k, k, k, k))
    energy[(0,) * 4] = np.inf

    def green(f):
        return np.fft.ifftn(np.fft.fftn(f, axes=axes) / energy, axes=axes).real

    def proj(f):
        return exterior(adjoint(green(f), 2), 1)

    theta = np.zeros((6, *shape))
    theta[(indices[2].index((1, 2)), 0, 0, 0, 0)] = 1.0
    g = green(theta)
    h = adjoint(g, 2)
    k3 = exterior(g, 2)
    u = exterior(h, 1)
    v = adjoint(k3, 3)
    e0 = np.max(np.abs(u + v - theta + theta.mean(axis=axes, keepdims=True)))
    e1 = np.max(np.abs(proj(u) - u))
    e2 = np.max(np.abs(proj(v)))
    r2 = sum(np.ix_(*([dist**2] * 4)))
    cutoff = np.clip((9 - r2) / 5, 0, 1)
    h0 = exterior(h * cutoff, 1)
    j = h0 + adjoint(k3 * cutoff, 3) - theta
    if np.any(np.abs(j[:, r2 < 0.9]) > 2 / n**4):
        raise ArithmeticError("unexpected zero-mode defect")

    def translate(x):
        return np.roll(x, n // 2, axis=1)

    def ip(x, y):
        return float(np.sum(x * y))

    e3 = abs(ip(j, translate(proj(j))) - ip(theta, translate(u)))
    e4 = abs(ip(j, h0) - ip(j, proj(j)))
    e5 = abs(ip(theta, u) - 0.5 * (1 - 1 / n**4))
    errors = np.array([e0, e1, e2, e3, e4, e5])
    if not np.isfinite(errors).all() or max(errors) > 2e-12:
        raise ArithmeticError(errors)
    print(
        "Hodge, projection, coexact, shell, local variance, diagonal errors",
        *(f"{x:.3e}" for x in errors),
    )


def lattice_coefficient(n, order):
    # One octant in three pieces, each mapped to (r,ru,rv). The numerator
    # averaged over the permutations is (2/3)*sum(omega_i^2).
    nodes, weights = leggauss(order)
    u = (1 + nodes) / 2
    w = weights / 2
    a, b = u[:, None], u[None, :]
    wab = w[:, None] * w[None, :]
    result = 0.0
    for r, wr in zip(np.pi * u, np.pi * w):
        nu2 = 4 * (np.sin(r / 2) ** 2 + np.sin(a * r / 2) ** 2 + np.sin(b * r / 2) ** 2)
        mass = 2 * np.arcsinh(np.sqrt(nu2) / 2)
        value = nu2 * np.exp(-n * mass) / (3 * np.sinh(mass))
        result += wr * r * r * np.sum(wab * value)
    return 3 * result / np.pi**3


def coefficient_test():
    print("n       n^4 P(n)             3/2 n^8 P(n)^2      quadrature delta")
    for n in (2, 4, 8, 16, 32, 64, 128):
        p, q = (lattice_coefficient(n, k) * n**4 for k in (96, 144))
        print(f"{n:3}     {q:17.13f}     {1.5 * q * q:17.13f}      {abs(p - q):.2e}")
        if not abs(p - q) < 4e-10:
            raise ArithmeticError("quadrature convergence check failed")
    if abs(q - 1 / np.pi**2) > 1e-4:
        raise ArithmeticError("unexpected large n behavior")
    print("Continuum", 1 / np.pi**2, 1.5 / np.pi**4)
    leakage = 768 * np.exp(-8) + (3 / 256) * np.exp(2)
    if not 0 < leakage < 0.35:
        raise ArithmeticError("band leakage bound failed")
    print("Band leakage bound", leakage)


if __name__ == "__main__":
    shell_test()
    coefficient_test()
