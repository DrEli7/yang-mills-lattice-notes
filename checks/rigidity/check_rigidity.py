"""Finite tests for the estimates in notes/rigidity.tex.

No finite matrix is asserted to realize the continuum local net. The
following tests isolate positivity, time propagation, truncation and the
scalar inequality for the polar isometry. The time integral for X and
the interior analytic function are evaluated without quadrature.
"""

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O.")

TOL = 3.e-10


def adj(a):
    return a.conj().T


def norm(a):
    return np.linalg.norm(a, ord=2)


def random_matrix(rng, n):
    return (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(n)


def positive_bound(h, b, mask):
    k = np.diag(h)
    comm = k @ b - b @ k
    double = b @ comm - comm @ b
    use = np.ix_(mask, mask)
    assert norm(1j * comm[use])**2 <= 2 * max(h[mask]) * norm(double) + TOL


def polar(f, omega):
    left, s, right = np.linalg.svd(f, full_matrices=False)
    partial = (left * (s > 1.e-10)) @ right
    root = (adj(right) * s) @ right
    assert norm(partial @ root - f) < TOL
    y = f @ omega
    m1 = np.vdot(y, partial @ omega)
    assert abs(m1.imag) < TOL
    assert m1.real * norm(adj(f) @ y) + TOL >= norm(y)**3
    return partial


def one_case(rng, n, width):
    energy = np.r_[0., 0.37, 1., rng.uniform(1.05, 11., n - 3)]
    mask = energy <= 1
    a = random_matrix(rng, n)
    b = (a + adj(a)) / 2
    momentum = rng.uniform(-1., 1., n) * energy
    for k in (energy, energy - momentum, energy + momentum):
        positive_bound(k, b, mask)

    eye = np.eye(n)
    omega = eye[:, 0]
    gap = energy[:, None] - energy
    raw = b.copy()
    raw[0, 0] = 0.
    f = raw * np.sinc(0.1 * gap)
    derivative = -1j * gap * f
    v = polar(derivative, omega)
    scaled = (4 * f + 9 * eye)
    assert norm(polar(-1j * gap * scaled, omega) - v) < TOL
    singular = a.copy()
    singular[:, -1] = 0
    singular_v = polar(singular, omega)
    assert norm(singular_v[:, -1]) < TOL
    for lam in (0.02, 0.4, 2.):
        d = f @ np.linalg.inv(eye + lam**2 * adj(f) @ f)
        big = 1 / (2 * lam)
        assert norm(d) <= big + TOL and norm(d @ omega) <= norm(f @ omega) + TOL
        errors = norm((f - d)[:, mask]) + norm((f - adj(d))[:, mask])
        assert errors <= lam * norm((f @ f)[:, mask]) + TOL
        # Average over [-width/2,width/2].
        x = (adj(d) @ d) * np.sinc(width * gap / (2 * np.pi))
        assert abs(x[0, 0] - norm(d @ omega)**2) < TOL
        assert min(np.linalg.eigvalsh(x)) >= -TOL
        for ell in (1.e-5, 0.1, 0.9):
            e = np.linalg.solve(x + ell * eye, x)
            remain = eye - e
            assert norm(adj(remain) @ x @ remain) <= ell / 4 + TOL
            assert norm(e[:, mask])**2 <= norm(e[np.ix_(mask, mask)]) + TOL
            for depth in (0.02, 0.25, 1.5):
                for t in (-0.7, 0., 0.6):
                    z = t - 1j * depth
                    left = np.exp(1j * z * (energy[mask] - 1.))
                    right = np.exp(-1j * z * energy)
                    value = left[:, None] * d[mask, :] @ (right[:, None] * remain)
                    beta = width * depth / (np.pi * ((abs(t) + width / 2)**2 + depth**2))
                    bound = big * min(1., (ell / (4 * big**2))**(beta / 2))
                    assert norm(value) <= bound + TOL


def main():
    rng = np.random.default_rng(271828)
    for n in (4, 9, 13):
        for width in (0.11, 0.7, 2.):
            one_case(rng, n, width)
    # Annular inversion with a compact, smooth radial plateau.
    def cutoff(x):
        if x <= 3:
            return 1.
        if x >= 4:
            return 0.
        return 1. / (1. + np.exp(1. / (4. - x) - 1. / (x - 3.)))

    for _ in range(80):
        p = rng.normal(size=3)
        p *= rng.uniform(1., 4.2) / norm(p)
        m = cutoff(norm(p)) - cutoff(2 * norm(p))
        h = -1j * p * m / (p @ p)
        assert abs(1j * p @ h - m) < TOL
    print("Verified finite commutator, effect, Poisson, polar and multiplier estimates.")


if __name__ == "__main__":
    main()
