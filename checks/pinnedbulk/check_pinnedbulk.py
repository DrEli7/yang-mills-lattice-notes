"""Finite tests of pinned scalar minors, the curl spectrum and face cancellation.

Each site has four positive links and six oriented faces, even at period two.
All determinants and dimensions in the first two tests are per real component.
"""

from itertools import combinations
from math import log, prod

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-11)


def complex_4d(shape):
    n = prod(shape)
    sites = np.arange(n).reshape(shape)
    neighbor = np.stack([np.roll(sites, -1, axis).ravel() for axis in range(4)], axis=1)
    head = neighbor.ravel()
    d0 = np.eye(n)[head] - np.eye(n)[np.repeat(np.arange(n), 4)]
    faces = np.array(
        [
            (4 * x + i, 4 * neighbor[x, i] + j, 4 * neighbor[x, j] + i, 4 * x + j)
            for x in range(n)
            for i, j in combinations(range(4), 2)
        ]
    )
    d1 = np.zeros((6 * n, 4 * n))
    d1[np.arange(6 * n)[:, None], faces] = (1, 1, -1, -1)
    assert not np.any(d1 @ d0)
    assert np.all(np.abs(d1).sum(axis=0) == 6)
    return d0, d1, head, faces.T


def spectrum(shape, d0, d1):
    """Compare the actual matrices with the independent periodic Fourier symbol."""
    k = np.indices(shape).reshape(4, -1).T
    symbol = np.sort(4 * np.sum(np.sin(np.pi * k / shape) ** 2, axis=1))
    delta = d0.T @ d0
    near(np.linalg.eigvalsh(delta), symbol)
    assert symbol[0] == 0 and 0 < symbol[1] <= symbol[-1] <= 16
    log_prime = np.log(symbol[1:]).sum()
    values, vectors = np.linalg.eigh(d1.T @ d1)
    positive = values > 1e-9
    near(values[~positive], 0)
    near(values[positive], np.repeat(symbol[1:], 3))
    near(np.log(values[positive]).sum(), 3 * log_prime)
    # A positive eigenvector u equals d1^* (d1 u / lambda).
    coexact = vectors[:, positive]
    near(d1.T @ ((d1 @ coexact) / values[positive]), coexact)
    near(d0.T @ coexact, 0)
    return delta, log_prime, coexact


def check_pins(d0, d1, delta, log_prime, coexact, pins):
    n, p = len(delta), len(pins)
    free = np.setdiff1d(np.arange(n), pins)
    d = d0[:, free]
    minor = d.T @ d
    sign, log_det = np.linalg.slogdet(minor)
    assert sign == 1
    slack = log_det - log_prime + log(n) + (p - 1) * log(16)
    assert slack >= -2e-11
    # Harmonic extensions of pin data, with the first pin fixed at zero.
    extension = np.eye(n)[:, pins[1:]]
    if len(free) and p > 1:
        extension[free] = np.linalg.solve(minor, -delta[np.ix_(free, pins[1:])])
    # A one-pin cofactor divided by det(minor) is a Schur determinant.
    # Its diagonal is bounded by the site degree, improving 16 to 8 here.
    schur = delta[pins[1:]] @ extension
    schur_sign, log_schur = np.linalg.slogdet(schur)
    assert schur_sign == 1
    near(log_det + log_schur, log_prime - log(n))
    assert np.all(np.diag(schur) <= 8 + 2e-11)
    assert log_schur <= (p - 1) * log(8) + 2e-11
    if p == 1:
        near(slack, 0)

    # Four constant forms plus gradients of the harmonic extensions.
    flat = np.column_stack((np.tile(np.eye(4), (n, 1)), d0 @ extension))
    basis, triangular = np.linalg.qr(flat, mode="reduced")
    assert np.min(abs(np.diag(triangular))) > 1e-9
    assert basis.shape[1] == p + 3
    near(d1 @ basis, 0)
    near(coexact.T @ basis, 0)
    # D has full column rank by the positive minor. Count all remaining modes.
    kernel = np.column_stack((coexact, basis))
    near(d.T @ kernel, 0)
    assert kernel.shape[1] + d.shape[1] == 4 * n
    return slack


def pair(left, field, right):
    return np.einsum("ni,nij,nj->n", left.conj(), field, right)


def face_ratio(d0, d1, head, faces, f, b):
    """Sum oriented links before taking absolute values, or group by faces."""
    links = (d1.T @ b.reshape(len(b), 4)).reshape(-1, 2, 2)
    grad = d0 @ f
    total = pair(grad, links, f[head]).sum()
    a, u, v, z = faces
    # The positive path uses a,u and the negative path z,v. Subtracting
    # the common opposite-corner value leaves two products of differences.
    direct = (
        pair(grad[a], b, f[head[a]])
        + pair(grad[u], b, f[head[u]])
        - pair(grad[v], b, f[head[v]])
        - pair(grad[z], b, f[head[z]])
    )
    reduced = pair(grad[z], b, grad[v]) - pair(grad[a], b, grad[u])
    near(direct, reduced)
    near(total, reduced.sum())
    near(pair(grad, links, f[head] + (17j, -23)).sum(), total)
    # Apply 2xy <= x^2 + y^2 to each pair. Each edge occurs six times.
    scale = np.linalg.norm(b, ord=2, axis=(1, 2)).max() * np.vdot(grad, grad).real
    assert abs(total) <= abs(reduced).sum() + 2e-11
    assert abs(reduced).sum() <= 3 * scale + 2e-11
    if not scale:
        return 0.0, 0.0
    return abs(total) / scale, abs(reduced).sum() / scale


def check_faces(d0, d1, head, faces, pins, rng):
    f = rng.normal(size=(d0.shape[1], 2)) + 1j * rng.normal(size=(d0.shape[1], 2))
    f[pins] = 0
    b = rng.normal(size=(len(d1), 2, 2)) + 1j * rng.normal(size=(len(d1), 2, 2))
    b -= b.conj().transpose(0, 2, 1)
    b -= np.trace(b, axis1=1, axis2=2)[:, None, None] * np.eye(2) / 2
    return face_ratio(d0, d1, head, faces, f, b)[1]


def check_equality():
    """Four alternating real components attain the constant with one pin."""
    shape = (2,) * 4
    signs = (-1.0) ** np.indices(shape).reshape(4, -1).T
    frame = np.array([[1, 0], [1j, 0], [0, 1], [0, 1j]])
    f = (signs - signs[0]) @ frame
    # U_i has first column e_i. For distinct indices U_i U_j^* is traceless,
    # skew Hermitian and sends e_j to e_i, aligning both products on the face.
    u = np.array([[[x, -y.conjugate()], [y, x.conjugate()]] for x, y in frame])
    b = np.array(
        [
            -s[i] * s[j] * (u[i] @ u[j].conj().T)
            for s in signs
            for i, j in combinations(range(4), 2)
        ]
    )
    near(b + b.conj().transpose(0, 2, 1), 0)
    near(np.trace(b, axis1=1, axis2=2), 0)
    near(face_ratio(*complex_4d(shape), f, b), [3, 3])


def edgewise_control(length):
    """Absolute values on individual links would destroy the uniform estimate."""
    shape = (length,) * 4
    n = prod(shape)
    eps = n**-0.5
    x, y = np.indices(shape, sparse=True)[:2]
    f = np.ones((*shape, 2))
    f[..., 1] = eps * (-1.0) ** x
    f[0, 0, 0, 0] = 0
    # Only B_01 is nonzero, with value (-1)^y J and ||J||_op = 1.
    # Its codifferential has only component 0 since B_01 is independent of x.
    j = np.array([[0.0, 1.0], [-1.0, 0.0]])
    b = (-1.0) ** y
    coeff = b - np.roll(b, 1, axis=1)
    head = np.roll(f, -1, axis=0)
    terms = coeff * np.sum((head - f) * (head @ j.T), axis=-1)
    energy = sum(np.sum((np.roll(f, -1, axis=i) - f) ** 2) for i in range(4))
    near(energy, 12)
    near(terms.sum(), 0)
    ratio = abs(terms).sum() / energy
    near(ratio, eps * (n - 2) / 3)
    return ratio


def heat_trace_test():
    """Subtract two log determinants at equal t so the cylinder term cancels."""
    z, weights = np.polynomial.legendre.leggauss(160)
    u = 20 * z - 8
    times = np.exp(u)

    def data(length, period):
        def modes(n):
            return 4 * np.sin(np.pi * np.arange(n) / n) ** 2

        grid = np.zeros(1)
        trace = np.ones_like(times)
        for j in (length, length, length, period):
            x = modes(j)
            grid = (grid[:, None] + x).ravel()
            trace *= np.exp(-times[:, None] * x).sum(axis=1)
        return np.log(grid[1:]).sum(), trace

    for length, period in ((3, 3), (5, 3), (5, 5), (8, 4)):
        a, ta = data(length, period)
        b, tb = data(2 * length, period)
        # The coefficient of 1 - exp(-s) is 1-8. Omitting the
        # constant mode in each determinant is essential here.
        integrand = -7 * (-np.expm1(-times)) - (tb - 8 * ta)
        assert abs(20 * np.dot(weights, integrand) - (b - 8 * a)) < 2e-7

    for beta in (13.0, 500.0, 20000.0):
        for n in (100, 500, 20000, 30000):
            c = 0.012
            var = c * min(beta, (beta * n) ** 0.5)
            gain = -0.5 * log(beta * n) + 2 * log(var)
            near(gain, 0.5 * log(beta * n) + 2 * log(c) - max(0, log(n / beta)))
    print("Four heat integrals and twelve constant-mode factors agree.")


def main():
    heat_trace_test()
    rng = np.random.default_rng(73121)
    for shape in ((2, 2, 2, 2), (2, 2, 2, 3), (2, 3, 3, 2), (3, 3, 3, 3)):
        n = prod(shape)
        d0, d1, head, faces = complex_4d(shape)
        delta, log_prime, coexact = spectrum(shape, d0, d1)
        pin_sets = [
            np.array([0]),
            np.array([n - 1]),
            np.array([0, 1]),
            np.arange(0, n, shape[-1]),
            rng.permutation(n)[: n // 2],
            np.arange(n - 1),
            np.arange(n),
        ]
        slacks = [check_pins(d0, d1, delta, log_prime, coexact, p) for p in pin_sets]
        ratios = [
            check_faces(d0, d1, head, faces, pins, rng)
            for pins in pin_sets
            for _ in range(4)
        ]
        assert max(ratios) > 0
        print(
            f"{shape} coexact={coexact.shape[1]}, {len(pin_sets)} pin sets, "
            f"max single-pin log error={max(map(abs, slacks[:2])):.2e}, "
            f"min multi-pin log slack={min(slacks[2:]):.6f}, "
            f"max face ratio={max(ratios):.6f} <= 3 ({len(ratios)} trials)"
        )
    check_equality()
    print("One-pin equality on the binary torus, total and face ratios both 3.")
    controls = [edgewise_control(length) for length in (2, 4, 8)]
    assert controls[0] < 3 < controls[1] < controls[2]
    print("Edgewise absolute-value control, L=2,4,8:", *map(float, controls))
    print("Finite checks only. No continuum or mass-gap conclusion follows.")


if __name__ == "__main__":
    main()
