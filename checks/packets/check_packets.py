"""Finite checks of the packet estimates for the Wilson transfer.

Run with Python and NumPy. These examples test identities and failure modes.
They do not establish uniform estimates or the companion vacuum bound.
"""

from itertools import combinations, product
from math import exp, isclose, log, pi, sqrt

import numpy as np


if not __debug__:
    raise RuntimeError("Run without -O so the finite checks are active.")


def check_scales():
    for side, d in product((3, 7, 19), (3, 8, 14)):
        volume = side**3
        endpoint = 2.0**-15
        beta = (volume / endpoint)**3
        for eta in (endpoint, 4 * endpoint, 1024 * endpoint):
            r = (eta / (beta * volume))**0.25
            h = (beta * volume * eta)**-0.5
            count_scale = r / h
            assert count_scale >= volume * (1 - 1e-13)
            assert isclose(count_scale**4, beta * volume * eta**3)
            assert isclose(beta * volume * r**4, eta)
            assert isclose(1 / (beta * volume * h**2), eta)
            assert volume * count_scale * r**2 <= eta**2 * (1 + 1e-13)
            if eta == endpoint:
                assert isclose(count_scale**(2 * d), side**(6 * d))
            # Exact overlap for the normalized Gaussian exp(-|Y|^2/(2h^2)).
            overlap = (1 + 1 / (2 * beta * volume * h**2))**(-3 * d / 2)
            assert 0 <= 1 - overlap <= 3 * d * eta / 4


def layer(side):
    """Rooted volume, transverse modes, and the one-step prefactor."""
    volume = side**3
    sites = np.arange(volume).reshape((side,) * 3)
    heads = np.array([np.roll(sites, -1, axis=i).ravel() for i in range(3)])
    diff = np.eye(volume)[heads] - np.eye(volume)
    grad = np.vstack(diff)
    curl = np.zeros((3, volume, 3, volume))
    for a, (i, j) in enumerate(combinations(range(3), 2)):
        curl[a, :, i] = -diff[j]
        curl[a, :, j] = diff[i]
    curl = curl.reshape(3 * volume, 3 * volume)
    const = np.repeat(np.eye(3), volume, axis=0)
    assert np.all(curl @ grad == 0)
    assert np.all(curl @ const == 0)
    assert np.all(grad.T @ const == 0)
    momenta = 2 * pi * np.array(list(product(range(side), repeat=3))) / side
    mu = 4 * np.sum(np.sin(momenta[1:] / 2)**2, axis=1)
    eig, vectors = np.linalg.eigh(curl.T @ curl)
    positive = eig > 1e-9
    assert np.allclose(eig[positive], np.repeat(np.sort(mu), 2))
    transverse = vectors[:, positive]
    lap = grad.T @ grad
    rooted = lap[1:, 1:]
    log_cofactor = np.linalg.slogdet(rooted)[1]
    assert isclose(log_cofactor, np.log(mu).sum() - log(volume))
    assert np.diag(np.linalg.inv(rooted)).max() <= 4 * np.mean(1 / mu)
    differential = np.column_stack((-grad[:, 1:], const, transverse))
    log_jacobian = np.linalg.slogdet(differential)[1]
    assert isclose(log_jacobian, (log_cofactor + 3 * log(volume)) / 2)

    beta = 1.7e8
    for d, group_volume in ((3, 2 * pi**2), (8, 7.3)):
        # Any positive group volume cancels in the Gaussian prefactor.
        log_link = d * log(2 * pi / beta) / 2 - log(group_volume)
        log_chart = d * log_jacobian - (2 * volume + 1) * log(group_volume)
        log_root = d * ((volume - 1) * log(2 * pi / beta) - log_cofactor) / 2
        prefactor = (-3 * volume * log_link + log_chart + log_root
                     - (volume - 1) * log(group_volume))
        expected = (1.5 * d * log(beta * volume / (2 * pi))
                    + d * (volume - 1) * log(beta / (2 * pi)))
        assert isclose(prefactor, expected, abs_tol=1e-9)
        # Failing to convert constant modes to per-site coordinates matters.
        assert abs(prefactor - 1.5 * d * log(volume) - expected) > 1

    # A direct two-variable Gaussian integral per real transverse mode.
    log_mass = 0
    variances = []
    for eigenvalue in eig[positive]:
        w = np.arccosh(1 + eigenvalue / 2)
        diagonal = 1 + eigenvalue / 2 + np.sinh(w)
        precision = beta * np.array([[diagonal, -1], [-1, diagonal]])
        covariance = np.linalg.inv(precision)
        variance = 1 / (2 * beta * np.sinh(w))
        assert np.allclose(np.diag(covariance), variance, rtol=1e-11, atol=0)
        variances.append(variance)
        integral = (sqrt(beta * np.sinh(w) / pi) * sqrt(beta / (2 * pi))
                    * 2 * pi / sqrt(np.linalg.det(precision)))
        assert isclose(integral, exp(-w / 2))
        log_mass += log(integral)
    assert isclose(log_mass, -np.arccosh(1 + mu / 2).sum())
    link_var = (transverse**2) @ np.array(variances)
    assert np.allclose(link_var, np.mean(link_var), rtol=1e-10, atol=0)
    assert link_var.max() <= np.sum(1 / np.sqrt(mu)) / (2 * beta * volume)
    return heads, grad, curl, const, transverse


def shell_coordinates(triple):
    first, second, third = triple
    a = np.linalg.norm(first)
    e1 = first / a
    b, c = second @ e1, third @ e1
    residual = second - b * e1
    u = np.linalg.norm(residual)
    e2 = residual / u
    e3 = np.cross(e1, e2)
    return np.array([a, b, c, u, third @ e2, third @ e3])


def check_shells(rng):
    """The frame density, inversion, brackets, and six coordinate gradients."""
    for m in (1, 4, 16, 64, 256, 1024):
        for _ in range(8):
            a = m * rng.uniform(1, 2)
            b, c = m * rng.uniform(0.25, 0.5, 2)
            u, p, q = rng.uniform(1, 2, 3) / m
            triple = np.array([[a, 0, 0], [b, u, 0], [c, p, q]])
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(rotation) < 0:
                rotation[:, 0] *= -1
            for sign in (1, -1):
                coords = shell_coordinates(sign * triple @ rotation)
                expected = [a, b, c, u, p, sign * q]
                assert np.allclose(coords, expected, atol=2e-8, rtol=1e-10)
            brackets = 2 * np.cross(triple, np.roll(triple, 1, axis=0))
            assert np.linalg.norm(brackets, axis=1).max() < 14
            # Derivatives along the three SO(3) rotations and six scalars.
            tangent = [np.cross(axis, triple).ravel() for axis in np.eye(3)]
            tangent.extend(np.eye(9)[[0, 3, 6, 4, 7, 8]])
            jacobian = np.array(tangent).T
            assert isclose(abs(np.linalg.det(jacobian)), a**2 * u)
            inverse = np.linalg.inv(jacobian)
            assert np.linalg.norm(inverse[3:], axis=1).max() < 8
            # The frame itself can vary rapidly, unlike the coordinates.
            assert np.linalg.norm(inverse[:3], axis=1).max() >= 0.49 * m


def check_bounded_patch():
    """Tangent rank and separation from the reflected orbit for su(3)."""
    basis = []
    for i, j in combinations(range(3), 2):
        unit = np.zeros((3, 3))
        unit[i, j] = 1
        basis.extend([unit - unit.T, 1j * (unit + unit.T)])
    basis.extend([1j * np.diag([1, -1, 0]), 1j * np.diag([1, 1, -2])])

    def bracket(x, y):
        return x @ y - y @ x

    def rank(components):
        tangent = np.array([[bracket(x, y) for y in components] for x in basis])
        vectors = tangent.reshape(len(basis), -1)
        return np.linalg.matrix_rank(np.column_stack((vectors.real, vectors.imag)))

    first = 1j * np.diag([-2, -1, 3])
    second = sum(basis[0:6:2])
    third = bracket(first, second)
    assert rank([first, second, third]) == 8
    assert rank([first, first, np.zeros_like(first)]) == 6
    for sign in (1, -1):
        value = np.vdot(bracket(sign * first, sign * second), sign * third).real
        assert sign * value > 0


def unit_quaternion(x):
    radius = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.concatenate((np.cos(radius), x * np.sinc(radius / pi)), axis=-1)


def multiply(left, right):
    a, u = left[..., :1], left[..., 1:]
    b, v = right[..., :1], right[..., 1:]
    scalar = a * b - (u * v).sum(axis=-1, keepdims=True)
    return np.concatenate((scalar, a * v + b * u + np.cross(u, v)), axis=-1)


def check_actions(geometry, rng):
    """Evaluate full SU(2) plaquettes and the relative gauge kinetic term."""
    heads, grad, curl, const, transverse = geometry
    volume = heads.shape[1]
    common, displacement = rng.normal(size=(2, 3, 3))
    # Project ambient inputs so degenerate eigenbases give the same fields.
    projection = transverse @ transverse.T
    b, bp = [projection @ rng.normal(size=(len(grad), 3)) for _ in range(2)]
    xi = rng.normal(size=(volume, 3))
    xi[0] = 0
    left, right = np.tile(xi, (3, 1)), xi[heads.ravel()]
    linear = const @ displacement + b - bp + right - left
    kinetic = np.sum(linear**2) / 2
    assert isclose(kinetic, (volume * np.sum(displacement**2)
                             + np.sum((b - bp)**2) + np.sum((grad @ xi)**2)) / 2)
    spatial = np.sum((curl @ b)**2) / 2

    def plaquettes(field):
        links = unit_quaternion(field).reshape(3, volume, 4)
        value = 0
        for i, j in combinations(range(3), 2):
            path1 = multiply(links[i], links[j, heads[i]])
            path2 = multiply(links[j], links[i, heads[j]])
            value += np.sum((path1 - path2)**2) / 2
        return value

    def motion(t, small):
        x = const @ (t * common + small * displacement) + small * b
        xp = const @ (t * common) + small * bp
        transformed = multiply(multiply(unit_quaternion(small * left),
                                        unit_quaternion(xp)),
                               unit_quaternion(-small * right))
        return np.sum((unit_quaternion(x) - transformed)**2) / 2

    errors = []
    for t in (0.04, 0.02, 0.01):
        base = const @ (t * common)
        static = plaquettes(base)
        bound = sum(np.sum((2 * np.cross(common[i], common[j]))**2)
                    for i, j in combinations(range(3), 2))
        assert 0 < static <= volume * t**4 * bound / 2
        signed = [plaquettes(s * base + u * t * b)
                  for s, u in product((1, -1), repeat=2)]
        spatial_error = np.mean(signed) - static - t**2 * spatial
        motion_errors = []
        for step in (t, t**2):
            pair = [motion(s * t, s * step) for s in (1, -1)]
            motion_errors.extend((np.mean(pair) - step**2 * kinetic,
                                  (pair[0] - pair[1]) / 2))
        errors.append([spatial_error, *motion_errors])
    # Even errors are quartic or better, with two fluctuation factors.
    # The odd parts expose the lower orders discarded by sign averaging.
    expected_orders = np.array([4, 4, 3, 6, 5])
    orders = np.log2(np.abs(np.array(errors[:-1]) / np.array(errors[1:])))
    assert np.all(np.abs(orders - expected_orders) < 0.35), orders


def check_sectors(rng):
    """Compress a nonnegative contraction commuting with all (Z/3)^3 shifts."""
    labels = np.array(list(product(range(3), repeat=3)))
    group_size = len(labels)
    copies = 4
    diffs = (labels[:, None] - labels[None, :]) % 3
    ids = diffs @ np.array([9, 3, 1])
    weights = rng.uniform(size=(group_size, copies, copies))
    matrix = weights[ids].transpose(0, 2, 1, 3).reshape((group_size * copies,) * 2)
    matrix += matrix.T.copy()
    np.fill_diagonal(matrix, 0)
    matrix *= 0.08 / matrix.sum(axis=1).max()
    matrix += np.diag(1 - matrix.sum(axis=1))
    assert matrix.min() >= 0
    assert isclose(np.linalg.eigvalsh(matrix)[-1], 1)
    loss = 1 - matrix.diagonal().min()
    assert np.linalg.eigvalsh(matrix)[0] >= 1 - 2 * loss - 1e-12

    for label in labels:
        phases = np.exp(-2j * pi * (labels @ label) / 3)
        basis = np.kron(phases[:, None], np.eye(copies)) / sqrt(group_size)
        assert np.allclose(basis.conj().T @ basis, np.eye(copies))
        for direction in np.eye(3, dtype=int):
            shift = ((labels - direction) % 3) @ np.array([9, 3, 1])
            moved = basis.reshape(group_size, copies, copies)[shift].reshape(basis.shape)
            assert np.allclose(moved, np.exp(2j * pi * label @ direction / 3) * basis)
        sector = basis.conj().T @ matrix @ basis
        assert np.allclose(matrix @ basis, basis @ sector)
        assert np.linalg.eigvalsh(sector)[0] >= 1 - 2 * loss - 1e-12

    # Negative control. Without entrywise positivity a positive contraction
    # with every diagonal close to one may annihilate an entire direction.
    n = matrix.shape[0]
    bad = np.eye(n) - np.ones_like(matrix) / n
    assert np.allclose(bad @ bad, bad)
    assert bad.diagonal().min() > 0.99
    assert np.linalg.eigvalsh(bad)[0] < 1e-12
    assert np.linalg.eigvalsh(bad)[0] < 1 - 2 * (1 - bad.diagonal().min())


def main():
    rng = np.random.default_rng(20261231)
    check_scales()
    small = layer(3)
    layer(4)
    check_shells(rng)
    check_bounded_patch()
    check_actions(small, rng)
    check_sectors(rng)
    print("Packet checks passed for spatial layers L=3,4, Gaussian factors,")
    print("SU(2) shells and actions, an SU(3) patch, and 27 electric characters.")


if __name__ == "__main__":
    main()
