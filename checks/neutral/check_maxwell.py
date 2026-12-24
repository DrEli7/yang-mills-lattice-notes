"""Small periodic Fourier tests for the alternative curvature argument."""

from itertools import combinations

import numpy as np


def check(dimension, side):
    coords = range(dimension)
    shape = (side,) * dimension

    def derivative(form):
        rank = len(next(iter(form))) + 1
        result = {}
        for block in combinations(coords, rank):
            value = np.zeros(shape)
            for j, axis in enumerate(block):
                part = form[block[:j] + block[j + 1 :]]
                value += (-1) ** j * (np.roll(part, -1, axis) - part)
            result[block] = value
        return result

    def adjoint(form):
        rank = len(next(iter(form))) - 1
        result = {}
        for block in combinations(coords, rank):
            value = np.zeros(shape)
            for axis in set(coords) - set(block):
                extended = tuple(sorted((*block, axis)))
                part = form[extended]
                value += (-1) ** extended.index(axis) * (np.roll(part, 1, axis) - part)
            result[block] = value
        return result

    def norm2(form):
        return sum(np.sum(v * v) for v in form.values())

    frequencies = []
    for axis in coords:
        line = [1] * dimension
        line[axis] = side
        frequencies.append(4 * np.sin(np.pi * np.fft.fftfreq(side).reshape(line)) ** 2)
    laplacian = sum(frequencies)
    mask = laplacian != 0
    inv = np.zeros(shape)
    inv[mask] = 1 / laplacian[mask]

    def project(form):
        g = {k: np.fft.ifftn(np.fft.fftn(v) * inv).real for k, v in form.items()}
        exact = derivative(adjoint(g))
        coexact = adjoint(derivative(g))
        for k in form:
            np.testing.assert_allclose(form[k], exact[k] + coexact[k], atol=2e-12)
        pairing = sum(np.sum(exact[k] * coexact[k]) for k in form)
        assert abs(pairing) < 5e-13 * max(1, norm2(form))
        return exact

    # The temporal coordinate is last. The support starts on a single slice.
    phi = np.zeros(shape)
    profile = np.exp(np.cos(2 * np.pi * np.arange(side) / side) - 1)
    phi[..., 0] = np.einsum("i,j->ij", profile, profile).reshape(
        (side, side) + (1,) * (dimension - 3)
    )
    for _ in range(4):
        phi = np.roll(phi, -1, 0) - phi
    phi *= side ** (5 - dimension / 2) / (2 * np.pi) ** 4
    form = {k: np.zeros(shape) for k in combinations(coords, 2)}
    form[(0, 1)] = phi
    exact = project(form)
    squared = norm2(exact)
    multiplier = (frequencies[0] + frequencies[1]) * inv
    spectral = np.sum(multiplier * abs(np.fft.fftn(phi)) ** 2) / phi.size
    np.testing.assert_allclose(squared, spectral, rtol=5e-13)

    t = dimension - 1
    jump = {k: np.roll(v, 1, t) - v for k, v in form.items()}
    cube = {k: np.zeros(shape) for k in combinations(coords, 3)}
    cube[(0, 1, t)] = phi
    correction = adjoint(cube)
    spatial = {k: jump[k] - correction[k] for k in jump}
    np.testing.assert_allclose(spatial[(0, 1)], 0, atol=1e-15)
    first, second = project(jump), project(spatial)
    for k in jump:
        np.testing.assert_allclose(first[k], second[k], atol=2e-12)
    assert 0 < norm2(first) <= norm2(spatial) + 1e-12
    assert np.linalg.norm(correction[(0, t)]) > 1e-4

    rng = np.random.default_rng(473 * dimension + side)
    field = derivative({(j,): rng.normal(size=shape) for j in coords})
    assert norm2(derivative(field)) < 1e-20
    mixed = sum(np.sum(jump[k] * field[k]) for k in jump)
    expected = sum(np.sum(spatial[k] * field[k]) for k in jump)
    np.testing.assert_allclose(mixed, expected, atol=1e-12)
    assert abs(mixed + expected) > 1e-7
    print(
        f"d={dimension}, n={side}, variance {squared:.7f}, "
        f"n times projected time difference {side * norm2(first):.7f}"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    for case in ((3, 16), (3, 24), (4, 8), (4, 16)):
        check(*case)
