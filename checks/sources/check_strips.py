"""Test the strip compression and noncommuting phase on two parallel links over Z/7Z."""

from math import factorial

import numpy as np


def compressed_coefficients(base, tilt, projection, steps, degree):
    """Expand (projection T_z projection)^steps, truncating only by degree."""
    coefficients = [
        projection @ (base * tilt**j / factorial(j)) @ projection
        for j in range(degree + 1)
    ]
    out = [np.eye(len(base))] + [np.zeros_like(base)] * degree
    for _ in range(steps):
        out = [
            sum(out[j] @ coefficients[k - j] for j in range(k + 1))
            for k in range(degree + 1)
        ]
    return out


def check():
    n, beta, period, steps = 7, 1.35, 6, 4
    root = np.exp(2j * np.pi / n)
    a, b = np.indices((n, n)).reshape(2, -1)
    x = root ** np.stack([a, b], axis=1)
    action = 1 - np.real(x[:, 0] * x[:, 1].conj())
    potential = np.exp(-0.5 * beta * action)
    norm_squared = np.sum(abs(x[:, None] - x[None, :]) ** 2, axis=2)
    base = np.outer(potential, potential) * np.exp(-0.5 * beta * norm_squared) / len(x)
    # The diagonal gauge subgroup acts trivially on these parallel links.
    rotations = np.stack(
        [np.eye(len(x))[((a + g) % n) * n + (b + g) % n] for g in range(n)]
    )

    def projector(k):
        return sum(
            np.mean(root ** (-q * np.arange(n))[:, None, None] * rotations, axis=0)
            for q in range(-2 * k, 2 * k + 1)
        )

    invariant = projector(0)
    band = projector(1)
    for p in (invariant, band):
        np.testing.assert_allclose(p, p.conj().T, atol=1e-13, rtol=0)
        np.testing.assert_allclose(p @ p, p, atol=1e-13, rtol=0)
        np.testing.assert_allclose(p @ base, base @ p, atol=1e-13, rtol=0)
    power = np.linalg.matrix_power(base, period)
    outside = invariant @ np.linalg.matrix_power(base, period - steps)
    z0 = np.trace(invariant @ power).real
    h = 1 + 0.35j
    coordinate = np.real(np.conj(h) * x[:, 0])
    tilt = coordinate[:, None] - coordinate[None, :]

    def normalized_trace(mat):
        return np.trace(outside @ mat) / z0

    # Direct telescoping computes the coefficients independently of projection.
    block = np.linalg.matrix_power(base, steps)
    direct = np.array(
        [normalized_trace(block * tilt**j / factorial(j)) for j in range(3)]
    )

    def compare(p):
        return max(
            abs(
                direct
                - [
                    normalized_trace(u)
                    for u in compressed_coefficients(base, tilt, p, steps, 2)
                ]
            )
        )

    discrepancy = compare(band)
    negative_control = compare(invariant)
    if not (discrepancy < 1e-12 and negative_control > 1e-4):
        raise ArithmeticError(("Taylor coefficients", discrepancy, negative_control))

    z = 0.63 + 1.2j
    phase = np.diag(np.exp(1j * z.imag * coordinate))
    if not np.linalg.norm(phase @ invariant - invariant @ phase) > 0.1:
        raise ArithmeticError("the phase should mix the gauge types")
    rotated = phase @ power @ phase.conj().T
    for rotation in rotations:
        if (
            not abs(np.trace(rotation @ rotated))
            <= np.trace(rotation @ power) + 1e-12 * z0
        ):
            raise ArithmeticError("phase trace bound")
    # Work with normalized traces. The band contains five one-dimensional types.
    compressed = band @ phase @ base @ phase.conj().T @ band
    after = np.trace(band @ rotated) / z0
    before = np.trace(np.linalg.matrix_power(compressed, period)) / z0
    shifted = band @ (base * np.exp(z * tilt)) @ band
    singular_values = np.linalg.svd(shifted, compute_uv=False)
    schatten = (
        np.sum(singular_values**period)
        * np.exp(-period * z.real**2 * abs(h) ** 2 / (2 * beta))
        / z0
    )
    if not max(abs(before.imag), abs(after.imag)) < 1e-12:
        raise ArithmeticError("unexpected imaginary part in positive traces")
    if not (0 < schatten <= before.real + 1e-12 <= after.real + 2e-12 <= 5 + 3e-12):
        raise ArithmeticError(("Schatten or trace inequality", schatten, before, after))
    print(
        f"Taylor error to degree 2 = {discrepancy:.3e}, invariant-only error = {negative_control:.6f}"
    )
    print(
        f"Rescaled Schatten, Jensen and phase trace bounds = {schatten:.8f} <= {before.real:.8f} <= {after.real:.8f} <= 5"
    )


if __name__ == "__main__":
    check()
