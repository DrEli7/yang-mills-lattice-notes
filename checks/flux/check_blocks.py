"""Finite-dimensional checks of the estimates with unequal winding intervals.

These are deterministic synthetic transfer kernels. They exercise the two
different orders in the proof and include a failure for an odd remainder.
"""

from itertools import product

import numpy as np
from numpy.linalg import eigvalsh, matrix_power, norm

TOL = 5e-11


def matrix(rng, d):
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))


def conjugation(v):
    return np.kron(v, v.conj())


def assemble(weights, blocks):
    return np.block(
        [
            [weights[i, j] * conjugation(blocks[i, j]) for j in range(len(weights))]
            for i in range(len(weights))
        ]
    )


def coefficient(op, d):
    # Rearrange the (output i,j and input k,l) indices as (i,k and j,l).
    return op.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d * d, d * d)


def ordered_kernel(a, b, d):
    for i in range(0, len(a), d * d):
        for j in range(0, len(a), d * d):
            delta = (b - a)[i : i + d * d, j : j + d * d]
            coeff = coefficient(delta, d)
            assert np.allclose(coeff, coeff.conj().T, atol=TOL)
            assert eigvalsh(coeff)[0] >= -TOL


def tr(a):
    value = np.trace(a)
    assert abs(value.imag) < TOL
    return value.real


def unitary_near_identity(rng, d):
    x = matrix(rng, d)
    eig, u = np.linalg.eigh((x + x.conj().T) / (32 * d) ** 0.5)
    return (u * np.exp(1j * eig)) @ u.conj().T


def example(rng, d, states, s):
    k = rng.uniform(0.1, 1.0, (states, states))
    k = k @ k.T
    k /= eigvalsh(k)[-1]
    eye = np.eye(d)
    p = np.outer(eye.ravel(), eye.ravel()) / d
    e = np.kron(k, p)
    steps = np.empty((states, states, d, d), dtype=complex)
    halves = np.empty_like(steps)
    for i in range(states):
        for j in range(states):
            halves[i, j] = unitary_near_identity(rng, d) @ np.diag(
                rng.uniform(0.9, 1.0, d)
            )
            if i < j:
                steps[i, j] = np.linalg.qr(matrix(rng, d))[0]
                steps[j, i] = steps[i, j].conj().T
            elif i == j:
                steps[i, i] = eye
                steps[i, i, 0, 0] = -1
    a = assemble(matrix_power(k, s // 2), halves)
    b = a @ a.conj().T
    c = assemble(k, steps)
    assert np.allclose(c.conj().T, c, atol=TOL)
    assert eigvalsh(b)[0] >= -TOL
    assert norm(b @ e - e @ b) > 1e-6
    # Positive order may fail with an odd number of extra steps.
    assert eigvalsh(c - e)[0] < -1e-5
    assert np.allclose(c @ np.kron(np.eye(states), p), e, atol=TOL)
    return k, b, e, c, halves


def noise(rng, d, weights, cost):
    data = np.empty((*weights.shape, d, d), dtype=complex)
    for i, j in np.ndindex(weights.shape):
        v = matrix(rng, d)
        data[i, j] = v * cost**0.5 / norm(v, ord=2)
    return assemble(weights, data)


def direct_h(k, halves, s, length, z):
    side = matrix_power(k, s // 2)
    comp = matrix_power(k, length - s)
    ans = 0.0
    for i, j, m in product(range(len(k)), repeat=3):
        v = halves[i, j] @ halves[m, j].conj().T
        ans += side[i, j] * side[j, m] * comp[m, i] * norm(v) ** 2 / len(v)
    return ans / z


def compare(rng, d, s, n, r, data):
    k, b, e, c, halves = data
    length = s * n + r
    z = tr(matrix_power(k, length))
    cr, er, es = matrix_power(c, r), matrix_power(e, r), matrix_power(e, s)
    assert eigvalsh(cr - er)[0] >= -TOL
    if r:
        ordered_kernel(cr, d * d * er, d)
    mu = [
        tr(matrix_power(b, j) @ matrix_power(e, length - s * j)) / z
        for j in range(n + 1)
    ]
    assert abs(mu[0] - 1) < TOL
    for i in range(1, n):
        assert mu[i] ** 2 <= mu[i - 1] * mu[i + 1] + TOL
    assert abs(mu[1] - direct_h(k, halves, s, length, z)) < TOL
    h = mu[-1]
    second = tr(matrix_power(b, n) @ cr) / z
    assert h + TOL >= mu[1] ** n
    assert second + TOL >= h > 0 and mu[1] > 0.5

    cost_s, cost_r = 0.004, 0.002 if r else 0.0
    ds = noise(rng, d, matrix_power(k, s), cost_s)
    dr = noise(rng, d, matrix_power(k, r), cost_r)
    ordered_kernel(ds, d * d * cost_s * es, d)
    ordered_kernel(dr, d * d * cost_r * er, d)
    lhs = tr(matrix_power(b + ds, n) @ (cr + dr)) / (z * second) - 1
    rhs = d * d * ((1 + cost_r) * (1 + d * d * cost_s / mu[1]) ** n - 1)
    assert 0 < lhs <= rhs + TOL

    terms = 0.0
    for mask in product((0, 1), repeat=n):
        m = sum(mask)
        word = np.eye(len(e))
        inserted = np.eye(len(e))
        for marker in mask:
            word = word @ (es if marker else b)
            inserted = inserted @ (ds if marker else b)
        bounded = tr(word @ er) / z
        assert -TOL < bounded <= h ** ((n - m) / n) + TOL
        term = tr(inserted @ (cr + dr)) / z
        assert term >= -TOL
        if m:
            assert term <= (d * d * cost_s) ** m * d * d * (1 + cost_r) * bounded + TOL
        terms += term
    assert abs(terms / second - 1 - lhs) < TOL
    return 2**n


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    rng = np.random.default_rng(802229)
    words = 0
    for d, states, s in ((2, 3, 4), (3, 2, 6)):
        data = example(rng, d, states, s)
        for n in range(2, 7):
            for r in range(0, s, 2):
                words += compare(rng, d, s, n, r, data)
    print(f"{words} cyclic words, positive and completely positive comparisons passed.")
    print("Odd remainders included as negative controls.")


if __name__ == "__main__":
    main()
