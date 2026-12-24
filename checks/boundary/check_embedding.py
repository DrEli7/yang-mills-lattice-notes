"""Numerical regression tests for column identities and finite symmetry averages."""

from itertools import product

import numpy as np


def random_special(rng, n, real):
    z = rng.normal(size=(n, n))
    if not real:
        z = z + 1j * rng.normal(size=(n, n))
    q, _ = np.linalg.qr(z)
    q[:, 0] *= np.linalg.det(q).conj()
    return q


def circuit(links):
    return np.linalg.multi_dot(links)


def check_columns(rng, n, real):
    eye = np.eye(n)
    old = [random_special(rng, n, real) for _ in range(4)]
    new = [random_special(rng, n, real) for _ in range(4)]
    phases = [circuit(new[:k] + old[k:]) for k in range(5)]

    def cosine(v, w):
        return np.vdot(v[:, :2], w[:, :2]).real / 2

    def angle(v, w):
        return np.arccos(np.clip(cosine(v, w), -1, 1))

    lengths = []
    largest = 0.0
    for i, (v, w) in enumerate(zip(phases, phases[1:])):
        chord = np.linalg.norm(new[i] - old[i]) ** 2 / 4
        frame = 1 - cosine(v, w)
        residual = np.linalg.norm(v[:, 2:] - w[:, 2:]) ** 2 / 4
        error = abs(chord - frame - residual)
        assert error < 1e-12
        largest = max(largest, error)
        lengths.append(angle(v, w))
    assert sum(lengths) + angle(eye, phases[4]) + 1e-12 >= angle(eye, phases[0])
    return largest


def projection(rng, n):
    """Average the complement signs, cyclic permutations and quaternionic involution."""
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    x = z - z.conj().T
    x -= np.trace(x) * np.eye(n) / n
    result = np.zeros_like(x)
    d = n - 2
    for signs in product([-1, 1], repeat=d):
        g = np.diag([1, 1, *signs])
        for shift in range(d):
            u = g.copy()
            u[2:, 2:] = np.roll(g[2:, 2:], shift, axis=0)
            result += u @ x @ u.T
    result /= d * 2**d
    j = np.eye(n)
    j[:2, :2] = [[0, 1], [-1, 0]]
    result = (result + j @ result.conj() @ j.T) / 2
    expected = np.zeros_like(x)
    expected[:2, :2] = x[:2, :2] - np.trace(x[:2, :2]) * np.eye(2) / 2
    assert np.linalg.norm(result - expected) < 1e-11
    u = np.eye(n, dtype=complex)
    u[:2, :2] = random_special(rng, 2, False)
    assert np.linalg.norm(j @ u.conj() @ j.T - u) < 1e-12


def orientation():
    e1 = np.array([[1j, 0], [0, -1j]])
    e2 = np.array([[0, 1], [-1, 0]], dtype=complex)
    e3 = e1 @ e2
    identity = np.eye(2)
    for e in (e1, e2, e3):
        assert np.array_equal(e @ e, -identity)
    for t in range(4):
        h = [1, 0, -1, 0][t] * e1 + (-1)**t * e2
        h_reflected = [1, 0, -1, 0][(2 - t) % 4] * e1 + (-1)**t * e2
        assert np.array_equal(e2 @ h_reflected @ e2.conj().T, h)
    assert np.array_equal(e2 @ e3 @ e2.conj().T, -e3)
    # The central exterior on the first block is not central on the ambient group.
    central_block = np.diag([-1, -1, 1])
    mixing = np.eye(3)
    mixing[1:, 1:] = e2.real
    assert not np.array_equal(central_block @ mixing, mixing @ central_block)
    for u in (e3, e2.real):
        for t in (0.55, 0.65, 0.75):
            v = identity * np.cos(t) + u * np.sin(t)
            signal = np.vdot(u, v).real / 2
            assert signal > 0.5
            assert abs(signal + np.vdot(u, v.conj().T).real / 2) < 1e-14
            f = -np.linalg.matrix_power(v, 4)
            assert abs(np.arccos(np.trace(f).real / 2) - (np.pi - 4 * t)) < 1e-12


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    rng = np.random.default_rng(16607)
    errors = [check_columns(rng, n, real)
              for n, real, _ in product((2, 3, 4, 5, 8), (False, True), range(64))]
    print(f"{len(errors)} real and complex circuits, largest column defect {max(errors):.3g}.")
    for n in (3, 4, 5, 8):
        for _ in range(8):
            projection(rng, n)
    orientation()
    print("Tangent projections, orientation reversal and time reflection checks passed.")


if __name__ == "__main__":
    main()
