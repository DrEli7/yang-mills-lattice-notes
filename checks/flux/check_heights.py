"""Tests for mobile block endpoints, the unnormalized injection and the final run."""

from collections import Counter
from itertools import product
from math import log

import numpy as np
from numpy.linalg import eigvalsh, matrix_power, norm

from check_blocks import (
    TOL,
    conjugation,
    matrix,
    ordered_kernel,
    tr,
    unitary_near_identity,
)


def endpoint_edges(length, width, height):
    """Mean occupancy for the left end, with all final heights averaged."""
    table = Counter()
    for last in range(width):
        old = [(0, height)]
        level = 1
        while level <= width:
            rows = [last] if level == width else range(height + 1, height + level + 1)
            new = list(product(range(level, 2 * level), rows))
            weight = 1 / (width * len(old) * len(new))
            for (x, y), (u, v) in product(old, new):
                for col in range(x, u):
                    table[0, col, y] += weight
                for row in range(min(y, v), max(y, v)):
                    table[1, u, row] += weight
            old = new
            level *= 2
        for x, y in old:
            for col in range(x, length // 2):
                table[0, col, y] += 1 / (width * len(old))
    return table


def geometry():
    for w in (1, 2, 4, 8, 16):
        length = 8 * w
        occ = [endpoint_edges(length, w, h) for h in range(w)]
        g2 = 0.0
        for i, j in product(range(w), repeat=2):
            score = sum(p * occ[j][e] for e, p in occ[i].items())
            g = 1 + log(w / (1 + abs(i - j)))
            assert score <= 12 * g
            g2 += g * g
        assert g2 / w**2 <= 10
        for x in occ:
            assert all(0 < p <= 1 for p in x.values())
            assert (
                sum(p for (direction, _, _), p in x.items() if direction == 0)
                == length // 2
            )
    print("Mean occupancies and conditional overlap bounds for five endpoint widths.")


def synthetic(rng, d, w):
    """Reflection-symmetric half-block kernel on two scalar section states."""
    k = np.array([[0.8, 0.2], [0.2, 0.65]])
    k /= eigvalsh(k)[-1]
    v = np.empty((2, 2, w * d, w * d), dtype=complex)
    for i, j in product(range(2 * w), repeat=2):
        if i > j:
            continue
        state, h = divmod(i, w)
        other, y = divmod(j, w)
        sl = slice(h * d, (h + 1) * d)
        sr = slice(y * d, (y + 1) * d)
        u = np.eye(d) if i == j else unitary_near_identity(rng, d)
        v[state, other, sl, sr] = u / w
        v[other, state, sr, sl] = u.conj().T / w
    half = np.block(
        [[(k @ k)[i, j] * conjugation(v[i, j]) for j in range(2)] for i in range(2)]
    )
    assert np.allclose(half, half.conj().T)
    b = half @ half
    step = np.zeros_like(b)
    mask = np.zeros_like(b)
    u = np.empty((2, 2, w, d, d), dtype=complex)
    for h in range(w):
        col = np.zeros((w * d, d))
        col[h * d : (h + 1) * d] = np.eye(d)
        embed = np.kron(np.eye(2), conjugation(col))
        u[0, 1, h] = np.linalg.qr(matrix(rng, d))[0]
        u[1, 0, h] = u[0, 1, h].conj().T
        u[0, 0, h] = u[1, 1, h] = np.diag([-1] + [1] * (d - 1))
        kernel = np.block(
            [[k[i, j] * conjugation(u[i, j, h]) for j in range(2)] for i in range(2)]
        )
        step += embed @ kernel @ embed.conj().T
        mask += embed @ embed.conj().T
    injection = np.kron(np.eye(2), np.eye(w * d).reshape((-1, 1)))
    assert norm(injection.conj().T @ injection - w * d * np.eye(2)) < TOL
    return k, b, step, mask, injection, v, u


def direct(k, v, u, n, r, d, w):
    """Enumerate all scalar paths to compute the sum of winding squares."""
    ans = 0.0
    length = 2 * n + r
    for states in product(range(2), repeat=length):
        path = states + (states[0],)
        weight = 1.0
        block = np.eye(w * d)
        for t in range(length):
            i, j = path[t : t + 2]
            weight *= (k @ k)[i, j] if t < 2 * n else k[i, j]
            if t < 2 * n:
                block = block @ v[i, j]
        for h in range(w):
            y = block[h * d : (h + 1) * d, h * d : (h + 1) * d]
            for t in range(2 * n, length):
                i, j = path[t : t + 2]
                y = y @ u[i, j, h]
            ans += w * weight * abs(np.trace(y)) ** 2
    return ans


def root_power(x, power):
    if power == 0:
        return np.eye(len(x))
    eig, u = np.linalg.eigh(x)
    assert min(eig) >= -TOL
    return (u * np.maximum(eig, 0) ** power) @ u.conj().T


def schatten(x, exponent):
    return norm(np.linalg.svd(x, compute_uv=False), ord=exponent)


def test_traces(data, n, r, d, w):
    k, b, step, mask, injection, v, u = data
    s = 4
    length = s * n + r
    z = tr(matrix_power(k, length))
    residual = w * (mask if r == 0 else matrix_power(step, r))

    def lift(v):
        return injection @ matrix_power(k, v) @ injection.conj().T

    assert eigvalsh(residual - lift(r) / d)[0] >= -TOL
    assert eigvalsh(w * step - lift(1) / d)[0] < -1e-4
    assert norm(b @ lift(s) - lift(s) @ b) > 1e-4
    total = tr(matrix_power(b, n) @ residual)
    if n == 4:
        assert abs(total - direct(k, v, u, n, r, d, w)) < TOL
    mu = [tr(matrix_power(b, j) @ lift(length - s * j)) / z for j in range(n + 1)]
    assert abs(mu[0] - w * d) < TOL
    assert mu[1] <= d + TOL and mu[2] >= d / 2
    h = mu[n]
    assert 0 < h <= d * total / z + TOL
    assert h >= mu[2] ** (n - 1) / mu[1] ** (n - 2) - TOL

    f1 = injection.conj().T @ b @ injection
    base = schatten(f1, length / s) / z ** (s / length)
    assert base <= d * d ** (2 * s / length) + TOL
    pairs = 0
    for p in range(1, n):
        for q in range(s, length - s * p + 1):
            theta = (s * p + q) / (2 * length)
            tau = (p - 1) / (n - 1)
            q0 = (q - r * tau) / (1 - tau)
            assert 0 <= q0 <= length - s + TOL
            mat = root_power(b, p / 2) @ injection @ root_power(k, q / 2)
            lhs = schatten(mat, 1 / theta)
            rhs = base ** ((1 - tau) / 2) * z**theta * h ** (tau / 2)
            assert lhs <= rhs + TOL
            pairs += 1

    # A product of three consecutive kernels, including the special
    # insertion with its prefactor w. Compare positive coefficient
    # matrices after lifting back from the scalar space.
    grouped = b @ residual @ b
    factor = matrix_power(k, 2 * s + r)
    size = (w * d) ** 2
    cost = max(
        norm(grouped[i * size : (i + 1) * size, j * size : (j + 1) * size])
        / factor[i, j]
        for i, j in product(range(2), repeat=2)
    )
    assert cost <= d
    ordered_kernel(grouped, cost * lift(2 * s + r), w * d)

    words = 0
    for gaps in product((False, True), repeat=n - 2):
        if all(gaps):
            continue
        # Merge the trailing gap into the initial marked cyclic run.
        rotated = list(gaps)
        while rotated[-1]:
            rotated.insert(0, rotated.pop())
        word = np.eye(len(b))
        run = 2 * s + r
        count = 0
        for gap in rotated:
            if gap:
                run += s
            else:
                if run:
                    word = word @ lift(run)
                    run = 0
                    count += 1
                word = word @ b
        power = (n - 2 - sum(gaps) - count) / (n - 1)
        assert power >= 0
        assert abs(tr(word)) / z <= base ** (count - power) * h**power + TOL
        words += 1
    return pairs, words


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    rng = np.random.default_rng(514778)
    geometry()
    pairs = words = 0
    for d, w in ((2, 2), (2, 3)):
        data = synthetic(rng, d, w)
        for n, r in product((4, 8), (0, 2)):
            a, b = test_traces(data, n, r, d, w)
            pairs += a
            words += b
    print(f"{pairs} Schatten interpolation tests and {words} normalized word bounds.")
    print("Height-resolved trace sums checked by independent scalar path enumeration.")


if __name__ == "__main__":
    main()
