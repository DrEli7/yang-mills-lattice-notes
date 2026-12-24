"""Finite paths, matrix corrections and the one-sided reflection estimate."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb

import numpy as np


def edge_word(vertices):
    """Enumerate an axis-aligned path with signs for the orientations."""
    for src, dst in zip(vertices, vertices[1:]):
        axes = [i for i, (u, v) in enumerate(zip(src, dst)) if u != v]
        if not axes:
            continue
        if len(axes) > 1:
            raise ValueError("A run is not parallel to a coordinate axis.")
        i = axes[0]
        sign = 1 if dst[i] > src[i] else -1
        for x in range(src[i], dst[i], sign):
            base = src[:i] + (min(x, x + sign),) + src[i + 1 :]
            yield base + (i,), sign


def fan(a, j, b=1):
    w = 2**j
    if 4 * w > a:
        raise ValueError("Endpoint regions overlap.")
    columns = [range(2**k, 2 ** (k + 1)) for k in range(j + 1)]
    rows = [list(product(range(1, 2**k + 1), repeat=b)) for k in range(j)]

    def ends(h):
        for xx in product(*columns):
            for yy in product(*rows):
                points = [(0,) * (1 + b)]
                for x, y in zip(xx, yy + (h,)):
                    old = points[-1][1:]
                    for i in range(b + 1):
                        points.append((x,) + y[:i] + old[i:])
                yield points

    for h in product(range(1, w + 1), repeat=b):
        sides = list(ends(h))
        for left, right in product(sides, repeat=2):
            yield left + [(a - pt[0],) + pt[1:] for pt in reversed(right)]


def project_last(points):
    """Compare replacing every run by a rectangle to direct projection."""
    route = []
    roots = 0.0
    projected = [pt[:-1] + (0,) for pt in points]
    for i, (src, dst) in enumerate(zip(points, points[1:])):
        route.append(src)
        if src[:-1] != dst[:-1]:
            route.extend((projected[i], projected[i + 1]))
            length = sum(abs(x - y) for x, y in zip(src, dst))
            if src[-1]:
                roots += max(length, src[-1]) ** 0.5
    route.append(points[-1])
    stack = []
    for edge, sign in edge_word(route):
        if stack and stack[-1] == (edge, -sign):
            stack.pop()
        else:
            stack.append((edge, sign))
    assert stack == list(edge_word(projected))
    return [pt[:-1] for pt in points], roots


def check_paths(a, j, b=1):
    fans, counts = [], Counter()
    for points in fan(a, j, b):
        edges = list(edge_word(points))
        labels = {e for e, _ in edges}
        assert len(labels) == len(edges)
        assert len(edges) <= a + 4 * b * 2**j
        assert all(0 < e[0] < a for e in labels if e[-1])
        assert all(0 <= y <= 2**j for e in labels for y in e[1:-1])
        roots = 0.0
        for _ in range(b):
            points, cost = project_last(points)
            roots += cost
        assert roots <= 15 * a**0.5
        assert list(edge_word(points)) == list(edge_word([(0,), (a,)]))
        assert Counter(e[0] for e, _ in edges if e[-1] == 0) == Counter(range(a))
        shifts = Counter()
        for e, sign in edges:
            if e[-1]:
                shifts[e[-1], e[e[-1]]] += sign
        assert all(v == 0 for v in shifts.values())
        counts.update(labels)
        fans.append(labels)
    conditional = [Q(sum(counts[e] for e in g), len(fans)) for g in fans]
    assert sum(conditional, Q()) / len(fans) == Q(
        sum(v * v for v in counts.values()), len(fans) ** 2
    )
    scale = Q(a, 2 ** (j * b)) + sum(
        Q(1, 2 ** (level * (b - 1))) for level in range(j + 1)
    )
    assert max(conditional) <= 8 * scale
    print(
        f"b={b}, a={a:2}, width={2**j}, paths={len(fans):5}, max overlap={max(conditional)}"
    )


def unitary(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return np.linalg.qr(z)[0]


def polar(v, k):
    eye = np.eye(v.shape[0])
    defect = eye - v.conj().T @ v
    p = np.zeros_like(v)
    for j in reversed(range(k)):
        p = p @ defect + (comb(2 * j, j) / 4**j) * eye
    return v @ p


def polar_derivative(v, y, k):
    defect = np.eye(len(v)) - v.conj().T @ v
    direction = -y.conj().T @ v - v.conj().T @ y
    p = np.zeros_like(v)
    dp = np.zeros_like(v)
    for j in reversed(range(k)):
        dp = dp @ defect + p @ direction
        p = p @ defect + (comb(2 * j, j) / 4**j) * np.eye(len(v))
    return y @ p + v @ dp


def check_derivative(rng, v, k):
    y = unitary(rng, len(v))
    tau = 2e-6
    for x in (v, (v + 7 * y) / 8, v * 0):
        value = polar_derivative(x, y, k)
        diff = (polar(x + tau * y, k) - polar(x - tau * y, k)) / (2 * tau)
        assert np.linalg.norm(value - diff) < 1e-7
        assert np.linalg.norm(value, ord=2) < 4 * (len(v) + 1) * k**0.5
        if np.linalg.norm(np.eye(len(v)) - x.conj().T @ x, ord=2) <= 0.5:
            assert np.linalg.norm(value, ord=2) < 10


def matrices():
    for k in range(1, 13):
        for i in range(101):
            t = Q(i, 100)
            poly = sum(Q(comb(2 * j, j), 4**j) * t**j for j in range(k))
            assert (1 - t**k) ** 2 <= (1 - t) * poly**2 <= 1
            assert 0 <= 1 - (1 - t) * poly**2 <= 2 * t**k
    rng = np.random.default_rng(71329)
    for d in (2, 3, 5):
        eye = np.eye(d)
        for k in (1, 3, 5, 11):
            a, b = unitary(rng, d), unitary(rng, d)
            sv = rng.uniform(size=d)
            sv[0] = 0
            sv[-1] = 1
            v = a @ np.diag(sv) @ b
            check_derivative(rng, v, k)
            phi = polar(v, k)
            loss = eye - phi.conj().T @ phi
            defect = eye - v.conj().T @ v
            assert np.linalg.eigvalsh(loss)[0] >= -1e-12
            assert (
                np.linalg.eigvalsh(2 * np.linalg.matrix_power(defect, k) - loss)[0]
                >= -1e-12
            )
            assert np.linalg.norm(phi.conj().T - polar(v.conj().T, k)) < 1e-12
            assert np.linalg.norm(a @ phi @ b - polar(a @ v @ b, k)) < 1e-12
        for _ in range(20):
            vals = np.array([unitary(rng, d) * rng.random() for _ in range(8)])
            weights = rng.random(len(vals)) ** 2
            v = vals.reshape(len(vals), -1)
            r = v.T @ v.conj() / len(v)
            rg = (v.T * weights) @ v.conj() / len(v)
            # Independently integrate over the two halves.
            rhs = np.trace(rg @ r).real
            direct = (
                sum(
                    weights[i] * abs(np.trace(x @ y.conj().T)) ** 2
                    for i, x in enumerate(vals)
                    for y in vals
                )
                / len(vals) ** 2
            )
            assert abs(rhs - direct) < 1e-12
            assert rhs >= np.trace(rg).real ** 2 / (d * d * max(weights)) - 1e-12
    print(
        "1,212 rational polar checks. Matrix reversals and 60 weighted reflection tests passed."
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    for a in (4, 7, 8, 11, 16, 17, 32):
        check_paths(a, min(2, a.bit_length() - 3))
    for a, j in ((4, 0), (8, 1), (16, 2)):
        check_paths(a, j, 2)
    try:
        next(fan(15, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("An invalid width was admitted.")
    matrices()


if __name__ == "__main__":
    main()
