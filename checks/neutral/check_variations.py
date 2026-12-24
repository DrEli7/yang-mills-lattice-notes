"""Small SU(2) shifts with three noncommuting generators and actual path transports."""

from functools import cache
from itertools import product
from math import cos, sin

import numpy as np

from check_frame import at, leg, profile, rectangle, rounded

IDENTITY = np.eye(2, dtype=complex)
BASIS = 1j * np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
SCALE = 2
ROOT = (0, 0, 0)


def norm(x):
    return np.linalg.norm(x) / np.sqrt(2)


def exponential(a):
    r = norm(a)
    return cos(r) * IDENTITY + (sin(r) / r if r > 0 else 1) * a


def trace(x):
    return 0.5 * np.trace(x).real


def path(field, edges):
    u = IDENTITY
    for e, orientation in edges:
        link = field(e)
        u = u @ (link if orientation == 1 else link.conj().T)
    return u


def rotations(field):
    @cache
    def element(e):
        x, axis = e
        if axis != 0:
            return 0 * IDENTITY
        v = sum(float(profile(x, j + 1, SCALE)) * b for j, b in enumerate(BASIS))
        if norm(v) == 0:
            return v
        anchor = (x[0], 0, 0)
        total = 0 * IDENTITY
        # L=2 leaves just one random level and two transverse coordinates.
        for s, t in product(range(2), repeat=2):
            point = (x[0], rounded(x[1], 1, s), rounded(x[2], 1, t))
            edges = (
                list(leg(ROOT, anchor)) + list(leg(anchor, point)) + list(leg(point, x))
            )
            assert all(a != 0 or y[1] == 0 for (y, a), _ in edges)
            p = path(field, edges)
            total += p.conj().T @ v @ p / 4
        return total

    return element


def shifted(field, a, step):
    @cache
    def transformed(e):
        return exponential(-step * a(e)) @ field(e)

    return transformed


def frame(field, step):
    vectors = np.zeros((3, 3))
    for x, y in product(range(2, 4), repeat=2):
        z = (x, y, 0)
        waypoint = (1, 1, 0)
        s = path(field, list(leg(ROOT, waypoint)) + list(leg(waypoint, z)))
        for i in range(3):
            q = path(field, rectangle(z, i + 1, SCALE))
            f = s @ (q - IDENTITY) @ s.conj().T
            for j, b in enumerate(BASIS):
                vectors[j, i] += trace(b.conj().T @ f) / (4 * step * SCALE)
    return vectors


def check_action(original, a, e, transverse, step):
    x, axis = e
    y = at(x, transverse, 1)
    f = (y, axis)
    side = (x, transverse)

    def face(field):
        top = (at(x, axis, 1), transverse)
        return field(e) @ field(top) @ field(f).conj().T @ field(side).conj().T

    u = face(original)
    left = a(e)
    right = original(side) @ a(f) @ original(side).conj().T

    def order(s):
        return exponential(s * right) @ exponential(-s * left)

    changed = face(shifted(original, a, step))
    np.testing.assert_allclose(trace(changed), trace(order(step) @ u), atol=3e-15)
    d2 = right @ right - 2 * right @ left + left @ left
    d2 = exponential(step * right) @ d2 @ exponential(-step * left)
    second = -trace(d2 @ u)
    h = 0.0002
    numerical = -trace((order(step + h) - 2 * order(step) + order(step - h)) @ u) / h**2
    assert abs(second - numerical) < 1e-7
    difference = norm(left - right)
    bound = (
        difference**2
        + (norm(u - IDENTITY) + step * difference)
        * (norm(left) + norm(right))
        * difference
    )
    assert abs(second) <= bound + 1e-12
    wrong = exponential(-step * left) @ exponential(step * right)
    return abs(trace(wrong @ u) - trace(changed))


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    rng = np.random.default_rng(732128)
    step = 0.063

    @cache
    def field(e):
        return exponential(np.tensordot(rng.normal(size=3) * 0.2, BASIS, axes=(0, 0)))

    def flat(e):
        return IDENTITY

    flat_changed = shifted(flat, rotations(flat), step)
    predicted = np.eye(3) * sin(step * SCALE) / (step * SCALE)
    np.testing.assert_allclose(frame(flat_changed, step), predicted, atol=1e-14)
    a = rotations(field)
    changed = shifted(field, a, step)
    b = rotations(changed)
    restored = shifted(changed, b, -step)
    active = 0
    largest_wrong = 0
    for x in product(range(6, 11), range(8, 33), range(-2, 3)):
        e = (x, 0)
        if norm(a(e)) == 0:
            continue
        active += 1
        np.testing.assert_allclose(a(e), b(e), atol=1e-15)
        np.testing.assert_allclose(restored(e), field(e), atol=1e-14)
        for j in (1, 2):
            largest_wrong = max(largest_wrong, check_action(field, a, e, j, step))
    assert active == 135 and largest_wrong > 1e-7
    print(f"Flat frame diagonal {predicted[0, 0]:.10f}")
    print(f"{active} SU(2) links inverted and {2 * active} second derivatives checked")
    print(f"Reversed product discrepancy {largest_wrong:.3e}")


if __name__ == "__main__":
    main()
