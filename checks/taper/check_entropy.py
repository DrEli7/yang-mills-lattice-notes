"""Check the discrete radial profile and relative entropies in a planar Z2 example."""

import math

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def taper(x, y, r):
    d2 = np.maximum(x * x + y * y, r * r)
    return np.maximum(0.0, 2.0 - np.log(d2) / (2 * math.log(r)))


def laplacian_check(r, dx, dy):
    a = np.arange(-r * r - 3, r * r + 4)
    x = a[None, :] + dx
    total = inner = outer = middle = 0.0
    for first in range(0, a.size, 64):
        y = a[first : first + 64, None] + dy
        f = taper(x, y, r)
        lap = -4 * f
        for sign in (-1, 1):
            lap += taper(x + sign, y, r) + taper(x, y + sign, r)
        d2 = x * x + y * y
        band1 = (d2 >= (r - 1) ** 2) & (d2 <= (r + 1) ** 2)
        band2 = (d2 >= (r * r - 1) ** 2) & (d2 <= (r * r + 1) ** 2)
        total += np.sum(lap)
        size = np.abs(lap) * math.log(r)
        inner += np.sum(size[band1])
        outer += np.sum(size[band2])
        middle += np.sum(size[~(band1 | band2)])
    assert abs(total) < 1e-7
    assert 5 < inner < 8 and 5 < outer < 8
    assert middle * r**2 < 10
    return inner + outer + middle, middle * r**2


def kl(p, q):
    return np.sum(p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q)))


def sign_law(beta, r):
    # Independent plaquette signs on a planar open box with a zero collar.
    a = np.arange(-r * r - 4, r * r + 4) + 0.5
    x, y = a[None, :], a[:, None]
    q = taper(x, y, r)
    p = 1 / (1 + np.exp(2 * beta * q))
    assert np.array_equal(q, q.T)
    lap = -4 * q
    cost = 0.0
    for axis in (0, 1):
        for direction in (-1, 1):
            shifted = np.roll(q, direction, axis=axis)
            lap += shifted
            z = 1 / (1 + np.exp(2 * beta * shifted))
            direct = kl(p, z)
            exact = 2 * beta * np.sum((shifted - q) * p)
            assert direct > 0 and abs(direct - exact) < 2e-11
            cost += direct
            qhalf = (q + shifted) / 2
            assert np.array_equal(qhalf, np.roll(np.flip(qhalf, axis), direction, axis))
            half = 1 / (1 + np.exp(2 * beta * qhalf))
            log_h = np.sum(np.log(np.sqrt(p * z) + np.sqrt((1 - p) * (1 - z))))
            assert log_h < 0
            assert abs(kl(p, half) - direct / 2 - log_h) < 2e-11
            assert np.max(np.abs(half - (p + z) / 2)) > 1e-9
    assert abs(cost - 2 * beta * np.sum(lap * p)) < 2e-11
    return cost


def main():
    for r in (8, 11, 16, 24, 32):
        values = [laplacian_check(r, i / 2, j / 2) for i in range(2) for j in range(2)]
        a, b = np.array(values).T
        print(
            f"R={r}: scaled absolute sum [{min(a):.6f}, {max(a):.6f}], bulk {max(b):.6f}"
        )
    for beta in (0.25, 1.0, 2.75):
        values = [sign_law(beta, r) for r in (2, 3, 4, 6, 9)]
        print(
            f"Four-shift entropy sum at beta={beta}:",
            [round(float(z), 6) for z in values],
        )


if __name__ == "__main__":
    main()
