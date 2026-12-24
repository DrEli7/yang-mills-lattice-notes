"""Compare infinite, reflecting-box and smoothly cut off spatial Green functions."""

import numpy as np
from scipy.fft import dctn, idctn
from scipy.special import ive
from numpy.polynomial.legendre import leggauss


def g3_list(r, order=128):
    # Integrate one Fourier coordinate exactly. Split the two positive
    # coordinates as (s,st) to regularize the origin.
    q, w = leggauss(order)
    s = np.pi * (1 + q[:, None]) / 2
    t = (1 + q[None, :]) / 2
    xi = 4 * (np.sin(s / 2) ** 2 + np.sin(s * t / 2) ** 2)
    m = 2 * np.arcsinh(np.sqrt(xi) / 2)
    weight = w[:, None] * w[None, :] * s / (4 * np.pi * np.sinh(m))
    return np.array([(weight * np.exp(-j * m)).sum() for j in r])


def neumann(s, r):
    size = 2 * s + 1
    k = 4 * np.sin(np.pi * np.arange(size) / (2 * size)) ** 2
    eigenvalues = k[:, None, None] + k[None, :, None] + k[None, None, :]
    eigenvalues[0, 0, 0] = np.inf
    src = np.zeros_like(eigenvalues)
    root = (s, s, s)
    target = (s + r, s, s)
    src[root] = 1
    src[target] = -1
    f = idctn(dctn(src, norm="ortho", type=2) / eigenvalues, norm="ortho", type=2)
    resistance = f[root] - f[target]
    energy = 0.0
    div = np.zeros_like(f)
    for axis in range(3):
        v = np.moveaxis(f, axis, 0)
        out = np.moveaxis(div, axis, 0)
        j = v[:-1] - v[1:]
        energy += np.sum(j**2)
        out[:-1] += j
        out[1:] -= j
    if (
        not np.isfinite(f).all()
        or max(np.max(np.abs(div - src)), abs(energy - resistance)) > 1e-11
    ):
        raise ArithmeticError("free-boundary Green identity")
    return resistance, float(np.max(np.abs(div - src))), f


def infinite_poles(s, r, order=96):
    """Use heat-kernel quadrature to evaluate both poles off the coordinate axis."""
    q, w = leggauss(order)
    u = (1 + q) / 2
    # t = (u / (1-u))**2. Each scaled Bessel function includes exp(-2t).
    t = (u / (1 - u)) ** 2
    dt = w * u / (1 - u) ** 3
    values = ive(np.arange(s + r + 1)[:, None], 2 * t[None, :])
    axis = np.arange(-s, s + 1)
    base = values[abs(axis)]

    def pole(offset):
        return np.einsum(
            "it,jt,kt,t->ijk", values[abs(axis - offset)], base, base, dt, optimize=True
        )

    return pole(0), pole(r)


def cutoff_current(s, r, f, infinite):
    """Check the current and energy of a cutoff equal to one near the poles."""
    x = (s, s, s)
    y = (s + r, s, s)
    first, second = infinite_poles(s, r)
    axis = np.arange(-s, s + 1)

    def smooth(z):
        a = np.zeros_like(z)
        a[z > 0] = np.exp(-1 / z[z > 0])
        return a

    t = 3 - 4 * np.abs(axis) / s
    g = smooth(t) / (smooth(t) + smooth(1 - t))
    cutoff = g[:, None, None] * g[None, :, None] * g[None, None, :]
    fx, fy = cutoff * first, cutoff * second
    potential = fx - fy
    pole_error = abs(potential[x] - potential[y] - infinite)
    other = np.maximum(np.abs(axis)[None, :, None], np.abs(axis)[None, None, :])
    weight = sum(
        1 / (1 + np.maximum(np.abs(axis - offset)[:, None, None], other))
        for offset in (0, r)
    )
    current_error = energy = mixed = 0.0
    for dim in range(3):
        diff = np.diff(potential, axis=dim)
        current_error = max(
            current_error, float(np.max(np.abs(diff - np.diff(f, axis=dim))))
        )
        energy += np.sum(diff**2)
        a, b, p = (np.moveaxis(v, dim, 0) for v in (fx, fy, weight))
        mixed += np.sum(((a[:-1] * b[1:] - b[:-1] * a[1:]) / p[:-1]) ** 2)
    scaled = (s * s * current_error, s * abs(energy - infinite), (1 + r) * mixed)
    if (
        not np.isfinite((pole_error, *scaled)).all()
        or pole_error > 1e-10
        or max(scaled) > 2
    ):
        raise ArithmeticError(("cutoff current or energy", pole_error, scaled))
    return scaled


if __name__ == "__main__":
    rr = [0, 1, 2, 4, 8, 16, 32, 64]
    a = g3_list(rr)
    b = g3_list(rr, 192)
    if (
        not np.isfinite((a, b)).all()
        or max(abs(a - b)) > 1e-10
        or abs(a[0] - a[1] - 1 / 6) > 1e-11
    ):
        raise ArithmeticError("normalization or quadrature")
    print("r G3(r) 4*pi*r*G3(r)")
    for r, val in zip(rr, a):
        print(f"{r:2d} {val:.13f} {4 * np.pi * r * val:.10f}")
    print(
        "S r Neumann_resistance 2*(G0-Gr) S*error max_div_error S^2*current_error S*energy_error (1+r)*mixed"
    )
    for s in (4, 8, 16, 32):
        r = s // 4
        value, error, f = neumann(s, r)
        exact = 2 * (a[0] - a[rr.index(r)])
        if not 0 < s * (value - exact) < 1:
            raise ArithmeticError("unexpected boundary behavior")
        scaled = cutoff_current(s, r, f, exact)
        print(
            f"{s:2d} {r:2d} {value:.12f} {exact:.12f} {s * (value - exact):.10f} {error:.3g}",
            *(f"{v:.6g}" for v in scaled),
        )
