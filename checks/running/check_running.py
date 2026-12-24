"""Finite examples for the conditional running-coupling argument.

No external renormalization estimate or limiting statement is tested.
"""

from fractions import Fraction
from itertools import combinations, product
from math import comb, exp, factorial, pi, sinh

import numpy as np
from scipy.integrate import quad


def close(x, y, tol=3e-11):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def step(x, i, direction=1):
    return tuple(v + direction * (j == i) for j, v in enumerate(x))


def open_box(side):
    points = list(product(range(side), repeat=4))
    edges = {
        (x, i): idx
        for idx, (x, i) in enumerate(
            (x, i) for x in points for i in range(4) if x[i] + 1 < side
        )
    }
    faces = [
        (edges[x, i], edges[step(x, i), j], edges[step(x, j), i], edges[x, j])
        for x in points
        for i, j in combinations(range(4), 2)
        if x[i] + 1 < side and x[j] + 1 < side
    ]
    curl = np.zeros((len(faces), len(edges)))
    for f, boundary in enumerate(faces):
        curl[f, list(boundary)] = [1, 1, -1, -1]
    grad = np.zeros((len(edges), len(points)))
    vertices = {x: i for i, x in enumerate(points)}
    for (x, i), edge in edges.items():
        grad[edge, vertices[x]] = -1
        grad[edge, vertices[step(x, i)]] = 1
    assert not np.any(curl @ grad)

    def active(order):
        tree = set()
        for x in points[1:]:
            i = next(i for i in order if x[i] > 0)
            tree.add(edges[step(x, i, -1), i])
        assert len(tree) == len(points) - 1
        return sorted(set(edges.values()) - tree)

    return curl, faces, (active(range(4)), active(range(3, -1, -1)))


def quaternion_product(a, b):
    x, y = a[:, 1:], b[:, 1:]
    u, v = a[:, :1], b[:, :1]
    return np.hstack((u * v - np.sum(x * y, axis=1, keepdims=True), u * y + v * x + np.cross(x, y)))


def nonlinear_curvature(links, faces, g):
    r = g * np.linalg.norm(links, axis=1, keepdims=True)
    u = np.hstack((np.cos(r), g * np.sinc(r / pi) * links))
    inv = u * [1.0, -1.0, -1.0, -1.0]
    i, j, k, last = np.asarray(faces).T
    loops = quaternion_product(quaternion_product(u[i], u[j]), quaternion_product(inv[k], inv[last]))
    close(np.linalg.norm(loops, axis=1), 1.0)
    return loops[:, 1:] / g


def check_open_box(rng):
    worst = 0.0
    for side in [2, 3]:
        curl, faces, slices = open_box(side)
        n, m = curl.shape
        assert n == 6 * (side - 1) ** 2 * side**2
        assert m == 4 * (side - 1) * side**3
        row = rng.normal(size=(n // 2, n)) / n**0.5
        direct = 0.4
        metric = direct * np.eye(n) + row.T @ row
        full = curl @ np.linalg.pinv(curl.T @ metric @ curl, hermitian=True) @ curl.T
        close(full @ metric @ full, full)
        assert np.max(np.linalg.eigvalsh(full)) <= 1.0 / direct + 1e-11
        for active in slices:
            d = curl[:, active]
            precision = d.T @ metric @ d
            result = d @ np.linalg.solve(precision, d.T)
            close(result, full)
            worst = max(worst, np.max(np.abs(result - full)))
            a = np.zeros((m, 3))
            a[active] = rng.normal(size=(len(active), 3))
            f = curl @ a
            errors = [
                np.linalg.norm(nonlinear_curvature(a, faces, g) - f)
                for g in [1e-4, 5e-5]
            ]
            assert 1.99 < errors[0] / errors[1] < 2.01
            # The first order cannot distinguish swapping the two reversed edges.
            jumps = a[np.asarray(faces)] * np.array([1, 1, -1, -1])[None, :, None]
            correction = sum(
                np.cross(jumps[:, i], jumps[:, j]) for i, j in combinations(range(4), 2)
            )
            g = 1e-5
            observed = (
                nonlinear_curvature(a, faces, g) - nonlinear_curvature(a, faces, -g)
            ) / (2 * g)
            close(observed, correction, tol=2e-8)
    print(f"Two tree gauges on 2^4 and 3^4 boxes, largest covariance error {worst:.2g}.")
    print("Quaternion tests confirm first-order errors and the signed second-order correction.")


def aliases(p, s):
    grid = np.array(list(product(range(s), repeat=4)))
    return (np.asarray(p) + 2 * pi * grid) / s


def link_filter(k, s, j, direct):
    if direct:
        w = np.mean(np.exp(1j * k[..., None] * np.arange(-(s // 2), s // 2 + 1)), axis=-1)
        line = np.sum(np.exp(1j * k[..., None] * np.arange(s)), axis=-1)
    else:
        w = np.sin(s * k / 2) / (s * np.sin(k / 2))
        line = s * w * np.exp(1j * (s - 1) * k / 2)
    return np.prod(w, axis=-1, keepdims=True) ** j * line


def diagonal_from_aliases(p, length, j, bare):
    k = aliases(p, length)
    filt = link_filter(k, length, j, direct=False)
    variance = np.abs(filt) ** 2
    if bare:
        variance /= np.sum(np.abs(np.expm1(1j * k)) ** 2, axis=-1, keepdims=True)
    return np.mean(variance, axis=0)


def check_filters():
    length, j, kappa = 3, 4, 1.7

    def iterate(p, depth):
        if depth == 0:
            return np.ones(4) / np.sum(np.abs(np.expm1(1j * p)) ** 2)
        k = aliases(p, length)
        variance = np.array([iterate(x, depth - 1) for x in k])
        filt = link_filter(k, length, j, direct=True)
        return np.mean(np.abs(filt) ** 2 * variance, axis=0) + 1 / kappa

    worst = 0.0
    for p in [
        np.array([0.2, -0.6, 0.8, 0.9]),
        np.array([0.04, 0.13, -0.56, 0.42]),
        np.array([-1.5, 2.0, 0.4, 1.1]),
    ]:
        g = iterate(p, 2)
        s = length**2
        computed = diagonal_from_aliases(p, s, j, True)
        for r in [1, length]:
            computed += diagonal_from_aliases(p, r, j, False) / kappa
        close(g, computed)
        worst = max(worst, np.max(np.abs(g - computed)))
        q = np.expm1(1j * p)
        wedge = np.array(
            [q[i] * np.eye(4)[m] - q[m] * np.eye(4)[i] for i, m in combinations(range(4), 2)]
        )
        close(wedge @ q, 0)
        vec = q / g
        precision = np.diag(1 / g) - np.outer(vec, vec.conj()) / np.vdot(q, vec)
        curl_cov = wedge @ np.linalg.pinv(precision, hermitian=True) @ wedge.conj().T
        close(curl_cov, wedge @ np.diag(g) @ wedge.conj().T)
        # Re-evaluate the 12 component via the square filters, not the link recursion.
        result = 0.0
        for r in [1, length, s]:
            k = aliases(p, r)
            raw = np.abs(np.expm1(1j * k)) ** 2
            line = np.sum(np.exp(1j * k[..., None] * np.arange(r)), axis=-1)
            weight = np.prod(np.abs(line[:, :2]), axis=1) ** 2
            weight *= np.prod(np.abs(line / r), axis=1) ** (2 * j)
            weight *= raw[:, 0] + raw[:, 1]
            weight /= np.sum(raw, axis=-1) if r == s else kappa
            result += np.mean(weight)
        close(curl_cov[0, 0], result)
    print(f"Three two-step filter and transverse precision checks, largest link error {worst:.2g}.")


def check_laplace():
    j = 4
    for s in [1, 3, 9]:
        modes = np.arange(4 * j * s + 1)
        k = modes * 2 * pi / len(modes)
        smoothing = np.mean(np.exp(1j * k[:, None] * np.arange(s)), axis=1)
        coeff = np.fft.fft(np.abs(smoothing) ** (2 * j)) / len(modes)
        limit = j * (s - 1)
        close(coeff[limit + 1 : len(modes) - limit], 0)
        assert abs(coeff[limit]) > 1e-10
    worst = 0.0
    cutoff = 256
    tail = 2 ** (2 * j) / (pi * (2 * j + 1) * cutoff ** (2 * j + 1))
    assert tail < 1e-18
    nodes, weights = np.polynomial.legendre.leggauss(32)
    p = np.arange(cutoff)[:, None] + (1.0 + nodes) / 2
    for r in [0.15, 0.8, 1.4]:
        amplitude = np.sinc(p / (2 * pi)) ** (2 * j) / (pi * (p * p + r * r))
        for t in [5, 7, 11]:
            value = np.sum((weights / 2) * amplitude * np.cos(t * p))
            target = exp(-t * r) * (sinh(0.5 * r) / (0.5 * r)) ** (2 * j) / (2 * r)
            close(value, target, tol=3e-12)
            worst = max(worst, abs(value - target))
    assert sum(Fraction((-1) ** k * comb(4, k), 4 + k) for k in range(5)) / 144 == Fraction(
        1, factorial(8)
    )
    print(f"Three noise support tests and nine time integrals, largest residual {worst:.2g}.")
    print("The leading two-particle integration factor is exactly 1/40320 before pi^(-4).")


def check_density_and_rank(rng):
    for energy in [0.3, 1.7, 5.0]:
        for ratio in [0, 0.4, 0.95]:
            q = ratio * energy
            def radial_integral(cos_theta):
                radius = (energy**2 - q**2) / (2 * (energy - q * cos_theta))
                return 2 * pi * radius**3 / 3

            volume, _ = quad(radial_integral, -1, 1, epsabs=1e-12, epsrel=1e-12)
            close(volume, pi * energy * (energy**2 - q**2) / 6)

    for k in [8, 16, 32]:
        f = rng.normal(size=(k, k))
        kernel = f @ f.T / k
        diagonal = np.sqrt(np.diag(kernel) + 0.5)
        kernel = kernel / np.outer(diagonal, diagonal)
        a = 1 + 2 * np.diag(kernel)
        cov = (np.outer(a, a) - 4 * kernel**2) ** (-1.5) - np.outer(a**-1.5, a**-1.5)
        eigenvalues = np.linalg.eigvalsh(cov)
        assert eigenvalues[0] >= -2e-13
        assert np.max(np.sum(np.abs(cov), axis=1)) <= 6 * np.linalg.norm(kernel, 2) ** 2
        # Rank-duality check on matrices with and without a common eigenbasis.
        for rank in [1, k // 2, k - 1]:
            for vectors in [np.linalg.eigh(cov)[1], np.linalg.qr(rng.normal(size=(k, k)))[0]]:
                projection = vectors[:, -rank:] @ vectors[:, -rank:].T
                candidate = projection @ cov @ projection
                error = np.linalg.norm(candidate - cov, ord="nuc")
                assert np.trace(cov) <= rank * eigenvalues[-1] + error + 1e-12
    print("Nine ellipsoid volumes, three Gaussian score matrices and 18 rank tests passed.")


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled, without -O or PYTHONOPTIMIZE.")
    rng = np.random.default_rng(7397)
    check_open_box(rng)
    check_filters()
    check_laplace()
    check_density_and_rank(rng)


if __name__ == "__main__":
    main()
