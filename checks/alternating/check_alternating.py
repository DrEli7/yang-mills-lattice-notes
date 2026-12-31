"""Alternating response and conditional scores of a periodic Gaussian chain.

The polynomial moments are integrated by deterministic Gaussian quadrature.
The vacuum calculation uses a separate stationary Gaussian transition.
"""

from math import pi, sqrt

import numpy as np
from numpy.polynomial.hermite_e import hermegauss


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


K = 7
DEGREES = np.arange(1, K + 1)


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)


def quadrature(dim):
    # Every integrand has degree at most 2K, including both conditional scores.
    nodes, weights = hermegauss(K + 1)
    indices = np.indices((len(nodes),) * dim).reshape(dim, -1).T
    mass = np.prod(weights[indices] / sqrt(2 * pi), axis=1)
    near(mass.sum(), 1)
    return nodes[indices], mass


def hermites(x, variance):
    """Orthonormal probabilists' Hermites for variance v, in degrees 0 to K."""
    z = x / sqrt(variance)
    table = [np.ones_like(z), z]
    for k in range(1, K):
        table.append((z * table[-1] - sqrt(k) * table[-2]) / sqrt(k + 1))
    return np.column_stack(table)


def fields(x, force, v):
    # Column k pairs f = H_k with b = H_{k-1}. Use the actual score QX.
    h = hermites(x, v)
    f, b = h[:, 1:], h[:, :-1]
    derivative = np.zeros_like(b)
    derivative[:, 1:] = b[:, :-1] * np.sqrt(DEGREES[:-1] / v)
    g = b * (x[:, None] / v) - derivative
    score = b * force[:, None] - derivative
    near(g, f * np.sqrt(DEGREES / v))
    return f, b, g, score


def periodic_covariance(n, d, beta):
    modes = 2 * pi * np.arange(n) / n
    return np.fft.ifft(1 / (d - 2 * beta * np.cos(modes))).real


def check_chain(n, d, beta, rule):
    assert n >= 4 and n % 2 == 0 and d > 2 * beta > 0
    shift = np.roll(np.eye(n), 1, axis=1)
    precision = d * np.eye(n) - beta * (shift + shift.T)
    # For independent standard normals Z, X = L^(-T) Z has covariance Q^(-1).
    layer = np.linalg.solve(np.linalg.cholesky(precision).T, np.eye(n))
    force = precision @ layer
    covariance = layer @ layer.T
    near(precision @ covariance, np.eye(n))
    near(covariance[0], periodic_covariance(n, d, beta))
    v = covariance[0, 0]
    rho = covariance[0] / v
    signs = (-1.0) ** np.arange(n)
    conditional = d - 1 / v
    w = conditional + 2 * beta
    assert conditional > 0
    points, mass = rule

    def pair(a, b):
        return a.T @ (mass[:, None] * b)

    alternating = np.zeros((2 * K, 2 * K))
    for j in range(n):
        # A QR rotation compresses (X0, (QX)0, Xj, (QX)j) to four normals.
        # This works also when j=0 and the four rows are linearly dependent.
        rows = np.stack((layer[0], force[0], layer[j], force[j]))
        _, triangular = np.linalg.qr(rows.T, mode="reduced")
        x, u, y, z = (points @ triangular).T
        f0, b0, g0, score0 = fields(x, u, v)
        fj, bj, _, scorej = fields(y, z, v)
        block = pair(np.column_stack((f0, score0)), np.column_stack((fj, scorej)))
        alternating += signs[j] * block
        near(block[:K, :K], np.diag(rho[j] ** DEGREES))
        near(block[K:, :K], pair(g0, f0) if j == 0 else 0)
        if j == 0:
            near(mass @ (u - x / v) ** 2, conditional)
            near((mass * (u - x / v)) @ b0, 0)
            near(pair(b0, b0), np.eye(K))
            marginal = pair(g0, g0)
            cross = pair(f0, g0)
            near(block[K:, K:], marginal + conditional * np.eye(K))
        elif j in (1, n - 1):
            neighbor = pair(b0, bj)
            near(neighbor, np.diag(rho[1] ** (DEGREES - 1)))
            near(block[K:, K:], -beta * neighbor)
        else:
            near(block[K:, K:], 0)

    # Translation invariance and even n give the normalized double sum by lags.
    if n == 4:
        # Integrate the full alternating sums without reducing to lags.
        chain = points @ layer.T
        forces = d * chain - beta * (np.roll(chain, 1, 1) + np.roll(chain, -1, 1))
        total = np.zeros((len(points), 2 * K))
        for j in range(n):
            f, _, _, score = fields(chain[:, j], forces[:, j], v)
            total += signs[j] * np.column_stack((f, score))
        near(pair(total, total) / n, alternating)
        near(total[:, K], (d + 2 * beta) * sqrt(v) * total[:, 0])
        # With b=x/sqrt(v) the two appearances of each neighbor product cancel.
        near(total[:, K + 1], d * sqrt(2 * v) * total[:, 1])
        near(mass @ ((chain**2 @ signs) ** 2) / n, 2 * v * v * alternating[1, 1])

    response = signs @ (rho[:, None] ** DEGREES)
    near(alternating[:K, :K], np.diag(response))
    near(alternating[:K, K:], cross)
    near(alternating, alternating.T)
    near(cross, np.diag(np.sqrt(DEGREES / v)))
    near(alternating[K:, K:], marginal + conditional * np.eye(K) + 2 * beta * neighbor)
    assert np.linalg.eigvalsh(alternating).min() >= -2e-11
    ell = DEGREES / (v * w)
    bound = ell / (1 + ell)
    # Keep the neighbor correlation for an intermediate Cauchy-Schwarz bound.
    exact_score = DEGREES / v + conditional + 2 * beta * rho[1] ** (DEGREES - 1)
    refined = (DEGREES / v) / exact_score
    assert np.all(response >= refined - 2e-11)
    assert np.all(refined >= bound - 2e-11)
    # On centered b, neighbor correlations are bounded by rho[1] for this
    # Gaussian pair. This strengthens the estimate in degrees k >= 2.
    near(conditional, 2 * beta * rho[1])
    centered = DEGREES[1:] / (DEGREES[1:] + 2 * v * conditional)
    assert np.all(refined[1:] >= centered - 2e-11)
    assert np.all(centered > bound[1:])
    near(response[1], centered[0])
    near(response[1], 1 / (v * d))
    near(response[0], bound[0])
    assert np.all(response[1:] > bound[1:])
    print(
        f"n={n}, v={v:.7g}, R1={response[0]:.7g}, "
        f"min higher-degree slack={min(response[1:] - bound[1:]):.6g}"
    )
    return v, response


def controls(v, response, r, d, beta):
    # In degree one either omission overstates the lower bound.
    no_neighbors = 1 / (v * d)
    no_variance = 1 / (1 + 2 * beta * v)
    assert min(no_neighbors, no_variance) > response[0] + 0.01
    # In degree two b is centered but its neighbor covariance is positive.
    no_correlation = 2 / (2 + v * (d - 1 / v))
    assert no_correlation > response[1] + 0.01
    print(
        f"Omitting 2 beta gives {no_neighbors:.6g} and omitting conditional "
        f"variance gives {no_variance:.6g}, both above R1={response[0]:.6g}."
    )
    print(
        f"Omitting neighbor covariance gives {no_correlation:.6g} > R2={response[1]:.6g}"
    )
    # Compare normalized responses, then hold the observable x^2 fixed.
    ground = (1 - r**DEGREES) / (1 + r**DEGREES)
    assert response[0] < ground[0] - 0.05
    assert (1 + response[0]) / (1 - response[0]) < 1 / r - 0.1
    finite_square, ground_square = 2 * v * v * response[1], 2 * ground[1]
    assert finite_square > ground_square + 0.1
    print(
        f"Finite / vacuum R1 {response[0]:.6g} / {ground[0]:.6g}, "
        f"fixed x^2 response {finite_square:.6g} / {ground_square:.6g}"
    )


def check_vacuum(r, rule):
    beta = r / (1 - r * r)
    d = (1 + r * r) / (1 - r * r)
    near(d * d - 4 * beta * beta, 1)
    w = d - 1 + 2 * beta
    ell = DEGREES / w
    # Mehler transition in unit variance. Determine each multiplier by integration.
    points, mass = rule
    x, z = points.T
    y = r * x + sqrt(1 - r * r) * z
    transfer = hermites(x, 1).T @ (mass[:, None] * hermites(y, 1))
    near(transfer, np.diag(r ** np.arange(K + 1)))
    multiplier = transfer.diagonal()[1:]
    ratio = (1 - multiplier) / (1 + multiplier)
    # Approach the same ratio through a long periodic chain. At r <= 0.97
    # the first wrap-around weight r^2048 is smaller than 1e-27.
    cov = periodic_covariance(2048, d, beta)
    near(cov[0], 1)
    rho = cov / cov[0]
    near(((-1.0) ** np.arange(len(rho))) @ (rho[:, None] ** DEGREES), ratio)
    inverse = 1 / multiplier
    near(inverse, r ** (-DEGREES))
    near(inverse, (1 + ratio) / (1 - ratio))
    assert np.all(ratio >= ell / (1 + ell) - 2e-11)
    near(inverse[0], 1 + 2 * ell[0])
    assert np.all(inverse[1:] > 1 + 2 * ell[1:])
    centered = 1 + DEGREES[1:] / (d - 1)
    near(inverse[1], centered[0])
    assert np.all(inverse[2:] > centered[1:])
    return min(inverse[1:] - 1 - 2 * ell[1:])


def check_product():
    """Tensor Hermites for two independent coordinates with unequal coefficients."""
    n = 8
    d, beta = np.array([3.2, 1.5]), np.array([0.9, 0.65])
    cov = np.column_stack([periodic_covariance(n, a, b) for a, b in zip(d, beta)])
    v = cov[0]
    w = d - 1 / v + 2 * beta
    degrees = np.indices((4, 4)).reshape(2, -1).T
    ell = degrees @ (1 / (v * w))
    correlations = ((cov / v)[:, None, :] ** degrees).prod(axis=2)
    response = ((-1.0) ** np.arange(n)) @ correlations
    slack = response - ell / (1 + ell)
    near(slack[degrees.sum(axis=1) <= 1], 0)
    assert np.all(slack[degrees.sum(axis=1) > 1] > 0)
    print(f"Two independent coordinates, {len(degrees)} tensor Hermite modes checked.")


def check_spatial_hessian():
    """Differentiate complete SU(2) spatial plaquettes, including reversed links."""
    rng = np.random.default_rng(615823)
    pauli = 1j * np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])

    def star(a):
        return a.conj().swapaxes(-1, -2)

    def norm2(a):
        return np.vdot(a, a).real / 2

    def trial(side, flat):
        count = side**3
        sites = np.arange(count).reshape((side,) * 3)
        step = [np.roll(sites, -1, axis=i).ravel() for i in range(3)]
        vectors = rng.normal(size=(3, count, 3))
        q = rng.normal(size=(3, count, 4))
        if flat:
            checker = (-1.0) ** np.indices(sites.shape).sum(axis=0).ravel()
            vectors = np.array([[1, 0, 1], [0, 1, -1], [-1, -1, 0]])[:, None, :]
            vectors = vectors * checker[None, :, None]
            q[:, :, 1:] = 0
            q[:, :, 0] = 1
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        x = np.einsum("...i,ijk->...jk", vectors, pauli)
        g = q[:, :, :1, None] * np.eye(2) + np.einsum(
            "...i,ijk->...jk", q[:, :, 1:], pauli
        )
        first = x @ g
        second = x @ first
        outgoing = [x]
        backward = []
        for i in range(3):
            prev = np.roll(sites, 1, axis=i).ravel()
            backward.append(-star(g[i, prev]) @ x[i, prev] @ g[i, prev])
        outgoing.append(np.array(backward))
        angular = 0.0
        hessian = 0.0
        loss = 0.0
        total = norm2(x)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            for u in outgoing:
                for v in outgoing:
                    angular += norm2(u[i] + v[j])
            product = np.tile(np.eye(2, dtype=complex), (count, 1, 1))
            h1 = np.zeros_like(product)
            h2 = np.zeros_like(product)
            bs = []
            for k, at, inv in (
                (i, sites.ravel(), False),
                (j, step[i], False),
                (i, step[j], True),
                (j, sites.ravel(), True),
            ):
                a, b, c = [
                    star(z[k, at]) if inv else z[k, at] for z in (g, first, second)
                ]
                bs.append(product @ b @ star(a) @ star(product))
                h2 = h2 @ a + 2 * h1 @ b + product @ c
                h1 = h1 @ a + product @ b
                product = product @ a
            direct = -np.trace(h2, axis1=-2, axis2=-1).real.sum() / 2
            hessian += direct
            b = np.array(bs)

            def shift(t):
                return np.concatenate(
                    (t[1:], product[None] @ t[:1] @ star(product)[None])
                )

            y = b + shift(shift(b))
            y = y + shift(y)
            y = y + shift(y)
            poly = np.vdot(b, y @ product).real / 4
            near(direct, poly)
            loss += norm2(b - shift(b))
            assert direct <= norm2(b + shift(b)) + 1e-8
        near(loss, angular)
        assert angular >= 4 * total - 1e-8
        assert hessian <= 12 * total + 1e-8
        if flat:
            near(angular, 4 * total)
            near(hessian, 12 * total)

    for side in (3, 4, 6):
        for _ in range(4):
            trial(side, False)
        if side % 2 == 0:
            trial(side, True)
    print("SU(2) Hessian and corner sums agree. Two flat transverse modes attain 12.")


def main():
    check_spatial_hessian()
    rule = quadrature(4)
    r = 0.75
    d, beta = (1 + r * r) / (1 - r * r), r / (1 - r * r)
    v, response = check_chain(4, d, beta, rule)
    near(v, (1 + r**4) / (1 - r**4))
    controls(v, response, r, d, beta)
    for case in ((6, 3.2, 0.9), (8, 1.5, 0.65), (10, 5.0, 0.4), (12, 2.05, 1.0)):
        check_chain(*case, rule)
    check_product()
    rule = quadrature(2)
    slacks = [check_vacuum(r, rule) for r in (0.3, 0.5, 0.75, 0.9, 0.97)]
    print(
        f"Five vacuum transitions, degrees 1 to {K}, "
        f"min higher-degree inverse multiplier slack={min(slacks):.6g}"
    )
    print("These Gaussian examples do not establish an interacting mass gap.")


if __name__ == "__main__":
    main()
