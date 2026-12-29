"""Independent finite checks for notes/cylinder.tex. Requires only NumPy."""

from itertools import product
from math import pi, prod

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled. Remove -O and unset PYTHONOPTIMIZE.")


def geometry(t, shape):
    """Enumerate vertices, positive links and genuine oriented plaquette boundaries."""
    vertices = list(product(range(t), *(range(n) for n in shape)))
    links, dest, faces = [], {}, []
    for x in vertices:
        for i in range(4):
            if i and x[i] + 1 == shape[i - 1]:
                continue
            y = list(x)
            y[i] += 1
            y[0] %= t
            links.append((x, i))
            dest[x, i] = tuple(y)
    index = {e: j for j, e in enumerate(links)}
    tree, wrap = set(), set()
    for j, (x, i) in enumerate(links):
        if i == 0:
            (wrap if x[0] == t - 1 else tree).add(j)
        elif x[0] == 0 and not any(x[i + 1:]):
            tree.add(j)
        for k in range(i + 1, 4):
            if (x, k) in dest:
                faces.append([j, index[dest[x, i], k], index[dest[x, k], i], index[x, k]])
    root = index[(t - 1, 0, 0, 0), 0]
    free = [i for i in range(len(links)) if i not in tree and i != root]
    v = prod(shape)
    m = sum(v - v // n for n in shape)
    assert len(tree) == t * v - 1 and len(wrap) == v
    assert root in wrap and not tree.intersection(wrap)
    assert len(links) == t * (v + m) and len(free) == t * m
    p = sum((shape[i] - 1) * (shape[j] - 1) * shape[3 - i - j]
            for i in range(3) for j in range(i + 1, 3))
    assert len(faces) == t * (m + p)
    return np.array(faces), free, wrap, root, len(links)


def derivative(faces, free, wrap, twist):
    """Differentiate each oriented product at the flat background using prefixes."""
    d = twist.shape[0]
    lookup = {e: i for i, e in enumerate(free)}
    mat = np.zeros((len(faces), d, len(free), d), dtype=twist.dtype)
    for j, face in enumerate(faces):
        prefix = np.eye(d)
        for e, sign in zip(face, (1, 1, -1, -1)):
            if e in wrap and sign == -1:
                prefix = prefix @ twist.conj().T
            if e in lookup:
                mat[j, :, lookup[e], :] += sign * prefix
            if e in wrap and sign == 1:
                prefix = prefix @ twist
        assert np.max(np.abs(prefix - np.eye(d))) < 2e-14
    return mat.reshape(d * len(faces), d * len(free))


def modes(t, shape):
    """Neumann frequencies, polarization multiplicities and inverse D_m(0)."""
    grid = np.indices(shape).reshape(3, -1)[:, 1:]
    k = pi * grid / np.array(shape)[:, None]
    x = 2 * t * np.arcsinh(np.linalg.norm(np.sin(k / 2), axis=0))
    multiplicity = np.count_nonzero(grid, axis=0) - 1
    v = prod(shape)
    assert multiplicity.sum() == sum(v - v // n for n in shape) - v + 1
    return x, multiplicity, 1 / (4 * np.sinh(x / 2)**2)


def compare_hessian(t, shape, twist, angles):
    faces, free, wrap, root, _ = geometry(t, shape)
    d = twist.shape[0]
    linear = derivative(faces, free, wrap, twist)
    hessian = linear.conj().T @ linear
    chol = np.linalg.cholesky(hessian)
    actual = 2 * np.log(chol.diagonal().real).sum()
    x, r, inv = modes(t, shape)
    expected = sum(r @ np.log(1 / inv + 4 * np.sin(theta / 2)**2) for theta in angles)
    assert abs(actual - expected) < 2e-9, (actual, expected)
    assert np.max(np.abs(hessian).sum(axis=1)) < 65
    # A common variation of all closing links is a zero direction before fixing h.
    extended = derivative(faces, free + [root], wrap, twist)
    kernel = np.array([int(e in wrap) * np.eye(d) for e in free + [root]])
    assert np.max(np.abs(extended @ kernel.reshape(-1, d))) < 2e-14
    # Unit-beta variances bound each individual coordinate over the whole ellipsoid.
    variances = np.linalg.inv(hessian).diagonal().real.reshape(-1, d)
    path = np.array([3 * max(shape) * (t if e in wrap else 1) for e in free])
    assert np.max(variances / path[:, None]) <= 1 + 1e-11
    assert variances.sum() <= 12 * d * t * prod(shape) * max(shape)
    return abs(actual - expected), linear


def mul(a, b):
    """Hamilton multiplication of unit quaternions, realizing SU(2)."""
    x, y = a[..., 1:], b[..., 1:]
    alpha, beta = a[..., :1], b[..., :1]
    return np.concatenate((alpha * beta - (x * y).sum(axis=-1, keepdims=True),
                           alpha * y + beta * x + np.cross(x, y)), axis=-1)


def conjugate(a):
    return a * np.array([1, -1, -1, -1])


def expq(u):
    r = np.linalg.norm(u, axis=-1, keepdims=True)
    return np.concatenate((np.cos(r), np.sinc(r / pi) * u), axis=-1)


def rotation(h):
    basis = np.eye(4)[1:]
    return mul(mul(h, basis), conjugate(h))[:, 1:].T


def nonlinear(t, shape, h, linear, rng):
    """Check the actual Wilson action, including the time step with noncentral h."""
    faces, free, wrap, root, n = geometry(t, shape)
    background = np.zeros((n, 4))
    background[:, 0] = 1
    background[sorted(wrap)] = h
    y = rng.normal(size=(len(free), 3))
    expected = (linear @ y.ravel()).reshape(-1, 3)

    def deviations(scale):
        u = background.copy()
        u[free] = mul(expq(scale * y), background[free])
        assert np.array_equal(u[root], h)
        a, b, c, d = u[faces.T]
        p = mul(mul(a, b), conjugate(mul(d, c)))
        p[:, 0] -= 1
        action = 0.5 * np.sum(p**2)
        dist = np.sum((u - background)**2, axis=1)
        for e in free:
            assert dist[e] <= 6 * max(shape) * (t if e in wrap else 1) * action
        return p, action

    delta = 1e-5
    pos, sp = deviations(delta)
    neg, sm = deviations(-delta)
    jac = (pos - neg) / (2 * delta)
    assert np.max(np.abs(jac[:, 0])) < 1e-8
    err = np.max(np.abs(jac[:, 1:] - expected))
    assert err < 1e-8
    assert abs((sp + sm) / delta**2 / np.sum(expected**2) - 1) < 2e-9
    for r in (0.001, 0.1, 1.0):
        deviations(r)
    return err


def check_spectral_estimates():
    """Sample the twist and boundary estimates on cubes and rectangular boxes."""
    count = 0
    for t, shape in ((3, (2, 2, 3)), (3, (6, 7, 12)), (5, (13, 15, 17)),
                     (20, (20, 19, 18)), (3, (24, 27, 45))):
        b = max(shape)
        q = b / t
        x, r, inv = modes(t, shape)
        h = 0.5 * (r @ inv)
        assert 1e-8 < h / q**3 < 2
        boundary = 0.5 * np.sum((2 - r) * np.abs(np.log(inv)))
        assert boundary < 15 * t * b**2
        thermal = -np.sum((2 - r) * np.log(-np.expm1(-x)))
        assert thermal < 10 * q**2
        for theta in (0.0, 1e-7, 0.11, 1.3, pi):
            eta = 4 * np.sin(theta / 2)**2
            loss = 0.5 * (r @ np.log1p(eta * inv))
            assert 1e-9 * q**3 * eta <= loss <= (1 + 1e-12) * h * eta
            count += 1
    return count


def check_thermal():
    """Check both continuum coefficients and finite weighted frequency sums."""
    s, w = np.polynomial.legendre.leggauss(160)
    rho = 30 * (s + 1)
    measure = 30 * w * rho**2 / (2 * pi**2)
    c1 = measure @ (1 / (4 * np.sinh(rho / 2)**2))
    c2 = measure @ (-2 * np.log(-np.expm1(-rho)))
    assert abs(c1 - 1 / 6) < 1e-11
    assert abs(c2 - pi**2 / 45) < 1e-9
    for t, b in ((3, 12), (4, 28), (5, 50)):
        x, r, inv = modes(t, (b, b, b))
        q = b / t
        h = 0.5 * (r @ inv)
        thermal = -r @ np.log(-np.expm1(-x))
        from_det = 0.5 * (r @ np.log(inv) + r @ x)
        assert abs(from_det - thermal) < 5e-9
        assert abs(h - c1 * q**3) <= q**2 * np.log(2 * q) + q**3 / t**2
        assert abs(thermal - c2 * q**3) <= q**2 + q**3 / t**2
    return c1, c2


def average_su2(b):
    """Haar class integral in SU(2), using its unit three-sphere metric."""
    _, r, inv = modes(3, (b, b, b))
    h = 0.5 * (r @ inv)
    # There are two nonzero angles +/-2 alpha. Symmetry halves the Haar interval.
    s, w = np.polynomial.legendre.leggauss(96)
    z = np.sin((s + 1) * pi / 4)**2
    integrals = np.array([np.exp(-np.sum(r * np.log1p(4 * zi * inv))) for zi in z])
    integral = np.sum(w * z * integrals)
    leading = 1 / (np.sqrt(pi) * (8 * h)**1.5)
    return integral / leading


def main():
    rng = np.random.default_rng(97139)
    errors = []
    for t, shape in ((3, (2, 2, 3)), (3, (3, 3, 3)), (4, (2, 3, 4))):
        for angle in (0.0, 1e-6, 0.83, pi):
            err, _ = compare_hessian(t, shape, np.array([[np.exp(1j * angle)]]), (angle,))
            errors.append(err)
    nonlinear_errors = []
    for u in (np.zeros(3), np.array([0.31, -0.23, 0.67]), np.array([0.0, pi / 2, 0.0])):
        angle = 2 * np.linalg.norm(u)
        h = expq(u)
        err, linear = compare_hessian(3, (2, 2, 3), rotation(h), (0.0, angle, -angle))
        errors.append(err)
        nonlinear_errors.append(nonlinear(3, (2, 2, 3), h, linear, rng))
    count = check_spectral_estimates()
    c1, c2 = check_thermal()
    ratios = [average_su2(b) for b in (12, 24, 48)]
    assert abs(ratios[-1] - 1) < abs(ratios[1] - 1) < abs(ratios[0] - 1)
    assert abs(ratios[-1] - 1) < 0.03
    print(f"{len(errors)} Hessian tests, maximum log determinant error {max(errors):.3g}")
    print(f"SU(2) plaquette derivative maximum error {max(nonlinear_errors):.3g}")
    print(f"{count} twist and boundary samples")
    print(f"Radial quadrature for the two thermal coefficients {c1:.9f}, {c2:.9f}")
    print("SU(2) root average / leading term for b = 12, 24, 48:",
          ", ".join(f"{r:.7f}" for r in ratios))


if __name__ == "__main__":
    main()
