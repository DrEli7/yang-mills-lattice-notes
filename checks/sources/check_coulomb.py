"""Check matrix signs, Casimir normalization and the differentiated Coulomb equation."""

import itertools
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(24122026)
points = list(itertools.product(range(3), repeat=3))


def increment(i, n):
    x = list(points[i])
    x[n] += 1
    return points.index(tuple(x))


edges = [
    (i, increment(i, k)) for i, q in enumerate(points) for k in range(3) if q[k] < 2
]
root = points.index((1, 1, 1))
inc = np.zeros((len(edges), len(points)))
for e, (i, j) in enumerate(edges):
    inc[e, i] = -1.0
    inc[e, j] = 1.0
green = np.linalg.pinv(inc.T @ inc, hermitian=True)
anchor = (green - green[root, :]) @ inc.T


def star(x):
    return x.conj().swapaxes(-1, -2)


def ip(x, y):
    return np.vdot(x, y).real / len(x)


def rot(x, y):
    return x @ y @ star(x)


def comm(x, y):
    return x @ y - y @ x


def sup(x):
    return float(np.abs(x).max())


def act(matrix, x):
    return np.einsum("ij,jab->iab", matrix, x)


def algebra(x):
    d = x.shape[-1]
    a = (x - star(x)) / 2
    return a - np.eye(d) * np.trace(a, axis1=-1, axis2=-2)[..., None, None] / d


def trial(d):
    unit = np.eye(d, dtype=complex)
    basis = []
    for _ in range(d**2 - 1):
        z = algebra(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
        for a in basis:
            z -= ip(a, z) * a
        basis.append(z / np.sqrt(ip(z, z)))
    casimir = sup(sum(a @ a for a in basis) + (d * d - 1) * unit)

    def gen():
        return sum(x * a for x, a in zip(rng.normal(size=len(basis)), basis))

    def apply(g, u):
        return np.array([g[i] @ v @ star(g[j]) for v, (i, j) in zip(u, edges)])

    def solve(u):
        gauge = np.repeat(unit[None, ...], len(points), axis=0)
        for _ in range(100):
            conn = apply(gauge, u)
            drift = act(anchor, algebra(conn))
            if sup(drift) < 5e-15:
                return gauge, conn
            gauge = np.array([expm(z) for z in drift]) @ gauge
        raise ArithmeticError("gauge iteration")

    u = np.array([expm(0.008 * gen()) for _ in edges])
    g, b = solve(u)
    mu = sup(act(inc.T, algebra(b)))
    h = np.array([gen() for _ in edges])
    direct = np.array([rot(g[i], q) for q, (i, j) in zip(h, edges)])
    src = algebra(direct @ b)
    y = np.zeros_like(g)
    for _ in range(50):
        rem = np.array(
            [y[i] @ (a - unit) - (a - unit) @ y[j] for (i, j), a in zip(edges, b)]
        )
        y = act(anchor, src + algebra(rem))
    db = np.array(
        [y[i] @ a - a @ y[j] + z @ a for (i, j), a, z in zip(edges, b, direct)]
    )

    def shifted(s):
        return solve(np.array([expm(s * z) @ a for z, a in zip(h, u)]))

    step = 1e-5
    gp, bp = shifted(step)
    gm, bm = shifted(-step)
    ge = sup((gp - gm) / (2 * step) @ star(g) - y)
    be = sup((bp - bm) / (2 * step) - db)
    e2 = 0.0
    e3 = 0.0
    for _ in range(20):
        left, right = gen(), gen()
        face = expm(gen())
        q = expm(gen())
        v = rot(q, right)
        calc = np.trace((-(left - v) @ (left - v) + comm(v, left)) @ face).real / d

        def w(s):
            return 1.0 - np.trace(expm(s * left) @ face @ expm(-s * v)).real / d

        t = 0.0004
        d2 = (-w(2 * t) + 16 * w(t) - 30 * w(0) + 16 * w(-t) - w(-2 * t)) / (12 * t * t)
        e2 = max(e2, abs(calc - d2))
        f0, f1 = 0.7, -0.2
        val = sum(ip(a, f0 * q @ a - f1 * a @ q) for a in basis)
        e3 = max(e3, abs(val - (f0 - f1) * len(basis) * np.trace(q).real / d))
    errors = (casimir, mu, ge, be, e2, e3)
    if (
        not np.isfinite(errors).all()
        or max(casimir, mu, e3) > 2e-11
        or max(ge, be, e2) > 2e-6
    ):
        raise ArithmeticError(errors)
    print(
        f"SU({d}) Casimir, Coulomb, gauge derivative, link derivative, Hessian, time score",
        *(f"{x:.3e}" for x in errors),
    )


if __name__ == "__main__":
    for dim in (2, 3):
        trial(dim)
