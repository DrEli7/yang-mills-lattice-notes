"""Finite identities for the slab and information-chain argument."""

from functools import lru_cache
from itertools import product
from math import exp, log

import numpy as np

TOL = 2e-11


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-11, atol=TOL)


def entropy(p):
    q = p[p > 0]
    return -(q * np.log(q)).sum()


def mutual(p):
    return entropy(p.sum(axis=0)) + entropy(p.sum(axis=1)) - entropy(p)


def check_transfer(matrix, m, k):
    t = matrix / np.linalg.eigvalsh(matrix)[-1]
    assert np.linalg.eigvalsh(t)[0] >= -1e-13
    n = t.shape[0]

    @lru_cache(None)
    def power(length):
        return np.linalg.matrix_power(t, length)

    def z(length):
        return np.trace(power(length))

    def y(length):
        return log(z(length))

    def delta(length):
        return y(length) - y(m)

    p0 = np.diag(power(m)) / z(m)
    scale = np.sqrt(np.outer(p0, p0))

    def a(length):
        p = power(length) * power(m - length) / z(m)
        same(p.sum(axis=1), p0)
        pos = p > 0
        assert mutual(p) + TOL >= y(m)
        return np.sum(p[pos] * np.log(power(length)[pos] / scale[pos]))

    r = m // 2 - 2 * k
    s = m // 2
    # Axes are x, x', y, y'. W is x'.
    p = np.einsum('ij,jl,lh,hi->ijhl', power(r), power(k), power(s), power(k)) / z(m)
    same(p.sum(), 1)
    ref = np.einsum('ij,hl->ijhl', power(r)**2 / z(2 * r), power(s)**2 / z(2 * s))
    pos = p > 0
    assert np.all(ref[pos] > 0)
    info = mutual(p.reshape(n * n, n * n))
    same(info, y(m) + 2 * a(k) - a(m - r) - a(m - s))
    if np.all(t > 0):
        # For direct sums, the reference need not have full support.
        same(log((p[pos]**2 / ref[pos]).sum()), y(2 * r) + 2 * y(2 * k) - y(m))
    w_info = mutual(p.sum(axis=0).reshape(n, n * n))
    conditional = info - w_info
    assert w_info + TOL >= y(m)
    assert -TOL <= conditional <= (2 + 4 * k / (m - 2 * k)) * delta(2 * k) + TOL
    assert info <= 3 * y(2 * k) + TOL
    # A bounded reading minus its mean given W, reflected at the time cuts.
    values = np.cos(2 * np.arange(n))[:, None] + 0.3 * np.sin(np.arange(n))[None, :]
    xx = p.sum(axis=(2, 3))
    g = values - (xx * values).sum(axis=0) / xx.sum(axis=0)
    same((xx * g).sum(axis=0), np.zeros(n))
    numer = np.einsum('ijhl,ij->hl', p, g)
    denom = p.sum(axis=(0, 1))
    projected = (numer[denom > 0]**2 / denom[denom > 0]).sum()
    slab = g * power(r)

    def c(u):
        return np.trace(slab.T @ power(u) @ slab @ power(m - 2 * r - u)) / z(m)

    same(projected, c(2 * k))
    assert projected <= 2 * np.max(abs(values))**2 * conditional + TOL
    for u in range(1, 2 * k):
        assert c(u)**2 <= c(u - 1) * c(u + 1) + TOL
    # Difference of two one-site readings shifted by one step in space.
    d = np.diag(np.cos(np.arange(n)))
    b = np.diag(power(m // 2) @ power(m // 2))
    same(b, np.diag(power(m)))

    def pair(u):
        return np.trace(d @ power(u) @ d @ power(m - u)) / z(m)

    for gap in range(1, m // 4):
        shifted = power(gap) @ d @ power(m // 2 - gap)
        shifted -= power(gap + 1) @ d @ power(m // 2 - gap - 1)
        err = np.sum(shifted**2) / z(m)
        same(err, pair(2 * gap) - 2 * pair(2 * gap + 1) + pair(2 * gap + 2))
        assert err <= 2 * exp(-2) / gap**2 + TOL
    return info, conditional, y(m), delta(2 * k)


def check_grid():
    rng = np.random.default_rng(456)
    # Eight readings on a 2 x 2 x 2 grid, one W and one B. A general law
    # exercises all three conditioning-removal equalities without factorization.
    q = rng.lognormal(0, 1.4, size=(2,) * 10)
    q /= q.sum()

    @lru_cache(None)
    def h(ids):
        return entropy(q.sum(axis=tuple(j for j in range(10) if j not in ids)))

    def ci(x, y, given=()):
        x, y, u = map(frozenset, (x, y, given))
        return h(x | u) + h(y | u) - h(u) - h(x | y | u)

    w, b = [8], [9]
    costs = np.zeros(4)
    for i in range(8):
        sheet, row = i - i % 4, i - i % 2
        costs += [ci([i], b, [*range(i), *w]),
                  ci([i], w, range(i)),
                  ci([i], range(sheet), range(sheet, i)),
                  ci([i], range(sheet, row), range(row, i))]
    same(costs, [ci(range(8), b, w), ci(range(8), w), ci(range(4, 8), range(4)),
                 sum(ci(range(j + 2, j + 4), range(j, j + 2)) for j in (0, 4))])
    assert np.min(costs) > 0.01


if __name__ == "__main__":
    rng = np.random.default_rng(241)
    tests = 0
    for n, m in product((2, 3, 5), (12, 18, 32)):
        for k in range(2, m // 6 + 1):
            for rank in (1, n):
                a0 = rng.uniform(0.1, 1.0, size=(n, rank))
                check_transfer(a0 @ a0.T, m, k)
                tests += 1
    kernel = np.array([[1, 0.02], [0.02, 0.997]])
    original = check_transfer(kernel, 24, 3)
    tripled = check_transfer(np.kron(np.eye(3), kernel), 24, 3)
    same(np.subtract(tripled, original), [log(3), 0, log(3), 0])
    check_grid()
    print(f"{tests} positive kernels, three identical sectors and a spatial grid passed")
    print("Tripling adds log(3) to the layer information and zero to the conditional information.")
