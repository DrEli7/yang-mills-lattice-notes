"""Finite algebra behind the growing-torus estimates. No large-beta simulation."""

from itertools import combinations, product
from math import asinh, fsum, isclose, log, pi, prod, sin, sqrt

import numpy as np

if not __debug__:
    raise RuntimeError("Re-run without -O")

RNG = np.random.default_rng(24122026)


def elimination(shape):
    """Every retained face adds exactly one new link to the tree and loops."""
    n = len(shape)
    zero = (0,) * n
    vertices = list(product(*(range(b) for b in shape)))
    all_links = set(product(vertices, range(n)))

    def next_site(x, i):
        return x[:i] + ((x[i] + 1) % shape[i],) + x[i + 1:]

    tree, loops, order = [], [], []

    def recurse(i):
        if i == n:
            return
        recurse(i + 1)
        base_tree = tree.copy()
        for x in vertices:
            if any(x[:i]) or x[i] == shape[i] - 1:
                continue
            tree.append((x, i))
            for j in range(i + 1, n):
                order.append((x, i, j))
        top = lambda x: x[:i] + (shape[i] - 1,) + x[i + 1:]
        loops.append((top(zero), i))
        for x, j in base_tree:
            order.append((top(x), i, j))

    recurse(0)
    visited = {zero}
    for x, i in tree:
        y = next_site(x, i)
        assert x in visited and y not in visited
        visited.add(y)
    assert len(visited) == prod(shape)
    assert len(order) == len(set(order)) == (n - 1) * (prod(shape) - 1)
    assert len(loops) == n
    known = set(tree + loops)
    for x, i, j in order:
        edges = {(x, i), (next_site(x, i), j), (next_site(x, j), i), (x, j)}
        assert len(edges - known) == 1
        known.update(edges)
    assert known == all_links


def shifts(L, phase):
    v = L**3
    grid = np.arange(v).reshape((L,) * 3)
    out = []
    for i in range(3):
        perm = np.roll(grid, -1, axis=i).ravel()
        out.append(np.exp(1j * phase[i, :, None]) * np.eye(v)[perm])
    return out


def logdet(a):
    sign, ld = np.linalg.slogdet(a)
    assert abs(sign - 1) < 1e-9
    return ld


def curl(L, angle):
    """Use a line connection. The pointwise bound uses unitary transports."""
    v = L**3
    eye = np.eye(v)
    phases = RNG.normal(size=(3, v)) * angle
    R = shifts(L, phases)
    free = shifts(L, np.zeros_like(phases))
    lap0 = sum(2 * eye - u - u.T.conj() for u in free)
    nabla = [u - eye for u in R]
    grad = np.vstack(nabla)
    lap = grad.conj().T @ grad
    curlmat = np.zeros((3 * v, 3 * v), dtype=complex)
    defect = 0.0
    for p, (i, j) in enumerate(combinations(range(3), 2)):
        block = curlmat[p * v:(p + 1) * v]
        block[:, j * v:(j + 1) * v] = nabla[i]
        block[:, i * v:(i + 1) * v] = -nabla[j]
        comm = R[i] @ R[j] - R[j] @ R[i]
        defect = max(defect, np.linalg.norm(comm, 2))
    hess = curlmat.conj().T @ curlmat
    one = hess + grad @ grad.conj().T
    error = one - np.kron(np.eye(3), lap)
    assert np.linalg.norm(error, 2) <= 2 * defect + 2e-12
    for c in (0.05, 0.7, 8):
        ld = logdet(eye + c * lap)
        lc = logdet(np.eye(3 * v) + c * hess)
        lo = logdet(np.eye(3 * v) + c * one)
        assert ld >= logdet(eye + c * lap0) - 1e-9
        assert lc + ld >= lo - 1e-9
        assert lc >= 2 * ld - 6 * v * c * defect - 1e-9
        if angle == 0:
            assert abs(lc - 2 * ld) < 1e-9


def walks(m):
    cs = [1 / (4 * sin((2*j-1) * pi / (4*m))**2) for j in range(1, m+1)]
    assert isclose(fsum(cs), m*m/2, rel_tol=1e-13)
    for q in (0.0, 1e-6, 0.2, 2.5, 12.0):
        x = m * 2 * asinh(sqrt(q)/2)
        assert isclose(fsum(np.log1p(c*q) for c in cs),
                       x + np.log1p(np.exp(-2*x)) - log(2), abs_tol=1e-10)


def neutral():
    # The regular action of three commuting involutions with multiplicity.
    shifts8 = [np.kron(np.eye(8)[np.arange(8) ^ i], np.eye(4)) for i in range(8)]
    a = RNG.uniform(size=(32, 9))
    b = sum(u.T @ (a @ a.T) @ u for u in shifts8)
    b /= np.linalg.eigvalsh(b)[-1]
    p = sum(shifts8) / 8
    assert np.allclose(p @ p, p) and np.allclose(p @ b, b @ p)
    for n in (3, 6, 17):
        w = np.linalg.matrix_power(b, n)
        z, za = np.trace(w), np.trace(p @ w)
        assert all(np.trace(u @ w) > 0 for u in shifts8)
        assert z / 8 <= za <= z + 1e-12
        assert z*z / np.trace(w @ w) >= z - 1e-12


def exponents():
    for L, n in ((3, 3), (7, 7**5), (17, 97)):
        N = n * L**3
        assert isclose(N**0.5/n**2, (L/n)**1.5)
        assert isclose((N**8)**(-7/32)*N**(-1/4), N**-2)
        if n == L**5:
            assert N**8 == L**64 and isclose((L/n)**1.5, L**-6)
    assert 1/2 - (3/2)/8 == 5/16


if __name__ == "__main__":
    for shape in ((3,), (5, 4), (3, 5, 4), (4, 3, 3, 5), (3, 4, 5, 6)):
        elimination(shape)
    for theta in (0.0, 1e-5, 0.05, 1.0):
        curl(3, theta)
    for m in (1, 3, 8, 127, 1024):
        walks(m)
    neutral()
    exponents()
    print("Triangular faces, curl, walk products, neutral projection and powers checked.")
