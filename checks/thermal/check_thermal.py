"""Finite tests of the rectangle, interface and gauge identities in thermal.tex.

The S3 model in two dimensions and the real one-color Hodge matrices test
algebraic steps. They cannot establish the four-dimensional uniform estimates.
"""

from collections import defaultdict, deque
from itertools import combinations, permutations, product
from math import ceil, log, pi, prod

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled. Remove -O and unset PYTHONOPTIMIZE.")


# S3 acting on the two-dimensional zero-sum plane in the permutation module.
S3 = list(permutations(range(3)))
MUL = np.array([[S3.index(tuple(g[i] for i in h)) for h in S3] for g in S3])
INV = np.argmin(MUL, axis=1)
CHI = (np.sum(np.array(S3) == np.arange(3), axis=1) - 1) / 2
Q = np.exp(-1.4 * (1 - CHI))
STATES = np.array(list(product(range(6), repeat=3)))


def rectangles(t):
    """Three spatial links, arbitrary time period, and an explicit final gauge."""
    x = STATES
    n = len(x)
    step = Q[MUL[np.arange(6)[:, None], INV]] / Q.sum()
    transfer = np.kron(step, np.kron(step, step))
    # Row i is the orbit of state i under every assignment of the three gauges.
    links = MUL[MUL[STATES[None, :, :], x[:, None, :]],
                INV[np.roll(STATES, -1, axis=1)][None, :, :]]
    orbit = links @ np.array([36, 6, 1])
    projection = np.array([np.bincount(row, minlength=n) for row in orbit]) / n
    assert np.allclose(projection.T, projection)
    assert np.allclose(projection @ projection, projection)
    assert abs(np.trace(projection) - 3) < 1e-12
    assert np.allclose(transfer @ projection, projection @ transfer)
    assert np.min(np.linalg.eigvalsh(step)) > 0

    powers, kernels = [np.eye(n)], [np.eye(6)]
    for _ in range(t):
        powers.append(powers[-1] @ transfer)
        kernels.append(kernels[-1] @ step)
    z = np.trace(projection @ powers[t])
    # Deleted-face density with the first relative link prescribed.
    relative = MUL[x[None, :, 0], INV[x[:, None, 0]]]
    rest = np.prod(step[x[:, None, 1:], x[None, :, 1:]], axis=2)
    weights = (projection @ powers[t-1]).T * rest
    f = np.bincount(relative.ravel(), weights=weights.ravel(), minlength=6)
    assert np.min(f) >= 0 and np.max(f) <= f[0] + 1e-14
    pd = f[MUL[INV[:, None], np.arange(6)]]
    assert np.allclose(pd, pd.T) and np.linalg.eigvalsh(pd).min() > -1e-12
    assert abs((f @ Q) / Q.sum() - z) < 1e-12

    # Normalized traces of the products of two path matrices give their
    # Hilbert--Schmidt pairing. Include the path wrapping the spatial circle.
    paths = np.empty((3, n), dtype=int)
    paths[0] = x[:, 0]
    for j in (1, 2):
        paths[j] = MUL[paths[j-1], x[:, j]]
    pair = CHI[MUL[INV[paths[:, :, None]], paths[:, None, :]]]
    answer = np.empty((3, t+1))
    err = 0.0
    for u in range(t+1):
        trace_weight = powers[u] * (projection @ powers[t-u]).T
        answer[:, u] = (pair * trace_weight).sum(axis=(1, 2)) / z

        # Independent integral. Fix the first two bottom links to one.
        # Sum over the remaining bottom link and all closing time holonomies.
        # Between insertions each link follows its own step kernel.
        direct = np.zeros(3)
        total = 0.0
        for j in range(6):
            end = x[orbit[j]]
            if u == t:
                w = np.prod(kernels[t][x[j], end], axis=1)
                top = MUL[MUL[STATES[:, 0], paths[:, j, None]],
                          INV[STATES[:, [1, 2, 0]].T]]
            else:
                lower = np.prod(kernels[u][x[j], x], axis=1)
                upper = np.prod(kernels[t-u][x[:, None, :], end[None, :, :]], axis=2)
                w = lower * upper.sum(axis=1)
                top = paths
            direct += CHI[MUL[INV[paths[:, j, None]], top]] @ w
            total += w.sum()
        assert abs(total / 6 - z) < 1e-11
        err = max(err, np.max(np.abs(answer[:, u] - direct / total)))

    assert err < 1e-11
    assert abs(answer[0, 1] - (f @ (Q * CHI)) / (f @ Q)) < 1e-12
    assert np.allclose(answer[:, 0], 1) and np.all(answer[:, t] < 1 - 1e-5)
    # Omitting the final projection gives the false answer 1 at full time.
    for r, line in enumerate(answer, 1):
        assert np.all((line >= -1e-12) & (line <= 1 + 1e-12))
        assert np.all(line + 1e-12 >= line[1] ** np.arange(t+1))
        assert np.all(line + 1e-12 >= answer[0, 1] ** (r * np.arange(t+1)))
        assert np.all(line[1:-1]**2 <= line[:-2] * line[2:] + 1e-12)
    if t == 3:
        assert np.allclose(answer[:, 1:], answer[:, 1:].T)
    return err


def grid(dims, periodic):
    vertices = list(product(*(range(n) for n in dims)))
    dest = {}
    for x in vertices:
        for i, n in enumerate(dims):
            if i in periodic or x[i] + 1 < n:
                dest[x, i] = x[:i] + ((x[i] + 1) % n,) + x[i+1:]
    faces = []
    for x in vertices:
        for i, j in combinations(range(4), 2):
            if (x, i) in dest and (x, j) in dest:
                faces.append(((x, i), (dest[x, i], j), (dest[x, j], i), (x, j)))
    return vertices, dest, faces


def interfaces(t, length, b):
    """Recover the interfaces as graph components of mixed plaquettes."""
    p = ceil(length / b)
    lengths = [length // p + (i < length % p) for i in range(p)]
    assert b / 2 <= min(lengths) <= max(lengths) <= b
    cuts = set(np.cumsum(lengths) - 1)
    dims = (t, length, length, length)
    vertices, dest, faces = grid(dims, range(4))
    crossing = {e for e in dest if e[1] and e[0][e[1]] in cuts}
    assert len(crossing) == 3 * p * t * length**2
    k = sum(t * sum((n-1) * (prod(shape)//n) for n in shape)
            for shape in product(lengths, repeat=3))
    assert k + len(crossing) == 3 * len(vertices)

    graph = defaultdict(list)
    for j, face in enumerate(faces):
        edges = [e for e in face if e in crossing]
        assert len(edges) in (0, 2, 4)
        if len(edges) == 2:
            left, right = edges
            assert left[1] == right[1] and face.index(right) == face.index(left) + 2
            graph[left].append((right, j))
            graph[right].append((left, j))
    pending = set(crossing)
    sizes, chosen = [], set()
    while pending:
        queue = deque([pending.pop()])
        size = 0
        while queue:
            x = queue.popleft()
            size += 1
            for y, face in graph[x]:
                if y in pending:
                    pending.remove(y)
                    queue.append(y)
                    assert face not in chosen
                    chosen.add(face)
        sizes.append(size)
    assert sorted(sizes) == sorted(t * m * n for m in lengths for n in lengths
                                   for _ in range(3 * p))
    assert len(chosen) == len(crossing) - 3 * p**3
    return len(chosen)


def leaf_integrals():
    # Internal links a,b arbitrary. Either endpoint can be the leaf integrated
    # under Haar probability. Thus every tree edge contributes exactly I_beta.
    x = np.arange(6)
    for a, b in product(x, repeat=2):
        faces = MUL[MUL[MUL[x[:, None], a], INV[x]], INV[b]]
        for axis in (0, 1):
            assert np.max(np.abs(Q[faces].mean(axis=axis) - Q.mean())) < 1e-14


def coulomb(t, shape):
    """Compute the rooted Jacobian and transverse determinant in link space."""
    dims = (t, *shape)
    vertices, dest, faces = grid(dims, {0})
    n, m = len(vertices), len(dest)
    vid = {x: i for i, x in enumerate(vertices)}
    eid = {e: i for i, e in enumerate(dest)}
    grad, curl = np.zeros((m, n)), np.zeros((len(faces), m))
    for e, y in dest.items():
        grad[eid[e], [vid[e[0]], vid[y]]] = [-1, 1]
    for i, face in enumerate(faces):
        curl[i, [eid[e] for e in face]] = [1, 1, -1, -1]
    h = np.array([float(i == 0) for x, i in dest]) / np.sqrt(n)
    assert not (curl @ grad).any()
    assert np.allclose(grad.T @ h, 0) and np.allclose(curl @ h, 0)
    # QR chooses a transverse orthonormal frame without using the mode formulas.
    rooted = grad[:, 1:]
    w = np.linalg.qr(np.column_stack([rooted, h]), mode="complete")[0][:, n:]
    a0 = np.column_stack([rooted, h, w])
    assert a0.shape == (m, m)
    jac = np.linalg.slogdet(a0)[1]
    hessian = (curl @ w).T @ (curl @ w)
    transverse = 2 * np.log(np.diag(np.linalg.cholesky(hessian))).sum()
    lap0 = grad.T @ grad
    lap1 = grad @ grad.T + curl.T @ curl
    g0 = np.linalg.inv(lap0 + 1/n) - 1/n
    harmonic = np.outer(h, h)
    g1 = np.linalg.inv(lap1 + harmonic) - harmonic
    assert np.allclose(w.T @ g1 @ w @ hessian, np.eye(m-n))
    rows = np.sum(np.linalg.inv(a0)**2, axis=1)
    assert np.allclose(rows[:n-1], g0.diagonal()[1:] + g0[0, 0] - 2*g0[0, 1:])
    assert np.allclose(rows[n-1:], 1)

    freq = np.indices(shape).reshape(3, -1)
    r = np.count_nonzero(freq, axis=0)
    mu = np.sum(4 * np.sin(pi * freq / (2*np.array(shape)[:, None]))**2, axis=0)
    spectrum = mu + 4 * np.sin(pi * np.arange(t)[:, None] / t)**2
    assert t * r.sum() == m-n
    positive = spectrum.ravel()[1:]
    assert abs(np.trace(g0) - (1 / positive).sum()) < 1e-9
    bound = (1 / positive).sum() / n
    assert max(g0.diagonal().max(), g1.diagonal().max()) <= 8 * bound + 1e-12
    omega = 2 * np.arcsinh(np.sqrt(mu[1:]) / 2)
    expected = log(t) - 0.5 * log(n) - 0.5 * (
        (r[1:]-1) @ np.log(2 * np.cosh(t * omega)-2))
    err = max(abs(2 * jac - (np.log(positive).sum() - log(n))),
              abs(jac - 0.5 * transverse - expected))
    assert err < 1e-9
    return err


if __name__ == "__main__":
    rect = [rectangles(t) for t in (3, 4, 5)]
    leaf_integrals()
    trees = [interfaces(*args) for args in ((3, 3, 3), (3, 4, 3), (4, 7, 4),
                                             (3, 8, 3), (5, 11, 5))]
    gauges = [coulomb(3, (2, 2, 3)), coulomb(3, (3, 3, 3)), coulomb(4, (2, 3, 4))]
    print(f"S3 rectangles at periods 3, 4, 5, maximum trace error {max(rect):.3g}")
    print(f"{sum(trees)} interface faces in {len(trees)} partitions, including self-wraps")
    print(f"{len(gauges)} rooted Coulomb checks, maximum log error {max(gauges):.3g}")
