"""Finite checks for notes/clover.tex, using only NumPy.

The link ensemble used for the prediction identity is an enumerated
finite-alphabet restriction of a plaquette action, not a Haar sample.
These calculations cannot establish a continuum large-time estimate.
"""

from functools import lru_cache
from itertools import combinations, permutations, product

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


EYE = np.eye(2, dtype=np.complex128)
ORIGIN = (0,) * 4
SIGNS = (-1, 1)
AXES = (1, 2, 3, 4)
TOL = 3.e-11


def close(x, y, tol=TOL):
    np.testing.assert_allclose(x, y, rtol=0., atol=tol)


def adj(u):
    return u.conj().T


def su2(q):
    a, b, c, d = q / np.linalg.norm(q)
    return np.array([[a+1j*b, c+1j*d], [-c+1j*d, a-1j*b]])


def skew_projection(u):
    x = (u - adj(u)) / 2
    return x - np.trace(x) * EYE / 2


def pair(a, b):
    return np.trace(adj(a) @ b).real / 2


def step(x, axis):
    j = abs(axis) - 1
    dx = 1 if axis > 0 else -1
    return x[:j] + (x[j] + dx,) + x[j+1:]


def bond(links, x, axis):
    if axis > 0:
        return links(x, axis)
    return adj(links(step(x, axis), -axis))


def square(links, x, u, v):
    mat = EYE
    for direction in (u, v, -u, -v):
        mat = mat @ bond(links, x, direction)
        x = step(x, direction)
    return mat


def clover(links, x, i, j, signed=True):
    return sum((s * t if signed else 1) * skew_projection(square(links, x, s*i, t*j))
               for s, t in product(SIGNS, repeat=2)) / 4


def w(links, x=ORIGIN, mu=4, nu=1, signed=True):
    return sum(pair(clover(links, x, mu, j, signed),
                    clover(links, x, nu, j, signed))
               for j in AXES if j not in (mu, nu))


def pullback(links, perm, signs):
    def transformed(x, i):
        y = [0] * 4
        for j in range(4):
            y[perm[j]-1] = signs[j] * x[j]
        return bond(links, tuple(y), signs[i-1] * perm[i-1])
    return transformed


def symmetry_checks():
    rng = np.random.default_rng(420031)

    @lru_cache(maxsize=None)
    def links(x, axis):
        return su2(rng.normal(size=4))

    @lru_cache(maxsize=None)
    def gauge(x):
        return su2(rng.normal(size=4))

    def transformed(x, axis):
        return gauge(x) @ links(x, axis) @ adj(gauge(step(x, axis)))

    for x in (ORIGIN, (1, 3, -4, 2)):
        for i, j in combinations(AXES, 2):
            c = clover(links, x, i, j)
            close(c, -clover(links, x, j, i))
            close(clover(transformed, x, i, j), gauge(x) @ c @ adj(gauge(x)))
        close(w(links, x), w(transformed, x))

    fields = {(a, b): w(links, mu=a, nu=b) for a, b in permutations(AXES, 2)}
    assert abs(fields[4, 1]) > 1.e-6
    for perm in permutations(AXES):
        for signs in product(SIGNS, repeat=4):
            changed = pullback(links, perm, signs)
            close(w(changed), signs[3] * signs[0] * fields[perm[3], perm[0]])

    reflected = pullback(links, AXES, (1, 1, 1, -1))
    wrong = w(links, signed=False)
    # Omitting the signed plaquette weights gives the wrong reflection parity.
    assert abs(wrong) > 1.e-6
    close(w(reflected, signed=False), wrong)

    # Two unordered curvature pairs survive the sign condition.
    pairs = list(combinations(AXES, 2))
    candidates = [(a, b) for a, b in combinations(pairs, 2)
                  if set(a) ^ set(b) == {1, 4}]
    assert candidates == [((1, 2), (2, 4)), ((1, 3), (3, 4))]
    assert np.linalg.matrix_rank(np.array([[1., -1.], [-1., 1.]])) == 1


def restricted_ensemble():
    # Three spatial periods equal one. U1 is constant, U2 takes three
    # values at every time, and U3 and U4 are the identity. Only the
    # 12 and 42 plaquettes contribute nonconstant terms to the action.
    a = su2(np.array([1., 0.7, -0.2, 0.1]))
    alphabet = [su2(np.array(q)) for q in
                ((1., 0., 0.7, 0.), (0.8, -0.4, 0., 1.), (1., 0.1, 0.3, -0.8))]
    size, length = len(alphabet), 10
    b = length // 2
    mark = np.empty((size, size, size))
    local = np.empty(size)
    temporal = np.empty((size, size))
    for left, now, right in product(range(size), repeat=3):
        triple = (alphabet[left], alphabet[now], alphabet[right])

        def links(x, direction):
            return (a, triple[x[3]+1], EYE, EYE)[direction-1]

        mark[left, now, right] = w(links)
        local[now] = pair(EYE, square(links, ORIGIN, 1, 2))
        temporal[now, right] = pair(EYE, square(links, ORIGIN, 4, 2))

    close(mark, -mark.transpose(2, 1, 0))
    assert np.max(abs(mark)) > 1.e-3
    states = np.indices((size,) * length, dtype=int).reshape(length, -1)
    nex = np.roll(states, -1, axis=0)
    values = mark[np.roll(states, 1, axis=0), states, nex]
    action = (local[states] + temporal[states, nex]).sum(axis=0)
    plane = states[0] * size + states[b]

    for beta in (0.6, 1.7, 3.):
        prob = np.exp(beta * (action - np.max(action)))
        prob /= prob.sum()
        close(values @ prob, np.zeros(length))
        two_point = values @ (prob * values[0])
        assert two_point[0] > 0.  # Coincident points have the opposite sign.
        close(two_point[1:], two_point[:0:-1])
        total = np.bincount(plane, weights=prob)

        def scores(index):
            return np.bincount(plane, weights=prob * values[index]) / total

        f = np.stack([scores(s) for s in range(1, b)])
        close(f, -np.stack([scores(-s) for s in range(1, b)]))
        gram = (f * total) @ f.T
        idx = np.arange(1, b)
        close(gram, -two_point[idx[:, None] + idx])
        assert np.linalg.eigvalsh(gram).min() > -TOL
        y = np.diag(gram)
        assert min(y) > 1.e-10
        assert np.all(y[1:-1]**2 <= y[2:] * y[:-2] + TOL)
        assert y[0] > y[1]
        close(y[1] / y[0], two_point[4] / two_point[2])
        for c in (-7., 0.01, 12.):
            close((c**2 * two_point[4]) / (c**2 * two_point[2]), y[1] / y[0])
        # Conditioning only on the first plane need not give the same norm.
        single = np.bincount(states[0], weights=prob)
        h = np.bincount(states[0], weights=prob * values[2]) / single
        assert single @ h**2 < y[1] - 1.e-10

    print(f"Prediction Gram matrices on {size**length} configurations at three couplings passed.")


def spectral_checks():
    rng = np.random.default_rng(4100)
    for _ in range(24):
        p = rng.normal(size=(12, 3))
        e = np.sqrt((p*p).sum(axis=1) + rng.random(size=12)**2)
        z = rng.normal(size=(12, 3)) + 1j*rng.normal(size=(12, 3))
        energy = -(p*z).sum(axis=1) / e
        mass00 = abs(energy)**2
        # Average over permutations, preserving the dot product and energy.
        mass01 = sum(abs(z[:, g[0]])**2 for g in permutations(range(3))) / 6
        assert np.all(mass00 <= 3 * mass01 + TOL)
        for t in (0.2, 1., 5.):
            one = np.exp(-t * e)
            d = (one * (1-one)**2) @ mass00
            assert 0. <= d <= 3 * (one @ mass01) + TOL
        tensor = rng.normal(size=(4, 4))
        tensor += tensor.T.copy()
        for v in (0.01, 0.4, 0.9):
            gamma = (1-v*v)**-0.5
            lam = gamma * (1+v)
            for sign in SIGNS:
                boosted = gamma * (e + sign * v * p[:, 0])
                assert np.all((boosted > 0) & (boosted <= lam * e))
            vectors = [gamma * np.array([1., sign*v, 0., 0.]) for sign in SIGNS]
            lo, hi = (x @ tensor @ x for x in vectors)
            close(hi - lo, 4 * gamma**2 * v * tensor[0, 1])

    weights = np.array([.35, .65])
    start = np.array([2., 0.1])
    end = start * np.exp(-np.array([0.2, 1.8]))
    ratio = (weights @ end) / (weights @ start)
    close(ratio, ((weights * start) @ (end / start)) / (weights @ start))
    assert abs(ratio - weights @ (end / start)) > .1

    t = 2.**np.arange(9)
    curve = (1 + t)**(-8.) * np.exp(-0.03 * t)
    ratios = np.sqrt(curve[1:] / curve[:-1])
    gain = -np.log(16 * ratios).cumsum()
    close(np.log(t[1:]**8 * curve[1:] / curve[0]), -2. * gain)


if __name__ == "__main__":
    symmetry_checks()
    restricted_ensemble()
    spectral_checks()
    print("Signed-axis, gauge, spectral and doubling identities passed.")
