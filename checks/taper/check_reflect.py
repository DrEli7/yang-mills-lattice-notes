"""Two reflections of a Wilson word on an open S3 cube in tree gauge."""

import math
from fractions import Fraction
from itertools import permutations, product

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def star(x):
    return x.conj().swapaxes(-1, -2)


def tr(x):
    return np.trace(x, axis1=-2, axis2=-1)


def face(h, r, t, left):
    return h @ r @ star(t) @ star(left)


def cube():
    # The raw embedding is the permutation representation.
    # At beta=3 log(2) the face weights are proportional to 2^fix(g).
    perms = np.eye(3, dtype=np.int64)[list(permutations(range(3)))]
    idx = np.array(list(product(range(6), repeat=5))).T
    h = left = r = np.broadcast_to(np.eye(3, dtype=np.int64), (idx.shape[1], 3, 3))
    t, h1, t1, left1, r1 = perms[idx]
    # The four connectors to the back are the rest of a spanning tree.
    front = face(h, r, t, left)
    faces = [front, face(h1, r1, t1, left1)]
    faces.extend(u @ star(v) for u, v in ((h, h1), (r, r1), (left, left1), (t, t1)))
    weights = np.ones(len(t), dtype=np.int64)
    for x in faces:
        weights *= 2 ** tr(x)
    assert weights.size == 6**5
    assert np.any(left1 @ h1 != h1 @ left1)

    def expectation(x):
        # Normalized trace on the standard 2-dimensional summand.
        numerator = 3 * tr(x) - x.sum(axis=(-1, -2))
        assert np.max(np.abs(numerator)) * int(weights.sum()) < 2**52
        total = (weights * numerator).sum()
        assert total.imag == 0 and float(total.real).is_integer()
        return Fraction(int(total.real), 6 * int(weights.sum()))

    w = expectation(front)
    assert 0 < w < 1
    print("S3 cube, configurations", len(t), "Wilson expectation", w)

    for a, b in ((1, 0), (0, 1), (2, -1), (1j, 2), (3, 4j), (1 + 1j, 1 - 1j)):
        # No normalization is needed for the fourth-moment bound.
        def mix(u, v):
            return a * u + b * v

        fh, ft = mix(h, h1), mix(t, t1)
        fl, fr = mix(left, left1), mix(r, r1)
        fh_rev, ft_rev = mix(star(h), star(h1)), mix(star(t), star(t1))
        fl_rev, fr_rev = mix(star(left), star(left1)), mix(star(r), star(r1))
        p, q = left @ ft, fh @ r
        thp, thq = h @ fr, fl @ t
        aa, j, c = star(h) @ left, star(fl) @ fh, ft @ star(fr)
        psa = r @ star(t)
        psj, psc = star(ft_rev) @ fr_rev, fl_rev @ star(fh_rev)

        moment = expectation(star(fh) @ fh @ star(fh) @ fh)
        norm = expectation(star(fh) @ fh)
        z = expectation(star(p) @ q)
        dp, dq = expectation(star(thp) @ p), expectation(star(thq) @ q)
        dc, dj = expectation(psc @ star(c)), expectation(psj @ star(j))

        assert dp == expectation(aa @ c) and dq == expectation(j @ psa)
        assert expectation(star(psa) @ aa) == w
        assert z >= 0 and dp >= 0 and dq >= 0 and z**2 <= dp * dq
        assert dp**2 <= w * dc and dq**2 <= w * dj
        assert 0 <= dc <= moment and 0 <= dj <= moment
        assert z**2 <= w * moment
        scale = math.ceil(abs(a) + abs(b))
        assert z**2 <= w * norm * scale**2
        if b == 0:
            assert z == dp == dq == w and moment == norm == 1
            # Omitting the star on the top link changes the loop.
            d = perms[3]
            assert expectation(face(h, r, d @ t, left @ d.T)) == w
            assert expectation(h @ r @ (d @ t) @ star(left @ d.T)) != w
        print(
            "Coefficients",
            (a, b),
            "squared ratio to fourth-moment bound",
            float(z**2 / w / moment),
        )


def gate():
    # Test the covariant projection at a bond cut on a single face.
    g = np.eye(3, dtype=np.int64)[list(permutations(range(3)))]
    rng = np.random.default_rng(3819)
    f = rng.integers(-4, 5, size=(7, 6, 3, 3))
    f[0] = g
    idx = {tuple(m.flat): i for i, m in enumerate(g)}
    proj = np.zeros_like(f)
    for i, x in enumerate(g):
        for a, b in product(g, repeat=2):
            j = idx[tuple((a @ x @ b.T).flat)]
            proj[:, i] += a.T @ f[:, j] @ b
    assert np.array_equal(proj[0], 36 * g)

    def gram(a, b):
        return np.einsum("ikl,jkl->ij", a, b)

    base = np.zeros((7, 7), dtype=np.int64)
    projected = np.zeros_like(base)
    naive = np.zeros_like(base)
    for i, j in product(range(6), repeat=2):
        x, y = g[i], g[j]
        for a, b in product(g, repeat=2):
            # a, b transport the left and right sources from lower to upper.
            weight = 2 ** tr(x @ b @ y.T @ a.T)
            base += weight * gram(a.T @ f[:, i] @ b, f[:, j])
        weight = 2 ** tr(x @ y.T)
        projected += weight * gram(proj[:, i], proj[:, j])
        naive += 36 * weight * gram(f[:, i], f[:, j])
    assert np.array_equal(projected, 36 * base)
    assert np.array_equal(base, base.T)
    assert not np.array_equal(naive, base)
    print(
        "Covariant Gram entries",
        base.size,
        "error without projection",
        np.max(abs(naive - base)),
    )


if __name__ == "__main__":
    cube()
    gate()
