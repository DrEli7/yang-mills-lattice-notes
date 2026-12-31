"""Matrix and scale checks for notes/pressuregap.tex.

This script exercises the reduction of closed graphs in a toy direct sum,
the grid translation identity, and parts of the deterministic counting
argument. It makes no assertions about a Wilson pressure upper bound.
"""

import math

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions must be enabled.")


def adj(a):
    return a.conj().T


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=5e-11)


def polar(a):
    u, s, v = np.linalg.svd(a, full_matrices=False)
    return (u * (s > 1e-10)) @ v


def graph(a, p):
    col = np.vstack((p, a @ p))
    return col @ np.linalg.solve(adj(col) @ col + np.eye(len(p)) - p, adj(col))


def direct_sum():
    # Two equivalent phases have a proper diagonal cyclic subspace,
    # and a third one has a different positive normalization.
    rng = np.random.default_rng(1618)
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    a = a + adj(a)
    h = np.array([0., 0.6, 1., 1.7, 4.])
    delta = h[:, None] - h
    w = np.array([.15, .5, .35])
    profiles = [0.8 * a + np.eye(5), 0.8 * a + np.eye(5), 2. * a - np.eye(5)]
    basis = np.zeros((3, 2))
    basis[:2, 0] = np.sqrt(w[:2] / w[:2].sum())
    basis[2, 1] = 1.
    embed = np.kron(basis, np.eye(5))
    ext = np.kron(np.eye(2), embed)
    check(adj(embed) @ embed, np.eye(10))
    omega = np.kron(np.sqrt(w), np.eye(5)[0])
    for time in (.25, 1., 4.):
        # Use a discrete odd time profile in the finite toy example.
        def smear(x):
            return x * 2j * np.sin(delta * time)

        y = sum(np.kron(np.diag(np.eye(3)[k]), smear(x)) for k, x in enumerate(profiles))
        v = polar(y)
        check(v, np.kron(np.eye(3), polar(smear(a))))
        check(v @ adj(v) @ v, v)
        reduced = adj(embed) @ y @ embed
        assert embed.shape[1] < embed.shape[0]
        check(v @ embed, embed @ polar(reduced))
        last = np.zeros((30, 30))
        for cutoff in h:
            p = np.diag(np.tile(h <= cutoff, 3).astype(float))
            proj = graph(y, p)
            check(proj, adj(proj))
            check(proj @ proj, proj)
            check(proj @ last, last)
            check(proj @ ext, ext @ graph(reduced, adj(embed) @ p @ embed))
            last = proj
        read = np.tile((.5 <= h) & (h <= 2.), 3)
        check(np.linalg.norm((v @ omega)[read])**2,
              sum(prob * np.linalg.norm((polar(smear(a0)) @ np.eye(5)[0])[1:4])**2
                  for prob, a0 in zip(w, profiles)))


def grid():
    rng = np.random.default_rng(678)
    en = np.array([0., .125, .5, .5, 1.75, 4., 8.])
    gap = en[:, None] - en
    a = rng.normal(size=(len(en), len(en))) + 1j * rng.normal(size=(len(en), len(en)))
    a /= np.linalg.norm(a, ord=2)
    for length in (.5, 1., 4.):
        period = 24.5 * length
        side = math.floor(period / (2 * length))
        assert period / side >= length and side >= period / (3 * length)
        momenta = rng.integers(0, side, (3, len(en)))
        rho = np.exp(-period * en)
        rho /= rho.sum()
        choose = (.4 <= length * gap) & (length * gap <= 2.)
        t = 1.75 * length
        # No weight at negative gap is used.
        def signal(x):
            d = x * np.exp(-t * gap.clip(min=0) / 2) * np.sqrt(rho)
            return np.linalg.norm(d[choose])**2

        ref = signal(a)
        assert ref > 0
        for k in rng.integers(0, side, (16, 3)):
            z = np.exp(2j * np.pi * (k @ momenta) / side)
            f = a * z[:, None] * z.conj()
            check(signal(f), ref)
            # All transfers in a fixed band retain the lower Boltzmann bound.
            assert ref >= math.exp(-2. * t / length) * np.sum((abs(f)**2 * rho)[choose]) - 1.e-12


def records():
    rng = np.random.default_rng(317)
    phases = 270
    weight = rng.random(phases)
    weight /= weight.sum()
    for theta, q in ((.65, 22.), (.8, 32.)):
        for n in (120, 221, 358):
            # Data in logarithmic coordinates for B(2^-k).
            b = -np.cumsum(rng.gamma(.2, 20., (phases, n)), axis=1)
            b = np.column_stack([np.zeros(phases), b])
            a = b + np.arange(n+1) * q
            rec = np.maximum.accumulate(a, axis=1) == a
            start = math.ceil(theta*n)
            p = weight @ rec[:, start:]
            good = np.max(a, axis=1) > (q - 4.) * n
            assert 0 < np.sum(good) < phases
            lower = (1 - theta - 4 / q) * n
            assert np.all(rec[good, start:].sum(axis=1) >= lower - 1.e-10)
            assert p.sum() >= (weight @ good) * lower - 1.e-10
            tlog = theta*n
            times = np.arange(start, n+1)
            h = np.max(np.exp2(3 * (tlog - times)) * p)
            assert (len(times) * 2**(3*(n-tlog)) * h
                    >= lower * (weight @ good) - 1.e-10)


if __name__ == "__main__":
    direct_sum()
    grid()
    records()
    print("Checked graph and polar restriction, translated bands, window counts and weights.")
