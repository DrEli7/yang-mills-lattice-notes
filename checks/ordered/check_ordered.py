"""Finite matrix checks of the flow and the low-energy row estimate.

Run with python -B checks/ordered/check_ordered.py using NumPy.
These tests do not address transfer limits or a Yang--Mills pressure bound.
"""

from itertools import product
from math import exp, log, log1p

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


TOL = 2e-10


def close(x, y):
    np.testing.assert_allclose(x, y, atol=TOL, rtol=0)


def dag(x):
    return x.conj().T


def comm(x, y):
    return x @ y - y @ x


def norm(x):
    return float(np.linalg.norm(x, 2))


def mean(rho, x):
    z = np.trace(rho @ x)
    assert abs(z.imag) < TOL
    return float(z.real)


def thermal(e, t):
    w = np.exp(-t * e)
    return np.diag(w / w.sum()), log(w.sum())


def generator(rho, jumps):
    k = sum(dag(c) @ c for c in jumps)
    return sum(c @ rho @ dag(c) for c in jumps) - (k @ rho + rho @ k) / 2


def flow(rho, jumps, s):
    # Taylor series in a small interval, including a nonnormal generator.
    # The trace norm of the generator on matrices is at most 2 sum ||C_i||^2.
    assert 0 <= 2 * s * sum(norm(c)**2 for c in jumps) <= 1
    term = out = rho
    for k in range(1, 23):
        term = (s / k) * generator(term, jumps)
        out = out + term
    return out


def rates(rho, h, jumps):
    close(rho, dag(rho))
    close(np.trace(rho), 1)
    q, u = np.linalg.eigh(rho)
    assert q.min() > 0
    lq = np.log(q)
    change = generator(rho, jumps)
    close(np.trace(change), 0)
    close(change, dag(change))
    direct = -mean(change, (u * lq) @ dag(u))
    weights = sum(abs(dag(u) @ c @ u)**2 for c in jumps)
    by_entries = np.sum(weights * q[None, :] * (lq[None, :] - lq[:, None]))
    close(direct, by_entries)

    v = w = j = 0.
    for c in jumps:
        z = dag(c) @ comm(h, c)
        price = (z + dag(z)) / 2
        active, reverse = dag(c) @ c, c @ dag(c)
        v += mean(rho, active)
        w += mean(rho, reverse)
        j += mean(rho, price)
        for x in (active, reverse, price):
            dual = sum(dag(d) @ comm(x, d) + comm(dag(d), x) @ d
                       for d in jumps) / 2
            close(mean(change, x), mean(rho, dual))
            bound = sum(norm(d) * norm(comm(x, d)) for d in jumps)
            assert abs(mean(change, x)) <= bound + TOL
    close(v, np.sum(weights * q[None, :]))
    close(w, np.sum(weights * q[:, None]))
    close(j, mean(change, h))
    assert v > 0 and w > 0
    assert direct + TOL >= v * log(v / w)
    return -float(q @ lq), direct, v, w, j


def row_bound(e, jumps, a, rho):
    # B = sum A_i^* A_i with A_i = C_i^*. Include the diagonal commutators.
    b = sum(c @ dag(c) for c in jumps)
    rows = [sum(norm(comm(dag(c), d)) for d in jumps) for c in jumps]
    row = max(rows)

    def restricted(u):
        mask = e <= u
        return norm(b[np.ix_(mask, mask)]) if mask.any() else 0.

    for u in np.unique(e):
        assert restricted(u) <= restricted(u - a) + row + TOL
        assert restricted(u) <= row * u / a + TOL
    assert mean(rho, b) <= row * mean(rho, np.diag(e)) / a + TOL
    # Stronger form for coherent inputs, checked on the whole matrix.
    # The column D records all lowering maps. Shifting output energies
    # by a still forbids a transition to a higher output energy.
    d = np.vstack([dag(c) for c in jumps])
    target = np.tile(e + a, len(jumps))
    x = d / np.sqrt(target[:, None])
    close(x * (target[:, None] > e[None, :]), 0)
    assert norm(x)**2 <= row / a + TOL
    assert np.linalg.eigvalsh((row / a) * np.diag(e) - b)[0] >= -TOL
    return row


def full_bound(e, jumps, a, r, row):
    """Test both choices of the trial time and the full tangent bound."""
    n, h = len(jumps), np.diag(e)
    rho, yr = thermal(e, r)
    s0, _, total, reverse, cost = rates(rho, h, jumps)
    v, m, k = total / n, cost / total, row / a

    def dual(x):
        return sum(dag(c) @ comm(x, c) + comm(dag(c), x) @ c for c in jumps) / 2

    f = sum(dag(c) @ c for c in jumps)
    w = sum(c @ dag(c) for c in jumps)
    j = dual(h)
    bv, bw, bj = [norm(dual(x)) / n for x in (f, w, j)]
    cap = bv + bw + bj / (exp(1.) * a)
    assert min(k, cap, v, m) > 0
    branches = set()
    for t in (.1, r / 2, r - .0001, r):
        _, yt = thermal(e, t)
        if t < r:
            branches.add(v / cap < (r-t) / k)
        tau = exp(-t*m) * min(v / cap, (r-t) / k)
        trial = rho
        steps = max(1, int(2 * tau * sum(norm(c)**2 for c in jumps)) + 1)
        for _ in range(steps):
            trial = flow(trial, jumps, tau / steps)
        entropy, ds, active, back, _ = rates(trial, h, jumps)
        gamma = 1 + t*m
        assert ds + TOL >= gamma * active - exp(gamma - 1) * back
        gibbs = entropy - s0 - t * mean(trial - rho, h) + (r-t) * mean(rho, h)
        loss = (tau**2 / 2) * n * (gamma * bv + exp(t*m) * bw + t * bj)
        integrated = (r-t)*mean(rho, h) + tau*(total-exp(t*m)*reverse) - loss
        reduced = (tau * total - .5 * n * tau**2 * exp(t*m) * cap
                   + (r-t-tau*exp(t*m)*k)*mean(rho, h))
        target = n*v*tau / 2
        sequence = (yt-yr, gibbs, integrated, reduced, target)
        assert all(x + TOL >= y for x, y in zip(sequence, sequence[1:]))
        assert (target > 0) == (t < r)
    assert branches == {True, False}


def mixed_bands():
    rng = np.random.default_rng(132801)
    energies = np.array([0., .5, .75, 1., 1.5, 1.75, 2., 2.5])
    delta = energies[:, None] - energies[None, :]
    a, b, r = .5, 1.25, 2.7
    band = (delta >= a) & (delta <= b)
    cases = 0
    for _ in range(5):
        full = []
        for _ in range(3):
            c = (rng.normal(size=band.shape) + 1j*rng.normal(size=band.shape)) * band
            full.append(c / norm(c))
        for size in (5, 6, len(energies)):
            e = energies[:size]
            h = np.diag(e)
            jumps = [c[:size, :size] for c in full]
            assert norm(comm(jumps[0], jumps[1])) > 1e-6
            initial, y_r = thermal(e, r)
            s0, ds0, v0, w0, j0 = rates(initial, h, jumps)
            close(ds0, r * j0)
            assert a < j0 / v0 < b
            assert exp(-r * b) < w0 / v0 < exp(-r * a)
            assert ds0 > v0 * log(v0 / w0) + 1e-6
            row = row_bound(e, jumps, a, initial)
            full_bound(e, jumps, a, r, row)
            for s in (.015, .08):
                trial = flow(initial, jumps, s)
                assert norm(comm(trial, h)) > 1e-6
                entropy, ds, v, w, j = rates(trial, h, jumps)
                assert ds > v * log(v / w) + 1e-6
                assert j > 0
                for t in (.5, 2.6, r):
                    gibbs, y_t = thermal(e, t)
                    lower = (entropy - s0 - t * mean(trial - initial, h)
                             + (r - t) * mean(initial, h))
                    # The slack is the relative entropy to the target Gibbs state.
                    slack = -entropy - mean(trial, np.diag(np.log(gibbs.diagonal())))
                    close(y_t - y_r - lower, slack)
                    assert slack > 1e-7
                cases += 1
    return cases


def spins(n):
    up = np.array([[0., 0.], [1., 0.]])
    jumps = [np.kron(np.kron(np.eye(2**i), up), np.eye(2**(n-i-1)))
             for i in range(n)]
    e = np.array([sum(z) for z in product((0, 1), repeat=n)], dtype=float)
    return e, jumps


def product_flow():
    # The ground population at each site is multiplied by exp(-s).
    # At the selected time this exactly prepares the warmer product Gibbs state.
    r = 3.
    for n in (1, 2, 3, 4):
        e, jumps = spins(n)
        h = np.diag(e)
        initial, y_r = thermal(e, r)
        s0, ds0, v0, w0, j0 = rates(initial, h, jumps)
        close(j0, v0)
        close(w0, v0 * exp(-r))
        close(ds0, v0 * log(v0 / w0))
        close(row_bound(e, jumps, 1., initial), 1.)
        full_bound(e, jumps, 1., r, 1.)
        close(w0, mean(initial, h))
        for t in (2., 2.99, r):
            target, y_t = thermal(e, t)
            s = log1p(exp(-t)) - log1p(exp(-r))
            trial = flow(initial, jumps, s)
            close(trial, target)
            entropy, ds, v, w, j = rates(trial, h, jumps)
            close(j, v)
            close(ds, v * log(v / w))
            close(y_t - y_r, n * s)
            close(y_t - y_r, entropy - s0 - t * mean(trial - initial, h)
                  + (r - t) * mean(initial, h))


def failure_modes():
    # Two commuting sites acquire a unit commutator at the upper cutoff.
    e, jumps = spins(3)
    a, b = dag(jumps[0]), jumps[1]
    close(comm(a, b), 0)
    for level in (1, 2):
        keep = e <= level
        edge = comm(a[np.ix_(keep, keep)], b[np.ix_(keep, keep)])
        close(norm(edge), 1)
        close(edge[:, e[keep] < level], 0)
    # The energy cost per transition can exceed the entire band on a
    # coherent input. The initial thermal state is essential to that step.
    h = np.diag([0., 1., 2.])
    c = np.zeros((3, 3))
    c[2, :2] = 1.
    psi = np.array([1., -.8, 0.])
    rho = .99 * np.outer(psi, psi) / (psi @ psi) + .01 * np.eye(3) / 3
    _, _, v, _, j = rates(rho, h, [c])
    assert j > 2 * v


if __name__ == "__main__":
    count = mixed_bands()
    product_flow()
    failure_modes()
    print(f"ordered: {count} noncommuting flow states, 12 exact product targets, "
          "76 full trial bounds, entropy, energy, row estimates, two cutoff edges and coherent input OK")
