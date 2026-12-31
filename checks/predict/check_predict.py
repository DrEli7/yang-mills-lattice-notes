"""Finite checks for predict.tex. No large-distance estimates are assumed here."""

from fractions import Fraction as F
from itertools import product
from math import log, prod

import numpy as np


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=3e-10, atol=2e-11)


def entropy(p):
    p = p[p > 0]
    return -p @ np.log(p)


def cond_info(table):
    """I(X;Y | W) from the W by X by Y table."""
    close(table.sum(), 1)
    return (entropy(table.sum(axis=1)) + entropy(table.sum(axis=2))
            - entropy(table) - entropy(table.sum(axis=(1, 2))))


def sign_law(initial, n):
    """Construct exact probabilities on (B,W,H) and noisy, independent signs.

    The cut B is a fair sign. Each half has its own W and H. Conditional on B
    the two halves are sampled independently. If initial is false we hide W.
    """
    labels = list(product((-1, 1), repeat=3))
    states = list(product((-1, 1), repeat=n))
    rows = list(product((-1, 1) if initial else (0,), states))
    pairs = [(3, 1, 2, -1), (-1, 3, 2, 1), (1, -2, 3, 1),
             (2, 3, -1, 2), (1, 1, 3, -3)]
    mass = []
    kernel = []
    means = []
    for b, w, h in labels:
        mass.append(F(1, 2) * (1 + F(w*b, 3))/2 * (1 + F(h*(2*b+w), 6))/2)
        means.append([F(i*b + j*w + k*h + l*b*w*h, 16) for i, j, k, l in pairs[:n]])
        assert max(map(abs, means[-1])) <= F(1, 2)
        kernel.append([prod((1+x*d)/2 for x, d in zip(s, means[-1]))
                       if u == (w if initial else 0) else F(0) for u, s in rows])
        assert sum(kernel[-1]) == 1
    assert sum(mass) == 1
    p = [sum(m*r[i] for m, r in zip(mass, kernel)) for i in range(len(rows))]
    assert all(x > 0 for x in p) and sum(p) == 1
    for j in range(n):
        assert sum(v*s[j] for v, (_, s) in zip(p, rows)) == 0
    return rows, p, np.array(mass, float), np.array(kernel, float), np.array(means, float)


def prefixes(rows, p):
    """Compute Doob coefficients from all prefixes in rational arithmetic."""
    size, n = len(rows), len(rows[0][1])
    v = np.zeros((size, n, n))
    r = np.zeros((size, n))
    center = np.zeros_like(r)
    groups = []
    for j in range(n):
        buckets = {}
        for i, (w, s) in enumerate(rows):
            buckets.setdefault((w, s[:j]), []).append(i)
        groups.append(list(buckets.values()))
        for subset in groups[-1]:
            def mean(ids):
                return [sum(p[i]*rows[i][1][l] for i in ids) / sum(p[i] for i in ids)
                        for l in range(n)]
            all_means = mean(subset)
            plus = mean([i for i in subset if rows[i][1][j] == 1])
            minus = mean([i for i in subset if rows[i][1][j] == -1])
            col = [(x-y)/2 for x, y in zip(plus, minus)]
            assert col[:j] == [0]*j and col[j] == 1
            assert abs(all_means[j]) <= F(1, 2)
            if not j:
                center[subset] = all_means
            for i in subset:
                residual = rows[i][1][j]-all_means[j]
                updated = plus if rows[i][1][j] == 1 else minus
                assert [a+x*residual for a, x in zip(all_means, col)] == updated
                v[i, :, j] = col
                r[i, j] = residual
    return center, v, r, groups


def covariance_tests(s, p, v, d, groups):
    n = s.shape[1]
    target = 0.
    for j in range(n):
        for ids in groups[j]:
            x, prob = s[ids], p[ids]/p[ids].sum()
            y = x-prob @ x
            cov = (y.T*prob) @ y
            col = v[ids[0], :, j]
            close(cov[:, j], d[ids[0], j]*col)
            tail = v[ids, :, j:]
            close(cov, np.einsum("b,bij,bj,bkj->ik", prob, tail, d[ids, j:], tail))
            target += p[ids].sum() * (col @ cov @ col)
    a = v @ v.transpose(0, 2, 1)
    assert p @ (a*a).sum(axis=(1, 2)) <= (8/3)*target + 1e-10


def clip(v, k):
    """Predictable rank-one update, compared to direct spectral calculation."""
    n = len(v)
    unit = np.eye(n)
    p = unit.copy()
    u = np.empty_like(v)
    for j, col in enumerate(v.T):
        pcol = p @ col
        u[:, j] = pcol / np.sqrt(1+(pcol @ col)/k)
        p -= np.outer(u[:, j], u[:, j])/k
        a = v[:, :j+1] @ v[:, :j+1].T
        close(p, np.linalg.inv(unit+a/k))
        close(u[:, :j+1] @ u[:, :j+1].T, k*(unit-p))
    lam = np.linalg.eigvalsh(a)
    bound = (lam**2/(k+lam)).sum()
    close(bound, np.sum(v*v)-np.sum(u*u))
    assert np.linalg.eigvalsh(u @ u.T)[-1] <= k + 1e-12
    assert np.sum((v-u)**2) <= bound + 1e-12
    return u, bound


def check_projection(table, groups, r, u, g, k):
    """Check the conditional information sum and projection before averaging."""
    n = r.shape[1]
    info = cond_info(table.reshape(len(groups[0]), 2**n, -1))
    projected = (table.T @ g) / table.sum(axis=0)[:, None]
    score = np.sum(table.sum(axis=0)[:, None]*projected**2)
    d = np.zeros((len(table), n, table.shape[1]))
    chain = 0.
    for j in range(n):
        for ids in groups[j]:
            block = table[ids]
            assert np.all(block > 0)
            d[ids, j, :] = (r[ids, j] @ block)/block.sum(axis=0)
            plus = block[r[ids, j] > 0].sum(axis=0)
            minus = block[r[ids, j] < 0].sum(axis=0)
            pair = np.stack([plus, minus])/block.sum()
            chain += block.sum()*cond_info(pair[None, :, :])
    close(chain, info)
    close(np.einsum("bz,bij,bjz->zi", table, u, d), table.T @ g)
    cost = np.einsum("bz,bjz,bjz", table, d, d)
    assert score <= k*cost + 2e-11 and cost <= 2*info + 2e-11
    return score, info


def check_law(initial, n):
    rows, exact_p, mass, kernel, means = sign_law(initial, n)
    center, v, r, groups = prefixes(rows, exact_p)
    s = np.array([row[1] for row in rows], float)
    p = np.array(exact_p, float)
    close(kernel @ s, means)
    close(s-center, np.einsum("bij,bj->bi", v, r))
    d = 1-(s-r)**2
    assert d.min() >= .75
    covariance_tests(s, p, v, d, groups)
    cut = kernel.T @ (mass[:, None]*np.repeat(np.eye(2), 4, axis=0))
    close(cut.sum(axis=1), p)
    close(cut.sum(axis=0), [.5, .5])
    mirrored = 2*cut @ cut.T
    deficit = n*log(2)-entropy(p)+entropy(np.array([p[i].sum() for i in groups[0]]))
    assert p @ ((s-r)**2).sum(axis=1) <= 2*deficit + 1e-12
    if n >= 4:
        assert np.ptp(v[:, -1, -2]) > 1e-4
    for k in (.25, 1., 4., 75.):
        modified = [clip(a, k) for a in v]
        u = np.stack([a[0] for a in modified])
        if n >= 2:
            assert np.max(np.abs(np.triu(u, 1))) > 1e-7
        for j, subsets in enumerate(groups):
            for ids in subsets:
                close(np.ptp(u[ids, :, j], axis=0), 0)
        g = np.einsum("bij,bj->bi", u, r)
        err = p @ ((g-s)**2).sum(axis=1)
        orth = p @ ((u-v)**2*d[:, None, :]).sum(axis=(1, 2))
        close(err, orth+p @ (center**2).sum(axis=1))
        assert orth <= p @ np.array([a[1] for a in modified]) + 1e-10
        assert p @ (g**2).sum(axis=1) <= n + 1e-11
        cut_score, cut_info = check_projection(cut, groups, r, u, g, k)
        _, mirror_info = check_projection(mirrored, groups, r, u, g, k)
        joint_reading = np.trace(g.T @ mirrored @ g)
        close(cut_score, joint_reading)
        assert joint_reading**2 <= 2*k*n*mirror_info + 1e-11
        assert joint_reading <= 2*k*cut_info + 1e-11
        averaged = kernel @ g
        assert mass @ ((averaged-means)**2).sum(axis=1) <= err + 1e-11
        hidden_pair = np.kron(np.eye(2), np.ones((4, 4))) * np.outer(mass, mass)*2
        close(np.trace(averaged.T @ hidden_pair @ averaged), joint_reading)


def check_circles():
    rng = np.random.default_rng(20261231)
    cases = slabs = 0
    for n, period in product((2, 3, 5), (12, 18, 32)):
        # Nonconstant diagonals check both marginal factors in the L_s identity.
        h = rng.uniform(.04, 1, size=(n, n))
        t = h @ h.T + 1.7*np.eye(n)
        t /= np.linalg.eigvalsh(t)[-1]
        powers = [np.linalg.matrix_power(t, l) for l in range(period+1)]
        z = np.array([np.trace(x) for x in powers])
        m = period
        p = np.diag(powers[m])/z[m]
        scale = z[m]*np.sqrt(np.outer(p, p))
        value = {}
        for l in range(1, m):
            law = powers[l]*powers[m-l]/z[m]
            close(law.sum(axis=0), p)
            value[l] = np.sum(law*np.log(powers[l]/scale))
            assert value[l] >= -1e-11
        for s in range(1, m-1):
            for r in range(1, m-s):
                law3 = np.einsum("ij,jk,ki->ijk", powers[s], powers[r], powers[m-s-r])/z[m]
                ratio = powers[s+r][:, None, :]/powers[s][:, :, None]
                ratio *= np.sqrt((p[:, None]/p[None, :])[None, :, :])
                moment = np.sum(law3*ratio)
                close(moment, np.sqrt(p) @ powers[r] @ np.sqrt(p))
                close(-np.sum(law3*np.log(ratio)), value[s]-value[s+r])
                assert value[s]-value[s+r] >= -log(moment)-2e-11
                assert moment <= 1 + 2e-11
        for k in range(2, m//6+1):
            w = m//2-2*k
            # W, x, y, y' in this order. The four sides go y, x, W, y', y.
            law4 = np.einsum("yx,xw,wz,zy->wxyz", powers[k], powers[w],
                             powers[k], powers[m//2])/z[m]
            info = cond_info(law4.reshape(n, n, n*n))
            close(info, cond_info(law4.sum(axis=-1)))
            close(info, value[k]-value[k+w]-value[m-w])
            pair = powers[k]*powers[m-k]/z[m]
            ref = powers[k]**2/z[2*k]
            divergence = np.sum(pair*np.log(pair/ref))
            delta = log(z[2*k]/z[m])
            close(value[k]-value[m-k], delta-divergence)
            assert info <= delta-divergence + 2e-11
            assert divergence >= -2e-11
            cases += 1
        for r in range(2, m-5):
            for gap1 in range(2, m-r-3):
                for s in range(2, m-r-gap1-1):
                    gap2 = m-r-gap1-s
                    l = min(r, s, gap1, gap2)
                    assert l >= 2
                    law = np.einsum("yx,xw,wz,zy->xwyz", powers[gap1], powers[r],
                                    powers[gap2], powers[s])/z[m]
                    info = cond_info(law.reshape(1, n*n, n*n))
                    excess = info-log(z[m])
                    close(excess, value[gap1]+value[gap2]-value[m-r]-value[m-s])
                    assert -1e-10 <= excess <= 2*(value[l]-value[m-l]) + 1e-10
                    assert excess <= 2*log(z[2*l]/z[m]) + 1e-10
                    slabs += 1
    return cases, slabs


def finite_certificate(initial, k):
    """Follow the test from two noisy spin differences to the reflected trace.

    A time step is a positive definite matrix on two Ising spins. The spatial
    interaction is split between its two ends. Integer weights let us compute
    the sign probabilities before rounding any conditional expectations.
    """
    states = list(product((-1, 1), repeat=2))
    rows = list(product(range(4) if initial else (0,), states))
    xspin = np.array(states)
    m, h, n = 20, 2, 2
    t = m//2-2*k
    ends = [1+(s[0] == s[1]) for s in states]
    transfer = np.array([[ends[i]*ends[j]*2**sum(a == b for a, b in zip(s, u))
                          for j, u in enumerate(states)] for i, s in enumerate(states)],
                        dtype=object)
    powers = [np.linalg.matrix_power(transfer, j) for j in range(m+1)]
    norm = int(np.trace(powers[m]))
    lead = np.linalg.eigvalsh(transfer.astype(float))[-1]
    y = np.log([np.trace(x.astype(float))/lead**l for l, x in enumerate(powers)])
    mat = np.zeros((len(rows), 4, 4), dtype=object)
    bare = np.zeros((n, 4, 4))
    for x, v, w in product(range(4), repeat=3):
        internal = int(powers[h][x, v]*powers[t-h][v, w])
        d = [F(int(a-b), 4) for a, b in zip(states[x], states[v])]
        bare[:, x, w] += internal*np.array(d, float)
        for i, s in enumerate(states):
            j = 4*w+i if initial else i
            mat[j, x, w] += internal*prod((1+a*b)/2 for a, b in zip(s, d))
    prob = [sum((q*powers[m-t].T).flat)/norm for q in mat]
    assert sum(prob) == 1 and all(isinstance(p, F) for p in prob)
    center, v, r, groups = prefixes(rows, prob)
    p = np.array(prob, float)
    close(p @ np.tile(xspin, (len(groups[0]), 1)), np.zeros(n))
    cut = np.stack([(powers[k] @ q @ powers[k])*powers[m//2].T
                    for q in mat]).reshape(len(rows), -1).astype(float)/norm
    close(cut.sum(axis=1), p)
    mirror = (cut/cut.sum(axis=0)) @ cut.T
    powers = [a.astype(float) for a in powers]

    def reflected(insertions):
        def at(l):
            return sum(np.trace(q.T @ powers[l] @ q @ powers[m-2*t-l])
                       for q in insertions)/(norm*n)
        return np.array([at(l) for l in range(2*k+1)])

    raw = reflected(bare)
    for scale in (.3, 10., 1e5):
        clipped = [clip(a, scale) for a in v]
        u = np.stack([a[0] for a in clipped])
        g = np.einsum("bij,bj->bi", u, r)
        marked = np.einsum("bj,buv->juv", g, mat.astype(float))
        values = reflected(marked)
        assert -1e-13 <= min(values) and values[0] <= 1+1e-12
        assert np.all(values[1:-1]**2 <= values[:-2]*values[2:]+1e-12)
        delta = (p @ np.array([a[1] for a in clipped]) + p @ (center**2).sum(axis=1))/n
        assert max(abs(values-raw)) <= 2*np.sqrt(delta) + 1e-11
        cut_score, info = check_projection(cut, groups, r, u, g, scale)
        _, other = check_projection(mirror, groups, r, u, g, scale)
        assert info <= (y[2*k]-y[m] if initial else 2*y[2*k]-y[m]) + 1e-11
        close(values[-1], cut_score/n)
        close(values[-1], np.trace(g.T @ mirror @ g)/n)
        for power, cost in ((1., info), (.5, other)):
            q = min(1., 2*scale*cost/n)
            for l in range(1, 2*k+1):
                upper = q**(power*l/(2*k))
                assert values[l] <= upper + 1e-11
                assert raw[l] <= upper + 2*np.sqrt(delta) + 1e-11


def check_sharpness():
    for q in (2, 4):
        jmat = np.ones((q, q))/q
        ratios, slabs = [], []
        for j in (3, 8, 64, 2048, 2**22):
            def power(l):
                return jmat+(1-j**-2)**l*(np.eye(q)-jmat)
            k = j
            m = 2*j**3
            law3 = np.einsum("yx,xw,wy->wxy", power(k), power(m//2-2*k),
                             power(m//2+k))/np.trace(power(m))
            delta = log(np.trace(power(2*k))/np.trace(power(m)))
            ratios.append(cond_info(law3)/delta)
            law4 = np.einsum('yx,xw,wz,zy->xwyz', power(k), power(m//2-2*k),
                             power(k), power(m//2))/np.trace(power(m))
            slabs.append((cond_info(law4.reshape(1, q*q, q*q))-log(np.trace(power(m))))/delta)
        assert all(r <= 1+2e-11 for r in ratios)
        assert ratios[-1] > .99999 and ratios[0] < .8
        assert all(s <= 2+2e-11 for s in slabs) and slabs[-1] > 1.99998


def check_controls():
    # Extensively many informative pairs with uniformly bounded prediction.
    pair = np.array([[5, 3], [3, 5]], float)/16
    block = np.array([[1., 0.], [.25, 1.]])
    assert np.linalg.norm(block, 2) <= 1.25
    assert 2*log(2)-entropy(pair) > .03
    for n in (8, 32, 128):
        v = np.kron(np.eye(n//2), block)
        lam = np.linalg.eigvalsh(v @ v.T)
        for k in (2., 50., 1e5):
            assert np.mean(lam**2/(k+lam)) <= 1.25**4/k
    # One common hidden sign. The first column already forces a macroscopic mode.
    for n in (256, 4096, 10**7):
        k = log(n)
        low = 1 + (n-1)/16
        assert low**2/(k+low)/n > .04
        assert n/4 > 2*k*log(2)
    # If future signs can enter a coefficient, the information bound can fail.
    s = np.array(list(product((-1., 1.), repeat=4)))
    path_matrices = np.stack([np.diag(t[0]*t) for t in s])
    g = np.einsum("bij,bj->bi", path_matrices, s)
    close(g, np.broadcast_to(s[:, :1], s.shape))
    close(path_matrices @ path_matrices.transpose(0, 2, 1),
          np.broadcast_to(np.eye(4), path_matrices.shape))
    assert np.sum(np.mean(g[s[:, 0] == 1], axis=0)**2) > 2*log(2)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for init, length in product((False, True), (2, 4, 5)):
        check_law(init, length)
    count, slabs = check_circles()
    check_sharpness()
    check_controls()
    for init, distance in product((False, True), (2, 3)):
        finite_certificate(init, distance)
    print("Four coupled-spin geometries and 120 finite delay bounds passed.")
    print("Six exact sign laws and 24 clipping tests including conditional predictions passed.")
    print(f"{count} circular cut and {slabs} two-slab checks, sharpness and controls passed.")
