"""Finite checks of path geometry and observations with erased links.

Includes noncommuting Wilson plaquettes, finite transfer examples,
and Gaussian quadratures. No continuum bound is tested.
"""

from fractions import Fraction
from itertools import combinations, product
from math import comb, exp, log

import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def shift(x, j, periods, sign=1):
    y = list(x)
    y[j] = (x[j]+sign) % periods[j]
    return tuple(y)


def face(x, i, j):
    return x, min(i, j), max(i, j)


def boundary(f, periods):
    x, i, j = f
    return ((x, i), (shift(x, i, periods), j), (shift(x, j, periods), i), (x, j))


def su2(rng, scale):
    coeff = rng.normal(size=4)*scale
    coeff[0] += 1
    a, b, c, d = coeff/np.linalg.norm(coeff)
    return np.array([[a+1j*b, c+1j*d], [-c+1j*d, a-1j*b]])


def cost(a, b):
    return np.linalg.norm(a-b)**2/4  # half the normalized squared norm for SU(2)


def unit(a):
    return a * (np.sqrt(2)/np.linalg.norm(a))


def star(periods, x, i, rng, scale):
    """Actual four-dimensional paths, including faces crossing seams."""
    links = {}

    def get(y, j):
        if (y, j) not in links:
            links[y, j] = su2(rng, scale)
        return links[y, j]

    def v(f):
        a, b, c, d = (get(y, j) for y, j in boundary(f, periods))
        return cost(a @ b, d @ c)

    def offset(y, j, sign):
        return y if sign == 1 else shift(y, j, periods, -1)

    edge = get(x, i)
    incident = set()
    transverse = [(j, s) for j in range(4) if j != i for s in (-1, 1)]
    paths = {}
    for j, sign in transverse:
        y = offset(x, j, sign)
        f = face(y, i, j)
        incident.add(f)
        a, b, c, d = (get(z, direction) for z, direction in boundary(f, periods))
        index = boundary(f, periods).index((x, i))
        # Reconstruct that link so the two boundary products agree.
        pred = (d @ c @ b.conj().T, a.conj().T @ d @ c,
                d.conj().T @ a @ b, a @ b @ c.conj().T)[index]
        assert abs(cost(edge, pred)-v(f)) < 1.e-12
        paths[j, sign] = pred
    assert len(incident) == 6
    external = set()
    lower = 0.
    for (j, sign), (k, direction) in product(transverse[:4], transverse[4:]):
        start = offset(offset(x, j, sign), k, direction)
        cube = set()
        for a, b, c in ((i, j, k), (i, k, j), (j, k, i)):
            cube.update((face(start, a, b), face(shift(start, c, periods), a, b)))
        outer = cube - incident
        assert len(outer) == 4 and external.isdisjoint(outer)
        assert all((x, i) not in boundary(f, periods) for f in outer)
        discrepancy = cost(paths[j, sign], paths[k, direction])
        lower += discrepancy/4
        assert discrepancy <= 4*sum(v(f) for f in outer) + 1.e-11
        external.update(outer)
    assert len(external | incident) == 38
    staples = np.stack(list(paths.values()))
    spatial = unit(staples[:4].sum(axis=0))
    optimum = unit(staples.sum(axis=0))

    def energy(u):
        return sum(cost(u, g) for g in staples)

    gamma = energy(spatial)-energy(optimum)
    a = energy(optimum) + lower
    assert a <= sum(v(f) for f in incident | external) + 1.e-11
    assert gamma >= -1.e-11
    assert gamma <= 17*a/18 + 1.e-11


def geometry():
    rng = np.random.default_rng(12027)
    cases = 0
    for length, n, axis, scale in product((4, 5, 8), (6, 10), range(3), (.0001, .1, 5.)):
        periods = (length,)*3 + (n,)
        for x in ((0,)*4, tuple(h-1 for h in periods)):
            star(periods, x, axis, rng, scale)
            cases += 1

    # All straight coarse segments, not just the three axes through zero.
    for length, step in ((4, 4), (8, 4), (12, 6), (15, 5)):
        periods = (length,)*3
        interior = set()
        for x in product(range(0, length, step), repeat=3):
            for j in range(3):
                y = x
                for u in range(step):
                    if 0 < u < step-1:
                        interior.add((y, j))
                    y = shift(y, j, periods)
        assert len(interior) == 3*(length//step)**3*(step-2)
        for x in product(range(length), repeat=3):
            for i, j in combinations(range(3), 2):
                assert len(interior.intersection(boundary(face(x, i, j), periods))) <= 1
        cases += 1
    return cases


def cyclic_stars():
    rng = np.random.default_rng(62017)
    cases = 0
    # The optimization is over the finite group, even with a nonspherical
    # image in the real vector space of matrices.
    for m, modes in ((4, (1,)), (5, (1, 2)), (8, (1, 2, 3)), (13, (1, 4, 6))):
        angles = 2*np.pi*np.outer(np.arange(m), modes)/m
        coords = np.exp(1j*angles)/np.sqrt(len(modes))
        energy = (1 - (coords @ coords.conj().T).real).clip(min=0)
        for _ in range(250):
            paths = rng.integers(m, size=6)
            s = energy[:, paths[:4]].sum(axis=1)
            t = energy[:, paths[4:]].sum(axis=1)
            e = s+t
            a, x = np.argmin(s), np.argmin(e)
            o = energy[np.ix_(paths[:4], paths[4:])].sum()/4
            gap = e[a] - e[x]
            assert e[x]+o-gap >= 3*s[x]/8 - 1.e-12
            assert gap <= 17*(e[x]+o)/18 + 1.e-12
            # At large B the small replacement ball is a single point.
            beta = 500.
            log_chi = beta*e[a] + logsumexp(-beta*e)
            assert log_chi <= log(m) + (17/18)*beta*(e[x]+o) + 1.e-10
            cases += 1
    # Four spatial staples average to zero. Taking a=1 and both time
    # staples -1 attains equality of the regret with the minimum energy.
    # The exterior term is necessary for the strict factor in this proof.
    assert 8-4 == 4 and 8-4 > (17/18)*4 and 8-4 <= (17/18)*(4+2)
    return cases


def mixed_faces():
    # Layer and crossing choices can differ. Check the noncommutative
    # Schatten step with positive matrices and the orientation bookkeeping.
    rng = np.random.default_rng(123848)
    cases = 0
    for size in (3, 5, 8):
        for length in (4, 5, 7):
            r = rng.normal(size=(length, size, size))
            steps = r @ r.transpose(0, 2, 1) + np.eye(size)
            layers = np.array([np.diag(np.exp(v)) for v in rng.normal(size=(length, size))])
            prod_matrix = np.eye(size)
            upper = 0.
            for j in range(length):
                left, h = layers[j], layers[(j+1) % length]
                prod_matrix = prod_matrix @ left @ steps[j] @ h
                for u in (left, h):
                    upper += log(np.trace(np.linalg.matrix_power(u @ steps[j] @ u, length)))/(2*length)
            assert abs(np.trace(prod_matrix)) <= exp(upper)*(1+1.e-11)
            cases += 1
    dimensions = (3, 4, 3, 4)
    orientations = list(combinations(range(4), 2))
    initial = rng.random((*dimensions, 6)) < .04
    blocks = [initial]
    for axis, length in enumerate(dimensions):
        next_blocks = []
        for block in blocks:
            for j, offset in product(range(length), (0, 1)):
                copies = []
                for orient, axes in enumerate(orientations):
                    index = j if axis in axes else (j+offset) % length
                    copies.append(np.take(block[..., orient], index, axis=0))
                next_blocks.append(np.stack(copies, axis=-1))
        blocks = next_blocks
        # Each remaining site represents the product of the copied lengths.
        count = sum(b.sum() for b in blocks)*np.prod(dimensions[:axis+1])
        assert count == initial.sum()*len(blocks)
    assert sum(np.any(b) for b in blocks)*np.prod(dimensions) <= initial.sum()*len(blocks)
    return cases + 1


def kl(q, p):
    return np.sum(q * np.log(q/p))


def renyi(q, p, a):
    return log(np.sum(q*(q/p)**a))/a


def info(j):
    return kl(j, np.outer(j.sum(axis=1), j.sum(axis=0)))


def transitions(binary, mask, color):
    d = binary.shape[1]
    active = set(mask).intersection(color)
    kernel = np.ones((len(binary), len(binary)))
    for i in range(d):
        if i in active:
            field = .4*(binary[:, (i+1) % d] + binary[:, (i-1) % d])
            kernel *= np.exp(field[:, None] * binary[None, :, i])/(2*np.cosh(field[:, None]))
        else:
            kernel *= binary[:, None, i] == binary[None, :, i]
    np.testing.assert_allclose(kernel.sum(axis=1), 1., atol=1.e-13)
    return kernel


def mask_kernels():
    # Independent heat-bath type replacements in one color. In particular
    # a good mask gives rows independent of every erased input coordinate.
    binary = np.array(list(product((-1, 1), repeat=4)))
    masks = [set(s) for k in range(5) for s in combinations(range(4), k)]
    colors = ({0, 2}, {1, 3})
    edge_energy = (binary*np.roll(binary, 1, axis=1)).sum(axis=1)
    p = np.exp(.6*edge_energy[:, None] + np.outer(binary.sum(axis=1), [-.2, .4]))
    p /= p.sum()
    operations = [[transitions(binary, s, color) for color in colors] for s in masks]
    cases = 0
    for s, kernels in zip(masks, operations):
        if not any((j+1) % 4 in s for j in s):
            retained = sorted(set(range(4))-s)
            t = kernels[0] @ kernels[1]
            for x in range(len(binary)):
                match = np.all(binary[:, retained] == binary[x, retained], axis=1)
                assert abs(t[match]-t[x]).max() < 1.e-14
        cases += 1
    for prob in (.0001, .01, .1, .25):
        weights = np.array([prob**len(s)*(1-prob)**(4-len(s)) for s in masks])
        first, second = np.einsum('s,scij->cij', weights, np.array(operations))
        full = sum(w*(kernels[0] @ kernels[1]) for w, kernels in zip(weights, operations))
        np.testing.assert_allclose(first @ second, full, atol=1.e-13)
        q = first.T @ p
        out = second.T @ q
        for a, b in product((.1, .5, 1., 2.), (.35, 1.)):
            delta = a*b/(1+a+b)
            assert (renyi(out, p, delta) <= (1+b)/b*renyi(q, p, a)
                    + renyi(second.T @ p, p, b) + 2.e-12)
            cases += 1
        # The second moment with hidden marks has quadratic cost, unlike
        # the joint law where the erasure positions have been retained.
        none = np.zeros_like(p)
        for s, (kernel, _) in zip(masks, operations):
            if len(s) == 1 and s.issubset(colors[0]):
                none += (kernel.T @ p - p)**2/p
        diff = np.sum((q-p)**2/p)
        assert diff >= prob**2 * none.sum() - 2.e-12
        assert diff <= 100*prob**2

    # Exact marked counts. Expand the hypergeometric intersection.
    for b in range(1, 18):
        for marked in range(b+1):
            for c in (2, 4):
                moment = sum(Fraction(comb(marked, h)*comb(b-marked, marked-h)*c**h, comb(b, marked))
                             for h in range(marked+1))
                assert moment <= (1+Fraction((c-1)*marked, b))**marked
                cases += 1
    return cases


def transfer():
    rng = np.random.default_rng(617)
    cases = 0
    for dimension, n in product((3, 6, 8), (6, 8, 14)):
        raw = rng.random((dimension, dimension)) + np.eye(dimension)*3
        k = raw @ raw.T
        k /= np.linalg.eigvalsh(k)[-1]

        def power(j):
            return np.linalg.matrix_power(k, j)

        def trace(j):
            return log(np.trace(power(j)))

        m = n//2
        norm = np.trace(power(n))
        f = power(m)/np.sqrt(norm)
        joint = f*f
        triple = k[:, :, None]*power(m-1)[None, :, :]*power(m)[:, None, :]/norm
        np.testing.assert_allclose(triple.sum(axis=1), joint, atol=1.e-13)
        other = triple.sum(axis=0)
        gx = joint/joint.sum(axis=1)[:, None]
        gp = other/other.sum(axis=1)[:, None]
        risk = ((np.sqrt(gx)[:, None, :]-np.sqrt(gp)[None, :, :])**2).sum(axis=2)
        gap = trace(n-2)-trace(n)
        assert 0. <= gap <= 2*(trace(m)-trace(n))/(n-m) + 1.e-12
        assert np.sum(risk*triple.sum(axis=2)) <= 2*gap + 1.e-12
        marginal = joint.sum(axis=1)
        ratio = joint/np.outer(marginal, marginal)
        assert np.sum(joint*np.sqrt(ratio)) <= np.trace(f)+1.e-12
        assert trace(n) <= info(joint) + 1.e-12
        assert info(joint) <= 2*trace(m)-trace(n) + 1.e-12
        for frac in (0., .03, .5, 1.):
            t = (1-frac)*np.eye(dimension) + frac*np.ones_like(joint)/dimension
            q = t.T @ joint
            assert trace(n) <= kl(q, joint) + info(q) + 1.e-12
            assert info(q) <= info(joint) + 1.e-12
            assert info(joint)-info(t.T @ joint @ t) <= 2*(info(joint)-info(q))+1.e-12
            post = q/q.sum(axis=1)[:, None]
            h2 = ((np.sqrt(gx)[:, None, :]-np.sqrt(post)[None, :, :])**2).sum(axis=2)
            approx = ((np.sqrt(gx)[:, None, :]-np.sqrt(gx)[None, :, :])**2).sum(axis=2)
            assert np.sum(h2*(marginal[:, None]*t)) <= 4*np.sum(approx*(marginal[:, None]*t))+1.e-12
            cases += 1
    return cases


def operator_projection(x):
    u, s, vh = np.linalg.svd(x)
    return (u * np.minimum(1., s)) @ vh


def route_product(a):
    return a[0] @ a[1] @ a[2].conj().T


def bridge():
    rng = np.random.default_rng(1425)
    cases = 0
    for s, beta, j in product((1/3, .4, .5, .63, 2/3), (.5, 1., 8., 256.), range(1, 5)):
        tau = s*(1-s)
        sigma = np.sqrt(2*tau/beta)
        direct, direct1 = (su2(rng, 1.) for _ in range(2))
        target = (1-s)*direct+s*direct1
        score = 0.
        predictor = np.zeros_like(direct)
        for _ in range(j):
            path = [su2(rng, 1.) for _ in range(3)]
            path1 = [su2(rng, 1.) for _ in range(3)]
            score += beta*(cost(direct, route_product(path))+cost(direct1, route_product(path1)))
            output = []
            for x, y in zip(path, path1):
                normal = rng.normal(size=x.shape)+1j*rng.normal(size=x.shape)
                mean = (1-s)*x+s*y
                p = operator_projection(mean+sigma*normal)
                assert np.linalg.norm(p-mean) <= sigma*np.linalg.norm(normal) + 1.e-11
                lhs = ((1-s)*np.linalg.norm(p-x)+s*np.linalg.norm(p-y))**2
                cost_link = beta*cost(x, y)+.5*np.linalg.norm(normal)**2
                assert lhs <= 2*sigma**2*cost_link + 1.e-11
                score += cost_link
                output.append(p)
            predictor += route_product(output)/j
        coeff = (2/tau+2)/j
        assert coeff <= 11/j + 1.e-12
        assert np.linalg.norm(target-predictor)**2/sigma**2 <= coeff*score + 1.e-11
        cases += 1
    # Endpoints for the strict moment constraints, not admissible powers.
    for coeff, alpha, exponent in ((11, Fraction(8, 11), Fraction(8, 19)),
                                    (10, Fraction(4, 5), Fraction(4, 9))):
        assert alpha*coeff/8 == 1
        assert alpha/(1+alpha) == exponent
    return cases


def gaussian_sign():
    # The scalar sum, divided by sqrt(k), is sufficient for the sign.
    # Evaluate the two quadratures under different measures.
    old = 0.
    for k in (1, 4, 12, 32):
        def normal(x):
            return np.exp(-x*x/2)/np.sqrt(2*np.pi)

        def entropy(x):
            return normal(x)*(log(2)-np.logaddexp(0, -2*(k+np.sqrt(k)*x)))

        def signal(x):
            return normal(x)*k/(np.cosh(k+np.sqrt(k)*x)**2)

        def equivalent(x):
            return normal(x)*k*exp(-k/2)/np.cosh(np.sqrt(k)*x)

        value = quad(entropy, -13, 13, epsabs=1.e-13)[0]
        fisher = quad(signal, -13, 13, epsabs=1.e-13)[0]
        same = quad(equivalent, -13, 13, epsabs=1.e-13)[0]
        assert abs(fisher-same) < 1.e-11
        assert 0 <= fisher <= k*exp(-k/2)
        assert old < value < log(2)
        old = value
    assert fisher < .00001 and value > .69
    return 4


if __name__ == "__main__":
    print("Four-dimensional stars and straight path families:", geometry())
    print("Finite group energy and likelihood comparisons:", cyclic_stars())
    print("Mixed-face trace and copying examples:", mixed_faces())
    print("Erasure kernels and exact mask counts:", mask_kernels())
    print("Transfer, affinity and prediction examples:", transfer())
    print("Gaussian bridge predictors:", bridge())
    print("Gaussian mixture information and score:", gaussian_sign())
