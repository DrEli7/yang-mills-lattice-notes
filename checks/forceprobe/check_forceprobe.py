"""Checks of the two-link force bound.

The probability tables, group quadratures and geometric checks are
finite examples. No large-distance Wilson estimate is inferred here.
"""

from itertools import permutations, product
from math import isclose, log

import numpy as np


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def step(point, axis, length):
    other = list(point)
    other[axis] = (point[axis] + 1) % length
    return tuple(other)


def plaquette(point, j, k, length):
    # Positive boundary orientations on the first two sides.
    return ((point, j), (step(point, j, length), k),
            (step(point, k, length), j), (point, k))


def shell(length, d):
    """Return a rooted tree, winding links, and (link, completed face)."""
    a = d - 1
    root = (0,) * a
    if d == 1:
        return ([((r,), 0) for r in range(length - 1)],
                [((length - 1,), 0)], [])

    def lift(link, height=0):
        x, j = link
        return x + (height,), j

    base, loops, previous = shell(length, a)
    tree = [lift(e) for e in base]
    winding = [lift(e) for e in loops] + [(root + (length - 1,), a)]
    local = [(lift(e), tuple(lift(s) for s in p)) for e, p in previous]
    for r in range(length - 1):
        for x in product(range(length), repeat=a):
            tree.append((x + (r,), a))
            for j in range(a):
                local.append(((x + (r+1,), j), plaquette(x + (r,), j, a, length)))
    for x, j in base:
        y = step(x, j, length)
        local.append(((y + (length-1,), a), plaquette(x + (length-1,), j, a, length)))
    return tree, winding, local


def su2(rng):
    x = rng.normal(size=4)
    a, b, c, d = x / np.linalg.norm(x)
    return np.array([[a+1j*b, c+1j*d], [-c+1j*d, a-1j*b]])


def geometry():
    rng = np.random.default_rng(123074)
    cases = 0
    for length in (4, 5, 7, 10):
        d = 3
        tree, winding, local = shell(length, d)
        v = length**d
        assert (len(tree), len(winding), len(local)) == (v-1, d, 2*v-2)
        root = (0,) * d
        connected = {root}
        for x, j in tree:
            assert x in connected and step(x, j, length) not in connected
            connected.add(step(x, j, length))
        assert len(connected) == v
        edges = {(x, j) for x in product(range(length), repeat=d) for j in range(d)}
        spins = {e: su2(rng) for e in sorted(edges)}
        known = set(tree)
        interiors = set()
        for j, seam in enumerate(winding):
            x = root
            for r in range(length):
                assert ((x, j) in known) == (r < length - 1)
                if 0 < r < length - 1:
                    interiors.add((x, j))
                if r == length - 1:
                    assert (x, j) == seam
                x = step(x, j, length)
            known.add(seam)
        assert len(interiors) == d*(length-2)
        for x, j in edges:
            for k in range(j+1, d):
                assert len(interiors.intersection(plaquette(x, j, k, length))) <= 1
        for e, face in local:
            assert len(set(face)) == 4 and set(face) - known == {e}
            assert e not in known
            known.add(e)
            values = [spins[f] if k < 2 else spins[f].conj().T for k, f in enumerate(face)]
            index = face.index(e)
            cyclic = values[index:] + values[:index]
            rest = np.linalg.multi_dot(cyclic[1:])
            prediction = rest.conj().T if index < 2 else rest
            direct = np.trace(np.linalg.multi_dot(values)).real
            predicted = np.trace(prediction.conj().T @ spins[e]).real
            assert abs(predicted - direct) < 1.e-12
            cases += 1
        assert known == edges
    return cases


def information(p):
    r = p.sum(axis=0)[None, :] * p.sum(axis=1)[:, None]
    return np.sum(p * np.log(p/r))


def pair(p):
    r = p.sum(axis=0)[None, :] * p.sum(axis=1)[:, None]
    ell = np.log(p)
    h = ell - ell.mean(axis=1)[:, None] - ell.mean(axis=0)[None, :] + ell.mean()
    j = np.sum((p-r) * np.log(p/r))
    assert abs(j - np.sum((p-r)*h)) < 1.e-12
    assert information(p) <= j + 1.e-12
    assert j <= np.sum((p+r)*h**2)/2 + 1.e-12
    delta = (ell[:, :, None, None] + ell[None, None, :, :]
             - ell[:, None, None, :] - ell.T[None, :, :, None])
    two = p[:, :, None, None] * p[None, None, :, :]
    assert abs(np.sum(two*delta) - 2*j) < 1.e-12
    assert abs(np.sum(two*delta*np.tanh(delta/2)) - 2*j) < 1.e-12
    assert j <= np.sum(two*delta**2)/4 + 1.e-12


def tables():
    rng = np.random.default_rng(9912)
    cases = 0
    for scale in (0., .7, 2.):
        data = np.exp(scale*rng.normal(size=(2, 3, 2, 2, 3)))
        data /= data.sum()
        total = information(data.reshape(12, 6))
        for x, y in product(permutations(range(3)), permutations(range(3, 5))):
            joint = data.transpose(x + y)
            block = np.zeros((3, 2))
            for i, j in product(range(3), range(2)):
                a = joint.sum(axis=tuple(range(i+1, 3)) + tuple(range(4+j, 5)))
                a = np.moveaxis(a, i, -2).reshape(-1, joint.shape[i], joint.shape[3+j])
                for sub in a:
                    weight = sub.sum()
                    cond = sub/weight
                    pair(cond)
                    block[i, j] += weight * information(cond)
                    cases += 1
            assert abs(total - block.sum()) < 1.e-12
            first_x = joint.sum(axis=(1, 2)).reshape(joint.shape[0], -1)
            first_y = joint.sum(axis=4).reshape(-1, joint.shape[3])
            assert abs(block[0].sum() - information(first_x)) < 1.e-12
            assert abs(block[:, 0].sum() - information(first_y)) < 1.e-12
    # The product of marginals in the quadratic bound cannot just be dropped.
    eps = 1.e-7
    p = np.array([[.5-eps, eps], [eps, .5-eps]])
    h = np.log(p) - log(.5-eps)
    pair(p)
    assert np.sum(p*h*h) < .001 < .6 < information(p)
    return cases


def mixed_scores():
    # A shared hidden angle. The two retained angles have no direct
    # interaction until a final perturbation introduces a shared term.
    a = np.arange(256)*(2*np.pi/256)
    cases = 0
    for beta, u, v in product((0., .4, 2.5, 8.), (.2, 1.2), (.3, -1.1)):
        def potential(s, t):
            return beta*(np.cos(s-a) + np.cos(t-a)) + .8*np.cos(2*a)

        def mixed(step_size, direct):
            def ell(s, t):
                return log(np.exp(potential(s, t)).mean()) + direct*np.cos(s-t)

            h = step_size
            return (ell(u+h, v+h) + ell(u-h, v-h)
                    - ell(u+h, v-h) - ell(u-h, v+h))/(4*h*h)

        weights = np.exp(potential(u, v))
        weights /= weights.sum()
        f, g = -beta*np.sin(u-a), -beta*np.sin(v-a)
        cov = weights @ (f*g) - (weights @ f)*(weights @ g)
        for direct in (0., .7):
            derivative = (4*mixed(.0008, direct) - mixed(.0016, direct))/3
            assert abs(derivative - cov - direct*np.cos(u-v)) < 1.e-8
            if direct and abs(np.cos(u-v)) > .3:
                assert abs(derivative - cov) > .2
            cases += 1
    return cases


def products():
    # Circle quadrature for independent non-identical single-link laws.
    count = 2048
    x = np.arange(count)*(2*np.pi/count)
    cases = 0
    for beta in (.25, 2., 10., 24.):
        b = 1 + beta
        spectrum = np.zeros(count, dtype=complex)
        spectrum[0] = 1.
        old = np.inf
        for k in range(1, 257):
            ratio = beta*(.75 + .25*np.cos(k))
            f = np.exp(ratio*np.cos(x-k*.13))
            f /= f.mean()
            shift = int(count/(2*np.pi*np.sqrt(b)))
            g = np.roll(f, shift)
            kl = np.mean(f * np.log(f/g))
            assert kl <= .5*beta*(shift*2*np.pi/count)**2 + 1.e-12
            assert np.minimum(f, g).mean() >= .5
            if k == 1:
                spectrum = np.fft.fft(f)/count
            else:
                spectrum *= np.fft.fft(f)/count
            if k & (k-1):
                continue
            h = (np.fft.ifft(spectrum)*count).real
            assert h.min() > -1.e-11 and abs(h.mean()-1) < 1.e-11
            l2 = np.mean((h-1)**2)
            assert abs(l2 - np.sum(np.abs(spectrum[1:])**2)) < 1.e-10
            assert l2 <= old + 1.e-12
            old = l2
            entropy = np.mean(h*np.log(np.maximum(h, 1.e-100)))
            assert -1.e-12 < entropy <= np.log1p(l2) + 1.e-11
            # Sample constants for this finite family only.
            assert l2 <= 5*np.sqrt(b/k)*np.exp(-.1*k/b) + 1.e-12
            cases += 1
    return cases


def face_copy():
    # Finite transfer examples for the two trace Holder steps. A direct
    # product of cyclic single-link convolution kernels allows one of the
    # crossing couplings to be halved, or a positive layer weight inserted.
    x = np.arange(4)*(np.pi/2)
    delta = 1-np.cos(x[:, None]-x[None, :])
    cases = 0
    for beta in (.5, 1.7, 6.):
        layer = np.diag(np.exp(-.5*beta*delta.ravel()))
        c = np.exp(-beta*delta)
        k = layer @ np.kron(c, c) @ layer
        modified = layer @ np.kron(np.sqrt(c), c) @ layer
        eig, vectors = np.linalg.eigh(k)
        assert eig.min() >= -1.e-12
        root = (vectors*np.sqrt(np.maximum(eig, 0))) @ vectors.T
        inserted = root @ np.diag(np.exp(.5*beta*delta.ravel())) @ root
        for a, m in product((modified, inserted), (4, 5, 7)):
            assert np.linalg.eigvalsh(a).min() >= -1.e-11
            z = np.trace(np.linalg.matrix_power(k, m))
            copies = np.trace(np.linalg.matrix_power(a, m))
            one = np.trace(a @ np.linalg.matrix_power(k, m-1))
            assert 1. - 1.e-12 <= one/z <= (copies/z)**(1/m) + 1.e-12
            cases += 1
    return cases


def single_probe():
    # One angular link, a two-coordinate observation, and a hidden spin.
    # Conditional laws of the link are translated von Mises densities.
    nodes, weights = np.polynomial.hermite_e.hermegauss(100)
    weights /= weights.sum()
    state = np.arange(24).reshape(1, 2, 3, 4)
    prior = np.exp(.2*np.sin(state))
    prior /= prior.sum()
    cases = 0
    for beta, sigma in product((.2, 1.5, 5., 14.), (.6, 1.1)):
        b = 1 + beta
        u = (sigma/np.sqrt(b))*nodes[:, None, None, None]
        phase = u - (1.5/np.sqrt(b))*np.cos(.41*state)
        theta = np.exp(beta*np.cos(phase))/np.i0(beta)
        force = -beta*np.sin(phase)
        joint = theta*prior
        p = joint.sum(axis=(1, 2, 3))
        posterior = joint/p[:, None, None, None]
        by_y = posterior.sum(axis=3)
        moment = (posterior*force).sum(axis=3)
        full = moment/by_y
        score = moment.sum(axis=(1, 2))
        diff = full-score[:, None, None]
        signal = np.sum(by_y*diff**2, axis=(1, 2))/b
        projected = np.sum(posterior*force**2, axis=(1, 2, 3))/b
        assert np.all(signal <= projected + 1.e-11)
        assert np.all(projected <= 2*np.log(np.exp(beta)/np.i0(beta)/p) + 1.e-11)
        # Both orders give the same sum of squared martingale increments.
        for k in (1, 2):
            prefix = moment.sum(axis=k, keepdims=True)/by_y.sum(axis=k, keepdims=True)
            terms = (prefix-score[:, None, None])**2 + (full-prefix)**2
            np.testing.assert_allclose(np.sum(by_y*terms, axis=(1, 2))/b, signal, atol=1.e-12)
        pair_law = weights[:, None]*by_y.reshape(len(nodes), -1)
        info = information(pair_law)
        assert 1.e-6 < info <= sigma**2/2 * (weights @ signal) + 1.e-10
        cases += 1
    return cases


def scaled_pair():
    # B -> infinity at d=1. The normalized mixed derivative lives
    # on a pair of intervals of length O(B^{-1/2}).
    x = np.linspace(-np.pi, np.pi, 768, endpoint=False)
    norms = []
    signals = []
    for b in (4., 16., 64., 256.):
        y = np.sqrt(b)*x
        inside = np.abs(y) < 2
        r = 1-y[inside]**2/4
        psi = np.zeros_like(y)
        deriv = np.zeros_like(y)
        psi[inside] = np.exp(1-1/r)
        deriv[inside] = -y[inside]*psi[inside]/(2*r**2)
        marginal = np.exp(-b*(1-np.cos(x)))
        p = np.outer(marginal, marginal)*np.exp(np.outer(psi, psi))
        p /= p.sum()
        # The central mass of this example allows direct log evaluation
        # on the support even when corner probabilities underflow.
        rprod = np.outer(p.sum(axis=1), p.sum(axis=0))
        support = (p > 1.e-265) & (rprod > 1.e-265)
        signals.append(np.sum(p[support]*np.log(p[support]/rprod[support])))
        norms.append([b**(2/q)*np.mean(np.abs(deriv)**q)**(4/q)
                      for q in (2, 3, 4)])
    assert min(signals) > .001
    assert isclose(signals[-1], signals[-2], rel_tol=.03)
    np.testing.assert_allclose(norms[-1], norms[0], rtol=.012)
    return len(norms)


if __name__ == "__main__":
    print("Completed plaquettes tested with SU(2) links:", geometry())
    print("Prefix tables and two independent draws:", tables())
    print("Mixed derivative probes with and without shared term:", mixed_scores())
    print("Independent circle products:", products())
    print("Trace inequalities for modified couplings:", face_copy())
    print("One-link Gaussian probes and martingales:", single_probe())
    print("Rescaled interacting circle pairs:", scaled_pair())
