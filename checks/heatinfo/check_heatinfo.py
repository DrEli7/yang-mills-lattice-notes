"""Analytic and spectral checks for the independent cut heat flows.

Two continuous four-link U(1) loops are reduced to their two phases.
This reduced example has no four-dimensional interaction. The script
does not test the large-distance input in the notes.
"""

from itertools import product
from math import exp, log

import numpy as np
from numpy.polynomial.legendre import leggauss


if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def close(x, y, tol=2e-10):
    assert abs(x - y) <= tol * (1 + abs(y)), (x, y, tol)


def loops():
    n = 32
    angles = np.arange(n) * (2*np.pi/n)
    x, y = angles[:, None], angles[None, :]
    # Positive semidefinite, strictly positive and with nonuniform marginals.
    root = 1 + .19*np.cos(x-y) + .06*np.cos(x)*np.cos(y)
    root += .07*(np.cos(x)+np.cos(y))
    root /= np.sqrt(np.mean(root**2))
    p = root**2
    mu = p.mean(axis=1)
    spec = np.linalg.eigvalsh(root/n)
    assert spec.min() > -1e-14 and min(mu) > .7
    expected = -log(sum(spec**4))
    freq = np.fft.fftfreq(n, 1/n)

    def flow(v, a, axis=0, derivative=0):
        # a=exp(-4t) since a mode on a loop touches four links.
        k = freq.reshape([n if i == axis else 1 for i in range(v.ndim)])
        factor = a**(k*k) * (1j*k)**derivative
        return np.fft.ifft(np.fft.fft(v, axis=axis)*factor, axis=axis).real

    def mutual(v):
        return np.mean(v*np.log(v/(v.mean(0)*v.mean(1)[:, None])))

    def entropy(v):
        m = np.sqrt(v)
        return -log(np.mean((m.T@m/n)**2))

    close(entropy(p), expected)
    c = (p@np.exp(1j*angles)/n)/mu
    # Two conjugate nontrivial characters on U(1).
    leading = np.mean(mu*abs(c-np.mean(mu*c))**2)
    for statistic in (entropy, mutual):
        close(statistic(flow(p, .001, 1))/.001**2, leading, 1e-6)

    def mixed(a, b):
        v = flow(flow(p, b, 1), a)
        vx, vy = flow(v, 1, 0, 1), flow(v, 1, 1, 1)
        vxy = flow(vx, 1, 1, 1)
        return 2*16*np.mean(v*((vxy-vx*vy/v)/v)**2)

    def geometric(b):
        v = flow(p, b, 1)
        score = flow(v, 1, 1, 1)/v
        f = np.sqrt(v[:, :, None]*v[:, None, :])
        c = f.mean(axis=0)
        norm = np.mean(c**2)
        mean = (f*score[:, :, None]).mean(0)/c
        var = (f*(score[:, :, None]-mean)**2).mean(0)/c
        rate = 4*np.mean(c*c*var)/norm
        fy = .5*f*score[:, :, None]
        ff = np.fft.fft(f, axis=0)
        df = np.fft.fft(fy, axis=0)

        def integrand(a):
            k = freq[:, None, None]
            q = a**(k*k)
            def out(z):
                return np.fft.ifft(z, axis=0).real
            w = out(q*ff)
            wx, wy = out(1j*k*q*ff), out(q*df)
            wxy = out(1j*k*q*df)
            return 8*16*np.mean(c*w*((wxy-wx*wy/w)/w)**2)/norm

        return rate, integrand

    def rule(order):
        z, weights = leggauss(order)
        return [(a, w/(8*a)) for a, w in zip((z+1)/2, weights)]

    joint, exact, direct = 0., 0., 0.
    for b, w in rule(15):
        direct += w*sum(c*mixed(a, b) for a, c in rule(14))
        rate, integrand = geometric(b)
        row = sum(c*integrand(a) for a, c in rule(18))
        close(row, rate, 3e-9)
        joint += w*row
        exact += w*rate
    close(joint, expected, 3e-9)
    close(exact, expected)
    close(direct, mutual(p))
    for t in (.003, .07, .4):
        h = 1e-5
        def value(s):
            return entropy(flow(p, exp(-4*s), 1))
        rate, _ = geometric(exp(-4*t))
        close((value(t-h)-value(t+h))/(2*h), rate, 4e-9)
    print(f"Circle model S2={expected:.11f}, double integral={joint:.11f}, I={direct:.11f}")


def graph():
    # Count every simple cycle of length four via common neighbours.
    for side in (5, 6, 7):
        vertices = list(product(range(side), repeat=3))
        neighbours = {}
        for v in vertices:
            neighbours[v] = {
                tuple((x + (i == j)*s) % side for i, x in enumerate(v))
                for s in (-1, 1) for j in range(3)
            }
        count = 0
        for x in vertices:
            for y in vertices:
                if x >= y:
                    continue
                m = len(neighbours[x] & neighbours[y])
                assert x not in neighbours[y] or m == 0
                count += m*(m-1)//2
        assert count == 6*side**3


def relative():
    rng = np.random.default_rng(631)
    for _ in range(60):
        k = rng.uniform(.6, 1.4, (9, 12))
        k /= k.sum(1)[:, None]
        delta = 4*np.max(np.mean((12*k-1)**2, axis=1))
        assert 0 < delta < 1
        mu = rng.dirichlet(np.ones(9))
        b = rng.normal(size=(9, 4))
        b -= mu@b
        out = mu@k
        estimate = (k.T@(mu[:, None]*b))/out[:, None]
        assert out@(estimate**2).sum(1) <= delta*(mu@(b**2).sum(1))
        f = rng.dirichlet(np.ones(9)*.6, size=5)
        w = rng.dirichlet(np.ones(5))
        def purity(p):
            h = np.sqrt(p)
            return w@((h@h.T)**2)@w
        assert -log(purity(f@k)) <= 2*delta*(-log(purity(f)))


if __name__ == "__main__":
    loops()
    graph()
    relative()
    print("Heat identities, loop leading term, periodic counts and relative contraction passed.")
