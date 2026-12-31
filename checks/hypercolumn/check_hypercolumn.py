"""Finite tests of bridge constants, parity projections and trace estimates.

Gaussian bridge identities and the covering arguments use exact rational
or combinatorial checks. Sphere quadrature is a consistency check only.
No test here certifies a Wilson continuum inequality.
"""

from fractions import Fraction as Fr
from itertools import product
from math import acosh, cosh, exp, expm1, log, sqrt, tanh

import numpy as np
from scipy.special import logsumexp


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def gaussian_bridge():
    cases = 0
    for r in (Fr(1, 7), Fr(1, 2), Fr(4, 5), Fr(99, 100)):
        c = (1-r**2)/(1+r**2)
        mixed = r/(1-r**2)
        score = mixed**2*c
        alpha = mixed*c
        assert alpha < Fr(1, 2) and alpha*(1+r*r) == r
        assert abs(exp(-acosh(1/(2*alpha))) - float(r)) < 1.e-13
        d = c
        for m in range(1, 21):
            # Conditional variances of the first and second interior
            # points given both endpoints, for a chain of m+2 steps.
            den = 1-r**(2*m+4)
            x = (1-r**2)*(1-r**(2*m+2))/den
            y = (1-r**4)*(1-r**(2*m))/den
            assert x == c*(1+score*y) == c/(1-score*d)
            assert y == d*(1+score*d*x/c) == d/(1-score*d)
            assert score + score**2*y == score*x/c
            assert d < x < 1-r*r
            d = x
            cases += 1
        # The stationary LSI constant equals one in the convention
        # Ent f^2 <= 2 C E |grad f|^2.
        score_open = mixed**2*(1-r*r)
        assert score_open == r*r/(1-r*r)
        for p in (Fr(3, 2), Fr(2), Fr(5)):
            q = 1+(p-1)/(r*r)
            assert 1+(q-1)*r*r == p
            # The exponential test obstructs a strictly larger exponent.
            assert 1+(q+Fr(1, 1000)-1)*r*r > p
    return cases


def periodic_projections():
    # Binary periodic chain used to test the projection algebra. Its
    # conditional single-spin mean is alpha times the neighbor sum.
    count = 0
    for m, coupling in product((4, 6, 8, 10), (.14, .46, .88)):
        spins = np.asarray(list(product((-1., 1.), repeat=m)))
        weight = np.exp(coupling * np.sum(spins*np.roll(spins, 1, axis=1), axis=1))
        weight /= weight.sum()
        alpha = .5*tanh(2*coupling)
        xi = acosh(1/(2*alpha))
        assert abs(exp(-xi)-tanh(coupling)) < 1.e-14
        side = 1 << (m//2)
        # Group rows by odd sites and columns by even sites. The squared
        # singular values are the spectrum of Q_even Q_odd Q_even there.
        odd = ((spins[:, 1::2]+1)/2 @ (1 << np.arange(m//2))).astype(int)
        even = ((spins[:, ::2]+1)/2 @ (1 << np.arange(m//2))).astype(int)
        table = np.zeros((side, side))
        table[odd, even] = weight
        normalized = table / np.sqrt(np.outer(table.sum(axis=1), table.sum(axis=0)))
        sv = np.linalg.svd(normalized, compute_uv=False)
        assert abs(sv[0]-1) < 1.e-13
        assert abs(sv[1]**2 - 4*alpha**2) < 1.e-12

        def project(x, labels):
            z = np.bincount(labels, weight*x) / np.bincount(labels, weight)
            return z[labels]

        def sweep(x):
            return project(project(project(x, odd), even), odd)

        def center(x):
            return x-weight@x

        np.testing.assert_allclose(project(spins[:, 0], odd),
                                   alpha*(spins[:, 1]+spins[:, -1]), atol=2.e-14)
        for width in (1, 2):
            f = center(spins[:, 0] if width == 1 else
                       spins[:, 0]*(.4+spins[:, 1]))
            for pos in range(width, m//2+1):
                dist = pos-width+1
                g = center(spins[:, pos] if width == 1 else
                           spins[:, pos]*(.6+spins[:, pos+1]))
                original = weight@(g*f)
                total = sqrt((weight@(g*g))*(weight@(f*f)))
                degree = (dist-1)//2
                x = f
                for _ in range(degree):
                    x = sweep(x)
                    assert abs(weight@(g*x)-original) < 1.e-12
                # Check a sharper intermediate bound before replacing
                # the Chebyshev denominator by a single exponential.
                assert abs(original)*cosh(2*degree*xi) <= total + 1.e-12
                count += 1
    return count


def sphere_kernel(dim, tau, nodes):
    # Meridian quadrature in the Cartesian coordinate. A fixed cutoff
    # controls the Gaussian tails at large dimension.
    x, w = nodes
    scale = min(15., sqrt(dim))
    x = x*scale
    log_mass = (np.log(w) + (dim-2)/2*np.log1p(-x*x/dim)
                - (1+x*x)**1.5/(6*sqrt(dim)))
    half = .5*(log_mass-logsumexp(log_mass))
    k = np.exp(tau*np.outer(x, x)+half[:, None]+half[None, :])
    eig, vectors = np.linalg.eigh(k)
    k /= eig[-1]
    # Restore the small positive end coordinates after diagonalization.
    v = np.abs(vectors[:, -1])
    for _ in range(5):
        v = k @ v
    v /= np.linalg.norm(v)
    assert np.min(v) > 0
    return x, k, v, eig[-2]/eig[-1]


def compact_rates():
    nodes = np.polynomial.legendre.leggauss(144)
    count = 0
    for tau in (.16, .31, .43):
        limiting = 2*tau/(1+sqrt(1-4*tau*tau))
        for dim in (14, 60, 500, 20000, 10**8):
            eps = 1/dim
            s = np.linspace(0., .999999, 1001)
            middle = .5*((2*s*s+eps)*(1-s*s)/np.sqrt(s*s+eps)
                         - s*s*np.sqrt(s*s+eps))
            worst = (1-eps)/(1-s*s)+middle-2*tau*s
            assert worst.min() >= 1-1.25*eps
            alpha = tau/(1-1.25*eps)
            assert 0 < alpha < .5
            rho = exp(-acosh(1/(2*alpha)))
            x, k, v, second = sphere_kernel(dim, tau, nodes)
            assert 0 < second <= rho + 1.e-12
            if dim == 10**8:
                assert abs(second-limiting) < 6.e-4
            prob = v*v
            p = k*v[None, :]/v[:, None]
            np.testing.assert_allclose(p.sum(axis=1), 1., atol=1.e-11)
            np.testing.assert_allclose(prob @ p, prob, atol=1.e-13)
            # A smooth exponential and a nonsymmetric nonlinear test.
            for f in (np.exp(.31*x), 1.4+np.sin(x)+.22*np.cos(2*x)):
                for a in (1.07, 1.5, 2.):
                    q = 1+(a-1)/(rho*rho)
                    left = logsumexp(np.log(prob)+q*np.log(p@f))/q
                    right = logsumexp(np.log(prob)+a*np.log(f))/a
                    assert left <= right + 1.e-11
            for h, steps in product((1, 3), (1, 3)):
                power = np.linalg.matrix_power(k, h)
                columns = power/np.outer(v, v)
                np.testing.assert_allclose(prob @ columns, 1., atol=2.e-11)
                contracted = np.linalg.matrix_power(p, steps) @ columns
                a = 1+rho**(2*steps)
                theta = 2*(a-1)/a
                left = np.sqrt(prob @ (contracted**2))
                middle = (prob @ (columns**a))**(1/a)
                right = (prob @ (columns**2))**(.5*theta)
                assert np.max(left/middle) <= 1+1.e-10
                assert np.max(middle/right) <= 1+1.e-10
                y = log(np.sum(power**2))
                y2 = log(np.sum(np.linalg.matrix_power(k, h+steps)**2))
                assert abs(y2-log(prob@(left**2))) < 1.e-11
                assert y2 <= theta*y+1.e-12
                count += 1
    return count


def overlap_geometry():
    # A transverse link is covered exactly when its longitudinal level
    # is covered. A longitudinal link needs both its endpoint levels.
    count = 0
    for length, periodic in product((128, 192, 250, 384), (True, False)):
        width = int(sqrt(length))
        vertices = set(range(length))
        edges = {(i, (i+1) % length) for i in range(length-int(not periodic))}
        shifts = range(length) if periodic else range((length+2)//3, length//2+1)
        vertex_counts = np.zeros(length, int)
        edge_counts = np.zeros(length, int)
        for j in shifts:
            if periodic:
                intervals = [set((offset+i) % length for i in range(length//2+width))
                             for offset in (j, j+length//2)]
            else:
                intervals = [set(range(j+width)), set(range(j, length))]
            a, b = intervals
            assert max(len(a), len(b)) <= 3*length//4 and a | b == vertices
            e1, e2 = ({(u, v) for u, v in edges if u in c and v in c} for c in intervals)
            assert e1 | e2 == edges
            assert len(a & b) == width*(1+periodic)
            assert len(e1 & e2) == (width-1)*(1+periodic)
            for x in a & b:
                vertex_counts[x] += 1
            for x, y in e1 & e2:
                edge_counts[x] += 1
            count += 1
        bound = 8*len(shifts)/sqrt(length)
        assert max(vertex_counts.max(), edge_counts.max()) <= bound
    return count


def conditional_entropy():
    # Arrays have axes A, B, C. The auxiliary measure keeps B|(A,C).
    def ent(mu, f):
        mass = np.sum(mu*f)
        return np.sum(mu*f*np.log(f))-mass*log(mass)

    def cost(mu, f):
        return sum(ent(x/x.sum(), y)*x.sum()
                   for view in (lambda a: a, lambda a: a.transpose(2, 1, 0))
                   for x, y in zip(view(mu), view(f)))

    rng = np.random.default_rng(8571)
    for _ in range(100):
        mu = rng.uniform(.05, 2., (4, 3, 5))
        mu /= mu.sum()
        f = rng.uniform(.1, 4., mu.shape)**2
        ac = mu.sum(axis=1)
        pair = np.outer(ac.sum(axis=1), ac.sum(axis=0))
        ratio = ac/pair
        eps = np.max(np.abs(np.log(ratio)))
        star = mu/ratio[:, None, :]
        np.testing.assert_allclose(star.sum(axis=1), pair, atol=1.e-14)
        assert ent(star, f) <= cost(star, f) + 1.e-13
        assert ent(mu, f) <= exp(2*eps)*cost(mu, f) + 1.e-13

    # The product-law step without a change-of-measure cost can fail.
    mu = np.array([[[.49, .01]], [[.01, .49]]])
    f = np.array([[[.12, .12]], [[2., 2.]]])
    assert ent(mu, f) > cost(mu, f)
    return 101


def pressure_rounding():
    # A product of Gaussian spectra with -log r = mass * mesh.
    # Test both rounding losses and the subtraction at the long period.
    count = 0
    for period, full, n, mass in product((8, 24), (80, 128, 800), (1, 3, 9), (.07, .65)):
        mesh = period/full
        block = mesh*n
        rho = exp(-mass*block)
        alpha = rho/(1+rho*rho)
        assert abs(2*alpha*cosh(mass*block)-1) < 1.e-14

        def y(j):
            return -period**3*log(-expm1(-mass*mesh*j))

        for t0, t in ((1.27, 1.27), (1.27, 2.931), (2.441, 6.76)):
            h0 = int(t0/(2*mesh))
            h = int(t/(2*mesh))
            steps = (h-h0)//n
            assert 2*steps*block >= t-t0-2*mesh-2*block-1.e-14
            y0 = y(2*h0)
            upper = 2*rho**(2*steps)/(1+rho**(2*steps))*y0
            assert y(2*h) <= upper+1.e-10
            excess = (y(2*h)-(2*h/full)*y(full))/period**3
            initial = (y0-(2*h0/full)*y(full))/period**3
            assert 0 <= excess <= (2*exp(-mass*(t-t0-2*mesh-2*block))
                                    *initial/(1-2*h0/full) + 1.e-13)
            count += 1
    return count


def symmetry_projection():
    # A slow cyclic charge and a faster neutral mode. Averaging kernels
    # before multiplying generally differs from averaging their squares.
    count = 0
    for order, slow in product((2, 3, 5, 9), (.75, .997, .999999)):
        shifts = [np.kron(np.roll(np.eye(order), j, axis=0), np.eye(2))
                  for j in range(order)]
        p0 = sum(shifts)/order
        charge = slow*np.eye(order) + (1-slow)/order
        t = np.kron(charge, np.array([[.7, .3], [.3, .7]]))
        t0 = t @ p0
        np.testing.assert_allclose(t0, p0 @ t, atol=1.e-14)
        assert abs(np.linalg.eigvalsh(t)[-2] - slow) < 1.e-13
        assert abs(np.linalg.eigvalsh(t0)[-2] - .4) < 1.e-13
        for j in (2, 3, 7, 18):
            k = np.linalg.matrix_power(t, j)
            k0 = np.linalg.matrix_power(t0, j)
            twisted = [k @ u for u in shifts]
            np.testing.assert_allclose(np.mean(twisted, axis=0), k0, atol=1.e-14)
            assert min(map(np.trace, twisted)) >= 0
            loss = log(np.trace(k)) - log(np.trace(k0))
            assert -1.e-13 <= loss <= log(order)+1.e-13
            assert np.max(np.mean(np.square(twisted), axis=0)-k0*k0) > 1.e-9
            count += 1
    return count


if __name__ == "__main__":
    print(f"Checked {gaussian_bridge()} exact Gaussian bridge recursions.")
    print(f"Checked {periodic_projections()} periodic projection and correlation cases.")
    print(f"Checked {compact_rates()} compact kernel column and log trace estimates.")
    print(f"Checked {overlap_geometry()} overlapping interval and cycle cuts.")
    print(f"Checked {conditional_entropy()} entropy cases including a failed shortcut.")
    print(f"Checked {pressure_rounding()} pressure comparisons with rounded lengths.")
    print(f"Checked {symmetry_projection()} finite symmetry projections and trace losses.")
