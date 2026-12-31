"""Finite matrix and normalization checks for notes/semisimple.tex.

These examples test identities used in the comparison. They do not
approximate the full Wilson spectrum or prove a limiting assertion.
"""

from itertools import combinations, product
from math import acosh, exp, expm1, log, pi, sin, sqrt

import numpy as np
from numpy.linalg import eigvalsh, norm
from scipy.linalg import expm
from scipy.special import roots_legendre


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def close(x, y, tol=2e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def basis(n):
    """An orthonormal real basis of su(n) in the Wilson trace metric."""
    units = np.eye(n*n).reshape(n, n, n, n)
    seq = []
    for i, j in combinations(range(n), 2):
        seq.append(sqrt(n/2)*(units[i, j]-units[j, i]))
        seq.append(1j*sqrt(n/2)*(units[i, j]+units[j, i]))
    for k in range(1, n):
        diag = [1]*k+[-k]+[0]*(n-k-1)
        seq.append(1j*sqrt(n/(k*(k+1)))*np.diag(diag))
    b = np.array(seq)
    close(b+b.conj().transpose(0, 2, 1), 0.)
    flat = b.reshape(n*n-1, -1)
    close((flat.conj()@flat.T)/n, np.eye(n*n-1))
    return b


def bracket(x, y):
    return x@y-y@x


def test_plaquette(rng):
    # Two-parameter matrix integral, including directions almost parallel
    # to the diagonal and a commuting pair at the boundary of the estimate.
    nodes, weights = roots_legendre(8)
    nodes, weights = (nodes+1)/2, weights/2
    count = 0
    for n in (2, 3, 4):
        b = basis(n)
        for scale, mix in product((.025, .125, .30), (0., 1e-7, .5, 1.)):
            x, y = np.einsum("ab,bij->aij", rng.normal(size=(2, len(b))), b)
            x *= scale/norm(x, 2)
            y *= scale/norm(y, 2)
            y = (1-mix)*x+mix*y
            comm = bracket(x, y)
            # Cancel the two commuting identities before multiplication.
            # Subtracting full unitaries loses precision near flat pairs.
            field = bracket(expm(x)-np.eye(n), expm(y)-np.eye(n))
            close(field, bracket(expm(x), expm(y)))
            plaquette = expm(x)@expm(y)@expm(-x)@expm(-y)
            close(norm(field)**2/(2*n), 1-np.trace(plaquette).real/n)
            product_x = [(expm(s*x), expm((1-s)*x)) for s in nodes]
            product_y = [(expm(t*y), expm((1-t)*y)) for t in nodes]
            samples = np.array([[xs@yt@comm@y1@x1 for yt, y1 in product_y]
                                for xs, x1 in product_x])
            close(norm(samples, axis=(-2, -1)), norm(comm))
            avg = np.einsum("i,j,ijab->ab", weights, weights, samples)
            close(avg, field)
            if mix == 0.:
                close(norm(field), 0.)
            else:
                close(norm(avg-field)/norm(comm), 0., 2e-7)
                ratio = norm(avg)**2/norm(comm)**2
                lower = 1-2*(norm(x, 2)+norm(y, 2))**2
                assert lower <= ratio <= 1+1e-12
                if mix >= .5:
                    assert ratio < 1-1e-9
            count += 1
    return count


def test_adjoint(rng):
    count = 0
    for n in (2, 3, 4):
        b = basis(n)
        d = len(b)

        def ad(x):
            return np.einsum("iab,jab->ij", b.conj(), bracket(x, b)).real/n

        for _ in range(14):
            coords = rng.normal(size=(3, d))
            triple = np.einsum("ab,bij->aij", coords, b)
            jac = np.array([ad(x) for x in triple])
            close(jac+jac.transpose(0, 2, 1), 0.)
            # The trace of ad(X)* ad(X) forces a nonzero singular value.
            close(norm(jac, axis=(-1, -2))**2, 2*n*n*(coords**2).sum(1))
            gram = sum(z.T@z for z in jac)
            vals = eigvalsh(gram)
            assert vals[0] > 1e-7
            t = rng.normal(size=d)
            t *= .2/norm(t)
            z = np.einsum("i,iab->ab", t, b)
            inertia = t@gram@t
            close(inertia, norm(bracket(z, triple))**2/n)
            g = expm(z)
            shift = g@triple@g.conj().T-triple
            close((expm(ad(z))-np.eye(d))@coords.T,
                  np.einsum("iab,jab->ij", b.conj(), shift).real/n)
            ratio = norm(shift)**2/(n*inertia)
            op = norm(z, 2)
            assert (sin(op)/op)**2-1e-12 <= ratio <= 1+1e-12
            # Integrating one more adjoint variable and scaling all
            # three remaining ones by V^(1/4) yields V^(d/2).
            volume = 60.
            scaled = sum(ad(volume**.25*x).T@ad(volume**.25*x)
                         for x in triple)
            close(.75*d*log(volume)-.5*sum(np.log(eigvalsh(scaled)/vals)),
                  .5*d*log(volume))
            count += 1
        # Commuting (diagonal) triples are singular. Adding an abelian
        # coordinate destroys the centerless coercivity estimate.
        diagonal = b[-(n-1):]
        singular = sum(ad(x).T@ad(x) for x in diagonal)
        assert np.count_nonzero(eigvalsh(singular) < 1e-10) == n-1
        close(ad(1j*np.eye(n)), 0.)
    return count


def test_cover():
    # Compare the rank-one heat coefficient in both normalizations.
    # This includes diagonal central quotients of products.
    count = 0
    for scales, volume in product(((2.,), (1.25, 2.4), (1., 2., 3.)), (27., 60.)):
        s = len(scales)
        d = 3*s
        heat = np.prod([(2/c)**3*3*volume**1.5/(128*sqrt(2*pi))
                        for c in scales])
        cover = np.prod([2*pi*pi*(2/c)**3 for c in scales])
        matrix = np.prod([8*pi**6/c**6 for c in scales])
        for quotient in (2**k for k in range(s+1)):
            z = 2**s//quotient
            vol = cover/quotient
            fixed_total = z**4*volume**(d/2)*matrix/((2*pi)**(1.5*d)*vol)
            close(heat, 3**s*fixed_total/z**3)
            for beta in (1.e20, 1.e60):
                eps = beta**(-1/3)
                close(heat*log(1/eps)**s,
                      fixed_total*log(beta)**s/z**3)
            count += 1
    return count


def test_time():
    # Independently factor the temporal lattice determinant by frequency.
    count = 0
    lengths = (3, 4, 5)
    for n in (3, 5, 13):
        for k in product(*(range(size) for size in lengths)):
            if not any(k):
                continue
            mu = 4*sum(sin(pi*j/size)**2 for j, size in zip(k, lengths))
            omega = acosh(1+mu/2)
            actual = sum(log(mu+4*sin(pi*r/n)**2) for r in range(n))
            close(actual, n*omega+2*log(-expm1(-n*omega)))
            count += 1
    # If the individual error is at most y^2, a uniform bound follows
    # from max_{x>=0} x^2 exp(-x/4) = 64 exp(-2).
    for y, n, sign in product((1e-5, .01, .23, .41), (3, 17, 300), (-1., 1.)):
        perturbed = y + sign*y*y
        diff = abs(exp(-n*perturbed)-exp(-n*y))
        assert diff <= 64*exp(-2-n*y/4)/n
        count += 1
    return count


if __name__ == "__main__":
    rng = np.random.default_rng(8951)
    print("Matrix plaquette comparisons:", test_plaquette(rng))
    print("Adjoint and Gaussian scale tests:", test_adjoint(rng))
    print("Center quotients and rank-one coefficients:", test_cover())
    print("Temporal determinants and perturbation bounds:", test_time())
