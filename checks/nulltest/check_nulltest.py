"""Checks of boost geometry and the canonical scalar edge law.

No field-theoretic existence, dynamics or pressure claim is tested here.
"""

from math import pi

import numpy as np


if not __debug__:
    raise RuntimeError("Run without -O.")


def quad(n, a, b):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return a + (b - a) * (nodes + 1.) / 2, weights * ((b - a) / 2)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=3.e-10, atol=5.e-13)


def geometry():
    rng = np.random.default_rng(4101)
    for u in np.geomspace(.001, .25, 24):
        v = np.sqrt(1-u*u)
        for speed in (0., .2, .97, 1.):
            e = rng.uniform(.5, 1., size=50) * u
            c = rng.random(size=50)
            radius = speed * e
            ep = (e + v * radius * c) / u
            pp = (v * e + radius * c) / u
            tr = radius * np.sqrt(1 - c*c)
            rp = np.hypot(pp, tr)
            close((ep + rp) * (ep - rp), e*e-radius*radius)
            assert min(ep) >= 0.5 and max(ep) <= 2.
            assert min(rp) > .25 and max(ep-rp) <= 2*u*u
            assert np.max(np.arctan2(tr, pp)) <= 3*u
        for r in (.125, .25, 1., 3.):
            z = u*u * rng.random(80)
            c = 1 - u*u * rng.random(80)
            red = (r + z - v*r*c) / u
            assert min(red) > 0. and max(red) <= 7*u
        # Normalized area fraction for cos(angle) >= 1-u^2.
        close((1 - (1-u*u))/2, u*u/2)


def hemisphere():
    # Real harmonics up to order two in a nonorthonormal basis.
    # The azimuthal quadrature resolves all products; after azimuthal
    # averaging the remaining polynomials in the latitude have degree <= 4.
    def gram(low):
        z, w = quad(6, low, 1.)
        phase = np.linspace(0., 2*pi, 15, endpoint=False)
        az, zz = np.meshgrid(phase, z)
        x = (np.sqrt(1.-zz*zz) * np.cos(az)).ravel()
        y = (np.sqrt(1.-zz*zz) * np.sin(az)).ravel()
        z = zz.ravel()
        h = np.array([1.+0.*z, x, y, z, x*y, y*z, z*x, x*x-y*y, 3*z*z-1])
        return (h * (np.repeat(w, len(phase)) / (2*len(phase)))) @ h.T

    full = gram(-1.)
    half = gram(0.)
    close(full[1:4, 1:4], np.eye(3) / 3)
    close(full[1:4, 4:], 0.)
    # Compare the positive generalized eigenvalues and test the strict
    # constant loss on a hemisphere rather than assuming an even weight.
    inv = np.linalg.inv(np.linalg.cholesky(full))
    eig = np.linalg.eigvalsh(inv @ half @ inv.T)
    assert min(eig) > 1.e-4 and min(eig) < .25
    close(eig + eig[::-1], 1.)


def free_scalar():
    # Transform da db dw to dE dy dr at fixed E and r. Direct evaluation
    # keeps the angular factor (1+w) and its Jacobian r/(ab).
    for e in (.5, 1., 3.1, 8.):
        for r in (.1*e, .73*e, .98*e):
            y, weight = quad(12, -r, r)
            a = (e + y)/2
            b = (e - y)/2
            cosine = (r*r-a*a-b*b)/(2*a*b)
            assert max(abs(cosine)) < 1.
            kernel = .5 * a**3 * b**3 * (1+cosine) * r / (a*b) / (96*pi**4)
            close(weight @ kernel, r**4 * (5*e**2 - r**2) / (5760*pi**4))

    # Use the exact quadrature for a polynomial times exp(-z).
    nodes, w = np.polynomial.laguerre.laggauss(16)
    for t in (.3, 1., 5., 32.):
        g = 0.
        for en, we in zip(nodes/t, w/t):
            p, weight = quad(8, 0., en)
            g += we * (weight @ (p**4 * (5*en**2-p**2))) / (5760*pi**4)
        close(t**8 * g, 3/(4*pi**4))
        p, weight = quad(64, .3, 1.7)
        chi = np.exp(-.15 / ((p-.3)*(1.7-p)))
        y = p[:, None] + nodes[None, :] / t
        exact = 4*p**6/t + 10*p**5/t**2 + 10*p**4/t**3
        close((chi*weight) @ ((p[:, None]**4 * (5*y**2 - p[:, None]**2)) @ w) / t,
              (chi*weight) @ exact)


def positive_kernel():
    for b in (2., 3., 10., 1000.):
        for z in (0., 1.e-8, .05, 1., 5.):
            j = (b-1.) if z == 0. else -np.expm1(-(b-1.)*z) / z
            ratio = j * (z + 1/b)
            assert .4 <= ratio <= 1.5


if __name__ == "__main__":
    geometry()
    hemisphere()
    free_scalar()
    positive_kernel()
    print("Boost caps, hemisphere Gram comparison, two-particle and Laplace formulas passed.")
