"""Small independent tests for the center-walk draft.

Finite tests do not simulate the weak-coupling limit of the Wilson kernel.
"""

from itertools import combinations, permutations, product
from math import pi, sqrt

import numpy as np
from scipy.integrate import quad

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def rates(n, dt):
    # Build a positive convolution generator with prescribed rates.
    labels = np.array(list(product(range(n), repeat=3)))
    angles = 2*pi * (labels @ labels.T) / n
    chi = np.exp(1j*angles)
    rng = np.random.default_rng(23 + n)
    a = rng.uniform(.03, .06, (n, n, n))
    a = .5*(a + a[np.ix_(*([-np.arange(n)]*3))])
    a[0,0,0] = 0
    en = (1-chi.real) @ a.ravel()
    coeff = -chi.conj().T @ en / n**3
    np.testing.assert_allclose(coeff[1:], a.ravel()[1:], atol=2e-14)
    np.testing.assert_allclose(coeff[0], -a.sum(), atol=2e-14)
    prob = (chi.conj().T @ np.exp(-dt*en)).reshape(a.shape)/n**3
    assert np.min(prob.real) > 0 and np.max(abs(prob.imag)) < 1e-14
    z = prob.real/prob[0,0,0].real
    z[0,0,0] = 0
    radius = z.sum()
    assert 0 < radius < 1
    assert radius**18/(18*(1-radius)*dt) < 1e-14
    if dt == .006:
        assert radius < .1
    if n == 6 and dt == .012:
        assert .12212 < radius < .12213
    out = np.zeros_like(z)
    term = z
    for j in range(1, 18):
        out += (-1)**(j+1)*term/j
        term = np.fft.ifftn(np.fft.fftn(term)*np.fft.fftn(z)).real
    np.testing.assert_allclose(out.ravel()[1:]/dt, a.ravel()[1:], atol=2e-12)

    # For unit axis shifts on a cube the exact eigenvalue ratios agree.
    count = np.minimum(labels, n-labels).sum(axis=1)
    nearest = (1-chi.real) @ (count == 1)
    exact = (np.sin(pi*labels/n)**2).sum(axis=1)/np.sin(pi/n)**2
    np.testing.assert_allclose(nearest/nearest[1], exact, atol=2e-14)


def binary():
    labels = np.array(list(product(range(2), repeat=3)))
    chi = (-1)**(labels @ labels.T)
    a = np.array([0, .31, .037, .0032])
    en = (1-chi) @ a[labels.sum(axis=1)]
    f, g, h = en[[1,3,7]]
    np.testing.assert_allclose([2*f-g, 3*f-3*g+h], [4*(a[2]+a[3]), 8*a[3]])
    # A positive time kernel can have a negative rate in the logarithm.
    z = np.array([.651, .174, .174, .001])
    pairs = labels[:4]
    w = (-1)**(pairs @ pairs.T)
    assert np.all(z > 0) and np.all(w @ z > 0)
    assert (w.T @ np.log(w @ z))[3] < 0


def weyl():
    rng = np.random.default_rng(517)
    modes = np.array(list(product(range(-1,2), repeat=3)))
    coeff = np.exp(-np.sum(modes*modes, axis=1))
    tested = 0
    for n in range(2,6):
        pairs = np.array(list(combinations(range(n),2)))
        perms = np.array(list(permutations(range(n))))

        def phi(x):
            return (x[pairs[:,0]]-x[pairs[:,1]]) @ modes.T

        def potential(x):
            return np.sum((1-np.cos(phi(x))) @ coeff)

        for _ in range(8):
            x, y, u, v = rng.normal(size=(4,n,3))*.2
            for value in (x,y,u,v):
                value -= value.mean(axis=0)
            lhs = (potential(x) + potential(y)
                   - np.mean([potential(x+y[p]) for p in perms]))
            right = 1-np.mean([np.cos(phi(y[p])) for p in perms], axis=0)
            rhs = np.sum(((1-np.cos(phi(x)))*right) @ coeff)
            np.testing.assert_allclose(lhs, rhs, atol=2e-13)
            assert lhs > 0
            assert abs(np.mean([np.sum(u*v[p]) for p in perms])) < 1e-14
            tested += 1
    print(f"Weyl overlap identities and strict signs: {tested}")


def cube(side):
    rng = np.random.default_rng(side)
    momenta = np.array(list(product(range(side), repeat=3))) * (2*pi/side)

    def total(q):
        w = np.sin((momenta + np.array(q)/side)/2)
        return 2*np.arcsinh(np.linalg.norm(w, axis=1)).sum()

    vac = total(np.zeros(3))
    for _ in range(16):
        q = rng.uniform(-pi, pi, 3)
        for k in range(1,4):
            d = np.array([1]*k + [0]*(3-k))
            for indices in combinations(range(3), k):
                assert total(q) + 2e-12 >= np.mean([total(q[i]*d) for i in indices])

    values = []
    for k in range(1,4):
        d = np.array([1]*k + [0]*(3-k))

        def integrand(s):
            return sqrt(k*side*(total(s*d)-vac))

        value = 2*quad(integrand, 0, pi, epsabs=2e-9, epsrel=2e-9)[0]
        values.append(value)
        # The analytic lower bound is a scalar sum over windings.
        for n in range(2,6):
            for p in range(1,n):
                weights = np.array([p/n-1]*p+[p/n]*(n-p))
                speed = sqrt(k*side*np.mean(weights*weights))
                cost = speed*sqrt(4*p*(n-p))*value/sqrt(k*side)
                assert abs(cost-2*p*(n-p)*value/n) < 1e-12
    x,y,z = values
    assert sqrt(2)*x < y < 2*x
    assert sqrt(x*x+y*y) < z < x+y
    print(f"Cube L={side}, approximate diagonal actions", np.round(values,8))


if __name__ == "__main__":
    for size in range(2,7):
        rates(size, .006)
        rates(size, .012)
    binary()
    print("Character transforms, convolution logarithms and sign control passed.")
    weyl()
    for size in (3,4,6,9):
        cube(size)
