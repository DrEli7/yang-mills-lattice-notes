"""Momentum decomposition and covariant shifts for finite examples."""

from itertools import product
from math import prod

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


def omega(k):
    return 2*np.arcsinh(np.linalg.norm(np.sin(k/2), axis=-1))


def det_tilt(lengths, n, r):
    shape = (n, *lengths)
    index = np.arange(prod(shape)).reshape(shape)
    graph = np.zeros((index.size, index.size))
    eye = np.eye(index.size)
    for a in range(4):
        perm = np.roll(index, -1, axis=a)
        if not a:
            perm[-1] = np.roll(index[0], tuple(-t for t in r), axis=(0, 1, 2))
        s = eye[perm.ravel()]
        graph += 2*eye - s - s.T
    eig = np.linalg.eigvalsh(graph)
    close(eig[0], 0)
    k = np.array(list(np.ndindex(*lengths)))[1:] * 2*np.pi/lengths
    z = n * omega(k)
    angles = k @ r
    rhs = 2*np.log(n)+np.log(2*(np.cosh(z)-np.cos(angles))).sum()
    close(np.log(eig[1:]).sum(), rhs)
    # Spatial rows include k=-k on even sides.
    d = 3
    modes = np.prod((1-np.exp(-z+1j*angles))**(-2*d))
    close(modes, np.exp(d*(z.sum() + 2*np.log(n) - rhs)))


def fourier_project():
    length = 7
    coords = np.arange(1, length)
    freq = omega(np.c_[2*np.pi*coords/length, np.zeros((length-1, 2))])
    deg = 2
    coeff = np.zeros(length)
    amplitudes = np.zeros(length, complex)
    # Two copies per k, with occupations 0 or 1 in each.
    for bits in product(range(2), repeat=deg*(length-1)):
        occ = np.reshape(bits, (-1, deg)).sum(axis=1)
        p = (occ @ coords) % length
        coeff[p] += np.exp(-2*occ@freq)
    for r in range(length):
        amplitudes[r] = np.prod((1+np.exp(-2*freq+2j*np.pi*r*coords/length))**deg)
    close(np.fft.fft(amplitudes)/length, coeff)


def multiply(a, b):
    """Hamilton product of unit quaternions, scalar coordinate first."""
    w = a[..., 0]*b[..., 0] - (a[..., 1:]*b[..., 1:]).sum(axis=-1)
    v = (a[..., :1]*b[..., 1:] + a[..., 1:]*b[..., :1]
         + np.cross(a[..., 1:], b[..., 1:]))
    return np.concatenate([w[..., None], v], axis=-1)


def inv(a):
    return a*np.array([1, -1, -1, -1])


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def shifts(rng):
    shape = (3, 4, 3)
    g = unit(rng.normal(size=(*shape, 4)))
    right = np.stack([np.roll(g, -1, axis=j) for j in range(3)], axis=-2)
    u = multiply(g[..., None, :], inv(right))
    # A parallel link factor need not commute with the parallel factors
    # in other directions. The same compensator fixes their product layer.
    y = unit(rng.normal(size=(3, 4)))
    x = multiply(multiply(g[..., None, :], y), inv(right))
    perturbation = unit(rng.normal(size=x.shape))
    for axis in range(3):
        a = u[..., axis, :]
        b = np.stack([np.roll(a, -1, axis=i) for i in range(3)], axis=-2)

        def translate(v):
            return multiply(multiply(a[..., None, :], np.roll(v, -1, axis=axis)), inv(b))

        close(translate(u), u)
        close(translate(x), x)
        r = multiply(multiply(a[..., None, :], np.roll(perturbation, -1, axis=axis)),
                     inv(a[..., None, :]))
        close(translate(multiply(perturbation, x)), multiply(r, x))


def oscillator():
    # Integrate a one-dimensional kernel against the first three
    # polynomial-times-Gaussian eigenfunctions after completing the square.
    nodes, weights = np.polynomial.hermite.hermgauss(18)
    for mu in [0.2, 1.0, 2.1, 8.3]:
        alpha = np.arccosh(1+mu/2)
        x = np.linspace(-2, 2, 13)[:, None]
        xp = np.exp(-alpha)*x + np.sqrt(2*np.exp(-alpha))*nodes[None, :]
        for j, poly in enumerate([np.ones_like, lambda t: t,
                                  lambda t: t*t - 1/(2*np.sinh(alpha))]):
            ratio = (poly(xp) @ weights)/np.sqrt(np.pi)
            close(ratio, np.exp(-j*alpha)*poly(x).ravel())


if __name__ == "__main__":
    for n in [3, 4, 5]:
        for r in [(0, 0, 0), (1, 2, -1), (2, 0, 1)]:
            det_tilt((3, 4, 3), n, r)
    fourier_project()
    rng = np.random.default_rng(4719)
    q, r = rng.normal(size=(2, 4096, 3))*5
    assert np.all(omega(q+r) <= omega(q) + omega(r) + 1e-13)
    shifts(rng)
    oscillator()
    print("9 tilted determinants, discrete Fourier counts, 4096 chord bounds,")
    print("SU(2) compensating transformations and 12 oscillator tests passed.")
