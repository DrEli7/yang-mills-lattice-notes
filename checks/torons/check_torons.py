"""Finite checks behind the fixed-torus counting formula. Requires NumPy."""

import itertools
import math

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def close(x, y, tol=2e-10):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def factor_check():
    # For su(2), choose the longest of four 3-vectors as the first column.
    # r = its length, t in [-1,1]^3 are the other parallel lengths / r.
    # Two independent triples of transverse Gaussian variables have Gram
    # matrix (1+|t|^2)I - t t^T. This gives a separate radial log check.
    rng = np.random.default_rng(365042)
    for _ in range(16):
        t = rng.uniform(-1, 1, 3)
        cross = np.zeros((6, 3))
        for row, (i, j) in enumerate(itertools.combinations(range(4), 2)):
            v = np.r_[1, t]
            if i:
                cross[row, i-1] -= v[j]
            cross[row, j-1] += v[i]
        mat = cross.T @ cross
        close(np.linalg.det(mat), (1 + t @ t)**2)
    grid, weights = np.polynomial.legendre.leggauss(28)
    s = grid**2
    f = (1 + s[:, None, None] + s[None, :, None] + s[None, None, :])**(-2)
    integral = np.einsum("i,j,k,ijk", weights, weights, weights, f)
    close(integral, math.pi**2/4)
    c = 2
    radial = 4 * 4*math.pi * (2*math.pi/c**2)**3 * integral
    sphere = (4*math.pi * 2*math.pi**2/2) * (2*math.pi/c**2)**3
    close(radial, sphere)
    factor = (radial / 4) * 2**4 / (2*math.pi**2 * (2*math.pi)**4.5)
    close(factor, 1/(16*math.sqrt(2*math.pi)))
    print(f"SU(2) coefficient from longest-column integral: {factor:.12g}")


def lap_spectrum(periods, twists):
    out = np.array([0.0])
    for length, angle in zip(periods, twists, strict=True):
        mu = 4*np.sin((2*np.pi*np.arange(length)+angle)/(2*length))**2
        out = (out[:, None] + mu[None, :]).ravel()
    return out


def complex_check(periods, twists):
    ns = math.prod(periods)
    dim = len(periods)
    ind = np.arange(ns).reshape(periods)
    eye = np.eye(ns)
    ops = []
    for i, angle in enumerate(twists):
        shift = eye[np.roll(ind, -1, axis=i).ravel()].copy()
        if angle:
            assert angle == np.pi
            shift[np.take(ind, periods[i]-1, axis=i).ravel()] *= -1
        ops.append(shift - eye)
    grad = np.vstack(ops)
    pairs = list(itertools.combinations(range(dim), 2))
    curl = np.zeros((len(pairs)*ns, dim*ns))
    for k, (i, j) in enumerate(pairs):
        curl[k*ns:(k+1)*ns, j*ns:(j+1)*ns] = ops[i]
        curl[k*ns:(k+1)*ns, i*ns:(i+1)*ns] = -ops[j]
    close(curl @ grad, 0)
    eig = np.sort(lap_spectrum(periods, twists))
    lap = grad.T @ grad
    close(np.linalg.eigvalsh(lap), eig)
    nonzero = eig[eig > 1e-11]
    ce = np.linalg.eigvalsh(curl.T @ curl)
    close(ce[ce > 1e-11], np.repeat(nonzero, dim-1))
    if not any(twists):
        sign, cofactor = np.linalg.slogdet(lap[1:, 1:])
        assert sign == 1
        close(cofactor, np.sum(np.log(nonzero)) - math.log(ns))
        harmonic = np.kron(np.eye(dim), np.ones((ns, 1)))
        close(curl @ harmonic, 0)
        close(harmonic.T @ grad, 0)
        # Matrix of the rooted gauge, constant, and transverse coordinates.
        _, _, vh = np.linalg.svd(curl, full_matrices=False)
        transverse = vh[:(ns-1)*(dim-1), :].T
        frame = np.column_stack([grad[:, 1:], harmonic, transverse])
        close(np.linalg.slogdet(frame)[1], (cofactor + dim*math.log(ns))/2)


def determinant_check():
    complex_check((3, 3, 3, 3), (0, 0, 0, 0))
    # The two commuting pi-rotations about orthogonal axes in SO(3)
    # have no common fixed direction, and cannot share a circle torus.
    noncentral = [(0, np.pi, 0), (np.pi, 0, 0), (np.pi, np.pi, 0)]
    for twists in [(0, 0, 0), *noncentral]:
        complex_check((3, 4, 3), twists)
    for sides in [(3, 3, 3), (3, 4, 5), (4, 6, 7)]:
        mu = lap_spectrum(sides, (0, 0, 0))[1:]
        freq = np.arccosh(1 + mu/2)
        for n in [3, 4, 7, 9, 21]:
            four = lap_spectrum((n, *sides), (0, 0, 0, 0))
            logdet = np.log(four[1:]).sum()
            close(logdet, 2*math.log(n) + np.log(2*(np.cosh(n*freq)-1)).sum())
            d = 3
            lhs = d*(0.5*math.log(n*math.prod(sides)) - logdet)
            rhs = (d/2*math.log(math.prod(sides))-1.5*d*math.log(n)
                   - n*d*freq.sum() - 2*d*np.log1p(-np.exp(-n*freq)).sum())
            close(lhs, rhs)
    print("Periodic coboundaries, rooted volume, twisted curl and 15 products passed.")


def walk_check():
    base = lap_spectrum((3, 4, 5), (0, 0, 0))
    for m in (1, 2, 5, 12):
        a = np.tril(np.ones((m, m)))
        a[-1] /= math.sqrt(2)
        c = (2-2*np.cos((2*np.arange(m)+1)*np.pi/(2*m)))**(-1)
        for mu in (0.0, 1e-6, 0.23, 1.5, 5.3, 12.0):
            logdet = np.linalg.slogdet(np.eye(m) + mu*a.T@a)[1]
            close(logdet, math.log(math.cosh(m*math.acosh(1+mu/2))))
            close(logdet, np.log1p(c*mu).sum())
        for angles in [(0.2, -0.3, 0.4), (math.pi, 0, math.pi), (2.0, 0, 0)]:
            twist = lap_spectrum((3, 4, 5), angles)
            for r in c:
                assert np.log1p(r*twist).sum() >= np.log1p(r*base).sum()-1e-10
    print("Gaussian walks and determinant comparison passed.")


def counting_check():
    # Truncate a small oscillator list, then integrate the resulting
    # staircase of shifted powers with an independent Gauss rule.
    nu = 4.5
    modes = [0.9, 0.9, 1.3, 1.3]
    arr = np.array(list(itertools.product(range(9), repeat=len(modes))))
    energies = arr @ modes
    for n in [3, 4, 7]:
        transform = n**(-nu)*np.exp(-n*energies).sum()
        exact = n**(-nu)*np.prod((1-np.exp(-n*np.array(modes)))**(-1))
        assert abs(transform/exact - 1) < 7e-11
        # n int exp(-nE) N(E) dE with E = W + u^2 / n.
        x, w = np.polynomial.legendre.leggauss(48)
        u = 4*(1+x)
        moment = (8*np.sum(w*u**(2*nu+1)*np.exp(-u*u))
                  * np.exp(-n*energies).sum() / (math.gamma(nu+1)*n**nu))
        close(moment, exact)
    print("Shifted-power Laplace transforms passed.")


if __name__ == "__main__":
    factor_check()
    determinant_check()
    walk_check()
    counting_check()
