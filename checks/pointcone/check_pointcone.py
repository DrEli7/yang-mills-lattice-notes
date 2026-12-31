"""Finite checks for the transfer, boundary pairing and filters in pointcone.tex."""

import math
from fractions import Fraction as Q
from itertools import combinations, product

import numpy as np


if not __debug__:
    raise RuntimeError("Run these checks without -O.")


def near(actual, expected, tol=2e-11):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def real_positive(x):
    near(x.imag, 0)
    assert x.real > 0


def spins(size):
    return np.array(list(product((-1, 1), repeat=size)), dtype=float)


def layer(size, coupling):
    rows = spins(size)
    intra = (rows * np.roll(rows, -1, axis=1)).sum(axis=1)
    action = rows @ rows.T + (intra[:, None] + intra[None, :]) / 2
    return np.exp(coupling * action) / (2**size)


def marked_replication():
    """A 2D Ising transfer example with p=2 and four ordinary marks.

    The one-site marks below test the three gluing identities using cyclic
    site weights. The separate size loop checks the finer hierarchy and
    positive blank intervals of the norm bounds in the note.
    """
    count = 0
    cube = spins(16).reshape(-1, 4, 4)
    links = sum((cube * np.roll(cube, 1, axis=j)).sum(axis=(1, 2))
                for j in (1, 2))
    checkerboard = (np.indices((4, 4)).sum(axis=0) % 2 == 0)
    small, large = spins(4), spins(8)
    # The two ordinary periods are (2,-2) and (0,8).
    permuted = np.roll(large, -2, axis=1)
    index = {tuple(row): i for i, row in enumerate(large)}
    seam = np.array([index[tuple(row)] for row in permuted])
    assert sorted(seam) == list(range(256))

    def obs(s):
        return 1.1 + 0.27j + (0.42 + 0.33j) * s

    for coupling in [0.17, 0.34, 0.5]:
        # The even sites are v=2i, the odd sites v=2i+1.
        odd_sum = small + np.roll(small, 1, axis=1)
        j = np.exp(coupling * (small @ odd_sum.T)) / 16
        x = (j * obs(small[:, 0])) @ j.T
        tilted = np.trace(x.conj().T @ x)
        real_positive(tilted)
        # u=1,3 at v=1 correspond to (time,x)=(1,0),(2,-1).
        # The latter is represented by (0,1) after undoing the seam.
        k = layer(8, coupling)
        weight = obs(large[:, 1]).conj()[:, None] * obs(large[:, 0])[None, :]
        ordinary = (weight * k * k[:, seam].T).sum()
        near(ordinary, tilted)
        assert abs((weight * k * k.T).sum() - tilted) > 1e-5
        assert abs(np.trace(x @ x) - tilted) > 1e-4

        # Repeat the ordinary-time mark with alternating adjoints.
        f = obs(large[:, 0])
        pair = (f.conj()[:, None] * k) @ (f[:, None] * k)
        column = np.einsum("ij,ji->", pair, pair)
        real_positive(column)
        # Change the transfer direction to x, which has period 8.
        t = layer(4, coupling)
        site = obs(small)
        col = np.where(np.arange(4) % 2 == 0, site.conj(), site).prod(axis=1)
        near(column, col @ np.diag(np.linalg.matrix_power(t, 8)))
        # Repeat along x and compare the resulting square with a spin sum.
        block = (col.conj()[:, None] * t) @ (col[:, None] * t)
        square = np.trace(block @ block)
        real_positive(square)
        labels = np.where(checkerboard, obs(cube), obs(cube).conj())
        direct = np.mean(labels.prod(axis=(1, 2)) * np.exp(coupling * links))
        near(square, direct)
        count += 1
    return count


def exponents_and_centers():
    count = 0
    for p in [2, 4, 6, 12, 20]:
        for ratio in [9, 11, 13]:
            for s0 in [1, 3, 7]:
                s = ratio*s0
                period = 2*p*s
                ell = period//(2*s0)
                assert period % 4 == 0 and p % 2 == ell % 2 == 0
                for u0 in [0, 1]:
                    # Both parity classes of the block endpoints occur.
                    v0 = u0
                    times = []
                    for j in range(p):
                        u = u0 + 2*s*j
                        t, x = (u+v0)//2, (v0-u)//2
                        wraps, t = divmod(t, period//2)
                        x = (x + wraps*period//2) % (2*period)
                        assert (t-x-u) % period == 0
                        assert (t+x-v0) % (2*period) == 0
                        times.append(t)
                    times.sort()
                    gaps = [((times[(i+1) % p] - times[i]) % (period//2))
                            for i in range(p)]
                    assert gaps == [s]*p
                    assert min(gaps) > 2*s0
                    count += 1
                blank = Q(period//2 - 2*p*s0, 1 - Q(p, ell))
                assert period//4 <= blank <= period
                assert Q(p, ell) + sum(Q(g - 2*s0, blank) for g in gaps) == 1
                long = Q(2*period - 2*s0, 1 - Q(1, ell))
                assert long > 2*period
                assert Q(1, ell) + Q(2*period - 2*s0, long) == 1
                grid = {(2*i*s0 % period, 2*j*s0 % period)
                        for i in range(ell) for j in range(ell)}
                assert len(grid) == ell**2
                assert all((t % s0, x % s0) == (0, 0) for t, x in grid)
    return count


def projected_geometry():
    count = 0
    for distance in [Q(1, 128), Q(1, 4), Q(2, 5), Q(1, 2)]:
        h = distance/2
        for sign, i, j in product((-1, 1), range(-8, 9), range(-8, 9)):
            s, u = distance*i/64, distance*j/64
            initial = (0, sign*distance, h+s, h+sign*distance)
            for a, b in combinations(initial, 2):
                assert min((a-b) % 1, (b-a) % 1) >= 3*distance/8
            for b in initial[1:]:
                assert min((u-b) % 1, (b-u) % 1) >= distance/4
            assert math.asinh(1)/(4*math.pi) > 1/64
            count += 1
    return count


def adjoint(x):
    return x.conj().T


def sample_matrices():
    rng = np.random.default_rng(1237059)
    energy = np.array([0., 0.25, 0.6, 1.15, 1.15, 1.75, 2.95, 4.2])

    def mat():
        n = len(energy)
        return (rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))) / n**0.5

    return energy, mat(), mat()


def boundary_trace():
    """Test the two orderings with noncommuting matrices, hence nonzero jump."""
    energy, a, b = sample_matrices()
    period = 3.2
    h = 0.55
    alpha, beta = h/2, (period-h)/2

    def heat(z):
        return np.diag(np.exp(-z*energy))

    def wplus(z, f, g, left, right):
        return heat(left-z) @ f @ heat(z) @ g @ heat(right)

    def wminus(z, f, g, left, right):
        return heat(left) @ g @ heat(-z) @ f @ heat(right+z)

    def w(z, *args):
        return (wplus if z > 0 else wminus)(z, *args)

    lower = (a, b, alpha, beta)
    upper = (adjoint(a), adjoint(b), beta, alpha)
    count = 0
    for z, s in product([-0.08, -0.03, 0.04, 0.07], repeat=2):
        actual = np.trace(w(s, *upper) @ w(z, *lower))
        marks = sorted([(z, a), (0, b), (h+s, adjoint(a)), (h, adjoint(b))],
                       key=lambda m: -m[0])
        tmax = marks[0][0]
        marks.append((tmax-period, None))
        expression = np.eye(len(energy), dtype=complex)
        for (later, f), (earlier, _) in zip(marks, marks[1:]):
            expression = expression @ f @ heat(later-earlier)
        near(actual, np.trace(expression))
        count += 1

    grid = np.array([-0.13, -0.07, -0.01, 0.05, 0.09])
    weights = np.array([1 + 0.25j, -0.6, 0.3 + 0.4j, -0.4j, 0.27])
    d = sum(c*(wplus(1j*t, *lower) - wminus(1j*t, *lower))
            for t, c in zip(grid, weights))
    ell = sum(c.conjugate()*(wminus(1j*t, *upper) - wplus(1j*t, *upper))
              for t, c in zip(grid, weights))
    near(ell, adjoint(d))
    square = np.trace(ell @ d)
    near(square, np.linalg.norm(d, "fro")**2)
    assert square.real > 0.1 and (-square).real < 0
    bad = sum(c*(wminus(1j*t, *upper) - wplus(1j*t, *upper))
              for t, c in zip(grid, weights))
    assert np.linalg.norm(bad - adjoint(d)) > 0.01
    jump = np.zeros_like(a)
    for t, c in zip(grid, weights):
        shifted = heat(-1j*t) @ a @ heat(1j*t)
        jump += c*(shifted @ b - b @ shifted)
    near(d, heat(alpha) @ jump @ heat(beta))
    return count


def dyadic_inversion():
    rng = np.random.default_rng(77101)
    left = np.array([0., 0.4, 1.7, 1.7])
    emax = left.max()
    count = 0
    for j in range(1, 9):
        level = 2**j * (1 + emax)
        right = level * np.array([1., 1.09, 1.4, 1.41, 1.9, 1.99])
        delta = left[:, None]-right[None, :]
        for _ in range(3):
            base = rng.normal(size=delta.shape) + 1j*rng.normal(size=delta.shape)
            x = base
            for m in range(1, 6):
                prev = x
                x = prev/delta
                near(left[:, None]*x - x*right[None, :], prev)
                ratio = np.linalg.norm(x, 2)*(level-emax)**m/np.linalg.norm(base, 2)
                assert ratio <= 1 + 2e-12
                count += 1
    return count


def filtered_product():
    energy, a, b = sample_matrices()
    delta = energy[:, None] - energy[None, :]
    width = 0.8

    def bump(x):
        y = np.asarray(x)/width
        return np.exp(1 - 1/np.maximum(1-y*y, 1e-12))

    def smear(matrix, center):
        return matrix*bump(delta)*np.exp(1j*delta*center)

    def direct_product(f, g, u, v):
        # Explicit time-difference transform of phi(t+s-u) psi(s-v).
        gain = energy[:, None, None] - energy[None, :, None]
        total = energy[:, None, None] - energy[None, None, :]
        kernel = bump(gain)*bump(total-gain)
        kernel = kernel*np.exp(1j*(gain*(u-v)+total*v))
        return (f[:, :, None]*g[None, :, :]*kernel).sum(axis=1)

    count = 0
    for u, v in product((-2.3, -0.6, 1.1), (0., 0.7, 1.4)):
        f, g = smear(a, u), smear(b, v)
        actual = f @ g - g @ f
        expected = direct_product(a, b, u, v) - direct_product(b, a, v, u)
        near(actual, expected)
        for level in (0., 0.25, 1.15):
            mask = energy <= level
            assert np.all(f[energy > level+width][:, mask] == 0)
            assert np.all(actual[energy > level+2*width][:, mask] == 0)
            count += 1
    return count


if __name__ == "__main__":
    result = [marked_replication(), exponents_and_centers(), projected_geometry(),
              boundary_trace(), dyadic_inversion(), filtered_product()]
    print("pointcone: %d spin replications, %d parity grids, %d projected configurations, "
          "%d orderings, %d energy inversions, %d filter tests OK" % tuple(result))
