"""Free vacuum pressure drops, Gaussian transfer modes and reversible paths."""

from itertools import product
from math import acosh, erfc, exp, fsum, inf, isclose, pi, sinh, sqrt

import numpy as np
from scipy.integrate import quad

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def theta_constant():
    """Compute sum |u|^-4 / pi^2 using the Mellin integral split at one."""
    # Jacobi inversion on (0,1) gives 3/2 plus the weight t^(-3/2)
    # on (1,infinity). The original weight on that interval is t.
    def integrand(t):
        tail = 2*fsum(exp(-pi*t*j*j) for j in range(1, 6))
        return (t + t**(-1.5))*tail*(3 + tail*(3 + tail))

    val, err = quad(integrand, 1, inf, epsabs=2e-15, epsrel=2e-14)
    assert err < 2e-14

    # Independently integrate both weights term by term on the same interval.
    def cell(x):
        a = pi*sum(i*i for i in x)
        return exp(-a)*(1/a + 1/a**2 + 2) - 2*sqrt(pi*a)*erfc(sqrt(a))

    direct = fsum(cell(x) for x in product(range(-4, 5), repeat=3) if any(x))
    assert abs(val-direct) < 2e-14
    return 1.5 + val


def pressure_drop(side):
    """L^4 times the free pressure difference, with d=1 and no bulk integral."""
    # Work on the 2L grid. All-even triples form the L grid with weight eight.
    # Reflection reduces each frequency axis to 0,...,L.
    q = np.arange(side+1)
    h = np.sin(pi*q/(2*side))**2
    w = np.full(side+1, 2.)
    w[0] = w[-1] = 1
    squares = h[:, None] + h[None, :]
    weights = w[:, None]*w[None, :]

    def slab(j):
        terms = 2*np.arcsinh(np.sqrt(squares + h[j]))*weights*w[j]
        if j % 2 == 0:
            terms[::2, ::2] *= -7
        return fsum(terms.ravel())

    return side/8*fsum(slab(j) for j in q)


def check_pressure():
    theta = theta_constant()
    target = (15/16)*theta
    print(f"Epstein sum {pi*pi*theta:.13f}, predicted drop {target:.13f}")
    sides = (3, 5, 8, 16, 32, 64, 128)
    values = [pressure_drop(s) for s in sides]
    for s, value in zip(sides, values):
        print(f"L={s:3d}, d_L={value:.9f}, error {value-target:.3g}")
        if s <= 16:
            def mean(n):
                a = np.sin(pi*np.arange(n)/n)**2
                total = a[:, None, None] + a[None, :, None] + a[None, None, :]
                return 2*np.arcsinh(np.sqrt(total)).mean()

            # Full grids also test the boundary multiplicities for odd sides.
            assert abs(value - s**4*(mean(2*s)-mean(s))) < 1e-9
    assert all(x > y > target for x, y in zip(values, values[1:]))
    assert abs(values[-1]-target) < 1.6e-4
    # Diagnostic for the observed leading quadratic correction on these grids.
    assert abs((4*values[-1]-values[-2])/3-target) < 1e-6


def check_oscillator():
    """Convolve a trial state and check the joint law on a pair of slices."""
    error = 0
    for nu in (1e-4, 0.03, 0.5, 1., 4., 12.5):
        omega = acosh(1+nu/2)
        width = sinh(omega)
        eigenvalue = exp(-omega/2)
        for x in (-1.2, 0., 0.4, 1.1):
            def integrand(y):
                action = (x-y)**2/2 + nu*(x*x+y*y)/4
                return exp(-action - width*(y*y-x*x)/2)/sqrt(2*pi)

            ratio, err = quad(integrand, -inf, inf, epsabs=1e-13, epsrel=1e-13)
            error = max(error, abs(ratio-eigenvalue))
            assert err < 1e-12 and abs(ratio-eigenvalue) < 1e-12
        diag = 1 + nu/2 + width
        precision = np.array([[diag, -1.], [-1., diag]])
        cov = np.linalg.inv(precision)
        assert isclose(cov[0, 0], 1/(2*width), rel_tol=1e-11)
        assert isclose(cov[1, 0]/cov[0, 0], exp(-omega), rel_tol=1e-11)
        assert isclose(cov.trace()-2*cov[1, 0], 2/(exp(omega)+1), rel_tol=1e-11)
    print(f"24 Gaussian convolutions and six covariance matrices, max error {error:.3g}")


def check_reversible_paths():
    """Enumerate reversible paths with nonuniform stationary weights."""
    weights = np.array([[5, 2, 1], [2, 4, 3], [1, 3, 8]], dtype=float)
    pi0 = weights.sum(axis=1)/weights.sum()
    kernel = weights/weights.sum(axis=1)[:, None]
    f = np.array([[2., -1.], [-3., 4.], [0., 1.]])
    pf = kernel @ f
    count = 0
    for m in range(1, 7):
        paths = np.array(list(product(range(3), repeat=m+1)))
        src, dst = paths[:, :-1], paths[:, 1:]
        prob = pi0[paths[:, 0]]*kernel[src, dst].prod(axis=1)
        reverse = pi0[paths[:, -1]]*kernel[dst, src].prod(axis=1)
        assert abs(prob.sum()-1) < 1e-14
        assert np.allclose(prob, reverse, rtol=1e-13, atol=0)
        forward = f[dst]-pf[src]
        backward = f[src]-pf[dst]
        first, last = paths[:, 0], paths[:, -1]
        diff = f[last]-f[first]
        identity = (forward-backward).sum(axis=1)
        assert np.max(abs(identity-(diff+pf[last]-pf[first]))) < 2e-14

        def norm4(x):
            return (prob @ ((x*x).sum(axis=1)**2))**0.25

        step = norm4(f[paths[:, 1]]-f[first])
        for increments in (forward, backward[:, ::-1]):
            partial = np.zeros_like(diff)
            for j in range(m):
                inc = increments[:, j]
                # The term linear in the new increment has mean zero.
                linear = (partial*partial).sum(axis=1)*(partial*inc).sum(axis=1)
                assert abs(prob @ linear) < 1e-10
                assert norm4(inc) <= 2*step
                assert norm4(partial+inc)**2 <= norm4(partial)**2 + 4*norm4(inc)**2
                partial += inc
        assert norm4(diff) <= (4*sqrt(m)+1)*step
        count += len(paths)
    print(f"{count} reversible paths checked in both time directions.")


if __name__ == "__main__":
    check_pressure()
    check_oscillator()
    check_reversible_paths()
