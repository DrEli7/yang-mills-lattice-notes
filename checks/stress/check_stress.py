"""Algebra, model thresholds and moment tests for the energy density comparison."""

from fractions import Fraction as F
from itertools import product
from math import log, prod, sqrt

import numpy as np
import sympy as sp

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def slopes():
    # Use independent formal variables for the two one-dimensional profiles.
    a, ap, h, hp, c, theta, nx = sp.symbols("a ap h hp c theta nx")
    grad = sp.Matrix([c*ap*h, a*h*nx, 0])
    time = c * (ap*h - a*hp)
    principal = sp.expand(theta**2 * (time**2 - grad.dot(grad)) - 1)
    algebra = theta**2 * (c**2*(a**2*hp**2 - 2*a*ap*h*hp) - a**2*h**2*nx**2) - 1
    assert sp.simplify(principal - algebra) == 0
    # An arbitrary direction on the unit sphere and an oblique spatial cutoff.
    rng = np.random.default_rng(20261230)
    n = rng.normal(size=(5000, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    a, ap, h, hp, c, theta = rng.uniform(size=(6, len(n)))
    ap *= 20
    h *= 4
    hp *= 0.9
    dc = rng.uniform(-1e-5, 1e-5, size=n.shape)
    grad = (c * ap * h)[:, None] * n + (a*h)[:, None] * dc
    symbol = theta**2 * ((c*(ap*h - a*hp))**2 - (grad*grad).sum(axis=1)) - 1
    assert np.max(symbol) < -0.15
    t, x, y, u, k = sp.symbols("t x y u k")
    kernel = sp.exp(-sp.I*(u*t-k*x))*sp.cos(y*sp.sqrt(t**2-x**2))
    wave = kernel.diff(u, 2) - kernel.diff(k, 2) - kernel.diff(y, 2)
    assert sp.simplify(wave) == 0


def edges():
    for e, b in ((0.0, 1.0), (0.4, 0.9), (0.8, 1.4), (-0.2, 0.8)):
        for k in np.linspace(-4, 4, 257):
            om = sqrt(k*k + (b-e)**2)
            assert e+om >= b-1e-14
            assert e-om <= min(e-abs(k), 2*e-b) + 1e-14
            if k == 0:
                assert abs(e-om-(2*e-b)) < 1e-14
            for u in np.linspace(2*e-b, b, 33)[1:-1]:
                sigma = (e + (u+b)/2)/2
                assert e < sigma < b and abs(u-sigma) < b-sigma
        assert (2*e-b < 0 < b) == (e < b/2 and b > 0)
    for mass, p in product((0.2, 1., 3.), (1., 1e-2, 1e-4)):
        energy = sqrt(mass**2 + p*p)
        pair = lambda q: mass**2 - energy * sqrt(mass**2+q*q) - p*q
        assert abs(pair(p)+2*p*p) < 2e-14
        assert pair(p) < 0 and abs(pair(-p)) < 2e-14


def moment_tests():
    x = [F(1, 3), F(4, 5), F(9, 10)]
    weights = [F(2), F(4), F(1, 1000)]
    def g(n, const):
        return const + sum(w * z**n for w, z in zip(weights, x))

    d = []
    for j in range(130):
        a = g(j, 19) - 2*g(j+1, 19) + g(j+2, 19)
        assert a == g(j, 0) - 2*g(j+1, 0) + g(j+2, 0)
        assert a == sum(w*(1-z)**2*z**j for w, z in zip(weights, x))
        d.append(a)
    assert all(a*c >= b*b for a,b,c in zip(d, d[1:], d[2:]))
    assert F(899,1000) < d[-1]/d[-2] < max(x)
    # Full support on [0,1], no atom at the phase with the slowest rate.
    # Integrate x^n over x in [1/4,3/4] against normalized Lebesgue measure.
    mean = lambda n: 2*(F(3,4)**(n+1) - F(1,4)**(n+1))/(n+1)
    ratios = [mean(n+1)/mean(n) for n in range(200)]
    assert all(a < b for a,b in zip(ratios, ratios[1:]))
    assert F(745,1000) < ratios[-1] < F(3,4)


def matching_prefix(n):
    # One positive measure ends at 1/2. A second has an atom near one.
    # Both yield identical first n+1 moments, with exact rational arithmetic.
    x = [F(i+1, 2*(n+1)) for i in range(n+1)]
    target = 1 - F(1, 10000)
    coeffs = [prod((target-y)/(z-y) for y in x if z != y) for z in x]
    eps = F(1, 2) / max(map(abs, coeffs))
    weights = [1-eps*c for c in coeffs]
    assert min(weights) >= F(1,2)
    a = lambda j: sum(z**j for z in x)
    b = lambda j: eps*target**j + sum(w*z**j for w,z in zip(weights,x))
    assert all(a(j) == b(j) for j in range(n+1))
    assert b(n+1) > a(n+1)
    print(f"Matched {n+1} moments exactly, exponents {(-log(float(x[-1]))):.5g}"
          f" and {(-log(float(target))):.5g}.")


if __name__ == "__main__":
    slopes()
    edges()
    moment_tests()
    for n in (2, 7, 24):
        matching_prefix(n)
    print("Wave multiplier, compact tilt, sharp sheets, scalar pair kernel and mixtures checked.")
