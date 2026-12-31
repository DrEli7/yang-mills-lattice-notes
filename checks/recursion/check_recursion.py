"""Finite checks for the longest-side recursion, lattice sum and energy tilt.

The positive trace example is a product of independent two-state chains
in all four directions. It tests the bookkeeping, not the Wilson estimate.
"""

from fractions import Fraction
from itertools import product
from math import ceil, comb, exp, log, log1p, pi, prod
from random import Random

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled. Remove -O and unset PYTHONOPTIMIZE.")


def steps(sides):
    """Use a longest available side as time and return the shorter rectangle."""
    while max(sides) > 3:
        n = max(sides)
        i = sides.index(n)
        space = sides[:i] + sides[i+1:]
        r = max(3, (n+1)//2)
        assert 2*r >= n >= max(space) and 4*r <= 3*n
        yield n, r, space
        sides = (r,) + space
    assert sides == (3, 3, 3, 3)


def paths():
    rng = Random(126781)
    cases = list(product(range(3, 9), repeat=4))
    cases += [tuple(rng.randint(3, 10**10) for _ in range(4)) for _ in range(100)]
    cases += [(3, 3, 3, 10**80), (10**31, 3, 5, 10**60)]
    for sides in cases:
        total = count = 0
        volume = prod(sides)
        for n, r, s in steps(sides):
            assert volume == n*prod(s)
            total += volume
            count += 1
            volume = r*prod(s)
        assert volume == 81 and total <= 4*prod(sides)
        assert count <= sum(x.bit_length() for x in sides)
    return len(cases)


def symbol(sides):
    # The first entry is the only zero mode, in any dimension.
    values = np.array([0.0])
    for n in sides:
        values = np.add.outer(values, 4*np.sin(pi*np.arange(n)/n)**2).ravel()
    return values[1:]


def logdet(sides):
    return float(np.log(symbol(sides)).sum())


def modes(space, n):
    w = 2*np.arcsinh(np.sqrt(symbol(space))/2)
    return float(w.sum()), float(-np.log1p(-np.exp(-n*w)).sum())


def thermal_chain(x):
    return log1p(exp(-x/3))


def example(sides):
    # A repeated sector (multiplicity 3) times one independent chain per line.
    size = prod(sides)
    return log(3) - 1.4*size + sum((size//n)*thermal_chain(n) for n in sides)


def determinants_and_residuals():
    cases = [(3, 3, 3, 3), (3, 4, 5, 97), (6, 7, 12, 16),
             (3, 21, 4, 5), (9, 7, 5, 11), (13, 13, 13, 4)]
    d = 3
    calls = 0
    for sides in cases:
        direct = logdet(sides)
        for i, n in enumerate(sides):
            w, b = modes(sides[:i]+sides[i+1:], n)
            orient = 2*log(n) + n*w - 2*b
            assert abs(orient-direct) < 2e-10
            # Losing the temporal zero-frequency product would change the result.
            assert abs(n*w - 2*b - direct) > 2
        current = example(sides) + d*direct
        for n, r, s in steps(sides):
            v = prod(s)
            w, bn = modes(s, n)
            _, br = modes(s, r)
            top = -1.4*v + sum((v//m)*thermal_chain(m) for m in s)
            e = top + d*w
            y = log(3) + v*thermal_chain(n)
            yr = log(3) + v*thermal_chain(r)
            assert 0 <= y <= yr and 0 <= bn <= br
            assert abs(y + n*e + 2*d*(log(n)-bn) - current) < 3e-10
            shortened = (r,) + s
            new = example(shortened) + d*logdet(shortened)
            rhs = (n-r)*e + 2*d*(log(n/r)+br-bn)
            assert abs(current-new - (y-yr+rhs)) < 3e-10
            assert current-new <= (n-r)*e + 2*d*(log(n/r)+br) + 3e-10
            current = new
            calls += 1
        terminal = (3,)*4
        assert abs(current-example(terminal)-d*logdet(terminal)) < 3e-10
    return 4*len(cases), calls


def quadrature(order, times):
    # Integrate on the positive unit cube after scaling momenta by pi.
    # Isolate the largest coordinate x with the other coordinates x*y, x*z.
    # Setting x=u^3 gives density 9u^8 after summing over the three choices.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes = (nodes+1)/2
    weights = weights/2
    u, y, z = np.ix_(nodes, nodes, nodes)
    x = u**3
    w = 2*np.arcsinh(np.sqrt(sum(np.sin(pi*q/2)**2 for q in (x, x*y, x*z))))
    pu, py, pz = np.ix_(weights, weights, weights)
    p = 9*u**8*pu*py*pz
    assert abs(p.sum()-1) < 1e-13
    avg = float((p*w).sum())
    integrals = {t: float(-(p*np.log1p(-np.exp(-t*w))).sum()) for t in times}
    # Independent 2D integrals with the first component on its t-point grid.
    x = u**2
    plane = np.sin(pi*x/2)**2 + np.sin(pi*x*y/2)**2
    mixed = {}
    for t in times:
        a = np.sin(pi*np.arange(t)/t)**2
        om = 2*np.arcsinh(np.sqrt(plane+a))
        mixed[t] = float((4*u**3*pu*py*om).sum()/t)
    return avg, integrals, mixed


def singular_sums():
    times = [3, 4, 5, 8, 12, 24, 48, 96]
    avg, integrals, mixed = quadrature(56, times)
    avg2, integrals2, _ = quadrature(42, times)
    assert abs(avg-avg2) < 1e-12
    for t in times:
        assert abs(integrals[t]-integrals2[t]) < 2e-12
        assert abs(mixed[t] - (avg-2*integrals[t]/t)) < 1e-12
    # Check the leading free coefficient at the largest quadrature time.
    t = times[-1]
    assert abs(2*t**3*integrals[t]/(pi*pi/45) - 1) < 0.001
    max_cube = max_rect = max_sum = 0.0
    cases = 0
    for length in times:
        cube = (length,)*3
        w, _ = modes(cube, length)
        max_cube = max(max_cube, length*abs(w-length**3*avg))
        for t in times:
            if t > length:
                continue
            wt, bl = modes((t, length, length), length)
            _, bt = modes(cube, t)
            assert abs(bt-bl-log(t/length)-(t*w-length*wt)/2) < 2e-7
            max_rect = max(max_rect, length*abs(wt - t*length**2*mixed[t]))
            error = bt-length**3*integrals[t]
            max_sum = max(max_sum, abs(error-log(t/length)))
            if length == 96 and t == 3:
                assert abs(error) > 2
            cases += 1
    # Numerical margins on these samples only. No uniform constant is inferred.
    assert max_cube < 3 and max_rect < 3 and max_sum < 2
    return cases, max_cube, max_rect, max_sum


def tilting():
    # The energies in this finite model are j*log(2). Use a strict threshold
    # at a level of positive multiplicity, so closing the interval would matter.
    ranks = [7*comb(12, j) for j in range(13)]

    def z(t):
        return sum(Fraction(m, 2**(j*t)) for j, m in enumerate(ranks))

    for t in (3, 5, 9):
        weights = [Fraction(m, 2**(j*t))/z(t) for j, m in enumerate(ranks)]
        assert sum(weights) == 1
        for step in (-2, -1, 1, 2):
            tilt = sum(p*Fraction(2)**(step*j) for j, p in enumerate(weights))
            assert tilt == z(t-step)/z(t)
        for stop in range(2, len(ranks)):
            count = sum(ranks[:stop])
            assert count < sum(ranks[:stop+1])
            assert z(t)*2**(t*(stop-1))*weights[stop-1] <= count
            assert count <= z(t)*2**(t*stop)

    # Rational checks of the two signs and rounding in the Chernoff estimate.
    # Here f(x)=x^(-3), m(x)=3x^(-4), setting the common factor a_d to one.
    def f(x):
        return x**(-3)

    def m(x):
        return 3*x**(-4)

    # Independent ceilings can break the required separation of the tilted times.
    u, raw = Fraction(73, 2), Fraction(1, 9)
    assert (ceil((1+2*raw)*u) - ceil(raw*u))/u < 1+raw
    tests = 0
    for u in (Fraction(73, 2), Fraction(203, 3), Fraction(10151, 7)):
        for raw in (1/u, 2/u, Fraction(1, 9), Fraction(1, 8)):
            j = ceil(raw*u)
            h = j/u
            r = (ceil(u)+2*j)/u
            assert raw <= h <= raw + 1/u
            assert 1+h <= r-h <= r+h <= 1+4*h
            assert f(r-h)-f(r) <= h*m(1+h)
            assert f(r+h)-f(r) <= -h*m(1+4*h)
            gap = Fraction(3, 8)*h*h
            assert f(r-h)-f(r) - h*m(1) <= -gap
            assert f(r+h)-f(r) + h*m(1+5*h) <= -gap
            tests += 1
    return tests


if __name__ == "__main__":
    print(f"{paths()} shrinking paths checked, including large aspect ratios.")
    orientations, steps_checked = determinants_and_residuals()
    print(f"{orientations} determinant orientations and {steps_checked} residual steps checked.")
    n, c, r, h = singular_sums()
    print(f"{n} grid comparisons. Maximum scaled errors {c:.6f}, {r:.6f}, {h:.6f}.")
    print(f"Exact tilt identities, strict thresholds and {tilting()} rounding tests passed.")
