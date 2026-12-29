"""Finite checks for the two-seam identities and the pressure argument."""

from itertools import combinations, product
from math import acosh, asin, asinh, comb, cosh, exp, log, log1p, prod, sinh, sqrt

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def close(x, y, tol=2e-11):
    assert np.allclose(x, y, atol=tol, rtol=tol), (x, y)


def tube_kernel(beta, u):
    """One spatial sign plaquette copied along time with four temporal sides.

    All remaining plaquette couplings are zero. The loop product a or b is
    the sole spatial orbit variable. Integrating the four temporal signs
    leaves cosh(beta*u)^4 + a*b*sinh(beta*u)^4.
    """
    x = beta*u
    c, s = cosh(x), sinh(x)
    w = np.array([-1.0, 1.0])
    prefactor = np.exp(0.5 * beta * (w[:, None] + w[None, :])) / 2
    sig = np.outer(w, w)
    return (prefactor * (c**4 + sig*s**4),
            prefactor * (4*beta*(s*c**3 + sig*c*s**3)))


def direct(beta, u):
    k, dk = np.zeros((2, 2)), np.zeros((2, 2))
    for i, a in enumerate((-1, 1)):
        for j, b in enumerate((-1, 1)):
            for g in product((-1, 1), repeat=4):
                # Gauge representatives with the single non-unit link first.
                d = beta * (a*b*g[0]*g[1] + g[1]*g[2] + g[2]*g[3] + g[3]*g[0])
                term = exp((a+b)*beta/2 + u*d) / 32
                k[i, j] += term
                dk[i, j] += d*term
    return k, dk


def check_seams(beta, r, q):
    t = r + q
    k, _ = tube_kernel(beta, 1)
    low, top = np.linalg.eigvalsh(k)
    eig, vec = np.linalg.eigh(k)
    boundary = np.exp(np.array([-1, 1])*beta/2) / sqrt(2)
    close(tube_kernel(beta, 0)[0], np.outer(boundary, boundary))
    yr = log1p((low/top)**t)
    weights = (vec.T @ boundary)**2

    def a(n):
        return log1p(weights[0]/weights[1] * (eig[0]/eig[1])**(n-1))

    def angle_gap(n, m):
        u = np.linalg.matrix_power(k, n-1)
        v = np.linalg.matrix_power(k, m-1)

        def part(x, y):
            return np.trace(tube_kernel(beta, x)[0] @ u @ tube_kernel(beta, y)[0] @ v)

        return log(part(1, 1)*part(0, 0)/(part(1, 0)*part(0, 1)))

    h = angle_gap(r, q)
    assert h >= yr - 2e-12
    close(h, yr + a(r) + a(q) - 2*a(t))
    far = 96
    close(yr, h - angle_gap(r, far) - angle_gap(q, far) + 2*angle_gap(t, far))
    p, l = np.linalg.matrix_power(k, r-1), np.linalg.matrix_power(k, q-1)

    def pairing(x, y):
        return np.trace(x @ p @ y @ l)

    def covariance(x, y):
        f, df = x
        g, dg = y
        z = pairing(f, g)
        return pairing(df, dg)/z - pairing(df, g)*pairing(f, dg)/z**2

    def response(x, y):
        return pairing(x[1], y[0])/pairing(x[0], y[0])

    nodes, coeffs = np.polynomial.legendre.leggauss(28)
    values = [(w/2, tube_kernel(beta, (1+x)/2)) for x, w in zip(nodes, coeffs)]
    close(h, sum(u*v*covariance(x, y) for u, x in values for v, y in values))
    zero, one = tube_kernel(beta, 0), tube_kernel(beta, 1)
    close(h, sum(w*(response(x, one) - response(x, zero)) for w, x in values))
    if r == q:
        speed2 = [covariance(x, x) for _, x in values]
        assert min(speed2) >= -1e-12
        length = sum(w*sqrt(max(0, c)) for (w, _), c in zip(values, speed2))
        # The arcsine form avoids cancellation at small angles.
        angle = 2*asin(sqrt(-np.expm1(-h/2)/2))
        assert angle <= length + 1e-9
        assert length < np.pi/2 and exp(yr) <= 1/np.cos(length)**2 + 1e-10


def link_geometry(t):
    """Enumerate actual oriented-link labels on t x 4 x 4 x 4."""
    sides = (t, 4, 4, 4)

    def move(x, i):
        return tuple((v+(j == i)) % sides[j] for j, v in enumerate(x))

    adjacent = {}
    incidence = {}
    for x in product(*(range(n) for n in sides)):
        for i, j in combinations(range(4), 2):
            face = {(x, i), (x, j), (move(x, i), j), (move(x, j), i)}
            for link in face:
                adjacent.setdefault(link, set()).update(face - {link})
                if i == 0 and x[0] == 0:
                    incidence[link] = incidence.get(link, 0) + 1
    assert sum(v*v for v in incidence.values()) == 42*prod(sides[1:])
    assert sum(v == 1 for v in incidence.values()) == 6*prod(sides[1:])
    assert sum(v == 6 for v in incidence.values()) == prod(sides[1:])
    reduced = np.zeros((2*t, 2*t), dtype=int)
    for (x, i), near in adjacent.items():
        assert len(near) == 18
        row = np.zeros(2*t, dtype=int)
        for y, j in near:
            row[y[0]+(j == 0)*t] += 1
        k = x[0]
        if i == 0:
            expected = {k+t: 6, k: 6, (k+1) % t: 6}
        else:
            expected = {k: 12, (k-1) % t: 1, (k+1) % t: 1,
                        k+t: 2, (k-1) % t + t: 2}
        assert {j: row[j] for j in np.flatnonzero(row)} == expected
        reduced[k+(i == 0)*t] = row
    return reduced


def check_green(t):
    adjacency = link_geometry(t)
    for c in (0.001, 0.02, 0.05, 0.0555):
        a = 1-18*c+48*c*c
        b = 2*c+12*c*c
        close(a-b, (1-18*c)*(1-2*c))
        m = acosh(a/b)
        # The line Green kernel summed over all lifts of a residue.
        green = np.array([(exp(-k*m) + exp(-(t-k)*m)) /
                          ((1-exp(-t*m))*b*sinh(m)) for k in range(t)])
        close(a*green - b*(np.roll(green, -1)+np.roll(green, 1))/2, np.eye(t)[0])
        for r in (0, t//2):
            rhs = np.zeros(2*t)
            rhs[r] = 1
            if r:
                rhs[r+1] = rhs[r+t] = 1
            result = np.linalg.solve(np.eye(2*t)-c*adjacency, rhs)
            effective = (1-6*c)*rhs[:t] + 2*c*(rhs[t:] + np.roll(rhs[t:], 1))
            close(sum(w*np.roll(green, k) for k, w in enumerate(effective)), result[:t])
            if r:
                cap = 4*exp(-m*(r-1))/(b*sinh(m)*(1-exp(-4*m)))
                assert max(result[0], result[1], result[t]) <= cap + 1e-12


def check_pressure():
    """Symmetric model Z = product over axis pairs of (1 + exp(-u*n_i*n_j))
    to the power of the product of the two complementary lengths.

    For each fixed spatial torus, the normalized spectrum consists of
    three families of independent binary modes. The pressure change
    under a transverse cut can be computed two ways.
    """
    u = 0.02
    m, cap = 4*u, 0.75

    def pressure(sides):
        return sum(log1p(exp(-u*a*b))/(a*b) for a, b in combinations(sides, 2))

    def density(t, spatial):
        return sum(log1p(exp(-u*t*x))/x for x in spatial)

    for t in (6, 8, 12, 24):
        for spatial in ((4, 8, 128), (100, 114, 126), (6, 10, 12)):
            y = density(t, spatial)
            close(y, t*(pressure((t, *spatial))-pressure(spatial)))
            clipped = tuple(min(x, 4*t) for x in spatial)
            yp = density(t, clipped)
            assert abs(y-yp) <= 0.75*cap*exp(-2*m*t)
            previous = density(t-2, clipped)
            assert yp <= exp(-2*m)*previous*exp(prod(clipped)*previous)
            assert y <= cap*exp(-m*t)
    for spatial in ((4, 6, 8), (4, 8, 128), (8, 10, 12)):
        volume = prod(spatial)
        t = max(4, 2*int(np.ceil(log(volume)/(2*m))))
        assert volume*density(t, spatial) <= cap
        for threshold in (0, 4, 12, 26):
            n = 0
            for counts in product(*(range(1 + threshold//x) for x in spatial)):
                if sum(i*x for i, x in zip(counts, spatial)) <= threshold:
                    n += prod(comb(volume//x, i) for i, x in zip(counts, spatial))
            assert log(n) <= cap + 4*u*threshold + log(volume)*u*threshold/m


def main():
    for beta in (0.43, 0.72, 1.15):
        for u in (0, 0.13, 0.81, 1):
            for ref, trial in zip(direct(beta, u), tube_kernel(beta, u)):
                close(ref, trial)
        for r, q in ((2, 2), (3, 3), (2, 4), (5, 3)):
            check_seams(beta, r, q)
    print("Sign tube: 12 kernel checks and 12 seam geometries passed.")
    for t in (4, 6, 8):
        check_green(t)
    print("Wilson link incidences and 24 periodic Green comparisons passed.")
    for b, g, floor in ((0.60, 0.088, 0.164), (0.625, 0.016, 0.067),
                        (0.63, 0.004, 0.033)):
        assert asinh(sqrt(g)/(3*b)) > floor
    check_pressure()
    print("Rate conversion and binary-mode pressure and count checks passed.")


if __name__ == "__main__":
    main()
