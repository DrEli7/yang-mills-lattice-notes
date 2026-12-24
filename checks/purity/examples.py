"""Finite examples and consistency checks for the purity argument."""

from fractions import Fraction as Q
from itertools import product
import math
import random

from constants import table


def swap():
    # Unnormalized, symmetric and positive definite.
    k = ((7, 2, 1), (2, 5, 3), (1, 3, 8))
    indices = range(len(k))
    norm = sum(w*w for row in k for w in row)
    v4 = sum(k[i][j]*k[j][l]*k[l][m]*k[m][i]
             for i, j, l, m in product(indices, repeat=4))
    trace = Q(v4, norm**2)
    total = first = second = bounded = Q(0)
    for x, y, a, b in product(indices, repeat=4):
        p = Q(k[x][y]**2*k[a][b]**2, norm**2)
        r = Q(k[x][b]*k[a][y], k[x][y]*k[a][b])
        total += p
        first += p*r
        second += p*r*r
        bounded += p*2*r/(1+r*r)
    assert total == second == 1 and first == trace == bounded
    assert trace != second and 0 < trace < 1
    print("Swapped and bounded estimators both give the exact purity", trace)


def g(a, r):
    return r*math.log1p(a) - math.log1p(a**r)


def inverse(x, r):
    a, b = 0.0, 1.0
    for _ in range(64):
        c = (a+b)/2
        if g(c, r) < x:
            a = c
        else:
            b = c
    return b


def entropy(a):
    return math.log1p(a)-a*math.log(a)/(1+a)


def spectra():
    rng = random.Random(20261224)
    tested = 0
    for n in (1, 2, 3, 5, 20, 100):
        for _ in range(500):
            row = [rng.expovariate(1.) for _ in range(n)]
            target = 10**rng.uniform(-6., -1.7)
            u = [z*target/sum(row) for z in row]
            r = rng.choice((44/25, 2.0))
            q = 1 + rng.random()*(r-1)
            def s(k):
                return math.fsum(z**k for z in u)
            d = r*math.log1p(s(1))-math.log1p(s(r))
            a = inverse(d, r)
            assert target <= a+2e-15
            assert math.log1p(s(q))-q*math.log1p(s(1)) <= -g(a, q)+2e-15
            h = math.log1p(s(r))-sum(r*z**r*math.log(z) for z in u)/(1+s(r))
            assert h <= entropy(a**r)+2e-15
            d2 = 2*math.log1p(s(1))-math.log1p(s(2))
            d4 = 2*math.log1p(s(2))-math.log1p(s(4))
            rhs = -math.log1p(-math.expm1(d2)**2/2)
            assert d4 <= rhs+1e-15
            if n == 1:
                assert abs(d4-rhs) < 1e-15
            tested += 1
    print(f"Two-level comparisons passed on {tested} finite spectra.")


def rings():
    # Independent two-level chains, one in each direction through each
    # transverse site, as in the symmetrised rings example of
    # Bhattacharjee et al., Proposition 17. The eigenvalues of a single
    # chain's transfer step are 1 and 1/4.
    rho = 0.25
    def F(*lengths):
        return math.fsum(math.prod(lengths)//v*math.log1p(rho**v) for v in lengths)
    def defect(t, shape):
        return 2*F(t, *shape)-F(2*t, *shape)
    t = 10
    d0 = defect(t, (2*t,)*3)
    seed = math.expm1(d0)
    assert 0 < seed < 1/50 and math.expm1(defect(9, (18,)*3)) > 1/50
    mu = -math.log(41*seed)/t
    assert 0 < mu < -math.log(rho)
    for shape in product((20, 21, 31, 40, 57, 85), repeat=3):
        vol = math.prod(shape)
        d = defect(t, shape)
        assert abs(d-vol*g(rho**t, 2)) < 1e-12
        assert vol*math.log1p(rho**t) <= 3*seed*vol/(16*t**3)
        if min(shape) >= 20 and max(shape) <= 40:
            for M in (10, 12, 19, 25, 40):
                tail = math.expm1(vol*math.log1p(rho**M))
                assert tail <= (9/41)**(M/t)*math.exp(-mu*M)
    print("Symmetric ring model, all 216 spatial rectangles checked.")


def strict_table():
    for bad in ({"y1": Q(".324")}, {"y2": Q(".063")}):
        try:
            table(**bad)
        except AssertionError:
            pass
        else:
            raise AssertionError("The perturbed table was accepted")
    print("Two downward perturbations rejected by the stated certificate.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    swap()
    spectra()
    rings()
    strict_table()
