"""Arithmetic and finite tests for the tilted spins and the layer estimate."""

from fractions import Fraction as F
from itertools import product
from math import prod
import random

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE")


def radial():
    # Log derivatives and exact comparison quotients in Lemma (chord).
    # After clearing z^2 and setting d = (2t)^(-1), the second identity
    # is polynomial of degree at most 3 in each of u and d.
    for i, j in product(range(-3, 4), range(1, 8)):
        u = F(i, 4)
        D = 1-u*u
        d = F(j, 9)
        z = 1+u+d
        t = 1/(2*d)
        c = F(2, 7)
        drift, potential = 7*u-t*D, 5+2*t*u
        quotient = -D*c*c*t*t - drift*c*t + potential
        assert quotient == 5+10*t*t*D/49
        quotient = -6*D/(z*z) - 2*drift/z + potential
        assert (quotient-(2*t-2))*z*z == d*(13+u+7*d)
    print("Radial comparison identities on the tilted five-sphere passed.")


def activation():
    t = F(21, 5)
    upper = F(0)
    for j in range(5, 0, -1):
        upper = t/(2*(j+1)+t*upper)
    v = F(547, 200)
    assert upper < F(".673") and 5*(1-F(".673")**2) > v
    b = F(7, 10)
    c = F(3, 2)*b*b
    assert 24-17*c > 0
    assert 3*b*b*v < 24
    p = b/4*(1-b*b*v*v/(24*v+c*(v*v+v+5+F(1, 16))))
    assert 6*p == F(4099413787, 4099686820) < 1
    print(f"Five-neighbor bound at beta = {b}: 6P = {6*p}, margin = {1-6*p}.")


def five_spin_variances():
    # Exact sums over discrete spin laws test the variance identity only.
    rng = random.Random(719)
    unit = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    pool = unit + [tuple(-x for x in v) for v in unit]
    pool += [tuple(F(x, 2) for x in v) for v in product([-1, 1], repeat=4)]
    for _ in range(16):
        laws = [rng.sample(pool, 3) for i in range(5)]
        z = tuple(F(a+b, 2) for a, b in zip(*rng.sample(pool, 2)))
        masses = [rng.sample(range(1, 8), 3) for _ in laws]
        means, covs = [], []
        for law, mass in zip(laws, masses):
            mu = [sum(p*x[j] for x, p in zip(law, mass))*F(1, sum(mass)) for j in range(4)]
            means.append(mu)
            covs.append([[sum(p*(x[i]-mu[i])*(x[j]-mu[j]) for x, p in zip(law, mass))
                          / sum(mass) for j in range(4)] for i in range(4)])
        w = [sum(elts) for elts in zip(z, *means)]
        v = sum(C[i][i] for C in covs for i in range(4))
        M = v+sum(y*y for y in w)
        linear = sum((w[i]-m[i])*C[i][j]*(w[j]-m[j])
                     for m, C in zip(means, covs) for i, j in product(range(4), repeat=2))
        pair = sum(C[i][j]*D[j][i] for k, C in enumerate(covs) for D in covs[:k]
                   for i, j in product(range(4), repeat=2))
        direct = [F(0)]*3
        for pattern in product(range(3), repeat=5):
            spins = [law[k] for k, law in zip(pattern, laws)]
            q = prod(F(m[k], sum(m)) for k, m in zip(pattern, masses))
            value = sum(sum(elts)**2 for elts in zip(z, *spins))
            for r in range(3):
                direct[r] += q*value**r
        assert direct == [1, M, M*M+4*(linear+pair)]
    print("16 exact expansions of five-spin variances passed.")


if __name__ == "__main__":
    radial()
    activation()
    five_spin_variances()
