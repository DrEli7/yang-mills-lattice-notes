"""Exact transvectants and integral local tensors, shared with manuscript III."""
from __future__ import annotations
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product, combinations, permutations
from math import comb, factorial, gcd, isqrt, prod
from time import perf_counter

if not __debug__:
    raise RuntimeError("Run the series checks without Python -O.")


def cas3(n):
    return n * (n + 2)


def falling(n, k):
    return factorial(n) // factorial(n-k) if n >= k else 0


@cache
def cg(n, m, k):
    """The real transvectant and the scalar T T*, in unnormalised monomials.
    A monomial x^a y^(n-a) has norm squared 1 / binom(n,a).
    """
    ell = (n + m - k) // 2
    assert 0 <= ell <= min(n, m) and n+m-2*ell == k
    table = []
    check = [Q(0)]*(k+1)
    for a in range(n+1):
        row = []
        for b in range(m+1):
            r = a+b-ell
            v = sum((-1)**j * comb(ell,j) * falling(a,ell-j) *
                    falling(n-a,j) * falling(b,j) * falling(m-b,ell-j)
                    for j in range(ell+1))
            if v:
                assert 0 <= r <= k
                check[r] += Q(v*v * comb(n,a)*comb(m,b), comb(k,r))
            row.append((r,v))
        table.append(tuple(row))
    assert len(set(check)) == 1 and check[0] > 0 and check[0].denominator == 1
    return tuple(table), check[0].numerator


# Directions 2i and 2i+1 point along +i and -i. All coefficients are real.
# Tensors are stored only once, with gcd 1 and first nonzero coefficient positive.
labels = []
polys = []
norm2 = []
energy3 = []
betas = []


@cache
def intern(lab, coeff):
    u = len(labels)
    labels.append(lab)
    polys.append(coeff)
    norm2.append(sum(Q(c*c,prod(comb(n,a) for n,a in zip(lab,power)))
                     for power,c in coeff))
    energy3.append(sum(cas3(n) for n in lab[::2]))
    betas.append(sum((Q(2*cas3(n),3*(n+1)) for n in lab[::2] if n), Q(0)))
    return u


EMPTY = intern((0,)*6, (((0,)*6,1),))
assert EMPTY == 0


def primitive(lab, d):
    terms = sorted((p,c) for p,c in d.items() if c)
    if not terms:
        return EMPTY, 0
    g = gcd(*(c for p,c in terms))
    if terms[0][1] < 0:
        g = -g
    return intern(lab, tuple((p,c//g) for p,c in terms)), g


@cache
def join(u, v, out):
    """Local coupling of two real vertex vectors. Count T T* on + legs once."""
    l, r = labels[u], labels[v]
    tables = []
    div = 1
    for j, (n,m,k) in enumerate(zip(l,r,out)):
        t,c = cg(n,m,k)
        tables.append(t)
        if j%2 == 0:
            div *= c
    d = defaultdict(int)
    for a,x in polys[u]:
        for b,y in polys[v]:
            s = x*y
            p = []
            for j in range(6):
                z, f = tables[j][a[j]][b[j]]
                if not f:
                    break
                s *= f
                p.append(z)
            else:
                d[tuple(p)] += s
    w,factor = primitive(out,d)
    return w,Q(factor,div)


def plus(x,y):
    return x[0]+y[0], x[1]+y[1], x[2]+y[2]


def minus(x,y):
    return x[0]-y[0], x[1]-y[1], x[2]-y[2]


def step(x,j):
    y = list(x)
    y[j//2] += 1-2*(j%2)
    return tuple(y)
