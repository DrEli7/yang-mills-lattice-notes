"""Exact SU(2) spin network calculation for a cubic lattice.
No third party modules. The inputs are Fourier atoms at lattice vertices.
See the accompanying note for assumptions on L and the series tail bound.
"""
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


def normalize(vertices):
    if not vertices:
        return ()
    a,b,c = map(min,zip(*(p for p,u in vertices)))
    return tuple(sorted((x-a,y-b,z-c,u) for (x,y,z),u in vertices))


def face(i,j):
    """A trace on the oriented plaquette times 1/8, i.e. S_1 per face."""
    path = [2*i,2*j,2*i+1,2*j+1]
    p = (0,0,0)
    factors = []
    scalar = Q(1,8)
    for h,dr in enumerate(path):
        dl = path[h-1]^1
        lab = tuple(int(k in (dl,dr)) for k in range(6))
        a = tuple(int(k==dl) for k in range(6))
        b = tuple(int(k==dr) for k in range(6))
        u,g = primitive(lab,{a:1,b:-1})
        factors.append((p,u))
        scalar *= g
        p = step(p,dr)
    return normalize(factors),scalar


def edge_sets(graph):
    edges = ([],[],[])
    for x,y,z,u in graph:
        for i,n in enumerate(labels[u][::2]):
            if n:
                edges[i].append((x,y,z))
    return edges


def interactions(g,h,eg,eh,*,located=False,face_only=False,aligned=False,limits=None):
    if face_only:
        eg3 = sum(energy3[u] for *_,u in g)
        eh3 = sum(energy3[u] for *_,u in h)
        if abs(sum(map(len,eg))-sum(map(len,eh)))>4:
            return
    shifts = set()
    if aligned:
        if not any(not set(a).isdisjoint(b) for a,b in zip(eg,eh)):
            return
        shifts.add((0,0,0))
    else:
        for a,b in zip(eg,eh):
            for x in a:
                for y in b:
                    shifts.add(minus(x,y))
    if not shifts:
        return
    a = {(x,y,z):u for x,y,z,u in g}
    for shift in sorted(shifts):
        b = {plus((x,y,z),shift):v for x,y,z,v in h}
        shared = []
        ordinary = [(p,u) for p,u in a.items() if p not in b]
        factors = []
        for p,v in b.items():
            u = a.get(p)
            if u is None:
                ordinary.append((p,v))
                continue
            lab = [n+m for n,m in zip(labels[u],labels[v])]
            factors.append((p,u,v,lab))
            for i in range(0,6,2):
                n,m = labels[u][i],labels[v][i]
                if n and m:
                    shared.append((p,i,step(p,i),n,m))
        assert shared
        idx = {p:lab for p,u,v,lab in factors}
        if face_only:
            # An A=4 output has only 0 and 1, so each shared label is forced.
            smallest = eg3+eh3-sum(cas3(n)+cas3(m)-cas3(abs(n-m))
                                  for _,_,_,n,m in shared)
            if smallest!=12:
                continue
            choices = [(abs(n-m),) for _,_,_,n,m in shared]
        elif limits is not None:
            choices = [range(abs(n-m),1+min(n+m,limits.get((p,i//2),n+m)),2)
                       for p,i,q,n,m in shared]
        else:
            choices = [range(abs(n-m),n+m+1,2) for _,_,_,n,m in shared]
        for marks in product(*choices):
            d6 = 0
            for (p,i,q,n,m),k in zip(shared,marks):
                idx[p][i] = idx[q][i+1] = k
                d6 += cas3(n) + cas3(m) - cas3(k)
            if not d6:
                continue
            z = Q(d6,6)
            out = ordinary.copy()
            for p,u,v,lab in factors:
                w,f = join(u,v,tuple(lab))
                if not f:
                    break
                z *= f
                if w:
                    out.append((p,w))
            else:
                if out:   # discard the scalar (Q, then A^{-1})
                    e3 = sum(energy3[u] for p,u in out)
                    assert e3 > 0
                    if located:
                        yield shift,tuple(sorted((*p,u) for p,u in out)),z*3/e3
                    else:
                        yield normalize(out), z*3/e3


def base_series():
    return [{},dict(face(i,j) for i,j in combinations(range(3),2))]


def next_series(series):
    k = len(series)
    answer = defaultdict(Q)
    for j in range(1,k//2+1):
        mult = 1 if 2*j==k else 2
        small = [(h,c,edge_sets(h)) for h,c in series[j].items()]
        for g,b in series[k-j].items():
            eg = edge_sets(g)
            for h,c,eh in small:
                a = b*c*mult
                for out,d in interactions(g,h,eg,eh):
                    answer[out] += a*d
    return {g:v for g,v in answer.items() if v}


def ceilroot(q,scale=10**15):
    v = q*scale**2
    down = isqrt(v.numerator // v.denominator)
    return Q(down + int(down**2*v.denominator != v.numerator), scale)


def estimate(data):
    # One unit cube volume has three links.  Each atom has rank one.
    values = Q(0)
    ce = Q(0)
    a4 = Q(0)
    for g,c in data.items():
        v = abs(c)*ceilroot(prod(norm2[u] for *_,u in g))/3
        e3 = sum(energy3[u] for *_,u in g)
        beta = sum(betas[u] for *_,u in g)
        values += beta*v
        ce += e3*v/3
        if e3 == 12:
            a4 += 4*v
    return len(data),values,ce,a4


def run(degree):
    start = perf_counter()
    series = base_series()
    for n in range(1,degree+1):
        if n>=2:
            series.append(next_series(series))
        size,b,c,a = estimate(series[n])
        print('order %d; %d atoms; rounded beta %.12f, c %.12f, P %.12f; %.2fs' %
              (n,size,float(b),float(c),float(a),perf_counter()-start),flush=True)
    return series


if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 4)
