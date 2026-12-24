"""Average real Fourier atoms under the full 48-element symmetry group.
The low-order uncompressed series is an independent check of orbit bookkeeping.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product, permutations
from time import perf_counter
import spin_series as sp

PERM = tuple(permutations(range(3)))
SIGNS = tuple(product((0,1),repeat=3))
ALL = tuple(product(PERM,SIGNS))


@cache
def permute_vertex(u,order,flips):
    indices = tuple(2*j+(flips[i]^s)
                    for i,j in enumerate(order) for s in (0,1))
    lab = tuple(sp.labels[u][j] for j in indices)
    d = {tuple(x[j] for j in indices):c for x,c in sp.polys[u]}
    return sp.primitive(lab,d)


def transform(g,bnd,order,flips):
    i,j,k = order
    a,b,c = flips
    factor = 1
    atom = []
    for p in g:
        u,f = permute_vertex(p[-1],order,flips)
        factor *= f
        atom.append((bnd[i]-p[i] if a else p[i], bnd[j]-p[j] if b else p[j],
                     bnd[k]-p[k] if c else p[k],u))
    assert factor in (-1,1)
    atom.sort()
    return tuple(atom),factor


def candidates(g,bnd):
    # Each axis is read in the direction with the lexicographically least
    # vertex-count profile. Equal profiles require retaining all tied choices.
    cols = [[0]*(d+1) for d in bnd]
    for x,y,z,u in g:
        cols[0][x] += 1
        cols[1][y] += 1
        cols[2][z] += 1
    rev = [c[::-1] for c in cols]
    options = [(0,) if x<y else (1,) if x>y else (0,1)
               for x,y in zip(cols,rev)]
    sig = [min(x,y) for x,y in zip(cols,rev)]
    for i,j,k in PERM:
        if sig[i] <= sig[j] <= sig[k]:
            for flip in product(options[i],options[j],options[k]):
                yield (i,j,k),flip


def canonical(g,full=False):
    bnd = tuple(map(max,zip(*g)))[:3]
    atom = None
    sign = 0
    for order,flips in (ALL if full else candidates(g,bnd)):
        h,f = transform(g,bnd,order,flips)
        if atom is None or h<atom:
            atom,sign = h,f
        elif h==atom and sign!=f:
            sign = 0   # a negative stabilizer makes the group average zero
    assert atom
    return atom,sign


def collect(data,full=False):
    out = defaultdict(Q)
    for g,c in data.items():
        h,s = canonical(g,full)
        out[h] += c*s
    return {g:v for g,v in out.items() if v}


def expand(data):
    out = defaultdict(Q)
    for g,c in data.items():
        bnd = tuple(map(max,zip(*g)))[:3]
        for order,flips in ALL:
            h,s = transform(g,bnd,order,flips)
            out[h] += c*s/48
    return {g:v for g,v in out.items() if v}


def multiply_orbits(k,large,raw):
    out = defaultdict(Q)
    num = [0]*k
    for j in range(1,k//2+1):
        mult = 1 if j*2==k else 2
        small = [(h,c,sp.edge_sets(h)) for h,c in raw[j].items()]
        for g,b in large[k-j].items():
            eg = sp.edge_sets(g)
            for h,c,eh in small:
                a = mult*b*c
                for atom,z in sp.interactions(g,h,eg,eh):
                    rep,sign = canonical(atom)
                    out[rep] += a*z*sign
                    num[j] += 1
    return {g:v for g,v in out.items() if v},num


def generate(max_order=5,cross=4,save=False):
    assert 1 <= cross <= max_order
    start = perf_counter()
    raw = sp.base_series()
    large = [{},collect(raw[1])]
    for k in range(1,max_order+1):
        if k>1 and k<=max(max_order//2,cross):
            raw.append(sp.next_series(raw))
        if k>1:
            nxt,num = multiply_orbits(k,large,raw)
            large.append(nxt)
        if k<=cross:
            check = collect(raw[k])
            assert large[k]==check
            assert expand(check)==raw[k]
            assert sp.estimate(raw[k])[1:]==sp.estimate(large[k])[1:]
        size,a,c,p = sp.estimate(large[k])
        print("order %d; %d orbits; rounded beta %.12f, c %.12f, P %.12f; %.2fs" %
              (k,size,float(a),float(c),float(p),perf_counter()-start),flush=True)
        if save:
            import json
            from pathlib import Path
            info = {'order':k,'orbits':size,'beta':str(a),'c':str(c),'P':str(p)}
            dst = Path(save)
            dst.mkdir(exist_ok=True, parents=True)
            (dst/('order%d.json'%k)).write_text(json.dumps(info,indent=2)+'\n', encoding='utf-8')
    return large,raw


if __name__=='__main__':
    import sys
    degree = int(sys.argv[1]) if len(sys.argv)>1 else 5
    cross = int(sys.argv[2]) if len(sys.argv)>2 else min(4,degree)
    save = sys.argv[3] if len(sys.argv)>3 else False
    generate(degree,cross,save)
