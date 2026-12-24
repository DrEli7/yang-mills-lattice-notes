"""Closed spatial plaquette multisets modulo translations and cube symmetries.
A face is represented by twice its centre. A direction with even coordinate
is its normal. These are spatial directions only.
"""
from collections import Counter
from functools import cache
from itertools import permutations, product, combinations
from math import prod

GROUP=tuple((p,s) for p in permutations(range(3)) for s in product((-1,1),repeat=3))
ORIGIN=(0,0,0)
ROOT=(0,1,1)


def step(x,i,d):
    p=list(x)
    p[i]+=d
    return tuple(p)


@cache
def normal(f):
    return next(i for i in range(3) if f[i]%2==0)


@cache
def sides(f):
    return tuple(step(f,i,d) for i in range(3) if i!=normal(f) for d in (-1,1))


@cache
def nbr(f):
    s={step(e,i,d) for e in sides(f) for i in range(3) if e[i]%2==0 for d in (-1,1)}
    s.remove(f)
    assert len(s)==12
    return frozenset(s)


def cube(x):
    c=tuple(2*q+1 for q in x)
    return {step(c,i,d) for i in range(3) for d in (-1,1)}


def normalize(fs):
    a,b,c=(2*(min(u)//2) for u in zip(*fs))
    return tuple(sorted((x-a,y-b,z-c) for x,y,z in fs))


@cache
def transform(f,j):
    p,s=GROUP[j]
    return s[0]*f[p[0]],s[1]*f[p[1]],s[2]*f[p[2]]


def orbit(fs):
    return {normalize(tuple(transform(f,j) for f in fs)) for j in range(len(GROUP))}


def expand(todo):
    work=set()
    for A in todo:
        for p in set(A).union(*(nbr(f) for f in set(A))):
            work.add(normalize(A+(p,p)))
    while work:
        A=work.pop()
        o=orbit(A)
        work.difference_update(o)
        yield min(o)


def no_free_side(A):
    """No single face of the spatial support contains a side used only by it."""
    return min(Counter(e for f in set(A) for e in sides(f)).values())>=2


def connected(A):
    X=set(A)
    a={X.pop()}
    while X:
        F=X.intersection(set().union(*(nbr(f) for f in a)))
        if not F:
            return False
        a.update(F)
        X.difference_update(F)
    return True


def closed(A):
    return all(n%2==0 for n in Counter(e for f in A for e in sides(f)).values())



def required(A):
    """Exposed edges that force a passage through at least one time cut."""
    count=Counter(A)
    edge=Counter(e for f in count for e in sides(f))
    return sum(edge[e]==1 for f,n in count.items() if n==2 for e in sides(f))


def keep(A,degree,prune):
    if len(A)==degree+2:
        return no_free_side(A)
    return not prune or required(A)<=3*(degree+2-len(A))


def tiles(order):
    """Connected spatial polycubes that could occur as parity fillings."""
    N=order+2
    size=1
    work={(ORIGIN,)}
    while 216*size**2<=N**3:
        add=set()
        for C in work:
            odd=set()
            for p in C:
                odd.symmetric_difference_update(cube(p))
            if len(odd)<=N:
                assert connected(odd)
                yield tuple(sorted(odd))
            for p in C:
                for j in range(3):
                    for d in (-1,1):
                        q=step(p,j,d)
                        if q not in C:
                            pts=C+(q,)
                            x,y,z=map(min,zip(*pts))
                            add.add(tuple(sorted((a-x,b-y,c-z) for a,b,c in pts)))
        work=add
        size+=1


@cache
def relative(f,g):
    # Shift g to f itself or one of the 12 neighbours, preserving orientation.
    return tuple((x-g[0],y-g[1],z-g[2]) for x,y,z in nbr(f)|{f}
                 if normal((x,y,z))==normal(g))


def touches(A,B):
    shifts=set()
    for p in set(A):
        for q in B:
            shifts.update(relative(p,q))
    for x,y,z in shifts:
        yield tuple((a+x,b+y,c+z) for a,b,c in B)


def cases(order,prune=True):
    """Every candidate is made of pairs and boundaries of polycubes.
    Grow a connected sequence of tiles and quotient the spatial symmetries.
    """
    assert 2<=order<=16 and order%2==0
    tile_table={j:set() for j in range(2,order+3,2)}
    tile_table[2].add((ROOT,ROOT))
    for T in tiles(order):
        tile_table[len(T)].add(T)
    records={}
    for size in range(2,order+3,2):
        pool={normalize(t) for t in tile_table[size] if keep(t,order,prune)}
        for j in range(2,size,2):
            if not tile_table[j]:
                continue
            for A in records[size-j]:
                if j==2:
                    choices=((q,q) for q in set(A).union(*(nbr(f) for f in set(A))))
                else:
                    choices=(h for B in tile_table[j] for h in touches(A,B))
                for B in choices:
                    M=A+B
                    if keep(M,order,prune):
                        pool.add(normalize(M))
        work=[]
        while pool:
            A=pool.pop()
            o=orbit(A)
            pool.difference_update(o)
            work.append(min(o))
        assert len(work)==len(set(work))
        assert all(closed(A) and connected(A) for A in work)
        records[size]=sorted(work)
        yield size,records[size]


if __name__=="__main__":
    import sys
    order=int(sys.argv[1]) if len(sys.argv)>1 else 10
    for size,sets in cases(order):
        print(size,len(sets),sum(len(orbit(A)) for A in sets),sum(map(no_free_side,sets)),
              Counter(len(set(A)) for A in sets),flush=True)
