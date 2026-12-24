"""Sum the final order before merging output atoms.
The only rounded quantities used to prove bounds are rounded upwards by integers.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache, lru_cache
from itertools import product
from math import prod, isqrt, lcm
from time import perf_counter
import spin_series as sp
import cubic_series as cub


# Codes x+32*y+1024*z are used only in normalized graphs of order <= 7.
# Pair displacements therefore have entries in [-7,7].
STRIDE = (1,32,1024)
UNIT = 3*lcm(*range(1,9))
FINE = 10**32


def beta(n):
    return (2*sp.cas3(n))*(UNIT//(3*(n+1)))


def up(q):
    return -(-q.numerator//q.denominator)


def up_sqrt(q):
    x = q.numerator*FINE**2
    d = q.denominator
    k = isqrt(x//d)
    return k + int(k*k*d != x)


@cache
def vertex_prob(u,v,indices):
    """Joint probability of all the coupled legs at one shared vertex."""
    l,r = sp.labels[u],sp.labels[v]
    assert tuple(sorted(indices))==tuple(j for j in range(6) if l[j] and r[j])
    pr = []
    for ks in product(*(range(abs(l[i]-r[i]),l[i]+r[i]+1,2) for i in indices)):
        lab = [n+m for n,m in zip(l,r)]
        divplus = divminus = 1
        for i,k in zip(indices,ks):
            lab[i] = k
            d = sp.cg(l[i],r[i],k)[1]
            if i%2:
                divminus *= d
            else:
                divplus *= d
        w,c = sp.join(u,v,tuple(lab))
        p = c**2*divplus*sp.norm2[w]/(divminus*sp.norm2[u]*sp.norm2[v])
        pr.append(p)
    assert sum(pr)==1
    return tuple(pr)


prob_index = {}
probs = []


@cache
def coded_prob(u,v,indices):
    p = vertex_prob(u,v,indices)
    if p not in prob_index:
        prob_index[p] = len(probs)
        probs.append(p)
    return prob_index[p]


@cache
def channels(pairs,stars):
    # The ordering of possible output labels is always the increasing one.
    count = [2]*len(pairs)
    for idx,code in stars:
        for a in idx:
            count[a] -= 1
    assert min(count)>=0
    items = [tuple(range(abs(n-m),n+m+1,2)) for n,m in pairs]
    tbl = []
    total = Q(0)
    for index in product(*(range(len(z)) for z in items)):
        d6 = db = 0
        p = Q(1)
        for a,((n,m),j) in enumerate(zip(pairs,index)):
            k = items[a][j]
            d6 += sp.cas3(n)+sp.cas3(m)-sp.cas3(k)
            db += beta(n)+beta(m)-beta(k)
            p *= Q(k+1,(n+1)*(m+1))**count[a]
        for idx,code in stars:
            j = 0
            for a in idx:
                j = j*len(items[a])+index[a]
            p *= probs[code][j]
        total += p
        if d6 and p:
            tbl.append((d6,db,up_sqrt(p)))
    assert 0 <= total <= 1
    return tuple(tbl)


@cache
def cost(e,b,pairs,stars):
    # e = 3(E_g+E_h),  b = UNIT(B_g+B_h).
    # D = d6/6. B_out / E_out = 3 (b-db) / (UNIT (e-d6)).
    out = 0
    for d6,db,f in channels(pairs,stars):
        assert e>=d6 and b>=db
        if e>d6:
            z = abs(d6)*f*(b-db)
            den = 2*UNIT*(e-d6)
            out += (z+den-1)//den
        else:
            assert b==db
    return out


def encode(g,c):
    edges = [[],[],[]]
    vertices = {}
    e = b = 0
    p = c*c
    for x,y,z,u in g:
        assert 0<=x<=7 and 0<=y<=7 and 0<=z<=7
        code = x+32*y+1024*z
        vertices[code] = u
        p *= sp.norm2[u]
        for i,n in enumerate(sp.labels[u][::2]):
            if n:
                edges[i].append((code,n))
                e += sp.cas3(n)
                b += beta(n)
    assert e>=12 and b
    return edges,vertices,e,b,up_sqrt(p)


def joint(mark,gverts,hverts,shift):
    # mark lists overlapping edges in the smaller atom's coordinate system.
    stars = {}
    labels = []
    for j,(p,i,n,m) in enumerate(mark):
        labels.append((n,m) if n<=m else (m,n))
        stars.setdefault(p,[]).append((j,2*i))
        stars.setdefault(p+STRIDE[i],[]).append((j,2*i+1))
    z = []
    for p,pairs in stars.items():
        if len(pairs)>1:
            idx,directions = zip(*pairs)
            z.append((idx,coded_prob(gverts[p+shift],hverts[p],directions)))
    return tuple(labels),tuple(sorted(z))


@lru_cache(maxsize=200000)
def one(e,b,n,m):
    return cost(e,b,((min(n,m),max(n,m)),),())


def integrate(a,d):
    ae,av,e1,b1,ca = a
    de,dv,e2,b2,cd = d
    e = e1+e2
    b = b1+b2
    hits = {}
    for i in range(3):
        for x,n in ae[i]:
            for y,m in de[i]:
                hits.setdefault(x-y,[]).append((y,i,n,m))
    value = 0
    for shift,record in hits.items():
        if len(record)==1:
            _,_,n,m = record[0]
            value += one(e,b,n,m)
        else:
            labels,stars = joint(record,av,dv,shift)
            value += cost(e,b,labels,stars)
    return value*ca*cd


def last(k,large,raw):
    assert 2<=k<=7
    start = perf_counter()
    parts = []
    for j in range(1,k//2+1):
        small = [encode(h,c) for h,c in raw[j].items()]
        tot = 0
        for g,v in large[k-j].items():
            a = encode(g,v)
            tot += sum(integrate(a,d) for d in small)
        z = Q((1 if 2*j==k else 2)*tot,3*FINE**3)
        parts.append(z)
        print("order",k,"split",j,k-j,"rounded",float(z),
              "patterns",channels.cache_info().currsize,
              "seconds",round(perf_counter()-start,2),flush=True)
    return parts


def direct(k,large,raw):
    # Slow comparison. Use individual tensor contractions before triangle inequality.
    parts = []
    for j in range(1,k//2+1):
        tot = 0
        for g,v in large[k-j].items():
            eg = sp.edge_sets(g)
            for h,w in raw[j].items():
                eh = sp.edge_sets(h)
                for out,f in sp.interactions(g,h,eg,eh):
                    b = sum(sp.betas[u] for *_,u in out)
                    p = prod(sp.norm2[u] for *_,u in out)
                    tot += up_sqrt((v*w*f*b)**2*p)
        parts.append(Q((1 if j*2==k else 2)*tot,3*FINE))
    return parts


if __name__=="__main__":
    l,r = cub.generate(4,3)
    for k in range(2,6):
        a = last(k,l,r)
        b = direct(k,l,r)
        assert all(abs(u-v)<Q(1,10**20) for u,v in zip(a,b))
        print("checked unmerged order",k,float(sum(a)))
