"""Independent numeric smoke test of intertwiners on noncommuting SU(2) links.
NumPy is needed only by this supplemental check, not by the proof bounds.
"""
import numpy as np
import random
import spin_series as s
import cubic_series as c
from functools import cache
from math import comb, sqrt, factorial as fac
from collections import defaultdict


rng = np.random.default_rng(724631)
random.seed(54066)
G = [np.array([[1j,0],[0,-1j]]),np.array([[0,1],[-1,0]]),np.array([[0,1j],[1j,0]])]


@cache
def U(seed,p,i):
    a,b,c,d = rng.normal(size=4)
    return np.array([[a+1j*b,c+1j*d],[-c+1j*d,a-1j*b]])/np.linalg.norm([a,b,c,d])


@cache
def rep(seed,p,i,n):
    u = U(seed,p,i)
    return np.array([[sum(comb(a,j)*comb(n-a,b-j)*u[0,0]**j*u[1,0]**(a-j)
                          *u[0,1]**(b-j)*u[1,1]**(n-a-b+j)
                          for j in range(max(0,b+a-n),min(a,b)+1))*sqrt(comb(n,a)/comb(n,b))
                      for a in range(n+1)] for b in range(n+1)])


@cache
def diff(n,g):
    x = G[g]/sqrt(3)
    y = np.zeros((n+1,n+1),dtype=complex)
    for a in range(n+1):
        y[a,a] = a*x[0,0]+(n-a)*x[1,1]
        if a<n:
            y[a+1,a] = sqrt((a+1)*(n-a))*x[0,1]
        if a>0:
            y[a-1,a] = sqrt((n-a+1)*a)*x[1,0]
    return y


@cache
def vert(u):
    l = s.labels[u]
    arr = np.zeros(tuple(n+1 for n in l if n))
    for p,z in s.polys[u]:
        arr[tuple(a for a,n in zip(p,l) if n)] = z/np.prod([sqrt(comb(n,a)) for a,n in zip(p,l)])
    return arr


def edges(g):
    return {((x,y,z),j):n for x,y,z,u in g for j,n in enumerate(s.labels[u]) if j%2==0 and n}


@cache
def net(g,seed,d=None,k=0):
    terms = []
    ix = {}
    for x,y,z,u in g:
        inds = []
        for j,n in enumerate(s.labels[u]):
            if n:
                ix[((x,y,z),j)] = len(ix)
                inds.append(ix[((x,y,z),j)])
        terms += [vert(u),inds]
    for (p,j),n in edges(g).items():
        q = s.step(p,j)
        inds = [ix[(p,j)],ix[(q,j+1)]]
        if sum(p)%2:
            inds.reverse()
        m = rep(seed,p,j,n)
        if (p,j)==d:
            m = diff(n,k)@m
        terms += [m,inds]
    z = np.einsum(*terms,[],optimize='greedy')
    assert abs(z.imag)<1.e-11
    return z.real


def check(g,h):
    shifts = {s.minus(p,q) for p,i in edges(g) for q,j in edges(h) if i==j}
    blocks = defaultdict(list)
    for shift,src,f in s.interactions(g,h,s.edge_sets(g),s.edge_sets(h),located=True):
        blocks[shift].append((src,float(f)*sum(n*(n+2)/3 for n in edges(src).values())))
    assert set(blocks)<=shifts
    worst = 0
    for t in sorted(shifts):
        hh = tuple((*s.plus(p,t),u) for *p,u in h)
        common = edges(g).keys() & edges(hh).keys()
        def err(seed):
            v = sum(net(g,seed,e,k)*net(hh,seed,e,k) for e in sorted(common) for k in range(3))
            w = sum(f*net(a,seed) for a,f in blocks[t])
            return v-w
        z = err(0)
        if edges(g)==edges(hh):
            z -= err(1)   # Q removes a constant term
        worst = max(worst,abs(z))
        assert abs(z)<2e-10, (z,t,g,h)
    return len(shifts),sum(len(v) for v in blocks.values()),worst


def main():
    for n in range(8):
        for m in range(8-n):
            for ell in range(min(n,m)+1):
                k = n+m-2*ell
                den = fac(n-ell)*fac(m-ell)*fac(k+1)
                num = fac(n)*fac(m)*fac(ell)*fac(n+m-ell+1)
                assert s.cg(n,m,k)[1]*den==num
    series = s.run(3)
    for g,c0 in series[1].items():
        i,j = sorted({i for p,i in edges(g)})
        z = (0,0,0)
        a = U(0,z,i)@U(0,s.step(z,i),j).conj().T@U(0,s.step(z,j),i)@U(0,z,j).conj().T
        assert abs(net(g,0)*float(c0)-np.trace(a).real/8)<1.e-12
    pairs = []
    g1 = next(iter(series[1]))
    pairs.extend((g,g1) for g in c.collect(series[2]))
    pairs.extend((g,g1) for g in random.sample(list(c.collect(series[3])),6))
    pairs.append((g1,g1))
    for k in (1,2,3):
        g = next(g for g in series[k] if len(g)==4 and max(edges(g).values())==k)
        h = next(g for g in series[3] if len(g)==4 and max(edges(g).values())==3)
        pairs.append((g,h))
    a = [check(g,h) for g,h in pairs]
    print('Independent SU(2) checks',len(a),'relative shifts',sum(i for i,j,d in a),
          'coupled terms',sum(j for i,j,d in a),'maxabs',max(d for i,j,d in a))


if __name__=='__main__':
    main()
