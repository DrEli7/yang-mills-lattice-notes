"""Supplementary numerical checks of the layer graph and box weights.
Neither rational certificate relies on NumPy or on these examples.
"""
from collections import defaultdict
from itertools import product, combinations
from math import cos,pi,sqrt
import numpy as np


def layer_graph(sides):
    points=list(product(*(range(n) for n in sides)))
    def add(x,mu):
        return tuple((v+(mu==i))%sides[i] for i,v in enumerate(x))
    g=defaultdict(set)
    count=defaultdict(int)
    for x in points:
        for i,j in combinations(range(4),2):
            face=[(x,i),(x,j),(add(x,i),j),(add(x,j),i)]
            for u in face:
                count[u]+=1
                for v in face:
                    if u!=v:
                        assert v not in g[u]
                        g[u].add(v)
    assert len(g)==4*len(points)
    assert all(len(g[e])==18 and count[e]==6 for e in g)
    def color(e):
        x,i=e
        if i==3:
            return 6+sum(x[:3])%2
        return 8*(x[3]%2)+2*i+(sum(x[:3])-x[i])%2
    groups=[set() for _ in range(14)]
    for e in g:
        c=color(e)
        groups[c].add(e)
        ns=[color(v) for v in g[e]]
        assert c not in ns
        if e[1]==3:
            assert sum(j<6 for j in ns)==6
            assert sum(j>=8 for j in ns)==6
            assert ns.count(6+(1-c%2))==6
        else:
            off=8*(e[0][3]%2)
            for d in range(6):
                goal=0 if off+d==c else 4 if d//2==e[1] else 2
                assert ns.count(off+d)==goal
            assert sum(6<=j<8 for j in ns)==4
            assert sum((j>=8 if off==0 else j<6) for j in ns)==2
    S={e for e in g if e[1]!=3 and e[0][3]==0}
    dist=[]
    for k in range(1,sides[3]//4):
        for group in groups+groups[::-1]:
            for e in S.intersection(group):
                S.update(g[e])
        extent=max(min(x[3],sides[3]-x[3]) for x,i in S if i!=3)
        assert extent<=2*k+1
        dist.append(extent)
    print("periods",sides,"edges",len(g),"max spatial reach",dist)


def axial_weights(ell,n):
    x=np.arange(n)-n//2
    y=x+.5
    u=np.where(2*abs(x)<ell,np.cos(pi*x/ell)*sqrt(2/ell),0)
    mid=np.where(2*abs(y)<ell-1,(u+np.roll(u,-1))/2,0)
    pair=(abs(y)==.5).astype(float)/sqrt(2)
    c=cos(pi/ell)
    def norm(t):
        z=(1-t)*mid+t*pair
        return z/np.linalg.norm(z)
    lo,hi=0.,1.
    assert norm(lo)@u>sqrt(c)>norm(hi)@u
    for _ in range(60):
        t=(lo+hi)/2
        if norm(t)@u>sqrt(c):
            lo=t
        else:
            hi=t
    v=norm((lo+hi)/2)
    assert sum(u>0)==ell-1 and sum(v>0)==ell-2
    def corr(x,y):
        return np.array([np.roll(x,k)@y for k in range(n)])
    a,b,h=corr(u,u),corr(v,v),corr(v,u)
    tol=3e-13
    assert abs(a[0]-1)<tol and abs(b[0]-1)<tol
    assert abs(a[1]-c)<tol and abs(a[-1]-c)<tol
    assert max(a[1:])<=c+tol and max(b[1:])<=c+tol
    assert min(h[0],h[1])>=sqrt(c)-tol and max(h)<=sqrt(c)+tol
    return a,b,h,c


def full_patch(ell):
    n=ell+2
    a,b,h,c=axial_weights(ell,n)
    offsets=np.indices((n,)*4)
    for j in range(4):
        arr=np.ones_like(offsets[0],dtype=float)
        for k in range(4):
            if j==0:
                arr*= (b if k==0 else a)[offsets[k]]
            elif k==0:
                arr*=h[-offsets[k]]
            elif k==j:
                arr*=h[offsets[k]]
            else:
                arr*=a[offsets[k]]
        if j==0:
            assert abs(arr[0,0,0,0]-1)<2e-12
            arr[0,0,0,0]=0
            assert np.count_nonzero(abs(arr-c)<2e-12)==6
        else:
            assert np.count_nonzero(abs(arr-c)<2e-12)==4
        assert arr.max()<=c+2e-12 and arr.min()>=-2e-12


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Disable Python optimization")
    for L in (4,6,8):
        layer_graph((L,L,L,L))
    layer_graph((4,4,4,64))
    for ell in range(6,130,2):
        for n in (ell+2,ell+4,2*ell+2):
            axial_weights(ell,n)
    print("1D autocorrelations checked for all even ell=6,...,128 at 3 periods each")
    for ell in range(6,26,2):
        full_patch(ell)
    print("4D tensor overlaps checked for even ell=6,...,24 at shortest stated period")
