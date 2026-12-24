"""Independent fourth-order check by the untransformed Hamiltonian.
No spin-series code is imported. Uses exact integer Haar tensors and rational
resolvents. NumPy is used only for small integer tensor contractions.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product, permutations
from math import comb, factorial, gcd, prod
import numpy as np

if not __debug__:
    raise RuntimeError("Integer bounds require Python without -O.")


def add(p,i):
    q = list(p)
    q[i] += 1
    return tuple(q)


def corners(f):
    p,i,j = f
    return (p,add(p,i),add(add(p,i),j),add(p,j))


def legs(f):
    v = corners(f)
    for i in range(4):
        p,q = v[i],v[(i+1)%4]
        if sum(p)%2==0:
            yield (p,q),i,(i+1)%4,0
        else:
            yield (q,p),(i+1)%4,i,1


@cache
def common(f,g):
    return tuple(sorted({e for e,*_ in legs(f)}&{e for e,*_ in legs(g)}))


@cache
def haar(m):
    assert m in (2,4,6)
    table = np.zeros((2,)*(2*m),dtype=np.int64)
    for z in product((0,1),repeat=2*m):
        pairs = tuple(zip(z[:m],z[m:]))
        a,b = pairs.count((0,0)),pairs.count((0,1))
        if pairs.count((1,1))==a and pairs.count((1,0))==b:
            table[z] = (-1)**b * factorial(a)*factorial(b)
    return table,factorial(m//2+1)


def project(a,inds,k):
    # Projecting two or three fundamental tensor factors at the black end.
    n = len(inds)
    assert n in (2,3) and k in (n,n-2)
    x = np.zeros_like(a)
    for perm in permutations(inds):
        axes = list(range(a.ndim))
        for i,j in zip(inds,perm):
            axes[i] = j
        x += a.transpose(axes)
    return (x if k==n else factorial(n)*a-x),factorial(n)


@cache
def edge_tensor(m,turns,projs):
    a,d = haar(m)
    for inds,k in projs:
        a,den = project(a,inds,k)
        d *= den
    # Each corner has incoming index t and outgoing index 1-t, with sign (-1)^t.
    incoming = list(turns)+[1-t for t in turns]
    a = np.flip(a,axis=tuple(i for i,v in enumerate(incoming) if not v)).copy()
    for i,t in enumerate(incoming):
        if t:
            ix = [slice(None)]*a.ndim
            ix[i] = 1
            a[tuple(ix)] *= -1
    f = gcd(int(np.gcd.reduce(np.abs(a).reshape(-1))),d)
    return a//f,d//f


def pair_terms(faces,start):
    # The three copies on each side are in a fixed order.
    # Choose the outside factor and count the different orderings.
    terms = []
    for outer in sorted(set(faces)):
        i = faces.index(outer)
        j,k = (u for u in range(3) if u!=i)
        x,y = faces[j],faces[k]
        count = 1 if x==y else 2
        seen = common(x,y)
        if not seen:
            terms.append((Q(-count,4),None))
        else:
            # For two coincident plaquettes a projection on one edge suffices.
            assert len(seen) in (1,4)
            for mark in (0,2):
                E3 = (8*mark//2)*len(seen)+3*(8-2*len(seen))
                terms.append((Q(3*count,12-E3),(seen[0],(j+start,k+start),mark)))
    return terms


@cache
def contracts(left,right):
    data = defaultdict(list)
    for copy,f in enumerate(left+right):
        for e,a,b,t in legs(f):
            data[e].append((copy,4*copy+a,4*copy+b,t))
    blocks = []
    for e,ls in data.items():
        n = sum(x[0]<3 for x in ls)
        m = len(ls)-n
        assert (n-m)%2==0
        blocks.append((e,ls,tuple(range(min(n,m),-1,-2))))
    result = Q(0)
    for ks in product(*(x[2] for x in blocks)):
        E3 = sum(k*(k+2) for k in ks)
        if E3==12:
            continue
        assert E3>=18
        for (ca,fa),(cb,fb) in product(pair_terms(left,0),pair_terms(right,3)):
            tensors = []
            den = 1
            safe = 2**24
            for k,(e,ls,marks) in zip(ks,blocks):
                copies,black,white,turns = zip(*ls)
                projections = []
                for f in (fa,fb):
                    if f and f[0]==e:
                        subset = tuple(copies.index(i) for i in f[1])
                        projections.append((subset,f[2]))
                if len(marks)>1:
                    subset = tuple(i for i,c in enumerate(copies) if c<3)
                    projections.append((subset,k))
                a,d = edge_tensor(len(ls),turns,tuple(projections))
                den *= d
                safe *= max(1,int(np.max(np.abs(a))))
                tensors.extend((a,list(black+white)))
            # Each of the 24 binary indices occurs exactly twice.
            # This also bounds every partial sum in a pairwise contraction.
            assert safe < 2**63
            num = np.einsum(*tensors,[],optimize='greedy')
            assert np.asarray(num).dtype==np.int64
            result += Q(int(num),den)*ca*cb*Q(3,12-E3)
    return result


def cases():
    a = ((0,0,0),0,1)
    x = ((0,0,0),1,2)
    y = ((0,0,0),0,2)
    b = ((0,0,1),0,1)
    c = ((1,0,0),1,2)
    d = ((0,1,0),0,2)
    out = ((0,-1,0),0,1)
    west = ((-1,0,0),0,1)
    far = ((0,0,3),0,1)
    other = ((0,0,6),0,1)
    diagonal = [(a,a,a),(a,a,x),(a,a,far),(a,far,other),
                (a,x,far),(a,x,c),(a,west,out),(a,y,out),(a,x,y)]
    return [(u,u) for u in diagonal]+[((a,x,y),(b,c,d)),((a,b,x),(c,y,d))]


def recover(n,s):
    # n is the number of plaquettes. Last two counts are ordered complementary
    # triples on the boundary of one cube, not diagonal terms.
    counts = [n,12*n,n*(n-13),comb(n,3)-n*(6*n-124+46+4)-8*n//3,
              n*(6*n-124),18*n,28*n,4*n,8*n//3,8*n//3,4*n]
    assert sum(counts[:9])==comb(n+2,3)
    wzw = sum(u*v for u,v in zip(counts,s))
    spectral = [(0,n*n),(32,n),(18,6*n),(26,18*n),(24,2*n*(n-13))]
    t2 = sum(Q(3*c,12-e) for e,c in spectral)/(4*n)
    t4 = wzw/(16*n)-t2*sum(Q(9*c,(12-e)**2) for e,c in spectral)/(4*n)
    vac2 = Q(-n,16)
    vac4 = -sum(Q(3*c,e) for e,c in spectral if e)/256 + Q(n*n,1024)
    assert t2-vac2==Q(-71,560)
    return t4-vac4


def main():
    s = []
    for i,(g,h) in enumerate(cases(),1):
        z = contracts(g,h)
        print('case',i,'WZW',z,flush=True)
        s.append(z)
    for side in (8,10,12,14):
        k = recover(3*side**3,s)
        print('side',side,'fourth coefficient',k, float(k))
        assert k==Q(-12097402853,150678528000)


if __name__=='__main__':
    main()
