"""Algebra tests for the weak-coupling spectrum manuscript. They do not certify analytic limits."""
from itertools import product, combinations
from fractions import Fraction
from math import pi
import numpy as np
import sympy as sp


def cells(n, k):
    for indices in combinations(range(4), k):
        spans = [range(n) if i in indices else range(1,n) for i in range(4)]
        for x in product(*spans):
            yield (x, indices)


def derivative(n, k):
    old = {cell:j for j,cell in enumerate(cells(n,k))}
    new = {cell:j for j,cell in enumerate(cells(n,k+1))}
    entries = {}
    for (x,idx),r in new.items():
        for h,i in enumerate(idx):
            for plus in [0,1]:
                y = list(x)
                y[i] += plus
                j = old.get((tuple(y),idx[:h]+idx[h+1:]))
                if j is not None:
                    entries[r,j] = (-1)**h*(2*plus-1)
    return sp.SparseMatrix(len(new),len(old),entries)


def hodge(n):
    d0,d1 = [derivative(n,k) for k in (0,1)]
    assert (d1*d0).is_zero_matrix
    L0 = d0.T*d0
    L1 = d0*d0.T + d1.T*d1
    labels=list(cells(n,1))
    lap=sp.zeros(len(labels))
    for r,(x,(i,)) in enumerate(labels):
        for c,(y,(j,)) in enumerate(labels):
            if i != j:
                continue
            diff=sum(abs(u-v) for u,v in zip(x,y))
            if diff==1:
                lap[r,c]=-1
            elif diff==0:
                lap[r,c]=8-int(x[i]==0)-int(x[i]==n-1)
    assert L1==lap
    G0,G1 = sp.Matrix(L0).inv(method='DM'),sp.Matrix(L1).inv(method='DM')
    P=sp.eye(len(labels))-d0*G0*d0.T
    C=G1-d0*G0**2*d0.T
    assert C==C.T and C==P*G1 and L1*C==P
    assert (d0.T*C).is_zero_matrix and C*d1.T*d1==P
    print(f'relative Hodge n={n}, vertices={d0.cols}, edges={d0.rows}, faces={d1.rows}, exact')


def ward(rng):
    largest = 0.0
    for _ in range(512):
        p=rng.uniform(-pi,pi,4)
        a=rng.normal(size=4)
        a[rng.integers(4)]=0
        t=rng.uniform(-0.35,0.35)
        q=np.expm1(1j*p)
        v=np.expm1(1j*(p+t*a))
        e=np.exp(0.5j*t*a)*np.sinc(t*a/(2*pi))
        Q=np.vdot(q,q).real
        V=np.vdot(v,v).real
        f=np.vdot(q,v/e)/Q
        S=np.linalg.qr(q[:,None],mode="complete")[0][:,1:]
        ES=e[:,None]*S
        curl=np.stack([v[i]*ES[j]-v[j]*ES[i] for i,j in combinations(range(4),2)])
        lhs=np.linalg.det(curl.conj().T@curl)/Q**3
        rhs=(V/Q)**2*abs(np.prod(e)*f)**2
        largest=max(largest,abs(lhs/rhs-1))
        assert abs(lhs-rhs)<2e-12*rhs
    print(f'flat determinant, 512 trials, max relative error {largest:.3g}')


def sphere():
    for k in range(16):
        c=Fraction(2,2*k+1)-Fraction(2,2*k+3)
        assert c/8 == Fraction(1,2*(2*k+1)*(2*k+3))
    print('small momentum angular constants k=0..15, exact')

def su2_coefficients():
    # Negative imaginary Pauli matrices. Test noncommuting signed face logs.
    t=sp.Symbol('t',real=True)
    g=sp.Matrix
    dirs=[g(v) for v in ((2,-3,1),(-4,0,3),(1,3,5),(-1,3,-2))]
    def mul(a,b):
        return (a[0]*b[0]-a[1].dot(b[1]),a[0]*b[1]+b[0]*a[1]+a[1].cross(b[1]))
    def coeff(zs):
        one=(sp.Integer(1),sp.zeros(3,1))
        zero=(sp.Integer(0),sp.zeros(3,1))
        poly=[one]+[zero]*4
        for z in zs:
            r=z.dot(z)
            q=[one,(0,z),(-r/2,zero[1]),(0,-r*z/6),(r**2/24,zero[1])]
            new=[]
            for k in range(5):
                terms=[mul(poly[i],q[k-i]) for i in range(k+1)]
                new.append((sum(w[0] for w in terms),sum((w[1] for w in terms),sp.zeros(3,1))))
            poly=new
        return [-p[0] for p in poly]
    zsum=sum(dirs,sp.zeros(3,1))
    comm=sum((a.cross(b) for a,b in combinations(dirs,2)),sp.zeros(3,1))
    c=coeff(dirs)
    assert c[2]==zsum.dot(zsum)/2 and c[3]==zsum.dot(comm)
    x,y,z=dirs[:3]
    a=x+t*z
    flat=coeff([a,y,-a,-y])
    assert all(sp.expand(flat[j])==0 for j in [1,2,3])
    assert sp.diff(flat[4],t).subs(t,0)==-4*z.dot(y.cross(y.cross(x)))
    print('SU(2) oriented plaquette V2,V3 and constant-direction derivative of V4, exact')


def circulation(rng):
    for R in (1,2,5,17,48):
        for _ in range(20):
            k=rng.uniform(-pi,pi,3)
            u=np.exp(-1j*k)
            a=np.array([sum(u[j]**n for n in range(R)) for j in range(2)])
            f=np.array([(1-u[1]**R)*a[0],(u[0]**R-1)*a[1],0j])
            v=np.zeros(3,complex)
            x=np.zeros(3,int)
            for axis,step in [(0,1),(1,1),(0,-1),(1,-1)]:
                for _ in range(R):
                    if step<0:
                        x[axis]-=1
                    v[axis]+=step*np.exp(-1j*np.dot(k,x))
                    if step>0:
                        x[axis]+=1
            assert not x.any()
            assert np.max(np.abs(f-v))<2e-11
            assert abs((u-1)@v)<2e-11
            om=2*np.arcsinh(np.linalg.norm(np.sin(k/2)))
            assert abs((2+np.sum(abs(u-1)**2)-2*np.exp(-om))/(2*np.sinh(om))-1)<3e-13
    print('100 oriented square path, divergence and time resolvent tests')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Please run without -O.')
    rng=np.random.default_rng(4661)
    hodge(2)
    hodge(3)
    ward(rng)
    sphere()
    su2_coefficients()
    circulation(rng)
