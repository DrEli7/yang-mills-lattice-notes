"""Rational bounds for 0 <= beta_p <= 3/5.

Use with certify_face.py, which also checks the common layer norm bounds.
The two calculations share the Bessel and moment enclosures, interval
machinery, outward rounding and hyperbolic sine bound.
"""
from certify_face import (
    Certificate, F, ZERO, bessel_ratios, root, up, show, sinh_hi
)

BMAX = F(3, 5)
ETA = F(1, 5)
P_CAP = F(".1666")
R_CAP = F(".03955")
T_CAP = F(".1615")
Q_INTERCEPT, Q_SLOPE = F(".0786"), F(".0030")
S_INTERCEPT, S_SLOPE = F(".0805"), F(".0028")
QS_CAP = F(".0844")
KAPPA = F(".108")


def q_cap(length):
    return min(QS_CAP, Q_INTERCEPT+Q_SLOPE*(3-length))


def s_cap(length):
    return min(QS_CAP, S_INTERCEPT+S_SLOPE*(3-length))


def pair_gradient(a, c):
    """Both external lengths are bounded from below by the arguments."""
    u=max(ZERO,max(a,c)-BMAX)
    v=max(ZERO,min(a,c)-BMAX)
    den=(3+KAPPA*v*v)*(4+u*u/(6+u*u/8))
    return root(BMAX*BMAX/den)


def check_poincare_identity():
    """Check both comparison quotients by exact polynomial interpolation.

    After multiplying the difference by D = 1-u^2 the bidegree is at
    most (6,4) in (u,t), so a 7-by-5 grid determines the polynomial.
    The derivatives here are logarithmic derivatives of the trial
    functions. This test covers both choices of the quadratic term.
    """
    for angular, c in [(True, F(1,5)), (False, F(2,5))]:
        for delta in [ZERO, F(1,75)]:
            for i in range(-3,4):
                u = F(i,4)
                D = 1-u*u
                for t in range(5):
                    grad = -c*t+2*delta*t*t*u
                    deriv = 2*delta*t*t
                    if angular:
                        grad -= u/D
                        deriv -= (1+u*u)/(D*D)
                        drift, potential = 3*u-t*D, 2/D
                    else:
                        drift, potential = 5*u-t*D, 3+2*t*u
                    raw = -D*(deriv+grad*grad)+drift*grad+potential
                    bound = ((c-c*c-2*delta)*D+10*delta*u*u
                             -(2-4*c)*delta*t*u*D-4*delta**2*t*t*u*u*D)
                    assert D*(raw-3-t*t*bound) == 0


class Sharper(Certificate):
    def directional_side(self,z,P,Q,L):
        X=P[0]
        _,p,e,e0,m,_=Q
        _,R=self.env[z]
        # L bounds 1/(1-||m_X|| ||m_Y||). It only multiplies the axial
        # degree-one direction and the harmonics of degree at least two.
        v_par=min(X.V,1+3*X.high[2]-4*X.low[1]**2)
        assert v_par >= 0
        A=up((1+e0+m*(2*p+e0)*e0)*max(X.V,L*v_par)
             +L*(p*X.C+p*p*m*X.B))
        M=up(m*X.W*R[2]*L)
        O2=up(R[2]*(X.J+m*(p*X.T+e*X.U))**2*L*L)
        eig=(A+M+root((A-M)**2+4*O2))/2
        out=up(eig+L*m*X.even*(R[3]+R[4]))
        if z==2:
            weight=1-ETA*(X.high[1]/self.u[1])**2
            assert weight >= 1-ETA > 0
            out=up(out*(1-ETA)/weight)
        return out

    def verify_case(self,k,l,z,depth_limit=18):
        """Closed dyadic rectangles, always testing both children of a split."""
        assert (k,l,z) in [(1,1,0),(1,1,1),(1,1,2),(1,2,1),(1,3,0)]
        assert self.beta==BMAX and self.field==3
        nodes=0
        depths=0

        def visit(d,e,i,j):
            nonlocal nodes, depths
            nodes+=1
            depths=max(depths,d,e)
            if (k,l,z)==(1,1,0):
                if pair_gradient(F(3*i,2**d),F(3*j,2**e))<=P_CAP:
                    return
                target=P_CAP
            elif z==2:
                target=R_CAP
            elif l==3:
                target=T_CAP
            elif l==1:
                target=q_cap(min(F(3*(i+1),2**d),F(3*(j+1),2**e)))
            else:
                target=s_cap(F(3*(i+1),2**d))
            P=self.params(z,k,d,i)
            Q=self.params(z,l,e,j)
            Z=1-P[-1]*Q[-1]
            assert Z>0
            L=up(1/Z)
            a=self.directional_side(z,P,Q,L)
            b=self.directional_side(z,Q,P,L)
            value=up(self.env[z][0][1]*root(a*b))
            if value<=target:
                return
            if min(d,e)>=depth_limit:
                raise AssertionError((k,l,z,show(value),show(target),d,e,i,j))
            if d<=e:
                visit(d+1,e,i*2,j)
                visit(d+1,e,i*2+1,j)
            else:
                visit(d,e+1,i,j*2)
                visit(d,e+1,i,j*2+1)
        visit(0,0,0,0)
        print(f"  k={k} l={l} z={z}: {nodes} nodes, depth {depths}",flush=True)


def corner_test(c,p,q,s,t,h):
    """Single-coordinate/high-order Schur complement with projection loss."""
    assert 0<=c<1 and 0<p<1 and 0<q<1 and 0<s<1 and 0<t<1
    d=t*t
    theta=3*p*p/4
    a=2+2*p+2*q*(1-p)
    gamma=4-a
    assert gamma>h>F(5,6)
    delta=1-h*(1+c)-d
    assert delta>0
    k=1-delta/(a*(1+c))
    assert 0<k<1
    assert (gamma-h)*h > k*(1-theta-(1-d)**2/(1+c)**2)
    assert gamma-h > k*(2*(c+d)/(1+c)-1)
    loss=d+theta*c+3*(1-theta)*s*s+3*p**3/4-(c+d)**2/(1+c)
    reserve=delta*(gamma-h)-k*loss
    assert loss>=0 and reserve>0
    return reserve


def check_cells(h,nbins=120):
    """Stratify by the minimum length of the four external fields."""
    assert ETA==F(1,5)
    y=1/(1-ETA)
    U=bessel_ratios(5*BMAX)[1][1]
    res=[]
    for i in range(nbins):
        lo=F(3*i,nbins)
        hi=F(3*(i+1),nbins)
        x=bessel_ratios(hi)[1][1]/U
        assert 0<=x<=1
        g=(1-ETA*x*x)*y +2*x
        lam=(g-y+root((g-y)**2+12*y))/2
        c=R_CAP*lam
        p=min(P_CAP,pair_gradient(lo,lo))
        res.append(corner_test(c,p,q_cap(lo),s_cap(lo),T_CAP,h))
    print("Field bins",nbins,"minimum reserve >=",show(min(res),9),
          "in bin",res.index(min(res)))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE")
    check_poincare_identity()
    t=6*BMAX
    assert t==F(18,5)
    assert F(4,27)<F(39,100)**2
    assert F(2,15)-F(6,375)*t*F(39,100)-t*t/(75**2)>KAPPA
    c=Sharper(BMAX)
    for k,l,z in [(1,1,0),(1,1,1),(1,1,2),(1,2,1),(1,3,0)]:
        c.verify_case(k,l,z)
    assert 6*P_CAP<1
    h=F(".8338")
    check_cells(h)
    gap=6*h-5
    mass=F(".026")
    assert (12*P_CAP*sinh_hi(mass))**2 < gap
    print("beta <=",BMAX,"p <=",P_CAP,"face gap >=",h,"heat-bath gap >=",gap)
    print("Transfer mass >",mass,"and 6p < 1")


if __name__=="__main__":
    main()
