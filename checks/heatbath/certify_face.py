"""Uniform plaquette certificate for Wilson SU(2), four Euclidean dimensions.
Python >= 3.10, only stdlib. No unverified floating-point bound is used.
Run with python -B certify_face.py. The smaller rows use the same proof.
"""
from math import factorial, isqrt
from functools import lru_cache
from fractions import Fraction as F

SCALE = 10**12
N = 10
ZERO = F(0)
ONE = F(1)
WEIGHT = F(3, 5)


def up(x):
    return F(-(-x.numerator * SCALE // x.denominator), SCALE)


def down(x):
    return F(x.numerator * SCALE // x.denominator, SCALE)


def root(x):
    """Upper bound on sqrt(x) for a nonnegative rational."""
    assert x >= 0
    m = isqrt(x.numerator * SCALE**2 // x.denominator)
    return F(m + (m*m*x.denominator < x.numerator*SCALE**2), SCALE)


def show(x, digits=7):
    # Display only. The caller chooses the direction of rounding.
    m = x.numerator * 10**digits // x.denominator
    return f"{m // 10**digits}.{m % 10**digits:0{digits}d}"


def span(a, b):
    return max(abs(a), abs(b))


def bessel(i, x):
    """Bracket I_i(x)/(x/2)^i including x=0."""
    t = F(1, factorial(i))
    total = t
    for j in range(1, 16):
        t *= x*x/(4*j*(i+j))
        total += t
    r = x*x/(4*16*(i+16))
    assert 0 <= r < 1
    return total, total + t*r/(1-r)


@lru_cache(None)
def bessel_ratios(x):
    """s_n=I_{n+1}/I_1 at a given argument, outward rounded."""
    bot, top = bessel(1, x)
    lo = [ONE]
    hi = [ONE]
    for n in range(1, N+1):
        a, b = bessel(n+1, x)
        lo.append(down((x/2)**n * a/top))
        hi.append(up((x/2)**n * b/bot))
    return tuple(lo), tuple(hi)


def tail(u, B, k):
    """Sum_{n>=N} (n+1)^2 s_n(B)^k, using Bessel recurrence."""
    r = F((N+2)**2, (N+1)**2)*(B/(2*(N+2)))**k
    assert r < 1
    return up((N+1)**2*u[N]**k/(1-r))


class Endpoint:
    def __init__(self, low, high, even):
        self.low = low
        self.high = high
        self.even = even
        # Moments of the axial coordinate of a product of k spins.
        a,b,c,d = low[1:5]
        A,B,C,D = high[1:5]
        l2, h2 = (1+3*b)/4, (1+3*B)/4
        l3, h3 = (a+c)/2, (A+C)/2
        l4, h4 = (2+9*b+5*d)/16, (2+9*B+5*D)/16
        self.V = 1-b
        self.W = up(max(16*(h4-l2*l2), 8*(h2-l4),
                        F(8,5)*(1-2*l2+h4)))
        self.J = up(max(8*span(l3-A*h2, h3-a*l2),
                        2*root(F(24))*(A-l3)/3))
        c1 = span(l3-2*A*h2+a**3, h3-2*a*l2+A**3)
        c2 = (A-l3)/3
        c3 = span(a*l2-h3,A*h2-l3)/3
        self.C = 4*root(max(c1,c2)**2+c3**2)
        m4 = max(h4,h2-l4,(1-2*l2+h4)/5)
        n4 = max(h4-4*a*l3+6*A*A*h2-3*a**4,
                 h2-l4-2*a*(a-h3)+A*A*(1-l2),
                 (1-2*l2+h4)/5)
        self.B = min(self.V,4*root(m4*n4))
        self.T = root(self.B*self.W)
        self.U = root(self.V*self.W)
        self.weight2 = 1-WEIGHT*A*A


class Certificate:
    def __init__(self, beta):
        self.beta = beta
        self.field = 5*beta
        self.u = bessel_ratios(self.field)[1]
        self.v = bessel_ratios(beta)[1]
        assert bessel_ratios(beta)[0][1] > 0
        assert bessel_ratios(self.field)[0][1] > 0
        # Upper bounds on s_n(t)/s_1(t)^n throughout 0 <= t <= field.
        ratios = [ONE]*(N+1)
        b = self.field
        for j in range(2, N+1):
            vals = []
            for i in range(32):
                x, y = b*i/32, b*(i+1)/32
                # r_k(t)=I_{k+1}/I_k,  t/(2(k+1)+t^2/(2(k+2))) <= r_k <= t/(2(k+1)).
                # A second iteration gives a sharper upper bound on r_2.
                r2 = y/(6+y*y/(8+y*y/10))
                rj1 = x/(2*(j+2)+x*x/(2*(j+3)))
                vals.append((4+y*r2)/(2*(j+1)+x*rj1))
            ratios[j] = up(ratios[j-1]*min(ONE,max(vals)))
        self.ratios = ratios
        self.env = {}
        for z in range(3):
            # a_n = v_n u_n^z, with actual missing fields replaced by their maxima.
            L = [up(self.v[n]*self.u[n]**z) for n in range(N+1)]
            R = [ZERO]+[up(self.v[n]/bessel_ratios(beta)[0][1]*
                             (self.u[n]/bessel_ratios(self.field)[0][1])**z)
                        for n in range(1,N+1)]
            self.env[z] = L,R
        self.floor = 1-WEIGHT*self.u[1]**2
        assert WEIGHT*self.u[1]**2 <= F(1,2)

    @lru_cache(None)
    def end(self, k, depth, i):
        # k=1: field length. k=2,3: product of first moment lengths.
        f = F(i,2**depth)
        g = F(i+1,2**depth)
        if k==1:
            lo = bessel_ratios(self.field*f)[0]
            hi = bessel_ratios(self.field*g)[1]
        else:
            a = self.u[1]**k*f
            b = self.u[1]**k*g
            lo = [ONE]+[down(F(2**n,factorial(n+1))**k*a**n)
                       for n in range(1,N+1)]
            hi = [ONE]+[up(min(self.u[n]**k,self.ratios[n]**k*b**n))
                       for n in range(1,N+1)]
        assert all(x<=y for x,y in zip(lo,hi))
        even = up(1+sum((n+1)**2*hi[n] for n in range(2,N,2))+
                  tail(self.u,self.field,k))
        return Endpoint(lo,hi,even)

    @lru_cache(None)
    def params(self, z, k, depth, i):
        X = self.end(k,depth,i)
        L,_ = self.env[z]
        a = X.high
        rem = tail(self.u,self.field,k)
        # K on the other spin, after this one is averaged.
        p = 4*L[1]*a[1]
        r = sum((n+1)**2*L[n]*a[n] for n in range(3,N))+rem
        e = up(9*L[2]*a[2]+r)
        e0 = up(3*L[2]*a[2]+r)
        m = up(1/(1-p-e0))
        assert 1-p-e0 > 0
        mean = root(sum((n+1)**2*L[n]*a[n]**2 for n in range(1,N))+rem)
        return X,p,e,e0,m,mean

    def side(self, z, P, Q):
        X = P[0]
        _,p,e,e0,m,_ = Q
        _,R = self.env[z]
        # Eigenvalue upper bound for degree 1 and degree 2 blocks.
        A = up((1+e0+m*(2*p+e0)*e0)*X.V + p*X.C + p*p*m*X.B)
        M = up(m*X.W*R[2])
        O2 = up(R[2]*(X.J+m*(p*X.T+e*X.U))**2)
        eig = (A+M+root((A-M)**2+4*O2))/2
        out = up(eig+m*X.even*(R[3]+R[4]))
        if z==2:
            out = up(out*self.floor/X.weight2)
        return out

    def enclosure(self,z,k,l,d,e,i,j):
        P = self.params(z,k,d,i)
        Q = self.params(z,l,e,j)
        a = self.side(z,P,Q)
        b = self.side(z,Q,P)
        Z = 1-P[-1]*Q[-1]
        assert Z > 0
        return up(self.env[z][0][1]*root(a*b)/Z)

    def prove_pair(self,k,l,z,target,maximum=14):
        # Cover the full rectangle, splitting only cells still undecided.
        cells=0
        def visit(d,e,i,j):
            nonlocal cells
            cells+=1
            value=self.enclosure(z,k,l,d,e,i,j)
            if value <= target:
                return value
            if min(d,e)>=maximum:
                raise AssertionError((k,l,z,show(value),show(target),d,e,i,j))
            if d<=e:
                return max(visit(d+1,e,i*2,j),visit(d+1,e,i*2+1,j))
            return max(visit(d,e+1,i,j*2),visit(d,e+1,i,j*2+1))
        best=visit(0,0,0,0)
        print(f"  k={k} l={l} z={z}  <= {show(target)}   tree nodes {cells}",flush=True)
        assert best<=target
        return best

def operator_bound(C, cap):
    """Schur test for C^T C with a strictly positive rational vector."""
    n=len(C)
    v=[ONE]*n
    for _ in range(60):
        w=[sum(C[j][k]*v[k] for k in range(n)) for j in range(n)]
        y=[sum(C[k][j]*w[k] for k in range(n)) for j in range(n)]
        if all(a < cap**2*b for a,b in zip(y,v)):
            return
        v=[up(a/max(y))+F(1,10**10) for a in y]
    raise AssertionError("matrix norm check failed")


def sinh_hi(x):
    assert x>=0
    t=total=x
    for j in range(1,19):
        t*=x*x/((2*j)*(2*j+1))
        total+=t
    r=x*x/(38*39)
    assert r < 1
    return total + t*r/(1-r)


def check(beta,q,r,s,t,h,mass):
    print("beta <=",beta,flush=True)
    ctest=Certificate(beta)
    for k,l,z,a in [(1,1,1,q),(1,1,2,r),(1,2,1,s),(1,3,0,t)]:
        ctest.prove_pair(k,l,z,a)
    p=root(beta*beta/12)
    w=root(s*s+p*p+q*q)
    z0=1+3*p
    gamma=down(4-(z0+root(z0*z0+8*(1-p)*(1+4*q+w)))/2)
    theta=3*p*p/4
    c=3*r
    d=t*t
    assert c<1 and d<1 and gamma>h>F(5,6)
    assert (gamma-h)*h+theta > 1-(1-d)**2/(1+c)**2
    assert gamma-h+1 > 2*(c+d)/(1+c)
    loss=d+theta*c+3*(1-theta)*s*s+3*p**3/4-(c+d)**2/(1+c)
    reserve=(1-h*(1+c)-d)*(gamma-h)-loss
    assert reserve>0 and 1-h*(1+c)-d>0
    gap=6*h-5
    assert (12*p*sinh_hi(mass))**2 < gap
    print("  gamma >=",show(gamma),"determinant reserve >=",show(reserve))
    print("  g_face >=",h,"g_box >=",gap,"transfer mass >",mass,flush=True)
    ctest.end.cache_clear()
    ctest.params.cache_clear()


ROWS = [
    # beta max, q, r (after weighting), s, t, h, mass
    (".10",".005",".0011",".005",".026",".995","1.76"),
    (".20",".013",".0031",".013",".051",".984","1.12"),
    (".30",".027",".0091",".027",".076",".958",".75"),
    (".40",".045",".0171",".045",".102",".922",".50"),
    (".45",".054",".0221",".054",".116",".900",".39"),
    (".50",".064",".0281",".064",".130",".875",".28"),
    (".55",".075",".0351",".075",".149",".845",".138"),
    (".56",".077",".0361",".0775",".1525",".8395",".098"),
    (".57",".0786",".03735",".0794",".1558",".83425",".037")
]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE")
    A=[[F(0) if i>=j else F(4) if i//2==j//2 else F(2)
        for j in range(6)] for i in range(6)]
    a=F("8.1")
    b=F("4.9")
    assert b*b >= 24
    operator_bound(A,a)
    operator_bound([[a,b,2],[0,6,b],[0,0,a]],F(12))
    print("Layer norms < 8.1 and < 12")
    for row in ROWS:
        check(*map(F,row))
    print("All rational inequalities passed.")


if __name__=="__main__":
    main()
