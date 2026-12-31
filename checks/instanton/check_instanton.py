"""An integer enclosure for twice the limiting SU(2) electric action.

Additional floating-point checks test finite formulas. No uniform
asymptotic for the Wilson spectrum is inferred.
"""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import cos, cosh, exp, isqrt, pi, sinh, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import k1


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


# Fixed-point endpoints in units of 10**-60. All floors/ceilings are exact.
Q = 10**60


class Box:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        assert type(lo) is type(hi) is int and lo <= hi
        self.lo, self.hi = lo, hi

    @staticmethod
    def of(v):
        if isinstance(v, Box):
            return v
        assert type(v) is int
        return Box(v*Q, v*Q)

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __add__(self, v):
        v = Box.of(v)
        return Box(self.lo+v.lo, self.hi+v.hi)

    __radd__ = __add__

    def __sub__(self, v):
        return self + (-v)

    def __rsub__(self, v):
        return v + (-self)

    def __mul__(self, v):
        if type(v) is int:
            return Box(self.lo*v, self.hi*v) if v >= 0 else (-self)*(-v)
        numbers = (self.lo*v.lo, self.lo*v.hi, self.hi*v.lo, self.hi*v.hi)
        return Box(min(numbers)//Q, -((-max(numbers))//Q))

    __rmul__ = __mul__

    def __truediv__(self, v):
        if type(v) is int:
            assert v > 0
            return Box(self.lo//v, -((-self.hi)//v))
        assert v.lo > 0
        return self*Box(Q**2//v.hi, -((-Q**2)//v.lo))

    def root(self):
        assert self.lo >= 0
        return Box(isqrt(self.lo*Q), isqrt(self.hi*Q)+1)

    def widen(self, units):
        return Box(self.lo-units, self.hi+units)


def atan_inv(k):
    # Alternating series, with the first omitted term as a bound.
    assert k >= 2
    power = k
    j, out = 0, Box.of(0)
    while True:
        term = Box.of(1)/((2*j+1)*power)
        if term.hi <= 1:
            return out.widen(1)
        out += (-1)**j*term
        j += 1
        power *= k*k


PI = 16*atan_inv(5) - 4*atan_inv(239)


def exp_box(x):
    m = 0
    while max(abs(x.lo), abs(x.hi)) > Q//4:
        x = x/2
        m += 1
    out = Box.of(1)
    for j in range(42, 0, -1):
        out = 1 + out*x/j
    out = out.widen(1)
    for _ in range(m):
        out = out*out
    return out


def cos_box(x):
    m = 0
    while max(abs(x.lo), abs(x.hi)) > Q//4:
        x = x/2
        m += 1
    out = Box.of(1)
    xx = x*x
    for j in range(42, 0, -2):
        out = 1 - out*xx/(j*(j-1))
    out = out.widen(1)
    for _ in range(m):
        out = 2*out*out-1
    return out


def analytic_budgets():
    # Both Taylor series have degree 42 and argument of modulus <= 1/4.
    fact = 1
    for j in range(1, 44):
        fact *= j
    assert 2*Q < 4**43*fact
    assert PI.lo > 314*Q//100 and PI.hi < 315*Q//100
    assert exp_box(2*PI).lo > 500*Q
    h = Box.of(1)/5
    sig = (exp_box(h)-exp_box(-h))/2
    assert exp_box((2-sig)*PI).lo > 250*Q
    x = Fraction(1,250)
    assert 144*x*(1+4*x+x*x)/(1-x)**4 < Fraction(61,100)
    assert 144*Fraction(7**3,500**7)/(1-Fraction(8**3,7**3*500)) < Fraction(7,10**15)
    assert sum(144*j**3 for j in range(1,7)) < 10**5
    assert exp_box(16*PI).lo > 10**21*Q
    assert exp_box(Box.of(256)/5).lo > 10**21*Q
    assert (exp_box(Box.of(4))-exp_box(Box.of(-4))).lo > 50*Q


def interval_certificate():
    analytic_budgets()

    def ch(k):
        u = Box.of(k)/16
        return (exp_box(u)+exp_box(-u))/2

    mesh = [ch(k) for k in range(65)]

    def bessel(x):
        samples = [c*exp_box(-x*c) for c in mesh]
        return (samples[0]+2*sum(samples[1:]))/32

    coeffs = []
    for q in range(1,7):
        edge = 6//q
        shells = Counter(i*i+j*j for i,j in product(range(-edge,edge+1), repeat=2)
                         if i or j)
        acc = Box.of(0)
        for n, multiplicity in shells.items():
            a = 2*PI*Box.of(n).root()
            acc += multiplicity*a*bessel(q*a)
        coeffs.append(4*acc/q/PI)
    integral = Box.of(0)
    for j in range(256):
        z = cos_box((2*j+1)*PI/256)
        sin2 = 1-z*z
        terms = [c*(1-cos_box(q*PI*(1-z))) for q,c in enumerate(coeffs,1)]
        r = sum(terms)/PI/sin2
        integral += sin2*(1+r).root()
    answer = (PI*PI*(2*PI).root()*integral/256).widen(Q//10**11)
    assert answer.lo > 124637245548*Q//10**10
    assert answer.hi < 124637245549*Q//10**10
    scale = 10**14
    low = answer.lo*scale//Q
    high = -((-answer.hi*scale)//Q)
    print("Outward enclosure for twice the action:",
          f"[{low//scale}.{low%scale:014d}, {high//scale}.{high%scale:014d}]")


def mehler_checks():
    for w in (0., .05, .5, 1.2, 2.3):
        def k(m, u, v):
            if not w:
                return exp(-(u-v)**2/(2*m))/sqrt(2*pi*m)
            r = sinh(w)/sinh(m*w)
            return sqrt(r/(2*pi))*exp(-.5*r*(cosh(m*w)*(u*u+v*v)-2*u*v))
        for m in (2, 3, 7):
            for x,y in ((-.2, .7), (.5, -.3), (0.,0.)):
                value = quad(lambda z: k(m-1,x,z)*k(1,z,y), -np.inf, np.inf,
                             epsabs=2e-13, epsrel=1e-11)[0]
                np.testing.assert_allclose(value,k(m,x,y),atol=1e-12,rtol=3e-10)
            row = quad(lambda z: k(m,0,z), -np.inf, np.inf)[0]
            np.testing.assert_allclose(row,1/sqrt(cosh(m*w)),rtol=2e-10)
    print("Fixed-step Mehler kernels and free directions checked.")


def finite_dispersion():
    rng = np.random.default_rng(1081)
    for dims in ((3,4,5),(5,3,3),(6,6,6)):
        grid = np.asarray(list(product(*(range(m) for m in dims))))
        def total(theta):
            x = (2*pi*grid+theta)/dims
            return np.arccosh(1 + (1-np.cos(x)).sum(1)).sum()
        origin = total(0.)
        for theta in rng.uniform(-pi,pi,(40,3)):
            for i in range(3):
                axis = np.zeros(3)
                axis[i] = theta[i]
                assert total(theta) >= total(axis)-1e-11
                assert total(axis) >= origin

        # Compare a spatial twist to the extra-momentum log determinant.
        for t in (.32, .95, 2.31, pi):
            direct = total([2*t,0,0])-origin
            terms = []
            for j,kz in product(range(dims[1]),range(dims[2])):
                a = (1-cos(2*pi*j/dims[1]))+(1-cos(2*pi*kz/dims[2]))

                def f(p):
                    # p^2 change of variable suppresses the endpoint log.
                    w = 2*np.arcsinh(sqrt(.5*a+np.sin(p*p/2)**2))
                    return 2*p*np.log1p((np.sin(t)/sinh(dims[0]*w/2))**2)/pi
                terms.append(quad(f,0,sqrt(pi),epsabs=1e-12)[0])
            np.testing.assert_allclose(sum(terms),direct,atol=4e-10)

    for n in range(2,7):
        for p in range(n):
            d = min(sum(abs(a-b) for i,a in enumerate(v) for b in v[:i])
                    for v in product(range(-2,2), repeat=n) if sum(v) == -p)
            assert d == p*(n-p)
    print("Rectangular twists, determinant factors and integer windings checked.")


def independent_integral():
    # Use SciPy for comparison only, after the integer certificate.
    c = Counter(i*i+j*j for i,j in product(range(-7,8), repeat=2) if i or j)
    coeff = []
    for q in range(1,9):
        coeff.append(8*sum(w*sqrt(m)*k1(2*pi*q*sqrt(m))/q for m,w in c.items()))

    def u(t):
        return 4*t*(pi-t)/pi + sum(v*(1-cos(2*(i+1)*t)) for i,v in enumerate(coeff))
    x = 2*quad(lambda t:sqrt(2*u(t)),0,pi,epsabs=2e-12,epsrel=2e-12)[0]
    assert 12.4637245548 < x < 12.4637245549
    print(f"Independent quadrature {x:.12f}")


if __name__ == "__main__":
    interval_certificate()
    mehler_checks()
    finite_dispersion()
    independent_integral()
