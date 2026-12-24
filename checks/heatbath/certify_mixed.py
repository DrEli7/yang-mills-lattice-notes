"""Four-link certificates at b = 3/5, 5/8 and 63/100.

The input fields are continuous. Dyadic rectangles cover the harmonic
estimates for q, r, s. The singleton versus triple estimate uses Bernstein
polynomials, then a triangular array of intervals tests the mixed term.
See notes/heatbath.tex for the analytic reductions.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb, factorial

from certify_extension import ETA, Sharper
from certify_face import N, ZERO, bessel_ratios, down, root, show, sinh_hi, tail, up

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE")


@dataclass(frozen=True)
class Row:
    b: F
    cap: F
    q0: F
    q1: F
    s0: F
    s1: F
    r: F
    h: F
    mass: F

    @property
    def field(self):
        return 5*self.b

    def p(self, length):
        y = max(ZERO, length-self.b)
        return self.b/(4+y*y/(6+y*y/8))

    def q(self, length):
        return min(self.cap, self.q0+self.q1*(self.field-length))

    def s(self, length):
        return min(self.cap, self.s0+self.s1*(self.field-length))


ROWS = (
    Row(*map(F, (".60", ".0844", ".0786", ".0030", ".0805", ".0028",
                 ".03955", ".848", ".164"))),
    Row(*map(F, (".625", ".0905", ".0853", ".0025", ".0867", ".0028",
                 ".04312", ".836", ".067"))),
    Row(*map(F, (".63", ".0915", ".08655", ".0026", ".08785", ".00275",
                 ".04375", ".834", ".033"))),
)
B_MAX = F(63, 100)
TILT = F(".264")
NU = F(1, 8)
TAU = F(".45")
U_MAX = F(1, 5)
W_MAX = F(".338")
V_MAX = F(".103")
REMAINDER = F(".0005")
C_UPPER = F("2.06")
# (lower u, upper u, lower u^(2/3), lower W)
BANDS = (
    (ZERO, F(".155"), ZERO, F(2, 9)),
    (F(".155"), F(".18"), F(".288"), F(".302")),
    (F(".18"), F(".19"), F(".318"), F(".313")),
    (F(".19"), U_MAX, F(".33"), F(".32")),
)


def bernstein_minimum(poly, radius, pieces=16):
    """Minimum Bernstein coefficient on equal subintervals of [-radius,radius].

    Input coefficients are in ascending powers. Substitute y = x + width*t
    and convert the power coefficients of t into degree-n Bernstein form.
    """
    n = len(poly)-1
    width = 2*radius/pieces
    coefficients = []
    for i in range(pieces):
        x = -radius+i*width
        power = [width**j*sum(comb(k, j)*x**(k-j)*poly[k] for k in range(j, n+1))
                 for j in range(n+1)]
        for k in range(n+1):
            coefficients.append(sum(power[j]*F(comb(k, j), comb(n, j))
                                    for j in range(k+1)))
    return min(coefficients)


def polynomial_pair(w, v, s, s_max):
    """Lower and upper comparison margins for F C(4u) versus exp(y)."""
    prior = [1-4*w*s, 1-4*v*s, w, v/2]
    lower = [-F(".806")/factorial(j) for j in range(7)]
    lower[0] -= F(".806")/5000
    upper = [F("1.0308")/factorial(j) for j in range(6)]
    for j, coefficient in enumerate(prior):
        lower[j] += (1+2*s)*coefficient
        upper[j] -= (1+C_UPPER*s)*coefficient
    lower[0] -= (1+2*s)*REMAINDER
    upper[0] -= (1+C_UPPER*s)*REMAINDER
    # Replace the upper quadratic in s by its tangent at s_max.
    upper[0] -= 4*C_UPPER*w*(s-s_max)**2
    upper[1] -= 4*C_UPPER*v*(s-s_max)**2
    return lower, upper


def harmonic_tail(argument, count, first):
    """Bound the sum of (n+1)^2 s_n(argument)^count for n >= first."""
    assert 1 <= first <= N
    high = bessel_ratios(argument)[1]
    return (sum((n+1)**2*high[n]**count for n in range(first, N))
            + tail(high, argument, count))


def check_tilt():
    """Prove a uniform covariance factor for the product of three spins."""
    cert = Sharper(B_MAX)
    field = cert.field
    assert cert.u[1]**3 <= U_MAX
    assert F(3, 4)*cert.ratios[2]**3 <= W_MAX
    assert cert.ratios[3]**3 <= V_MAX
    assert harmonic_tail(field, 3, 4) <= REMAINDER
    for i in range(128):
        x, y = field*i/128, field*(i+1)/128
        # r3/r2 = (6+t r3)/(8+t r4), bounded by recurrence and monotonicity.
        numerator = 6+y*y/(8+y*y/(10+y*y/12))
        denominator = 8+x*x/(10+x*x/12)
        assert numerator/denominator <= F(4, 5)

    # C(4u) starts with 1+2u^2. P5 <= exp <= P6+1/5000 for |y| <= 4/5.
    assert 2/(1-4*U_MAX**2/6) <= C_UPPER
    assert 3*(4*U_MAX)**7/factorial(7) < F(1, 5000)
    assert F(4, 3)*W_MAX < F(".451") <= F(2, 3)*(1-F(2, 3)*U_MAX**2)**2
    v = cert.v
    prior_tail = harmonic_tail(field, 3, 3)
    reference_tail = harmonic_tail(4*U_MAX, 1, 3)
    z_min = 1-4*U_MAX*v[1]-9*F(".451")*U_MAX**2*v[2]-prior_tail*v[3]
    assert z_min > 0
    previous = ZERO
    for lo, hi, power, w in BANDS:
        assert previous == lo < hi <= U_MAX
        previous = hi
        assert 0 <= power and power**3 <= lo**2
        q = F(2, 3)
        for _ in range(10):
            q = max(q, down(F(2, 3)+F(7, 15)*power*q*q))
        assert 0 < w <= F(3, 4)*q**3 and w <= W_MAX
        v_min = F(3, 4)**3*(F(4, 3)*w)**2
        assert 0 < v_min <= V_MAX and w > 4*hi*V_MAX
        corners = product((w, W_MAX), (v_min, V_MAX), (lo**2, hi**2))
        margin = min(bernstein_minimum(poly, 4*hi)
                     for W, V, s in corners
                     for poly in polynomial_pair(W, V, s, hi**2))
        assert margin > 0, (lo, hi, margin)
        error = (4*F(2, 3)*hi**3*v[1]+9*(F(2, 3)-F(4, 3)*w)*hi**2*v[2]
                 + (prior_tail+reference_tail)*v[3])
        assert 0 < error < F(".006")*z_min
        print(f"  u in [{lo}, {hi}], minimum Bernstein coefficient"
              f" >= {show(margin, 9)}")
    assert previous == U_MAX
    assert F(".806")*F(".994") > F(".8")
    assert F("1.0308")*F("1.006") < F("1.037")
    assert F("1.837")/8+F(".237")*root(F(1, 12))/2 < TILT
    print("Z >=", show(z_min, 9), "and |Z0/Z - 1| < 0.006")


def check_rectangle(row, cert, length, z, depth_limit=14):
    """Prove q, weighted r or s for the retained sizes (1,length)."""
    assert cert.beta == row.b and cert.field == row.field
    assert (length, z) in ((1, 1), (1, 2), (2, 1))
    # (depth, index) on each axis. The first axis is a singleton.
    todo = [(0, 0, 0, 0)]
    area = ZERO
    nodes = depth = 0
    while todo:
        d, i, e, j = todo.pop()
        nodes += 1
        depth = max(depth, d, e)
        right = row.field*(i+1)/2**d
        if z == 2:
            target = row.r
        elif length == 1:
            target = row.q(min(right, row.field*(j+1)/2**e))
        else:
            target = row.s(right)
        x = cert.params(z, 1, d, i)
        y = cert.params(z, length, e, j)
        denominator = 1-x[-1]*y[-1]
        assert denominator > 0
        scale = up(1/denominator)
        a = cert.directional_side(z, x, y, scale)
        b = cert.directional_side(z, y, x, scale)
        bound = up(cert.env[z][0][1]*root(a*b))
        if bound <= target:
            area += F(1, 2**(d+e))
        elif min(d, e) >= depth_limit:
            raise AssertionError((length, z, d, i, e, j, bound, target))
        elif d <= e:
            todo.extend([(d+1, 2*i, e, j), (d+1, 2*i+1, e, j)])
        else:
            todo.extend([(d, i, e+1, 2*j), (d, i, e+1, 2*j+1)])
    assert area == 1
    print(f"  k=1 l={length} z={z}: {nodes} nodes, depth {depth}", flush=True)


@dataclass(frozen=True)
class Cell:
    p: F
    q: F
    s: F
    c0: F
    H: F
    d: F


def cells(row, nbins):
    """Enclose costs on closed bins. Monotonicity fixes the endpoint used."""
    assert ETA == F(1, 5) and nbins > 0
    assert row.q1 >= 0 and row.s1 >= 0 and row.r > 0
    U = bessel_ratios(row.field)[1][1]
    Y = 1/(1-ETA)
    out = []
    for i in range(nbins):
        lo, hi = row.field*i/nbins, row.field*(i+1)/nbins
        x = bessel_ratios(hi)[1][1]/U
        assert 0 <= x <= 1
        g = Y*(1-ETA*x*x)+2*x
        c0 = row.r*(g-Y+root((g-Y)**2+12*Y))/2
        H = 3*row.r*Y*(1-ETA*x*x)/(3-2*x)
        p, q, s = row.p(lo), row.q(lo), row.s(lo)
        assert 0 < p < 1 and 0 < q < 1 and 0 < s < 1
        out.append(Cell(p, q, s, c0, H, TILT*row.b*p))
    return out


def check_mixed(row, nbins=120):
    """One test per ordered pair of minimum-field and single-field bins."""
    assert 0 < TAU < 1
    bins = cells(row, nbins)
    h = row.h
    margins = []
    for i, common in enumerate(bins):
        p, q, c0 = common.p, common.q, common.c0
        a = 2+2*p+2*q*(1-p)
        gamma, theta = 4-a, 3*p*p/4
        delta = 1-h*(1+c0)-common.d
        k = 1-delta/(a*(1+c0))
        assert 0 < c0 < 1 and gamma > h > F(5, 6)
        assert delta > 0 and 0 < k < 1
        A = h*(gamma-h)+k*(theta-2*NU+NU**2)
        D = gamma-h+k*(1-2*NU)
        E = 3*k*(1-theta)
        assert A > 0 and D > 0 and E > 0
        base = (1-h)*(gamma-h)-k*(3*p**3/4+NU**2)
        for j in range(i, nbins):
            single = bins[j]
            c = (1-TAU)*c0+TAU*single.H
            margins.append((base-A*c-D*single.d-E*single.s**2, i, j))
    assert len(margins) == nbins*(nbins+1)//2
    margin, i, j = min(margins)
    assert margin > 0, (margin, i, j)
    print(f"  {len(margins)} bin pairs, minimum reserve >= {show(margin, 9)}"
          f" at ({i}, {j})")
    return margin


def check_mass(row):
    p = row.b/4
    gap = 6*row.h-5
    assert 0 < p and 6*p < 1 and row.mass > 0
    assert (12*p*sinh_hi(row.mass))**2 < gap
    print(f"  p <= {p}, face gap >= {row.h}, heat-bath gap >= {gap},"
          f" transfer mass > {row.mass}")


def main():
    check_tilt()
    for row in ROWS:
        assert 0 < row.b <= B_MAX
        print("beta <=", row.b, flush=True)
        cert = Sharper(row.b)
        for length, z in [(1, 1), (1, 2), (2, 1)]:
            check_rectangle(row, cert, length, z)
        check_mixed(row)
        check_mass(row)
        cert.end.cache_clear()
        cert.params.cache_clear()


if __name__ == "__main__":
    main()
