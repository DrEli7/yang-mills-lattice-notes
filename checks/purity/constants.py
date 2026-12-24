"""Rational certificates for the 4D directional purity criterion.

No floating-point number is used in a logical comparison.
"""

from fractions import Fraction as Q
from math import factorial


PREC = 10**22
TERMS = 40


def enclosing(z):
    n = z.numerator * PREC // z.denominator
    return Q(n, PREC), Q(n + 1, PREC)


def log_small(y):
    assert 1 <= y <= 2
    v = (y - 1) / (y + 1)
    s = 2 * sum(v**k / k for k in range(1, 2 * TERMS, 2))
    p = 2 * TERMS + 1
    return enclosing(s)[0], enclosing(s + 2 * v**p / (p * (1 - v*v)))[1]


def log(y):
    y = Q(y)
    if y < 1:
        assert y > 0
        lo, hi = log(1/y)
        return -hi, -lo
    k = 0
    while y >= 2:
        y /= 2
        k += 1
    a, b = log_small(y)
    c, d = log_small(Q(2))
    return a + k*c, b + k*d


def exp_hi(y):
    assert 0 <= y < TERMS + 1
    s = sum(y**k / factorial(k) for k in range(TERMS))
    return enclosing(s + y**TERMS / factorial(TERMS) / (1-y/(TERMS+1)))[1]


def pow01(x, r):
    assert 0 < x < 1 and r > 0
    n, d = r.numerator, r.denominator
    a, b = 0, PREC
    target = x**n
    while b-a > 1:
        m = (a+b)//2
        if Q(m, PREC)**d > target:
            b = m
        else:
            a = m
    lo, hi = Q(a, PREC), Q(b, PREC)
    assert lo**d <= target < hi**d
    return lo, hi


def doubling():
    x = t = Q(1, 50)
    for _ in range(3):
        assert 0 < x < 1
        x = (4*x + 3*x*x)/(2 - x*x)
    assert Q(".17866") < x < Q(".17867") < 9*t
    z = x*x/(2-x*x)
    assert Q("40.5499") < z/t**2 < Q("40.5500") < 41
    print("Rational doubling bound, endpoint constant", float(z/t**2))


def wider_window():
    y = (1+(exp_hi(Q(".1"))-1)**2)**2 - 1
    assert y < Q(".0223")
    for x, cap in [(Q(".0223"), Q(".021")), (Q(".021"), Q(".02"))]:
        for _ in range(3):
            x = (4*x+3*x*x)/(2-x*x)
            assert x < 1
        assert x*x/(2-x*x) < cap
    print("The wider thermal window enters the rational range after two doublings.")


def drift():
    r = Q(44, 25)
    a, b, m = Q(".020934"), Q(".023"), Q(".004")
    lam = Q(1, 10**6)
    low, high = pow01(a, r)
    p, q = pow01(a, r - 1)
    B_lo = 1/(1+a) - 4*q/(1+low)
    B_hi = 1/(1+a) - 4*p/(1+high)
    assert 0 < B_lo < B_hi
    phi_lo = 3*log(1+a)[0]/a - B_hi*log(1/a)[1]
    phi_hi = 3*log(1+a)[1]/a - B_lo*log(1/a)[0]
    assert Q("-.000113") < phi_lo <= phi_hi < Q("-.000112")
    w1, w2 = pow01(a, r/2)
    g_lo = 2*log(1+w1)[0] - log(1+high)[1]
    g_hi = 2*log(1+w2)[1] - log(1+low)[0]
    assert Q(".0643933") < g_lo <= g_hi < Q(".0643934")
    assert (r-1-high)/(1+high)**2 > Q(".75")
    assert log(1/a)[0] > Q("3.8") > Q("2.5")*(1+a)**2
    p = pow01(b, r-1)[1]
    assert r/(1+b)-r*p > Q("1.5")
    assert r*r*p*log(1/b)[1] < Q(".7")
    assert log(1/m)[1]**2 < 32
    assert (r-1)*log(Q(1)/Q(".03"))[0] > 1
    assert 5*lam*r*a < Q("1.5")*(b-a)
    assert (1+Q("1.5")*lam)**3 < 1+5*lam
    assert 5*r/Q("1.5") < 6
    assert 7*r + 16*Q("1.004")*r + 7*Q(".7") + 4*Q("1.004")*Q("4.2") < 70
    assert 70*lam/r < Q(".00004")
    print("Drift at a_*:", float(phi_hi), "initial logarithm:", float(g_lo))
    assert (1+2*lam)**3*Q(".06439") < Q(".064391") < g_lo
    assert log(r*a/(Q("1.5")*m))[1] < Q(39999, 20000)
    q = Q(25, 22)
    assert (1+Q("1.5")*(q-1))**3*r*m < Q("1.5")*Q(".009")
    assert q**4*r*m+4*q**3*Q(".7")*(q-1)*Q(".009") < Q(".018") < log(Q(51, 50))[0]
    assert 25*40000*(Q(1, 22)+Q(1, 22000000)) < 46000


def gap_cap(u, rho, z):
    assert 2*log(1+z)[0] - log(1+rho*z)[1] > u
    return log(1+rho*z)[1]


def table(y1=Q(".326"), y2=Q(".064")):
    q = Q("2.00001")
    assert q/10 == Q(".200001")
    rows = (
        ((".200001", ".425", "1.0012", "3.004"), Q("3.88"), Q(1, 22), y1),
        ((".326", ".653", "1.862", "5.587"), Q("15.65"), Q(1, 484), y2),
    )
    for i, (vals, z, rho, cap) in enumerate(rows):
        row = list(map(Q, vals))
        assert row[0] >= (q/10 if not i else y1)
        for j, (u, nxt) in enumerate(zip(row, row[1:])):
            if i == 1 and j == 0:
                v = q*gap_cap(u, rho, Q(".178"))
            elif j < 2:
                assert u < log(2)[0]
                v = (q-1)*log(1/(1-(exp_hi(u)-1)**2/2))[1]
            else:
                v = (q-1)*u
            assert q*u+v < nxt, (i, j, float(q*u+v))
        out = q*gap_cap(row[-1], rho, z)
        assert out < cap
        print("Near-cubic row", i+1, "upper bound", float(out), "<", float(cap))
    assert (1+Q(2, 48000000))**3*y2 < Q(".06439")
    assert 2*log(3)[0]-log(1+Q(2, 22))[1] > 2
    assert Q("2.001")**4*(1+Q(1, 22))**3 < 19
    assert log(Q(22, 10))[1] < Q(".8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    doubling()
    wider_window()
    drift()
    table()
