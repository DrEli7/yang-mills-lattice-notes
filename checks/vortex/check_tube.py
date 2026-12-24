"""Outward rational bounds for the two-transverse-direction estimates."""

from fractions import Fraction as Q

if not __debug__:
    raise SystemExit("Run this certificate without -O.")


def up(x, places):
    """Round a rational up on a decimal grid."""
    scale = 10**places
    return Q(-(-x.numerator * scale // x.denominator), scale)


def exp_pair(x):
    """Bound exp(x) on [0, infinity) by a polynomial and a geometric tail."""
    x = Q(x)
    assert x >= 0
    n = 0
    while x > 1:
        x /= 2
        n += 1
    lo = term = Q(1)
    for i in range(1, 24):
        term *= x/i
        lo += term
    hi = up(lo + (term*x/24)/(1-x/25), 135)
    for _ in range(n):
        lo = -up(-lo**2, 135)
        hi = up(hi**2, 135)
    assert 1 <= lo <= hi
    return lo, hi


def exp_lo(x):
    return exp_pair(x)[0]


def exp_hi(x):
    return exp_pair(x)[1]


def scale(x):
    # H is evaluated with 0, 1, 2 and 3 transverse replacements.
    u = x
    g = 0
    for step in range(4):
        assert 0 <= u < 1
        h = u*u/(2-u*u)
        g += h / 2**(step+1)
        if step < 3:
            u = (4*u+3*u*u)/(2-u*u)
    assert u <= 9*x and h <= 41*x*x
    assert g <= Q("4.41")*x*x
    return h, g


def pressures():
    x = Q(1, 50)
    cost = {}
    for j in range(6):
        if j == 4:
            assert 41*x*exp_hi(Q(".245")*16) < 1
        h, cost[2**(j+1)] = scale(x)
        x = up(h, 16)
    upper = {128: 5*x**2}
    for a in reversed(cost):
        upper[a] = cost[a] + upper[2*a]/16
    d = dict(zip((2, 4, 8, 16, 32),
                 map(Q, (".001832", ".001146", ".000421", ".0000526", ".000000777"))))
    for a, item in d.items():
        assert upper[a] < item
    assert Q(16, 15)*Q("4.41") < 5
    assert Q(5, 41**2) < Q(1, 330)
    return d, upper


def tubes():
    d, upper = pressures()
    z = 36*d[2]
    table = dict(zip(d, map(Q, (".066", ".0053", "5.4e-7", "3e-22", "7e-83"))))
    for a in table:
        print(f"a={a:2d}   pressure {float(upper[a]):.10g}"
              f"   defect {float(z):.10g} (rounded display)")
        assert z < table[a]
        if a == 32:
            break
        r = 3*a
        q = 3*r//2
        assert r % 2 == 0
        # Preserve the two different thermal errors before adding them.
        update = (exp_hi(r*r*d[a])*z)**4
        for b in (1, 4):
            base = exp_hi(b*(r//2)*d[2*a])-1
            assert 0 <= base < 1
            update = (1+q)*update + q*base**((r-2)//2)
        z = up(update, 120)
    assert 200*32**2*exp_hi(Q(".168")*32**2)*table[32] < 1
    print("The four steps and the induction base at a=32 pass.")


def decay(a, power, coefficient, degree=2):
    """Upper bound a^power exp(-c a^degree) on [a, infinity), c>0."""
    coefficient = Q(coefficient)
    y = coefficient*a**degree
    assert y*degree > power >= 0
    return a**power / exp_lo(y)


def induction():
    # Tube and cube thermal bounds.  max_{x>0} log(x/b)/x = 1/(be).
    a = 32
    assert 9*decay(a, 2, ".245", 1)/330 <= Q(".02")
    assert decay(a, 1, ".49", 1)/55 <= Q(".01")
    assert 12*decay(a, 1, ".245", 1)/330 <= Q(".01")
    assert exp_hi(Q(".01"))-1 <= Q(".0101")
    assert Q("1.01")/55 < Q(1, 50)
    assert Q("1.01")*12/330 < Q(1, 25)
    assert exp_lo(1) > 2
    assert Q(".48")*(Q(3, 2)-Q(1, a)) > Q(".70")
    assert Q(".225")*(3-Q(1, a)) > Q(".66")

    # The quartic recursion keeps 0.168, slightly more than 1/6.
    assert Q(".168")*4 == Q(".672")
    assert 25*1600*exp_hi(Q(".08")) <= (200*a)**4
    assert 40000*decay(a, 4, Q(".70")-Q(".672")) <= 1
    assert 100*decay(a, 2, Q(".66")-Q(1, 6)) <= Q(".01")
    assert Q(".51")*exp_hi(Q(".32")) < Q(".72")
    assert 3*a*a == 3072

    # The same argument after extension to time 2 ceil(N^2/(2T)).
    a = 128
    assert 3*a*a == 49152
    assert Q(1500, 200)*decay(a, 2, Q(".168")-Q(1, 6)) <= Q(1, 4)
    assert 1500*decay(a, 4, Q(".66")-Q(1, 6)) <= Q(1, 4)
    assert 1740*decay(a, 4, ".245", 1)/330 <= Q(".1")
    assert exp_hi(Q(".1")) < 2
    assert exp_hi(Q(1, 6)) < Q(50, 41)
    # eps <= 10^(-4) for the band calculation.  Use -log(1-z) <= z/(1-z).
    assert exp_lo(12) > 10000
    u = Q(1, 100)
    assert 6*(1+u**2) < 7
    assert 5*u < 1  # 1-7x^2 >= (1-2x)(1+x) for 0 <= x <= u
    assert 16/(1-16*u*u) < 17
    print("Rational endpoint and exponent checks pass, including the long time extension.")


if __name__ == "__main__":
    tubes()
    induction()
