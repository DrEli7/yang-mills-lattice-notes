"""Outward rational checks for the pressure, area and band estimates in split.tex."""

from fractions import Fraction as Q

if not __debug__:
    raise SystemExit("Run this check with assertions enabled. Remove -O.")


PLACES = 215
BASE = 10**PLACES
ONE_THIRD = Q(1, 3)
AREA_START = Q(".0271")


def up(x, places=PLACES):
    """Round to the next grid point, preserving grid points."""
    denominator = BASE if places == PLACES else 10**places
    return Q(-(-x.numerator * denominator // x.denominator), denominator)


def exp_bounds(x):
    """Taylor bounds after halving, followed by outward-rounded squaring."""
    x = Q(x)
    assert x >= 0
    halvings = 0
    while x > 1:
        x /= 2
        halvings += 1
    lower = term = Q(1)
    for k in range(1, 43):
        term *= x / k
        lower += term
    upper = up(lower + (term * x / 43) / (1 - x / 44))
    lower = -up(-lower)
    for _ in range(halvings):
        lower = -up(-lower**2)
        upper = up(upper**2)
    assert 1 <= lower <= upper
    return lower, upper


def exp_lo(x):
    return exp_bounds(x)[0]


def exp_hi(x):
    return exp_bounds(x)[1]


def power_hi(x, p):
    """Least grid upper bound for x**p, using integer comparisons only."""
    x, p = Q(x), Q(p)
    assert 0 <= x <= 1 and p >= 1
    if 0 < x <= Q(1, 100) and 2*p >= PLACES:
        # At most one grid unit. Avoid a very large intermediate power.
        return Q(1, BASE)
    n, d = p.numerator, p.denominator
    if d == 1:
        return up(x**n)
    # m**d >= ceil(BASE**d * x**n) iff m / BASE >= x**(n/d).
    numerator = BASE**d * x.numerator**n
    denominator = x.denominator**n
    target = -(-numerator // denominator)
    low, high = -1, BASE
    while high - low > 1:
        middle = (low + high) // 2
        if middle**d >= target:
            high = middle
        else:
            low = middle
    assert (high == 0 or (high - 1)**d < target) and high**d >= target
    return Q(high, BASE)


def replace(x):
    assert 0 <= x < 1
    return (4*x + 3*x*x) / (2 - x*x)


def scale(x, k):
    """Return the next purity excess and the cost of k doublings."""
    assert 2 <= k <= 4
    v = x
    cost = Q(0)
    for i in range(1, k+1):
        assert 0 <= v < 1
        h = v*v / (2 - v*v)
        cost += h / 2**i
        if i < k:
            v = replace(v)
    if x <= Q(1, 50):
        assert v <= 9*x and h <= 41*x*x <= x
        assert cost <= Q("4.41") * x*x
    return h, cost


def admissible_inputs():
    """Every argument of Phi must stay in [0,1), including the last one."""
    for k in range(2, 5):
        assert scale(Q(0), k) == (0, 0)
        assert scale(Q(1, 50), k)[0] <= Q(1, 50)
    x = Q(".026056")
    assert replace(x) < Q(".054")
    upper = Q(".054")
    assert scale(x, 2)[0] <= upper**2/(2-upper**2) < Q(1, 50)

    # At beta=0 with A trivial every partition function is one, so x=1/2
    # bounds the actual excess zero. Its intermediate value is inadmissible.
    x = Q(1, 2)
    v = replace(x)
    raw = v**2/(2-v**2)
    assert v == Q(11, 7) and raw == Q(-121, 23)
    assert x**2/(2-x**2)/2 + raw/4 == Q(-801, 644) < 0
    try:
        scale(x, 2)
    except AssertionError:
        pass
    else:
        raise AssertionError("Inadmissible second doubling accepted.")


def pressures():
    """Full four-axis pressure, then pressure with one or two frozen lengths."""
    x = Q(1, 50)
    start, cost = {}, {}
    for j in range(6):
        a = 2**(j+1)
        start[a] = x
        if a == 32:
            assert 41*x*exp_hi(Q(".245")*16) < 1
        h, cost[a] = scale(x, 4)
        x = up(h, 16)
    assert Q("4.41")*Q(16, 15) < 5 and Q(5, 41**2) < Q(1, 330)
    upper = {128: 5*x*x}
    for a in reversed(cost):
        upper[a] = cost[a] + upper[2*a]/16
    d = {2: Q(".001832"), 4: Q(".001146"), 8: Q(".000421"),
         16: Q(".0000526"), 32: Q(".000000777")}
    for a in d:
        assert upper[a] < d[a]

    g = {2: Q(".000750"), 4: Q(".000201"), 5: Q(".000524"),
         8: Q(".0000782"), 16: Q(".0000103"), 32: Q(".000000155")}
    assert Q("4.41")*Q(4, 3) < 6
    for b, limit in g.items():
        k = 3 if b == 2 else 2
        s = 4 if b == 5 else b
        x = start[s]
        if b == 5:
            for _ in range(2):
                x = Q(5, 8)*replace(x)
            assert x < Q(".026056")
        value = Q(0)
        for j in range(2):
            h, cost_step = scale(x, k)
            value += cost_step/2**(k*j)
            x = up(h, 32)
            assert x <= Q(1, 50)
        value += 6*x*x/2**(2*k)
        assert value < limit
        print(f"fixed {b:2}   free axes {k}   excess {float(value):.10g} < {float(limit):g}")
    return d, g


def cluster(d, g):
    """Separation of the leading central characters on the starting box."""
    assert 36*g[2] == Q(".027")
    # x = 2T or 4T, y = 2T. The opposite enlargement starts at u = v = 2T.
    for x in (2, 4):
        assert Q(x*2*2*2, 2**4) <= 2
    assert Q(2*12*12, 2**3) == 36 and Q(12*12, 2**2) == 36
    zeta = (2*d[2]*exp_hi(2*d[2]))**36
    assert zeta < Q("1e-80")
    t = 1 - AREA_START
    assert (1-4*zeta)/exp_hi(Q(".054")) > t*t + (1-t)**2 > Q(1, 2)
    assert AREA_START/t < Q(".028") < Q(".89") < 1-4*AREA_START
    assert 2*AREA_START == Q(".0542") < Q(1, 2)


def early_steps(d, g):
    """Check each row independently using the rounded exit from the preceding row."""
    # a, b, L, N, k1, k2, exit
    rows = [
        (2, 4, 12, 22, 3, 4, "1.44e-5"),
        (4, 5, 22, 52, 9, 8, "1.5e-6"),
        (5, 8, 52, 245, 16, 11, "7e-12"),
        (8, 16, 245, 1225, 61, 28, "5.2e-40"),
        (16, 32, 1225, 6144, 264, 120, "2e-152"),
    ]
    v = AREA_START
    current = (2, 12)
    for a, b, length, target, k1, k2, exit_bound in rows:
        assert (a, length) == current
        s, t = (4 if u == 5 else u for u in (a, b))
        m = 1 if a == 2 else 4
        assert s <= a <= b and t <= b <= length
        delta = d[s]*Q(a*length, s*s)**2
        p = Q(b, a)**2
        plane = power_hi(m*v*exp_hi(delta), p)/m
        transverse_defect = power_hi(g[b]*exp_hi(g[b]), Q(length, t)**2)
        value = plane + 2*transverse_defect
        for other, k in ((length, k1), (target, k2)):
            assert length-k >= t and target >= length >= t
            q = Q(target-length, k)
            thermal = power_hi(exp_hi(g[b]*other/t)-1, Q(length-k, t))
            value = up((1+q)*value + q*thermal)
        v = Q(exit_bound)
        assert value < v
        current = b, target
        print(f"{a:2} -> {b:2}   combined {float(value):.10g} < {float(v):g}")
    a = 32
    assert current == (a, 6*a*a)
    assert v*2800*exp_hi(ONE_THIRD*a*a) < 1
    assert 2800 >= 2*a*a


def decreasing(a, degree, rate, power):
    """Bound a^degree exp(-rate*a^power) on the entire ray from a."""
    value = Q(rate)*a**power
    assert power*value > degree >= 0
    return a**degree / exp_lo(value)


def doubling():
    """Check the pressure and both errors in the dyadic induction."""
    a = 32
    assert 36*decreasing(a, 2, ".245", 1)/330 < Q(".044")
    assert 12*decreasing(a, 1, ".49", 1)/330 <= Q(".01")
    assert exp_hi(".01")-1 < Q(".0101")
    assert Q("1.01")*12/330 < Q(1, 25)
    assert exp_lo(1) > 2
    assert (Q(".49")-Q(".02"))*(3-Q(1, a)) > Q("1.39")
    assert exp_hi(2) < 330 and 9 > Q("1.39")
    assert 1+9*a <= 10*a
    # Target 10/(2a)^4 after dividing through by exp(-4a^2/3).
    c = 100*64*exp_hi(".176")
    rate = Q("1.39") - 4*ONE_THIRD
    assert c/(16*a**2) + 300*decreasing(a, 6, rate, 2) < Q(10, 16)
    assert 10*2 < (2*a)**2
    # With 10/a^4 at the input, target 1/(2a)^5.
    a = 64
    assert c*10**4/a**9 + 300*decreasing(a, 7, rate, 2) < Q(1, 32)


def final_sizes():
    """Check the final transverse extrapolations and plane enlargement."""
    assert 48*decreasing(32, 1, ".245", 1)/330 < Q(".01")
    # log(c a) / a <= c / e for c = 1.01 * 48 / 330.
    assert Q("1.01")*48/330/exp_lo(1) < Q(1, 16)
    assert 3*(Q(".245")-Q(1, 16)) > Q(".54")
    assert (6*32**2, 6*64**2, 6*128**2) == (6144, 24576, 98304)
    rate = Q(".54") - ONE_THIRD
    for a, growth, pressure in ((32, 4, ".704"), (64, 8, ".0045")):
        q = 2*(growth-1)
        assert 6*growth <= 48 and Q((growth-1)*6*a*a, 3*a*a) == q
        loss = (6*growth)**2*decreasing(a, 2, ".245", 1)/330
        assert loss < Q(pressure)
        before = Q(1, 2*a*a) + decreasing(a, 0, rate, 2)
        assert 4*(1+q)**2*exp_hi(pressure)*before < Q(1, 2)
    a = 128
    assert 2*24**2 + Q(2, 3*a**4) <= 1153
    assert Q(1153, 3) <= 386 and 24*1153 == 27672
    assert 1 + Q(24-6, 3) == 7 and 1 + 386*a*a <= 387*a*a
    assert 27672*decreasing(a, 4, ".245", 1)/330 < Q(".001")
    before = Q(1, a**3) + decreasing(a, 2, rate, 2)
    assert 4*7*387*exp_hi(".001")*before < Q(1, 2)


def projections_and_band():
    """Small-error conversions to sector energies and band width."""
    # For n >= 6a^2 the final plane power is at least 36a^2.
    assert Q((6*32**2)**2, 32**2) == 36*32**2
    assert 2**(36*32**2) > 10**9
    loss = Q(1, 10**9)
    assert 10**4*loss < 1 and 3*loss/(1-10**4*loss) < 1
    assert 2*10**4*loss <= Q(".01")
    assert 4*10**4*2 < 10**9
    assert 2*10**4*100 < 10**9
    assert exp_hi(".19") < Q(50, 41) < exp_lo(".20")
    # For n=N/T >= 6144, only the much weaker n>=32 is needed here.
    assert exp_lo((Q(".19")-Q(1, 6))*32**2) > 10
    assert exp_lo(ONE_THIRD*32**2-Q(".20")*32) > 1000
    assert 2*ONE_THIRD*32 > Q(".20")
    assert Q(9, 41)**2 + Q(".001") < Q(1, 20)
    # u = sqrt(epsilon) in [0,1]. Bound y0 >= 1 - u/5, then the tail.
    assert Q(1, 5)-Q(1, 10) >= Q(1, 100)
    assert Q(1, 100)+(Q(1, 5)+Q(1, 10))**2 == Q(1, 10)
    assert Q(1, 10)/(1-Q(1, 10)) < 1


def main():
    assert power_hi(0, Q(3, 2)) == 0
    assert power_hi(1, Q(4, 3)) == 1
    assert power_hi(Q(1, 4), Q(3, 2)) == Q(1, 8)
    assert exp_bounds(0) == (1, 1)
    admissible_inputs()
    d, g = pressures()
    cluster(d, g)
    early_steps(d, g)
    doubling()
    final_sizes()
    projections_and_band()
    print("Rounded displays only. All comparisons used rational bounds.")


if __name__ == "__main__":
    main()
