"""Finite checks of the six-box criterion. Uses exact rational bounds."""
from fractions import Fraction as F
from itertools import product
from math import comb, factorial

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def readings(corners, center):
    d = F(81*corners[0]-corners[4], 80)
    j = sum(F(comb(4, k)*x, 16) for k, x in enumerate(corners)) - center
    return d, j


def check_shapes():
    # The readings are linear in the six logs. Test each coordinate.
    for i in range(6):
        fs = [F(i == k) for k in range(6)]
        d, j = readings(fs[:5], fs[5])
        h = [(3*fs[k]-fs[k+1])/2 for k in range(4)]
        assert d == sum(F(3**(3-k), 40)*x for k, x in enumerate(h))
        assert j == sum(fs[sum(v)] for v in product((0, 1), repeat=4))/16-fs[5]
        bulk = F(-1234, 87)
        assert readings([fs[k]+bulk*3**k for k in range(5)], fs[5]+16*bulk) == (d, j)
    assert all(F(5*3**(3-k), 40) >= F(comb(3, k), 8) for k in range(4))
    # Constant multiplicity and multiplicity increasing with side lengths.
    assert readings([1]*5, 1) == (1, 0)
    assert readings([4+2*j for j in range(5)], 8) == (F(39, 10), 0)
    # A family of tent functions approaches the factor 16 at a corner.
    for t in (3, 12, 300):
        tent = [min(F(i), F(2*t-i, 2*t-1)) for i in range(2*t+1)]
        assert all(2*tent[i] >= tent[i-1]+tent[i+1] for i in range(1, 2*t))
        assert (max(tent)/tent[t])**4 == (2-F(1, t))**4 < 16


def check_variance():
    for w in product(range(5), repeat=4):
        if sum(w) == 0:
            continue
        p = sorted((F(v, sum(w)) for v in w), reverse=True)
        r = sum(v**2 for v in p)
        a = [v/r for v in p]
        n = sum(2*x >= 1 for x in a)
        v = sum(z*(x-1)**2 for z, x in zip(p, a))
        assert v == sum(z**3 for z in p)/r**2-1
        assert abs(n*r-1) <= 8*v and sum(p[n:]) <= 4*v
        if r >= F(2, 3):
            assert sum(p[1:]) <= 4*v
        for k in range(2, 9):
            moment = sum(z*x**(k-1) for z, x in zip(p, a))
            assert moment == sum(z**k for z in p)/r**(k-1) >= 1
            if max(a) <= 1+F(1, k):
                assert moment-1 <= 3*k*k*v/2
    # Check the logarithm jump, the rounding bound using exp(x)<=1/(1-x),
    # the affine error and the one-level constants.
    assert F(132, 2048)+F(1, 16) < F(1, 3)
    assert F(66, 2048-66) < F(4, 100)
    assert (80*66+1)*16 < 10**5
    assert F(449, 445)**2-1 < F(1, 50)


def check_wilson():
    # tanh(beta) <= beta <= 1/20. Eliminate U from the link inequalities.
    u = F(6, 20-6)
    c = (1+2*u)/(8-4*u)
    assert u == F(3, 7) and c == F(13, 44) and c*(3+F(1, 3)) < 1
    for length in (4, 6, 48, 96, 144):
        bound = [F(1, 3)**k+F(1, 3)**(length-1-k) for k in range(length)]
        assert bound[0] >= 1 and bound[-1] >= 1
        assert all(bound[k] >= c*(bound[k-1]+bound[k+1]) for k in range(1, length-1))
        assert max(bound[length//2-1:length//2+1]) <= 2*F(1, 3)**(length//2-1)
    t = 48
    e = F(12, 5)*t**3*F(1, 3)**(t//2-1)
    d, j = F(81, 20)*e, 64*e
    assert d < F(12, 10**6) and j < F(181, 10**6)
    assert j < F(1, 900) and 5*d+j < F(1, 3)  # log(3/2) >= 1/3
    # Multiply this example's partition function by a global multiplicity
    # two. D shifts by log(2), J stays fixed. Test at a larger fixed scale.
    t = 2048
    e = F(12, 5)*t**3*F(1, 3)**(t//2-1)
    excess_d, j = F(81, 20)*e, 64*e
    assert excess_d < F(1, 100) and 2/(1-excess_d) < F(5, 2)
    assert t >= 320*F(5, 2)*2 and 16*j <= 1/(2048*F(5, 2))
    d, m, size = 2, 3, 11
    a = m*factorial(m)*(2*d)**(m-1+d)
    b = (4*d)**m * (a+3**(2*size)*((2*d)**m+a))**6
    assert 10**5*(16*size**2)**3*j <= F(1, 64*m*b)


if __name__ == "__main__":
    check_shapes()
    check_variance()
    check_wilson()
    print("Shape weights, rank selection, moment identities and Wilson bounds checked.")
