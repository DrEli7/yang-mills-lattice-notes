"""Rational checks for propagation from one shape via analytic trace sums."""

from fractions import Fraction as F
from itertools import permutations, product
from math import ceil, comb, factorial, prod

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def cycles(perm):
    remaining = set(range(len(perm)))
    while remaining:
        i = next(iter(remaining))
        length = 0
        while i in remaining:
            remaining.remove(i)
            length += 1
            i = perm[i]
        yield length


def distinct(weights, m, trace):
    """Compute m! e_m from subsets and independently from the signed trace sum."""
    coeffs = [F(1)] + [F(0)]*m
    for w in weights:
        for j in range(m, 0, -1):
            coeffs[j] += w*coeffs[j-1]
    powers = [trace(j) for j in range(1, m+1)]
    assert sum(weights) == powers[0] <= 1
    value = F(0)
    for perm in permutations(range(m)):
        lengths = list(cycles(perm))
        sign = (-1)**(m-len(lengths))
        value += sign*prod(powers[j-1] for j in lengths)
    assert 0 <= value == factorial(m)*coeffs[m] <= powers[0]**m <= 1
    return value


def check_chains():
    # Independent two-state chains along rows and columns of a periodic grid.
    # The factor 2^(-xy) is a bulk normalization in both orientations.
    q = F(1, 3)

    def z(x, y):
        return (1+q**x)**y * (1+q**y)**x / 2**(x*y)

    for y, m in product((3, 4, 5), (2, 3, 4)):
        spectrum = [(1+q**y)*q**j/2**y for j in range(y+1)
                    for _ in range(comb(y, j))]
        values = {}
        for x in range(3, 10):
            assert z(x, y) == z(y, x)
            values[x] = distinct([b**x for b in spectrum], m, lambda j: z(j*x, y))
        for a, b in ((3, 4), (3, 6), (5, 7), (7, 9)):
            assert 0 < values[b]**a <= values[a]**b
        for a, b, c in ((3, 4, 5), (3, 5, 9), (4, 7, 8)):
            assert values[b]**(c-a) <= values[a]**(c-b)*values[c]**(b-a)


def check_unequal():
    # The direct sum Z(x,y) = sum_i p_i^(xy) at the unit box.
    for tail in (F(0), F(1, 10**30)):
        p = [3*(1-tail)/4, (1-tail)/4, tail]

        def z(j):
            return sum(w**j for w in p)

        delta = distinct(p, 3, z)
        assert delta == 6*prod(p) <= 3*tail
        ratio = z(3)/z(2)**2  # exp(W)
        assert ratio > F(11, 10)
        if not tail:
            assert delta == 0 and ratio == F(28, 25)
        else:
            assert 0 < delta < F(2, 10**30)


def check_orders():
    # Positive orders a, b at p=1,2 have b>=2a. At q=2+1/n,
    # the norm bound and concavity give incompatible integer requirements.
    # The shorter argument in Section 2 needs only the order at p=2.
    for k in range(1, 129):
        delta = F(1, 2*k)
        assert k < k*(1+delta/2) == k+F(1, 4) < k*(1+delta) == k+F(1, 2) < k+1
    for a in range(1, 21):
        for b in range(2*a, 5*a+1):
            n = b-a+1
            q = 2+F(1, n)
            lower = q*b/2
            upper = b+(q-2)*(b-a)
            assert b < lower <= upper < b+1


def check_nodes(k, r, h, length):
    assert 0 < h <= F(1, 6) and length >= 4*k/h
    nodes = []
    for i in range(k+1):
        u = h*(1+F(i, k))
        y = 1+2*(1-r)*u/(1-u)
        rounded = F(ceil(length*y), length)
        v = (rounded-1)/(rounded+1-2*r)
        assert u <= v <= u+h/(2*k) and h <= v <= 3*h
        if nodes:
            assert v-nodes[-1] >= h/(2*k)
        nodes.append(v)
    # Expand every Lagrange basis polynomial in ascending monomial order.
    total = F(0)
    for z in nodes:
        basis = [F(1)]
        for w in nodes:
            if w != z:
                basis = [(a-w*b)/(z-w) for a, b in zip([F(0)]+basis, basis+[F(0)])]
        assert sum(c*z**j for j, c in enumerate(basis)) == 1
        total += sum(map(abs, basis))
    assert total <= (k+1)*(4*k/h)**k


def check_grid():
    for n in range(1, 30):
        for length in (2*n, 2*n+1, 3*n-1, 123*n+7):
            xs = [1+F(k*length//n, length) for k in range(n+1)]
            assert xs[0] == 1 and xs[-1] == 2
            assert all(b/a >= 1+F(1, 4*n) for a, b in zip(xs, xs[1:]))
    for k, r, h in product((1, 2, 5, 8), (F(1, 2), F(2, 3), F(3, 4)),
                           (F(1, 6), F(2, 31), F(1, 512))):
        for extra in (0, 1):
            check_nodes(k, r, h, ceil(4*k/h)+extra)


def check_two_steps():
    # N=2, r=1/2, m=2. The grid and the losses here are deliberately large.
    # For Z=4^(-xy)(1+exp(-4404xy)), E_p(y)=2 exp(-(4404+2 log 4) p y).
    # The factor 4^(-xy) is the D=2 bulk normalization.
    length = 2**2203
    gamma = [F(1, 2**s) for s in (2200, 256, 12)]
    # Delta(1/2;1) <= 2 exp(-2202) since the leading eigenvalue is retained.
    assert F(2, 2**2202) < gamma[0]
    for k, h, exponent in ((1, F(1, 2**2200), 2192), (2, F(1, 2**128), 248)):
        check_nodes(k, F(1, 2), h, length)
        # Bound the sample term raised to 1+1/(4N) by a rational power of 2.
        sample = k*gamma[k-1]+4*(3*h)**k
        assert sample <= F(1, 2**exponent) and exponent % 8 == 0
        raised = F(1, 2**(9*exponent//8))
        bound = (k+1)*(4*k/h)**k * (raised + 4*(3*h)**(k+1))
        assert bound <= gamma[k]
        # At p=1+k/2 write a=(4404+2 log 4)p. The first three Taylor
        # coefficients after y=1+u/(1-u) are 2 exp(-a) times 1,-a,a^2/2-a.
        # Use 0 < log 4 < 2, exp(1) > 2 for a rational majorant.
        lower, upper = 4404+2202*k, 4408+2204*k
        assert upper**k*F(2, 2**lower) <= bound
    # The disk remainder on 1 <= y <= 1+1/32 has |u| <= 1/33.
    q = F(1, 33)
    assert (gamma[-1]+2*q**3)/(1-q) < F(1, 3000)


if __name__ == "__main__":
    check_chains()
    check_unequal()
    check_orders()
    check_grid()
    check_two_steps()
    print("Two-axis traces, unequal weights, integer orders and rounded interpolation checked.")
