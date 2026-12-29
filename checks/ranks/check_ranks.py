"""Exact examples for the finite-rank trace test and signed extrapolation."""

from fractions import Fraction as F
from itertools import combinations, permutations
from math import comb, factorial, prod

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def elementary(powers):
    """Evaluate e_m from the first m power sums using Newton's identities."""
    e = [F(1)]
    for k in range(1, len(powers)+1):
        e.append(sum((-1)**j * e[k-1-j] * powers[j] for j in range(k))/k)
    return e[-1]


def check_bounds(d, delta, tail, purity, doubled):
    m = d+1
    assert 0 <= tail**d <= factorial(m)*delta <= 1
    assert 0 <= doubled*purity**m <= delta**2
    if tail <= F(1, 4):
        assert purity >= (1-tail)**2/d >= F(1, 2*d)
        assert doubled <= (2*d)**m * delta**2


def check_spectra():
    for weights in ([1], [2, 2, 2, 0], [7, 7, 3, 2, 1],
                    [10**30, 10**16, 3, 1], [1]*10):
        for t in (1, 3):
            def z(j):
                return sum(w**(j*t) for w in weights)

            p = [F(w**t, z(1)) for w in weights]
            for d in range(1, 6):
                m = d+1
                delta = elementary([F(z(j), z(1)**j) for j in range(1, m+1)])
                assert delta == sum(prod(c) for c in combinations(p, m))
                assert (delta == 0) == (sum(w > 0 for w in weights) <= d)
                doubled = elementary([F(z(2*j), z(2)**j) for j in range(1, m+1)])
                check_bounds(d, delta, sum(p[d:], F(0)), sum(x*x for x in p), doubled)

    # Infinite geometric probabilities (1-q)q^i. Summing over the gaps
    # between m distinct indices gives the independent product formula.
    for q in (F(1, 50), F(2, 3), F(999, 1000)):
        for d in range(1, 6):
            m = d+1
            powers = [(1-q)**j/(1-q**j) for j in range(1, m+1)]
            delta = elementary(powers)
            assert delta == prod((1-q)*q**(j-1)/(1-q**j) for j in range(1, m+1))
            doubled = elementary([(1-q*q)**j/(1-q**(2*j)) for j in range(1, m+1)])
            check_bounds(d, delta, q**d, powers[1], doubled)


def node_count(d):
    """Count monomials via partitions, then via a generating function."""
    m = d+1

    def partition(j, left):
        if j > left:
            return int(left == 0)
        return sum(comb(d+a-1, a)*partition(j+1, left-j*a) for a in range(left//j+1))

    coeff = [1]+[0]*m
    for j in range(1, m+1):
        for _ in range(d):
            for k in range(j, m+1):
                coeff[k] += coeff[k-j]
    assert partition(1, m) == coeff[m]
    return coeff[m]


def interpolate(nodes, values, upper):
    """Return monomial coefficients while checking each divided difference."""
    poly = [F(0)]*len(nodes)
    basis = [F(1)]
    for k, z in enumerate(nodes):
        assert abs(values[0]) <= comb(upper, k)
        assert sum(map(abs, basis)) <= 2**k
        for j, b in enumerate(basis):
            poly[j] += values[0]*b
        values = [(v-u)/(nodes[j+k+1]-nodes[j])
                  for j, (u, v) in enumerate(zip(values, values[1:]))]
        basis = [a-z*b for a, b in zip([F(0)]+basis, basis+[F(0)])]
    return poly


def check_extrapolation():
    assert [node_count(d) for d in range(1, 7)] == [2, 10, 51, 252, 1265, 6372]
    for d in (1, 2):
        n = node_count(d)
        upper = 2*(n+2*d)
        bound = sum(2**k*comb(upper, k) for k in range(n))
        for denom in (2, 3):
            # The roots are rational so the noninteger powers are exact.
            roots = [F(0)] + [1-F(i, 10**9) for i in range(n-1)]
            nodes = [u**denom for u in roots]
            # Repeat a node with a new sign. Only distinct nodes enter the fit.
            weights = [(-1)**i*comb(n, i) for i in range(n+1)]
            samples = [sum(c*z**j for c, z in zip(weights, nodes+nodes[-1:]))
                       for j in range(n)]
            for numer in (denom*(n-1), denom*(n-1)+1, denom*upper-1, denom*upper):
                values = [u**numer for u in roots]
                poly = interpolate(nodes, values, upper)
                assert sum(map(abs, poly)) <= bound
                actual = sum(c*v for c, v in zip(weights, values+values[-1:]))
                assert actual == sum(b*s for b, s in zip(poly, samples))
                assert abs(actual) <= bound*max(map(abs, samples))

        # Negative control. The first n-1 samples vanish but the next is one.
        residues = [1/prod(x-y for y in nodes if x != y) for x in nodes]
        witness = [sum(c*x**j for c, x in zip(residues, nodes)) for j in range(n)]
        assert witness == [0]*(n-1)+[1]


def check_rectangles():
    # A global multiplicity d and independent two-level chains on every
    # axial line. Traces in all four orientations have positive spectra.
    for d in (1, 2, 3):
        q = F(1, 64)

        def trace(lengths):
            v = prod(lengths)
            return d*prod((1+q**r)**(v//r) for r in lengths)

        def defect(t, space):
            z = trace((t, *space))
            powers = [trace((j*t, *space))/z**j for j in range(1, d+2)]
            assert powers == [d*F(1, d**j)*((1+q**(t*j))/(1+q**t)**j)**prod(space)
                              for j in range(1, d+2)]
            value = elementary(powers)
            if d == 3:
                _, p2, p3, p4 = powers
                assert value == (1-6*p2+3*p2**2+8*p3-6*p4)/24
            return value

        base = (3, 3, 4, 5)
        assert all(trace(side) == trace(base) for side in set(permutations(base)))
        small = defect(3, (3, 4, 5))
        wide = defect(3, (6, 8, 10))
        large = defect(6, (6, 8, 10))
        # The volume ratio is not a universal bound for the defect ratio.
        if d == 3:
            assert 0 < small
            assert F(8012739, 10**6) < wide/small < F(8012740, 10**6)
        else:
            assert 0 < small < wide < 8*small
        assert 0 < large <= (2*d)**(d+1)*wide**2


def check_constants():
    # The paper uses Delta = m! e_m. Check both the integer grid and
    # the shorter, more densely sampled variant through several rounds.
    entries = [(2, 72, 144), (11, 296, 3256), (53, 1160, 61480), (255, 5076, 1294380)]
    for d, (size, k, last) in enumerate(entries, start=1):
        m, n = d+1, node_count(d)
        assert size == d+n-1
        cap = 2*d
        cost = m*factorial(m)*cap**(m-1+d)
        c = cost + 3**(2*size)*(cap**m+cost)
        b = (4*d)**m * c**6
        assert cap**d * c**3 <= b
        assert k == (2*b*m**2).bit_length() and k*size == last
        assert m*F(m, 2)*F(1, 2)**(k-1) <= F(1, 2*b)

        def grid(t):
            step = t//(n-1)
            return {j*t for j in range(1, m+1)} | {d*t+i*step for i in range(n)}

        for t in (max(3, n-1), 2*n-3 if n > 2 else 7, 3*n+1):
            for side in grid(2*t):
                assert side in grid(t) or m*t <= side <= 2*m*t
            step = t//(n-1)
            assert n-1 <= F(t, step) <= F((m+1)*t, step) <= 2*(m+1)*(n-1)


if __name__ == "__main__":
    check_spectra()
    check_extrapolation()
    check_rectangles()
    check_constants()
    print("Newton trace identities, rank tails, signed extrapolation and 4D examples checked.")
