"""Independent finite checks for the modular four-direction trace.

The inversion check uses rational bounds with outward rounding. The other
checks use exact integer/rational arithmetic where indicated and floating
point for comparisons to logarithmic asymptotics.
"""

from fractions import Fraction as F
from itertools import accumulate, permutations, product
from math import ceil, exp, fsum, isclose, log, log1p, pi, prod, sqrt

if not __debug__:
    raise SystemExit("Assertions must be enabled.")


def atan_bounds(n):
    # Consecutive partial sums for arctan(1/n).
    lo = sum(F((-1)**i, (2*i+1) * n**(2*i+1)) for i in range(44))
    return lo, lo + F(1, 89*n**89)


a0, a1 = atan_bounds(5)
b0, b1 = atan_bounds(239)
# Machin's identity. The tangent of 4 atan(1/5) is 120/119.
PI_LO, PI_HI = 16*a0-4*b1, 16*a1-4*b0
S = 10**56


def exp_minus_pi(u):
    """Bound S exp(-pi u) by integers, using range reduction and squaring."""
    assert isinstance(u, F) and u > 0
    halves = 0
    while u*PI_HI > 1:
        u /= 2
        halves += 1

    def scaled(x, last):
        # Horner evaluation of sum_{k=0}^last (-x)^k/k!, exactly.
        v = F(1)
        for k in range(last, 0, -1):
            v = 1-x*v/k
        return v*S

    lo = int(scaled(PI_HI*u, 43))
    hi = ceil(scaled(PI_LO*u, 44))
    for _ in range(halves):
        lo, hi = lo*lo//S, (hi*hi+S-1)//S
    assert 0 < lo <= hi < S
    return lo, hi


def product_bounds(q0, q1, terms):
    """Enclose the one-color product with q in [q0/S, q1/S]."""
    a, b = q0, q1
    low = high = S
    for _ in range(terms):
        low = low*(S+a)//S
        high = (high*(S+b)+S-1)//S
        a = a*q0*q0//(S*S)
        b = (b*q1*q1+S*S-1)//(S*S)
    # The missing product is at most 1/(1-T) if its exponentials sum to T<1.
    tail = F(b*S, S*S-q1*q1)
    assert 0 < tail < F(1, 10**48)
    return F(low, S), F(high, S)/(1-tail)


def f_bounds(u, vacuum=True):
    """Enclose the product in Eq. (2.1), including its infinite tail."""
    lo, hi = product_bounds(*exp_minus_pi(u), ceil(20/u))
    e0, e1 = exp_minus_pi(u/24) if vacuum else (S, S)
    return lo*S/e1, hi*S/e0


def inversion():
    assert 3 < PI_LO <= PI_HI < 4 and PI_HI-PI_LO < F(1, 10**59)
    values = [F(1, 32), F(1, 9), F(2, 7), F(7, 10), F(99, 100),
              F(1), F(4, 3), F(8, 5), F(13), F(97, 5)]
    for u in values:
        a, b = f_bounds(u)
        c, d = f_bounds(1/u)
        assert max(a, c) <= min(b, d)
        assert max(b, d)-min(a, c) < F(1, 10**44)
    # Removing the linear term destroys the identity.
    assert f_bounds(F(2), False)[1] < f_bounds(F(1, 2), False)[0]
    return len(values)


def multiplicities(limit):
    # Count triples of distinct-odd-part partitions by total degree.
    c = [1]+[0]*limit
    for m in range(1, limit+1, 2):
        for _ in range(3):
            for j in range(limit, m-1, -1):
                c[j] += c[j-m]
    assert c[:5] == [1, 3, 3, 4, 9]
    # Independently expand q P'(q)/P(q) by odd divisors.
    h = [0]*(limit+1)
    for m in range(1, limit+1, 2):
        for j in range(m, limit+1, m):
            h[j] += 3*m if (j//m) % 2 else -3*m
    for j in range(1, limit+1):
        assert j*c[j] == sum(h[k]*c[j-k] for k in range(1, j+1))
    return c


def thermal(u):
    # Direct log of the normalized three-color product at time/side u.
    return 3*fsum(log1p(exp(-pi*(2*r+1)*u)) for r in range(ceil(8/u)))


def thermal_counts(c):
    kappa = pi/8
    for u in (1/32, 1/9, 0.2, 0.51, 1, 1.5, 3):
        y = thermal(u)
        assert isclose(y, kappa*(1/u-u)+thermal(1/u), rel_tol=0, abs_tol=2e-14)
        assert 0 < y <= kappa/u
        z = fsum(count*exp(-pi*j*u) for j, count in enumerate(c))
        assert isclose(log(z), y, rel_tol=0, abs_tol=2e-13)
    ratios = []
    for j, count in enumerate(accumulate(c)):
        if j == 0:
            assert count == 1
            continue
        upper = 2*sqrt(kappa*pi*j)
        assert log(count) <= upper
        if j in (32, 128, 512, 2048):
            ratios.append(log(count)/upper)
    assert all(x < y for x, y in zip(ratios, ratios[1:]))
    assert 0.95 < ratios[-1] < 1
    return ratios


def median_ranks(c):
    """Identify the precise rank needed for half the Gibbs weight."""
    def crossing(z, target):
        # Horner recursion tracks the unfilled weight in units of z**degree.
        states = 0
        for count in c:
            if target <= count:
                assert target > 0
                return states+ceil(target)
            target = (target-count)/z
            states += count
        raise AssertionError("Extend the multiplicity table.")

    ratios = []
    for d in (4, 8, 16, 32):
        z = F(d-1, d)
        q = int(z*S)
        assert q == z*S
        lo, hi = product_bounds(q, q, 64*d)
        few = crossing(z, lo**3/2)
        many = crossing(z, hi**3/2)
        assert few == many
        u = -log(float(z))/pi
        ratios.append(log(few)/(pi/(4*u)))
    return ratios


def directional_log(t, s):
    # Construct the trace by selecting the numerator containing time.
    alpha = [x*x/prod(s) for x in s]
    h1 = pi*sum(alpha)/24
    return t*h1+fsum(thermal(t*x)/3 for x in alpha)


def boxes():
    count = 0
    kappa = pi/8
    for sides in [(3, 4, 5, 7), (3, 3, 9, 17), (13, 31, 7, 5)]:
        reference = directional_log(sides[0], sides[1:])
        for perm in permutations(sides):
            for mesh in (1, F(1, 16), F(7, 11)):
                t, *s = [float(mesh*n) for n in perm]
                assert isclose(directional_log(t, s), reference, rel_tol=5e-15)
                count += 1
    cube = directional_log(1, (1,)*3)
    def pressure(x):
        return (pi/24)*sum(y*y/x**3 for y in (x,)*3)/x**3

    for r in (3, 4, 31, 2**18):
        fr = directional_log(r, (r,)*3)
        f2r = directional_log(2*r, (2*r,)*3)
        assert isclose(16*fr-f2r, 15*cube, rel_tol=3e-15)
        assert isclose(2*directional_log(r/2, (r,)*3)-fr,
                       2*thermal(0.5)-thermal(1), rel_tol=0, abs_tol=1e-14)
        assert isclose(r**4*(pressure(r)-pressure(2*r)), 15*kappa/16, rel_tol=0, abs_tol=2e-15)
    return count


def kernel():
    # Units of R log(2)/pi. Keep both mode degeneracy and distinct energies.
    modes = (1, 1, 3)
    states = list(product((-1, 1), repeat=len(modes)))
    size = len(states)

    def at(t):
        coeff = [F(1, 2**(t*m)) for m in modes]
        matrix = [[prod(1+b*u*v for b, u, v in zip(coeff, x, y))
                   for y in states] for x in states]
        assert all(min(row) >= prod(1-b for b in coeff) > 0 for row in matrix)
        assert all(sum(row) == size for row in matrix)
        trace = prod(1+b for b in coeff)
        assert sum(matrix[i][i] for i in range(size)) == trace*size
        return matrix, trace

    one, _ = at(1)
    two, _ = at(2)
    three, norm = at(3)
    joint = []
    for i in range(size):
        for j in range(size):
            assert sum(one[i][k]*two[k][j] for k in range(size)) == size*three[i][j]
            joint.append((states[i], states[j], one[i][j]*two[j][i]/(size**2*norm)))
    assert sum(p for _, _, p in joint) == 1
    for i, m in enumerate(modes):
        b = F(1, 2**m)
        assert sum(x[i]*p for x, _, p in joint) == 0
        for j in range(len(modes)):
            target = (b+b*b)/(1+b**3) if i == j else 0
            assert sum(x[i]*y[j]*p for x, y, p in joint) == target
    return size


def probe():
    # Independently group repeated indices before computing the periodic pairing.
    def pair(r, s):
        weights = {}
        for n in range(1, r.bit_length()):
            m = 2*int((2.0**(-n))*r/(2*pi))+1
            weights[m] = weights.get(m, 0)+2.0**(-n)
        assert sum(weights.values()) < 1
        return fsum(w*w*(exp(-pi*m*s/r)+exp(-pi*m*(1-s/r)))/(1+exp(-pi*m))
                    for m, w in weights.items())

    for s in (2, 5, 23, 128, 511):
        limit = fsum(4.0**(-n)*exp(-s*2.0**(-n)) for n in range(1, 101))
        assert 0.12 <= s*s*limit <= 3
        assert isclose(pair(2**33, s), limit, rel_tol=1e-6)
        assert isclose(pair(2**18, s), pair(2**18, 2**18-s), rel_tol=1e-14)
    return 5


def crossings():
    # Units of kappa. Tune the sector crossing to the target radius.
    tests = 0
    for rho in (F(1), F(3, 2), F(5)):
        b = rho+1/rho
        for r0 in (F(1), F(7), F(10**9)):
            eta = (b-1)/r0**4
            def leading(r):
                return max(1/r, b/r-eta*r**3)
            assert r0*leading(r0) == 1
            assert (r0/2)*leading(r0/2) > 1
            assert (2*r0)*leading(2*r0) == 1
            for r in (r0/4, r0/2, r0, 2*r0):
                g, g2 = r*leading(r), 2*r*leading(2*r)
                assert g == max(1, b-eta*r**4)
                assert g-g2/16 >= F(15, 16)
                tests += 1
    return tests


if __name__ == "__main__":
    print(inversion(), "inversion interval checks and a missing-vacuum control.")
    counts = multiplicities(2048)
    print(len(counts), "exact multiplicities from two expansions.")
    print("Log count / upper bound at degrees 32, 128, 512, 2048:",
          *[f"{x:.5f}" for x in thermal_counts(counts)])
    print("Log median rank / leading term, four certified integer ranks:",
          *[f"{x:.5f}" for x in median_ranks(counts)])
    print(boxes(), "axis and mesh checks, plus cubic normalization tests.")
    print(kernel(), "states in the exact kernel composition and sign correlation tests.")
    print(probe(), "comparisons with the limiting probe at fixed delays.")
    print(crossings(), "sector-crossing pressure comparisons.")
