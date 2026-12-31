"""Finite checks for the array argument. Only the Python standard library."""

from cmath import cos as ccos, exp as cexp
from fractions import Fraction
from itertools import product
from math import ceil, cos, cosh, exp, floor, fsum, isclose, log, pi, sqrt


if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def cyclic_gaps(points, period):
    x = sorted(t % period for t in points)
    return [b-a for a, b in zip(x, x[1:] + [x[0]+period])]


def placements():
    # Interlace the two projections and vary each marked pair independently.
    checked = 0
    for r in (1, 2, 3):
        length = 128
        M = 10*r*length
        gap = length//16
        for choice in product((-gap, gap), repeat=2*r):
            for orientation in (-1, 1):
                u = [10*(i//2)*length + orientation*(-1)**i*length + 2*x
                     for i, x in enumerate(choice)]
                delta = cyclic_gaps(u, M)
                assert min(delta) >= 2*length - 4*gap
                assert sum(delta) == M
                checked += 1
        # A spacing of 2L permits an actual collision across the seam.
        assert 0 in cyclic_gaps([length, -length], 2*length)
    assert checked == 168
    return checked


def matmul(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def trace_power(a, exponent):
    out = [[int(i == j) for j in range(len(a))] for i in range(len(a))]
    while exponent:
        if exponent % 2:
            out = matmul(out, a)
        a = matmul(a, a)
        exponent //= 2
    return sum(out[j][j] for j in range(len(a)))


def schatten():
    # Exact arithmetic. The matrix K is strictly diagonally dominant and SPD.
    k = [[6, 2, 1], [2, 7, 2], [1, 2, 4]]
    for seed in range(1, 11):
        b = [[v*(-1)**((seed + 2*i + 3*j + seed*i*j) % 7)
              for j, v in enumerate(row)] for i, row in enumerate(k)]
        b[1][2] -= 1 if b[1][2] > 0 else -1
        for p in (2, 4, 6, 10, 24):
            lhs = trace_power(matmul(list(zip(*b)), b), p//2)
            assert 0 < lhs < trace_power(k, p)
    rounded = False
    for M in range(180, 556, 4):
        for p in (12, 18, 26, 40):
            for n in (2, 4, 8):
                m = M//p
                assert M//4 < m*p <= M
                s = Fraction(M - n*m) / (1 - Fraction(n, p))
                assert s >= M
                assert Fraction(n, p) + (M - n*m)/s == 1
                rounded |= m*p != M
                if m*p != M:
                    # Rounding up on the marks forces a *shorter* blank trace.
                    assert Fraction(M - n*ceil(M/p)) / (1 - Fraction(n, p)) < M
    assert rounded


def chebyshev():
    # A cross bound decays with the maximum, not the sum of the two degrees.
    rho = 5/4
    assert rho < sqrt(2)
    half = (rho-1/rho)/4
    assert half/16 > 1/256
    assert 2/768 < 1/256
    ratio = rho/sqrt(2)
    for alpha in product(range(4), repeat=2):
        for beta in product(range(4), repeat=2):
            left, right = sum(alpha), sum(beta)
            term = rho**(left+right) / 2**max(left, right)
            assert term <= ratio**(left+right) + 1e-14
    # Recover a mixed Fourier coefficient on the two real grids and on
    # contours producing decay in only one group.
    for k, m in ((1, 4), (3, 2), (5, 5)):
        for du, dv in ((0, 0), (-log(2), 0), (0, -log(2))):
            total = 0j
            for i, j in product(range(16), repeat=2):
                u, v = 2*pi*i/16 + 1j*du, 2*pi*j/16 + 1j*dv
                total += ccos(k*u)*ccos(m*v)*cexp(-1j*(k*u + m*v))
            assert abs(total/256 - 0.25) < 1e-12


def barrier():
    b = 5.0
    for H in (20., 50., 150., 400.):
        u = pi/(4*b)

        def V(x, t):
            return sqrt(2)*cos(u*x)*cosh(u*t)/cosh(u*H)

        for i in range(-60, 61):
            x = b*i/60
            t = H*i/60
            assert min(V(x, H), V(x, -H)) >= 1-1e-13
            assert V(b, t) >= 0 and V(-b, t) >= 0
            assert V(x, t/2) <= 2*sqrt(2)*exp(-u*H/2)
        # A positive harmonic function has the circle mean property.
        radius = b/3
        average = fsum(V(1+radius*cos(2*pi*i/100),
                         H/4+radius*cos(2*pi*i/100-pi/2))
                       for i in range(100))/100
        assert isclose(average, V(1, H/4), rel_tol=2e-12, abs_tol=1e-45)
    for power in (30, 47, 85):
        # This large illustrative coefficient is not a physical scale fit.
        A = 250000
        log_delta = log(2*sqrt(2)) - pi*A*power/(8*b*2048)
        assert log_delta < -6*power
        assert log_delta + power + log(9) + 4*power < 0


def row_law():
    def prob(x, m):
        return (1+x*m)/2

    for q in range(1, 6):
        collision, product_reading = 0., 0.
        for cut in (-1., 1.):
            weights = [prob(h, cut/3) for h in (-1., 1.)]
            reads = [[(cut*(-1)**j + 2*h)/9 for j in range(q)] for h in (-1., 1.)]
            probs = []
            for signs in product((-1, 1), repeat=q):
                p = 0.
                for w, row in zip(weights, reads):
                    for z, value in zip(signs, row):
                        w *= prob(z, value)
                    p += w
                probs.append(p)
            assert isclose(sum(probs), 1)
            collision += 2**(q-1)*fsum(x*x for x in probs)
            for i, j in product(range(2), repeat=2):
                p = weights[i]*weights[j]/2
                for x, y in zip(reads[i], reads[j]):
                    p *= 1+x*y
                product_reading += p
        assert isclose(collision, product_reading)
        assert 1 < product_reading <= (1+1/9)**q


def orders():
    for b in (0, 1, 1.5, 1.95):
        for c in (0.5, 2):
            ratios, rates = [], []
            for x in (500, 1000, 2000):  # x = log R
                ratios.append((b-2)*x + 2*log(x))
                rates.append(((3-b)*x - 2*log(x) - log(1+c*x/2))/(c*x))
            assert ratios[2] < ratios[1] < ratios[0] < 0
            assert rates[0] < rates[1] < rates[2] < (3-b)/c
    # b=2, no logarithmic saving: the information cost fails this test.
    assert 2*log(1000) > 0


if __name__ == "__main__":
    num = placements()
    schatten()
    chebyshev()
    barrier()
    row_law()
    orders()
    print(f"planes: {num} cyclic placements, 50 exact kernel bounds, "
          "contours, barrier, 5 row laws and two-scale orders OK")
