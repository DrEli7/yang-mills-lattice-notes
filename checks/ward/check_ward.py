"""Finite algebra and scale checks for the stress tensor Ward argument."""

from fractions import Fraction as F
from math import sqrt

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def adjoint(a):
    return [[z.conjugate() for z in row] for row in zip(*a)]


def multiply(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def combine(a, b, factor=1):
    return [[x + factor*y for x, y in zip(u, v)] for u, v in zip(a, b)]


def bracket(a, b):
    diff = combine(multiply(a, b), multiply(b, a), -1)
    return [[1j*z for z in row] for row in diff]


def weight(a, k, left, right):
    # K^left A K^right for K diagonal.
    return [[x**left * z * y**right for z, y in zip(row, k)] for row, x in zip(a, k)]


def frobenius(a):
    return sqrt(sum(abs(z)**2 for row in a for z in row))


def check_expansion():
    a = [
        [1, 2+1j, -3j, 4],
        [2-1j, -1, 1-2j, -1j],
        [3j, 1+2j, 3, -2+3j],
        [4, 1j, -2-3j, 2],
    ]
    assert a == adjoint(a)
    for k in [(1., 1.25, 1.75, 2.), (2.5, 1., 1., 1.5)]:
        diag = [[x if i == j else 0 for j in range(len(k))] for i, x in enumerate(k)]
        c = bracket(a, diag)
        d = bracket(a, c)
        assert c == adjoint(c) and d == adjoint(d) and frobenius(c) > 1
        for n in (1, 2, 4, 7):
            w = weight(c, k, -n, -n)
            direct = bracket(a, w)
            main = weight(d, k, -n, -n)
            scale = frobenius(main) + frobenius(direct)
            for shift in (0, 1):
                rhs = main
                for j in range(1, n+1):
                    term = multiply(weight(w, k, n-j, n+j-1+shift), w)
                    rhs = combine(rhs, combine(term, adjoint(term)), -1)
                residual = frobenius(combine(rhs, direct, -1)) / scale
                if shift == 0:
                    assert residual < 2e-14
                else:
                    # Shifting the middle power by one must break the identity.
                    assert residual > 1e-4


def check_narrow_bands():
    # Disconnected energy clusters with nonconstant spacings inside each one.
    for step in (4, 8, 12, 16):
        delta = 2.**(-step)
        k = [1., 1.+delta, 1.+3*delta, 2., 2.+2*delta, 2.+3*delta]
        w = [[complex(i+j+1, i-j) if abs(x-y) <= 2*delta else 0
              for j, y in enumerate(k)] for i, x in enumerate(k)]
        assert w == adjoint(w)
        # A column norm bounds ||W|| from below, Frobenius bounds the error above.
        lower = max(sqrt(sum(abs(z)**2 for z in col)) for col in zip(*w))
        for a in (-5.5, -0.5, 0.5, 2.5, 5.5):
            error = frobenius(combine(weight(w, k, -a, a), w, -1))
            assert 0 < error / lower < 32*delta
        # Removing the transfer restriction can give an order-one error.
        w[0][-1] = w[-1][0] = 4
        assert frobenius(combine(weight(w, k, -2, 2), w, -1)) > 10


def check_exponents():
    dim = 3
    # The error uses tau ||l_tau||_1 ||grad g_tau||_infinity.
    # The Ward term uses tau ||grad(g_tau l_tau)||_1.
    error = 1 + 0 + (dim+1)
    ward = 1 + (2*dim+1) - dim
    assert error == ward == 5
    alpha = F(ward, 2) - 1
    assert alpha == F(3, 2)
    # Balance tau^alpha and G/tau.
    gamma = alpha / (1+alpha)
    assert gamma == F(3, 5)
    # R = d^-1 b^-a. Both b^2 and (Rd)^-K have exponent two.
    a, order = F(1, 18), 36
    assert a*(order-1) < a*order == 2
    p, q = dim*gamma, (2-dim*a)*gamma
    assert p == F(9, 5) and q == F(11, 10)
    critical_a = (2-1/gamma)/dim
    assert a < critical_a == F(1, 9) and (2-dim*critical_a)*gamma == 1

    # Check the equality recursion b' = 4 d^-p b^q in x = -log_2 b.
    # The affine solution x_n = slope*n + intercept separates the two regimes.
    slope = p/(q-1)
    intercept = (slope+2+2*p)/(q-1)
    assert (slope, intercept) == (18, 236)
    for offset in (-1, 0, 1):
        x = intercept+offset
        for n in range(100):
            radius = (1+F(1, 2**n))/2
            next_radius = (1+F(1, 2**(n+1)))/2
            assert radius-next_radius == F(1, 2**(n+2))
            assert x == slope*n + intercept + offset*q**n
            x = q*x - 2 - p*(n+2)
        assert (x < 0) == (offset < 0)


if __name__ == "__main__":
    check_expansion()
    check_narrow_bands()
    check_exponents()
    print("Weighted commutators, transfer bands and Ward iteration exponents checked.")
