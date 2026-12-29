"""Exact finite checks for two-direction spectra and weighted phase signatures."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import comb, isqrt, prod

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


@dataclass(frozen=True)
class Z:
    """A complex number with rational coordinates."""
    x: F
    y: F = F(0)

    def __add__(self, other):
        if not isinstance(other, Z):
            other = Z(other)
        return Z(self.x+other.x, self.y+other.y)

    __radd__ = __add__

    def __neg__(self):
        return Z(-self.x, -self.y)

    def __mul__(self, other):
        if not isinstance(other, Z):
            other = Z(other)
        return Z(self.x*other.x-self.y*other.y, self.x*other.y+self.y*other.x)

    __rmul__ = __mul__

    def __pow__(self, n):
        return prod([self]*n, start=Z(1))

    def conj(self):
        return Z(self.x, -self.y)

    def sq(self):
        return self.x**2+self.y**2


def circle(t):
    return Z(F(1-t*t, 1+t*t), F(2*t, 1+t*t))


def polynomial(roots):
    """Multiply the linear factors, storing low coefficients first."""
    coeff = [Z(1)]
    for z in roots:
        assert z.sq() == 1
        coeff = [a + (-z)*b for a, b in zip([Z(0)]+coeff, coeff+[Z(0)])]
    for z in roots:
        assert sum(c*z**k for k, c in enumerate(coeff)) == Z(0)
    # Compare magnitudes to binomials without rounded square roots.
    assert all(c.sq() <= comb(len(roots), k)**2 for k, c in enumerate(coeff))
    assert coeff[0].sq() == 1
    return coeff


def check_filter(q, c, omega, zeta, amplitude):
    size = len(q)
    assert size == isqrt(size)**2 == len(c) == len(omega) == len(zeta)
    assert min(q) > 0 and min(c) >= 0
    p = polynomial(zeta + [z.conj() for z in zeta])
    recurrence = polynomial(omega)
    assert all(b.y == 0 for b in p) and sum(abs(b.x) for b in p) <= 2**(2*size)
    pq = [sum(b.x*x**k for k, b in enumerate(p)) for x in q]
    for x, y in zip(q, pq):
        assert y == prod((Z(x)+(-z)).sq() for z in zeta)
        assert y >= (x-1)**(2*size)

    # Only s >= 1 is measured. Use the shifted polynomial z P(z) in r.
    errors, filtered = [], []
    for s in range(1, size+1):
        amps = amplitude(s)
        assert len(amps) == size
        forward = [sum(w*t**r*z**s for t, w, z in zip(q, c, omega))
                   for r in range(1, 2*size+2)]
        transverse = [sum(b*z**r for b, z in zip(amps, zeta))
                      for r in range(1, 2*size+2)]
        errors.extend((a+(-b)).sq() for a, b in zip(forward, transverse))
        assert sum(a*b for a, b in zip(transverse, p)) == Z(0)
        filtered.append(sum(a*b for a, b in zip(forward, p)))
        assert filtered[-1] == sum(w*x*y*z**s for x, w, y, z in zip(q, c, pq, omega))
    eps2 = max(errors)
    assert max(x.sq() for x in filtered) <= 2**(4*size)*eps2

    # Recover s = 0 from the measured rows, independently of the direct sum.
    recovered = (-recurrence[0].conj())*sum(a*b for a, b in zip(recurrence[1:], filtered))
    assert recovered == Z(sum(w*x*y for x, w, y in zip(q, c, pq)))
    lower = sum(w*x*(x-1)**(2*size) for x, w in zip(q, c))
    assert 0 <= lower <= recovered.x
    assert recovered.sq() <= 2**(6*size)*eps2
    return lower, eps2


def check_filters():
    one, i = Z(1), Z(0, 1)
    z, near = circle(3), circle(10**8)
    c = [F(2, 3), F(1, 5), F(1, 10), F(1, 30)]
    omega = [one, i, i, near]
    zeta = [one, z, z, z.conj()]

    def constant(s):
        return [sum(w*b**s for w, b in zip(c, omega)), Z(0), Z(0), Z(0)]

    assert check_filter([F(1)]*4, c, omega, zeta, constant) == (0, 0)
    lower, eps2 = check_filter([F(1), F(1), F(1), 1-F(1, 10**12)],
                               c, omega, zeta, constant)
    assert 0 < lower and 0 < eps2 < F(1, 10**22)
    # Repeated phases can be arbitrarily close to distinct ones on the circle.
    lower, eps2 = check_filter([F(10**6), F(1, 10**6), F(1), F(3, 2)],
                               c, [near, -one, near, i], [z, i, -one, near],
                               lambda s: [z**s, near**s, Z(3, 4), -i])
    assert 0 < lower < eps2
    lower, eps2 = check_filter([F(2)], [F(1)], [i], [-one], lambda s: [Z(0)])
    assert lower == 2 and eps2 == 64

    # All but the last measured row cancel among the fourth roots of unity.
    phases = [one, i, -one, -i]
    assert [sum(z**s for z in phases) for s in range(1, 5)] == [Z(0)]*3 + [Z(4)]
    lower, eps2 = check_filter([F(2)]*4, [F(1, 4)]*4, phases, [one]*4,
                               lambda s: [Z(0)]*4)
    assert lower == 2 and eps2 == 2**18


def adjoint(a):
    return [[x.conj() for x in row] for row in zip(*a)]


def multiply(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def diagonal(values):
    return [[v if i == j else Z(0) for j in range(len(values))]
            for i, v in enumerate(values)]


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def check_groups():
    # The first two levels have the same Boltzmann factor and can rotate.
    raw = [F(1), F(1), F(1, 2), F(1, 3)]
    weights = [p/sum(raw) for p in raw]
    rho = diagonal([Z(p) for p in weights])
    masses = [weights[0]+weights[2], weights[1]+weights[3]]
    assert masses == [F(9, 17), F(8, 17)]
    a, b = Z(F(3, 5)), Z(0, F(4, 5))
    u = diagonal([Z(1)]*4)
    u[0][:2], u[1][:2] = [a, b], [b, a]
    assert multiply(u, adjoint(u)) == diagonal([Z(1)]*4)

    def compress(x):
        return multiply(multiply(u, diagonal([x[0], x[1], x[0], x[1]])), adjoint(u))

    f, g = [Z(2, 3), Z(-1, 2)], [Z(4, -2), Z(0, 1)]
    x, y = compress(f), compress(g)
    assert x[0][1] != Z(0) and multiply(x, rho) == multiply(rho, x)
    assert multiply(x, y) == multiply(y, x) == compress([v*w for v, w in zip(f, g)])
    assert adjoint(x) == compress([v.conj() for v in f])
    for h, k in ((f, f), (f, g), (g, f), (g, g)):
        gram = trace(multiply(rho, multiply(compress(h), adjoint(compress(k)))))
        assert gram == sum(p*v*w.conj() for p, v, w in zip(masses, h, k))
    return x


def check_fourth(x, n, width):
    assert n % 10 == 0 and 4*width < n
    rates = [F(1), F(3, 4), F(1, 3), F(1, 100)]

    def heat(k):
        return diagonal([Z(r**k) for r in rates])

    gram = multiply(x, adjoint(x))
    row = sum(r**(3*n//5)*sum(v.sq() for v in entries)
              for r, entries in zip(rates, x))
    right = multiply(heat(n//2-2*width), gram)
    bound = trace(heat(n//5+4*width))*trace(multiply(right, right))
    assert bound.y == 0 and row**2 <= bound.x
    return bound.x-row**2


if __name__ == "__main__":
    check_filters()
    matrix = check_groups()
    assert check_fourth(diagonal([Z(1)]*4), 10, 1) == 0
    assert check_fourth(matrix, 30, 2) > 0
    print("Two-axis elimination, grouped signatures and fourth moments checked exactly.")
