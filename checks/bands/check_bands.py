"""Finite diagnostics for transfer-band arguments. Standard library only."""

import cmath
import math
from fractions import Fraction
from itertools import product


def hyperbola(y, s):
    return (math.sinh(y)**2 - math.sin(s)**2) / (math.cosh(y) + math.cos(s))**2


def check_strip():
    count = 0
    for a in (0.0001, 0.01, 0.1, 0.25, 0.5):
        b = math.tanh(a / 2)
        diagonal = 4 * math.atanh(b / math.sqrt(2))
        assert a < diagonal < 2 * a
        assert abs(hyperbola(diagonal / 2, 0) / b**2 - 0.5) < 1e-14
        assert hyperbola(1.001 * diagonal / 2, 0) > b**2 / 2
        assert abs(math.tanh(diagonal / 2)**2 / 2 - b**2 / (1 + b**2 / 2)**2) < 1e-15
        for i, j in product(range(-20, 21), range(10)):
            s, y = (math.pi / 2) * i / 20, j * diagonal / 20
            z = s + 1j * y
            value = hyperbola(y, s)
            assert value <= hyperbola(y, 0) + 1e-15 < b**2 / 2
            w = cmath.asinh(cmath.tan(z / 2) / b)
            assert abs(2 * cmath.atan(b * cmath.sinh(w)) - z) < 4e-14
            assert abs(w.imag) < math.pi / 4
            other = cmath.log(cmath.tan((z + math.pi) / 4))
            assert abs(other.imag) < math.pi / 4
            count += 1
    return count


def bernstein(z, n):
    return sum(
        math.comb(n, j) * z**j * (1 - z)**(n - j)
        for j in range(n // 2 + 1, n + 1)
    )


def check_separation():
    for n in (3, 7, 15, 27):
        assert bernstein(Fraction(1, 2), n) == Fraction(1, 2)
        assert bernstein(Fraction(1, 4), n) < Fraction(1, 2)
        assert bernstein(Fraction(3, 4), n) > Fraction(1, 2)
        expanded = [
            sum(
                math.comb(n, j) * math.comb(n - j, k - j) * (-1)**(k - j)
                for j in range(n // 2 + 1, k + 1)
            ) for k in range(n + 1)
        ]
        assert sum(map(abs, expanded)) <= 3**n
    for energy in (1e-5, 0.002, 0.02):
        for slope in (-0.8, -0.2, 0, 0.2, 0.8):
            x, y = math.exp(-energy), cmath.exp(1j * slope * energy)
            axis = (1 - x) / (2 - x - y)
            transverse = (1 - y) / (2 - x - y)
            assert axis.real > 0.59 and transverse.real < 0.41
            assert abs(axis + transverse - 1) < 2e-11
            for eps in (0, 1e-4, 1):
                assert abs((1 - x) / (2 + eps - x - y)) <= 1 + 2e-11
                assert abs((1 - y) / (2 + eps - x - y)) <= 1 + 2e-11
    # Slopes above one interchange the two regions.
    x, y = math.exp(-0.002), cmath.exp(0.004j)
    assert ((1 - x) / (2 - x - y)).real < 0.5
    for i in range(16):
        z = 0.01 * cmath.exp(1j * math.tau * i / 16)
        assert abs(bernstein(z, 7)) < 4e-7
        assert abs(bernstein(1 - z, 7) - 1) < 4e-7


def check_interpolation():
    f = Fraction
    for n in range(32, 193, 16):
        nodes = [f(i, n) for i in range(n // 8, n // 8 + n // 16)]
        coeff = [
            math.prod(-x / (a - x) for x in nodes if x != a)
            for a in nodes
        ]
        degree = len(nodes) - 1
        bound = f(n, 2)**degree / math.factorial(degree)
        assert sum(map(abs, coeff)) <= bound
        for j in range(degree + 1):
            assert sum(c * x**j for c, x in zip(coeff, nodes)) == int(j == 0)
        error = 1 - sum(c / (1 - x / 2) for c, x in zip(coeff, nodes))
        assert abs(error) <= 2 * f(1, 3)**len(nodes)
        assert error != 0


def check_phase_products():
    first, second = Fraction(1, 3), Fraction(1, 5)
    common = [first**2, second**2]
    independent = [u * v for u, v in product((first, second), repeat=2)]
    assert set(independent) - set(common) == {Fraction(1, 15)}
    for n in range(1, 12):
        true_moment = sum(x**n for x in common) / 2
        wrong_moment = sum(x**n for x in independent) / 4
        assert true_moment - wrong_moment == (first**n - second**n)**2 / 4


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    points = check_strip()
    check_separation()
    check_interpolation()
    check_phase_products()
    print(f"Band checks passed for {points} strip points, separation, interpolation and mixtures.")
