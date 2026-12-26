"""Fixed-energy variant and a finite reflection average for products.tex."""

from fractions import Fraction as Q
from itertools import product
from math import exp, log

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def fractions():
    seen = 0
    for theta in (Q(1, 100), Q(1, 3), Q(1, 2), Q(99, 100), Q(999, 1000)):
        target = (1 + theta) / 2
        alpha = (1 + target) / 2
        for r, h in product((1, 17, 100), (1, 8, 21)):
            t = int(target * r * h / (2 * (alpha - target))) + 1
            assert alpha * t / (t + Q(r * h, 2)) > target
            seen += 1
    # The fixed-interval split counts levels through the endpoint.
    for radius in (10, 100, 1000):
        n = 4
        energies = (0.0, 0.0, 0.01, 0.1, 0.11, 1.0, 5.0)
        u = energies[n - 1]
        assert sum(e <= u for e in energies) == n

        def thermal(s):
            return sum(exp(-radius * s * e) for e in energies)

        for a in (0.1, 0.3, 0.9):
            b = (1 + a) / 2
            assert log(thermal(b)) <= log(n + thermal(a) * exp(-(b - a) * radius * u))
    return seen


def reflection():
    # A periodic binary chain with symmetric positive transfer. Every insertion is
    # a single-site average on its interval. The conjugation reverses the signs of
    # the imaginary parts and the interval indices are independent.
    t = np.array([[0.94, 0.07], [0.07, 0.85]])
    size = 128

    def evaluate(indices):
        a = np.eye(2, dtype=complex)
        for k in range(size):
            if k in indices:
                a = a @ np.diag(indices[k])
            a = a @ t
        return np.trace(a) / np.trace(np.linalg.matrix_power(t, size))

    original = np.array([1 + 0.6j, -0.2j])
    population = [{k: original} for k in (3, 4, 5)]
    for m in (1, 2, 4):
        before = sum(map(evaluate, population)) / len(population)
        reflected = [{16 * m - j: np.conj(f) for j, f in e.items()} for e in population]
        assert all(set(u).isdisjoint(v) for u, v in product(population, reflected))
        population = [a | b for a, b in product(population, reflected)]
        assert len(population) == 3 ** (2 * m)
        after = sum(map(evaluate, population)) / len(population)
        assert abs(after.imag) < 1e-10 and after.real + 1e-10 >= abs(before) ** 2
    return len(population)


if __name__ == "__main__":
    print(
        f"Checked {fractions()} allocations, 9 thermal splits and {reflection()} reflected tuples."
    )
