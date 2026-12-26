"""Arithmetic checks for continuation radii, sums and conditioning in shell.tex."""

from fractions import Fraction as Q
from itertools import product
from math import asinh, floor, hypot, log, sqrt

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def continuation():
    n = 0
    for j, k in product(range(3, 14), range(5, 129, 3)):
        c = Q(1, 2**j)
        delta = Q(1, 2**k)
        eta = c**3 / 1024
        depth = eta * delta
        r = c * depth
        radius = delta / 4
        assert radius > r
        assert r**3 * radius > (3 * depth) ** 4
        # An inadequate vertical shift loses the gain in the fourth root.
        bad = Q(1, 16) * delta
        assert (c * bad) ** 3 * radius <= bad**4
        h = float(delta / 4)
        retained = log(4) / log(1 / (4 * h))
        assert 0 < retained < 1
        assert abs(log(4) / log(8) - 2 / 3) < 1e-15
        for hops in (0, 1, 16, 48):
            ln_gain = log(2) * retained * (2 / 3) ** hops
            assert ln_gain >= 0.9 * (2 / 3) ** hops / (1 + abs(log(float(delta))))
        n += 1
    return n


def conditioning():
    # Two invariant components with disjoint available energies.
    masses = (Q(2), Q(3))
    weights = (Q(1, 4), Q(3, 4))
    same, independent = {}, {}
    for mass, weight in zip(masses, weights):
        same[2 * mass] = weight
        for other, q in zip(masses, weights):
            z = mass + other
            independent[z] = independent.get(z, 0) + weight * q
    assert 5 not in same and independent[5] == Q(3, 8)
    assert sum(same.values()) == sum(independent.values()) == 1
    # Availability on a common invariant event is sufficient.
    a, b = (Q(1, 3), 0), (Q(1, 5), Q(1, 2))
    assert sum(w * x * y for w, x, y in zip(weights, a, b)) == Q(1, 60)


def shell_sums():
    n = 0
    for mu, mag, excess in product((0.01, 0.25, 1, 3), range(11), (0, 0.1, 1, 4)):
        total = hypot(2 * mu, mag) + excess
        # Split in one dimension in the direction of the target vector.
        lo, hi = 0, total + mag
        for _ in range(65):
            t = (lo + hi) / 2
            value = hypot(mu, mag / 2 + t) + hypot(mu, mag / 2 - t)
            if value > total:
                hi = t
            else:
                lo = t
        assert abs(value - total) < 2e-12
        n += 1
    for e, q, k in product((1, 3, 10), range(11), range(1, 8)):
        p = e * q / 10
        b = 1 / 2**k
        plus = floor((e + p) / (2 * b))
        minus = floor((e - p) / (2 * b))
        assert abs((plus + minus) * b - e) <= 2 * b
        assert abs((plus - minus) * b - p) <= b + 1e-13
        n += 1
    return n


def free_scaling():
    # A free one-particle relation differs from a hyperbola at order m^3.
    from math import sin, sinh

    count = 0
    for d, k, j in product(range(1, 7), range(4, 15), range(7)):
        mass = 2.0 ** (-k)
        speed_parameter = j / 3
        p = mass * speed_parameter / sqrt(d)
        energy = 2 * asinh(hypot(sinh(mass / 2), sqrt(d) * sin(p / 2)))
        target = mass * hypot(1, speed_parameter)
        assert abs(energy - target) <= 4 * mass**3
        assert mass**3 <= mass**3 * (1 - log(mass)) ** d
        count += 1
    return count


if __name__ == "__main__":
    conditioning()
    print(f"Checked {continuation()} radii and a mixture counterexample.")
    print(
        f"Checked {shell_sums()} spectral sums and {free_scaling()} free mass scalings."
    )
