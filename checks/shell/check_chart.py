"""Finite probes of the scaled diagonal charts in shell.tex."""

from cmath import atan, cosh, sinh
from itertools import product
from math import asinh, atanh, cos, cosh as ch, hypot, pi, sin, sinh as sh, sqrt, tanh

if not __debug__:
    raise SystemExit("Run with assertions enabled.")

S = pi / 4


def parameter(a):
    return tanh(2 * atanh(tanh(a / 2) / sqrt(2)))


def chart(a, u, y):
    b = parameter(a)
    w = complex(u, y)
    z = 2 * atan(b * sinh(w))
    dz = 2 * b * cosh(w) / (1 + (b * sinh(w)) ** 2)
    other = 2 * atan(b * sinh(complex(-u, y)))
    omega, p = (z + other) / (2 * a), (z - other) / (2 * a)
    assert max(abs(omega.real), abs(p.imag)) < 1e-13
    # Jacobian (Y,P) with respect to (y,u), computed independently.
    return omega.imag, p.real, dz.real / a, abs(dz / a) ** 2


def fixed_momentum(a, target, y):
    lo, hi = -3.0, 3.0
    for _ in range(54):
        mid = (lo + hi) / 2
        if chart(a, mid, y)[1] < target:
            lo = mid
        else:
            hi = mid
    energy, p, pu, det = chart(a, (lo + hi) / 2, y)
    assert abs(p - target) < 5e-13 and pu > 0.8 and det > 0.8
    return energy


def test_chart():
    pts, paths = 0, 0
    for a in (0.04, 0.02, 0.01, 0.005, 0.0025):
        for j, k in product(range(-16, 17), range(13)):
            u, y = j / 8, S * k / 12
            e, p, pu, det = chart(a, u, y)
            t = 1e-5
            ey, py = (
                (chart(a, u, y + t)[i] - chart(a, u, y - t)[i]) / (2 * t)
                for i in (0, 1)
            )
            eu, pu0 = (
                (chart(a, u + t, y)[i] - chart(a, u - t, y)[i]) / (2 * t)
                for i in (0, 1)
            )
            assert abs(ey * pu0 - eu * py - det) < 1e-7
            assert abs(pu - pu0) < 1e-8
            assert pu > 0.8 and det > 0.8
            assert abs(e - sqrt(2) * sin(y) * ch(u)) <= 100 * a * a
            assert abs(p - sqrt(2) * cos(y) * sh(u)) <= 100 * a * a
            pts += 1
        for j in range(-12, 13):
            p = j / 4
            levels = [fixed_momentum(a, p, S * k / 32) for k in range(33)]
            assert abs(levels[0]) < 1e-14
            assert all(t > z for t, z in zip(levels[1:], levels))
            edge = levels[-1]
            # Free massive lattice propagator. The rescaled energy at zero is 1.
            free = 2 * asinh(hypot(sh(a / 2), sin(a * p / 2))) / a
            assert edge <= free + 1e-12
            assert abs(edge - hypot(1, p)) <= 32 * a * a
            assert abs(free - hypot(1, p)) <= 32 * a * a
            paths += 1
    return pts, paths


def test_strips():
    n = 0
    for i, j in product(range(-32, 33), repeat=2):
        # Scale imaginary parts by pi/64 to avoid a rounding test at the boundary.
        assert (abs(i + j) + abs(i - j) < 32) == (max(abs(i), abs(j)) < 16)
        n += 1
    # Separate inequalities on the diagonal variables would overrun the diamond.
    i, j = 20, 1
    assert max(abs(i + j), abs(i - j)) < 32 and abs(i + j) + abs(i - j) >= 32
    return n


if __name__ == "__main__":
    pts, paths = test_chart()
    print(f"Checked {pts} chart points and {paths} fixed-momentum curves.")
    print(f"Checked {test_strips()} strip identities and the diamond control.")
