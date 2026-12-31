"""Finite checks of scale selection and harmonic measure on a cut disk."""

from math import asin, atan, ceil, cos, hypot, log, pi, sin, tan

import numpy as np


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def check_selection():
    # x=log(v/u). These are log(B(v)/B(u)) for v>=u.
    x = np.arange(1025) / 16
    step = 10 * (x >= 1) + 6 * (x >= 7) + 19 * (x >= 20)
    linear = x / 2
    tests = 0
    for eps in (1 / 4, 1 / 8, 1 / 16):
        for values in (np.zeros_like(x), linear, step):
            assert values[0] >= 0 and np.all(np.diff(values) >= 0)
            root = np.sqrt(1 + values)
            objective = root - eps * x
            # The step maxima occur at jump points or zero. For the
            # linear profile the stationary point, if positive, is on the grid.
            if values is linear:
                optimum = max(0, 2 * ((1 / (4 * eps)) ** 2 - 1))
                assert x[objective.argmax()] == optimum
            candidates = np.flatnonzero(objective >= objective.max() - eps)
            assert len(candidates) > 1
            for i in candidates:
                h = x[i:] - x[i]  # log s
                q = ceil(4 * eps * root[i])
                assert np.all(root[i:] <= root[i] + eps * (1 + h) + 1e-12)
                assert np.all(values[i:] - values[i] <= q * (1 + h) + h**2 + 1e-12)
                tests += len(h)

    # At the left endpoint, q=1 for all the eps above. A jump at log s=1
    # shows why choosing the initial scale without checking the score fails.
    assert step[16] - step[0] == 10 > 1 * (1 + 1) + 1**2
    return tests


def integrate(function, lo, hi, nodes, weights):
    """Composite Gauss-Legendre quadrature with panels of width at most one."""
    panels = max(1, ceil(hi - lo))
    half = (hi - lo) / (2 * panels)
    centers = lo + (2 * np.arange(panels) + 1) * half
    points = centers[:, None] + half * nodes
    return half * np.sum(function(points) * weights)


def check_disk(q, a, nodes, weights):
    # z -> ((z+a)/(a-z))**power maps the part of the disk below the
    # real axis to the lower half-plane. Its real chord maps to (0,infinity).
    radius = hypot(q, a)
    alpha = atan(a / q)
    power = pi / (pi - alpha)
    gamma = power * alpha
    z0 = -1j * q
    center = ((z0 + a) / (a - z0)) ** power
    np.testing.assert_allclose(center, -cos(gamma) - 1j * sin(gamma), atol=2e-14)
    assert center.imag < 0
    theta = np.linspace(2 * alpha, 2 * pi - 2 * alpha, 39)
    # Avoid subtracting q from the almost equal radius*cos(theta).
    shift = a * a / (radius + q)
    arc = -radius * np.sin(theta) + 1j * (shift - 2 * radius * np.sin(theta / 2) ** 2)
    assert np.all(arc.imag < 0)
    mapped = ((arc + a) / (a - arc)) ** power
    np.testing.assert_allclose(np.angle(-mapped), 0, atol=2e-12)

    # Put x=a*tanh(y). The pulled-back half-plane Poisson density
    # in y is smooth and has tails bounded by 2*power*exp(-2*power*|y|).
    def density_y(y):
        return power * sin(gamma) / (pi * (np.cosh(2 * power * y) + cos(gamma)))

    y = np.linspace(-22, 22, 881)
    density_x = density_y(y) * np.cosh(y) ** 2 / a
    # cosh(2*power*y) >= cosh(2*y) puts the maximum at y=0.
    # Convexity gives tan(power*alpha/2) <= power*tan(alpha)/2.
    peak = power * tan(gamma / 2) / (pi * a)
    np.testing.assert_allclose(density_x.max(), peak, rtol=1e-13, atol=0)
    assert peak <= power**2 / (2 * pi * q) <= 1 / (pi * q)
    assert np.all((0 <= density_x) & (density_x <= (1 + 1e-12) / (pi * q)))
    x = np.linspace(-0.98 * a, 0.98 * a, 99)
    image = ((x + a) / (a - x)) ** power
    derivative = image * power * 2 * a / (a**2 - x**2)
    direct = -center.imag * derivative / (pi * abs(image - center) ** 2)
    change = density_y(np.arctanh(x / a)) * a / (a**2 - x**2)
    np.testing.assert_allclose(direct, change, rtol=2e-7, atol=1e-16)
    chord = integrate(density_y, -22, 22, nodes, weights)
    # The image of the center has argument -pi+gamma.
    exact = alpha / (pi - alpha)
    np.testing.assert_allclose(chord, exact, rtol=2e-13, atol=1e-18)
    # Omitting the power would give the entire lower half-plane's
    # Poisson mass on the chord, 2*alpha/pi, strictly too large.
    assert alpha / pi <= chord < 2 * alpha / pi

    # Depth s=q-radius*cos(theta). For s>=1, q*(1-cos(theta))<=9s/8,
    # so log_+(q/s) <= 2 log_+(3*pi/(4*|theta|)) on [-pi,pi].
    theta0 = 2 * asin(((1 + shift) / (2 * radius)) ** 0.5)
    assert 2 * theta0 * q**0.5 <= 3 * pi / 2

    def integrand(log_theta):
        angle = np.exp(log_theta)
        depth = 2 * radius * np.sin(angle / 2) ** 2 - shift
        assert np.all(depth >= 1 - 1e-12)
        return np.maximum(0, np.log(q / depth)) * angle

    integral = 2 * integrate(integrand, log(theta0), log(pi / 2), nodes, weights)
    assert 0 <= integral <= 3 * pi
    return chord / (alpha / pi), integral


def check_pressure_bands():
    # The length of a transfer interval and spatial spacing may differ.
    # Using the larger spacing controls the cone at every frequency.
    for w in (0.003, 0.5, 1, 2, 1.0e4):
        transfer = 1 / w
        spacing = max(1, transfer)
        for shell in range(1, 50):
            dist = spacing * shell
            cone = (0.75 * dist - 2) / transfer
            worst = 0.75 * shell - 2
            if worst >= 0:
                assert cone >= worst - 1e-12

    # Cost for covering a complete spectrum window by factor-two bands.
    n = 0
    for d in (1, 0.8, 0.125, 1.0e-8, 1.0e-72):
        for b in (1, 2.5, 8, 19.25, 1.0e5):
            first, price = d, 0
            while True:
                price += max(1, first**-3)
                if 2 * first >= b:
                    break
                first *= 2
            assert price <= 2 * (d**-3 + 1 + log(b))
            n += 1

    # A large jump is allowed after the starting scale. Pick the
    # best dyadic scale before checking the relative growth bound.
    j = np.arange(301)
    height = 17 * (j >= 1) + 29 * (j >= 5) + 201 * (j >= 18) + 0.5 * j
    for q in (3, 8, 16, 32):
        selected = int(np.argmax(height - q * j))
        growth = height[selected:] - height[selected]
        assert np.all(growth <= q * (j[selected:] - selected))
        if q == 3:
            assert selected == 18
    return n


def check_history():
    # In a finite positive measure, J_p(t) is exactly t^8 times the
    # weighted kernel. Compare direct integration to the dyadic band
    # contribution in the proof, even across many decades of energy.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    total = 0
    for p in (5, 8, 11.5):
        for z in (1, 1.1, 2, 3, 16, 64, 256, 1024):

            def kernel(x):
                return np.exp(-x) * np.expm1(-x) ** 2

            def density(x):
                return x ** (2 * p - 1) * kernel(x)

            band = integrate(density, 0.5, 1, nodes, weights)
            # y=x/z turns the normalized interval into [0,z].
            rescaled = integrate(density, 0, z, nodes, weights)
            # Use extra panels for the narrow peak near y=0 at large z.
            panels = ceil(z / 32)
            direct = sum(
                integrate(
                    lambda y: y ** (2 * p - 1) * kernel(z * y),
                    j / panels,
                    (j + 1) / panels,
                    nodes,
                    weights,
                )
                for j in range(panels)
            )
            assert rescaled >= band > 0
            np.testing.assert_allclose(rescaled, z ** (2 * p) * direct, rtol=2e-9)
            total += 1
    return total


def main():
    print(f"History kernels={check_history()}")
    print(f"Pressure windows={check_pressure_bands()}")
    pairs = check_selection()
    nodes, weights = np.polynomial.legendre.leggauss(24)
    cases = [
        check_disk(q, a, nodes, weights)
        for q in (1, 1.25, 2, 4, 17, 128, 1024, 65536)
        for a in (0.01, 0.125, 0.25, 0.49)
    ]
    ratios, integrals = zip(*cases, strict=True)
    print(f"Scale pairs={pairs}, initial-scale counterexample: 10 > 3.")
    print(f"Cut disks={len(cases)}, least chord ratio={min(ratios):.9f}.")
    print(f"Largest sampled angular integral={max(integrals):.8f} < 3*pi.")
    print("These finite checks do not establish a field-theory estimate.")


if __name__ == "__main__":
    main()
