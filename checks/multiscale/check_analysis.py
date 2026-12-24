"""Finite checks of derivative, probability and spectral estimates in multiscale.tex."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, factorial, sqrt, prod
from random import Random

if not __debug__:
    raise RuntimeError("Enable assertions for these checks.")


def convolution(left, right):
    out = defaultdict(F)
    for x, a in left.items():
        for y, b in right.items():
            out[tuple(i + j for i, j in zip(x, y, strict=True))] += a * b
    return dict(out)


def energy(poly, t, slot=None):
    """A polynomial is stored as ordinary Taylor coefficients at one point."""
    return sum(
        value**2 * prod(factorial(i) for i in key) * t**sum(key)
        for key, value in poly.items()
        if sum(key) and (slot is None or key[slot])
    )


def product_rule():
    rng = Random(70113)
    unit = (0, 0, 0, 0)
    t = F(1, 127)
    count = 0
    for n in range(2, 6):
        for case in range(8):
            profiles = []
            result = {unit: F(1)}
            for i in range(n):
                first, second = i % 4, (i + case + 1) % 4
                profile = {unit: F(1)}
                for r, s in ((1, 0), (0, 1), (1, 1), (2, 0)):
                    key = list(unit)
                    key[first] += r
                    key[second] += s
                    profile[tuple(key)] = F(rng.randrange(1, 7), 5)
                result = convolution(result, profile)
                profiles.append(profile)
            multiplicity = max(sum(any(k[i] for k in p) for p in profiles) for i in range(4))
            scale = multiplicity * t
            bounds = [1 + energy(p, scale) for p in profiles]
            assert energy(result, t) <= prod(bounds) - 1
            for slot in range(4):
                rhs = sum(energy(p, scale, slot) * prod(bounds[:i] + bounds[i + 1:])
                          for i, p in enumerate(profiles))
                assert energy(result, t, slot) <= rhs
                count += 1
    print(count, "exact anchored derivative estimates checked.")


def displaced_rows():
    rng = Random(11412)
    for width, spacing in product((4, 16, 64, 128), (1, 2, 4)):
        rows = [[rng.randrange(100) for _ in range(7)] for _ in range(width)]
        shifts = range(0, width, spacing)
        expanded = [[0] * 7 for _ in range(2 * width)]
        for j in shifts:
            for i, line in enumerate(rows):
                for k in range(7):
                    expanded[i + j][k] += line[k]
        mixed = sum(sqrt(sum(e * e for e in line)) for line in rows)
        norm = sqrt(sum(e * e for line in expanded for e in line)) / len(shifts)
        assert norm <= mixed / sqrt(len(shifts)) + 1e-12
    print("Displaced-row convolution checked at 12 widths and spacings.")


def polar_loss():
    for k, j in product((1, 2, 3, 4, 6, 10, 20), range(65)):
        loss = F(j, 64)
        g = sum(F(comb(2 * p, p), 4**p) * loss**p for p in range(k))
        new_loss = 1 - (1 - loss) * g**2
        assert 0 <= new_loss <= loss
        if loss <= F(1, 2):
            assert new_loss <= 4 * loss**k
    print("455 exact singular-value corrections checked.")


def binomial_eval(coeffs, p):
    n = len(coeffs) - 1
    a, b = p.numerator, p.denominator
    return F(sum(c * comb(n, j) * a**j * (b - a)**(n - j)
                 for j, c in enumerate(coeffs) if c), b**n)


def cutoff():
    # Recover Taylor coefficients in two different bases.
    tested = 0
    for n, u in product((19, 32, 47), (F(1, 8), F(1, 2), F(3, 4), F(1))):
        m = -(-3 * n * u // 8)
        c = [int(i >= m) for i in range(n + 1)]
        power = [sum((-1)**(j-i) * comb(n, i) * comb(n-i, j-i)
                     for i in range(m, j + 1)) for j in range(n + 1)]
        for v in (F(0), u / 4, u / 2, u, F(2)):
            diff = c
            for order in range(n + 1):
                direct = sum(power[i] * comb(i, order) * (v / 2)**(i-order)
                             for i in range(order, n + 1)) / 2**order
                from_basis = comb(n, order) * binomial_eval(diff, v / 2) / 2**order
                assert direct == from_basis
                assert abs(direct) <= n**order
                if order <= n*u / 8 and v <= u / 4:
                    # The integer event starts at ceil(nu/4) or above.
                    assert all(x == 0 for i, x in enumerate(diff) if i < n*u / 4)
                diff = [b - a for a, b in zip(diff, diff[1:])]
                tested += 1
    for n, u in product((257, 311, 512), (F(1, 4), F(1, 2), F(1))):
        m = -(-3 * n * u // 8)
        c = [int(i >= m) for i in range(n + 1)]
        assert binomial_eval(c, u / 4) <= F(1, 4)
        assert binomial_eval(c, u / 2) >= F(3, 4)
    print(tested, "exact binomial Taylor coefficients and 9 threshold pairs checked.")


def conditional_variance():
    # Product laws with exact unit vectors on the rational unit circle.
    vectors = [(F(1 - i*i, 1 + i*i), F(2*i, 1 + i*i)) for i in range(-5, 6)]
    rng = Random(571)
    count = 0
    for _ in range(20):
        weights = [rng.randrange(1, 8) for v in vectors]
        probs = [F(w, sum(weights)) for w in weights]
        for u in (F(1, 8), F(1, 4), F(1, 2), F(1)):
            outer = inner = mu = second = prediction = F()
            for p, (x, y) in zip(probs, vectors, strict=True):
                row = F()
                for q, (a, b) in zip(probs, vectors, strict=True):
                    defect = 1 - x*a - y*b
                    f = min(1, max(0, 2*defect/u - 1))
                    inner += p*q * (defect <= u / 2)
                    outer += p*q * (defect >= u)
                    row += q*f
                    second += p*q*f*f
                mu += p*row
                prediction += p*row*row
            assert inner >= sum(p*p for p in probs)
            assert second - mu*mu >= inner * outer
            assert 2 * (second - prediction) >= second - mu*mu
            count += 1
    print(count, "conditional variance and prediction estimates checked exactly.")


def phase_rigidity():
    # The sum of powers of a nontrivial root is zero. Check using residues.
    checks = 0
    for order, multiple in product((1, 2, 3, 4, 5, 7, 11), (1, 2, 3)):
        length = 6 * order * multiple
        for wave in range(length):
            residues = [(wave * order * j) % length for j in range(length)]
            if any(residues):
                assert len(set(residues)) >= 2
                assert any(3 * min(i, length-i) >= length for i in residues)
            else:
                assert (wave * (length // 2)) % length == 0
            checks += 1
    print(checks, "finite translation phases classified.")


def seam_splitting():
    # For binary links a,b crossing the odd-period seam, the tangential
    # link v at their far ends becomes a*v*b after the gauge change.
    def half_weight(u, h):
        return F(1) if u == h else F(1, 3)

    count = 0
    for u, v, a, b in product((-1, 1), repeat=4):
        far = a * v * b
        # This binary Wilson law has exp(-2 beta)=3/5.
        coupled = F(1) if u*v*a*b == 1 else F(3, 5)
        split = sum(half_weight(u, h) * half_weight(far, h) for h in (-1, 1))
        assert coupled == F(9, 10) * split
        for i in range(-12, 13):
            h = F(i, 7)
            # Gaussian exponent identity for the continuous splitting.
            assert ((u - h)**2 + (far - h)**2
                    == F((u - far)**2, 2) + 2 * (h - F(u + far, 2))**2)
            count += 1
    print("16 binary odd-seam splittings and", count, "Gaussian exponent identities checked.")


def variance_parameters():
    count = 0
    for dimension, eps in product((1, 2, 3, 8, 128), (F(1, 100), F(1, 8), F(1, 2), F(9, 10))):
        p = 2 * dimension**2
        eps0 = min(eps / 8, F(1, 32))
        rho = eps / (128 * (p + 2))
        delta = min(rho / 32, eps / 64)
        k = -(-4 // delta)
        assert eps0 + rho * (F(p, 2) + 3) < eps / 4
        assert eps0 + delta < eps / 2 and 2 * rho + eps0 + delta < 1
        assert 8 * delta + rho / 4 < rho and 2 * delta * k >= 8
        count += 1
    print(count, "sets of variance exponents checked exactly.")


def inverse_purity():
    rng = Random(8044)
    count = 0
    for gap in (F(0), F(1, 100), F(1, 5), F(1, 2), F(3, 4)):
        y = 1 - gap
        s, p = 1 + y, 1 + y*y
        # Algebraic part of the floor before applying log(1+x)<=x.
        assert 2 * p / s**2 == 1 + (gap / (1 + y))**2 <= 1 + gap**2
        rest = sorted((F(rng.randrange(1001), 1000) * y for _ in range(50)), reverse=True)
        for z in rest:
            assert z * s <= p
            assert (s + z)**2 / (p + z*z) >= s*s / p
            s, p = s + z, p + z*z
            count += 1
    print(count, "decreasing thermal weight additions checked exactly.")


def layer_prediction():
    # Binary Wilson convolution on two links.  The functions of V alone
    # must reproduce an arbitrary conditional integral at every U.
    signs = list(product((-1, 1), repeat=2))

    def weight(a, b):
        return F(1) if a == b else F(3, 5)

    def inverse(a, b):
        return F(25, 16) if a == b else F(-15, 16)

    def tensor(kernel, u, v):
        return prod(kernel(x, y) for x, y in zip(u, v, strict=True))

    rng = Random(1102)
    checks = 0
    for _ in range(16):
        # The remainder of the environment is held fixed.
        psi = {v: F(rng.randrange(1, 101), 100) for v in signs}
        field = {(u, v): F(rng.randrange(-15, 16), 7) for u in signs for v in signs}
        target = {u: sum(field[u, v] * tensor(weight, u, v) * psi[v] for v in signs)
                  for u in signs}
        predictor = {v: sum(tensor(inverse, v, u) * target[u] for u in signs) / psi[v]
                     for v in signs}
        for u in signs:
            residual = sum((field[u, v] - predictor[v]) * tensor(weight, u, v) * psi[v]
                           for v in signs)
            assert residual == 0
            checks += 1
    print(checks, "binary layer prediction identities checked exactly.")


def generated_transfer():
    # Real symmetric insertion matrices in an eigenbasis of a toy transfer.
    rng = Random(1103)
    checks = 0
    period = 14
    for r in (F(1, 5), F(4, 5), F(999, 1000), F(1)):
        eigen = (F(1), r, r**3)
        for _ in range(4):
            fields = [{(k, ell): F(rng.randrange(-5, 6), 3)
                       for k in range(3) for ell in range(k, 3)} for _ in range(3)]
            values = []
            for n in range(9):
                expanded = paired = F()
                for k, ell in product(range(3), repeat=2):
                    x, y = eigen[k], eigen[ell]
                    a = [f[min(k, ell), max(k, ell)] for f in fields]
                    amplitude = sum(c * (y/x)**j for j, c in enumerate(a))
                    paired += x**period * (y/x)**n * amplitude**2
                    for j, i in product(range(3), repeat=2):
                        t = n + j + i
                        expanded += a[j] * a[i] * x**(period-t) * y**t
                assert expanded == paired >= 0
                values.append(paired)
                checks += 1
            assert all(y*y <= x*z for x, y, z in zip(values, values[1:], values[2:]))
    print(checks, "generated transfer trace identities checked exactly.")


def spectral_moments():
    count = 0
    for period in (3, 4, 7, 12, 57, 96):
        for v, t in product((F(1, 4096), F(1, 4), F(2, 3), F(99, 100), F(1)), range(period)):
            kernel = (v**t + v**(period - t)) / (1 + v**period)
            err = kernel - v**t
            assert 0 <= err <= 2*t * v**(period-t) * (1-v) <= F(2*t, period-t+1)
            count += 1
    # Use rational attenuation levels g in place of exp(-a_beta).
    cases = positive_cases = 0
    for g in (F(9, 10), F(99, 100), F(999, 1000)):
        atoms = [F(0), g**5, g**4, g**2, (1 + g) / 2, F(1)]
        for weights in product(range(3), repeat=len(atoms)):
            mass = sum(weights)
            if not mass:
                continue
            mean = sum(x*w for x, w in zip(atoms, weights, strict=True)) / mass
            if mean <= g:
                continue
            low = sum(w for x, w in zip(atoms, weights, strict=True) if x < g**4)
            assert F(low, mass) <= (1 - mean) / (1 - g**4) < F(1, 2)
            for t in (2, 3, 7, 12):
                value = sum(x**t * w for x, w in zip(atoms, weights, strict=True)) / mass
                assert value >= mean**t > g**t
            cases += 1
            # Remove the unit atom before testing the strict positive energies.
            positive_mass = mass - weights[-1]
            if not positive_mass:
                continue
            first = (mean * mass - weights[-1]) / positive_mass
            if first <= g:
                continue
            assert F(low, positive_mass) <= (1 - first) / (1 - g**4) < F(1, 2)
            for t in (2, 7):
                raw = sum(x**t * w for x, w in zip(atoms, weights, strict=True))
                assert raw - weights[-1] >= positive_mass * first**t
            positive_cases += 1
    assert positive_cases > 0 and cases > positive_cases
    print(count, "finite time kernels and", cases, "spectral weight bounds checked exactly.")
    print(positive_cases, "weight bounds after removing the unit atom checked exactly.")


if __name__ == "__main__":
    product_rule()
    displaced_rows()
    polar_loss()
    cutoff()
    conditional_variance()
    phase_rigidity()
    seam_splitting()
    variance_parameters()
    inverse_purity()
    layer_prediction()
    generated_transfer()
    spectral_moments()
