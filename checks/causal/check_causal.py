"""Finite diagnostics for diagonal transfer, time order and separated products."""

import cmath
import math
from fractions import Fraction
from itertools import product

import numpy as np
from numpy.polynomial.hermite import hermgauss


def near(left, right, tol=3e-12):
    np.testing.assert_allclose(left, right, rtol=tol, atol=tol)


def check_periods():
    """Period bases are columns. Include the parity condition on (u,v)."""
    count = 0
    for size in range(4, 132, 4):
        uv = np.array([[1, -1], [1, 1]], dtype=np.int64)
        for sign in (-1, 1):
            coordinates = uv @ np.diag([1, sign])
            original = np.diag([size, size]) @ np.array([[1, 1], [0, sign]])
            translated = np.array([[size, 0], [size, 2 * size]])
            assert np.array_equal(coordinates @ original, translated)
            # Short unshifted diagonal trace, then ordinary shifted seam.
            for multiple in (1, 2):
                small = multiple * size // 4
                ordinary = np.array([[small, 0], [-sign * small, 2 * sign * size]])
                shear = np.array([[1, 4 // multiple], [0, 1]])
                diagonal = np.diag([2 * small, 2 * size])
                assert np.array_equal(coordinates @ ordinary @ shear, diagonal)
                assert np.all(diagonal % 2 == 0)
                assert abs(round(np.linalg.det(ordinary))) == 2 * small * size
                count += 1
    return count


def su2(q):
    a, b, c, d = np.asarray(q) / np.linalg.norm(q)
    return np.array([[a + 1j * b, c + 1j * d], [-c + 1j * d, a - 1j * b]])


def check_face():
    """Integrate along the direction U+V using standard normal quadrature."""
    a, b, c, d = map(su2, [(1, 2, 0, 3), (1, -2, 2, 1), (0, 2, 1, 3), (2, -1, 1, 2)])
    u = a @ b
    v = c @ d
    nodes, weights = hermgauss(36)
    count = 0
    for x, y in [(u, v), (u, u), (v, -v), (v.conj().T, u)]:
        for beta in (0, 0.37, 1.75, 3.1):
            amplitude = np.linalg.norm(x + y) * math.sqrt(beta / 2)
            observed = weights @ np.exp(math.sqrt(2) * amplitude * nodes - 2 * beta)
            expected = math.exp(beta * (np.trace(x @ y.conj().T).real / 2 - 1))
            near(observed / math.sqrt(math.pi), expected)
            count += 1
    # A reversed diagonal endpoint changes this test.
    assert abs(np.trace(u @ v).real - np.trace(u @ v.conj().T).real) > 0.1
    return count


def spins(size):
    return np.array(list(product((-1, 1), repeat=size)), dtype=float)


def shift(states, displacement):
    """P[f](s) = f(shift(s)), with all labels in product order."""
    shifted = np.roll(states, displacement, axis=1)
    return np.all(shifted[:, None] == states[None, :], axis=2).astype(float)


def z2_gauge_diagonal(size, beta):
    """Exact alternative to the Gaussian split for the two-element group."""
    signs = spins(size)
    n = len(signs)
    # Links a_i from lower i to upper i, b_i from lower i to upper i-1.
    a = np.repeat(signs, n, axis=0)
    b = np.tile(signs, (n, 1))
    upper_paths = a * np.roll(b, -1, axis=1)
    lower_paths = np.roll(b * a, -1, axis=1)
    t = math.tanh(beta)

    def half(paths):
        factor = (1 + math.sqrt(t) * paths[:, None] * signs[None, :]) / math.sqrt(1 + t)
        return factor.prod(axis=2)

    j = half(upper_paths).T @ half(lower_paths) / n**3
    parity = signs.prod(axis=1)
    # The path signs have one common parity constraint.
    expected = (1 + t**size * np.outer(parity, parity)) / (n * (1 + t) ** size)
    near(j, expected)
    return j @ j.T


def ordinary_spin(size, beta):
    """The transverse period-one link of a Z2 Wilson example gives this spin."""
    s = spins(size)
    intra = (s * np.roll(s, -1, axis=1)).sum(axis=1)
    log_k = beta * (s @ s.T + (intra[:, None] + intra[None, :]) / 2 - 2 * size)
    return np.exp(log_k) / len(s)


def diagonal_spin(size, beta):
    s = spins(size)
    inter = s @ (s + np.roll(s, 1, axis=1)).T
    j = np.exp(beta * (inter - 2 * size)) / len(s)
    return j @ j.T


def check_twist():
    """Compare diagonal and ordinary cuts, with a wrong-seam negative control."""
    m = 4
    power = np.linalg.matrix_power
    s = spins(m)
    p = shift(s, m // 2)
    p_short = shift(spins(2 * m), -m // 4)
    count = 0
    for beta in (0.24, 0.57, 1.12):
        gauge = z2_gauge_diagonal(m, beta)
        t = math.tanh(beta)
        for n in (m // 4, m // 2):
            sites = n * 2 * m
            # Plaquette expansion with either no faces or the whole torus.
            exact_gauge = (1 + t**sites) / (1 + t) ** sites
            near(np.trace(power(gauge, n)), exact_gauge)
            near(np.trace(power(gauge, n) @ p), exact_gauge)

        # With one collapsed transverse circle, its real spatial links give
        # an independent Ising factor. This factor detects the translated seam.
        k = ordinary_spin(m, beta)
        diag = diagonal_spin(m, beta)
        k_short = ordinary_spin(2 * m, beta)
        z = np.trace(power(k, m))
        near(np.trace(power(diag, m // 2) @ p) / z, 1)
        wrong = np.trace(power(diag, m // 2))
        # P is an involution here. Its odd subspace contributes a positive
        # defect that becomes small when the ferromagnet freezes.
        defect = np.linalg.norm(diag @ (np.eye(len(s)) - p)) ** 2 / 2
        near((wrong - z) / z, defect / z)
        assert wrong > z and defect > 0
        z_short = np.trace(k_short)
        near(np.trace(diag) / z_short, np.trace(k_short @ p_short) / z_short)
        assert np.trace(diag) <= z_short

        first = np.diag(s[:, 0])
        for j in range(m):
            # From (u,v)=(2,2j) to (time,space)=(1+j,j-1).
            time, x = j + 1, (j - 1) % m
            second = np.diag(s[:, j])
            observed = np.trace(first @ diag @ second @ diag @ p)
            expected = np.trace(first @ power(k, time) @ np.diag(s[:, x]) @ power(k, m - time))
            near(observed / z, expected / z)
            count += 1
    return count

def check_complex_powers():
    """Complex exponents in the blank gaps, including a singular kernel."""
    s = spins(4)
    p = shift(s, 2)
    diag = diagonal_spin(4, 0.57)
    values, vectors = np.linalg.eigh(diag)
    assert values[0] < 1e-13 and values[0] > -1e-13
    keep = values > 1e-13
    lam = values[keep] / values.max()
    v = vectors[:, keep]

    def power(z):
        assert z.real > 0
        return (v * np.exp(z * np.log(lam))) @ v.T

    t = diag / values.max()
    near(power(1), t)
    f = np.diag(s[:, 0]) @ t
    g = np.diag(s[:, 1]) @ t
    bound = np.sum(lam**6)
    count = 0
    for u, vtime in product((-1.9, -1, 0, 1, 2, 3.9), (-7, -0.1, 0, 0.31, 2)):
        z = complex(u, vtime)
        hit = np.trace(f @ power(2 + z) @ g @ power(4 - z) @ p)
        assert abs(hit) <= bound + 3e-12
        if vtime == 0 and isinstance(u, int):
            x = np.linalg.matrix_power(t, 2 + u)
            y = np.linalg.matrix_power(t, 4 - u)
            near(hit, np.trace(f @ x @ g @ y @ p))
        count += 1
    return count


def check_strips():
    """Exact endpoint clearances, then a complex check of the mapped domain."""
    periods = (Fraction(1, 3), Fraction(1), Fraction(25, 2))
    count = 0
    for r, k in product(periods, (1, 2, 4, 7, 8)):
        d = k * r / 16
        for b_a, b_b in ((0, 0), (d / 10, d / 7), (d / 4, d / 8)):
            b = b_a + b_b
            h = d / 20
            delta = b + 2 * h
            assert delta < min(d, r / 4)
            for s in (-h / 3, h / 3, 0):
                assert 2 * b + 2 * h + abs(s) < r / 2
                for center in (d, r - d):
                    # Moving group lies between fixed copies at center-r,center.
                    left, right = center - r + delta, center - delta
                    assert left - b_a > center - r + h + b_b
                    assert right + h + s + b_a < center - b_b
                    assert left < 0 < right
            ell = float(r - 2 * delta)
            sigma = float(d - delta)
            radius = ell / math.pi * math.asinh(math.sin(math.pi * sigma / ell))
            assert 2 * math.asinh(1) / math.pi - 1e-14 <= radius / sigma <= 1.0
            for scale in (0.999, 1.001):
                t = scale * radius
                angles = []
                for center in (d, r - d):
                    left = float(center - r + delta)
                    w = cmath.log(cmath.tan(math.pi * (1j * t - left) / (2 * ell)))
                    angles.append(abs(w.imag))
                near(angles[0], angles[1])
                assert (sum(angles) < math.pi / 2) == (scale < 1)
            count += 1
    return count


def check_orders():
    """Algebra with a nonzero commutator to detect sign or order errors."""
    energies = np.array([0.0, 0.5, 1.8])
    a = np.array([[1j, -2, 1], [0, 1, 3j], [0.7, 1j, 2]], dtype=complex)
    b = a @ a  # Commutes at zero but not generally at nonzero real time.
    ah, bh = a.conj().T, b.conj().T
    r, h = 6.0, 0.53
    w = h / 2

    def q(z):
        return np.diag(np.exp(-z * energies))

    def moved(x, z):
        # Only in this finite matrix test are negative heat powers harmless.
        return q(-z) @ x @ q(z)

    def upper(s, z, positive):
        if positive:
            return q(r - h - w - s - z) @ ah @ q(s + z) @ bh @ q(w)
        return q(r - h - w) @ bh @ q(-s - z) @ ah @ q(w + s + z)

    def lower(z, positive):
        if positive:
            return q(h - w - z) @ a @ q(z) @ b @ q(w)
        return q(h - w) @ b @ q(-z) @ a @ q(w + z)

    def pairing(x, y):
        return np.trace(q(r - h) @ x.conj().T @ q(h) @ y)

    count = 0
    for s, sign, t in product((-0.12, 0.12), (-1, 1), (-1.7, 0, 0.37)):
        z = 0.03 * sign + 1j * t
        c = moved(ah, s + z)
        a_z = moved(a, z)
        before = c @ bh if s > 0 else bh @ c
        after = a_z @ b if sign > 0 else b @ a_z
        ordered = np.trace(q(r - h) @ before @ q(h) @ after)
        hit = np.trace(upper(s, z, s > 0) @ lower(z, sign > 0))
        near(hit, ordered)
        count += 1

    for t in (0, 0.1, 0.5, 1.3):
        z = 1j * t
        a_t = moved(a, z)
        x = a_t @ b - b @ a_t
        first = upper(0, z, False) - upper(0, z, True)
        second = lower(z, True) - lower(z, False)
        thermal = np.trace(first @ second)
        near(thermal, pairing(x, x))
        near(thermal, np.linalg.norm(q(h / 2) @ x @ q((r - h) / 2)) ** 2)
        if t == 0:
            near(thermal, 0)
        else:
            assert thermal.real > 0.01
        count += 1
    # Matching norms alone would allow this wrong equal-time product.
    correct, wrong = a @ b, -(a @ b)
    near(pairing(correct, correct), pairing(wrong, wrong))
    assert abs(pairing(correct, wrong) - pairing(correct, correct)) > 1
    return count


def main():
    if not __debug__:
        raise SystemExit("Re-run with assertions enabled")
    for label, check in (
        ("period bases", check_periods),
        ("Gaussian half-face integrals", check_face),
        ("marked diagonal translations", check_twist),
        ("complex power bounds", check_complex_powers),
        ("strip geometries", check_strips),
        ("time order and boundary identities", check_orders),
    ):
        print(f"{label}: {check()} cases")
    print("Finite checks only. No compactness or continuum gap is inferred.")


if __name__ == "__main__":
    main()
