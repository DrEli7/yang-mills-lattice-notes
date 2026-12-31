"""Checks of the identities in notes/localcurve.tex. Only NumPy is needed.

The circle transfer has two nonzero eigenvalues. The finite gauge example
is one spatial square. Neither example uses a continuum limit.
"""

from fractions import Fraction
from math import exp, log, pi

import numpy as np
from numpy.polynomial.legendre import leggauss


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


TOL = 2e-11


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-10, atol=TOL)


def kl(p, q, axis=None):
    assert np.all(p > 0) and np.all(q > 0)
    return (p * (np.log(p) - np.log(q))).sum(axis=axis)


def heat(x, t):
    n = x.shape[-1]
    modes = np.fft.fftfreq(n, 1 / n)
    return np.fft.ifft(np.fft.fft(x, axis=-1) * np.exp(-t * modes**2), axis=-1).real


def derivative(x):
    n = x.shape[-1]
    modes = np.fft.fftfreq(n, 1 / n)
    return np.fft.ifft(np.fft.fft(x, axis=-1) * (1j * modes), axis=-1).real


N = 64
ANGLE = np.arange(N) * (2 * pi / N)
PHI = (1 + 0.18 * np.cos(ANGLE)) / np.sqrt(1 + 0.18**2 / 2)
PSI = np.sqrt(2) * np.sin(ANGLE)
LAMBDA = 0.28


def kernel(j):
    k = np.outer(PHI, PHI) + LAMBDA**j * np.outer(PSI, PSI)
    assert k.min() > 0
    return k


def pair(r, s):
    weights = kernel(r) * kernel(s)
    close(weights.mean(), 1 + LAMBDA ** (r + s))
    return weights / weights.sum()


def conditionals(law):
    past = law.sum(axis=1)
    return (past, law / past[:, None])


def noise_test(r, s):
    # A layer can be the oriented sum of four independent circle angles.
    # Only completion of the first and of the second square carry a cost.
    m, p, q = pair(r, s), pair(r, r), pair(s, s)
    d = log(1 + LAMBDA ** (2 * r)) + log(1 + LAMBDA ** (2 * s))
    d -= 2 * log(1 + LAMBDA ** (r + s))
    close(np.log(m**2 / (p * q)), d)
    close(kl(m, p) + kl(m, q), d)
    close(-2 * log(np.sqrt(p * q).sum()), d)
    m1, m2 = conditionals(m)
    p1, p2 = conditionals(p)
    q1, q2 = conditionals(q)
    if r != s:
        # A prefix alone need not be a normalized geometric mean.
        assert np.ptp(np.log(m1**2 / (p1 * q1))) > 1e-8

    def remainder(t):
        h1, h2 = heat(m1, t), heat(m2, t)
        return sum(
            kl(h1, heat(f1, t)) + m1 @ kl(h2, heat(f2, t), axis=1)
            for f1, f2 in ((p1, p2), (q1, q2))
        )

    def score(f, t):
        h = heat(f, t)
        after = derivative(h) / h
        before = heat(f * (derivative(f) / f), t) / h
        close(after, before)
        return after

    def flux(t):
        h1, h2 = heat(m1, t), heat(m2, t)
        b1, b2 = score(m1, t), score(m2, t)
        result = 0.0
        for f1, f2 in ((p1, p2), (q1, q2)):
            result += h1 @ (b1 - score(f1, t)) ** 2
            result += (m1[:, None] * h2 * (b2 - score(f2, t)) ** 2).sum()
        return result

    xs, ws = leggauss(32)
    observed = sum(w * flux((1 + x) / 2) / 2 for x, w in zip(xs, ws))
    close(observed, d - remainder(1))
    close(remainder(0), d)
    # On the circle, k^2 >= 1 + 3(k-1) for k >= 1.
    eps = 1 - 2 * exp(-1) / (1 - exp(-3))
    assert eps > 0 and eps * d - TOL <= observed <= d + TOL
    if r != s:
        assert remainder(1) > 1e-9
        assert kl(m1, p1) + kl(m1, q1) > 0


def seam_check():
    # Period eight, with inner blocks of lengths one and three.
    # Reweight the two interior walls and test the actual score numerator
    # on the exterior links before and after heat smoothing.
    first = kernel(1)
    dy = derivative(first)
    for old, new in ((1, 3), (3, 1)):
        common = kernel(6 - old)
        ratio = kernel(new) / kernel(old)
        weights = kernel(old) * ratio
        replaced = first @ weights @ first / N**2
        close(replaced, kernel(new + 2))
        yforce = first @ weights @ dy / N**2
        numerator = common * yforce + derivative(common) * replaced
        law = common * replaced
        close(numerator, derivative(law))
        original = common * kernel(old + 2)
        for t in (0, 0.07, 1):
            start = heat(derivative(original), t) / heat(original, t)
            finish = heat(derivative(law), t) / heat(law, t)
            mean_weight = heat(law, t) / heat(original, t)
            mean_product = heat(numerator, t) / heat(original, t)
            close((mean_product - mean_weight * start) / mean_weight, finish - start)
            assert np.max(abs(finish - start)) > 1e-6


def moving_check(c, k, length, u):
    # The bridge expectation of the initial endpoint score recovers the
    # derivative with the longer arc. Both signs of the length change matter.
    def bridge(b):
        a = kernel(u)[:, :, None] * kernel(b - u)[None, :, :]
        close(a.mean(axis=1), kernel(b))
        return a / a.sum(axis=1, keepdims=True)

    source, ref = pair(c, length), pair(c, k)
    bs, br = bridge(length), bridge(k)
    original = kl(source, ref)
    moved = kl(pair(c + u, length - u), pair(c + u, k - u))
    loss = kl(bs, br, axis=1)
    close(original + (source * loss).sum(), moved)
    assert moved > original > 0
    s = derivative(kernel(u).T).T / kernel(u)
    delta = ((bs - br) * s[:, :, None]).sum(axis=1)
    f = np.log(source / ref)
    close(delta, derivative(f.T).T)
    e = np.ptp(s, axis=1).max() ** 2 / 4
    assert np.min(2 * e * loss - delta**2) >= -TOL
    energy = (source * delta**2).sum()
    close(energy, (source * derivative(f) ** 2).sum())
    # The tested entropy quotient suffices in this single comparison.
    test_constant = original / energy
    theta = 2 * test_constant * e / (1 + 2 * test_constant * e)
    assert original <= theta * moved + TOL
    assert 0 < theta < 1


def gauge_test(beta):
    # A finite Z/2 gauge example with one spatial square. The test checks
    # the extended variables, not the connected-group heat estimates.
    n = 16
    signs = 1 - 2 * ((np.arange(n)[:, None] >> np.arange(4)) & 1)
    spatial = 1 - signs.prod(axis=1)
    temporal = 4 - signs @ signs.T
    step = np.exp(-beta * (temporal + (spatial[:, None] + spatial) / 2))
    gauge = signs * np.roll(signs, -1, axis=1)
    transformed = signs[:, None, :] * gauge[None, :, :]
    indices = ((1 - transformed) // 2) @ (2 ** np.arange(4))
    k = step[:, indices].mean(axis=2)

    def power(matrix, j):
        return n * np.linalg.matrix_power(matrix / n, j)

    length_c = 5
    common = power(k, length_c)
    z = (1 + exp(-2 * beta)) / 2

    def extended(j):
        ungauged = power(step, j)
        collapsed = power(k, j)
        lifted = ungauged[:, indices]
        close(lifted.mean(axis=2), collapsed)
        weights = common[:, :, None] * lifted
        law = weights / weights.sum()
        close(law.sum(axis=2), common * collapsed / (common * collapsed).sum())
        residual = np.log(ungauged) + beta * (spatial[:, None] + spatial) / 2
        residual -= 4 * (j - 1) * log(z)
        assert residual.max() <= TOL
        # On this finite group restricting every intermediate layer to
        # the initial one gives a lower bound with known Haar cost.
        lower = -(j - 1) * (log(n) + 4 * log(z))
        lower -= beta * ((j - 1) * spatial[:, None] + temporal)
        assert np.min(residual - lower) > -TOL
        return law, residual[:, indices]

    base, r0 = extended(1)
    new, r1 = extended(3)
    cost = kl(new.sum(axis=2), base.sum(axis=2))
    assert cost <= kl(new, base) + TOL
    close(kl(new, base) + kl(base, new), ((new - base) * (r1 - r0)).sum())
    if 0 < beta <= 1:
        assert cost < kl(new, base)


def sums_check():
    m = 24
    f = [log(1 + 100 * 0.9 ** (2 * j)) for j in range(2 * m + 1)]
    h = [0] + [f[j - 1] + f[j + 1] - 2 * f[j] for j in range(1, 2 * m)]
    assert h[4] > h[3] > 0
    # Here m is the center index, so the center period is 2*m.
    budget = sum((j - 2) * h[j] for j in range(3, m + 1))
    assert budget <= f[2] + f[2 * m - 2] - 2 * f[m] <= f[2] - f[m]
    assert f[2] - f[m] <= f[2] - f[m // 2] + 2 * (f[m // 4] - f[m // 2])
    for p in range(2, m + 1):
        active = range(p + 1, 2 * m - p)

        def weight(j):
            return m - p - abs(j - m)

        close(sum(weight(j) * h[j] for j in active), f[p] + f[2 * m - p] - 2 * f[m])
        left = sum(Fraction(weight(j), (2 * j) ** 5) for j in active)
        bound = (Fraction(1, p**3) + Fraction(1, (2 * m - p) ** 3) - Fraction(2, m**3)) / 384
        assert 0 <= left <= bound <= Fraction(1, 48 * (2 * p) ** 3)
    p, m = 800, 80000
    j = np.arange(p + 1, 2 * m - p, dtype=float)
    normalized = np.sum((m - p - abs(j - m)) / (2 * j) ** 5) * 48 * (2 * p) ** 3
    assert 0.99999 < normalized < 1


def product_check():
    close((2 / 62) / (1 + 2 / 62), 1 / 32)
    for r in (2, 7, 8, 9, 14, 15, 87, 940, 14701):
        for k, length in ((r, r + 2), (r + 2, r)):
            c = k
            base_period = c + k
            z = r
            a = 0.01
            gain = 0.43
            product = 1.0
            while z >= 8:
                u = z // 2
                power = 5 + (gain if a * z >= 1 else 0)
                ce = 1 / (2 * (2**power - 1))
                product *= 2 * ce / (1 + 2 * ce)
                c, k, length = c + u, k - u, length - u
                z = min(k, length)
                assert c + k == base_period
                assert c + length == 2 * r + 2
                assert abs(k - length) == 2
            assert max(k, length) <= 9
            bound = (7 / r) ** 5 * min(1, (a * r) ** (-gain))
            assert product <= bound * (1 + TOL)


def dispersion_check():
    # The limiting integrals are radial. Check the extra factor twelve
    # in the second derivative and the mass four of the step-two tent.
    x, w = leggauss(128)
    r = 30 * (x + 1)
    weight = 30 * w / (2 * pi**2)
    base = weight @ (-r**2 * np.log1p(-np.exp(-r)))
    second = weight @ (r**4 * np.exp(-r) / np.expm1(-r) ** 2)
    assert abs(base - pi**2 / 90) < 1e-8
    close(second, 12 * pi**2 / 90)

    # A direct cubature of the dispersion at finite n after the rescaling
    # k -> r/n. The truncated octant checks numerical convergence only.
    x, w = leggauss(44)
    r = 24 * (x + 1)
    weights = np.einsum("i,j,k->ijk", w, w, w) * (24 / pi) ** 3
    error = 1.0
    for n in (24, 48, 96, 192):
        t = np.sin(r / (2 * n)) ** 2
        omega = 2 * np.arcsinh(np.sqrt(t[:, None, None] + t[None, :, None] + t))
        vals = [-np.log1p(-np.exp(-j * omega)) for j in (n - 2, n, n + 2)]
        scaled = n**2 * (weights * (vals[0] - 2 * vals[1] + vals[2])).sum()
        new = abs(scaled / (48 * pi**2 / 90) - 1)
        assert new < error
        error = new
    assert error < 0.002


def main():
    for r, s in ((2, 4), (3, 5), (2, 7), (4, 4)):
        noise_test(r, s)
    seam_check()
    print("Circle chain rule, single-link heat loss and two interior replacements passed.")
    for u in (1, 2, 3):
        moving_check(4, 4, 6, u)
        moving_check(6, 6, 4, u)
    for beta in (0, 0.15, 0.6, 2, 5):
        gauge_test(beta)
    print("Both moving directions and the extended temporal transport comparison passed.")
    sums_check()
    product_check()
    dispersion_check()
    print("Triangular weights, dyadic products, nonmonotonicity and the dispersion factor 48 passed.")


if __name__ == "__main__":
    main()
