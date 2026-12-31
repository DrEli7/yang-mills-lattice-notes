"""Finite checks for notes/coldratio.tex. Run with Python and NumPy.

The operator test uses integer Fourier differences and exact, non-aliased
frequency sums. These tests do not take field limits or estimate a mass gap.
"""

from math import exp, log, pi

import numpy as np
from numpy.polynomial.legendre import leggauss

if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


TOL = 4e-11


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-11, atol=TOL)


def adj(a):
    return a.conj().swapaxes(-2, -1)


def real_part(a):
    return (a + adj(a)) / 2


def positive(a):
    close(a, adj(a))
    assert np.linalg.eigvalsh(a).min() >= -TOL


def expect(state, a):
    z = np.trace(state @ a)
    assert abs(z.imag) <= TOL
    return z.real


def gibbs(h, period):
    e, u = np.linalg.eigh(h)
    weights = np.exp(-period * e)
    return (u * (weights / weights.sum())) @ adj(u), log(weights.sum())


def relative(state, h, period):
    close(np.trace(state), 1)
    positive(state)
    w = np.linalg.eigvalsh(state)
    w = w[w > 0]
    return w @ np.log(w) + period * expect(state, h) + gibbs(h, period)[1]


def integrate(f, lo, hi, n=40):
    xs, ws = leggauss(n)
    return (hi - lo) / 2 * sum(
        w * f((hi + lo + (hi - lo) * x) / 2) for x, w in zip(xs, ws)
    )


def readings(energies, n, m):
    def log_z(j):
        return log(np.exp(-j * energies).sum())

    w = np.exp(-m * energies)
    b = log_z(n) - log_z(m) - (m - n) * (w @ energies / w.sum())
    d = log_z(n) + log_z(2 * m - n) - 2 * log_z(m)
    return b, d


def transfer_checks(rng):
    a = rng.uniform(size=(6, 6))
    k = np.eye(6) + 0.05 * (a @ a.T)
    k = k / np.linalg.eigvalsh(k)[-1]
    energies = -np.log(np.linalg.eigvalsh(k))
    h = np.diag(energies)
    m = 12
    cold = gibbs(h, m)[0]
    prev = np.array([np.inf, np.inf])

    def variance(x):
        state, _ = gibbs(h, x)
        return expect(state, h @ h) - expect(state, h) ** 2

    for n in range(4, m + 1, 2):
        n2 = 2 * m - n
        b, d = readings(energies, n, m)
        close(b, relative(cold, h, n))
        close(d, b + relative(cold, h, n2))
        close(b, integrate(lambda x: (x - n) * variance(x), n, m))
        close(d - b, integrate(lambda x: (n2 - x) * variance(x), m, n2))
        assert -TOL <= b <= d + TOL
        assert d <= gibbs(h, n)[1] - gibbs(h, m)[1] + TOL
        assert np.all(np.array([b, d]) <= prev + TOL)
        prev = np.array([b, d])

        # Compare the direct densities to the unnormalized product of arcs.
        arcs = [np.linalg.matrix_power(1.7 * k, j // 2) for j in (n, n2)]
        roots = [arc / np.linalg.norm(arc) for arc in arcs]
        affinity = (roots[0] * roots[1]).sum()
        close(-2 * log(affinity), d)
        mixed = arcs[0] * arcs[1] / np.trace(np.linalg.matrix_power(1.7 * k, m))
        close(mixed, roots[0] * roots[1] / affinity)
        close(mixed.sum(), 1)
        close(readings(np.repeat(energies + 0.41, 37), n, m), (b, d))
        eps = 0.016
        hidden = rng.uniform(-eps / 2, eps / 2, 137)
        together = (energies[:, None] + hidden).ravel()
        change = np.array(readings(together, n, m)) - prev
        close(change, readings(hidden, n, m))
        assert np.all(change >= -TOL)
        assert np.all(change <= (m - n) ** 2 * eps**2 / 4 + TOL)

    # A direct sum can dilute a signal. A tensor product with a zero
    # Hamiltonian of the same multiplicity preserves both readings.
    normal = np.array(readings(energies, 4, m))
    diluted = readings(np.r_[energies, np.zeros(200)], 4, m)
    assert np.all(np.array(diluted) < normal / 20)
    close(prev, (0, 0))


def compactness_checks():
    last = 0
    for m in (12, 24, 48, 96, 192):
        projection = np.full((m, m), 1 / m)
        k = projection + exp(-1 / m**2) * (np.eye(m) - projection)
        assert k.min() > 0
        eig = np.linalg.eigvalsh(k)
        assert 0 < eig[0] <= eig[-2] < 1 - 0.5 / m**2
        close(eig[-1], 1)
        energies = -np.log(eig)
        b, d = readings(energies, 4, m)
        assert -TOL <= b <= d + TOL <= 1 / (4 * m**2) + 2 * TOL
        quarter = log(np.exp(-m * energies / 4).sum())
        bracket = quarter - log(np.exp(-m * energies).sum()) / 4
        assert bracket > last
        assert abs(bracket - 0.75 * log(m)) < 1 / m
        last = bracket


def band_model(rng):
    levels = np.array([0, 1, 8, 9, 10, 17])
    omega = levels[:, None] - levels
    raw = rng.normal(size=(2, 6, 6)) + 1j * rng.normal(size=(2, 6, 6))
    c = 0.32 * raw * ((7 <= omega) & (omega <= 10))
    return np.diag(0.1 * levels), omega, c


def window(omega, operators, radius, tilt=0.0):
    """Return raising jumps, window centers and equivalent circle samples."""
    offsets = np.arange(-radius, radius + 1)
    g = (radius + 1.0) ** 2 - offsets**2
    g /= np.linalg.norm(g)
    centers = np.arange(7 - radius, 11 + radius)
    delta = omega[None] - centers[:, None, None]
    mask = g[np.clip(delta + radius, 0, 2 * radius)] * (abs(delta) <= radius)
    raising = mask[:, None] * operators * np.exp(-0.05 * tilt * omega)
    centers = 0.1 * np.repeat(centers, len(operators))
    jumps = raising.reshape(-1, *omega.shape)
    time = 2 * pi * np.arange(61) / 61
    phase = np.exp(-1j * np.outer(time, offsets))
    qt = phase @ (g * np.exp(-0.05 * tilt * offsets))
    samples = np.exp(1j * time[:, None, None, None] * omega) * operators
    samples = qt[:, None, None, None] * samples / np.sqrt(len(time))
    samples = samples.reshape(-1, *omega.shape)
    weights = np.exp(tilt * centers)
    close(
        (samples @ adj(samples)).sum(axis=0),
        (weights[:, None, None] * (jumps @ adj(jumps))).sum(axis=0),
    )
    return jumps, centers, samples


def grams(jumps):
    return (adj(jumps) @ jumps).sum(axis=0)


def drift(h, jumps):
    return real_part((adj(jumps) @ (h @ jumps - jumps @ h)).sum(axis=0))


def lowering_checks(h, omega, c, rng):
    # The frequency unit is 0.1. For kappa=0.12 the fixed window radius
    # 0.2 lies strictly inside (d-kappa)/2.
    d, kappa = 0.7, 0.12
    r = (d - kappa) / 2
    norms = np.linalg.norm(c, ord=2, axis=(1, 2))
    row = max(1, 2 * norms.max() * norms.sum())
    theta = r / row
    eye = np.eye(len(h))
    raw = rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape)
    sigma = adj(raw) @ raw
    sigma /= np.trace(sigma)
    for u in (-1.21, 0.0, 0.83):
        shifted = np.exp(0.1j * u * omega) * c
        jumps, eta, sampled = window(omega, shifted, 2)
        lowering = adj(jumps)
        w = grams(lowering)
        other = grams(jumps)
        close(w, grams(adj(sampled)))
        assert np.linalg.norm(w @ h - h @ w) > 0.01
        positive(w + len(c) * row * eye - other)
        weighted = (eta[:, None, None] * (jumps @ lowering)).sum(axis=0)
        close(drift(h, lowering), -weighted)
        positive(weighted - (d - r) * w)
        column = np.vstack(lowering)
        amplified = np.kron(np.eye(len(lowering)), w)
        positive(amplified + row * np.eye(len(column)) - column @ adj(column))
        positive(row * w - w @ w + column.conj().T @ amplified @ column)

        perturbed = h - theta * w
        positive(-drift(perturbed, lowering) - kappa * w)
        for period in (1.0, 3.5, 12.0, 23.0):
            rho, tilt_log = gibbs(perturbed, period)
            _, original_log = gibbs(h, period)
            avg = expect(rho, w)
            assert exp(kappa * period) * avg <= expect(rho, other) + TOL
            assert avg <= len(c) * row / np.expm1(kappa * period)
            assert -TOL <= tilt_log - original_log <= period * theta * avg + TOL
            bound = relative(sigma, h, period) / (period * theta)
            assert expect(sigma, w) <= bound + avg + TOL


def trial_checks(h, omega, c):
    t, period = 0.9, 3.7
    jumps, centers, _ = window(omega, c, 3, t)
    v = grams(jumps)
    j = (centers[:, None, None] * (adj(jumps) @ jumps)).sum(axis=0)
    w = (np.exp(t * centers[:, None, None]) * (jumps @ adj(jumps))).sum(axis=0)
    close(drift(h, jumps), j)
    positive(1.3 * v - j)
    cold = gibbs(h, period)[0]
    rates = (abs(c) ** 2 * np.exp(-0.1 * t * omega)).sum(axis=(0, 1))
    close(expect(cold, v), np.diag(cold) @ rates)
    close(relative(cold, h, period), 0)
    # The equal-period intensity stays positive at zero relative entropy.
    equal_rates = (abs(c) ** 2 * np.exp(-0.1 * period * omega)).sum(axis=(0, 1))
    assert np.diag(cold) @ equal_rates > 0

    def generator(x):
        return (jumps @ x @ adj(jumps)).sum(axis=0) - (v @ x + x @ v) / 2

    def evolved(s):
        # Small times give rapid convergence of the exponential series.
        state = cold.astype(complex)
        term = state.copy()
        for k in range(1, 25):
            term = s / k * generator(term)
            state += term
        assert np.linalg.norm(term) < 1e-19
        return state

    tau = 0.1
    for s in (0, tau / 2, tau):
        state = evolved(s)
        slope = generator(state)
        close(np.trace(slope), 0)
        eig, u = np.linalg.eigh(state)
        assert eig.min() > 1e-5
        entropy_rate = -expect(slope, (u * np.log(eig)) @ adj(u))
        energy_rate = expect(slope, h)
        close(energy_rate, expect(state, j))
        assert entropy_rate - t * energy_rate >= expect(state, v - w) - TOL
        xprime = period * energy_rate - entropy_rate
        assert xprime <= period * 1.7 * expect(state, v) + expect(state, w) + TOL

    gain = integrate(lambda s: expect(evolved(s), v - w), 0, tau, 12)
    drop = relative(cold, h, t) - relative(evolved(tau), h, t)
    assert 0 < gain <= drop + TOL <= relative(cold, h, t) + 2 * TOL
    assert np.linalg.norm(evolved(tau) @ h - h @ evolved(tau)) > 1e-5

    # Compression can create cross commutators. The relative entropy cost
    # of a normalized spectral compression is exactly its missing log mass.
    exc = np.array([[0, 0], [1, 0]])
    left, right = np.kron(exc, np.eye(2)), np.kron(np.eye(2), exc)
    close(adj(left) @ right - right @ adj(left), 0)
    left, right = left[:3, :3], right[:3, :3]
    close(np.linalg.norm(adj(left) @ right - right @ adj(left)), 1)
    cut = 5
    cropped = jumps[:, :cut, :cut]
    wc = (np.exp(t * centers[:, None, None]) * (cropped @ adj(cropped))).sum(axis=0)
    positive(w[:cut, :cut] - wc)
    hc = h[:cut, :cut]
    reduced, log_c = gibbs(hc, period)
    padded = np.zeros_like(h)
    padded[:cut, :cut] = reduced
    close(relative(padded, h, period), gibbs(h, period)[1] - log_c)


def circle_check():
    # z is the oriented sum of four link angles. The squared gradient
    # therefore has a factor four, and the first mode decays as exp(-4s).
    z = 2 * pi * np.arange(1024) / 1024
    co, si = np.cos(z), np.sin(z)

    def affinity_data(s):
        a, b = 0.77 * exp(-4 * s), -0.45 * exp(-4 * s)
        p, q = 1 + a * co, 1 + b * co
        law = np.sqrt(p * q)
        difference = (-a / p + b / q) * si
        d = -2 * np.log1p(-0.5 * np.mean((np.sqrt(p) - np.sqrt(q)) ** 2))
        flux = 2 * np.mean(law * difference**2) / law.mean()
        return d, flux

    for start in (0.0, 0.13, 0.7):
        d, flux = affinity_data(start)
        eps = 1e-5
        derivative = (affinity_data(start + eps)[0] - affinity_data(start - eps)[0]) / (2 * eps)
        assert abs(derivative + flux) < 2e-8
        intervals = (start, start + 0.25, start + 1, start + 6)
        total = sum(
            integrate(lambda s: affinity_data(s)[1], a, b)
            for a, b in zip(intervals, intervals[1:])
        )
        close(d, total)
    for s in (1, 2, 3):
        ratio = affinity_data(s)[0] * exp(8 * s)
        assert abs(ratio - (0.77 + 0.45) ** 2 / 8) < exp(-8 * s)


def leaf_check():
    # Gauge orbit on two adjoining squares with independent vertex signs.
    # The expansion has just the constant, each square and their perimeter.
    links = [(0, 1), (1, 4), (4, 3), (3, 0), (1, 2), (2, 5), (5, 4)]
    signs = 1 - 2 * ((np.arange(64)[:, None] >> np.arange(6)) & 1)
    observed = np.array([1, -1, 1, -1, 1, 1, -1])
    orbit = observed * np.array([signs[:, a] * signs[:, b] for a, b in links]).T
    cycle_sets = {(), (0, 1, 2, 3), (1, 4, 5, 6), (0, 2, 3, 4, 5, 6)}
    surviving = {}
    for mask in range(1 << len(links)):
        chosen = tuple(i for i in range(len(links)) if mask & (1 << i))
        weight = np.prod(orbit[:, chosen], axis=1).mean()
        if weight:
            surviving[chosen] = weight
    assert surviving.keys() == cycle_sets
    for x in (0.04, 0.23, 0.71):
        density = np.prod(1 + x * orbit, axis=1).mean()
        close(density, sum(w * x ** len(s) for s, w in surviving.items()))
        for edge in range(len(links)):
            modified = orbit.copy()
            modified[:, edge] *= -1
            difference = np.prod(1 + x * modified, axis=1).mean() - density
            expected = -2 * sum(w * x ** len(s) for s, w in surviving.items() if edge in s)
            close(difference, expected)
            assert abs(difference) <= 4 * x**4 + TOL


def main():
    rng = np.random.default_rng(20573)
    transfer_checks(rng)
    compactness_checks()
    print("Gibbs comparisons, cut affinity, hidden spectra and compactness passed.")
    h, omega, c = band_model(rng)
    lowering_checks(h, omega, c, rng)
    trial_checks(h, omega, c)
    print("Noncommuting Gibbs perturbations, trial entropy and compression passed.")
    circle_check()
    leaf_check()
    print("Circle heat flow, force integral and leaf cancellation passed.")


if __name__ == "__main__":
    main()
