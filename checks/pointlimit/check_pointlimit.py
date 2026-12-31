"""Finite diagnostics for point insertions and thermal weights."""

from fractions import Fraction
from itertools import product
from math import prod

import numpy as np


def near(actual, expected, tol=2e-11):
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def chain(matrices):
    out = np.eye(len(matrices[0]), dtype=complex)
    for matrix in matrices:
        out = out @ matrix
    return out


def schatten(matrix, p):
    return np.linalg.norm(np.linalg.svd(matrix, compute_uv=False), ord=p)


def orientation_and_column():
    """An exact finite-state ring with four disjoint marked triples."""
    # K is symmetric and has top eigenvalue one. The time coordinate is
    # the second argument of F in an ordered triple (past, center, future).
    k = np.array([[0.8, 0.2], [0.2, 0.8]])
    f = np.fromfunction(
        lambda x, y, z: (0.33 + x - 0.25*y + 0.17*z)
        + 1j*(2*z - 0.41*x*y + 0.25*y), (2, 2, 2)
    )

    def step(n):
        return np.linalg.matrix_power(k, n)

    def mark(raw, half):
        core = np.einsum("zy,yx,xyz->zx", k, k, raw)
        return step(half-1) @ core @ step(half-1)

    def reflect(raw):
        return raw.transpose(2, 1, 0).conj()

    b = mark(f, 3)
    near(mark(reflect(f), 3), b.conj().T)
    near(mark(f, 7), step(4) @ b @ step(4))
    # Omitting the orientation change gives a different adjoint.
    assert np.linalg.norm(mark(f.conj(), 3) - b.conj().T) > 0.02

    # The four marked triples have centers six steps apart. Sum all their
    # spins and contract the four blank bridges independently.
    ring = 24
    z = np.trace(step(ring))
    triples = np.array(list(product([0, 1], repeat=12))).reshape((-1, 4, 3))
    mass = np.ones(len(triples))
    value = np.ones(len(triples), dtype=complex)
    for j in range(4):
        x, y, v = triples[:, j].T
        x_next = triples[:, (j+1) % 4, 0]
        mass *= k[v, y] * k[y, x] * step(4)[x_next, v]
        raw = f if j % 2 == 0 else reflect(f)
        value *= raw[x, y, v]
    near(mass.sum(), z)
    near(mass @ value / z, schatten(b, 4)**4 / z)
    near(mass @ value, np.trace(np.linalg.matrix_power(b.conj().T @ b, 2)))

    # At fixed physical mesh a=1/6 the half-width is s=1/2.
    lam, u = np.linalg.eigh(k)
    a = 1/6
    e = -np.log(lam)/a
    raw = (u.T @ b @ u)*np.exp(0.5*(e[:, None] + e[None, :]))
    for half in [2, 3, 5, 7]:
        scaled = raw*np.exp(-half*a*(e[:, None] + e[None, :]))
        near(scaled, u.T @ mark(f, half) @ u)


def energy_contraction(rng, e):
    """Mix two degenerate states, leave the other energies diagonal."""
    matrix = np.diag(np.exp(1j*rng.uniform(-0.3, 0.3, len(e))))
    angle = rng.uniform(0.25, 0.55)
    c, s = np.cos(angle), np.sin(angle)
    matrix[1:3, 1:3] = [[c, s], [-s, c]]
    matrix *= 0.95
    near(e[:, None]*matrix, matrix*e[None, :])
    assert np.linalg.norm(matrix, ord=2) <= 1
    return matrix


def thermal_balance():
    rng = np.random.default_rng(312026)
    e = np.array([0., 0.25, 0.25, 0.5, 1., 1.75, 2.5])
    d = len(e)
    omega = e[:, None] - e[None, :]
    energy_sum = e[:, None] + e[None, :]
    tests = 0
    missing_correction = []
    reversed_correction = []
    for period, m, denominator in product([4, 8, 16], range(1, 7), [3, 9]):
        s = 1/denominator
        p = period*denominator//2
        if p <= m:
            continue
        thermal = np.exp(-period*e)
        z = thermal.sum()
        gates = []
        shifted = []
        wrong = []
        uncorrected = []
        norm_factor = 1.
        for j in range(1, m+1):
            raw = (np.eye(d) + rng.standard_normal((d, d))
                   + 1j*rng.standard_normal((d, d)))/4
            time = rng.uniform(-1., 1.)
            rotation = np.exp(1j*time*omega)
            # A smooth compact multiplier with positive nonzero values
            # on both sides of zero. Energy shifts exactly at its edge vanish.
            cutoff = 1.5
            inside = np.abs(omega) < cutoff
            mult = np.zeros_like(omega)
            mult[inside] = np.exp(-1/(1-(omega[inside]/cutoff)**2))
            b = raw * mult * rotation
            assert np.all(b[~inside] == 0)
            near(np.diag(e) @ b - b @ np.diag(e), omega*b)
            for endpoint in sorted(set(e)):
                assert np.all(b[e > endpoint+cutoff, :][:, e <= endpoint] == 0)
            weighted = b*np.exp(-s*energy_sum)
            correction = np.exp(-2*s*(m-j)*omega)
            c = energy_contraction(rng, e)
            gates.append(b @ c)
            shifted.append((weighted*correction) @ c)
            wrong.append((weighted/correction) @ c)
            uncorrected.append(weighted @ c)
            norm_factor *= schatten(weighted*correction, p)/z**(1/p)

        def compensated(ms):
            gap = np.exp(-(period - 2*m*s)*e)
            return gap @ np.diag(chain(ms))/z

        expected = thermal @ np.diag(chain(gates))/z
        near(compensated(shifted), expected)
        assert abs(expected) <= norm_factor + 1e-13
        missing_correction.append(abs(compensated(uncorrected) - expected))
        reversed_correction.append(abs(compensated(wrong) - expected))
        tests += 1
    assert max(missing_correction) > 1e-4
    assert max(reversed_correction) > 1e-4
    return tests


def cyclic_identity():
    count = 0
    for m in range(1, 7):
        for energies in product([0, 1, 3, 8], repeat=m):
            s = Fraction(1, 9)
            period = 8
            cyclic = list(zip(energies, energies[1:] + energies[:1]))
            value = ((period-2*m*s)*energies[0]
                     + s*sum(a+b for a, b in cyclic)
                     + 2*s*sum((m-j)*(a-b) for j, (a, b) in enumerate(cyclic, 1)))
            assert value == period*energies[0]
            count += 1
    return count


def fixed_sides():
    denominators = [1]
    for _ in range(8):
        n = denominators[-1]
        denominators.append(n*(2*n+1))
    # All nested ratios are odd. The lower bound is sharp at the first step.
    for a, b in zip(denominators, denominators[1:]):
        assert b % a == 0 and (b//a) % 2 == 1
        assert a*a < b <= 3*a*a
    for x in [1, 1.125, 2, 3, 5, 1_000, 100_000, 10**25]:
        reciprocal = next(n for n in denominators if n >= x)
        assert x <= reciprocal <= 3*x*x
        assert (4*reciprocal//2) % 2 == 0
    for m, k in product(range(1, 10), range(1, 501)):
        threshold = 2*m*k
        denominator = next(n for n in denominators if n >= threshold)
        assert denominator <= 3*threshold**2
        assert 2*m*k <= denominator
    # If a global lower ratio bound is dropped, late grids can be too sparse.
    irregular = [1, 3, 3**9]
    x = 4
    assert next(n for n in irregular if n >= x) > 3*x*x


def short_gaps():
    """Every cyclic gap is below one quarter of the period."""
    rng = np.random.default_rng(14003)
    period = 4
    e = np.arange(10, dtype=float)/3
    g = np.array([6, 8, 10, 12, 13, 15], dtype=float)/16
    assert g.sum() == period and np.all(g < period/4)
    n = len(g)
    z = np.exp(-period*e).sum()
    raw = [rng.normal(size=(len(e), len(e))) + 1j*rng.normal(size=(len(e), len(e)))
           for _ in range(n)]
    times = rng.normal(size=n)
    raw_time = [a*np.exp(1j*t*(e[:, None]-e[None, :])) for t, a in zip(times, raw)]
    direct = np.trace(chain([a*np.exp(-v*e) for a, v in zip(raw_time, g)]))/z
    complex_gaps = g + 1j*(times - np.roll(times, -1))
    near(direct, np.trace(chain([a*np.exp(-v*e) for a, v in zip(raw, complex_gaps)]))/z)
    for denominator in [9, 27]:
        s = 1/denominator
        p = period/(2*s)
        blank = g-2*s
        assert np.all(blank > 0)
        near(n/p + blank.sum()/period, 1.)
        marks = [a*np.exp(-s*(e[:, None]+e[None, :])) for a in raw_time]
        bound = prod(schatten(b, p)/z**(1/p) for b in marks)
        terms = [b*np.exp(-v*e) for b, v in zip(marks, blank)]
        full = np.trace(chain(terms))/z
        near(full, direct)
        assert abs(full) <= bound
        for j in range(1, len(e)):
            ratio = np.exp(-period*e[j:]).sum()/z
            parts = [b[:j, :j] for b in terms]
            truncation = np.trace(chain(parts))/z
            assert abs(full - truncation) <= bound*sum(ratio**(blank/period))


def unbounded_matrix():
    # In the infinite matrix every entry equals one. The zeroth column
    # has infinite squared norm, while every heat-sandwiched mark is rank one.
    thermal_squares = []
    for size in [8, 16, 32, 64]:
        e = np.arange(size, dtype=float)
        a = np.ones((size, size))
        weight = np.exp(-4*e)
        rho = weight/weight.sum()
        thermal_squares.append(rho @ np.diag(a @ a))
        for h in [1., 1/3, 1/9]:
            mark = np.exp(-h*(e[:, None]+e[None, :]))
            near(schatten(mark, 2/h), np.exp(-2*h*e).sum())
            assert schatten(mark, 2/h) <= 1+1/(2*h)
        # A multiplier supported inside (-1,1) and equal to one at zero.
        filtered = np.where(np.abs(e[:, None]-e[None, :]) < 1, a, 0.)
        near(rho @ np.diag(filtered @ filtered), 1.)
    near(thermal_squares, [8, 16, 32, 64])


def main():
    if not __debug__:
        raise RuntimeError("Run the diagnostics without -O.")
    orientation_and_column()
    tests = thermal_balance()
    strings = cyclic_identity()
    fixed_sides()
    short_gaps()
    unbounded_matrix()
    print("pointlimit: slab orientation and column checks, "
          f"{tests} filtered traces, {strings} exact energy strings, "
          "hierarchy, short gaps and unbounded-matrix examples OK")


if __name__ == "__main__":
    main()
