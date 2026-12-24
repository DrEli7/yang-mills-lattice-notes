"""A small center-sector analogue and the shell bound for spatial averaging.

The finite transfer model uses a 2 x 2 spatial section of a three-dimensional
Z2 gauge theory. Its tiny periods exercise only the algebraic identities.
"""

from fractions import Fraction as Q
from math import cos, factorial, log, pi, sin

import numpy as np


def edge(x, y, j):
    return 1 << (2 * ((x % 2) + 2 * (y % 2)) + j)


def plaquette(x, y):
    return edge(x, y, 0) ^ edge(x + 1, y, 1) ^ edge(x, y + 1, 0) ^ edge(x, y, 1)


def flip(x, y):
    return edge(x, y, 0) ^ edge(x - 1, y, 0) ^ edge(x, y, 1) ^ edge(x, y - 1, 1)


def section():
    group = {0}
    faces = []
    for x in (0, 1):
        for y in (0, 1):
            g = flip(x, y)
            group |= {p ^ g for p in group}
            faces.append(plaquette(x, y))
    assert len(group) == 8
    representative = [min(i ^ p for p in group) for i in range(256)]
    states = sorted(set(representative))
    assert len(states) == 32
    assert all((g & f).bit_count() % 2 == 0 for g in group for f in faces)
    row = {x: i for i, x in enumerate(states)}

    # Wilson beta=log 4. Multiply each kernel by 4^8 * 16^8 and
    # drop the common Haar and orbit constants. Ratios are unchanged.
    def scale(i):
        negative = sum((i & face).bit_count() % 2 for face in faces)
        return 4 ** (4 - negative)

    a = np.array(
        [
            [
                scale(i)
                * scale(j)
                * sum(16 ** (8 - (i ^ j ^ g).bit_count()) for g in group)
                for j in states
            ]
            for i in states
        ],
        dtype=object,
    )
    assert np.array_equal(a.T, a)
    cuts = (edge(0, 0, 0) ^ edge(0, 1, 0), edge(0, 0, 1) ^ edge(1, 0, 1))
    lifts = tuple([row[representative[x ^ c]] for x in states] for c in cuts)
    for p in lifts:
        assert np.array_equal(a[p, :], a[:, p])
        assert [p[p[j]] for j in range(len(p))] == list(range(len(p)))
    lines = [edge(0, y, 0) ^ edge(1, y, 0) for y in (0, 1)]
    lines += [edge(x, 0, 1) ^ edge(x, 1, 1) for x in (0, 1)]
    traces = np.array(
        [[(-1) ** ((i & m).bit_count()) for i in states] for m in lines], dtype=object
    )
    for j, p in enumerate(lifts):
        for i, f in enumerate(traces):
            assert np.array_equal(f[p], (-1 if i // 2 == j else 1) * f)
    return a, lifts, traces


def correlations(a, traces):
    powers = [np.eye(len(a), dtype=object)]
    for _ in range(4):
        powers.append(powers[-1] @ a)
    z = np.trace(powers[4])
    for mode in (1, -1):
        # Unnormalized Fourier sum in the one remaining spatial direction.
        f = traces[0] + mode * traces[1]
        vals = [
            Q(np.sum((f[:, None] * f) * powers[j] * powers[4 - j]), z) for j in range(5)
        ]
        assert vals[0] == vals[4] and vals[1] == vals[3]
        assert all(v >= 0 for v in vals)
        assert all(vals[j - 1] + vals[j + 1] >= 2 * vals[j] for j in range(1, 4))
        step = 2 * (vals[0] - vals[1])
        for c in (1, 0, -1):
            ft = vals[0] + 2 * c * vals[1] + (2 * c * c - 1) * vals[2]
            assert ft >= 0 and (1 - c) * ft <= step
        assert step > 0
        # With the identity embedding of Z2 in R the squared gradients
        # for each length-2 straight line sum to (1+1/beta)^2 - 1.
        assert float(step) <= 2 * ((1 + 1 / log(4)) ** 2 - 1)
    print(
        "A 32-state transfer. Exact periodic convexity and infrared inequalities passed."
    )


def spectra(a, cuts, traces):
    t = np.asarray(a, dtype=float)
    w, v = np.linalg.eigh(t)
    assert w[0] > 0 and w[-1] > w[-2]
    t /= w[-1]
    w /= w[-1]
    omega = abs(v[:, -1])
    assert np.linalg.norm(t @ omega - omega) < 1e-11
    x, y = (np.eye(len(a))[p, :] for p in cuts)
    eye = np.eye(len(a))
    bounds = []
    for e1, e2 in ((0, 0), (1, 0), (0, 1), (1, 1)):
        p = (eye + (-1) ** e1 * x) @ (eye + (-1) ** e2 * y) / 4
        assert np.allclose(p @ p, p)
        assert np.allclose(p @ t, t @ p)
        f = np.asarray(
            (traces[0] + traces[1]) ** e1 * (traces[2] + traces[3]) ** e2, dtype=float
        )
        trial = f * omega
        assert np.linalg.norm(p @ trial - trial) < 1e-11
        trial /= np.linalg.norm(trial)
        rayleigh = trial @ t @ trial
        top = np.linalg.eigvalsh(p @ t @ p)[-1]
        assert 0 < rayleigh <= top + 1e-12
        bounds.append(rayleigh)
    for n in (2, 3, 8, 32):
        d2 = 2 * log(sum(w**n)) - log(sum(w ** (2 * n)))
        assert d2 >= log(sum(ray**n for ray in bounds)) - 1e-12
    print("Four Z2 x Z2 sectors, trial quotients", np.round(bounds, 9))


def compression():
    """A finite cyclic Fourier action tests the endpoint cutoff and Jensen."""
    rng = np.random.default_rng(4391)
    m = 17
    theta = np.arange(m) * 2 * pi / m
    circ = np.exp(np.cos(theta[:, None] - theta))
    circ /= circ.sum(axis=0)[0]
    scalar = np.array([[0.7, 0.3], [0.3, 0.6]])
    t = np.kron(scalar, circ)
    p = np.kron(np.eye(2), np.ones((m, m)) / m)
    f = np.kron(np.array([1.0, -0.4]), np.cos(theta))
    diff = f[:, None] - f

    def endpoint(cutoff):
        modes = np.exp(1j * np.outer(theta, np.arange(-cutoff, cutoff + 1))) / m**0.5
        projection = np.kron(np.eye(2), modes @ modes.conj().T)
        assert np.linalg.norm(projection @ projection - projection) < 1e-12
        return projection

    def taylor(proj, order, h, n):
        # Matrix Taylor series for the compressed, tilted single step.
        kernel = [
            proj @ ((diff**j) * t) @ proj / factorial(j) for j in range(order + 1)
        ]
        vals = [p @ np.linalg.matrix_power(t, n - h)]
        vals.extend([np.zeros_like(p) for _ in range(order)])
        for _ in range(h):
            vals = [
                sum(vals[i] @ kernel[j - i] for i in range(j + 1))
                for j in range(order + 1)
            ]
        return np.array([np.trace(v) for v in vals])

    for q in (2, 4, 6):
        proj = endpoint(q)
        for n, h in ((4, 2), (6, 4)):
            th = np.linalg.matrix_power(t, h)
            comp = p @ np.linalg.matrix_power(t, n - h)
            z = np.trace(comp @ th)
            direct = np.array(
                [np.sum(comp.T * th * diff**j) / factorial(j) for j in range(q + 1)]
            )
            assert np.allclose(taylor(proj, q, h, n), direct, rtol=0.0, atol=1e-12)
            assert abs(taylor(p, q, h, n)[2] - direct[2]) > 1e-5
            for _ in range(4):
                factors = rng.uniform(size=(2, 3, len(t))) * np.exp(
                    2j * pi * rng.uniform(size=(2, 3, len(t)))
                )
                left, right = factors
                kernel = left.T @ right
                cost = sum(abs(x).max() * abs(y).max() for x, y in zip(left, right))
                a = proj @ (kernel * t) @ proj
                schatten = np.linalg.norm(np.linalg.svd(a, compute_uv=False), ord=n)
                assert schatten <= cost * ((2 * q + 1) * z) ** (1 / n) + 1e-12
    print(
        "Six endpoint Taylor tests, including smaller-cutoff rejection, and 24 norm tests."
    )


def central_phases():
    # The single-link circle kernel isolates the imaginary shift.
    theta = 2 * pi * np.arange(2048) / 2048
    count = 0
    for beta in (2, 8, 32):
        base = np.exp(beta * (np.cos(theta) - 1))
        for n in range(-min(beta, 6), min(beta, 6) + 1):
            v = n / (2 * beta)
            wave = np.exp(1j * n * theta)
            top = np.mean(base)
            coefficient = np.mean(base * wave)
            shifted = np.exp(beta * (np.cos(theta + 1j * v) - 1))
            value = np.mean(shifted * wave)
            assert abs(value - np.exp(n * v) * coefficient) < 2e-12
            assert np.all(abs(shifted) <= base * np.exp(beta * v * v) + 1e-12)
            assert 0 < coefficient.real <= top + 1e-12
            assert -log(coefficient.real / top) >= n * v - beta * v * v - 1e-12
            count += 1

    # The angular inequalities must also work at zero and for negative powers.
    points = np.concatenate(
        ([0j], np.kron([1e-9, 0.2, 0.999, 1.0, 2.0], np.exp(1j * theta[::89])))
    )
    radius = abs(points)
    unit = np.divide(points, radius, out=np.ones_like(points), where=radius > 0)
    dist = abs(points[:, None] - points)
    for power in (-11, -2, -1, 0, 1, 2, 11):
        for length in (radius, np.minimum(1.0, radius)):
            values = length * unit**power
            assert np.max(abs(abs(values) - length)) < 1e-12
            assert np.all(
                abs(values[:, None] - values) <= (1 + 2 * abs(power)) * dist + 1e-12
            )
    print(
        f"{count} circle-kernel translations and both angular trial functions checked."
    )


def shells():
    bound = 12 * log(2) / pi**2
    largest = 0
    for side in range(4, 1025, 2):
        val = 0.0
        count = 0
        for k in range(1, side // 2 + 1):
            v = k / side
            h = v / (sin(pi * v) ** 2) + cos(pi * v) / (pi * sin(pi * v))
            mult = 2 * side - 1 if k == side // 2 else 8 * k
            val += mult * h / side**2
            count += mult
        assert count == side**2 - 1
        assert 0 < val < bound
        largest = max(largest, val)
    print(
        f"Shell sums over 511 even sides, largest {largest:.9f}, ceiling {bound:.9f}."
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    a, cuts, traces = section()
    correlations(a, traces)
    spectra(a, cuts, traces)
    compression()
    central_phases()
    shells()


if __name__ == "__main__":
    main()
