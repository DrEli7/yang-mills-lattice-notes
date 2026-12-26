"""Finite Gaussian allocations, mixed derivatives and clipping of contractions."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import factorial, isclose

import numpy as np


def square_current(n):
    """A periodic analogue of the cutoff current before cycle removal."""
    radius = 8 * n
    side = 2 * radius + 1
    origin = (radius,) * 3
    nu = np.zeros((side,) * 3)
    span = slice(radius + 1, radius + n + 1)
    nu[span, span, radius + n] = 1 / n**2
    source = -nu.copy()
    source[origin] += 1

    def gradient(f):
        return [f - np.roll(f, -1, axis=i) for i in range(3)]

    def divergence(current):
        return sum(g - np.roll(g, 1, axis=i) for i, g in enumerate(current))

    def energy(current):
        return sum((g * g).sum() for g in current)

    # Work with the periodic Green function, omitting only the zero mode.
    v = 4 * np.sin(np.pi * np.arange(side) / side) ** 2
    symbol = v[:, None, None] + v[None, :, None] + v[None, None, :]
    symbol[0, 0, 0] = np.inf
    square = np.fft.ifftn(np.fft.fftn(nu) / symbol).real
    green = np.fft.ifftn(1 / symbol).real
    potential = np.roll(green, origin, axis=(0, 1, 2)) - square
    assert np.max(np.abs(divergence(gradient(square)) - nu + side**-3)) < 1e-12
    assert np.max(np.abs(divergence(gradient(potential)) - source)) < 1e-12
    assert abs(energy(gradient(square)) - (nu * square).sum()) < 1e-12
    assert n * np.max(abs(square)) < 1

    u = np.clip((6 * n - abs(np.arange(side) - radius)) / (2 * n), 0, 1)
    w = u**2 * (3 - 2 * u)
    cutoff = w[:, None, None] * w[None, :, None] * w[None, None, :]
    f = cutoff * potential
    initial = gradient(f)
    error = source - divergence(initial)
    residual = error
    correction = []
    for axis in range(3):
        mean = np.broadcast_to(residual.mean(axis=axis, keepdims=True), nu.shape)
        correction.append(np.cumsum(residual - mean, axis=axis))
        residual = mean
    current = [x + y for x, y in zip(initial, correction, strict=True)]
    assert np.max(np.abs(divergence(current) - source)) < 1e-12
    # No current is carried across a periodic seam.
    assert all(np.max(abs(g.take(-1, axis=i))) < 1e-12 for i, g in enumerate(current))
    expected = (f * (source + error)).sum() + energy(correction)
    assert abs(energy(current) - expected) < 1e-12
    assert n * (energy(current) - green[0, 0, 0]) < 1
    tail = energy([g[:, :, radius + n :] for g in current])
    assert 0 < n * tail < 1
    return n * tail


def allocate():
    # Raw links 0,1 feed blocks 2,3. The mean 4 and block 2 feed roots 5,6.
    graph = [
        {},
        {},
        {0: 2},
        {1: 2},
        {2: Q(1, 2), 3: Q(1, 2)},
        {4: 2},
        {2: 2},
    ]
    reserve = [Q(1, 2), Q(1, 2), Q(1, 64), Q(1, 64), 0, Q(1, 32), Q(1, 256)]
    rows = [(1, 0), (0, 1)]
    for args in graph[2:]:
        rows.append(
            tuple(sum(p * rows[c][i] for c, p in args.items()) for i in range(2))
        )
    matrix = [
        [
            sum(d * t[i] * t[j] for d, t in zip(reserve, rows, strict=True))
            for j in range(2)
        ]
        for i in range(2)
    ]
    assert max(map(sum, matrix)) < 1
    a, b, d = 1 - matrix[0][0], matrix[0][1], 1 - matrix[1][1]
    det = a * d - b * b
    raw = ((d + b) / det, (a + b) / det)
    r = [x * raw[0] + y * raw[1] for x, y in rows]
    z = [x * y for x, y in zip(reserve, r, strict=True)]
    for v in reversed(range(2, len(graph))):
        for c, weight in graph[v].items():
            z[c] += weight * z[v]
    assert z[0] == r[0] - 1 and z[1] == r[1] - 1
    total = [x / y for x, y in zip(z, r, strict=True)]
    assert all(Q(1, 2) < t < 1 for t in total[:2])
    share = {
        (v, c): p * z[v] / r[c] for v, args in enumerate(graph) for c, p in args.items()
    }

    def verify(exact):
        for c, d in enumerate(reserve):
            assert d + sum(s for (_, i), s in share.items() if i == c) == total[c]
        for v in range(2, len(graph)):
            cost = total[v] * sum(p**2 / share[v, c] for c, p in graph[v].items())
            assert cost <= 1
            if exact:
                assert cost == 1

    verify(True)
    for c in (2, 3):
        users = [e for e in share if e[1] == c]
        reserve[c] /= 2
        for edge in users:
            share[edge] += reserve[c] / len(users)
    verify(False)
    assert reserve[:2] == [Q(1, 2)] * 2
    assert reserve[-2:] == [Q(1, 32), Q(1, 256)]


def multiply(left, right):
    # Monomials are sorted tuples of real coordinate indices, with repetition.
    out = Counter()
    for a, u in left.items():
        for b, v in right.items():
            out[tuple(sorted(a + b))] += u * v
    return out


def variable(z, index):
    return {(): z, (index,): 1, (index + 1,): 1j}


def conjugate(poly):
    return {a: u.conjugate() for a, u in poly.items()}


def extension(z, index):
    # P(z)=z(3-|z|^2)/2 has zero normal derivative on the unit circle.
    p = variable(z, index)
    cubic = multiply(multiply(p, p), conjugate(p))
    return {a: (3 * p.get(a, 0) - u) / 2 for a, u in cubic.items()}


def budget(values, beta):
    # A raw link occurs twice on the first branch. Its second raw link
    # is traversed backwards and also supplies the root on that plane.
    x, y, z = values
    sx, sy = extension(x, 0), extension(y, 2)
    r, s = variable(y.conjugate(), 4), variable(z, 6)
    first = multiply(multiply(sx, sx), multiply(conjugate(sy), r))
    poly = Counter(first)
    poly.update(s)
    assert abs(poly[()] / 2 - (x**2 * y.conjugate() ** 2 + z) / 2) < 1e-12
    t = np.repeat([1, 2, 8, 8], 2) / beta
    costs = np.zeros(11)
    for key, coefficient in poly.items():
        if not key:
            continue
        term = abs(coefficient / 2) ** 2
        # A Taylor coefficient is the derivative divided by alpha factorial.
        for index, count in Counter(key).items():
            term *= factorial(count) * t[index] ** count
        costs[len(key)] += term
    # First derivatives have raw Hilbert--Schmidt norms 1,1/2 and each
    # complex root contributes two real coordinates with derivative 1/2.
    assert isclose(costs[1], (1 + 2 / 4 + 8) / beta, rel_tol=1e-12)
    # Replacing expected multiplicity by probability of use undercharges x.
    assert sum(abs(poly[(i,)] / 2) ** 2 for i in (0, 1)) > 0.25
    assert costs[2] > 0 and costs[10] > 0
    for order in range(2, len(costs)):
        assert costs[order] <= (6**2 * sum(t)) ** order / factorial(order)
    return costs


def kernels():
    # The raw and formal variables live on the same finite configuration set.
    angles = (0.0, 0.07, 0.13)
    points = np.exp(1j * np.array(list(product(angles, repeat=3))))
    x, y, z = points.T
    value = (x**2 * y.conj() ** 2 + z) / 2
    dx, dy, dz = (abs(v[:, None] - v[None, :]) ** 2 for v in (x, y, z))
    increment = abs(value[:, None] - value[None, :])
    previous = np.inf
    for beta in (64, 128, 256, 1024):
        root_precision = beta / 8
        raw = np.exp(-beta * (dx + dy + dz) / 2)
        # Reserve full precision outside the planes and halve it inside.
        factors = np.exp(-beta * dx / 2 - beta * (dy + dz) / 4)
        factors *= np.exp(-root_precision * (dy + dz) / 2)
        remainder = np.exp(-(beta / 2 - root_precision) * (dy + dz) / 2)
        assert np.allclose(raw, factors * remainder, rtol=1e-12, atol=1e-30)
        assert np.linalg.eigvalsh(remainder).min() > -1e-11
        # Keeping every raw factor at full strength gives a negative minor.
        invalid = np.exp(root_precision * (dy[0, 1] + dz[0, 1]) / 2)
        assert 1 - invalid**2 < 0
        law = raw / raw.sum()
        costs = np.array([budget(point, beta) for point in points])
        assert (law * increment**2).sum() <= law.sum(axis=1) @ costs.sum(axis=1)
        scaled = beta**2 * costs[:, 2:].sum(axis=1).max()
        assert scaled < previous
        previous = scaled
    return 4 * len(points)


def integral_error():
    # Only boundedness is required to transfer expectations between two laws.
    # Equal signs under the approximant, rare opposite signs in the other law.
    for exponent in (8, 48, 96, 192):
        mass = Q(1, 2**exponent)
        approx = [Q(1, 2), 0, 0, Q(1, 2)]
        law = [(1 - mass) / 2, mass / 2, mass / 2, (1 - mass) / 2]
        error = sum(abs(p - q) for p, q in zip(law, approx, strict=True))
        for order in (2, 48):
            difference = sum(
                (p - q) * abs(a - b) ** order
                for p, q, (a, b) in zip(
                    law, approx, product((-1, 1), repeat=2), strict=True
                )
            )
            assert difference == 2**order * mass <= 2**order * error
            # A linear L1 error in the L^q norm itself can be false.
            assert difference > (2 * error) ** order


def norm2(matrix):
    return np.vdot(matrix, matrix).real / len(matrix)


def restore(matrix, n):
    left, values, right = np.linalg.svd(matrix)
    return (left * np.minimum(1, values * (1 + 1 / n))) @ right


def projection():
    rng = np.random.default_rng(10971)

    def unitary(d):
        g = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        return np.linalg.qr(g)[0]

    cases = 0
    for d, n in product((1, 2, 3, 5), (1, 2, 7, 50)):
        eye = np.eye(d)
        samples = [
            np.zeros_like(eye),
            eye,
            eye / (1 + 1 / n),
            np.diag([np.sqrt(1 - 1 / (2 * n))] + [1] * (d - 1)),
        ]
        for _ in range(6):
            samples.append((unitary(d) * rng.random(d)) @ unitary(d))
        for a, b in product(samples, repeat=2):
            f, g = restore(a, n), restore(b, n)
            assert np.linalg.norm(f, 2) <= 1 + 1e-12
            assert norm2(f - g) <= (1 + 1 / n) ** 2 * norm2(a - b) + 1e-12
            left, right = unitary(d), unitary(d)
            assert norm2(restore(left @ a @ right, n) - left @ f @ right) < 1e-24
            if 1 - norm2(a) <= 1 / (2 * d * n) + 1e-14:
                assert norm2(f.conj().T @ f - eye) < 1e-24
            assert 1 - norm2(a @ b) <= 2 - norm2(a) - norm2(b) + 1e-12
            mean = (a + b) / 2
            loss = 1 - (norm2(a) + norm2(b)) / 2 + norm2(a - b) / 4
            assert abs(1 - norm2(mean) - loss) < 1e-12
            cases += 1
    # Omitting the dimension in the threshold can leave one singular value short.
    a = np.diag([0.75, 1, 1, 1, 1])
    assert 1 - norm2(a) < 1 / (2 * 5)
    assert norm2(restore(a, 5)) < 0.99
    return cases


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions before running these checks.")
    print(
        "N times current energy at z >= N",
        *(round(square_current(n), 7) for n in (1, 2, 3, 4)),
    )
    allocate()
    integral_error()
    print("Checked exact reserve allocation and second and 48th moment errors")
    print("Mixed Taylor expansions on finite Gaussian laws", kernels())
    print("Matrix projections and variance identities", projection())
