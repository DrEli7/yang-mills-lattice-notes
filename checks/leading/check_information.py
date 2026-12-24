"""Checks of projection, score and Casimir factors in leading.tex."""

from fractions import Fraction as Q
from itertools import product
from math import cos, isclose, sin


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def times(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def first_jet():
    # U(1) probe z^m has polynomial extension
    # z^m [1 - (m/2)(|z|^2 - 1)] with vanishing normal derivative.
    pts = [(Q(1), Q(0)), (Q(3, 5), Q(4, 5)), (Q(-5, 13), Q(12, 13))]
    for z, m in product(pts, range(1, 10)):
        power = (Q(1), Q(0))
        for _ in range(m - 1):
            power = times(power, z)
        sigma = times(power, z)
        derivatives = []
        for dz in ((1, 0), (0, 1), z, (-z[1], z[0])):
            naive = times(power, dz)
            derivative = tuple(m * (naive[i] - sigma[i] * dot(z, dz)) for i in range(2))
            derivatives.append(derivative)
        assert derivatives[2] == (0, 0)
        assert derivatives[3] == (-m * sigma[1], m * sigma[0])
        assert sum(dot(d, d) for d in derivatives[:2]) == m**2


def information():
    # Two independent signs give scores (2X+Y,X+2Y) with Gram matrix
    # [[5,4],[4,5]]. Check equality and strict inequality in Bessel's bound.
    states = list(product((-1, 1), repeat=2))
    scores = [[2 * x + y for x, y in states], [x + 2 * y for x, y in states]]
    assert [[dot(a, b) // 4 for b in scores] for a in scores] == [[5, 4], [4, 5]]
    cases = 0
    for a, b, c in product(range(-3, 4), repeat=3):
        target = [a * x + b * y + c * x * y for x, y in states]
        u, v = [Q(dot(row, target), 4) for row in scores]
        projection = (5 * u**2 - 8 * u * v + 5 * v**2) / 9
        assert projection == a**2 + b**2
        assert Q(dot(target, target), 4) == projection + c**2
        cases += 1
    return cases


def norm2(values):
    return sum((z.conjugate() * z).real for z in values)


def casimir():
    # i times the Pauli matrices, orthonormal for Re Tr(A* B)/2.
    generators = [
        ((0, 1j), (1j, 0)),
        ((0, 1), (-1, 0)),
        ((1j, 0), (0, -1j)),
    ]
    assert all(norm2([a for row in A for a in row]) == 2 for A in generators)
    for w in ((1, 0, 0, 1), (1, 2j, -4, 3 + 5j), (0, 1, 0, 0)):
        total = 0
        mixed = 0
        for A in generators:
            left = []
            right = []
            for i, j in product(range(2), repeat=2):
                left.append(sum(A[i][k] * w[2 * k + j] for k in range(2)))
                right.append(sum(A[j][k].conjugate() * w[2 * i + k] for k in range(2)))
            total += norm2(left) + norm2(right)
            mixed += sum(
                (a.conjugate() * b).real for a, b in zip(left, right, strict=True)
            )
        assert total == 2 * 3 * norm2(w)
        bound = 5 * total + 8 * mixed
        assert bound >= (5 - 4) * total
        if w == (1, 0, 0, 1):
            assert bound == (5 - 4) * total


def quaternion(a, b):
    t, x, y, z = a
    u, i, j, k = b
    return (
        t * u - x * i - y * j - z * k,
        t * i + x * u + y * k - z * j,
        t * j - x * k + y * u + z * i,
        t * k + x * j - y * i + z * u,
    )


def exponential(v, s):
    size = dot(v, v) ** 0.5
    scale = sin(size * s) / size if size else 0.0
    return (cos(size * s), *(scale * x for x in v))


def rotation_hessian():
    cases = 0
    vectors = [(0, 0, 0), (1, -2, 1), (3, 0, -1), (0, 1, 0)]
    plaquettes = [
        (1, 0, 0, 0),
        (0.6, 0.8, 0, 0),
        (0.5, 0.5, -0.5, 0.5),
        (-1, 0, 0, 0),
    ]
    for a, b, p in product(vectors, vectors, plaquettes):
        A, B = (0, *a), (0, *b)
        magnitude = dot(a, a) + dot(b, b)
        predicted = magnitude * p[0] + 2 * quaternion(quaternion(A, p), B)[0]
        reference = sum((x - y) ** 2 for x, y in zip(a, b, strict=True))
        error = abs(predicted - reference)
        assert error <= 2 * magnitude * (2 - 2 * p[0]) ** 0.5 + 1e-12

        def action(s):
            return (
                1 - quaternion(quaternion(exponential(a, s), p), exponential(b, -s))[0]
            )

        delta = 0.0002
        estimated = (action(delta) - 2 * action(0) + action(-delta)) / delta**2
        assert isclose(estimated, predicted, rel_tol=1e-6, abs_tol=5e-6)
        cases += 1
    return cases


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    first_jet()
    casimir()
    examples = information()
    rotations = rotation_hessian()
    print(
        f"Checked U(1) derivatives, SU(2) Casimir, {examples} score cases and {rotations} Hessians"
    )
