"""Exact polynomial checks for the finite inverse and the diagonal expansion.

Small integer matrices represent face, edge and full output spaces. These
are algebraic examples with abstract local blocks, not group configurations.
The free kernels act by scalars on color. Each first-order block is a
three-dimensional cross product, as for a sum of inner derivations in su(2).
"""

from random import Random

import numpy as np


FACES = 4
EDGES = 3
OUTPUTS = 5
COLORS = 3
STAGES = 6
GEN = Random(7359)


def integer_matrix(rows, cols):
    # Object arrays keep unbounded integer arithmetic in every multiplication.
    return np.array(
        [[GEN.randint(-2, 2) for _ in range(cols)] for _ in range(rows)],
        dtype=object,
    )


def scalar_kernel(rows, cols):
    return np.kron(integer_matrix(rows, cols), np.eye(COLORS, dtype=object))


def cross(a, b, c):
    return np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]], dtype=object)


def skew_blocks(rows, cols):
    return np.block(
        [
            [cross(*(GEN.randint(-2, 2) for _ in range(3))) for _ in range(cols)]
            for _ in range(rows)
        ]
    )


def polynomial_chain(kernels, first, second, start):
    """Expand each V_{start,i} and sum their coefficients by degree."""
    order = 2 * (len(kernels) - start - 1)
    total = [np.zeros_like(kernels[start]) for _ in range(order + 1)]
    current = [kernels[start]]
    for i in range(start, len(kernels)):
        for degree, value in enumerate(current):
            total[degree] += value
        if i + 1 == len(kernels):
            break
        next_terms = [np.zeros_like(kernels[start]) for _ in range(len(current) + 2)]
        for degree, value in enumerate(current):
            next_terms[degree + 1] -= kernels[i + 1] @ first @ value
            next_terms[degree + 2] -= kernels[i + 1] @ second @ value
        current = next_terms
    return total


def evaluate(poly, t):
    result = np.zeros_like(poly[0])
    derivative = np.zeros_like(poly[0])
    for coefficient in reversed(poly):
        derivative = derivative * t + result
        result = result * t + coefficient
    return result, derivative


def audit():
    kernels = [scalar_kernel(OUTPUTS, FACES) for _ in range(STAGES)]
    e1 = skew_blocks(FACES, OUTPUTS)
    e2 = integer_matrix(COLORS * FACES, COLORS * OUTPUTS)
    b1 = skew_blocks(FACES, EDGES)
    b2 = integer_matrix(COLORS * FACES, COLORS * EDGES)
    d = scalar_kernel(FACES, EDGES)
    edge = np.eye(COLORS * OUTPUTS, dtype=object)[: COLORS * EDGES]
    chains = [polynomial_chain(kernels, e1, e2, j) for j in range(STAGES)]
    checked = 0
    for t in (-2, -1, 0, 1, 2):
        e = t * e1 + t**2 * e2
        derivative = e1 + 2 * t * e2
        values = [evaluate(poly, t) for poly in chains]
        for j, (value, derivative_expected) in enumerate(values):
            recurrent = kernels[j].copy()
            if j + 1 < STAGES:
                recurrent -= values[j + 1][0] @ e @ kernels[j]
            if not np.array_equal(value, recurrent):
                raise ArithmeticError(("inverse recursion", t, j))
            inner = kernels[j]
            marked = np.zeros_like(inner)
            for i in range(j, STAGES - 1):
                marked -= values[i + 1][0] @ derivative @ inner
                inner = -kernels[i + 1] @ e @ inner
            if not np.array_equal(marked, derivative_expected):
                raise ArithmeticError(("marked block identity", t, j))
            checked += 1

    h0, h1, h2 = (edge @ kernel for kernel in kernels[:3])
    color_linear = d @ edge @ chains[0][1] + b1 @ edge @ chains[0][0]
    if not np.any(color_linear) or np.any(np.diag(color_linear)):
        raise ArithmeticError("linear terms must vanish on the color diagonal only")
    direct_second = (
        d @ edge @ chains[0][2] + b1 @ edge @ chains[0][1] + b2 @ edge @ chains[0][0]
    )
    terms = [
        b2 @ h0,
        -d @ h1 @ e2 @ kernels[0],
        -b1 @ h1 @ e1 @ kernels[0],
        d @ h2 @ e1 @ kernels[1] @ e1 @ kernels[0],
    ]
    if not np.array_equal(direct_second, sum(terms)):
        raise ArithmeticError("quadratic diagonal expansion")
    for term in terms:
        if np.array_equal(np.diag(direct_second), np.diag(sum(terms) - term)):
            raise ArithmeticError("omitting a quadratic term went undetected")

    # The derivative along the unit configuration differs from a generic
    # scaling derivative. Its individual blocks have the source color.
    for color in range(COLORS):
        axis = [int(i == color) for i in range(COLORS)]
        marked_identity = np.kron(integer_matrix(FACES, OUTPUTS), cross(*axis))
        for site in range(FACES):
            source = kernels[0][:, site * COLORS + color]
            if np.any(marked_identity @ source):
                raise ArithmeticError("same-color derivative did not cancel")
    print("Inverse recursions and marked derivative identities", checked)
    print("Linear color diagonal and quadratic entries", len(direct_second))
    print("Missing quadratic terms detected", len(terms))
    print("Same-color cancellations", FACES * COLORS)


if __name__ == "__main__":
    audit()
