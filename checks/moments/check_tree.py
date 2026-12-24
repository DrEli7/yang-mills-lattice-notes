"""Finite checks for the binary hierarchy and the two path lists."""

from itertools import product
from math import exp, factorial, log1p, prod

import numpy as np
from scipy.linalg import expm

from check_polar import adjoint, bernstein, coefficients, norm, polar, to_power, unitary


def assignments(n, bins):
    """Weights for two ordered nonempty partitions of n labels."""
    for labels in product(range(bins), repeat=n):
        if len(set(labels)) == bins:
            yield labels


def arrays(total, bins):
    if bins == 1:
        yield (total,)
        return
    for count in range(total+1):
        for tail in arrays(total-count, bins-1):
            yield (count, *tail)


def forest_size(r, s, array):
    components = [{i} for i in range(r+s)]
    kept = 0
    for i, j in product(range(r), range(s)):
        if array[i*s+j] == 0:
            continue
        a, b = components[i], components[j+r]
        if a != b:
            for k in a | b:
                components[k] = a | b
            kept += 1
    assert all(len(part) >= 2 for part in components)
    return kept


def graph_count(r, s, n):
    weights = tuple((3*i+j) % 5+1 for i, j in product(range(r), range(s)))
    direct = 0
    left = list(assignments(n, r))
    right = list(assignments(n, s))
    for u in left:
        for v in right:
            direct += prod(weights[i*s+j] for i, j in zip(u, v))
    grouped = 0
    accepted = 0
    for a in arrays(n, r*s):
        if any(not sum(a[i*s:(i+1)*s]) for i in range(r)):
            continue
        if any(not sum(a[j::s]) for j in range(s)):
            continue
        tree = forest_size(r, s, a)
        assert (r+s+1)//2 <= tree <= min(n, r+s-1)
        assignments_for_a = factorial(n)//prod(factorial(m) for m in a)
        grouped += assignments_for_a*prod(w**m for w, m in zip(weights, a))
        accepted += 1
    assert direct == grouped
    return accepted

def relative(v, left, right, g, invert=False):
    degree_seven = coefficients(7)
    dim = len(v)
    identity = np.eye(dim)
    product0 = polar(left, degree_seven) @ polar(right, degree_seven)
    z = polar(v, degree_seven) @ (product0 if invert else adjoint(product0))
    x = norm_fro_sq(z-identity)/(4*dim)
    a = (1024*dim)**8
    chi = exp(a*log1p(-(x**8))) if x < 1 else 0.
    value = identity+chi*(z-identity)
    assert norm(value-identity) <= 1/16+1e-12
    return polar(value, g)


def norm_fro_sq(x):
    return float(np.vdot(x, x).real)


def recursive(data, i, j, g, invert=False):
    if j == i+1:
        return polar(data[i, j], g)
    m = (i+j)//2
    correction = relative(data[i, j], data[i, m], data[m, j], g, invert)
    return (correction @ recursive(data, i, m, g, invert)
            @ recursive(data, m, j, g, invert))


def compatible(rng, d, depth):
    n = 2**depth
    data = {(i, i+1): unitary(rng, d) for i in range(n)}
    for level in range(1, depth+1):
        step = 2**level
        for i in range(0, n, step):
            m, j = i+step//2, i+step
            data[i, j] = data[i, m] @ data[m, j]
    return data


def covariance(rng, data, n, d, g):
    transforms = [unitary(rng, d) for _ in range(n+1)]
    transformed = {(i, j): adjoint(transforms[i]) @ x @ transforms[j]
                   for (i, j), x in data.items()}
    target = adjoint(transforms[0]) @ recursive(data, 0, n, g) @ transforms[n]
    return norm(recursive(transformed, 0, n, g)-target)


def tangent(rng, d):
    z = unitary(rng, d)
    return z-adjoint(z)

def check_tree(rng, d, depth):
    n = 2**depth
    data = compatible(rng, d, depth)
    g = to_power(bernstein(12))
    value = recursive(data, 0, n, g)
    assert norm(value-data[0, n]) < 2e-12
    # Omitting the adjoint prevents cancellation under a leaf perturbation.
    mutant = data | {(0, 1): expm(0.001j*np.eye(d)) @ data[0, 1]}
    assert norm(recursive(mutant, 0, n, g)-value) < 1e-10
    assert norm(recursive(mutant, 0, n, g, True)-value) > 1e-4
    slopes = []
    for key, v in data.items():
        a = tangent(rng, d)
        step = 0.0005
        plus = data | {key: expm(step*a)@v}
        minus = data | {key: expm(-step*a)@v}
        change = (recursive(plus, 0, n, g)-recursive(minus, 0, n, g))/(2*step)
        if key == (0, n):
            assert norm(change-a@v) < 5e-7
        else:
            slopes.append(norm(change))
    assert max(slopes) < 1e-8
    residuals = []
    for size in (0, 0.003, 0.013, 0.03, 0.08, 0.3):
        sample = {key: expm(size*tangent(rng, d)) @ x
                  @ np.diag(1-size*rng.uniform(size=d)) for key, x in data.items()}
        assert norm(recursive(sample, 0, n, g)) <= 1+1e-10
        residuals.append(covariance(rng, sample, n, d, g))
    assert max(residuals) < 1e-9
    return len(slopes), max(slopes), max(residuals)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    graphs = sum(graph_count(r, s, n) for n in range(2, 7)
                 for r in range(1, 4) for s in range(1, 4))
    print(graphs, "arrays with no isolated vertices, labeled counts agree.")
    rng = np.random.default_rng(331019)
    tests = [check_tree(rng, d, depth) for d in (2, 3)
             for depth in (1, 2, 3, 4) for _ in range(2)]
    print(f"{sum(t[0] for t in tests)} nonroot tangents, "
          f"max residual {max(t[1] for t in tests):.3g}.")
    print(f"{len(tests)*6} independent changes of basis, "
          f"max residual {max(t[2] for t in tests):.3g}.")


if __name__ == "__main__":
    main()
