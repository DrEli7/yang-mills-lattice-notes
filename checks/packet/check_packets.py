"""Test packet coefficient matrices and a one-dimensional assembly."""

from fractions import Fraction as Q
from math import erf, factorial, prod, sqrt

import numpy as np


def add(left, right):
    out = left.copy()
    for index, coefficient in right.items():
        out[index] = out.get(index, 0) + coefficient
    return {index: value for index, value in out.items() if value}


def plus(x, y):
    return tuple(i + j for i, j in zip(x, y, strict=True))


def exp_series(poly, m):
    """Expand an exponent whose monomials all touch both sides."""
    assert all(sum(index[:2]) and sum(index[2:]) for index in poly)
    term = out = {(0, 0, 0, 0): Q(1)}
    for order in range(1, m + 1):
        reduced = {}
        for exponent, coeff in term.items():
            for shift, weight in poly.items():
                idx = plus(exponent, shift)
                if sum(idx[:2]) <= m and sum(idx[2:]) <= m:
                    reduced[idx] = reduced.get(idx, 0) + coeff * weight / order
        term = reduced
        out = add(out, term)
    return out


def positive_matrix(matrix):
    """Use exact Schur complements, testing positive definiteness."""
    assert all(list(col) == row for col, row in zip(zip(*matrix), matrix, strict=True))
    while matrix:
        pivot = matrix[0][0]
        if pivot <= 0:
            return False
        tail = matrix[0][1:]
        matrix = [[x - row[0] * y / pivot for x, y in zip(row[1:], tail, strict=True)]
                  for row in matrix[1:]]
    return True


def coefficients(m):
    # J(u)=gamma*(u1*u2,u1**2-u2**2), L A^(-1/2) u=(u2,-u1)/9.
    # The output is evaluated in the rescaled variables u,v of the proof.
    gamma = Q(1, 10**8)
    components = [
        {(0, 1): Q(1, 9), (1, 1): gamma},
        {(1, 0): Q(-1, 9), (2, 0): gamma, (0, 2): -gamma},
    ]
    remainder = {}
    for part in components:
        for i, x in part.items():
            for j, y in part.items():
                if sum(i) + sum(j) >= 3:
                    remainder = add(remainder, {i + j: -x * y})
    dot = {(1, 0, 1, 0): Q(1), (0, 1, 0, 1): Q(1)}
    direct = exp_series(add(dot, remainder), m)
    perturbation = exp_series(remainder, m)
    indices = [(i, degree - i) for degree in range(m + 1) for i in range(degree + 1)]

    def matrix(poly):
        return [[poly.get(i + j, Q(0)) for j in indices] for i in indices]

    # Matrix shifts in the unnormalized monomial basis. The factor 1/tau!
    # comes from the diagonal expansion of exp(u dot v).
    shifted = {}
    majorant = Q(0)
    for idx, coefficient in perturbation.items():
        if sum(idx):
            majorant += abs(coefficient) * m**sum(idx)
        alpha, gamma_index = idx[:2], idx[2:]
        for tau in indices:
            i, j = plus(tau, alpha), plus(tau, gamma_index)
            if max(sum(i), sum(j)) > m:
                continue
            fac = prod(map(factorial, tau))
            for k, shift in ((i, alpha), (j, gamma_index)):
                assert prod(map(factorial, k)) <= fac * m**sum(shift)
            shifted = add(shifted, {i + j: coefficient / fac})
    assert majorant < 1
    assert shifted == direct
    assert positive_matrix(matrix(direct))
    # Deliberately flip the sign of the leading bilinear form.
    bad = exp_series({i: -c for i, c in dot.items()}, m)
    assert not positive_matrix(matrix(bad))
    return len(indices)


def original_counterexample():
    # For x=-1/4,0,1/4 and G(x)=x^2 at beta=1, the determinant is
    # (1-B)(1+B-2A^2), where B=exp(-2t), A^2=exp(-t+t^2), t=1/16.
    # Bound (1-exp(-t))^2 - 2 exp(-t)(exp(t^2)-1) strictly from above.
    t = Q(1, 16)
    assert t**2 - 2 * (1 - t) * t**2 < 0
    x = np.array([-0.25, 0, 0.25])
    exact = gaussian(x, 1) / gaussian(x**2, 1)
    assert np.linalg.det(exact) < -1e-5


def gaussian(x, precision):
    return np.exp(-precision * (x[:, None] - x[None, :])**2 / 2)


def assemble(m):
    """Integrate packets over common quadrature nodes with positive weights."""
    beta = 25
    delta = 0.125
    radius = sqrt(m / beta) / 32
    x = np.array([-0.035, -0.02, -0.012, -0.004, 0, 0.013, 0.023, 0.051])
    gx = x / 4 + x**2 / 8
    breaks = sorted(set(x - radius) | set(x + radius))
    nodes, weights = np.polynomial.legendre.leggauss(10)
    kernel = np.zeros((len(x), len(x)))
    for lower, upper in zip(breaks, breaks[1:]):
        scale, center = (upper - lower) / 2, (upper + lower) / 2
        for z, weight in zip(center + scale * nodes, scale * weights, strict=True):
            derivative = 0.25 + z / 4
            a = 1 - delta - derivative**2
            assert a >= delta
            # Coefficients of exp(u v + B) with J(u) = u^2/(8 A sqrt(beta)).
            linear = derivative / sqrt(a)
            quadratic = 1 / (8 * a * sqrt(beta))
            shifts = [
                (1, 1, 1), (2, 1, -linear * quadratic),
                (1, 2, -linear * quadratic), (2, 2, -quadratic**2),
            ]
            coeff = np.zeros((m + 1, m + 1))
            coeff[0, 0] = 1
            term = coeff.copy()
            for k in range(1, m + 1):
                new = np.zeros_like(term)
                for i, j, c in shifts:
                    new[i:, j:] += (c / k) * term[:-i, :-j]
                coeff += new
                term = new
            assert np.linalg.eigvalsh(coeff)[0] > 0
            xi = sqrt(beta) * (x - z)
            psi = sqrt(beta) * (gx - (z / 4 + z**2 / 8))
            packet = (2 * beta * delta / np.pi)**0.25 * np.exp(-delta * xi**2)
            packet *= np.exp((psi**2 - (1 - delta) * xi**2) / 2)
            packet[np.abs(x - z) > radius] = 0
            features = np.vander(sqrt(a) * xi, m + 1, increasing=True)
            features *= packet[:, None]
            kernel += weight * features @ coeff @ features.T

    assert np.linalg.eigvalsh(kernel)[0] > 0 and kernel.min() >= 0
    ratio = kernel * gaussian(gx, beta) / gaussian(x, beta)
    expected = np.array([
        [erf(max(radius - abs(i - j) / 2, 0) * sqrt(2 * beta * delta)) for j in x]
        for i in x
    ])
    # At small toy degree the retained mass is small. Compare with that
    # exact mass, without extrapolating the asymptotic estimate to small m.
    assert np.max(np.abs(expected - ratio)) < 1e-11
    assert 0 < ratio.max() < 0.2 and ratio.min() == 0
    return float(np.max(np.abs(expected - ratio)))


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    original_counterexample()
    sizes = [coefficients(m) for m in range(2, 7)]
    errors = [assemble(m) for m in (5, 7, 9)]
    print(f"Exact coefficient matrices of orders {sizes} passed.")
    print("The nonlinear quotient and sign-flip controls are indefinite.")
    print(f"Maximum absolute discrepancy in packet assembly: {max(errors):.3g}")


if __name__ == "__main__":
    main()
