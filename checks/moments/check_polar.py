"""Finite algebra and matrix checks for the clipped polar correction."""

from fractions import Fraction as Q
from math import comb, factorial

import numpy as np


def coefficients(k):
    return [Q(comb(2*j, j), 4**j) for j in range(k+1)]


def bernstein(k, clip=True):
    c = coefficients(k)
    a = [sum(c[j]*Q(comb(i, j), comb(k, j)) for j in range(i+1))
         for i in range(k+1)]
    if clip:
        return [a[min(i, k//2)] for i in range(k+1)]
    return a


def to_power(weights):
    k = len(weights)-1
    return [comb(k, j)*sum((-1)**(j-i)*comb(j, i)*weights[i]
                           for i in range(j+1)) for j in range(k+1)]


def evaluate(coeffs, x):
    value = 0
    for c in reversed(coeffs):
        value = value*x + c
    return value


def check_scalar(k):
    a = bernstein(k, False)
    b = bernstein(k)
    c = coefficients(k)
    g = to_power(b)
    assert to_power(a) == c
    assert g[:k//2+1] == c[:k//2+1]
    assert b[0] == 1 and b[-1]**2 <= 2
    assert all(0 <= k*(y-x) <= 2 for x, y in zip(b, b[1:]))
    assert all(x <= y for x, y in zip(b, a))
    for i in range(65):
        x = Q(i, 64)
        value = evaluate(g, x)
        assert 1 <= value <= evaluate(c, x)
        assert 0 <= (1-x)*value*value <= 1
        if i <= 8:
            # At x <= 1/8, the clipped mass is bounded by a binomial tail.
            assert 1-(1-x)*value*value <= 2*(x**(k+1)+(k+1)*2**k*x**(k//2+1))


def adjoint(x):
    return x.conj().T


def polar(v, coeffs):
    eye = np.eye(v.shape[0], dtype=complex)
    w = eye - adjoint(v) @ v
    g = np.zeros_like(v)
    for c in reversed(coeffs):
        g = g @ w + float(c)*eye
    return v @ g

def derivative(v, dv, coeffs):
    eye = np.eye(v.shape[0], dtype=complex)
    w = eye - adjoint(v) @ v
    dw = -adjoint(dv) @ v - adjoint(v) @ dv
    g = np.zeros_like(v)
    dg = np.zeros_like(v)
    for c in reversed(coeffs):
        dg = dg @ w + g @ dw
        g = g @ w + float(c)*eye
    return dv @ g + v @ dg


def unitary(rng, d):
    x = rng.normal(size=(d, d)) + 1j*rng.normal(size=(d, d))
    q, r = np.linalg.qr(x)
    return q @ np.diag(np.diag(r) / np.abs(np.diag(r)))


def norm(x):
    return np.linalg.norm(x, ord=2)


def check_matrix(rng, k, d):
    coeffs = to_power(bernstein(k))
    u, v, h = (unitary(rng, d) for _ in range(3))
    assert norm(polar(u, coeffs) - u) < 1e-12
    tangent = (h - u @ adjoint(h) @ u) / 2
    assert norm(derivative(u, h, coeffs) - tangent) < 1e-12
    assert norm(derivative(u, u, coeffs)) < 1e-12
    values = rng.uniform(size=d)
    values[0] = 0
    x = u @ np.diag(values) @ adjoint(v)
    fx = polar(x, coeffs)
    assert norm(fx) <= 1+1e-10
    expected = np.diag([s*evaluate([float(c) for c in coeffs], 1-s*s) for s in values])
    assert norm(adjoint(u) @ fx @ v - expected) < 1e-10
    step = 0.0001
    symmetric = (polar(x+step*h, coeffs) - polar(x-step*h, coeffs)) / (2*step)
    err = norm(derivative(x, h, coeffs) - symmetric)
    assert err < 2e-6
    return err


def scalar_leibniz():
    # Ordinary derivatives in two coordinates, compared to ordered assignments.
    a = {(0, 0): 3, (1, 0): 2, (0, 1): -7, (1, 1): 4}
    b = {(0, 0): 3, (1, 0): 2, (0, 1): -7, (2, 0): 1}
    c = {}
    for (i, j), av in a.items():
        for (u, h), bv in b.items():
            key = i+u, j+h
            c[key] = c.get(key, 0)+av*bv

    def cost(f, m):
        return sum(k*k*factorial(i)*factorial(j)
                   for (i, j), k in f.items() if i+j == m)

    for m in range(5):
        rhs = sum(cost(a, j)*cost(b, m-j) for j in range(m+1))
        assert cost(c, m) <= 2**m*rhs
        if m == 1:
            assert cost(c, m) > rhs


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    orders = (*range(2, 34), 48, 64, 96)
    for k in orders:
        check_scalar(k)
    scalar_leibniz()
    rng = np.random.default_rng(62737)
    errors = [check_matrix(rng, k, d)
              for k in (2, 3, 4, 7, 8, 12, 16)
              for d in (2, 3, 5) for _ in range(8)]
    print(f"{len(orders)} exact Bernstein basis checks and the shared-coordinate product.")
    print(f"{len(errors)} matrix cases, maximum finite difference error {max(errors):.3g}")


if __name__ == "__main__":
    main()
