"""Reciprocal-period bounds and scalar determinants on finite tori.

This toy model has one global color, with site energies E, and independent
two-state chains on every periodic line in every direction. A chain step B
has diagonal entries (1+rho)/2 and off-diagonal entries (1-rho)/2.

For a period n and cross section H the transfer is a positive scalar times
diag(exp(-H E)) tensor B**(tensor H). The other three families of chains
supply the scalar. Thus the same partition function is a positive trace
in each direction. Its log per site decreases with n by Schatten norm
monotonicity. It is convex in 1/n by the perspective of log-sum-exp.
Subtracting C/N is affine in each reciprocal length, preserving convexity
but potentially destroying monotonicity.
"""

from itertools import product
from math import comb, exp, fsum, inf, isclose, log, log1p, prod

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


E = (0.0, 0.0003, 0.001, 0.001, 0.007)
RHO = 0.69
TOL = 2e-10


def near(x, y):
    assert isclose(x, y, abs_tol=TOL, rel_tol=1e-13), (x, y)


def line(n):
    return log1p(RHO**n) / n


def pressure(shape):
    volume = prod(shape)
    # The lowest color energy is zero, so its limiting pressure is zero.
    colors = 0 if volume == inf else log(fsum(exp(-volume * e) for e in E)) / volume
    return colors + fsum(line(n) for n in shape)


def check_trace():
    """Sum the transfer spectrum independently with binomial multiplicities."""
    shape = (3, 4, 5, 6)
    for axis, n in enumerate(shape):
        rest = shape[:axis] + shape[axis + 1 :]
        h = prod(rest)
        scalar = exp(h * fsum(line(m) for m in rest))
        trace = fsum(
            comb(h, j) * (scalar * exp(-h * e) * RHO**j) ** n
            for e in E
            for j in range(h + 1)
        )
        near(log(trace), prod(shape) * pressure(shape))


def check_bounds(short, r):
    q = 4 - len(short)
    t = min(short)
    samples = (r, r + 1, 2 * r, 3 * r, 11 * r, inf)
    all_r = (r,) * q
    one_infinite = (inf,) + all_r[1:]
    saw_increase = saw_decrease = fails_without_two = False
    upper_count = lower_count = 0
    for c in (-8000, -2, 0, 5, 8000):

        def u(x):
            shape = short + x
            return t**4 * (pressure(shape) - c / prod(shape))

        base, limit = u(all_r), u(one_infinite)
        cap = max(base, limit)
        twice = u((2 * r,) * q)
        saw_increase |= limit > base + TOL
        saw_decrease |= limit < base - TOL
        for x in product(samples, repeat=q):
            value = u(x)
            weight = prod(r / n for n in x)
            interpolated = weight * base + (1 - weight) * limit
            assert value <= interpolated + TOL <= cap + 2 * TOL
            upper_count += 1
            for i, n in enumerate(x):
                left = u(x[:i] + (r,) + x[i + 1 :])
                right = u(x[:i] + (inf,) + x[i + 1 :])
                assert value <= (r / n) * left + (1 - r / n) * right + TOL
                if c == 0:
                    assert right - TOL <= value <= left + TOL
                if n >= 2 * r:
                    mid = u(x[:i] + (2 * r,) + x[i + 1 :])
                    assert value >= 2 * (1 - r / n) * mid - (1 - 2 * r / n) * left - TOL

            if min(x) >= 2 * r:
                product_weight = prod(1 - r / n for n in x)
                gap = cap - value
                rhs = product_weight * (cap - twice)
                assert -TOL <= gap <= 2**q * rhs + TOL
                fails_without_two |= gap > rhs + 1e-4
                lower_count += 1
    assert saw_increase and saw_decrease and fails_without_two
    print(f"{q} long axes, upper checks={upper_count}, lower checks={lower_count}")


def laplacian(shape):
    """All eigenvalues, with the unique constant slot first."""
    total = np.zeros(shape)
    for axis, n in enumerate(shape):
        total += (4 * np.sin(np.pi * np.arange(n) / n) ** 2).reshape(
            (1,) * axis + (n,) + (1,) * (len(shape) - axis - 1)
        )
    values = total.ravel()
    assert values[0] == 0 and np.all(values[1:] > 0)
    return values


def check_determinant(shape):
    direct = fsum(np.log(laplacian(shape)[1:]))
    for axis, n in enumerate(shape):
        spatial = shape[:axis] + shape[axis + 1 :]
        omega = 2 * np.arcsinh(0.5 * np.sqrt(laplacian(spatial)))
        thermal = 2 * fsum(np.log(-np.expm1(-n * omega[1:])))
        nonzero = n * fsum(omega) + thermal
        near(direct, nonzero + 2 * log(n))
        assert direct - nonzero > 2  # The deleted constant slot still costs n^2.


def main():
    check_trace()
    for short in ((3,), (3, 7), (3, 5, 8)):
        check_bounds(short, 5)
    shapes = ((3, 3, 3, 3), (3, 4, 5, 6), (3, 11, 6, 29), (31, 4, 3, 3))
    for shape in shapes:
        check_determinant(shape)
    print(f"Scalar determinant checks={4 * len(shapes)}. No Wilson limit is tested.")


if __name__ == "__main__":
    main()
