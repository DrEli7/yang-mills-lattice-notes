"""Finite Gram and charged-sector tests for a weighted exponential kernel.

The points lie on a circle. Derivatives act on the ambient polynomial before
restriction. All powers used in the entrywise positivity step are integers.
"""

from itertools import product
from math import factorial, sqrt

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def near(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=2e-11)


def derivative(points, polynomial, a, b):
    x, y = points.T
    result = np.zeros(len(points), complex)
    for (i, j), c in polynomial.items():
        if i >= a and j >= b:
            factor = (
                factorial(i) * factorial(j) // (factorial(i - a) * factorial(j - b))
            )
            result += c * factor * x ** (i - a) * y ** (j - b)
    return result


def remainder(points, polynomial, beta, kernel, first_only=False):
    degree = max(i + j for i, j in polynomial)
    result = np.zeros_like(kernel, dtype=complex)
    for order in range(1, 2 if first_only else degree + 1):
        for a in range(order + 1):
            b = order - a
            v = derivative(points, polynomial, a, b)
            result += np.outer(v, v.conj()) / (
                beta**order * factorial(a) * factorial(b)
            )
    return kernel * result


def feature_gram(points, half, polynomial, beta, cutoff=52):
    """Independent truncated monomial expansion for both rows of the block."""
    powers = np.array([(a, k - a) for k in range(cutoff + 1) for a in range(k + 1)])
    facts = np.array([float(factorial(k)) for k in range(cutoff + 1)])
    multi = facts[powers].prod(axis=1)
    scales = half[:, None] * np.sqrt(beta ** powers.sum(axis=1) / multi)
    top = scales * np.prod(points[:, None, :] ** powers, axis=2)
    bottom = np.zeros_like(top, dtype=complex)
    # Match coefficients of f(x) exp(beta x.y) in x. The bottom row
    # carries conjugated coefficients because the Gram matrix is V V^*.
    for power, c in polynomial.items():
        mask = (powers >= power).all(axis=1)
        lower = powers[mask] - power
        ratio = multi[mask] / facts[lower].prod(axis=1)
        bottom[:, mask] += (
            np.conj(c)
            * beta ** (-sum(power))
            * scales[:, mask]
            * ratio
            * np.prod(points[:, None, :] ** lower, axis=2)
        )
    rows = np.vstack((top, bottom))
    return rows @ rows.conj().T


def sectors(kernel, signs, count):
    """Diagonalize inside the specified character space, including degeneracies."""
    embedding = np.vstack([s * np.eye(count) for s in signs]) / sqrt(len(signs))
    values, vectors = np.linalg.eigh(embedding.T @ kernel @ embedding)
    basis = embedding @ vectors
    near(kernel @ basis, basis * values)
    near(basis.T @ basis, np.eye(count))
    return values, basis


def check_moment(kernel, f, r, trivial, charged, t, control=False):
    lam, u = trivial
    mu, v = charged
    proj = u @ u.T
    weighted = proj @ np.linalg.matrix_power(kernel, t - 1)
    assert weighted.min() >= -2e-12
    amplitudes = v.T @ f @ u
    weights = abs(amplitudes) ** 2 * lam**t
    s0 = weights.sum()
    assert s0 > 0
    inverse = np.sum(weights * (lam / mu[:, None]))
    correction = np.trace(weighted @ r)
    near(correction.imag, 0)
    correction = correction.real
    assert correction >= 0
    near(s0, np.trace(weighted @ kernel @ f.conj().T @ f))
    near(
        inverse,
        np.trace(weighted @ kernel @ f.conj().T @ np.linalg.solve(kernel, f @ kernel)),
    )
    mixed = np.trace(weighted @ f @ kernel @ f.conj().T)
    near(mixed.imag, 0)
    z = f.diagonal()
    near(s0 - mixed, 0.5 * np.sum(weighted * kernel * abs(z[:, None] - z) ** 2))
    assert inverse <= mixed.real + correction + 2e-11
    assert mixed.real <= s0 + 2e-11
    assert inverse <= s0 + correction + 2e-11

    # Jensen for z -> z^(-t), with probabilities weights / s0.
    charged_trace = (mu**t).sum()
    near(charged_trace, np.trace((v @ v.T) @ np.linalg.matrix_power(kernel, t)))
    norm2 = abs(z).max() ** 2
    transported = np.sum(weights * (mu[:, None] / lam) ** t)
    jensen = s0 * (inverse / s0) ** (-t)
    bound = s0 / norm2 * (1 + correction / s0) ** (-t)
    assert 0 < bound <= jensen / norm2 * (1 + 2e-11)
    assert jensen <= transported * (1 + 2e-11)
    assert transported <= norm2 * charged_trace * (1 + 2e-11)
    assert bound <= charged_trace * (1 + 2e-11)
    if len(lam) == len(mu) == 1:
        near(jensen, transported)
        near(transported, norm2 * charged_trace)
    if control:
        assert inverse > 1.3 * s0
        assert s0 > 1.3 * norm2 * charged_trace
        print(
            f"At t={t}, dropping R gives moment/S0={inverse / s0:.6g} "
            f"and false bound/trace={s0 / (norm2 * charged_trace):.6g}"
        )
    return inverse / (s0 + correction), bound / charged_trace


def run_case(name, angles, group, character, polynomial, beta, control=False):
    representatives = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.vstack([representatives * g for g in group])
    count = len(angles)
    half = np.exp(-beta / 2) * np.tile(np.linspace(0.7, 1, count), len(group))
    kernel = np.outer(half, half) * np.exp(beta * (points @ points.T))
    assert np.linalg.eigvalsh(kernel).min() > 0 and np.linalg.cond(kernel) < 50
    f = np.diag(derivative(points, polynomial, 0, 0))
    r = remainder(points, polynomial, beta, kernel)
    near(r, r.conj().T)
    assert np.linalg.eigvalsh(r).min() >= -2e-11
    for a, b in group:
        order = [group.index((a * x, b * y)) for x, y in group]
        perm = np.arange(len(points)).reshape(len(group), count)[order].ravel()
        near(kernel[np.ix_(perm, perm)], kernel)
        near(r[np.ix_(perm, perm)], r)
        near(f.diagonal()[perm], character(a, b) * f.diagonal())
    cross = f @ kernel
    lower = cross @ f.conj().T

    def block(extra):
        return np.block([[kernel, cross], [cross.conj().T, lower + extra]])

    gram = block(r)
    near(gram, feature_gram(points, half, polynomial, beta))
    minimum = np.linalg.eigvalsh(gram).min()
    assert minimum >= -2e-11
    schur = lower + r - cross.conj().T @ np.linalg.solve(kernel, cross)
    assert np.linalg.eigvalsh(schur).min() >= -2e-11
    if control:
        first = remainder(points, polynomial, beta, kernel, first_only=True)
        missing, reversed_r, truncated = [
            np.linalg.eigvalsh(block(q)).min() for q in (0, r.conj(), first)
        ]
        assert max(missing, reversed_r, truncated) < -1e-3
        print(
            f"Control minima without R {missing:.6g}, with conjugated R {reversed_r:.6g}, "
            f"first derivatives only {truncated:.6g}"
        )

    trivial = sectors(kernel, np.ones(len(group)), count)
    charged = sectors(kernel, [character(*g) for g in group], count)
    u, v = trivial[1], charged[1]
    near(u.T @ v, 0)
    near(v @ v.T @ f @ u, f @ u)
    near(u @ u.T @ f @ v, f @ v)
    ratios = [
        check_moment(kernel, f, r, trivial, charged, t, control and t == 8)
        for t in (1, 2, 3, 5, 8)
    ]
    moment, bound = np.max(ratios, axis=0)
    print(
        f"{name}, beta={beta:g}, min Gram eigenvalue={minimum:.6g}, "
        f"max moment ratio={moment:.6g}, max bound/trace={bound:.6g}"
    )


def main():
    # The two actions are simultaneous sign reversal and independent axis flips.
    run_case(
        "one pair",
        np.array([0.0]),
        [(1, 1), (-1, -1)],
        lambda x, y: x,
        {(1, 0): 1 + 1j},
        1.25,
    )
    angles = np.arange(5) * np.pi / 5
    for beta in (3.0, 5.0):
        run_case(
            "antipodal",
            angles,
            [(1, 1), (-1, -1)],
            lambda x, y: x,
            {(0, 1): 1, (1, 2): 1j},
            beta,
            control=beta == 3.0,
        )
    angles = (2 * np.arange(3) + 1) * np.pi / 12
    flips = list(product((1, -1), repeat=2))
    for beta in (4.0, 6.0):
        run_case(
            "first flip", angles, flips, lambda x, y: x, {(1, 0): 1, (1, 2): 1j}, beta
        )
        run_case(
            "both flips",
            angles,
            flips,
            lambda x, y: x * y,
            {(1, 1): 1, (3, 1): 1j},
            beta,
        )
    print(
        "Seven finite examples and 35 integer moments checked. No continuum limit is inferred."
    )


if __name__ == "__main__":
    main()
