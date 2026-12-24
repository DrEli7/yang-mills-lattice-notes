"""Finite examples for the Gaussian inequalities and singular-value maps."""

from fractions import Fraction as Q
from itertools import product
from math import comb, factorial, prod

import numpy as np


def readout(x, polynomial, s):
    """Evaluate F and B_{1/s}(F) by polynomial translation."""
    translated = {}
    for power, coefficient in polynomial.items():
        for order in product(*(range(degree + 1) for degree in power)):
            factor = np.full(len(x), coefficient, dtype=complex)
            for j, (p, k) in enumerate(zip(power, order, strict=True)):
                factor *= comb(p, k) * x[:, j]**(p - k)
            translated[order] = translated.get(order, 0) + factor
    energy = sum(
        prod(map(factorial, alpha)) * np.abs(value)**2 / s**sum(alpha)
        for alpha, value in translated.items() if sum(alpha)
    )
    return translated[(0,) * x.shape[1]], energy


def check_increment(rng):
    cases = 0
    directions = 0
    for dim, s in product((1, 2, 3), (0.5, 1, 3, 10)):
        for _ in range(6):
            x = rng.uniform(-1, 1, (13, dim))
            # This tests a singular input list and permits singular residuals.
            x[0] = x[1]
            delta = x[:, None, :] - x[None, :, :]
            square = np.sum(delta**2, axis=2)
            gram = rng.standard_normal((len(x), 3))
            weights = rng.uniform(0.1, 1, len(x))
            residual = (gram @ gram.T)**2 * np.outer(weights, weights)
            k = residual * np.exp(-s * square / 2)
            k /= k.sum()
            assert np.linalg.eigvalsh(k)[0] >= -1e-14
            assert np.sum(k * np.exp(s * square / 4)) <= 2**(dim / 2) + 1e-12
            for w in rng.uniform(-2, 2, (12, dim)):
                assert np.sum(k * np.exp(delta @ w - (w @ w) / (2 * s))) <= 1 + 1e-12
                directions += 1

            poly = {
                p: complex(*rng.standard_normal(2))
                for p in product(range(5), repeat=dim) if sum(p) <= 4
            }
            value, energy = readout(x, poly, s)
            increment = np.abs(value[:, None] - value[None, :])**2
            assert np.sum(k * increment) <= np.sum(k * energy[:, None]) + 1e-10

            # Test the supremum correction against an explicit nearby law.
            extra = rng.random(k.shape)
            extra += extra.T
            changed = 0.997 * k + 0.003 * extra / extra.sum()
            eps = np.sum(np.abs(k - changed))
            correction = eps * (4 * np.max(np.abs(value))**2 + np.max(energy))
            assert np.sum(changed * increment) <= np.sum(changed * energy[:, None]) + correction

            # Disjoint readouts add with the squared moduli of their weights.
            coeff = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
            terms = {}
            expected = np.zeros(len(x))
            for i in range(dim):
                one = {tuple(n if j == i else 0 for j in range(dim)): 1 for n in (1, 3)}
                terms.update({p: c * coeff[i] for p, c in one.items()})
                expected += abs(coeff[i])**2 * readout(x, one, s)[1]
            np.testing.assert_allclose(readout(x, terms, s)[1], expected, rtol=3e-13)
            cases += 1

    # Removing positive semidefiniteness makes both bounds fail.
    # A distribution concentrated on the two ordered pairs (+1,-1),(-1,+1)
    # with s=1 has a nonnegative, indefinite residual. Use F(x)=x and w=1.
    assert np.cosh(2) > np.exp(0.5)
    bad = np.array([[0, 0.5], [0.5, 0]])
    value, energy = readout(np.array([[-1.0], [1.0]]), {(1,): 1}, 1)
    assert np.sum(bad * np.abs(value[:, None] - value[None, :])**2) > energy.max()
    return cases, directions


def activation(k, m):
    coeff = [Q((-1)**j * comb(k, j), 1 + 2 * j * m) for j in range(k + 1)]
    normalizer = 1 / sum(coeff)
    assert 1 <= normalizer
    assert 1 - Q(k, 2 * m + 1) <= 1 / normalizer
    return [normalizer * c for c in coeff]


def check_scalar():
    count = 0
    for k, m in product((1, 2, 5, 8), (1, 3, 6, 12)):
        coeff = activation(k, m)
        for n in range(17):
            s = Q(n, 16)
            value = sum(c * s**(1 + 2 * j * m) for j, c in enumerate(coeff))
            slope = sum((1 + 2 * j * m) * c * s**(2 * j * m)
                        for j, c in enumerate(coeff))
            assert 0 <= value <= 1
            assert slope == coeff[0] * (1 - s**(2 * m))**k
            assert 1 - value**2 <= 2 * coeff[0] * (2 * m)**k * (1 - s)**(k + 1) / (k + 1)
            count += 1
    return count


def check_matrix(rng):
    def unitary():
        z = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        return np.linalg.qr(z)[0]

    def scalar(s):
        return sum(c * s**(1 + 2 * j * m) for j, c in enumerate(coeff))

    def phi(x):
        square = x.conj().T @ x
        return x @ sum(c * np.linalg.matrix_power(square, j * m) for j, c in enumerate(coeff))

    count = 0
    for k, m, d in product((1, 3, 5), (2, 5), (2, 3, 5)):
        coeff = list(map(float, activation(k, m)))
        for spectrum in (np.zeros(d), np.ones(d), np.full(d, 0.5), rng.random(d)):
            u, v = unitary(), unitary()
            x = (u * spectrum) @ v.conj().T
            result = phi(x)
            np.testing.assert_allclose(result, (u * scalar(spectrum)) @ v.conj().T, atol=1e-12)
            np.testing.assert_allclose(phi(x.conj().T), result.conj().T, atol=1e-12)
            assert np.linalg.norm(result, ord=2) <= 1 + 1e-12
            h = unitary()
            zero = np.zeros_like(x)
            dilation = np.block([[zero, x], [x.conj().T, zero]])
            direction = np.block([[zero, h], [h.conj().T, zero]])
            eig, basis = np.linalg.eigh(dilation)
            # Form divided differences, including repeated singular values.
            lo, hi = eig[:, None], eig[None, :]
            step = lo - hi
            repeated = np.abs(step) < 1e-10
            dd = coeff[0] * (1 - ((lo + hi) / 2)**(2 * m))**k
            np.divide(scalar(lo) - scalar(hi), step, out=dd, where=~repeated)
            assert np.max(np.abs(dd)) <= coeff[0] + 1e-10
            deriv = basis @ (dd * (basis.conj().T @ direction @ basis)) @ basis.conj().T
            assert np.linalg.norm(deriv[:d, d:]) <= coeff[0] * np.linalg.norm(h) + 1e-10
            t = 1e-6
            finite_difference = (phi(x + t * h) - phi(x - t * h)) / (2 * t)
            np.testing.assert_allclose(deriv[:d, d:], finite_difference, atol=2e-8, rtol=2e-8)
            count += 1
    return count


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    rng = np.random.default_rng(999293)
    laws, directions = check_increment(rng)
    print(f"Gaussian increment checks: {laws} laws, {directions} exponential tilts.")
    print(f"Activation checks: {check_scalar()} rational scalars, {check_matrix(rng)} complex matrices.")


if __name__ == "__main__":
    main()
