"""Finite tests of the cutoff construction and the weighted Ward identity."""

from fractions import Fraction as F
from math import prod, sin

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


RHO = 0.85


def profile(steps, s):
    # Right-continuous, nonnegative step function with a final plateau.
    return sum((jump for x, jump in steps if x <= s), F(0))


def counts(steps, scale, shift, last):
    return [int(scale * profile(steps, 2 ** (j + shift))) for j in range(last + 1)]


def geometric_sum(values):
    # Index j has weight 2^-j. Extend the last value indefinitely.
    last = len(values) - 1
    return sum(F(v, 2**j) for j, v in enumerate(values)) + F(values[-1], 2**last)


def factors(ns, xi):
    # Fourier transforms of uniform probabilities on [-2^-j,2^-j].
    for j, n in enumerate(ns):
        arg = float(xi / 2**j)
        yield from [abs(sin(arg) / arg)] * n


def check_filters():
    scale = 64
    examples = (
        (),
        ((2**20, F(9, 64)),),
        ((17 * 2**14, F(41, 256)),),
        (
            (2**15, F(1, 128)),
            (2**16 + 1, F(1, 128)),
            (2**19, F(7, 64)),
            (2**21 - 1, F(11, 255)),
        ),
    )
    last = 36
    samples = 0
    for steps in examples:
        assert all(x <= 2**last and jump > 0 for x, jump in steps)
        d = geometric_sum([profile(steps, 2**j) for j in range(last + 1)])
        ns = counts(steps, scale, 5, last)
        radius = geometric_sum(ns)
        assert radius <= 32 * scale * d < F(1, 64)
        if len(steps) == 1 and steps[0][0] == 2**20:
            assert radius == 32 * scale * d > 0
        for k in range(23):
            for ratio in (F(1), F(17, 16), F(3, 2), 2 - F(1, 2**25)):
                for sign in (-1, 1):
                    xi = sign * 2**k * ratio
                    exponent = scale * profile(steps, 16 * abs(xi))
                    assert ns[k] > exponent - 1
                    single = abs(sin(float(ratio)) / float(ratio))
                    assert single <= RHO
                    # Omitting the tail only increases the absolute product.
                    # For each deletion count, remove the smallest factors.
                    terms = sorted(factors(ns, xi))
                    for removed in range(3):
                        upper = RHO ** float(exponent - 1 - removed)
                        block = single ** max(0, ns[k] - removed)
                        assert prod(terms[removed:]) <= block + 2e-14
                        assert block <= upper + 2e-14
                        samples += 1

    # Replacing j+5 by j+4 loses the block at k for this jump.
    k = 14
    xi = F(17, 16) * 2**k
    steps = ((16 * xi, F(41, 256)),)
    wrong = counts(steps, scale, 4, last)
    assert wrong[k] == 0 < wrong[k + 1] == wrong[-1]
    # sinc(y) >= 1-y^2/6 for the small positive arguments of the tail.
    # Summing the deficits from j=last+1 gives a lower bound on the product.
    tail = 1 - wrong[-1] * xi**2 / (18 * 4**last)
    lower = prod(factors(wrong, xi)) * float(tail)
    target = RHO ** float(scale * profile(steps, 16 * xi) - 1)
    assert lower > target + 0.1
    print(f"Cutoff checks={samples}, wrong shift gives >= {lower:.6f} vs {target:.6f}")


def check_commutators():
    rng = np.random.default_rng(464601)
    cases = 0
    for energies in ([0, 0.125, 0.5, 1.25], [0.25, 0.25, 1.0, 1.5, 2.0]):
        size = len(energies)
        z = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        a = (z + z.conj().T) / 2
        for n in (1, 2, 7, 32, 128):
            k = np.diag(n + np.asarray(energies))
            t = np.diag(k) / n
            c1 = 1j * (a @ k - k @ a)
            d2 = 1j * (a @ c1 - c1 @ a)
            inverse = np.diag(t ** (-n))
            w = inverse @ c1 @ inverse
            np.testing.assert_allclose(w, w.conj().T, atol=1e-13)
            values, vectors = np.linalg.eigh(w)
            wrong_errors = []
            for c, psi in zip(values, vectors.T, strict=True):
                lhs = np.vdot(inverse @ psi, d2 @ (inverse @ psi))
                terms = sum(
                    np.vdot(t ** (n - j) * psi, w @ (t ** (n + j - 1) * psi))
                    for j in range(1, n + 1)
                )
                rhs = 2 * c * terms.real / n
                np.testing.assert_allclose(lhs, rhs, rtol=2e-11, atol=2e-12)
                wrong_errors.append(abs(lhs - 2 * c * terms.real))
                cases += 1
            if n > 1:
                # The derivative of T=K/N contributes 1/N.
                assert max(wrong_errors) > 1e-3
    print(f"Weighted eigenvector identities={cases}. No field limit is tested.")


if __name__ == "__main__":
    check_filters()
    check_commutators()
