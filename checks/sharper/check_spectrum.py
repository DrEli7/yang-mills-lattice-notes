"""Check the spectral count, the difference multiplier and exact power margins."""

from fractions import Fraction as Q
from itertools import combinations_with_replacement
from random import Random

import numpy as np


def powers():
    # Exponents of w and h at beta^a = w (log beta)^0.9.
    a = Q(1, 18)
    beta, logarithm = 1 / a, Q(9, 10) / a
    assert beta == 18 and logarithm == Q(81, 5)
    # Column count at fixed eta. Class R contributes w^5/R possible arguments.
    b, q, rho, J = 3, 3, -1, 1
    candidates = rho + 2 * b
    folded = q + 1 + J
    nonstandard = q + J + 2
    assert (candidates, folded, nonstandard) == (5, 5, 6)
    coefficient = Q(candidates + folded + q, 2)
    assert coefficient == Q(13, 2)
    # The radius is beta^(-1/2) times w h^(3/2).
    radius = (Q(1), Q(3, 2))
    norm = (coefficient + 2 * radius[0], Q(4) + 2 * radius[1])
    remainder = 2 * norm[0] + 1, 2 * norm[1] + 1
    assert norm == (Q(17, 2), 7)
    assert remainder == (beta, 15)
    assert logarithm - remainder[1] == Q(6, 5)
    assert coefficient + radius[0] + 1 < beta / 2
    # Skipping the conditional mean adds q to the count and loses the margin.
    assert remainder[0] + q > beta
    # Starting at level j, a whole grid comparison uses O(rho b^2) moves.
    xi = Q(23, 2)
    assert xi - 2 * candidates == Q(3, 2)
    assert xi - 2 * (2 * b) < 0
    assert Q(candidates + q, b) - Q(23, 8) < Q(-1, 8)
    assert Q(b, 1) + Q(1, 2) < Q(5, 4) * b
    # Squared cost = C r^2 p N_0^2 w^2 / beta.
    cell = 2 + xi + 2
    phase = 2 + 3 + 2 * 4 + 2
    assert cell == Q(31, 2) and phase == 15
    assert max(cell, phase) < 16
    assert beta - 16 == 2 and logarithm > 4
    # At most e^(H + C wh) vertices with cutoff M=C_loc H.
    assert Q(49152, 8192) == 6 and 6 - 1 > 4
    return logarithm - remainder[1], 16 - max(cell, phase)


def purity():
    rng = Random(187)
    count = 0
    for k in [1, 2, 3, 4, 8, 27]:
        for numer in [1, 2, 4, 8, 16]:
            y = Q(numer, 16)
            values = list(combinations_with_replacement([y, (1 + y) / 2, Q(1)], k))
            for row in values:
                total, squares = sum(row), sum(a * a for a in row)
                assert squares <= (1 + y) * total - k * y
                assert total**2 >= 4 * k * y * squares / (1 + y) ** 2
                old = squares / total**2
                for tail in sorted(
                    (row[0] * Q(rng.randint(1, 5), 5) for _ in range(4)), reverse=True
                ):
                    assert 0 < tail <= squares / total
                    total += tail
                    squares += tail**2
                    assert squares / total**2 <= old
                    old = squares / total**2
                count += 1
    # Appending a larger weight need not lower purity.
    assert Q(1, 2) < Q(2 + 100**2, (2 + 100) ** 2)
    return count


def translation():
    # Fourier diagonal model. The base has two isolated masses,
    # plus a uniform background of moving frequencies. Differences use h=8s.
    count = 0
    for size in (512, 1024, 2048):
        p = np.fft.fftfreq(size) * 2 * np.pi
        dist = np.minimum(abs(p), np.pi - abs(p))
        mu = np.full(size, 0.5 / size)
        mu[0] += 0.3
        mu[size // 2] += 0.2
        assert abs(sum(mu) - 1) < 1e-14
        for s in (1, 2, 4, 8):
            kappa = 1 / 128
            n = size // (32 * s)
            step = 8 * s
            tau = np.exp(1j * step * p)
            remove = dist < kappa / s
            assert abs(tau[0] - 1) + abs(tau[size // 2] - 1) < 1e-13
            assert np.max(abs((tau - 1)[remove])) <= 8 * kappa + 1e-13
            assert 8 * s * n + 2 * s <= size // 2
            vectors = np.sqrt(mu[:, None]) * tau[:, None] ** np.arange(n + 1)
            differences = np.diff(vectors, axis=1)
            q, r = np.linalg.qr(differences, mode="reduced")
            residual = abs(np.diag(r))
            assert min(residual) >= np.sqrt(0.5) - 1e-12
            # Two high-energy modes are removed even if they have high momentum.
            remove[size // 4 - 1] = remove[3 * size // 4 + 1] = True
            high = np.linalg.norm(differences[remove], axis=0)
            projected = np.linalg.norm(q[~remove], axis=0)
            assert max(high) < 0.15 and min(projected) > 0.75
            assert np.all(residual <= high + 2 * projected + 1e-12)
            assert np.sum(projected**2) <= np.sum(~remove) + 1e-12
            # Independent side computes the mass after applying the multiplier.
            filtered = abs(differences[:, 0] / 2) ** 2
            assert abs(np.dot(mu, abs(1 - tau) ** 2) - 4 * filtered.sum()) < 1e-13
            assert filtered[~remove].sum() > 0.2
            count += 1
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions before running these checks.")
    print("Positive log and power margins", *powers())
    print("Rational thermal prefixes and sorted tails", purity())
    print("Moving-mode orthogonalizations", translation())
