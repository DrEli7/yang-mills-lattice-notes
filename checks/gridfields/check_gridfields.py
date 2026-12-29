"""Finite checks of gridfields. These do not test the infrared assumptions."""

from itertools import product
from math import exp, log

import numpy as np


def entropy(p):
    x = p[p > 0]
    return -(x * np.log(x)).sum()


def close(u, v):
    np.testing.assert_allclose(u, v, rtol=3e-11, atol=3e-12)


def check_bits(n, reliability, persistence):
    # Two copies of Ising-valued hidden readings are conditionally independent
    # given a common sign. Each observed sign is drawn with a prescribed mean.
    signs = np.array(list(product((-1., 1.), repeat=n)))
    count = len(signs)
    rows = []
    for common in (-1., 1.):
        rows.append(np.prod((1 + common * persistence * signs) / 2, axis=1))
    hidden = np.array(rows)
    joint = hidden.T @ hidden / 2
    channel = np.prod((1 + reliability * signs[:, None, :] * signs[None, :, :]) / 2,
                      axis=-1)
    close(channel.sum(axis=1), np.ones(count))
    law = channel.T @ joint @ channel
    px = law.sum(axis=1)
    close(px @ signs, np.zeros(n))
    close(px.sum(), 1)
    deficit = n * log(2) - entropy(px)
    mutual = 2 * entropy(px) - entropy(law)
    cut = (hidden @ channel).T / 2
    close(cut.sum(axis=1), px)
    cut_information = entropy(px) + log(2) - entropy(cut)
    cut_cost = 0
    prev_cut = log(2)
    total_within = total_cross = 0
    prev_entropy = 0
    prev_joint = entropy(px)
    costs = []
    for i in range(n):
        # Entries have lexicographic order in each string.
        prev = 2**i
        marg = px.reshape(prev, -1).sum(axis=1)
        expected = (px * signs[:, i]).reshape(prev, -1).sum(axis=1) / marg
        pred = np.repeat(expected, count // prev)
        residual = signs[:, i] - pred
        next_entropy = entropy(px.reshape(2 * prev, -1).sum(axis=1))
        next_joint = entropy(law.reshape(2 * prev, -1, count).sum(axis=1))
        within = log(2) - next_entropy + prev_entropy
        cross = next_entropy - prev_entropy - next_joint + prev_joint
        prev_entropy, prev_joint = next_entropy, next_joint
        total_within += within
        total_cross += cross
        costs.append((within, cross))
        assert px @ pred**2 <= 2 * within + 2e-12
        assert px @ ((residual @ law) / px)**2 <= 2 * cross + 2e-12
        next_cut = entropy(cut.reshape(2 * prev, -1, 2).sum(axis=1))
        conditional_cut = log(2) - within - next_cut + prev_cut
        cut_cost += conditional_cut
        prev_cut = next_cut
        pairing = residual @ law @ residual
        close(pairing, np.sum((residual @ cut)**2) * 2)
        assert pairing <= 2 * conditional_cut + 2e-12
        g = channel @ residual
        close(g @ joint @ g, pairing)
        close(channel @ signs[:, i], reliability * signs[:, i])
        assert -2e-12 <= pairing and pairing**2 <= 2 * cross + 2e-12
        diff = g - reliability * signs[:, i]
        assert joint.sum(axis=1) @ diff**2 <= px @ pred**2 + 2e-12
    close(cut_cost, cut_information)
    close(total_within, deficit)
    close(total_cross, mutual)
    assert any(u * n <= 3 * deficit + 1e-11 and v * n <= 3 * mutual + 1e-11
               for u, v in costs)


def check_interpolation():
    # The bound at the long endpoint has a large unknown prefactor. At fixed
    # delay its logarithmic contribution is suppressed by the length ratio.
    for mu, d in product((0.04, 0.5, 1.25), (0.5, 2.0)):
        energies = mu + np.array([0, 0.09, 0.61, 1.4])
        weights = np.array([0.3, 0.7, 1.2, 0.1])
        log_initial = log(sum(weights))
        for u in (1, 2, 5):
            exact = log(weights @ np.exp(-energies * (u * d)))
            target = log_initial - mu * d * u
            assert exact <= target
            for log_prefactor in (2, 70, 5000):
                errors = []
                for s in (10, 100, 10000, 1000000):
                    rhs = (1 - u / s) * log_initial + u / s * (log_prefactor - mu * d * s)
                    close(rhs - target, (log_prefactor - log_initial) * u / s)
                    assert rhs >= target
                    errors.append(rhs - target)
                assert all(x > y for x, y in zip(errors, errors[1:]))


if __name__ == "__main__":
    for settings in product((2, 4, 6), (0.0, 0.23, 0.75, 1.0), (0.0, 0.6, 0.98)):
        check_bits(*settings)
    check_interpolation()
    print("36 noisy two-string laws, three entropy sums and 216 interpolation bounds passed")
