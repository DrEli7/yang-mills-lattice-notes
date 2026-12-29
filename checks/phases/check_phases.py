"""Examples for the mixture, long-train and ordered-tube arguments."""

from fractions import Fraction as F
from itertools import product

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def block_probability(times, mean, rate):
    """All selected observations equal one in a stationary binary Markov chain."""
    if not times:
        return F(1)
    out = mean
    for left, right in zip(times, times[1:]):
        assert left < right
        out *= mean + (1 - mean) * rate ** (right - left)
    return out


def train_pairing(coefficients, gap, delay, mean, rate):
    # Two independent spatial sites in each phase. Reflect the whole left
    # word, translate the entire right word in time, difference both in space.
    result = F()
    for (k, ck), (l, cl) in product(enumerate(coefficients), repeat=2):
        past = [-gap * j for j in range(k, 0, -1)] + [-1]
        future = [delay + 1] + [delay + gap * j for j in range(1, l + 1)]
        same = block_probability(past + future, mean, rate)
        cross = (block_probability(past, mean, rate)
                 * block_probability(future, mean, rate))
        result += 2 * ck * cl * (same - cross)
    return result


def check_trains():
    phases = [(F(1, 4), F(1, 2)), (F(1, 2), F(1, 3)), (F(3, 4), F(1, 4))]
    weights = [F(1, 7), F(2, 7), F(4, 7)]
    # For a polynomial P, implement x**k by k separated binary observations.
    # Lagrange polynomials select one phase as the gaps tend to infinity.
    filters = [(3, -10, 8), (-3, 16, -16), (1, -6, 8)]
    for target, poly in enumerate(filters):
        for idx, (q, _) in enumerate(phases):
            assert sum(c*q**k for k, c in enumerate(poly)) == (idx == target)
        for delay in (0, 1, 5):
            q0, r0 = phases[target]
            limit = weights[target] * 2*q0*(1-q0)*r0**(2+delay)
            errors = []
            for t in (3, 9, 24, 72):
                value = F()
                for weight, (q, r) in zip(weights, phases):
                    p = train_pairing(poly, t, delay, q, r)
                    # Conditional expectation of the future filter given
                    # that the first (time 1) binary observation equals one.
                    first = q + (1-q)*r**(t-1)
                    later = q + (1-q)*r**t
                    factor = poly[0] + poly[1]*first + poly[2]*first*later
                    assert p == 2*q*(1-q)*r**(2+delay)*factor**2
                    value += weight * p
                errors.append(abs(value - limit))
            assert errors[0] > errors[-1]
            assert errors[-1] < F(1, 10**17)
    # The mixed state fails clustering, even though each phase clusters.
    first = sum(w*q for w, (q, _) in zip(weights, phases))
    second = sum(w*q*q for w, (q, _) in zip(weights, phases))
    assert second > first**2
    print("Nine binary train limits compared with exact values at four gaps. Mixture variance positive.")


def check_rare_phase():
    # A long, finite window of tests can miss a small phase with slow decay.
    b = F(1, 10**12)

    def g(s):
        return (1-b)*F(1, 4)**s + b*F(3, 4)**s

    for s in range(41):
        assert g(s) <= F(1, 2)**s
        assert g(s)**2 <= g(0) * g(2*s)
    assert g(128) > F(1, 2)**128
    # Ratio q=3/4 lies outside the desired q<=1/2 in the rare phase.
    assert b*F(3, 4)**128 > F(1, 2)**128
    print("The rare-phase violation is invisible through delay 40 and detected by 128.")


def check_thresholds():
    # rho_i = 2^(-j_i), a = 1. A threshold is measured in multiples of log 2.
    # Use strict counts, so a level on the boundary is already in the tail.
    levels = [0, 0, 1, 2, 2, 4, 5, 5, 7]
    for side in (6, 16, 40):
        weights = [F(1, 2)**(j*side) for j in levels]
        z = sum(weights)
        z_half = sum(F(1, 2)**(j*(side//2)) for j in levels)
        for threshold in (1, 2, 3, 4, 5, 6, 7):
            rank = sum(j < threshold for j in levels)
            assert weights[rank]/z <= F(1, 2)**(side*threshold)
            assert (sum(weights[rank:])/z
                    <= z_half * F(1, 2)**(side*threshold//2))
    print("Twenty-one strict-count boundary and thermal tail checks passed.")


def check_tube():
    # Two expressions for the same correlation: imaginary time increments
    # on the two vectors versus the single ordered, reflected list.
    rng = np.random.default_rng(80401)
    energy = np.array([0.0, 0.3, 0.7, 1.4, 2.6])
    vacuum = np.eye(len(energy))[0]

    def evolve(gap):
        return np.diag(np.exp(-gap * energy))

    def word(operators, increments):
        state = vacuum
        for op, increment in reversed(list(zip(operators, increments))):
            state = evolve(increment) @ op @ state
        return state

    def matrix():
        shape = (len(energy), len(energy))
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    checked = 0
    for m, n, s in product((1, 2, 4), (1, 3), (0, 1, 5)):
        a = rng.uniform(0.01, 1, m)
        b = rng.uniform(0.01, 1, n)
        left, right = [matrix() for _ in a], [matrix() for _ in b]
        lhs = np.vdot(word(left, a), evolve(s) @ word(right, b))
        heights = np.r_[-np.cumsum(a)[::-1], np.cumsum(b) + s]
        assert np.all(np.diff(heights) > 0)
        ops = [op.conj().T for op in reversed(left)] + right
        rhs = np.vdot(vacuum, word(ops, np.r_[0., np.diff(heights)]))
        assert np.isclose(lhs, rhs, atol=1e-11, rtol=1e-11)
        checked += 1
    vectors = np.exp(-np.arange(1, 6)[:, None] * energy[None, :])
    assert np.linalg.matrix_rank(vectors) == len(energy)
    print(f"{checked} ordered complex matrix pairings passed. Laplace samples span five levels.")


if __name__ == "__main__":
    check_trains()
    check_rare_phase()
    check_thresholds()
    check_tube()
