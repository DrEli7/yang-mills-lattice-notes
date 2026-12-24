"""Time transport for two static sources on a finite two-dimensional S3 torus."""

from itertools import product

import numpy as np

from check_cuts import INDICES, INV, K, MUL, PAIRS, REP, W


if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


BASIS = np.array([[1, -1, 0], [1, 1, -2]], dtype=float).T / np.sqrt([2, 6])
COLOR = BASIS.T @ REP @ BASIS  # the faithful two-dimensional representation
A = COLOR[[a for a, b in PAIRS]]
B = COLOR[[b for a, b in PAIRS]]
AT = A.transpose(0, 2, 1)
BT = B.transpose(0, 2, 1)
SPIN = np.array([np.kron(x, y) for x, y in zip(AT, BT)])


def steps(length, s):
    """Fix a spatial tree, leaving holonomies x at the bottom and y at the top."""
    direct = np.linalg.matrix_power(K, s)
    remaining = np.linalg.matrix_power(K, length - 1 - s)
    totals = np.zeros((36, 6, 6), dtype=np.int64)
    for p, (a, b) in enumerate(PAIRS):
        for x, y in PAIRS:
            z = MUL[MUL[x, a], INV[y]]
            totals[p, y, x] = direct[a, b] * (remaining[b, :] @ K[z, :])

    if length == 4:
        # Explicit sum of the four face weights before normalizing the slice.
        other = np.zeros_like(totals)
        for links in product(INDICES, repeat=length):
            p = PAIRS.index((links[0], links[s]))
            c = 1
            for i in range(length - 1):
                c *= W[MUL[links[i + 1], INV[links[i]]]]
            for x, y in PAIRS:
                end_face = MUL[MUL[MUL[x, links[0]], INV[y]], INV[links[-1]]]
                other[p, y, x] += c * W[end_face]
        assert np.array_equal(other, totals)
    return totals / (6 * 16**length)


def endpoint(g):
    # Under the spatial tree gauge the straight transporter on each slice is I.
    return ((1 + 0.2j) * np.eye(2) - 0.5 * g + 0.35j * g.transpose(0, 2, 1)
            + 0.17 * (g @ g))


def slab_formula(vac, source, slab, period, t):
    complement = np.linalg.matrix_power(vac, period - 2 - t)
    middle = np.linalg.matrix_power(source, t)
    return np.trace(complement @ slab.conj().T @ middle @ slab) / 2


def histories(vac, weights, period):
    """Enumerate the source links of both endpoint slabs and the middle step."""
    power = np.linalg.matrix_power
    f = endpoint(AT @ B)
    # Top endpoint: reverse the time edges before evaluating the very same f.
    reflected = endpoint(A @ BT)
    w0 = np.einsum("ab,rbc,pca->rp", power(vac, period - 2), weights, weights,
                   optimize=True)
    v0 = np.einsum("pij,rij->rp", f, reflected.conj()) / 2
    w1 = np.einsum("ab,rbc,qce,pea->rqp", power(vac, period - 3),
                   weights, weights, weights, optimize=True)
    v1 = np.einsum("pij,qjk,rlk,qil->rqp", f, B, reflected.conj(), A, optimize=True) / 2
    z = np.trace(power(vac, period))
    assert abs(np.sum(w0) - z) < 3e-13
    assert abs(np.sum(w1) - z) < 3e-13
    # Verify individual histories before cancellation in the full trace.
    # The index of the adjoint slab is the inverted pair of time links.
    parts = np.array([np.kron(x, g.reshape(4, 1)) for x, g in zip(weights, f)])
    inverse = [PAIRS.index((INV[a], INV[b])) for a, b in PAIRS]
    top = parts[inverse].conj().transpose(0, 2, 1)
    by_pair = np.einsum("ab,rbc,pca->rp", power(vac, period - 2), top, parts,
                        optimize=True) / 2
    assert np.max(abs(by_pair - w0 * v0)) < 1e-14
    wrong = np.einsum("pij,rij->rp", f, f.conj()) / 2
    assert np.max(abs(by_pair - w0 * wrong)) > 1e-4
    return np.array([np.sum(w0 * v0), np.sum(w1 * v1)])


def example(length, s):
    weights = steps(length, s)
    vac = weights.sum(axis=0)
    source = sum(np.kron(x, y) for x, y in zip(weights, SPIN))
    slab = sum(np.kron(x, f.reshape(4, 1)) for x, f in zip(weights, endpoint(AT @ B)))
    for operator in (vac, source):
        assert np.max(abs(operator - operator.T)) < 2e-14
        assert min(np.linalg.eigvalsh(operator)) >= -2e-14
    assert np.max(abs(vac.sum(axis=0) - 1)) < 2e-14
    period = 8
    compare = np.array([slab_formula(vac, source, slab, period, t)
                        for t in range(period - 2)])
    assert np.max(abs(compare.imag)) < 3e-14
    assert min(compare.real) > 0
    ratios = compare[1:].real / compare[:-1].real
    assert np.min(np.diff(ratios)) >= -3e-13
    error = max(abs(histories(vac, weights, period) - compare[:2]))
    assert error < 4e-13

    # Infinite time at these fixed spatial periods. The constant vector is the vacuum.
    omega = np.ones(6) / np.sqrt(6)
    straight = np.kron(omega, np.eye(2).reshape(4)) / np.sqrt(2)
    expected = (7 / 16)**s
    assert max(abs(source @ straight - expected * straight)) < 3e-14
    # The other arc crosses the opposite cut, outside the allowed strip.
    reverse = COLOR.transpose(0, 2, 1).reshape(-1) / np.sqrt(12)
    other = (7 / 16)**(length - s)
    assert abs(np.vdot(straight, reverse)) < 3e-14
    assert max(abs(source @ reverse - other * reverse)) < 3e-14
    if 2 * s > length:
        assert other > expected
        print("Excluded winding example", (length, s), "two rates", expected, other)
    trial = slab @ omega
    rate = np.vdot(trial, source @ trial) / np.vdot(trial, trial)
    assert abs(rate.imag) < 2e-14
    assert 0 < rate.real <= expected + 2e-14
    return error


def main():
    tests = [(4, 1), (4, 2), (5, 1), (5, 2), (6, 3), (7, 4)]
    errors = [example(*case) for case in tests]
    print(len(tests), "rings and 46,656 time-link histories per one-step test,")
    print("maximum discrepancy", max(errors))


if __name__ == "__main__":
    main()
