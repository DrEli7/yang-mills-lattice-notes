"""Exhaustive periodic-chain sums for reversal-odd triple and edge observables.

Enumerate all rooted trajectories. Optimize over the full space of antisymmetric
edge currents and independently evaluate the spectral formula for each mark.
"""

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-12)


def currents(q):
    left, right = np.triu_indices(q, 1)
    basis = np.zeros((q, q, len(left)))
    basis[left, right] = np.eye(len(left))
    basis[right, left] = -np.eye(len(left))
    # Remove one arbitrary additive constant from the potential.
    gradients = (np.eye(q)[right] - np.eye(q)[left])[:, 1:]
    return basis, gradients


def optimize(cost, pairing):
    """Twice the maximal squared pairing at unit quadratic cost."""
    assert np.linalg.eigvalsh(cost).min() > 0
    solution = np.linalg.solve(cost, pairing)
    value = 2 * pairing @ solution
    if value > 1e-20:
        maximizer = solution / np.sqrt(solution @ cost @ solution)
        near(maximizer @ cost @ maximizer, 1)
        near(2 * (pairing @ maximizer) ** 2, value)
    return value


def response_terms(n, m, r):
    # Keeping the finite sum avoids a singular quotient at repeated eigenvalues.
    geometric = sum(r**k for k in range(n - 1))
    value = r**m * (1 + r ** (n - m - 1)) ** 2 / geometric
    # Exact per-pair remainder after subtracting Q(m) - Q(m+1).
    error = r ** (n - m - 1) * (1 + r**m) ** 2 / geometric
    difference = (1 - r) * (r**m - r ** (n - m - 1))
    near(value, difference + error)
    # For a=n-2m, AM-GM on the first a+1 terms gives S >= (a+1) r^(a/2).
    # Also (1+r^m)^2 <= 2(1+r^2) and r^(a/2-1)(1+r^2) <= 1+r^a.
    a = n - 2 * m
    assert np.all(error <= 2 * (r**m + r ** (n - m)) / (a + 1) + 2e-14)
    sharper = 2 * (1 + r**a) / min(n - 1, 3 * a - 1)
    assert np.all(r ** (a - 1) * (1 + r**m) ** 2 / geometric <= sharper + 2e-14)
    return geometric, value


def spectrum(kernel, mark, basis, n, s, rotate=False):
    values, vectors = np.linalg.eigh(kernel)
    values, vectors = values[::-1], vectors[:, ::-1]
    assert values[-1] > 0
    if rotate:
        near(values[1], values[2])
        vectors[:, 1:3] = vectors[:, 1:3] @ np.array([[0.6, -0.8], [0.8, 0.6]])
    z = (values**n).sum()
    i, j = np.triu_indices(len(values), 1)
    a, b = values[i], values[j]
    r = b / a
    m = 2 * s - 2
    geometric, terms = response_terms(n, m, r)
    edge = vectors.T @ (kernel * basis.transpose(2, 0, 1)) @ vectors
    edge = edge[:, i, j]
    triple = np.einsum("xy,yz,xyz->xz", kernel, kernel, mark)
    near(triple, -triple.T)
    triple = (vectors.T @ triple @ vectors)[i, j]
    cost = (edge * (2 * a ** (n - 2) * geometric / z)) @ edge.T
    pairing = -edge @ (triple * a ** (n - 3) * (r ** (s - 2) + r ** (n - s - 1)) / z)
    weights = a**n / z * (triple / (a * b)) ** 2
    response = np.sum(weights * terms)
    correlations = [np.sum(weights * (r**k + r ** (n - k))) for k in (m, m + 1)]
    return cost, pairing, response, correlations


def check(name, kernel, mark, n, repeated=False):
    q = len(kernel)
    assert n >= 8 and n % 2 == 0 and np.all(kernel > 0)
    near(kernel, kernel.T)
    near(mark, -mark.transpose(2, 1, 0))
    basis, gradients = currents(q)
    states = np.indices((q,) * n).reshape(n, -1)
    weights = kernel[states, np.roll(states, -1, axis=0)].prod(axis=0)
    near(weights.sum(), np.trace(np.linalg.matrix_power(kernel, n)))
    weights /= weights.sum()

    def w(k):
        return mark[states[k - 1], states[k], states[(k + 1) % n]]

    j0 = basis[states[0], states[1]]
    weighted = weights[:, None] * j0
    raw = weighted.T @ j0
    total = j0.copy()
    cost = np.zeros_like(raw)
    for k in range(1, n):
        jk = basis[states[k], states[(k + 1) % n]]
        total += jk
        cost -= weighted.T @ jk
    zero_mode = total.T @ (weights[:, None] * total) / n
    near(cost, raw - zero_mode)
    near(cost, cost.T)
    near(total @ gradients, 0)
    grad_cost = gradients.T @ cost @ gradients
    near(grad_cost, gradients.T @ raw @ gradients)
    near(weights @ w(0), 0)
    near(weights @ j0, 0)

    for m in range(2, n // 2, 2):
        assert 2 * m + 1 < n
        s = (m + 2) // 2
        pairing = weighted.T @ w(s)
        qm, next_q = [-np.sum(weights * w(0) * w(k)) for k in (m, m + 1)]
        value = optimize(cost, pairing)
        restricted = optimize(grad_cost, gradients.T @ pairing)
        uncorrected = optimize(raw, pairing)
        assert max(restricted, uncorrected) <= value + 2e-12
        for rotate in [False, True] if repeated else [False]:
            d, c, estimate, correlations = spectrum(kernel, mark, basis, n, s, rotate)
            near(cost, d)
            near(pairing, c)
            near(value, estimate)
            near([qm, next_q], correlations)
        lower = qm - next_q
        upper = lower + 2 * qm / min(n - 1, 3 * (n - 2 * m) - 1)
        assert qm > 0 and next_q > 0 and lower >= -2e-12
        assert lower - 2e-12 <= value <= upper + 2e-12
        assert value <= lower + 2 * qm / (n - 2 * m + 1) + 2e-12
        if q == 2:
            near(value, restricted)
            near(value, uncorrected)
        if repeated:
            # A pure circulation is supported on the repeated-eigenvalue pair.
            near(qm, next_q)
            near(value, 2 * qm / (n - 1))
            near(restricted, 0)
            assert value > uncorrected + 1e-4
        print(
            f"{name}, n={n}, paths={len(weights)}, m={m}, "
            f"bounds=[{lower:.7g}, {upper:.7g}], I={value:.7g}, "
            f"gradients={restricted:.7g}, ignoring zero mode={uncorrected:.7g}"
        )


def main():
    rng = np.random.default_rng(20482)
    for name, kernel, n in (
        ("binary", np.array([[1.0, 0.35], [0.35, 1.3]]), 14),
        (
            "three states",
            np.array([[1.4, 0.25, 0.38], [0.25, 1.05, 0.11], [0.38, 0.11, 0.87]]),
            10,
        ),
    ):
        a = rng.normal(size=(len(kernel),) * 3)
        check(name, kernel, a - a.transpose(2, 1, 0), n)
    kernel = 0.7 * np.eye(3) + 0.1 * np.ones((3, 3))
    x, y, z = np.indices((3, 3, 3))
    circulation = ((z - x) % 3 == 1).astype(float) - ((x - z) % 3 == 1)
    check("double eigenvalue", kernel, circulation * (1 + (x == y) + (y == z)), 8, True)
    ratios = np.r_[np.linspace(0.01, 1, 100), 1 - 10.0 ** (-np.arange(3, 16))]
    for n in (8, 10, 14, 32, 64):
        for m in range(2, n // 2, 2):
            response_terms(n, m, ratios)
    print("Finite state checks only. No infinite-volume estimate follows.")


if __name__ == "__main__":
    main()
