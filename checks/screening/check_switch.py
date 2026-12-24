"""Finite S3 checks for changing the source of a one-step slab."""

from itertools import permutations

import numpy as np
from numpy.linalg import matrix_power as power


def close(x, y):
    np.testing.assert_allclose(x, y, atol=5e-13, rtol=5e-12)


def permutation_data():
    elements = list(permutations(range(3)))
    mul = np.array(
        [[elements.index(tuple(g[i] for i in h)) for h in elements] for g in elements]
    )
    inv = (mul == 0).argmax(axis=1)
    fixed = np.array([sum(k == j for k, j in enumerate(g)) for g in elements])
    weight = np.where(fixed == 3, 1.0, np.where(fixed == 1, 0.25, 0.125))
    sign = np.where(fixed == 1, -1, 1)
    oriented = np.zeros(6)
    i = elements.index((1, 2, 0))
    oriented[i], oriented[inv[i]] = 1.0, -1.0
    # A_g f(x) = f(g^{-1} x g).
    conjugations = np.array([np.eye(6)[mul[mul[inv[g]], g]] for g in range(6)])
    for s, a in zip(sign, conjugations):
        close(a @ oriented, s * oriented)
    return mul, inv, weight, sign, oriented, conjugations


def source_switch(projector, sign, actions, rng):
    """Map a Fourier block with sign color to scalar functions of one link."""
    seed = rng.normal(size=(6, 6))
    equivariant = sum(s * a @ seed @ a.T for s, a in zip(sign, actions)) / 6
    u, values, vh = np.linalg.svd(equivariant @ projector)
    kept = values > 1e-10
    switch = u[:, kept] @ vh[kept]
    close(switch.T @ switch, projector)
    for s, a in zip(sign, actions):
        close(a @ switch, s * switch @ a)
    return switch


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    rng = np.random.default_rng(2321)
    mul, inv, weight, sign, oriented, actions = permutation_data()
    conv = weight[mul[:, inv]] / 6
    trivial = np.ones((6, 6)) / 6
    alternating = np.outer(sign, sign) / 6
    standard = np.eye(6) - trivial - alternating
    labels = (trivial, alternating, standard)
    values = np.array([16.0, 4.0, 7.0]) / 48
    close(conv, sum(a * p for a, p in zip(values, labels)))

    # Two spatial loops and one commutator plaquette on each time slice.
    # The patch contains only loop x. The complement contains loop y.
    x, y = np.indices((6, 6)).reshape(2, -1)
    plaquette = mul[mul[mul[x, y], inv[x]], inv[y]]
    m = weight[plaquette] ** 0.5
    transfer = m[:, None] * np.kron(conv, conv) * m[None, :]
    gauge = np.array([np.kron(a, a) for a in actions])
    scalar = gauge.mean(axis=0)
    colored = np.einsum("g,gij->ij", sign, gauge) / 6
    vacuum = transfer @ scalar
    charged = transfer @ colored
    close(vacuum, vacuum.T)
    close(charged, charged.T)
    length = 7
    z = np.trace(power(vacuum, length))
    f = oriented[x] + 0.5 * oriented[y] + oriented[mul[x, y]] / 3
    initial = np.diag(f) @ scalar
    close(colored @ initial, initial)
    slab = charged @ initial
    close(slab, transfer @ initial)

    # The one-step bound with both loops in S in orthonormal counting coordinates.
    residual = np.outer(m, m) * power(vacuum, length - 1) / z
    ones = np.ones(36)
    vector = residual @ ones
    rank_one = np.outer(vector, vector) / (ones @ vector)
    assert np.linalg.eigvalsh(residual - rank_one).min() > -1e-11
    both = np.kron(conv, conv)
    raw_one = f @ (residual * both) @ f
    lower = ((f * vector) @ f) ** 2 / ((ones @ vector) * (f @ np.linalg.solve(both, f)))
    close(
        raw_one, np.trace(power(vacuum, length - 1) @ initial.T @ charged @ initial) / z
    )
    assert 0 < lower <= raw_one + 1e-12

    def moment(steps, matrix, kernel):
        back = power(vacuum, length - 2 - steps)
        return np.trace(back @ matrix.T @ kernel @ matrix) / z

    direct_zero = moment(0, slab, np.eye(36))
    direct_one = moment(1, slab, charged)
    summed_zero, summed_one = 0.0, 0.0
    weighted = m[:, None] * slab
    for p, eigenvalue in zip(labels, values):
        block = np.kron(p, np.eye(6))
        t = moment(0, weighted, block)
        s = moment(1, weighted, np.kron(p, conv))
        assert min(t, s) > 0
        summed_zero += t
        summed_one += eigenvalue * s
        switch = source_switch(p, sign, actions, rng)
        new = (np.kron(switch, np.eye(6)) @ weighted) / m[:, None]
        close(scalar @ new, new)

        # Compute the modified slab independently by the local ratio formula.
        def local(exponent):
            insertion = np.zeros_like(transfer)
            for u in range(6):
                replaced = 6 * u + y
                entry = switch[x, u] * (m[replaced] / m) ** exponent
                ratio = conv[u, x][None, :] / conv[x[:, None], x[None, :]]
                insertion += entry[:, None] * ratio * f[None, :]
            return (insertion * transfer) @ scalar

        close(local(2), new)
        assert np.linalg.norm(local(1) - new) > 1e-5
        r0 = moment(0, new, np.eye(36))
        r1 = moment(1, new, vacuum)
        assert r0 <= 16 * t + 1e-12
        assert r1 >= min(values) * s - 1e-12

        # Give every coefficient its own color. The constant-link state is
        # normalized in counting coordinates and has eigenvalue values[0].
        auxiliary_one = 0.0
        for row in p:
            constant_map = np.outer(np.ones(6) / np.sqrt(6), row)
            aux = (np.kron(constant_map, np.eye(6)) @ weighted) / m[:, None]
            auxiliary_one += moment(1, aux, transfer)
        close(auxiliary_one, values[0] * s)
    close(summed_one, direct_one)
    assert 0 < summed_zero <= direct_zero + 1e-12
    print(f"S3 one-step lower bound {lower:.9f}, actual {raw_one:.9f}")
    print(f"Three source changes, combined one-step correlation {summed_one:.9f}")


if __name__ == "__main__":
    main()
