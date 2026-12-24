"""Three reflection inequalities on a finite S3 box by integer contraction."""

from itertools import permutations

import numpy as np


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    elements = list(permutations(range(3)))
    mul = np.array(
        [[elements.index(tuple(g[i] for i in h)) for h in elements] for g in elements]
    )
    inv = (mul == 0).argmax(axis=1)
    fixed = np.array([sum(k == j for k, j in enumerate(g)) for g in elements])
    weight = np.where(fixed == 3, 8, np.where(fixed == 1, 2, 1)).astype(np.int64)
    sign = np.where(fixed == 1, -1, 1)
    f = np.zeros(6, dtype=int)
    i = elements.index((1, 2, 0))
    f[i], f[inv[i]] = 1, -1
    conv = weight[mul[:, inv]]
    y = np.indices((6, 6, 6)).reshape(3, -1)
    row = (conv[y[0], y[1]] * conv[y[1], y[2]]).astype(object)
    # Gauge fix the horizontal spanning tree on each time row. At every
    # vertex a transverse loop remains. Its temporal interaction uses
    # transport u between the two rows.
    local = np.array([conv[:, mul[mul[u], inv[u]]] for u in range(6)])
    outer = np.einsum("uv,uij->vij", conv, local)
    signed = np.einsum("uv,u,uij->vij", conv, sign, local)

    def kernel(left, right):
        # Every entry has absolute value <= 6^3 * 8^5, safe in int64.
        return sum(
            np.kron(left[u], np.kron(local[u], right[u])) for u in range(6)
        ).astype(object)

    vacuum = kernel(outer, outer)
    single = kernel(signed, outer)
    double = kernel(signed, signed)
    right = vacuum @ row
    left = row @ vacuum
    z = left @ (row * right)
    f0, f1, f2 = f[y]
    m0 = ((row * f0**2) @ vacuum) @ (row * right)
    m1 = ((row * f1**2) @ vacuum) @ (row * right)
    m2 = left @ (row * (f0 * f2) ** 2 * right)
    a = ((row * f0) @ single) @ (row * f0 * right)
    b = ((row * f1) @ single) @ (row * f0 * right)
    c = (row @ double) @ (row * f0 * f2 * right)
    w = (row @ double) @ (row * (double @ row))
    # All moments are unnormalized, with the same partition function.
    assert all(type(x) is int and 0 < x < z for x in (m0, m1, m2, a, b, c, w))
    assert m0 * b >= a**2
    assert m1 * c >= b**2
    assert m2 * w >= c**2
    # Omitting one of the temporal signs annihilates the final observable.
    wrong = (row @ double) @ (row * (single @ row))
    assert wrong == 0 and m2 * wrong < c**2
    print(f"S3 box, absolute partition sum in tree gauge {z}")
    print(f"Three reflection bounds, Wilson loop {w / z:.10f}")


if __name__ == "__main__":
    main()
