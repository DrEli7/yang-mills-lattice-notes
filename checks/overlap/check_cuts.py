"""Local cut and convolution identities for the noncommutative group S3."""

from itertools import permutations, product

import numpy as np


if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


GROUP = tuple(permutations(range(3)))
INDICES = range(len(GROUP))
MUL = np.array([[GROUP.index(tuple(u[v[i]] for i in range(3)))
                 for v in GROUP] for u in GROUP])
INV = np.array([list(row).index(0) for row in MUL])
# The Wilson action uses the standard two-dimensional representation.
# beta = log 4. Multiply each weight by 8 and use counting measure.
W = np.array([2 ** (sum(i == p[i] for i in range(3)))
              for p in GROUP], dtype=np.int64)
K = W[MUL[:, INV]]
# This three-dimensional permutation representation is a unitary probe.
REP = np.array([np.eye(3, dtype=np.int64)[:, list(p)] for p in GROUP])
PAIRS = list(product(INDICES, repeat=2))
DEN = 448
I6 = np.eye(6, dtype=np.int64)
BACK = K @ K - 27 * K + 204 * I6


def basics():
    assert np.array_equal(K @ BACK, DEN * I6)
    assert np.array_equal(BACK @ K, DEN * I6)
    assert np.array_equal((K - 4 * I6) @ (K - 7 * I6) @ (K - 16 * I6), 0 * I6)
    assert np.max(abs(np.linalg.eigvalsh(K) - [4, 7, 7, 7, 7, 16])) < 2e-13
    for g, h in PAIRS:
        assert np.array_equal(REP[g] @ REP[h], REP[MUL[g, h]])
        assert K[g, h] == K[INV[g], INV[h]]
    assert not np.array_equal(REP[1] @ REP[2], REP[2] @ REP[1])
    # A character insertion has constant eigenvalue (16+2*7)/3.
    face = K * np.trace(REP[MUL[:, INV]], axis1=2, axis2=3)
    assert np.all(face.sum(axis=1) == 30)
    assert min(np.linalg.eigvalsh(face - 5)) > -1e-12
    print("S3 convolution inverse, group products and face order checked.")


def corner(a, b, u):
    # Local matrix trial with ordered, noncommuting factors.
    return REP[a] @ REP[b] - 2 * REP[u] @ REP[a].T + REP[b].T @ REP[u]


def layer_elimination():
    two = np.kron(K, K)
    back = np.kron(BACK, BACK)
    assert np.array_equal(two @ back, DEN**2 * np.eye(36, dtype=np.int64))
    checks = 0
    for absorb, central in product((False, True), repeat=2):
        for u in INDICES:
            weighted = np.empty((36, 36, 3, 3), dtype=np.int64)
            plain = np.empty_like(weighted)
            for i, (left, right) in enumerate(PAIRS):
                m = K[left, u] * K[right, INV[u]] * (K[left, right] if central else 1)
                for j, (a, b) in enumerate(PAIRS):
                    f = corner(MUL[left, a], MUL[b, right], u) + REP[a]
                    plain[i, j] = m * f
                    if absorb:
                        f = REP[left].T @ f @ REP[right]
                    weighted[i, j] = m * f
            # Sum over the two penultimate links X for each fixed pair Y.
            before = np.einsum("ij,ijab->jab", two, weighted)
            g_num = np.einsum("ij,jab->iab", back, before)
            after = np.einsum("ij,iab->jab", two, g_num)
            assert np.array_equal(after, DEN**2 * before)
            # Folding the upper endpoint reverses its oriented time links.
            flip = [PAIRS.index((INV[a], INV[b])) for a, b in PAIRS]
            top_weights = weighted[flip][:, flip].transpose(0, 1, 3, 2)
            before_upper = np.einsum("ij,ijab->jab", two, top_weights)
            after_upper = np.einsum("ij,iab->jab", two, g_num[flip].transpose(0, 2, 1))
            assert np.array_equal(after_upper, DEN**2 * before_upper)
            assert np.array_equal(before_upper, before[flip].transpose(0, 2, 1))
            assert not np.array_equal(before_upper, before.transpose(0, 2, 1))
            # Detect loss of the absorbed pieces of the source line.
            if absorb:
                wrong = np.einsum("ij,ijab->jab", two, plain)
                assert not np.array_equal(wrong, before)
            checks += len(PAIRS)
    print(checks, "paired link eliminations with integer numerator identities.")


def flatten(p):
    # Entry at (a,i),(b,j) equals the i,j entry of the matrix p(a,b).
    return p.transpose(0, 2, 1, 3).reshape(18, 18)


def pairing(halves, far, lower, upper, big=False):
    """Unnormalized trace sum over all four central and both far variables."""
    gram = sum(far[i, j] * np.kron(halves[i], halves[j]) for i, j in PAIRS)
    dtype = object if big else np.int64
    p = lower.reshape(-1, 18**2).astype(dtype)
    q = upper.reshape(-1, 18**2).astype(dtype)
    return p @ gram.astype(dtype) @ q.T


def walls():
    rng = np.random.default_rng(58301)
    by_color = np.kron(K, np.eye(3, dtype=np.int64))
    inv_color = np.kron(BACK, np.eye(3, dtype=np.int64))
    f = np.array([[[corner(a, b, u) for b in INDICES]
                   for a in INDICES] for u in INDICES])
    reflected = f[INV][:, INV][:, :, INV]
    runs = 0
    for far in (np.ones_like(K), K):
        for _ in range(4):
            # These half amplitudes need not be Wilson integrals.
            # Both halves must be the same, including their ordering.
            half = np.array([flatten(REP[rng.integers(6, size=(6, 6))] *
                                     rng.integers(1, 9, size=(6, 6, 1, 1)))
                             for _ in INDICES])
            bare = pairing(half, far, by_color, by_color)[0, 0]
            assert bare > 0
            odd = np.array([flatten(K[:, :, None, None] * p) for p in f])
            rev = np.array([flatten(K[:, :, None, None] * p) for p in reflected])
            # Exact relative bound via the smallest eigenvalue 4.
            values = pairing(half, far, odd, rev)
            for i, j in PAIRS:
                left = int(values[i, j]) * 4**2
                right = int(bare)**2 * int(np.sum(odd[i]**2)) * int(np.sum(rev[j]**2))
                assert left**2 <= right

            # At a shared wall, replace both interacting copies of a link.
            weights = K[:, :, None] * K[:, None, :]
            bottom, top = (np.array([flatten(p) for p in weights[:, :, :, None, None] * val])
                           for val in (f, reflected))
            c = inv_color @ bottom @ inv_color
            d = inv_color @ top @ inv_color
            assert np.array_equal(by_color @ c @ by_color, DEN**2 * bottom)
            assert np.array_equal(by_color @ d @ by_color, DEN**2 * top)
            original = pairing(half, far, bottom, top)
            changed = pairing(by_color @ half @ by_color, far, c, d, big=True)
            assert np.array_equal(changed, DEN**4 * original.astype(object))
            # A fixed weight between the two wall variables may also be included.
            assert int(np.sum(K * changed)) == DEN**4 * int(np.sum(K * original))
            runs += 1
    print(runs, "shared-wall changes and odd-cut bounds for all 36 endpoint pairs.")


if __name__ == "__main__":
    basics()
    layer_elimination()
    walls()
