"""Test the two entropy comparisons in pressure.tex on finite positive kernels."""

from itertools import product
from math import exp, fsum, isclose, log

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def close(a, b):
    assert isclose(float(a), float(b), abs_tol=3e-12, rel_tol=3e-12), (a, b)


def kl(p, q):
    assert p.shape == q.shape and p.min() > 0 and q.min() > 0
    close(p.sum(), 1)
    close(q.sum(), 1)
    return fsum(x * log(x / y) for x, y in zip(p.ravel(), q.ravel(), strict=True))


def identify(kernel, t, blocks):
    """Counting reference. The Haar constants cancel between entropy and log pressure."""
    ev, vec = np.linalg.eigh(kernel)
    assert ev[0] > 0 and kernel.min() > 0
    v = abs(vec[:, -1])
    close(np.linalg.norm(kernel @ v - ev[-1] * v), 0)
    k = np.linalg.matrix_power(kernel, t)
    lead = ev[-1] ** t
    law = v**2
    joint = k * np.outer(v, v) / lead
    close(np.linalg.norm(joint.sum(axis=0) - law), 0)
    a = (joint * np.log(k)).sum()
    d1 = (law * np.log(law)).sum()
    d2 = (joint * np.log(joint)).sum()
    info = kl(joint, np.outer(law, law))
    close(info, d2 - 2 * d1)
    close(log(lead), a - d2 + d1)
    z = np.trace(np.linalg.matrix_power(kernel, 2 * t))
    close((k * k).sum(), z)
    slack = kl(joint, k * k / z)
    close(info + slack, log(z) - 2 * log(lead))
    assert info >= -1e-13 and slack >= -1e-13
    # Compare the actual cylinder law to the free-end chain.
    paths = list(product(range(len(v)), repeat=blocks + 1))
    raw = np.array(
        [
            np.prod([k[i, j] for i, j in zip(path[:-1], path[1:], strict=True)])
            for path in paths
        ]
    )
    p = raw * np.array([v[path[0]] * v[path[-1]] for path in paths]) / lead**blocks
    d = (p * np.log(p)).sum()
    close(d, d1 + blocks * (d2 - d1))
    close(kl(p, raw / raw.sum()), d - blocks * a + log(raw.sum()))
    return info, slack


def observation():
    # Lumping a reversible Markov chain can make the entropy-chain inequality strict.
    kernel = np.array([[10.0, 2.0, 4.0], [2.0, 11.0, 1.0], [4.0, 1.0, 9.0]])
    assert min(np.linalg.eigvalsh(kernel)) > 0
    ev, u = np.linalg.eigh(kernel)
    v = abs(u[:, -1])
    h = np.zeros((2, 2, 2))
    for i, j, k in product(range(3), repeat=3):
        h[i // 2, j // 2, k // 2] += (
            v[i] * kernel[i, j] * kernel[j, k] * v[k] / ev[-1] ** 2
        )

    def d(p):
        return (p * np.log(p)).sum()

    p = h.sum(axis=2)
    q = p.sum(axis=1)
    chain_loss = d(h) - 2 * d(p) + d(q)
    markovized = p[:, :, None] * p[None, :, :] / q[None, :, None]
    close(chain_loss, kl(h, markovized))
    assert chain_loss > 1e-7
    return chain_loss


if __name__ == "__main__":
    samples = 0
    for n in (2, 3, 4):
        a = np.fromfunction(lambda i, j: 1 / (i + j + 1), (n, n))
        k = a.T @ a + np.diag(np.arange(1, n + 1))
        for t, m in product((2, 3, 5), (2, 4)):
            i1, s1 = identify(k, t, m)
            i2, s2 = identify(k * exp(-1.4), t, m)
            close(i1, i2)
            close(s1, s2)
            samples += 2
    print(
        f"Checked {samples} open-chain comparisons and exact entropy slacks up to rounding."
    )
    print(f"Strict entropy loss for a non-Markov observation: {observation():.8g}.")
