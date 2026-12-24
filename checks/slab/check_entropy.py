"""A finite check of the entropy comparison with non-reversible slab laws."""

from itertools import product

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def kl(p, q):
    return np.dot(p, np.log(p / q))


def check(seed):
    rng = np.random.default_rng(seed)
    # A hidden variable kept for the whole box makes the input non-Markov.
    # Each slab has a ternary wall at each end and a binary internal label.
    # Under reflection the label is flipped and the wall order is reversed.
    base = rng.uniform(0.1, 2, (2, 3, 2))
    base /= base.sum(axis=(1, 2), keepdims=True)
    mix = np.array([0.4, 0.6])
    s = mix @ base.reshape(2, -1)
    s = s.reshape(3, 2)
    states = np.array(list(product(range(3), repeat=5)))
    a = np.repeat(states, 16, axis=0)
    b = np.tile(np.array(list(product(range(2), repeat=4))), (len(states), 1))
    j = np.arange(4)
    delta = (a[:, 1:] - a[:, :-1]) % 3
    law = (base[:, delta, b].prod(axis=2).T @ mix) / 3
    forward = s[delta, b]
    reverse = s[(-delta) % 3, 1 - b]
    joined = np.where(j % 2, reverse, forward).prod(axis=1) / 3
    assert abs(law.sum() - 1) < 1e-13 and abs(joined.sum() - 1) < 1e-13
    assert kl(law, joined) > 1e-8
    local = rng.normal(size=(3, 3, 2))
    local = (local + local.transpose(1, 0, 2)[:, :, ::-1]) / 2
    surface = rng.normal(size=3)
    act = local[a[:, :-1], a[:, 1:], b].sum(axis=1) + surface[a].sum(axis=1)
    assert abs((joined - law) @ act) < 1e-12
    ref = np.exp(-act)
    ref /= ref.sum()
    uniform = np.full_like(law, 1 / len(law))
    per_slab = kl(s.flatten(), np.full(6, 1 / 6))
    assert abs(kl(joined, uniform) - 4 * per_slab) < 1e-12
    gain = kl(law, ref) - kl(joined, ref)
    assert gain > 1e-10
    assert abs(gain - (kl(law, uniform) - kl(joined, uniform))) < 1e-12
    # Conditioning on all the walls, the reference is a product in the labels.
    p = np.exp(-local)
    p /= p.sum(axis=2, keepdims=True)
    subtotal = 0.0
    for i in range(4):
        q = np.zeros((3, 3, 2))
        np.add.at(q, (a[:, i], a[:, i + 1], b[:, i]), joined)
        subtotal += kl(q.ravel(), (q.sum(axis=2, keepdims=True) * p).ravel())
    assert subtotal <= kl(joined, ref) + 1e-12

    # Reflection in the central wall gives one rank-one Gram form per wall value.
    left = ((a[:, 1] * 2 + (1 - b[:, 1])) * 3 + a[:, 0]) * 2 + (1 - b[:, 0])
    right = ((a[:, 3] * 2 + b[:, 2]) * 3 + a[:, 4]) * 2 + b[:, 3]
    gram = np.zeros((3, 36, 36))
    np.add.at(gram, (a[:, 2], left, right), joined)
    margins = gram.sum(axis=2)
    assert np.max(abs(gram - 3 * margins[:, :, None] * margins[:, None, :])) < 1e-14
    bad = np.zeros_like(gram)
    np.add.at(bad, (a[:, 2], left, right), law)
    assert np.max(abs(bad - bad.swapaxes(1, 2))) > 1e-9
    return gain


if __name__ == "__main__":
    gains = [check(i) for i in range(40)]
    print("Mirrored joins, hidden mixtures and sparse conditionals", len(gains))
    print("Entropy gains", min(gains), max(gains))
