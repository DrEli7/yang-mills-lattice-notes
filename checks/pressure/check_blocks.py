"""Finite joint laws for the block estimate and a negative control for replica symmetry."""

from itertools import product
from math import fsum, log, isclose

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def accumulate(d, key, value):
    d[key] = d.get(key, 0) + value


def increments(law, n):
    """Direct enumeration of block conditional means, with no Markov input."""
    px, py = {}, {}
    for (x, y), p in law.items():
        accumulate(px, x, p)
        accumulate(py, y, p)
    info = fsum(p * log(p / (px[x] * py[y])) for (x, y), p in law.items())
    terms = []
    for i in range(n):
        past, observed, extended, full = {}, {}, {}, {}
        for (x, y), p in law.items():
            a, b = x[:i], x[: i + 1]
            accumulate(past, a, p)
            accumulate(observed, (a, y), p)
            accumulate(extended, b, p)
            accumulate(full, (b, y), p)
        term = fsum(
            p * log(p * past[b[:-1]] / (observed[b[:-1], y] * extended[b]))
            for (b, y), p in full.items()
        )
        terms.append(term)
        proj = {}
        cond = 0
        for (a, y), p in observed.items():
            plus = a + (1,)
            # f_i = +/-1. Compare E(f_i|P_i,Y)-E(f_i|P_i) and its projection on Y.
            delta = 2 * (full[plus, y] / p - extended[plus] / past[a])
            cond += p * delta * delta
            accumulate(proj, y, p * delta)
        direct = {}
        for (x, y), p in law.items():
            residual = 2 * (x[i] - extended[x[:i] + (1,)] / past[x[:i]])
            accumulate(direct, y, p * residual)
        assert all(abs(direct[y] - proj[y]) < 1e-13 for y in py)
        final = fsum(q * q / py[y] for y, q in proj.items())
        assert final <= cond + 1e-13 and cond <= 2 * term + 1e-13
    assert isclose(fsum(terms), info, abs_tol=1e-13)
    return info


def joint(n):
    words = list(product(range(2), repeat=n))

    def weight(x, y):
        align = sum(x[i] == y[i] for i in range(n))
        adjacent = sum(x[i] == x[i - 1] for i in range(n))
        cross = sum(x[i - 1] == y[i] for i in range(n))
        return 3**align * 2**adjacent * 5**cross

    law = {(x, y): weight(x, y) for x, y in product(words, repeat=2)}
    total = sum(law.values())
    return {key: v / total for key, v in law.items()}


def replica(n):
    # Uniform latent cycle. A relative shift is detected by simultaneous reflection
    # exactly when translation by two acts nontrivially. These are abstract models.
    for displacement in range(n):
        joined = {(j, (j + displacement) % n) for j in range(n)}
        reflected = {((-x) % n, (-y) % n) for x, y in joined}
        assert (joined == reflected) == (2 * displacement % n == 0)
        for a, b in product(range(n), repeat=2):
            assert ((a, b) in reflected) == ((b - a + displacement) % n == 0)


if __name__ == "__main__":
    values = [increments(joint(n), n) for n in range(1, 7)]
    assert min(values) > 0
    for n in range(1, 13):
        replica(n)
    print(
        "Checked 21 conditional projections, 6 information chain rules and 78 replica joins."
    )
