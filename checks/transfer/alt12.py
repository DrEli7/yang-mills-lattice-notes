"""Recompute the signed SU(2) transfer slabs through u^12.

Run with python -B alt12.py. Spatial weights use x = beta/2. The total
Euler derivative gives the slab logarithm before projection on each cut.
Consecutive covariance ratios then give the regular eigenvalue and mass.

This check shares the spatial support generator and its geometric bounds,
the free-edge condition, and moments.path_moment (including its spin
contractions and temporal Bessel coefficients). It assumes the same cut
factorization. The covariances are reconstructed from projected slabs.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
import json
from math import factorial
from pathlib import Path

import formal
from moments import path_moment
from support import cases, nbr, normal, normalize, orbit, sides


ORDER = 12
CHANNELS = ("A1", "E")
DATA = Path(__file__).resolve().parent / "data"
# The Bessel recurrence loses one order at each division by u.
PRECISION = 2 * formal.N + 2


def truncate(a, degree=PRECISION):
    return {i: v for i, v in a.items() if v and i <= degree}


def add(*series):
    out = defaultdict(Q)
    for a in series:
        for i, v in a.items():
            out[i] += v
    return truncate(out)


def scale(a, factor):
    return {i: v * factor for i, v in a.items()}


def multiply(a, b, degree=PRECISION):
    out = defaultdict(Q)
    for i, v in a.items():
        for j, w in b.items():
            if i + j <= degree:
                out[i + j] += v * w
    return truncate(out, degree)


def derivative(a):
    return {i - 1: i * v for i, v in a.items() if i}


def shift(a, steps):
    assert all(i + steps >= 0 for i in a)
    return truncate({i + steps: v for i, v in a.items()})


def reciprocal(a, degree=PRECISION):
    out = {0: Q(1) / a[0]}
    for k in range(1, degree + 1):
        value = -sum(x * out.get(k - i, 0) for i, x in a.items() if 0 < i <= k)
        if value:
            out[k] = value / a[0]
    return out


def change_of_variable():
    """Solve for W = u/beta and check the shared temporal coefficients."""
    # u W' (1 - u^2 - 3W) = W (1 - u^2 - 4W).
    # Moving the RHS to the left gives coefficient (j+4)/4 on W_j.
    g = {0: Q(1), 2: Q(-1)}
    w = {0: Q(1, 4)}
    for j in range(2, PRECISION + 1, 2):
        lhs = multiply(shift(derivative(w), 1), add(g, scale(w, -3)))
        rhs = multiply(w, add(g, scale(w, -4)))
        w[j] = (rhs.get(j, 0) - lhs.get(j, 0)) * Q(4, j + 4)

    du = add(g, scale(w, -3))
    ddu = multiply(derivative(du), du)
    beta = shift(reciprocal(w), 1)
    n = formal.N
    assert n >= ORDER + 2
    # Differentiation loses one reliable degree per derivative of beta.
    for label, series, recorded, top in (
        ("beta", beta, formal.BETA, n),
        ("du", du, formal.DU, n - 2),
        ("ddu", ddu, formal.DDU, n - 3),
    ):
        assert all(series.get(i, 0) == recorded[i] for i in range(top + 1)), label

    ratios = [{0: Q(1)}, {1: Q(1)}]
    for k in range(2, n + 1):
        term = shift(multiply(w, ratios[-1]), -1)
        ratios.append(add(ratios[-2], scale(term, -2 * k)))
    for k, series in enumerate(ratios):
        assert all(series.get(i, 0) == formal.S[k][i] for i in range(n + 1)), k

    powers = [{0: Q(1)}]
    x = scale(beta, Q(1, 2))
    for _ in range(ORDER):
        powers.append(multiply(powers[-1], x, ORDER))
    return du, powers


def spatial_weights():
    """Return (k+1) I_{k+1}(2x)/I_1(2x) by direct factorial expansion."""
    top = ORDER + 2

    def basic(k):
        return {2 * j + k: Q(1, factorial(j) * factorial(j + k + 1))
                for j in range((top - k) // 2 + 1)}

    inverse = reciprocal(basic(0), top)
    return [scale(multiply(basic(k), inverse, top), k + 1) for k in range(top + 1)]


WEIGHTS = spatial_weights()


@cache
def assignments(size, layers):
    """Allocate one face's x-degree across all time layers, with spin labels."""
    if layers == 0:
        return (((), Q(1)),) if size == 0 else ()
    out = []
    for spin, weights in enumerate(WEIGHTS[:size + 1]):
        for degree, weight in weights.items():
            if degree <= size:
                for rest, value in assignments(size - degree, layers - 1):
                    out.append((((spin, degree),) + rest, weight * value))
    return tuple(out)


@cache
def options(size, layers, exposed):
    out = []
    for terms, weight in assignments(size, layers):
        spins = tuple(k for k, _ in terms)
        if exposed and 2 * max(spins) > sum(spins):
            continue
        out.append((spins, terms[0][1], terms[-1][1], weight))
    return tuple(out)


def components(faces):
    """Connected components with all multiplicities preserved."""
    unseen = set(faces)
    result = []
    while unseen:
        stack = [unseen.pop()]
        group = set(stack)
        while stack:
            found = nbr(stack.pop()) & unseen
            unseen.difference_update(found)
            group.update(found)
            stack.extend(found)
        result.append(tuple(f for f in faces if f in group))
    return result


@cache
def exposed_edges(faces):
    counts = Counter(e for f in set(faces) for e in sides(f))
    return {f: sum(counts[e] == 1 for e in sides(f)) for f in set(faces)}


@cache
def splits(faces):
    """All connected, closed, proper submultisets for the total Euler rule."""
    counts = Counter(faces)
    out = []
    for sizes in product(*(range(m + 1) for m in counts.values())):
        size = sum(sizes)
        if size % 2 or size == 0 or size == len(faces):
            continue
        part = tuple(f for f, k in zip(counts, sizes) for _ in range(k))
        boundary = set()
        for f in part:
            boundary.symmetric_difference_update(sides(f))
        if boundary or len(components(part)) != 1:
            continue
        rest = tuple(f for f, k in zip(counts, sizes) for _ in range(counts[f] - k))
        out.append((normalize(part), normalize(rest)))
    return tuple(out)


def projected_tags(tags, same_layer):
    """Differentiate the two endpoint sources and average over directions."""
    scalar = tensor = Q(0)
    for i in range(3):
        for j in range(3):
            count = tags[i] * (tags[3 + j] - int(same_layer and i == j))
            scalar += Q(count, 3)
            tensor += Q(count * (2 if i == j else -1), 6)
    return scalar, tensor


def slab(n, table, du, powers):
    """Build D_n in both channels. The moment and log caches belong to this n."""
    def fits(q, size):
        # All retained terms will eventually need degree >= 6 on each cut.
        # A partial term can still have degree zero or four there.
        return size + sum(max(6, k) for k in q) <= ORDER + 2 + 4 * n

    def combine(left, right, size, factor):
        out = defaultdict(Q)
        for (p, a), v in left.items():
            for (r, b), w in right.items():
                q = tuple(i + j for i, j in zip(p, r))
                if fits(q, size):
                    tags = tuple(i + j for i, j in zip(a, b))
                    out[q, tags] += factor * v * w
        return out

    @cache
    def moment(faces):
        pieces = components(faces)
        if len(pieces) > 1:
            z = {((0,) * n, (0,) * 6): Q(1)}
            size = 0
            for piece in pieces:
                size += len(piece)
                z = combine(z, moment(normalize(piece)), size, 1)
            return z

        counts = Counter(faces)
        free = exposed_edges(faces)
        choices = [options(m, n + 1, free[f] > 0) for f, m in counts.items()]
        z = defaultdict(Q)
        # Enumerate both time orientations. Give the common path primitive
        # extra budget so its penalty for low cut degrees cannot clip fits().
        budget = ORDER + 2 - len(faces) + 6 * n
        for terms in product(*choices):
            stages = tuple(tuple((f, t[0][j]) for f, t in zip(counts, terms) if t[0][j])
                           for j in range(n + 1))
            paths = path_moment(stages, budget, False)
            if not paths:
                continue
            tags = [0] * 6
            weight = Q(1)
            for f, (_, first, last, value) in zip(counts, terms):
                tags[normal(f)] += first
                tags[3 + normal(f)] += last
                weight *= value
            for q, value in paths:
                if fits(q, len(faces)):
                    z[q, tuple(tags)] += weight * value
        return {key: v for key, v in z.items() if v}

    @cache
    def logarithm(faces):
        # E Z = Z E log Z, where E counts all spatial x-degrees.
        # Each submultiset occurs once, with no binomial multiplier.
        out = defaultdict(Q, moment(faces))
        for part, rest in splits(faces):
            left = logarithm(part)
            if left:
                factor = Q(-len(part), len(faces))
                for key, value in combine(left, moment(rest), len(faces), factor).items():
                    out[key] += value
        return {key: v for key, v in out.items() if v}

    # The single-face normalization contributes 4 du/dbeta at n = 0.
    result = [defaultdict(Q, scale(du, 4) if n == 0 else {}) for _ in CHANNELS]
    for size, supports in table:
        if size + 2 * n > ORDER + 2:
            continue
        for faces in supports:
            free = exposed_edges(faces)
            if n == 0 and any(free.values()):
                continue
            required = sum(k for f, k in free.items() if faces.count(f) == 2)
            if required > ORDER + 2 + 4 * n - size:
                continue
            terms = logarithm(faces)
            if not terms:
                continue
            copies = len(orbit(faces))
            for (q, tags), value in terms.items():
                # Project only after the complete logarithm. In x variables
                # 4 d_beta_a d_beta_b = d_x_a d_x_b, even on the same layer.
                if any(k < 6 for k in q):
                    continue
                factors = projected_tags(tags, n == 0)
                for j, weight in powers[size - 2].items():
                    degree = j + sum(q) - 4 * n
                    if degree <= ORDER:
                        for out, factor in zip(result, factors):
                            out[degree] += value * copies * factor * weight

    logarithm.cache_clear()
    moment.cache_clear()
    path_moment.cache_clear()
    return {ch: truncate(out, ORDER) for ch, out in zip(CHANNELS, result)}


def log_series(a):
    """Integrate a'/a at constant term one."""
    assert a[0] == 1
    h = multiply(derivative(a), reciprocal(a, ORDER), ORDER - 1)
    return {i + 1: v / (i + 1) for i, v in h.items()}


def regular_series(kernel):
    """Recover lambda/u^4 and m + 4 log u by consecutive time ratios."""
    covariance = [kernel[0]]
    for n in range(1, ORDER + 3):
        terms = [kernel[n]] if n < len(kernel) else []
        for j in range(min(n, len(kernel))):
            terms.append(multiply(kernel[j], covariance[n - 1 - j], ORDER))
        covariance.append(add(*terms))

    def ratio(prev, curr):
        lam = multiply(curr, reciprocal(prev, ORDER), ORDER)
        mass = add(log_series(prev), scale(log_series(curr), -1))
        return {"lambda": lam, "mass": mass}

    result = ratio(covariance[-2], covariance[-1])
    assert result == ratio(covariance[-3], covariance[-2]), "time ratios disagree"
    return result


def compare(label, actual, recorded):
    for i in range(ORDER + 1):
        value = actual.get(i, 0)
        expected = Q(recorded.get(str(i), "0"))
        assert value == expected, (label, i, value, expected)


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization (-O or PYTHONOPTIMIZE)")
    du, powers = change_of_variable()
    print("Checked Bessel ratios through degree", formal.N, flush=True)
    table = list(cases(ORDER, True))
    kernels = {ch: [] for ch in CHANNELS}
    recorded_order = json.loads((DATA / "n0.json").read_text(encoding="utf-8"))["order"]
    assert recorded_order >= ORDER
    for n in range(recorded_order // 2 + 1):
        data = json.loads((DATA / f"n{n}.json").read_text(encoding="utf-8"))
        assert data["n"] == n and data["order"] == recorded_order
        if 2 * n <= ORDER:
            values = slab(n, table, du, powers)
            for ch in CHANNELS:
                kernels[ch].append(values[ch])
        else:
            # Every retained cut costs at least two excess degrees.
            values = {ch: {} for ch in CHANNELS}
        for ch in CHANNELS:
            compare(f"D_{n} {ch}", values[ch], data["D"][ch])
        kind = "recomputed" if 2 * n <= ORDER else "zero by degree"
        print(f"D_{n} ({kind}) agrees through u^{ORDER} in both channels", flush=True)

    reference = json.loads((DATA / "series.json").read_text(encoding="utf-8"))
    for ch in CHANNELS:
        for name, series in regular_series(kernels[ch]).items():
            compare(f"{ch} {name}", series, reference[ch][name])
            print(f"{ch} {name} agrees through u^{ORDER}, coefficient {series[ORDER]}")


if __name__ == "__main__":
    main()
