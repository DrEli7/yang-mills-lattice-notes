"""Exact checks of the six-twist Fourier formula, finite orbits and torus ranks."""

from itertools import combinations, permutations, product
from math import prod

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


EDGES = list(combinations(range(4), 2))
CODES = range(64)


def move(x, perm):
    return sum(
        1 << EDGES.index(tuple(sorted((perm[i], perm[j]))))
        for k, (i, j) in enumerate(EDGES)
        if (x >> k) & 1
    )


def dual(x):
    return sum(1 << (5 - i) for i in range(6) if (x >> i) & 1)


def phase(x, y):
    return 1 - 2 * ((x & y).bit_count() % 2)


def basis(x):
    return min(move(x, p) for p in permutations(range(4)))


def check_fourier():
    for i, e in enumerate(EDGES):
        assert set(e).isdisjoint(EDGES[5 - i])
    assert phase(1, dual(32)) == -1 and phase(1, 32) == 1
    mat = [[phase(j, dual(k)) for k in CODES] for j in CODES]
    for j, k in product(CODES, repeat=2):
        assert sum(mat[j][i] * mat[i][k] for i in CODES) == 64 * (j == k)
    reps = [basis(i) for i in CODES]
    orbits = sorted(set(reps))
    assert orbits == [0, 1, 3, 7, 11, 12, 13, 15, 30, 31, 63]

    def row(indices):
        # Negative of the indicated sum of D rows, before division by four.
        return tuple(
            sum(
                8 * (reps[j] == r) - sum(mat[j][k] for k in CODES if reps[k] == r)
                for j in indices
            )
            for r in orbits
        )

    assert row([0, 3, 7, 13]) == (4, -8, 0, 0, 0, 0, 0, -16, -4, -8, 0)
    assert row([0, 1, 7, 15]) == (4, 0, -16, 0, 0, 0, -16, 0, -4, 0, 0)
    for c, d, e, r, s in [(7, 8, 15, 7, 1), (6, 24, 30, 3, 3), (5, 8, 13, 3, 1)]:
        assert c & d == 0 and c ^ d == e and (reps[c], reps[d]) == (r, s)
    numerators = [(1, 3, 3, 1), (1, 1, -1, -1), (1, -1, -1, 1), (1, -3, 3, -1)]
    for j in range(8):
        assert (
            tuple(
                sum(phase(j, k) for k in range(8) if reps[k] == r) for r in (0, 1, 3, 7)
            )
            == numerators[j.bit_count()]
        )
    print(
        "Checked Fourier square, complementary planes, 11 orbits, both identities and 8 characters."
    )


def independent(columns):
    pivots = {}
    for v in columns:
        while v:
            bit = v.bit_length() - 1
            if bit not in pivots:
                pivots[bit] = v
                break
            v ^= pivots[bit]
    return list(pivots.values())


def parity_sum(values):
    result = 0
    for v in values:
        result ^= v
    return result


def torus(periods):
    """Return a basis for exact two-cochains and six explicit seams."""
    sites = list(product(*(range(n) for n in periods)))
    index = {x: i for i, x in enumerate(sites)}

    def shift(x, d):
        y = list(x)
        y[d] = (y[d] + 1) % periods[d]
        return tuple(y)

    def face(x, e):
        return 1 << (6 * index[x] + EDGES.index(e))

    def sides(x, cell):
        for d in cell:
            smaller = tuple(j for j in cell if j != d)
            yield x, smaller
            yield shift(x, d), smaller

    volume = prod(periods)
    exact = [0] * (4 * volume)
    seams = [0] * 6
    cycles = [0] * 6
    boundary = []
    for x in sites:
        for i, e in enumerate(EDGES):
            bit = face(x, e)
            for y, (j,) in sides(x, e):
                exact[4 * index[y] + j] ^= bit
            if all(x[d] == 0 for d in e):
                seams[i] ^= bit
            if all(x[d] == 0 for d in range(4) if d not in e):
                cycles[i] ^= bit
        for cube in combinations(range(4), 3):
            boundary.append(parity_sum(face(y, e) for y, e in sides(x, cube)))
    basis2 = independent(exact)
    assert len(basis2) == 3 * volume - 3
    assert 4 * volume - len(basis2) == volume + 3
    assert len(basis2) + 6 == 6 * volume - len(independent(boundary))
    assert all(phase(b, v) == 1 for b in boundary for v in basis2 + seams)
    assert all(phase(c, v) == 1 for c in cycles for v in basis2)
    assert all(
        phase(c, s) == 1 - 2 * (i == j)
        for i, c in enumerate(cycles)
        for j, s in enumerate(seams)
    )
    return basis2, seams


def small_normalization(periods):
    # Degenerate cells only for an exact enumeration of both sides of duality.
    # Incidences mod two cancel even when a face and its translate coincide.
    exact, seams = torus(periods)
    span = [0]
    for v in exact:
        span.extend([u ^ v for u in span])
    size = 6 * prod(periods)
    hist = []
    for k in CODES:
        seam = parity_sum(s for j, s in enumerate(seams) if k >> j & 1)
        counts = [0] * (size + 1)
        for u in span:
            counts[(u ^ seam).bit_count()] += 1
        hist.append(counts)
    # Write e^(-2 beta)=(d-n)/(d+n), e^(-2 beta^vee)=n/d.
    # Clear the common denominator of the two normalized sums.
    for n, d in ((1, 3), (2, 5), (4, 5)):

        def totals(a, b):
            return [
                sum(c * a**j * b ** (size - j) for j, c in enumerate(h)) for h in hist
            ]

        lhs = totals(d - n, d + n)
        rhs = totals(n, d)
        for eta in CODES:
            assert 8 * lhs[eta] == 8 ** prod(periods) * sum(
                phase(eta, dual(k)) * rhs[k] for k in CODES
            )
        if periods == (2, 2, 1, 1):
            assert 8 * lhs[1] != 8 ** prod(periods) * sum(
                phase(1, k) * rhs[k] for k in CODES
            )


if __name__ == "__main__":
    check_fourier()
    for shape in [(3, 3, 3, 3), (3, 4, 4, 5)]:
        torus(shape)
    for shape in [(1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1, 1)]:
        small_normalization(shape)
    print(
        "Checked 2 full torus complexes and 576 normalized identities on 3 tiny complexes."
    )
