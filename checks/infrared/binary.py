"""Exact binary Wilson totals by orbit sums and a time-slice calculation."""

from itertools import combinations, product
from math import prod

if not __debug__:
    raise RuntimeError("Enable assertions for this check.")


def sites(sizes):
    return list(product(*(range(n) for n in sizes)))


def step(x, i, sizes):
    return x[:i] + ((x[i] + 1) % sizes[i],) + x[i + 1:]


def shifted(number, basis):
    mask = 0
    for i, vec in enumerate(basis):
        if (number >> i) & 1:
            mask ^= vec
    return mask


def orbit_totals(dims, good):
    """Multiply each face weight by good and omit Haar division."""
    v = prod(dims)
    points = sites(dims)
    pairs = list(combinations(range(4), 2))
    tree = set()
    for x in points[1:]:
        i = next(i for i, r in enumerate(x) if r)
        parent = x[:i] + (x[i] - 1,) + x[i + 1:]
        tree.add((parent, i))
    links = {(x, i) for x in points for i in range(4)} - tree
    free = {e: k for k, e in enumerate(sorted(links))}
    assert len(free) == 3 * v + 1
    basis = [0] * len(free)
    sheets = [0] * 6
    for p, (i, j) in enumerate(pairs):
        for k, x in enumerate(points):
            flag = 1 << (p * v + k)
            if x[i] == x[j] == 0:
                sheets[p] |= flag
            for e in [(x, i), (step(x, i, dims), j),
                      (step(x, j, dims), i), (x, j)]:
                if e in free:
                    basis[free[e]] ^= flag
    counts = {}
    for u in range(1 << len(free)):
        faces = shifted(u, basis)
        counts[faces] = counts.get(faces, 0) + 1
    assert set(counts.values()) == {16}
    image = set()
    totals = []
    powers = [good ** (6 * v - j) for j in range(6 * v + 1)]
    for tag in range(64):
        seam = shifted(tag, sheets)
        masks = {m ^ seam for m in counts}
        assert image.isdisjoint(masks)
        image.update(masks)
        totals.append(2 ** (v + 3) * sum(powers[m.bit_count()] for m in masks))
    flat = good ** (6 * v) * 2 ** (v + 3)
    assert flat <= totals[0] <= sum(totals) <= (good + 1) ** (6 * v) * 2 ** (v + 3)
    assert all(0 < t <= totals[0] for t in totals)
    return totals


def square(a):
    return [[sum(u * v for u, v in zip(row, col)) for col in zip(*a)] for row in a]


def transfer(dims, good):
    """Sum all time links on a slice. Each full layer has 2**(4V_s) link choices."""
    t, *space = dims
    pts = sites(space)
    v = len(pts)
    rows = range(1 << (3 * v))
    assert t in (2, 4) and v <= 2
    shifts = [sum(1 << (3 * k + i) for k, y in enumerate(pts) if y[i] == 0)
              for i in range(3)]
    neigh = [[pts.index(step(x, i, space)) for i in range(3)] for x in pts]

    def curl_score(x, b):
        score = 1
        for k, y in enumerate(pts):
            for j, (r, s) in enumerate(combinations(range(3), 2)):
                z = (x >> (3 * k + r)) ^ (x >> (3 * k + s))
                z ^= (x >> (3 * neigh[k][r] + s)) ^ (x >> (3 * neigh[k][s] + r))
                if y[r] == y[s] == 0:
                    z ^= b >> j
                if z % 2 == 0:
                    score *= good
        return score

    def mixed_score(diff):
        z = 0
        for g in range(1 << v):
            w = 1
            for k in range(v):
                for i in range(3):
                    s = (diff >> (3 * k + i)) ^ (g >> k) ^ (g >> neigh[k][i])
                    if s % 2 == 0:
                        w *= good
            z += w
        return z

    conv = [mixed_score(d) for d in rows]
    totals = []
    neutral = 0
    for b in range(8):
        # K without the square-root split is similar to the symmetric K.
        mat = [[curl_score(x, b) * conv[x ^ y] for y in rows] for x in rows]
        power = square(mat)
        if t == 4:
            power = square(power)
        zs = []
        for e in range(8):
            change = shifted(e, shifts)
            zs.append(sum(power[x][x ^ change] for x in rows))
        sectors = [sum((-1) ** ((c & e).bit_count()) * zs[e] for e in range(8))
                   for c in range(8)]
        assert min(sectors) >= 0 and sum(sectors) == 8 * zs[0]
        assert max(zs) == zs[0] and max(sectors) == sectors[0] >= zs[0]
        neutral += sectors[0]
        totals += zs
    assert neutral == sum(totals)
    return totals


def main():
    for dims in ((2, 1, 1, 1), (4, 1, 1, 1), (2, 2, 1, 1), (2, 1, 2, 1)):
        for good in (1, 3, 17):
            z = orbit_totals(dims, good)
            assert z == transfer(dims, good)
            if dims[0] == dims[1]:
                plane = list(combinations(range(4), 2))
                rot = [1, 0, 2, 3]
                perm = [1 << plane.index(tuple(sorted((rot[i], rot[j])))) for i, j in plane]
                assert all(z[j] == z[shifted(j, perm)] for j in range(64))
            print(dims, "good weight", good, "untwisted", z[0], "normalized sum", sum(z) // 8)
    print("768 exact twist comparisons and character positivity checks passed.")


if __name__ == "__main__":
    main()
