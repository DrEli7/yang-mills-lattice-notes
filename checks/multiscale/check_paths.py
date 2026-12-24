"""Exact finite geometry checks for the displaced grids in multiscale.tex."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import log, prod, sqrt

if not __debug__:
    raise RuntimeError("Enable assertions for these checks.")


def edge(a, b):
    assert (a[0] == b[0]) != (a[1] == b[1])
    return (min(a, b), max(a, b))


def boundary(vertices):
    """Signed oriented coefficients, keeping the two halves of each pair separate."""
    answer = Counter()
    for a, b in zip(vertices, vertices[1:]):
        answer[edge(a, b)] += 1 if a < b else -1
    return answer


def fan(ell, s, displacement, sign, slope):
    n = ell // (2 * s) - 1
    cap = ell // 2 - n * s
    assert s <= cap < 2 * s
    assert sign in {-1, 1} and 0 <= displacement < s
    heights = []
    for i in range(1, n + 1):
        m = 1 + (min(i, n + 1 - i) - 1) // 8
        h = 1 + int(slope * m)
        heights.append(h)
    assert heights == heights[::-1] and heights[0] == heights[-1] == 1
    assert all(abs(a - b) <= 1 for a, b in zip(heights, heights[1:]))
    path = [(0, 0), (cap, 0)]
    for i, h in enumerate(heights):
        x = cap + 2 * i * s
        y = sign * (h * s + displacement)
        if path[-1] != (x, y):
            path.append((x, y))
        path.extend([(x + s, y), (x + 2 * s, y)])
    path.extend([(ell - cap, 0), (ell, 0)])
    assert len(set(path)) == len(path)
    assert [(ell - x, y) for x, y in reversed(path)] == path
    return path, heights


def check_fill(ell, s, displacement, sign, path, heights):
    """Verify the exact signed cell sum against fan minus baseline."""
    cap = path[1][0]
    base = [(0, 0)] + [(cap + i * s, 0) for i in range(2 * len(heights) + 1)]
    base.append((ell, 0))
    diff = boundary(path)
    diff.subtract(boundary(base))
    for i, h in enumerate(heights):
        x = cap + 2 * i * s
        v = 0
        for r in range(1, h + 1):
            w = sign * (r * s + displacement)
            ring = [(x, v), (x, w), (x + s, w), (x + 2 * s, w),
                    (x + 2 * s, v), (x + s, v), (x, v)]
            diff.subtract(boundary(ring))
            v = w
    assert not any(diff.values())


def geometry():
    paths = 0
    worst = [0.0, 0.0]
    for b, j in ((64, 0), (64, 1), (66, 2), (80, 1), (128, 0), (256, 0)):
        s, unit = b ** j, 2 ** j
        for ell in (b * s, (b + 4) * s, 2 * b * s - 2 * unit):
            m_max = 1 + ((ell // (2 * s)) // 2 - 1) // 8
            cuts = sorted({F(a, q) for q in range(1, m_max + 1) for a in range(q + 1)})
            weights = Counter()
            for start, end in zip(cuts, cuts[1:]):
                for u, sign in product(sorted({0, s - unit}), [-1, 1]):
                    path, heights = fan(ell, s, u, sign, start)
                    paths += 1
                    assert len(path) <= 4 * b
                    for (x, y), (z, w) in zip(path, path[1:]):
                        length = abs(x - z) + abs(y - w)
                        assert s <= length < 2 * s and length % unit == 0
                        if x == z:
                            assert 8 * min(x, ell - x) > s
                        assert 8 * max(abs(y), abs(w)) + s <= b * s
                    check_fill(ell, s, u, sign, path, heights)
                    if u == 0 and sign == 1:
                        for a, d in zip(path[2:-2], path[3:-2]):
                            weights[edge(a, d)] += end - start
            assert max(weights.values()) <= 1
            norm2 = sum(t * t for t in weights.values())
            worst[0] = max(worst[0], float(norm2) / log(b))
            for axis in range(2):
                rows = Counter()
                for (a, d), weight in weights.items():
                    rows[a[axis]] += weight * weight
                mixed = sum(sqrt(t) for t in rows.values())
                worst[1] = max(worst[1], mixed / sqrt(b))
    assert worst[0] < 128 and worst[1] < 32
    print(f"{paths} paths with exact cell sums. Sample ratios for (geometry): "
          f"{worst[0]:.4f}, {worst[1]:.4f}.")


def check_torus(n, offset, tilted):
    """Choose 0<=z<n in the tilted quotient with period vectors (n,+/-n)."""
    lsize = 2 * n
    depth = n if tilted else lsize

    def canonical(p):
        x, y, z, t = p
        turns, z = divmod(z, depth)
        x = x - turns * n if tilted else x
        return x % lsize, y % 4, z, t % 4

    def theta(p):
        x, y, z, t = p
        return canonical((offset - z, y, offset - x, t))

    def step(p, i):
        q = list(p)
        q[i] += 1
        return canonical(q)

    def step_halfway(p):
        x, y, z, t = p
        return canonical((x + n, y, z + n, t))

    def half(p):
        d = (p[0] + p[2] - offset) % lsize
        if d in (0, n):
            return 0
        return -1 if d > n else 1

    walls, glides, faces, through = 0, 0, 0, 0
    for p in product(range(lsize), range(4), range(depth), range(4)):
        assert canonical(p) == p
        assert theta(theta(p)) == p and half(theta(p)) == -half(p)
        if not half(p):
            if not tilted:
                assert theta(p) == (step_halfway(p) if (p[0] + p[2] - offset) % lsize else p)
            walls += 1
            glides += theta(p) != p
        for i, j in combinations(range(4), 2):
            a, b = step(p, i), step(p, j)
            c = step(a, j)
            assert c == step(b, i)
            sides = {half(v) for v in (p, a, b, c)}
            faces += 1
            if {-1, 1} <= sides:
                through += 1
                assert (i, j) == (0, 2)
                assert half(p) == -half(c) and not half(a) and not half(b)
                if tilted:
                    assert tuple(map(theta, (a, p, b))) == (a, c, b)
        for i in range(4):
            other = step(p, i)
            assert not (half(p) * half(other) < 0)
            if not half(p) and not half(other):
                assert i in (1, 3)
                if tilted:
                    assert p == theta(p) and other == theta(other)
    assert walls == 2 * depth * 4 * 4 and through == walls
    assert glides == (0 if tilted else walls // 2)
    return faces, through, glides


def verify_shear():
    # Ordinary torus. On the opposite wall the two y-links are exchanged.
    # For independent binary links at beta=0, f=U_a-U_b satisfies theta f=-f.
    products = [(a - b) * (b - a) for a, b in product([-1, 1], repeat=2)]
    assert sum(products) == -8
    # A gauge-invariant witness uses two disjoint (y,t) plaquettes
    # at (x,z)=(n,0) and (0,n). Reflection interchanges the plaquettes.
    # With group {+1,-1}, reversal of an edge has no effect on its value.
    values = Counter()
    for links in product([-1, 1], repeat=8):
        a, b = prod(links[:4]), prod(links[4:])
        values[a, b] += 1
    assert len(values) == 4 and set(values.values()) == {64}
    assert sum(w * (a - b) * (b - a) for (a, b), w in values.items()) == -2 * 256
    print("Ordinary second-wall reflection form at zero coupling: -2 "
          "for both link and gauge-invariant plaquette differences.")
    totals = Counter()
    for n, a, tilted in product((3, 6, 9, 12), (0, 1, 4), (False, True)):
        faces, through, glides = check_torus(n, a, tilted)
        totals["faces"] += faces
        totals["tilted" if tilted else "ordinary"] += through
        totals["glides"] += glides
    print(f"{totals['faces']} faces classified, {totals['tilted']} tilted crossing "
          f"arcs paired. {totals['glides']} ordinary wall vertices moved.")


def winding_seam():
    # Partition the longitudinal bonds into two halves plus one seam bond
    # exactly when the period is odd. Edges are named by their positive bases.
    for length in range(4, 320):
        r = length // 2
        pos = set(range(r))
        neg = {(-i) % length for i in range(1, r + 1)}
        seam = {r} if length % 2 else set()
        assert len(pos | neg | seam) == len(pos) + len(neg) + len(seam) == length
        if seam:
            assert (r + 1) % length == (-r) % length

    # The signed quaternion units 1,i,j,k stand for a noncommutative
    # two-dimensional unitary representation. A factor -1 is central.
    table = ((1, 2, 3, 4), (2, -1, 4, -3), (3, -4, -1, 2), (4, 3, -2, -1))

    def multiply(a, b):
        return (1 if a * b > 0 else -1) * table[abs(a)-1][abs(b)-1]

    def adjoint(a):
        return a if abs(a) == 1 else -a

    group = (-4, -3, -2, -1, 1, 2, 3, 4)
    for pos, neg, crossing in product(group, repeat=3):
        original = multiply(multiply(pos, crossing), adjoint(neg))
        changed = multiply(neg, adjoint(crossing))
        assert multiply(crossing, adjoint(crossing)) == 1
        assert multiply(pos, adjoint(changed)) == original
        assert multiply(multiply(pos, -crossing), adjoint(neg)) == -original
    print("316 winding partitions and 512 noncommutative seam changes checked.")


def check_lengths():
    for order, seed in product((1, 2, 3, 5, 16, 31), (3, 10, 97, 458)):
        u = seed
        while u < max(128, 6 * order):
            u *= 2
        period = (4 * u // (6 * order)) * (6 * order)
        assert 3 * u <= period <= 4 * u
        v = period // 3
        assert u <= v
        assert (period // 2) % order == 0
        assert period // 2 - (8 * (period // 128) + 2) >= v
    print("Dyadic side selection, slab clearance and charge divisibility checked.")


if __name__ == "__main__":
    geometry()
    verify_shear()
    check_lengths()
    winding_seam()
