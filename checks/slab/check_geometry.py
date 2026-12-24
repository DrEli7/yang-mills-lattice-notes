"""Check the cuts of finite boxes by using actual integer vertices."""

from itertools import combinations, product

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def check_box(d, m, radius, kind, sign):
    diagonal = kind == "diagonal"
    bond = kind == "bond"
    k = 0 if bond else 1  # parity flag used below
    rows = range(-2 * m, 2 * m + 1)
    sides = range(-radius, radius + 1)

    def encode(v):
        if diagonal:
            x, z = v[0], sign * v[1]
            return (2 * (x + z), x - z, *v[2:])
        return (2 * v[0] - int(bond), *v[1:])

    def decode(row, *y):
        if diagonal:
            a, b = row // 2, y[0]
            assert (a - b) % 2 == 0
            return ((a + b) // 2, sign * ((a - b) // 2), *y[1:])
        return ((row + int(bond)) // 2, *y)

    def mirror(v):
        n, *y = encode(v)
        return decode(-n, *y)

    vertices = set()
    for row in rows:
        if row % 2 == k:
            continue
        for y in product(sides, repeat=d - 1):
            if diagonal and (row // 2 - y[0]) % 2:
                continue
            v = decode(row, *y)
            vertices.add(v)
            assert encode(v) == (row, *y)
            assert mirror(mirror(v)) == v

    def step(v, axis):
        return (*v[:axis], v[axis] + 1, *v[axis + 1 :])

    assert {mirror(v) for v in vertices} == vertices
    edges, faces, split, half_edges = 0, 0, 0, 0
    for v in vertices:
        for i in range(d):
            w = step(v, i)
            if w not in vertices:
                continue
            edges += 1
            p, q = mirror(v), mirror(w)
            assert sum(abs(a - b) for a, b in zip(p, q)) == 1
            if encode(v)[0] * encode(w)[0] < 0:
                assert bond and p == w and q == v
                half_edges += 1
        for i, j in combinations(range(d), 2):
            face = [v, step(v, i), step(step(v, i), j), step(v, j)]
            if not all(a in vertices for a in face):
                continue
            faces += 1
            levels = [encode(a)[0] for a in face]
            if not min(levels) < 0 < max(levels):
                continue
            split += 1
            assert {mirror(a) for a in face} == set(face)
            if diagonal:
                assert sorted(levels) == [-2, 0, 0, 2]
                assert (i, j) == (0, 1)
                fixed = [a for a in face if mirror(a) == a]
                moving = [a for a in face if mirror(a) != a]
                assert abs(encode(fixed[0])[1] - encode(fixed[1])[1]) == 2
                assert mirror(moving[0]) == moving[1]
                for p, q in product(fixed, moving):
                    assert sum(abs(s - t) for s, t in zip(p, q)) == 1
            else:
                assert bond and i == 0
                assert sorted(levels) == [-1, -1, 1, 1]
                fixed = [a for a in face if mirror(a) == a]
                assert not fixed
    if kind == "site":
        assert split == half_edges == 0
    elif diagonal:
        assert split == 2 * (radius // 2) * (2 * radius + 1) ** (d - 2)
        assert half_edges == 0
    else:
        assert half_edges == (2 * radius + 1) ** (d - 1)
        assert split == (d - 1) * (2 * radius) * (2 * radius + 1) ** (d - 2)
    return edges, faces, split, half_edges


def main():
    reports = []
    for d, m, r in product((2, 3, 4), (4, 6), (2, 3, 4)):
        for kind, sgn in (("site", 1), ("bond", 1), ("diagonal", 1), ("diagonal", -1)):
            reports.append(check_box(d, m, r, kind, sgn))
    total = np.array(reports).sum(axis=0)
    print(len(reports), "boxes,", total[0], "edges,", total[1], "faces")
    print("Straddling faces", total[2], "crossing links", total[3])
    # An odd shift along n at fixed k maps a diagonal wall to the wrong parity.
    assert all(
        (n + 1 - k) % 2 for n, k in product(range(-6, 7), repeat=2) if (n - k) % 2 == 0
    )


if __name__ == "__main__":
    main()
