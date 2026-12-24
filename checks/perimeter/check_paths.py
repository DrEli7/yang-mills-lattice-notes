"""Integer edge tests for the dyadic decomposition and the four trimmed sides."""

from collections import Counter, defaultdict
from itertools import product
from random import Random


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def move(v, j, amount):
    return v[:j] + (v[j] + amount,) + v[j+1:]


def axis(v, w):
    return next(j for j, (a, b) in enumerate(zip(v, w)) if a != b)


def unit_edges(v, w):
    """Ordered coordinate path, expanded to positive unit edges with signs."""
    for j in range(len(v)):
        sign = 1 if v[j] < w[j] else -1
        while v[j] != w[j]:
            b = move(v, j, sign)
            yield (v, b) if sign == 1 else (b, v), sign
            v = b


def add(current, v, w, weight, unsigned=False):
    for e, sign in unit_edges(v, w):
        current[e] += weight if unsigned else weight * sign


def expanded(current):
    fine = Counter()
    for (v, w), weight in current.items():
        add(fine, v, w, weight)
    return fine


def divergence(current):
    out = Counter()
    for (v, w), weight in current.items():
        out[v] += weight
        out[w] -= weight
    return out


def norm1(current):
    return sum(abs(x) for x in current.values())


def check_equal(left, right, message):
    residual = left.copy()
    residual.subtract(right)
    check(norm1(residual) == 0, f"{message}, L1 residual {norm1(residual)}")


def grid_step(grid, j, parity, sign):
    # offset modulo spacing, spacing, position of a node in its block
    offset, spacing, position = grid
    a = spacing[j]

    def project(v):
        check((v[j] - offset[j]) % a == 0, "input off grid")
        keep = ((v[j] - offset[j]) // a) % 2 == parity
        return v if keep else move(v, j, a*sign)

    new_grid = (move(offset, j, a*parity), move(spacing, j, a),
                move(position, j, a*(sign > 0)))
    return project, new_grid


def representative(grid, v):
    offset, spacing, position = grid
    return tuple(o + a*((x - o + p)//a)
                 for x, o, a, p in zip(v, offset, spacing, position))


def push(current, project):
    out = Counter()
    for (v, w), weight in current.items():
        tail, head = project(v), project(w)
        if tail != head:
            out[tail, head] += weight
    return out


def rectangle(total, e, j, a, weight):
    v, w = e
    up_v, up_w = move(v, j, a), move(w, j, a)
    add(total, v, w, weight)
    add(total, w, up_w, weight)
    add(total, up_w, up_v, weight)
    add(total, up_v, v, weight)


def projection_identity(current, grid, j):
    # Multiply the identity by four, keeping all signed coefficients integral.
    a = grid[1][j]
    left = Counter({key: 4*v for key, v in expanded(current).items()})
    endpoints = Counter()
    for parity, sign in product([0, 1], [-1, 1]):
        project, _ = grid_step(grid, j, parity, sign)
        left.subtract(expanded(push(current, project)))
        for v, d in divergence(current).items():
            add(endpoints, v, project(v), d)
    candidates = {e for e in current if axis(*e) != j}
    candidates |= {(move(v, j, -a), move(w, j, -a)) for v, w in candidates}
    faces = Counter()
    for v, w in candidates:
        above = move(v, j, a), move(w, j, a)
        rectangle(faces, (v, w), j, a, current[v, w] - current[above])
    left.subtract(endpoints)
    check_equal(left, faces, "averaged projection")
    check(norm1(faces) > 0, "reversing the rectangle sign was invisible")


ZERO = (0, 0, 0)
START = (ZERO, (1, 1, 1), ZERO)


def projection_samples(rng):
    for level, j in product(range(4), range(3)):
        a = 2**level
        spacing = tuple(a * (2 if i < j else 1) for i in range(3))
        offset = tuple(rng.randrange(w) for w in spacing)
        current = Counter()
        for _ in range(46):
            v = tuple(o + w*rng.randint(-2, 2) for o, w in zip(offset, spacing))
            k = rng.randrange(3)
            current[v, move(v, k, spacing[k])] += rng.randint(-4, 5)
        projection_identity(current, (offset, spacing, ZERO), j)
    print("12 projections, including anisotropic grids, exact unit-edge residual 0")


def direct_faces(initial, grid):
    """Sum over fine block faces, with no reference to the past projections."""
    offset, spacing, position = grid
    out = Counter()
    for (v, w), weight in initial.items():
        j = axis(v, w)
        if (w[j] - offset[j] + position[j]) % spacing[j] == 0:
            tail = representative(grid, v)
            out[tail, move(tail, j, spacing[j])] += weight
    return out


def hierarchy_samples(rng):
    initial = Counter()
    for _ in range(80):
        v = tuple(rng.randint(-4, 4) for _ in range(3))
        initial[v, move(v, rng.randrange(3), 1)] += rng.randint(-3, 3)
    b = Counter({ZERO: 1})
    b.subtract(divergence(initial))
    check(sum(b.values()) == 1 and min(b.values()) < 0, "signed endpoint masses")
    for _ in range(18):
        grid, current = START, initial
        for step in range(9):
            project, grid = grid_step(grid, step % 3, rng.randrange(2), rng.choice([-1, 1]))
            current = push(current, project)
            check_equal(current, direct_faces(initial, grid), "block flux")
        residual = current.copy()
        root = representative(grid, ZERO)
        spacing = grid[1][0]
        check(grid[1] == (spacing,)*3, "last grid is not cubic")
        for z, value in b.items():
            end = representative(grid, z)
            delta = tuple((w-v)//spacing for v, w in zip(root, end))
            for (v, w), sign in unit_edges(ZERO, delta):
                a = tuple(t + spacing*i for t, i in zip(root, v))
                b1 = tuple(t + spacing*i for t, i in zip(root, w))
                residual[a, b1] -= sign*value
        check(norm1(divergence(residual)) == 0, "coarse endpoint cancellation")
        # Close the circulation both before and after expanding coarse edges.
        fine = expanded(residual)
        for source in (residual, fine):
            # A root away from the original support exposes changes of order
            # in the return path even when several corners lie on one axis.
            anchor = tuple(t + 3*spacing for t in root) if source is residual else root
            loops, wrong_return = Counter(), Counter()
            for (v, w), weight in source.items():
                add(loops, anchor, v, weight)
                add(loops, v, w, weight)
                # Reverse the same ordered root path. A newly ordered path
                # from the head to the root can leave a spurious circulation.
                add(loops, anchor, w, -weight)
                add(wrong_return, anchor, w, weight)
                add(wrong_return, w, anchor, weight)
            check_equal(loops, fine, "zero-divergence loop cancellation")
            check(norm1(wrong_return) > 0, "changed return paths were invisible")
    print("162 successive block-face comparisons and 36 residual loop closures, exact")


def exhaustive_connectors():
    # Two complete scales. Enumerate rather than sample all parity/sign bits.
    steps = 6
    total = 4**steps
    z = (3, -2, 4)
    signed, visits = Counter(), Counter()
    from_origin = [Counter() for _ in range(steps)]
    from_target = [Counter() for _ in range(steps)]
    conditional_offsets = defaultdict(Counter)
    for choices in product(range(4), repeat=steps):
        grid = START
        v, w = ZERO, z
        for k, c in enumerate(choices):
            project, grid = grid_step(grid, k % 3, c % 2, 1 if c >= 2 else -1)
            nv, nw = project(v), project(w)
            add(from_origin[k], v, nv, 1, unsigned=True)
            translated = tuple(i-j for i, j in zip(w, z))
            translated_next = tuple(i-j for i, j in zip(nw, z))
            add(from_target[k], translated, translated_next, 1, unsigned=True)
            for a, b in [(v, nv), (nw, w)]:
                add(signed, a, b, 1)
                add(visits, a, b, 1, unsigned=True)
            v, w = nv, nw
        check(v == representative(grid, ZERO) and w == representative(grid, z),
              "representative inside block")
        conditional_offsets[grid[2]][grid[0]] += 1
        add(signed, v, w, 1)
        add(visits, v, w, 1, unsigned=True)
    check(len(conditional_offsets) == 2**steps, "position bit count")
    for offsets in conditional_offsets.values():
        check(len(offsets) == 2**steps and set(offsets.values()) == {1},
              "uniform offsets conditional on signs")
        for j in range(3):
            hits = sum(all(offset[i] == 0 for i in range(3) if i != j)
                       for offset in offsets)
            check(hits * 4**2 == len(offsets), "grid inclusion probability")
    check_equal(divergence(signed), Counter({ZERO: total, z: -total}), "path divergence")
    for k, (kernel, shifted) in enumerate(zip(from_origin, from_target)):
        check_equal(kernel, shifted, "translation invariance of ascent")
        scale = 2**(k//3)
        # A signed distribution of mass one, with atom sizes at most 3/r^3.
        # Clear the denominator total*r^3 before testing the convolution.
        for r in (4, 8):
            load = Counter()
            for point in product(range(r), repeat=3):
                b = 1 + 2*(-1)**sum(point)
                for (vertex, _), value in kernel.items():
                    base = tuple(x+y for x, y in zip(point, vertex))
                    load[base] += abs(b)*value
            check(max(load.values()) <= 3*scale*total, "destination sup bound")
            check(sum(load.values()) <= 3*scale*total*r**3, "destination sum bound")
            check(sum(v*v for v in load.values()) <= 9*(scale*total)**2*r**3,
                  "destination squared norm bound")
    print("6 translation kernels and 12 destination averages, exact")
    check(all(abs(signed[e]) <= value for e, value in visits.items()), "absolute load")
    energy = sum(v*v for v in signed.values()) / total**2
    load = sum(v*v for v in visits.values()) / total**2
    check(0 < energy < load, "cancellation did not change the squared norm")
    print(f"{total} connector choices, signed energy {energy:.8g}, "
          f"squared mean unsigned load {load:.8g}")


def corner_geometry(s, n, rho, trim):
    # Translate across the seam on purpose. The lifted box is still injective.
    periods = (s+18+4*rho, n+21+4*rho, n+24+4*rho, n+31+4*rho)
    start = tuple(nj - k for nj, k in zip(periods, (5, 4, 1, 2)))

    def project(v):
        return tuple(x % p for x, p in zip(v, periods))

    owners = {}
    steps = 0
    conflicts = 0
    radius = rho // 3
    for j, side, opposite in [(0, s, n), (1, n, s)]:
        for far in (0, opposite):
            for d in range(trim, side-trim):
                center = move(move(start, j, d), 1-j, far)
                steps += 1
                for displacement in product(range(-radius, radius+1), repeat=3):
                    v = center
                    for k, value in zip([k for k in range(4) if k != j], displacement):
                        v = move(v, k, value)
                    for k in range(4):
                        if k == j:
                            continue
                        for base in (v, move(v, k, -1)):
                            key = (project(base), min(j, k), max(j, k))
                            conflicts += owners.setdefault(key, steps) != steps
    check(steps == 2*(n+s)-8*trim, "trimmed step count")
    return conflicts


if __name__ == "__main__":
    random_source = Random(20261224)
    projection_samples(random_source)
    hierarchy_samples(random_source)
    exhaustive_connectors()
    for s, n, rho in [(22, 28, 3), (43, 60, 6)]:
        check(corner_geometry(s, n, rho, 3*rho) == 0, "plaquette joins two trimmed sets")
        bad = corner_geometry(s, n, rho, 0)
        check(bad > 0, "untrimmed corner control failed")
        print(f"{s} x {n} through the seam, no mixed trimmed faces, "
              f"untrimmed mixed incidences {bad}")
