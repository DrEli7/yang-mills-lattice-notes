"""Finite tests for the manuscript on adversarial Wilson boundary data.

All costs and threshold comparisons are exact. We test examples and finite
identities. The analytic arguments for the group and the limiting estimates
are outside the scope of this script.
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb


def nonnegative(a, b):
    """Return the sign test a + b sqrt(2) >= 0 for integers a, b."""
    if a >= 0:
        return b >= 0 or a * a >= 2 * b * b
    return b >= 0 and 2 * b * b >= a * a


def su8_costs():
    # Twice f(zeta**k) as a + b sqrt(2).
    costs = [(0, 0), (2, -1), (2, 0), (2, 1), (4, 0), (2, 1), (2, 0), (2, -1)]
    alpha = Q(1, 1 + 8)
    assert nonnegative(-14, 10)  # 1 - 1 / sqrt(2) < 3 / 10.
    h = Q(3, 4) * alpha / (1 - alpha)
    assert h == Q(3, 32)
    assert 1 - 2 * h > Q(9, 10)**2
    assert Q(10, 4) / (1 + Q(9, 10)) < Q(4, 3)
    assert Q(4, 3) * 2 * h == Q(1, 4)
    bound = Q(9, 2) * Q(4, 3) * h
    assert bound == Q(9, 16)
    assert nonnegative(2 * 16**2 - 9**2, -(16**2))  # 2 - sqrt(2) > bound^2.
    counts = Counter()
    lowest = []
    for edges in product(range(8), repeat=4):
        # Four times E / alpha at the centers.
        face = (4 + sum(edges)) % 8
        a, b = costs[face]
        a, b = 2 * a, 2 * b
        for edge in edges:
            u, v = costs[edge]
            a += u
            b += v
        counts[a, b] += 1
        if (a, b) == (8, -4):
            lowest.append(edges)
        else:
            assert nonnegative(a - 10, b + 5)
    assert lowest == [(1,) * 4, (7,) * 4]
    assert counts[10, -5] > 0 and sum(counts.values()) == 8**4
    print(f"SU(8) oriented face: 4096 assignments, 2 minima, {counts[10, -5]} at second cost.")


def su2_layer():
    # Horizontal links at four heights y=0,1,2,3 and the two columns
    # of three vertical links. Keep the central pair of vertical signs.
    counts = Counter()
    for links in product((-1, 1), repeat=10):
        horizontal, left, right = links[:4], links[4:7], links[7:]
        energy = 0
        for y, flux in enumerate((1, -1, 1)):
            edges = (horizontal[y], horizontal[y + 1], left[y], right[y])
            face = flux * edges[0] * edges[1] * edges[2] * edges[3]
            cost = 2 * (face < 0) + edges.count(-1)
            assert cost >= (flux < 0)
            energy += cost
        counts[left[1], right[1], energy] += 1
    assert sum(counts.values()) == 2**10
    return counts


def su2_costs():
    alpha = Q(1, 1 + 2)
    extra_min = alpha / 6
    assert 1 - 2 * alpha >= alpha
    assert alpha + 2 * extra_min == Q(4, 1 + 4 * 2) < Q(1, 2)
    assert 4 * alpha / (2 * 4 + 3 * 2) > extra_min
    layers = su2_layer()
    counts = Counter()
    for (l0, r0, e0), multiplicity0 in layers.items():
        for (l1, r1, e1), multiplicity1 in layers.items():
            for time in product((-1, 1), repeat=4):
                left_face = l0 * l1 * time[0] * time[1]
                right_face = r0 * r1 * time[2] * time[3]
                extra = time.count(-1) + (left_face < 0) + (right_face < 0)
                cost = e0 + e1 + 2 * extra  # Twice the charged cost / alpha.
                good = l0 == l1 == -r0 == -r1
                assert cost >= (2 if good else 3)
                counts[good, cost] += multiplicity0 * multiplicity1
    assert sum(counts.values()) == 2**24 and counts[True, 2] == 2
    print("SU(2) charged cell: 2^24 assignments via two exact layer histograms, 2 minima.")


def external(p, y):
    return (p // 2) * (((y + 1) // 3 if p == 2 else y) % 2)


def wall(p, size):
    """Work in additive center exponents modulo p, including the seam."""
    width = 3 if p == 2 else 1
    assert size % (2 * width) == 0
    for y in range(size):
        assert external(p, y + size) == external(p, y)
        for cut in range(0, size, width):
            assert external(p, 2 * cut - y) == external(p, y)
        assert (external(p, y) + external(p, y)) % p == 0
        frustrated = external(p, y + 1) != external(p, y)
        assert frustrated == (p == 8 or y % 3 == 1)
    edges = {}
    for x, y, t in product(range(size), repeat=3):
        if p == 2:
            vx, vy = 0, (x % 2 if y % 3 == 1 else 0)
        else:
            vx = (-1) ** (x + y)
            vy = -vx
        edges[x, y, t] = ((external(p, y) + vx) % p, vy % p, 0)

    def step(z, axis, n=1):
        result = list(z)
        result[axis] = (result[axis] + n) % size
        return tuple(result)

    for z in edges:
        for i in range(3):
            if z[i] == 0:
                period = sum(edges[step(z, i, k)][i] for k in range(size))
                assert period % p == 0
            for j in range(i + 1, 3):
                face = edges[z][i] + edges[step(z, i)][j] - edges[step(z, j)][i] - edges[z][j]
                assert face % p == 0

    for x, u, t in product(range(size), range(size // width), range(size)):
        if p == 2:
            z = (x, 3 * u + 1, t)
            signs = [(-1) ** edges[w][1] for w in
                     (z, step(z, 0), step(z, 2), step(step(z, 0), 2))]
            assert signs == [(-1) ** (x + i) for i in (0, 1, 0, 1)]
        else:
            z = (x, u, t)
            oriented = (edges[z][0] - external(p, u), edges[step(z, 0)][1],
                        external(p, u + 1) - edges[step(z, 1)][0], -edges[z][1])
            assert all((v - (-1) ** (x + u)) % p == 0 for v in oriented)


def fundamental_bounds():
    """Check the rational margins in the eigenangle and path inequalities."""
    low_pi, high_pi = Q(157, 50), Q(22, 7)
    assert high_pi**2 < 10
    epsilon = Q(1, 50)
    assert Q(1, 2) - high_pi**2 / (25 * 24) > Q(29, 60)
    assert Q(56, 25)**2 > 5
    assert (7 - 5 * (1 + Q(56, 25)) / 4) / 6 > Q(49, 100)
    x = Q(9, 10)
    assert 2 * high_pi / 7 < x
    assert x**2 / 2 - x**4 / 24 + x**6 / 720 < Q(38, 100)
    assert 7 * Q(38, 100) < 2 + Q(4, 6)
    # 2 + 4/(N-1) > 20/N after clearing denominators, N = 8 + k.
    assert all(2 * (8 + k)**2 - 18 * (8 + k) + 20 == 2 * k**2 + 14 * k + 4
               for k in (0, 1, 2))
    for slope, offset in [(Q(18, 25), Q(2, 7)), (Q(9, 25), Q(1, 14))]:
        assert 4 * Q(11, 24) * offset > slope**2
        assert 2 > high_pi * slope - offset and Q(5, 6) > slope
    for n in (6, 7, 8):
        t = 2 * low_pi * (1 - Q(1, n))
        lower = Q(9, 25) * t - Q(9, 14)
        if n < 8:
            lower += Q(29, 540 * (n - 1)) * t**2
        target = (1 + epsilon) * (Q(3, 2) if n == 6 else Q(10, n))
        assert lower > {6: Q(1535, 1000), 7: Q(155, 100), 8: Q(133, 100)}[n] > target
    # Recovery at N=6 using the chords of the other four matrices.
    assert 6 * 7 * ((1 + epsilon) / 4 - Q(49, 200)) < Q(1, 2)
    # Across two t levels, use 1 + 3/sqrt(2) < 4.
    assert 4**2 * epsilon < 1
    print("Fundamental action: angle and path margins for N=6,7 and the N>=8 bound.")


def fundamental_wall(n, size):
    """Center exponents for both minimizing patterns in the pure action."""
    assert n >= 4 and size % 6 == 0

    def ax(x, y):
        return (-1)**x * (((y + 1) // 3) % 2)

    for x, y in product(range(size), repeat=2):
        assert ax(x + size, y) == ax(x, y + size) == ax(x, y)
        for cut in range(size):
            assert ax(2 * cut - x - 1, y) == -ax(x, y)
            assert ax(2 * cut - x, y) == ax(x, y)
            if cut % 3 == 0:
                assert ax(x, 2 * cut - y) == ax(x, y)
        flux = ax(x, y) - ax(x, y + 1)
        assert flux == (-((-1)**(x + y // 3)) if y % 3 == 1 else 0)
    for phase in (0, 1):
        def vy(x, y):
            if y % 3 == 1 and (x + phase) % 2:
                return (-1)**(y // 3 + phase)
            return 0

        for x, y in product(range(size), repeat=2):
            assert (ax(x, y) + vy(x + 1, y) - ax(x, y + 1) - vy(x, y)) % n == 0
            if y % 3 == 1:
                assert (abs(vy(x, y)), abs(vy(x + 1, y))) == ((x + phase) % 2, (x + phase + 1) % 2)
        for j in range(size):
            assert sum(ax(i, j) for i in range(size)) % n == 0
            assert sum(vy(j, i) for i in range(size)) % n == 0


def fundamental_costs():
    # Twice f(z**k) = a + b sqrt(2) at N=6 or N=8.
    tables = {
        6: [(0, 0), (1, 0), (3, 0), (4, 0), (3, 0), (1, 0)],
        8: [(0, 0), (2, -1), (2, 0), (2, 1), (4, 0), (2, 1), (2, 0), (2, -1)],
    }
    for n, table in tables.items():
        base = table[1]
        for flux in (-1, 1):
            minima = set()
            for edges in product(range(n), repeat=4):
                face = (sum(edges) + flux) % n
                a, b = table[face]
                a, b = 2 * a, 2 * b
                for edge in edges:
                    u, v = table[edge]
                    a += u
                    b += v
                if (a, b) == base:
                    minima.add(edges)
                else:
                    assert nonnegative(50 * a - 51 * base[0], 50 * b - 51 * base[1])
            assert minima == {tuple(-flux % n if i == j else 0 for i in range(4)) for j in range(4)}
    for n, size in product((4, 5, 6, 7, 8, 9, 17, 32), (6, 12, 18)):
        fundamental_wall(n, size)
    print("Pure center faces at N=6,8 with both flux signs and 24 pure wall checks.")


def marking_counts():
    # Enumerate all two-dimensional markings. For a 4 by 4 torus all cuts
    # are equivalent under coordinate exchanges and translations. Use rows
    # represented as four-bit masks and a cut just before rows 0 and 2.
    bits = [x.bit_count() for x in range(16)]
    horizontal = [bits[x ^ ((x >> 1) | ((x & 1) << 3))] for x in range(16)]

    def perimeter(a, b, c, d):
        return (horizontal[a] + horizontal[b] + horizontal[c] + horizontal[d]
                + bits[a ^ b] + bits[b ^ c] + bits[c ^ d] + bits[d ^ a])

    for a, b, c, d in product(range(16), repeat=4):
        duplicated = perimeter(a, b, b, a) + perimeter(d, c, c, d)
        cut = bits[b ^ c] + bits[d ^ a]
        assert duplicated == 2 * (perimeter(a, b, c, d) - cut)
    # Exact geometric series and its first two differentiated sums at 1/2.
    x = Q(1, 2)
    assert x * (1 + x) / (1 - x)**3 + 8 * x / (1 - x)**2 + 16 / (1 - x) == 54
    print("Chessboard duplication: all 65536 binary markings on the 4 by 4 torus.")


def finite_size(ell):
    b = ell + 1
    w = [j * (b - j) for j in range(1, b)]
    r = sum(x * x for x in w)
    assert 30 * r == b * (b**2 - 1) * (b**2 + 1)
    assert 6 * sum(w) == b * (b**2 - 1)
    a = Q(5 * b * (b + 1), 6 * (b**2 + 1))
    c = Q(b**2 - 4, b**2 + 1)
    assert Q(sum(w)**2, ell * r) == a and Q(5, 6) <= a <= 1
    corr = [sum(x * y for x, y in zip(w, w[s:])) for s in range(ell)]
    assert all(x >= y for x, y in zip(corr, corr[1:]))
    assert Q(corr[1], r) == c
    c2 = Q((b - 3) * (b - 2) * (b + 5), b * (b**2 + 1))
    assert Q(corr[2], r) == c2
    delta = Q(1, ell)
    thresholds = {}
    for d in (3, 4):
        lam = c * ((1 + 2 * c) / 3)**(d - 1)
        assert 1 >= lam >= c2
        if d == 4:
            poly = 27 * b**5 * (b - 4) + 315 * b**4 + 144 * b**3 + 169 * b**2 - 148 * b + 81
            assert lam - c2 == Q(5 * (b - 2) * poly, 27 * b * (b**2 + 1)**4)
        top = (1 - c) * (1 + 2 * c)**(d - 1)
        values = []
        for j in range(d + 1):
            peak = (1 + 2 * c)**(d - j) * (1 - 2 * c)**j
            values.append(peak - lam * 3**(d - j) * (-1)**j)
        assert values[0] == values[1] == max(values) == top
        thresholds[d] = top / a**d
        counting = sum(2**j * comb(d, j) * abs((1 - delta)**j - (1 - 2 * delta))
                       for j in range(d + 1))
        if d == 3:
            assert counting == 16 * delta - 12 * delta**2 + 8 * delta**3
        else:
            assert counting == 74 * delta - 168 * delta**2 + 96 * delta**3 - 16 * delta**4
    assert thresholds[4] > thresholds[3]
    if ell in (64, 128):
        lower = Q(370 if ell == 64 else 417, 1000)
        assert (1 - 2 * lower)**3 > thresholds[3]
        print(f"ell={ell}  B3={thresholds[3]}  B4={thresholds[4]}  liminf > {lower}")


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    su2_costs()
    su8_costs()
    for p, sizes in [(2, (6, 12, 18)), (8, (4, 6, 12))]:
        for size in sizes:
            wall(p, size)
    print("Both boundary patterns: reflection symmetry, flatness and periods at three sizes each.")
    fundamental_bounds()
    fundamental_costs()
    marking_counts()
    for ell in [*range(3, 257), 512, 1024]:
        finite_size(ell)
    print("Exact finite-size coefficients for ell=3..256,512,1024.")


if __name__ == "__main__":
    main()
