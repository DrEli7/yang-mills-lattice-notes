"""Finite integer checks for the grids, markings and end strips in onewall.tex."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
from math import isqrt


def stage_checks():
    for power in range(4, 65):
        u = 1 << power
        b, q = u**16, u**12
        last = b // (128 * u)
        assert b % (2 * q) == 0 and b // (2 * q) % 2 == 0
        stages = []
        for h in range(last.bit_length()):
            m = 1 << h
            shift = min(power // 2, (last.bit_length() - 1 - h) // 2)
            inverse = u >> shift
            width = m * inverse
            assert isqrt(u) <= inverse <= u
            assert width >= 4 and width % 2 == 0
            stages.append((m, inverse, width))
        assert stages[-1][0] == last
        assert sum(d for m, inv, d in stages) < b // 64
        assert (2 * last + 3) * u <= b
        assert sum(inv for m, inv, d in stages) <= 64 * u
        # Sum sqrt(m e_m) / sqrt(m_* rho) by rounding upwards.
        scale = 1 << 32
        upper = sum(
            isqrt((m * u * scale**2) // (last * inv)) + 1 for m, inv, d in stages
        )
        assert upper < 8 * scale
        assert sum(isqrt(d) + 1 for m, inv, d in stages) <= isqrt(b)
    # Exponent margins at the largest a.
    assert 2 + 2 + 3 * 12 < 100
    assert 12 + 2 * 16 < 45
    assert 12 + 3 * 16 < 70
    assert 1000 + 2 < 1024
    assert 3 * 134 + 120 + 2 * 130 + 200 < 1000
    assert 3 * 134 + 120 + 450 < 1000
    assert 16 * 16 < 450


def end_strip_checks():
    # An artificial nonnegative child profile on a reduced grid.
    # The transverse folding preserves the longitudinal strip exactly.
    s, q, columns, width = 16, 4, 16, 2
    period = columns * s // q
    profile = Counter(
        {
            (x, y): 1 + (3 * x + 7 * y) % 5
            for x in range(s + 1)
            for y in range(width + 1)
        }
    )

    def on_strip(x):
        return min(x % s, (-x) % s) <= width

    def contribution(transverse, restrict):
        result = Counter()
        for i, h, displacement in product(
            range(columns), (1, 2, 3), range(0, 2 * s, s // q)
        ):
            for (x, y), coefficient in profile.items():
                if restrict and min(x, s - x) > width:
                    continue
                if transverse:
                    X = i * s + (1 if i % 2 else -1) * y
                    Y = 2 * h * s + x + displacement
                else:
                    X = i * s + x
                    Y = 2 * h * s + y + displacement
                result[X, Y % period] += coefficient * (i + h)
        return result

    full = contribution(False, False)
    ends = contribution(False, True)
    other = contribution(True, False)
    assert ends == Counter({key: v for key, v in full.items() if on_strip(key[0])})
    assert len(ends) < len(full)
    assert all(on_strip(x) for x, y in other)
    cross = sum(v * full[k] for k, v in other.items())
    assert cross == sum(v * ends[k] for k, v in other.items()) > 0
    assert cross**2 <= sum(v**2 for v in ends.values()) * sum(
        v**2 for v in other.values()
    )
    profile[0, width + 1] = 1
    assert any(not on_strip(x) for x, y in contribution(True, False))


@dataclass(frozen=True)
class Edge:
    start: tuple
    stop: tuple
    side: tuple
    mark: tuple | None

    def reverse(self):
        return replace(self, start=self.stop, stop=self.start)

    def reflect(self, wall):
        def reflected(point):
            return 2 * wall - point[0], point[1]

        return Edge(
            reflected(self.start),
            reflected(self.stop),
            (-self.side[0], self.side[1]),
            None if self.mark is None else reflected(self.mark),
        )

    def fixed(self):
        # Only a vertical edge ever changes transverse side.
        return replace(self, side=(1, 0)) if self.side[0] else self


def pair(start, stop, side, marked=False):
    middle = tuple((a + b) // 2 for a, b in zip(start, stop, strict=True))
    assert all(2 * c == a + b for a, b, c in zip(start, stop, middle, strict=True))
    return (
        Edge(start, middle, side, start if marked else None),
        Edge(middle, stop, side, stop if marked else None),
    )


def reduced(word):
    stack = []
    for edge in word:
        if stack and stack[-1] == edge.reverse():
            stack.pop()
        else:
            stack.append(edge)
    return stack


def reverse(word):
    return [edge.reverse() for edge in reversed(word)]


def check_cell(bottom, top, left, right, s):
    wall = bottom[0].stop[0]
    for row in (bottom, top):
        assert row[1] == row[0].reflect(wall).reverse()
        if row[1].mark is not None:
            # Marking both children at their starting points is incorrect.
            assert replace(row[1], mark=row[1].start) != row[0].reflect(wall).reverse()
    for a, b in zip(left, right, strict=True):
        sign = 1 if a.start[0] < wall else -1
        a_in = replace(a, side=(sign, 0))
        b_in = replace(b, side=(-sign, 0))
        assert a_in.reflect(wall) == b_in
        assert abs(a.start[0] - wall) >= s
        assert a_in.reflect(a.start[0]) == replace(a_in, side=(-sign, 0))


def marked_grid(length, s, eta, slope, swap, sign_x, sign_y):
    n = length // (2 * s)
    r, odd = divmod(length - 2 * n * s, 2)
    special = (n - 1) // 2
    bounds = [2 * i * s + 2 * r * (i > special) for i in range(n + 1)]
    assert bounds[-1] + odd == length
    heights = [1 + slope * min(i, n - 1 - i) // n for i in range(n)]
    assert heights[0] == heights[-1] == 1
    assert all(abs(i - j) <= 1 for i, j in zip(heights, heights[1:]))

    def mapped(x, y):
        return (sign_x * y, sign_y * x) if swap else (sign_x * x, sign_y * y)

    def node(i, h):
        return mapped(bounds[i], 2 * h * s + 2 * eta * (h > 0))

    def along(i, h):
        return pair(node(i, h), node(i + 1, h), mapped(0, 1), i == special)

    def rise(i, h):
        return pair(node(i, h), node(i, h + 1), mapped(1 if i < n else -1, 0))

    def column(i, h):
        return [e.fixed() for j in range(h) for e in rise(i, j)]

    normal = []
    baseline = []
    previous = 0
    for i, h in enumerate(heights):
        for j in range(h):
            a, b = along(i, j), along(i, j + 1)
            c, d = rise(i, j), rise(i + 1, j)
            if swap:
                check_cell(c, d, a, b, s)
            else:
                check_cell(a, b, c, d, s)
        # Insert the row change, then substitute the three sides through
        # the baseline for the elevated longitudinal pair.
        if previous < h:
            normal.extend(e.fixed() for e in rise(i, previous))
        elif previous > h:
            normal.extend(reverse([e.fixed() for e in rise(i, h)]))
        normal.extend(reverse(column(i, h)))
        row = [e.fixed() for e in along(i, 0)]
        baseline.extend(row)
        normal.extend(row)
        normal.extend(column(i + 1, h))
        previous = h
    normal.extend(reverse(column(n, previous)))
    if odd:
        extra = Edge(node(n, 0), mapped(length, 0), mapped(0, 1), None)
        normal.append(extra)
        baseline.append(extra)
    assert normal[0].start == (0, 0) and normal[-1].stop == mapped(length, 0)
    assert all(a.stop == b.start for a, b in zip(normal, normal[1:]))
    assert reduced(normal) == baseline
    return baseline


def slope_checks():
    for n in (1, 2, 3, 63, 64, 127, 128, 193, 512, 1025, 2048):
        choices = n // 64 + 1
        for i in range(n):
            d = min(i, n - 1 - i)
            rows = Counter(1 + a * d // n for a in range(choices))
            assert max(rows.values()) * (1 + d) <= 128 * choices
            if i == (n - 1) // 2:
                assert n * sum(v**2 for v in rows.values()) <= 256 * choices**2


def marked_intervals():
    # Reduced base and meshes. Within one parent, the two exceptional
    # children never change longitudinal location with the row.
    base, levels = 32, 7
    for initial in (base**levels, 2 * base**levels - 1, base**levels + 777777):
        occupied = [(0, initial)]
        for j in range(levels, 0, -1):
            s = base ** (j - 1)
            mesh = s // 8 if s > 1 else 1
            next_level = []
            for start, stop in occupied:
                direction = 1 if stop > start else -1
                length = abs(stop - start)
                n = length // (2 * s)
                r, odd = divmod(length - 2 * n * s, 2)
                assert base // 2 <= n < base
                special = (n - 1) // 2
                left = start + direction * 2 * special * s
                middle = left + direction * (s + r)
                right = middle + direction * (s + r)
                next_level.extend(((left, middle), (right, middle)))
                regular = [
                    start + direction * (2 * i * s + 2 * r * (i > special))
                    for i in range(n + 1)
                ]
                assert regular[-1] + direction * odd == stop
                assert len({x % mesh for x in regular}) <= 2
                assert all(s <= abs(x - y) < 2 * s for x, y in next_level[-2:])
            sorted_intervals = sorted(tuple(sorted(z)) for z in next_level)
            assert all(
                a[1] <= b[0] for a, b in zip(sorted_intervals, sorted_intervals[1:])
            )
            occupied = next_level


def path_checks():
    count = 0
    s = 8
    for swap, sx, sy in product((False, True), (-1, 1), (-1, 1)):
        for n, r, odd in ((1, 0, 1), (2, 7, 0), (3, 4, 1), (193, 5, 1), (257, 7, 0)):
            length = 2 * n * s + 2 * r + odd
            reference = None
            for eta, slope in ((0, 0), (2, n // 64), (6, n // 64)):
                result = marked_grid(length, s, eta, slope, swap, sx, sy)
                if reference is None:
                    reference = result
                assert result == reference
                count += 1
    return count


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    stage_checks()
    end_strip_checks()
    slope_checks()
    marked_intervals()
    count = path_checks()
    print(
        "Checked dyadic stages, strip restrictions and seven levels of marked intervals"
    )
    print(
        f"Checked {count} marked paths for x-wall reflection and exact word reduction"
    )
