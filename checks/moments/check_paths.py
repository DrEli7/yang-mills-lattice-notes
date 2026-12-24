"""Exact finite path checks for the endpoint construction.

The coordinates are integers. An oriented edge is encoded by its two
endpoints; overlaps and support bounds discard orientation.
"""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product


def horizontal(x, y, end):
    step = 1 if x <= end else -1
    return [((t, y), (t + step, y)) for t in range(x, end, step)]


def vertical(x, y, end):
    step = 1 if y <= end else -1
    return [((x, t), (x, t + step)) for t in range(y, end, step)]


def reverse(path):
    return tuple((b, a) for a, b in reversed(path))


def unsigned(edge):
    return tuple(sorted(edge))


def profiles(base, sign, width):
    """All endpoint paths grouped by terminal height."""
    assert sign in (-1, 1) and width >= 1 and width & (width - 1) == 0
    stages = [tuple(product(range(v, 2*v), repeat=2))
              for v in (2**j for j in range(width.bit_length()))]
    groups = defaultdict(list)
    for choices in product(*stages):
        x, y = base, 0
        edges = []
        for dx, new_y in choices:
            new_x = base + sign*dx
            edges.extend(horizontal(x, y, new_x))
            edges.extend(vertical(new_x, y, new_y))
            x, y = new_x, new_y
        groups[y].append(tuple(edges))
    assert sorted(groups) == list(range(width, 2*width))
    assert len(set(map(len, groups.values()))) == 1
    return groups


def segments(start, stop, sign, width):
    left = profiles(start, 1, width)
    right = profiles(stop, sign, width)
    assert stop - start >= 16*width
    for height in left:
        for a, b in product(left[height], right[height]):
            stem = tuple(horizontal(a[-1][1][0], height, b[-1][1][0]))
            yield a, stem, b


def same_law(paths):
    count = Counter(paths)
    total = sum(count.values())
    return {path: Q(n, total) for path, n in count.items()}

def check_module(width, sign, length):
    cases = list(segments(0, length, sign, width))
    codes = {}
    overlap_masks = []
    used = Counter()
    stem_use = Counter()
    supports = [set(), set(), set()]
    for a, stem, b in cases:
        path = a + stem + reverse(b)
        assert path[0][0] == (0, 0) and path[-1][1] == (length, 0)
        assert all(u[1] == v[0] for u, v in zip(path, path[1:]))
        assert all(abs(x - xx) + abs(y - yy) == 1 for (x, y), (xx, yy) in path)
        assert all(0 <= y < 2*width and 0 <= x <= length+2*width
                   for edge in path for x, y in edge)
        if sign == -1:
            assert all(x <= length for edge in path for x, _ in edge)
        bits = 0
        for part, support in zip((a, stem, b), supports):
            for edge in part:
                item = unsigned(edge)
                mask = 1 << codes.setdefault(item, len(codes))
                assert not bits & mask
                bits |= mask
                support.add(item)
                used[item] += 1
        stem_use.update(map(unsigned, stem))
        assert len(path) == bits.bit_count() <= length + 12*width
        overlap_masks.append(bits)
    assert not supports[0] & supports[1]
    assert not supports[0] & supports[2]
    assert not supports[1] & supports[2]
    assert same_law(a for a, _, _ in cases) == same_law(
        p for family in profiles(0, 1, width).values() for p in family)
    assert same_law(b for _, _, b in cases) == same_law(
        p for family in profiles(length, sign, width).values() for p in family)
    n = len(cases)
    total = 0
    max_first = max_second = Q(0)
    for (a, stem, b), left in zip(cases, overlap_masks):
        row = [(left & right).bit_count() for right in overlap_masks]
        assert sum(row) == sum(used[unsigned(e)] for e in a + stem + b)
        total += sum(row)
        max_first = max(max_first, Q(sum(row), n))
        max_second = max(max_second, Q(sum(x*x for x in row), n))
    assert total == sum(v*v for v in used.values())
    mean = Q(total, n*n)
    stem_mean = Q(sum(v*v for v in stem_use.values()), n*n)
    assert stem_mean <= Q(length+4*width, width)
    assert max_first <= 32 + 8*width.bit_length()
    assert max_second <= 64*length
    return n, mean, stem_mean, max_first, max_second


def check_halves(width):
    lengths = (16*width, 16*width+1, 19*width, 18*width)
    half = sum(lengths)
    counts = Counter()
    x = 0
    previous = None
    for i, size in enumerate(lengths):
        sign = -1 if i == len(lengths)-1 else 1
        cases = list(segments(x, x+size, sign, width))
        if previous is not None:
            assert previous == same_law(a for a, _, _ in cases)
        previous = same_law(b for _, _, b in cases)
        support = set()
        mirrored = set()
        for a, stem, b in cases:
            for e in a + stem + b:
                support.add(unsigned(e))
                mirrored.add(unsigned(tuple(((-u) % (2*half), v) for u, v in e)))
        assert all(0 <= u <= half for edge in support for u, _ in edge)
        assert all(u == 0 or half <= u < 2*half for e in mirrored for u, _ in e)
        counts.update(support)
        counts.update(mirrored)
        x += size
    assert x == half
    assert 1 < max(counts.values()) <= 8
    assert same_law(p for group in profiles(0, 1, width).values() for p in group) != (
        same_law(p for group in profiles(0, -1, width).values() for p in group))
    return max(counts.values())


def dyadic_path(start, stop, signs, width, rng):
    def end_at(base, sign, final_height):
        x, y = base, 0
        result = []
        for level in range(width.bit_length()):
            radius = 2**level
            xx = base+sign*int(rng.integers(radius, 2*radius))
            yy = final_height if radius == width else int(rng.integers(radius, 2*radius))
            result.extend(horizontal(x, y, xx))
            result.extend(vertical(xx, y, yy))
            x, y = xx, yy
        return result

    height = int(rng.integers(width, 2*width))
    first = end_at(start, signs[0], height)
    last = end_at(stop, signs[1], height)
    connector = horizontal(first[-1][1][0], height, last[-1][1][0])
    result = first+connector+list(reverse(last))
    assert all(a[1] == b[0] for a, b in zip(result, result[1:]))
    assert result[0][0] == (start, 0) and result[-1][1] == (stop, 0)
    mask = set(map(unsigned, result))
    assert len(mask) == len(result)
    return mask


def check_dyadic():
    # The longer version permits either sign independently at both anchors.
    import numpy as np

    rng = np.random.default_rng(209810)
    width = 16
    length = 64*width+11
    nodes = [(0, length)]
    samples = []
    for level in range(width.bit_length()):
        children = []
        for start, stop in nodes:
            for signs in product((1, -1), repeat=2):
                sample = dyadic_path(start, stop, signs, width >> level, rng)
                samples.append((level, sample))
            mid = (start+stop)//2
            children.extend(((start, mid), (mid, stop)))
        nodes = children
    for i, (level, edges) in enumerate(samples):
        charge = sum(len(edges & other) for j, (d, other) in enumerate(samples)
                     if level > d or (level == d and i < j))
        assert charge <= (level+1)*16*(length >> level)
    print(len(samples), "dyadic paths with both signs and cross-level charging")


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    check_dyadic()
    reference = {
        (1, 1): (1, 20, 16, 20, 400),
        (1, -1): (1, 18, 14, 18, 324),
        (2, 1): (8, Q(47, 2), Q(63, 4), Q(97, 4), Q(3425, 4)),
        (2, -1): (8, 21, Q(53, 4), Q(43, 2), Q(2591, 4)),
        (4, 1): (1024, Q(213, 8), Q(251, 16), Q(447, 16), Q(50337, 32)),
        (4, -1): (1024, Q(191, 8), Q(207, 16), Q(199, 8), Q(36905, 32)),
    }
    for w in (1, 2, 4):
        for d in (1, -1):
            result = check_module(w, d, 16*w)
            assert result == reference[w, d]
            print(w, d, *(str(x) for x in result))
        print("Maximum support multiplicity", check_halves(w))


if __name__ == "__main__":
    main()
