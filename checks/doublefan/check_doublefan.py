"""Exact checks of paired child steps, one wall and two different meshes."""

from collections import Counter
from fractions import Fraction
from itertools import product


# Reduced model. Each arm has stages of four and eight columns.
# In the second stage a switch is possible at boundaries 6, 8 or 10.
S, Q = 64, 4
N = 2*Q
LENGTHS = range(S, 2*S, S//N)
WORDS = tuple(product((6, 8, 10), (6, 8, 10), (1, 2)))
MASS = len(WORDS)


def fold(g, axis, period):
    result = Counter()
    for key, v in g.items():
        result[key[:axis] + (key[axis] % period,) + key[axis+1:]] += v
    return result


def cost(g):
    return sum(v*v for v in g.values())


def half_cost(g, length):
    head = sum(v*v for (x, y, direction), v in g.items() if 2*x < length)
    return max(head, cost(g) - head)


def reflected(g, length):
    return Counter({(length - x - (axis == 0), y, axis): v
                    for (x, y, axis), v in g.items()})


def placed(g, axis, side, x, y):
    """Use positive bases, also for negative transverse sides."""
    for (l, h, raw), v in g.items():
        cross = h if side > 0 else -h - (raw == 1)
        dx, dy = (cross, l) if axis == 1 else (l, cross)
        yield (x+dx, y+dy, (axis+raw) % 2), v


def profiles(columns, s, eta):
    assert columns in LENGTHS
    assert (s == 1 and eta == 0) or (s == S and S+eta in LENGTHS)
    counts = Counter()
    for a, b, last in WORDS:
        rows = [last if a <= i < columns-b else 1 for i in range(columns)]
        assert rows[::2] == rows[1::2]
        word = []
        # Each pair is represented by its two positive bases. Traversal
        # direction is stored separately and checked at every join.
        def pair(x, y, axis, side, size, sign):
            for k in ((0, 1) if sign == 1 else (1, 0)):
                child = (x+(1-axis)*k*size, y+axis*k*size, axis, side, size)
                word.append((child, sign))

        pair(0, 0, 1, 1, s+eta, 1)
        for i in range(0, columns, 2):
            if i and rows[i] != rows[i-1]:
                sign = rows[i]-rows[i-1]
                assert abs(sign) == 1
                pair(i*s, 2*(s+eta), 1, 1 if 2*i < columns else -1, s, sign)
            pair(i*s, 2*(s*rows[i]+eta), 0, 1, s, 1)
        pair(columns*s, 0, 1, -1, s+eta, -1)
        assert len(word) == columns + (4 if last == 1 else 8)
        assert len({child for child, sign in word}) == len(word)
        x, y = 0, 0
        for child, sign in word:
            X, Y, axis, side, size = child
            dx, dy = size*(1-axis), size*axis
            assert (x, y) == ((X, Y) if sign > 0 else (X+dx, Y+dy))
            x, y = x+sign*dx, y+sign*dy
            assert 0 <= x <= columns*s and 0 <= y <= S*s//8
            counts[child] += 1
        assert (x, y) == (columns*s, 0)
    assert sum(counts.values()) == MASS * (columns+6)
    return counts


def first_level(columns):
    g = Counter()
    for (x, y, axis, side, size), count in profiles(columns, 1, 0).items():
        assert size == 1
        g[x, y, axis] += count
    assert g == reflected(g, columns)
    assert all(y < 5 for x, y, axis in g if axis == 1 and x in (0, columns))
    return g


def shifted_sum(g, step, n):
    result = Counter()
    for i in range(n):
        for (x, y, axis), v in g.items():
            result[x, y + i*step, axis] += v
    return result


def check_folds(standard):
    for axis, side in ((0, 1), (1, 1), (1, -1)):
        g = Counter(dict(placed(standard, axis, side, 0, 0)))
        coarse = cost(fold(standard, 1-axis, S//Q))
        dense = shifted_sum(g, S//N, N)
        sparse = shifted_sum(g, S//Q, N)
        assert cost(fold(dense, 1, S)) <= 2*N*coarse
        assert cost(fold(sparse, 1, 2*S)) == N*coarse
        assert cost(sparse) <= N*coarse
        # A finer shift spacing can merge two classes of the original
        # fold. The example with transverse orientation does merge some.
        if axis == 1:
            assert cost(fold(dense, 1, S)) > N*coarse
        for modulus in (4, 8, 16):
            p = Counter({h: (7*h+1) % 13 for h in range(1, 22)})
            mixed = Counter()
            residue = Counter()
            for h, weight in p.items():
                residue[h % (modulus//2)] += weight
                for (x, y, raw), v in sparse.items():
                    mixed[x, (y+2*h*S) % (modulus*S), raw] += weight*v
            assert cost(mixed) <= cost(residue) * cost(fold(sparse, 1, 2*S))


def check_end_pairs(children):
    low_bound = max(half_cost(w, l) for l, w in children.items())
    V = Fraction(cost(fold(children[S], 0, S//Q)), Q)
    for side in (1, -1):
        parts = [Counter(), Counter(), Counter()]
        reference = {}
        for length in LENGTHS:
            eta = length-S
            first = Counter(dict(placed(children[length], 1, side, 0, 0)))
            second = Counter(dict(placed(children[length], 1, side, 0, length)))
            shared = set(first) & set(second)
            assert len(shared) == 2
            assert all(y == length and axis == 0 for x, y, axis in shared)
            assert cost(first + second) > cost(first) + cost(second)
            low = Counter({e: v for e, v in first.items() if 2*e[1] < S})
            assert cost(low) <= low_bound
            assert all(2*e[1] >= S for e in second)
            regions = [
                (first, length-S//4, length+1, eta),
                (second, length, length+S//4, eta),
                (second, 2*length-S//4, 2*length+1, 2*eta),
            ]
            for i, (array, start, stop, shift) in enumerate(regions):
                current = Counter({e: v for e, v in array.items() if start <= e[1] < stop})
                offset = Counter({(x, y-shift, d): v for (x, y, d), v in current.items()})
                if eta == 0:
                    reference[i] = offset
                assert offset == reference[i]
                if eta and i == 2:
                    wrong = Counter({(x, y-eta, d): v for (x, y, d), v in current.items()})
                    assert wrong != reference[i]
                parts[i].update(current)
            for array, start, stop in ((first, S//2, length-S//4),
                                       (second, length+S//4, 2*length-S//4)):
                middle = Counter({e: v for e, v in array.items() if start <= e[1] < stop})
                assert middle == Counter({(side*h, y, 1): MASS//2
                                          for y in range(start, stop) for h in (2, 4)})
        ratios = [Fraction(cost(p), N*N*V) for p in parts]
        assert ratios[0] <= 1 and ratios[1] <= 1 and ratios[2] <= Fraction(1, 2)
        assert ratios == [Fraction(767, 10416)]*2 + [Fraction(247, 5208)]
    print("Two signs, three moving pieces. Costs relative to V =", *ratios)


def level_two(children):
    links = Counter()
    multiple = Counter()
    occurrences = Counter()
    for eta in range(0, S, S//N):
        occurrences.update(profiles(S, S, eta))
    for (x, y, axis, side, length), weight in occurrences.items():
        assert x % (S//N) == y % (S//N) == 0
        for key, v in placed(children[length], axis, side, x, y):
            links[key] += weight*v
            multiple[key] += 1
    assert links == reflected(links, S*S)
    assert max(multiple.values()) > 1
    for x, y, direction in links:
        assert 0 <= x and x + (direction == 0) <= S*S
        assert 0 <= y and y + (direction == 1) <= S*S//8
        if direction == 1 and x in (0, S*S):
            assert y < 5*S
    # The outer path has S+6 expected steps. The four end steps
    # have an extra eta columns each, with mean eta=(S-S/N)/2.
    denominator = N*MASS**2
    assert sum(links.values()) == denominator*((S+6)**2 + 2*(S-S//N))
    U = Fraction(cost(fold(links, 1, S*S//Q)), Q*denominator**2)
    V = Fraction(cost(fold(links, 0, S*S//Q)), Q*denominator**2)
    assert len(links) == 125428 and max(multiple.values()) == 8
    assert (U, V) == (Fraction(2184935, 20736), Fraction(574097, 2304))
    print(f"Reduced two-level model. {len(links)} links, reuse {max(multiple.values())}, "
          f"U={U}, V={V}")


def wall_checks(children):
    """An x-normal mirror works both before and after exchanging the axes."""
    tested = changes = 0
    for width, height in [(i, S) for i in LENGTHS] + [(S, i) for i in LENGTHS]:
        for bottom, top, left, right in product((-1, 1), repeat=4):
            half = [Counter(), Counter()]
            for i, sign in enumerate((-1, 1)):
                x = -width if i == 0 else 0
                for y, side in ((0, bottom), (2*height, top)):
                    half[i].update(dict(placed(children[width], 0, side, x, y)))
                x = sign*width
                side = left if i == 0 else right
                for y in (0, height):
                    g = Counter(dict(placed(children[height], 1, side, x, y)))
                    if i == 1 and right == left:
                        mirrored = Counter(dict(placed(children[height], 1, -side, x, y)))
                        assert reflected(g, 2*x) == mirrored and g != mirrored
                        g = mirrored
                        changes += 1
                    half[i].update(g)
            assert reflected(half[0], 0) == half[1]
            assert all(x + (d == 0) <= 0 for x, y, d in half[0])
            assert all(x >= 0 for x, y, d in half[1])
            tested += 1
    assert tested == 256 and changes == 256
    print(f"x-normal wall. {tested} cell arrangements, {changes} individual side changes")


def initial_cost():
    """First-level transverse fold with the paper's u=2 schedule."""
    u = 2
    b, q, B = u**16, u**12, u**4
    m_max = q//128
    R = B//2
    horizontal = Fraction()
    vertical = Fraction(4)  # the four launch and return links
    width = 0
    m = 1
    while m <= m_max:
        d = m*B
        k = d//2 - 1
        old = max(1, m//2)
        width += d
        for x in range(d):
            old_count = sum(j > x for j in range(2, d, 2))
            p = Counter()
            for h in range(1, m+1):
                p[h % R] += k-old_count + (h <= old)*old_count*(m//old)
            assert sum(p.values()) == k*m
            horizontal += Fraction(2*cost(p), (k*m)**2)
        crossed = Counter()
        for h in range(1, m):
            # Conditional on switching at this column, count pairs of
            # independent old and new heights on opposite sides of h.
            ways = sum(min(x, y) <= h < max(x, y)
                       for x in range(1, old+1) for y in range(1, m+1))
            crossed[h % R] += ways
        # Two arms, two distinct parities of transverse steps per switch.
        vertical += Fraction(4*cost(crossed), k*(old*m)**2)
        m *= 2
    assert m_max % R == 0 and width < b//64
    horizontal += Fraction(b-2*width, R)
    U1 = (horizontal + vertical) / q
    assert 2 < horizontal / q < U1 < 3
    assert U1 == Fraction(537372595250347, 265280940933120)
    print(f"Paper schedule u=2. First folded transverse cost = {U1}")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    for bad in ((S+1, S, 0), (S, S, 1), (S, S, S), (S, 1, 1)):
        try:
            profiles(*bad)
        except AssertionError:
            continue
        raise AssertionError("An inadmissible length or displacement was accepted")
    children = {length: first_level(length) for length in LENGTHS}
    check_folds(children[S])
    check_end_pairs(children)
    level_two(children)
    wall_checks(children)
    initial_cost()


if __name__ == "__main__":
    main()
