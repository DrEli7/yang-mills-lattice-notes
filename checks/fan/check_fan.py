"""Exact finite checks of the one-sided path construction in notes/fan.tex."""

from collections import Counter
from fractions import Fraction
from itertools import product


# Reduced two-level instance. In this script B is the toy scale
# ratio b and STEP is b/q. Arms have 4 + 8 columns, and every
# noninitial switch is chosen from three even interior boundaries.
B = 64
Q = 4
STEP = B // Q
LENGTHS = range(B, 2 * B, STEP)
CHOICES = (2, 4, 6)
WORDS = tuple(product(CHOICES, CHOICES, (1, 2)))
MASS = len(WORDS)


def folded(a, k, t):
    """Sum over a coordinate modulo t, retaining the other coordinates."""
    b = Counter()
    for z, v in a.items():
        b[z[:k] + (z[k] % t,) + z[k + 1:]] += v
    return b


def energy(a):
    return sum(v * v for v in a.values())


def reflected(links, length):
    """Use positive bases for horizontal and vertical links."""
    return Counter({(length - x - (axis == 0), y, axis): weight
                    for (x, y, axis), weight in links.items()})


def paths(columns, size, eta):
    """Enumerate all pairs of arms with a shared terminal height.

    Each child is (axis, side, x, y, length). Its side is a geometric
    sign. The actual traversal sign is used separately for continuity.
    """
    assert columns in LENGTHS and size in (1, B)
    assert 0 <= eta < size and (eta * Q) % size == 0
    if size == 1:
        assert eta == 0
    for left, right, level in WORDS:
        # Stage m=1 leaves row 1 unchanged. Stage m=2 starts at 4.
        start, end = 4 + left, columns - 4 - right
        row = [level if start <= i < end else 1 for i in range(columns)]
        assert row[0] == row[-1] == 1
        assert row[::2] == row[1::2]
        steps = [((1, 1, 0, 0, size + eta), 1)]
        for i, h in enumerate(row):
            if i and row[i-1] != h:
                sign = h - row[i-1]
                assert abs(sign) == 1 and i % 2 == 0
                side = 1 if i < columns // 2 else -1
                steps.append(((1, side, i * size, size + eta, size), sign))
            steps.append(((0, 1, i * size, h * size + eta, size), 1))
        steps.append(((1, -1, columns * size, 0, size + eta), -1))

        x, y = 0, 0
        seen = set()
        for child, sign in steps:
            axis, side, x0, y0, length = child
            assert child not in seen
            seen.add(child)
            dx, dy = ((0, length) if axis else (length, 0))
            if sign < 0:
                x0, y0 = x0 + dx, y0 + dy
            assert (x0, y0) == (x, y)
            x, y = x + sign * dx, y + sign * dy
            assert 0 <= x <= columns * size and 0 <= y <= B * size // 8
        assert (x, y) == (columns * size, 0)
        yield [child for child, sign in steps]


def coarse_counts(columns, size, eta):
    counts = Counter()
    for path in paths(columns, size, eta):
        counts.update(path)
    assert 0 < min(counts.values()) <= max(counts.values()) <= MASS
    assert sum(v for c, v in counts.items() if c[0] == 0) == MASS * columns
    assert sum(v for c, v in counts.items() if c[0] == 1) == 3 * MASS
    # At each interior switch column on a given arm, the row 1-to-2
    # edge is traversed iff level=2 and that column was selected.
    for x in (6, 8, 10):
        assert counts[1, 1, x * size, size + eta, size] == MASS // 6
        assert counts[1, -1, (columns-x) * size, size + eta, size] == MASS // 6
    return counts


def level_one(columns):
    counts = coarse_counts(columns, 1, 0)
    raw = Counter()
    for (axis, side, x, y, length), v in counts.items():
        assert length == 1
        raw[x, y, axis] += v
    assert raw == reflected(raw, columns)
    assert sum(raw.values()) == MASS * (columns + 3)
    return raw


def supports(a, length, s):
    for (x, y, axis), w in a.items():
        assert w > 0 and 0 <= x and x + (axis == 0) <= length
        assert 0 <= y and y + (axis == 1) <= s * B // 8
        if axis == 1 and x in (0, length):
            assert y < 3 * s


def half_cost(a, length):
    left = sum(v*v for (x, y, axis), v in a.items() if 2*x < length)
    return max(left, energy(a) - left)


def check_terminal(children):
    standard = children[B]
    for length, raw in children.items():
        supports(raw, length, 1)
        translated = Counter({(x - length + B, y, axis): w
                              for (x, y, axis), w in raw.items()
                              if x >= length - B//4})
        reference = Counter({k: w for k, w in standard.items() if k[0] >= 3*B//4})
        assert translated == reference
        middle = Counter({k: w for k, w in raw.items()
                          if B//2 <= k[0] < length - B//4})
        assert middle == Counter({(x, h, 0): MASS//2
                                  for x in range(B//2, length - B//4)
                                  for h in (1, 2)})
        boundary = Counter({k: w for k, w in raw.items()
                            if k[0] in (0, length) and k[2] == 1})
        assert energy(folded(boundary, 1, STEP)) == energy(boundary)


def located(child, raw):
    """Transport a canonical profile to a parent's coordinates."""
    axis, side, x, y, length = child
    for (l, h, direction), v in raw.items():
        if axis == 0:
            assert side == 1
            yield (x + l, y + h, direction), v
        else:
            # For a child on the negative x side, a transverse unit
            # edge with base h becomes [x-h-1, x-h] on the x-axis.
            offset = h if side > 0 else -h - (direction == 1)
            yield (x + offset, y + l, 1-direction), v


def check_level_two(columns, children, terminal):
    all_rows = Counter()
    reused = Counter()
    aggregate = Counter()
    length = columns * B
    cut = length - B*B//4
    outside = Counter()
    for eta in range(0, B, STEP):
        counts = coarse_counts(columns, B, eta)
        all_rows.update(counts)
    for child, w in all_rows.items():
        axis, side, x, y, child_length = child
        assert x % STEP == y % STEP == 0 and child_length in LENGTHS
        for base, v in located(child, children[child_length]):
            aggregate[base] += w * v
            reused[base] += 1
            if axis == 0 and x < cut and base[0] == cut:
                outside[base] += w * v
    supports(aggregate, length, B)
    assert reflected(aggregate, length) == aggregate
    assert 1 < max(reused.values()) <= 4 * Q**3
    assert len(all_rows) <= B**2 * Q
    last = Counter({k: v for k, v in aggregate.items() if k[0] >= cut})
    assert len(last) == 13755
    # Omitting a column outside the cut loses part of the weight on
    # eight tangent links. They also receive weight from inside the cut.
    assert len(outside) == 8
    assert all(k[2] == 1 and 0 < w < last[k] for k, w in outside.items())
    assert last - outside != last
    terminal[length] = last
    denominator = Q * MASS**2
    # Each of N+3 shorter edges contributes B+3 traversals on
    # average, plus the extra column length of both end rises.
    assert sum(aggregate.values()) == denominator * (
        (columns + 3) * (B + 3) + B - STEP)
    # In the low strip only the nearer end contributes. Measure
    # the exact coefficient-one bound on each longitudinal half.
    reference = max(half_cost(w, l) for l, w in children.items())
    for left in (True, False):
        low = Counter({e: v for e, v in aggregate.items()
                       if (2*e[0] < length) == left and 2*e[1] < B})
        assert energy(low) <= (Q*MASS)**2 * reference
    if columns == B:
        u = Fraction(energy(folded(aggregate, 1, B*STEP)), Q*denominator**2)
        v = Fraction(energy(folded(aggregate, 0, B*STEP)), Q*denominator**2)
        assert (u, v) == (Fraction(2676181, 20736), Fraction(901501, 2304))
        print(f"Reduced model, standard length {length}, U={u}, V={v}")
    return len(all_rows), max(reused.values()), len(aggregate)


def check_end_rise(terminal):
    """Use the second-level arrays in the end edge of a third-level arm."""
    denominator = Q * (Q*MASS**2)**2 * Fraction(901501, 2304)
    for side in (1, -1):
        summed = Counter()
        reference = Counter(dict(located((1, side, 0, 0, B*B), terminal[B*B])))
        for length, w in terminal.items():
            moved = Counter(dict(located((1, side, 0, 0, length), w)))
            offset = length - B*B
            translated = Counter({(x, y-offset, axis): v
                                  for (x, y, axis), v in moved.items()})
            assert translated == reference
            summed.update(moved)
        ratio = Fraction(energy(summed), Q * denominator)
        assert ratio == Fraction(1785253, 16227018) < 1
    print(f"Terminal quarter, 8 tangent links from outside each cut, ratio to V={ratio}")


def shift_sum(g):
    shifted = Counter()
    for eta in range(0, B, STEP):
        for (x, y, axis), w in g.items():
            shifted[x, y+eta, axis] += w
    folded_cost = energy(folded(shifted, 1, B))
    assert folded_cost == Q * energy(folded(g, 1, STEP))
    assert energy(shifted) <= folded_cost
    return shifted


def young(shifted, p, modulus):
    total = Counter()
    residue = Counter()
    for h, c in p.items():
        for (x, y, axis), w in shifted.items():
            total[x, (y+h*B) % (modulus*B), axis] += c*w
        residue[h % modulus] += c
    bound = energy(residue) * energy(folded(shifted, 1, B))
    assert energy(total) <= bound
    return total, bound


def check_folding(children):
    standard = children[B]
    for side in (1, -1):
        perpendicular = Counter(dict(located((1, side, 0, 0, B), standard)))
        shift_sum(perpendicular)
        assert energy(folded(perpendicular, 1, STEP)) == energy(
            folded(standard, 0, STEP))
    horizontal = shift_sum(standard)
    ends = shift_sum({k: w for k, w in standard.items()
                      if k[0] in (0, B) and k[2] == 1})
    # Longer distributions test collisions between different row classes.
    for k in (3, 4, 7, STEP, 19):
        young(horizontal, {i: (3*i*i+1) % 11 for i in range(1, 73)}, k)
    rows = [Counter() for _ in range(B)]
    for (axis, side, x, y, length), v in coarse_counts(B, B, 0).items():
        if axis == 0:
            rows[x//B][y//B] += v
    together = Counter()
    separate = bound = 0
    for i, p in enumerate(rows):
        group, cost = young(horizontal, p, STEP)
        separate += energy(group)
        bound += cost + young(ends, p, STEP)[1]
        for (x, y, axis), w in group.items():
            together[x + i*B, y, axis] += w
    # Endpoint overlap is real and the extra endpoint squares cover it.
    assert separate < energy(together) <= bound
    print(f"Shared tangents, separate={separate}, joint={energy(together)}, "
          f"with endpoints={bound}")


def full_schedule(u):
    """Check the first term of the transverse recurrence at paper parameters."""
    b, q, modulus = u**16, u**12, u**4
    maximum = q//64
    assert b//q == modulus and maximum >= 2 * modulus
    m, width = 1, 0
    excess = Fraction()
    while m <= maximum:
        d = m * modulus
        width += d
        if m == 1:
            excess += modulus - 1
        elif m <= modulus:
            # At column X, the old height is used if the chosen even
            # boundary has not been reached. Sum the squared weights.
            k = d//2 - 1
            sum_old_squares = Fraction(sum((k - x//2)**2 for x in range(d)), k*k)
            assert sum_old_squares == Fraction(d*(d-1), 3*(d-2))
            cost = (d + sum_old_squares) / m
            assert cost <= Fraction(d, modulus) + Fraction(2*d, m)
            if u == 2:
                # Direct enumeration of the actual switch law.
                enumerated = Fraction()
                for x in range(d):
                    h = sum(boundary > x for boundary in range(2, d, 2))
                    weights = [(k-h) + 2*h*(r <= m//2) for r in range(1, m+1)]
                    assert sum(weights) == k*m
                    enumerated += Fraction(sum(z*z for z in weights), (k*m)**2)
                assert cost == enumerated
            excess += cost - Fraction(d, modulus)
        else:
            # Both uniforms, and hence any mixture, fold exactly uniformly.
            assert (m//2) % modulus == m % modulus == 0
        m *= 2
    assert width < b//32
    excess *= Fraction(2, q)
    assert 0 < excess < Fraction(4 * modulus * (modulus.bit_length()-1), q)
    print(f"Paper schedule u={u}, horizontal coefficient minus one = {excess}")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    children = {columns: level_one(columns) for columns in LENGTHS}
    for bad in ((B+1, B, 0), (B, B, 1), (B, B, B), (B, 1, 1)):
        try:
            next(paths(*bad))
        except AssertionError:
            pass
        else:
            raise AssertionError("An inadmissible displacement or length was accepted")
    check_terminal(children)
    check_folding(children)
    terminal = {}
    for columns in LENGTHS:
        n, reuse, support = check_level_two(columns, children, terminal)
        print(f"Length {columns*B}, {n} children, max reuse {reuse}, {support} raw links")
    check_end_rise(terminal)
    for u in (2, 4):
        full_schedule(u)


if __name__ == "__main__":
    main()
