"""Exact row-by-row rectangle identities in a free group on lattice edges.

Every sign combination and both axis orders are used. The last check bounds
the k_3 mass of all faces as seen from each boundary edge by an exact
two-dimensional ring sum. This does not test the probabilistic estimate.
"""

from collections import Counter
from fractions import Fraction
from itertools import groupby, product


def inverse(word):
    return tuple((base, axis, -sign) for base, axis, sign in reversed(word))


def reduced(word):
    stack = []
    for base, axis, sign in word:
        if stack and stack[-1] == (base, axis, -sign):
            stack.pop()
        else:
            stack.append((base, axis, sign))
    return tuple(stack)


def walk(start, steps):
    point = list(start)
    word = []
    for axis, sign in steps:
        if sign not in (-1, 1):
            raise ValueError("signed steps must have length one")
        if sign < 0:
            point[axis] -= 1
        word.append((tuple(point), axis, sign))
        if sign > 0:
            point[axis] += 1
    return tuple(word), tuple(point)


def runs(word):
    return sum(1 for _ in groupby((axis, sign) for _, axis, sign in word))


def standard_face(loop):
    """Express a plaquette loop as R^-1 V^(+/-1) R at its lower corner."""
    if len(loop) != 4:
        raise ValueError("a face must have four steps")
    base = tuple(min(pos[k] for pos, _, _ in loop) for k in range(2))
    positive, end = walk(base, ((0, 1), (1, 1), (0, -1), (1, -1)))
    if end != base:
        raise ArithmeticError("standard face failed to close")
    for sign, face in ((1, positive), (-1, inverse(positive))):
        for shift in range(4):
            prefix = face[:shift]
            if reduced(inverse(prefix) + face + prefix) == loop:
                return base, sign, face, prefix
    raise ValueError("not a directed unit face")


def audit(width, height, first_axis, sx, sy):
    start = (0, 0)
    a = (first_axis, sx)
    b = (1 - first_axis, sy)
    initial = (a,) * width + (b,) * height
    final = (b,) * height + (a,) * width
    first, end = walk(start, initial)
    last, other = walk(start, final)
    if end != other:
        raise ArithmeticError("opposite endpoints differ")
    current = first
    signs = Counter()
    faces = set()
    longest = 0
    for row in range(height):
        for col in reversed(range(width)):
            before = (b,) * row + (a,) * col
            after = (a,) * (width - col - 1) + (b,) * (height - row - 1)
            left, here = walk(start, before)
            ab, there = walk(here, (a, b))
            ba, there2 = walk(here, (b, a))
            right, endpoint = walk(there, after)
            if there != there2 or endpoint != end or current != left + ab + right:
                raise ArithmeticError("bad intermediate path")
            if runs(current) > 5:
                raise ArithmeticError("too many runs in intermediate path")
            base, sign, face, connector = standard_face(ab + inverse(ba))
            if base in faces:
                raise ArithmeticError("one face visited twice")
            faces.add(base)
            signs[sign] += 1
            p = reduced(left + inverse(connector))
            q = reduced(connector + ba + right)
            if reduced(p + face + q) != current:
                raise ArithmeticError("wrong positive summand")
            current = left + ba + right
            if reduced(p + q) != current:
                raise ArithmeticError("wrong negative summand")
            longest = max(longest, runs(p), runs(q))
    if current != last or len(faces) != width * height or longest > 10:
        raise ArithmeticError("telescope or run count failed")
    boundary = first + inverse(last)
    if len(boundary) != 2 * (width + height):
        raise ArithmeticError("perimeter error")
    largest_mass = Fraction()
    for position, _, _ in boundary:
        radii = Counter(max(abs(x - u) for x, u in zip(position, y)) for y in faces)
        if any(n > max(1, 8 * r) for r, n in radii.items()):
            raise ArithmeticError("two-dimensional annulus count failed")
        mass = sum(Fraction(n, (1 + r) ** 3) for r, n in radii.items())
        # 1 + sum_{r>=1} 8r/(1+r)^3 <= 1 + sum_{r>=1} 8/(r(r+1)).
        if mass > 9:
            raise ArithmeticError("two-dimensional trace bound failed")
        largest_mass = max(largest_mass, mass)
    return signs, longest, largest_mass


def run():
    totals = Counter()
    cases = 0
    longest = 0
    worst = Fraction()
    for args in product(range(1, 9), range(1, 10), (0, 1), (-1, 1), (-1, 1)):
        counts, runs_max, max_mass = audit(*args)
        totals.update(counts)
        cases += 1
        longest = max(longest, runs_max)
        worst = max(worst, max_mass)
    malformed, _ = walk((0, 0), ((0, 1), (1, 1), (0, 1), (1, -1)))
    try:
        standard_face(malformed)
    except ValueError:
        pass
    else:
        raise ArithmeticError("an open word passed as a unit face")
    print("Rectangle cases", cases)
    print("Positive, negative swaps", totals[1], totals[-1])
    print("Largest number of runs in an open factor", longest)
    print("Largest planar k_3 sum", worst, "<= 9")
    print("Open word rejected")


if __name__ == "__main__":
    run()
