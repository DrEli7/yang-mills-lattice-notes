"""Finite checks for smear.tex, using integer and rational arithmetic."""

from fractions import Fraction as Q
from itertools import product
from random import Random


def nested_cells():
    """Coarse reflections agree with fine ones in each axis, including parity."""
    count = 0
    for b in (1, 3, 5, 7):
        for cells in (2, 4, 6, 8):
            for r in range(-(b // 2), b // 2 + 1):
                seen = set()
                for i in range(cells):
                    j = (b*i + (-1)**i*r) % (b*cells)
                    assert (j-r) % 2 == i % 2
                    assert ((j + b//2)//b) % cells == i
                    seen.add(j)
                    count += 1
                assert len(seen) == cells
    # With an even ratio the same-index formula can miss a reflection.
    assert (2*1 + (-1)**1*0 - 0) % 2 != 1
    b, cells = 3, 4
    for r in product(range(-1, 2), repeat=4):
        seen = set()
        for i in product(range(cells), repeat=4):
            j = tuple((b*x+(-1)**x*y) % (b*cells) for x, y in zip(i, r))
            assert (sum(j)-sum(r)) % 2 == sum(i) % 2
            seen.add(j)
            count += 1
        assert len(seen) == cells**4
    return count


def shifted_tilings():
    """Find seam shifts on the site grid, including tied spatial projections."""
    rng = Random(314159)
    count = 0
    for r, h in product((2, 3, 5, 8), (5, 9)):
        delta = Q(1, 16*r)
        side = (64*r+1)*h
        assert h < delta*side/4
        max_offset = int(side*(1-2*delta)/2)
        for _ in range(4):
            # Time separates all pairs. Deliberately tie one spatial axis.
            points = [(2*i*side+rng.randrange(side), 0, rng.randrange(3*side),
                       rng.randrange(3*side)) for i in range(r)]
            cell = [[] for _ in points]
            for axis in range(4):
                good = []
                for shift in range(side):
                    offsets = [(p[axis]-shift+side//2) % side-side//2 for p in points]
                    if max(map(abs, offsets)) <= max_offset:
                        good.append(shift)
                assert good and side-len(good) <= r*(2*delta*side+2)
                shift = rng.choice(good)
                for p, indices in zip(points, cell):
                    index = (p[axis]-shift+side//2)//side
                    indices.append(index)
                    u = p[axis]-shift-index*side
                    low, high = u//h*h, -((-u)//h)*h
                    assert low <= u <= high
                    assert max(abs(low), abs(high))+Q(h, 4) < Q(side, 2)
                    count += 1
            assert len(set(map(tuple, cell))) == r
    return count


# A one-dimensional periodic spin model with a symmetric positive transfer.
T = ((3, 1), (1, 2))
I = ((1, 0), (0, 1))


def mul(a, b):
    return tuple(tuple(sum(u*v for u, v in zip(row, col))
                       for col in zip(*b)) for row in a)


def power(a, n):
    assert n >= 0
    b = I
    for _ in range(n):
        b = mul(b, a)
    return b


def trace(a):
    return a[0][0]+a[1][1]


def insertion(g):
    return tuple(tuple(sum(T[u][w]*g(u, w, v)*T[w][v] for w in range(2))
                       for v in range(2)) for u in range(2))


def replicated(a, side, offset, period, reflect=True):
    """Expectation before the cell root. Each insertion spans two edges."""
    assert period % (2*side) == 0 and 2*abs(offset)+2 < side
    first = mul(a, power(T, side-2*offset-2))
    second = mul(tuple(zip(*a)) if reflect else a, power(T, side+2*offset-2))
    return Q(trace(power(mul(first, second), period//(2*side))),
             trace(power(T, period)))


def signed_stencils():
    count = 0
    for g in (lambda u, w, v: 1, lambda u, w, v: u-v,
              lambda u, w, v: 2*u-3*w+v, lambda u, w, v: 0):
        a = insertion(g)
        for b, h, copies in product((3, 5), (5, 7), (2, 4)):
            side = b*h
            period = side*copies
            fine = replicated(a, h, 0, period)
            r = side//2-1
            coarse = {i: replicated(a, side, i, period) for i in range(-r, r+1)}
            for i, x in coarse.items():
                assert x >= 0
                if abs(i) < r:
                    assert x*x <= coarse[i-1]*coarse[i+1]
                # Exactly one used fine cell per coarse cell.
                if abs(i) <= (b//2)*h:
                    assert x**b <= fine
                count += 1
    skew = insertion(lambda u, w, v: u-v)
    assert replicated(skew, 15, 0, 30) > 0
    assert replicated(skew, 15, 0, 30, reflect=False) < 0
    return count


def delay_tests():
    """Include a non-monotone finite-volume endpoint and a signed control."""
    count = 0
    rho = (Q(0), Q(1, 2), Q(3, 4), Q(1))
    for delay in (6, 10, 16):
        for weights in (((1, 0, 2, 0), (2, 3, 0, 1), (3, 3, 1, 2), (1, 3, 1, 2)),
                        ((0, 0, 0, 0),)*4):
            def value(s, shift):
                return sum((weights[i][j]*u**shift)**2 * u**s * v**(delay-2*shift-s)
                           for i, u in enumerate(rho) for j, v in enumerate(rho))

            c = [value(s, 0) for s in range(delay+1)]
            for end in range(2, delay+1):
                for s in range(1, end):
                    assert c[s]**end <= c[0]**(end-s)*c[end]**s
                    count += 1
            for shift in range(1, delay//2+1):
                for s in range(delay-2*shift+1):
                    assert value(s, shift) == c[s+2*shift]
    # A single u=1, v=1/2 term can increase at finite volume.
    assert Q(1, 2)**(delay-2) > Q(1, 2)**delay
    bad = [1-Q(1, 2)**s for s in range(3)]
    assert bad[1]**2 > bad[0]*bad[2]
    return count


def axis_identity():
    """Exact positions and complex coefficients on two labelled copies."""
    def shift(f, axis, n):
        return tuple((t+(axis == 0)*n, x+(axis == 1)*n, z) for t, x, z in f)

    def theta(f, axis):
        return tuple(((-1 if axis == 0 else 1)*t, (-1 if axis == 1 else 1)*x,
                      z.conjugate()) for t, x, z in f)

    f = ((1, -4, 1+2j), (3, 2, -1j), (7, 1, 3-1j))
    d = f + tuple((t, x, -z) for t, x, z in shift(f, 0, 1))
    count = 0
    for m in (5, 7, 13):
        left = theta(shift(theta(d, 0), 1, -m), 1)
        right = shift(d, 1, m)
        assert min(x for _, x, _ in left+right) > 0
        for v in range(2*m, 2*m+12):
            pair = theta(d, 0) + shift(d, 1, v)
            actual = theta(left, 1) + shift(right, 1, v-2*m)
            assert shift(pair, 1, -m) == actual
            assert shift(pair, 1, -m) != theta(left, 1) + shift(right, 1, v-m)
            count += 1
    # The invariant spatial mode is blind to a spatial difference.
    modes = (1, 1j, -1, -1j)
    averages = [sum(z**n for n in range(4))/4 for z in modes]
    assert averages == [1, 0, 0, 0]
    assert (1-modes[0]) == 0 and (1-Q(3, 4))*averages[0] != 0
    return count


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print(nested_cells(), "nested cell placements checked.")
    print(shifted_tilings(), "anchor coordinates with admissible seam shifts checked.")
    print(signed_stencils(), "signed stencil offsets checked.")
    print(delay_tests(), "exact delay interpolation inequalities checked.")
    print(axis_identity(), "axis-exchange pairs checked.")
