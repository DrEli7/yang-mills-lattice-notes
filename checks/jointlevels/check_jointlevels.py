"""Small exact lattices and high-precision SU(2) checks for the level scaling.

Run with python -B checks/jointlevels/check_jointlevels.py. Standard library only.
These checks do not establish the uniform transfer estimates or a continuum gap.
"""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations, product
from math import asinh, cos, fsum, isclose, pi, prod, sin, sinh, sqrt, tanh
from random import Random


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def add(x, y):
    return tuple(a+b for a, b in zip(x, y, strict=True))


def sub(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


def scale(c, x):
    return tuple(c*a for a in x)


def norm2(x):
    return dot(x, x)


def transpose(rows):
    return list(zip(*rows, strict=True))


def apply(rows, x):
    return tuple(dot(row, x) for row in rows)


def gram(rows):
    return [[dot(a, b) for b in rows] for a in rows]


def det(matrix):
    """Bareiss elimination on an integer matrix, with exact division."""
    a = [list(row) for row in matrix]
    n = len(a)
    sign = previous = 1
    for k in range(n - 1):
        if not a[k][k]:
            i = next(i for i in range(k+1, n) if a[i][k])
            a[k], a[i] = a[i], a[k]
            sign *= -1
        pivot = a[k][k]
        for i in range(k+1, n):
            for j in range(k+1, n):
                a[i][j], rem = divmod(a[i][j]*pivot - a[i][k]*a[k][j], previous)
                assert rem == 0
        previous = pivot
    return sign * a[-1][-1]


def solve_positive(matrix, rhs):
    a = [[F(x) for x in row] + [F(b)] for row, b in zip(matrix, rhs, strict=True)]
    for j, row in enumerate(a):
        assert row[j] > 0
        a[j] = scale(1/row[j], row)
        for i in range(len(a)):
            if i != j and a[i][j]:
                a[i] = sub(a[i], scale(a[i][j], a[j]))
    return tuple(row[-1] for row in a)


def independent(rows):
    """Select original independent rows by exact echelon reduction."""
    pivots = {}
    for row in rows:
        v = row
        for j, p in pivots.items():
            if v[j]:
                v = sub(v, scale(v[j], p))
        if any(v):
            j = next(i for i, x in enumerate(v) if x)
            pivots[j] = scale(F(1, v[j]), v)
            yield row


def lattice(side):
    sites = list(product(range(side), repeat=3))
    vol = len(sites)
    edges = list(product(range(3), sites))
    index = {e: k for k, e in enumerate(edges)}

    def head(s, i):
        return tuple((x+(i == j)) % side for j, x in enumerate(s))

    # d xi = xi_source - xi_target. Retain both parallel edges at side two.
    grad = [[(s == x) - (head(s, i) == x) for x in sites] for i, s in edges]
    curl = []
    for s, (i, j) in product(sites, combinations(range(3), 2)):
        row = [0] * len(edges)
        row[index[i, s]] = row[index[j, head(s, i)]] = 1
        row[index[i, head(s, j)]] = row[index[j, s]] = -1
        curl.append(row)
    const = [[int(i == j) for i, _ in edges] for j in range(3)]
    gauges = transpose(grad)
    assert not any(any(apply(curl, g)) for g in gauges + const)
    transverse = list(independent(curl))
    assert len(transverse) == 2*(vol-1)
    for t in transverse:
        assert not any(apply(gauges + const, t))
    lap = gram(gauges)
    # d_1^* d_1 + d_0 d_0^* is a copy of the vertex Laplacian per direction.
    cc, gg = gram(transpose(curl)), gram(grad)
    for i, j in product(range(len(edges)), repeat=2):
        target = lap[i % vol][j % vol] if i // vol == j // vol else 0
        assert cc[i][j] + gg[i][j] == target

    rooted = gram(gauges[1:])
    tree = det(rooted)
    # The rank-one addition gives eigenvalue one on the constant subspace.
    shifted = [[vol*x + 1 for x in row] for row in lap]
    assert det(shifted) == vol**vol * (vol*tree)
    assert det(gauges[1:] + const + transverse)**2 == tree * vol**3 * det(gram(transverse))
    # Project e_j, j != root, to mean zero. The squared volume factor is 1/V.
    projected = [[vol*(i == j)-1 for i in range(vol)] for j in range(1, vol)]
    assert det(gram(projected))*vol == vol**(2*(vol-1))
    for row, rooted_column in zip(projected, gauges[1:], strict=True):
        assert sum(row) == 0 and apply(grad, row) == scale(vol, rooted_column)

    # Compare two independently solved orthogonal projections onto ran(d/h).
    h = F(2, 7)
    field = tuple((k*k + 2*k + 1) % 13 - 6 for k in range(len(edges)))
    rhs = scale(h, apply(gauges, field))
    xi = (F(0),) + solve_positive(rooted, rhs[1:])
    centered = solve_positive(shifted, scale(vol, rhs))
    assert sum(centered) == 0
    assert centered == tuple(x - sum(xi)/vol for x in xi)
    part = scale(1/h, apply(grad, xi))
    assert part == scale(1/h, apply(grad, centered))
    rest = sub(field, part)
    assert 0 < norm2(part) < norm2(field) and not any(apply(gauges, rest))
    assert norm2(field) == norm2(part) + norm2(rest)
    return vol * tree


def spectrum(side, exact=None):
    waves = [4*sin(pi*k/side)**2 for k in range(side)]
    values = [x+y+z for x, y, z in product(waves, repeat=3)][1:]
    if exact is not None:
        assert isclose(prod(values), exact, rel_tol=2e-12)
    # A shell of max circular radius r has <= 24r^2+2 points,
    # each with mu >= 16r^2/L^2.
    assert fsum(1/u for u in values) <= 13 * side**3 / 16
    gap = min(2*asinh(sqrt(u)/2) for u in values)
    assert isclose(gap, 2*asinh(sin(pi/side)), rel_tol=2e-14)
    assert 2*sqrt(2) <= side*gap <= 2*pi
    # Invert the periodic time Laplacian in Fourier space, retaining the
    # exact finite-period correction to the infinite-line covariance.
    for mu in sorted(values)[::max(1, len(values)//13)]:
        omega = 2*asinh(sqrt(mu)/2)
        for period in (7, 12):
            raw = fsum(1/(mu + 4*sin(pi*j/period)**2) for j in range(period)) / period
            assert isclose(raw * tanh(period*omega/2), 1/(2*sinh(omega)), rel_tol=2e-13)


def stencil(side, angle):
    """One-axis shift. Keep the zero slot only in the periodic stencil."""
    step = 2*pi/side
    args = [step*i + angle/side for i in range(side)]
    squares = [sin(step*i/2)**2 for i in range(side)]
    periodic, errors, signed = [], [], []
    for j, k in product(range(side), repeat=2):
        t = [sin(u/2)**2 + squares[j] + squares[k] for u in args]
        line = [2*asinh(sqrt(v)) for v in t]
        for i, u in enumerate(args):
            approx = (-line[(i+2) % side] + 16*line[(i+1) % side] - 30*line[i]
                      + 16*line[i-1] - line[i-2]) / (12*step**2)
            periodic.append(approx)
            if i == j == k == 0:
                exact = 0.
            else:
                d = 2*sqrt(t[i]*(1+t[i]))
                exact = (cos(u) - sin(u)**2*(1+2*t[i])/d**2)/d
            signed.append(exact)
            errors.append(abs(exact-approx))
    # Numerical bounds for these six grids only. Summability in the proof
    # uses the fourth-order stencil error O(step^4 / |k|^5) away from zero.
    assert abs(fsum(periodic)) < 1e-9
    assert abs(fsum(signed)) <= fsum(errors) + 1e-9
    assert fsum(errors) < side
    return fsum(signed)/side


def shifted_dispersion(side):
    """Differentiate only the k != 0 modes. The omitted mode has a cusp."""
    k = [2*pi*j/side for j in range(side)]
    waves = [sin(u/2)**2 for u in k]

    def difference(angle):
        pairs = [(sin((u+angle/side)/2)**2, x) for u, x in zip(k, waves, strict=True)]
        return fsum(2*(asinh(sqrt(v+y+z)) - asinh(sqrt(x+y+z)))
                    for v, x in pairs for y, z in product(waves, repeat=2) if x+y+z)

    ratio = stencil(side, 0.)
    assert abs(ratio) < .32
    for shift_angle in (pi/2, pi):
        assert abs(stencil(side, shift_angle)) < .4
    estimates = []
    for a in (.2, .1):
        shift = difference(a)
        reversed_shift = difference(-a)
        assert abs(shift-reversed_shift) < 2e-10
        estimates.append(side*(shift+reversed_shift)/a**2)
        zero = 2*asinh(sin(a/(2*side)))
        assert side*(shift+zero) > .9*a
        assert abs(shift)*side < .2*a**2
    assert abs((4*estimates[1]-estimates[0])/3 - ratio) < 2e-6
    return ratio


def qmul(x, y):
    a, b, c, d = x
    p, q, r, s = y
    return (a*p-b*q-c*r-d*s, a*q+b*p+c*s-d*r,
            a*r-b*s+c*p+d*q, a*s+b*r-c*q+d*p)


def qexp(x):
    """Exponentiate a pure imaginary quaternion by even and odd Taylor sums."""
    r = -norm2(x)
    even = odd = c = sinc = Decimal(1)
    for k in range(1, 32):
        even = even * r / ((2*k-1)*(2*k))
        odd = odd * r / ((2*k)*(2*k+1))
        c, sinc = c + even, sinc + odd
    result = (c,) + scale(sinc, x)
    assert abs(norm2(result) - 1) < Decimal("1e-67")
    return result


def bracket(x, y):
    return tuple(2*(x[i]*y[j]-x[j]*y[i]) for i, j in ((1, 2), (2, 0), (0, 1)))


def temporal(x, y, start, end):
    half = Decimal(".5")
    a, v = sub(x, y), sub(start, end)
    m, w = scale(half, add(start, end)), scale(half, add(x, y))
    first = -dot(a, bracket(m, y))
    assert first == -dot(a, bracket(m, x))
    second = dot(v, bracket(m, w))
    target = (norm2(sub(a, v))/2, first + second)

    def chord(t):
        right = qmul(qmul(qexp(scale(t, start)), qexp(scale(t, y))), qexp(scale(-t, end)))
        return norm2(sub(qexp(scale(t, x)), right))/2

    def coefficients(t):
        pos, neg = chord(t), chord(-t)
        return ((pos+neg)/(2*t**2), (pos-neg)/(2*t**3))

    step = Decimal("1e-9")
    coarse, fine = coefficients(step), coefficients(step/2)
    actual = tuple((4*f-c)/3 for c, f in zip(coarse, fine, strict=True))
    for x0, x1 in zip(actual, target, strict=True):
        assert abs(x0 - x1) < Decimal("1e-31")
    # Count cases that detect either omitting the second term or replacing W by Y.
    wrong = first + dot(v, bracket(m, y))
    return min(abs(actual[1]-first), abs(actual[1]-wrong)) > Decimal(".0001")


def spatial(x, side, root):
    # U has Euclidean constant-mode coordinates. The Lie algebra element per
    # link is U/sqrt(V). Compute the spatial action directly by quaternion chords.
    h = root**3
    delta = root**2 / side
    vol = Decimal(side**3)
    size = h / delta.sqrt()
    assert abs(size**2 - root**4*side) < Decimal("1e-65")
    links = [qexp(scale(size / vol.sqrt(), v)) for v in x]
    pairs = list(combinations(range(3), 2))
    action = vol * sum(norm2(sub(qmul(links[i], links[j]), qmul(links[j], links[i])))
                       for i, j in pairs) / 2
    quartic = sum(norm2(bracket(x[i], x[j])) for i, j in pairs) / 2
    error = quartic - action/(delta*h**2)
    bound = sum(norm2(bracket(x[i], x[j]))*(norm2(x[i])+norm2(x[j]))
                for i, j in pairs) / 6
    assert 0 < error < delta**2 * bound
    assert error > Decimal(".99") * delta**2 * bound


def rational_powers():
    # h |log h|^2 <= C h^(5/6) -> 0 independently of L. Thus taking
    # R=max(L,|log h|^(1/3)) gives t=h R^6=max(h L^6,h |log h|^2) -> 0.
    # Write z=L/R <= 1. Substitute s=h^(2/3), delta=s/L, D=R^3 and V=L^3.
    # Each factor |log h| costs at most C h^(-1/12).
    def powers(h=0, r=0, ell=0, s=0, dim=0, vol=0, delta=0, logs=0):
        a = F(h) + F(2, 3)*(s + delta) - F(logs, 12)
        c = ell - delta + 3*vol
        b = r + c - 6*a + 3*dim
        return a, b, c  # t^a R^b z^c

    ratios = [
        powers(h=2, r=7, delta=-1),      # h^2 R^7 / delta
        powers(h=1, r=5, ell=1),         # h R^5 L
        powers(h=2, r=4, delta=-1),
        powers(h=2, r=6, delta=-1),
        powers(s=1, dim=1, ell=1),       # s D L
        powers(h=F(1, 2), ell=1),        # sqrt(h) L
        powers(s=1, vol=1, logs=1),      # s V |log h|
        powers(h=1, logs=2),             # h |log h|^2
    ]
    assert ratios == [(F(4, 3), 0, 1), (1, 0, 1), (F(4, 3), -3, 1),
                      (F(4, 3), -1, 1), (F(2, 3), 0, 1), (F(1, 2), -2, 1),
                      (F(7, 12), F(-1, 2), 3), (F(5, 6), -5, 0)]
    assert all(a > 0 and b <= 0 and c >= 0 for a, b, c in ratios)
    # One extra power of R at the first endpoint would fail this argument.
    assert powers(h=2, r=8, delta=-1)[1] == 1


if __name__ == "__main__":
    for length in (2, 3, 5, 8, 15, 32):
        spectrum(length, lattice(length) if length <= 3 else None)
        print(f"L={length}, fast curvature divided by L = {shifted_dispersion(length):.9f}")
    rational_powers()
    rng = Random(331307)
    with localcontext() as ctx:
        ctx.prec = 76

        def vector():
            return tuple(Decimal(rng.randrange(-8, 9))/8 for _ in range(3))

        discriminating = sum(temporal(vector(), vector(), vector(), vector()) for _ in range(32))
        assert discriminating >= 24
        triple = [vector() for _ in range(3)]
        for length, k in product((2, 3, 7, 19), (8, 16, 32)):
            spatial(triple, length, Decimal(1)/k)
    print("jointlevels: two exact torus decompositions, six spectra, 32 temporal chords "
          f"({discriminating} discriminating), 12 quartic scalings and eight exponent checks OK")
