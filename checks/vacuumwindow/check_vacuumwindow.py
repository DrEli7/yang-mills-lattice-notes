"""Finite checks for locating the Wilson vacuum using two spatial cuts.

Run with python -B checks/vacuumwindow/check_vacuumwindow.py. Standard library only.
These local SU(2) and scalar-grid examples do not prove a uniform norm bound.
"""

from itertools import product
from math import asinh, cos, exp, expm1, fsum, isclose, log, pi, sin, sqrt
from random import Random


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


ROOT = (0, 0, 0)
ONE = (1., 0., 0., 0.)
BASIS = tuple(tuple(float(i == j) for j in range(3)) for i in range(3))


def close(x, y, tol=1e-10):
    assert isclose(x, y, abs_tol=tol, rel_tol=tol), (x, y)


def scaled(x, s):
    return tuple(s*v for v in x)


def add(x, y):
    return tuple(a+b for a, b in zip(x, y, strict=True))


def inner(x, y):
    return fsum(a*b for a, b in zip(x, y, strict=True))


def average(xs):
    return tuple(fsum(col)/len(xs) for col in zip(*xs, strict=True))


def distance(xs, ys):
    return sqrt(fsum((a-b)**2 for x, y in zip(xs, ys, strict=True)
                     for a, b in zip(x, y, strict=True)))


def mul(x, y):
    a, b, c, d = x
    e, f, g, h = y
    return (a*e-b*f-c*g-d*h, a*f+b*e+c*h-d*g,
            a*g-b*h+c*e+d*f, a*h+b*g-c*f+d*e)


def star(q):
    a, b, c, d = q
    return a, -b, -c, -d


def conjugate(q, x):
    return mul(mul(q, x), star(q))


def expq(v):
    r = sqrt(inner(v, v))
    return (cos(r),) + scaled(v, sin(r)/r if r else 1.)


def random_axis_vector(rng):
    return tuple(rng.uniform(-1., 1.) for _ in range(3))


def slice_check(side, seed):
    """Average three straight windings in a frame transported from one root."""
    rng = Random(seed)
    axes = range(3)
    sites = tuple(product(range(side), repeat=3))
    edges = tuple(product(sites, axes))
    up = {(x, i): tuple((v+(i == j)) % side for j, v in enumerate(x)) for x, i in edges}

    def path(x, word):
        entries = []
        for i in word:
            entries.append((x, i))
            x = up[x, i]
        return entries, x

    trees = {}
    loops = {}
    for x in sites:
        trees[x], y = path(ROOT, (i for i in axes for _ in range(x[i])))
        assert y == x and all(v[i] < side-1 for v, i in trees[x])
        for i in axes:
            loops[x, i], y = path(x, [i]*side)
            assert y == x

    # The seam factors are central. The constant Lie algebra links point
    # along the third quaternion axis. Perturb every link before exponentiation.
    theta = (.37, -.68, .49)
    signs = (-1, 1, -1)
    goal = [scaled(expq((0., 0., theta[i])), signs[i]) for i in axes]
    du = {edge: random_axis_vector(rng) for edge in edges}

    def links(t):
        return {(x, i): scaled(expq(add((0., 0., theta[i]/side), scaled(du[x, i], t))),
                               signs[i] if x[i] == side-1 else 1)
                for x, i in edges}

    def observable(field):
        def transport(route):
            q = ONE
            for edge in route:
                q = mul(q, field[edge])
            return q

        frames = {x: transport(trees[x]) for x in sites}
        return [average([conjugate(frames[x], transport(loops[x, i])) for x in sites])
                for i in axes]

    field = links(.18)
    gauge = {x: expq(random_axis_vector(rng)) for x in sites}
    rotated = {(x, i): mul(mul(gauge[x], u), star(gauge[up[x, i]]))
               for (x, i), u in field.items()}
    original = observable(field)
    expected = [conjugate(gauge[ROOT], y) for y in original]
    assert distance(observable(rotated), expected) < 1e-12
    assert distance(original, expected) > .01
    base = links(0.)
    assert distance(observable(base), goal) < 1e-12

    # d exp(A+t v) exp(-A) at zero averages rotations of v by 2s|A|.
    velocities = {}
    for edge, (x, y, z) in du.items():
        angle = 2*theta[edge[1]]/side
        c, s = sin(angle)/angle, (1-cos(angle))/angle
        velocities[edge] = (0., c*x-s*y, s*x+c*y, z)

    def derivative(route):
        prefix, v = ONE, (0.,)*4
        for edge in route:
            v = add(v, conjugate(prefix, velocities[edge]))
            prefix = mul(prefix, base[edge])
        return prefix, v

    data = {x: derivative(trees[x]) for x in sites}
    common = average([v for _, v in data.values()])
    assert abs(common[0]) < 1e-13
    linear = []
    for i in axes:
        terms = []
        for x in sites:
            w, v = derivative(loops[x, i])
            terms.append(conjugate(data[x][0], mul(v, w)))
        linear.append(average(terms))
    errors, uncorrected = [], []
    for t in (.001, .0005, .00025, .000125):
        values = observable(links(t))
        predicted = [add(q, scaled(v, t)) for q, v in zip(goal, linear, strict=True)]
        remove = expq(scaled(common[1:], -t))
        errors.append(distance([conjugate(remove, y) for y in values], predicted))
        uncorrected.append(distance(values, predicted))
    assert errors[-1] < .01*uncorrected[-1]
    assert all(3.94 < a/b < 4.06 for a, b in zip(errors, errors[1:]))
    assert all(1.94 < a/b < 2.06 for a, b in zip(uncorrected, uncorrected[1:]))


def transpose(a):
    return list(zip(*a, strict=True))


def mm(a, b):
    cols = transpose(b)
    return [[inner(row, col) for col in cols] for row in a]


def gram(a, shift=0.):
    return [[v + shift*(i == j) for j, v in enumerate(row)]
            for i, row in enumerate(mm(transpose(a), a))]


def eliminate(a, rhs):
    """Positive definite matrix, return determinant and X solving a X = rhs."""
    d = len(a)
    rows = [list(x)+list(y) for x, y in zip(a, rhs, strict=True)]
    det = 1.
    for j in range(d):
        pivot = rows[j][j]
        assert pivot > 0
        det *= pivot
        rows[j] = scaled(rows[j], 1/pivot)
        for i in range(d):
            if i != j:
                rows[i] = add(rows[i], scaled(rows[j], -rows[i][j]))
    return det, [row[d:] for row in rows]


def det(a):
    return eliminate(a, [[] for _ in a])[0]


def orbit_checks():
    # Dimensions of the common stabilizer algebra are 3, 1 and 0.
    rng = Random(209)
    cases = [[(0.,)*3]*3, [(a, 0., 0.) for a in (.2, -.6, .9)]]
    cases.extend([[random_axis_vector(rng) for _ in range(3)] for _ in range(10)])
    count = 0
    for angles in cases:
        s, linear = [], []
        for a in angles:
            q = expq(a)
            s.extend(transpose([add(v, scaled(conjugate(q, (0.,)+v)[1:], -1))
                                for v in BASIS]))
            linear.extend(transpose([scaled(mul((0.,)+a, (0.,)+v)[1:], 2.) for v in BASIS]))
        for h in (.03, .15, 1.):
            d, solution = eliminate(gram(s, h*h), transpose(s))
            optimum = [scaled(row, -1) for row in solution]
            bound = h**6 / d
            weaker = h**6 / det(gram(linear, h*h))
            assert bound >= weaker*(1-1e-12)
            for trial in range(5):
                x = optimum if trial == 0 else [[rng.uniform(-1., 1.) for _ in range(9)]
                                                for _ in range(3)]
                top = [[v + (i == j) for j, v in enumerate(row)]
                       for i, row in enumerate(mm(s, x))]
                value = det(gram(top + [scaled(row, h) for row in x]))
                assert value/bound >= 1-1e-9
                if not trial:
                    close(value/bound, 1., 1e-9)
                else:
                    assert value > bound
                count += 1
    return count


def determinant_checks():
    """Compare a direct shifted four-grid with its temporal root product."""
    count = 0
    zero = (0.,)*4
    for side in (3, 4, 6):
        for ratio in (2, 6, 10):
            n = ratio*side
            for angles in (zero, (0., 0., 0., .7), (.5, -.9, .123, 0.), (pi, .14, 0., -.21)):
                def modes(size, theta):
                    return [4*sin((2*pi*j+theta)/(2*size))**2 for j in range(size)]

                temporal = modes(n, angles[3])
                spatial = [fsum(x) for x in product(*(modes(side, a) for a in angles[:3]))]
                freqs = [2*asinh(sqrt(r)/2) for r in spatial]
                energy = fsum(freqs)
                if angles == zero:
                    reference = energy
                elif any(angles[:3]):
                    assert energy > reference
                else:
                    close(energy, reference)

                # The exact unshifted zero eigenvalue is removed. Also test
                # removing the original constant slot when it has moved.
                factors = [expm1(-n*w)**2 + 4*exp(-n*w)*sin(angles[3]/2)**2
                           for w in freqs]
                if angles == zero:
                    factors[0] = n*n
                direct = fsum(log(s+t) for s in spatial for t in temporal if s+t)
                root = n*energy + fsum(log(r) for r in factors)
                close(direct, root, 5e-13)
                if angles != zero:
                    omitted = fsum(log(s+t) for i, s in enumerate(spatial)
                                   for j, t in enumerate(temporal) if i or j)
                    close(omitted, root-log(spatial[0]+temporal[0]), 5e-13)
                # A diagnostic lower bound for the product off the nearest
                # spatial slot, for this list of grids and angles alone.
                assert fsum(log(r) for r in factors[1:]) > -.1
                count += 1
    return count


if __name__ == "__main__":
    for size in (3, 4, 5):
        slice_check(size, size+90)
    orbits = orbit_checks()
    grids = determinant_checks()
    print(f"vacuumwindow: three SU(2) slice expansions, {orbits} orbit determinants, "
          f"{grids} shifted four-grids OK")
