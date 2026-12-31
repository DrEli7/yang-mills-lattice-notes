"""Finite four-dimensional SU(2) checks for small-action critical fields.

Run with python -B checks/criticalgauge/check_criticalgauge.py. Standard library only.
The calculations use Hamilton quaternions for the defining representation.
"""

from itertools import combinations, product
from math import atan2, cos, fsum, isclose, pi, sin, sqrt
from random import Random


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


AXES = range(4)
FORMS = [tuple(combinations(AXES, r)) for r in range(5)]
ONE = (1., 0., 0., 0.)
ZERO = (0., 0., 0.)
II = (0., 1., 0., 0.)
JJ = (0., 0., 1., 0.)


def close(a, b, tol=2e-10):
    assert isclose(a, b, abs_tol=tol, rel_tol=tol), (a, b)


def times(x, c):
    return tuple(c*v for v in x)


def plus(x, y):
    return tuple(a+b for a, b in zip(x, y, strict=True))


def diff(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def length(x):
    return sqrt(dot(x, x))


def mul(x, y):
    a, b, c, d = x
    e, f, g, h = y
    return (a*e-b*f-c*g-d*h, a*f+b*e+c*h-d*g,
            a*g-b*h+c*e+d*f, a*h+b*g-c*f+d*e)


def chain(*factors):
    result = ONE
    for u in factors:
        result = mul(result, u)
    return result


def star(x):
    a, b, c, d = x
    return a, -b, -c, -d


def expq(x):
    r = length(x)
    return (cos(r),) + times(x, sin(r)/r if r else 1.)


def logq(u):
    x = u[1:]
    r = length(x)
    assert r or u[0] > 0
    return times(x, atan2(r, u[0])/r if r else 1.)


def adj(u, x):
    return chain(u, (0.,) + x, star(u))[1:]


def inner(a, b):
    assert a.keys() == b.keys()
    return fsum(dot(x, b[k]) for k, x in a.items())


def distance(a, b):
    assert a.keys() == b.keys()
    return sqrt(fsum(length(diff(x, b[k]))**2 for k, x in a.items()))


class Torus:
    def __init__(self, side, twisted):
        self.side = side
        self.sites = tuple(product(range(side), repeat=4))
        self.edges = tuple(product(self.sites, AXES))
        self.up = {(x, i): tuple((v+(j == i)) % side for j, v in enumerate(x))
                   for x, i in self.edges}
        self.down = {(y, i): x for (x, i), y in self.up.items()}
        self.sign = {(x, ij): (-1 if twisted and ij == (0, 1) and
                               x[0] == x[1] == side-1 else 1)
                     for x, ij in product(self.sites, FORMS[2])}

    def faces(self, links, derivative=False):
        """Include the central sign in each face, including its derivative."""
        faces = {}
        force = {(x, (i,)): ZERO for x, i in self.edges}
        for (x, (i, j)), sign in self.sign.items():
            edges = ((x, i), (self.up[x, i], j), (self.up[x, j], i), (x, j))
            a, b, c, d = (links[e] for e in edges)
            loop = a, b, star(c), star(d)
            faces[x, (i, j)] = times(chain(*loop), sign)
            if derivative:
                # Insert the generator before a forward edge or after a
                # backward edge, rotating the product inside the trace.
                for (y, axis), slot, s in zip(edges, (0, 1, 3, 0), (1, 1, -1, -1), strict=True):
                    cyclic = chain(*loop[slot:], *loop[:slot])
                    k = y, (axis,)
                    force[k] = plus(force[k], times(cyclic[1:], sign*s))
        return faces, force

    def d(self, links, form, r):
        # Forward covariant difference, wedged on the left.
        out = {}
        for x, indices in product(self.sites, FORMS[r+1]):
            value = ZERO
            for p, i in enumerate(indices):
                rest = indices[:p] + indices[p+1:]
                shifted = adj(links[x, i], form[self.up[x, i], rest])
                value = plus(value, times(diff(shifted, form[x, rest]), (-1)**p))
            out[x, indices] = value
        return out

    def cod(self, links, form, r):
        out = {}
        for x, indices in product(self.sites, FORMS[r-1]):
            value = ZERO
            for i in AXES:
                if i in indices:
                    continue
                y = self.down[x, i]
                full = tuple(sorted(indices + (i,)))
                shifted = adj(star(links[y, i]), form[y, full])
                value = plus(value, times(diff(shifted, form[x, full]), (-1)**full.index(i)))
            out[x, indices] = value
        return out

    def cube(self, links, faces, residual):
        """Compare the two sequences of swaps from ijk to kji."""
        def transported(p, axes):
            u = links[x, p]
            return chain(u, faces[self.up[x, p], axes], star(u))

        for (x, (i, j, k)), error in residual.items():
            left = faces[x, (i, j)], transported(j, (i, k)), faces[x, (j, k)]
            right = transported(i, (j, k)), faces[x, (i, k)], transported(k, (i, j))
            assert length(diff(chain(*left), chain(*right))) < 3e-14
            # The two second-order Taylor remainders cost at most 3/2
            # times the sum of the six squared log lengths.
            squared = sum(length(logq(q))**2 for q in left + right)
            assert length(error) <= 1.5*squared + 1e-13


def action(faces):
    return .5*fsum(length(diff(q, ONE))**2 for q in faces.values())


def perturb(links, form, t):
    return {(x, i): mul(expq(times(form[x, (i,)], t)), u) for (x, i), u in links.items()}


def random_form(grid, r, rng):
    return {k: tuple(rng.uniform(-.5, .5) for _ in range(3))
            for k in product(grid.sites, FORMS[r])}


def flat_hodge(grid, links, rng):
    """Exact adjoint shifts with two anticommuting fundamental seam matrices."""
    for degree in (1, 2):
        form = random_form(grid, degree, rng)
        curl = grid.d(links, form, degree)
        div = grid.cod(links, form, degree)
        lhs = grid.d(links, div, degree-1)
        rhs = grid.cod(links, curl, degree+1)
        assert max(map(length, grid.d(links, curl, degree+1).values())) < 1e-14
        kato = 0.
        for (x, indices), v in form.items():
            lap = ZERO
            for i in AXES:
                y = grid.down[x, i]
                forward = adj(links[x, i], form[grid.up[x, i], indices])
                backward = adj(star(links[y, i]), form[y, indices])
                lap = plus(lap, diff(times(v, 2), plus(forward, backward)))
                kato += (length(v)-length(forward))**2
            assert length(diff(lap, plus(lhs[x, indices], rhs[x, indices]))) < 2e-14
        energy = inner(curl, curl) + inner(div, div)
        close(energy, inner(form, lhs) + inner(form, rhs))
        assert 0 < kato < energy

    # Color i is fixed along the first seam and flips across the second.
    theta = pi/grid.side
    wave = {(x, ()): (cos(theta*x[1]), 0., 0.) for x in grid.sites}
    lap = grid.cod(links, grid.d(links, wave, 0), 1)
    eigen = {k: times(v, 4*sin(theta/2)**2) for k, v in wave.items()}
    assert distance(lap, eigen) < 1e-12


def twisted_tests():
    grid = Torus(3, True)
    generators = II, JJ, ONE, ONE
    links = {(x, i): generators[i] if x[i] == grid.side-1 else ONE for x, i in grid.edges}
    trivial = {key: ONE for key in links}
    assert action(grid.faces(links)[0]) == 0
    assert action(Torus(grid.side, False).faces(links)[0]) == 2*grid.side**2
    rng = Random(134852)
    flat_hodge(grid, links, rng)
    field, probe = (random_form(grid, 1, rng) for _ in range(2))
    linear = grid.d(links, field, 1)
    wrong = grid.d(trivial, field, 1)
    assert distance(linear, wrong) > 1.
    errors = []
    for t in (.02, .01, .005):
        u = perturb(links, field, t)
        faces, force = grid.faces(u, True)
        logs = {k: logq(q) for k, q in faces.items()}
        imaginary = {k: q[1:] for k, q in faces.items()}
        predicted = grid.cod(u, imaginary, 2)
        assert distance(force, predicted) < 1e-13
        residual = grid.d(u, logs, 2)
        grid.cube(u, faces, residual)
        # Vary all links and differentiate the full chord action directly.
        def evaluate(s):
            return action(grid.faces(perturb(u, probe, s))[0])

        step = 2e-6
        close((evaluate(step)-evaluate(-step))/(2*step), inner(force, probe), 3e-9)
        close(inner(probe, predicted), inner(grid.d(u, probe, 1), imaginary))
        linear_error = distance(logs, {k: times(v, t) for k, v in linear.items()})
        naive = grid.d(trivial, logs, 2)
        errors.append((linear_error, sqrt(inner(residual, residual)),
                       distance(force, grid.cod(u, logs, 2)), sqrt(inner(naive, naive))))
    # Dropping the adjoint transport incorrectly leaves a first-order residual.
    for series, power in zip(zip(*errors, strict=True), (2, 2, 3, 1), strict=True):
        assert min(series) > 1e-10
        for a, b in zip(series, series[1:]):
            close(a/b, 2**power, .025)

    # A site gauge transformation rotates the logs and forces at their origins.
    g = {x: expq(v) for (x, _), v in random_form(grid, 0, rng).items()}
    transformed = {(x, i): chain(g[x], a, star(g[grid.up[x, i]])) for (x, i), a in u.items()}
    new, grad = grid.faces(transformed, True)
    close(action(new), action(faces))
    for (x, ij), q in new.items():
        assert length(diff(logq(q), adj(g[x], logs[x, ij]))) < 1e-13
    assert distance(grad, {(x, i): adj(g[x], v) for (x, i), v in force.items()}) < 1e-12


def abelian(angle):
    return cos(angle), sin(angle), 0., 0.


def sharp_gradient(side):
    # Two noncommuting constant directions. Compute the force on every
    # link separately before checking the dimension-free normalized ratio.
    grid = Torus(side, False)
    for tau in (.21, .081, .013):
        a = tau/side
        values = (expq((a, 0., 0.)), expq((0., a, 0.)), ONE, ONE)
        links = {(x, i): values[i] for x, i in grid.edges}
        faces, force = grid.faces(links, True)
        energy = action(faces)
        norm = sqrt(inner(force, force))
        close(energy/(side*sin(a))**4, 2.)
        close(norm/(side**2 * sin(a)**3 * cos(a)), 4*sqrt(2))
        close(side*norm/energy**.75, 2**1.75*cos(a))


def exact_examples(side):
    grid = Torus(side, False)
    # Quantized uniform flux in one plane. The second direction has a
    # compensating seam, including the corner where both coordinates wrap.
    angle = 2*pi/side**2
    links = {}
    for x, i in grid.edges:
        if i == 0:
            links[x, i] = abelian(-angle*x[1])
        elif i == 1 and x[1] == side-1:
            links[x, i] = abelian(side*angle*x[0])
        else:
            links[x, i] = ONE
    faces, force = grid.faces(links, True)
    for (_, ij), q in faces.items():
        target = abelian(angle) if ij == (0, 1) else ONE
        assert length(diff(q, target)) < 1e-14
    assert max(map(length, force.values())) < 1e-13
    close(action(faces), 2*side**4 * sin(pi/side**2)**2)
    assert action(faces) > 0

    # A varying straight holonomy. These are distances to the trivial field
    # in this gauge. No minimization over site transformations is assumed.
    tau = .03
    links = {(x, i): abelian(tau*sin(2*pi*x[1]/side)/side) if i == 0 else ONE
             for x, i in grid.edges}
    radii = [length(logq(q)) for q in links.values()]
    close(sqrt(fsum(r*r for r in radii)), tau*side/sqrt(2))
    close(fsum(r**4 for r in radii), tau**4*(.5 if side == 4 else 3/8), 1e-16)
    for x in grid.sites:
        y, winding = x, ONE
        for _ in range(side):
            winding = mul(winding, links[y, 0])
            y = grid.up[y, 0]
        assert y == x
        assert length(diff(winding, abelian(tau*sin(2*pi*x[1]/side)))) < 1e-14
    faces, force = grid.faces(links, True)
    quadratic = tau**2*side**2*sin(pi/side)**2
    assert (1-tau**2/side**2)*quadratic < action(faces) < quadratic
    assert max(map(length, force.values())) > 1e-5
    # All parallel windings of any untwisted flat field share one conjugacy
    # angle. The variance lower bounds the mean squared mismatch to any such
    # angle. Holder along a loop contributes a factor L^(1-p).
    angles = [abs(sin(2*pi*j/side)) for j in range(side)]
    mean = fsum(angles)/side
    variance = fsum((x-mean)**2 for x in angles)/side
    variance_sq = fsum((x*x-.5)**2 for x in angles)/side
    assert variance + 1e-14 >= variance_sq/4 >= 1/32 - 1e-14
    for p in (2, 4):
        lower = side**(4-p)*tau**p * variance**(p/2)
        assert 0 < lower < fsum(r**p for r in radii)


if __name__ == "__main__":
    twisted_tests()
    for length_side in (3, 4):
        exact_examples(length_side)
        sharp_gradient(length_side)
    uniform = [2*n**4 * sin(pi/n**2)**2 for n in (3, 4, 8, 16, 32, 64)]
    assert all(x < y for x, y in zip(uniform, uniform[1:]))
    assert 0 < 2*pi**2 - uniform[-1] < 4e-6
    print("criticalgauge: twisted SU(2) Hodge and Kato checks, 972 cube identities, "
          "three Wilson derivatives, gauge covariance, flux, windings and six gradient ratios OK")
