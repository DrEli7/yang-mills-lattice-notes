"""Checks for single-link inequalities and information between Wilson cuts.

These checks verify identities, sample inequalities and finite graph reductions.
They do not reprove the external four-link certificates or continuum estimates.
"""

from itertools import combinations, product
from math import acosh, cos, log, pi, sinh, sqrt, tanh

import numpy as np
import sympy as sp
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.special import ndtri


if not __debug__:
    raise SystemExit("Run with assertions enabled, without -O.")


def symbolic_checks():
    r, z, m, k = sp.symbols("r z m k", real=True)
    a = 1 - z**2
    d, u = sp.Rational(2, 75), sp.Rational(2, 875)
    h = 3*u/5

    def zero(value):
        assert sp.cancel(value) == 0, value

    def quotient(dim, g):
        # psi = sqrt(A) F, g = d log(F)/dz, computed in the z coordinate.
        b = g - z/a
        return -a*(sp.diff(b, z) + b*b) + (dim*z-r*a)*b + (dim-1)/a

    zero(quotient(m, -r/(m+2)) - m - (m+1)*r*r*a/(m+2)**2)
    zero(quotient(3, -r/5+d*r**2*z+u*r**3*a) - 3 - 2*r*r/15
         + r**4*a*(h*a+(d*z+u*r*a)**2))
    assert h > d*d
    cap = sp.Rational(18, 5)
    assert 2/sp.Integer(15)-cap**2*(h+h*u*u*cap**2/(h-d*d)) > sp.Rational(113, 1000)
    v = r/(5*(r+sp.Rational(15, 2)))
    c = 1/sp.Integer(5)-v*z
    zero(quotient(3, -r*c)-3-5*v*r-(r*r*c*(1-c)-6*v*r)*a)
    zero(sp.Rational(4, 5)*(sp.Rational(1, 5)-v)-6*v/r)
    y = 1/(2*r)
    den = 1 + z + y
    zero(quotient(3, -1/den)-r-sp.Rational(1, 2)
         - 2*y*(1-z)/den**2-5*y/(2*den))

    # The drift removal in the angular and differentiated radial problems.
    f = sp.Function("f")(z)
    g = sp.exp(-r*z/2)*f
    conjugated = sp.exp(r*z/2)*(-a*sp.diff(g, z, 2)+(m*z-r*a)*sp.diff(g, z)
                                 + ((m-1)/a+k*r*z)*g)
    zero(conjugated + a*sp.diff(f, z, 2) - m*z*sp.diff(f, z)
         - ((m-1)/a + r*r*a/4+(k-m/2)*r*z)*f)

    # Heat equation in the axial coordinate and convex interval comparison.
    p, w = sp.diff(f, z), sp.diff(f, z, 2)
    heat = sp.diff(a*(w+p*p)-3*z*p, z, 2)
    zero(heat - a*sp.diff(w, z, 2) - (-7*z+2*a*p)*sp.diff(w, z)
         - (-8-8*z*p+2*a*w)*w+2*p*p)
    test = sp.exp(f/2)
    q = -a*sp.diff(test, z, 2) - (-4*z-a*p)*sp.diff(test, z)
    zero(q/test+2-2*z*p+a*w - (2+a*w/2+a*p*p/4))


def normal_transport():
    # Affine and quadratic convex potentials on [-1, 1].
    nodes, weights = np.polynomial.legendre.leggauss(80)
    x = np.linspace(-.993, .993, 200)

    def integral(lo, hi):
        radius = (hi - lo)/2
        mid = (hi + lo)/2
        z = np.asarray(mid)[..., None] + np.asarray(radius)[..., None]*nodes
        return radius*np.sum(weights*density(z), axis=-1)

    for slope, curve in product((-7, -1, 0, 3, 8), (0, 5, 30)):
        def density(y):
            return np.exp(slope*y - curve*y*y)

        mass = integral(-1, 1)
        tail = np.minimum(integral(-1, x), integral(x, 1))/mass
        speed = np.exp(-ndtri(tail)**2/2)*mass/(sqrt(2*pi)*density(x))
        assert np.all(speed**2 <= (2/log(2))*(1-x*x))


def heat_observation():
    # Periodized image expansion, with a linear tilt opposing the observation.
    theta = pi*(np.arange(4096)+.5)/4096
    bounds = []
    for s in (.25, .08, .025, .008, .002):
        density = np.zeros_like(theta)
        for j in range(-3, 4):
            y = theta + 2*pi*j
            density += y*np.exp((-y*y-pi*np.cos(theta)+pi*pi/4)/(4*s))
        weights = density*np.sin(theta)
        assert np.all(weights > 0)
        second = np.sum(weights*np.sin(theta)**2)/(3*np.sum(weights))
        bounds.append(1/second-1)
    assert np.all(np.diff(bounds) < 0) and 2 < bounds[-1] < 2.02
    return bounds[-1]


def lattice(n, length=4):
    dims = (n, length, length, length)
    sites = list(product(*(range(size) for size in dims)))
    ids = {site: i for i, site in enumerate(sites)}

    def advance(site, axis):
        return tuple((v+(a == axis)) % dims[a] for a, v in enumerate(site))

    def link(site, axis):
        return 4*ids[site]+axis

    def face(site, i, j):
        return (link(site, i), link(advance(site, i), j),
                link(advance(site, j), i), link(site, j))

    plaquettes = np.array([face(site, i, j) for site in sites
                           for i, j in combinations(range(4), 2)])
    total = 4*len(sites)
    incidence = sparse.csr_matrix((np.ones(plaquettes.size),
                                    (np.repeat(np.arange(len(plaquettes)), 4),
                                     plaquettes.ravel())),
                                   shape=(len(plaquettes), total))
    graph = incidence.T @ incidence - 6*sparse.eye(total)
    assert np.all(graph.data == 1)
    assert np.all(np.diff(graph.indptr) == 18)
    time = np.repeat([site[0] for site in sites], 4)
    return graph.tocsr(), plaquettes, time, sites


def solve(matrix, rhs):
    solution, info = cg(matrix, rhs, rtol=5e-14, maxiter=1000)
    assert info == 0
    np.testing.assert_allclose(matrix @ solution, rhs, atol=2e-11)
    return solution


def boundary_checks():
    cases = 0
    for n in (4, 6, 10, 16):
        h = n//2
        graph, faces, time, _ = lattice(n)
        spatial = np.arange(len(time)) % 4 != 0
        x = spatial & (time == 0)
        y = spatial & (time == h)
        b = ~(x | y)
        assert graph[x][:, y].nnz == 0
        assert np.all(np.asarray(graph[x][:, b].sum(axis=1)) == 6)
        if n >= 6:
            for cuts in ([0], [0, h]):
                adjacent = [(j+offset) % n for j in cuts for offset in (-1, 1)]
                assert len(set(adjacent)) == 2*len(cuts)
                pinned = spatial & np.isin(time, cuts)
                pinned |= ~spatial & np.isin(time, cuts + [(j-1) % n for j in cuts])
                counts = (~pinned)[faces].sum(axis=1)
                assert set(counts) == {0, 1, 4}
        else:
            # The two neighboring layer sets overlap. Do not use the
            # simultaneous gauge choice here.
            assert (0+1) % n == (h-1) % n

        for q, frac in product((sqrt(12), 4.), (.15, .51, .79, .97, 1.)):
            beta = frac*q/18
            coupling = beta*(q+6*beta)/(q-6*beta)
            if frac == 1:
                c, k = 2*coupling/h, h/(2*coupling)
                ratio = 1/n
            else:
                m = acosh((q-10*beta-2*coupling)/(2*coupling))
                c = 2*coupling*sinh(m)/sinh(h*m)
                k = tanh(h*m)/(2*coupling*sinh(m))
                ratio = sinh(m)/sinh(n*m)
            np.testing.assert_allclose(k*c*c, 4*coupling*ratio, rtol=1e-11)
            mat = q*sparse.eye(len(time), format="csr") - beta*graph
            v = y.astype(float)
            v[b] = solve(mat[b][:, b], beta*(graph @ v)[b])
            residual = mat @ v
            np.testing.assert_allclose(residual[x], -c, rtol=1e-9, atol=1e-13)
            np.testing.assert_allclose(residual[y], 1/k, rtol=1e-10)
            u = ~x
            z = np.zeros_like(v)
            z[u] = solve(mat[u][:, u], y[u].astype(float))
            np.testing.assert_allclose(z[y], k, rtol=1e-10)

            # Check the measured-layer defect and its failure when the
            # comparison matrix ceases to be positive definite.
            cut_strength = sqrt(6)
            diag = np.where(x | y, cut_strength, q)
            soft = sparse.diags(diag, format="csr") - beta*graph
            a = 1/k - (q-cut_strength)
            if a > c:
                response = solve(soft, y.astype(float))
                np.testing.assert_allclose(response[x], c/(a*a-c*c),
                                           rtol=1e-8, atol=2e-13)
                force = beta*(6*sparse.eye(len(time)) + graph)
                rhs = force @ y.astype(float)
                probe = force @ solve(soft, rhs)
                np.testing.assert_allclose(probe[x],
                                           (cut_strength+6*beta)**2*c/(a*a-c*c),
                                           rtol=1e-8, atol=2e-11)
            else:
                both = (x | y).astype(float)
                both[b] = solve(soft[b][:, b], beta*(graph @ both)[b])
                assert both @ (soft @ both) < 0
            cases += 1
    return cases


def multiply(q, r):
    a, b, c, d = q
    x, y, z, w = r
    return np.array([a*x-b*y-c*z-d*w, a*y+b*x+c*w-d*z,
                     a*z-b*w+c*x+d*y, a*w+b*z-c*y+d*x])


def inverse(q):
    return q*np.array([1., -1., -1., -1.])


def geodesic(q, v):
    angle = np.linalg.norm(v)
    return multiply(q, np.r_[cos(angle), np.sinc(angle/pi)*v])


def character(values):
    a, b, c, d = values
    return multiply(multiply(a, b), multiply(inverse(c), inverse(d)))[0]


def curvature_checks():
    _, faces, time, sites = lattice(4)
    spatial = np.arange(len(time)) % 4 != 0
    plaquettes = faces[(spatial & (time == 0))[faces].all(axis=1)]
    p = plaquettes[0]
    touching = plaquettes[np.any(np.isin(plaquettes, p), axis=1)]
    assert len(touching) == 13
    fields = np.zeros((len(time), 4))
    for i, site in enumerate(sites):
        for j in range(1, 4):
            fields[4*i+j, 0] = (-1)**sum(site[1:j])
    assert all(character(fields[face]) == -1 for face in plaquettes)
    delta = 2e-4
    moves = delta*np.eye(12)

    sign = fields[p[0], 0]
    for c in (.2, .5, .85):
        fields[p[0]] = sign*np.array([c, sqrt(1-c*c), 0., 0.])
        assert abs(np.linalg.norm(fields[p[0]])-1) < 1e-14

        def f(direction, full=False):
            links = fields.copy() if full else fields[p].copy()
            for j, velocity in enumerate(direction.reshape(4, 3)):
                links[p[j] if full else j] = geodesic(fields[p[j]], velocity)
            if full:
                return sum(character(links[face]) for face in touching)
            return character(links)

        grad = np.array([(f(a)-f(-a))/(2*delta) for a in moves])
        hessian = np.array([[(f(a+b)-f(a-b)-f(-a+b)+f(-a-b))/(4*delta**2)
                             for a in moves] for b in moves])
        np.testing.assert_allclose(grad @ grad, 4*(1-c*c), atol=1e-7)
        np.testing.assert_allclose(np.sum(hessian*hessian), 24*(1+c*c), atol=5e-6)
        np.testing.assert_allclose(grad @ hessian @ grad, 16*c*(1-c*c), atol=3e-6)
        second = (f(delta*grad, True)+f(-delta*grad, True)-2*f(grad*0, True))/delta**2
        np.testing.assert_allclose(second, (19*c+9)*(1-c*c), atol=4e-6)


def exterior_checks():
    _, faces, _, _ = lattice(6)
    p = faces[0]
    exterior = []
    for edge in p:
        others = [face for face in faces[1:] if edge in face]
        assert len(others) == 5
        for face in others:
            j = np.flatnonzero(face == edge)[0]
            exterior.append((face, face[(j+2) % 4]))
    for face, opposite in exterior:
        assert sum(opposite in other for other, _ in exterior) == 1
    assert len({opposite for _, opposite in exterior}) == 20
    v = sqrt(13/108)
    assert abs(2-sqrt(1+3*v*v)-5/6) < 1e-14


def entropy_checks():
    rng = np.random.default_rng(73195)
    nodes, weights = np.polynomial.legendre.leggauss(28)
    for d in (4, 8, 15):
        a = rng.uniform(.03, 1., (d, d)) + 3*np.eye(d)
        transfer = a @ a.T
        transfer /= np.linalg.eigvalsh(transfer)[-1]
        for h in (2, 3, 6):
            kernel = np.linalg.matrix_power(transfer, h)
            z = np.sum(kernel**2)
            joint = kernel**2/z
            p = joint.sum(axis=1)
            info = np.sum(joint*np.log(joint/np.outer(p, p)))
            assert log(z)-1e-12 <= info <= 2*log(np.trace(kernel))-log(z)+1e-12
            r = np.diag(kernel)/np.trace(kernel)
            assert np.all(joint <= np.outer(r, r)*np.trace(kernel)**2/z + 1e-13)
            assert 2*log(z)-log(np.sum((kernel @ kernel)**2)) <= 2*info+1e-12

        # A non-affine log density tests the integration triangle, where the
        # two derivatives need not be equal or evaluated at the same law.
        abc = rng.standard_normal((3, d))*.6

        def law(t):
            logp = abc[0]+t*abc[1]+t*t*abc[2]
            exp_p = np.exp(logp)
            return exp_p/exp_p.sum()

        def derivative(t):
            return abc[1]+2*t*abc[2]

        rel = np.sum(law(1)*np.log(law(1)/law(0)))
        integral = 0.
        for r, rw in zip((nodes+1)/2, weights/2):
            for t, tw in zip(r+(nodes+1)*(1-r)/2, weights*(1-r)/2):
                p = law(t)
                x, y = derivative(r), derivative(t)
                integral += rw*tw*(np.dot(p, x*y)-np.dot(p, x)*np.dot(p, y))
        np.testing.assert_allclose(integral, rel, atol=2e-13)


if __name__ == "__main__":
    symbolic_checks()
    normal_transport()
    upper = heat_observation()
    cases = boundary_checks()
    curvature_checks()
    exterior_checks()
    entropy_checks()
    print("Angular, radial, posterior heat and interval identities checked.")
    print(f"Transverse Rayleigh quotient at heat time .002: {upper:.8f}")
    print(f"Checked {cases} graph comparisons, including critical and rejected cases.")
    print("Curvature, exterior geometry, entropy path and trace checks passed.")
