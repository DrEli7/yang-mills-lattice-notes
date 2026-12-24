"""Finite checks for the ordered SU(2) Wilson surface. Run without -O."""

from fractions import Fraction as Q
from math import pi
from itertools import combinations

import numpy as np


IDENTITY = np.eye(2, dtype=complex)
UNITS = np.array([[[1j, 0], [0, -1j]], [[0, 1], [-1, 0]], [[0, 1j], [1j, 0]]])
E1, E2, E3 = np.eye(3)
MODES = np.array([[1, 0, -1], [1, -1, 1]])
W = np.array([0.5, 1, 0.5])
FIELD = MODES[0, :, None] * E1 + MODES[1, :, None] * E2
RNG = np.random.default_rng(647520)


def close(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def dagger(u):
    return u.conj().swapaxes(-1, -2)


def expq(x):
    """Exponential of an imaginary quaternion, in complex matrix coordinates."""
    norm = np.linalg.norm(x, axis=-1)
    imag = np.einsum("...j,jab->...ab", x, UNITS)
    return (np.cos(norm)[..., None, None] * IDENTITY
            + np.sinc(norm / pi)[..., None, None] * imag)


def imagq(u):
    return 0.5 * np.einsum("...ab,jab->...j", u, UNITS.conj()).real


def angle(u):
    re = 0.5 * np.trace(u, axis1=-2, axis2=-1).real
    return np.arctan2(np.linalg.norm(imagq(u), axis=-1), re)


def cost(u):
    return np.sum(np.abs(u - IDENTITY)**2, axis=(-1, -2)) / 4


def f(a):
    return 2 * np.sin(a / 2)**2


def exact_checks():
    # Integral of x^4 (1-x)^4 / (1+x^2) on [0,1] equals 22/7 - pi.
    coefficients = [0, 0, 0, 0, 1, -4, 6, -4, 1]
    integral = Q(0)
    while len(coefficients) > 2:
        degree = len(coefficients) - 3
        c = coefficients.pop()
        coefficients[degree] -= c
        integral += Q(c, degree + 1)
    assert coefficients == [-4, 0] and integral == Q(22, 7)
    assert 4 * sum(Q((-1)**k, 2*k + 1) for k in range(8)) > 3
    assert Q(7, 5)**2 < 2 and 1 + Q(7, 5) > 3 * integral / 4
    assert Q(1, 2) - Q(1, 48) > Q(5, 14)
    assert Q(7, 8) == 1 - Q(1, 8)
    for k, mode in enumerate(((1, 0, -1), (1, -1, 1))):
        wt = (Q(1, 2), Q(1), Q(1, 2))
        assert sum(w*x for w, x in zip(wt, mode)) == 0
        norm = sum(w*x*x for w, x in zip(wt, mode))
        grad2 = sum((x-y)**2 for x, y in zip(mode, mode[1:]))
        assert norm == k+1 and grad2 == 2*(k+1)*norm
        transverse_lower = (2*norm*Q(1, 2))**2 / (4*Q(grad2, 8))
        longitudinal_upper = norm / (8*Q(7, 8))
        assert transverse_lower >= norm / 2 > longitudinal_upper
    print("Rational angle bounds and both polarization margins verified.")


def profile(n=16):
    # Solve the finite scalar Euler equations with a_n = 0.
    a = 0.3 * 0.1**np.arange(n)
    for _ in range(8):
        steps = -np.diff(np.r_[pi, a, 0]) / 4
        gradient = np.sin(a) + np.diff(np.sin(steps)) / 2
        weights = np.cos(steps) / 8
        diag = np.cos(a) + weights[:-1] + weights[1:]
        above = np.diag(-weights[1:-1], 1)
        a -= np.linalg.solve(np.diag(diag) + above + above.T, gradient)
    steps = -np.diff(np.r_[pi, a, 0]) / 4
    residual = np.sin(a) + np.diff(np.sin(steps)) / 2
    assert np.max(abs(residual)) < 1e-14
    assert np.all(a > 0) and a[0] < 0.5
    assert np.all(a[1:] < pi / 16 * a[:-1])
    close(a[:2], [0.297298603, 0.0300168309], 5e-9)
    print(f"Finite profile a0={a[0]:.10g}, a1={a[1]:.10g}, "
          f"maximum Euler residual {np.max(abs(residual)):.3g}.")
    return a


def cell(v, b, exterior):
    """v[m,t,e] follows the four cyclic edges. b[m,t,p] is a time link."""
    face = -v[:, :, 0] @ v[:, :, 1] @ v[:, :, 2] @ v[:, :, 3]
    mixed = v[:, :-1] @ np.roll(b, -1, axis=2) @ dagger(v[:, 1:]) @ dagger(b)
    vp = np.concatenate((np.broadcast_to(exterior[:, None], v[:1].shape), v[:-1]))
    bp = np.concatenate((np.broadcast_to(IDENTITY, b[:1].shape), b[:-1]))
    normal = v @ dagger(vp)
    rest = 0.5*cost(mixed).sum(axis=(1, 2)) + 0.25*cost(b @ dagger(bp)).sum(axis=(1, 2))
    energy = (cost(face) + 0.5*cost(normal).sum(axis=2)) @ W + rest
    return energy, angle(face), angle(normal), rest


def base_geometry(a, n):
    prev = np.r_[pi, a[:n-1]]
    eta = (prev - a[:n]) / 4
    p = np.sin((a[:n] - a[1:n+1]) / 4) / 2
    trial = W.sum() * (f(a[:n]) + 2*f(eta))
    return eta, p, trial


def remainders(v, b, a):
    n = len(v)
    eta, p, trial = base_geometry(a, n)
    energy, angles, increments, rest = cell(v, b, np.broadcast_to(IDENTITY, (3, 2, 2)))
    correction = p * ((angles - a[:n, None]) @ W)
    direct = np.cumsum(energy - trial) + correction
    angle_defect = (f(angles) - f(a[:n, None])
                    - np.sin(a[:n, None]) * (angles - a[:n, None]))
    ref = eta[:, None, None]
    step_defect = f(increments) - f(ref) - np.sin(ref)*(increments-ref)
    previous = np.vstack([np.full(3, pi), angles[:-1]])
    surplus = increments.sum(axis=2) - previous + angles
    layers = (angle_defect + 0.5*step_defect.sum(axis=2)
              + 0.5*np.sin(eta[:, None])*surplus) @ W + rest
    for term in (angle_defect, step_defect, surplus, layers):
        assert term.min() > -2e-14
    close(np.cumsum(layers), direct, 5e-13)
    return direct, correction


def random_cells(a):
    for _ in range(32):
        v = expq(RNG.normal(size=(7, 3, 4, 3)))
        b = expq(RNG.normal(size=(7, 2, 4, 3)))
        r, correction = remainders(v, b, a)
        assert np.all(np.diff(r) >= 0)
        assert abs(2 * correction[0]) > 1e-3  # opposite endpoint sign would fail
        for shift in range(1, 4):
            vv, bb = (np.roll(u, shift, axis=2) for u in (v, b))
            close(remainders(vv, bb, a)[0], r)
    print("Nonnegative remainder and cyclic invariance checked on 32 seven-layer cells.")


def quadratic_checks(a):
    n = 3
    eta, _, _ = base_geometry(a, n)
    v = (pi - a[:n]) / 4
    sine = np.sin(v)
    dz_weight = sine * np.r_[0, sine[:-1]]
    u = np.array((1.0, 2.0, -3.0)) / np.sqrt(14)
    step = 2**-14

    def diff(x):
        return np.diff(x, axis=0, prepend=np.zeros_like(x[:1]))

    def sample(alpha, z, y, h, eps):
        direction = u + eps*z
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        angles = v[:, None] - eps*alpha/4
        horizontal = expq(angles[..., None] * direction)
        v_all = np.repeat(horizontal[:, :, None], 4, axis=2)
        b_all = np.repeat(expq(eps*y)[:, :, None], 4, axis=2)
        rema = remainders(v_all, b_all, a)[0][-1]
        obs = 2 * np.sum(W[:, None]*h*imagq(horizontal[0]))
        return np.array([rema, obs])

    errors = []
    for _ in range(24):
        alpha = RNG.normal(size=(n, 3))
        z = np.cross(RNG.normal(size=(n, 3, 3)), u)
        y = RNG.normal(size=(n, 2, 3))
        da = np.diff(alpha, axis=1)
        rotation = -np.diff(z, axis=1) + 2*np.cross(u, y)
        radial = (0.5*np.cos(a[:n, None])*alpha**2
                  + np.cos(eta[:, None])*diff(alpha)**2/16)
        angular = dz_weight[:, None]*(diff(z)**2).sum(axis=2)
        q = ((radial + angular) @ W).sum()
        q += (da**2).sum()/16 + (sine[:, None, None]**2 * rotation**2).sum()
        q += 0.5*(diff(y)**2).sum()
        linear = W @ (-0.5*np.cos(v[0])*(FIELD @ u)*alpha[0]
                 + 2*sine[0]*np.sum(FIELD*z[0], axis=1))
        plus, minus = [sample(alpha, z, y, FIELD, s) for s in (step, -step)]
        q_num = (plus[0] + minus[0]) / (2*step**2)
        l_num = (plus[1] - minus[1]) / (2*step)
        close([q_num, l_num], [q, linear], 3e-7)
        errors.append(abs(q_num/q - 1))

    # Conjugating the actual links leaves only the bottom normal-time cost.
    base = expq(v[:, None] * E3)
    for mode, d in zip(MODES, (E1, E2)):
        for eps in (-0.31, -0.06, 0.23):
            g = expq(0.5 * eps * mode[:, None] * np.cross(E3, d))
            horizontal = g @ base[:, None] @ dagger(g)
            vv = np.repeat(horizontal[:, :, None], 4, axis=2)
            bb = np.broadcast_to((g[:-1] @ dagger(g[1:]))[:, None], (n, 2, 4, 2, 2))
            rema = remainders(vv, bb, a)[0]
            close(rema, np.sum(f(eps * np.diff(mode)/2)))
    print(f"24 second variations, maximum relative error {max(errors):.3g}.")
    print("Finite rotations leave exactly the predicted bottom cost in both modes.")


def forward(u, axis):
    return np.roll(u, -1, axis=3-axis)


def wall(L, eps):
    t, j, i = np.indices((L, L, L))
    field = np.stack([np.cos((k+1) * pi * t / 2)
                      for k in range(2)] + [np.zeros_like(t)], axis=-1)
    sign = (-1)**(i+j)
    positive = expq(eps * sign[..., None] * field)
    return np.stack([(-1)**j[..., None, None] * positive,
                     dagger(positive), np.broadcast_to(IDENTITY, positive.shape)], axis=3)


def raw_cost(u, normal, bottom):
    """Full tangential and normal face enumeration, excluding the final top crossing."""
    tangential = 0
    for i, j in combinations(range(3), 2):
        x, y = u[..., i, :, :], u[..., j, :, :]
        face = x @ forward(y, i) @ dagger(forward(x, j)) @ dagger(y)
        tangential += cost(face).sum()
    n = np.concatenate([np.broadcast_to(IDENTITY, normal[:1].shape), normal[:-1]])
    low = np.concatenate([bottom[None], u[:-1]])
    vertical = 0
    for i in range(3):
        face = (low[..., i, :, :] @ forward(n, i)
                @ dagger(u[..., i, :, :]) @ dagger(n))
        vertical += cost(face).sum()
    return tangential + vertical


def axial_frame(u, normal):
    frames = [np.broadcast_to(IDENTITY, normal[0].shape)]
    for layer in normal[:-1]:
        frames.append(frames[-1] @ layer)
    g = np.stack(frames)
    return np.stack([g @ u[..., axis, :, :] @ dagger(forward(g, axis))
                     for axis in range(3)], axis=4)


def extract(v, i, j, t0):
    L = v.shape[1]
    jp, ip = (j+1) % L, (i+1) % L
    times = (t0 + np.arange(3)) % L
    corners = ((i, j), (ip, j), (ip, jp), (i, jp))
    links = np.stack([(-1)**j * v[:, times, j, i, 0],
                      v[:, times, j, ip, 1],
                      (-1)**jp * dagger(v[:, times, jp, i, 0]),
                      dagger(v[:, times, j, i, 1])], axis=2)
    b = np.stack([v[:, times[:2], y, x, 2] for x, y in corners], axis=2)
    return links, b


def reflect(u, axis, shift):
    L = u.shape[1]
    reflected = np.take(u, (shift - np.arange(L)) % L, axis=3-axis)
    same = reflected[..., axis, :, :]
    same[:] = dagger(forward(same, axis))
    return reflected


def lattice_checks():
    L = 8
    eps = 0.071
    bottom = wall(L, eps)
    u = expq(RNG.normal(size=(3, L, L, L, 3, 3)))
    normal = expq(RNG.normal(size=(3, L, L, L, 3)))
    v = axial_frame(u, normal)
    total = raw_cost(u, normal, bottom)
    close(total, raw_cost(v, np.broadcast_to(IDENTITY, normal.shape), bottom))
    cell_sum = 0
    for t in range(0, L, 2):
        local_field = FIELD.copy()
        local_field[:, 0] *= (-1)**(t//2)
        for j in range(L):
            for i in range(L):
                ext = expq(eps * (-1)**(i+j) * local_field)
                oriented = extract(bottom[None], i, j, t)[0][0]
                close(oriented, np.repeat(ext[:, None], 4, axis=1))
                links, times = extract(v, i, j, t)
                cell_sum += cell(links, times, ext)[0].sum()
    close(total, cell_sum, 1e-12)

    for axis in range(3):
        for plane in range(0, L, 2 if axis == 2 else 1):
            shift = 2*plane
            close(reflect(bottom[None], axis, shift)[0], bottom)
            reflected_normal = np.take(normal, (shift-np.arange(L)) % L, axis=3-axis)
            close(raw_cost(reflect(u, axis, shift), reflected_normal, bottom), total)
    turn = UNITS[1]
    close(turn @ reflect(bottom[None], 2, 2)[0] @ dagger(turn), bottom)
    horizontal = expq(0.7*E3)
    for i, j, axis, forward_edge, center in (
        (0, 0, 0, True, 1), (1, 0, 1, True, 1),
        (0, 1, 0, False, -1), (0, 0, 1, False, 1),
    ):
        u[0, :3, j, i, axis] = center*(horizontal if forward_edge else dagger(horizontal))
    flipped = turn @ reflect(u, 2, 2) @ dagger(turn)
    signs = [imagq(extract(x, 0, 0, 0)[0][0])[..., 2] for x in (u, flipped)]
    assert min(signs[0].flat) > 0.25 and max(signs[1].flat) < -0.25
    print(f"All {L**3//2} cells match the face enumeration on an {L}^3 by 3 sample.")
    print("Reflection planes, oriented exteriors and the sign reversal verified.")


def joining_faces():
    # The lower trial joins the identity layer from below. The upper comparison
    # joins a given layer from below and requires the inverse normal links.
    e, gv, gw = expq(RNG.normal(size=(3, 100, 3)))
    tree = cost(e @ gw @ dagger(gv))
    lower = cost(e @ gw @ dagger(IDENTITY) @ dagger(gv))
    upper = cost(IDENTITY @ dagger(gw) @ dagger(e) @ gv)
    close(tree, lower)
    close(tree, upper)
    wrong = cost(IDENTITY @ gw @ dagger(e) @ dagger(gv))
    assert np.max(abs(tree - wrong)) > 0.1
    # For an exactly flat field the seam vanishes in both directions.
    flat = gv @ dagger(gw)
    close(cost(flat @ gw @ dagger(gv)), 0)
    close(cost(dagger(gw) @ dagger(flat) @ gv), 0)
    print("The two orientations of the joining layer agree on 100 samples.")



def surface_graph(L):
    """Periodic cell edges and the adjacency through common squares."""
    volume = L**3 // 2
    vertices = np.arange(volume).reshape(L, L, L//2)
    steps = np.stack([np.roll(vertices, -1, axis=i).ravel() for i in range(3)])
    graph = [[] for _ in range(volume)]
    adjacency = [set() for _ in range(3*volume)]
    for v in range(volume):
        for i in range(3):
            w = int(steps[i, v])
            graph[v].append((w, 3*v + i))
            graph[w].append((v, 3*v + i))
        for i, j in combinations(range(3), 2):
            square = [3*v + i, 3*v + j, 3*int(steps[i, v]) + j, 3*int(steps[j, v]) + i]
            for edge in square:
                adjacency[edge].update(x for x in square if x != edge)
    assert all(len(nbr) == 12 for nbr in adjacency)
    assert all(len(nbr) == 6 for nbr in graph)
    return vertices, graph, adjacency


def components(marked, adjacency):
    pending = set(marked)
    while pending:
        start = pending.pop()
        component = {start}
        stack = [start]
        while stack:
            edge = stack.pop()
            for other in adjacency[edge].intersection(pending):
                pending.remove(other)
                component.add(other)
                stack.append(other)
        yield component


def filling(component, graph):
    """Solve all mod-two edge constraints, detecting winding obstructions."""
    color = [-1] * len(graph)
    color[0] = 0
    stack = [0]
    while stack:
        v = stack.pop()
        for w, e in graph[v]:
            expected = color[v] ^ int(e in component)
            if color[w] == -1:
                color[w] = expected
                stack.append(w)
            elif color[w] != expected:
                return None
    assert all(x >= 0 for x in color)
    side = np.array(color, dtype=bool)
    return ~side if 2*side.sum() > len(side) else side


def interface_checks():
    # a = 2^(-1/3) lies in (3/4, 4/5). Hence a-a^2>1/8.
    assert Q(3, 4)**3 < Q(1, 2) < Q(4, 5)**3
    assert Q(3, 4) * Q(1, 5) > Q(1, 8)
    small, nontrivial, tested = 0, 0, 0
    for L in (8, 12, 16):
        vertices, graph, adjacency = surface_graph(L)
        # Half of the torus carries each sign. Each wall reaches the
        # threshold for its direction and is individually nonseparating.
        for i in range(3):
            slab = (np.indices(vertices.shape)[i] < vertices.shape[i] // 2).ravel()
            marked = {e for v, nbr in enumerate(graph) for w, e in nbr if slab[v] != slab[w]}
            walls = list(components(marked, adjacency))
            assert len(walls) == 2
            for wall_set in walls:
                assert len(wall_set) == len(graph)//vertices.shape[i] >= L*L//2
                assert filling(wall_set, graph) is None
                nontrivial += 1

        cases = []
        for width in (1, 2, 3):
            ball = np.zeros(vertices.shape, dtype=bool)
            ball[:width, :width, :width] = True
            cases.append(np.roll(ball, -1, axis=1))
        for _ in range(8):
            samples = np.zeros(vertices.size, dtype=bool)
            samples[RNG.choice(vertices.size, 6, replace=False)] = True
            cases.append(samples.reshape(vertices.shape))
        for case in cases:
            signs = case.ravel()
            marked = {e for v, nbr in enumerate(graph) for w, e in nbr if signs[v] != signs[w]}
            recovered = np.zeros_like(signs)
            large = False
            for component in components(marked, adjacency):
                s = len(component)
                if s >= L*L//2:
                    large = True
                    continue
                side = filling(component, graph)
                assert side is not None
                recovered ^= side
                volume = int(side.sum())
                cube = side.reshape(vertices.shape)
                projections = [int(cube.any(axis=i).sum()) for i in range(3)]
                assert volume**2 <= int(np.prod(projections))
                assert volume**2 <= 64 * s**3
                small += 1
            if not large:
                assert np.all(recovered == signs) or np.all(recovered != signs)
                tested += 1
    assert small > 90 and nontrivial == 18 and tested >= 24
    print(f"Reconstructed {small} small components and classified {nontrivial} winding walls.")


def combinatorial_checks():
    grid = np.arange(16).reshape(4, 4)
    all_sets = (((np.arange(1 << 16)[:, None] >> np.arange(16)) & 1)
                .reshape(-1, 4, 4))

    def interfaces(pattern):
        return sum((pattern != np.roll(pattern, 1, axis=axis)).sum(axis=(1, 2))
                   for axis in (1, 2))

    initial = interfaces(all_sets)
    for axis in (1, 2):
        for plane in range(4):
            x = np.roll(all_sets, -plane, axis=axis)
            plus = np.take(x, [0, 1, 1, 0], axis=axis)
            minus = np.take(x, [3, 2, 2, 3], axis=axis)
            assert np.all((plus + minus).sum(axis=(1, 2)) == 2*x.sum(axis=(1, 2)))
            crossing = sum((x.take(i, axis=axis) != x.take(j, axis=axis)).sum(axis=1)
                           for i, j in ((0, 3), (1, 2)))
            assert np.all(interfaces(plus) + interfaces(minus) == 2*(initial-crossing))
    parity = (grid + grid//4) % 2
    for axis in (0, 1):
        assert np.all(parity != np.roll(parity, 1, axis=axis))

    for rn in (3, 4, 7, 15):
        for K in (6, 8, 16):
            L = 2*rn*K
            indices = np.arange(L)
            membership = (indices[None, :] - 2*rn*np.arange(K)[:, None]) % L < 3*rn
            touches = np.logical_or.reduce([np.roll(membership, -k, axis=1)
                                            for k in range(3)])
            assert touches.sum(axis=0).max() <= 2
            assert not np.any(touches & np.roll(touches, L//2, axis=1))
            width = L // 8
            origins = membership[:, :width+1].any(axis=1)
            distant = membership[:, L//2:L//2+width+1].any(axis=1)
            assert not np.any(origins & distant)
            assert 16*width >= L
    print("All 65,536 markings of a 4 by 4 torus and sample update covers verified.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O and without PYTHONOPTIMIZE.")
    close(UNITS[0] @ UNITS[1], UNITS[2])
    exact_checks()
    optimum = profile()
    random_cells(optimum)
    quadratic_checks(optimum)
    lattice_checks()
    joining_faces()
    interface_checks()
    combinatorial_checks()
