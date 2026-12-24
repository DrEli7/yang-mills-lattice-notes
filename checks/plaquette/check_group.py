"""Check frame, curvature and action derivatives and the cube identity.

The experiment uses seeded finite matrices, without any Gibbs sampling.
"""

from itertools import combinations, product
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(20261224)
points = list(product(range(-1, 2), repeat=4))
origin = (0,) * 4


def step(x, j, n=1):
    z = list(x)
    z[j] += n
    return tuple(z)


edges = [(x, j) for x in points for j in range(4) if x[j] < 1]
faces = [
    (x, i, j)
    for x in points
    for i, j in combinations(range(4), 2)
    if max(x[i], x[j]) < 1
]
cubes = [
    (x, i, j, k)
    for x in points
    for i, j, k in combinations(range(4), 3)
    if max(x[i], x[j], x[k]) < 1
]


def path(x):
    y = origin
    out = []
    for j in (0, 3, 1, 2):
        if x[j] > 0:
            out.append(((y, j), 1))
            y = step(y, j)
        elif x[j] < 0:
            y = step(y, j, -1)
            out.append(((y, j), -1))
    if y != x:
        raise ValueError("wrong endpoint")
    return out


routes = {x: path(x) for x in points}


def boundary(p):
    x, i, j = p
    return [((x, i), 1), ((step(x, i), j), 1), ((step(x, j), i), -1), ((x, j), -1)]


def adj(x):
    return x.conj().T


def ip(x, y):
    return np.vdot(x, y).real / len(x)


def rotate(x, y):
    return x @ y @ adj(x)


def err(x):
    return float(np.linalg.norm(x))


def comm(x, y):
    return x @ y - y @ x


def experiment(d):
    ident = np.eye(d, dtype=complex)
    zero = np.zeros_like(ident)
    b = 3.125

    def project(z):
        y = (z - adj(z)) / 2
        return y - np.trace(y) * ident / d if d > 1 else y

    def gen():
        return project(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))

    u = {e: expm(gen()) for e in edges}
    h = {e: gen() for e in edges}

    def transport(values, route):
        z = ident
        for e, sgn in route:
            z = z @ (values[e] if sgn > 0 else adj(values[e]))
        return z

    def state(values):
        frame = {x: transport(values, routes[x]) for x in points}
        q = {(x, j): frame[x] @ values[x, j] @ adj(frame[step(x, j)]) for x, j in edges}
        v = {p: transport(q, boundary(p)) for p in faces}
        f = {p: b * project(v[p] - ident) for p in faces}
        action = b**2 * sum(
            1 - np.trace(transport(values, boundary(p))).real / d for p in faces
        )
        return frame, q, v, f, action

    frame, q, v, f, _ = state(u)
    ww = {x: sum((sgn * h[e] for e, sgn in routes[x]), zero) for x in points}
    ninverse = 0
    left = {}
    direction = {}
    for e in edges:
        x, j = e
        y = step(x, j)
        left[e] = all(e != ee for ee, _ in routes[x])
        if not left[e]:
            if any(e == ee for ee, _ in routes[y]) or err(q[e] - ident) > 1e-12:
                raise ArithmeticError("Haar direction depends on own edge")
            ninverse += 1
        ref = x if left[e] else y
        direction[e] = rotate(adj(frame[ref]), h[e]) / b

    def moved(t):
        return state(
            {
                e: (
                    expm(t * direction[e]) @ u[e]
                    if left[e]
                    else u[e] @ expm(t * direction[e])
                )
                for e in edges
            }
        )

    step_size = 8e-5
    pp, mm, pp2, mm2 = [moved(r * step_size) for r in (1, -1, 2, -2)]

    def derivative(which, index=None):
        def read(s):
            return s[which] if index is None else s[which][index]

        return (8 * (read(pp) - read(mm)) - (read(pp2) - read(mm2))) / (12 * step_size)

    edge_error = 0.0
    for e in edges:
        x, j = e
        calc = (ww[x] @ q[e] - q[e] @ ww[step(x, j)] + h[e] @ q[e]) / b
        edge_error = max(edge_error, err(derivative(1, e) - calc))
    face_error = 0.0
    action_der = 0.0
    for p in faces:
        z = ident
        ak = zero.copy()
        for e, sgn in boundary(p):
            if sgn < 0:
                z = z @ adj(q[e])
            ak += sgn * rotate(z, h[e])
            if sgn > 0:
                z = z @ q[e]
        calc = project(ak @ v[p]) + comm(ww[p[0]], f[p]) / b
        face_error = max(face_error, err(derivative(3, p) - calc))
        action_der += ip(ak, f[p])
    action_error = abs(derivative(4) - action_der) / (1 + abs(action_der))
    cube_error = 0.0
    for x, i, j, k in cubes:
        lhs = v[x, i, j] @ rotate(q[x, j], v[step(x, j), i, k]) @ v[x, j, k]
        rhs = (
            rotate(q[x, i], v[step(x, i), j, k])
            @ v[x, i, k]
            @ rotate(q[x, k], v[step(x, k), i, j])
        )
        cube_error = max(cube_error, err(lhs - rhs))
    color_error = 0.0
    for _ in range(200):
        a, x, y = gen(), gen(), gen()
        color_error = max(
            color_error,
            abs(ip(a, comm(x, a))),
            err(project(a @ x) - comm(a, x) / 2),
            abs(ip(a, comm(a, y))),
        )
    errors = [edge_error, face_error, action_error, cube_error, color_error]
    if (
        ninverse == 0
        or not np.all(np.isfinite(errors))
        or max(errors) > 2e-7
        or max(errors[3:]) > 3e-12
    ):
        raise ArithmeticError(errors)
    print(
        ("U(1)" if d == 1 else f"SU({d})"),
        "right derivatives",
        ninverse,
        "maximum residuals Q, F, S, cube, color",
        *(f"{x:.3e}" for x in errors),
    )


if __name__ == "__main__":
    print(
        "Vertices, edges, faces, cubes:",
        len(points),
        len(edges),
        len(faces),
        len(cubes),
    )
    for dim in (1, 2, 3):
        experiment(dim)
