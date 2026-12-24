"""Check the tree derivatives and the ordered six-face identity on a small cube."""

import itertools

import numpy as np
from scipy.linalg import expm

from check_coulomb import algebra, edges, increment, ip, points, root, rot, star, sup


def path_to(vertex):
    """Tree paths use coordinates in the order 0, 1, 2, in either direction."""
    cursor = list(points[root])
    result = []
    for axis, v in enumerate(points[vertex]):
        if v == cursor[axis]:
            continue
        sign = v - cursor[axis]
        i = points.index(tuple(cursor))
        cursor[axis] = v
        j = points.index(tuple(cursor))
        result.append((edges.index((i, j) if sign > 0 else (j, i)), sign))
    return result


paths = [path_to(i) for i in range(len(points))]
faces = [
    (i, a, b)
    for i, p in enumerate(points)
    for a, b in itertools.combinations(range(3), 2)
    if p[a] < 2 and p[b] < 2
]


def boundary(i, a, b):
    j = increment(i, a)
    k = increment(i, b)
    end = increment(j, b)
    return [
        (edges.index(e), sign)
        for e, sign in [((i, j), 1), ((j, end), 1), ((k, end), -1), ((i, k), -1)]
    ]


def trial(d):
    rng = np.random.default_rng(5181 + d)
    unit = np.eye(d, dtype=complex)

    def random_algebra():
        return algebra(rng.normal(size=unit.shape) + 1j * rng.normal(size=unit.shape))

    scale = 3.1
    u = np.array([expm(0.17 * random_algebra()) for _ in edges])
    h = np.array([random_algebra() for _ in edges])

    def transport(links, path):
        result = unit
        for e, sign in path:
            result = result @ (links[e] if sign > 0 else star(links[e]))
        return result

    def tree(links):
        p = np.array([transport(links, path) for path in paths])
        q = np.array([p[i] @ links[e] @ star(p[j]) for e, (i, j) in enumerate(edges)])
        v = np.array([transport(q, boundary(*face)) for face in faces])
        return p, q, v

    p, q, v = tree(u)

    # Compare the two ways of reversing the order of three coordinate steps.
    def f(i, a, b):
        return v[faces.index((i, a, b))]

    def shifted(i, axis, a, b):
        j = increment(i, axis)
        return rot(q[edges.index((i, j))], f(j, a, b))

    cube_error = 0.0
    for i, x in enumerate(points):
        if max(x) == 2:
            continue
        lhs = f(i, 0, 1) @ shifted(i, 1, 0, 2) @ f(i, 1, 2)
        rhs = shifted(i, 0, 1, 2) @ f(i, 0, 2) @ shifted(i, 2, 0, 1)
        cube_error = max(cube_error, sup(lhs - rhs))

    def varied(t):
        links = []
        for e, (i, j) in enumerate(edges):
            insertion = expm(t * h[e] / scale)
            if (e, -1) in paths[i]:
                links.append(u[e] @ rot(star(p[j]), insertion))
            else:
                links.append(rot(star(p[i]), insertion) @ u[e])
        _, q_t, v_t = tree(links)
        action = scale**2 * sum(1 - np.trace(a).real / d for a in v_t)
        return q_t, scale * algebra(v_t), action

    w = [
        sum((sign * h[e] for e, sign in path), start=np.zeros_like(unit))
        for path in paths
    ]
    predicted_q = np.array(
        [
            (w[i] @ q[e] - q[e] @ w[j] + h[e] @ q[e]) / scale
            for e, (i, j) in enumerate(edges)
        ]
    )
    predicted_f = []
    predicted_action = 0.0
    for face, holonomy in zip(faces, v):
        prefix = unit
        insertion = np.zeros_like(unit)
        for e, sign in boundary(*face):
            if sign > 0:
                insertion += rot(prefix, h[e])
                prefix = prefix @ q[e]
            else:
                prefix = prefix @ star(q[e])
                insertion -= rot(prefix, h[e])
        start = w[face[0]]
        predicted_f.append(
            algebra(insertion @ holonomy + start @ holonomy - holonomy @ start)
        )
        predicted_action += ip(scale * algebra(holonomy), insertion)
    step = 1e-5
    plus = varied(step)
    minus = varied(-step)
    errors = (
        cube_error,
        *(
            sup((a - b) / (2 * step) - target)
            for a, b, target in zip(
                plus, minus, (predicted_q, predicted_f, predicted_action)
            )
        ),
    )
    if not np.isfinite(errors).all() or cube_error > 1e-11 or max(errors) > 2e-6:
        raise ArithmeticError(errors)
    print(
        f"SU({d}) cube, link variation, field variation, action variation",
        *(f"{x:.3e}" for x in errors),
    )


if __name__ == "__main__":
    for degree in (2, 3):
        trial(degree)
