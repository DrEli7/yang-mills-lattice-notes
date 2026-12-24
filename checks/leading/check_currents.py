"""Exact tests of the current correction and path decomposition in leading.tex."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import cos, pi


def shifted(point, axis, step):
    values = list(point)
    values[axis] += step
    return tuple(values)


def divergence(flow):
    result = Counter()
    for (x, y), value in flow.items():
        result[x] += value
        result[y] -= value
    return result


def dot(x, y):
    return sum(v * y.get(k, 0) for k, v in x.items())


def find_cycle(graph, vertices):
    seen = set()
    path = []
    on_path = {}

    def visit(node):
        if node in on_path:
            return path[on_path[node] :] + [node]
        if node in seen:
            return None
        seen.add(node)
        on_path[node] = len(path)
        path.append(node)
        for other in graph[node]:
            answer = visit(other)
            if answer is not None:
                return answer
        path.pop()
        del on_path[node]
        return None

    for vertex in vertices:
        answer = visit(vertex)
        if answer is not None:
            return answer
    return None


def subtract(graph, path):
    edges = list(zip(path, path[1:]))
    mass = min(graph[x][y] for x, y in edges)
    assert mass > 0
    for x, y in edges:
        graph[x][y] -= mass
        if not graph[x][y]:
            del graph[x][y]
    return mass


def decompose(vertices, flow, source, nu):
    graph = defaultdict(dict)
    for (x, y), value in flow.items():
        if value:
            a, b = (x, y) if value > 0 else (y, x)
            graph[a][b] = abs(value)
    removed = 0
    while cycle := find_cycle(graph, vertices):
        subtract(graph, cycle)
        removed += 1
    remaining = {(x, y): q for x in graph for y, q in graph[x].items()}
    assert divergence(flow) == divergence(remaining)
    assert dot(remaining, remaining) <= dot(flow, flow)
    for vertex, weight in nu.items():
        graph[vertex][None] = weight
    paths = []
    while graph[source]:
        path = [source]
        while path[-1] is not None:
            path.append(next(iter(graph[path[-1]])))
        mass = subtract(graph, path)
        assert len(set(path)) == len(path) <= len(vertices) + 1
        paths.append((path[:-1], mass))
    assert not any(graph.values())
    traversals = Counter()
    terminals = Counter()
    for path, mass in paths:
        terminals[path[-1]] += mass
        for v, w in zip(path, path[1:]):
            assert sum(abs(v[i] - w[i]) for i in range(3)) == 1
            traversals[v, w] += mass
    assert sum(terminals.values()) == 1 and terminals == nu
    assert traversals == remaining
    return removed, paths


def correction(radius, nu):
    # The finite identities hold for any test potential f. The Green
    # kernel decay and cutoff estimates themselves require analysis.
    axis_range = range(-radius, radius + 1)
    points = list(product(axis_range, repeat=3))
    source = (0, 0, 0)
    charge = Counter({source: Q(1)})
    charge.subtract(nu)
    f = {p: Q(1, 3 + sum(v * v for v in p)) for p in points}
    current = {}
    for p in points:
        for axis in range(3):
            if p[axis] < radius:
                other = shifted(p, axis, 1)
                current[p, other] = f[p] - f[other]
    residual = Counter(charge)
    residual.subtract(divergence(current))
    assert sum(residual.values()) == 0
    r = residual
    repair = {}
    for axis in range(3):
        averaged = {}
        for vertex in points:
            if vertex[axis] != -radius:
                continue
            line = [shifted(vertex, axis, k) for k in range(2 * radius + 1)]
            avg = sum(r[v] for v in line) / len(line)
            prefix = Q()
            for v in line:
                averaged[v] = avg
                prefix += r[v] - avg
                if v[axis] < radius:
                    repair[v, shifted(v, axis, 1)] = prefix
            assert prefix == 0
        r = averaged
    assert not any(r.values())
    assert divergence(repair) == residual
    flow = {edge: value + repair[edge] for edge, value in current.items()}
    assert divergence(flow) == charge
    assert dot(flow, flow) == dot(f, charge) + dot(f, residual) + dot(repair, repair)
    # Add a circulation large enough to force at least one directed cycle.
    unit = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 0)]
    for v, w in zip(unit, unit[1:]):
        if (v, w) in flow:
            flow[v, w] += 3
        else:
            flow[w, v] -= 3
    assert divergence(flow) == charge
    removed, paths = decompose(points, flow, source, nu)
    assert removed >= 1
    if len(nu) > 1:
        # Choose one terminal and sample both copies conditionally.
        # Distinct shifts of the boxes give two disjoint edge sets.
        conditional = defaultdict(list)
        for i, (path, mass) in enumerate(paths):
            conditional[path[-1]].append((i, mass / nu[path[-1]]))
        marginals = [Counter(), Counter()]
        for terminal, weight in nu.items():
            assert sum(q for _, q in conditional[terminal]) == 1
            for (i, p), (j, q) in product(conditional[terminal], repeat=2):
                assert paths[i][0][-1] == paths[j][0][-1]
                marginals[0][i] += weight * p * q
                marginals[1][j] += weight * p * q
        assert marginals[0] == marginals[1] == {i: q for i, (_, q) in enumerate(paths)}
    return removed, len(paths)


def extras(k):
    """Negative control. A coordinate-ordered return to the axis is too costly."""
    edges = Counter()
    for a, b, h in product(range(1, k + 1), range(1, k + 1), range(2 * k, 3 * k)):
        for z in range(k, h):
            edges[(a, b, z), 2] += 1
        for x in range(a):
            edges[(x, b, h), 0] += 1
        for y in range(b):
            edges[(0, y, h), 1] += 1
    for (start, axis), value in edges.items():
        assert value <= (k**2 if axis == 1 else k)
    last = sum(value**2 for (start, axis), value in edges.items() if axis == 1)
    assert last == k**3 * sum(i**2 for i in range(1, k + 1))
    return dot(edges, edges) <= 3 * k**5


def line_energy(k):
    terminals = range(2 * k, 3 * k)
    total = sum(Q(1, 1 + abs(i - j)) for i, j in product(terminals, repeat=2))
    formula = k + 2 * sum(Q(k - i, 1 + i) for i in range(1, k))
    assert total == formula
    assert total <= k * (1 + 2 * k.bit_length())


def green_normalization():
    # The periodic kernel has its zero mode omitted.
    for length in (3, 4, 6, 9, 16, 19):
        weights = [2 * (1 - cos(2 * pi * i / length)) for i in range(length)]
        energy = 0.0
        for x, y, z in product(weights, repeat=3):
            if x + y + z > 0:
                energy += x / (2 * (x + y + z))
        assert abs(energy / length**3 - (1 - length**-3) / 6) < 1e-12


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    laws = [
        Counter({(1, 0, 0): Q(1)}),
        Counter({(a, b, 1): Q(1, 4) for a, b in product((-1, 1), repeat=2)}),
        Counter({(0, 0, 0): Q(1, 3), (1, 1, 1): Q(2, 3)}),
    ]
    values = [correction(r, law) for r, law in product((1, 2), laws)]
    values.append(correction(2, Counter({(0, 0, h): Q(1, 2) for h in (1, 2)})))
    assert not extras(8)
    for k in range(1, 12):
        line_energy(k)
    line_energy(64)
    line_energy(129)
    green_normalization()
    print(
        f"Checked {len(values)} exact current corrections, removed {sum(x for x, y in values)} cycles"
    )
    print(
        f"Recovered {sum(y for x, y in values)} simple paths and checked 6 Fourier normalizations"
    )
