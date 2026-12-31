"""Finite consistency checks for information from randomly revealed links.

The finite group models probe algebraic identities on small graphs. They
are not estimates of long-range Wilson correlations in the continuum.
"""

from collections import deque
from itertools import combinations, permutations, product
from math import expm1, log, prod, sqrt
from random import Random

import numpy as np


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def entropy(probabilities):
    x = np.asarray(probabilities).ravel()
    x = x[x > 0]
    return float(-x @ np.log(x))


def mask_information():
    # Three two-edge paths joining two vertices, with two independent
    # cycle signs. The link law is invariant under separate gauge changes.
    size = 6
    count = 1 << size
    masks = np.arange(count)
    bits = (masks[:, None] >> np.arange(size)) & 1
    paths = (-1) ** (bits[:, ::2] + bits[:, 1::2])
    a = paths[:, 0] * paths[:, 1]
    b = paths[:, 0] * paths[:, 2]
    # Dyadic probabilities keep even the heaviest pooled bins exact.
    weights0 = (64 + 31*np.outer(a, a) - 11*np.outer(b, b)
                + 9*np.outer(a*b, b) + 4*a[:, None] + 3*b)
    assert weights0.min() > 0 and weights0.sum() == 64*count**2
    joint = weights0 / weights0.sum()
    projected = [np.unique(masks & i, return_inverse=True)[1] for i in masks]
    hx = [entropy(np.bincount(ids, weights=joint.sum(axis=1))) for ids in projected]
    hy = [entropy(np.bincount(ids, weights=joint.sum(axis=0))) for ids in projected]
    info = np.empty((count, count))
    for i, x in enumerate(projected):
        for j, y in enumerate(projected):
            ids = x[:, None] * (y.max()+1) + y
            freq = np.bincount(ids.ravel(), weights=joint.ravel())
            info[i, j] = hx[i] + hy[j] - entropy(freq)

    # Peeling a dangling half-path loses no information. A lone
    # complete path is also a tree, hence contributes nothing.
    core = []
    for i in masks:
        full = sum(pair for pair in (3, 12, 48) if (i & pair) == pair)
        core.append(full if full.bit_count() >= 4 else 0)
    np.testing.assert_allclose(info, info[np.ix_(core, core)], atol=2.e-14)
    assert np.max(np.abs(info[0])) < 2.e-14 and np.max(np.abs(info[:, 0])) < 2.e-14
    assert info[-1, -1] > .1 and info[15, 15] > .01

    changes = []
    for i in range(size):
        absent = masks[(masks & (1 << i)) == 0]
        changes.append((absent, absent + (1 << i)))
    terms = []
    for (s, se), (t, tf) in product(changes, repeat=2):
        mixed = (info[np.ix_(se, tf)] - info[np.ix_(se, t)]
                 - info[np.ix_(s, tf)] + info[np.ix_(s, t)])
        assert mixed.min() >= -3.e-14
        terms.append((s, t, mixed))

    def weights(p, idx, m):
        k = bits[idx].sum(axis=1)
        return p**k * (1-p)**(m-k)

    def derivative(p):
        k = bits.sum(axis=1)
        return weights(p, masks, size) * (k - p*size)/(p*(1-p))

    for p, q in product((.12, .49, .91), (.16, .56, .95)):
        value = derivative(p) @ info @ derivative(q)
        inserted = sum(weights(p, s, size-1) @ m @ weights(q, t, size-1)
                       for s, t, m in terms)
        assert abs(value-inserted) < 1.e-12 and value > 0
    return info.size, sum(m.size for _, _, m in terms)


# The permutation model makes noncommutative path order visible.
S3 = tuple(permutations(range(3)))
one = S3[0]


def mul(a, b):
    return tuple(a[x] for x in b)


def inv(a):
    return tuple(a.index(x) for x in range(3))


def conjugate(g, x):
    return mul(mul(g, x), inv(g))


def bridge():
    # A noisy binary observation of a relative colour. The bridge
    # variable alone is uninformative but cannot in general be peeled.
    def chance(a, b, x):
        return .9 if a == conjugate(x, b) else .1

    info = 0.
    mean = []
    for a, b in product(S3, repeat=2):
        obs = [chance(a, b, x) for x in S3]
        mean.append(obs)
        m = sum(obs)/6
        info += entropy([m, 1-m]) - entropy([.1, .9])
        for x in S3:
            xs = []
            fixed = 0
            for g, h in product(S3, repeat=2):
                ap, bp = conjugate(g, a), conjugate(h, b)
                xp = mul(mul(g, x), inv(h))
                assert chance(ap, bp, xp) == chance(a, b, x)
                if ap == a and bp == b:
                    xs.append(xp)
                    fixed += xp == x
            # The stabilizer-volume ratio at zero radius equals
            # the exact size of the residual orbit of x.
            assert len(xs) == fixed*len(set(xs))
    np.testing.assert_allclose(np.mean(mean, axis=0), np.mean(mean), atol=1.e-14)
    info /= 36
    assert info > .1
    return info


def cluster_score():
    # Enumerate open graphs and compare the two expressions for
    # the derivative of the weighted cluster count.
    nodes = set(range(6))
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 2)]

    def explore(x, flags):
        cluster = {x}
        queries = []
        while True:
            for j, (a, b) in enumerate(edges):
                if j not in queries and (a in cluster or b in cluster):
                    queries.append(j)
                    if flags[j]:
                        cluster.update((a, b))
                    break
            else:
                return cluster, queries

    rows = []
    for flags in product((0, 1), repeat=len(edges)):
        reached = [explore(x, flags) for x in sorted(nodes)]
        assert all(len(q) <= 6*len(c) for c, q in reached)
        rows.append((flags, reached))
    count = 0
    for k, p in product((1, 2, 3), (.06, .29, .51, .96)):
        def w(r):
            return -expm1(-r/k)

        merges = local = global_score = prob = 0.
        for flags, reached in rows:
            total = sum(flags)
            weight = p**total*(1-p)**(len(flags)-total)
            f = 0.
            for c, q in reached:
                term = w(len(c))/len(c)
                f += term
                local -= weight*term*sum(flags[j]-p for j in q)/(p*(1-p))
            global_score -= weight*f*(total-p*len(flags))/(p*(1-p))
            for j, (x, y) in enumerate(edges):
                if flags[j] or y in reached[x][0]:
                    continue
                u, v = len(reached[x][0]), len(reached[y][0])
                merges += weight*w(u)*w(v)/(1-p)
                if min(u, v) >= k:
                    prob += weight/(1-p)
        assert max(abs(local-merges), abs(global_score-merges)) < 1.e-11
        assert prob*w(k)**2 <= merges + 1.e-11
        assert prob <= 72*len(nodes)/sqrt(k*p*(1-p))
        count += 1
    return count


def cut_components():
    # Test the separation by a single component of the cut edges,
    # using actual three-dimensional boxes and plaquette adjacency.
    rng = Random(727)
    radius = 3
    box = list(product(range(-radius, radius+1), repeat=3))
    boundary = {x for x in box if max(map(abs, x)) == radius}

    def shift(x, i):
        return x[:i] + (x[i]+1,) + x[i+1:]

    graph = {x: set() for x in box}
    edges = []
    faces = []
    for x in box:
        for i in range(3):
            if x[i] < radius:
                y = shift(x, i)
                graph[x].add(y)
                graph[y].add(x)
                edges.append((x, y))
        for i, j in combinations(range(3), 2):
            if max(x[i], x[j]) < radius:
                u, v = shift(x, i), shift(x, j)
                w = shift(u, j)
                faces.append({(x, u), (x, v), (u, w), (v, w)})
    neighbors = {e: set() for e in edges}
    for face in faces:
        for e in face:
            neighbors[e].update(face-{e})
    assert max(map(len, neighbors.values())) == 12

    def reachable(start, adj, allowed):
        seen = {start}
        queue = deque([start])
        while queue:
            x = queue.popleft()
            for y in adj[x]:
                if y not in seen and allowed(x, y):
                    seen.add(y)
                    queue.append(y)
        return seen

    source = ((0, 0, 0), (1, 0, 0))
    cases = 0
    for p in [0., .15, .22, .26, .32, .48, .94]*9 + [None]:
        if p is None:
            opened = {e for e in edges if not (e[0][0] == 0 and e[1][0] == 1)}
        else:
            opened = {e for e in edges if e != source and rng.random() < p}
        a, b = (reachable(v, graph, lambda x, y: tuple(sorted((x, y))) in opened)
                for v in source)
        if a & b or not a & boundary or not b & boundary:
            continue
        cut = {(u, v) for u, v in edges if (u in a) != (v in a)}
        assert source in cut and not cut & opened
        component = reachable(source, neighbors, lambda x, y: y in cut)
        assert all(len(face & component) % 2 == 0 for face in faces)
        assert any(x in boundary and y in boundary for x, y in component)
        rest = reachable(source[0], graph, lambda x, y: tuple(sorted((x, y))) not in component)
        assert source[1] not in rest
        cases += 1
    assert cases >= 1
    return cases


def triangular_order(periods):
    # The tree, one free wrap per axis, and the list of
    # (target link, base point of face, first axis, second axis).
    dim = len(periods)
    tree, wraps, plan = [], [], []
    for i, h in enumerate(periods):
        base = list(product(*(range(length) for length in periods[:i])))
        layer_tree = tree.copy()
        wraps.append(((0,)*i + (h-1,) + (0,)*(dim-i-1), i))
        for t in range(h-1):
            for u in base:
                x = u + (t,) + (0,)*(dim-i-1)
                tree.append((x, i))
                y = u + (t+1,) + (0,)*(dim-i-1)
                for j in range(i):
                    plan.append(((y, j), x, i, j))
        for u, j in layer_tree:
            x = u[:i] + (h-1,) + u[i+1:]
            y = x[:j] + (x[j]+1,) + x[j+1:]
            plan.append(((y, i), x, i, j))
    return tree, wraps, plan


def triangular_links():
    rng = Random(59)
    checks = 0

    def action(g):
        # Wilson action in the permutation representation, in units of 1/3.
        return sum(i != x for i, x in enumerate(g))

    for periods in ((3, 3, 3, 3), (4, 3, 5, 3), (3, 4, 5, 6)):
        sites = list(product(*(range(h) for h in periods)))
        n = prod(periods)
        tree, wraps, plan = triangular_order(periods)
        assert len(tree) == n-1 and len(wraps) == 4 and len(plan) == 3*n-3
        assert len({(x, i, j) for _, x, i, j in plan}) == len(plan)
        links = {(x, i): rng.choice(S3) for x in sites for i in range(4)}
        for edge in tree:
            links[edge] = one

        def plus(x, i):
            return x[:i] + ((x[i]+1) % periods[i],) + x[i+1:]

        def face(data, x, i, j):
            a = mul(data[x, i], data[plus(x, i), j])
            b = mul(data[x, j], data[plus(x, j), i])
            return mul(a, inv(b))

        out = {edge: links[edge] for edge in tree+wraps}
        for target, x, i, j in plan:
            assert target not in out
            desired = face(links, x, i, j)
            possible = []
            for g in S3:
                out[target] = g
                if face(out, x, i, j) == desired:
                    possible.append(g)
            assert len(possible) == 1
            out[target] = possible[0]
            checks += 1
        assert links == out
        h = [links[e] for e in wraps]
        ideal = {(x, i): h[i] if x[i] == periods[i]-1 else one
                 for x in sites for i in range(4)}
        for i, j in combinations(range(4), 2):
            cost = action(mul(mul(h[i], h[j]), inv(mul(h[j], h[i]))))
            rect = [x for x in sites if all(x[k] == 0 for k in range(4) if k not in (i, j))]
            assert cost <= len(rect)*sum(action(face(links, x, i, j)) for x in rect)
            assert sum(action(face(ideal, x, i, j)) for x in sites) == n//len(rect)*cost
    return checks


def common_winding():
    # Flat cyclic-group model, with a prime large enough for the chosen
    # winding lists. Its information is the exact common rank times log p.
    prime = 17
    points = np.array(list(product(range(prime), repeat=3)))
    rows = [np.array(r).reshape(-1, 3) for r in (
        [], [(0, 0, 0)], [(0, 0, 2)], [(1, 0, 1), (0, 0, 1)],
        [(2, 1, 0), (0, 1, 0)], [(1, 0, 0), (0, 2, 0), (0, 0, 3)],
        [(1, 1, -1), (1, 0, -1), (2, 1, -2)])]

    def image(mat):
        if not len(mat):
            return 0., 0
        values = (points @ mat.T) % prime
        _, counts = np.unique(values, axis=0, return_counts=True)
        return entropy(counts/len(points)), np.linalg.matrix_rank(mat)

    for a, b in product(rows, repeat=2):
        x, i = image(a)
        y, j = image(b)
        xy, k = image(np.vstack([a, b]))
        assert abs(x+y-xy - (i+j-k)*log(prime)) < 1.e-11
    return len(rows)**2


if __name__ == "__main__":
    masks, terms = mask_information()
    print(f"Checked {masks} pairs of masks and {terms} mixed differences.")
    print(f"Bridge information conditional on both loops = {bridge():.8f} nats.")
    print(f"Checked {cluster_score()} cluster identities and {cut_components()} separating cuts.")
    print(f"Recovered {triangular_links()} plaquette coordinates in three periodic boxes.")
    print(f"Checked {common_winding()} pairs of cyclic winding predictions.")
