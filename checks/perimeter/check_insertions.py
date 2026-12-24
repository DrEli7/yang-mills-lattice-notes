"""SU(2) tests for the first jet, repeated visits and the two endpoint energies."""

from collections import defaultdict
from itertools import product

import numpy as np

from check_paths import unit_edges, move


I = np.eye(2, dtype=complex)
BASIS = np.array([[[0, 1j], [1j, 0]], [[0, 1], [-1, 0]], [[1j, 0], [0, -1j]]])
QUATERNIONS = np.array([I, *BASIS])
RNG = np.random.default_rng(20261224)


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def close(x, y, message, tol=5e-12):
    error = np.max(np.abs(x-y))
    check(error < tol, f"{message}, maximum error {error:.4g}")
    return error


def dot(x, y):
    return np.vdot(x, y).real / 2


def sq(x):
    return dot(x, x)


def group():
    u = RNG.normal(size=4)
    return np.einsum("i,ijk->jk", u / np.linalg.norm(u), QUATERNIONS)


def lie():
    u = RNG.normal(size=3)
    return np.einsum("i,ijk->jk", u / np.linalg.norm(u), BASIS)


def extend(x):
    # Real cubic on the eight ambient coordinates, first projecting
    # to the real span of the unit quaternions.
    p = sum(dot(x, a) * a for a in QUATERNIONS)
    return (3 - sq(p)) * p / 2


def jet_and_hessian():
    close(-sum(a @ a for a in BASIS), 3*I, "Casimir")
    ambient = []
    for i, j, z in product(range(2), range(2), (1, 1j)):
        a = np.zeros_like(I)
        a[i, j] = np.sqrt(2) * z
        ambient.append(a)
    max_jet = max_curvature = wrong_sign = 0
    for _ in range(12):
        u = group()
        close(extend(u), u, "extension at a group element")
        total = 0
        for z in ambient:
            tangent = sum(dot(z, a @ u) * (a @ u) for a in BASIS)
            step = 1e-5
            numerical = (extend(u + step*z) - extend(u - step*z)) / (2*step)
            max_jet = max(max_jet, close(numerical, tangent, "tangent projection", 4e-10))
            total += sq(numerical)
        close(total, 3, "tangent cost", 2e-9)
        close(sum(map(sq, ambient)), 8, "ambient-coordinate cost")
        a, b, q, face = lie(), lie(), group(), group()
        k = q @ b @ q.conj().T
        neg_square = -(a-k) @ (a-k)
        bracket = k@a - a@k
        exact = dot(I, (neg_square + bracket) @ face)
        incorrect = dot(I, (neg_square - bracket) @ face)
        # Unit imaginary quaternions exponentiate by sine and cosine.
        def energy(v):
            left = np.cos(v)*I + np.sin(v)*a
            right = np.cos(v)*I - np.sin(v)*k
            return 1 - dot(I, left @ face @ right)

        h = 2e-4
        numerical = (energy(h) - 2*energy(0) + energy(-h)) / h**2
        max_curvature = max(max_curvature, close(numerical, exact, "face curvature", 2e-7))
        wrong_sign = max(wrong_sign, abs(numerical - incorrect))
    check(wrong_sign > 0.1, "commutator sign control failed")
    print(f"ambient cost 8, tangent cost 3, jet error {max_jet:.2e}, "
          f"Hessian error {max_curvature:.2e}, wrong sign {wrong_sign:.4g}")


# A path step consists of a positive edge, a traversal sign and a region.
def path(vertices, region):
    return [(e, sign, region) for v, w in zip(vertices, vertices[1:])
            for e, sign in unit_edges(v, w)]


def reverse(steps):
    return [(e, -sign, region) for e, sign, region in reversed(steps)]


def advance(v, z):
    return tuple(a+b for a, b in zip(v, z))


def evaluate(steps, field):
    u = I
    for e, sign, _ in steps:
        u = u @ (field[e] if sign == 1 else field[e].conj().T)
    return u


X = (0, 0, 0)
Y = (11, 0, 0)
MASS = {(1, 1, 0): 0.75, (0, -1, 1): -0.25, (-1, 1, 0): 0.25, (-1, 0, 0): 0.25}


def canonical(z):
    t = (0, z[1], z[2])
    left = path([X, t, z], "x")
    right = path([Y, advance(Y, t), advance(Y, z)], "y")
    return left + path([z, advance(Y, z)], "b") + reverse(right)


def endpoint(o, z, region, loop):
    t = move(o, 1, 1)
    u = move(o, 2, -1)
    square = path([o, t, move(t, 2, -1), u, o], region)
    # The test includes repeated edges and negative loop coefficients.
    return (square*2 if loop else []) + path([o, advance(o, z)], region)


def samples():
    factors = {False: 1.5, True: -0.5}
    for z, b in MASS.items():
        middle = path([z, advance(Y, z)], "b")
        for l, r in product(factors, repeat=2):
            left, right = endpoint(X, z, "x", l), endpoint(Y, z, "y", r)
            yield z, b*factors[l]*factors[r], left + middle + reverse(right)


def check_ward(field, f, derivative):
    """Hold a nonconstant frame fixed while generating vertex rotations."""
    g = 1.3
    vertices = sorted({v for edge in field for v in edge})
    frame = {v: I if v in (X, Y) else group() for v in vertices}

    def potential(pole, vertex):
        distance = sum(abs(i-j) for i, j in zip(pole, vertex))
        return g * max(0, 3 - distance)/3

    def coordinates(e, pole):
        i, j = e
        pi, pj = frame[i], frame[j]
        left, right = pi.conj().T, field[e] @ pj.conj().T
        fi, fj = potential(pole, i), potential(pole, j)
        columns = [fi*left@a@left.conj().T - fj*right@a@right.conj().T
                   for a in BASIS]
        return np.array([[dot(b, a) for a in columns] for b in BASIS]), (fi-fj)**2

    actions = np.zeros((2, 3, 2, 2), dtype=complex)
    pairing = wrong_sign = gradient = cost = residual = 0.0
    for e in field:
        lx, dx = coordinates(e, X)
        ly, dy = coordinates(e, Y)
        check(dx*dy == 0, "overlapping test potentials")
        gradient += dx + dy
        for k in range(3):
            target_x = sum(c*a for c, a in zip(lx[k], BASIS)) @ f
            target_y = f @ sum(c*a for c, a in zip(ly[k], BASIS))
            w = target_x - target_y
            d = derivative.get((e, k), np.zeros_like(I))
            for j in range(3):
                actions[0, j] += lx[k, j]*d
                actions[1, j] += ly[k, j]*d
            pairing += dot(d, w)
            wrong_sign += dot(d, target_x + target_y)
            cost += sq(w)
            residual += sq(d-w)
    error = max(close(actions[0], g*BASIS@f, "initial gauge rotation"),
                close(actions[1], -g*f@BASIS, "terminal gauge rotation"))
    close(pairing, 6*g*sq(f), "exact gauge cross term")
    check(abs(pairing - wrong_sign) > 0.1, "wrong terminal sign was invisible")
    check(cost >= 3*gradient*sq(f)-1e-12, "frame norm lower bound")
    energy = sum(sq(v) for v in derivative.values())
    close(energy, residual + 12*g*sq(f) - cost, "completed derivative square")
    print(f"endpoint gauge-action error {error:.2e}, "
          f"pairing {pairing:.7g}, opposite terminal sign {wrong_sign:.3g}")


def check_endpoints():
    family = list(samples())
    references = {z: canonical(z) for z in MASS}
    keys = {e for _, _, steps in family for e, _, _ in steps}
    keys.update(e for steps in references.values() for e, _, _ in steps)
    tails = {}
    for _, _, steps in family:
        for e, _, region in steps:
            if region != "b":
                anchor = X if region == "x" else Y
                tails[region, e] = path([anchor, e[0]], region)
    keys.update(e for steps in tails.values() for e, _, _ in steps)
    field = {e: group() for e in sorted(keys)}
    base = {z: evaluate(steps, field) for z, steps in references.items()}
    close(base[1, 1, 0], base[-1, 1, 0], "equal transverse displacement")

    true_derivative = defaultdict(lambda: np.zeros_like(I))
    reference_derivative = defaultdict(lambda: np.zeros_like(I))
    currents = defaultdict(float)
    unsigned = defaultdict(float)
    weighted = []
    for z, c, steps in family:
        result = evaluate(steps, field)
        weighted.append((c, result))
        prefix = I
        for e, sign, region in steps:
            unsigned[e] += abs(c)
            after = prefix @ (field[e] if sign == 1 else field[e].conj().T)
            at_tail = prefix if sign == 1 else after
            if region != "b":
                currents[region, e, z] += c*sign  # Includes the destination mass.
                psi = evaluate(tails[region, e], field)
            for i, a in enumerate(BASIS):
                true_derivative[e, i] += c*sign * (at_tail @ a @ at_tail.conj().T @ result)
                if region != "b":
                    ins = psi @ a @ psi.conj().T
                    term = ins @ base[z] if region == "x" else base[z] @ ins
                    reference_derivative[region, e, i] += c*sign * term
            prefix = after

    f = sum(c*u for c, u in weighted)
    check_ward(field, f, true_derivative)
    pair_sum = sum(c*d*sq(u-v) for c, u in weighted for d, v in weighted)
    close(sq(f), 1 - pair_sum/2, "signed variance")
    for region in ["x", "y"]:
        calc = sum(sq(value) for (loc, _, _), value in reference_derivative.items()
                   if loc == region)
        model = 0
        for loc, e in tails:
            if loc == region:
                j = {z: currents[region, e, z] for z in MASS}
                model += 3 * sum(j.values())**2
                model -= 1.5 * sum(j[z]*j[w]*sq(base[z]-base[w])
                                   for z, w in product(MASS, repeat=2))
        close(calc, model, "grouped endpoint energy")
        print(f"{region} reference energy {calc:.8g}, signed pair residual {abs(calc-model):.2e}")

    # Differentiate all edges in the same test. The direct Taylor expansion
    # includes both repeated factors and backward traversals.
    coeffs = {e: RNG.uniform(-0.4, 0.4, 3) for e in sorted(unsigned)}
    tangent = {e: sum(v*a for v, a in zip(weights, BASIS)) for e, weights in coeffs.items()}
    theory = sum(coeffs[e][i]*d for (e, i), d in true_derivative.items())
    first, second = np.zeros_like(I), np.zeros_like(I)
    for _, c, steps in family:
        val, der, der2 = I, np.zeros_like(I), np.zeros_like(I)
        for e, sign, _ in steps:
            u, a = field[e], tangent[e]
            factors = [u, a@u, a@a@u]
            if sign == -1:
                factors = [v.conj().T for v in factors]
            g, d, d2 = factors
            der2 = der2@g + 2*der@d + val@d2
            der = der@g + val@d
            val = val@g
        first += c*der
        second += c*der2
    close(theory, first, "signed insertion derivative")
    check(sum(sq(w) for w in true_derivative.values()) <=
          3 * sum(v**2 for v in unsigned.values()), "unsigned derivative bound")

    # A separate central difference uses exact group-valued link updates.
    def perturbed(t):
        updated = {}
        for e, a in tangent.items():
            norm = np.sqrt(sq(a))
            updated[e] = (np.cos(t*norm)*I + np.sin(t*norm)*a/norm) @ field[e]
        return sum(c*evaluate(steps, updated) for _, c, steps in family)

    h = 8e-5
    plus, minus = perturbed(h), perturbed(-h)
    err1 = close((plus-minus)/(2*h), first, "numerical first derivative", 2e-7)
    err2 = close((plus+minus-2*f)/h**2, second, "numerical second derivative", 3e-6)
    print(f"multi-edge first error {err1:.2e}, second error {err2:.2e}")

    # Evaluate the exact overlap identity for occurrence counts, and show
    # why using distinct edges would miss derivatives on loops.
    counts = []
    for _, c, steps in family:
        m = defaultdict(int)
        for e, _, _ in steps:
            m[e] += 1
        counts.append((abs(c), m))
    overlap = sum(c*d*sum(m[e]*n.get(e, 0) for e in m)
                  for (c, m), (d, n) in product(counts, repeat=2))
    distinct = sum(c*d*len(set(m) & set(n)) for (c, m), (d, n) in product(counts, repeat=2))
    close(overlap, sum(v**2 for v in unsigned.values()), "visit multiplicity identity")
    check(overlap > distinct, "distinct-edge control failed")
    print(f"absolute visit overlap {overlap:.7g}, distinct-edge count {distinct:.7g}")


if __name__ == "__main__":
    jet_and_hessian()
    check_endpoints()
