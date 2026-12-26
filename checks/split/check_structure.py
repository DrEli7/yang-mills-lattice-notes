"""Finite checks of the projection conventions and counting arguments in split.tex."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import gcd, prod

if not __debug__:
    raise SystemExit("Run this check with assertions enabled. Remove -O.")


EDGES = tuple(combinations(range(4), 2))
STARS = [frozenset(i for i, pair in enumerate(EDGES) if v in pair) for v in range(4)]
A = (0, 1)
H = (0, 3)
C = (0, 1, 2, 3)
OMEGAS = tuple(product(A, repeat=6))
DIVISOR = len(A)**3


def support_graphs():
    # M_e,E_e <= eta/4, w_alpha(d) <= eta. Isolate a matching.
    one_edge = Q(1, 4) + 2
    two_edges = one_edge + Q(2, 4)
    assert one_edge == Q(9, 4) < 3
    assert two_edges + 5*one_edge == 14
    costs = {}
    upper = (14, 14, 56, 224, 896, 2016, 8064)
    for size, bound in enumerate(upper):
        for indices in combinations(range(6), size):
            edges = frozenset(indices)
            star = max((edges & s for s in STARS), key=len)
            degree = len(star)
            if degree < 2:
                cost = 14
            else:
                cost = degree * sum(costs[(edges-star) | {e}] for e in star)
            assert cost <= bound
            costs[edges] = cost
    assert len(costs) == 64
    print(f"{len(costs)} support graphs, maximum propagated loss {max(costs.values())}.")


def real_cubic_sum(terms):
    """Return a real weighted sum of third roots via 1 + omega + omega^2 = 0."""
    bins = [Q(0), Q(0), Q(0)]
    for exponent, coefficient in terms:
        bins[exponent % 3] += coefficient
    assert bins[1] == bins[2]
    return bins[0] - bins[1]


def cubic_characters():
    """Exact sector traces at two times, with a diagonal complement in C3 x C3."""
    group = tuple(product(range(3), repeat=2))
    complement = {(j, j) for j in range(3)}
    slow = 1 - Q(1, 10**100)
    fast = Q(1, 100)
    second_level = Q(1, 200)
    threshold = Q(".9729")
    z = {time: 1 + 2*fast**time for time in (1, 2)}
    expected_double = {}
    selected = {(j, -j % 3) for j in range(3)}
    assert {g for g in group if all((r*g[0]+s*g[1]) % 3 == 0 for r, s in selected)} == complement
    assert {(r, s) for r, s in group if s == 0} != selected
    assert {(r, r) for r in range(3)} != selected
    assert z[1] < 1 + Q(".027")
    assert z[2] / z[1]**2 > threshold**2 + (1-threshold)**2
    # Adding a second eigenvalue at a fixed ratio in each sector leaves
    # the normalized entries unchanged and makes the squaring bound strict.
    doubled = {time: z[time]*(1+second_level**time) for time in (1, 2)}
    assert doubled[1] < 1 + Q(".027")
    assert doubled[2]/doubled[1]**2 > threshold**2 + (1-threshold)**2
    for time, d in product((1, 2), group):
        # The two nontrivial characters of each cyclic factor have equal weights.
        # In adapted coordinates c = (x-y,0) + (y,y) the transform factorizes.
        def table(x, y):
            first = 1 + (2 if (x-y) % 3 == 0 else -1)*slow**time
            second = 1 + (2 if y % 3 == 0 else -1)*fast**time
            return first*second*slow**(time*(d[1] != 0))/(3*z[time])

        entries = {(x, y): table(x, y) for x, y in group}
        assert min(entries.values()) > 0
        total = sum(entries[a, 0] for a in range(3))
        assert 0 <= 1-total <= Q("1e-80")
        if d[1] == 0:
            assert total == 1 and 0 < 1-entries[0, 0] < Q("1e-80")
        p = {}
        for r, s in group:
            terms = ((-r*x-s*y, value) for (x, y), value in entries.items())
            p[r, s] = 3*real_cubic_sum(terms)/len(group)
            eigenvalue = slow**((r != 0) + (d[1] != 0)) * fast**((r+s) % 3 != 0)
            assert p[r, s]*z[time] == eigenvalue**time
        assert {chi for chi, value in p.items() if value > threshold} == selected
        for alpha in range(3):
            # Counting measure on A and probability on H. Omitting either
            # normalization would give the wrong leading trace.
            mass = real_cubic_sum((-alpha*a, table(a, 0)) for a in range(3))
            projected = real_cubic_sum((-alpha*a, table(a+h, h))
                                       for a, h in group)/len(complement)
            assert mass == sum(p[alpha, s] for s in range(3))
            assert projected == p[alpha, -alpha % 3]
            assert 0 < projected <= mass <= 1
            assert projected*len(complement) > mass and mass/3 < projected
            if time == 1:
                expected_double[d, alpha] = z[time]**2*sum(p[alpha, s]**2 for s in range(3))
            else:
                assert expected_double[d, alpha] == z[time]*mass
                surplus = expected_double[d, alpha]*(1+second_level)**2 - doubled[2]*mass
                assert surplus == 2*second_level*expected_double[d, alpha] > 0
    print("Order-three phases, 9 shifts and 3 restriction classes at both times.")


def sign(character, element):
    """Dual pairing on the two binary coordinates."""
    return -1 if (character & element).bit_count() % 2 else 1


def weight(theta):
    """An algebraic test array on C^6. The two product terms have distinct scales."""
    def factor(i, c, shift):
        h = c >> 1
        a = (c & 1) ^ h
        n = 100_003 + 11*i + shift
        return (1 if a else n) * (n+2-h)
    return sum(prod(factor(i, c, shift) for i, c in enumerate(theta))
               for shift in (0, 150_002))


def shift(theta, i, c):
    return theta[:i] + (theta[i] ^ c,) + theta[i+1:]


def projection_tables():
    values = {theta: weight(theta) for theta in product(C, repeat=6)}
    z = Q(sum(values[w] for w in OMEGAS), DIVISOR)
    losses = []
    one_shift = {}
    for i, (x, _) in enumerate(EDGES):
        j = 5-i
        assert not set(EDGES[i]) & set(EDGES[j])
        table = {(c, d): Q(sum(values[shift(shift(w, i, c), j, d)]
                                 for w in OMEGAS if w[i] == 0), DIVISOR)
                 for c in C for d in C}
        assert all(0 < table[c, d] <= table[c, 0] for c, d in table)
        magnetic = 1-table[0, 0]/z
        electric = 1-sum(table[a, d] for a in A for d in C)/(len(C)*z)
        losses.extend((magnetic, electric))
        u = {d: 1-sum(table[c, d] for c in H)/(len(H)*z) for d in H}
        for c in H:
            one_shift[i, c] = 1-table[c, 0]/z
        total = sum(u.values())/len(H)
        wloss = {}
        for d in C:
            # Time x has two further temporal A averages and one C average.
            # Sum all magnetic A shifts. This counts each term once.
            full = {}
            selected = set()
            choices = [tuple(A) for _ in EDGES]
            choices[i] = C
            choices[j] = tuple(a ^ d for a in A)
            temporal_count = prod(len(choices[k]) for k in STARS[x])
            assert temporal_count == len(C)*len(A)**2
            for psi in C:
                terms = (sign(psi, e[i])*values[e] for e in product(*choices))
                full[psi] = Q(sum(terms), temporal_count)
                fourier = sum(sign(psi, c)*table[c, d] for c in C)/len(C)
                assert full[psi] == len(A)*fourier >= 0
                if full[psi]/z >= Q(".9729"):
                    selected.add(psi)
            assert {c for c in C if all(sign(psi, c) == 1 for psi in selected)} == set(H)
            assert {p ^ q for p in selected for q in selected} == selected
            assert len(selected) == len({p & 1 for p in selected}) == len(A)
            for alpha in A:
                sector = sum(sign(alpha, a)*table[a, d] for a in A)
                neutral = sum(sign(alpha, a)*table[a ^ c, d] for a in A for c in H)/len(H)
                assert sector == sum(full[p] for p in C if (p & 1) == alpha)
                assert neutral == sum(full[p] for p in C if (p & 1) == alpha
                                      and all(sign(p, c) == 1 for c in H))
                assert 0 <= neutral <= sector <= z
                if alpha == d == 0:
                    assert sector == z
                if d in H:
                    loss = (sector-neutral)/z
                    assert loss <= 2*u[d] <= 4*total
                    wloss[alpha, d] = loss
                    losses.append(loss)
        residual = total-sum(wloss.values())/len(wloss)
        assert 0 <= residual <= magnetic+electric
        assert residual == 1-sum(table[0, d] for d in H)/(len(H)*z)

    defect = max(losses)
    assert 0 < defect < Q(1, 10_000)
    for background in product(H, repeat=6):
        shifted = {w: values[tuple(c ^ b for c, b in zip(background, w))] for w in OMEGAS}
        for i in range(6):
            restricted = sum(term for w, term in shifted.items() if w[i] != 0)
            single = sum(values[shift(w, i, background[i])] for w in OMEGAS if w[i] != 0)
            assert restricted <= single <= DIVISOR*z*one_shift[i, background[i]]
    for theta, v in values.items():
        shifted = sum(values[tuple(c ^ b for c, b in zip(theta, w))] for w in OMEGAS)
        assert shifted <= DIVISOR*z
        ratio = v/(DIVISOR*z)
        if all(c in H for c in theta):
            assert 1-10_000*defect <= ratio <= 1
        else:
            assert ratio <= 3*defect
    sectors = 0
    for magnetic in product(C, repeat=3):
        good = all(c in H for c in magnetic)
        for charge in product(A, repeat=3):
            traces = {}
            for background in product(H, repeat=3):
                trace = Q(0)
                for mixed in product(A, repeat=3):
                    theta = tuple(e ^ a for e, a in zip(background, mixed)) + magnetic
                    phase = prod(sign(p, a) for p, a in zip(charge, mixed))
                    trace += phase*values[theta]
                traces[background] = trace/(DIVISOR*z)
                if good:
                    assert abs(traces[background]-1) <= 2*10_000*defect
                else:
                    assert abs(traces[background]) <= 3*defect
            trivial = sum(traces.values())/len(traces)
            assert 0 <= trivial <= traces[0, 0, 0] <= 1
            assert traces[0, 0, 0]-trivial <= 4*10_000*defect
            sectors += 1
    print(f"{len(values)} twists and {sectors} spatial background and charge pairs.")


def subgroup_lattice(moduli):
    """Enumerate the subgroups by repeatedly adjoining a generator."""
    group = set(product(*(range(m) for m in moduli)))

    def add(x, y):
        return tuple((a+b) % m for a, b, m in zip(x, y, moduli))

    identity = (0,)*len(moduli)
    cyclic = {}
    for g in group:
        powers = set()
        x = identity
        while x not in powers:
            powers.add(x)
            x = add(x, g)
        assert x == identity
        cyclic[g] = powers
    subgroups = {frozenset({identity})}
    queue = list(subgroups)
    while queue:
        subgroup = queue.pop()
        for g in group-subgroup:
            larger = frozenset(add(x, y) for x in subgroup for y in cyclic[g])
            if larger not in subgroups:
                queue.append(larger)
                subgroups.add(larger)
    return group, add, subgroups


def classification():
    groups = [(n,) for n in range(1, 17)] + [(2, 2), (2, 2, 2), (2, 4), (2, 6), (3, 3)]
    cases = 0
    for moduli in groups:
        group, add, subgroups = subgroup_lattice(moduli)
        for a in subgroups:
            splits = 0
            for h in subgroups:
                projection = {add(x, y): x for x in a for y in h}
                if len(projection) != len(group) or len(a)*len(h) != len(group):
                    continue
                splits += 1
                for d in subgroups:
                    image = {projection[x] for x in d}
                    kernel = len(d & h)
                    assert len(d) == kernel*len(image)
                    index, rem = divmod(len(a), len(image))
                    assert rem == 0
                    k = index*kernel
                    count = Q(len(a)**3*kernel**6, len(d)**3)
                    assert count == k**3
                    complement = len(d & h) == 1 and {add(x, y) for x in d for y in h} == group
                    assert (k == 1) == complement
                    cases += 1
            if len(moduli) == 1:
                assert splits == int(gcd(len(a), len(group)//len(a)) == 1)
    print(f"{len(groups)} finite abelian groups and {cases} choices of splitting and test subgroup.")


if __name__ == "__main__":
    support_graphs()
    cubic_characters()
    projection_tables()
    classification()
