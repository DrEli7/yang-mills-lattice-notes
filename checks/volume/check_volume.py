"""Exact small examples for prime rescaling of a transverse trace."""

from collections import Counter
from fractions import Fraction as F
from itertools import permutations, product
from math import factorial, prod

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def cycles(perm):
    unseen = set(range(len(perm)))
    while unseen:
        i = min(unseen)
        cycle = []
        while i in unseen:
            unseen.remove(i)
            cycle.append(i)
            i = perm[i]
        yield cycle


def rotate(term):
    """Conjugate by i -> i+1 and transport the color of each vertex."""
    perm, colors = term
    n = len(perm)
    return (tuple((perm[i-1]+1) % n for i in range(n)), colors[-1:] + colors[:-1])


def expansion(rows):
    """Row j-1 contains the d bases at length multiplier j."""
    n, d = len(rows), len(rows[0])
    assert n > d >= 1 and all(len(row) == d for row in rows)
    terms = {}
    for perm in permutations(range(n)):
        blocks = list(cycles(perm))
        sign = (-1)**(n-len(blocks))
        assert sign == (-1)**sum(perm[j] > perm[i] for i in range(n) for j in range(i))
        for assignment in product(range(d), repeat=len(blocks)):
            colors = [None]*n
            base = F(1)
            for block, color in zip(blocks, assignment):
                base *= rows[len(block)-1][color]
                for vertex in block:
                    colors[vertex] = color
            terms[perm, tuple(colors)] = sign, base
    assert len(terms) == prod(range(d, d+n))
    assert sum(sign for sign, _ in terms.values()) == 0
    return terms


def orbits(terms):
    remaining = set(terms)
    while remaining:
        first = next(iter(remaining))
        orbit = []
        current = first
        while current in remaining:
            assert terms[current] == terms[first]
            remaining.remove(current)
            orbit.append(current)
            current = rotate(current)
        assert current == first
        yield orbit


def counts(terms, key):
    signed = Counter()
    for sign, base in terms.values():
        signed[key(base)] += sign
    return signed


def check_prime(rows):
    p, d = len(rows), len(rows[0])
    terms = expansion(rows)
    fixed = set()
    for orbit in orbits(terms):
        assert len(orbit) in (1, p)
        if len(orbit) == 1:
            fixed.add(orbit[0])
    assert fixed == {(tuple((i+j) % p for i in range(p)), (c,)*p)
                     for j in range(p) for c in range(d)}

    # Independently evaluate the signed powers from Newton's recurrence.
    coefficients = counts(terms, lambda b: b)
    for power in (1, 2, 3, 5):
        sums = [sum(F(b)**power for b in row) for row in rows]
        elementary = [F(1)]
        for j in range(1, p+1):
            elementary.append(sum((-1)**i*elementary[j-1-i]*sums[i] for i in range(j))/j)
        assert factorial(p)*elementary[-1] == sum(c*b**power for b, c in coefficients.items())

    for key in (lambda b: b, lambda b: b == 0, lambda b: int(4*b)):
        signed = counts(terms, key)
        predicted = Counter(key(b**p) for b in rows[0])
        predicted.subtract(key(b) for b in rows[-1])
        for cluster in signed.keys() | predicted.keys():
            assert (signed[cluster]-predicted[cluster]) % p == 0
            if signed[cluster] == 0:
                assert predicted[cluster] == 0  # its absolute value is <= d < p
    return terms


def check_spectra():
    for p, d in ((2, 1), (3, 1), (3, 2), (5, 2), (5, 3), (5, 4)):
        arbitrary = [[F((j+3*c) % 7, 7) for c in range(d)] for j in range(p)]
        terms = check_prime(arbitrary)
        assert any(counts(terms, lambda b: b).values())
        # Exact finite rank with repeated roots, zeros and independent relabeling.
        weights = [F(2, 3), F(0), F(2, 3), F(1, 5)][:d]
        rows = [[weights[(i+j) % d]**j for i in range(d)] for j in range(1, p+1)]
        terms = check_prime(rows)
        positive = Counter(b for s, b in terms.values() if s > 0)
        negative = Counter(b for s, b in terms.values() if s < 0)
        assert positive == negative
        assert sorted(rows[-1]) == sorted(b**p for b in rows[0])


def check_clusters():
    # Perturb two coincident multisets. Equality survives in clusters, not at each base.
    eps = F(1, 10**12)
    rows = [[1, 0], [eps, 1-eps], [1-2*eps, eps]]
    terms = check_prime(rows)
    plus, minus = [sorted(b for s, b in terms.values() if s == a) for a in (1, -1)]
    assert 0 < max(abs(a-b) for a, b in zip(plus, minus)) <= 2*eps
    assert all(abs(sum(a**k-b**k for a, b in zip(plus, minus))) <= 2*k*len(plus)*eps
               for k in range(1, len(plus)+1))
    assert all(v == 0 for v in counts(terms, lambda b: b > F(1, 2)).values())


def check_composite():
    # For n=4 the three double transpositions contribute +3 at 3^2.
    # This orbit contribution would be lost by keeping only b_1^4 and b_4.
    rows = [[2], [3], [5], [7]]
    terms = expansion(rows)
    signed = counts(terms, lambda b: b)
    assert signed[9] == 3 and 9 not in (rows[0][0]**4, rows[-1][0])
    assert sorted(len(o) for o in orbits(terms) if terms[o[0]][1] == 9) == [1, 2]


def check_boxes():
    # Independent two-level chains in four directions, with two copies.
    q, p = F(1, 4), 3
    for x in (6, 8, 10):
        y = x+1
        boxes = ((p*x, y, x, x), (x, p*y, x, x))
        volume = prod(boxes[0])
        assert prod(boxes[1]) == volume
        values = []
        bound = 4*p*y*x*x*q**x
        assert bound < 1
        for sides in boxes:
            z = 2*prod((1+q**a)**(volume//a) for a in sides)
            # If sum of all increments <= bound, expand and majorize by a geometric sum.
            assert sum((volume//a)*q**a for a in sides) <= bound
            assert 2 < z <= 2/(1-bound)
            values.append(z)
        assert 0 < values[1]-values[0] <= 2*bound/(1-bound)

    # A varying second bulk weight can survive even on growing cubes.
    for l in (3, 4, 6, 8):
        base = 1-F(1, l**4)
        assert F(1, 3) < base**(l**4) < F(1, 2)
        assert F(1, 2)**(l**4) < F(1, 10**10)


if __name__ == "__main__":
    check_spectra()
    check_clusters()
    check_composite()
    check_boxes()
    print("Prime orbits, signed clusters, the composite obstruction and box models checked.")
