"""Run with python -B checks/covers/check_local_spin.py on Python 3.10+."""
from itertools import product
from math import prod
from random import Random

if not __debug__:
    raise RuntimeError("Enable assertions")


def grid(sides):
    return list(product(*(range(n) for n in sides)))


def shifts(sides):
    points = grid(sides)
    ids = {x: i for i, x in enumerate(points)}
    return [[ids[tuple((a+(i == j)) % n for i, (a, n) in enumerate(zip(x, sides)))]
             for x in points] for j in range(len(sides))]


def diff(bits, perm):
    return sum((bits[i] ^ bits[j]) << i for i, j in enumerate(perm))


def mixed(bits, perms):
    for p in perms:
        value = diff(bits, p)
        bits = [(value >> j) & 1 for j in range(len(bits))]
    return value


def rank(sides):
    ids = {x: i for i, x in enumerate(grid(sides))}
    basis = {}
    for x in ids:
        row = 0
        for v in product((0, 1), repeat=len(sides)):
            y = tuple((a+b) % n for a, b, n in zip(x, v, sides))
            row ^= 1 << ids[y]
        while row:
            k = row.bit_length()-1
            if k not in basis:
                basis[k] = row
                break
            row ^= basis[k]
    return len(basis)


rng = Random(20261230)
cases = 0
for lengths in [(3, 3, 3, 3), (3, 4, 5, 3), (4, 4, 4, 4), (3, 5, 6, 7)]:
    assert rank(lengths) == prod(n-1 for n in lengths)
    for axis in range(4):
        sides = lengths[axis:]+lengths[:axis]
        full, layer = shifts(sides), shifts(sides[1:])
        w = prod(sides[1:])
        for _ in range(5):
            bits = [rng.getrandbits(1) for _ in range(prod(sides))]
            rows = [bits[i:i+w] for i in range(0, len(bits), w)]
            bulk = mixed(bits, full).bit_count()
            edges = sum(diff(bits, p).bit_count() for p in full)
            cells, twice_edges = 0, 0
            for u, v in zip(rows, rows[1:]+rows[:1]):
                cells += (mixed(u, layer) ^ mixed(v, layer)).bit_count()
                twice_edges += 2*sum(a ^ b for a, b in zip(u, v))
                twice_edges += sum(diff(z, p).bit_count() for p in layer for z in (u, v))
            assert (cells, twice_edges) == (bulk, 2*edges)
            cases += 1

for t in [*range(3, 1002), 10**12]:
    a = 2*t-1
    v = (4*t)**4
    assert 4*(16*(2*t)**4+v) == 8*v
    assert 8*(2*t*(2*t)**3+(2*t)**4) == v
    x0 = (2*t-1)**4-2*(t-1)*(2*t-1)**3
    d0 = (4*t-1)**4-16*(2*t-1)**4
    assert x0 == a**3 and d0-32*x0 == 24*a*a+8*a+1
    assert x0 > 1 and d0-32*x0 > 2*24

print("4 binary ranks, %d layer gluing comparisons and 1000 error margins passed." % cases)
