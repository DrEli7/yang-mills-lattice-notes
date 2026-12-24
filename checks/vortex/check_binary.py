"""Binary cochains and rational bounds in the worked example."""

from fractions import Fraction as Q
from itertools import combinations, product

from check_tube import exp_hi, exp_lo


def rank(rows):
    basis = {}
    for value in rows:
        while value:
            key = value.bit_length()
            if key not in basis:
                basis[key] = value
                break
            value ^= basis[key]
    return len(basis)


def geometry(lengths):
    vertices = list(product(*(range(length) for length in lengths)))
    index = {v: k for k, v in enumerate(vertices)}
    volume = len(vertices)
    n = 4*volume
    incidence = [0]*n
    used_pairs = set()
    rows = []

    def shift(v, axis):
        w = list(v)
        w[axis] = (v[axis]+1) % lengths[axis]
        return tuple(w)

    for v in vertices:
        for label, (i, j) in enumerate(combinations(range(4), 2)):
            face = (4*index[v]+i, 4*index[shift(v, i)]+j,
                    4*index[shift(v, j)]+i, 4*index[v]+j)
            assert len(set(face)) == 4
            for link in face:
                incidence[link] += 1
            for pair in combinations(sorted(face), 2):
                assert pair not in used_pairs
                used_pairs.add(pair)
            row = sum(1 << e for e in face)
            if v[i] == v[j] == 0:
                row |= 1 << (n+label)
            rows.append(row)
    assert len(rows) == 6*volume and set(incidence) == {6}
    free_rank = rank(row & ((1 << n)-1) for row in rows)
    assert free_rank == 3*volume-3
    assert rank(rows) == free_rank+6
    print(f"{lengths} has {len(rows)} faces, rank {free_rank} and six independent twists.")
    return volume


def check():
    volume = geometry((3, 6, 6, 6))
    assert geometry((6, 6, 6, 6)) == 2*volume
    v = Q(7, 400)
    limit = Q(".01521")
    x = 12*volume*(1/exp_lo(14)+v*(5*v)**4/(1-5*v))
    assert x < limit
    assert exp_hi(limit) < Q(51, 50)
    assert 8/exp_hi(limit) > Q("7.87")
    print(f"Log-ratio bound {float(x):.11f} (rounded). Ordinary ratio exceeds 7.87.")


if __name__ == "__main__":
    check()
