"""Exact U(2) Fourier bounds and a finite-center shell test on Q8."""

from fractions import Fraction
from functools import cache
from itertools import product
from math import comb, factorial, prod


def multiplicity(n, spin, charge):
    # The integer spin label is twice the SU(2) spin.
    if n < max(spin, abs(charge)) or (n - charge) % 2 or (n - spin) % 2:
        return 0
    r = (n - spin) // 2
    su2 = comb(n, r) - (comb(n, r - 1) if r else 0)
    return comb(n, (n + charge) // 2) * su2


@cache
def coefficient(spin, charge):
    # At beta = 4 the tensor power parameter is 1. Omit exp(-4) throughout.
    cutoff = 96
    weights = [
        Fraction(multiplicity(n, spin, charge), factorial(n) * (spin + 1))
        for n in range(cutoff + 1)
    ]
    partial = sum(weights)
    first = sum(n * w for n, w in enumerate(weights))
    assert partial > 0

    def tail(start):
        return Fraction(4**start, factorial(start)) / (1 - Fraction(4, start + 1))

    upper = partial + tail(cutoff + 1)
    # The lower endpoint makes the claimed shift inequality harder to satisfy.
    mean_lower = first / upper
    return partial, upper, mean_lower


def check_coefficients():
    # Independent small tensor decompositions check both multiplicity and parity.
    blocks = {(0, 0): 1}
    for n in range(14):
        assert sum((k + 1) * m for (k, _), m in blocks.items()) == 4**n
        assert all(multiplicity(n, k, q) == m for (k, q), m in blocks.items())
        new = {}
        for (k, q), m in blocks.items():
            for target in (k - 1, k + 1):
                if target >= 0:
                    for u in (q - 1, q + 1):
                        new[target, u] = new.get((target, u), 0) + m
        blocks = new

    checked = 0
    for q, k in product(range(-16, 17), range(25)):
        if (q - k) % 2:
            continue
        _, old_upper, mean_lower = coefficient(k, q)
        for new in range(abs(k - 2), k + 3, 2):
            # Tensor by spin label 2 and charge 0, in the second tensor power.
            new_lower, _, _ = coefficient(new, q)
            assert new_lower * 16 * (mean_lower + 2) ** 2 >= old_upper
            checked += 1
    high = coefficient(26, 0)[1] / coefficient(24, 0)[0]
    low = coefficient(2, 0)[0] / coefficient(0, 0)[1]
    assert high < low / 20
    print(f"U(2) verified {checked} neutral shifts with rational tail bounds")


# Q8 irreducibles 0, 1, 2, 3 are the characters of Q8/{+1,-1}.
# The faithful two-dimensional representation is 4. All are self-dual.
def tensor(labels):
    irreps = {0}
    for label in labels:
        result = set()
        for current in irreps:
            if label == current == 4:
                result.update(range(4))
            elif 4 in (label, current):
                result.add(4)
            else:
                result.add(label ^ current)
        irreps = result
    return irreps


def patch(boundary, root):
    # Four spokes of the 3 x 3 square. Each outer arc has a degree-two corner.
    spokes = list(boundary)
    arcs = [0] * 4
    if root not in tensor(spokes):
        if boundary.count(4) % 2 != int(root == 4):
            return None
        # A fundamental loop around one square repairs a mismatch of characters.
        assert 4 not in spokes
        spokes[0] = spokes[1] = arcs[0] = 4
    assert root in tensor(spokes)
    for i, required in enumerate(boundary):
        assert required in tensor((spokes[i], arcs[i - 1], arcs[i]))
        assert 0 in tensor((arcs[i], arcs[i]))
    return spokes + arcs * 2


def check_shell():
    # Normalized one-edge eigenvalues for the defining Wilson action at log(2).
    values = [Fraction(a, 32) for a in (17, 1, 1, 1, 3)]
    assert sum(values[:4]) + 4 * values[4] == 1
    accepted, rejected, repaired = 0, 0, 0
    for boundary in product(range(5), repeat=4):
        for root in range(5):
            labels = patch(boundary, root)
            same_center = boundary.count(4) % 2 == int(root == 4)
            assert (labels is not None) == same_center
            if labels is None:
                rejected += 1
                continue
            accepted += 1
            repaired += root not in tensor(boundary)
            coefficient_out = prod(values[i] for i in labels)
            assert coefficient_out >= min(values) ** 12
    assert accepted + rejected == 5**5
    assert repaired == 4**4 * 3
    print(f"Q8 accepted {accepted} boundary/root choices including {repaired} repairs")
    print(f"Q8 rejected {rejected} mismatched center charges")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    check_coefficients()
    check_shell()
