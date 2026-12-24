"""Exact free-word and counting tests for strip linearization and slice sums."""

from itertools import product, permutations
from collections import Counter

D = 4
B = 2
origin = (0,) * D
points = list(product(range(-B, B + 1), repeat=D))


def shift(x, i, n=1):
    y = list(x)
    y[i] += n
    return tuple(y)


def concat(*words):
    out = []
    for word in words:
        for g in word:
            if out and out[-1] == -g:
                out.pop()
            else:
                out.append(g)
    return tuple(out)


def inv(w):
    return tuple(-i for i in reversed(w))


def links():
    return {
        (x, i): (j + 1,)
        for j, (x, i) in enumerate((x, i) for x in points for i in range(D) if x[i] < B)
    }


U = links()


def frame(order, x):
    path = ()
    y = origin
    for i in order:
        while y[i] < x[i]:
            path = concat(path, U[y, i])
            y = shift(y, i)
        while y[i] > x[i]:
            y = shift(y, i, -1)
            path = concat(path, inv(U[y, i]))
    return path


def audit(order):
    P = {x: frame(order, x) for x in points}
    Q = {(x, i): concat(P[x], U[x, i], inv(P[shift(x, i)])) for x, i in U}

    def V(z, i, j):
        return concat(Q[z, i], Q[shift(z, i), j], inv(Q[shift(z, j), i]), inv(Q[z, j]))

    counts = Counter()
    slices = Counter()
    weights = Counter()
    longest = 0
    backwards = 0
    for index, (x, i) in enumerate(U):
        later = order[order.index(i) + 1 :]
        z = tuple(0 if k in later else x[k] for k in range(D))
        word = ()
        if Q[z, i]:
            raise ArithmeticError("initial edge outside the tree")
        occurrences = Counter()
        for j in later:
            while z[j] != x[j]:
                sign = 1 if z[j] < x[j] else -1
                y = shift(z, j, sign)
                base = z if sign > 0 else y
                p = (base, min(i, j), max(i, j))
                if Q[base, j] or Q[shift(base, i), j]:
                    raise ArithmeticError("higher-coordinate edge outside the tree")
                if base[order[0]] != x[order[0]]:
                    raise ArithmeticError("first-coordinate slice mismatch")
                word = concat(inv(V(base, i, j)) if sign > 0 else V(base, i, j), word)
                if word != Q[y, i]:
                    raise ArithmeticError(("word equality", order, x, i, j, z))
                occurrences[p] += 1
                z = y
                backwards += int(sign < 0)
        if word != Q[x, i] or max(occurrences.values(), default=0) > 1:
            raise ArithmeticError("word or multiplicity")
        length = sum(occurrences.values())
        longest = max(longest, length)
        if length != sum(abs(x[j]) for j in later):
            raise ArithmeticError("length bound")
        weight = (17 * index + 33) % 37
        slices[x[order[0]]] += weight
        counts.update(occurrences)
        for p in occurrences:
            weights[p] += weight
    lhs = sum(v * v for v in weights.values())
    rhs = longest * sum(slices.values()) * max(slices.values())
    if not 0 < lhs <= rhs:
        raise ArithmeticError("slice norm test")
    return (
        len(U),
        sum(counts.values()),
        backwards,
        longest,
        max(counts.values()),
        lhs,
        rhs,
    )


if __name__ == "__main__":
    out = [audit(o) for o in permutations(range(D))]
    print(
        "orders, edge words, single-step equalities, negative steps",
        len(out),
        *(sum(row[k] for row in out) for k in range(3)),
    )
    print(
        "max row count, max column count", *(max(row[k] for row in out) for k in (3, 4))
    )
    print("sample weighted Cauchy inequality", out[0][-2], "<=", out[0][-1])
