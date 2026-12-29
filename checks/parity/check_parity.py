"""Exact finite checks for parity of matched samples and spectral tails."""

from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import factorial, prod

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def det(a):
    # Laplace expansion, including the empty determinant for a 1-by-1 pivot.
    if not a:
        return 1
    return sum((-1)**j*b*det([row[:j]+row[j+1:] for row in a[1:]])
               for j, b in enumerate(a[0]))


def minor(a, rows, cols):
    return [[a[i][j] for j in cols] for i in rows]


def total(a):
    return sum(map(sum, a))


def parity_tv(a, m):
    """Enumerate both experiments on ordered samples, including collisions."""
    orderings = [[], []]
    for p in permutations(range(m)):
        odd = sum(p[i] > p[j] for i, j in combinations(range(m), 2)) % 2
        orderings[odd].append(p)
    denom = total(a)**m * len(orderings[0])
    assert len(orderings[0]) == len(orderings[1])
    mass = [0, 0]
    distance = 0
    for xs, ys in product(product(range(len(a)), repeat=m), repeat=2):
        weights = [sum(prod(a[x][ys[j]] for x, j in zip(xs, p)) for p in group)
                   for group in orderings]
        distance += abs(weights[0]-weights[1])
        for i in (0, 1):
            mass[i] += weights[i]
    assert mass == [denom, denom]
    return F(distance, 2*denom)


def pivots(a, k):
    subsets = list(combinations(range(len(a)), k))
    for x, y in product(subsets, repeat=2):
        b = minor(a, x, y)
        if value := det(b):
            yield x, y, b, value


def check_law(kernel):
    # Use the integer kernel before normalizing its Hilbert-Schmidt norm.
    n = len(kernel)
    a = [[v*v for v in row] for row in kernel]
    z = total(a)
    values = [None]
    for k in range(1, n+1):
        mass = sum(abs(v) for _, _, _, v in pivots(a, k))
        values.append(F(factorial(k)*mass, z**k))
        if 2 <= k <= 3:
            assert parity_tv(a, k) == values[k]
    assert values[1] == 1
    strict_loss = False
    for k in range(1, n):
        if not values[k]:
            assert values[k+1] == 0
            continue
        weighted, mass = 0, 0
        for x, y, b, v in pivots(a, k):
            mass += abs(v)
            # det(B) Q = A(:,Y) adj(B) A(X,:). In the adjugate the
            # deleted row is j, the deleted column is i.
            adj = [[(-1)**(i+j)*det(minor(b, [s for s in range(k) if s != j],
                                             [s for s in range(k) if s != i]))
                    for j in range(k)] for i in range(k)]
            for i, j in product(range(n), repeat=2):
                prediction = sum(a[i][y[u]]*adj[u][w]*a[x[w]][j]
                                 for u, w in product(range(k), repeat=2))
                residual = v*a[i][j]-prediction
                assert residual == det(minor(a, x+(i,), y+(j,)))
                weighted += abs(residual)
        expectation = F(weighted, mass*z)
        bound = (k+1)*values[k+1]/values[k]
        assert expectation <= bound
        strict_loss |= expectation < bound
    for d in range(1, n):
        ratio = min(values[k+1]/values[k] for k in range(1, d+1) if values[k])
        assert ratio**d <= values[d+1]
    return values, strict_loss


def l1(a, b):
    return sum(abs(x-y) for x, y in zip(a, b))


def check_net(p, q, d, t, eig2):
    """Round normalized signed rows by a greedy separated net."""
    delta = sum(map(l1, p, q))
    centers = []
    error = F(0)
    for row, target in zip(q, p):
        norm = sum(map(abs, row))
        assert norm > 0
        u = [x/norm for x in row]
        if not any(l1(u, v) <= t for v in centers):
            centers.append(u)
        v = min(centers, key=lambda w: l1(u, w))
        error += l1(target, [norm*x for x in v])
    cap = 2*d*3**(d-1)*t**(1-d)
    assert len(centers) <= cap and error <= delta+t*(1+delta)
    m = d+1
    c = m*(m+1)//2-m+1
    tail = sum(eig2[d:])
    bound = cap*c*c*delta+delta+t*(1+delta)
    assert tail <= len(centers)*eig2[d]+error <= bound
    return bound


def check_walsh(weights):
    # The four columns divided by two give rational orthonormal eigenvectors.
    h = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
    states = range(4)
    pairs = list(product(states, repeat=2))
    assert list(weights) == sorted(weights, reverse=True) and min(weights) > 0

    def expand(w):
        return [[sum(w[l]*h[i][l]*h[j][l] for l in range(len(w)))
                 for j in states] for i in states]

    kernel = expand(weights)
    assert min(map(min, kernel)) >= 0
    check_law(kernel)
    z = 16*sum(x*x for x in weights)
    p = [[F(x*x, z) for x in row] for row in kernel]
    eig2 = [F(16*x*x, z) for x in weights]
    assert total(p) == sum(eig2) == 1
    coeff = [F(sum(weights[i]*weights[j] for i, j in pairs if i ^ j == l), z)
             for l in states]
    assert expand(coeff) == p
    signed = False
    for d in (1, 2, 3):
        m = d+1
        c = m*(m+1)//2-m+1
        q = expand(coeff[:d])
        signed |= min(map(min, q)) < 0
        delta = sum(map(l1, p, q))
        # The frame operator on Sym_m groups ordered entries (i,j) by
        # i XOR j. Each nonempty block has one eigenvalue, count / m.
        modes = list(product(range(m), repeat=2))
        spectrum = [F(sum(i ^ j == l for i, j in modes), m) for l in states]
        assert sum(spectrum) == m and max(spectrum) <= 1
        assert sorted(spectrum, reverse=True)[d] >= F(1, c)
        # H has H[0,d] = H[d,0] = 1. The corresponding bounded probe
        # f(x) = u(x)^T H u(x) annihilates every column of q.
        f = [F(2*h[x][d], m) for x in states]
        assert max(map(abs, f)) <= 1
        assert all(sum(f[x]*q[x][y] for x in states) == 0 for y in states)
        value = sum(f[x]*p[x][y]*f[y] for x, y in pairs)
        hs2 = sum((sum(f[x]*h[x][i]*h[x][j] for x in states)/4)**2
                  for i, j in modes)
        # Each of the m*spectrum[d] entries in the block has value 2/m.
        # At m=4 the block has four entries while H contains just two.
        assert hs2 == 4*spectrum[d]/m >= F(2, c*c)
        assert delta >= value >= eig2[d]*hs2 and eig2[d] <= c*c*delta
        for t in (F(1), F(1, 2), F(1, 10000)):
            bound = check_net(p, q, d, t, eig2)
            if weights[0] == 10**9 and d == 2 and t == F(1, 10000):
                assert 0 < bound < F(1, 10)
    return signed


def check_ranks():
    # Gram vectors (1,0), (0,1), (1,1). The square has rank three.
    root = [[1, 0, 1], [0, 1, 1], [1, 1, 2]]
    assert det(root) == 0 and det(minor(root, (0, 1), (0, 1))) == 1
    values, strict = check_law(root)
    assert values[3] == F(3, 250) and strict
    # Dropping positivity as an operator allows the reverse phenomenon.
    # The square is the Gram matrix of (3,0), (0,4), (3,4).
    indefinite = [[3, 0, 3], [0, 4, 4], [3, 4, 5]]
    assert det(indefinite) == -24
    values, _ = check_law(indefinite)
    assert values[3] == 0 < values[2]


if __name__ == "__main__":
    check_ranks()
    assert check_walsh((1, 1, 1, 1))
    check_walsh((9, 4, 3, 2))
    check_walsh((10**9, 2*10**8, 11, 1))
    print("Parity, pivot residuals, signed row nets and spectral bounds checked exactly.")
