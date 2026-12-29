"""Finite checks for the normalized cut laws and projection rounding."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, exp, isclose, log, prod, sqrt

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def close(x, y):
    assert isclose(x, y, rel_tol=2e-12, abs_tol=2e-13), (x, y)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def multiply(a, b):
    return [[dot(row, col) for col in zip(*b)] for row in a]


def inner(a, b):
    return sum(dot(x, y) for x, y in zip(a, b))


def normalize(a):
    size = sqrt(inner(a, a))
    return [[x/size for x in row] for row in a]


def cube(a):
    return multiply(multiply(a, a), a)


def check_information(s, leading):
    mu = [dot(row, row) for row in s]
    pairs = list(product(range(len(s)), repeat=2))
    affinity = sum(s[i][j]*sqrt(mu[i]*mu[j]) for i, j in pairs)
    info = sum(s[i][j]**2*log(s[i][j]**2/(mu[i]*mu[j]))
               for i, j in pairs if s[i][j])
    assert leading+1e-14 >= affinity >= exp(-info/2)-1e-14
    s3 = cube(s)
    assert -log(inner(s3, s3))/2 <= 1.5*info+1e-14
    return info


def check_boxes():
    # Verify the telescoping identities on a basis of all symmetric readings.
    shapes = list(combinations_with_replacement((1, 2, 3), 3))
    assert len(shapes) == 10
    for key in combinations_with_replacement((1, 2, 3), 4):
        def f(k, y):
            return F(tuple(sorted((k,)+y)) == key)

        w = {y: f(1, y)+f(3, y)-2*f(2, y) for y in shapes}
        h = {y: (3*f(1, y)-f(3, y))/2 for y in shapes}
        check_weights(f, w, h, exact=True)

    # A symmetric trace model with eigenvalues 1, exp(-1/t^4) per site.
    # T has constant and alternating eigenvectors. For transverse volume m,
    # K=T^m. Each transition matrix has nonnegative entries.
    def f(k, y):
        return log(1+exp(-k*prod(y)))

    w, h = {}, {}
    for y in shapes:
        def root(k):
            q = exp(-k*prod(y)/2)
            return normalize([[1+q, 1-q], [1-q, 1+q]])

        s, other = root(1), root(3)
        s3 = cube(s)
        close(inner(other, normalize(s3)), 1)
        w[y] = -2*log(inner(s, other))
        h[y] = -log(inner(s3, s3))/2
        close(w[y], f(1, y)+f(3, y)-2*f(2, y))
        close(h[y], (3*f(1, y)-f(3, y))/2)
        # The leading eigenvalue is the row sum in this example.
        check_information(s, sum(s[0]))
    assert max(w.values()) > 0.05
    check_weights(f, w, h, exact=False)


def check_weights(f, w, h, exact):
    corners = [f(1, (3,)*j+(1,)*(3-j)) for j in range(4)] + [f(3, (3,)*3)]
    d = (81*corners[0]-corners[4])/80
    j = sum(comb(4, i)*x for i, x in enumerate(corners))/16-f(2, (2,)*3)
    dw = sum(3**(3-i)*h[(1,)*(3-i)+(3,)*i] for i in range(4))/40
    jw = sum(sum(w[tuple(sorted(a+(2,)*(3-i)))] for a in product((1, 3), repeat=i))
             / 2**(i+1) for i in range(4))
    if exact:
        assert (d, j) == (dw, jw)
    else:
        close(d, dw)
        close(j, jw)
        assert d > 0 and j > 0


def check_laws():
    # Disjoint supports, including nonuniform marginals within each cell.
    for d in (1, 2, 5):
        p = [[F((i//2 == j//2)*(9, 16)[i%2]*(9, 16)[j%2], 625*d)
              for j in range(2*d)] for i in range(2*d)]
        assert sum(map(sum, p)) == 1
        s = [[sqrt(x) for x in row] for row in p]
        for x, y in zip(multiply(s, s), s):
            for a, b in zip(x, y):
                close(a*sqrt(d), b)
        s3 = cube(s)
        close(inner(s, normalize(s3)), 1)
        close(-log(inner(s3, s3))/2, log(d))
        close(check_information(s, 1/sqrt(d)), log(d))

    # Unequal weights on disjoint cells, or equal weights with overlap.
    # The latter mixes (3/4,1/4) and (1/4,3/4) product laws.
    for s in ([[0.8, 0], [0, 0.6]],
              [[sqrt(5)/4, sqrt(3)/4], [sqrt(3)/4, sqrt(5)/4]]):
        close(inner(s, s), 1)
        assert inner(s, normalize(cube(s))) < 0.999
        check_information(s, sum(s[0]))  # top eigenvalue in these cases

    # A signed PSD matrix with K^2=3K has the same cut law at t and 3t.
    # Taking an entrywise absolute value breaks the cubic relation.
    k = [[2, 1, 1], [1, 2, -1], [1, -1, 2]]
    assert multiply(k, k) == [[3*x for x in row] for row in k]
    s = normalize([list(map(abs, row)) for row in k])
    assert inner(s, normalize(cube(s))) < 0.99


def det(a):
    n = len(a)
    total = F(0)
    for p in permutations(range(n)):
        inv = sum(p[i] > p[j] for i, j in combinations(range(n), 2))
        total += (-1)**inv * prod(a[i][p[i]] for i in range(n))
    return total


def check_frame(d, parameter):
    # Rational unit directions in two bases with row lengths 3/5 and 4/5.
    basis = [[F(i == j) for j in range(d)] for i in range(d)]
    rotated = [row[:] for row in basis]
    if parameter < 0:
        rotated[0][0] = F(-1)
    else:
        c = F(parameter**2-1, parameter**2+1)
        s = F(2*parameter, parameter**2+1)
        for i in range(1, d):
            a, b = rotated[i-1], rotated[i]
            rotated[i-1] = [c*x+s*y for x, y in zip(a, b)]
            rotated[i] = [c*y-s*x for x, y in zip(a, b)]
    u = basis+rotated
    r = [F(3, 5)]*d+[F(4, 5)]*d
    mu = [x*x for x in r]
    xs = range(2*d)
    rho = [[dot(x, y) for y in u] for x in u]
    q = [[r[i]*r[j]*rho[i][j] for j in xs] for i in xs]
    assert multiply(q, q) == q and sum(q[i][i] for i in xs) == d
    neg2 = sum(min(F(0), x)**2 for row in q for x in row)
    energy = sum(q[i][j]**2*(1-rho[i][j]) for i, j in product(xs, repeat=2))
    assert max(0, energy-3*neg2)**2 <= d*d*neg2
    probs = {a: det([[q[i][j] for j in a] for i in a]) for a in combinations(xs, d)}
    assert min(probs.values()) >= 0 and sum(probs.values()) == 1
    for i in xs:
        assert sum(p for a, p in probs.items() if i in a) == mu[i]
    for i, j in combinations(xs, 2):
        two = sum(p for a, p in probs.items() if i in a and j in a)
        assert two == mu[i]*mu[j]*(1-rho[i][j]**2)
    eb = el = F(0)
    candidates = []
    for a, p in probs.items():
        b = sum(rho[i][j]**2 for i, j in permutations(a, 2))
        loss = sum(mu[x]*rho[x][i]**2*(1-rho[x][i]) for x, i in product(xs, a))
        eb += p*b
        el += p*loss
        if p:
            candidates.append((b+loss, loss, a))
    assert el == energy and eb <= 2*energy
    cost, loss, chosen = min(candidates)
    assert cost <= 3*energy
    if d > 1 and parameter == 10000:
        assert 0 < energy < F(1, 12)
    if energy < F(1, 12):
        cells = {i: [] for i in chosen}
        distance = F(0)
        for x in xs:
            i = max(chosen, key=lambda k: rho[x][k])
            cells[i].append(x)
            distance += 2*mu[x]*(1-rho[x][i])
        assert distance <= 4*loss
        if (8+2*d)*3*energy < 1:
            assert all(cells.values())
            # Compare Q with the projection onto normalized cell functions.
            overlap = sum(sum(q[x][y]*r[x]*r[y] for x, y in product(cell, repeat=2))
                          / sum(mu[x] for x in cell) for cell in cells.values())
            assert 0 <= 2*(d-overlap) <= 16*(8+2*d)*3*energy


if __name__ == "__main__":
    check_boxes()
    check_laws()
    for rank, parameter in product(range(1, 5), (-1, 1, 2, 7, 10000)):
        check_frame(rank, parameter)
    print("Ten cut shapes, product mixtures, signed obstruction and 20 rational frames checked.")
