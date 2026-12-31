"""Checks for the successive slab comparison. Uses only the standard library."""

from fractions import Fraction as Q
from itertools import product
from math import exp, fsum, isclose, log, log1p, prod

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def mm(a, b):
    return [[sum(u*v for u, v in zip(row, col)) for col in zip(*b)]
            for row in a]


def tr(a):
    return sum(v[i] for i, v in enumerate(a))


def endpoint_costs():
    # A positive Gram matrix with nonconstant diagonal.
    k = [[5, 2, 1], [2, 4, 2], [1, 2, 6]]
    power = {1: k}
    for j in range(2, 42):
        power[j] = mm(power[j-1], k)

    def z(j):
        return tr(power[j])

    ncases = failures = 0
    for r, gaps in [(2, (2,)), (2, (9,)), (4, (10,)), (2, (2, 2)),
                    (2, (3, 2)), (3, (5, 8)), (2, (2, 2, 5)),
                    (3, (5, 3, 7)), (2, (4, 2, 2, 3))]:
        n = len(gaps)
        m = r*n+sum(gaps)
        psum = qsum = num = 0
        for ends in product(range(3), repeat=2*n):
            internal = bridging = 1
            for i, gap in enumerate(gaps):
                x, y, w = ends[2*i], ends[2*i+1], ends[(2*i+2) % (2*n)]
                internal *= power[r][x][y]
                bridging *= power[gap][y][w]
            p, q = internal*bridging, internal**2
            psum += p
            qsum += q
            assert (p*p) % q == 0
            num += (p*p)//q
        assert psum == z(m) and qsum == z(2*r)**n
        collision = Q(num*qsum, psum**2)
        assert collision == Q(z(2*r)**n * prod(z(2*d) for d in gaps), z(m)**2)
        assert collision >= 1
        # Raise to integer powers to avoid taking logarithms for the bound.
        assert collision**r <= Q(z(2*r)**m, z(m)**(2*r))
        if n == 1:
            assert collision**m <= Q(z(2*r)**m, z(m)**(2*r))
        if max(gaps) > r:
            failures += collision != Q(z(2*r)**(2*n), z(m)**2)
        ncases += 1
    assert failures == 7
    return ncases, failures


def kl(p, q):
    return fsum(x*log(x/y) for x, y in zip(p, q) if x)


def collision(p, q):
    return log(fsum(x*x/y for x, y in zip(p, q)))


def near(x, y):
    assert isclose(x, y, abs_tol=5e-12, rel_tol=2e-13), (x, y)


def logsum(arr):
    peak = max(arr)
    return peak + log(fsum(exp(x-peak) for x in arr))


def ring_model(m, widths, u, offset):
    # A hidden sector chooses independent two-state rings on every
    # coordinate line. One-site spin correlations come from eigenvalues
    # 1,u. The sector fugacity is a scalar per site and cancels from
    # the conditional ring law. Include all four directions in log Z.
    v0, v1, v2 = (2*t for t in widths)
    r0, r1, r2 = widths
    assert m//v1 == m//v2 == 2
    # Tune once on the initial cube so both sectors have visible mass.
    # Keep this per-site weight unchanged in every auxiliary box.
    weight = (4*(log1p(u[1]**m)-log1p(u[0]**m))/m + offset/m**4, 0)
    shapes = [(m,)*4, (v0, m, m, m), (v0, v1, m, m), (v0, v1, v2, m)]

    def levels(shape):
        vol = prod(shape)
        return [vol*z+fsum(vol//l * log1p(w**l) for l in shape)
                for z, w in zip(weight, u)]

    def pressure(shape):
        return logsum(levels(shape))/prod(shape)

    def mix(shape, values):
        logs = levels(shape)
        normal = logsum(logs)
        return fsum(x*exp(b-normal) for x, b in zip(values, logs))

    # Four sites arranged in a 2 by 2 grid. At each site read the
    # spins of the two crossing rings, coded as a single four-letter
    # observation. All lines use the same coordinate on the last axis.
    def corr(w, delta):
        return (w**delta + w**(m-delta))/(1+w**m)

    def pair(w, distance, x, y):
        return 1+x*y*corr(w, distance)

    laws = [[] for _ in range(4)]
    letters = list(product((-1, 1), repeat=2))
    outcomes = list(product(letters, repeat=4))
    for out in outcomes:
        a, b, c, d = out
        block = [pair(w, v1, a[0], c[0])*pair(w, v1, b[0], d[0])
                 * pair(w, v2, a[1], b[1])*pair(w, v2, c[1], d[1])/256
                 for w in u]
        for i in (0, 1):
            laws[i].append(mix(shapes[i], block))
        laws[2].append(prod(mix(shapes[2], [pair(w, v2, x[1], y[1])/16 for w in u])
                            for x, y in ((a, b), (c, d))))
        laws[3].append(1/256)
    for law in laws:
        near(fsum(law), 1)
        assert min(law) > 0
    for j in range(4):
        for letter in letters:
            near(fsum(x for x, y in zip(laws[0], outcomes) if y[j] == letter), 0.25)

    cost = [collision(laws[i], laws[i+1]) for i in range(3)]
    assert min(cost) > 1e-12, cost
    actual = kl(laws[0], laws[3])
    assert actual > 0
    power_bound = 4*cost[0]+2*cost[1]+cost[2]
    assert actual <= power_bound+1e-12
    # Direct check of the fractional likelihood-ratio step.
    f = [(x/y)**0.125 for x, y in zip(laws[0], laws[3])]
    near(fsum(y*t**8 for y, t in zip(laws[3], f)), 1)
    assert actual <= 8*log(fsum(x*t for x, t in zip(laws[0], f)))+1e-12
    p = list(map(pressure, shapes))
    for i, multiplier in enumerate((2, 4, 4)):
        assert cost[i] <= multiplier*r0*m**3*(p[i+1]-p[i])+1e-10
    final = 8*r0*m**3*(p[3]-p[0])
    assert power_bound <= final+1e-10
    excess = (p[3]-p[0])*prod(shapes[3])
    near(final, m*m*excess/(r1*r2))
    assert final <= 16*(m//v1)*(m//v2)*excess+1e-10
    return actual, power_bound


def chain_check():
    # A hidden-variable list with two readings per line and remote W.
    table = {}
    for bits in product((0, 1), repeat=7):
        z = bits[-1]
        num = 1+z
        for i in range(1, 6):
            num *= (5 if bits[i] == (bits[i-1] ^ z) else 2)
        table[bits] = Q(num, 6*7**5)
    assert sum(table.values()) == 1

    def entropy(indices):
        d = {}
        for bits, p in table.items():
            key = tuple(bits[j] for j in indices)
            d[key] = d.get(key, 0)+p
        return -fsum(float(p)*log(float(p)) for p in d.values())

    w = [0]
    obs = [1, 2, 3, 4, 5, 6]
    loss = 0
    wrong = 0
    for j in obs:
        past = obs[:j-1]
        line = [j-1] if j % 2 == 0 else []
        loss += (entropy(line+[j])-entropy(line)
                 -entropy(w+past+[j])+entropy(w+past))
        wrong += entropy([j])-entropy(w+past+[j])+entropy(w+past)
    total = sum(entropy([i, i+1]) for i in (1, 3, 5))-entropy(obs)
    iw = entropy(obs)+entropy(w)-entropy(w+obs)
    near(loss, total+iw)
    assert wrong > loss+1e-4  # dropping the within-line past changes the cost


if __name__ == "__main__":
    count, bad = endpoint_costs()
    print(f"{count} exact comparisons, {bad} unequal-gap negative controls.")
    results = [ring_model(m, widths, u, w)
               for m, widths in [(10, (2, 2, 2)), (14, (2, 3, 3)), (17, (3, 3, 4))]
               for u in [(0.5, 0.23), (0.74, 0.39), (0.61, 0.17)]
               for w in (0.0, -1.1)]
    print(f"{len(results)} four-dimensional ring laws, 256 outcomes each.")
    chain_check()
    print("Conditional chain comparison and a missing-conditioning control passed.")
