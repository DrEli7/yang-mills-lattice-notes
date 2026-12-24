"""Finite checks for Slow modes of block heat baths and the reflected spectrum.

Only fractions and integers enter the algebra checks. Floating-point
checks cover the cosine grid and the Poisson integrals. No external packages.
"""

from fractions import Fraction as Q
from itertools import product
from math import acosh, asin, asinh, atan, cos, cosh, factorial, pi, sin, sinh, sqrt, tan, tanh


def geometry():
    for N in (6, 8, 12):
        offsets = list(product((-1, 0, 1), repeat=4))
        assert sum(v[0] != 0 for v in offsets) == 54
        for n in (1, 2, 3, 4, 7):
            size = 2 * N * n
            blocks = [
                {(2 * n * i + k) % size for k in range(3 * n)}
                for i in range(N)
            ]
            for i, j in product(range(N), repeat=2):
                if min((i - j) % N, (j - i) % N) < 2:
                    continue
                expanded = {(x + s) % size for x in blocks[i] for s in (-1, 0, 1)}
                assert expanded.isdisjoint(blocks[j])
            # A periodic merger has two overlap intervals at its last step.
            for scale in (1, 3):
                M = 2 * N * scale

                def interval(start, length):
                    lo = -((-n * start) // scale)
                    hi = -((-n * (start + length)) // scale)
                    return {k % size for k in range(lo, hi)}

                leaves = [interval(j, 2) for j in range(M - 2)]
                leaves.append(interval(M - 2, 3))
                rest = set.union(*leaves[:-1])
                assert rest | leaves[-1] == set(range(size))
                assert rest & leaves[-1] == interval(0, 1) | interval(M - 2, 1)
                for leaf in leaves:
                    assert any(leaf <= block for block in blocks)
                    if scale == 3:
                        for d in range(size):
                            shifted = {(x + d) % size for x in leaf}
                            assert any(shifted <= block for block in blocks)
            for b, sign in product((0, n), (1, -1)):
                start = b if sign == 1 else b - size // 2
                times = {(start + k) % size for k in range(size // 2)}
                interior = times - {start % size}
                for allowed in (times, interior):
                    subsets = []
                    for j in range(N - 1):
                        leaf = {(start + n * j + k) % size for k in range(2 * n)}
                        leaf &= allowed
                        assert any(leaf <= block for block in blocks)
                        subsets.append(leaf)
                    assert set.union(*subsets) == allowed
            for d in range(1, 9):
                order = factorial(d)
                quotient, rem = divmod(n, order)
                assert (n - rem) % order == 0 and rem < order
                for cycle in range(1, d + 1):
                    assert (n - rem) % cycle == (order * quotient) % cycle == 0
    print("Macro-block geometry, two seams, shifted leaves and permutation arithmetic OK")


def energy():
    # A six-block Ising ring with physical blocks of three consecutive spins.
    # Each equal adjacent pair has weight two, each unequal pair weight one.
    N = 6
    length = 2 * N
    states = range(1 << length)
    full = (1 << length) - 1
    law = []
    for x in states:
        shift = ((x << 1) & full) | (x >> (length - 1))
        law.append(1 << (length - (x ^ shift).bit_count()))

    def h(i, f):
        inside = sum(1 << ((2 * i + j) % length) for j in range(3))
        outside = full ^ inside
        total, mass = {}, {}
        for x, p in enumerate(law):
            y = x & outside
            total[y] = total.get(y, 0) + p * f[x]
            mass[y] = mass.get(y, 0) + p
        mean = {y: Q(total[y], mass[y]) for y in mass}
        return [f[x] - mean[x & outside] for x in states]

    def inner(u, v):
        return sum(p * x * y for p, x, y in zip(law, u, v))

    weights = [2 ** min(i, N - i) for i in range(N)]
    f = [((x**2 + 5 * x) % 23) - 11 for x in states]
    grad = [h(i, f) for i in range(N)]
    Hf = [sum(v) for v in zip(*grad)]
    Wf = [sum(w * a for w, a in zip(weights, row)) for row in zip(*grad)]
    derivative = -2 * sum(
        weights[i] ** 2 * inner(grad[i], h(i, Hf)) for i in range(N)
    )
    correction = Q()
    energy_w = Q()
    for i in range(N):
        assert h(i, grad[i]) == grad[i]
        energy_w += weights[i] ** 2 * inner(grad[i], grad[i])
        for j in range(N):
            pair = inner(grad[i], grad[j])
            correction += (weights[i] - weights[j]) ** 2 * pair
            if min((i - j) % N, (j - i) % N) >= 2:
                both = h(i, grad[j])
                assert both == h(j, grad[i])
                assert pair == inner(both, both) >= 0
    assert correction and derivative == -2 * inner(Wf, Wf) - correction
    # Here cosh(log 2)-1 = 1/4 and there are two time neighbors.
    assert derivative <= energy_w
    print("Weighted energy and commuting projection identities, 4096 states, exact")


def exchange():
    # Work at a fixed exterior. The variables are wing u, wing v and tag y.
    sites = tuple(product(range(3), range(4), range(2)))
    sizes = (3, 4)
    pairs = tuple(product(*map(range, sizes)))
    for trial in range(8):
        raw = {
            (u, v, y): 1 + ((13 * u + 5 * v + 9 * u * v + 7 * y + trial) % 17) ** 2
            for u, v, y in sites
        }
        total = sum(raw.values())
        law = {s: Q(p, total) for s, p in raw.items()}

        def marginal(u=None, v=None, y=None):
            return sum(
                p for (i, j, k), p in law.items()
                if u in (None, i) and v in (None, j) and y in (None, k)
            )

        for u, v, y in sites:
            pu, pv, py, puv = marginal(u), marginal(v=v), marginal(y=y), marginal(u, v)
            puy, pvy = marginal(u, y=y), marginal(v=v, y=y)
            ratio, conditional = puv / (pu * pv), law[u, v, y] * py / (puy * pvy)
            assert 1 / py == (pu / puy) * (pv / pvy) * (law[u, v, y] / puv) * ratio / conditional

        f = {(u, v, y): Q((-1) ** (u + y) * (v + 1), 4) for u, v, y in sites}
        mean = sum(p * f[s] for s, p in law.items())
        var = sum(p * (f[s] - mean) ** 2 for s, p in law.items())
        g, k = {}, {}
        for u, v in pairs:
            g[u] = sum(p * f[s] for s, p in law.items() if s[0] == u) / marginal(u)
            k[v] = sum(p * f[s] for s, p in law.items() if s[1] == v) / marginal(v=v)
        delta = sum(
            p * ((f[s] - g[s[0]]) ** 2 + (f[s] - k[s[1]]) ** 2)
            for s, p in law.items()
        )
        mu = {(u, v): marginal(u, v) for u, v in pairs}
        crossed, direct, charge = Q(), Q(), Q()
        tails = {Q(1): Q(), Q(5, 4): Q(), Q(2): Q(), Q(10): Q()}
        for (u, v), (a, c) in product(pairs, repeat=2):
            p, swapped = mu[u, v] * mu[a, c], mu[u, c] * mu[a, v]
            ratio = p / swapped
            assert p / ratio == swapped
            charge += swapped
            direct += p * (g[u] - k[v]) ** 2
            crossed += swapped * (g[u] - k[v]) ** 2
            for cap in tails:
                if ratio > cap:
                    tails[cap] += p
        assert charge == 1 and direct <= 2 * delta
        assert crossed == 2 * var - delta
        for cap, tail in tails.items():
            assert var <= (Q(1, 2) + cap) * delta + 2 * tail

    # Almost identical bits can have tight forward likelihood ratios and
    # unbounded exchange ratios with probability bounded away from zero.
    for m in (10, 100, 1000, 10**6):
        p = Q(m - 1, 2 * m)
        r = Q(1, 2 * m)
        assert 4 * p <= 2 and 4 * r <= 2
        assert (p / r) ** 2 == (m - 1) ** 2 and 2 * p**2 > Q(2, 5)
    print("Exchange, projection, information and rare-flip identities, exact")


def fourier():
    # Reduce Fourier expressions as polynomials modulo z^N - 1.
    cases = 0
    for N in (8, 10, 12, 18, 24):
        grid = [2 - 2 * cos(2 * pi * j / N) for j in range(N // 2 + 1)]
        for j, value in enumerate(grid):
            for i in range(j):
                assert value - grid[i] + 1e-14 >= 16 * (j - i) ** 2 / N**2
        for n0 in range(1, N // 2):
            for x in (Q(0), Q(1, 5), Q(1, 2), Q(2, 3), Q(99, 100), Q(1)):
                cases += 1
                full = [x**n + x ** (N - n) for n in range(N)]
                middle = [
                    x ** (n - n0) + x ** (N - n0 - n) if n0 <= n <= N - n0 else Q()
                    for n in range(N)
                ]
                for i in range(N):
                    lhs = (1 + x**2) * full[i] - x * (full[i - 1] + full[(i + 1) % N])
                    rhs = (1 - x**N) * (1 - x**2) if i == 0 else 0
                    assert lhs == rhs
                if x < Q(1, 2):
                    direct = [Q()] * N
                    for i in range(n0, N - n0 + 1):
                        direct[i] += x ** (i - n0)
                        direct[(-i) % N] += x ** (i - n0)
                    assert middle == direct
                else:
                    v = (1 - x) ** 2 / x
                    mass = x ** (-n0 - 1) * (1 - x**N) * (1 - x**2)
                    assert 0 <= v <= Q(1, 2) and mass >= 0
                    corrected = [
                        t if n0 <= i <= N - n0 else full[i] / x**n0
                        for i, t in enumerate(middle)
                    ]
                    for i in range(N):
                        value = (2 + v) * corrected[i] - corrected[i - 1] - corrected[(i + 1) % N]
                        assert value == (mass if i == 0 else 0)
    print(f"Periodic Fourier sums, {cases} exact cases. Cosine grid spacing sampled.")


def filters():
    # Directly compare both shift directions to the polynomial moment formula.
    N = 48
    f = [Q(((1 + i) ** 3 - i) % 19 - 9, 10) for i in range(N)]
    polys = [
        [Q(1)],
        [Q(1, 2), Q(-1, 2)],
        [Q(-1, 4), Q(1, 4), Q(-1, 4), Q(1, 4)],
        [Q(t, 10) for t in (2, 2, 3, -2, 1)],
    ]

    def pairing(u, shift):
        return sum(u[-i] * u[(i - shift) % N] for i in range(N))

    C = [pairing(f, n) for n in range(N)]
    for p in polys:
        d = len(p) - 1
        assert sum(map(abs, p)) <= 1
        for n, sign in product((2, 5, 10, 13), (-1, 1)):
            U = [sum(a * f[(i - sign * j) % N] for j, a in enumerate(p)) for i in range(N)]
            filtered = sum(
                a * b * C[sign * (n + i + j)]
                for i, a in enumerate(p) for j, b in enumerate(p)
            )
            assert filtered == pairing(U, sign * n)
        n0 = 2
        for n, x in product((2, 7, 10), (Q(0), Q(1, 4), Q(3, 5), Q(1))):
            def moment(m):
                return x ** (m - n0) + x ** (N - n0 - m)

            lhs = sum(
                a * b * moment(n + i + j)
                for i, a in enumerate(p) for j, b in enumerate(p)
            )
            value = sum(a * x**i for i, a in enumerate(p))
            reverse = sum(a * x ** (d - i) for i, a in enumerate(p))
            rhs = x ** (n - n0) * value**2 + x ** (N - n0 - n - 2 * d) * reverse**2
            assert lhs == rhs >= 0
    print("Forward and backward filters and reversed polynomial identity, exact")


def annuli():
    steps = 8192
    for delta in (0.05, 0.2, 0.65, 1.4):
        nodes = [delta * (1 + (i + 0.5) / steps) for i in range(steps)]
        cosines = [cos(theta) for theta in nodes]
        coefficient = sum(1 / (1 - t) for t in cosines) * delta / (pi * steps)
        exact = 1 / (pi * sin(delta))
        assert abs(coefficient / exact - 1) < 4e-9
        for lam in (0.001, 0.05, 0.12, 0.8, 1.2):
            omega = sum(sinh(lam) / (cosh(lam) - t) for t in cosines) * delta / (pi * steps)
            r = 1 / tanh(lam / 2)
            analytic = 2 / pi * (atan(r * tan(delta)) - atan(r * tan(delta / 2)))
            assert abs(omega / analytic - 1) < 4e-9
            assert analytic / lam >= exact * (1 - cos(delta)) / (cosh(lam) - cos(delta))
        kappa = 1.25 * pi * sin(delta)
        lower = acosh(1 + (1 - cos(delta)) * (kappa * exact - 1))
        assert lower > 0 and abs((cosh(lower) - cos(delta)) / (1 - cos(delta)) - kappa * exact) < 1e-11
    # Integrated criterion. Stable half-angle formulas avoid cancellation.
    critical = 27 * pi**2 / 2
    for ratio in (0.5, 1.0, 2.0):
        c = ratio * critical
        target = sqrt(ratio)
        last_error = 1.0
        for g in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
            kappa = asinh(sqrt(g / 108))
            theta = 2 * asin(sqrt(g / (2 * c)))
            value = kappa * (c * theta / g + 1 / tan(theta / 2) - 1 / tan(0.5)) / pi
            assert 0 < target - value < last_error
            last_error = target - value
        assert last_error < 1e-6
    print("Angular band constants, Poisson integrals and integrated threshold, numerical")


def gaussian():
    # Use the relation x^2=2c x - 1 for x=exp(-lambda), c=cosh(lambda).
    # Each pair (u,v) stores u+vx in the quadratic quotient.
    total = 0
    for period, n, j in product((12, 16, 20), (1, 2, 3, 7), (1, 3, 5, 9)):
        M = period * n
        c = 1 + Q(1, 2 * n**2 * j**2)

        def times_x(pair):
            u, v = pair
            return -v, u + 2 * c * v

        def linear(s, a, t, b):
            return tuple(s * x + t * y for x, y in zip(a, b))

        powers = [(Q(1), Q())]
        for _ in range(M):
            powers.append(times_x(powers[-1]))
        numerator = [linear(1, powers[d], 1, powers[M - d]) for d in range(M)]
        factor = linear(1, powers[0], -1, powers[M])
        den = linear(2 * c, factor, -2, times_x(factor))
        assert den != (0, 0)
        for d in range(M):
            near = linear(1, numerator[d - 1], 1, numerator[(d + 1) % M])
            source = linear(2 * c, numerator[d], -1, near)
            assert source == (den if d == 0 else (0, 0))
            total += 1
    # The displayed bad-set estimate is asymptotic, with a large crossover.
    for period in (12, 16, 20):
        n = 2**30
        assert 4 * period**4 * (2 * n**4 + 1).bit_length() < n
    print(f"Cyclic Gaussian Green equation verified at {total} sites, exact")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so every assertion is active.")
    geometry()
    energy()
    exchange()
    fourier()
    filters()
    annuli()
    gaussian()
