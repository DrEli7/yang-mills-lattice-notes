"""Finite rational checks of the moment and restoration bounds in barrier.tex."""

from fractions import Fraction as Q
from itertools import product
from math import comb, factorial, isqrt
from random import Random


def expectation(law, f):
    return sum(weight * f(value) for value, weight in law)


def variance(law, f):
    mean = expectation(law, f)
    return expectation(law, lambda x: (f(x) - mean) ** 2)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm2(x):
    return dot(x, x)


def ball_point(n, radius, rng):
    # Rational stereographic parametrization of the unit sphere.
    a = [Q(rng.randrange(-8, 9), 6) for _ in range(n - 1)]
    s = norm2(a)
    v = [radius * b / (1 + s) for b in [1 - s] + [2 * x for x in a]]
    assert norm2(v) == radius**2
    return v


def pair_law(law):
    return [(1 - dot(v, w), p * q) for v, p in law for w, q in law]


def check_covariance(law, n, tau):
    mean = [expectation(law, lambda v: v[i]) for i in range(n)]
    cov = [
        [
            expectation(law, lambda v: (v[i] - mean[i]) * (v[j] - mean[j]))
            for j in range(n)
        ]
        for i in range(n)
    ]
    paired = pair_law(law)
    mu = expectation(paired, lambda x: x)
    var = variance(paired, lambda x: x)
    assert mu == 1 - norm2(mean)
    assert var == sum(norm2(row) for row in cov) + 2 * dot(
        mean, [dot(row, mean) for row in cov]
    )
    assert sum(cov[i][i] for i in range(n)) >= mu - 3 * tau
    if mu >= 6 * tau:
        assert var >= mu**2 / (4 * n)
    else:
        assert sum(prob for y, prob in paired if y <= 12 * tau) >= Q(1, 2)
    return paired, mu


def complex_overlap_sq(v, w):
    # Vectors are real and imaginary parts interleaved, with squared norm <= 1.
    im = sum(r * t - s * u for r, s, u, t in zip(v[::2], v[1::2], w[::2], w[1::2]))
    return dot(v, w) ** 2 + im**2


def weighted_check(law, dim, rng):
    b0 = 3
    weights = [Q(rng.randrange(25), 8) for _ in law]
    loss = expectation(law, lambda v: 1 - norm2(v))
    eg = sum(c * p for c, (_, p) in zip(weights, law))
    ew = sum(
        c * p * q * dim**2 * complex_overlap_sq(v, w)
        for c, (v, p) in zip(weights, law)
        for w, q in law
    )
    assert ew >= max(0, eg - b0 * loss) ** 2 / b0


def cutoff(y, p, r):
    return y * (1 - (1 - y / 2) ** p) ** r


def wall_tests():
    rng = Random(107)
    tau = Q(1, 250)
    counts = [0, 0]
    comparisons = 0
    for dim, cells in product((1, 2, 3), range(1, 6)):
        n = 2 * dim**2
        base = ball_point(n, Q(1), rng)
        walls = []
        for same in (False, True):
            points = [
                base if same else ball_point(n, Q(1) - rng.randrange(5) * tau / 4, rng)
                for _ in range(cells)
            ]
            weights = [rng.randrange(1, 9) for _ in points]
            law = [(v, Q(w, sum(weights))) for v, w in zip(points, weights)]
            paired, mu = check_covariance(law, n, tau)
            counts[int(mu >= 6 * tau)] += 1
            weighted_check(law, dim, rng)
            # A third, zero vector is a bad state on each independent half.
            mixed = [(v, q * Q(6, 7)) for v, q in law] + [([Q(0)] * n, Q(1, 7))]
            weighted_check(mixed, dim, rng)
            walls.append((paired, pair_law(mixed)))

        for p, r in product((1, 3, 7), (1, 2, 4)):
            def f(y):
                return cutoff(y, p, r)

            error = 2 * f(12 * tau) ** 2
            total = []
            restricted = Q(0)
            for wall_mass, (paired, mixed) in zip((Q(3, 5), Q(2, 5)), walls):
                mu = expectation(paired, lambda y: y)
                ef = expectation(paired, f)
                ef2 = expectation(paired, lambda y: f(y) ** 2)
                ey2 = expectation(paired, lambda y: y**2)
                assert ef2 * mu**2 >= ey2 * ef**2
                assert ef2 <= (1 + 4 * n) * variance(paired, f) + error
                total.extend((y, wall_mass * mass) for y, mass in mixed)
                restricted += wall_mass * Q(36, 49) * ef2
                comparisons += 1
            assert sum(q for _, q in total) == 1
            assert restricted <= (1 + 4 * n) * variance(total, f) + error

    # Without conditional independence, a good pair can be deterministically
    # antipodal, giving a positive second moment at zero variance.
    assert cutoff(Q(2), 3, 4) ** 2 > 2 * cutoff(12 * tau, 3, 4) ** 2
    assert min(counts) > 0
    return counts, comparisons


def multiply(f, g):
    ans = {}
    for (i, j), x in f.items():
        for (k, l), y in g.items():
            key = i + k, j + l
            ans[key] = ans.get(key, Q(0)) + x * y
    return {key: value for key, value in ans.items() if value}


def scaled(f, c):
    return {key: c * v for key, v in f.items()}


def constant(f, c):
    ans = f.copy()
    ans[0, 0] = ans.get((0, 0), Q(0)) + c
    return ans


def power(f, n):
    ans = {(0, 0): Q(1)}
    for _ in range(n):
        ans = multiply(ans, f)
    return ans


def energy(f, t):
    # f is the polynomial expanded around the test point in its two increments.
    return sum(
        t ** (i + j) * factorial(i) * factorial(j) * x**2
        for (i, j), x in f.items()
        if i or j
    )


def derivative_tests():
    t = Q(1, 10**12)
    powers_checked = coefficients = products = 0
    for p, r, x, y in product((1, 3), (1, 2, 4), (Q(0), Q(4, 5), Q(1)), (Q(-1), Q(1))):
        # The polynomial models a word with repeated variables in dimension one.
        fx = {(0, 0): x, (1, 0): Q(1)}
        fy = {(0, 0): y, (0, 1): Q(1)}
        word = multiply(fx, power(fy, 2))
        defect = constant(scaled(word, -1), 1)
        y0 = 1 - x * y**2
        assert defect.get((0, 0), Q(0)) == y0
        # Sum the exponential bound by exp(u)-1 <= u/(1-u).
        u = 2 * (1 + 2**2) * t
        assert energy(word, t) <= u / (1 - u)
        products += 1

        n = 1 + p * r
        delta = constant(defect, -y0)
        g0 = 1 - (1 - y0 / 2) ** p
        # Scalar Taylor expansion around y0 in a new formal variable.
        arg = {(0, 0): y0, (1, 0): Q(1)}
        gate = constant(scaled(power(constant(scaled(arg, Q(-1, 2)), 1), p), -1), 1)
        scalar = multiply(arg, power(gate, r))
        assert scalar.get((0, 0), Q(0)) == cutoff(y0, p, r)
        composed = {}
        for ell in range(n + 1):
            c = scalar.get((ell, 0), Q(0))
            assert abs(c) <= 2 * n**ell * g0 ** max(0, r - ell)
            coefficients += 1
            val = power(delta, ell)
            for key, term in val.items():
                composed[key] = composed.get(key, Q(0)) + c * term
            if ell:
                rhs = energy(defect, ell * t)
                assert energy(val, t) <= rhs**ell
                assert rhs <= 16 * ell * t
                powers_checked += 1
        gate_m = constant(
            scaled(power(constant(scaled(defect, Q(-1, 2)), 1), p), -1), 1
        )
        direct = multiply(defect, power(gate_m, r))
        assert {k: v for k, v in composed.items() if v} == direct
        # Round the square root up before comparing the full energy.
        d0 = Q(4 * n * (1 + isqrt(n)), 10**6)
        assert d0 < Q(1, 4)
        triangle = 2 * sum(d0**ell * g0 ** max(0, r - ell) for ell in range(1, n + 1))
        assert energy(direct, t) <= triangle**2
        assert triangle**2 <= 64 * (d0**2 * g0 ** (2 * r - 2) + (2 * d0) ** (2 * r))
    return powers_checked, coefficients, products


def activation_tests():
    cases = 0
    for k, m in product(range(1, 7), range(1, 6)):
        def raw(x):
            return sum(
                Q((-1) ** i * comb(k, i), 1 + 2 * i * m) * x ** (1 + 2 * i * m)
                for i in range(k + 1)
            )

        c = 1 / raw(Q(1))
        assert c >= 1
        if 2 * m + 1 > k:
            assert c <= 1 / (1 - Q(k, 2 * m + 1))
        prev = Q(-1)
        for i in range(25):
            x = Q(i, 24)
            v = c * raw(x)
            assert 0 <= v <= 1 and v > prev
            assert 1 - v**2 <= 2 * c * (2 * m) ** k * (1 - x) ** (k + 1)
            prev = v
            cases += 1
    return cases


def exponents():
    """Track powers in units of a, except for each explicit beta^{-1}."""
    base = 16
    shifts = 12
    xi_inverse = base * 8
    p = 130
    r = 2
    n = 134
    precision_loss = 120
    gap_loss = 1000
    loss_d2 = precision_loss + 3 * n
    assert p > xi_inverse and n > p + r
    assert loss_d2 == 522
    low = loss_d2 - gap_loss
    moment = low + 2 * p
    assert (low, moment) == (-478, -218)
    assert moment < -200 and low < -450
    assert -200 + 2 < 0  # Absorb the high power of the moment.
    assert 2 * xi_inverse < 450  # Loop threshold loss on the bad-edge term.
    assert base + 1 < 19 and 2 * base + shifts < 45 < 200
    assert precision_loss + 2 * 19 == 158 < 160 < gap_loss
    assert 2 * base - 3 == 29 > 4  # k >= 1/a in the activation estimate.
    assert 1 < Q(3, 2) < Q(9, 5) < Q(19, 10) < r < 8
    for a in (Q(1, 1024), Q(1, 32768), Q(1, 10**8), Q(1, 10**9), Q(7, 10**11)):
        assert 1 - (gap_loss + 2) * a >= Q(11, 512)
        assert -1 + loss_d2 * a <= -Q(251, 512)
        if a <= Q(1, 32768):
            assert -1 + loss_d2 * a < -Q(9, 10)
        assert 19 * a < 1
        k = (a.denominator + a.numerator - 1) // a.numerator
        assert (3 * k - 2 * base * (k + 1)) * a <= -29
    return low, moment


def main():
    if not __debug__:
        raise SystemExit("Run without -O and with PYTHONOPTIMIZE unset.")
    counts, ratios = wall_tests()
    powers, coefficients, words = derivative_tests()
    print(f"Conditional low/high mean laws {counts}, weighted reflections {2 * sum(counts)}")
    print(f"Moment ratio tests {ratios}, derivative powers {powers}, coefficients {coefficients}")
    print(f"Repeated-variable words {words}, activation tests {activation_tests()}")
    print(f"Bad-edge and moment exponents in units of a {exponents()}")


if __name__ == "__main__":
    main()
