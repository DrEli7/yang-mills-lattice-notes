"""Check the scalar inequalities and a four-direction trace model in logtest."""

from fractions import Fraction as F
from itertools import product
from math import comb, exp, expm1, floor, fsum, log, log1p, prod
from random import Random


def phi(x):
    f = x - floor(x)
    return f * (1 - f)


def loss_checks():
    # Each entry is one copy. Include repeated weights and exact integer sums.
    count = 0
    for numerators in product(range(6), repeat=5):
        w = [F(1)] + [F(k, 5) for k in numerators]
        z = sum(w)
        assert sum(x * (1 - x) for x in w) >= phi(z)
        assert phi(z) * 2 >= abs(z - round(z))
        for n in (3, 9, 71):
            lhs = fsum(float(x) ** (1 + 1 / n) for x in w)
            assert lhs <= float(z - phi(z) / n) + 5e-15
        count += 1
    # Non-integer multiplicity breaks the second inequality at weight one.
    assert F(3, 2) * 1 * (1 - 1) < phi(F(3, 2))
    return count


# A direct sum of four families of independent periodic two-state chains.
# Parameters are multiplicity, bulk deficit, and log eigenvalue ratio in sign
# convention lambda_-/lambda_+ = exp(-mass). The bulk pressure is zero.
SECTORS = ((3, 0.0, 1.25), (2, 0.0013, 0.87), (1, 0.000001, 1.0))


def sumlog(xs):
    xs = list(xs)
    m = max(xs)
    return m + log(fsum(exp(x - m) for x in xs))


def log_q(*lengths):
    v = prod(lengths)
    return sumlog(log(mult) - bulk * v +
                  fsum((v // s) * log1p(exp(-mass * s)) for s in lengths)
                  for mult, bulk, mass in SECTORS)


def bands(side):
    for mult, bulk, mass in SECTORS:
        top = -bulk * side**3 + 3 * side**2 * log1p(exp(-mass * side))
        yield mult, top, mass


def leading(side):
    return max(top for _, top, _ in bands(side))


def check_model():
    for n in range(3, 56):
        g = n * leading(n)
        d = g - (2 * n) * leading(2 * n) / 16
        assert 0 <= d <= g <= 8 * d + 1e-15
        terms = [(2**j * n) * leading(2**j * n) for j in range(10)]
        assert abs(fsum((a - b / 16) / 16**j
                        for j, (a, b) in enumerate(zip(terms, terms[1:]))) - g) < 1e-13
        f = log_q(n, n, n, n)
        if n <= 7:
            # Reconstruct the trace from its eigenvalues, counting degeneracies.
            for t in [n, n + 1, 2 * n]:
                trace = sumlog(log(m * comb(n**3, k)) + t * (top - k * mass)
                               for m, top, mass in bands(n)
                               for k in range(n**3 + 1))
                assert abs(trace - log_q(t, n, n, n)) < 1e-12
        z = exp(f - g)
        bound = f + expm1(4 * log1p(1 / n)) * g + log1p(-phi(z) / (n * z))
        assert log_q(*([n + 1] * 4)) <= bound + 2e-12
        for k in (2, 4, 8):
            target = log_q(n, k * n, k * n, k * n) - n * leading(k * n)
            assert -1e-12 <= target <= f - g + k**3 * g + 1e-10
    # At side 55 the third sector still contributes about 1.06e-4.
    assert abs(exp(f) - 3 - exp(-1e-6 * 55**4)) < 1e-12
    assert abs(exp(log_q(80, 80, 80, 80)) - 3) < 1e-12


def sparse_bound():
    cases = 0
    for m in (3, 5, 8, 11, 21, 35):
        for upper in (m + 1, 2 * m, 3 * m, 4 * m):
            # The extremal cumulative law in the interpolation inequality.
            def cdf(k):
                return F(upper * (k - m), k * (upper - m)) ** 3

            exact = sum(F(k, m)**4 * (cdf(k) - cdf(k - 1))
                        for k in range(m + 1, upper + 1))
            integral = F(upper, m)**3
            assert integral <= exact <= integral * F(m + 1, m)**4

            def pressure(k):
                return leading(k) / k**3

            drop = pressure(m) - pressure(upper)
            assert drop > 0
            for k in range(m, upper + 1):
                assert (pressure(m) - pressure(k)) / drop + 1e-12 >= float(cdf(k))
            observed = fsum((k / m)**4 * (pressure(k - 1) - pressure(k)) / drop
                            for k in range(m + 1, upper + 1))
            assert observed <= float(exact) + 1e-12
            cases += 1
    return cases


def check_scalar():
    rng = Random(47)
    for n in range(10, 5000):
        g = rng.choice((0.0, 0.5, rng.random()))
        z = 1 + 12 * rng.random()
        # Extremize (2.1), then test the normalized loss and the speed.
        d = expm1(4 * log1p(1 / n))
        b = rng.random() * (1 + d) * g
        y = exp(g) * z
        y_next = exp(d * g) * (y - exp(g) * phi(z) / n)
        z_next = exp(b - (1 + d) * g) * y_next
        distance = abs(z - round(z))
        assert y - y_next * exp(-d * g) + 2e-13 >= distance / (2 * n)
        assert z_next - z <= expm1(b) * z - distance / (2 * n) + 2e-13
    # Without the fractional loss, saturating the recurrence gives growth.
    for q in (0, 1):
        def log_b(x):
            return log(x) + q * log(log(x))

        increments = []
        for n in range(100, 100000):
            x = log(n)
            a = (1 + q / log(x)) / (4 * x)
            increments.append(expm1(4 * log1p(1 / n)) * a)
        growth = fsum(increments)
        assert growth > 0.9
        assert abs(growth - (log_b(log(100000)) - log_b(log(100)))) < 0.01


if __name__ == "__main__":
    cases = loss_checks()
    check_model()
    sparse = sparse_bound()
    check_scalar()
    print(f"{sparse} block laws and fourth moments checked")
    print(f"{cases} exact packing cases, 53 cubes, trace reconstruction and scalar checks passed")
