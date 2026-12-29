"""Integer screw periods and a four-dimensional massive Gaussian example."""

from itertools import product
from math import fsum, prod

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def bases(k, v):
    """Columns are period vectors. Check both directions over the integers."""
    n = k**3*v
    side = k*n
    old = np.diag([v, side, side, side])
    old[:, 0] = [v*k**j for j in range(4)]
    new = np.zeros_like(old)
    forward = np.zeros_like(old)
    backward = np.zeros_like(old)
    backward[3, 0] = 1
    for j in range(4):
        forward[0, j] = k**(3-j)
        for i in range(j+1):
            new[i, j] = n//k**(j-i)
        for i in range(j+1, 4):
            forward[i, j] = -k**(i-j-1)
        if j:
            backward[j-1, j] = -1
            backward[j, j] = k
    assert np.array_equal(old @ forward, new)
    assert np.array_equal(new @ backward, old)
    assert np.array_equal(forward @ backward, np.eye(4, dtype=int))
    assert prod(map(int, old.diagonal())) == prod(map(int, new.diagonal())) == n**4
    return old, new


def modes(periods, side):
    """Solve B^T p = 2 pi l in exact units of 2 pi / side, modulo side."""
    if np.array_equal(periods, np.triu(periods)):
        order = range(4)
    else:
        assert np.array_equal(periods, np.tril(periods))
        order = reversed(range(4))
    labels = np.indices(tuple(periods.diagonal()), sparse=True)
    momenta = {}
    for i in order:
        rhs = side*labels[i] - sum(periods[j, i]*p for j, p in momenta.items()
                                  if periods[j, i])
        p, remainder = np.divmod(rhs, periods[i, i])
        assert not remainder.any()
        momenta[i] = p % side
    return [momenta[i] for i in range(4)]


def packed(p, side):
    numbers = sum(side**j*q for j, q in enumerate(p))
    return np.sort(numbers.ravel())


def free_energy(p, side, mass):
    """Log partition function with the per-site Gaussian constant removed."""
    square = 4*np.sin(np.pi*np.arange(side)/side)**2
    return -0.5*np.log(mass**2 + sum(square[q] for q in p)).sum()


def space(side, mass):
    p = np.indices((side,)*3, sparse=True)
    laplace = sum(4*np.sin(np.pi*q/side)**2 for q in p)
    energy = 2*np.arcsinh(0.5*np.sqrt(mass**2 + laplace))
    return energy, laplace


def log_z(v, energy):
    return -np.log(-np.expm1(-v*energy)).sum()


def check_mass(k, v, mass):
    old, new = bases(k, v)
    n, side = k**3*v, k**4*v
    skew = free_energy(modes(old, side), side, mass)
    stages = [free_energy(modes(new, side), side, mass)]
    for j in (3, 2, 1):
        new[:j, j] = 0
        stages.append(free_energy(modes(new, side), side, mass))
    assert np.array_equal(new, n*np.eye(4, dtype=int))
    steps = np.diff(stages)
    assert min(steps) > 1e-7

    # Sum the doubled cube one slice at a time to keep memory bounded.
    assert side == 2*n
    energy, laplace = space(side, mass)
    doubled = -0.5*fsum(np.log(mass**2 + laplace + 4*np.sin(np.pi*j/side)**2).sum()
                        for j in range(side))
    defect = 16*stages[-1] - doubled
    plain = old.copy()
    plain[1:, 0] = 0
    thin = free_energy(modes(plain, side), side, mass)
    thermal = log_z(v, energy)
    cost = thin - skew
    # An independent evaluation of the twist cost uses the oscillator trace.
    p = np.indices((side,)*3, sparse=True)
    shift = sum(old[j+1, 0]*q for j, q in enumerate(p)) % side
    factor = np.sin(np.pi*shift/side) / np.sinh(0.5*v*energy)
    direct = 0.5*np.log1p(factor**2).sum()
    residual = max(abs(stages[0]-skew), abs(thin + 0.5*v*energy.sum() - thermal),
                   abs(cost-direct), abs(doubled + 0.5*side*energy.sum() - log_z(side, energy)))
    assert residual < 2e-8
    assert cost > 0 and defect > 0 and skew < stages[-1]
    bound = cost + (1-1/k)**3*defect
    small, _ = space(v, mass)
    ground_drop = 0.5*(energy.mean() - small.mean())
    other = log_z(v, small) + v*side**3*ground_drop
    assert ground_drop > 0 and thermal + 1e-7 < min(bound, other)
    print(f"m={mass}, untwisting increments {steps}, max residual {residual:.3g}")
    print(f"log z {thermal:.9f}, cost {cost:.9f}, cube defect {defect:.9f}, "
          f"bounds {bound:.9f}, {other:.9f}")


def positive_traces():
    """Independent chains on every coordinate line, with several sectors."""
    from math import exp, log, log1p

    # A sector sums over either of two transfer eigenvalues on each line.
    # At any time length the binomial multiplicities remain integers.
    count = 0
    for masses in (((1, 0., 0.12),), ((2, 0., 0.8), (3, 0.003, 0.09)),
                   ((1, 0., 0.55), (4, 0.0002, 0.26), (2, 0.005, 0.018))):
        def density(g, sides):
            return fsum(log1p(exp(-g*x))/x for x in sides)

        def f(*sides):
            terms = [log(r) + prod(sides)*(density(g, sides)-a)
                     for r, a, g in masses]
            peak = max(terms)
            return peak + log(fsum(exp(x-peak) for x in terms))

        def p0(x):
            return max(density(g, [x]*3)-a for _, a, g in masses)

        def y(t, x):
            return f(t, x, x, x)-t*x**3*p0(x)

        # Here p_* = 0. Include crossings of the leading sectors.
        for s, k in product((3, 5, 6, 10, 15, 24, 48), (2, 3, 4, 7)):
            fs, ft = f(*([s]*4)), f(*([2*s]*4))
            dyadic = s**4*(p0(s)-p0(2*s))
            gs = s**4*p0(s)
            assert dyadic-1e-10 <= gs <= 8*dyadic+1e-10
            assert -1e-10 <= ft <= fs+15*gs+1e-9
            assert y(2*s, 2*s) <= y(s, s)+8*dyadic+1e-9
            actual = y(s, k*s)
            assert actual <= y(s, s)+8*(k-1)**3*dyadic+1e-8
            for m in (k, k+2, k**3+1):
                big = f(*([m*s]*4))
                b = fs - big/m**4
                h = f(m*s, s, s, s) - big/m**3
                assert min(b, h) >= -1e-10
                assert actual <= b + (k**3/(m-1)-1/m)*h + 1e-8
                count += 1
    print(f"{count} vacuum, dyadic and three-box comparisons checked.")


if __name__ == "__main__":
    positive_traces()
    for k, v in product(range(2, 17), (3, 4, 7, 19, 113)):
        bases(k, v)
    k, v = 2, 3
    side = k**4*v
    old, new = bases(k, v)
    first, second = [packed(modes(b, side), side) for b in (old, new)]
    assert first.size == (k**3*v)**4 and np.all(np.diff(first) > 0)
    assert np.array_equal(first, second)
    print(f"75 integer changes of basis and {first.size} distinct Fourier modes checked.")
    for mass in (0.03, 0.09):
        check_mass(k, v, mass)
