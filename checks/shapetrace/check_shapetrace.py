"""Finite tori and spectral checks for a proposed weak-coupling shape limit.

Run with python -B checks/shapetrace/check_shapetrace.py. Standard library only.
The tests use scalar lattice spectra and finite portions of a limiting measure.
They do not prove a joint interacting limit.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import asinh, comb, cos, exp, expm1, fsum, gamma, isclose, log, log1p, pi
from math import prod, sin, sqrt


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


ZERO = (0.,)*4
D = 3
NU = 3*D/2


def close(x, y, tol=3e-10):
    assert isclose(x, y, abs_tol=tol, rel_tol=0), (x, y, x-y)


def spectrum(side, q=0.):
    return [4*sin((2*pi*j+q)/(2*side))**2 for j in range(side)]


def direct(shape, angles=ZERO):
    rows = [spectrum(n, q) for n, q in zip(shape, angles, strict=True)]
    return fsum(log(sum(row)) for row in product(*rows) if any(row))


def chebyshev(shape, angles, axis):
    """Collapse one direction by the recurrence for 2 T_n(1+x/2)."""
    n, q = shape[axis], angles[axis]
    rows = [spectrum(m, angles[i]) for i, m in enumerate(shape) if i != axis]

    def entry(mu):
        if not mu and not q:
            # Only this line loses the one exact zero eigenvalue.
            return 2*log(n)
        a, b = 2., 2+mu
        for _ in range(1, n):
            a, b = b, (2+mu)*b-a
        return log(b-2*cos(q))

    return fsum(entry(sum(row)) for row in product(*rows))


def axis_checks():
    count = 0
    for shape in ((3, 4, 5, 6), (4, 7, 6, 5)):
        for q in (ZERO, (1.1, 0., 0., 0.), (.73, -.4, 1.2, -.3), (0., pi, 0., pi)):
            full = direct(shape, q)
            for axis in range(4):
                close(chebyshev(shape, q, axis), full)
                count += 1
    return count


def curvature(side, angle):
    """Sum the second derivative of log mu over nonzero momentum slots."""
    step = 2*pi/side
    transverse = spectrum(side)
    first = spectrum(side, angle)
    args = [j*step + angle/side for j in range(side)]
    signed, residual, total = [], [], []
    for y, z, t in product(transverse, repeat=3):
        base = y+z+t
        mu = [base+x for x in first]
        # Assign zero to the removed slot even for nonzero shift, after the
        # additive rescaling that keeps its near neighbors uniformly bounded.
        line = [log(side**2*x) if base or j else 0. for j, x in enumerate(mu)]
        for j, u in enumerate(args):
            deriv = 0. if not (base or j) else (
                2*cos(u)/mu[j] - (2*sin(u)/mu[j])**2)
            approx = (-line[(j+2) % side] + 16*line[(j+1) % side] - 30*line[j]
                      + 16*line[j-1] - line[j-2]) / (12*step**2)
            total.append(approx)
            signed.append(deriv)
            residual.append(abs(deriv-approx))
    close(fsum(total)/side**2, 0., 2e-10)
    assert abs(fsum(signed)) <= fsum(residual) + 1e-9
    return fsum(signed)/side**2, fsum(residual)/side**2


def lattice_rates(side):
    # Use the L-scaled energies. The infinite-volume comparison below uses
    # each integer triple once and includes both signs of each momentum.
    values = spectrum(side)
    return [side * 2*asinh(sqrt(x+y+z)/2)
            for x, y, z in product(values, repeat=3) if x+y+z]


def continuum_rates(radius):
    return [2*pi*sqrt(i*i+j*j+k*k) for i, j, k in
            product(range(-radius, radius+1), repeat=3) if i or j or k]


def shifted_ratio(rates, t, q):
    # For a twist q only in the time direction with n=t L, this is the log
    # of L^2 det Delta_q / det' Delta_0. The zero spatial line is explicit.
    c = 4*sin(q/2)**2
    return log(c/t**2) + fsum(log1p(c*exp(-t*w)/expm1(-t*w)**2) for w in rates)


def log_thermal(rates, t):
    return -2*D * fsum(log1p(-exp(-t*w)) for w in rates)


def thermal_ratio(rates, t):
    a, b, c = (log_thermal(rates, m*t) for m in (1, 2, 3))
    return NU*log(4/3) + a + c - 2*b


def time_reversal(side, n, rates):
    # Direct four-dimensional products retain the extensive vacuum term.
    # The second difference cancels that term without estimating it.
    values = []
    vacuum = D * fsum(rates) / side
    for m in (n, 2*n, 3*n):
        shape = (m, side, side, side)
        value = D/2 * log(prod(shape)) - D*direct(shape)
        values.append(value)
        target = -NU*log(m/side) + log_thermal(rates, m/side)
        close(value + m*vacuum, target, 2e-9)
    close(values[0] + values[2] - 2*values[1], thermal_ratio(rates, n/side), 3e-9)


def first_corrections(radius, t, q):
    # L omega(2 pi m/L) = u - A/L^2 + O_m(L^-4). Check the coefficient,
    # in addition to comparing the limits of the products themselves.
    c = 4*sin(q/2)**2
    shifted, thermal, ratio = [], [], []
    for xyz in product(range(-radius, radius+1), repeat=3):
        if not any(xyz):
            continue
        u = 2*pi*sqrt(sum(x*x for x in xyz))
        a = (u**3 + (2*pi)**4 * sum(x**4 for x in xyz)/u) / 24
        r = exp(-t*u)
        shifted.append(t*a*c*r*(1+r) / ((1-r)*((1-r)**2 + c*r)))
        b = 2*D*t*a
        thermal.append(b*r/(1-r))
        ratio.append(b*(r/(1-r) + 3*r**3/(1-r**3) - 4*r**2/(1-r**2)))
    return tuple(fsum(values) for values in (shifted, thermal, ratio))


def samples(rates, t, q):
    return shifted_ratio(rates, t, q), log_thermal(rates, t), thermal_ratio(rates, t)


def shape_checks():
    q = 1.1
    shapes = (.5, 1., 2.)
    ref = continuum_rates(14)
    contrasts = []
    for t in shapes:
        limits = samples(ref, t, q)
        # Outside the cube of radius 14 the shells have 24j^2+2 points.
        # With r=exp(-2*pi*t*j), each log term is bounded by 6r/(1-r)^2.
        r = exp(-2*pi*t*15)
        tail = (24*15**2 + 2)*6*r/((1-r)**2*(1-2*exp(-2*pi*t)))
        assert 4*tail < 1e-12
        contrasts.append(limits[0])
        corrections = first_corrections(14, t, q)
        previous = None
        for side in (4, 8, 16, 32):
            n = int(t*side)
            rates = lattice_rates(side)
            observed = samples(rates, t, q)
            if side <= 8:
                shape = (n, side, side, side)
                raw = direct(shape, (q, 0., 0., 0.)) - direct(shape)
                close(raw + 2*log(side), observed[0], 2e-9)
                time_reversal(side, n, rates)
            error = [x-y for x, y in zip(observed, limits, strict=True)]
            assert min(error) > 0
            if previous is not None:
                assert all(x < y for x, y in zip(error, previous, strict=True))
            previous = error
        for err, predicted in zip(previous, corrections, strict=True):
            assert abs(side**2*err/predicted - 1) < .045
        print(f"t={t:g}, scaled log determinant ratio, log R and log time ratio "
              f"on the continuum grid: {limits[0]:.9f}, {limits[1]:.9f}, {limits[2]:.9f}")
    assert max(contrasts) - min(contrasts) > 1


def partitions(n, cap):
    if not n:
        yield ()
    for k in range(min(n, cap), 0, -1):
        for tail in partitions(n-k, k):
            yield (k,) + tail


def adjacent_periods():
    # Use the truncated limiting law. The central second difference with
    # time step 2/L has an O(L^-2) error after multiplication by L^2.
    rates = continuum_rates(9)
    for t in (.5, 1., 2.):
        variance = NU/t**2 + 2*D*fsum(w*w*exp(-t*w)/expm1(-t*w)**2 for w in rates)

        def log_laplace(x):
            return -NU*log(x) + log_thermal(rates, x)

        errors = []
        for side in (64, 128, 256):
            step = 2/side
            diff = log_laplace(t-step) + log_laplace(t+step) - 2*log_laplace(t)
            errors.append(diff*side**2/(4*variance)-1)
        assert 0 < errors[-1] < .002
        assert all(3.98 < x/y < 4.08 for x, y in zip(errors, errors[1:]))


def patch_checks():
    # In SU(m), a diagonal matrix with block multiplicities r_j has Lie
    # centralizer s(sum u(r_j)). Subtracting the mean angle makes it special
    # unitary without changing the differences of its angles.
    cases = []
    for m in range(2, 8):
        for blocks in partitions(m, m):
            phases = [2*pi*j/(len(blocks)+1) for j, r in enumerate(blocks) for _ in range(r)]
            angles = [ZERO]*(m-1)
            angles += [(phases[i]-phases[j], 0., 0., 0.)
                       for i, j in product(range(m), repeat=2) if i != j]
            cases.append((m*m-1, sum(r*r for r in blocks)-1, len(blocks)-1, angles))
    # Two commuting half-turns in SO(3) have zero common Lie centralizer.
    cases.append((3, 0, 0, [(pi, 0., 0., 0.), (0., pi, 0., 0.), (pi, pi, 0., 0.)]))
    side = 3
    volume = side**4
    for d, k, z, angles in cases:
        assert len(angles) == d and 0 <= z <= k and k+2*z <= d
        slots = 0
        for q in angles:
            rows = [spectrum(side, phase) for phase in q]
            slots += sum(any(row) for row in product(*rows))
        fast = 3*slots
        assert fast == 3*(volume*d-k)
        assert slots + 4*k + fast == 4*volume*d
        # Synthetic determinants isolate powers. The size of the omitted
        # bounded multiplier in each shifted determinant is tested separately.
        # Choose h with denominator coprime to L to distinguish these powers.
        h = Fraction(1, side**5 + 2)
        scalar = Fraction(19, 7)
        twisted = scalar**k * (scalar/side**2)**(d-k)
        normalized = h**(fast-3*volume*d)
        patch = (normalized * side**(6*k) * h**(2*(k-z))) / (twisted * side**(4*k))
        assert patch == side**(2*d) / (scalar**d * h**(k+2*z))
        if k < d and k + 2*z == d:
            assert (d, k, z) == (3, 1, 1)
    return len(cases)


def convolved_count(energy, atoms):
    return fsum(m * max(0., energy-u)**NU for u, m in atoms) / gamma(NU + 1)


def inversion():
    # Below 2*pi*sqrt(5), a state has at most two quanta. Enumerate the
    # individual labels including polarization and color, then group by energy.
    labels = []
    for xyz in product(range(-2, 3), repeat=3):
        r = sum(x*x for x in xyz)
        if 1 <= r <= 4:
            labels.extend([r]*(2*D))
    atoms = Counter({0: 1})
    atoms.update(labels)
    atoms[4] += sum(a == b == 1 for a, b in combinations_with_replacement(labels, 2))
    one = 6 * 2*D
    assert atoms == {0: 1, 1: one, 2: 2*one, 3: 8*2*D, 4: one+comb(one+1, 2)}
    levels = [(2*pi*sqrt(r), atoms[r]) for r in range(5)]
    # Invert the five-atom truncation from five positive times after removing
    # the continuous t^(-nu) factor. The full heat trace has additional levels.
    scale = 4*pi
    nodes = [exp(-u/scale) for u, _ in levels]
    moments = []
    for j in range(1, 6):
        t = j/scale
        heat = t**(-NU) * fsum(exp(-t*u) for u, m in levels for _ in range(m))
        moments.append(t**NU * heat)
    for i, x in enumerate(nodes):
        poly = [1.]
        for j, y in enumerate(nodes):
            if i != j:
                poly = [(p-y*q)/(x-y) for p, q in zip([0.] + poly, poly + [0.], strict=True)]
        recovered = fsum(c*m for c, m in zip(poly, moments, strict=True))/x
        close(recovered, levels[i][1], 3e-7)
    # Independently integrate the cumulative count. Convolution of the finite
    # atomic measure with the power law gives the exact low-energy count up
    # to the next missing threshold and a locally finite measure thereafter.
    for t in (.9, 1.3, 2.):
        n = 16384
        step = 128/n
        quadrature = fsum((1 if j in (0, n) else 2 + 2*(j % 2)) *
                          exp(-t*j*step)*convolved_count(j*step, levels)
                          for j in range(n+1))
        target = t**(-NU) * fsum(m*exp(-t*u) for u, m in levels)
        close(t*step*quadrature/3, target, 2e-9)
        assert target <= t**(-NU)*exp(log_thermal(continuum_rates(8), t)) + 1e-12
    return sum(atoms.values())


if __name__ == "__main__":
    axes = axis_checks()
    for length in (3, 5, 8, 12, 16):
        for angle in (0., .7, pi):
            ratio, cost = curvature(length, angle)
            assert abs(ratio) < .5 and cost < 1
    cases = patch_checks()
    shape_checks()
    adjacent_periods()
    states = inversion()
    print(f"shapetrace: {axes} axis products, 15 curvature sums, {cases} patches, "
          f"12 thermal shapes, nine adjacent periods and {states} states in five oscillator levels OK")
