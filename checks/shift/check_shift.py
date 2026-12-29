"""Exact finite checks for shifted traces and two-coordinate estimates."""

from fractions import Fraction as F
from itertools import product

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


SITES = range(4)
PAIRS = tuple(product(SITES, repeat=2))


def cosine(j):
    """Real part of i**j on the cyclic group of order four."""
    return (1, 0, -1, 0)[j % 4]


def multiply(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def adjoint(a):
    # The insertion matrices used in the spectral basis are real.
    return list(zip(*a))


def power(a, p):
    ans = [[F(i == j) for j in SITES] for i in SITES]
    for _ in range(p):
        ans = multiply(ans, a)
    return ans


def trace(a):
    return sum(a[i][i] for i in SITES)


def kernel(r):
    # Inverse Fourier expansion. Modes 1 and 3 have equal eigenvalues.
    assert r[0] == 1 and r[1] == r[3] and 0 <= min(r) <= max(r) <= 1
    t = [[sum(r[k]*cosine(k*(i-j)) for k in SITES)/4
          for j in SITES] for i in SITES]
    assert min(map(min, t)) >= 0
    assert all(sum(row) == 1 for row in t)
    return t


def check_cut(n, r):
    assert n % 4 == 0
    t = kernel(r)
    half = power(t, n//2)
    full = multiply(half, half)
    z = trace(full)
    assert z == sum(x**n for x in r)
    assert sum(half[i][j]**2/z for i, j in PAIRS) == 1
    for b in range(4):
        # All entries of the half-period kernel are nonnegative, so the
        # Hellinger affinity can be written without any square roots.
        aff = sum(half[i][j]*half[i][(j+b) % 4] for i, j in PAIRS)/z
        twisted = sum(full[i][(i+b) % 4] for i in SITES)/z
        assert aff == twisted == sum(r[j]**n*cosine(j*b) for j in SITES)/z
        assert 0 <= aff <= 1
        if b == n//2 % 4:
            odd = [i for i in SITES if cosine(i*b) == -1]
            eps = sum(r[i]**n for i in odd)/z
            assert 1-aff == 2*eps
    return z, odd, eps


def fourth(x, r, n, w, z):
    gram = multiply(x, adjoint(x))
    a = [[r[i]**(n//2-2*w)*entry for entry in gram[i]] for i in SITES]
    mid = trace(multiply(a, a))/z
    local = sum(r[i]**(n-4*w)*gram[i][j]**2 for i, j in PAIRS)/z
    assert 0 <= mid <= local
    return mid


def check_readings(n, w, r, x, z, odd, eps):
    assert 0 < 4*w < n
    fx = fourth(x, r, n, w, z)
    fstar = fourth(adjoint(x), r, n, w, z)
    outer, inner = [], []
    for s in range(n//2+1):
        mass = {(i, j): r[i]**(n-2*w-s)*r[j]**s*x[i][j]**2/z for i, j in PAIRS}
        if s == 0:
            g0 = sum(mass.values())
        outer.append(sum(mass[i, j] for i, j in PAIRS if i in odd))
        inner.append(sum(mass[i, j] for i, j in PAIRS if j in odd))

        def reading(l):
            return sum(mass[i, j]*cosine((j-i)*l) for i, j in PAIRS)

        for b in (1, 2, 4):
            def difference(l):
                return 2*reading(l)-reading(l+b)-reading(l-b)

            # The difference between the two positions keeps precisely
            # the pairs in distinct half-shift sectors.
            mismatch = sum(mass[i, j]*(2-2*cosine((j-i)*b))
                           for i, j in PAIRS if (i in odd) != (j in odd))
            assert difference(0)-difference(n//2) == 2*mismatch
            assert 0 <= 2*mismatch <= 8*(outer[s]+inner[s])

    end = n//2-2*w
    assert outer[0]**2 <= eps*fx and outer[end]**2 <= eps*fstar
    assert inner[0] <= g0 and inner[-1]**2 <= eps*fx
    for s, val in enumerate(inner):
        # Clear the powers in the logarithmic interpolation inequality.
        assert val**n <= g0**(n-2*s)*(eps*fx)**s
        if s < end+1:
            assert outer[s]**end <= outer[0]**(end-s)*outer[end]**s
    return g0, fx, fstar, outer, inner


def check_spectra():
    rates = [(F(1), t, v, t) for t, v in
             ((F(2, 3), F(1, 2)), (F(1, 3), F(1, 8)), (F(0), F(0)), (F(1), F(1)))]
    for n, w in ((12, 1), (20, 3), (16, 2)):
        for r in rates:
            z, odd, eps = check_cut(n, r)
            if n == 16:
                assert not odd and eps == 0  # The half shift is the identity.
            x = [[F((3*i+2*j+1) % 9-4, 1+i+j) for j in SITES] for i in SITES]
            check_readings(n, w, r, x, z, odd, eps)
            # Projecting to the odd modes after w steps saturates both
            # fourth-moment estimates and the interpolation inequality.
            x = [[r[i]**w if i == j and i in odd else F(0) for j in SITES] for i in SITES]
            g, fx, fs, a, b = check_readings(n, w, r, x, z, odd, eps)
            assert g == fx == fs == eps and all(v == eps for v in a+b)


def check_physical_insertion():
    # Compute the same displaced two-point trace in site coordinates and
    # with plane-wave eigenvectors i**(j*x)/2.
    n, w = 12, 2
    r = (F(1), F(2, 3), F(1, 2), F(2, 3))
    t = kernel(r)
    x = [[F((a+2*c) % 5-2, a+c+1) for c in SITES] for a in SITES]
    weights = {}
    for i, j in PAIRS:
        re = sum(x[a][c]*cosine(j*c-i*a) for a, c in PAIRS)/4
        im = sum(x[a][c]*cosine(j*c-i*a-1) for a, c in PAIRS)/4
        weights[i, j] = re*re+im*im
    assert sum(weights.values()) == sum(x[a][c]**2 for a, c in PAIRS)
    for s in range(n//2+1):
        left = multiply(multiply(power(t, n-2*w-s), x), power(t, s))
        for l in SITES:
            shifted = [[x[(c+l) % 4][(a+l) % 4] for c in SITES] for a in SITES]
            direct = trace(multiply(left, shifted))
            spectral = sum(r[i]**(n-2*w-s)*r[j]**s*weights[i, j]*cosine(l*(j-i))
                           for i, j in PAIRS)
            assert direct == spectral


def check_curvature():
    for x in (F(1), F(1, 7), F(1001, 1000), F(2), F(19, 2)):
        for h in range(1, 15):
            for b in range(1, h+1):
                lhs = h*h*(x**b+x**(-b)-2)
                rhs = b*b*(x**h+x**(-h)-2)
                assert 0 <= lhs <= rhs
                assert (lhs == rhs) == (x == 1 or b == h)


def check_phase_powers():
    # T is the tensor product of a circulant transfer and a positive two-state
    # transfer B. The vector f has a translation character i**k, two different
    # amplitudes and a relative phase with cosine 3/5 or -5/13.
    r = (F(1), F(3, 4), F(1, 2), F(3, 4))
    t = kernel(r)
    u = F(3, 4)
    b = ((u, 1-u), (1-u, u))
    amp = (F(3, 10), F(4, 10))
    assert 4*sum(a*a for a in amp) == 1
    for k, c in product(SITES, (F(3, 5), F(-5, 13), F(1))):
        cosines = [F(1), c]
        for _ in range(7):
            cosines.append(2*c*cosines[-1]-cosines[-2])

        def energy(j):
            # Real part of the full quadratic form on |f| exp(i j arg f).
            # The imaginary contributions cancel over the cyclic sites.
            spatial = sum(t[x][y]*cosine(j*k*(y-x)) for x, y in PAIRS)
            assert spatial == 4*r[(j*k) % 4]
            internal = sum(amp[x]*amp[y]*b[x][y]*cosines[abs(j*(x-y))]
                           for x, y in product(range(2), repeat=2))
            return 1-spatial*internal

        initial = energy(1)
        for j in range(-8, 9):
            assert 0 <= energy(j) <= max(1, j*j)*initial


if __name__ == "__main__":
    check_spectra()
    check_physical_insertion()
    check_curvature()
    check_phase_powers()
    print("Shifted affinities, odd weights, moment bounds and phase powers checked exactly.")
