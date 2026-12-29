"""Finite checks for shear polarization, conservation and periodic replication."""

from fractions import Fraction as F
from itertools import combinations_with_replacement as pairs
from math import isclose, log, log1p

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")

AXES = range(4)
ETA = (1, -1, -1, -1)


def rank(rows):
    basis = {}
    for row in rows:
        for j in basis:
            row = [x - row[j]*y for x, y in zip(row, basis[j])]
        if any(row):
            j = next(i for i, x in enumerate(row) if x)
            basis[j] = [F(x)/row[j] for x in row]
    return len(basis)


def check_shear():
    # Cyclic spatial permutations, a plane rotation and a boost along axis i.
    rows = []
    for i, j in [(1, 2), (2, 3), (3, 1)]:
        for c, s in [(1, 0), (F(3, 5), F(4, 5))]:
            for ch, sh in [(1, 0), (F(5, 3), F(4, 3))]:
                assert c*c + s*s == ch*ch - sh*sh == 1
                u, v = [0]*4, [0]*4
                u[0], u[i], u[j] = sh*c, ch*c, s
                v[0], v[i], v[j] = -sh*s, -ch*s, c
                assert all(sum(ETA[k]*x[k]**2 for k in AXES) == -1 for x in (u, v))
                # Coefficients on the ten independent entries of a symmetric T.
                rows.append([u[a]*v[b] + (a != b)*u[b]*v[a] for a, b in pairs(AXES, 2)])
    metric = [ETA[a] if a == b else 0 for a, b in pairs(AXES, 2)]
    assert all(sum(x*y for x, y in zip(row, metric)) == 0 for row in rows)
    assert rank(rows) == 9 and rank(rows + [metric]) == 10


def check_trace():
    # q has lower indices. Test a basis of transverse symmetric tensors for
    # timelike, spacelike and null q, including a zero time component.
    for q in [(5, 1, 2, -1), (0, 2, 1, 1), (5, 3, 4, 0), (1, 0, 0, -1)]:
        p = [q[i]*ETA[i] for i in AXES]
        k = next(i for i in AXES if p[i])
        vectors = []
        for i in AXES:
            if i != k:
                v = [0]*4
                v[i], v[k] = p[k], -p[i]
                vectors.append(v)
        traces = []
        for u, v in pairs(vectors, 2):
            t = [[u[i]*v[j] + v[i]*u[j] for j in AXES] for i in AXES]
            assert all(sum(p[i]*t[i][j] for i in AXES) == 0 for j in AXES)
            tr = sum(ETA[i]*t[i][i] for i in AXES)
            traces.append(tr)
            s = [[t[i][j] - (i == j)*ETA[i]*F(tr, 4) for j in AXES] for i in AXES]
            assert sum(ETA[i]*s[i][i] for i in AXES) == 0
            contraction = sum(q[j]*p[i]*s[i][j] for i in AXES for j in AXES)
            assert -4*contraction == tr*sum(x*x for x in q)
        assert len(traces) == 6 and any(traces)


def check_replication():
    for n in (2, 4, 6, 10):
        for length in range(3*n, 6*n):
            r = length//n
            b, lam = n*r, F(r, length)
            volume = [b**j * length**(4-j) for j in range(5)]
            w = [(1-lam)/n**j for j in range(1, 4)]
            assert F(volume[4], n**4) + sum(w[j-1]*volume[j] for j in (1, 2, 3)) == lam*volume[0]

            def costs(p, marked, small):
                # Unwind the three spatial Hölder steps independently.
                value = marked
                for j in (3, 2, 1):
                    value = value/n + (1-lam)*volume[j]*p[j]
                direct = value/n - lam*volume[0]*p[0]
                shell = sum(w[j-1]*volume[j]*(p[j]-p[0]) for j in (1, 2, 3))
                return direct, small/16 - r**4*p[0] + shell, shell

            # Saturate the marked inequality to check each pressure coefficient.
            for col in AXES:
                pressure = [F(j == col) for j in AXES]
                direct, bound, _ = costs(pressure, F(n**4), F(16))
                assert direct == bound
            for bulk in (F(-7, 3), F(11, 2)):
                small = bulk*(2*r)**4
                direct, bound, shell = costs([bulk]*4, bulk*b**4, small)
                assert direct == bound == shell == 0
                # Mistakenly counting only the spatial copies leaves a bulk term.
                assert direct != small/8 - r**4*bulk + shell
                # A divisor rounded down cannot replace the actual time fraction.
                assert (direct + (lam-F(1, n))*volume[0]*bulk == 0) == (b == length)

            # Anisotropic product of positive two-level transfer traces.
            def density(sides):
                return sum(log1p(z**m)/m for z, m in zip((.7, .8, .9, .95), sides))

            p = [density([b]*j + [length]*(4-j)) for j in AXES]
            marked, small = b**4*density([b]*4), (2*r)**4*density([2*r]*4)
            direct, bound, shell = costs(p, marked, small)
            assert (shell == 0 if b == length else shell > 0)
            if n == 2:
                assert isclose(direct, bound, abs_tol=1e-11)
            else:
                assert direct < bound


def check_chains():
    """A signed insertion in a 4D product of independent oriented spin chains."""
    # Each vertex has four spins. Spin mu couples only to its neighbours on
    # its mu-line. The marked weight is a product of four local functions.
    # The one-step matrices below are positive definite. K D != D K, where D
    # is a diagonal signed insertion. Integer powers give exact chain sums.
    def multiply(a, b):
        x, y, z, w = a
        u, v, p, q = b
        return x*u+y*p, x*v+y*q, z*u+w*p, z*v+w*q

    def power(a, n):
        out = (1, 0, 0, 1)
        for _ in range(n):
            out = multiply(out, a)
        return out

    def trace(a):
        return a[0]+a[3]

    def ring(k, d, size, marks):
        # Insert after the first step, then wrap around the periodic ring.
        w = (1, 0, 0, 1)
        for i in range(size):
            w = multiply(w, k)
            if i in marks:
                w = multiply(w, d)
        return trace(w)

    data = [((7, 1, 1, 4), (1, 0, 0, -3)),
            ((5, 2, 2, 4), (-2, 0, 0, 1)),
            ((4, 1, 1, 6), (3, 0, 0, -1)),
            ((8, 1, 1, 7), (-1, 0, 0, 2))]
    # Widths are even so every marked site is a cell centre.
    for length, n in [(16, 4), (20, 4), (28, 6), (32, 6), (48, 8), (52, 8)]:
        r = 2*(length//(2*n))
        b, lam = n*r, F(r, length)
        blank_logs = []
        small_logs = []
        for k, d in data:
            assert multiply(k, d) != multiply(d, k)
            blank_logs.append({s: log(trace(power(k, s))) for s in (length, b, 2*r)})
            # In the 2^4 pattern, exactly eight lines in each direction
            # have a pair of antipodal marks and the rest are blank.
            pair = ring(k, d, 2*r, {r//2, 3*r//2})
            assert pair == trace(power(multiply(power(k, r), d), 2)) > 0
            small_logs.append(log(pair))

        def pressure(j):
            sizes = [b]*j + [length]*(4-j)
            return sum(blank_logs[i][s]/s for i, s in enumerate(sizes))

        p0 = pressure(0)
        shell = sum(float((1-lam)*lam**j)*length**4*(pressure(j)-p0)
                    for j in (1, 2, 3))
        log_small = sum(8*small_logs[i] + ((2*r)**3-8)*blank_logs[i][2*r]
                        for i in AXES)
        log_q = log_small/16-r**4*p0+shell
        for count in range(2, n//2+1, 2):
            # Only one time line carries every mark. Each transverse
            # direction has count distinct lines with one mark apiece.
            line = F(1)
            for i, (k, d) in enumerate(data):
                marks = {r//2+r*j for j in range(count if i == 0 else 1)}
                value = F(ring(k, d, length, marks), trace(power(k, length)))
                line *= value**(1 if i == 0 else count)
            assert line > 0
            assert (log(line.numerator)-log(line.denominator))/count <= log_q+1e-10


if __name__ == "__main__":
    check_shear()
    check_trace()
    check_replication()
    check_chains()
    print("Shear span, conserved trace reconstruction and signed 4D replication checks passed.")
