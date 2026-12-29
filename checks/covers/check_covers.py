"""Finite checks for the two-volume normalization comparison."""

from fractions import Fraction as F
from itertools import product
from math import ceil, cos, exp, fsum, isclose, log, pi

if not __debug__:
    raise SystemExit("Assertions must be enabled.")


def local_lifts():
    # Use unequal periods, including pairs that do not divide each other.
    tests = 0
    for length, big, scale in product((83, 104, 137), (193, 248), (3, 7, 11)):
        radius = scale//2
        width = length//20
        assert scale*width <= scale*length//20
        for start in (-9, -3, 0, length - 2, big + 1):
            block = list(range(start*scale - radius, (start+width)*scale - radius))
            assert len(block) == width*scale
            for period in (length, big):
                sites = {x % period for x in range(start, start+width)}
                lifted = {z % (scale*period) for z in block}
                recovered = {x for x in range(period*scale)
                             if (x+radius)//scale % period in sites}
                assert lifted == recovered
                anchor = (start*scale) % (scale*period)
                offsets = [(x-anchor) % (period*scale) for x in sorted(recovered)]
                signed = [x if 2*x <= period*scale else x-period*scale for x in offsets]
                assert sorted(signed) == [x-start*scale for x in block]
                tests += 1
        for r in (1, 2, 4):
            padded = ceil(length/8)
            assert length/10 < padded < length/2
            assert padded+1 > width
            assert ceil((padded+1)/(2*r+1)) <= 2 + length/(8*(2*r+1))
    return tests


def indicators():
    # Good sets shrink when flags on the added sites are read.
    old = {0, 1}
    lines = [old | {2, 3, 4}, old | {5, 6, 7}]
    count = wrong = 0
    for f in product((0, 1), repeat=8):
        flags = {x for x, value in enumerate(f) if value}
        short = int(old.isdisjoint(flags))
        for eps_a, eps_r in ((F(1, 8), F(-1, 5)), (F(5, 9), F(8, 9))):
            delta = eps_r-eps_a
            exact = naive = F(0)
            for y in lines:
                long = int(y.isdisjoint(flags))
                attachment = -delta*(short-long)
                if attachment:
                    assert flags & (y-old) and short
                regular = eps_r*short - delta*long
                exact += (regular+attachment)/len(lines)
                naive += regular/len(lines)
            assert exact == eps_a*short
            wrong += int(naive != exact)
            count += 1
    assert 0 < wrong < count
    return count, wrong


def determinants():
    # Normalized H=I-qP with P the two-sided simple walk on a cycle.
    def det_per_site(n, q):
        return fsum(log(1-q*cos(2*pi*j/n)) for j in range(n))/n

    def return_counts(n, steps):
        p = [1]+[0]*(n-1)
        values = [p[0]]
        for _ in range(steps):
            p = [p[i-1]+p[(i+1) % n] for i in range(n)]
            values.append(p[0])
        return values

    cases = 0
    for small, extra in product((5, 11, 17, 21), (1, 3, 12)):
        large = small+extra
        x, y = return_counts(small, small), return_counts(large, small)
        assert x[:-1] == y[:-1] and x[-1]-y[-1] == 2
        for q in (0.3, 0.65, 0.88):
            # The exact walk series uses absolute spectral radius q.
            error = abs(det_per_site(small, q)-det_per_site(large, q))
            assert 0 < error <= 2*q**small/(1-q)
            # Expansion around the spectral upper bound 1+q as in the note.
            ratio = 2*q/(1+q)
            assert error <= 2*ratio**small/(1-ratio)
            cases += 1
    return cases


def scalar_recursion():
    factors = (3, 5, 3, 3)
    for base in (5, 8, 13):
        sides = [base]
        for k in factors:
            sides.append(k*sides[-1])
        records = []
        for q in (1, 2):
            c = [F(3**(i+1), i+1) + F(1, 2**(q*sides[i])) for i in range(len(factors))]
            v = F(0)
            for i in reversed(range(len(factors))):
                v = factors[i]**4*v + c[i]
            total = (q*base)**4*v
            assert total == sum((q*sides[i])**4*c[i] for i in range(len(c)))
            records.append(total)
        difference = 16*records[0]-records[1]
        exact = 16*sum(t**4*(F(1, 2**t)-F(1, 2**(2*t))) for t in sides[:-1])
        assert difference == exact > 0
        # Changing a bare scalar on just one volume destroys cancellation.
        assert 16*records[0]-(records[1]+(2*sides[-1])**4) < 0


def shape_limits():
    # Independent sectors with unequal bulk slopes and coincident leading levels.
    slopes = (0, 0, 0.5, 2)
    for n in (13, 53, 271, 4096):
        a = 1/n
        grid = [int(x/a) for x in (1.1, 2.7, 1.5, 2.3)]
        t, x, y, z = grid
        volume = a**4*t*x*y*z
        q = fsum(exp(-u*volume) for u in slopes)
        bases = [exp(-u*(a*x)*(a*y)*(a*z)) for u in slopes]
        assert isclose(q, fsum(b**(t*a) for b in bases), rel_tol=2e-15)
        assert log(max(bases)) == 0
        assert 2 < q < 4
        # Unit multiplicity counts repeated bases. Dropping them loses one state.
        assert isclose(q-fsum(b**(t*a) for b in set(bases)), 1, rel_tol=2e-15)


def single_cube():
    # Independent two-state chains along all lines, times a repeated sector.
    # In each axis this is a positive trace with integer multiplicities.
    from math import prod, log1p
    assert 16 * (F(3, 2)**4 - 1) == 65
    cases = 0
    for t, mass, copies in product((3, 5, 13, 37), (0.02, 0.25, 1.0), (1, 3)):
        side = 2*t

        def free(ls):
            v = prod(ls)
            return log(copies) + fsum((v // s)*log1p(exp(-mass*s)) for s in ls)

        def defect(s):
            return 16*free([s]*4) - free([2*s]*4)

        thin = [t, side, side, side]
        anchor = free(thin) / prod(thin)
        x = 2*free(thin) - free([side]*4)
        # Twice the log trace of the normalized square root kernel.
        log_trace = (0.5*log(copies) + side**3 *
                     (log1p(exp(-mass*t)) - 0.5*log1p(exp(-mass*side))))
        assert abs(2*log_trace - x) < 2e-9
        lengths = [side]*4
        initial = deficit = anchor - free(lengths)/prod(lengths)
        for i in range(4):
            lengths[i] = 2*side
            new = anchor - free(lengths)/prod(lengths)
            assert deficit - 1e-14 <= new <= 1.5*deficit + 1e-14
            deficit = new
        assert abs(initial * side**4 - x) < 2e-9
        assert 0 <= x <= defect(t) + 2e-9
        assert 0 <= defect(side) <= 65*x + 2e-9
        cases += 1
    return cases


if __name__ == "__main__":
    print(f"{single_cube()} single-cube entropy and pressure comparisons checked.")
    print(f"{local_lifts()} periodic block preimages checked.")
    count, failures = indicators()
    print(f"{count} indicator tests, {failures} failures when omitting attachments.")
    print(f"{determinants()} log determinant comparisons checked.")
    scalar_recursion()
    shape_limits()
    print("Exact scalar cancellation and integer multiplicities checked.")
