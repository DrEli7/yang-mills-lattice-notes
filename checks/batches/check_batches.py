"""Small finite checks for the conditioning and reflection steps in batches.tex."""

from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import product
from math import comb, exp, fsum, isclose, log


if not __debug__:
    raise RuntimeError("These checks require assertions. Run without -O.")


def close(x, y):
    assert isclose(x, y, rel_tol=3e-12, abs_tol=3e-13), (x, y)


def entropy(values):
    return -fsum(float(p) * log(float(p)) for p in values if p)


def marginal(law, key):
    out = defaultdict(Q)
    for row, probability in law.items():
        out[key(row)] += probability
    assert sum(out.values()) == 1
    return out


def condition(law, key, value):
    den = marginal(law, key)
    num = defaultdict(Q)
    for row, probability in law.items():
        num[key(row)] += probability * value(row)
    return {k: num[k] / d for k, d in den.items()}


def spin_prob(z, mean):
    p = (1 + z * mean) / 2
    assert 0 < p < 1
    return p


def sign_prob(signs, means):
    assert len(signs) == len(means)
    p = Q(1)
    for z, m in zip(signs, means):
        p *= spin_prob(z, m)
    return p


def group(d):
    # D is a cut state, x a common latent spin on one side.
    for x in (-1, 1):
        means = (Q(d + 2*x, 7), Q(2*d - x, 8), Q(3*x, 7), Q(x - d, 6))
        yield spin_prob(x, Q(d, 3)), means


def reflected_collision():
    # The variables within one half are not conditionally independent given D.
    for width in range(1, 5):
        collision = Q()
        replicated = Q()
        diagonal_only = Q()
        h_d = 0.0
        for d in [-1, 1]:
            pd = spin_prob(d, Q(1, 5))
            pi = [sum(p * sign_prob(z, means[:width]) for p, means in group(d))
                  for z in product((-1, 1), repeat=width)]
            assert sum(pi) == 1
            h_d += float(pd) * entropy(pi)
            collision += pd * 2**width * sum(p*p for p in pi)
            for px, u in group(d):
                for py, v in group(d):
                    marked = Q(1)
                    for i in range(width):
                        marked *= 1 + u[i] * v[i]
                    replicated += pd * px * py * marked
                # Negative control: reusing the hidden spin breaks replication.
                marked = Q(1)
                for i in range(width):
                    marked *= 1 + u[i]**2
                diagonal_only += pd * px * marked
        assert replicated == collision < diagonal_only
        assert 0 < width * log(2) - h_d < log(float(collision))


def noisy_chain():
    # Four current signs in two tubes, a far layer W, and a two-bit cut B.
    theta = Q(2, 5)
    links = {}
    means = {}
    law = {}
    for u, v, w, x in product((-1, 1), repeat=4):
        a = (u, v, w, x)
        links[a] = (spin_prob(u, Q(1, 7)) * spin_prob(v, Q(u, 4))
                    * spin_prob(w, Q(u + 2*v, 5)) * spin_prob(x, Q(w - v, 3)))
        readings = (Q(2*u + v + x, 4), Q(2*v - x, 3),
                    Q(w + u - 2*x, 5), Q(u + v + w + x, 4))
        means[a] = tuple(theta * f for f in readings)
        assert all(abs(m) <= Q(1, 2) for m in means[a])
        for z in product((-1, 1), repeat=4):
            law[a, z] = links[a] * sign_prob(z, means[a])
    assert sum(law.values()) == 1 and len(law) == 256
    assert marginal(law, lambda row: row[0]) == links

    def h(key):
        return entropy(marginal(law, key).values())

    def cut(row):
        return row[0][:2]

    def far(row):
        return row[0][2]

    def past(i, include_cut=False):
        return lambda row: (row[1][:i], far(row), cut(row) if include_cut else ())

    tube_h = sum(h(lambda row: row[1][i:i+2]) for i in (0, 2))
    all_h = h(lambda row: row[1])
    tc = tube_h - all_h
    far_info = all_h + h(far) - h(past(4))
    conditional_info = h(past(4)) - h(far) - h(past(4, True)) + h(past(0, True))
    assert min(tc, far_info, conditional_info) > 1e-5
    losses = []
    changes = []
    for i in range(4):
        previous = past(i)
        cost = h(past(i+1)) - h(previous)
        d = log(2) - cost
        j = cost - h(past(i+1, True)) + h(past(i, True))
        losses.append(d)
        changes.append(j)
        predicted = condition(law, previous, lambda row: row[1][i])

        def residual(row):
            return (row[1][i] - predicted[previous(row)]) / theta

        g = condition(law, lambda row: row[0], residual)
        cut_mean = condition(law, cut, residual)
        assert condition(law, cut, lambda row: g[row[0]]) == cut_mean
        distance = sum(p * (g[a] - means[a][i] / theta)**2 for a, p in links.items())
        terminal = sum(p * cut_mean[b]**2 for b, p in marginal(law, cut).items())
        assert 0 < float(distance * theta**2) <= 2*d
        assert 0 < float(terminal * theta**2) <= 2*j
    close(sum(losses), 4*log(2) - tube_h + tc + far_info)
    close(sum(changes), conditional_info)
    assert any(4*d <= 3*sum(losses) and 4*j <= 3*sum(changes)
               for d, j in zip(losses, changes))


def weighted_errors():
    for q in [8, 16, 40, 100, 250]:
        n = Q(2)
        x = 3*n/q
        raw = sum(comb(q, r)*r*x**r for r in range(1, q+1))
        assert raw == q*x*(1+x)**(q-1)
        assert float(raw) < 3*n*exp(float(3*n))
    # K may grow arbitrarily. Select q *after* the error target.
    for level in [1, 2, 4, 8, 16]:
        n = (1+level)**3
        k = 10**(level*10)
        q = 4*n*k*k
        theta_sq = Q(n, q)
        assert q*theta_sq == n and theta_sq*k*k == Q(1, 4)
        with localcontext() as ctx:
            ctx.prec = 2*len(str(q)) + 25
            cost = q * (1 + Decimal(n)/q).ln()
            assert 0 < cost < n and cost >= n - Decimal(n*n)/(2*q)
        assert Q(1, level**2) + Q(1+level, n) < Q(2, level**2)


def seams_and_widths():
    # Templates and reflections occupy only two residues per anchor.
    residues = (17, 193, 274, 607)
    s = 729
    for q in (1, 9, 43, 103):
        actual = {(sgn * v + 2*s*j) % s for j in range(q)
                  for v in residues for sgn in (-1, 1)}
        assert len(actual) == 2*len(residues)
        assert any(all(min((2*r - y) % (2*s), (y - 2*r) % (2*s))
                       > 6*s/(128*len(residues)) for r in actual)
                   for y in range(1, 2*s, 2))
    for M in range(16, 258, 2):
        for r in range(2, M//2 + 1):
            assert M//(2*r) >= Q(M, 4*r)
    # The ordered delays use physical time h=d/a.
    for k, h in [(48, 2), (60, 4), (84, 6)]:
        def c(v):
            return sum(t * x**v * y**(2*k-v)
                       for t, x, y in [(1.0, 1., .98), (.33, .97, 1.), (.4, .99, .88)])
        for v in range(h, 2*k, h):
            assert log(c(v)) < (1-v/(2*k))*log(c(0)) + v/(2*k)*log(c(2*k))


if __name__ == "__main__":
    reflected_collision()
    noisy_chain()
    weighted_errors()
    seams_and_widths()
    print("batches: 4 reflected laws, conditional coins (256 rows), "
          "two chain rules, weighted errors, template, packing and delay checks OK")
