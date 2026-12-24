"""Numerical endpoint cancellation and exact thermal estimates.

Both orientations are tested at a shared anchor. The mismatched-sign
calculation is a negative control. No Wilson measure is sampled here.
"""

from fractions import Fraction as Q
from itertools import product

import numpy as np
from scipy.linalg import expm

from check_paths import profiles, reverse, segments, unsigned
from check_polar import adjoint, bernstein, derivative, norm, polar, to_power, unitary


def edge_product(path, links, edge, delta):
    u = np.eye(len(delta), dtype=complex)
    du = np.zeros_like(u)
    for link in path:
        key = unsigned(link)
        v = links[key]
        if link != key:
            v = adjoint(v)
        du = du @ v
        if key == edge:
            du += u @ (delta if key == link else adjoint(delta))
        u = u @ v
    return u, du


def segment_average(paths, links, edge, delta):
    pairs = [edge_product(a + stem + reverse(b), links, edge, delta)
             for a, stem, b in paths]
    return np.mean(pairs, axis=0)


def frame(paths, links, edge, delta):
    pairs = [edge_product(p, links, edge, delta) for p in paths]
    h = np.mean([du @ adjoint(u) for u, du in pairs], axis=0)
    return (h-adjoint(h))/2


def coordinate(d, a, b, z):
    v = np.zeros((d, d), dtype=complex)
    v[a, b] = z*d**0.5
    return v


def configurations(rng, vertices, edges, d):
    g = {x: unitary(rng, d) for x in sorted(vertices)}
    flat = {e: g[e[0]] @ adjoint(g[e[1]]) for e in edges}
    sample = {e: unitary(rng, d) for e in edges}
    perturbed = {e: expm(0.02*(sample[e] - adjoint(sample[e]))) @ flat[e] for e in edges}
    return flat, perturbed


def check_frames(rng, d):
    width, stop = 2, 33
    incoming = list(segments(0, stop, 1, width))
    outgoing = list(segments(stop, 2*stop, -1, width))
    paths = [p for row in profiles(stop, 1, width).values() for p in row]
    edges = sorted({unsigned(e) for triple in incoming + outgoing for p in triple for e in p})
    vertices = {v for e in edges for v in e}
    shared = sorted({unsigned(e) for p in paths for e in p})
    coeffs = to_power(bernstein(8))
    flat, perturbed = configurations(rng, vertices, edges, d)
    residuals = []
    sign_errors = []
    for e in shared:
        for a, b, z in product(range(d), range(d), (1.0, 1j)):
            dv = coordinate(d, a, b, z)
            A = frame(paths, flat, e, dv)
            left, dl = segment_average(incoming, flat, e, dv)
            right, dr = segment_average(outgoing, flat, e, dv)
            fl, fr = polar(left, coeffs), polar(right, coeffs)
            dl = derivative(left, dl, coeffs)
            dr = derivative(right, dr, coeffs)
            residuals.append(max(norm(dl+fl@A), norm(dr-A@fr), norm(dl@fr+fl@dr)))
            sign_errors.append(norm(dl-fl@A))
    assert max(residuals) < 2e-12
    assert max(sign_errors) > 0.1

    # Compare frozen frame derivatives to differences off the group.
    errors = []
    for i, e in enumerate(shared):
        dv = coordinate(d, i % d, (i+1) % d, 1j)
        A = frame(paths, perturbed, e, dv)
        left, dl = segment_average(incoming, perturbed, e, dv)
        right, dr = segment_average(outgoing, perturbed, e, dv)
        fl, fr = polar(left, coeffs), polar(right, coeffs)
        dl0 = derivative(left, dl, coeffs)+fl@A
        dr0 = derivative(right, dr, coeffs)-A@fr

        def displaced(t):
            new = perturbed.copy()
            new[e] = new[e]+t*dv
            l1, _ = segment_average(incoming, new, e, dv)
            r1, _ = segment_average(outgoing, new, e, dv)
            l1, r1 = polar(l1, coeffs), polar(r1, coeffs)
            rot = expm(t*A)
            pair = l1@rot, adjoint(rot)@r1
            assert norm(pair[0]@pair[1]-l1@r1) < 1e-12
            return np.array(pair)

        step = 0.0001
        dl1, dr1 = (displaced(step)-displaced(-step))/(2*step)
        errors.append(max(norm(dl1-dl0), norm(dr1-dr0)))
    assert max(errors) < 1e-6
    print(f"d={d}, {len(residuals)} cases, max residual {max(residuals):.3g}, "
          f"opposite sign {max(sign_errors):.3g}, finite difference {max(errors):.3g}")


def check_thermal():
    count = 0
    for h in range(1, 11):
        for denominator in range(2, 14):
            for num in range(1, denominator):
                m = Q(num, denominator)
                for j in range(h+1):
                    # Count j top entries exactly at the lower endpoint.
                    s = h-j + j*m
                    q = h-j + j*m*m
                    bound = (1+m)**2/(4*m*h)
                    assert q/(s*s) <= bound
                    for x in (m, m/2, m/3, m/10):
                        before = q/(s*s)
                        s, q = s+x, q+x*x
                        assert q/(s*s) <= before
                    count += 1
    print(count, "finite spectral lists, rational inverse-purity comparison")


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    rng = np.random.default_rng(3097)
    for d in (2, 3):
        check_frames(rng, d)
    check_thermal()


if __name__ == "__main__":
    main()
