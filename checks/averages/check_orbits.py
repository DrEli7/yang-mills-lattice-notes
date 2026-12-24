"""Signed spectral orbits and trace reduction for finite matrix examples."""

from itertools import permutations, product

import numpy as np


def orbit(k, length):
    return {
        tuple(s*x % length for s, x in zip(sign, perm))
        for perm in permutations(k) for sign in product((-1, 1), repeat=3)
    }


def momenta():
    count = 0
    six = 0
    for length in range(4, 33, 2):
        visited = set()
        for k in product(range(length), repeat=3):
            if k in visited:
                continue
            moving = [x for x in k if 2*x % length != 0]
            if not moving:
                continue
            images = orbit(k, length)
            assert len(images) >= (6, 12, 8)[len(moving)-1]
            if len(images) == 6:
                assert len(moving) == 1
                u = moving[0]
                extra = (2*u % length, 2*u % length, 0)
                assert extra not in images and extra != (0, 0, 0)
                six += 1
            visited.update(images)
            count += 1
        assert len(visited) == length**3-8
    # A self-conjugate coordinate at the edge of the Brillouin zone is excluded.
    assert len(orbit((4, 0, 0), 8)) == 3
    return count, six


def projections():
    # Character waves on the torus, with a variable independent radial amplitude.
    length = 12
    xyz = np.array(list(product(range(length), repeat=3)))
    u = 4
    wave = np.exp(2j*np.pi*u*xyz/length)
    for radial in (np.array([0.99, 1.01]), np.array([0.01, 1.99])):
        radial /= np.sqrt(np.mean(radial**2))
        phi = wave[:, :, None]*radial
        six = np.concatenate([phi, phi.conj()], axis=1)
        if np.var(radial) >= 1/256:
            extra = abs(phi[:, :1, :])
            extra -= extra.mean()
            assert np.mean(extra**2) >= 1/256
        else:
            projected = phi/np.maximum(1, abs(phi))
            extra = (projected[:, 0:1, :]*projected[:, 1:2, :])**2
            assert np.mean(abs(extra)**2) >= 1-8*np.sqrt(2/256)
        vectors = np.concatenate([six, extra, np.ones_like(extra)], axis=1)
        columns = vectors.transpose(0, 2, 1).reshape(-1, 8)
        columns /= np.linalg.norm(columns, axis=0)
        assert np.max(abs(columns.conj().T @ columns - np.eye(8))) < 1e-12


def unitary(rng, dimension):
    raw = rng.normal(size=(dimension, dimension, 2))
    q, _ = np.linalg.qr(raw[:, :, 0] + 1j*raw[:, :, 1])
    q[:, 0] /= np.linalg.det(q)
    return q


def cycles(perm):
    used = set()
    for start in range(len(perm)):
        if start in used:
            continue
        p, cycle = start, []
        while p not in used:
            used.add(p)
            cycle.append(p)
            p = perm[p]
        yield cycle


def trace_reduction(rng):
    errors = []
    for d in range(2, 6):
        for _ in range(3):
            matrices = [unitary(rng, d) for _ in range(d+1)]
            expected = np.prod([np.trace(a)/d for a in matrices])
            reduced = 0j
            for perm in permutations(range(d+1)):
                decomposition = list(cycles(perm))
                n = len(decomposition)
                if n == d+1:
                    continue
                term = -(-1)**(d+1-n)*d**(n-d-1)
                for cycle in decomposition:
                    word = np.eye(d)
                    for idx in cycle:
                        word = word @ matrices[idx]
                    term *= np.trace(word)/d
                reduced += term
            errors.append(abs(expected-reduced))
    assert max(errors) < 2e-13
    mutations = []
    for _ in range(25):
        a, b = unitary(rng, 2), unitary(rng, 2)
        pair = np.trace(a)*np.trace(b)/4
        combined = (np.trace(a @ b) + np.trace(a @ b.conj().T))/4
        assert abs(pair-combined) < 1e-14
        mutations.append(abs(pair-np.trace(a @ b)/2))
    assert max(mutations) > 0.1
    return max(errors), max(mutations)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    print("Moving orbits and size-six orbits", *momenta())
    projections()
    print("Both constructions of the extra direction passed")
    print("Trace reduction error and missing-inverse error",
          *trace_reduction(np.random.default_rng(7514)))
