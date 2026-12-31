"""Finite algebra checks for the separated-transition bound.

Run with python -B checks/coding/check_coding.py. NumPy is required.
The matrices are small thermal examples, not gauge-field simulations.
"""

from itertools import product
from math import exp, log, pi, prod

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def dag(a):
    return a.conj().T


def norm(a):
    return float(np.linalg.norm(a, 2))


def close(a, b, tol=2e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=tol)


def hermitian_function(a, function):
    close(a, dag(a))
    e, u = np.linalg.eigh(a)
    return (u * function(e)) @ dag(u)


def positive(a, tol=2e-11):
    close(a, dag(a))
    assert np.linalg.eigvalsh(a)[0] >= -tol


def state(e, t):
    w = np.exp(-e*t)
    return np.diag(w / w.sum()), log(w.sum())


def expectation(rho, a):
    value = np.trace(rho @ a)
    assert abs(value.imag) < 2e-11
    return float(value.real)


def comm(a, b):
    return a @ b - b @ a


def regularize(b, energies, epsilon):
    # Fourier transform of (1+t^2)^(-2) in the convention of the note.
    gaps = energies[:, None] - energies[None, :]
    weight = (pi/2)*(1 + abs(gaps))*np.exp(-abs(gaps))
    a = (dag(b) @ b + b @ dag(b)) * weight
    positive(a)
    q = np.linalg.inv(np.eye(len(a)) + epsilon**2*a)
    return a, q, q @ b @ q


def inverse_and_band():
    rng = np.random.default_rng(171292)
    e = np.arange(12)*0.5
    delta = e[:, None] - e[None, :]
    mask = (delta >= 1) & (delta <= 2)
    H = np.diag(e)
    rho, _ = state(e, 2)
    I = np.eye(len(e))
    for _ in range(9):
        b = (rng.normal(size=delta.shape) + 1j*rng.normal(size=delta.shape))*mask
        assert norm(comm(H, b)) > 1
        a, q, f = regularize(b, e, 0.28)
        positive(q)
        positive(I-q)
        positive(0.28**4*a@a - (I-q)@(I-q))
        positive(0.28**2*a - (I-q)@(I-q))
        assert norm(comm(H, a)) > 1e-3
        # The inverse need not preserve even the sign of the energy change.
        assert norm(f * (delta <= 0)) > 1e-6
        c = f*mask
        weighted = lambda x: expectation(rho, dag(x)@x)
        assert weighted(c-b) <= weighted(f-b) + 1e-14
        assert weighted(dag(c)) <= exp(-2)*weighted(c) + 1e-14
        for s in (-0.05, 0.05):
            conjugate = np.exp(s*delta)
            close(q*conjugate, np.linalg.inv(I + 0.28**2*(a*conjugate)))
            assert norm(q*conjugate) < 2
            for i, j in ((3, 7), (4, 9)):
                assert norm(q[j:, :i]) <= 2*exp(-0.05*(e[j] - e[i-1]))
        x = dag(b)@b
        p = np.linalg.inv(I + 0.28**2*x)
        close(comm(q, p), 0.28**4*q@p@comm(a, x)@p@q)
        assert norm(comm(q, p)) > 1e-4
    # A compressed commutator may be large right at the upper cutoff.
    up = np.diag(np.ones(9), k=-1)
    down = dag(up)
    exact = comm(up, down)[:7, :7]
    clipped = comm(up[:7, :7], down[:7, :7])
    close(exact[:, :6], clipped[:, :6])
    assert norm(exact-clipped) == 1


def entropy(p):
    return -sum(x*log(x) for x in p if x > 0)


def vn(rho):
    positive(rho)
    close(np.trace(rho), 1)
    return entropy(np.linalg.eigvalsh(rho))


def lift(x, i, n):
    key = np.array([[1.]])
    for j in range(n):
        key = np.kron(key, x if j == i else np.eye(2))
    return key


def experiment(n, theta, p, overlap):
    gaps = np.linspace(0.8, 1.2, n)
    raise_one = np.array([[0, 0], [1, 0]], dtype=complex)
    b = [lift(raise_one, i, n) for i in range(n)]
    # The overlap case tests the information inequality with incompatible
    # detectors. It is not an example of the separation hypothesis.
    if overlap:
        b[0] = b[0] + (0.36+0.21j)*b[1]
    e = np.array([np.dot(z, gaps) for z in product((0, 1), repeat=n)])
    H = np.diag(e)
    rho, y_r = state(e, 7)
    _, y_s = state(e, 2)
    U, M, D = [], [], []
    ident = np.eye(2**n)
    for c in b:
        v = expectation(rho, dag(c) @ c)
        K = max(1, norm(c))
        j = 8
        eff = ident - np.linalg.matrix_power(ident - c@dag(c)/K**2, j)
        positive(eff)
        positive(ident-eff)
        positive(dag(c)@eff@c - dag(c)@c + K**2/(j+1)*ident)
        positive(j*c@dag(c)/K**2 - eff)
        x = c + dag(c)
        u = hermitian_function(x, lambda t: np.exp(1j*theta*t))
        close(dag(u) @ u, ident)
        inc = dag(u)@H@u-H
        quadratic = 0.5*expectation(rho, comm(x, comm(H, x)))
        weighted = sum(rho[j, j]*(e[i]-e[j])*abs(x[i, j])**2
                       for i, j in product(range(len(e)), repeat=2))
        close(quadratic, weighted)
        assert quadratic <= max(gaps)*v+1e-12
        U.append(u)
        M.append(eff)
        D.append(inc)
    if overlap:
        assert norm(comm(M[0], M[1])) > 1e-4

    weights = {}
    states = {}
    for bits in product((0, 1), repeat=n):
        weights[bits] = prod(p if x else 1-p for x in bits)
        out = rho
        for i, active in enumerate(bits):
            if active:
                out = U[i]@out@dag(U[i])
        if not overlap:
            close(expectation(out-rho, H),
                  sum(expectation(rho, D[i]) for i in range(n) if bits[i]))
        states[bits] = out
        close(vn(out), vn(rho))
    average = sum(weights[z]*states[z] for z in states)
    chi = vn(average) - vn(rho)
    total_i = 0.
    for i in range(n):
        click = {z: expectation(states[z], M[i]) for z in states}
        prob = sum(weights[z]*click[z] for z in states)
        conditional = [sum(weights[z]*click[z] for z in states if z[i] == v)/pv
                       for v, pv in enumerate((1-p, p))]
        if not overlap:
            close(conditional[0], expectation(rho, M[i]))
            close(conditional[1], expectation(rho, dag(U[i])@M[i]@U[i]))
        h = lambda x: entropy([x, 1-x])
        mi = h(prob)-(1-p)*h(conditional[0])-p*h(conditional[1])
        assert mi + 1e-12 >= p*(conditional[1]*log(1/prob) - log(2))
        total_i += mi
    assert 0 < total_i <= chi + 1e-12
    assert y_s - y_r + 1e-12 >= chi - 2*expectation(average-rho, H)
    return chi, total_i


def prefixes():
    # Five overlapping pulses. Check every prefix against conjugation and
    # energy leakage bounds, then resolve a detector as the overlap shrinks.
    n = 5
    up = np.array([[0, 0], [1, 0]], dtype=complex)
    b = [lift(up, i, n) for i in range(n)]
    e = np.array([sum(z) for z in product((0, 1), repeat=n)], dtype=float)
    rho, _ = state(e, 12)
    conjugate = np.exp(1.1*(e[:, None]-e[None, :]))
    obs = b[0]@dag(b[0])
    probes = []
    for error in (1e-1, 1e-2, 1e-3, 1e-4):
        v = np.eye(2**n, dtype=complex)
        bound = 1.
        cost = 0.
        for i in range(1, n):
            c = b[i]+error*b[0]
            u = hermitian_function(c+dag(c), lambda x: np.exp(0.17j*x))
            v = u@v
            cost += norm(comm(obs, u))
            bound *= norm(u*conjugate)
            assert norm(v*conjugate) <= bound+1e-12
            tail = np.trace((v@rho@dag(v))[e >= 3][:, e >= 3]).real
            majorant = 1-rho[0, 0]+bound**2*exp(-2*1.1*3)
            assert 0 <= tail <= majorant < 1
            diff = expectation(v@rho@dag(v)-rho, obs)
            assert 0 < diff <= cost
        probes.append(diff)
    for first, second in zip(probes, probes[1:]):
        assert 0.009 < second/first < 0.011


def exponent_check():
    for delta, c, upper, alpha in [(0.1, 0.7, 2., 1.8), (0.02, 2., 1.2, 2.7)]:
        assert c*upper < alpha < 3-3*delta
        assert 3-3*delta-alpha > 0
        v = 0.18
        eta = (alpha - c*upper) * v / (4*alpha)
        assert (alpha-c*upper)*v-alpha*eta > 0
        assert (alpha-c*upper)*v-alpha*v < 0


if __name__ == "__main__":
    inverse_and_band()
    runs = [experiment(3, t, p, b) for t in (0.03, 0.2)
            for p in (0.025, 0.1) for b in (False, True)]
    prefixes()
    exponent_check()
    print(f"coding: 9 regularizations, cutoff edge, {len(runs)} "
          "thermal ensembles, 16 prefixes, binary information and energy bounds OK")
