"""Small matrix tests of the time average and Laplace-weighted pressure bounds.

Run with python -B checks/intensity/check_intensity.py. Only NumPy is needed.
The Fourier calculation is a finite trigonometric model on a circle. None of
these checks takes an infinite-volume limit or proves a pressure upper bound.
"""

from math import ceil, exp, log

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


TOL = 3e-11


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL)


def adj(x):
    return x.conj().swapaxes(-2, -1)


def norm(x):
    return np.linalg.norm(x, ord=2, axis=(-2, -1))


def positive(x):
    close(x, adj(x))
    assert np.linalg.eigvalsh(x)[0] >= -TOL


def expect(state, x):
    z = np.trace(state @ x)
    assert abs(z.imag) < TOL
    return float(z.real)


def entropy(rho):
    close(rho, adj(rho))
    close(np.trace(rho), 1)
    p = np.linalg.eigvalsh(rho)
    assert min(p) > 0
    return -float(p @ np.log(p))


def dual(y, x):
    v = (adj(y) @ y).sum(axis=0)
    return (adj(y) @ x @ y).sum(axis=0) - (x @ v + v @ x) / 2


def circle(delta, b, omega, c, t):
    # C_i(u) has integer frequencies in [d,b]. For q C_i(u) the
    # support is contained in [d-delta,b+delta]. The grid separates
    # all these frequencies, including any negative sidebands.
    d = 1
    s = np.arange(-delta, delta + 1)
    g = (delta + 1.)**2 - s**2
    g /= np.linalg.norm(g)
    close(s @ (g**2), 0)
    eta = np.arange(d - delta, b + delta + 1)
    n = 2 * (b + delta) + 1
    u = 2 * np.pi * np.arange(n) / n
    phase = np.exp(-1j * u[:, None] * s)
    q = phase @ g
    close(q.imag, 0)
    close(np.mean(abs(q)**2), 1)
    gt = np.exp(-t * s / 2) * g
    qt = phase @ gt
    mass = gt @ gt
    close(np.mean(abs(qt)**2), mass)
    assert 1 <= mass + TOL <= exp(t * delta) + 2 * TOL

    # First construction, discrete Fourier coefficients of q(u) D_i(u).
    cu = np.exp(1j * u[:, None, None, None] * omega) * c[None]
    tilt = np.exp(-t * omega / 2)
    samples = q[:, None, None, None] * cu * tilt
    coeff = np.einsum("au,uijk->aijk", np.exp(-1j * np.outer(eta, u)), samples) / n
    # Second construction, g(omega-eta) with no cyclic indexing.
    shift = omega[None] - eta[:, None, None]
    window = np.where(abs(shift) <= delta, g[np.clip(shift + delta, 0, 2*delta)], 0)
    direct = window[:, None] * (c * tilt)
    close(coeff, direct)
    close(np.einsum("ua,aijk->uijk", np.exp(1j * np.outer(u, eta)), direct), samples)
    # Limiting eta to [d,b] would discard two genuinely occupied frequencies.
    assert np.linalg.norm(coeff[0]) > .0001 and np.linalg.norm(coeff[-1]) > .0001
    sampled = samples.reshape(-1, *omega.shape) / np.sqrt(n)
    freq = direct.reshape(-1, *omega.shape)
    reverse = (cu @ adj(cu)).sum(axis=1)
    reverse = np.mean(abs(qt[:, None, None])**2 * reverse, axis=0)
    return sampled, freq, np.repeat(eta, len(c)), mass, reverse


def row_estimates(y, v):
    # The two indices contain INDEPENDENT time samples and site labels.
    a, b = y[:, None], y[None, :]
    brackets = a @ b - b @ a
    first = (adj(brackets) @ brackets).sum(axis=(0, 1)) / 2
    mixed = adj(a) @ b - b @ adj(a)
    second = (adj(b) @ mixed @ a).sum(axis=(0, 1))
    lv = dual(y, v)
    close(lv, first + second)
    positive(first)
    # In these samples dropping the commutator squares changes the result.
    assert norm(first) > 1e-7
    kernel = norm(mixed)
    close(kernel, kernel.T)
    bound = norm(kernel)
    assert 0 < bound <= 2 * sum(norm(y)**2) + TOL
    positive(second + bound * v)
    positive(lv + bound * v)
    return bound


def trial(rho, y, v, tau):
    # Evaluate the density and its integral from 0 to tau. The norm bound
    # on each step is <=1, so truncating at order 22 costs at most e/23!
    # for the exponential in trace norm on an initial density matrix.
    steps = max(1, ceil(2 * tau * sum(norm(y)**2)))
    dt = tau / steps
    integral = np.zeros_like(rho, dtype=complex)
    for _ in range(steps):
        term = state = rho
        integrated = dt * term
        for j in range(1, 23):
            change = (y @ term @ adj(y)).sum(axis=0) - (v @ term + term @ v) / 2
            term = (dt / j) * change
            state = state + term
            integrated = integrated + dt * term / (j+1)
        integral += integrated
        rho = state
    close(np.trace(integral), tau)
    positive(integral)
    return rho, integral


def pressure(e, c, delta, b, t, r, laplace):
    h = np.diag(e)
    omega = e[:, None] - e[None, :]
    assert np.max(abs(c * ((omega < 1) | (omega > b)))) == 0
    thermal = np.exp(-r * e)
    rho = np.diag(thermal / thermal.sum())
    change = log(np.sum(np.exp(-t * e))) - log(thermal.sum())
    # Parameter zero gives the unweighted version, with a common tangent.
    shift = t if laplace else 0.
    y, f, eta, mass, reverse = circle(delta, b, omega, c, shift)
    v = (adj(y) @ y).sum(axis=0)
    j = dual(y, h)
    close(v, (adj(f) @ f).sum(axis=0))
    close(j, dual(f, h))
    close(j, (eta[:, None, None] * (adj(f) @ f)).sum(axis=0))
    # Check equality of generators on a non-diagonal observable as well.
    x = c[0] + adj(c[0])
    close(dual(y, x), dual(f, x))
    lam = b + delta
    positive(lam * v - j)
    positive(j - (1 - delta) * v)
    row = norm(adj(c[:, None]) @ c[None] - c[None] @ adj(c[:, None]))
    k = np.max(row.sum(axis=1))  # lower band edge d=1
    positive(k * h - (c @ adj(c)).sum(axis=0))
    close(reverse, (np.exp(shift * eta[:, None, None]) * (f @ adj(f))).sum(axis=0))
    positive(mass * k * h - reverse)
    s_bound = row_estimates(y, v)

    gamma = 1 + t * (eta if laplace else np.full_like(eta, lam))
    forward = (gamma[:, None, None] * (adj(f) @ f)).sum(axis=0)
    back = (np.exp(gamma[:, None, None] - 1) * (f @ adj(f))).sum(axis=0)
    factor = 1. if laplace else exp(t * lam)
    close(back, factor * reverse)
    if laplace:
        close(forward - t * j, v)
    else:
        positive(forward - t * j - v)
    m = mass * k * factor
    tau = min((r-t) / m, 1 / (2*m*lam))
    v0 = expect(rho, v)
    analytic = np.sum(abs(c)**2 * np.exp(-shift*omega) * rho.diagonal()[None, :])
    close(v0, analytic)
    state, integral = trial(rho, f, v, tau)
    u0 = expect(rho, h)
    close(expect(state-rho, h), expect(integral, j))
    iv = expect(integral, v)
    assert expect(state, v) + TOL >= exp(-s_bound*tau)*v0

    gibbs = (r-t)*u0 + entropy(state) - entropy(rho) - t*expect(state-rho, h)
    tangent = (r-t)*u0 + expect(integral, forward - back - t*j)
    reverse_cost = (r-t)*u0 + iv - m*expect(integral, h)
    reduced = (r-t-m*tau)*u0 + (1-m*lam*tau)*iv
    target = .5*tau*exp(-s_bound*tau)*v0
    chain = (change, gibbs, tangent, reverse_cost, reduced, .5*iv, target)
    assert all(a + TOL >= b for a, b in zip(chain, chain[1:])), chain
    assert (target > 0) == (t < r)
    return (r-t) < 1/(2*lam)


def coherent_counterexample():
    # Two transitions to one output row with gaps b and b-1.
    # For q with a nonzero first harmonic of q^2, b V-J is indefinite.
    e = np.arange(3)
    c = np.zeros((1, 3, 3))
    c[0, 2, :2] = 1
    y, _, _, _, _ = circle(1, 2, e[:, None]-e[None, :], c, 0.)
    v = (adj(y) @ y).sum(axis=0)
    j = dual(y, np.diag(e))
    block = (2*v - j)[:2, :2]
    close(block[0, 0], 0)
    close(block[1, 1], 1)
    close(block[0, 1], v[0, 1] / 2)
    assert np.linalg.det(block).real < -.01
    _, vectors = np.linalg.eigh(block)
    psi = np.append(vectors[:, 0], 0.)
    rho = np.outer(psi, psi.conj())
    assert expect(rho, j) > 2*expect(rho, v) + .01
    positive(3*v - j)


def main():
    coherent_counterexample()
    rng = np.random.default_rng(918703)
    e = np.array([0, 0, 1, 2, 3, 4])
    omega = e[:, None]-e[None, :]
    r, b = 1.35, 3
    cases = 0
    for delta in (1, 2):
        for sites in (1, 2, 3):
            shape = (sites, len(e), len(e))
            c = (rng.normal(size=shape) + 1j*rng.normal(size=shape))
            c *= (omega >= 1) & (omega <= b)
            c /= norm(c)[:, None, None]
            for laplace in (False, True):
                branches = set()
                for t in (.04, .65, r-.01, r):
                    branches.add(pressure(e, c, delta, b, t, r, laplace))
                    cases += 1
                assert branches == {False, True}
    print(f"intensity: {cases} finite pressure chains with both trial times, "
          "Fourier sidebands, coherent input, commutators and Laplace tilt OK")


if __name__ == "__main__":
    main()
