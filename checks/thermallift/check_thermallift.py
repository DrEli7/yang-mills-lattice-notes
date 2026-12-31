"""Finite checks of the thermal Hilbert space estimates and bounded lifts.

Run with python -B checks/thermallift/check_thermallift.py using NumPy.
These checks do not prove a GNS limit, locality, or a graph core theorem.
"""

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


TOL = 3e-11


def close(x, y):
    np.testing.assert_allclose(x, y, atol=TOL, rtol=TOL)


def adj(x):
    return x.conj().T


def op(x):
    return float(np.linalg.norm(x, 2))


def hs(x):
    return float(np.linalg.norm(x, "fro"))


def schatten(x, p):
    singular = np.linalg.svd(x, compute_uv=False)
    return float(np.linalg.norm(singular, ord=p))


def thermal(energies, r):
    weights = np.exp(-r * energies)
    return weights / weights.sum(), weights.sum()


def heat_bound(e, r, s, a, u):
    # All powers of rho act on columns unless explicitly on the left.
    assert 0 < 8*s < r
    rho, z = thermal(e, r)
    p, q, theta = r/(2*s), 2/(1-4*s/r), 8*s/r
    close(1/p + 1/q, .5)
    close((1-theta)/2 + theta/4, 1/q)
    damp = np.exp(-s * (e[:, None] - e[None, :]))
    psi = u * np.sqrt(rho)
    actual = damp * (a @ (damp * psi))

    heat = np.diag(np.exp(-s*e))
    block = heat @ a @ heat
    middle = u * rho**(1/q)
    close(actual, z**(-1/p) * (block @ middle))

    gram = adj(u) @ u
    quarter = np.diag(rho**.25)
    sandwich = quarter @ gram @ quarter
    fourth = schatten(u @ quarter, 4)**4
    close(fourth, np.trace(sandwich @ sandwich))
    moment = hs(gram * np.sqrt(rho))**2
    close(moment, np.trace(np.diag(rho) @ gram @ gram))
    # Exact slack in the fourth-power estimate, including repeated levels.
    delta = np.sqrt(rho[:, None]) - np.sqrt(rho[None, :])
    close(moment - fourth, .5 * np.sum(abs(gram)**2 * delta**2))
    assert fourth <= moment + TOL

    first = z**(-1/p) * schatten(block, p)
    interpolated = hs(psi)**(1-theta) * fourth**(theta/4)
    upper = first * hs(psi)**(1-theta) * moment**(theta/4)
    assert hs(actual) <= first * schatten(middle, q) + TOL
    assert schatten(middle, q) <= interpolated + TOL
    assert hs(actual) <= upper + TOL
    return hs(actual), upper


def reverse_weight(e, r, u):
    rho, _ = thermal(e, r)
    gap = e[:, None] - e[None, :]
    mass = abs(u)**2 * rho[None, :]
    reflected = abs(adj(u))**2 * rho[None, :]
    for w in np.unique(gap[gap > 0]):
        close(mass[gap == -w].sum(), np.exp(-r*w)*reflected[gap == w].sum())
    for d in (.25, .75, 1.):
        assert mass[gap <= -d].sum() <= np.exp(-r*d)*reflected.sum() + TOL


def heat_cases():
    rng = np.random.default_rng(830719)
    e = np.array([0., 0., .25, .5, .5, 1., 1.75])
    eye = np.eye(len(e))

    def sample():
        return (rng.normal(size=eye.shape) + 1j*rng.normal(size=eye.shape))/4

    count = 0
    for r in (1., 3., 8.):
        for a, u in [(eye, eye)] + [(sample(), sample()) for _ in range(5)]:
            reverse_weight(e, r, u)
            for ratio in (1/64, 1/32, 1/12, .124):
                result = heat_bound(e, r, r*ratio, a, u)
                # A constant shift changes both Z and the heat block.
                close(result, heat_bound(e+.5, r, r*ratio, a, u))
                if u is eye:
                    close(result, (1., 1.))
                count += 1
    # The identity saturates the estimate. An extra inverse power of Z fails.
    rho, z = thermal(e, 3.)
    assert z**(-1/6) < .9
    # Replacing U*U with UU* fails for a single upward jump.
    jump = np.outer(eye[-1], eye[0])
    fourth = schatten(jump * rho**.25, 4)**4
    wrong = hs(jump @ adj(jump) * np.sqrt(rho))**2
    close([fourth, wrong], [rho[0], rho[-1]])
    assert fourth > 100*wrong
    return count


def graph_lift():
    # A high-energy direction has growing norm and weak off-block mixing.
    # Compare both bounded columns on a fixed embedded family of inputs.
    f = np.array([[0., 2.+1j], [.4, -.3j]])
    c = .6
    q = np.linalg.inv(np.eye(2) + c*adj(f) @ f)
    psi = np.array([[1., .5], [-.2j, -.8]])
    eta = q @ psi
    embed = np.eye(3, 2)
    assert op(q @ f - f @ q) > .5
    prev = np.inf
    for m in (8., 32., 128., 512.):
        g = embed @ f @ adj(embed)
        g[2, 2] = m
        g[2, :2] = np.array([1j, 1.]) / m**2
        g[:2, 2] = np.array([1., -1j]) / m**2
        a = c * adj(g) @ g
        den = np.eye(3) + a
        inv = np.linalg.inv(den)
        t = g @ inv
        close(adj(t), inv @ adj(g))
        assert op(t) <= .5 / np.sqrt(c) + TOL
        residual = embed @ psi - den @ embed @ eta
        uerr = inv @ embed @ psi - embed @ eta
        terr = t @ embed @ psi - g @ embed @ eta
        close(uerr, inv @ residual)
        close(terr, t @ residual)
        assert hs(uerr) <= hs(residual) + TOL
        assert hs(terr) <= op(t) * hs(residual) + TOL
        assert hs(residual) < prev / 2
        prev = hs(residual)
        assert hs(t @ embed @ psi - embed @ f @ eta) <= (
            op(t)*prev + hs((g @ embed - embed @ f) @ eta) + TOL
        )


def clip(p):
    # g(s) = min(1,s^(-1/2)) with g(0) = 1.
    ev, basis = np.linalg.eigh(adj(p) @ p)
    g = (basis / np.sqrt(np.maximum(1., ev))) @ adj(basis)
    return p @ g


def clipping():
    rng = np.random.default_rng(195312)

    def unitary():
        x = rng.normal(size=(5, 5)) + 1j*rng.normal(size=(5, 5))
        return np.linalg.qr(x)[0]

    for eps in (0., -.02, .02):
        left, right = unitary(), unitary()
        sv = np.array([0., .3, 1+eps, 1., 3.])
        p = (left * sv) @ adj(right)
        out = clip(p)
        close(out, (left * np.minimum(1., sv)) @ adj(right))
        close(clip(adj(p)), adj(out))
        close(clip(out), out)
        assert op(out) <= 1 + TOL
    # Left multiplication by the same function of P*P misses the large output.
    p = np.array([[0., 3.], [0., 0.]])
    close(op(clip(p)), 1.)
    close(op(np.diag([1., 1/3]) @ p), 3.)


if __name__ == "__main__":
    count = heat_cases()
    graph_lift()
    clipping()
    print(f"Thermal lift: {count} paired heat bounds, reverse weights, "
          "4 embedded graph comparisons, clipping and order witnesses passed.")
