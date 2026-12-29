"""Finite checks for the weighted temporal fit and its spatial Jacobian."""

from itertools import product

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def same(x, y):
    np.testing.assert_allclose(x, y, atol=3e-11, rtol=2e-11)


def op(a):
    return np.linalg.norm(a, 2)


def logdet(a):
    sign, value = np.linalg.slogdet(a)
    assert sign > 0 and np.isfinite(value)
    return value


def inverse_root(g):
    values, basis = np.linalg.eigh(g)
    assert min(values) > 0
    return (basis/np.sqrt(values)) @ basis.T


def temporal(m):
    t = np.eye(m) - np.eye(m, k=-1)
    a = np.ones(m)
    a[-1] = 0.5
    i = np.arange(1, m+1)
    theta = (i-0.5)*np.pi/m
    s = 2-2*np.cos(theta)
    u = np.sqrt(2*a[:, None]/m)*np.sin(np.outer(i, theta))
    same(u.T @ u, np.eye(m))
    same((u*s) @ u.T, t.T @ t/np.sqrt(np.outer(a, a)))
    same(np.diag(np.linalg.inv(t.T @ t)), i)
    same(a @ i, m*m/2)
    return t, a, s, u


def check_fit(rng, m, rows, cols, rank, k):
    t, a, s, u = temporal(m)
    d = rng.normal(size=(rows, rank)) @ rng.normal(size=(rank, cols))/rank
    assert np.linalg.matrix_rank(d) == rank < cols
    b = 1 + 2*rng.random(cols)
    mass = np.diag(k*b/m)
    laplace = d.T @ d
    h = laplace + mass @ mass
    assert op(laplace @ h - h @ laplace) > 1e-7

    root_p = np.diag(np.sqrt(a))
    spatial = np.kron(root_p, d)
    fit0 = np.vstack((np.kron(t, np.eye(cols)), spatial))
    fit = np.vstack((fit0, np.kron(root_p, mass)))
    g = fit.T @ fit
    identity = np.eye(cols)
    full = logdet(g)
    bare = logdet(fit0.T @ fit0)
    same(full, sum(logdet(identity+h/sj) for sj in s))
    same(bare, sum(logdet(identity+laplace/sj) for sj in s))
    assert full > bare

    # Differentiate the temporal determinant to sum the scalar resolvents.
    eigen = np.linalg.eigvalsh(h)
    resolvent_sum = (np.sqrt(eigen)/(s[:, None]+eigen)).sum(axis=0)
    omega = 2*np.arcsinh(np.sqrt(eigen)/2)
    same(resolvent_sum, m*np.tanh(m*omega)/np.sqrt(4+eigen))
    assert max(resolvent_sum) <= m/2
    assert op(inverse_root(h) @ d.T) <= 1

    left = np.linalg.solve(g, spatial.T)
    blocks = np.stack([np.linalg.solve(h+sj*identity, d.T) for sj in s])
    nonlinear = np.zeros((rows*m, cols*m))
    block_trace = 0
    weighted_hs = 0
    for i, ai in enumerate(a):
        src = slice(i*cols, (i+1)*cols)
        dst = slice(i*rows, (i+1)*rows)
        raw = np.sum(u[i, :, None, None]**2*blocks, axis=0)
        diagonal = raw/np.sqrt(ai)
        same(left[src, dst], diagonal)
        assert op(diagonal) <= np.sqrt(ai)
        if i == m-1:
            # Omitting the endpoint weight changes precisely this block.
            assert op(left[src, dst]-raw) > 0.25*op(diagonal)
        direction = rng.normal(size=(rows, cols))
        n_i = (direction/op(direction))*(np.sqrt(ai)*b/m)
        nonlinear[dst, src] = n_i
        block_trace += np.trace(diagonal @ n_i)
        weighted_hs += (i+1)*np.sum(n_i*n_i)

    r = inverse_root(g)
    e = r @ spatial.T @ nonlinear @ r
    assert op(e-e.T) > 1e-6
    assert op(r @ spatial.T) <= 1
    assert op(nonlinear @ r) <= 1/k + 1e-12
    assert op(e) <= 1/k < 0.5
    same(np.trace(e), block_trace)
    assert abs(block_trace) <= (a.sum()/m)*b.sum()
    hs = np.sum(e*e)
    projected = np.sum((nonlinear @ r)**2)
    assert hs <= projected <= weighted_hs <= (b @ b)/2
    value = logdet(np.eye(m*cols)+e)
    same(value, logdet(np.eye(m*cols)+left @ nonlinear))
    same(value, logdet(g+spatial.T @ nonlinear)-full)
    remainder = abs(value-block_trace)
    assert remainder <= hs
    return op(e), remainder/hs


def large_derivative():
    """The quadratic remainder bound can fail outside the small-norm regime."""
    m = 3
    t, a, _, _ = temporal(m)
    root_p = np.diag(np.sqrt(a))
    spatial = np.kron(root_p, [[0.1, 0.]])
    fit = np.vstack((np.kron(t, np.eye(2)), spatial, np.kron(root_p, 0.04*np.eye(2))))
    r = inverse_root(fit.T @ fit)
    unscaled = r @ spatial.T @ spatial @ r
    nonlinear = -0.98*spatial/op(unscaled)
    e = r @ spatial.T @ nonlinear @ r
    same(op(e), 0.98)
    assert abs(logdet(np.eye(2*m)+e)-np.trace(e)) > 2*np.sum(e*e)


if __name__ == "__main__":
    rng = np.random.default_rng(57241)
    shapes = ((2, 4, 2), (5, 3, 2), (4, 6, 1))
    results = [check_fit(rng, m, *shape, k)
               for m, shape, k in product((2, 3, 5, 11), shapes, (3, 6))]
    large_derivative()
    norms, ratios = zip(*results)
    print(f"{len(results)} noncommuting fits, max operator norm {max(norms):.6g}, "
          f"max log remainder / squared HS norm {max(ratios):.6g}.")
    print("Missing endpoint weight and oversized derivative shortcuts rejected.")
