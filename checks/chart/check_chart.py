"""Finite identities for the rooted Wilson chart and the translated time join."""

from itertools import combinations, product
from math import ceil, exp, isclose, log, pi, sqrt

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O so the finite checks are active.")

RNG = np.random.default_rng(20261231)


def quotient(n, L, shift):
    """Successors and the four period coefficients on each lifted edge."""
    r = np.array(shift, dtype=int)
    points = list(product(range(n), *[range(L)] * 3))
    ids = {v: i for i, v in enumerate(points)}
    N = len(points)
    nxt = np.zeros((4, N), dtype=int)
    periods = np.zeros((4, N, 4), dtype=int)
    for x, v in enumerate(points):
        for i in range(4):
            w = np.array(v)
            w[i] += 1
            a, t = divmod(w[0], n)
            b, y = np.divmod(w[1:] + a * r, L)
            nxt[i, x] = ids[(t, *y)]
            periods[i, x] = (a, *b)
    inv = np.argsort(nxt, axis=1)
    for i, j in combinations(range(4), 2):
        assert np.array_equal(nxt[i, nxt[j]], nxt[j, nxt[i]])
        assert np.array_equal(periods[i] + periods[j, nxt[i]],
                              periods[j] + periods[i, nxt[j]])
    for i in range(4):
        x = np.arange(N)
        counts = np.zeros((N, 4), dtype=int)
        path = [i] * (n if i == 0 else L)
        if i == 0:
            for j, length in enumerate(r, 1):
                path.extend([j if length < 0 else ~j] * abs(length))
        for step in path:
            if step >= 0:
                counts += periods[step, x]
                x = nxt[step, x]
            else:
                x = inv[~step, x]
                counts -= periods[~step, x]
        assert np.array_equal(x, np.arange(N))
        assert np.all(counts == np.eye(4, dtype=int)[i])
    if np.any(r):
        # Omitting the spatial periods at the tilted join breaks flatness.
        naive = periods.copy()
        naive[0, :, 1:] = 0
        assert any(np.any(naive[0] + naive[j, nxt[0]] !=
                          naive[j] + naive[0, nxt[j]]) for j in range(1, 4))
    return nxt


def geometry(n, L, shift):
    nxt = quotient(n, L, shift)
    N = n * L**3
    eye = np.eye(N)
    grad = np.vstack([eye[p] - eye for p in nxt])
    lap = grad.T @ grad
    modes = 2 * pi * np.array(list(product(range(L), repeat=3))) / L
    squares = 4 * np.sum(np.sin(modes / 2)**2, axis=1)
    angles = (2 * pi * np.arange(n)[:, None] + modes @ shift) / n
    eig = (squares + 4 * np.sin(angles / 2)**2).ravel()
    assert np.allclose(np.linalg.eigvalsh(lap), np.sort(eig), atol=1e-11)
    green = np.linalg.inv(lap + 1 / N) - 1 / N
    diag = (1 / eig[1:]).sum() / N
    assert np.allclose(green.diagonal(), diag, atol=1e-11)
    bound = (1 / squares[1:]).mean() * (L**3 - 1) / L**3
    bound += (n**2 - 1) / (12 * N)
    assert diag <= bound + 1e-11
    rooted = (green - green[0]) @ grad.T
    assert np.max(np.sum(rooted**2, axis=1)) <= 4 * diag + 1e-11
    assert np.allclose(rooted @ grad, eye - eye[0], atol=1e-11)
    sign, cofactor = np.linalg.slogdet(lap[1:, 1:])
    assert sign == 1
    omega = 2 * np.arcsinh(np.sqrt(squares[1:]) / 2)
    factors = 1 - np.exp(-n * omega + 1j * (modes[1:] @ shift))
    ld = 2 * log(n) + n * omega.sum() + 2 * np.log(np.abs(factors)).sum()
    assert abs(cofactor + log(N) - ld) < 1e-9
    return nxt, grad, rooted


def adjoint(x):
    """Lie bracket in the unit imaginary quaternion basis."""
    a, b, c = 2 * x
    return np.array([[0., -c, b], [c, 0., -a], [-b, a, 0.]])


def rotation_and_derivative(x):
    """exp(ad x) and the right trivialization of the exponential differential."""
    A = adjoint(x)
    t = 2 * np.linalg.norm(x)
    if t == 0:
        return np.eye(3), np.eye(3)
    a = np.sin(t) / t
    b = 2 * (np.sin(t/2) / t)**2
    c = (1 - a) / (t*t)
    return np.eye(3) + a*A + b*(A@A), np.eye(3) + b*A + c*(A@A)


def qexp(x):
    r = np.linalg.norm(x)
    return np.r_[np.cos(r), np.sinc(r / pi) * x]


def qmul(*args):
    q = np.array([1., 0., 0., 0.])
    for p in args:
        q = np.r_[q[0]*p[0] - q[1:] @ p[1:],
                  q[0]*p[1:] + p[0]*q[1:] + np.cross(q[1:], p[1:])]
    return q


def jacobian():
    nxt, grad, rooted = geometry(3, 3, (1, -1, 0))
    N = len(rooted)
    X = np.zeros((4*N, 3))
    for i, j in combinations(range(4), 2):
        # A sum of small face boundaries has no gradient part.
        x = RNG.integers(N)
        u = RNG.normal(size=3)
        X[[i*N+x, j*N+nxt[i, x]]] += u
        X[[j*N+x, i*N+nxt[j, x]]] -= u
    assert np.max(np.abs(grad.T @ X)) < 1e-12
    active = np.flatnonzero(np.linalg.norm(X, axis=1))
    projection = np.eye(4*N)[active] - grad[active] @ rooted
    assert np.max(np.abs(projection @ grad)) < 1e-11
    for scale in (0.001, 0.002):
        blocks, linear = [], []
        for i, e in enumerate(active):
            x = X[e] * scale
            ad_group, derivative = rotation_and_derivative(x)
            # A_0(v,u)=-grad(v)+u gives v=-rooted(w).
            v = -rooted[nxt[e // N, e % N]]
            u = projection[i]
            blocks.append(np.kron(v, np.eye(3) - ad_group)
                          + np.kron(u, derivative - np.eye(3)))
            linear.append(np.kron(-v + u/2, adjoint(x)))
            left, right, dx = RNG.normal(size=(3, 3))
            h = 1e-6

            def vary(t):
                return qmul(qexp(t * left), qexp(x+t*dx), qexp(-t*right), qexp(-x))[1:]

            assert np.allclose((vary(h) - vary(-h)) / (2*h),
                               left - ad_group @ right + derivative @ dx,
                               atol=2e-9, rtol=1e-8)
        rows = np.vstack(blocks)
        columns = (active[:, None] * 3 + np.arange(3)).ravel()
        E = rows[:, columns]
        assert abs(np.trace(np.vstack(linear)[:, columns])) < 1e-13
        hs2 = np.sum(rows**2)
        assert hs2 < 0.25
        assert abs(np.trace(E)) < 10 * np.sum((scale*X)**2)
        sign, ld = np.linalg.slogdet(np.eye(len(E)) + E)
        assert sign == 1 and abs(ld - np.trace(E)) <= 2 * hs2


def face_cost(y, b):
    u, v = y
    q = qmul(qexp(u + b[0]), qexp(v + b[1]),
             qexp(-u - b[2]), qexp(-v - b[3]))
    q[0] -= 1
    return (q @ q) / 2


def sign_average():
    failures = 0
    for _ in range(8):
        y = RNG.normal(size=(2, 3))
        b = RNG.normal(size=(4, 3))
        bracket = adjoint(y[0]) @ y[1]
        curl = b[0] + b[1] - b[2] - b[3]
        residuals, mixed = [], []
        for scale in (0.01, 0.005, 0.0025):
            Y, B = scale*y, scale*b
            pure = face_cost(Y, 0*b)
            assert pure <= 0.5 * scale**4 * (bracket @ bracket) + 1e-16
            quad = 0.5 * scale**2 * (curl @ curl)
            both = sum(face_cost(i*Y, j*B)
                       for i, j in product((-1, 1), repeat=2))/4
            residuals.append((both - pure - quad) / scale**4)
            one = (face_cost(Y, B) + face_cost(Y, -B)) / 2
            mixed.append((one - pure - quad) / scale**3)
        # The even part is fourth order. With only b symmetrized a cubic can remain.
        assert abs(residuals[-1] - residuals[-2]) < 0.004 * (1 + abs(residuals[-1]))
        if abs(mixed[-1]) > 0.1:
            failures += 1
    assert failures > 0


def tilt():
    x = RNG.normal(size=(14, 5))
    beta = 0.8
    a = RNG.uniform(0.2, 1, size=len(x))
    dist2 = np.sum((x[:, None]-x[None])**2, axis=2)
    B = np.outer(a, a) * np.exp(-beta * dist2 / 2)
    eigen, states = np.linalg.eigh(B)
    lam, psi = eigen[-1], states[:, -1]
    assert eigen[0] > 0
    assert np.all(psi * psi[0] > 0)
    for _ in range(6):
        p = 0.3 * RNG.normal(size=x.shape[1])
        h = x @ p
        Bp = B * np.exp(h[None] - h[:, None])
        sigma = np.linalg.svd(Bp, compute_uv=False)
        cost = exp((p @ p) / (2*beta))
        for q in (1, 2, 3, 7, np.inf):
            assert np.linalg.norm(sigma, q) <= cost * np.linalg.norm(eigen, q) + 1e-11
        for n in (1, 4, 11):
            paths = np.linalg.matrix_power(Bp/lam, n)
            mgf = psi @ paths @ psi
            assert abs(mgf - (psi*np.exp(-h)) @ np.linalg.matrix_power(B/lam, n)
                       @ (psi*np.exp(h))) < 1e-11
            assert 1 - 1e-11 <= mgf <= cost**n + 1e-11
            assert np.linalg.svd(paths, compute_uv=False).sum() <= (
                cost**n * np.sum((eigen / lam)**n) + 1e-10)


def endpoints():
    """Parallel winding cycles in one direction of a translated SU(2) layer."""
    L, delta = 4, 0.2
    unit = np.array([1., 0., 0., 0.])
    star = np.array([1., -1., -1., -1.])
    rng = np.random.default_rng(410720)
    X = 0.01 * rng.normal(size=(L, L, L, 3))
    # Only links in the chosen direction enter this lower bound.
    x = np.apply_along_axis(qexp, -1, X)
    x[-1] *= -1
    hol = np.array([qmul(*x[:, j, k]) for j, k in product(range(L), repeat=2)])
    first = np.sum((hol + unit)**2) / L**2
    assert first <= np.sum(X**2) / L < delta**2
    h = np.apply_along_axis(qexp, -1, rng.normal(size=X.shape))
    y = np.roll(x, (1, 2, -1), axis=(0, 1, 2))
    y[-1] *= -1
    for i, j, k in product(range(L), repeat=3):
        y[i, j, k] = qmul(h[i, j, k], y[i, j, k], h[(i+1) % L, j, k] * star)
    end = np.array([qmul(*y[:, j, k]) for j, k in product(range(L), repeat=2)])
    assert isclose(np.sum((end - unit)**2) / L**2, first, abs_tol=1e-13)
    gap = np.sum((hol - end)**2)
    assert 4*delta**2 * L**2 <= gap <= L * np.sum((x-y)**2)

    # Outside the event a nontrivial seam can preserve the entire gauge orbit.
    a = np.array([pi/(2*L), 0., 0.])
    u, j = qexp(a), np.array([0., 0., 1., 0.])
    poly = qexp(L*a)
    assert min(np.linalg.norm(poly-sign*unit) for sign in (-1, 1)) > delta
    gauge = [qmul(qexp(-i*a), j, qexp(i*a)) for i in range(L)]
    for i in range(L):
        shifted = -u if i == L-1 else u
        assert np.linalg.norm(qmul(gauge[i], shifted, gauge[(i+1) % L]*star) - u) < 1e-13


def characters():
    """A finite translation and seam action with a two-dimensional radial variable."""
    L = 3
    labels = np.array(list(product(range(L), range(L), range(L),
                                   range(2), range(2), range(2))))
    size = len(labels)
    mod = np.array([L]*3 + [2]*3)
    diff = (labels[None] - labels[:, None]) % mod
    kernel = np.exp(-0.7 * np.sum(diff[:, :, :3] != 0, axis=2)
                    - 3 * np.sum(diff[:, :, 3:], axis=2))
    assert np.linalg.eigvalsh(kernel)[0] > 0
    radial = np.array([[2., 1.], [1., 1.]])
    K = np.kron(kernel, radial)
    K /= np.linalg.eigvalsh(K)[-1]
    Kn = np.linalg.matrix_power(K, 5)
    ids = {tuple(x): i for i, x in enumerate(labels)}
    at_zero = np.arange(size) * 2
    inserted = []
    for r in labels:
        perm = np.array([ids[tuple(x)] for x in (labels + r) % mod])
        inserted.append(Kn[at_zero, 2*perm].sum())
    inserted = np.array(inserted)
    assert np.all(inserted >= 0)
    trivial = np.sum(labels[:, 3:], axis=1) == 0
    bound = (inserted[trivial].sum() - inserted[~trivial].sum())/size
    assert bound > 0
    for chi in product(range(2), repeat=3):
        phases = (-1)**(labels[:, 3:] @ chi)
        basis = np.kron(phases[:, None]/sqrt(size), np.eye(2))
        restricted = basis.T @ Kn @ basis
        val = phases @ inserted/size
        assert abs(restricted[0, 0] - val) < 1e-11
        assert np.trace(restricted) >= val - 1e-12 >= bound - 2e-12

    for L, n in ((3, 3), (4, 3), (5, 6)):
        shifts = np.array(list(product(range(L), repeat=3)))
        modes = (2*pi/L) * shifts[1:]
        omega = 2*np.arcsinh(np.sqrt(np.sum(np.sin(modes/2)**2, axis=1)))
        z = np.prod((1 - np.exp(-n*omega + 1j*(shifts @ modes.T)))**-6, axis=1)
        assert np.max(np.abs(z.imag)) < 1e-10
        assert np.min(z.real) > 0
        assert z.real.mean() >= max(1., z.real[0]/L**3) - 1e-12


def scales():
    for n, L in product((3, 41, 1234, 10**7), (3, 17, 10**3)):
        V, N = L**3, n*L**3
        g = 1 + n/V
        assert N*g / (n + 3*L)**2 >= 1/16
        for W in (1e2, 1e7, 1e16):
            beta = W * N * g**2
            r = beta * L / n
            assert isclose(r / (N*beta**(-1/3)),
                           W**(4/3)*(V/n)**(2/3)*g**(8/3), rel_tol=1e-12)
            assert W**(4/3) <= r / (N*beta**(-1/3))
            assert isclose(beta * (L/n)**3, W * (1 + V/n)**2)
            assert isclose(sqrt(N) / n**2, (L/n)**1.5)
            assert log(beta) <= 6.5*log(r/V)
            u = log(W)
            radius = 1 / (sqrt(N*g) * u)
            assert isclose(radius * (beta*N)**0.25, W**0.25/u)
            assert isclose(beta * radius**2 * u * N*g/beta, 1/u)
    for L in (3, 5, 32, 97, 1001):
        V = L**3
        n = ceil(L**2 * log(L))
        beta = 8 * L**15 * log(L)**3
        W = beta / (n*V * (1 + n/V)**2)
        assert 2*L <= n and beta >= (n*V)**3
        assert 0.5 < log(W)/log(beta) < 1
        assert 2 <= L**2 * log(n)/n <= 3
        for p in (12, 15, 18, 24, 42):
            # beta^(1/3)/V is an integer and n is exactly one quarter of it.
            beta = 8**3 * L**p
            n = 2 * L**(p//3 - 3)
            assert 2*L <= n and beta == (4*n*V)**3
            # Compare W to the minimum by integer cross multiplication.
            scale = min((4*n*V)**2, V**4)
            denom = n*(V+n)**2
            assert scale * denom < beta * V < 64 * scale * denom
            assert beta * L**3 == 64 * L**12 * n**3


if __name__ == "__main__":
    for args in [(3, 3, (0, 0, 0)), (5, 3, (1, 0, -1)), (3, 4, (2, 1, -1))]:
        geometry(*args)
    jacobian()
    sign_average()
    tilt()
    endpoints()
    characters()
    scales()
    print("Four periodic or tilted geometries, central paths and rooted derivatives checked.")
    print("Face signs, Gaussian tilts, seam endpoints and a fixed gauge orbit checked.")
    print("Eight characters, momentum averages and scale factors checked.")
