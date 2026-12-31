"""Finite Gaussian bridge, translated kernel and spatial holonomy checks.

Run with python -B checks/jointflux/check_jointflux.py using NumPy and SciPy.
The examples do not certify uniform estimates or the continuum limit.
"""

from itertools import combinations, product
from math import pi, sqrt

import numpy as np
from numpy.linalg import eigvalsh, norm, solve, svd
from scipy.linalg import block_diag, expm


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def close(x, y, tol=2e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def adj(x):
    return x.conj().swapaxes(-1, -2)


def logdet(x):
    sign, value = np.linalg.slogdet(x)
    assert sign > 0
    return value


def bridge(rng, q, mu, free):
    # The two rows at the ends of the forward difference act on the
    # same interior vertex when q=2. Both endpoints contribute.
    d = 4
    eye = np.eye(d)
    diff = np.kron(np.diff(np.eye(q + 1), axis=0), eye)
    a, b = rng.normal(size=(2, d))
    interior = diff[:, d:-d]
    boundary = diff[:, :d] @ a + diff[:, -d:] @ b
    mats = rng.normal(size=(q - 1, 3, d)) * (0 if free else .55)
    mass = adj(mats) @ mats + mu**2 * eye
    precision = interior.T @ interior + block_diag(*mass)
    assert eigvalsh(precision).min() > mu**2
    cov = np.linalg.inv(precision)
    mean = -solve(precision, interior.T @ boundary).reshape(q - 1, d)
    path = np.vstack((a, mean, b))
    close(np.diff(path, n=2, axis=0), (mass @ mean[..., None])[..., 0])
    assert max(norm(mean, axis=1)) <= max(norm(a), norm(b)) + 1e-12

    omega = 2 * np.arcsinh(mu / 2)
    for j in range(1, q):
        cap = (np.sinh((q-j)*omega)*norm(a) + np.sinh(j*omega)*norm(b))
        assert norm(mean[j-1]) <= cap / np.sinh(q*omega) + 1e-11
        section = slice((j-1)*d, j*d)
        block = cov[section, section]
        var = (np.sinh(j*omega)*np.sinh((q-j)*omega)
               / (np.sinh(omega)*np.sinh(q*omega)))
        assert eigvalsh(block).max() <= var + 1e-11
        assert var <= 1 / (mu * sqrt(4 + mu**2)) + 1e-11
        if free:
            close(block, var * eye)
            exact = (np.sinh((q-j)*omega)*a + np.sinh(j*omega)*b)
            close(mean[j-1], exact / np.sinh(q*omega))

    prev = np.zeros_like(eye)
    pivots = bulk = correction = 0.
    largest_commutator = 0.
    previous_inv = None
    interfaces = variation = 0.
    rho = np.exp(-omega)
    for h in mass:
        val, u = np.linalg.eigh(h)
        gamma = np.arccosh(1 + val / 2)
        e = (u * np.exp(gamma)) @ u.T
        inv = (u * np.exp(-gamma)) @ u.T
        close(e + inv, 2*eye + h)
        r = e + inv - prev
        assert eigvalsh(r).min() > 1
        now = solve(r, eye)
        assert eigvalsh(now).max() <= rho + 1e-12
        left, right = logdet(eye - now @ inv), logdet(eye - inv @ prev)
        close(logdet(r) + left, logdet(e) + right)
        largest_commutator = max(largest_commutator, norm(inv @ prev - prev @ inv))
        if previous_inv is not None:
            jump = right - logdet(eye - previous_inv @ prev)
            bound = norm(inv - previous_inv, ord="nuc") * rho / (1 - rho**2)
            assert abs(jump) <= bound + 1e-11
            interfaces += jump
            variation += bound
        pivots += logdet(r)
        bulk += 2 * np.arcsinh(np.sqrt(val) / 2).sum()
        correction += right - left
        prev, previous_inv = now, inv
    close(logdet(precision), pivots)
    close(pivots, bulk + correction)
    close(correction, interfaces - logdet(eye - previous_inv @ prev))
    assert 0 <= correction <= variation - d*np.log1p(-rho**2) + 1e-11
    if not free and q >= 3:
        assert largest_commutator > 1e-5
    if free:
        close(pivots, d * np.log(np.sinh(q*omega) / np.sinh(omega)))
        assert correction > 1e-4


def translated_kernel(rng, m, d, rank):
    matrix = rng.normal(size=(m, rank)) @ rng.normal(size=(rank, d))
    f, b = rng.normal(size=m), rng.normal(size=d)
    eye = np.eye(d)
    gram = matrix.T @ matrix
    midpoint = np.linalg.lstsq(matrix, -f, rcond=None)[0]
    delta = solve(eye + gram/4, b)
    x, y = midpoint + delta/2, midpoint - delta/2

    def action(u, v):
        return (norm(u-v-b)**2 / 2
                + (norm(f + matrix @ u)**2 + norm(f + matrix @ v)**2) / 4)

    cost = action(x, y)
    # Independent joint least-squares minimization including flat directions.
    design = np.vstack((np.hstack((eye, -eye)), block_diag(matrix, matrix)/sqrt(2)))
    target = np.r_[b, -f/sqrt(2), -f/sqrt(2)]
    fit = np.linalg.lstsq(design, target, rcond=None)[0]
    close(cost, norm(design @ fit - target)**2 / 2)
    assert 0 <= cost <= action(midpoint, midpoint) + 1e-12
    if rank > 0:
        assert cost > 1e-6 and action(midpoint, midpoint) > cost + 1e-6
    _, singular, basis = svd(matrix, full_matrices=False)
    width = (basis.T * (singular*np.sqrt(1 + singular**2/4))) @ basis
    close(width @ width, gram @ (eye + gram/4))
    omega = np.arcsinh(singular/2).sum()
    p = eye + gram/2 + width
    close(logdet(p)/2, omega)
    for _ in range(3):
        u, v = rng.normal(size=(2, d))
        close(action(x+u, y+v) - cost, norm(u-v)**2 / 2
              + (norm(matrix @ u)**2 + norm(matrix @ v)**2) / 4)
        # Integrate in the original coordinates against the shifted Gaussian.
        # For rank < d the test function is constant on the null directions.
        for drift, out, src in ((b, x, y), (-b, y, x)):
            linear = u - drift - matrix.T @ f/2 + width @ src
            constant = (-norm(u-drift)**2/2 - norm(f+matrix @ u)**2/4
                        - norm(f)**2/4 - src @ width @ src/2)
            value = constant + linear @ solve(p, linear)/2 - logdet(p)/2
            close(value, -cost - omega - (u-out) @ width @ (u-out)/2)


def su(n):
    """Real orthonormal skew-Hermitian basis for the Frobenius metric.

    Dividing all squared lengths by n leaves the curl singular values unchanged
    and multiplies both squared gradient norms in the comparison by n.
    """
    basis = []
    for i, j in combinations(range(n), 2):
        e = np.zeros((n, n))
        e[i, j] = 1 / sqrt(2)
        basis.extend((e - e.T, 1j * (e + e.T)))
    for k in range(1, n):
        z = np.zeros(n)
        z[:k], z[k] = 1, -k
        basis.append(1j * np.diag(z / norm(z)))
    return np.array(basis)


def coords(a, basis):
    return np.einsum("...ij,kij->...k", a, basis.conj()).real


def log_near_one(face, tangent=None):
    """Logarithm and its Frechet differential by the same convergent series."""
    z = face - np.eye(face.shape[-1])
    assert norm(z, axis=(-2, -1)).max() < .04
    if tangent is None:
        tangent = np.zeros_like(z)
    power, dpower = z, tangent
    value, deriv = z, tangent
    for k in range(2, 14):
        power, dpower = power @ z, dpower @ z + power @ tangent
        value = value + (-1)**(k-1) * power / k
        deriv = deriv + (-1)**(k-1) * dpower / k
    return value, deriv


def forward(u, axis, shift=1):
    return np.roll(u, -shift, axis=axis)


PAIRS = tuple(combinations(range(3), 2))


def log_faces(links, basis):
    data = []
    for i, j in PAIRS:
        a, b = links[i], links[j]
        face = a @ forward(b, i) @ adj(forward(a, j)) @ adj(b)
        data.append(coords(log_near_one(face)[0], basis))
    return np.stack(data, axis=-2)


def symbol(steps, basis, phases):
    """Fourier blocks of the derivative for left link variations exp(Y)U."""
    d = len(basis)
    result = np.zeros((len(phases), 3, d, 3, d), complex)
    for r, (i, j) in enumerate(PAIRS):
        a, b = steps[i], steps[j]
        prefix = a @ b @ adj(a)
        face = prefix @ adj(b)

        def block(tangent):
            return coords(log_near_one(face, tangent)[1], basis).T

        result[:, r, :, i, :] = (block(basis @ face)
                                 - phases[:, j, None, None]*block(prefix @ basis @ adj(b)))
        result[:, r, :, j, :] = (phases[:, i, None, None]*block(a @ basis @ b @ adj(a) @ adj(b))
                                 - block(face @ basis))
    return result.reshape(len(phases), 3*d, 3*d)


def transports(links):
    windings = []
    for i, u in enumerate(links):
        prefix = np.broadcast_to(np.eye(u.shape[-1]), u.shape)
        for j in range(u.shape[0]):
            prefix = prefix @ forward(u, i, j)
        windings.append(prefix)
    return windings


def check_gradient(rng, links, basis, sharp):
    side = links.shape[1]
    a, b, c = transports(links)
    # f = Re tr(H1 H2 H3). Pull each left gradient through the prefix
    # and scatter it back to the corresponding link of the winding.
    gradients = []
    for cyclic in (a @ b @ c, b @ c @ a, c @ a @ b):
        coefficients = np.einsum("kij,...ji->...k", basis, cyclic).real
        gradients.append(np.einsum("...k,kij->...ij", coefficients, basis))
    spatial = np.zeros_like(links)
    for i, u in enumerate(links):
        prefix = np.broadcast_to(np.eye(u.shape[-1]), u.shape)
        for j in range(side):
            pull = adj(prefix) @ gradients[i] @ prefix
            spatial[i] += forward(pull, i, -j) / side**3
            prefix = prefix @ forward(u, i, j)
    cap = sum(norm(g, axis=(-2, -1))**2 for g in gradients).max() / side
    assert 0 < norm(spatial)**2 <= cap + 1e-12
    if sharp:
        close(norm(spatial)**2, cap)
    else:
        assert norm(spatial)**2 < cap - 1e-9

    variation = np.einsum("...k,kij->...ij",
                          rng.normal(size=links.shape[:-2] + (len(basis),)), basis)

    def observable(t):
        x, y, z = transports(expm(t*variation) @ links)
        return np.trace(x @ y @ z, axis1=-2, axis2=-1).real.mean()

    h = 2e-6
    close((observable(h) - observable(-h))/(2*h), np.vdot(spatial, variation).real, 3e-8)
    # Differentiate the whole product twice along the link geodesics.
    val = np.broadcast_to(np.eye(a.shape[-1]), a.shape)
    first = second = np.zeros_like(a)
    for i in range(3):
        for j in range(side):
            u, v = forward(links[i], i, j), forward(variation[i], i, j)
            second = (second + 2*first @ v + val @ v @ v) @ u
            first = (first + val @ v) @ u
            val = val @ u
    close(val, a @ b @ c)
    hess = np.trace(second, axis1=-2, axis2=-1).real.mean()
    assert abs(hess) <= 3 * norm(variation)**2 / side + 1e-10
    h = 1e-4
    close((observable(h) + observable(-h) - 2*observable(0))/h**2, hess, 5e-7)


def slice_check(rng, seam, basis):
    """SU(3) with a degenerate 2+1 block, including orbit directions."""
    d = len(basis)
    shifts = np.array([coords(adj(p) @ basis @ p, basis).T - np.eye(d) for p in seam])
    orbit = np.vstack(shifts)
    # The four noncentral directions at the triple generate four orbit vectors.
    _, singular, vt = svd(orbit, full_matrices=False)
    assert np.count_nonzero(singular > 1e-9) == 4
    transverse = block_diag(*([vt[:4].T] * 3))
    linear = np.zeros((3, d, 3, d))
    for k, (i, j) in enumerate(PAIRS):
        linear[k, :, i], linear[k, :, j] = shifts[j], -shifts[i]
    linear = linear.reshape(3*d, 3*d)
    close(linear @ orbit, 0)
    # Restricted to the complement of the centralizer, the kernel has
    # precisely the dimension of the simultaneous conjugation orbit.
    assert np.linalg.matrix_rank(linear @ transverse, tol=1e-9) == 8
    z = transverse @ rng.normal(size=12)
    tangent = np.einsum("jk,kab->jab", z.reshape(3, d), basis)

    def defect(t):
        h = seam @ expm(t*tangent)
        return np.concatenate([coords(adj(seam[i] @ seam[j]) @ (
            h[i] @ h[j] - h[j] @ h[i]), basis) for i, j in PAIRS])

    step = 1e-6
    close((defect(step) - defect(-step))/(2*step), linear @ z, 1e-8)


def compare_curls(blocks, reference, rotations):
    """Averaging kills the transverse first variation, including at degeneracy."""
    averaged = sum(r @ blocks @ r.T for r in rotations) / len(rotations)
    left, singular, right = svd(reference)
    baseline = np.arcsinh(singular/2).sum()
    coeff = (singular > 1e-9) / np.sqrt(4 + singular**2)
    grad = (left * coeff[:, None, :]) @ right
    slope = np.vdot(grad, averaged - reference).real
    close(slope, np.vdot(grad, blocks - reference).real)
    # asinh(s/2) + s^2/(12 sqrt(3)) is convex and increasing for s >= 0.
    # Zero singular values can lift linearly, so the test is one-sided.
    energy = np.arcsinh(svd(blocks, compute_uv=False)/2).sum()
    middle = np.arcsinh(svd(averaged, compute_uv=False)/2).sum()
    constant = 1 / (12*sqrt(3))
    assert middle <= energy + constant*(norm(blocks)**2 - norm(averaged)**2) + 1e-9
    assert energy >= baseline + slope - constant*norm(blocks-reference)**2 - 1e-9
    assert norm(averaged - reference) < .2 * norm(blocks - reference)
    return norm(averaged - reference)


def lattice(rng, n, side=3):
    basis = su(n)
    idx = np.indices((side,)*3).transpose(1, 2, 3, 0)
    momenta = idx.reshape(-1, 3) * (2*pi/side)
    phases = np.exp(1j*momenta)
    pauli = np.zeros((3, n, n), complex)
    pauli[:, :2, :2] = su(2) * sqrt(2)
    group = np.broadcast_to(np.eye(n, dtype=complex), (4, n, n)).copy()
    group[1:, :2, :2] = pauli[:, :2, :2]
    reps = np.array([np.kron(np.eye(3), coords(g @ basis @ adj(g), basis).T)
                     for g in group])
    close(np.mean([g @ pauli @ adj(g) for g in group], axis=0), 0)
    diagonal = np.eye(n) * pauli
    close((pauli + group[3] @ pauli @ adj(group[3]))/2, diagonal)
    angles = np.array([.37, -.22, .16])
    weight = np.array([1., 1., -2.]) if n == 3 else np.zeros(2)
    twist = angles[:, None] * weight
    seam = np.array([np.diag(np.exp(1j*t)) for t in twist])
    if n == 3:
        slice_check(rng, seam, basis)
    roots = np.array([np.diag(np.exp(1j*t/side)) for t in twist])
    gauge = np.eye(n) * np.exp(-1j * (idx @ twist) / side)[..., None, :]
    flat = symbol(roots, basis, phases)
    baseline = np.arcsinh(svd(flat, compute_uv=False)/2).sum()
    # Two transverse curl singular values per adjoint weight and momentum.
    exact = 0.
    for i, j in product(range(n), repeat=2):
        if i == j == 0:
            continue
        k = momenta + (twist[:, i] - twist[:, j])/side
        exact += 2 * np.arcsinh(norm(np.sin(k/2), axis=1)).sum()
    close(baseline, exact)
    errors = []
    for eps in (.2, .1, .05):
        small = expm(eps*pauli/side)
        steps = roots @ small
        h = seam @ expm(eps*pauli)
        links = np.broadcast_to(small[:, None, None, None], (3, side, side, side, n, n)).copy()
        for j in range(3):
            links[j, idx[..., j] == side-1] = seam[j] @ small[j]
            constant = gauge @ links[j] @ adj(forward(gauge, j))
            close(constant, np.broadcast_to(steps[j], constant.shape))
        for actual, target in zip(transports(links), h):
            close(actual, np.broadcast_to(target, actual.shape))
        close(np.linalg.det(links), 1)
        # Start with the whole noncommuting holonomy on the seam. Spreading
        # its small logarithm produces a bracket-sized reordering error.
        site = np.eye(n)
        for i in range(3):
            steps_i = expm(-eps*np.arange(side)[:, None, None]*pauli[i]/side)
            site = site @ steps_i[idx[..., i]]
        original = np.broadcast_to(np.eye(n, dtype=complex), links.shape).copy()
        for i in range(3):
            original[i, idx[..., i] == side-1] = h[i]
        spread = np.array([site @ original[i] @ adj(forward(site, i)) for i in range(3)])
        gauge_error = norm(spread - links)
        for i, j in PAIRS:
            assert 0 < norm(h[i] @ h[j] - h[j] @ h[i]) <= eps**2 * norm(
                pauli[i] @ pauli[j] - pauli[j] @ pauli[i]) + 1e-11
        blocks = symbol(steps, basis, phases)
        if eps == .2:
            check_gradient(rng, links, basis, False)
            # Compare the Fourier stencil to direct finite differences in the
            # original seam coordinates, transforming tangents at their origins.
            z = rng.normal(size=idx.shape + (len(basis),))
            y = np.einsum("...k,kij->...ij", z, basis)
            variation = adj(gauge)[..., None, :, :] @ y @ gauge[..., None, :, :]
            variation = np.moveaxis(variation, 3, 0)

            def sample(t):
                raw = log_faces(expm(t*variation) @ links, basis)
                face = np.einsum("...k,kij->...ij", raw, basis)
                return coords(gauge[..., None, :, :] @ face
                              @ adj(gauge)[..., None, :, :], basis)

            step = 1e-6
            lhs = (sample(step) - sample(-step))/(2*step)
            wave = np.fft.fftn(z, axes=(0, 1, 2)).reshape(side**3, -1, 1)
            result = np.fft.ifftn((blocks @ wave).reshape(z.shape), axes=(0, 1, 2))
            close(result, lhs, 2e-8)
        diagonal_curl = symbol(roots @ expm(eps*diagonal/side), basis, phases)
        errors.append((gauge_error, compare_curls(blocks, flat, reps),
                       compare_curls(blocks, diagonal_curl, reps[[0, 3]])))
    for series in np.array(errors).T:
        assert series[0] > 1e-4
        for a, b in zip(series, series[1:]):
            assert .24 < b/a < .26

    uniform = expm(angles[:, None, None]*pauli[2]/side)
    check_gradient(rng, np.broadcast_to(uniform[:, None, None, None], links.shape),
                   basis, True)


if __name__ == "__main__":
    rng = np.random.default_rng(131431)
    for q, mu, free in product((2, 3, 6, 10), (.02, .2, 1.7), (True, False)):
        bridge(rng, q, mu, free)
    for m, d, rank in ((3, 2, 0), (2, 4, 1), (5, 3, 2), (4, 4, 4), (6, 4, 4)):
        translated_kernel(rng, m, d, rank)
    for n in (2, 3):
        lattice(rng, n)
    print("jointflux: 24 bridges, 30 translated Gaussian integrals, six SU(2)/SU(3) "
          "triples, one singular slice, two Fourier differentials and four "
          "winding gradient and Hessian tests OK")
