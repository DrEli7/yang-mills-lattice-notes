"""Finite graph and Fourier checks for the two pinned spanning trees.

The tests use ordinary plaquette enumeration and independent sparse solves.
No continuum Wilson force estimate is assumed or measured.
"""

from itertools import combinations, combinations_with_replacement, product
from math import pi, sqrt

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, splu


if not __debug__:
    raise SystemExit("Run with assertions enabled, without -O.")


def lattice(h, length):
    """Number edges by direction, time, then the three spatial coordinates."""
    n = 2*h
    dims = (n, length, length, length)
    volume = length**3
    count = 4*n*volume
    labels = np.arange(count).reshape((4,)+dims)
    faces = []
    for i, j in combinations(range(4), 2):
        face = np.stack([labels[i], np.roll(labels[j], -1, axis=i),
                         np.roll(labels[i], -1, axis=j), labels[j]], axis=-1)
        faces.append(face.reshape(-1, 4))
    faces = np.concatenate(faces)
    incidence = sparse.csr_matrix((np.ones(faces.size),
                                    (np.repeat(np.arange(len(faces)), 4),
                                     faces.ravel())),
                                   shape=(len(faces), count))
    adjacency = (incidence.T @ incidence - 6*sparse.eye(count)).tocsr()
    assert np.all(adjacency.data == 1)
    assert np.all(np.diff(adjacency.indptr) == 18)
    laplacian = 18*sparse.eye(count, format="csr") - adjacency
    assert np.max(abs(laplacian @ np.ones(count))) == 0
    x, y = labels[1:, 0].ravel(), labels[1:, h].ravel()
    assert adjacency[x][:, y].nnz == 0
    assert np.all(adjacency[x][:, x] @ np.ones(3*volume) == 12)
    tree = np.zeros((3, length, length, length), dtype=bool)
    tree[2, :, :, :-1] = True
    tree[1, :, :-1, 0] = True
    tree[0, :-1, 0, 0] = True
    tree = tree.ravel()
    assert tree.sum() == volume-1
    # Every free boundary link has at least one direct tree neighbor,
    # including the vertical seams at the top of the cube.
    for cut in (x, y):
        degrees = adjacency[cut[~tree]][:, cut[tree]] @ np.ones(volume-1)
        assert min(degrees) >= 1
    return adjacency, laplacian, x, y, tree


def symbols(theta, h):
    """Analytic boundary matrices from the two-arc recurrence."""
    b = 2-2*np.cos(theta)
    s = b.sum(axis=-1)
    a = 12+s
    w = 2*np.cos(theta/2)
    outer = w[..., :, None]*w[..., None, :]
    eye = np.eye(3)
    root = np.sqrt(24/a)
    half = eye+outer/(a*(1+root))[..., None, None]
    inv_half = eye-outer/(a*root*(1+root))[..., None, None]
    p = eye*((16+s)[..., None]-2*b)[..., None, :] - (
        (16+s)/a)[..., None, None]*outer
    lam, basis = np.linalg.eigh(inv_half @ p @ inv_half)
    assert np.min(lam[..., 0]-s/3) >= -3e-13
    assert np.max(lam[..., 0]-10*s/3) <= 3e-13
    assert np.max(lam) <= 28+1e-13
    lam[..., 0] = np.where(s == 0, 0., lam[..., 0])
    omega = 2*np.arcsinh(np.sqrt(lam)/2)
    num = np.sinh(omega)
    # Stable even when the optical branches are exponentially small.
    ratio = np.divide(2*num*np.exp(-h*omega), -np.expm1(-2*h*omega),
                      out=np.full_like(omega, 1/h), where=omega > 0)
    diagonal = np.divide(num, np.tanh(h*omega),
                         out=np.full_like(omega, 1/h), where=omega > 0)
    vectors = half @ basis
    ct = 2*(vectors*ratio[..., None, :]) @ vectors.swapaxes(-1, -2)
    ht = 2*(vectors*diagonal[..., None, :]) @ vectors.swapaxes(-1, -2)
    return ht, ct


def eliminate_interior(d, x, y, length):
    """Solve the full link problem for three boundary impulses."""
    v = length**3
    interior = np.setdiff1d(np.arange(d.shape[0]), np.r_[x, y])
    src = x[[0, v, 2*v]]
    lu = splu(d[interior][:, interior].tocsc())
    sol = lu.solve(-d[interior][:, src].toarray())
    ht = d[x][:, src].toarray()+d[x][:, interior] @ sol
    ct = -d[y][:, src].toarray()-d[y][:, interior] @ sol
    shape = (3, length, length, length, 3)
    return ht.reshape(shape), ct.reshape(shape)


def centered_fft(kernel, theta):
    plain = np.fft.fftn(kernel, axes=(1, 2, 3))
    centers = np.exp(-.5j*theta)
    return np.moveaxis(plain, 0, -2)*centers[..., :, None]*centers[..., None, :].conj()


def assemble(kernel, length):
    # Translation of the source impulse to each of the possible sites.
    grid = np.indices((length,)*3).reshape(3, -1)
    displ = ((grid[:, :, None]-grid[:, None, :]) % length)
    x, y, z = displ
    return np.block([[kernel[i, x, y, z, j] for j in range(3)] for i in range(3)])


def linear_solve(matrix, rhs):
    v, info = cg(matrix, rhs, rtol=1e-13, maxiter=3000)
    assert info == 0
    np.testing.assert_allclose(matrix @ v, rhs, atol=2e-11)
    return v


def check_graph(h, length):
    a, d, x, y, tree = lattice(h, length)
    ht, ct = eliminate_interior(d, x, y, length)
    freq = 2*pi*np.fft.fftfreq(length)
    theta = np.stack(np.meshgrid(freq, freq, freq, indexing="ij"), axis=-1)
    analytic_h, analytic_c = symbols(theta, h)
    np.testing.assert_allclose(centered_fft(ht, theta), analytic_h, atol=3e-12)
    np.testing.assert_allclose(centered_fft(ct, theta), analytic_c, atol=3e-12)
    # The factor two for the two arcs is essential, also at n=4.
    zero = analytic_c[0, 0, 0] @ np.ones(3)
    np.testing.assert_allclose(zero, 4/h, atol=3e-14)
    assert not np.allclose(zero/2, 4/h)

    mat_h, mat_c = assemble(ht, length), assemble(ct, length)
    np.testing.assert_allclose(mat_h, mat_h.T, atol=1e-12)
    np.testing.assert_allclose(mat_c, mat_c.T, atol=1e-12)
    np.testing.assert_allclose(np.sum(mat_c**2), np.sum(analytic_c**2), rtol=2e-13)
    assert mat_c.min() > 0
    hf, cf = mat_h[~tree][:, ~tree], mat_c[~tree][:, ~tree]
    assert np.sum(cf**2) >= np.sum(mat_c**2)/18
    schur = np.block([[hf, -cf], [-cf, hf]])
    eigen = np.linalg.eigvalsh(schur)
    assert eigen[0] >= 1-1e-12 and eigen[-1] <= 30+1e-12
    size = len(hf)
    full_green = np.linalg.inv(schur)
    green = full_green[:size, size:]
    np.testing.assert_allclose(hf @ green, cf @ full_green[size:, size:], atol=5e-13)
    assert green.min() > 0
    assert np.sum(cf**2)/30**4 <= np.sum(green**2) <= np.sum(mat_c**2)

    # Solve directly without eliminating the interior or using Fourier modes.
    free = np.setdiff1d(np.arange(d.shape[0]), np.r_[x[tree], y[tree]])
    x_free, y_free = x[~tree], y[~tree]
    for j in (0, size//2, size-1):
        rhs = (free == y_free[j]).astype(float)
        sol = linear_solve(d[free][:, free], rhs)
        np.testing.assert_allclose(sol[np.searchsorted(free, x_free)], green[:, j],
                                   rtol=2e-9, atol=1e-13)

    # Tree first, then ordinary residual links in lexicographic order.
    for (i, j), q, frac in product(((0, 0), (1, 4), (size-2, size-1)),
                                    (sqrt(12), 4.), (.35, 1.)):
        active = np.setdiff1d(free, np.r_[x_free[:i+1], y_free[:j+1]])
        beta = frac*q/18
        matrix = q*sparse.eye(len(active))-beta*a[active][:, active]
        rhs = a[active][:, [y_free[j]]].toarray().ravel()
        z = linear_solve(matrix, rhs)
        value = beta**2*(a[[x_free[i]]][:, active] @ z)[0]
        assert -1e-13 <= value <= 18*q*green[i, j]+1e-12

    # Leading approximation after retaining only the horizontal links.
    r0 = np.zeros_like(mat_h)
    width = 2*length**3
    r0[:width, :width] = np.linalg.inv(mat_h[:width, :width])
    ref = r0 @ mat_c @ r0
    r1 = np.zeros_like(mat_h)
    r1[np.ix_(~tree, ~tree)] = np.linalg.inv(hf)
    actual = np.zeros_like(mat_h)
    actual[np.ix_(~tree, ~tree)] = green
    norm = np.linalg.norm
    assert norm(actual - r1 @ mat_c @ r1) <= (4/h)**2*norm(mat_c)
    assert norm((r1-r0) @ mat_c) <= 100*norm(mat_c)/sqrt(length)
    np.testing.assert_allclose(
        norm(ref)**2,
        np.sum(reference_symbol(analytic_h, analytic_c, (0, 1))**2), rtol=2e-11)
    return np.sum(green**2)


def reference_symbol(ht, ct, axes):
    """Zero-extension is unnecessary for the Frobenius norm."""
    hor = ht[..., axes, :][..., :, axes]
    flux = ct[..., axes, :][..., :, axes]
    inverse = np.linalg.inv(hor)
    return inverse @ flux @ inverse


def finite_width(aspect):
    # Truncate the exponentially decaying limiting sum for this numerical check.
    key = np.arange(-36, 37, dtype=float)**2
    radius = np.sqrt(key[:, None, None]+key[None, :, None]+key[None, None, :])
    p = (2*pi/aspect)*radius
    ratio = np.divide(p, np.sinh(p), where=p > 0, out=np.ones_like(p))
    return 16*np.sum(ratio**2)/aspect**3


def all_momenta(h, aspect):
    # Signed permutations are grouped only after averaging over which
    # direction is pinned in the reference calculation.
    length = h*aspect
    k = np.array(list(combinations_with_replacement(range(length//2+1), 3)))
    signs = np.prod(np.where((k == 0) | (2*k == length), 1, 2), axis=1)
    same12 = k[:, 0] == k[:, 1]
    same23 = k[:, 1] == k[:, 2]
    perms = np.where(same12 & same23, 1, np.where(same12 | same23, 3, 6))
    mult = signs*perms
    assert mult.sum() == length**3
    ht, ct = symbols(2*pi*k/length, h)
    raw = np.sum(ct**2, axis=(-1, -2))
    projected = sum(np.sum(reference_symbol(ht, ct, keep)**2, axis=(-1, -2))
                    for keep in combinations(range(3), 2))/3
    factor = h**5/length**3
    return factor*np.sum(mult*raw), factor*np.sum(mult*projected)


def asymptotic_checks():
    full = 4*pi**2/15
    projected = (3/160)**2*full
    np.testing.assert_allclose(32*projected, 3*pi**2/1000, rtol=2e-15)
    np.testing.assert_allclose(finite_width(8), full, rtol=5e-7)
    aspect = 4
    fixed = finite_width(aspect)
    samples = np.array([all_momenta(h, aspect) for h in (6, 12, 24, 48)])
    target = np.array([fixed, fixed*(3/160)**2])
    errors = np.abs(samples/target-1)
    assert np.all(np.diff(errors, axis=0) < 0)
    assert errors[-1, 0] < .003 and errors[-1, 1] < .15
    return samples[-1], target


if __name__ == "__main__":
    for half, side in ((2, 4), (3, 5), (4, 4)):
        graph_value = check_graph(half, side)
        print(f"n={2*half}, L={side}, pinned cross norm squared {graph_value:.10g}")
    observed, expected = asymptotic_checks()
    print("L/h=4, full and translation-invariant reference, h=48:", observed)
    print("Fixed-aspect limiting values:", expected)
    print("Graph, Schur, critical walk and Fourier checks passed.")
