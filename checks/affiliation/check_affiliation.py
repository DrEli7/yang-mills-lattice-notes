"""Finite matrix checks for the local inverse and polar regularization.

Run with python -B checks/affiliation/check_affiliation.py. Requires NumPy.
The examples test identities, signs and bounds at finite cutoffs. They cannot
establish essential self-adjointness or uniform decay as the cutoff grows.
"""

import numpy as np


if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def adj(x):
    return x.conj().T


def norm(x):
    return float(np.linalg.norm(x, 2))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-11, rtol=2e-11)


def root(q):
    close(q, adj(q))
    d, u = np.linalg.eigh(q)
    assert d[0] > 0 and d[-1] <= 1+1e-12
    return (u * np.sqrt(d)) @ adj(u)


def time_averages(gap, gram):
    # Midpoint quadrature on (-1,1). Group equal frequencies before summing.
    t = (np.arange(512)+0.5)/256 - 1
    r = 1-t*t
    w = np.exp(-1/r)
    first = -2*t/r**2
    second = first**2 - 2/r**2 - 8*t*t/r**3
    freq, index = np.unique(gap.ravel(), return_inverse=True)
    phase = np.exp(1j*freq[:, None]*t)/256

    def average(weight):
        return gram * (phase @ weight)[index].reshape(gap.shape)

    a = average(w)
    close(a, adj(a))
    assert np.linalg.eigvalsh(a)[0] >= -1e-12
    eta = 0.3
    bounds = []
    for k, ratio in enumerate((first, second), 1):
        close((1j*gap)**k*a, (-1)**k*average(w*ratio))
        # On this quadrature grid, |w^(k)| <= c w^(1-eta).
        c = np.max(abs(ratio)*np.exp(-eta/r))
        bounds.append((average(w*abs(ratio)), c))
    return a, eta, bounds


def relative_bounds(a, eta, bounds, gram, gap, m, lam, q):
    square = root(q)
    close(square @ (lam*a) @ square, np.eye(m)-q)
    # The unweighted integral is bounded by twice the norm of the Gram
    # matrix on the input band. The interval has length two.
    unweighted = 2*lam*norm(gram[:m, :m])
    sandwich = []
    for k, (absolute, c) in enumerate(bounds, 1):
        value = norm(square @ (lam*gap**k*a) @ square)
        upper = norm(square @ (lam*absolute[:m, :m]) @ square)
        assert value <= upper+1e-11
        assert upper <= c*norm(np.eye(m)-q)**(1-eta)*unweighted**eta+1e-11
        sandwich.append(value)
    d1 = lam*gap*a
    d2 = lam*gap**2*a
    close(gap*q, -q @ d1 @ q)
    close(gap**2*q, 2*q @ d1 @ q @ d1 @ q - q @ d2 @ q)
    assert norm(gap*q) <= sandwich[0]+1e-11
    assert norm(gap**2*q) <= 2*sandwich[0]**2 + sandwich[1]+1e-11


def sylvester(x, energy, lo, hi):
    # Inputs end at lo-1. Outputs start at hi. Use the *minimum* gap.
    block = x[hi:, :lo]
    delta = energy[hi:, None]-energy[None, :lo]
    gap = energy[hi]-energy[lo-1]
    assert gap > 0 and norm(block) > 1e-9
    for k in (1, 2, 4):
        assert gap**k*norm(block) <= norm(delta**k*block)+1e-11
    return norm(block)


def inverse_cases():
    rng = np.random.default_rng(143088)
    # Degenerate ground energy and eigenvalues exactly at cutoff endpoints.
    energy = np.array([0, 0, .5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13])
    gap = energy[:, None]-energy[None, :]
    eye = np.eye(len(energy))
    b = (rng.normal(size=gap.shape)+1j*rng.normal(size=gap.shape))/(1+abs(gap))
    dot = 1j*gap*b
    gram = adj(b) @ b + adj(dot) @ dot
    a, eta, bounds = time_averages(gap, gram)
    assert norm(gap*a) > 1
    for cutoff in (8, 12):
        l, h, m = np.searchsorted(1+energy, [cutoff/4, cutoff/2, cutoff], side="right")
        lower = eye[:, :l]
        for lam in (0.001, 0.2, 1.0):
            q = np.linalg.inv(eye+lam*a)
            ql = eye.astype(complex)
            ql[:m, :m] = np.linalg.inv((eye+lam*a)[:m, :m])
            relative_bounds(a[:m, :m], eta, bounds, gram, gap[:m, :m],
                            m, lam, ql[:m, :m])
            residual = (eye+lam*a) @ ql[:, :l] - lower
            close(residual[:m], 0)
            close(residual[m:], lam*a[m:, :m] @ ql[:m, :l])
            close((q-ql)[:, :l], -q @ residual)
            assert 1e-9 < norm(q[m:, :l]) <= norm((q-ql)[:, :l])+1e-12
            assert norm((q-ql)[:, :l]) <= norm(residual)+1e-12
            # Split the intermediate energy at half the cutoff.
            left = sylvester(a, energy, h, m)
            right = sylvester(ql, energy, l, h)
            assert norm(residual) <= lam*(left + norm(a[m:, h:m])*right)+1e-12
    return b, energy


def compression_witness():
    # Two independent excitations of energies 2 and 1. The cutoff removes
    # their joint excitation, so taking the square after compression fails.
    up = np.array([[0., 0.], [1., 0.]])
    b = np.kron(up, np.eye(2))
    c = np.kron(np.eye(2), up)
    close(b @ adj(c), adj(c) @ b)
    energy = np.arange(4.)
    gap = energy[:, None]-energy[None, :]
    dot = 1j*gap*b
    a, _, _ = time_averages(gap, adj(b) @ b + adj(dot) @ dot)
    clipped = b[:3, :3]
    d = c[:3, :3]
    clipped_dot = 1j*gap[:3, :3]*clipped
    wrong, _, _ = time_averages(gap[:3, :3],
                                 adj(clipped) @ clipped + adj(clipped_dot) @ clipped_dot)
    proper = a[:3, :3]
    close(proper @ d, d @ proper)
    assert norm(wrong @ d - d @ wrong) > 2
    q = np.linalg.inv(np.eye(3)+proper)
    bad_q = np.linalg.inv(np.eye(3)+wrong)
    close(q @ d, d @ q)
    assert norm(bad_q @ d - d @ bad_q) > 0.6
    assert norm(clipped @ adj(d) - adj(d) @ clipped) == 1
    assert wrong[1, 1] == 0 and proper[1, 1].real > 2


def polar_cases(b, energy):
    gram = adj(b) @ b
    eye = np.eye(len(b))
    for eps in (0.03, 0.4, 1.5):
        z = b @ np.linalg.inv(eye+eps**2*gram)
        assert norm(z) <= 1/(2*eps)+1e-12
        close(b-z, eps**2*z @ gram)
        close(z, np.linalg.solve(eye+eps**2*b @ adj(b), b))
        for beta in (0, 1, 7):
            p = np.exp(-beta*energy)
            rho_half = np.diag(np.sqrt(p/p.sum()))
            error = np.linalg.norm((b-z) @ rho_half, "fro")
            assert error <= eps/2*np.linalg.norm(gram @ rho_half, "fro")+1e-12
    # Equality for a jump of singular value 1/eps. Moving the same inverse
    # to the other side of this nonnormal jump doubles the allowed norm.
    eps = 0.25
    jump = np.array([[0., 0.], [1/eps, 0.]])
    inverse = np.linalg.inv(np.eye(2)+eps**2*adj(jump) @ jump)
    close(norm(jump @ inverse), 1/(2*eps))
    close(norm(inverse @ jump), 1/eps)


if __name__ == "__main__":
    field, energies = inverse_cases()
    compression_witness()
    polar_cases(field, energies)
    print("Local inverse: 6 cutoff/coupling pairs, 9 weighted polar bounds,"
          " compression and factor-order witnesses passed.")
