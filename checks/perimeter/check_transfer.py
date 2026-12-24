"""Periodic transfer and Gaussian polynomial tests on a finite orbit model."""

import itertools
import math

import numpy as np
from numpy.polynomial.hermite_e import hermegauss


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def close(value, target, message, tol=3e-12):
    err = np.max(np.abs(value - target))
    check(err < tol, f"{message}, maximum error {err:.4g}")
    return err


def matrices(k, beta):
    """Two directed links with a common source and target, in k-th roots."""
    states = np.array(list(itertools.product(range(k), repeat=2)))
    root = np.exp(2j * np.pi / k)
    links = root**states
    size = len(states)
    x = np.column_stack([links.real, links.imag])
    potential = 1 - (links[:, 0] * links[:, 1].conj()).real
    m = np.exp(-0.5 * beta * potential)
    gaussian = np.exp(-0.5 * beta * np.sum((x[:, None] - x)**2, axis=-1))
    t0 = gaussian * np.outer(m, m) / size
    proj = np.zeros_like(t0)
    charge = np.zeros_like(t0, dtype=complex)
    direct = np.zeros_like(t0)
    transported = np.zeros_like(t0, dtype=complex)
    for a in range(k):
        shifted = (states + a) % k
        index = shifted[:, 0] * k + shifted[:, 1]
        action = np.eye(size)[index]
        proj += action / k
        charge += action * (root**(-a) / k)
        # Integrate the relative axial gauge element in the actual step.
        direct += t0[:, index] / k
        transported += root**a * t0[:, index] / k
    close(direct, t0 @ proj, "vacuum projection")
    close(transported, t0 @ charge, "charged projection")
    for projection in [proj, charge]:
        close(projection @ projection, projection, "idempotence")
        close(projection, projection.conj().T, "self-adjointness")
    check(np.min(np.linalg.eigvalsh(t0)) > 0, "positive Gaussian transfer")
    return links, x, m, gaussian, t0, proj, direct, transported


def periodic(k, beta, n):
    links, x, m, gaussian, t0, proj, vac, ch = matrices(k, beta)
    power = np.linalg.matrix_power
    z = np.trace(power(vac, n))
    complement = proj @ power(t0, n - 1)
    # The matrices act with counting measure, hence the one factor of size.
    gram = np.outer(m, m) * complement.T / (len(m) * z)
    joint = gaussian * gram
    close(np.sum(joint), 1, "normalization")
    close(joint, joint.T, "symmetry")
    check(np.min(gram) >= 0, "pointwise positivity")
    check(np.min(np.linalg.eigvalsh(gram)) > -1e-13, "positive Gram form")
    bare = t0 * power(t0, n - 1).T
    omission = np.sum(np.abs(joint - bare / bare.sum()))
    check(omission > 1e-5, "dropping the seam projection was invisible")

    # Use a signed equivariant observable which is not a single group element.
    f = 1.3 * links[:, 0] - 0.3 * links[:, 1]
    probe = np.diag(f)
    # Diagonalize on the two physical subspaces. Test each lifted basis
    # against the full matrix, including the orthogonal kernel.
    indices = np.arange(k*k)
    orbit = np.eye(k)[(indices % k - indices // k) % k] / np.sqrt(k)

    def spectrum(operator, basis):
        reduced = basis.conj().T @ operator @ basis
        vals, vectors = np.linalg.eigh(reduced)
        lifted = basis @ vectors
        close((lifted * vals) @ lifted.conj().T, operator, "reconstruction")
        check(vals.min() > 0, "nonpositive reduced spectrum")
        return vals, lifted

    lv, ev = spectrum(vac, orbit)
    lc, ec = spectrum(ch, orbit * links[:, 0, None])
    weights = np.abs(ec.conj().T @ probe @ ev)**2
    values = []
    max_err = 0
    for u in range(n):
        left = power(vac, n - u)
        direct = np.trace(left @ probe.conj().T @ power(ch, u) @ probe) / z
        seam = np.trace(left @ probe.conj().T @ power(t0, u) @ probe) / z
        spectral = (lc**u) @ weights @ (lv**(n - u)) / z
        max_err = max(max_err, close(direct, seam, "axial seam"),
                      close(direct, spectral, "spectral expansion"))
        values.append(direct.real)
    values = np.asarray(values)
    check(values.min() > 0, "nonpositive insertion")
    check(np.all(values[1:-1]**2 <= values[:-2]*values[2:] + 1e-12), "log convexity")
    squared = np.abs(f[:, None] - f)**2
    close(np.sum(joint * squared), 2*(values[0] - values[1]), "one-step factor")
    # Exact conditional matrix per pair of layers, and an artificial lower
    # floor for its norm bound. The quadratic-form comparison is algebraic.
    p = 0.61
    bounded = vac * np.maximum(p, np.abs(ch / vac))
    straight = links[:, 0]
    for u in range(1, n):
        left = power(vac, n-u)
        upper = power(bounded, u)
        excess = np.trace(left @ upper)/z - p**u
        check(excess >= -1e-13, "floor above product")

        def qform(v):
            mult = np.diag(v)
            norm_sq = np.diag(np.abs(v)**2)
            diagonal = np.trace(left @ (norm_sq @ upper + upper @ norm_sq))/(2*z)
            mixed = np.trace(left @ mult.conj().T @ power(ch, u) @ mult)/z
            value = (diagonal - mixed).real
            check(value >= -1e-13, "negative quadratic form")
            return max(value, 0)

        qf, qs, qr = qform(f), qform(straight), qform(straight-f)
        check(qf <= np.max(np.abs(f))**2 * excess +
              u * max(0, p*values[0] - values[1]) + 1e-12, "tangent comparison")
        check(np.sqrt(qs) <= np.sqrt(qf) + np.sqrt(qr) + 1e-12,
              "quadratic triangle inequality")
    print(f"period {n}, max trace error {max_err:.2e}, "
          f"omitted projection L1 discrepancy {omission:.4g}")
    return x, joint, gram


# A polynomial in coordinates x_0, x_3 with nonzero mixed derivatives.
POLY = {(4, 0): 0.35, (3, 1): -0.4, (2, 2): 0.1, (1, 2): 0.6,
        (0, 2): 1.0, (1, 0): -0.7, (0, 0): 0.3}


def partial(x, y, a, b):
    def falling(m, j):
        return math.factorial(m) // math.factorial(m - j)

    return sum((c * falling(i, a) * falling(j, b) * x**(i-a) * y**(j-b)
                for (i, j), c in POLY.items() if i >= a and j >= b),
               np.zeros_like(x))


def adjoint(x, xi, beta, sign):
    # (D*)^j exp(i xi x) after dividing out the exponential.
    arg = x + 1j * xi / beta
    values = [np.ones_like(arg), arg]
    for j in range(1, 4):
        values.append(arg * values[j] + sign * j / beta * values[j-1])
    return values


def gaussian_test(x, joint, gram, beta):
    h = np.array([0.2, -0.37, 0.11, 0.18])
    delta = x[:, None] - x
    check(np.sum(joint * np.exp(delta @ h)) <= np.exp(h @ h / (2*beta)),
          "Gaussian domination")
    a, b = x[:, 0], x[:, 3]
    f = partial(a, b, 0, 0)
    lhs = np.sum(joint * (f[:, None] - f)**2)
    commutator = 0.0
    marginal = 0.0
    for i in range(5):
        for j in range(5-i):
            if not i+j:
                continue
            derivative = partial(a, b, i, j)
            coeff = beta**(-i-j) / (math.factorial(i) * math.factorial(j))
            commutator += coeff * (derivative @ joint @ derivative)
            marginal += coeff * np.sum(joint.sum(axis=1) * derivative**2)
    check(0 <= lhs <= commutator + 1e-12 <= marginal + 2e-12, "polynomial bounds")

    # Integrate two active frequencies. The other two integrate to a kernel.
    nodes, weights = hermegauss(34)
    mu = np.outer(weights, weights).ravel() / (2*np.pi)
    xi, yi = [v.reshape(-1, 1) * np.sqrt(beta)
              for v in np.meshgrid(nodes, nodes, indexing="ij")]
    phase = np.exp(1j * (xi * a + yi * b))
    remaining = gram * np.exp(-beta/2 * np.sum(delta[:, :, 1:3]**2, axis=2))
    errors = []
    for sign in [1, -1]:
        ax = adjoint(a, xi, beta, sign)
        by = adjoint(b, yi, beta, sign)
        a_star = sum(c * ax[i] * by[j] for (i, j), c in POLY.items())
        difference = phase * (f - a_star)
        square = np.sum((difference @ remaining) * difference.conj(), axis=1).real
        errors.append(abs(lhs - commutator + mu @ square))
    check(errors[0] < 3e-11, f"normal ordering residual {errors[0]}")
    check(errors[1] > 1e-3, "wrong adjoint contraction sign was invisible")
    print(f"Gaussian ordering error {errors[0]:.2e}, reversed sign {errors[1]:.4g}")
    print(f"two-layer difference {lhs:.7g}, commutator {commutator:.7g}, "
          f"marginal upper bound {marginal:.7g}")


def strip_test(k, beta, period):
    """A separate vertex action remains projected inside the tilted strip."""
    _, x, _, _, first, proj, _, _ = matrices(k, beta)
    roots = np.exp(2j*np.pi*np.arange(3)/3)
    extra = np.exp(-beta*np.abs(roots[:, None] - roots)**2/2) / 3
    t0 = np.kron(first, extra)
    other = np.ones((3, 3))/3
    rest = np.kron(np.eye(len(first)), other)
    physical = np.kron(proj, other)
    h = np.array([0.5, -0.31])
    hx = np.repeat(x[:, (0, 2)] @ h, 3)
    tilt = np.exp(hx[:, None] - hx)
    th = t0 * tilt
    close(rest @ th, th @ rest, "untouched vertex projection")
    check(np.linalg.norm(physical @ th - th @ physical) > 1e-4,
          "the touched frame should mix charges")
    power = np.linalg.matrix_power
    z = np.trace(physical @ power(t0, period))
    ratio = np.trace(rest @ power(t0, period)) / z
    check(1 <= ratio <= np.exp(24*beta), "cost of removing two frame averages")
    for length in [2, 3]:
        left = physical @ power(t0, period-length)
        direct = np.trace(left @ (power(t0, length)*tilt)) / z
        inside = np.trace(left @ power(rest @ th @ rest, length)) / z
        wrong = np.trace(left @ power(physical @ th @ physical, length)) / z
        bound = np.exp(length*(h@h)/(2*beta)) * ratio**(length/period)
        close(inside, direct, "partial projection on a strip")
        check(inside <= bound + 1e-12, "Schatten strip estimate")
        check(abs(wrong - direct) > 1e-4, "overprojection control failed")
        print(f"strip length {length}, tilt {inside:.7g}, bound {bound:.7g}, "
              f"full internal projection {wrong:.7g}")


def overlap_test():
    # The straight probe has no support in the uppermost eigenspace.
    levels = np.array([0.5, 0.6, 0.9])
    straight = np.array([0.6, 0.8, 0.0])
    trial = straight/4 + np.array([0, 0, np.sqrt(15)/4])
    upper, edge = levels[-1], levels[1]
    weight = (straight @ trial)**2
    cost = (upper - levels) @ trial**2
    check(weight <= sum(trial[:2]**2) + 1e-14, "mixed spectral measure")
    check(cost < upper-edge <= cost/weight + 1e-14, "overlap denominator")
    print(f"spectral edge difference {upper-edge:.6g}, trial cost {cost:.6g}, "
          f"overlap upper bound {cost/weight:.6g}")


def score_test():
    """Two free U(1) spins, a grounded boundary and a nonzero frustration."""
    axis = 2*np.pi*np.arange(96)/96
    angles = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    incidence = np.array([[1, 0], [1, -1], [0, 1]])
    phases = angles @ incidence.T + np.array([0.17, -0.24, 0.46])
    beta = 2.4
    mass = np.exp(beta * np.cos(phases).sum(axis=1))
    mass /= mass.sum()
    score = beta * np.sin(phases) @ incidence
    hessian = beta * incidence.T @ np.diag(mass @ np.cos(phases)) @ incidence
    covariance = (score.T * mass) @ score
    close(mass @ score, np.zeros(2), "score mean")
    err = close(covariance, hessian, "conditional information")
    green = np.linalg.inv(incidence.T @ incidence)
    for b in (np.array([1, -1]), np.array([1, 0])):
        transport = np.exp(1j * (angles @ b))
        mean = mass @ transport
        close((mass * transport) @ score, 1j*b*mean, "score orientation")
        capacity = b @ green @ b
        check(abs(mean)**2 <= 1/(1 + capacity/beta) + 1e-13,
              "conditional contraction")
    print(f"continuous angular quadrature, score-Hessian error {err:.2e}")


if __name__ == "__main__":
    score_test()
    strip_test(5, 1.1, 5)
    overlap_test()
    for length in [4, 5]:
        data = periodic(5, 1.1, length)
        gaussian_test(*data, 1.1)
