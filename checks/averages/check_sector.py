"""Finite reversible chains for the phase label and the spectral comparison."""

from itertools import product

import numpy as np


def average(weight, vector):
    return np.dot(weight, vector)


def variance(weight, vector):
    return average(weight, abs(vector)**2) - abs(average(weight, vector))**2


def energy(weight, transition, vector):
    delta = vector[:, None] - vector[None, :]
    return np.sum(weight[:, None]*transition*abs(delta)**2)/2


def radial(z, d):
    r = np.abs(z)
    low, high = d**(-1/8), d**(-1/4)
    theta = np.pi/2 * np.log(np.clip(r, low, high)/low)/np.log(high/low)
    # Explicitly set cos(pi/2)=0 even at very large amplitudes.
    a = np.where(r >= high, 0, z*np.cos(theta))
    b = r*np.sin(theta)
    return a, b


def test_radial(rng):
    worst = 0
    for d in (1e-4, 1e-10, 1e-20, 1e-60):
        count = 4000
        x = np.exp(1j*rng.uniform(-np.pi, np.pi, count))
        x *= np.exp(rng.uniform(0, -np.log(d)/3, count))
        x[0] = 0
        y = x*(1 + 0.03*rng.normal(size=count) + 0.02j*rng.normal(size=count))
        y[::5] = x[1::5]
        ax, bx = radial(x, d)
        ay, by = radial(y, d)
        assert np.allclose(abs(ax)**2 + bx**2, abs(x)**2, rtol=1e-13)
        ratio = (abs(ax-ay)**2+(bx-by)**2)/abs(x-y)**2
        bound = 1 + (4*np.pi/np.log(1/d))**2
        worst = max(worst, ratio.max()/bound)
        assert ratio.max() <= bound + 1e-11
    # A sharp cut at 1 would have no uniform Lipschitz constant.
    h = 1e-4
    assert ((1+h)**2 + (1-h)**2)/(2*h)**2 > 1e7
    return worst


def reversible_spectrum(weight, transition):
    root = np.sqrt(weight)
    similar = root[:, None]*transition/root[None, :]
    assert np.allclose(similar, similar.T, atol=1e-15, rtol=1e-12)
    assert np.allclose(transition.sum(axis=1), 1)
    spectrum = np.linalg.eigvalsh(similar)
    assert spectrum[0] >= -1e-14
    return spectrum


def example(n, rng):
    group = np.array(list(product(range(n), repeat=3)))
    size = n**3
    leak, jump, gap = 1e-8, 1e-7, 0.2
    joint = np.array([0.4, 0.6 - leak, leak])
    base = (1-gap)*np.eye(3) + gap*joint
    center = (1-jump)*np.eye(size) + jump/size
    transition = np.kron(center, base)
    weight = np.tile(joint, size)/size
    spectrum = reversible_spectrum(weight, transition)
    assert np.count_nonzero(1-spectrum < gap/2) == size
    assert np.isclose(1-spectrum[-size-1], gap)
    # Rapid mixing of the label destroys the low band count.
    fast = np.kron(np.full_like(center, 1/size), base)
    assert np.count_nonzero(1-reversible_spectrum(weight, fast) < gap/2) == 1

    labels = np.repeat(group, 3, axis=0)
    bad = np.arange(3*size) % 3 == 2
    roots = np.exp(2j*np.pi*np.arange(n)/n)
    z = roots[labels]*np.exp(1j*rng.uniform(-0.01, 0.01, labels.shape))
    z[bad] = 0
    good = np.all((1 - (z**n).real)/2 < 0.01, axis=1)
    nearest = np.argmin(abs(z[:, :, None] - roots), axis=2)
    assert np.array_equal(good, ~bad)
    assert np.array_equal(nearest[good], labels[good])
    for cut in group:
        moved = z*roots[cut]
        image = np.argmin(abs(moved[:, :, None] - roots), axis=2)
        assert np.array_equal(image[good], (labels[good] + cut) % n)
    if n > 2:
        reverse = np.argmin(abs(z.conj()[:, :, None] - roots), axis=2)
        assert not np.array_equal(reverse[good], labels[good])

    index = np.arange(3*size)//3
    index[bad] = size
    change = index[:, None] != index[None, :]
    d = weight[bad].sum() + np.sum(weight[:, None]*transition*change)
    f, g = rng.normal(size=(2, len(weight))) + 1j*rng.normal(size=(2, len(weight)))
    powers = [(t, np.linalg.matrix_power(transition, t)) for t in (0, 1, 2, 12, 201)]
    for charge in group:
        phase = roots[(labels @ charge) % n]
        u = np.where(good, phase, 0)
        assert energy(weight, transition, u) <= 2*d
        for t, operator in powers:
            before = np.vdot(weight*f, operator @ g)
            after = np.vdot(weight*u*f, operator @ (u*g))
            assert abs(after-before) <= 2*(t+1)*d*max(abs(f))*max(abs(g))
        for a in ([joint[1], -joint[0], 0], [0, 0, 1], [joint[1], -joint[0], 2000j]):
            phi = phase*np.tile(a, size)
            phi /= np.sqrt(average(weight, abs(phi)**2))
            assert abs(np.vdot(weight*u, phi)) < 1e-13
            assert energy(weight, transition, phi) >= gap*(1-2*leak)
            aa, bb = radial(phi, d)
            assert variance(weight, u.conj()*aa) + variance(weight, bb) >= 1-3*d**0.25
            assert energy(weight, transition, u.conj()*aa) + energy(weight, transition, bb) >= (
                gap*(1-3*d**0.25)
            )
    return size, d


def compression(rng):
    # The raw tensor factors are an exterior label, the local subsystem
    # and a second exterior coordinate recording whether a label is usable.
    n, local, d = 5, 4, 1e-8
    eye = np.eye(n)
    v = rng.normal(size=(local, 2)) + 1j*rng.normal(size=(local, 2))
    v /= np.linalg.norm(v, axis=0)
    v *= np.sqrt([1-d, d])
    vacuum = np.kron(np.ones(n)/np.sqrt(n), v.ravel())
    phase = np.exp(2j*np.pi*np.arange(n)[:, None]*np.arange(n)/n)
    trials = []
    basis = []
    for k in range(n):
        multiplier = np.kron(phase[:, k], np.tile([1, 0], local))
        trial = multiplier*vacuum/np.sqrt(1-d)
        outside = np.kron(phase[:, k]/np.sqrt(n),
                          np.kron(v[:, 1]/np.sqrt(d), [0, 1]))
        unit = np.sqrt(1-d)*trial + np.sqrt(d)*outside
        if k:
            noise = rng.normal(size=local)+1j*rng.normal(size=local)
            noise -= v[:, 0]*np.vdot(v[:, 0], noise)/(1-d)
            noise /= np.linalg.norm(noise)
            vector = np.kron(phase[:, k]/np.sqrt(n), np.kron(noise, [1, 0]))
            unit = np.sqrt(1-d)*unit + np.sqrt(d)*vector
        trials.append(trial)
        basis.append(unit)
    basis = np.array(basis).T
    trials = np.array(trials).T
    assert np.allclose(basis[:, 0], vacuum)
    assert np.allclose(basis.conj().T @ basis, eye)
    projection = basis @ basis.conj().T

    raw = rng.normal(size=(local, local)) + 1j*rng.normal(size=(local, local))
    raw /= np.linalg.norm(raw, 2)
    operator = np.kron(eye, np.kron(raw, np.eye(2)))
    value = np.vdot(vacuum, operator @ vacuum)
    compressed = projection @ operator @ projection - value*projection
    trial_error = np.linalg.norm(trials.conj().T @ operator @ trials - value*eye, 2)
    assert trial_error <= 2*d/(1-d)
    assert np.linalg.norm(compressed, 2) <= trial_error + 4*np.sqrt(d)
    diagonal = basis.conj().T @ operator @ basis
    assert np.max(abs(diagonal - np.diag(np.diag(diagonal)))) < 1e-12
    error = np.linalg.norm(compressed, 2)
    assert error > d and abs(error-max(abs(np.diag(diagonal)-value))) < 1e-12
    # Acting on the excluded exterior label can instead mix the sectors.
    bad = np.kron(np.diag(phase[:, 1]), np.eye(2*local))
    bad_error = np.linalg.norm(projection @ bad @ projection
                               - np.vdot(vacuum, bad @ vacuum)*projection, 2)
    assert bad_error > 0.99
    return error, bad_error


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    rng = np.random.default_rng(191529)
    print("Compression errors, inside and outside allowed support",
          *compression(np.random.default_rng(8234)))
    print("Largest squared Lipschitz ratio divided by bound", test_radial(rng))
    for n in (2, 3):
        print("Order, sector count, label error", n, *example(n, rng))
