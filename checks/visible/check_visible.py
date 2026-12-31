"""Finite energy-basis tests for the visibility argument in notes/visible.tex.

Uses Python and NumPy. The tests do not infer any continuum spectrum.
"""

from itertools import product

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O so the assertions remain active.")


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=3e-12, atol=4e-13)


def star(a):
    return a.conj().T


def chain(factors):
    result = factors[0]
    for a in factors[1:]:
        result = result @ a
    return result


def smooth_step(x):
    out = np.zeros_like(x, dtype=float)
    ok = x > 0
    out[ok] = np.exp(-1.0 / x[ok])
    return out


def psi(x):
    # C-infinity, equal to 1 on [-1, 1], with support [-2, 2].
    a = smooth_step(4 - x*x)
    b = smooth_step(x*x - 1)
    return a / (a + b)


def heat(energies, t):
    return np.diag(np.exp(-t*energies))


def gaps(energies):
    return energies[:, None] - energies[None, :]


def reflected_trace(energies, period, times, marks, delay, pad=0):
    # Construct the time circle directly, with the latest mark on the left.
    slots = [(t + delay, a) for t, a in zip(times, marks)]
    slots += [(-t, star(a)) for t, a in zip(times, marks)]
    slots.sort(key=lambda z: z[0], reverse=True)
    next_times = [t for t, _ in slots[1:]] + [slots[0][0] - period]
    factors = []
    left = heat(energies, pad)
    for (t, a), nxt in zip(slots, next_times):
        gap = t - nxt
        assert gap > 2*pad
        factors.extend((left @ a @ left, heat(energies, gap - 2*pad)))
    return np.trace(chain(factors)) / np.trace(heat(energies, period))


def thermal_vector(energies, period, times, marks, shifts=None):
    # Form the vector using strictly forward heat gaps.
    z = np.trace(heat(energies, period))
    q = np.array(times, dtype=complex)
    if shifts is not None:
        q -= 1j*np.array(shifts)
    durations = np.diff(np.r_[0, q, period/2])
    assert np.all(durations.real > 0)
    factors = [heat(energies, durations[0])]
    for a, dt in zip(marks, durations[1:]):
        factors.extend((star(a), heat(energies, dt)))
    return chain(factors) / np.sqrt(z)


def verify_order(energies, times, marks):
    omega = gaps(energies)
    count = 0
    for n, period in product((1, 2, 3), (5.0, 11.25, 19.0)):
        rr, aa = times[:n], marks[:n]
        vec = thermal_vector(energies, period, rr, aa)
        weights = abs(vec)**2
        assert weights[omega < 0].sum() > 0
        assert weights[omega > 0].sum() > 0
        for delay in (-0.17, 0.0, 0.21, 0.52):
            trace = reflected_trace(energies, period, rr, aa, delay)
            padded = reflected_trace(energies, period, rr, aa, delay, pad=0.046)
            shifted = thermal_vector(energies, period, rr, aa, [0.5j*delay]*n)
            close(trace, padded)
            close(trace, np.vdot(shifted, shifted))
            close(trace, np.sum(weights * np.exp(-delay*omega)))
            close(shifted, vec * np.exp(-0.5*delay*omega))
            count += 1
    # Negative controls for three independent errors in the reflected word.
    period = 5.0
    density_half = heat(energies, period/2) / np.sqrt(np.trace(heat(energies, period)))
    correct = thermal_vector(energies, period, times, marks)
    pieces = [np.exp(-t*omega)*star(a) for t, a in zip(times, marks)]
    close(chain(pieces) @ density_half, correct)
    reversed_word = chain(pieces[::-1]) @ density_half
    no_adjoint = chain([np.exp(-t*omega)*a for t, a in zip(times, marks)]) @ density_half
    assert np.linalg.norm(reversed_word - correct) > 0.01
    assert np.linalg.norm(no_adjoint - correct) > 0.01
    wrong_gap = np.sum(abs(correct)**2 * np.exp(0.4*omega))
    assert abs(wrong_gap - reflected_trace(energies, period, times, marks, 0.4)) > 1e-5
    return count


def verify_filters(energies, times, marks):
    omega = gaps(energies)
    period = 8.0
    factor = heat(energies, period/2) / np.sqrt(np.trace(heat(energies, period)))
    # Every energy difference lies in (1/8) Z, with index strictly below N/2.
    size = 64
    ids = np.rint(omega*8).astype(int)
    close(ids, omega*8)
    assert abs(ids).max() < size//2
    freqs = np.fft.fftfreq(size)*size/8
    fourier_times = 16*np.pi*np.arange(size)/size
    count = 0
    for width in (0.5, 0.9, 1.8, 3.0):
        # Exact finite Fourier interpolation on this energy set.
        coeffs = np.fft.fft(psi(freqs / width))/size
        close(coeffs.sum(), 1.0)
        pieces = []
        for t, a in zip(times, marks):
            translated = sum(c*np.exp(1j*u*omega)*star(a)
                             for c, u in zip(coeffs, fourier_times))
            close(translated, psi(omega/width)*star(a))
            pieces.append(np.exp(-t*omega)*translated)
        direct = chain(pieces) @ factor
        # Test independent integrations in two slots against explicit summation.
        result = sum(coeffs[j]*coeffs[k] * thermal_vector(
            energies, period, times[:2], marks[:2],
            [fourier_times[j], fourier_times[k]])
            for j, k in product(range(size), repeat=2))
        close(result, chain(pieces[:2]) @ factor)
        if width == 0.5:
            simultaneous = psi(omega/width)*thermal_vector(
                energies, period, times[:2], marks[:2])
            assert np.linalg.norm(result-simultaneous) > 1e-4
        if width >= abs(omega).max():
            close(direct, thermal_vector(energies, period, times, marks))
        final = psi((omega - 0.75)/0.17)
        filtered = final*chain(pieces)
        close(final*direct, filtered @ factor)
        assert np.all(filtered[omega <= 0] == 0)
        count += 1
    # A raising transition can include both signs of intermediate energy changes.
    up = np.zeros_like(marks[0])
    up[-1, 0] = 1
    down = np.zeros_like(up)
    down[1, -1] = 1
    r1, r2 = times[:2]
    expected = np.exp(-r1*energies[1] - (r2-r1)*energies[-1])
    final = psi((omega-energies[1])/0.1)
    assert energies[1] > 0.2 and energies[-1] > 2*energies[1]
    for period in (4.0, 12.0, 50.0, 1000.0):
        small = psi(omega/0.4)
        assert np.count_nonzero((small*down) @ (small*up)) == 0
        vec = thermal_vector(energies, period, [r1, r2], [star(down), star(up)])
        mass = np.linalg.norm(final*vec)**2
        close(mass, expected**2 / np.trace(heat(energies, period)))
        assert mass >= expected**2 / len(energies)
    return count


def verify_cancellation(energies, marks, rng):
    # The repeated eigenvalue allows non-diagonal energy-preserving contractions.
    omega = gaps(energies)
    count = 0
    for period, n in product((6.0, 23.0, 100.0), (1, 2, 3, 5)):
        s = 0.15
        p = period/(2*s)
        assert 2*n*s < period
        z = np.trace(heat(energies, period))
        plain = [heat(energies, period)/z]
        adjusted = [heat(energies, period-2*n*s)/z]
        sandwich = heat(energies, s)
        bound = 1.0
        wrong = [adjusted[0]]
        for j in range(n):
            a = marks[j % len(marks)]
            b = np.exp(1j*rng.uniform(-10, 10)*omega) * psi(omega / (0.7+j))
            if j % 2:
                a = star(a)
                b = b.T.conj()
            angle = rng.normal()
            u = np.eye(len(energies), dtype=complex)
            u[1:3, 1:3] = [[np.cos(angle), -np.sin(angle)],
                           [np.sin(angle), np.cos(angle)]]
            u[-1, -1] = 0.35j
            close(omega*u, 0)
            assert abs(u[1, 2]) > 1e-5
            padded = sandwich @ a @ sandwich
            d = b * np.exp(-2*s*(n-1-j)*omega)
            plain.extend((b*a, u))
            adjusted.extend((d*padded, u))
            wrong.extend((b*padded, u))
            singular = np.linalg.svd(d*padded, compute_uv=False)
            bound *= (sum(singular**p)/z)**(1/p)
        expected = np.trace(chain(plain))
        close(expected, np.trace(chain(adjusted)))
        assert abs(expected) <= bound + 1e-13
        if n == 3 and period == 6:
            assert abs(expected-np.trace(chain(wrong))) > 1e-6
        count += 1
    return count


def main():
    rng = np.random.default_rng(13791)
    energies = np.array([0.0, 0.375, 0.375, 1.5, 2.875])
    times = [0.29, 0.69, 1.05]
    marks = [(rng.normal(size=(5, 5)) + 1j*rng.normal(size=(5, 5)))/3
             for _ in times]
    reflected = verify_order(energies, times, marks)
    filters = verify_filters(energies, times, marks)
    moments = verify_cancellation(energies, marks, rng)
    print(f"visible: {reflected} reflected traces, {filters} independent filter "
          f"widths, {moments} thermal moment identities, and negative controls OK")


if __name__ == "__main__":
    main()
