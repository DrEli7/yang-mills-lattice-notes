"""Finite tests of the conditional predictor, spatial filter and spectral weight."""

from fractions import Fraction as Q
from itertools import product
from math import exp, sqrt

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.signal import lfilter


def conditional_tests():
    # Finite iid halves with unequal atom masses and a symmetric observable.
    count = 0
    hits = 0
    for mass in (Q(1, 2), Q(1, 3), Q(2, 7), Q(1, 11)):
        weights = [mass, 1 - mass]
        for left, middle, right in product(range(-2, 3), repeat=3):
            f = [[left, middle], [middle, right]]
            cond = [sum(weights[b]*f[a][b] for b in range(2)) for a in range(2)]
            mean = sum(weights[a]*cond[a] for a in range(2))
            var = sum(weights[a]*weights[b]*(f[a][b]-mean)**2
                      for a, b in product(range(2), repeat=2))
            error = sum(weights[a]*weights[b]*(f[a][b]-cond[a])**2
                        for a, b in product(range(2), repeat=2))
            assert var <= 2*error
            hits += int(var == 2*error and var > 0)
            count += 1
    assert hits > 0
    # Dropping symmetry permits exact prediction of a nonconstant F(X,Y)=X.
    asymmetric = np.array([[0, 0], [1, 1]])
    assert np.var(asymmetric) > 2*np.mean(np.var(asymmetric, axis=1))
    return count, hits


def wall():
    # The auxiliary variables make the odd-period seam a positive Gram kernel.
    beta = 1.25
    angle = np.arange(11)*2*np.pi/11
    u = np.column_stack([np.cos(angle), np.sin(angle)])
    v, weight = hermgauss(32)
    x, y = np.meshgrid(v, v)
    nodes = np.column_stack([x.ravel(), y.ravel()])/sqrt(2*beta)
    w = np.outer(weight, weight).ravel()/np.pi
    factor = np.exp(2*beta*u @ nodes.T - beta*np.sum(u*u, axis=1)[:, None])
    observed = (factor*w) @ factor.T
    target = np.exp(-beta*np.sum((u[:, None, :] - u[None, :, :])**2, axis=2)/2)
    assert np.max(abs(observed-target)) < 1e-12
    assert np.linalg.eigvalsh(observed)[0] >= -1e-12
    return np.max(abs(observed-target))


def coefficients(m):
    k = 64*m*m
    numerator = [1, -1]
    denominator = [1, -(1-1/m)]
    series = np.zeros(k+1)
    series[0] = 1
    for _ in range(m):
        series = lfilter(numerator, denominator, series)
    return np.append(series, -series.sum())


def filters():
    for m in (2, 4, 8, 12, 24):
        c = coefficients(m)
        freq = 2*np.pi*np.fft.fftfreq(2**18)
        z = np.exp(-1j*freq)
        values = np.fft.fft(c, len(freq))
        exact = ((1-z)/(1-(1-1/m)*z))**m
        assert c[0] == 1 and abs(sum(c)) <= 1e-12
        assert max(abs(values-exact)) <= 2*exp(-12*m) + 2e-12
        assert max(abs(values)) < exp(2) + 2*exp(-12*m)
        assert sum(abs(c)) <= sqrt(len(c))*(exp(2)+2*exp(-12*m))
        mask = abs(freq) <= 1/(2*m)
        assert max(abs(values[mask])) <= 2**(-m) + 2*exp(-12*m) + 2e-12
    return m

def spectrum():
    # One even translation difference of a filtered plane observable.
    length, m, h = 32768, 8, 2
    c = coefficients(m)
    # At period 16384 the correcting term crosses the opposite wall by two.
    assert (len(c)-1)*h == 16384//2 + 2
    assert (len(c)-1)*h < length/2
    p = 2*np.pi*np.fft.fftfreq(length)
    x = np.arange(length)
    field = 0.4 + 0.1*np.cos(x*2*np.pi/length) + 0.2*np.cos(x*np.pi/4)
    raw = np.fft.fft(field)/length
    move = np.zeros(length)
    move[h*np.arange(len(c))] = c
    multiplier = np.fft.fft(move)
    weights = abs(raw*multiplier)**2
    lam = 0.996 + 0.004*np.cos(p)
    tau = 0.01
    distance = np.minimum(abs(p), np.pi-abs(p))
    cone = (lam < 1) & (lam >= exp(-4*tau)) & (distance >= 1/(2*m*h))
    assert abs(raw[0]) > 0.3 and weights[0] < 1e-26
    assert np.dot(weights, 1-lam) < tau*weights.sum()
    assert weights[cone].sum() > weights.sum()/2
    assert weights[cone].sum() <= sum(abs(c))**2 * np.sum(abs(raw[cone])**2)
    samples = np.array([np.dot(weights, lam**t) for t in range(400)])
    assert np.all(samples[1:] >= (1-tau)*samples[:-1])
    assert np.all(samples[1:-1]**2 <= samples[:-2]*samples[2:] + 1e-14)
    # An unfiltered constant has perfect correlation with no positive-energy mass.
    constant = np.zeros(length)
    constant[0] = 1
    assert np.dot(constant, lam**100) == 1 and constant[cone].sum() == 0
    return weights[cone].sum()/weights.sum()

def momentum_density():
    # A density and two atoms on the circle push forward to a single
    # Poisson density plus one atom under p -> 2p.
    n, m, h = 65536, 5, 6
    p = 2*np.pi*np.fft.fftfreq(n)
    rho = 0.998

    def poisson(x, r):
        return (1-r*r) / ((1-r)**2 + 4*r*np.sin(x/2)**2)

    density = 0.3*poisson(p, rho) + 0.5*poisson(p-np.pi, rho)
    atom0, atompi = 0.13, 0.07
    folded = 0.5*(density[:n//2]+density[n//2:])
    assert np.max(abs(folded-0.8*poisson(2*p[:n//2], rho*rho))) < 1e-9
    measured = (np.fft.fft(folded).real/len(folded))[:100] + atom0 + atompi
    expected = atom0 + atompi + 0.8*rho**(2*np.arange(100))
    assert np.max(abs(measured - expected)) < 1e-12
    assert np.all(np.diff(measured) <= 0)
    assert np.all(measured[1:-1]**2 <= measured[:-2]*measured[2:])
    c = coefficients(m)
    kernel = np.zeros(n)
    kernel[h*np.arange(len(c))] = c
    squared = abs(np.fft.fft(kernel)/m)**2
    assert atom0*squared[0] + atompi*squared[n//2] < 1e-26
    assert 0 < np.max(squared*density) <= h/2
    # An atom at p=pi/4 yields signed, nonmonotone folded moments.
    bad = np.cos(np.arange(50)*np.pi/2)
    assert min(bad) < -0.9 and max(np.diff(bad)) > 0.9
    return np.max(squared*density)


def exponent_budget():
    # Arithmetic margins at the largest allowed power a.
    a = Q(1, 1024)
    assert 1 - 1000*a > 2*a
    assert 143*a - 2*47*a > 46*a
    assert 3*143 + 158 == 587 and 587 + Q(1, 2) + 400 < 1000
    assert (170-120)*a > 46*a and 104*a < Q(1, 2)
    assert 1 - 522*a > 0 and 522 + 260 + 200 < 1000
    assert 522 + 450 < 1000 and 256 < 450
    assert Q(11, 4) - 3 < -Q(1, 8)
    assert Q(19, 16) < Q(5, 4)
    assert 1 - 969*a > 0


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    print("Conditional tests, sharp cases", *conditional_tests())
    print("Odd wall Gram error", wall())
    print("Maximum filter order", filters())
    print("Filtered weight fraction in test window", spectrum())
    print("Peak filtered spatial density", momentum_density())
    exponent_budget()
    print("Exponent margins passed")
