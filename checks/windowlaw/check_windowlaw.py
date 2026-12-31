"""Finite checks of the oscillator comparison and rank-one heat coefficient.

The matrices are toy examples for the indicated inequalities, not spectra
from a Wilson simulation. The tests do not establish any limiting law.
"""

from itertools import combinations
from math import exp, gamma, log, pi, sqrt

import numpy as np
from numpy.linalg import eigvalsh, norm
from scipy.integrate import quad
from scipy.special import i0e, roots_hermitenorm


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def fast_projection(rng):
    # A traceless quadratic and an odd cubic must have zero expectation.
    x, p = roots_hermitenorm(18)
    weights = np.outer(p, p)/(2*pi)
    a, b = np.meshgrid(x, x)
    linear = .23*(a*a-b*b)+.7*a*b
    cubic = a**3-.4*a*b*b
    close((weights*linear).sum(), 0)
    close((weights*cubic).sum(), 0)
    assert (weights*(linear+.2*a*a)).sum() > .19
    # The Schur complement loss is quadratic in the off-diagonal entry.
    for _ in range(20):
        u = rng.normal(size=(4, 8))
        z = rng.normal(size=(8, 8))
        fast = z.T@z+.75*np.eye(8)
        predicted = u@np.linalg.solve(fast, u.T)
        for h in (.05, .01, .001):
            block = np.block([[h*h*predicted, h*u], [h*u.T, fast]])
            close(eigvalsh(block)[:4], 0.)
            block[:4, :4] = 0
            assert eigvalsh(block)[0] < -1e-9
    return 60


def close(x, y, tol=3e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def slow_regularization(rng):
    size = 35
    p = np.fft.fftfreq(size, 1/size)
    loc = np.linspace(-pi, pi, size, endpoint=False)
    for eps in (.003, .025, .1, .4):
        x = eps*p**2/2
        a = np.exp(-eps*loc**4/2)
        for _ in range(10):
            g = rng.normal(size=size)
            full = np.fft.fft(a*g, norm="ortho")
            half = np.exp(-x/2)*full
            kinetic = x@abs(half)**2
            kinetic_loss = (1-np.exp(-x))@abs(full)**2
            loss = (1-a*a)@(g*g)+kinetic_loss
            close(half.conj()@half, g@g-loss)
            assert kinetic <= kinetic_loss
            assert (eps*loc**4*a*a)@(g*g) <= (1-a*a)@(g*g)
    # Heat averaging the quartic can be computed one vector pair at a time.
    xi, w = roots_hermitenorm(3)
    nodes = np.stack(np.meshgrid(*([xi]*3)), axis=-1).reshape(-1,3)
    weights = np.prod(np.stack(np.meshgrid(*([w]*3)), axis=-1),axis=-1)
    weights = weights.ravel()/(2*pi)**1.5
    for _ in range(10):
        x = rng.normal(size=(3, 3))
        var = .06/2
        values = x[:,None,:]+sqrt(var)*nodes
        result, analytic = 0., 0.
        for i, j in combinations(range(3), 2):
            m = np.cross(values[i, :, None, :], values[j, None, :, :])
            result += weights@(m*m).sum(-1)@weights
            analytic += (norm(np.cross(x[i], x[j]))**2
                         +2*var*(norm(x[i])**2+norm(x[j])**2)+6*var**2)
        close(result, analytic)
    return 50


def tube_geometry(rng):
    # Vary the two sphere directions in their moving orthogonal frames.
    for _ in range(48):
        r = rng.uniform(.25, 5)
        z = rng.normal(size=(2, 2))
        z *= r*rng.uniform(.08,.88)/norm(z,2)
        x = np.zeros((3,3))
        x[0,0], x[1:,1:] = r, z
        derivatives = []
        for i,j in [(0,0), (1,1), (1,2), (2,1), (2,2)]:
            b = np.zeros((3,3))
            b[i,j] = 1
            derivatives.append(b.ravel())
        for k in (1,2):
            w = np.zeros((3,3))
            w[k,0], w[0,k] = 1,-1
            derivatives.extend([(w@x).ravel(),(x@w.T).ravel()])
        close(abs(np.linalg.det(derivatives)),
              r**4*np.linalg.det(np.eye(2)-z.T@z/r**2))
        u, v = (np.linalg.qr(rng.normal(size=(3,3)))[0] for _ in range(2))
        fields = (u@x@v).T
        quartic = sum(norm(np.cross(fields[i], fields[j]))**2
                      for i,j in combinations(range(3), 2))
        close(quartic,r*r*norm(z)**2+np.linalg.det(z)**2)
        b = rng.normal(size=3)
        inertia = norm(x)**2*np.eye(3)-fields.T@fields
        close(b@inertia@b, norm(np.cross(b, fields))**2)
        close(eigvalsh(inertia)[0], norm(z)**2)
    # The Jacobian vanishes when the largest singular value is repeated.
    close(np.linalg.det(np.eye(2)-np.diag([1.,.3])**2), 0)
    return 48

def angular(s, r, z1, z2):
    """Average over S^3 via its two complex radii and independent phases."""
    # The squared first radius has uniform law. Integrate the phases
    # by the scaled Bessel function to avoid overflow for s small.
    m1, m2, m3 = z1*z1+z2*z2, r*r+z2*z2, r*r+z1*z1
    assert m2 <= m3
    slope = 2*m2/s

    def integrand(x):
        t = x/slope
        return exp(-x)*i0e(m1*(1-t)/s)*i0e((m3-m2)*t/s)

    # The positive integral discarded after 80 is at most exp(-80).
    integral, err = quad(integrand, 0, min(80., slope),
                         epsrel=1e-11, epsabs=1e-15)
    assert err < 3e-10*integral+3e-15
    return integral/slope


def angular_limit():
    for s in (.5,.1,.01):
        # Rank one has a full stabilizer. The regular-orbit approximation
        # cannot be used on this exceptional set.
        close(angular(s,1.,0.,0.), s*(-np.expm1(-2/s))/2)
    for scale in (.6,.9,1.5,3.5):
        errors = []
        for s in (1.e-3,1.e-5,1.e-7):
            r = s**(-.55)
            z = scale/(sqrt(s)*r)
            a = angular(s,r,.8*z,.6*z)
            pred = (2*pi*s)**1.5/(8*pi*pi*r*r*z)
            errors.append(abs(a/pred-1))
        assert errors[-1] < 1e-6
        assert errors[-1] < errors[0]*.002
    return 12

def heat_coefficient():
    for side in (3,4,7):
        v = side**3
        leading = 3*v**1.5/(128*sqrt(2*pi))
        # Use logarithmic radius and integrate the transverse Gaussian.
        normal, err = quad(lambda y: y*y*exp(-2*y*y/v),0,np.inf,
                           epsrel=1.e-11)
        assert err < 2.e-10*normal
        angles = ((4*pi)**2/2)*(2*pi*pi)
        prefactor = (2*pi)**(-4.5)*(2*pi)**1.5/(8*pi*pi)
        close(angles*prefactor*normal*(1-.25), leading)
        # Match log(beta) with log(E * beta^(1/3)).
        close(leading/3, v**1.5/(8*16*sqrt(2*pi)))
        for s in (1.,2.,5.):
            val, err = quad(lambda x: x**4.5*exp(-s*x),0,np.inf,
                            epsrel=1.e-12,epsabs=1.e-13)
            close(s*val/gamma(5.5), s**(-4.5))
        for beta in (1.e39, 1.e120):
            eps = beta**(-1/3)
            n = 4
            log_times = log(1/(n*eps))
            close(log_times, log(beta)/3-log(n))
            # Exact difference of the two leading logarithmic expressions.
            def free(k):
                t = k*eps
                return log(8*leading)+4.5*log(1/t)+log(log(1/t))
            actual = 2*free(n)-free(2*n)
            approx = log(8*leading)+4.5*log(2/(n*eps))+log(log_times)
            close(actual-approx, -np.log1p(-log(2)/log_times))
    return 3


if __name__ == "__main__":
    rng = np.random.default_rng(537)
    print("Transverse projection comparisons:", fast_projection(rng))
    print("Gaussian regularizations:", slow_regularization(rng))
    print("Rank-one coordinate tests:", tube_geometry(rng))
    print("Quaternion rotation integrals:", angular_limit())
    print("Volumes with independent coefficient checks:", heat_coefficient())
