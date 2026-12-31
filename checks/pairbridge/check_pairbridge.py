"""Endpoint, bridge, oscillator and scalar checks.

These finite and Gaussian tests do not prove continuum Wilson estimates.
"""

from itertools import product
from math import cosh, log, pi, sinh, sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss


if not __debug__:
    raise SystemExit("Run with assertions enabled, without -O.")


def close(a, b, tol=4e-11):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


def information(p):
    return np.sum(p*np.log(p/np.outer(p.sum(1), p.sum(0))))


def cmi(law):
    # Axes X, X', Y', Y, conditioning on the first and last.
    outer = law.sum(axis=(1, 2), keepdims=True)
    prod = law.sum(axis=1, keepdims=True)*law.sum(axis=2, keepdims=True)
    return np.sum(law*np.log(law*outer/prod))


def kernel(x, v, tau, n):
    distances = np.sum((x[:, None, :] - x[None, :, :])**2, axis=-1)
    raw = np.exp(-distances/(2*tau))*np.sqrt(np.outer(v, v))
    proj = (np.eye(len(x)) + np.eye(len(x))[::-1])/2
    k = raw @ proj
    close(k, proj @ raw)
    assert np.linalg.norm(k-raw) > .01
    values, vectors = np.linalg.eigh(k)
    top, psi = values[-1], abs(vectors[:, -1])
    close(raw @ psi, top*psi)
    assert psi.min() > 0
    powers = [np.linalg.matrix_power(k, j) for j in range(n+1)]
    return raw, powers, top, psi


def four_cuts(raw, powers, r, n):
    return (raw[:, :, None, None]*powers[r-1][None, :, :, None] *
            raw[None, None, :, :]*powers[n-r-1][:, None, None, :]
            / np.trace(powers[n]))


def endpoint_tests():
    # Four sign variables, gauge action flipping all signs, one face weight.
    # This is a finite transfer test, not a four-dimensional simulation.
    x = np.array(list(product((-1., 1.), repeat=4)))
    trials = 0
    for beta, n in product((.35, .71, 1.61), (6, 10, 14)):
        v = np.exp(beta*(np.prod(x, axis=1)-1))
        raw, powers, top, _ = kernel(x, v, 1/beta, n)
        zn = np.trace(powers[n])
        rho = np.diag(powers[n])/zn
        norm = np.sqrt(np.outer(rho, rho))
        y = np.array([log(np.trace(power))-j*log(top)
                      for j, power in enumerate(powers)])
        arc = np.zeros(n+1)
        info = np.zeros(n)
        arc[n] = y[n]
        for j in range(1, n):
            pair = powers[j]*powers[n-j]/zn
            close(pair.sum(0), rho)
            arc[j] = np.sum(pair*np.log(powers[j]/norm))-j*log(top)
            info[j] = information(pair)
        close(info[1:], arc[1:n]+arc[n-1:0:-1]-y[n])
        assert np.all(arc[1:] <= y[1:]+1e-12)
        assert np.max(np.diff(arc[1:])) <= 1e-12
        assert np.min(np.diff(arc[1:], n=2)) >= -1e-12
        triple = (powers[1][:, :, None]*powers[n-2][None, :, :] *
                  powers[1][:, None, :]/zn)
        end_info = np.sum(triple*np.log(
            triple*rho[:, None, None] /
            (triple.sum(axis=1, keepdims=True)*triple.sum(axis=2, keepdims=True))))
        close(end_info, arc[n-2]-2*arc[n-1]+arc[n])
        both = np.zeros(n)
        for r in range(2, n-1):
            joint = four_cuts(raw, powers, r, n)
            close(joint.sum(), 1)
            close(joint.sum(axis=(1, 2)), powers[r+1]*powers[n-r-1]/zn)
            close(joint.sum(axis=(0, 3)), powers[r-1]*powers[n-r+1]/zn)
            close(joint.sum(axis=(0, 2)), powers[r]*powers[n-r]/zn)
            inside = cmi(joint)
            outside = cmi(joint.transpose(1, 0, 3, 2))
            close(inside, arc[r-1]-2*arc[r]+arc[r+1])
            close(outside, arc[n-r-1]-2*arc[n-r]+arc[n-r+1])
            close(inside+outside, info[r-1]-2*info[r]+info[r+1])
            both[r] = 2*(inside+outside)
            if r < n//2:
                weight = (n//2-r)/(n//2-r+1)
                lower = arc[r+1]+arc[n-r+1]-y[n]
                assert lower >= weight*info[r+1]+(1-weight)*y[n]-1e-12
            trials += 1
        for j in range(1, n//2-1):
            total = sum((r-j)*both[r] for r in range(j+1, n//2))
            assert total <= 2*(arc[j]-y[n])+1e-11
    return trials


def interior_tests():
    # Scalar Gaussian observations of two steps with discrete endpoints.
    tau, n, r = 1.1, 6, 2
    x = np.array([-1.55, -.22, .22, 1.55])
    v = np.array([.95, 1.3, 1.3, .95])
    raw, powers, top, psi = kernel(x[:, None], v, tau, n)
    z = np.trace(powers[n])
    joint = four_cuts(raw, powers, r, n).reshape(len(x)**2, -1)
    grid, weights = leggauss(112)
    grid, weights = 6.5*grid, 6.5*weights
    c = sqrt(2*pi*tau)

    def factors(s):
        g = np.exp(-(grid[:, None]-x)**2/(2*tau*s))/sqrt(2*pi*tau*s)
        b = g*np.sqrt(c*v)
        return b, b*(x-grid[:, None])/(tau*s)

    def channel(means, s):
        var = tau*s*(1-s)
        return np.exp(-(grid[:, None]-means)**2/(2*var))/sqrt(2*pi*var)

    def probes(s, t, direct=False):
        bs, ds = factors(s)
        bt, dt = factors(t)
        br, dr = factors(1-s)
        bl, dl = factors(1-t)
        nu = (bs @ psi)*(br @ psi)/top
        nv = (bt @ psi)*(bl @ psi)/top
        gg = br @ powers[r-1] @ bl.T
        ff = bs @ powers[n-r-1] @ bt.T
        norm_g = gg/top**(r-1)/np.outer(br @ psi, bl @ psi)
        norm_f = ff/top**(n-r-1)/np.outer(bs @ psi, bt @ psi)
        gu, gv = (dr @ powers[r-1] @ bl.T)/gg, (br @ powers[r-1] @ dl.T)/gg
        fu, fv = (ds @ powers[n-r-1] @ bt.T)/ff, (bs @ powers[n-r-1] @ dt.T)/ff
        gg_hess = (dr @ powers[r-1] @ dl.T)/gg-gu*gv
        ff_hess = (ds @ powers[n-r-1] @ dt.T)/ff-fu*fv
        alpha = gu-((dr @ psi)/(br @ psi))[:, None]
        zeta = fu-((ds @ psi)/(bs @ psi))[:, None]
        prob = gg*ff*np.outer(weights, weights)/z
        close(prob.sum(), 1.)
        pu, pv = prob.sum(1), prob.sum(0)
        du, dv = pu @ np.log(pu/(weights*nu)), pv @ np.log(pv/(weights*nv))
        first = np.sum(prob*np.log(norm_g))-(du+dv)/2
        second = np.sum(prob*np.log(norm_f))-(du+dv)/2
        close(first+second-log(z)+n*log(top), information(prob))
        averaged_a = (alpha*prob).sum(1)/pu
        averaged_b = (zeta*prob).sum(1)/pu
        derivative = tau/2*pu @ (averaged_a**2-averaged_b**2)
        slope_a = tau/2*np.sum(prob*alpha**2)-derivative/2
        slope_b = -tau/2*np.sum(prob*zeta**2)-derivative/2
        assert slope_a >= 0 and slope_b <= 0
        if direct:
            mx = ((1-s)*x[:, None]+s*x[None, :]).ravel()
            my = (t*x[:, None]+(1-t)*x[None, :]).ravel()
            px, py = channel(mx, s), channel(my, t)
            independent = px @ joint @ py.T
            close(prob, independent*np.outer(weights, weights))

            def posterior_covariance(u, w):
                a = (px*u) @ joint @ py.T/independent
                b = px @ joint @ (py*w).T/independent
                ab = (px*u) @ joint @ (py*w).T/independent
                return ab-a*b

            outer, inner = np.repeat(x, len(x)), np.tile(x, len(x))
            close(gg_hess, posterior_covariance(inner, outer)/(tau**2*(1-s)*(1-t)))
            close(ff_hess, posterior_covariance(outer, inner)/(tau**2*s*t))
        return np.array([first, second]), np.array([slope_a, slope_b]), tau**2/2*np.array(
            [np.sum(prob*gg_hess**2), np.sum(prob*ff_hess**2)])

    for s, t in ((.23, .63), (.6, .38), (.74, .57)):
        d = 2e-5
        _, slopes, mixed = probes(s, t, direct=True)
        close((probes(s+d, t)[0]-probes(s-d, t)[0])/(2*d), slopes, 2e-8)
        close((probes(s, t+d)[1]-probes(s, t-d)[1])/(2*d), mixed, 2e-8)


def oscillator_tests():
    # Independent continuous check including both endpoints by quadrature.
    # The precision of the whole ring comes from nearest-neighbor Gaussians.
    grid, weights = leggauss(32)
    s, t = np.meshgrid((grid+1)/2, (grid+1)/2)
    s, t = s.ravel(), t.ravel()
    integration = np.outer(weights, weights).ravel()/4
    obs = np.zeros((len(s), 2, 4))
    obs[:, 0, 0], obs[:, 0, 1] = 1-s, s
    obs[:, 1, 2], obs[:, 1, 3] = t, 1-t
    trials, error = 0, 0.
    for (omega, tau), n in product(((.07, 1.7), (.5, 1.), (1.25, .5)), (6, 10, 16)):
        shift = np.roll(np.eye(n), 1, axis=0)
        cov = tau*np.linalg.inv(2*cosh(omega)*np.eye(n)-shift-shift.T)
        v0 = cov[0, 0]
        thermal = -np.log1p(-np.exp(-n*omega))
        arc = np.zeros(n+1)
        for j in range(1, n+1):
            # Log normalized Mehler kernel averaged in the periodic ring.
            h = j*omega
            arc[j] = (log(v0*sinh(omega)/(tau*sinh(h)))+h+1)/2
            arc[j] -= sinh(omega)*(v0*cosh(h)-cov[0, j % n])/(tau*sinh(h))
        close(arc[n], thermal)
        pair = np.zeros(n)
        pair[1:] = -.5*np.log1p(-(cov[0, 1:]/v0)**2)
        close(pair[1:], arc[1:n]+arc[n-1:0:-1]-thermal)
        for r in range(2, n-1):
            order = [0, 1, r, r+1]
            endpoint = cov[np.ix_(order, order)]
            cross = obs @ endpoint
            bridge = cross @ obs.transpose(0, 2, 1)
            bridge[:, 0, 0] += tau*s*(1-s)
            bridge[:, 1, 1] += tau*t*(1-t)
            precision = np.linalg.inv(bridge)
            posterior = endpoint-cross.transpose(0, 2, 1) @ precision @ cross
            inner = posterior[:, 1, 2]/(tau*tau*(1-s)*(1-t))
            outer = posterior[:, 0, 3]/(tau*tau*s*t)
            close(inner+outer, -precision[:, 0, 1], 4e-8)

            info = -.5*np.log1p(-bridge[:, 0, 1]**2/(bridge[:, 0, 0]*bridge[:, 1, 1]))
            lower = arc[r+1]+arc[n-r+1]-thermal
            upper = arc[r-1]+arc[n-r-1]-thermal
            assert thermal <= lower+2e-12
            assert lower <= info.min()+2e-12 and info.max() <= upper+2e-12
            ei = tau*tau*integration @ (inner*inner)
            eo = tau*tau*integration @ (outer*outer)
            ep = tau*tau*integration @ (precision[:, 0, 1]**2)
            first = arc[r-1]-2*arc[r]+arc[r+1]
            second = arc[n-r-1]-2*arc[n-r]+arc[n-r+1]
            close([ei, eo], [2*first, 2*second], 4e-9)
            error = max(error, abs(ei-2*first), abs(eo-2*second))
            assert ep <= 4*(pair[r-1]-2*pair[r]+pair[r+1])+2e-10
            trials += 1
    return trials, error


def growth(q, j, b, theta=None, affine=False):
    if theta is None:
        theta = np.ones(b+2)
    g = np.ones(b+2)
    slope = 0.
    for r in range(b, j, -1):
        rhs = theta[r]*g[r+1]
        if affine:
            rhs += 1-theta[r]
        slope += q[r]*rhs/(r*r)
        g[r-1] = g[r]+slope
    return g


def profile(p, x):
    return ((p+1)*x**(-p)+p*x**(p+1))/(2*p+1)


def scalar_checks():
    rng = np.random.default_rng(92433)
    for j, b in ((1, 31), (4, 40), (27, 63), (63, 251)):
        q = 10**rng.uniform(-2, 5, size=b+2)
        idx = np.arange(j+1, b+1)
        q[idx[::3]] = 0
        g = growth(q, j, b)
        close(np.diff(g[j:], n=2)/g[idx+1], q[idx]/idx**2, 2e-9)
        assert np.max(np.diff(g[j:])) <= 0
        e = idx*(g[idx]/g[idx+1]-1)
        prev = (idx-1)*(g[idx-1]/g[idx]-1)
        ratio = (g[idx]/g[idx+1])**2*(1+2*prev)/(1+2*e)
        rhs = 1 + (idx*(2*idx-1)*e**2 + 2*(idx-1)*(idx+e)*q[idx]) / (
            idx**3*(1+2*e))
        close(ratio, rhs)
        factors = 1+2*(idx-1)*(np.sqrt(.25+q[idx])-.5)/idx**2
        assert np.all(factors <= ratio+2e-10)
        partial = np.cumprod(factors[::-1])[::-1]
        bound = partial*(1-((j-1)/(idx-1))**2)
        assert bound.max() <= g[j]**2*(1+2e-12)
        # For an arbitrary terminal defect, equality in the reduced
        # comparison reconstructs the prescribed initial cost.
        defect, target = .35, 1.17
        initial = defect+(target-defect)*g[j]
        close(defect+(initial-defect)/g[j], target)

    residuals = []
    for q0 in (.25, 6., 12., 20.):
        p = sqrt(.25+q0)-.5
        expected = profile(p, .25)
        errors = []
        for b in (200, 2000, 20000):
            j = b//4
            q = np.full(b+2, q0)
            theta = 1-1/(b+2-np.arange(b+2))
            homogeneous = growth(q, j, b)[j]
            relaxed = growth(q, j, b, theta)[j]
            improved = growth(q, j, b, theta, affine=True)[j]
            assert relaxed < improved < homogeneous
            errors.append(np.abs(np.array([homogeneous, relaxed, improved])/expected-1))
        assert np.all(np.diff(errors, axis=0) < 0)
        assert max(errors[-1]) < .003
        residuals.append(max(errors[-1]))

    # Critical constants produce a cubic profile, not a higher power.
    for cap, factor in ((24, 2), (48, 4)):
        p = sqrt(.25+cap/factor)-.5
        close(p, 3)
        close(profile(p, 1e-5)*1e-15, 4/7)
        assert sqrt(.25+(cap+.01)/factor)-.5 > 3
    return max(residuals)


def critical_product():
    # t0=1, t=32 and mesh 1/j. The squared term in this illustrative
    # margin makes the limiting log product exactly integrable.
    target = 3*log(8)+log((1+log(16))/(1+log(2)))
    errors = []
    for j in (64, 512, 4096):
        m = 16*j
        r = np.arange(2*j, m, dtype=float)
        u = 1/(1+np.log(r/j))
        delta = 7*u+u**2
        q = 12+delta
        close(np.sqrt(.25+q)-.5, 3+u)
        close(np.sqrt(.25+q)-3.5, delta/(np.sqrt(12.25+delta)+3.5))
        a = 7*u
        remainder = a/7-(np.sqrt(12.25+a)-3.5)
        assert np.all((remainder >= 0) & (remainder <= a*a/343))
        theta = (m-r)/(m-r+1)
        trial = []
        for coeff in (q, theta*q):
            summand = 2*(r-1)/r**2*(np.sqrt(.25+coeff)-.5)
            trial.append(.5*np.log1p(summand).sum())
        errors.append(abs(np.array(trial)-target))
    assert np.all(np.diff(errors, axis=0) < 0)
    assert max(errors[-1]) < .003
    return max(errors[-1])


if __name__ == "__main__":
    print("Projected endpoint tests:", endpoint_tests())
    interior_tests()
    cases, error = oscillator_tests()
    print(f"Gaussian oscillator tests: {cases}, largest absolute energy error {error:.3g}")
    print(f"Maximum relative profile discrepancy at b=20000: {scalar_checks():.4g}")
    print(f"Critical log-product discrepancy at mesh 1/4096: {critical_product():.4g}")
    print("Conditional information, bridge Hessians, means and recursion checks passed.")
