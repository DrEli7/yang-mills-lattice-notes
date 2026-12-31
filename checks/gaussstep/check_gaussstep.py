"""Finite endpoint and real Gaussian quadrature tests.

No Yang--Mills continuum bound is inferred. Here the endpoint space has
counting measure and the bridge lives on a real line. The diffusion tests
use the Gaussian itself, not a discrete surrogate for its derivative.
"""

from math import exp, log, sqrt, tanh

import numpy as np
from numpy.linalg import eigvalsh, matrix_power, solve
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_hermitenorm


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def close(left, right, tol=2e-10):
    np.testing.assert_allclose(left, right, atol=tol, rtol=tol)


def divergence(p, q):
    return (p*np.log(p/q)).sum()


def trial(x, v, tau, n, *, integrate=False):
    root = np.sqrt(v)
    k = np.exp(-((x-x[:, None])**2)/(2*tau))*np.outer(root, root)
    vals, vec = np.linalg.eigh(k)
    vec = vec[:, ::-1]
    vals = vals[::-1]
    lam = vals[0]
    m = n//2
    def step(j):
        return matrix_power(k, j)
    def z(j):
        return step(j).trace()
    def excess(j):
        return log(z(j))-j*log(lam)
    p = np.diag(step(n))/z(n)
    u, a, b = step(m), step(m-1), step(m+1)
    triple = k[:, :, None]*a[None, :, :]*u[:, None, :]/z(n)
    close(triple.sum(axis=(0, 1)), p)
    p0, p1 = triple.sum(axis=1), triple.sum(axis=0)
    close(p0, u*u/z(n))
    close(p1, a*b/z(n))
    assert min(divergence(p0, np.outer(p,p)),
               divergence(p1, np.outer(p,p))) >= excess(n)-1e-14
    delta = excess(n-2)-excess(n)
    h = a*a/z(n-2)
    row = None
    for idx, w in enumerate((np.sqrt(p), abs(vec[:, 0]),
                             np.sqrt(np.mean(vec**2, axis=1)))):
        kw = k@w
        rw = kw/w
        transfer = k/np.sqrt(np.outer(rw, rw))
        constraint = (p*np.log(lam/rw)).sum()
        trace = np.trace(matrix_power(transfer, n))
        assert log(trace) >= excess(n)+n*constraint-1e-12
        if idx < 2:
            assert constraint >= -1e-13
        if idx == 1:
            close(log(trace), excess(n))
        q = k*w[None, :]/kw[:, None]
        cf = divergence(triple, p0[:, None, :]*q[:, :, None])
        cb = divergence(triple, p1[None, :, :]*q.T[:, :, None])
        close(cf+cb+divergence(p1,h)+2*constraint, delta)
        if idx == 0:
            row = w, kw, cf, cb

    for j in range(1,len(x)+1):
        weight = np.sqrt(np.mean(vec[:, :j]**2, axis=1))
        rw = (k@weight)/weight
        ev = eigvalsh(k/np.sqrt(np.outer(rw,rw)))[::-1]
        assert sum(np.log(ev[:j])) >= sum(np.log(vals[:j]/lam))-2e-11
    if not integrate:
        return

    w, kw, cf, cb = row
    pi = w*kw/(w@kw)
    tvals, eig = np.linalg.eigh(k/np.sqrt(np.outer(kw/w,kw/w)))
    eigen = eig[:, ::-1]/np.sqrt(pi[:, None])
    tvals = tvals[::-1]
    refpair = k*np.outer(w,w)/(w@kw)
    nq, nw = roots_hermitenorm(512)
    nw /= sqrt(2*np.pi)
    law = (triple[:, :, None, :]*nw[None, None, :, None]).reshape(-1,len(x))
    base = (refpair[:, :, None]*nw).ravel()

    def quantities(s):
        zz = ((1-s)*x[:, None, None]+s*x[None, :, None]
              +sqrt(tau*s*(1-s))*nq).ravel()

        def posterior(d):
            score = -(zz[:,None]-x)**2/(2*tau*d)
            weight = np.exp(score-score.max(1)[:,None])*root*w
            return weight/weight.sum(1)[:,None]
        j, l = posterior(s), posterior(1-s)
        jp = j*(x[None,:]-(j@x)[:,None])/(tau*s)
        lp = l*(x[None,:]-(l@x)[:,None])/(tau*(1-s))
        gu, gw = u/w[:,None], a/w[:,None]
        lu, lw = j@gu, l@gw
        first, second = (jp@gu)/lu, (lp@gw)/lw
        log_ratio = np.log(lu*lw*(w@kw)/(z(n)*p))
        entropy = (law*log_ratio).sum()
        ca = .5*tau*(law*first**2).sum()
        cc = .5*tau*(law*second**2).sum()
        fisher = tau*(law*(first+second)**2).sum()
        av, avder = j@eigen, jp@eigen
        gram = (av.T*base)@av
        form = tau*(avder.T*base)@avder
        rates = np.array([np.trace(solve(gram[:i,:i],form[:i,:i]))
                          for i in range(1,len(x)+1)])
        relative = np.exp(log_ratio)
        post = relative*p
        norm = post.sum(axis=1)[:, None]
        post /= norm
        information = (law*(log_ratio - np.log(norm))).sum()
        first -= (first*post).sum(1)[:, None]
        second -= (second*post).sum(1)[:, None]
        ider = .5*tau*(law*(second**2-first**2)).sum()
        actual = tau*(law*(first+second)**2).sum()
        assert actual <= fisher+1e-11
        assert information >= excess(n)-delta/2-1e-10
        return gram, form, np.r_[ca, cc, entropy, fisher, rates, information, ider, actual]

    for s in (.16, .43, .65, .85):
        d = 1e-5
        gram, q, arr = quantities(s)
        gm, _, minus = quantities(s-d)
        gp, _, plus = quantities(s+d)
        close((gp-gm)/(2*d), -q, 3e-7)
        close((plus[2]-minus[2])/(2*d), arr[1]-arr[0], 2e-8)
        close((plus[-3]-minus[-3])/(2*d), arr[-2], 2e-8)
        assert eigvalsh(gram).min() > 0
        for theta in (-1, -.4, 0, .56, 1):
            assert (1+theta)*arr[0]+(1-theta)*arr[1] >= (
                (1-theta**2)*arr[3]/4-1e-14)

    # Compress the quadrature mesh near both singular endpoint laws.
    grid, weights = leggauss(24)
    cuts = [0, .02, .08, .25, .5, .75, .92, .98, 1]
    total = np.zeros(7+len(x))
    rho = 0.
    rho_actual = 0.
    for left, right in zip(cuts, cuts[1:]):
        for t, scale in zip(grid, weights):
            s = left + (right-left)*(1+t)/2
            ds = scale*(right-left)/2
            arr = quantities(s)[2]
            total += arr*ds
            rho += ds*arr[3]/(2*arr[2])
            rho_actual += ds*arr[-1]/(2*arr[-3])
    close(total[:2], [cb, cf], 3e-7)
    close(total[4:-3], -2*np.cumsum(np.log(tvals)), 3e-6)
    assert 2*tanh(rho/4)*excess(n) <= delta+1e-10
    assert 2*tanh(rho_actual/4)*excess(n) <= delta+1e-10
    avg = total[-1]/(2*total[-3])
    assert 2*avg*excess(n)/(4+avg) <= delta+1e-10
    print(f"Thermal weight Y({n})={excess(n):.9g}, drop={delta:.9g}, "
          f"conditional costs={cf+cb:.9g}, integrated rho={rho:.9g}")


def sharp():
    z, weight = leggauss(140)
    s = (z+1)/2
    for r in (.01, .08, .17, .83, .9999):
        v = 1+s*(1-s)*(1-r)**2/r
        close(weight@((1-r*r)/(r*v))/2, -2*log(r))
    for power in (2, 4, 11):
        n = 50000
        c = 13
        log_decay = sum(log(1+2*tanh(c/(4*k)))
                        for k in range(n+2,power*n+1,2))
        close(exp(-log_decay), power**(-c/4), 3e-5)


if __name__ == "__main__":
    for period in (6, 8, 12):
        for tau in (.4, .9, 2.1):
            trial(np.array([-2., -.9, .3, .9, 1.7]),
                  np.array([.75, 1.12, .95, .55, .89]), tau, period)
    trial(np.array([-.85, .12, 1.15]), np.array([.92, 1.07, .88]),
          .6, 6, integrate=True)
    sharp()
    print("Endpoint, trace, Gram, entropy, interpolation and scaling checks passed.")
