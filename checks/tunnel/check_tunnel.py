"""Finite checks for the SU(2) fixed-cube level and tunnelling argument.

These checks use SO(3) holonomies, quaternions, rooted coordinates, and
Gaussian integrals. They do not certify a limiting theorem or its constants.
"""

from itertools import combinations, product
from math import exp, pi, sqrt

import numpy as np
from numpy.linalg import eigvalsh, norm
from scipy.special import roots_hermitenorm


if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def close(x, y, tol=3e-10):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def qexp(x):
    r = norm(x, axis=-1, keepdims=True)
    return np.concatenate((np.cos(r), np.sinc(r / pi)*x), axis=-1)


def inv(q):
    return q * np.array([1., -1., -1., -1.])


def mul(q, p):
    a, x = q[..., :1], q[..., 1:]
    b, y = p[..., :1], p[..., 1:]
    return np.concatenate((a*b - (x*y).sum(-1, keepdims=True),
                           a*y + b*x + np.cross(x, y)), axis=-1)


def faces(x, step):
    out = []
    for i, j in combinations(range(3), 2):
        a = mul(x[:, i], x[step[:, i], j])
        b = mul(x[:, j], x[step[:, j], i])
        out.append(mul(a, inv(b)))
    return np.array(out)


def action(x, step):
    return .5*norm(faces(x, step)-np.array([1., 0., 0., 0.]))**2


def geometry(side):
    sites = np.array(list(product(range(side), repeat=3)))
    ids = np.arange(side**3).reshape([side]*3)
    step = np.array([np.roll(ids,-1,j).ravel() for j in range(3)]).T
    return sites, step


def incidence(step):
    v = len(step)
    gradient = np.eye(v)[step]-np.eye(v)[:, None, :]
    gradient = gradient.reshape(3*v, v)
    curl = np.zeros((3*v, 3*v), dtype=int)
    for row, (i, j) in enumerate(combinations(range(3), 2)):
        for a, (b, c) in enumerate(step[:, [i, j]]):
            curl[row*v+a, [3*a+i, 3*b+j, 3*c+i, 3*a+j]] = [1, 1, -1, -1]
    close(curl@gradient, 0)
    lap = eigvalsh(gradient.T@gradient)
    e, basis = np.linalg.eigh(curl.T@curl)
    close(e[e > 1e-8], np.repeat(lap[1:], 2))
    # A constant spatial field is normalized by sqrt(V), once per direction.
    means = np.tile(np.eye(3), (v, 1))/sqrt(v)
    fast = basis[:, e > 1e-8]
    sl = np.column_stack([means, fast])
    close(sl.T@sl, np.eye(2*v+1))
    close(gradient.T@sl, 0)
    return gradient[:, 1:], fast, sl


def barrier():
    checks = 0
    for side in (3, 4, 5):
        sites, step = geometry(side)
        n = len(sites)
        k = 2*pi*sites/side
        for theta in (0., .32, pi/2, pi):
            # A seam holonomy exp(i theta) rotates adjoint colors by 2 theta.
            c, s = np.cos(2*theta), np.sin(2*theta)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            current = np.zeros((3*n, 3*n))
            for x in range(n):
                for i, y in enumerate(step[x]):
                    g = rot if i == 0 and sites[x, 0] == side-1 else np.eye(3)
                    current[3*x:3*x+3, 3*y:3*y+3] += g
            ev = eigvalsh(6*np.eye(3*n)-current-current.T)
            free = (2-2*np.cos(k)).sum(axis=1)
            theory = np.concatenate([
                (2-2*np.cos(k+[t/side,0,0])).sum(axis=1)
                for t in (0, 2*theta, -2*theta)
            ])
            close(ev, np.sort(theory))
            for m in (1, 3, 9):
                factors = 1/(2-2*np.cos(pi*(2*np.arange(m)+1)/(2*m)))
                loss = 0.
                for factor in factors:
                    diff = np.log1p(factor*ev).sum()-3*np.log1p(factor*free).sum()
                    bound = 4*np.sin(theta)**2/(side*10**side)
                    assert diff >= bound-2e-10
                    if theta == pi:
                        # A central seam has no adjoint barrier.
                        close(diff, 0)
                    loss += diff
                def walks(modes):
                    omega = np.arccosh(1+np.maximum(0, modes)/2)
                    return np.log(np.cosh(m*omega)).sum()
                close(loss, walks(ev)-3*walks(free))
                checks += 1
    return checks


def gauge_tangent(q, step):
    n = len(q)
    cols = np.zeros((n, 3, 4, n, 3))
    x = np.arange(n)
    for i in range(3):
        for color, b in enumerate(np.eye(4)[1:]):
            cols[x,i,:,x,color] = mul(b,q[:,i])
            cols[x,i,:,step[:,i],color] = -mul(q[:,i], b)
    return cols[:,:,:,1:,:].reshape(12*n, -1)


def tangent_exp(x, sl):
    # Analytic differential of quaternion exp, one 4-by-3 block per edge.
    y = x.reshape(-1, 3)
    r = norm(y, axis=1)
    unit = y/r[:, None]
    b = np.sinc(r/pi)
    d = np.empty((len(y), 4, 3))
    d[:,0,:] = -np.sin(r[:,None])*unit
    d[:,1:,:] = (b[:,None,None]*np.eye(3)
                 + (np.cos(r)-b)[:,None,None]*unit[:,:,None]*unit[:,None,:])
    return np.einsum("eab,ej->eajb", d, sl).reshape(4*len(y), -1)


def chart(step, grad, sl, rng):
    v = len(step)
    shape = (v,3,3)
    x, y = [(sl@rng.normal(size=(sl.shape[1],3))).reshape(shape) for _ in range(2)]
    x, y = x/norm(x), y/norm(y)
    logdet0 = 3*np.linalg.slogdet(grad.T@grad)[1]
    readings = []
    for t in (.08,.04,.02,.01):
        q, p = qexp(t*x), qexp(t*y)
        w = gauge_tangent(p,step)
        m = np.column_stack((w, tangent_exp(t*y, sl)))
        assert m.shape == (12*v, 9*v)
        assert w.shape == (12*v, 3*(v-1))
        readings.append([
            abs(np.linalg.slogdet(m.T@m)[1]-logdet0),
            abs(np.linalg.slogdet(w.T@w)[1]-logdet0),
            norm(w.T@(q-p).ravel()),
            abs(norm(q-p)**2/t**2-norm(x-y)**2),
        ])
    readings = np.array(readings)
    # Every displayed relative error is quadratic; an ambient gradient
    # direction substituted for x should destroy the third cancellation.
    assert np.all(readings[1:]/readings[:-1] < .27)
    bad = (grad@rng.normal(size=(grad.shape[1],3))).reshape(shape)
    bad /= norm(bad)
    assert norm(w.T@(qexp(t*bad)-p).ravel()) > 10*readings[-1,2]
    return len(readings)


def quartic(u, v):
    return 2*sum(norm(np.cross(u[i], u[j]))**2
                 for i, j in combinations(range(3),2))/v


def coords(step, fast, rng):
    v = len(step)
    for _ in range(5):
        u = rng.normal(size=(3,3))
        b = (fast@rng.normal(size=(fast.shape[1],3))).reshape(v,3,3)
        b /= norm(b)
        homogeneous = np.broadcast_to(u/sqrt(v), (v,3,3))
        sig = np.sinc(norm(u,axis=1)/(pi*sqrt(v)))
        close(action(qexp(homogeneous),step), quartic(u*sig[:,None],v))
        d = 2e-5
        ap, am = [action(qexp(homogeneous+t*b),step) for t in (d, -d)]
        close((ap-am)/(2*d), 0, 1e-8)
        # Direct 9-dimensional scaling; V^(1/6) dilates space and V^(-1/3)
        # multiplies both terms in the Hamiltonian.
        close(quartic(u*v**(1/6), v), v**(-1/3)*quartic(u,1))
        errors = []
        for epsilon in (.2,.1,.05,.025):
            h = epsilon**1.5
            energy = action(qexp(epsilon*homogeneous),step)/(h*h*epsilon)
            errors.append(abs(energy-quartic(u,v)))
        assert max(np.array(errors[1:])/errors[:-1]) < .26
    return 5

def seam_paths(sites, step, rng):
    side = max(sites[:,0])+1
    crossings = sites == side-1
    zeta = np.array(list(product((-1,1),repeat=3)))
    mask = list(product((0,1),repeat=3))
    chars = np.stack([np.prod(zeta**e,axis=1) for e in mask],axis=1)
    np.testing.assert_array_equal(chars.T@chars, 8*np.eye(8, dtype=int))
    count = 0
    for sigma in zeta:
        field = np.ones((len(sites),3,1))*np.array([1.,0.,0.,0.])
        theta = rng.uniform(0, pi/2, (3,1))
        direction = rng.normal(size=(3,3))
        direction /= norm(direction,axis=1)[:,None]
        last = np.inf
        for t in np.linspace(1,0,13):
            hol = sigma[:,None]*qexp(t*theta*direction)
            for i in range(3):
                field[crossings[:,i],i] = hol[i]
            cost = action(field,step)
            expect = 2*side*sum(norm(np.cross(hol[i,1:], hol[j,1:]))**2
                                for i,j in combinations(range(3),2))
            close(cost,expect)
            assert cost <= last + 1e-11
            last = cost
            # A straight winding through the root in each direction.
            for i in range(3):
                x = 0
                period = np.array([1.,0.,0.,0.])
                for _ in range(side):
                    period = mul(period,field[x,i])
                    x = step[x,i]
                close(period,hol[i])
                assert int(np.sign(period[0])) == sigma[i]
            count += 1
        close(last, 0)
    return count


def oscillator():
    z, p = roots_hermitenorm(240)
    p /= sqrt(2*pi)
    n = 0
    for mu in (.01,.15,.7,2.,6.,12.):
        omega = np.arccosh(1+mu/2)
        def ground(x):
            return np.exp(-np.sinh(omega)*x*x/2)
        for a in (-1.1,0.,.45,1.):
            lhs = exp(-mu*a*a/4)*p@(np.exp(-mu*(z+a)**2/4)*ground(z+a))
            close(lhs, exp(-omega/2)*ground(a))
            n += 1
    # Slow convolution multiplier and the factor 1/2 in the kinetic term.
    for momentum in (.35, 1.5, 2.8):
        errors = []
        for r in (.1, .05, .025):
            val = (1-p@np.cos(sqrt(r)*momentum*z))/r
            errors.append(abs(val-.5*momentum**2))
        assert max(np.array(errors[1:])/errors[:-1]) < .56
    return n


def counting(rng):
    # Moving-frame metric on the six invariant packet coordinates.
    # Include three infinitesimal frame rotations as independent columns.
    cases = 0
    a, b, c = np.eye(3)
    for t in (16., 256., 65536.):
        scale = t**.25
        while scale <= t:
            width = sqrt(t)/scale
            close((scale*sqrt(t))**3*(width*sqrt(t))**3, t**4.5)
            quad = np.array([
                1.25*scale*a, .73*scale*a + 1.5*width*b,
                .84*scale*a + .4*width*b + .27*width*c
            ])
            assert quartic(quad, 1) <= 64*t
            columns = []
            for i, axis in [(0,a), (1,a), (2,a), (1,b), (2,b), (2,c)]:
                offset = np.zeros((3,3))
                offset[i] = axis
                columns.append(offset.ravel())
            for axis in np.eye(3):
                columns.append(np.cross(axis,quad).ravel())
            mat = np.array(columns).T
            close(abs(np.linalg.det(mat)), quad[0,0]**2*quad[1,1], 1e-9)
            # The angular frame itself may have a large derivative,
            # but the first six inverse rows must be uniformly bounded.
            assert norm(np.linalg.inv(mat)[:6], axis=1).max() < 5
            scale *= 2
            cases += 1
    for _ in range(80):
        u = rng.normal(size=(3,3))
        u = u[np.argsort(-norm(u, axis=1))]
        r = norm(u[0])
        axis = u[0]/r
        s = norm(np.cross(u[1:], axis), axis=1).max()
        g = rng.normal(size=4)
        g /= norm(g)
        v = g[1:]
        disp = norm(mul(mul(g,np.column_stack((np.zeros(3),u))),inv(g))
                    -np.column_stack((np.zeros(3),u)))**2
        close(disp, 4*norm(np.cross(v,u))**2)
        bound = r*r*norm(np.cross(v,axis))**2+s*s*(v@axis)**2
        assert disp >= (4/3)*bound-1e-12
    for t in (1., 16., 4096.):
        # Exact integral of r^2 min(r,sqrt(t)/r)^3 on [0,t]
        # and independent integration in the logarithmic radial variable.
        radius = t**.25
        iz = (radius**6)/6
        upper = np.linspace(np.log(radius), np.log(t), 161)
        rr = np.exp(upper)
        val = iz+np.trapezoid((rr*np.minimum(rr,sqrt(t)/rr))**3, upper)
        close(t**3*val, t**4.5*(1/6+.75*np.log(t)))
    return cases


if __name__ == "__main__":
    rng = np.random.default_rng(5897)
    sites, step = geometry(3)
    grad, fast, sl = incidence(step)
    print("Adjoint determinant comparisons:", barrier())
    print("Rooted chart scales:", chart(step, grad, sl, rng))
    print("Quartic and mean-zero checks:", coords(step, fast, rng))
    print("Seam contractions:", seam_paths(sites, step, rng))
    print("Gaussian eigenfunction evaluations:", oscillator())
    print("Moving-frame packet scales:", counting(rng))
