"""Finite matrix checks for the opposite-slab charge estimate."""

from math import isclose

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O and with assertions enabled.")


def close(x, y):
    return isclose(x, y, rel_tol=4e-12, abs_tol=0)


def bounded(x, y):
    assert 0 <= x <= (1 + 4e-12)*y and np.isfinite(y), (x, y)


def schatten(matrix, p):
    singular = np.linalg.svd(matrix, compute_uv=False)
    return np.linalg.norm(singular, ord=p)


def moment(a, n, matrix, width):
    """Use the eigenbasis of A, including any zero eigenvalues."""
    assert n > 4*width > 0
    endpoints = []
    for f in (matrix, matrix.conj().T):
        gram = f @ f.conj().T
        endpoint = (a**(n-4*width)) @ np.sum(abs(gram)**2, axis=1)
        endpoints.append(endpoint)
        # Verify each orientation separately before taking the maximum.
        local = np.diag(a**(n/4-width)) @ f
        half = np.diag(a**(n/2-2*width)) @ gram
        fourth = schatten(local, 4)**4
        assert close(fourth, np.trace(half @ half).real)
        bounded(fourth, endpoint)
    return max(endpoints)**0.25


def check(a, n, w, q, x, y, charge, left, right):
    assert n % 2 == 0 and min(left, right) >= 0
    assert abs(left-right) <= 2 and left+right == n//2-w-q
    assert min(a) >= 0 and close(sum(a**n), 1)
    gap = n//2-w
    p = 1/(0.5-(2*w+4)/n)
    theta = 1-4*(2*w+4)/n
    assert 2 < p < 4 and close(1/p, theta/2+(1-theta)/4)
    h = (n/p-q)/2
    ends = n/4-w
    unused = (left-h, right-h, gap-2*ends)
    assert min(unused) > 0 and close(sum(unused)/n+1/p+2/4, 1)

    def power(t):
        return np.diag(a**t)

    def symmetric(t):
        heat = power((n/t-q)/2)
        return schatten(heat @ charge @ heat, t)

    mx = moment(a, n, x, w)
    my = moment(a, n, y.conj().T, w)
    mq = moment(a, n, charge, q)
    b2, bp, b4 = (symmetric(t) for t in (2, p, 4))
    weight = a**(n/2-q)
    assert close(b2*b2, weight @ (abs(charge)**2) @ weight)
    bounded(b4, mq)
    bounded(bp, b2**theta * b4**(1-theta))

    value = abs(np.trace(x @ power(left) @ charge @ power(right) @ y @ power(gap)))
    holder = schatten(power(ends) @ x, 4)*bp*schatten(y @ power(ends), 4)
    for t in unused:
        assert close(schatten(power(t), n/t), 1)
    bound = mx*my*b2**theta*mq**(1-theta)
    bounded(value, holder)
    bounded(holder, bound)
    return value, bound, mx*my*b2


def examples():
    rng = np.random.default_rng(1729)
    count = 0
    for n, w, q in ((26, 1, 1), (32, 1, 3), (48, 3, 2), (66, 5, 4), (120, 2, 3)):
        for masses in ([1, 0, 0], [1, 1, 1], [3, 2, 1, 0], [7, 2, 1, 0.001, 0]):
            a = (np.array(masses)/sum(masses))**(1/n)
            dim = len(a)

            def draw():
                return rng.normal(size=(dim, dim)) + 1j*rng.normal(size=(dim, dim))

            split = n//2-w-q
            for left in range((split-1)//2, split//2+2):
                right = split-left
                if abs(left-right) > 2:
                    continue
                x, y, charge = draw(), draw(), draw()
                for u, v, z in ((x, y, charge), (x, x.conj().T, charge-charge.conj().T)):
                    check(a, n, w, q, u, v, z, left, right)
                zero = np.zeros_like(x)
                if a[-1] == 0:
                    # The insertion can be nonzero while its B2 norm vanishes.
                    null = zero.copy()
                    null[-1, 0] = 1
                    assert check(a, n, w, q, x, y, null, left, right)[:2] == (0, 0)
                    count += 1
                assert check(a, n, w, q, x, y, zero, left, right)[:2] == (0, 0)
                # Empty slabs give equality in every factor.
                u, z = np.diag(a**w), np.diag(a**q)
                value, bound, _ = check(a, n, w, q, u, u, z, left, right)
                assert close(value, 1) and close(bound, 1)
                count += 4
    return count


def check_exponent_loss():
    # A matrix unit visits the small eigenvalue for exactly 'left' steps.
    # Replacing the interpolated charge norm by B2 alone loses the bound.
    n, w, q = 64, 3, 1
    a = np.array([1., 0.5]) / (1+0.5**n)**(1/n)
    x = np.array([[0., 1.], [0., 0.]])
    y = np.diag([1., 0.])
    left = right = (n//2-w-q)//2
    value, bound, naive = check(a, n, w, q, x, y, x.T, left, right)
    assert close(value, a[0]**(right+n//2-w)*a[1]**left)
    assert 2*naive < value < bound


if __name__ == "__main__":
    cases = examples()
    check_exponent_loss()
    print(f"{cases} finite charge estimates and one failed B2-only shortcut checked.")
