"""Two ways of computing rectangles for a finite group on a 2D torus."""

from itertools import product

import numpy as np
from numpy.linalg import matrix_power as power

if not __debug__:
    raise SystemExit("Run these checks without -O.")


def multiply(x, y):
    a, b, c = x
    d, e, f = y
    return ((a+(-1)**b*d) % 6, (b+e) % 2, (c+f) % 3)


def representation(x, k):
    a, b, c = x
    theta = np.pi*a*k/3
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
    return np.exp(2j*np.pi*c/3)*(rotation @ np.diag([1, (-1)**b]))


def norm(m):
    return np.max(np.abs(m))


# The order-12 dihedral group times the order-3 cyclic group.
elements = list(product(range(6), range(2), range(3)))
n = len(elements)
ids = np.arange(n)
mul = np.array([[elements.index(multiply(x, y)) for y in elements] for x in elements])
inv = np.argmin(mul, axis=1)
conjugate = mul[mul, inv[:, None]]
comm = mul[conjugate, inv[None, :]]
faithful = np.array([representation(x, 1) for x in elements])
probe = np.array([representation(x, 2) for x in elements])
char = probe.trace(axis1=1, axis2=2)/2
twist = [elements.index((a, 0, 0)) for a in (0, 3)]
center = [elements.index((a, 0, c)) for a in (0, 3) for c in range(3)]
assert norm(probe[twist]-np.eye(2)) < 1e-13
assert norm(probe[mul]-probe[:, None]@probe) < 1e-13
assert norm(faithful[mul]-faithful[:, None]@faithful) < 1e-13
assert norm(char.imag) > 0.8

# One spatial circle can be reduced to its total holonomy. Matrices are
# vectorized by rows, with the normalized Hilbert-Schmidt inner product.
eye = np.eye(n)
gauge = eye[conjugate].mean(axis=0)
source = sum(np.kron(eye[conjugate[i]], np.kron(s.conj().T, s.T))
             for i, s in enumerate(probe))/n
cut = eye[mul[twist]].mean(axis=0)
full = eye[mul[center]].mean(axis=0)
line = np.kron(eye, np.eye(2).reshape(-1, 1)/np.sqrt(2))
assert norm(source@line-line@gauge) < 1e-13
assert norm(source@source-source) < 1e-13
assert norm(line.conj().T@line-eye) < 1e-13


def two_faces(kernel, area, total):
    """Integrate the interior and exterior using independent handle variables."""
    inner = power(kernel, area)[0]
    outer = power(kernel, total-area)[0]
    weights = []
    for a in twist:
        flat_product = mul[inv[:, None, None], mul[a, comm][None, :, :]]
        weights.append(inner[:, None, None]*outer[flat_product])
    return n*np.array(weights).mean(axis=(0, 2, 3))


def source_transfer(kernel, x, r):
    # Gauge representative with open transports I and h. Two independent
    # face products i,b give f(i*b*h) probe(i), so b=i^{-1}j h^{-1}.
    first = power(kernel, r)[0]
    second = power(kernel, x-r)[0]
    step = np.zeros_like(source)
    for i, u in enumerate(probe):
        b = mul[inv[i], mul[ids[:, None], inv[None, :]]]
        step += np.kron(first[i]*second[b].T, np.kron(np.eye(2), u.T))
    unprojected = step@source
    restricted = unprojected@np.kron(cut, np.eye(4))
    assert norm(restricted-restricted.conj().T) < 1e-12
    assert norm(restricted@source-restricted) < 1e-12
    assert np.linalg.eigvalsh(restricted)[0] > -1e-12
    return restricted, unprojected


def electric(kernel, w, size):
    # Subtracting nearly identical total traces can erase the charged part.
    # Project BEFORE exponentiation, and check with the character formula.
    charged = kernel@gauge@(cut-full)
    eigen = np.linalg.eigvalsh(charged)
    assert min(eigen) > -1e-12
    trace = np.sum(eigen**size)
    # The A-invariant dihedral irreps use the trivial and sign
    # characters of the reflection and the frequency-two plane.
    reflection = np.array([(-1)**b for _, b, _ in elements])
    phase = np.array([np.exp(2j*np.pi*c/3) for _, _, c in elements])
    expected = 0.
    for dihedral in (np.ones(n), reflection, (char/phase).real):
        for k in (1, 2):
            number = w@(dihedral*phase**k)
            assert abs(number.imag) < 1e-13 and number.real > 0
            expected += number.real**size
    assert trace > 0 and abs(trace/expected-1) < 1e-10
    return trace


def check():
    errors, controls, rotations, margins = [], [], [], []
    for beta in (2., 5., 10.):
        w = np.exp(beta*(faithful.trace(axis1=1, axis2=2).real/2-1))
        w /= w.sum()
        kernel = w[mul[inv[:, None], ids[None, :]]]
        assert norm(kernel-kernel.T) < 1e-13
        for x, y in ((3, 3), (4, 5), (5, 5)):
            k = gauge@cut@power(kernel, x)
            rotated = gauge@cut@power(kernel, y)
            z0 = np.trace(power(k, y))
            z = electric(kernel, w, x*y)/z0
            assert abs(1-np.trace(full@power(rotated, x))/z0-z) < 1e-12
            if beta == 2. and x == 5:
                assert 0 < z < 1e-18
                print(f"Small projected defect at 5 by 5: {z:.9g}")
            assert 0 <= z <= 1
            for r in range(1, x//2+1):
                s, raw = source_transfer(kernel, x, r)
                winding = np.trace(power(s, y))/(4*z0)
                product_line = power(rotated, x-r)@np.diag(char)@power(rotated, r)
                reverse = np.trace(product_line@np.diag(char.conj()))/z0
                wrong = np.trace(product_line@np.diag(char))/z0
                controls.append([abs(winding-np.trace(power(raw, y))/(4*z0)),
                                 abs(winding-wrong)])
                rotations.append([abs(winding-reverse), abs(np.trace(power(rotated, x))/z0-1)])
                assert abs(winding.imag) < 1e-12 and winding.real > 0
                for t in range(1, y):
                    measure = two_faces(kernel, r*t, x*y)
                    loop = np.trace(power(k, y-t)@line.conj().T@power(s, t)@line)/z0
                    direct = (measure@char)/measure.sum()
                    errors.append([abs(measure.sum()/z0-1), abs(loop-direct), abs(loop.imag)])
                    margins.append([loop.real, (4*winding.real)**(t/y)-loop.real,
                                    2*z**(r/x)-winding.real])
    assert len(errors) == 54 and len(rotations) == 15
    assert np.max(errors) < 1e-12 and np.max(rotations) < 1e-12
    assert np.min(margins) > -1e-12
    assert np.min(np.max(controls, axis=0)) > .3
    print(f"{len(errors)} rectangles and {len(rotations)} source traces, "
          f"maximum discrepancies {np.max(errors):.3g} and {np.max(rotations):.3g}.")
    print("Controls omitting the cut or the conjugation:", np.max(controls, axis=0))


if __name__ == "__main__":
    check()
