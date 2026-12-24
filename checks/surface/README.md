# Ordered Wilson surface

The [English manuscript](../../notes/surface.tex) studies the fundamental SU(2) action with prescribed exterior links on a tube. The local signs are measured on its lower wall. The generator resamples overlapping blocks while fixing their complements.

## Reproduce

From the repository root, with assertions enabled and NumPy installed, run

```sh
python -B -X utf8 checks/surface/check_surface.py
```

The tested environment used CPython 3.13.9 and NumPy 2.3.5. The script is offline and uses seed 647520. It rejects optimized Python.

## What is checked

- Rational inequalities for the scalar angles and the two polarizations. The period-four pattern has cosine lists `(1,0,-1)` and `(1,-1,1)` on a reference cell. Their endpoint-weighted squared norms are 1 and 2.
- A finite Newton calculation with the angle fixed to zero at depth 16. The first two angles are approximately 0.2972986033 and 0.03001683092. The proof uses estimates on the infinite minimizing sequence.
- The endpoint correction, the nonnegative decomposition and cyclic symmetry on seven-layer cells with randomly chosen SU(2) links. On 24 three-layer variations, a direct finite difference is compared to the explicit sum of squares. Exact finite rotations of two modes are also tested numerically.
- Link orientations, sharing weights and reflections. A direct plaquette enumeration on an 8 by 8 by 8 periodic surface with three counted layers agrees with the sum over 256 cells after transport along the normal links. The two joining directions are checked with noncommuting matrices.
- The three-dimensional interface construction, including small components and nonseparating walls on tori of side lengths `L,L,L/2`. On the latter the individual wall areas reach the winding threshold in the corresponding direction. The script also tests the reflected-mark identity on all 65,536 markings of a four by four torus and checks sample block covers for separation of the two slabs.

## Scope

These finite checks target the formulas and geometric conventions used in the proof. They do not validate the compactness and perturbation arguments, the comparison of partition functions, the probabilistic tail bounds or the infinite-volume Gibbs limits. The sample exterior amplitude in the code is used only to check orientations and identities. The manuscript gives no numerical entrance threshold for the amplitude or inverse coupling.

The physical mass gap for a periodic vacuum is outside the scope of this example.
