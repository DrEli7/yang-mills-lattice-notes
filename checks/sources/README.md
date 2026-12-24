# Reproducing the checks for static sources

The [research note](../../notes/sources.tex) concerns a rectangular Wilson loop with two external charges in lattice units. These scripts check particular algebraic and numerical steps. They do not certify a uniform estimate, a thermodynamic or continuum limit, or a vacuum mass gap.

Run the following from the repository root with Python, NumPy and SciPy installed. The checks run locally on the CPU and require no data files. A tested configuration uses Python 3.13.9, NumPy 2.3.5 and SciPy 1.16.3.

```sh
python -B checks/sources/check_strips.py
python -B checks/sources/check_cubes.py
python -B checks/sources/check_coulomb.py
python -B checks/sources/check_green.py
```

A successful run prints the diagnostic values and exits with status zero. Each script raises an exception if a required bound or identity fails. Small differences in floating-point residuals are expected.

## What to look for

- **Strip compression.** `check_strips.py` uses two parallel links with values in the seventh roots of unity. The transfer matrix has size 49. This finite example isolates the operator algebra in Section 2. It compares a direct Taylor expansion of the telescoping tilt through degree two with one compressed to five gauge types. The allowed error is `1e-12`. A negative control that keeps only the invariant type must give an error above `1e-4`. The script also checks that the phase mixes gauge types and tests the trace, Jensen and Schatten inequalities. The finite group lies outside the connected positive-dimensional hypothesis of the proposed theorem.
- **Local variation.** `check_cubes.py` samples SU(2) and SU(3) link variables on a cube with 27 vertices, using seed `5181 + d` for matrices of size `d`. It compares the two ordered products of three faces in the cube identity of Section 4, then differentiates links, plaquettes and the action in the tree frame. Paths from the center can traverse a link backwards. The script imports the cube geometry and matrix helpers from `check_coulomb.py`. The ordered product error must stay below `1e-11` and the derivative errors below `2e-6`.
- **Coulomb frame and time derivative.** `check_coulomb.py` uses seed `24122026` and a cube of the same size. It solves the anchored Coulomb equation near the identity and compares the differentiated equation with central differences. It also checks the Casimir constant, the sign of the commutator in the second variation, and the trace pairing in the time score. The tolerance is `2e-11` for the matrix and divergence identities and `2e-6` for finite differences.
- **Green functions and currents.** `check_green.py` uses two Fourier quadrature orders and tests `G3(0) - G3(1) = 1/6`. It computes the free-boundary current separately by a discrete cosine transform on boxes of radii 4, 8, 16 and 32, with separation one quarter of the radius. Heat-kernel quadrature supplies the values of the infinite-lattice Green function for a smooth cutoff. The script compares the potential at the two poles, the currents, the gradient energy and the weighted mixed term from Section 3. The last three columns give the maximum current error multiplied by the radius squared, the energy error multiplied by the radius, and the sum of the squared mixed coefficients divided by the squared spatial weights and multiplied by `1 + r`. The numerical cutoffs on these scaled quantities are regression thresholds for these four samples.

For the analytic issues that still require independent review, see Section 9 of the note.
