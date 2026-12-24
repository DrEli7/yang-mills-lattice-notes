# Finite checks for fixed plaquette correlations

The [research draft](../../notes/plaquette.tex) studies a spatial plaquette at two times in four-dimensional Wilson lattice gauge theory. These checks exercise specific algebraic identities, numerical constants and scale comparisons. The uniform probability bounds and the limiting arguments still require mathematical review.

Run the following from the repository root. A tested environment used Python 3.13.9, NumPy 2.3.5 and SciPy 1.16.3. No network, external data, GPU or files produced by another check are needed.

```sh
python -B checks/plaquette/check_free.py
python -B checks/plaquette/check_group.py
python -B checks/plaquette/check_strips.py
python -B checks/plaquette/check_rectangles.py
python -B checks/plaquette/check_chains.py
python -B checks/plaquette/check_powers.py
```

[checks.txt](checks.txt) contains one run, with the script name inserted before each block. A failed check raises an exception. Floating-point residuals may vary across platforms.

## Numerical calculations

- **Free projection and time kernel** in `check_free.py` use NumPy. An independent implementation of forward exterior and adjoint differences on a periodic grid of side 20 removes the constant Fourier mode and checks the Hodge decomposition, exact and coexact projections, shell cancellation, an inner product and the diagonal. The maximum residual must be at most `2e-12`. The infinite-lattice time integral is evaluated in one octant, split according to the largest coordinate, using Gauss–Legendre orders 96 and 144. The two estimates of the scaled integral must differ by less than `4e-10`. At distance 128 the scaled value must be within `1e-4` of `1/pi^2`. The estimated leakage in the energy-band argument must be below 0.35.
- **Moving frame and variations** in `check_group.py` use NumPy and SciPy with seed 20261224. The open four-dimensional box has 81 vertices, 216 edges, 216 faces and 96 elementary cubes. For each of U(1), SU(2) and SU(3), a five-point central difference checks the edge, curvature and action derivatives, including paths that traverse tree edges backwards. Ordered products check the cube identity. Further tests check the projection of a product and the vanishing color contractions. The tolerances are `2e-7` for derivative residuals and `3e-12` for cube and color residuals. These are finite matrix samples without Gibbs sampling.

## Exact calculations

- **Transported strips** in `check_strips.py` use the standard library. On a box of side five, all 24 coordinate orders are tested by free reduction of directed edge words. Each positive and negative step, the tree condition, incidence multiplicity, row length and preservation of the first coordinate are checked. The slice inequality is also evaluated on nonnegative integer weights.
- **Rectangle telescope** in `check_rectangles.py` uses the standard library. Each unit-step exchange is checked as a free-word identity in both axis orders and all sign combinations. The 576 rectangles also test the number of runs in the paths, unique coverage of the faces, the perimeter and a rational upper bound on the planar sum of the edge-speed kernel. An open word must be rejected by the face routine.
- **Finite inverse and diagonal expansion** in `check_chains.py` use NumPy object arrays with Python integers and seed 7359. Small abstract matrix blocks test the finite recursion and its marked derivative against direct polynomial coefficients. Free kernels preserve color and each first-order block is a cross product. The test checks the vanished linear diagonal and all four quadratic terms. Each individual omission must change a diagonal coefficient. These abstract matrices isolate the algebra without modeling the spatial kernel estimates.
- **Scale comparisons** in `check_powers.py` use rational arithmetic from the standard library. The first part preserves the coarser fixed-power checks for the range `0 < sigma <= 1/4` with `b >= S^(3/2 + sigma)`. The second divides each displayed representative error by its target and tracks powers of `rho`, `S` and `log(2S)` in the logarithmic window. It allows any fixed logarithm only in the presence of a strictly negative residual power of `S`. It must reject two estimates with an extra logarithm, the unprocessed local error and an attempt to absorb a pure inverse power of `S` into a quantity proportional to arbitrarily small `rho`.

The two additional logarithmic estimates to review in the draft are the differentiated outer kernel and the higher differentiated outputs in the diagonal variation. The arithmetic checks start from the stated bounds. They cannot establish the analytic estimates that lead to them.
