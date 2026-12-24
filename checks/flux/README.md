# Finite checks for the electric-flux note

These scripts accompany [the English manuscript](../../notes/flux.tex).
Run from the repository root with Python assertions enabled. The tested
versions are CPython 3.13.9 and NumPy 2.3.5. The scripts work offline and
use fixed seeds for all numerical samples.

```sh
python -B -X utf8 checks/flux/check_features.py
python -B -X utf8 checks/flux/check_paths.py
python -B -X utf8 checks/flux/check_marked.py
python -B -X utf8 checks/flux/check_spectral.py
python -B -X utf8 checks/flux/check_blocks.py
python -B -X utf8 checks/flux/check_heights.py
```

| Script | What it exercises |
| --- | --- |
| `check_features.py` | Exact rational Gaussian differentiation in two real coordinates. Compares a direct polynomial commutator with its derivative formula. Through Taylor degree six, checks the two feature signs, cancellation and minimum inverse powers of beta. |
| `check_paths.py` | Enumerates planar and three-dimensional paths, including 16,384 paths with two transverse heights. Tests simplicity, cut crossings, projection by rectangles and conditional overlap. Checks scalar polar inequalities with rationals, then matrix reversal, numerical directional derivatives and weighted reflection. |
| `check_marked.py` | Expands a scalar path polynomial with one shared edge and two alternatives. Checks the one-slot derivative and the bound obtained by marking two distinct pairs of slots, coefficient by coefficient in inverse beta. |
| `check_spectral.py` | Constructs a 32-state gauge quotient for a small three-dimensional Z2 example. Checks exact convexity and infrared inequalities, numerical sector quotients and the counting bound for the thermal defect. A separate cyclic model tests endpoint compression and Schatten norms. A one-link circle kernel checks the imaginary shift, and a grid of complex numbers checks both angular maps. Evaluates the shell bound for every even spatial side from 4 to 1,024. |
| `check_blocks.py` | Uses synthetic matrix kernels with two or three internal dimensions. Distinguishes positive operator order from pointwise complete positivity, compares the one-block expectation with the compressed trace and checks 620 cyclic words, including empty and nonempty final intervals. |
| `check_heights.py` | Computes the path occupation probabilities for five widths of the endpoint interval. Enumerates the scalar paths of a reflection-symmetric transfer example and checks the sum of height-resolved winding squares. Tests the unnormalized injection, the three-factor grouping at the final interval, 464 Schatten comparisons and 264 cyclic words. |

The negative controls include an invalid fan width, a projection that
removes needed endpoint characters and an odd number of extra transfer
steps for which the operator comparison fails.

These finite exercises do not establish the uniform bounds in path
length, moment order, coupling or volume. The small Z2 example has a
different dimension and smaller periods than the theorem. The synthetic
transfer kernels test matrix inequalities without modeling the full
lattice measure. No script infers a continuum limit or a mass gap.
