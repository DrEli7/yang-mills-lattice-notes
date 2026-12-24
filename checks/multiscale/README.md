# Finite checks for the multiscale line construction

Run the two scripts from the repository root with Python 3.10 or later.
They use the standard library and fixed random seeds. Both scripts reject
optimized Python mode because the checks rely on assertions.

```sh
python -B -X utf8 checks/multiscale/check_paths.py
python -B -X utf8 checks/multiscale/check_analysis.py
```

The arguments and notation are in [the English manuscript](../../notes/multiscale.tex).
The finite checks below do not establish uniform estimates, convergence
of lattice laws, overlap with the straight Wilson line or a continuum gap.

## Paths, walls and periods

`check_paths.py` enumerates the rational breakpoints of the random
slope for the selected scales. The 528 paths include both displacement
signs and the extreme grid shifts. For each path it checks reflection
symmetry, admissible edge lengths, support clearance, absence of repeated
vertices and the signed boundary obtained by summing grid cells.
The signed sum checks incidence. The manuscript uses a separate ordered
deformation for products of noncommuting matrices.

The edge probabilities are rational. The script also prints two sample
ratios rounded to four decimal places. These divide the squared norm by
the logarithm of the scale factor and the mixed row norm by its square
root, respectively. Their numerical cutoffs are regression checks on
the specified samples.

The two torus geometries use half-periods 3, 6, 9 and 12 and wall offsets
0, 1 and 4. The script classifies 466,560 faces, checks that each tilted
crossing plaquette splits into reflected arcs, and finds 2,880 moved wall
vertices on the ordinary tori. This distinction matters for reflection
positivity. On the ordinary torus the opposite wall is translated by half
a period. At zero coupling for the two-element group, the difference of
two exchanged tangential plaquettes gives reflection form −2. The script
checks all 256 assignments of their eight links. The analogous link
difference is also checked. In the tilted quotient, the wall vertices
are fixed pointwise. The variance argument in the paper uses ordinary
coordinate walls.

A final check covers the choice of dyadic length, divisibility by the
center subgroup order and the unoccupied length of a transfer slab.
For the rectangular extension the script partitions the winding bonds
at 316 even and odd periods. It tests 512 triples of signed quaternion
units to check the ordering of the factors when the odd seam is gauged
to the identity.

## Derivatives, conditional laws and spectra

`check_analysis.py` uses rational arithmetic except for square roots
in the displaced-row estimate. It covers the following finite cases.

| Quantity | Examples |
| --- | ---: |
| Product derivative bounds with a distinguished link | 128 |
| Displaced row averages and mixed norms | 12 |
| Singular-value loss after polar correction | 455 |
| Binomial Taylor coefficients in two bases | 2,020 |
| Pairs of low and high binomial thresholds | 9 |
| Conditional variance and one-half prediction | 80 |
| Translation phases on finite cyclic lattices | 1,188 |
| Binary odd-seam factorizations | 16 |
| Gaussian exponent identities for the seam | 400 |
| Variance and scale exponents | 20 |
| Decreasing thermal weights added to inverse purity | 250 |
| Two-link conditional projections in a binary model | 64 |
| Time-trace identities for the generated transfer space | 144 |
| Paired finite-period correlation kernels | 895 |
| Discrete spectral measures meeting a first-moment threshold | 61 |
| Weight estimates after removal of the unit atom | 27 |

The odd-seam check uses a binary Wilson weight with
`exp(-2 beta) = 3/5`. It explicitly sums over a two-valued shared
variable. The continuous version in the proof follows by completing the
square and integrating the Gaussian. The layer prediction test solves a
two-link convolution problem exactly in the binary group and checks
that the conditional mean of the residual vanishes. The last checks
include spectral measures with an atom at transfer eigenvalue one and
verify the separate estimates on the remaining weight.
