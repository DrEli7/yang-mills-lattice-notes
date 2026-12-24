# Checks for the neutral weak-coupling bound

The programs accompany [A vanishing screening bound for center-neutral Wilson probes](../../notes/neutral.tex). They are deterministic, need no gauge-field data and run offline. Use Python with assertions enabled and NumPy. Run the following commands from the repository root.

```sh
python -B -X utf8 checks/neutral/check_frame.py
python -B -X utf8 checks/neutral/check_variations.py
python -B -X utf8 checks/neutral/check_maxwell.py
```

## Spatial geometry

`check_frame.py` enumerates three choices of spatial dimension and length scale, with three rectangular loops per starting point. The profile sums on the signed top edges form exactly $-L$ times the identity. The script uses integer coordinates and rational probabilities to check the stem and rectangle edge counts. It also verifies the common-offset rounding rule for positive and negative coordinates through grid spacing 64. Independent rounding fails the same disagreement bound on selected pairs.

## Noncommuting rotations

`check_variations.py` uses the three Pauli generators multiplied by $i$ on a spatial plane plus time with $L=2$. It enumerates the dyadic transport choices for each changed link. On a flat field the shifted and scaled frame is a diagonal matrix with coefficient $\sin(\alpha L)/(\alpha L)$ for step size $\alpha=0.063$. The field with noncommuting link matrices uses a fixed pseudorandom seed.

The program checks that the generators of all 135 active link rotations stay unchanged under the transformation and that changing the sign recovers the original links. On 270 incident plaquettes it compares the cyclic product formula with the directly changed face, checks the second derivative by centered differences, and tests a bound proportional to the mismatch of parallel generators. Reversing the product of the two exponentials produces a discrepancy above $10^{-7}$ in at least one trace. These calculations use double precision.

## Discrete Maxwell calculation

`check_maxwell.py` computes the forward exterior derivative, its adjoint and the inverse lattice Laplacian with the zero mode removed on small periodic grids in dimensions three and four. It compares the variance from the exact-form projection to the Fourier multiplier formula. The time difference agrees after projection with a spatial-difference test on the time-space faces. A separate randomly chosen exact field checks the pairing and its sign.

The script uses smooth periodic test profiles and double precision. It checks identities at four fixed grid sizes. It does not extrapolate the printed moments to the infinite lattice.

## Scope

The computations address the signs, finite geometry, noncommutative matrix products and lattice Fourier conventions. They do not verify the general relative-entropy comparison, the infinite-volume estimates, or the external-source comparison needed for the static potential. None of the scripts performs a continuum extrapolation.
