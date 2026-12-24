# Checks for counting low transfer energies

Run the four programs from the repository root with assertions enabled. They use the standard library and NumPy.

```sh
python -B -X utf8 checks/sharper/check_geometry.py
python -B -X utf8 checks/sharper/check_gaussian.py
python -B -X utf8 checks/sharper/check_moments.py
python -B -X utf8 checks/sharper/check_spectrum.py
```

## Geometry and Gaussian factors

The geometry program enumerates 16,899 signed integer runs with their maximal aligned dyadic intervals. It checks the full stage schedule for the powers of two from 16 through 131,072 without enumerating all their paths. A smaller model with four displacement classes before doubling tracks 3,338 blocks. A block used at a fixed parent determines the displacement up to at most two choices. In the test, every standard child belongs to at most one aligned block of a specified size and orientation. The program compares exact sums of overlaps of translates with the corresponding folded squared norms. Allowing unaligned blocks violates the multiplicity test.

The Gaussian program verifies 288 rational square completions. It constructs the coordinate-cutoff coefficient matrix in two independent ways for two input coordinates. One calculation directly expands the full exponential after completing the square. The other shifts the truncated background using monomials of the perturbation. Exact Schur complements test matrices of orders 9, 16, 25 and 36. Changing the sign of the leading form fails the positivity check.

For a separate control with 2,048 coordinates, a total-degree truncation in each argument can be negative on the permitted cube. The program checks six odd orders. It also checks the weighted graph allocation on overlapping inputs, including redistribution of part of the reserved precision and a linear average.

## Prediction and transfer spectra

The moments program computes exact conditional prediction errors for 108 finite laws with two independent halves. It checks the squared-distance variance decomposition and the increase in the ratio of the second moment to the squared mean under the chosen test. Opposite signs with deterministically coupled halves show what can happen without independence. Further checks compare Taylor coefficients, weighted derivative sums and endpoint orders of the polynomial on singular values. The matrix tensor and phase identities use floating-point arithmetic.

The spectrum program tests the arithmetic margins at $a=1/18$, 2,425 rational thermal prefixes with smaller appended weights and twelve finite Fourier models of translated differences. It checks the projection bound by numerical orthogonalization. Appending a larger weight gives a control in which purity increases.

These programs exercise finite identities, arithmetic and failure cases. They cannot check every scale, prove the large-parameter estimates or establish a continuum limit.
