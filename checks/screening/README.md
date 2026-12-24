# Checks for the screening comparison

These offline checks accompany [Screening and the dependence of Wilson string tension on the center character](../../notes/screening.tex). They use Python with assertions enabled. The two finite group transfer programs also require NumPy, and the weak-coupling test uses NumPy and SciPy. From the repository root run

```sh
python -B -X utf8 checks/screening/check_switch.py
python -B -X utf8 checks/screening/check_coefficients.py
python -B -X utf8 checks/screening/check_weak.py
python -B -X utf8 checks/screening/check_reflections.py
```

## Local change of source

`check_switch.py` uses the permutation group on three letters with the standard two-dimensional action at $\beta=\log 4$. There are two spatial loops on a single site, with a commutator plaquette, and seven time slices. The patch contains one of the two loops. All operators use orthonormal counting coordinates, including the Haar factors in their matrices.

The test constructs a nonzero endpoint of sign color, checks the one-step lower bound from the positive residual kernel and splits its propagated state into all three Fourier blocks. For each block it constructs a polar isometry into scalar functions and checks the zero-step and one-step inequalities. A separate calculation uses the local ratio formula directly. Omitting one spatial half-weight factor changes the selected matrix. Moving the block to auxiliary colors gives the constant eigenvalue times the block's one-step moment.

The calculation uses double precision and a fixed pseudorandom seed. The lower bound is approximately 0.112280458 for a one-step moment of 0.155299907. The combined one-step moment of the propagated state is approximately 0.030120868.

## Tensor degrees and center charge

`check_coefficients.py` uses integer multiplicities and rational arithmetic. At $\beta=4$ in $U(2)$ it checks the effect of multiplying a label by the spin-one, charge-zero representation. The integer spin index in the program is twice the physical spin. The defining representation and its dual have opposite central charges and restrict to the same fundamental representation on $SU(2)$. This gives the binomial count of choices times the $SU(2)$ multiplicity. The calculation includes tensor powers through degree 96, with upper tails bounded by geometric series. It verifies 1,189 allowed shifts and also checks small multiplicities by direct tensor recursion.

The second test uses the quaternion group $Q_8$ on a three-by-three square of vertices. Four radial links connect the root to four boundary midpoints. Each outer arc has two edges. For all 3,125 assignments of four midpoint irreducibles and one root irreducible the program checks whether the product of boundary center characters agrees with the root character. It constructs local labels for 1,684 matching choices. In 768 of these a fundamental loop around one square supplies the required additional character. The remaining 1,441 choices fail the center constraint.

## Weak-coupling bound

`check_weak.py` compares the spectral and derivative estimates on a two-term positive kernel on the circle. The density concentrates at a zero of order three of the fixed test function. At six couplings from 1 through 1,024 the smallest observed one-step ratio is about 0.25233, while the final normalized zero-step moment is about $1.2\times10^{-9}$. The script compares two quadrature grids, checks the weighted force inequality, and tests a high-frequency function outside the fixed coefficient space to illustrate why the space matters.

For $SU(2)$ the script also checks the low Casimir cutoff against modified Bessel functions and compares an ordered product of three exponentials with the exponential of their sum. These are floating-point checks of selected blocks.

## Three reflections

`check_reflections.py` uses the same permutation group and action as the first check. The box has two plaquettes per side in the two geometric directions of the Wilson square, with free boundaries, and a single periodic transverse edge at every vertex. The endpoint on this transverse loop is the oriented difference of the indicators of the two three-cycles. It transforms in the sign representation.

A horizontal tree gauge on each row reduces the row state space to 216 configurations. The one-step matrix sums 216 assignments of time links for each pair of rows. The code scales the Wilson weights by eight and uses bounded 64-bit integers for the one-step matrix, followed by Python integers for the contractions. It checks all three reflection inequalities before normalization. Dropping one time transport gives zero instead of the positive Wilson moment. The normalized sign Wilson loop is approximately 0.0179700662.

These finite calculations exercise the transfer identities, degree estimates and reflection geometry. They do not establish the local-source theorem, the large-volume limits, or the iteration over arbitrarily many shells. The one-cell periodic examples are tests of local formulas. They do not meet the growing-period hypothesis in the manuscript.
