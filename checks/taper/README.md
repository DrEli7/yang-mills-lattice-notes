# Tests of a state with diagonal reflection positivity

Run in the repository root with `python -B -X utf8 verify.py taper`.

## Moving the center

`check_entropy.py` sums the absolute discrete Laplacian of the radial coupling for five radii and the four half-grid offsets. It reports the sum multiplied by the logarithm of the radius. The bulk term omits the two annuli of width two and includes an extra squared radius. The bounds in the script are checks at these particular parameters.

For the group of order two on an open planar square, fix the vertical links and the bottom horizontal links to the identity. One can recover the remaining links from the plaquette signs one row at a time. Thus the signs under the reference law are independent fair signs. Face reweighting preserves independence. This allows a comparison between Bernoulli relative entropies and the action difference under unit shifts. A zero collar makes the shifted normalizers identical. The script also checks the overlap of the square roots of the two laws for the reflection through links. The new sign probabilities differ from the arithmetic mean.

## Two cuts of the same square

`check_reflect.py` enumerates all 7,776 assignments in a spanning-tree gauge on an open S3 cube. The embedding is the permutation representation in dimension three. For $\beta=3\log 2$, the integer weight of a face is two to the number of fixed letters, up to a common factor. The probe is the two-dimensional standard representation. A direct link and a detour provide six trial functions including linear combinations with complex coefficients.

The code checks both reflected norms after each cut, the bare loop and the fourth moment. Each trial is also tested after rescaling to a contraction. The sums use integer or complex arithmetic with integer coordinates and a magnitude check, followed by rational comparisons. A changed gauge detects a missing adjoint. A single-face test compares 49 entries of a bilinear form with arbitrary endpoints before and after gauge projection. The answer changes if the projection is omitted.

Neither program establishes the estimates at arbitrary radii, the limiting conditional laws or the static-source comparison.
