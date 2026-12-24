# Checks for endpoint cancellation

Run the following commands from the repository root with the Python dependencies in [requirements.txt](../../requirements.txt).

```sh
python -B -X utf8 checks/moments/check_paths.py
python -B -X utf8 checks/moments/check_polar.py
python -B -X utf8 checks/moments/check_frames.py
python -B -X utf8 checks/moments/check_tree.py
```

- `check_paths.py` enumerates the planar endpoint laws at dyadic widths 1, 2 and 4. It computes the conditional overlap and its second moment by direct pair comparison, verifies the squared single-link formula, tests both choices for the terminal direction, and checks the two halves with unequal segment lengths. The output columns give width, terminal sign, path count, mean overlap, connector contribution, maximum conditional mean and maximum conditional second moment. It also samples paths at different depths with both sign choices at each anchor and checks the charging of overlaps to the deeper node. The counts are finite regression cases.
- `check_polar.py` verifies Bernstein-to-power conversion and clipping inequalities with rational arithmetic. It checks matrix covariance under singular-value decomposition, polar tangents, and centered differences in dimensions 2, 3 and 5. An exact scalar product example tests the shared-coordinate factor in the Leibniz estimate.
- `check_frames.py` uses two adjacent segments and common endpoint profiles. It verifies cancellation of all first derivatives in the shared region of a flat configuration, detects a deliberately reversed sign, and compares frozen-frame derivatives with differences off the group at a perturbed configuration. It also tests the inverse-purity comparison on 5,070 finite rational spectra. It imports helpers from the other two files.

- `check_tree.py` compares the two labeled derivative partitions with the array of edge multiplicities by exact integer sums through order six, with at most three blocks on each side. It tests relative rotations and independent basis changes in binary trees through depth four, including a deliberately omitted adjoint. These finite matrices probe the local cancellation identity and do not verify any large-volume bound.

The fixed-seed matrix cases use NumPy and SciPy. None of the scripts samples a Wilson field. They leave the uniform analytic bounds, the transfer inequalities, the time limit and the continuum questions to the mathematical argument and its review.
