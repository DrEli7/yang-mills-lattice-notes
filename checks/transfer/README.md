# Strong-coupling transfer expansion

The [article](../../notes/transfer.tex) concerns the four-dimensional isotropic SU(2) Wilson measure. Its series variable is `u = I₂(β)/I₁(β)`. The table gives the regular parts of the masses after removing `-4 log u`. This convention is specific to this paper.

## Fast verification

Run from this directory with Python 3.11 or newer. These commands use only the standard library. Keep assertions enabled. A complete computation was run with CPython 3.13.9.

```sh
python -B verify.py
python -B verify.py --geometry
```

The first command reconstructs the derivative contributions from the spatial rows, the regular eigenvalues from consecutive time ratios, and both negative logarithms. It checks the known coefficients through degree eight, the Bessel recursions and the rational inequalities used in the article. The second adds two geometric enumerations through spatial order eighteen and compares the canonical multisets. It can take several minutes.

## Alternative expansion to order twelve

Run `python -B alt12.py` in this directory. It expands in β/2, forms the spatial logarithm using the total Euler derivative and marks the endpoints by differentiation. The calculation directly rebuilds the first seven slab rows through degree twelve. The remaining two rows vanish at that order by the degree bound. It compares both consecutive covariance ratios and the mass coefficients to the recorded fractions. It shares the spatial supports, free-edge restriction, link integrations and cut factorization with the main computation.

## Full recomputation

Use a fresh output directory. The signed and nonnegative enumerations are different calculations.

```sh
python -B compute.py --order 16 --jobs 2 --dual --output fresh
python -B verify.py --compared fresh
python -B envelope.py --order 14 --output fresh/positive14.json
python -B -c "import json, pathlib as p; read=lambda f:json.loads(p.Path(f).read_text()); assert read('fresh/positive14.json')==read('data/positive14.json')"
```

The signed computation can require several gigabytes and hours of CPU time. Use `--jobs 1` for one worker. For a smaller comparison replace 16 with 12 or 14 and use a different output directory. The `--compared` option compares each reconstructed slab entry through the recomputed order. As a separate short test, `python -B by_edge.py 10` compares the two contraction methods at a lower order.

## What each file contains

- `support.py` enumerates the spatial supports. `verify.py` also uses a separate recursion that closes odd edges.
- `moments.py` and `couplings.py` use local spin couplings. `by_edge.py` integrates along an edge across time and contracts the magnetic indices at its vertices. The procedures share the requested paths and the Bessel coefficients.
- `formal.py` supplies rational polynomial operations. `renewal.py` implements the slab logarithm, the cut constraint and the root recurrence. `compute.py` runs the slabs.
- `data/n0.json` through `data/n8.json` store spatial contributions, channel coefficients and evaluation counts. `data/series.json` contains the signed series. `data/shapes.json` summarizes the geometric counts.
- `envelope.py` computes bounds with nonnegative coefficients before grouping different endpoint positions. `data/positive14.json` contains these majorants. The four terms in the displacement regression have signed sum −8 and sum of absolute values 24. The positive recursion gives 120.

The order-sixteen run made 13,690,691 temporal evaluations including repeated calls. Both integration orders agreed on every returned degree table and 5,116,188 were nonempty. A fresh order-fourteen computation gave 424,554 evaluations, with 173,811 nonempty, and the same coefficients through that order. The fast checks read the recorded evaluation counts. Only a dual recomputation repeats the individual comparisons.

The finite computations share the analytic cut convention. They do not certify the convergence estimates, the spectral completeness argument, or the continuum theory.
