# Directional purity

The [article](../../notes/purity.tex) requires two Wilson partition functions at identical coupling. These checks concern the consequences of the initial bound. They do not evaluate it for a weakly coupled four-dimensional Yang–Mills theory.

Run with assertions enabled. Both Python programs use only the standard library.

```sh
python -B -X utf8 constants.py
python -B -X utf8 examples.py
```

* `constants.py` proves the scalar inequalities by rational enclosures. It bounds logarithms by a convergent odd series after reduction to [1,2], exponentials at positive arguments by a Taylor polynomial with a geometric tail, and rational powers by integer comparisons. Floating point is used only to display diagnostics.
* `examples.py` tests the swap identity for a finite positive kernel with exact trace purity 7769/13778. It checks two-level comparisons on 3,000 numerical spectra, tests the density and thermal estimates on 216 boxes in a product of independent chains, and verifies rejection of two stricter rounded table entries. The chain model follows Proposition 17 in [Bhattacharjee et al.](https://doi.org/10.20944/preprints202611.1282.v1).

The [Lean file](../lean/Doubling.lean) proves a finite-list inequality and the short doubling recursion. See its [scope and reproduction notes](../lean/DOUBLING.md). The improved threshold 0.06439 requires the analytic change of aspect ratio. The rational enclosures for the constants in that argument are checked in Python.
