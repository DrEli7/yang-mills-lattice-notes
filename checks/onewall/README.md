# Finite checks for one-direction comparisons

The [article](../../notes/onewall.tex) uses a [chosen Wilson state](../../notes/taper.tex),
[paired transverse steps](../../notes/doublefan.tex) and
[Gaussian transfer estimates](../../notes/packet.tex). The scripts use
only the standard library. Run them from the repository root under
Python 3.10 or newer with assertions enabled.

```sh
python -B -X utf8 checks/onewall/check_grid.py
python -B -X utf8 checks/onewall/check_prediction.py
```

## Grids and marked pairs

`check_grid.py` checks integer stage lengths and bounds for dyadic
parameters from $u=2^4$ through $u=2^{64}$. On a reduced grid it
folds an artificial nonnegative link profile and evaluates the
cross term between the two orientations. Only the end strips
contribute. Extending the transverse support by one lattice unit
violates this support condition.

The script also checks the triangular row probabilities, projected
intervals of marked children through seven levels and the starting
residues of the regular children. In 120 examples it verifies the
reflection of the paired steps, including when the marked side is
vertical. Substituting a path through the baseline for each elevated
pair gives an ordered word. Only adjacent inverse steps with matching
labels and marks can cancel. The resulting baseline must agree for
all tested row choices and displacements. A deliberately reversed
mark breaks the horizontal reflection identity.

## Prediction and precision

`check_prediction.py` uses exact rational arithmetic. It checks
conditional prediction on independent halves, including an example
that attains the factor two, and 18 scalar wall examples covering
both small and large defect means. It also checks the diagonal
placement, the Cauchy inequality for a rank-one reflection form,
dyadic window identities for geometric correlations and the
coverage of all 12 ordered pairs of axes.

The last calculation assigns different Gaussian precisions to
vertices of finite graphs with shared inputs. It solves the
two-input linear system in each of 30 cases and checks the split,
the input caps, the weighted Cauchy identity and a failure of the
budget for an oversized precision.

These tests cover finite identities, support conventions and selected
numerical inequalities. They cannot establish the uniform estimates
in the article, the infinite-volume construction or a continuum
mass gap.
