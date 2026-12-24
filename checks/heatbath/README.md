# Reproducing the heat-bath bounds

The [heat-bath manuscript](../../notes/heatbath.tex) gives the analytic reductions. Three rational certificates cover the finite inequalities for the face and transfer gaps. The first two give alternative estimates through 0.57 and 0.60 without the sharp Lipschitz bound or the three-link comparison. The third uses those estimates on tilted spheres to reach 0.63. All three share some arithmetic routines, so their agreement cannot independently validate those routines.

## Arithmetic checks

Use Python 3.10 or newer with assertions enabled. These scripts use only the standard library. From the repository root run

```sh
python -B checks/heatbath/certify_face.py
python -B checks/heatbath/certify_extension.py
python -B checks/heatbath/certify_mixed.py
```

Each command must finish with exit status zero. The scripts reject `-O` or an active `PYTHONOPTIMIZE` setting that removes assertions. They require no network, data files, random seeds, or working-directory configuration. The `-B` flag avoids writing bytecode into this directory.

* `certify_face.py` checks the ordered layer norms and nine rows from 0.10 through 0.57. In the final row the four searches visit 4,257, 1,279, 603 and 347 nodes, including internal nodes. The corner determinant is bounded below by 0.0000743. The last lines include

  ```text
  g_face >= 3337/4000 g_box >= 11/2000 transfer mass > 37/1000
  All rational inequalities passed.
  ```

* `certify_extension.py` imports the common outward bounds and uses the directional estimate and minimum-field subdivision at 0.60. It checks the two Poincaré comparison identities by exact interpolation and covers five rectangles, visiting 761, 4,045, 6,517, 2,771 and 465 nodes. The expected final lines are

  ```text
  Field bins 120 minimum reserve >= 0.000112227 in bin 90
  beta <= 3/5 p <= 833/5000 face gap >= 4169/5000 heat-bath gap >= 7/2500
  Transfer mass > 13/500 and 6p < 1
  ```

  Bin numbering starts at zero. Bin 90 corresponds to minimum field length in the closed interval [2.25, 2.275]. The uniform conditional correlation cap is 0.1666. The conversion to transfer mass also uses the ordered layer norm check in the first script.

* `certify_mixed.py` reuses the Bessel and moment enclosures from the first script and the directional estimate from the second. It checks a three-link prior against a single tilted sphere through 0.63. The smallest Bernstein coefficient across four bands is at least 0.001264471. The further normalization has `Z >= 0.873397208` and `|Z0/Z - 1| < 0.006`. The resulting covariance factor is at most 0.264.

  For each row it covers the three remaining harmonic bounds, then checks 7,260 ordered pairs of bins. The indices below are for the shortest external field and the individual field, respectively, among 120 bins numbered from zero. The transfer conversion uses the first script's ordered layer norms and the uniform conditional bound `p = b/4`.

  | Maximum coupling | Nodes for q, r, s | Minimizing bin pair | Determinant reserve ≥ | Face gap ≥ | Heat-bath gap ≥ | Transfer mass > |
  |---:|:---|:---:|---:|---:|---:|---:|
  | 0.60 | 4045, 6517, 2771 | (117, 119) | 0.000039434 | 0.848 | 0.088 | 0.164 |
  | 0.625 | 3145, 5603, 1597 | (99, 119) | 0.000223161 | 0.836 | 0.016 | 0.067 |
  | 0.63 | 3177, 17537, 2447 | (96, 119) | 0.000024240 | 0.834 | 0.004 | 0.033 |

In all three calculations an unresolved rectangle at the maximum subdivision depth raises an error. The continuous enclosures include harmonic tails. The scripts use rational numbers, outward rounding and integer square roots. Printed lower bounds on determinant margins are rounded down.

## Separate finite checks

```sh
python -B checks/heatbath/check_layer.py
lean -DwarningAsError=true checks/lean/Schur.lean
```

* [check_layer.py](check_layer.py) uses the Python standard library. It checks the radial comparison identities for the sharp covariance lemma, the endpoint of the separate area-law estimate and 16 exact examples of the five-spin variance identity. At 0.70 the script obtains `6P = 4099413787/4099686820`. That endpoint concerns rectangular loops for homogeneous coupling and a fixed axis pair in a subsequential periodic limit. No transfer gap or uniqueness at 0.70 follows from this test.
* [Schur.lean](../lean/Schur.lean) formalizes the scalar Schur argument under its block hypotheses and the nine basic numerical rows through 0.57. See the [Lean instructions](../lean/README.md) for the version and coverage. The interval searches and the two extensions beyond 0.57 remain outside this formalization.

## Optional geometry checks

With NumPy available, run

```sh
python -B checks/heatbath/check_geometry.py
```

This script enumerates co-plaquette neighbors, color classes and the support reached by ordered updates on sample tori. On a time period of 64 the spatial reach after successive full sweeps is 3, 5, …, 31. The other tests check the one-dimensional weight overlaps for even lengths 6 through 128 at three periods each, then four-dimensional tensor overlaps for even lengths 6 through 24 at the shortest stated period. The weight tests use floating-point arithmetic and tolerances. They supplement the analytic geometry argument.

## Scope

These scripts do not test the analytic reduction, reflection reconstruction or infinite-volume limits. They do not compute the weighted finite-box spectra at weak coupling. The conclusions concern the fixed-spacing four-dimensional Wilson model with gauge group SU(2). The continuum Yang–Mills problem remains open within this approach.
