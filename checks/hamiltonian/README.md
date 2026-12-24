# Reproducing the continuous-time SU(2) calculations

These checks accompany [the Hamiltonian note](../../notes/hamiltonian.tex).
The model has three spatial lattice directions, continuous time and a fixed
spatial spacing. The electric energy of a fundamental link is one. A label
`n` means spin `n/2`. The scripts do not construct a continuum theory.

Run the commands below from this directory with Python 3.11 or newer.
The rerun used Python 3.13.9 and NumPy 2.3.5. Only the two supplemental
checks in the NumPy section need third-party packages. Keep optimization
off and leave `PYTHONOPTIMIZE` unset. Several consistency checks rely on
assertions, and the series modules reject `-O`. The commands use local
CPU and memory without network access. The `-B` flag avoids bytecode files.

## Quick checks

```sh
python -B -X utf8 check_bounds.py
python -B -X utf8 certificate.py
python -B -X utf8 check_estimates.py
python -B -X utf8 check_cutoff.py
```

- **check_bounds.py** checks 1,089 ordered pairs of link labels through
  32, the Casimir and beta estimates, three torus geometries, the exact
  second-order matrix, the disjoint plaquette packing and the elementary
  majorants. It also rejects a
  square-root Casimir bound at labels 1 and 2, where the cost is 8/9.
- **certificate.py** reads the stored fractions, checks the ground-state
  and response bounds, the ten small two-link inequalities, the column
  support and symmetry constraints, the interval tests and both infinite
  series tail inequalities. It also checks the positive column masses
  and the path comparison for the fully symmetric branch. Decisions use
  exact integers, fractions and outward square-root bounds. Decimal
  diagnostics are approximate. Printed bracket integers are in units of
  10 to the power minus 14. At `t = 0.10` the final path penalty is about
  0.0088953844, below 1/112. This calculation assumes the stored tensor
  inputs. Use the longer runs below to regenerate them.
- **check_estimates.py** tests the finite geometry, spin counting,
  grade shifts, conjugation and cutoff examples. Some diagnostic checks
  use floating point. The one-circuit spectral enclosures use integer
  Sturm counts, rational bisection and a Schur complement bound. They
  apply to a single open four-link circuit only. The separate-link
  example uses exact fractions. At `t = 16` and `L = 6`, a maximum
  label of 52 gives a gap error bound below `2.90e-14`. The distinct
  total-label example uses a budget of 7,948 with error below `5.51e-14`.
- **check_cutoff.py** independently constructs pair bases by lowering
  highest-weight polynomials. It checks all weight vectors for incident
  labels through six, including both-leg and single-leg selection rules.
  It also tests the four-link raising norm and monotone corner counts
  for 4,726 local blocks with labels through three and 156,688 possible
  predecessor types. A free-word calculation checks the exterior
  Hamiltonian power identity through degree ten. These finite algebra
  checks accompany the proof of
  the cutoff asymptotics. They do not establish a uniform spectral gap.

## Regenerating the tensor inputs

```sh
python -B -X utf8 reproduce.py --case smoke
python -B -X utf8 reproduce.py --case response
python -B -X utf8 reproduce.py --case ground
```

The smoke test compares explicit and symmetry-averaged tensors through
fourth order, independent ways of summing the unmerged final multiplication
through fifth order, rooted and unrestricted band columns through fourth
order, and single-face coefficients through eighth order.

The response run builds the fixed-input response through fourth order
without the closed-list pruning, compares the second- and fourth-order
band matrices entry by entry, then compares `data/X.json`. The ground
run builds merged cubic orbits through sixth order and the three split
bounds at seventh order, then compares `data/ground.json`. Both commands
use exact equality of the stored rational data. Optional `--write DIR`
writes regenerated JSON to a specified directory instead of the final
reference comparison. Choose a fresh directory to keep the reference
files intact.

The band runs below reconstruct a full rational column for each even
order and compare every entry with its reference file. These commands
write no data files by default. Run them one at a time. Orders six and
eight and the two long reproduction runs can take substantial time and
memory. The eighth-order run has 2,996 symmetry representatives.

```sh
python -B -X utf8 check_band.py --order 2 --workers 1 --compare
python -B -X utf8 check_band.py --order 4 --workers 1 --compare
python -B -X utf8 check_band.py --order 6 --workers 1 --compare
python -B -X utf8 check_band.py --order 8 --workers 1 --compare
```

The optional `--output DIR` writes the resulting column to a directory.
The `--workers` setting controls local CPU processes. One is sufficient.
The slower command below disables the remaining-spin pruning for an
additional sixth-order comparison.

```sh
python -B -X utf8 check_band.py --order 6 --workers 1 --untrimmed --compare
```

The lower-level modules are `spin_series.py` for vertex polynomials and
couplings, `cubic_series.py` for orbit averaging, `last_order.py` for
the last unmerged product, `excited.py` for direct response columns, and
`rooted_band.py` for the closed lists of plaquettes.

### Data conventions

| File | Contents |
| --- | --- |
| `ground.json` | Merged orbit counts and upper bounds for the beta, Casimir and plaquette contributions through order six. The `split7` array gives the unmerged seventh-order bounds for splits 1+6, 2+5 and 3+4, including both orders. |
| `X.json` | Counts of nonzero response atoms and upper bounds on the weighted response norm divided by four. The zeroth entry records the input plaquette. |
| `K2.json`, `K4.json`, `K6.json`, `K8.json` | The input face is the plane of axes 0 and 1 at the origin. Each column entry stores three integer base coordinates, two ordered axis numbers, and a signed rational coefficient. The field `row` is the signed column sum, equal by transitivity to the row sum. The field `abs` is the absolute column sum. |

The rational columns have 13, 63, 173 and 367 nonzero entries, respectively.
The ground calculation uses even sides at least eight. The eighth-order
band calculation uses even sides at least ten. The support test checks
distance at most half the order in the shared-link graph of faces.

## Supplemental NumPy checks

```sh
python -B -X utf8 check_local.py
python -B -X utf8 haar_fourth.py
```

The first evaluates representation matrices and Lie derivatives on
noncommuting random SU(2) links. It covers 15 input pairs, 101 relative
placements and 233 coupled terms. This is a floating-point diagnostic.

The second starts from the original Hamiltonian and contracts fundamental
Haar tensors with checks on signed 64-bit intermediate sums. It recovers
the fourth-order gap coefficient `-12097402853/150678528000` at sides
8, 10, 12 and 14. There is no comparable independent Hamiltonian calculation
at sixth or eighth order. Removing pruning or reproducing a saved file
still shares the spin-network implementation.

## Interpreting the results

The stored computations cover the logarithmic ground state through order
six with a seventh-order upper bound, the invariant-subspace response
through order four, and the effective band through order eight. Higher
orders enter through scalar inequalities. The tests do not mechanically
verify the infinite-order arguments, domain questions, changes of volume
or continuum physics. The separate-link cutoff asymptotic holds at a
fixed positive coupling. For absolute level tolerance `exp(-s)` in a
fixed window including the vacuum, it uses `x = s + log(3 L^3)` and
leading label `x / (4 log x)` as `x` grows. The proof of the lower
bound sums energy increments from disjoint plaquettes. The constants in
that proof depend on the coupling. A lower bound for the vacuum energy
error gives no lower bound for a difference of ordered energy errors.
