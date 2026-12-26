# Spectral support checks

Run `python -B -X utf8 verify.py shell` at the repository root. Both
scripts need the Python standard library with assertions enabled.

* `check_chart.py` checks 2,145 chart points and 125 curves at fixed real
  momentum. It evaluates the determinant by an independent difference
  quotient, follows the vertical path by bisection and compares the endpoint
  with the massive free lattice dispersion. The strip identity is checked
  at 4,225 integer pairs, including a control for treating the two diagonal
  frequencies as independent strips before the change of coordinates.
* `check_support.py` checks the Taylor-radius margins with rational arithmetic,
  the exponent lost in successive three-circles inequalities, sums of two
  shell points, and the free dispersion at successively smaller masses.
  A two-atom example detects an invalid use of independent invariant phases.

The checks concern the geometry and constants in [the paper](../../papers/shell.pdf).
They do not prove the analytic continuation or give spectral weights of
renormalized fields.
