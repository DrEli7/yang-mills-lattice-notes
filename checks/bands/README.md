# Finite checks for low transfer bands

Run the following command from the repository root. Only the Python standard library is used.

```sh
python -B -X utf8 checks/bands/check_bands.py
```

The script evaluates both inverse images of the diagonal map at 2,050 points in the complex strips. It checks the threshold at zero tangential frequency and detects a value beyond the threshold.

Additional examples check the binomial approximations on separated real intervals, a complex amplification polynomial and the regularized ratio of two shifts. Changing the slope to a value above one interchanges the predicted sides of the separator. Rational arithmetic checks Lagrange interpolation and its remainder on a rational test function.

A final example draws two factors with the same invariant component. Two independent component draws would incorrectly add the transfer value `1/15` in the example. The two-point model only tests the conditioning step.

These exercises accompany [the note](../../notes/bands.tex). They do not establish the operator results, detect a mass gap in any particular model or prove a continuum construction.
