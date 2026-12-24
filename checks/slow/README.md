# Slow modes and the reflected spectrum

These finite checks accompany [the manuscript](../../notes/slow.tex).
Run from the repository root. The script uses the standard library and
was tested with CPython 3.13.9.

```sh
python -B checks/slow/check_slow.py
```

The program uses assertions and refuses optimized Python. It writes no data.

| Calculation | Scope |
| --- | --- |
| Block geometry | Periods with 6, 8 or 12 block steps. The last merge on a periodic axis has two buffers. Fractional cuts are also tested when they fall between fine sites. |
| Weighted energy | The derivative identity and positivity of commuting pairs on all 4,096 configurations of a 12-spin Ising ring. Expectations use exact rational weights. |
| Exchange and information | Eight finite joint laws. Tests include the exchanged likelihood ratio, the conditional projection identity and the multiplicative form of Bayes' rule for a tag. Nearly identical bits illustrate the difference between forward information and exchange. |
| Ring moments | 186 exact Fourier polynomial tests modulo `z^N - 1`, including both endpoints of the moment interval. The cosine grid spacing check uses floating point. |
| Temporal filters | Exact forward and backward shift calculations and reversal of each filter polynomial in the reflected term. |
| Frequency bands | Numerical quadrature against the Poisson kernel and the small-threshold asymptotic for a quadratic sector bound. |
| Gaussian paths | 2,496 exact evaluations of the cyclic inverse equation. Pairs of rational coefficients represent the quadratic relation for the decaying root. |

The tests isolate identities that enter the proofs. They do not infer
a spectral gap from sampled frequencies, check the analytic limiting
arguments or establish the hypotheses for any Wilson scaling trajectory.
In particular, a low-rank cutoff heat bath and a gap in physical time
are distinct questions.
