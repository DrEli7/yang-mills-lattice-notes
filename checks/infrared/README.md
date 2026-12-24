# Checks for center twists and local fields

Run from the repository root with assertions enabled.

```sh
python -B -X utf8 verify.py infrared
```

[The article](../../papers/infrared.pdf) distinguishes an ordinary periodic ensemble from a normalized sum over all center twists. The two calculations below check parts of the distinction.

## Binary totals

`binary.py` enumerates binary link configurations after setting a spanning tree to the identity. It computes the plaquette signs and ranges over all 64 possible twists. Every attainable curvature has 16 representatives in this gauge. A second calculation sums each time slice and its independent time links, with a twist implemented as a permutation in the trace. The two methods compare exact integers for four shapes and three weights.

A positive plaquette has weight `good` and a negative one has weight 1. To recover normalized integrals on a complex with $V$ vertices, divide the printed totals by $2^{4V}\,\mathrm{good}^{6V}$. The printed sum already includes division by $h=8$. The small periodic complexes use directions of length one or two, with one oriented cell for each base site and positive direction list. They check conventions and algebra. They do not meet the size requirements of the finite-volume criterion.

## Band and folding

`spectral.py` checks the constants with rational arithmetic and enumerates plane incidences for cyclic subgroups of orders one through five. It also exercises the tail estimates on 400 spectra and the folding inequality on 320 finite complex matrices with a fixed random seed. The scalar spectral data and matrices need not come from Wilson models. Equality in the one-dimensional folding example helps detect a missing normalization.

None of these calculations establishes the initial smallness condition at a fixed physical scale, the existence of a continuum construction or the analytic results of the cited manuscripts.
