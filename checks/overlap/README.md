# Checks for the static spectrum comparison

These programs accompany [The straight Wilson line and the local static spectrum](../../notes/overlap.tex). They use Python and NumPy, with no network access or data files. From the repository root run

```sh
python -B -X utf8 checks/overlap/check_cuts.py
python -B -X utf8 checks/overlap/check_time.py
```

Both programs require assertions. The examples use the noncommutative group of permutations of three letters. For the action in the standard two-dimensional representation at $\beta=\log4$, eight times the Wilson weight is 8 on the identity, 2 on a transposition and 1 on a three-cycle.

## Layer elimination and spatial cuts

`check_cuts.py` uses counting measure and these integer weights. It takes the three-dimensional permutation representation as the probe. The scaled convolution eigenvalues are 4, 7 and 16. The program checks its polynomial identity and inverse using integers. Eigenvalue checks also use double precision.

- The two-link layer tests check 864 identities with both choices of whether to absorb the first pieces of the long lines. The reflected integral acts on reversed links. Removing the time transports or forgetting the reversal changes the selected examples.
- The cut tests use eight fixed-seed examples, each with 36 choices of the two endpoint labels. They compare the replacement at a shared wall with the original integral after clearing denominators. At a cut through links they check a relative quadratic bound. The far cut uses either a constant kernel or another copy of the group convolution.

The half amplitudes in these cut tests are matrices chosen to exercise the kernel identities. They need not come from a physical ensemble. The larger integer contractions use Python integers to avoid overflow.

## Time slabs and a support restriction

`check_time.py` uses the two-dimensional standard representation for the probe as well as the action. It works on a two-dimensional torus with time period eight. A spatial tree on each slice reduces that slice to one holonomy. A second calculation sums the four plaquette weights directly on rings of length four.

For six pairs of spatial period and separation, the program compares the slab trace with the sum over the endpoint time links. There are 1,296 pairs of histories at zero delay and 46,656 triples at delay one. Individual zero-delay histories are checked before summing, since a wrong reversal can nearly cancel in the total. The test also checks log convexity and the cylinder transfer eigenvectors.

On the ring of length seven with separation four, the opposite three-link arc has a larger transfer eigenvalue than the straight four-link arc. It passes through the far spatial cut and therefore falls outside the finite-cylinder support condition. See Section 7 of the article.

These finite tests do not validate the general compact-group approximation, passage to infinite volume, or any estimate for a continuum theory.
