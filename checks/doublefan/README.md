# Checks for paired transverse steps

From the repository root, run Python with assertions enabled.

```sh
python -B -X utf8 checks/doublefan/check_doublefan.py
```

The program uses integers and exact rational numbers throughout. It has no external dependencies.

## Reduced model

A scale ratio of 64, four folding classes and eight length classes allow explicit computation of a two-level traversal profile. Each arm has two stages of four and eight columns, with the last row uniform on rows one and two. The script enumerates the 18 equally probable choices of the last row and two switch positions. It checks connectivity, even switches, the two equal child steps, reflection of positive link bases, invalid inputs and support at both ends.

The length grid has spacing $s/(2q)$ while rows move by multiples of $s/q$. The script checks the two resulting summation identities, including collisions of residue classes. The three end pieces move by $\eta,\eta,2\eta$. Using the first displacement for the last piece fails the translation test for every nonzero displacement in this example. The two children meeting at the intermediate height both contribute to two tangent links. Keeping the full traversal counts gives 125428 distinct raw links for the standard two-level segment.

For both orders of the axes, the script checks all four side labels independently on each cell shape. In 256 arrangements the half-cell profiles agree under a reflection normal to the fixed $x$ coordinate, with the required side changes on $y$-parallel segments. Each side change uses a reflection with the same normal. These calculations test the geometry alone.

## First level of the stated schedule

With $u=2$, the full schedule has $b=65536$, $q=4096$ and largest row 32. The script enumerates the switch marginals on each stage, folds rows modulo $B/2=8$, and counts both parities of transverse links. The exact first-level cost is

$$
U_1=\frac{537372595250347}{265280940933120},
$$

which lies strictly between 2 and 3. This level has no displacement average. Subsequent levels use both the doubled row spacing and the averaging factor of one half.

The reduced model has a different schedule and its costs are regression values. Neither finite calculation proves the uniform asymptotic estimates, reflection inequalities for a gauge measure, or a mass gap.
