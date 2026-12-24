# Two transverse directions and central twists

The [manuscript](../../notes/vortex.tex) derives bounds from an initial partition-function inequality. Run these checks in the repository root.

```sh
python -B -X utf8 checks/vortex/check_tube.py
python -B -X utf8 checks/vortex/check_color.py
python -B -X utf8 checks/vortex/check_binary.py
```

## Scalar estimates

The first script uses Python fractions throughout the comparisons. It checks the rational doubling constants at the upper endpoint, bounds the pressure excess by backward iteration starting at scale 128, and propagates two different thermal errors at each of the first four transverse extensions. It uses an exponential series with a geometric upper bound on the tail. It also checks the starting inequalities for all later scales, including the time of order $N^2/T$ in the ordinary electric-band bound. Float conversion is confined to display.

## Color indices and central cuts

The second script uses NumPy. It works on a two-dimensional torus for the dihedral group of order 12 times the cyclic group of order three. The action uses the faithful dihedral plane representation times the complex character of the cyclic factor. The probe doubles the dihedral rotation frequency. This makes it trivial on the central half-turn used for the twist average. Its cyclic character remains nontrivial.

One calculation builds the physical transfer and the two-source transfer on the total holonomy of a spatial circle. The other integrates the faces inside and outside a rectangle separately and averages over the handle commutator. The script compares 54 rectangles at three couplings, evaluates 15 closed source traces in two orientations and checks both applications of Hölder. Negative controls omit the twist projection or the conjugation of one trace.

At coupling 2 on the five by five torus the projected fraction is about $2.87\times 10^{-22}$. Subtracting two rounded traces near one can give zero. The script projects the one-step operator before raising eigenvalues to powers and compares with the finite-group character sum using a relative tolerance.

## A four-dimensional example

The third script checks the two tori in the worked example by binary elimination. It verifies the rank of the face map, the independence of the six twists and the incidence bounds for counting minimal surfaces. It uses rational bounds for the test ratio of a product of two sign groups at one fixed coupling. These finite groups do not establish an estimate along a continuum trajectory for a compact simple Lie group.
