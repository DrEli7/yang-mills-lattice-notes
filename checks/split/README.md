# Which center subgroups can pass the test?

These checks accompany [the splitting argument](../../notes/split.tex). Run them from the repository root with assertions enabled. Both scripts use only the Python standard library.

```sh
python -B -X utf8 checks/split/check_bounds.py
python -B -X utf8 checks/split/check_structure.py
```

## Numerical bounds

`check_bounds.py` uses rational upper and lower bounds. It checks the pressure estimates with zero, one or two periods held fixed, the separation of the leading characters and the five changes of size ending at plane side 32 and transverse side 6144 in units of the test length. Each step takes the rounded upper bound from the previous step. The last computed upper bound is about $1.335\times10^{-152}$, below the displayed $2\times10^{-152}$.

For the exponential the script halves the argument to at most one, bounds the Taylor tail geometrically and squares back with outward rounding. It compares integer powers to bound fractional powers on a decimal grid. The finite pressure recurrence uses upper rounding at 16 or 32 decimal places. The other grid comparisons use 215 places. Floating point only formats the output. For the infinite dyadic induction the script checks endpoints and the derivative signs of the polynomial times exponential bounds used in the manuscript.

Every intermediate input to the squaring estimate must lie in $[0,1)$. For example, at zero coupling with trivial twist subgroup the true excess is zero. A loose upper bound $x=1/2$ gives $\Psi(x)=11/7$. Extending the formulas through that input would give the impossible pressure bound $G_2(x)=-801/644$. The script checks rejection of this case and verifies the admissible inputs, including the exceptional change from 4 to 5.

## Projections and finite groups

`check_structure.py` exercises the following identities.

- All 64 supports of the six plane twists are reduced by deleting the shifts incident on a vertex and restoring one of them at a time. Tracking the exact support gives a maximum coefficient of 3402 in this enumeration. The paper uses the coarser bound 8064 from support size alone.
- On a product of two cyclic groups of order three, the first factor is $A$ and the diagonal is $H$. Exact sums of third roots of unity check all nine shifts and all three restriction classes at times one and two. The example distinguishes the diagonal complement from the coordinate complement and checks counting measure on $A$ and probability measure on $H$. Adding a second eigenvalue to each sector checks the strict case of the inequality comparing the squared trace with the trace at twice the time.
- A positive algebraic array on two binary factors checks 4096 twists, restricted sums with a specified nonidentity component, and 512 pairs of spatial backgrounds and electric characters. The full character transform uses the two other temporal averages and a separate magnetic sum. Its normalization is compared with the one-component transform in the paper.
- Enumerating subgroups in 21 finite abelian groups gives 1435 triples of a splitting and a test subgroup. The kernel and image counts recover the limiting inverse purity and distinguish complements. Cyclic groups include nonsplitting subgroups.

The arrays are finite examples for the projection and counting identities. They do not integrate a four-dimensional Wilson action or certify the analytic propagation, local limit, or initial purity hypothesis on a continuum trajectory.
