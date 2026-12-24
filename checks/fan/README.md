# Exact checks for one-sided path averages

Run this from the repository root with a standard Python interpreter and assertions enabled.

```sh
python -B -X utf8 checks/fan/check_fan.py
```

The script uses integers and rational numbers. It has no external dependencies.

## Reduced two-level geometry

The small model uses a scale ratio of 64, four displacements, an inverse aspect ratio of 4 and a largest row index of 2. These values shorten the schedule so that the complete profiles of two levels fit in memory. They preserve the switch law, the mirrored terminal height, the even boundaries and the grid alignment. The script calls the reduced ratio `B` and the reduced mesh `STEP`. In the paper these correspond to $b$ and $b/q$, respectively.

The four second-level lengths range from 4096 to 7168. The script enumerates all 18 pairs of arms for each displacement and counts the shorter steps. The two-level profiles use the exact linear recursion for expected traversals. A child used in several words enters with the sum of its weights. Mirroring a transverse unit link moves its positive base by one unit. The checks cover continuity, reflection, support, the expected total length, the low strip at each end, invalid lengths and invalid displacements.

The squared norm of the horizontal sum in integer units is 709767360. Omitting overlap would give 677901312. Including the extra endpoint squares gives the upper bound 710747136. For both choices of transverse side the second-level terminal quarters agree after translation. At each cut eight tangent links also receive contributions from the adjacent outside column. The script deliberately removes those contributions and checks that the result changes. When these profiles are placed on the end rise of the next level, the ratio of the averaged terminal-quarter cost to the full longitudinal fold bound is exactly $1785253/16227018$.

The reduced values of $U$ and $V$ are regression data. This small choice of parameters lies outside the large-parameter bounds in the article.

## Coefficients at the paper's parameter values

For $u=2$ and $u=4$ the script also uses the paper's full parameter relations. It tests the horizontal coefficient in the transverse recurrence by summing each dyadic stage. Put $B=b/q$, $d=mB$ and $k=d/2-1$. At column $X$ of a stage, indexed from zero, the probability of retaining the old row is

$$
c_X=1-\frac{\lfloor X/2\rfloor}{k}.
$$

For $2\le m\le B$ the squared norm of the row law after folding modulo $B$ equals $(1+c_X^2)/m$. The script checks

$$
\sum_{X=0}^{d-1}c_X^2=\frac{d(d-1)}{3(d-2)}.
$$

For $m\ge 2B$ both row laws fold to the uniform law. Stage 1 leaves the row unchanged. The program compares direct counting with the formula in each nonuniform stage with $m\ge2$ at $u=2$. For both choices of $u$ the excess over one in the total normalized horizontal coefficient is positive and smaller than $4B\log_2(B)/q$.

These are finite tests. They do not establish the uniform estimates as the number of levels grows or any probabilistic application.
