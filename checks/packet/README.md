# Gaussian factor checks

These scripts accompany [the Gaussian factor note](../../notes/packet.tex). Run them from the repository root with Python 3.11 or newer and the packages in [requirements.txt](../../requirements.txt). Keep Python assertions enabled.

```sh
python -B -X utf8 checks/packet/check_allocation.py
python -B -X utf8 checks/packet/check_packets.py
python -B -X utf8 checks/packet/check_increment.py
```

## What is tested

- `check_allocation.py` uses rational arithmetic on 100 seeded directed acyclic graphs. It compares a forward calculation with direct path enumeration, solves the positive vector system and checks the reverse recurrence, node balances, lower bounds and sharp weighted Cauchy inequality. A shared input with two successors illustrates why full precision cannot be given to each. The script checks the exponents at the general endpoint $a=1/32768$ and reconstructs those at the smaller-operation endpoint $a=1/1024$. The latter case has margins $15/1024$ and $47/256$ in the two remainder bounds. A control confirms that using the worst inverse scale on every factor would lose the required decay in this estimate.
- `check_packets.py` expands a two-variable nonlinear example on each side of a kernel. For cutoffs 2 through 6 it compares exact coefficient matrices obtained by direct expansion and by degree shifts. It checks rational Schur complements and tests a sign error. A three-point example detects a negative determinant for the exact nonlinear quotient. The script also assembles one-dimensional Gaussian packets using positive quadrature weights. The comparison uses the analytically integrated mass of the restricted packets. In these small examples the restricted mass is considerably below one.
- `check_increment.py` checks the Gaussian inequalities, the polynomial increment estimate and the supremum error correction for seeded finite laws. It checks additivity for disjoint polynomial arguments and includes a failure case with an indefinite residual kernel. Rational scalar examples test the singular-value polynomial and its derivative. Matrix tests compare the polynomial, singular-value decomposition, divided differences on the Hermitian dilation and centered finite differences, including repeated and zero singular values.

The matrix and quadrature examples use NumPy floating-point arithmetic. These are finite checks of identities and examples. They do not simulate a lattice field, give a practical threshold for the asymptotic estimates or verify the estimates for arbitrary graphs.
