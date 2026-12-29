# Equality check for the cubic pressure comparison

This check concerns the abstract trace hypothesis of [Section 1 of the one-cube note](https://github.com/DrEli7/yang-mills-lattice-notes/blob/ceab6b52db9522c5e699aeb0904ebd45376aaf3e/papers/onebox.pdf). The [comparison](https://github.com/DrEli7/yang-mills-lattice-notes/tree/ceab6b52db9522c5e699aeb0904ebd45376aaf3e#a-bounded-reading-on-a-single-cube) uses $F=\log Z$, $D_L=16F(L,L,L,L)-F(2L,2L,2L,2L)$ and $x(t)=2F(t,2t,2t,2t)-F(2t,2t,2t,2t)$.

For an integer $m\ge2$ and integer sides $n_i\ge3$, set

$$
Z(n_1,n_2,n_3,n_4)=m^{\prod_i n_i-\prod_i(n_i-3)} .
$$

For any three transverse sides put $V=\prod_{i=1}^3 n_i$ and $W=\prod_{i=1}^3(n_i-3)$. In the remaining direction $Z(v)=m^{3W}(m^{V-W})^v$. This gives a positive trace with integer multiplicity $m^{3W}$ in each direction.

At $t=3$ one obtains $D_3=x(3)=81\log m$ and $D_6=5265\log m=65x(3)$. Thus the coefficient for all $t\ge3$ is sharp under these hypotheses. For $a=2t-3$,

$$
\frac{D_{2t}}{x(t)}
=\frac{(2a+3)^4-16a^4}{3a^3}
=32+\frac{72}{a}+\frac{72}{a^2}+\frac{27}{a^3}.
$$

The ratio tends to 32 from above. This rules out any fixed coefficient at most 32 even when restricted to all sufficiently large $t$. A bound of the form $32+o(1)$ remains possible on the basis of this example alone. The large multiplicity matters. No Wilson realization or mass gap follows.

The [supplemental checks](check_equality.py) use exact arithmetic for the displayed identities. They also run independent matrix checks and decimal tests of volume normalization.

Run `python -B checks/covers/check_equality.py` at the repository root. This standalone check uses only the Python standard library.
