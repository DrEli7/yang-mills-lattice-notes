# A local spin test with a simple leading eigenvalue

[The equality example](equality.md) has a large top multiplicity. Even if the transfer matrices are positive definite with strictly positive entries, a comparison $D_{2t}\le32x(t)$ fails uniformly over local spin weights. This is a finite-volume example with **couplings chosen separately for each test scale**. It gives no conclusion about a Wilson gauge model.

## Statement

For each integer $t\ge3$ there is a single isotropic binary spin interaction on the four-dimensional unit lattice with the following properties. Its range in each coordinate is one. Its transfer matrices in all four directions are positive definite and have simple top eigenvalues on all finite transverse tori of sides at least three. At the same couplings on all the boxes tested at this $t$,

$$
D_{2t}>32x(t)>0,\qquad
D_{2t}/x(t)=32+24/(2t-1)+O(t^{-2}).
$$

Here $F=\log Z$, $D_L=16F(L,L,L,L)-F(2L,2L,2L,2L)$ and $x(t)=2F(t,2t,2t,2t)-F(2t,2t,2t,2t)$. No assertion is made about the optimal constant for local models.

## Positive transfers

On a periodic rectangle of sides $n_1,\ldots,n_4$, let $s$ be a binary spin at each site. Write $\partial_i=1-\text{shift}_i$ over the field of two elements, $A=\partial_1\partial_2\partial_3\partial_4$, and $|v|$ for the number of ones. Set $q=\varepsilon=(4t)^{-4}$ and use counting measure with weight

$$
q^{|As|}\exp\left(-\varepsilon\sum_{i=1}^4|\partial_i s|\right).
$$

The first term uses the parity of the sixteen vertices of each elementary four-dimensional cell. In direction four let $B=\partial_1\partial_2\partial_3$ on the transverse torus. Put $d(u)=\exp(-\varepsilon\sum_{i=1}^3|\partial_i u|/2)$ for a layer $u$. The transfer matrix is

$$
K(u,v)=d(u)\, q^{|Bu-Bv|}\exp(-\varepsilon|u-v|)\, d(v).
$$

Gluing layers gives $Z=\operatorname{Tr} K^{n_4}$. For $0<r<1$ the matrix with entries $r^{|u-v|}$ is a tensor power of the two by two matrix with diagonal one and off-diagonal $r$. It is positive definite. Pulling this matrix back with $r=q$ under $u\mapsto Bu$ gives a positive semidefinite matrix $C$ with unit diagonal. For $r=e^{-\varepsilon}$ the unpulled matrix $H$ is bounded below by $\eta I$ with $\eta>0$ on this finite layer. The entrywise product satisfies $C\circ H\ge\eta I$ by the Schur product theorem. The diagonal factors preserve positive definiteness. All entries are strictly positive, so the leading eigenvalue is simple by Perron-Frobenius. The other directions follow by symmetry.

## Counting and errors

Write $V=\prod n_i$. Each cyclic difference has rank $n_i-1$, since its kernel is the constant strings. The product $A$ is their tensor product, so

$$
Z_0=|\ker A|=2^{V-\prod (n_i-1)} .
$$

Every vector in the image of $A$ has exactly $Z_0$ preimages. Keeping the zero fiber for the lower estimate and summing over all binary defect strings for the upper estimate gives

$$
Z_0e^{-4\varepsilon V}\le Z\le Z_0(1+q)^V .
$$

Thus $|F-\log Z_0|\le4V/(4t)^4$. Denote quantities computed from $\log Z_0$ by a superscript zero. The error in $D_{2t}$ is at most $16(4/16)+4=8$, and the error in $x$ is at most $2(4/32)+4/16=1/2$. With $a=2t-1\ge5$,

$$
x^0=a^3\log 2,\qquad
D^0_{2t}=\big[(2a+1)^4-16a^4\big]\log 2.
$$

Consequently $x>0$ and

$$
D_{2t}-32x\ \ge\ (24a^2+8a+1)\log 2-24.
$$

This proves strict positivity since $\log 2>1/2$. Dividing the polynomial by $a^3$ and using the bounded errors proves the expansion.

The [finite checks](check_local_spin.py) exercise the tensor rank, the layer gluing formula, and the margin in the last inequality.
