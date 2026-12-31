# Yang–Mills lattice notes

**Research drafts · Independent review pending**

These notes investigate the spectrum of lattice gauge theories as a step toward the [Yang–Mills existence and mass gap problem](https://www.claymath.org/millennium/yang-mills-the-maths-gap/). They do **not** solve that problem. The [Jaffe–Witten statement](https://www.claymath.org/wp-content/uploads/2022/06/yangmills.pdf) concerns a nontrivial quantum field theory on four-dimensional continuum spacetime, for every compact simple gauge group.

OpenAI Codex assisted extensively with the manuscripts, computations and internal reviews. A theorem label identifies a claim with a proposed proof. No external mathematical review is implied. The repository is independent of OpenAI and the Yang–Mills research group.

## Start here

The main missing step is an estimate at large **physical** distances that survives removal of the lattice cutoff. The table separates proposed routes to such a result. Each also needs the continuum hypotheses in the cited drafts.

| Data available | First calculation to check | What still needs proof |
| --- | --- | --- |
| Two adjacent layers and a remote momentum-density reading | [Odd observations](papers/oddresponse.pdf), Sections 4 and 5 | A large-time lower bound for one admissible response, with the clover field limits, conservation and threshold comparison |
| One spatial marginal of an even time torus | [Alternating time slices](papers/alternating.pdf), Theorem 1.1 and Sections 5 and 6 | A vector field estimate of order $1/a$ outside a fixed finite number of directions, in the long-period limit, and a compatible continuum reconstruction |
| Three periods on one spatial box | [Gibbs relative entropy](papers/coldratio.pdf) | An upper bound for the centered log partition difference, plus quarter-period compactness and the field inputs |
| One periodic box with a Gaussian interpolation inside a single step | [Energy sums and thermal traces](papers/gaussstep.pdf), Sections 3 and 4 | A lower bound on the ratio of conditional Fisher information to mutual information and one finite initial pressure |
| Two whole cuts or partial measurements | [Noisy cuts](papers/heatinfo.pdf), [random masks](papers/reveal.pdf) and [conditional forces](papers/forceprobe.pdf) | A long-distance bound in the retained range of the integral, or a bound for the sum of squared conditional force responses |
| Two correlations in the original periodic box | [Clover readings](papers/clover.pdf), Theorem 1.1 | Decay of a ratio of momentum-density correlations, with the specified choice of representatives and reconstruction inputs |
| A log ratio of ordinary partition functions | [An inverse-cube test](papers/pressuregap.pdf) and [finite boxes](papers/boxentropy.pdf) | An upper bound on the pressure or on the finite-box entropy, with the thermal, point-field and local translation inputs |
| Leading transfer eigenvalues on spatial cubes | [Vacuum pressure drop](papers/logtest.pdf), Sections 3 and 6, followed by the [one-cube test](papers/onebox.pdf) | A [bounded reading on one cube](#a-bounded-reading-on-a-single-cube) and a large-distance bound on the successive drops in every shape limit |
| Joint laws on the original periodic cube | [Information between cuts and a slab](papers/information.pdf), or the [half-period shift](papers/shift.pdf) | Bounds on information or translation cost. The [smeared-field argument](papers/smear.pdf) specifies the needed reconstruction and approximation. |
| Two ordinary partition functions and point-field bounds | [Thermal pressure](papers/ordered.pdf), Theorems 1.1, 1.2 and 2.1 | An exponential upper bound on the pressure along some sequence of times, with the field assumptions in Section 3 |
| The original thermal trace and point-field bounds | [Thermal cost of local transitions](papers/coding.pdf), Theorems 1.1 and 2.1 | A log trace exponent below three at logarithmic time, with the stronger point-field hypotheses in Section 7 |
| The normalized thermal trace on the original cube | [Two-dimensional arrays](papers/planes.pdf), Theorems 1.1 and 1.2 | A bound on the log trace, with exponent below two at logarithmic time, or separate estimates at two times |
| A thermal trace difference and one auxiliary cylinder | [Information on a long cylinder](papers/cells.pdf), Theorems 1.1 and 4.1 | A growth bound on the log trace difference and sublinear cylinder excess, or [linear excess with separated moments](papers/batches.pdf) |
| One stress tensor two-point function | [A vacuum power test](papers/stressrate.pdf), Theorems 1.1 and 3.1 | A large-time bound for the second difference, with point-field and local translation identities |
| Correlators after reconstruction | [Energy density](papers/stress.pdf) and the [low-energy stress tensor](papers/ward.pdf) | The required decay or suppression at low energies, with the translation Ward identities |

The [vacuum power test](papers/stressrate.pdf) uses the energy density at a single spatial point. Let $G(t)$ be its Euclidean two-point function at time separation $t>0$ and put $D(t)=G(t)-2G(2t)+G(3t)$. Vacuum constants cancel. Under the stated Wightman, point-field and local Ward assumptions, **$D(t)=o(t^{-8})$ would imply a mass gap** in a vacuum sector. Even $D(t_j)=O(t_j^{-8-\eta})$ with $\eta>0$ on an arbitrary diverging sequence suffices. For a mixture the conclusion holds almost everywhere. A [local vacuum estimate](papers/rigidity.pdf) connects this reading with the norm on low-energy states. The weighted test in Section 3 also bounds the mass from one scale, though the threshold has no practical numerical evaluation here.

A [nonzero momentum version](papers/nulltest.pdf) tests the fixed region just above $E=|p|$ for spatial momenta in a bounded annulus. The resolvent in Theorem 1.2(d) need only grow more slowly than a logarithm along a sequence. The exactly computed free scalar example attains the logarithm. This reading needs the joint continuum spectrum. Recovering it from Euclidean data at finite precision is a separate issue.

A [clover correlation ratio](papers/clover.pdf) uses the same local gauge-invariant product of plaquettes at two time separations in one Wilson cube. The ratio cancels a common calibration exactly for the specified representatives. Its decay faster than the inverse eighth power would also suffice under the stated continuum hypotheses. For the finite lattice interpretation, the separation must be even and nonzero modulo the period.

The [pressure test](papers/ordered.pdf) uses a ratio of two ordinary partition functions. In the same spatial box of physical side $R=aM$, let $j$ be the largest even integer at most $t/a$. Take

$$
\Pi(t)=\liminf_{R\to\infty}\liminf_{a\downarrow0}
\frac{\log Z(j,M,M,M)-(j/M)\log Z(M,M,M,M)}{R^3}.
$$

Use the same bare coupling in both boxes and stay on the selection giving the reconstructed fields. Under the specified hypotheses, a positive energy $E$ in any one phase requires $\Pi(t)\ge c_\epsilon e^{-(E+\epsilon)t}$ for every $\epsilon>0$ and all $t>0$. An exponential upper bound along a sequence of times would give a lower bound on the positive spectrum in every phase. **The required upper bound for the four-dimensional Wilson theory is open.**

For a power test set $h(t)=t^3\Pi(t)$. Under the additional reconstruction and stress tensor hypotheses in [the inverse-cube test](papers/pressuregap.pdf), **$h(t)\to0$ would imply a gap in almost every vacuum phase**. Even $h(t_j)=O(t_j^{-\eta})$ along a diverging sequence suffices for any $\eta>0$. This need not give a single lower bound common to all phases. The [finite-box comparison](papers/boxentropy.pdf) bounds $h$ by the order-two Rényi entropy divided by $(m-1)^3$ at any fixed integer spatial aspect ratio $m\ge2$, in the same ordered limits. All these large-distance upper bounds remain open.

For the particular aspect ratio $m=2$, the same pair of tori appears in the [29 December 2026 preprint by Bhattacharjee et al.](https://www.alphaxiv.org/abs/2612.proof-yang-mills-mass-gap-r4-two-finite-tori). That proposal has a different criterion. We make no priority claim for the two-torus observable and use no conclusions from that preprint.

The proof of the pressure test uses [point insertions](papers/pointlimit.pdf), [finite propagation](papers/pointcone.pdf), [detection of a positive interval](papers/visible.pdf) and [bounded local operators](papers/affiliation.pdf). A trial evolution raises energy at a fixed spatial density of sites. Its entropy gain gives a lower bound on the log trace difference, including at times proportional to the period. At $t=c\log R$, a log trace difference of at most $R^{b+o(1)}$ with $b<3$ would imply the lower spectral bound $(3-b)/c$, given the field hypotheses and a short trace bound at each fixed period. The [earlier information argument](papers/coding.pdf) uses a quantitative growth bound in the period.

The [explicit Wilson calculation](papers/vacuum.pdf) reaches a short-distance regime. Its limit for the scaled pressure drop per group dimension is $1.5703817\ldots$. The [two-cut estimate](papers/vacuumwindow.pdf) extends this limit to $L^4=o(\beta)$. Its large-distance behavior remains open. The [reading guide](#reading-guide) links each manuscript to its source and checks.

<details>
<summary>More on the hypotheses and conclusions of selected drafts</summary>

The [long-cylinder test](papers/cells.pdf) allows the log trace **difference** at physical time $c\log R$ and at period $R$ to be at most $R^{b+o(1)}$, with $0\le b<3$. It requires one more number. On a cylinder with three physical sides $V$ and one side $R$, subtract the log partition function on the original cube times $(V/R)^3$. The remainder must be $o(R)$ for some $V\to\infty$ with $V=R^{o(1)}$. The estimate for positive energies is then $(3-b)/c$, subject to [reconstruction and approximation](papers/smear.pdf). The proof separates many observation lines by changing the time period and then two spatial periods. Section 6 gives a version using a thermal pressure after taking the mesh limit first. The required large-distance estimates are open.

The [linear-cylinder test](papers/batches.pdf) permits $O(R)$ in place of $o(R)$ under additional assumptions on separated field products. It groups noisy observations across each tube. The total signal strength is fixed before the size of the group is chosen. In the physical-box formulation, the ground-energy condition becomes $\liminf h(x)<\infty$. The thermal pressure must still decay exponentially along a sequence of times.

The [prediction test](papers/predict.pdf) uses a different input, the conditional changes of the expected signs in a sequence of noisy binary observations. It allows extensive dependence among the signs. The same draft improves the information cost of a slab given its far boundary to a single log trace difference. The [modular example](papers/modular.pdf) shows why the distinction between a local spectrum and all states in a finite-volume trace matters.

The [two-dimensional array](papers/planes.pdf) raises the exponent range to $0\le b<2$ under the [local field hypotheses](papers/smear.pdf), with the lattice side divisible by four. It suffices that the log of the normalized trace be at most $R^{b+o(1)}$ at physical time $c\log R$. The positive spectrum then starts no lower than $(3-b)/c$. Two diagonal transfers control mixed differences of an entire row. The proof pays one information bound per sheet and works for local readings of fixed positive thickness. The [diagonal transfer construction](papers/causal.pdf) also gives a separate finite propagation statement for bounded equal-time readings in a transfer limit.

The earlier [information bound](papers/information.pdf) allows the normalized transfer trace at physical time $c\log R$ to grow as $\exp(R^{b+o(1)})$ for $0\le b<1$. With its bounded-observation hypothesis, the lower bound on positive energies is $(3-b)/c$. The argument first conditions on a distant layer, so the relevant temporal cost involves a difference of log traces. The [field version](papers/gridfields.pdf) removes the approximation-dependent constant by log convexity. It identifies the centered-cell estimate needed from the proof of Lemma 33.1 in the informal continuum manuscript, subject to that construction. A separate test uses two strings of binary readings. The infrared bounds on an actual continuum sequence remain open.

The [inverse logarithm test](papers/logtest.pdf) uses only the largest transfer eigenvalues on spatial cubes. At fixed parameters let $p_0(n)=n^{-3}\log\lambda_1(n,n,n)$. If $n^4[p_0(n)-p_0(2n)]\le 15/(64\log n)$ for every sufficiently large integer $n$, the proposed argument gives a gap above finitely many levels and an exponentially small tail. The bound itself is not summable on a doubling sequence. The extra constraint comes from integer multiplicities. Section 5 states the separate hypotheses needed to apply it after taking the mesh to zero. Section 6 allows sampling only at $n=2^j$ with the bound $1/(8j)$ and summable excesses.

The [comparison of periodic cubes](papers/covers.pdf) separates two tasks. Under explicit hypotheses on local coefficients and their bounds, the same bare coupling on different volumes gives a common bound on a cubic defect. Independently, Section 4 shows that given such a bound, it suffices to prove integrability of the excess log ground eigenvalue over spatial side lengths in **each** subsequential partition function limit. This would yield uniform finite tests and exponential decay. Application of the blocking hypotheses to the informal construction, and the large-distance integrability, remain open.

The [Wilson vacuum energy estimate](papers/vacuum.pdf) gives a proposed uniform $O(\beta^{-1/3})$ error per spatial site for the free approximation to the log of the largest transfer eigenvalue. For $L^{12}=o(\beta)$ the scaled vacuum pressure drop on doubling tends to $1.5703817\ldots$ times the group dimension as $L$ grows. The argument uses reversible paths and a change of variables with one displacement bound per spatial link. It gives a **short-distance** estimate. Logarithmic running is outside this regime.

The [ground energy and translated seam tests](papers/screw.pdf) give a criterion at fixed parameters using only the **leading** transfer eigenvalues on a sequence of spatial cubes. Multiply the drop in vacuum pressure from side $s$ to $2s$ by $s^4$ and sum over successive doublings. Convergence is equivalent to a uniform gap and exponentially small thermal tail above finitely many levels. A finite version uses one starting trace bound. Alternatives use three ordinary partition functions or two cubes and one translation expectation. The needed estimates at a bounded physical scale remain **open**.

The [periodic charge test](papers/charge.pdf) uses two insertions of the spatially integrated off-diagonal stress, or of the centered energy density. Exponential smallness with rate $m$ at physical period $R$ would give a gap of at least $m$. This requires separated conservation at fixed period and the translation flux rule in the final theory. A rank argument identifies sufficient inputs for the first requirement. The necessary long-distance estimate is **open**.

The [half-period shift test](papers/shift.pdf) compares the joint law of two opposite spatial cuts with the law obtained by translating just the second cut by half a spatial period. Exponential decay of one minus their Hellinger affinity with rate $m$ would give a local gap of at least $m$ under the separated-moment and reconstruction hypotheses. The test uses the original torus and does not require a thermal trace estimate. The decay is **open**.

The [one spatial cube test](papers/onebox.pdf) needs concentration on a **single** spatial cube of side $L$ at time $L/2$. It allows any fixed $d$ leading weights, including unequal ones. The key step compares analytic orders of vanishing after interchanging two axes. Alternatively, any uniform bound on the inverse purity at sufficiently large aspect ratio suffices. The estimates required at a bounded physical size in Yang–Mills theory remain **open**.

The [volume dependence of a finite low band](papers/volume.pdf) distinguishes two regimes after a successful test. At fixed parameters, the partition function divided by its bulk factor approaches an integer exponentially fast. With changing parameters, every limit at the indicated large scales is a sum of at most $d$ exponentials depending only on the volume. The proof moves a prime factor from one length to another by counting colored cycles.

The [local matrix element argument](papers/signatures.pdf) uses two directions and fourth moments to remove exceptional positive energies from local readings without a boost argument. Under its additional assumptions, at most $d$ vacuum phases survive, and their probabilities are sums of limiting thermal weights.

The [matching experiment](papers/parity.pdf) uses $m$ independent pairs of opposite cuts from the same torus law. Randomly permute the second cuts within one of the two parity classes. If even and odd matchings are sufficiently hard to distinguish in total variation, the first $m-1$ transfer states carry almost all the weight. An alternative uses bounded probes and an overlap with a product law.

The [six-box test](papers/six.pdf) uses the ordinary log partition functions on five shapes with sides $t$ or $3t$ and on the cube of side $2t$. An entropy bound and a sufficiently small midpoint defect at one scale would give a gap above a bounded number of levels. The paper explains how to infer the number from the data. The test passes in a fixed-cutoff strong-coupling example. Its required inputs at a bounded physical length along the continuum trajectory are **open**.

The [finite partition function test](papers/ranks.pdf) allows any **fixed number** $d$ of exceptional low levels. For a finite grid of rectangular tori, the test uses the probability of sampling $d+1$ distinct transfer eigenstate indices. This probability is a polynomial in normalized partition functions. Sufficient concentration at a bounded physical scale would give a common gap above the first $d$ levels, and a local continuum gap under the stated moment and phase hypotheses. The initial concentration is open.

The [fourth-power criterion](papers/ward.pdf) tests the centered energy density $T_{00}$ between **all** states of energy at most $E$. In a relativistic vacuum sector with polynomial point-field bounds and a local translation identity, the proposed result is that $\|P_E T_{00}(0)P_E\|=o(E^4)$ forces a mass gap. Even $O(E^{4+\eta})$ along a sequence $E\downarrow0$ suffices for any fixed $\eta>0$. The Euclidean version uses operator norms between two long heat intervals. The required smallness in pure Yang–Mills remains open.

The [logarithmic growth test](papers/logward.pdf) allows a weaker bound along an arbitrary sequence. With $I(t)=e^{-tH}T_{00}(0)e^{-tH}$ it suffices that $(t\log\log t)^4\|I(t)\|$ tend to zero on that sequence. For compressed point forms the sufficient condition is $\|P_E T_{00}(0)P_E\|=o((E/\log(1/E))^4)$ along any sequence $E\downarrow0$. These are operator norms over states. The proof adapts compact time tests to the growth of the point forms on dyadic energy intervals.

The [finite torus shear test](papers/shear.pdf) asks for a bound on one pattern of sixteen reflected stress insertions. Use the same bare coupling and coefficients as in the original large box. The criterion compares the small marked partition function with the large blank one and includes a correction for rounding. A constant shift can absorb that correction. The required long-distance estimate has not been proved.

The [energy density comparison](papers/stress.pdf) gives a continuum test. Let $m$ be the positive spectral threshold in a cyclic vacuum sector. Let $\Gamma$ be the exponential rate of a second time difference of the Euclidean energy-density two-point function at fixed spatial position. Under the stated local translation and reconstruction hypotheses, the proposed bound is $\Gamma/2\le m\le\Gamma$. A positive $\Gamma$ for pure Yang–Mills is **not** proved. The proof uses a support result for commutators of compactly smeared words.

One route asks whether one can prove a small enough [finite-volume defect](#a-finite-volume-target) at a **bounded physical length** as the lattice spacing goes to zero. The [purity argument](papers/purity.pdf) propagates such an estimate to larger boxes. The [local-field argument](papers/infrared.pdf) explains which spectrum it would control. The required initial estimate remains open.

The [polynomial trace criterion](papers/products.pdf) uses the original spatial torus. Write $R$ for its physical side in fixed units. If the inverse purity at physical time $c\log R$ is at most $R^B$ for **any fixed finite degree** $B$, the proposed bound on positive energies is $3/c$ under the stated separated-moment and reconstruction assumptions. The proof starts with [one word](papers/window.pdf), then counts products of many translated words. This test also lacks its trace estimate on a continuum trajectory and leaves vacuum uniqueness open.

A [one-torus version](papers/cuts.pdf) asks about two spatial layers half a period apart. It separates how much probability is lost by a rank truncation from the size of the largest omitted term. With an extra [clustering hypothesis](papers/fraction.pdf), a fixed positive fraction of the total weight suffices at the retained rank. The required spectral estimates have not been proved for the continuum sequence.

Another route uses the [thermal pressure in infinite space](papers/pressure.pdf). Exponential decay of the excess pressure as the time period grows would give a local transfer gap without a finite-torus purity test. This argument first takes the spatial volume to infinity. Its physical application requires a pressure estimate along the cutoff trajectory and control of that order of limits.

The [longest-side recursion](papers/recursion.pdf) sharpens the weak-coupling error in the log trace to $O(\log L+tL^3\beta^{-1/3})$ on $3\le t\le L$ after separating the zero modes and the free contribution. The [zero-momentum count](papers/chart.pdf) constructs many states even after selecting an electric character. Its finite-chart estimates extend the range of the comparison with a four-dimensional Gaussian integral. The [variational count](papers/packets.pdf) gives at least $cL^{6d}(\log L)^s$ levels below $CL^3\beta^{-1/3}$ in each such sector for $\beta\ge C_0L^9$, where $d$ is the group dimension and $s$ counts simple ideals of type $\mathfrak{su}(2)$. These are short-distance results. None of these estimates controls the required log trace on a physical trajectory with logarithmic growth of the bare parameter.

The [sparse gauge argument](papers/pinnedbulk.pdf) proposes an $O(1/\beta)$ error in the infinite-volume bulk pressure. It gives $t^4(p_t-p_*)\to\pi^2d/45$ for $t\to\infty$ and $t^4=o(\beta)$, where $p_t$ holds one period fixed and $p_*$ sends all periods to infinity. Physical times in this limit still shrink to zero under logarithmic tuning. A [polynomial kernel estimate](papers/kernelgram.pdf) gives the same leading thermal coefficient in every electric sector on finite cubes with $t\log\beta=o(L)$, under those same time and coupling assumptions.

The [arbitrary-shape extension](papers/allshapes.pdf) keeps the additive term $\log D_\beta$, where $D_\beta=\beta^{d/2}(\log\beta)^u$ and $u$ counts the simple ideals of type $\mathfrak{su}(2)$. For $t\to\infty$, $t^4=o(\beta)$ and $t=o(\min_i b_i)$ on the three spatial periods, the proposed log trace in each electric sector after vacuum subtraction is $\log D_\beta+(\pi^2d/45+o(1))V/t^3$, with $V=b_1b_2b_3$. The offset may dominate the second term. Section 5 gives the corresponding counts, including the cases with one or two spatial lengths comparable to time. The derivation uses separate convexity in the reciprocal periods and the companion fixed-shape and vacuum estimates.

The [weak-coupling thermal estimate](papers/thermal.pdf) allows the spatial side to grow without an upper limit. The proposed error in the log trace per site after separating an explicit zero-mode factor is $O(t/L+t(\log\beta/\beta)^{1/4})$. It recovers the free coefficient in a joint limit. The error is too large at long physical times for the gap criterion above.

### Resolving the lowest energies at fixed spatial size

For a fixed spatial torus with center $Z$, the [tunnelling argument](papers/instanton.pdf) separates the lowest $|Z|^3$ states including the vacuum from the next scale. At $h=\beta^{-1/2}$ an electric sector with nontrivial character $\chi$ has $-h\log E_{\chi,1}\to S_\chi>0$. The [quartic oscillator comparison](papers/semisimple.pdf) gives the next levels at order $\beta^{-1/3}$ for every sector. The [center walk](papers/walk.pdf) also addresses cancellations between the first levels.

For the defining representation of $\mathrm{SU}(2)$ on a fixed cube the proposed spectrum starts as follows.

| States in increasing groups | Energy in lattice units | What determines it |
| --- | --- | --- |
| Vacuum | $0$ | Normalization |
| Three, three, then one electric states | Limiting ratios $1:2:3$ | The single-axis action sets the scale. Two higher actions control differences of these energies. |
| Ninth state | $\beta^{-1/3}(e_2(1)-e_1(1))/L+O_L(\beta^{-2/3})$ | The first spacing of a nine-dimensional quartic oscillator on invariant functions |

The limit of **twice** the single-axis action as the cube grows in a second limit lies between $12.4637245548$ and $12.4637245549$ in the proposed calculation. See [Section 7](papers/instanton.pdf) for normalization, earlier small-volume work and the explicit error budget. This number describes tunnelling between global flux sectors. It gives no continuum mass in physical units.

### A joint limit with a growing spatial lattice

The [growing-cube argument](papers/jointflux.pdf) allows $L\to\infty$ with $\beta/L^{12}\to\infty$. Under this restriction the exponential scale of the lowest electric energies and the center-walk ratios above survive. The limiting scalar weight is

$$
D_\infty(q)=\frac{1}{\pi^2}\sum_{m\in\mathbb Z^3\setminus\{0\}}
\frac{1-\cos(m\cdot q)}{|m|^4}.
$$

The key estimates to review are the comparison with flat fields in Section 2, the average over localization centers in Section 3, and the varying Gaussian determinant in Section 4. Under the same growth condition, the [growing-cube quartic spectrum](papers/jointlevels.pdf) gives the next scale too. For $\mathrm{SU}(2)$ the ninth level is $\beta^{-1/3}(e_2(1)-e_1(1)+o(1))/L$. The relative estimate covers growing indices at energies $o(1/L)$. The argument uses the metric obtained after integrating the nonconstant gauge directions and a cancellation in the signed sum of dispersion derivatives. The fixed-size quadratic error above has not been made uniform. These limits exclude $\beta$ of order $\log L$.

The [fixed-aspect calculation](papers/shapetrace.pdf) treats growing four-dimensional tori with comparable sides and $\beta/L^4\to\infty$. It gives a relative asymptotic for the Wilson partition function. For time period $n$ with $n/L\to t>0$ and spatial side $L$, the proposed limit of $\log (Z(n)Z(3n)/Z(2n)^2)$ is

$$
\frac{3d}{2}\log(4/3)+\log\frac{R(t)R(3t)}{R(2t)^2},\qquad
R(t)=\prod_{m\in\mathbb{Z}^3\setminus\{0\}}(1-e^{-2\pi t|m|})^{-2d}.
$$

This cancels the vacuum normalization. A normalized count can miss a small number of low eigenvalues. The [two-cut estimate](papers/vacuumwindow.pdf) uses averages of winding loops on two slices to control the largest eigenvalue. It gives the count from the true vacuum at fixed thresholds $x/L$ under the same hypothesis $\beta/L^4\to\infty$. The finer individual splittings above still require stronger coupling assumptions. The geometric input is a [uniform small-action theorem](papers/criticalgauge.pdf) for a fixed matrix realization. It gives a threshold below which every classical stationary field is flat relative to the prescribed center twist. The gradient estimate $\|\nabla S\|_2\ge c S^{3/4}/L$ controls the classical flow. The quantum mass gap remains open.

On the separate [three-period route](papers/localcurve.pdf), the time second difference of the log partition function per spatial site reaches order $n^{-5}$ with a positive leading coefficient for $M=4n^2$, $\beta=n^{20}$. Thus a strict improvement over this rate must use information on the choice of coupling. Section 2 gives a finite noise interval for estimating this difference through predictions of one link at a time.

### Counting states and controlling thermal traces

The [fixed-torus counting law](papers/torons.pdf) asks how many energies lie below a fixed positive threshold in lattice units as $\beta\to\infty$. For a compact connected semisimple group of dimension $d$ the proposed scale is $\beta^{d/2}(\log\beta)^s$, where $s$ counts the simple Lie algebra factors of type $\mathfrak{su}(2)$. A [momentum refinement](papers/momentum.pdf) also determines the limiting edge at fixed spatial momentum and electric character. Both calculations keep the number of lattice sites fixed.

For the unconditional lattice results, start with [reflection positivity](papers/slab.pdf), [the energy and momentum spectrum](papers/shell.pdf), or [the count of low levels](papers/sharper.pdf). The [Coulomb estimate](papers/coulomb.pdf) concerns external sources. Its leading term does not fix the lowest energy of a local excitation.

</details>

## Reading guide

In the Euclidean notes, the Wilson face action is $\beta(1-\operatorname{Re}\operatorname{Tr}U_p/d)$. Each note specifies the group, representation, boundary conditions and order of limits.

### The finite-volume test and its limits

| Manuscript | Main claim to check | Source and computation |
| --- | --- | --- |
| [Odd observations on two layers and the lower spectral edge](papers/oddresponse.pdf) | Optimizing a two-layer antisymmetric observation gives a forward difference with an explicit periodic correction. Under the clover inputs the scaled response recovers the logarithmic slope and its limiting spectral threshold. | [TeX](notes/oddresponse.tex) · [checks](checks/oddresponse) |
| [Alternating time slices and lower bounds on Wilson energies](papers/alternating.pdf) | The Hessian of a one-layer log marginal defines a diffusion. Its eigenvalues give a proposed lower bound for every physical Wilson energy. An equivalent vector-field test uses no derivatives of the density. | [TeX](notes/alternating.tex) · [checks](checks/alternating) |
| [Wilson traces on rectangular tori of arbitrary shape](papers/allshapes.pdf) | With shortest period $\ell\to\infty$ and $\ell^4=o(\beta)$ the log partition error is $o(N/\ell^4)$ with no restriction on aspect ratios. Two finite rectangles and an upper bound on the top eigenvalue control the extrapolation. The thermal and counting limits retain a common offset in every electric sector. | [TeX](notes/allshapes.tex) · [checks](checks/allshapes) |
| [Electric traces from a differentiated Wilson kernel](papers/kernelgram.pdf) | A differentiated positive kernel bounds an inverse spectral moment. On all cubes the electric trace has logarithmic loss at most $C(1+tL/\beta)$ relative to the full trace. The large-cube thermal and counting limits have common volume conditions in all sectors. | [TeX](notes/kernelgram.tex) · [checks](checks/kernelgram) |
| [Sparse gauge fixing and the bulk Wilson pressure](papers/pinnedbulk.pdf) | One pin per block and a cancellation on each face give a variational lower bound. The bulk pressure has error $O(1/\beta)$, and $t^4(p_t-p_*)\to\pi^2 d/45$ if $t^4=o(\beta)$ and $t\to\infty$. The last section treats finite cubes, electric sectors and counts. | [TeX](notes/pinnedbulk.tex) · [checks](checks/pinnedbulk) |
| [Locating the Wilson vacuum with two spatial cuts](papers/vacuumwindow.pdf) | Two spatial observations and a weighted orbit volume estimate give $L\log(\lambda/\Lambda)\to0$ under $\beta/L^4\to\infty$. This locates the reference for the sector count and extends the leading vacuum pressure drop. | [TeX](notes/vacuumwindow.tex) · [checks](checks/vacuumwindow) |
| [Wilson partition functions and spectral counts at fixed aspect ratio](papers/shapetrace.pdf) | For $\beta/L^4\to\infty$, a relative partition function asymptotic gives a three-period ratio and the law of thermal energy fluctuations. The last section compares the true shifted sector trace to two oscillator factors for $\beta/L^{12}\to\infty$ and $n\ge aL$. | [TeX](notes/shapetrace.tex) · [checks](checks/shapetrace) |
| [Small action and stationary Wilson fields on four-dimensional tori](papers/criticalgauge.pdf) | A finite collection of Coulomb charts covers the low-action sublevel at bounded aspect ratio. The proposed classical action gap, sharp gradient inequality and deformation to flat fields include center twists. | [TeX](notes/criticalgauge.tex) · [checks](checks/criticalgauge) |
| [The quartic spectrum below the momentum scale on growing Wilson cubes](papers/jointlevels.pdf) | In the same joint limit, each electric sector has the invariant matrix oscillator spectrum below $o(1/L)$, with a counting law for increasing indices and a long-period trace comparison. | [TeX](notes/jointlevels.tex) · [checks](checks/jointlevels) |
| [Electric flux splitting in a joint limit on growing Wilson cubes](papers/jointflux.pdf) | If $L\to\infty$ and $\beta/L^{12}\to\infty$, twisted traces retain a path cost on three copies of the maximal torus. This gives a joint limit of the first electric energies, still far from logarithmic tuning. | [TeX](notes/jointflux.tex) · [checks](checks/jointflux) |
| [Local curvature of the Wilson log trace from one-link predictions](papers/localcurve.pdf) | A three-period second difference is comparable to a sum of squared conditional prediction differences over a fixed noise interval. A Wilson sequence realizes the inverse fifth power with coefficient $48\pi^2\dim G/45$. | [TeX](notes/localcurve.tex) · [checks](checks/localcurve) |
| [An electric flux tunnelling exponent on a fixed Wilson lattice](papers/instanton.pdf) | A path integral on the group gives the log rate of each lowest nontrivial electric energy. For defining $\mathrm{SU}(N)$ the distance reduces to a scalar integral. The subsequent large-cube coefficient has an integer interval check. | [TeX](notes/instanton.tex) · [checks](checks/instanton) |
| [Electric flux energies and a random walk on the center](papers/walk.pdf) | The lowest band for a simple Lie algebra has positive jump rates at weak coupling. A twisted trace gives their exponents, including the terms that cancel in leading energy ratios. | [TeX](notes/walk.tex) · [checks](checks/walk) |
| [Wilson levels and a uniform thermal approximation for semisimple groups on a fixed lattice](papers/semisimple.pdf) | Comparison to an invariant quartic oscillator with a quadratic error, pairing of corresponding levels across sectors, shrinking thresholds and a thermal estimate uniform in the time exponent. | [TeX](notes/semisimple.tex) · [checks](checks/semisimple) |
| [Tunnelling and the first Wilson energy levels on a fixed spatial lattice](papers/tunnel.pdf) | A detailed derivation of the first power scale on a fixed $\mathrm{SU}(2)$ cube. The ninth energy is of order $\beta^{-1/3}/L$ after the vacuum and seven electric levels. | [TeX](notes/tunnel.tex) · [checks](checks/tunnel) |
| [Individual energy errors and an exact counting law in a shrinking Wilson window](papers/windowlaw.pdf) | For $\mathrm{SU}(2)$ the quartic comparison extends to increasing indices. The invariant oscillator has a logarithmic factor in its Weyl law. | [TeX](notes/windowlaw.tex) · [checks](checks/windowlaw) |
| [A mass gap test from the relative entropy of two Gibbs states](papers/coldratio.pdf) | A variational comparison allows common multiplicities and the affine part of the log partition function to cancel. The pressure test still needs a separate compactness bound and the field hypotheses. | [TeX](notes/coldratio.tex) · [checks](checks/coldratio) |
| [Two Gaussian bridges and the curvature of Wilson cut information](papers/pairbridge.pdf) | A mixed log Hessian integrates to a four-cut conditional mutual information. The pressure recursion includes a borderline logarithmic improvement. | [TeX](notes/pairbridge.tex) · [checks](checks/pairbridge) |
| [From one transfer bridge to hypercontractivity and thermal traces](papers/hypercolumn.pdf) | Combining the variance of a boundary derivative with a Poincaré estimate on a pinned middle layer would give a spectral bound. Stronger hypotheses control traces. | [TeX](notes/hypercolumn.tex) · [checks](checks/hypercolumn) |
| [Two pinned trees and a massless Green function on Wilson links](papers/pinnedgreen.pdf) | For the indicated trees the squared boundary response per site has leading term $3\pi^2/(1000n^5)$ in the large-aspect limit. Transferring this comparison to the weak-coupling Wilson Hessian remains open. | [TeX](notes/pinnedgreen.tex) · [checks](checks/pinnedgreen) |
| [Sparse paths and missing links on a Wilson cut](papers/sparsecut.pdf) | Information bounds for long ordered paths, randomly missing links and predictions inside a Gaussian bridge. These estimates leave open how to bound the retained information at long distance. | [TeX](notes/sparsecut.tex) · [checks](checks/sparsecut) |
| [A one-step Gaussian bridge for Wilson energy sums and thermal traces](papers/gaussstep.pdf) | Interpolating a single step bounds partial sums of energies and the entire log trace. A second comparison uses the actual finite conditional law, with a precise entropy dissipation rate needed for the pressure test. | [TeX](notes/gaussstep.tex) · [checks](checks/gaussstep) |
| [Thermal entropy from noisy Wilson cuts](papers/heatinfo.pdf) | One fixed separation gives the order-two entropy by a positive integral. A second formula uses two heat times and a geometric mean of densities. Both tails have relative bounds, uniform in the bare coupling. | [TeX](notes/heatinfo.tex) · [checks](checks/heatinfo) |
| [Testing the gap at nonzero spatial momentum](papers/nulltest.pdf) | Boosts convert the eighth-power test into a first-power estimate at the edge of the spectral cone. An integrated resolvent test needs a saving over a logarithm. | [TeX](notes/nulltest.tex) · [checks](checks/nulltest) |
| [Wilson entropy and forces on two links](papers/forceprobe.pdf) | A spatial tree and three winding loops reduce the test to conditional forces near three-link predictions. The winding cost vanishes when the spatial period grows faster than the inverse coupling. | [TeX](notes/forceprobe.tex) · [checks](checks/forceprobe) |
| [Information from randomly revealed Wilson links](papers/reveal.pdf) | A uniform plaquette bound controls information for random masks. Bridge edges can convey relative colour even between disjoint loops. The circle example isolates the effect of winding. | [TeX](notes/reveal.tex) · [checks](checks/reveal) |
| [Single-link spectral gaps and information between Wilson cuts](papers/linkgap.pdf) | For SU(2), conditioning a tilted single link on an independent heat observation gives a uniform gap of at least two. Separate estimates control the information of entire cuts at strong coupling. | [TeX](notes/linkgap.tex) · [checks](checks/linkgap) |
| [A mass gap test with two uncalibrated clover readings](papers/clover.pdf) | A common calibration cancels. An exact reflection identity expresses each negative correlation at nonzero even separation as a squared prediction norm. | [TeX](notes/clover.tex) · [checks](checks/clover) |
| [A mass gap test at the inverse cube of the thermal period](papers/pressuregap.pdf) | One common bounded measurement detects low energies in many scales and phases. A power saving on an arbitrary diverging sequence suffices for an almost sure gap. | [TeX](notes/pressuregap.tex) · [checks](checks/pressuregap) |
| [Thermal pressure from two finite boxes](papers/boxentropy.pdf) | A comparison using the order-two Rényi entropy allows any integer aspect ratio. With a bounded cubic defect it also gives tests on equal-volume tori. | [TeX](notes/boxentropy.tex) · [checks](checks/boxentropy) |
| [A power test from one vacuum correlator](papers/stressrate.pdf) | A weighted integral of a vacuum second difference gives a one-scale threshold. The power tests give a gap almost everywhere in a mixture. | [TeX](notes/stressrate.tex) · [checks](checks/stressrate) |
| [Low-energy matrix elements from vacuum measurements](papers/rigidity.pdf) | A linear local distance bound and positive-energy analytic continuation give a uniform signal for normalized point fields in a common finite band. | [TeX](notes/rigidity.tex) · [checks](checks/rigidity) |
| [A trace bound linear in the local spectral weight](papers/intensity.pdf) | Frequency-resolved trial states give a log trace lower bound with the Boltzmann factor applied to each transition. | [TeX](notes/intensity.tex) · [checks](checks/intensity) |
| [From thermal moments to bounded local measurements](papers/thermallift.pdf) | Mixed Euclidean limits, varying Schatten exponents and graph approximation give local contractions in the periodic transfer spaces. | [TeX](notes/thermallift.tex) · [checks](checks/thermallift) |
| [Thermal pressure forced by a visible energy interval](papers/ordered.pdf) | A fixed-volume variational estimate gives a conditional gap test from one pressure after the field limits, without a separate cylinder bound | [TeX](notes/ordered.tex) · [checks](checks/ordered) |
| [Local bounded operators from time-smeared fields](papers/affiliation.pdf) | Strong commutation from an open interval, uniform inverse bounds on graph spaces and thermal approximation by polar calculus | [TeX](notes/affiliation.tex) · [checks](checks/affiliation) |
| [A thermal cost for spatially separated positive-energy transitions](papers/coding.pdf) | A positive energy E requires a log trace difference with exponent at least 3 − cE at logarithmic time when cE is below three, subject to the field inputs. | [TeX](notes/coding.tex) · [checks](checks/coding) |
| [Point insertions in a periodic transfer limit](papers/pointlimit.pdf) | Replicated cell estimates control matrix elements on bounded energy intervals and thermal moments of time-smeared fields. | [TeX](notes/pointlimit.tex) · [checks](checks/pointlimit) |
| [Finite propagation for point insertions in a periodic transfer limit](papers/pointcone.pdf) | Diagonal replication and distributional boundary values give a commutator estimate for point fields with polynomial energy bounds. | [TeX](notes/pointcone.tex) · [checks](checks/pointcone) |
| [Detecting positive energy with filtered point insertions](papers/visible.pdf) | An open interval meeting a phase spectrum can be detected by one fixed product of fields with smooth energy filters. | [TeX](notes/visible.tex) · [checks](checks/visible) |
| [A two-dimensional array of observations in a thermal gap test](papers/planes.pdf) | Control of many reflected differences permits a log trace exponent below two using only the original cube. | [TeX](notes/planes.tex) · [checks](checks/planes) |
| [Finite propagation in a transfer limit on a Wilson torus](papers/causal.pdf) | A twisted diagonal transfer and a four-point continuation give local commutation for bounded equal-time probes at fixed physical period. | [TeX](notes/causal.tex) · [checks](checks/causal) |
| [From a linear cylinder bound to a local spectral gap](papers/batches.pdf) | Independent binary noise and separated field moments allow linear growth of the cylinder excess. | [TeX](notes/batches.tex) · [checks](checks/batches) |
| [A bound on spatial information from a long periodic cylinder](papers/cells.pdf) | Three changes of measure bound the dependence of many spatial lines. A sublinear cylinder excess permits any log trace exponent below three. | [TeX](notes/cells.tex) · [checks](checks/cells) |
| [From bounded observations to smeared fields by reflection](papers/smear.pdf) | Zero-delay approximation and an axis exchange give the phasewise spectral conclusion for separated smooth words. | [TeX](notes/smear.tex) · [checks](checks/smear) |
| [Predicting signs and testing the energy spectrum](papers/predict.pdf) | Sharp slab information estimates and a test that limits the influence of a few large prediction modes. | [TeX](notes/predict.tex) · [checks](checks/predict) |
| [Bounded cubic defects and a collapsing transfer spectrum](papers/modular.pdf) | A positive trace example has simple leading eigenvalues and a shrinking gap. A joint four-dimensional local law is not supplied. | [TeX](notes/modular.tex) · [checks](checks/modular) |
| [A longest-side recursion for finite Wilson traces and energy counts](papers/recursion.pdf) | Successive changes of transfer direction bound the weak-coupling error and improve the energy count. | [TeX](notes/recursion.tex) · [checks](checks/recursion) |
| [A variational count of Wilson levels at zero momentum](papers/packets.pdf) | Orthogonal trial functions and center translates give an energy-dependent lower count in every electric character. | [TeX](notes/packets.tex) · [checks](checks/packets) |
| [Many Wilson levels at zero momentum on growing tori](papers/chart.pdf) | A lower bound in every electric character, using a local gauge chart, central holonomies and tilted traces. | [TeX](notes/chart.tex) · [checks](checks/chart) |
| [Bounded grid approximations for local fields](papers/gridfields.pdf) | Pass a thermal estimate to each phase through reflected pairs, or test two strings of noisy binary observations. | [TeX](notes/gridfields.tex) · [checks](checks/gridfields) |
| [Information between cuts and a slab](papers/information.pdf) | A finite-volume bound for conditional mutual information and a three-dimensional grid test for a local gap. | [TeX](notes/information.tex) · [checks](checks/information) |
| [An inverse logarithm test for the vacuum energy](papers/logtest.pdf) | The trace loses weight between consecutive integers. This yields a sufficient criterion even at a nonsummable logarithmic bound. | [TeX](notes/logtest.tex) · [checks](checks/logtest) |
| [Comparing periodic cubes at the same bare coupling](papers/covers.pdf) | A conditional normalization comparison and a separate compactness theorem turning integrability in every limit into a uniform bound on the test scale. | [TeX](notes/covers.tex) · [checks](checks/covers) |
| [The Wilson vacuum energy](papers/vacuum.pdf) | A uniform weak-coupling comparison on arbitrary spatial rectangles, the first two finite-size terms on cubes, and a thermodynamic coefficient for $t^{12}=o(\beta)$. | [TeX](notes/vacuum.tex) · [checks](checks/vacuum) |
| [A translated time seam and two ordinary cubes](papers/screw.pdf) | Tests by shifted seams, by three ordinary partition functions, and by a series of finite-size corrections to the vacuum energy. | [TeX](notes/screw.tex) · [checks](checks/screw) |
| [A periodic charge](papers/charge.pdf) | A two-point test on the original periodic box. A three-slab estimate transfers the charge bound to local derivatives, with the full decay rate. | [TeX](notes/charge.tex) · [checks](checks/charge) |
| [A half-period translation](papers/shift.pdf) | One probability of odd momentum on the original torus suffices if it is exponentially small. The transverse transfer representation recovers the modes invisible to the shift. | [TeX](notes/shift.tex) · [checks](checks/shift) |
| [Local matrix elements and the number of phases](papers/signatures.pdf) | Two finite polynomials in translations control local transitions within the exceptional band. A faithful matrix representation gives the phase count and groups the limiting probabilities. | [TeX](notes/signatures.tex) · [checks](checks/signatures) |
| [A finite low band and the volume](papers/volume.pdf) | After a successful test the leading splittings at fixed parameters are exponentially small on comparable boxes. Changing the parameters allows a finite sum of volume exponentials. | [TeX](notes/volume.tex) · [checks](checks/volume) |
| [Finite labels on opposite cuts](papers/partitions.pdf) | The six-box condition is equivalent in a limit to a shared finite label on ten cut shapes. A projection with small negative kernel part is close to one generated by disjoint nonnegative functions. | [TeX](notes/partitions.tex) · [checks](checks/partitions) |
| [Matching opposite cuts](papers/parity.pdf) | Total variation between the two parity laws bounds the omitted thermal weight. The argument also allows signed sums of products and a test using bounded functions on individual cuts. | [TeX](notes/parity.tex) · [checks](checks/parity) |
| [One spatial cube](papers/onebox.pdf) | The distinct-index probability on one spatial cube controls the finite grid. The proof uses positive power sums and analyticity in a transverse length. Section 3 gives a procedure to choose thresholds. | [TeX](notes/onebox.tex) · [checks](checks/onebox) |
| [Six ordinary partition functions](papers/six.pdf) | A midpoint inequality controls the variance of the thermal weights. Their multiplicities are integers, which allows propagation from six shapes to a finite test grid. | [TeX](notes/six.tex) · [checks](checks/six) |
| [A finite test allowing several low levels](papers/ranks.pdf) | Newton's identities and interpolation of finite exponential sums propagate a test on a finite grid to all larger rectangles. A fourth moment handles the finite set of possible exceptions in the relativistic limit. | [TeX](notes/ranks.tex) · [checks](checks/ranks) |
| [Sixteen shear insertions](papers/shear.pdf) | Suppression beyond the fourth power for the sixteenth root of a partition function ratio would imply a gap in every phase under the stated field and limit assumptions. One shear component suffices by covariance and conservation. | [TeX](notes/shear.tex) · [checks](checks/shear) |
| [A logarithmic growth condition for the local translation identity](papers/logward.pdf) | A weighted sum of logarithms of compressed norms enters a one-scale test. In a gapless sector the heat insertion norm has a lower bound of order $(t\log\log t)^{-4}$. The proof uses time cutoffs with controlled support and an energy weight with a variable shift. | [TeX](notes/logward.tex) · [checks](checks/logward) |
| [A fourth-power criterion for a mass gap](papers/ward.pdf) | The proof uses a double commutator and a weighted spectral extremum to bound small transfers, followed by a quadratic iteration. With a fixed rescaled polynomial bound, sufficient smallness at one scale gives a gap at least half that scale. | [TeX](notes/ward.tex) · [checks](checks/ward) |
| [One stress tensor correlator and the full gap](papers/stress.pdf) | A gap for the vacuum spectral measure of the energy density gives at least half that gap for the full cyclic space. The factor is sharp for a free real scalar. The argument also gives a test with compactly supported separated observables and an extension to mixtures with full support. | [TeX](notes/stress.tex) · [checks](checks/stress) |
| [From a periodic mixture to each phase](papers/phases.pdf) | Under explicit phase and reconstruction assumptions, a uniform decay estimate for the mixture passes to every phase, even one of measure zero. With a sublinear log trace at a fraction of the period, a gapless phase would force faster-than-polynomial low-level counts. | [TeX](notes/phases.tex) · [checks](checks/phases) |
| [A positive fraction under clustering](papers/fraction.pdf) | With qualitative clustering of fixed patterns, positive retained weight suffices. If the first $n_1$ weights have mass at least $b>0$, $p_{n_2}$ decays with exponent at least $u$ in the physical side $R$, and $n_1 n_2=o(R^{3l})$, the bound is $u/l$ for any positive integer $l$. | [TeX](notes/fraction.tex) · [checks](checks/fraction) |
| [Two opposite cuts on a single torus](papers/cuts.pdf) | For the square root of the measured two-cut density, polynomial-rank approximations with vanishing Hilbert–Schmidt error and exponentially small operator error would give a positive gap. The proof removes the thermal assumption from the spatial Gram bound in the products note. | [TeX](notes/cuts.tex) · [checks](checks/cuts) · [Lean](checks/lean/TWOCUTS.md) |
| [A polynomial trace criterion](papers/products.pdf) | With all fixed separated moments and the stated reconstruction, a polynomial trace bound at physical time $c\log R$ would give a gap of at least $3/c$ above the full zero-energy space. Any fixed polynomial degree is allowed. Section 6 gives a second criterion based on counts below one fixed energy. | [TeX](notes/products.tex) · [checks](checks/products) |
| [A logarithmic time window](papers/window.pdf) | An ordered-limit test on the target spatial torus. At time $c\log R$ a thermal log trace bounded by $(b+o(1))\log R$ with $b<3/2$ would exclude positive energies below $(3-2b)/c$ under the stated moment and reconstruction hypotheses. Vacuum uniqueness is separate. | [TeX](notes/window.tex) · [checks](checks/window) |
| [Thermal pressure and the local gap](papers/pressure.pdf) | In every periodic infinite Gibbs state the gap above the full invariant space is at least the upper exponential decay rate of excess thermal pressure. The argument uses a displaced pair of replicas and the information density of two layers. | [TeX](notes/pressure.tex) · [checks](checks/pressure) |
| [The large-box gap and thermal decay](papers/rates.pdf) | Once a finite-torus test passes, the gap of the tested transfer spectra tends to the pressure decay rate on all spatial rectangles. The error is $O((\log L)/L)$ for a finite limiting gap, where $L$ is the shortest side. | [TeX](notes/rates.tex) · [checks](checks/rates) |
| [Directional purity in four dimensions](papers/purity.pdf) | A conditional finite-volume test. A logarithmic defect at most 0.06439 on a sufficiently large box gives a uniform transfer gap on larger spatial tori. The initial estimate on a continuum trajectory is open. | [TeX](notes/purity.tex) · [checks](checks/purity) · [Lean](checks/lean/DOUBLING.md) |
| [Center twists and local fields](papers/infrared.pdf) | A conditional passage to the local reconstructed Hamiltonian, even in the presence of a nearly degenerate electric band. A local reflected correlation bounds the necessary physical size of a successful test. | [TeX](notes/infrared.tex) · [checks](checks/infrared) |
| [Area bounds from one test](papers/vortex.pdf) | The 1.02 test at $T$ gives a common limit of periodic boxes, an area exponent of at least $1/(6T^2)$ for the specified Wilson and disorder loops, and a narrow band in the ordinary spectrum when twists are included. | [TeX](notes/vortex.tex) · [checks](checks/vortex) |
| [Which center subgroups can pass?](papers/split.pdf) | If $A$ passes at $T$, the center splits as $A\times H$. The successful subgroups are exactly the complements of $H$. For the indicated Wilson and disorder loops the area coefficient is at least $1/(3T^2)$. | [TeX](notes/split.tex) · [checks](checks/split) |
| [An obstruction in sign gauge theory](papers/dual.pdf) | For the four-dimensional sign group the ordinary ratio at and above self-duality and the all-twist ratio at and below it are at least $6.9698$ at every test length. For general compact matrix groups the successful set of couplings is open, with locally constant limiting twist subgroup. | [TeX](notes/dual.tex) · [checks](checks/dual) |
| [Neutral energies and running couplings](papers/running.pdf) | Conditional on explicit ultraviolet blocking estimates, any successful test must satisfy $\liminf_{\beta\to\infty}\log(t)/\beta\ge 1/b$. The inputs and the stronger hypothesis for counting states are open here. | [TeX](notes/running.tex) · [checks](checks/running) |
| [Slow modes and reflection positivity](papers/slow.pdf) | Sufficient conditions for a defective block heat-bath estimate to exclude low positive energies. A counterexample shows why the defect estimate alone is insufficient. | [TeX](notes/slow.tex) · [checks](checks/slow) |
| [An ordered SU(2) surface](papers/surface.pdf) | A fixed, oscillating exterior produces surface order in a tube with the fundamental Wilson action. The block heat-bath gap is at most $C e^{-c\beta L^2}$ under the stated conditions. | [TeX](notes/surface.tex) · [checks](checks/surface) |
| [Boundary order and block updates](papers/boundary.pdf) | A four-box mixing criterion and an obstruction when one takes the supremum over all exterior links. The argument covers the defining representations of SU, Sp and SO in the stated dimensions. | [TeX](notes/boundary.tex) · [supplements](notes/boundary) · [checks](checks/boundary) |

### Spectral geometry in infinite volume

| Manuscript | Main claim to check | Source and computation |
| --- | --- | --- |
| [Reflections and conditional independence](papers/slab.pdf) | Every periodic infinite-volume Wilson Gibbs state has all coordinate and diagonal reflections. Given a coordinate layer, the halves are independent. The state is determined by one layer and mixes modulo its invariant events. No mixing rate follows here. | [TeX](notes/slab.tex) · [checks](checks/slab) |
| [A sharp lattice spectral cone](papers/cone.pdf) | The joint spectrum obeys $\sinh(E/2)\ge\lvert\sin(p_j/2)\rvert$ along each axis under the indicated reflections. With the full set of walls, the Euclidean spectral density is analytic away from zero. | [TeX](notes/cone.tex) · [checks](checks/cone) |
| [Proximity to a relativistic mass shell](papers/shell.pdf) | If $m=0$ the joint spectrum contains all $E\ge\lVert p\rVert_2$. For small $m>0$ it comes within $O(m^3(1+\lvert\log m\rvert)^d)$ of the shell and pair sums at bounded rescaled momenta. These statements give no lower bound on spectral weights. | [TeX](notes/shell.tex) · [checks](checks/shell) |
| [Restrictions on low transfer bands](papers/bands.pdf) | At low positive energy, $E^2+C_dE^4\ge m^2+\lVert p\rVert_2^2$. If $m\le\operatorname{arsinh}(1)$ the energy spectrum contains every finite energy above $m$. These statements allow $m=0$. | [TeX](notes/bands.tex) · [checks](checks/bands) |

### Low levels and electric sectors

| Manuscript | Main claim to check | Source and computation |
| --- | --- | --- |
| [Thermal traces at weak coupling](papers/thermal.pdf) | For arbitrary spatial periods, a two-sided estimate separates the zero-mode factor from the free thermal contribution. It gives a counting asymptotic at small energy density, and $t^3\phi_\beta(t)\to\pi^2 d/45$ if $t\to\infty$ with $t^{16}\log\beta=o(\beta)$. This is a short physical time window under logarithmic running. | [TeX](notes/thermal.tex) · [checks](checks/thermal) |
| [A shrinking energy window on growing boxes](papers/growing.pdf) | For $\beta\ge C L^{64}$ the proposed lower bound below $C'/L^2$ is $c\beta^{d/2}(\log\beta)^s L^{-6d}$. It includes the sector invariant under all electric center shifts. This range excludes logarithmic running. | [TeX](notes/growing.tex) · [checks](checks/growing) |
| [Open spatial boxes with a time holonomy](papers/cylinder.pdf) | A uniform Gaussian formula for the integral with one time holonomy fixed, including its dependence on the adjoint action. The log error tends to zero for $3\le t\le b\le\beta^{1/11}$ and spatial sides between $b/2$ and $b$. | [TeX](notes/cylinder.tex) · [checks](checks/cylinder) |
| [Counting energies on a fixed torus](papers/torons.pdf) | At weak coupling the count divided by $\beta^{d/2}(\log\beta)^s$ tends to an explicit sum of shifted powers. Each electric character takes an equal share. This excludes bounded lattice test lengths even after summing all center twists. | [TeX](notes/torons.tex) · [checks](checks/torons) |
| [The spectral edge at fixed momentum](papers/momentum.pdf) | A tilted trace resolves the count by momentum. A rescaled eigenfunction argument rules out isolated levels below the limiting edge $2\operatorname{arsinh}\|\sin(p/2)\|_2$ at fixed spatial lattice. | [TeX](notes/momentum.tex) · [checks](checks/momentum) |
| [Counting by two layers of plaquettes](papers/seam.pdf) | Changing two layers of couplings gives an upper bound on the thermal log trace in terms of a plaquette response. In the stated strong-coupling intervals this gives a volume bound $N(E)\le C_E V^{E/m}$ with a specified gap estimate $m$. | [TeX](notes/seam.tex) · [checks](checks/seam) |
| [Counting low transfer energies](papers/sharper.pdf) | At weak coupling, every even cube through the stated range with finite center quotient has at least $\lvert Z(G)/A\rvert^3$ low levels counting the vacuum. If the quotient is nontrivial, either test requires $t>\exp(\beta^{1/18})$. The proof allows many levels in one sector. | [TeX](notes/sharper.tex) · [checks](checks/sharper) |
| [Low energies at weak coupling](papers/weak.pdf) | For an even spatial torus and infinite time, $m_{\rm lat}\le C_G/\min(\sqrt\beta,L)$. A smeared loop observable has an explicit joint energy and momentum limit at shorter distances. | [TeX](notes/weak.tex) · [checks](checks/weak) |
| [Fixed plaquette correlations](papers/plaquette.pdf) | For a fixed spatial plaquette, $n^8\operatorname{Cov}(\beta W_0,\beta W_n)\to\dim(G)/(2\pi^4)$ in the stated intermediate range. | [TeX](notes/plaquette.tex) · [checks](checks/plaquette) |
| [Center phases and local tests](papers/averages.pdf) | A nontrivial surviving center gives at least eight low states in the indicated range. With a neutral gap hypothesis, a finite center gives one low level per sector. A local alternative detects positive energy after invariant terms are removed. | [TeX](notes/averages.tex) · [checks](checks/averages) |
| [A lower bound on the test length](papers/barrier.pdf) | When $Z(G)/A$ is nontrivial, either test below requires $t>\exp(\beta^{1/1024})$ for all sufficiently large $\beta$. This gives no obstruction when the entire center has been summed over. | [TeX](notes/barrier.tex) · [checks](checks/barrier) |
| [Low energies on rectangular tori](papers/multiscale.pdf) | For a nontrivial surviving center, a first obstruction reaching $\exp(c\log^2\beta)$ has two proofs. The direct one gives estimates on uneven spatial tori and a local alternative after removal of time-invariant terms. | [TeX](notes/multiscale.tex) · [checks](checks/multiscale) |
| [Electric flux on spatial tori](papers/flux.pdf) | An $L^q$ bound on rectangular holonomy and small transfer energies in every fixed electric-flux sector through spatial period $c\beta^2/\log^3\beta$. | [TeX](notes/flux.tex) · [checks](checks/flux) |
| [Endpoint cancellation](papers/moments.pdf) | For fixed center charges on three axes, $m_\alpha\le C_\alpha/\beta^2$ on even spatial cubes with $c_0\beta<L\le c\beta^2/\log\beta$. | [TeX](notes/moments.tex) · [checks](checks/moments) |

### External sources and Wilson rectangles

| Manuscript | Main claim to check | Source and computation |
| --- | --- | --- |
| [Coulomb energy on a longer scale](papers/coulomb.pdf) | In four dimensions the scaled static energy has error $O(\beta^{-1/10})$ through a distance $B>\exp(\beta^{1/18})$ for sufficiently large $\beta$. The bound applies to every periodic Gibbs state. The tension upper bound allows zero. | [TeX](notes/coulomb.tex) · [checks](checks/coulomb) |
| [The Coulomb term of long Wilson rectangles](papers/leading.pdf) | With $N\asymp\beta^{1/64}$, the error in the scaled static energy is $O(1/N)$ through a stretched exponential separation. At long side $n\ge\sqrt\beta$ the error in the scaled logarithm is $O(n/N)$ if the short side is in this range, even for arbitrarily large $n$. | [TeX](notes/leading.tex) · [checks](checks/leading) |
| [Parallel Wilson lines](papers/cloud.pdf) | A three-dimensional family of trial lines gives a static energy at most $C/\beta$ through a stretched exponential distance. The slab argument extends its rectangle bound to every coordinate plane in every periodic Gibbs state. | [TeX](notes/cloud.tex) · [checks](checks/cloud) |
| [Predicting a loop from one side](papers/onewall.pdf) | A single diagonal comparison controls two families of planar trial lines in four dimensions, using no prior gap estimate. | [TeX](notes/onewall.tex) · [checks](checks/onewall) |
| [A state with two diagonal reflections](papers/taper.pdf) | A radial change of the coupling selects a translation-invariant Wilson Gibbs state with the two diagonal reflections of a prescribed plane. Two cuts compare a single-slice trial with the ordinary square. The state obeys a perimeter lower bound for center-trivial probes. | [TeX](notes/taper.tex) · [checks](checks/taper) |
| [The straight line and the static spectrum](papers/overlap.pdf) | Identification of the spectral edge seen by an ordinary Wilson rectangle with the transfer norm on local static-source states. The support requirement at fixed spatial period matters. | [TeX](notes/overlap.tex) · [checks](checks/overlap) |
| [Vanishing screening bounds](papers/neutral.pdf) | For connected groups in three and four lattice dimensions, a center-trivial probe has static potential at most $C/\sqrt\beta$, uniformly in its separation. A rectangle estimate uses diagonal reflections. | [TeX](notes/neutral.tex) · [checks](checks/neutral) |
| [Screening and center characters](papers/screening.pdf) | In any periodic local limit in dimension at least three, probes trivial on the center have bounded static potential. For connected groups or groups with finite center, probes of equal center character have the same string tension. | [TeX](notes/screening.tex) · [checks](checks/screening) |
| [Perimeter asymptotics](papers/perimeter.pdf) | A Coulomb correction to the weak-coupling perimeter estimate. For the specified compact connected groups and irreducible representations, $\sigma_{\rm W}\le C_\eta\beta^{-2-\eta}$ for $0<\eta<1/3$. | [TeX](notes/perimeter.tex) · [checks](checks/perimeter) |
| [Static sources and string tension](papers/sources.pdf) | A Coulomb energy estimate with finite-volume corrections and an upper bound on rectangular string tension. The probes carry external charges. | [TeX](notes/sources.tex) · [checks](checks/sources) |

### Tools for spatial averaging

| Manuscript | Main claim to check | Source and computation |
| --- | --- | --- |
| [Gaussian factors for nonlinear observables](papers/packet.pdf) | A positive kernel approximation for many simultaneous observables, with explicit control of the integrated absolute error. | [TeX](notes/packet.tex) · [checks](checks/packet) |
| [One-sided path averages](papers/fan.pdf) | A deterministic bound on the propagation of link changes through several levels of spatial averaging. | [TeX](notes/fan.tex) · [checks](checks/fan) |
| [Paths for one comparison direction](papers/doublefan.pdf) | A path geometry for comparing both segment orientations using a single family of coordinate walls. | [TeX](notes/doublefan.tex) · [checks](checks/doublefan) |

### Strong coupling at a fixed cutoff

| Manuscript | Main claim to check | Source and computation |
| --- | --- | --- |
| [Heat baths and the transfer gap](papers/heatbath.pdf) | At fixed spacing for SU(2), a transfer mass above 0.164 through $\beta=0.60$ and above 0.033 through $\beta=0.63$. A separate rectangular area estimate extends to $\beta=0.70$. | [TeX](notes/heatbath.tex) · [rational checks](checks/heatbath) · [Lean](checks/lean) |
| [Transfer spectrum and mass series](papers/transfer.pdf) | At strong coupling for SU(2), separation of the lowest band, two mass expansions through degree 16 in $u=I_2(\beta)/I_1(\beta)$ and remainder estimates for $0<u\le10^{-3}$. | [TeX](notes/transfer.tex) · [data and checks](checks/transfer) |
| [Continuous-time SU(2) Hamiltonian](papers/hamiltonian.pdf) | A volume-uniform lower bound, an eighth-order band expansion and a cutoff estimate for absolute levels. The Hamiltonian coupling $t$ has its own normalization. | [TeX](notes/hamiltonian.tex) · [data and checks](checks/hamiltonian) |

## A finite-volume target

For the Wilson partition function on a four-dimensional torus, define

$$
x(t)=\log\!\left(\frac{Z(t,2t,2t,2t)^2}{Z(2t,2t,2t,2t)}\right).
$$

Hold all bare parameters fixed when changing the lengths. The [directional purity note](papers/purity.pdf) gives two sufficient tests. The rational one requires $\exp x(t)-1\le 1/50$ at any integer $t\ge3$. The second requires $x(t)\le0.06439$ for integer $t\ge22{,}000{,}000$. The large minimum size covers discretization errors in a change of aspect ratio. The observable is the order-two Rényi entropy of a normalized transfer matrix power.

For a finite central subgroup $A$, one can also use the sum over six plane twists divided by $|A|^3$. The [local-field argument](papers/infrared.pdf) explains why this normalization matters. With the stated convergence and reconstruction hypotheses, a successful test with $at$ bounded along the specified subsequences gives a positive physical gap for the local fields. The argument permits cutoff fields with divergent supremum norms. It uses moments of finitely many separated, reflected copies.

## A bounded reading on a single cube

For the ordinary periodic model there is a connection between the [two-volume comparison](papers/covers.pdf) and the [joint law of two cuts](papers/cuts.pdf). Write $F=\log Z$, let $p$ be $F$ divided by four-volume, abbreviate a cube by its side, and set $D_L=16F(L)-F(2L)$. For $L=2t$ and $t\ge3$, the same bare parameters on every rectangle give

$$
0\le D_{2t}\le 65x(t),\qquad 0\le x(t)\le D_t .
$$

To prove this, put $P=p(t,L,L,L)$. Then $L^4[P-p(L)]=x(t)$. Monotonicity of pressure in each length proves the second inequality by comparing $P$ with $p(t)$ on the smaller cube. Increase the four sides of the cube $L$ successively to $2L$. For any one step hold the other three lengths fixed and denote the pressure as a function of the changing side by $f$. Convexity of the log partition function in that side gives

$$
f(L)\le \tfrac13 f(t)+\tfrac23 f(2L).
$$

Indeed $L$ is the convex combination of $t,2L$ with weights $2/3,1/3$ before dividing by volume. The three other lengths are at least $L$, so $f(t)\le P$. Thus the nonnegative deficit from $P$ increases by a factor at most $3/2$ per step. Subtract the initial deficit from the final upper bound and multiply by $16L^4$. The coefficient is $16((3/2)^4-1)=65$.

On the cube of side $L$, let $J$ be the joint density of two opposite complete spatial layers with respect to product Haar probability. The integral operator $S$ with kernel $\sqrt J$ equals $K^t/\sqrt{Z(L)}$ for the unnormalized, positive Wilson transfer $K$, by pointwise positivity and gluing. Hence

$$
x(t)=2\log\operatorname{Tr}S.
$$

This is the order-one-half Rényi entropy of the squared eigenvalues of $S$. The same number above was expressed as order-two entropy at half the time. Any **uniform finite bound** on this one-cube reading at one fixed positive physical side supplies the compactness input of [Section 4](papers/covers.pdf), even if the smallness test fails. Conversely a bound on $D_t$ gives such a reading one doubling later. The [large-distance test](papers/logtest.pdf) still requires control of the ground energies in every subsequential limit. The [finite checks](checks/covers/check_covers.py) include each intermediate pressure step.

## What is missing

An energy measured in lattice steps is divided by the spacing $a$ to obtain a physical energy. A strong-coupling lower bound at fixed spacing gives no such bound along an interacting continuum trajectory. A weak-coupling **upper** bound tending to zero is compatible with very different physical spectra. In particular, the small-energy power law in the weak-coupling note takes two successive limits. It gives no uniform estimate at arbitrarily small physical energies.

The [Yang–Mills group submissions](https://github.com/yang-mills-group/submissions) include a [November 2026 continuum construction manuscript](https://github.com/yang-mills-group/OpenAI-informal-20261115) and separate assessments. The [running-couplings note](papers/running.pdf) isolates specific hypotheses suggested by that work. It does not assume a solution of the continuum problem. The fixed-lattice tests and estimates in the other notes do not require the proposed construction.

## Reproduction

Start in the repository root. A tested environment uses CPython 3.13.9 and the versions in [requirements.txt](requirements.txt). The following commands install the dependencies and run local checks with assertions enabled.

```sh
python -m pip install -r requirements.txt
python -B -X utf8 verify.py
```

Select groups by name, for example `python -B -X utf8 verify.py weak heatbath`. With Lean 4.34.1 available, add `--lean` to include the standalone Lean checks. They cover the [two-cut weighted sums](checks/lean/TWOCUTS.md), the [finite doubling calculation](checks/lean/DOUBLING.md), the [scalar Schur estimate](checks/lean/README.md) and the earlier heat-bath certificates through 0.57. The later interval calculations are in Python.

The short suite reads the stored series. The [Hamiltonian instructions](checks/hamiltonian) and [transfer instructions](checks/transfer) describe the more expensive re-enumerations. In the order-16 transfer calculation, two orders of integration agreed on 13,690,691 calls, of which 5,116,188 returned nonempty tables. A further calculation using different spatial weights agrees through order 12. The computations share geometric and analytic assumptions. Checks of coefficients, sample identities and interval bounds cannot establish the infinite-volume or continuum arguments.

To typeset the papers, install a LaTeX distribution with pdfLaTeX, Latin Modern, TikZ, and the packages in [ymnotes.sty](notes/ymnotes.sty). The builder uses a temporary directory, disables shell escape, checks the final log for unresolved references and layout problems, and writes to `build/` by default.

```sh
python -B -X utf8 build.py
python -B -X utf8 build.py transfer weak
```

The PDFs in [papers](papers) are provided for reading. The sources and human-readable tables are the primary record. For a correction, please identify the paper, the equation or paragraph, and the first inference that fails.
