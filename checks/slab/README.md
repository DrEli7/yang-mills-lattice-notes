# Slab checks

Run `python -B verify.py slab` at the repository root. These checks use the
Python standard library and NumPy. Assertions must be enabled.

* `check_geometry.py` enumerates 72 pairs of adjacent slabs in dimensions
  two through four. It tests reflection, parity at a diagonal, classification
  of the split and unsplit faces, and the endpoint data at a bond cut.
* `check_entropy.py` compares four slabs with one hidden variable to the
  alternating join of their margins, for 40 seeded laws. The reflection
  reverses a binary label. It checks the energy cancellation, the entropy
  inequality after conditioning on walls, and the rank-one form of the
  reflected pair law at a fixed middle wall. The input law need not be
  reversible.
* `check_kernel.py` uses the six permutation matrices of three letters.
  It enumerates 46,656 changes of frame, checks 20 paired-edge conditional
  integrations and tests the Gaussian localization at 120 parameter
  choices. Reversing only one orientation, omitting a density, or dividing
  an arbitrary positive kernel by a Gaussian gives negative controls.

The cases are finite. They do not verify the limit of the recentered
measures, the density of the convolution range for general compact groups,
or a positive mass gap.
