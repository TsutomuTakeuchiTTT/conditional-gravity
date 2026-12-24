# Joint refinement of the radius and speed grid

Use Python 3.12 with the packages in ../requirements.txt and assertions enabled. The working directory is R3/. A complete set of results is supplied. Re-running scripts replaces the corresponding results. To verify the saved multipliers directly, run the audit alone.

```sh
python3 experiment.py --jobs 4
python3 checks.py
python3 response.py
python3 audit.py
python3 figures.py
```

The first command runs 22 independent grid and width pairs. Reduce the job count on machines with limited memory. The option --only 24 48 selects radial counts for a short test. Run every grid before the remaining commands. The figures are written to ../supplement/. The coarse-grid audit also reads ../R2/results75/common_states.csv. All scripts operate offline. The plots, root data and diagnostics are deterministic up to solver precision. Different BLAS libraries can affect the final rounded digits, especially near turning points.

## Computation

* multi.py solves for n shell potentials scaled by minus beta, three log normalizers and beta. Indexing starts at zero in the code. Each unfilled kernel is separable in shell and speed. Only cells exceeding the unpenalized volume limit require a local multiplier solve. The Newton system uses shell sums of these corrections. Above 128 shells a tridiagonal inverse for the off-diagonal Green function and a four-dimensional Schur complement reduce the solve. Diagnostics reconstruct the full joint probabilities independently of this acceleration. The tangent spectrum is evaluated after enforcing active constraints and the three conserved level weights. The microcanonical spectrum also projects out the energy. The empty-level distribution follows from slack.
* paths.py samples theta, brackets fixed-energy roots, refines sampled extrema and uses the envelope slope to locate equal costs. The interval is [-1.8,2.6], with step 0.02. For n up to 48 we add a 0.001 mesh from -0.025 through 0.930, and for n=24 a 0.0001 mesh from -0.003 through 0.0119. Root counts are specific to this scan. In particular near a contact a very short loop or a tangential intersection can fall between samples. Equal-cost roots for n=48 use the targeted interval [-0.6193,-0.6166]. The n=24 local pair is evaluated at the R2 midpoint, with the original high-precision crossings in R2/.
* experiment.py uses a fixed speed cutoff of 1.5. The same three levels and volume fractions are used at every resolution for each d. The tags R2, low, fixed and test mean -0.6566682385727756, -0.620, -0.600 and -0.594. The last was selected after pilot comparisons. The tag equal means that both minima have the same cost at the energy computed for this specific grid and width. These energies are separate from the fixed tests.
* checks.py follows the three selected roots to -0.5945 and -0.5935 on the two finest grids. It also computes the unrestricted BG fold, its tangent ratio and the next-cell deficit. The large auxiliary ceiling suppresses filling only when tracing this reference BG curve. The first and second contacts in the physical run use 1720.
* response.py resolves the stationary equations at d plus and minus 0.1 and 0.01. It compares centered derivatives with the envelope formula at 48 base solutions. The smaller step preserves all active sets. The larger step changes one cell for the broad concentrated state on the finest 3 to 1 grid.
* audit.py uses a separate cell reconstruction, bisection for the capacity multipliers and integer shell antiderivatives. It checks energy, occupancy, mass, field, direct versus dual cost, stationary ordering and spectra. At 24 by 8 it explicitly projects the full tangent, and compares the first three roots for each width to the earlier high-precision calculation. The 250 records comprise 226 entries from experiment.py plus 24 from checks.py. The response offsets, auxiliary folds and samples along the continuation curve are separate.

## Tables and stored states

Files with suffixes n_v_d use the number of shells, speed bins and level half-width. curve contains sampled theta, energy, inverse temperature, derivative, count and volume. extrema contains refined turning points selected by the scan. contacts gives the first and second contact and potential and kinetic contributions to the candidate gaps. critical.csv includes the unrestricted BG fold, second cell (12 denotes shell 1, speed bin 2), mode ratio and physical contact gap. response.csv contains the derivative check.

states and near contain the selected solutions. root is zero based in order of increasing theta. peak denotes central density. count, volume and mass refer to all filled cells, shells and speeds count the distinct occupied indices among them. edge is the maximum unpenalized log load in unfilled cells. minH is the smallest positive scaled multiplier or zero for no filling. err covers the level and field equations and filling equalities. ev and ev2 are the two lowest eigenvalues in the joint probability coordinates of Section S10. negative is the number of negative eigenvalues, checked using a positive second eigenvalue. canonical omits the energy projection and is diagnostic only.

dual and extra NPZ archives hold the x vectors for states and near, keyed by tag_root, for example test_2. Load these with numpy.load and use Grid(n,v,1720,d).evaluate(x,details=True) to recover mu (joint probabilities), R (kernel divided by cell volume), p (density), mask and the positive multipliers H in mask order. The independent audit writes audit.csv and comparisons.csv. The latter uses the difference between the last and first roots for gap, including the fifth versus first root at the R2 energy on the coarsest grid. Its volume and mass columns describe the last root.
