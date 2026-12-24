# Product grids in radius and speed

## Product-grid reproduction

Tested under Linux, CPython 3.12.16. Start here in the directory containing requirements.txt. The job count may be reduced on systems with fewer cores.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
cd R2
for digits in 50 75
do
    python3 experiment.py --dps "$digits" --jobs 4
    python3 boundary.py --dps "$digits" --jobs 4
    python3 boundary.py --dps "$digits" --extension --jobs 4
    python3 boundary.py --dps "$digits" --radial32 --jobs 2
    python3 common.py "$digits"
done
python3 audit_r2.py
python3 figures.py

```

To verify the shipped tables without repeating the solves, run python3 audit_r2.py in R2/. The audit also regenerates precision.csv and endpoint_scaling.csv. Figure generation requires the sibling supplement directory.

## Method and files

1. model.py supplies the shell interaction, levels and Newton routine used in R0. product.py implements the radial recurrence, analytical first derivatives, central velocity tilt and the crossing equations. Grid.state uses b=log f and the scaled shell masses y. The potential increment for shell i is linear in the new mass. After exponentiation it gives a positive Lambert W solution. The free and active states share an energy. The fifth equation uses either equality of costs or a prescribed energy. The reduced active cost uses the dual kernel value at the moment solution.
2. experiment.py first uses a double-precision scan of the BG energy derivative at 1,201 log-central-density parameters per grid. scan.csv covers 25 grids. profiles.csv records the seven curves at V=1.5 and four speed bins. A zero count means that the sampled derivative detected no negative-to-positive change. The nine validation grids in folds.csv were selected after exploratory calculations. They test existence and resolution sensitivity. Additional turning points are outside this local test.
3. comparisons.csv reports one crossing per successful grid, relative offset and width. The code reports pairs only when both widths pass. The ten relative offsets are 0.01/2^k, k=0,...,9. The two widths are fractions of c. The three extra trials at c=1740 use k=-1. failures.csv logs unsuccessful pairs, including rejected branch assignments and out-of-domain iterates. Their broad-width endpoints are checked independently. The two-width midpoint test uses k=0,4,9 where both crossings were found. window is the absolute separation of the crossing energies, shift is narrow minus broad divided by delta cubed. barrier and gap are scaled by delta cubed and delta, respectively. Empty midpoint fields denote an unscheduled midpoint check.
4. states.csv records the three stationary states for each retained comparison. The stored a, b, alpha, beta, z and h allow reconstruction of the cell probabilities using Grid.state and Grid.masses. The direct checks recompute gravitational energy, all stationarity equations, mass and level constraints, empty fractions, and KL costs from the kernel. ev1 and ev2 are the two lowest eigenvalues on the mass-and-energy tangent after scaling mass perturbations by inverse square roots of cell masses. Only the inertia should be compared to the density-coordinate spectra of the four-shell study.
5. boundary.py fixes H=-h/c and uses the volume equation to eliminate c. The four unknowns are a_F, a_A, log f and z. The tangent calculation records dc/dH. The determinant is the Jacobian of active energy and tilt stationarity in a_A and log f after elimination of the kernel. A sign bracket in this determinant is checked against the full projected spectrum and the threshold derivative, then refined by bisection and secant updates. traces.csv contains all iterates and limits.csv the final roots. extra_ denotes the N_v=20,24 checks. nr32_ denotes the separate (32,8) run. The endpoint estimates describe only the tracked branches.
6. common.py uses the continuation tables to start the follow-up calculations at c=1720. common.csv and common_states.csv give the midpoint and equal-cost results at N_v=4,8. The threshold was selected from the overlap of the intervals. Energies are shared within each grid, independently located across grids.
7. audit_r2.py checks the inertia using the low rank of the gravitational and single-cell terms. In scaled coordinates the Hessian is the identity plus a correction supported on the shell sums and one cell. The audit projects those columns orthogonally to the two constraints, performs a thin QR decomposition and diagonalizes the compressed matrix. The main calculation uses the full tangent null space. All 642 retained stationary solutions are checked. Precision differences use stored values with up to 38 significant digits. Zeros denote agreement after serialization. The initial grid scan and spectral signs use double precision.
8. endpoint_scaling.csv compares the model in Section S9 with the roots found by nonlinear continuation. The two additional velocity grids were computed after deriving the estimate. The estimated constants apply to the reduced cubic cost. The test keeps the radial discretization fixed. The calculations concern local constrained minima and do not evolve a Vlasov distribution.
