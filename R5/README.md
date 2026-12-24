# Independent numerical checks for Section S16

Use the pinned requirements in the parent directory. Run from this directory with assertions enabled. Run in a copy to retain the supplied reference outputs. The following commands replace only files in results/. Keep the sibling R1, R2, R3 and R4 folders in place. No external observations or network calls are used.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B local.py
python3 -B independent_spheres.py
python3 -B check_grids.py
python3 -B crossing.py
python3 -B summary.py
```

The largest grids are processed by up to three workers. The two process pools can each be reduced to one worker. The last script checks tabulated classifications and counts across phases. Floating-point errors quoted in the paper describe the supplied run. Numerical libraries and hardware can change the last digits.

## What was computed

* local.py reconstructs the mixed Fisher element in joint probabilities, solves an auxiliary two-cell primal problem at nonunit mean, differentiates a locally filled exponential family and computes the four-shell Newtonian interaction by integration. It eliminates two masses by the mass and energy equations. The scalar stationary condition for the remaining mass and a nine-point stencil give the reduced energy and density derivatives. It reads R0 values for comparison. Symbolic assertions check the leading barrier, the equal-cost cancellation and the cubic shift. The output local.csv records absolute differences, including rounding of input reference values.
* independent_spheres.py solves the radial Poisson equation on a unit interval with three integral constraints. It starts from an analytic profile and consults R4/results/spheres.csv only after all solutions have been found. In spheres_check.csv the rows with order 26 are the fine runs. mean_square and label_square are the two moments in Table S12. retained_fraction is their ratio within a stationary state. It has no time dependence.
* check_grids.py uses the stored dual vectors from R4. It reconstructs the constrained states by quadrature, bisection and a matrix-free eigenproblem. It evaluates Eq. (80) on a logarithmic integration variable. In grids_check.csv the first three rows for each grid are the crossing triplet, followed by 17 samples on A. root 0, 1 and 2 denote F, S and A. trial_cost_decrease refers to one feasible allocation at half-width 1204, before reoptimization. It is a lower bound on the possible reduction at fixed cell densities.
* crossing.py deliberately reuses the R3 nonlinear solver. It repeats the optimizations for the two minima at perturbed widths using the R4 crossing as a starting point. At fixed energy it first computes the cost slope by centered differences. It then uses the difference in energy multipliers to restore equality at a new energy. In crossing.csv dC and dE are the analytical predictions and fdC and fdE are centered differences. max_gap is the larger absolute mismatch in the two equal-cost solves.
* summary.py recombines individual R1 and R3 states, checks the signs at the R2 folds and verifies the R5 output counts and selected error bounds. ordering.csv compares the last and first recorded root at each energy. In the five-root case these are different from the first local pair. All counts refer to the stored continuation windows.
