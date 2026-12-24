# Conditional information geometry of initial density levels

Numerical material for T. T. Takeuchi, *Conditional information geometry of initial density levels in self-gravitating systems*. The combined Supplement covers the reconstruction of Appendix F (S1–S2) and the fixed-input tests (S3–S5). Units are G=M=R=mu=1. Python indices start at zero. Shell labels in the paper and data start at one.

## Reproduction

Tested on Linux with CPython 3.12.16. Run in this directory, with assertions enabled. Keep an untouched copy for comparison. The commands write the CSV tables and figures locally. No external data are needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 run_r1.py --jobs 4
python3 switch.py --jobs 4
python3 exploratory.py
python3 extent.py
python3 audit.py
python3 plot_r1.py
```

The R0 directory contains the high-precision calculation and input tables for S1–S2. To regenerate those two figures and the table, run the R0 README commands in that directory and collect R0_wells.pdf, R0_limits.pdf and R0_rows.tex from that directory. The two shared modules model.py and benchmark.py are identical in both workflows.

To repeat the precision comparison, run the following after the 55-digit calculation.

```sh
mkdir -p high
(cd high && python3 ../run_r1.py --precision 75 --jobs 4 && python3 ../switch.py --precision 75 --jobs 4)
python3 audit.py --high high
```

## Design and interpretation

* run_r1.py uses the analytic Jacobian of the fold equations. For K1–K3 and R1–R3, the sign indicates a single shift of 5e-6 in K or 1e-5 in radius. M signs run over K1,K2,K3,r1,r2,r3, with steps 1e-6 and 2e-6. Only these reference perturbations use the inverse construction in benchmark.setup to generate the starting model. The perturbed K values are fixed during the solve. Q labels give 10000 times the profile amplitude. This separate family uses four equal radial intervals and a prescribed volume-averaged quadratic profile. Its approximate initial state only seeds Newton iteration. The profile and range were chosen in exploratory work. The samples are local tests and examples, not a prevalence survey.
* results/folds.csv contains the 91 solutions, including v normalized by v_p1=s1, transverse curvature and both input and output variables. The determinant of the augmented Jacobian depends on the normalization. E and beta are evaluated separately for each model. BG_zero is the double-precision estimate of the null eigenvalue.
* results/comparisons.csv stores 688 relative-offset and 158 fixed-threshold equal-cost comparisons, each keyed by case, mode, k and d. For relative offsets, delta=0.001/2^k. For fixed thresholds, k=-1. Each model has its own E_star. The fields tc and tM are offsets from E_star. gap is divided by delta, barrier by delta cubed. absolute_barrier retains the original units. cost_difference is the working-precision residual. states.csv gives F, S and A in that order. The restricted spectra are Euclidean in density coordinates. negative_beta uses only the mass constraint. shifts.csv stores [tM(0.3)-tM(0.7)]/delta^3 and the Taylor prediction.
* switch.py takes the midpoint of the two equal-cost energies for each fixed-c model and resolves the stationary equations for BOTH widths at the same energy. results/switch.csv contains 79 pairs at step zero. Eight additional pairs sample the Q5500 curve. One step is a quarter of the energy separation. The column difference is active minus free cost. slope is beta_F minus beta_A. Column suffixes identify stationary states.
* audit.py reconstructs the tabulated states at 60 digits. It projects the mass-coordinate Hessian on an explicit tangent basis and checks inertia using principal minors. The original solver uses a double-precision orthonormal null space in density coordinates. Only the inertia is invariant. Tables retain up to 32 significant digits for arbitrary-precision values, so recomputed residuals from CSV differ from internal residuals. precision.csv compares serialized diagnostics. A zero here means agreement after rounding.
* exploratory.py records unsuccessful direct starts further from the fold in exploratory.csv. Complex iterates and negative masses are failures of this local initialization. They say nothing about other solutions. extent.py instead fixes -h and solves 16 simultaneous equations including equality of cost, varying E and c. It follows two branches at d=0.7 in steps of five times the starting value of -h at delta=0.001, then bisects the first observed change in sign of the active minimum eigenvalue 22 times. In extent.csv the final rows per profile are bisection evaluations in execution order. The bracket also contains a sign change in dc/d(-h). Values very close to zero are sensitive to double-precision eigensolvers. The extent and exploratory runs use 55 digits only.
* plot_r1.py regenerates vector and raster versions of Figs. S3–S5. All fixed-energy classifications refer to constrained costs in a four-shell model. No time evolution or phase-space resolution sequence is included in these tests.
