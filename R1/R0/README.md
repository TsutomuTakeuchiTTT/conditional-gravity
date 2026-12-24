# Conditional information geometry of initial density levels

Independent high-precision reconstruction of the finite-cell equilibria in Appendix F of T. T. Takeuchi, *Conditional information geometry of initial density levels in self-gravitating systems*. This is a self-contained implementation of the equations in the submitted manuscript. The nonzero energy offsets, level widths and grid sizes are deterministic. No external data files or network calls are needed after installation.

## Reproduce the results

Tested with CPython 3.12.16 on Linux. Run in the directory containing this file. The commands overwrite the generated files. Keep an archival copy for comparison.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
python check.py
python figures.py
```

Run Python with assertions enabled. All outputs in results/ are CSV files with a header row. The scripts use mpmath with 55 decimal digits for the reference run. Arbitrary precision values are written with up to 32 significant digits. Null-space projections and eigenvalue classification use double precision. Residuals and differences are computed before CSV rounding. Near-zero values can vary with the numerical libraries.

## How the computation works

* model.py implements unit-mass Newtonian shells, product grids, the pooled conditional kernel and the local Newton equations with an analytic Jacobian. In the active set, log odds against the pooled free cells are z_i + h_i/e. The intercept and slope enforce mass and occupied volume. The Schur complement eliminates these variables before testing stability. All indices in the Python API start at zero.
* benchmark.py derives the critical kinetic energies using the lowest generalized eigenmode, with the last density fixed by mass conservation. It differentiates the bordered equations with the first density and energy fixed. For the residual R(Y,x,t), each first derivative solves a linear system with matrix R_Y. The right sides for the second derivatives are -R_YY[Y_x,Y_x] and -R_YY[Y_x,Y_t]. For the third derivative in x the right side is -R_YYY[Y_x,Y_x,Y_x] - 3 R_YY[Y_x,Y_xx]. The final component gives derivatives of Phi_x. The code then compares direct nonlinear KL values and solves for their crossing using the envelope derivative. The theoretical cubic coefficients enter the comparisons only.
* run.py generates the tables, constrained cost landscape and two quadrature checks. It also covers the mixed volume test, regular contact, critical scaling and negative offsets. The finite-difference step grids and multiprecision stopping rules are specific to this reconstruction. The tiny last-digit differences in the mixed finite differences are sensitive to arithmetic precision.
* check.py verifies the printed Appendix F.5 values to their tabulated precision, tests signs, residuals and grid assembly, and repeats all 16 equal-cost calculations at 55 and 75 digits. The largest absolute difference across four scaled observables must be below 1e-20. This precision comparison is a numerical diagnostic.
* figures.py generates the two figures as PDF and PNG, and the table rows from the CSVs. The vertical axis of Fig. S1 uses the free minimum as the cost origin. Its interpolant uses the exact computed slopes at nodes on either side of filling.

## Data dictionary

| File in results/ | Meaning |
| --- | --- |
| volume.csv | F.1 mixed Hessian, normalized coupling, crossed differences and residuals |
| regular.csv | F.3 contact response, one-sided ratios and finite-step errors |
| critical.csv | F.4 and F.5 derivatives, contact curvatures, fixed-energy and fixed-beta tests, kinetic energies and predictions |
| scaling.csv | Free and filled density increments divided by their square-root and linear predictions at opposite energy offsets |
| coexistence.csv | One row per width and positive offset. tc and tM are signed energies relative to the fold. gap and barrier are scaled by delta and delta cubed. cubic is (tM - a2 delta squared) divided by delta cubed. |
| states.csv | Free minimum F, saddle S and active minimum A at each crossing. Columns include densities, Hessian eigenvalues, Morse indices, minimum empty fraction outside the active set, and comparisons with the fixed-density map. Empty z and h fields indicate an inactive model. |
| negative.csv | Stable free contact and active solution at half the signed contact offset |
| shift.csv | Difference between tM for d=0.3 and d=0.7 divided by delta cubed, limit and fractional error |
| landscape.csv | Profile at d=0.7 and delta=0.001. Coordinates are x/delta, excess cost/delta cubed and derivative/delta squared. |
| quadrature.csv | Gradient integral vs direct barrier and equal-cost difference for that profile |
| precision.csv | Absolute differences of the scaled diagnostics at 55 and 75 digits |
| grid_tests.csv | API tests with 4, 6, 16 and 15 cells. The last three have two active cells. |

## Extension to other grids

Use mp.dps = 55 before constructing the model. Provide decimal strings, integers or mpmath values for exact inputs. The function product_grid(r,v) takes independent radius and speed edges starting at zero. Use an outer radius of one for this normalization. The speed index runs fastest. For a local solve provide an energy E, a nearby mass and multiplier seed, and a candidate active set with at least one free cell. Model.seed adds the logit variables. Model.diagnostics checks the solved kernel, complementary conditions and constrained spectra. See test_grid in check.py for a complete example. The dense solver needs a regular local system and a positive iterate. It does not search globally for folds or infer active sets automatically. The four-cell fold parameters belong to benchmark.py.

The precision experiment holds the critical model fixed and reduces the filling offset. The product grids test the solver with grid-dependent thresholds. A physical refinement study requires a separate sequence at fixed physical parameters.
