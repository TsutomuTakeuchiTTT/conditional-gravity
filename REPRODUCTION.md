# Map from the article to the numerical sources

All paths start at the repository root. The driver makes a working copy before running the individual scripts. Running a phase script directly can overwrite outputs in its working directory.

| Article figure | Numerical data | Plotter |
| --- | --- | --- |
| 1 | legacy/data/plot_evaluations.json, capacity | legacy/code/make_figures.py |
| 2 and 10 | legacy/data/regular_finite_differences.csv | legacy/code/make_figures.py |
| 3 | legacy/data/critical_results.json | legacy/code/make_figures.py |
| 4, 6, 7 and 8 | legacy/data/unfolding_results.json | legacy/code/make_figures.py |
| 5, full and enlarged views | legacy/data/landscape_v03.json | legacy/code/make_figures.py |
| 9 | R4/results/width_*.csv and match_*.csv | R4/plotwidth.py |

| Supplement | Calculations | Figures |
| --- | --- | --- |
| S1–S2 | [R1/R0](R1/R0/README.md), arbitrary precision, separate checks of the original model | S1–S2 and R0_rows.tex from R1/R0/figures.py |
| S3–S5 | [R1](R1/README.md), fixed kinetic profiles, shell perturbations | S3–S5 from R1/plot_r1.py |
| S6–S9 | [R2](R2/README.md), radial and speed grids, single-contact calculations | S6–S8 from R2/figures.py |
| S10–S13 | [R3](R3/README.md), two refinement sequences, multiple filled cells | S9–S11 from R3/figures.py |
| S14–S15 | [R4](R4/README.md), virial checks, width scans and spherical field | S12 from R4/figures.py |
| S16 | [R5](R5/README.md), local coefficients, constrained spectra, crossing slopes and independent collocation | Table S12, rows with order 26 in R5/results/spheres_check.csv |

## Original computation

The original four-shell code is retained under `legacy/code/`. Its historical filenames identify the source programs. The scripts in `legacy/recompute.py` run in dependency order. The only adjustment to the original plotter creates its manifest directory automatically. The regular, critical and unfolding JSON records originally used Python 3.13.5. The environment pinned in this repository can regenerate their numerical values with Python 3.12. The legacy numerical archive precedes the arbitrary-precision reconstruction in R1/R0.

For Figs. 2 and 10 the numerator uses an active-side difference at each of seven magnitudes from 1e-6 to 1e-4, and the denominator uses the analytical free slope. In S1 both slopes use differences at five magnitudes from 1e-5 to 1e-9. The two finite-step estimators converge to the same contact ratio. Fig. 5 integrates gradients at the original equal-cost energy estimate. The high-precision comparison in S2 determines the crossing by evaluating both costs directly. The energy offsets agree within 4e-20.

## Scope of the tests

The R3 and R4 finite-grid comparisons use a fixed speed cutoff. The physical velocity domain, gravitational interaction, mass and level volumes are held fixed along each refinement path. The two spherical families use an invariant energy cutoff with support and energy determined self-consistently for each case. The negative index counts directions of decreasing statistical cost on the specified tangent space. The calculations do not integrate a time-dependent Vlasov collapse.

The root driver checks the shipped data before starting a run. For direct reproduction of the original plot values without a long parameter sweep, use the legacy mode. For all scans the guide in each phase describes the numerical resolution and search window. A repeated sweep can show small machine-dependent differences near contacts. Inspect the log and retained working data if a tolerance is exceeded.

## Optional rendering comparison

For this revision the 23 regenerated one-page PDF assets matched their corresponding article and supplement assets at 144 dpi. The file render.sha256 stores the SHA-256 digest of each row-major RGB buffer, without an alpha channel, and the digest of the generated table source. Once the figures command has completed, the following optional check uses the same renderer.

```sh
python -m pip install PyMuPDF==1.26.6
python render_check.py build/figures
```

This test is deliberately sensitive to font and platform changes. Metadata and creation times are excluded. The numerical check and the rendered comparison serve different purposes.
