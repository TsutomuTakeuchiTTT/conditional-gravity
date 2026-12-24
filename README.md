# Conditional information geometry of initial density levels in self-gravitating systems

Numerical companion to **Equilibrium response and local multistability from phase-space filling constraints** by Tsutomu T. Takeuchi (ORCID [0000-0001-8416-7673](https://orcid.org/0000-0001-8416-7673)).

The scripts reproduce a fixed-energy comparison of a diffuse minimum F and a concentrated minimum A. The variable d is the half-width of three positive density levels. The mass, mean density and empty volume are fixed in the width experiment. The labels F, S and A denote the free minimum, the intervening saddle and the filled minimum. The spherical calculation tests stationarity on a separate invariant energy domain.

## Quick start

Use Python 3.12 on Linux. The reference run used CPython 3.12.16. From the repository root run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py figures
```

The numerical inputs are distributed here. No account, external observations, network connection or TeX installation is required after installing dependencies. The figure command writes 11 article PDFs to `build/figures/main/` and 12 supplementary PDFs plus the LaTeX table rows to `build/figures/supplement/`. Figure 5 uses two separate assets. The article places the original finite-difference error plot in the appendix as Fig. 10.

## Select a calculation

| Command | What runs |
| --- | --- |
| `python reproduce.py check` | Verify SHA-256 checksums for 204 supplied data files and check selected physical values, indices, signs and limits. |
| `python reproduce.py figures` | Regenerate the entire figure set from the supplied reference tables. |
| `python reproduce.py legacy` | Clear the original inputs in the work copy, solve the original benchmark problems and rebuild the ten original figure assets. |
| `python reproduce.py verify` | Repeat the legacy calculation, run the stored-state tests for R0–R4 and the independent calculations and crossing checks in R5, then regenerate every figure. |
| `python reproduce.py all --jobs 2` | Recompute the numerical sweeps, including the high-precision repeats, before the verification and plotting steps. This is the most expensive mode. |

Each calculation works in a new directory under `build/<mode>/work/` and leaves all reference data untouched. To repeat a run use a new path, for example `python reproduce.py figures --out build/figures-second`. Failed runs leave the working directory for inspection. Run without Python optimization so all numerical assertions are active. The driver sets single-threaded BLAS and headless Matplotlib. The jobs argument controls the main R1–R3 scans. R4 and R5 use up to four processes. Use the individual phase guides for detailed controls.

## Expected numerical checks

* The four-shell critical inverse temperature is 26.5513346510. The two regular-contact density-response ratios are 0.0924911700 and 0.4364227929.
* At specific energy −0.594, c = 1720 and resolution 1536 × 512, the difference C(A) − C(F) changes from about +0.000306232 to −0.000317826 between d = 430 and 1032. The equal-cost half-width is approximately 833.160452. The negative indices at that crossing are 0, 1, 0.
* The same calculations on the 1024 × 512 grid give a crossing near 840.160730. Both grids also show the reversal at −0.5945 and −0.5935. The central energy was chosen after pilot calculations.
* The unfilled spherical examples have a common mean-square density of 20.37048 on the normalized phase volume. The two underlying label moments are 1773.75 and 2029.60. See `R5/results/spheres_check.csv` for the independent boundary value solution.

For the source-to-figure index and numerical conventions see [REPRODUCTION.md](REPRODUCTION.md). Checksum equality applies to the supplied reference data. Floating-point roundoff, font versions, plotting backends, timestamps and platform details can change regenerated files. Compare numerical results using the stated tests.

## Citation

If you use these calculations, please cite the accompanying paper and the software. Include the release tag or full commit hash so that readers can reproduce your results.

* **Paper**

  Tsutomu T. Takeuchi, *Conditional information geometry of initial density levels in self-gravitating systems: Equilibrium response and local multistability from phase-space filling constraints*.

* **Software**

  Tsutomu T. Takeuchi, [conditional-gravity](https://github.com/TsutomuTakeuchiTTT/conditional-gravity), with the revision used. See [CITATION.cff](CITATION.cff) for machine-readable software metadata.

## Licenses

Copyright (c) 2026 Tsutomu T. Takeuchi

| Material | License |
| --- | --- |
| Python code, code examples, requirements files, Git configuration and the GitHub Actions workflow | [MIT](LICENSE) |
| Reference data (CSV, JSON and NPZ), checksum lists, documentation text and citation metadata | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |

When sharing the data or documentation, credit the author, link to the source and license, and indicate any changes. The following example credits an adapted table.

> Adapted from [conditional-gravity](https://github.com/TsutomuTakeuchiTTT/conditional-gravity) by Tsutomu T. Takeuchi, © 2026, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected rows and rounded numerical values.

These terms cover the author's contributions to this repository. The accompanying paper and third-party dependencies retain their own terms.
