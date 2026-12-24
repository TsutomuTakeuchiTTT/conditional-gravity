# Width response and collisionless steady states

Use the environment in ../requirements.txt with assertions enabled. Run the following commands from R4/. The supplied ../R3/results/ directory is required for the fixed-grid checks. Keep an untouched copy because the scripts overwrite their own output files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 sphere.py
python3 verify.py
python3 figures.py
python3 width.py
python3 plotwidth.py
```

The first and fourth commands use four workers. The worker count can be reduced in the scripts for machines with limited memory. For an audit of the stored spherical profiles and R3 endpoint derivatives only, run verify.py. The table and plot files do not require a live external service.

## Reproduction map

1. sphere.py solves the spherical Poisson equation up to the first zero of the relative potential, using dimensionless variables from S14. It splits both radial and speed integrals at contact and adjusts three parameters to recover the three normalized volumes. The integration starts at x=1e-6 with the regular central series. The lower and higher resolutions are those in S15. In results/spheres.csv, z0 and z1 are log ratios to the last positive level for the central unpenalized proportions. beta is B/psi, where psi is the central relative potential. vol is the full six-dimensional volume of the invariant support. The physical density unit is its inverse. The quantity poisson is the absolute residual of the integral normalization c m(X)/I=1. The level residual is relative. The change columns are unsigned differences between resolutions. The profile files store radius, relative potential divided by its central value, enclosed mass and physical spatial density.
2. verify.py interpolates the saved relative potential with a cubic Hermite spline using the enclosed masses to set the derivatives. It evaluates fresh quadratures for the interior mass and exterior potential, using bisection for the occupied volumes. The radial integral starts at the first tabulated radius, below 6e-9. Results are in field.csv. In product.csv it checks the 48 fixed-energy solutions listed in R3/results/response.csv by reconstructing the cells via bisection and integrating the variance formula with a 32-node Gauss rule. The energy uses the shell field recovered from the saved dual coefficients. The virial sum is for the hypothetical isolated interpretation of these distributions. It diagnoses the finite boundary.
3. figures.py creates ../supplement/R4_support.pdf from the stored stationary spheres.
4. width.py loads the free and concentrated equilibria at the narrow width on four grids, traces the latter in 17 steps including both endpoints and refines each bracketed equal-cost width at energy -0.594. The free solution is independent of width. We re-solve for all three roots and verify projected Hessian signs at the crossing. The width_N.csv files contain the sampled concentrated states. match_N.csv files contain the three roots at equal cost in increasing order of central log load. The gap uses the free reference. Slopes are endpoint derivatives. The width_N.npz files contain the corresponding dual vectors in track and triplet arrays. N denotes radial count. Other column meanings follow ../R3/README.md.
5. plotwidth.py draws results/R4_width.pdf for the main manuscript. The symbols at zero on the left mark solved crossings. The right panel uses the 1536 by 512 grid.

All examples in S14–S15 use stationary allocation and field equations. They do not simulate relaxation. The four invariant-support calculations use their individual domains and energies. The common-energy comparison uses the radius and speed product grids.
