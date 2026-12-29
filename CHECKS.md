# Reproducing the checks

The proof is in [corners.tex](corners.tex). The PDF was built with Tectonic. The scripts use ordinary quadrature, matrix algebra and floating-point arithmetic, including one high-precision calculation. The tolerances are regression checks. They do not give rigorous bounds on truncation errors.

Run these commands in the repository root with assertions enabled. The checks were rerun on 29 December 2026 using Python 3.14, NumPy 2.5.3 and SciPy 1.18.1 for the numerical linear algebra, and Python 3.11 with mpmath 1.3.0 for the spectral check. One environment with all three packages can also be used.

```sh
tectonic corners.tex
python -B jv_corner_check.py
python -B jv_fp_geometry_check.py
python -B jv_loewner_geometry_check.py
python -B jv_zeta_bridge_check.py
python -B jv_angle_check.py
python -B jv_mp_check.py
```

## Interpreting the output

|Program|Comparison|Representative result|
|---|---|---|
|[Corner matrices](jv_corner_check.py)|Exterior Schwarz–Christoffel recursion on a square and a regular hexagon versus quadrature for the log-coordinate operators|At n = 144, the largest difference between the finite cutoff shifts and their continuum predictions was below 0.013.|
|[Fekete–Pommerenke](jv_fp_geometry_check.py)|A Fourier calculation with the two arclength maps versus the real Grunsky resolvent|The gaps at n = 144 were 0.00612 and 0.00598.|
|[Loewner](jv_loewner_geometry_check.py)|Boundary ODE for the rounded sector, then the polygon formula against Grunsky determinants|The largest sector discrepancy for 11 angles was below 2 × 10⁻¹³. The two hard determinant residuals at n = 144 were 0.00105 and 0.00033.|
|[Zeta](jv_zeta_bridge_check.py)|The interior cap identity for the square and equilateral triangle via independent spectral zeta formulas|At 55 decimal digits both differences were below 4 × 10⁻⁵⁵.|
|[Angle function](jv_angle_check.py)|The one-dimensional evaluation in Corollary 11.3 versus the difference of discretized log-coordinate determinants|Ten values of γ from 0.35 to 1.85, including 1. The largest discrepancy on the finer grid was below 2.4 × 10⁻⁹.|
|[Polynomial compression](jv_mp_check.py)|Direct area moments on six pairs of circular arcs versus the Meixner–Pollaczek compression. A separate pair of shifted Gaussians tests Theorem 11.1 for four weights.|At orders 2, 4, 6, all area comparisons were within 5 × 10⁻¹⁵ in this run. The largest absolute residual for the nonsymmetric test at n = 512 was below 0.001.|

## Two normalization checks

In the first three programs the smooth parameter is t = 1/n, with r = exp(t). Using 10n columns to approximate the inner index of the hard matrix leaves a truncation error. Increasing the inner stop from 5n to 10n changed the n = 144 values by about 0.00078 and 0.00122. Cutting at n would impose a second hard cutoff and change the predicted limit. The script prints this case separately.

For γ = 1.5 the two-corner calculation gives approximately 0.143397239 for the hard finite part and −0.197588884 for the smooth one. The universal shift **per corner** is half their difference, about 0.170493061. Four times this number gives the shift for a square. The first program prints this comparison with the opposite sign because it reports smooth minus hard.

The high-precision calculation tests the **interior** identity on two domains with explicitly known spectra. It does not test the general exterior determinant or the uniform heat estimate used for small caps. None of the scripts tests the arbitrary Jordan boundary criterion.
