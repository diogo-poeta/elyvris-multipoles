# Tests

The tests were started on 1 December 2026, before the package code, as the first step of the MENP successor. They check three things:
- that MENP's own published demo results are reproduced;
- the errors in MENP (E1–E5 in `MENP-REVIEW.md`), and that the corrected code does not have them;
- the physics: against exact solutions (Mie theory), published results and MEEP simulations.

Two pieces of code are tested:
- `reference/minimal_me.py`, a deliberately minimal multipole function: MENP's formulas, translated line by line, with a switch `menp_compat`:
  - `menp_compat=True` reproduces MENP exactly, errors included;
  - `menp_compat=False` is the corrected version: symmetric Qᵐ, a surrounding medium `n_medium`, and finite values at r = 0.
- The package, `elyvris_multipoles/` (named in D6; `menp2/` before 5 Dec 2026). `test_package.py` checks that, on the same inputs, it gives the same numbers as the reference, so every check of the reference applies to it. The parts with no counterpart in the reference (the anapole indicator, the file readers, the Bessel functions and the spherical multipoles) are tested on the package directly.

The Mie tests use `elyvris_multipoles/mie.py` (moved from `reference/mie_sphere.py` on 4 Dec 2026, D4), which gives a sphere's exact fields and coefficients (Bohren & Huffman 1983, ch. 4, doi:10.1002/9783527618156).

## How to run

1. Get MENP's demo data, once. This needs about 450 MB of disk, all in `third_party/MENP/` and `tests/data/`, which git ignores. In a Unix shell (Linux, macOS, or WSL on Windows), in the project folder:

   ```bash
   bash tools/get_menp_demo.sh
   ```

   The script does two things:
   - It clones MENP (MIT licence) at commit `23ca7a6`. It skips this if `third_party/MENP` already exists.
   - It converts the two `.mat` field files to `.npz` with a Python that has numpy and h5py: `python3` by default, or the one named in the `PYTHON_H5` variable.

2. Run all tests, in the project folder, with a Python that has numpy and scipy:

   ```bash
   python -m unittest discover -s tests -t . -v
   ```

   - The tests use Python's built-in `unittest`, so no test framework has to be installed. Three packages are optional; without them, the tests that need them are skipped with a message:
     - CuPy and a CUDA GPU: the GPU-versus-CPU tests (everything else then runs on the CPU, more slowly);
     - h5py: the tests that read HDF5 files (Lumerical v7.3 and MEEP `.h5`);
     - mpmath: one Bessel-function test against 40-digit values.
   - Expected result, with all three packages and all the data of steps 1 and 3: `Ran 81 tests ... OK (skipped=1)` in about 40–75 s on a laptop GPU (NVIDIA RTX 5070). The one skip is the "no h5py" message test, which only runs where h5py is missing.
   - Without the demo data of step 1, every test that uses MENP's demos is skipped, with a message.

3. Optional: make the MEEP data. This needs a Python that has MEEP (the conda-forge package `pymeep`); `elyvris_multipoles` itself does not need MEEP. Run in the project folder:
   - Without the MEEP sphere data, `test_meep.py` is skipped. To make the data (about 30 min; three runs in parallel, one CPU core each):

     ```bash
     for R in 50 100 150; do python tools/meep_sphere.py --res $R --nfreq 41 --out tests/data/meep_sphere_res$R.npz & done; wait
     ```

     The cylinder tests need their own data (about 70 min):

     ```bash
     for R in 100 150; do python tools/meep_cylinder.py --res $R --out tests/data/meep_cylinder_res$R.npz & done; wait
     ```

     The real-file test of the MEEP `.h5` reader needs a small run (6 s):

     ```bash
     python tools/meep_sphere.py --res 30 --out tests/data/meep_sphere_res30_h5.npz --h5 tests/data/meep_sphere_res30.h5
     ```

## What each test checks

| File | Test | Checks | Plan item / MENP error |
|---|---|---|---|
| `test_parity.py` | MENP as written vs demo CSVs | The sphere (exact, approx) and disk (toroidal) cross-sections, and the disk phases, equal MENP's CSV files to within half a rounding step of the 5th digit. Measured largest difference: 0.4996 step. | V1 |
| | corrected vs demo CSVs | The corrected code gives the same numbers, because the demos cannot show the errors. | V1 |
| `test_invariance.py` | rotation | All cross-sections stay the same, to round-off, when field and particle are rotated 90° (synthetic data on all axes; demo sphere on x, y, z; demo disk on z). MENP as written fails. | V3, E1 |
| | MENP's y-pol error | Prints the size of E1 on MENP's own data: total C_sca off by up to **16 %** (sphere) and **116 %** (disk; the largest relative error is near the scattering dip). | E1 |
| | empty box | A box of water (n = 1.33) with no particle: all multipoles exactly 0. MENP as written gives non-zero values. | V3, E2 |
| | origin | A grid with a point at r = 0 gives finite results, equal to an even grid to 5×10⁻⁵ (measured 7×10⁻⁶). MENP as written gives NaN. Also checks the series for jₙ(x)/xⁿ near 0. | V3, E3 |
| | GPU vs CPU | CuPy and NumPy agree to 10⁻¹² (measured 10⁻¹⁵). | V3 |
| `test_consistency.py` | approx p = toroidal D | In water, the long-wavelength p equals D = p + i k n_m T to 10⁻¹² (measured 2×10⁻¹⁶). This checks the factor n_m. | E2 |
| | exact → approx | As the particle shrinks 5×, the exact–approx difference falls as (ka)⁴ for p and Qᵉ, and as (ka)² for m and Qᵐ. Measured ratios: 626 and 25. | consistency |
| | frequency row or column | Same result for f given as 1D, (Nf, 1) or (1, Nf). | E5 |
| | polarisation input | Giving P = (n² − n_m²)E directly, as a solver's D − ε₀n_m²E, equals giving E and n (< 10⁻¹³). | V5 |
| `test_meep.py` | incident phase | MEEP's empty-run field 0.1 µm along z equals exp(+ik·0.1 µm) to 3×10⁻³: the same exp(−iωt) convention as our code. | V5 |
| | multipoles = MEEP flux | Sphere n = 4, r = 90 nm, air, cells of 20, 10, 6.7 nm. Our Cp + Cm + CQe + CQm from P = D − ε₀E equals MEEP's box flux within 1.5 % (measured 0.9, 0.2, 0.5 %). | V5 |
| | convergence to Mie | The magnetic dipole peak shift falls as (cell size)² (5.8 → 2.8 nm; Mie peak 748.0 nm). At 6.7 nm, Cp and CQe are within 0.8 % of Mie. Extrapolated to zero cell size, every channel is within 4.4 % (Cm was 17 % at 6.7 nm). | V5 |
| | hybrid anapole cylinder (Canós Valero 2021, Fig. 1–2) | H = 367 nm, D = 252 nm, n = 3.87, air, cells of 10 and 6.7 nm. Scattering dip at 784.4 nm (paper: 782 nm, limit ±5 nm), moving 0.7 nm between cell sizes. The minima of p, m, Qᵉ, Qᵐ lie within 6 nm of each other. Our sum equals MEEP's flux to 0.2 % above 820 nm and never exceeds it; it misses up to 25 % at 705 nm and up to 26 % in the dip at 785 nm (there only 0.0005 µm²), from higher orders. Energy inside: the paper divides by ε₀E₀², twice the incident time-averaged density we use, so its scale is ours ÷ 2; on that scale both peaks, the minimum and the value at 782 nm match Fig. 2b (read by eye) within 4.1 % (limit 15 %). | V4, V5 |
| `test_indicator.py` | Mie spheres | The anapole indicator on exact Mie fields (n = 4, air). D = 204.03 nm: one strong anapole at 550.0 nm (Miroshnichenko 2015). r = 90 nm: strong at 486.5 nm, 1.3 nm from Mie's a₁ = 0 with a 15 nm wavelength step. No anapole is reported for a small sphere (r = 50 nm) or around the magnetic dipole peak. An absorbing sphere (n = 3 + 0.1i, r = 125 nm) with a 4.9× ED dip, not an anapole by the D7 truth, is weak (it was strong with the first 3× depth limit). | §2.4, D7 |
| | solver cases | MENP Si sphere: strong at 548.8 nm. MENP Si disk: strong at 634.1 nm (band 628–635 nm), with a Qᵉ dip 6 nm away. Canós Valero cylinder: strong at 783.2 nm, hybrid with m, Qᵉ, Qᵐ; the energy peak (709 nm) is reported but does not change the level. A stricter ratio limit turns the disk into "probable". | §2.4 |
| `test_readers.py` | Lumerical v5 | A MATLAB v5 file laid out like MENP's EField2MAT.lsf export is read back unchanged, and gives the reference multipoles. A single-frequency file (3D arrays) works. Refused with a clear message: n = 0 everywhere (MENP E4), a grid in µm, a missing variable. | E4 |
| | Lumerical v7.3 | MENP's own demo exports (HDF5) read directly equal the `.npz` copies the parity tests use. Needs h5py; where it is missing, a clear message is checked instead. | V1 |
| | MEEP `.h5` | Files laid out as MEEP's `sim.output_dft()` writes them (one array per component and frequency, MEEP units): synthetic fields in water with an arbitrary complex source amplitude give back SI units, P = D − n_m²E, and the reference multipoles (10⁻¹²). Grid, frequencies and E₀ work from the file or as arguments. Refused: no D fields, no grid, a wrong length unit. A real MEEP file (`meep_sphere_res30.h5`, 33 nm cells, made with `tools/meep_sphere.py --h5` in 6 s) gives the same P and cross-sections as the `.npz` of the same run (measured identical). It tests the file format only: at 33 nm cells the magnetic dipole peak is 39 nm off Mie; accuracy is tested in `test_meep.py`. | V5 |
| `test_spherical.py` | every order = Mie | `spherical_multipoles` (Grahn et al. 2012): for spheres in air (n = 4, a = 150 nm) and water (n = 3.5 + 0.05i, a = 100 nm), every electric and magnetic order l ≤ 4 equals Mie's aₗ, bₗ (limit 10⁻¹¹; measured 4×10⁻¹³). | V2 |
| | l = 1, 2 = Cartesian | Equal to the exact Cp, Cm, CQe, CQm to 2×10⁻¹⁵, also on grids with points on the z axis and at r = 0. Chunks and GPU = CPU. | V3 |
| | cylinder octupoles | Canós Valero cylinder: the gap to MEEP's flux is 26 % with l ≤ 2, 0.51 % with l ≤ 3 (limit 1 %) and 0.13 % with l ≤ 4 (limit 0.3 %). Near 705 nm the missing light is a magnetic octupole. | V5 |
| `test_package.py` | package = reference | `elyvris_multipoles` gives the same moments and cross-sections as the reference (limit 10⁻¹²; measured: identical for approx and toroidal, within 3.4×10⁻¹⁵ for exact, since the package computes the Bessel weights with its own recurrences and the reference with SciPy) on: synthetic fields in water, with and without a point at r = 0; MENP's sphere and disk demos (all methods); Mie quadrature points; the far field; and a MEEP file read with `read_meep_npz`. | all |
| | package features | Frequency chunks (to fit GPU memory) change nothing. An index given once for all frequencies works. Moving the grid and the origin together changes nothing. GPU = CPU. Bad inputs raise a clear error: wrong shape, n = 0 everywhere (MENP E4), E with P, unknown method, n_medium = 0, decreasing grid, a file in µm. | E4, E5, L3 |
| `test_bessel.py` | Bessel functions | `elyvris_multipoles._bessel` (all orders at once, CPU or GPU; used by the exact multipoles, `spherical_multipoles` and `elyvris_multipoles.mie`) against SciPy, orders 0–12. Real x from 10⁻⁴ to 60: j_n and y_n within 10⁻¹³ of the envelope √(j_n² + y_n²) (measured 8×10⁻¹⁵). Complex z = m x (m = 4 + 0.05i, 3.5 + 0.05i, 1.5 + 0.5i, 0.2 + 3i): relative error below 10⁻¹² (measured 4×10⁻¹⁴). Near zeros of j_n, where SciPy and the recurrence differ most (~10⁻¹¹ relative), the recurrence is at least as close to 40-digit mpmath values. Values at x = 0. | — |
| `test_mie.py` | Mie code check | The plane wave written as a Mie series equals exp(ikz) x̂ (2×10⁻¹⁵). The Mie fields obey the boundary conditions on the sphere (≤5×10⁻¹²). These two facts fix the Mie solution uniquely. | V2 |
| | multipoles = Mie | Exact multipoles from the Mie internal field (Gauss quadrature, no grid error) equal the cross-sections from a₁, b₁, a₂, b₂. Cases: air (n = 4, D = 180 nm, as in the MENP paper's Fig. 2), water and silica (n = 3.5 + 0.05i, r = 100 nm). Measured agreement: 10⁻¹³ to 2×10⁻¹³. | V2, E2 |
| | MENP in a medium | MENP's free-space formulas on the same current. The worst channel is off by 817 % in water and 7838 % in silica; these largest errors are where a channel is small. | E2 |
| | 5 nm grid | The Mie field sampled on a 5 nm Cartesian grid, like a solver export, where the sphere becomes a staircase. Worst error: 3.1 % in air (at the dipole dip) and 0.69 % in water. MENP as written, on the same water grid: 113 %. | V2, E2 |
| | far field | The far field of p, m, Qᵉ, Qᵐ (Alaee 2018, eq. 174) gives Mie's angular pattern (orders n ≤ 2) to 3×10⁻¹⁴, in air and water. This checks the multipoles' phases, which directional scattering needs. Flipping the sign of any one term gives 1.5–10 % errors. | V2 |
| `test_published.py` | sphere anapole (Miroshnichenko 2015, Fig. 2) | n = 4, λ = 550 nm, in air. The diameter where a₁ = 0 is 204.03 nm (paper: about 204), and where p_car = 0 is 196.67 nm (paper: around 196). The exact p vanishes at the a₁ root, and D = p + ikT vanishes 0.66 nm away. | V4 |
| | disk anapole (Fig. 3) | MENP's Lumerical disk (D = 310 nm, H = 50 nm, air) against the paper's CST result (650 nm). The dip is at 633.9 nm, a −2.5 % difference within the 5 % limit; solver, mesh and Si data differ. At the dip, p and −ikT cancel (\|D\|/max = 0.33, phase 0.33 rad), the magnetic quadrupole dominates, and the energy inside the disk peaks 7 nm away. | V4 |
| | Si sphere directivity (Fu 2013, Fig. 1) | Si sphere, radius 75 nm, in air: forward-to-backward scattering ratio F/B from Mie, with the silicon index stored in MENP's sphere demo. F/B = 1 at 499.4 and 603.3 nm (paper: 500, 603), maximum 7.50 at 659.7 nm (paper: ~8 at 660), minimum 0.418 at 565.8 nm (paper: below 0.5 at 564). F/B from our multipoles' far field equals full Mie within 0.14 %. | V4 |

## What these tests do not cover yet

- **E4 at its source.** MENP's Lumerical export script (`EField2MAT.lsf`) can write n = 0 where an index component is missing. The script runs inside Lumerical, so it is not tested here; what is tested is that the readers and `multipoles` refuse such a file with a clear message (`test_readers.py`, `test_package.py`).
- **An exact answer for shapes other than spheres.** The synthetic fields are smooth test functions. They do not solve Maxwell's equations, so they test the code's algebra and symmetry, not the optics. Only spheres have an exact solution (Mie, `test_mie.py`). The disk and the cylinder are checked against published results (`test_published.py`, `test_meep.py`) and MEEP's flux, which agree only within the limits given in the table.
- **Material dispersion in general.** Most tests use a constant index, which is enough because the multipole formulas take n(λ) one wavelength at a time. Dispersive silicon appears only in MENP's demo fields (Lumerical's silicon data) and in the Fu 2013 directivity test (which uses the silicon index stored in MENP's sphere demo).
