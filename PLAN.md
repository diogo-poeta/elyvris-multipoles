# elyvris-multipoles: design, validation and status

This project started on 1 December 2026 as "MENP v2", a Python and GPU successor to MENP (T. Hinamoto and M. Fujii, *OSA Continuum* **4**, 1640 (2021), doi:10.1364/OSAC.425189). It is now called `elyvris-multipoles`. It is based on MENP, but it is not an official MENP release.

This file explains what the package does and why (§1–6), how it was validated (§7), the design decisions (§8), what is not done yet (§9) and the package status (§10). The other documents are:
- `MENP-REVIEW.md`: what MENP is, its references, and the errors E1–E5 found in its code, with tests;
- `tests/README.md`: what each test checks;
- `elyvris_multipoles/README.md`: a guide with one worked example.

## 1. Why a version 2

A common workflow is: Lumerical FDTD → export → MATLAB MENP → look at the maps. It has four problems:

- **Cost.** Lumerical and MATLAB are both paid.
- **Speed.** You only learn whether an anapole exists *after* the full 3D run.
- **Errors.** MENP has a Qᵐ_xz typo. For y-polarised light it gives errors in the total scattering of up to 16 % (sphere) and 81 % (disk) (E1, measured). It is also silently wrong for a particle in water or glass (E2). See `MENP-REVIEW.md`.
- **Install.** MATLAB, plus a path, plus a Lumerical script.

The aims:
- **free and in Python**;
- **on the GPU** when one is available (CuPy), with NumPy on the CPU otherwise, in float64;
- **compact**, a few modules;
- **installed with one command**.

The multipole step itself is cheap. A 300³ grid is 2.7×10⁷ points, about 10⁹ operations per frequency, which takes milliseconds on a laptop GPU (RTX 5070). The slow parts are reading large field files and running the solver.

## 2. Scope: a single particle

1. **Reading fields.** Lumerical `.mat` (v5 and v7.3/HDF5), MEEP `.h5` and `.npz`, and plain NumPy arrays. A COMSOL file reader is deferred (§9); until then, COMSOL users load their exported fields into NumPy arrays themselves: on a regular grid for `multipoles`, or on mesh points with volume weights for `multipoles_points`. Each reader checks units, the frequency axis, |E₀| = 1 and the grid.
2. **Exact and long-wavelength multipoles** up to the quadrupole, plus exact spherical multipoles of any order:
   - the toroidal split;
   - a choice of expansion centre;
   - any point/weight quadrature. That covers the Cartesian `trapz` used by MENP and Gauss quadrature for spheres.
3. **The fixes** (details in `MENP-REVIEW.md`):
   - E1: the symmetric Qᵐ.
   - E2: a background medium: J = −iωε₀(ε_p − ε_m)E, k = n_m ω/c, ε_m in the prefactor, and **D = p + i k n_m T**.
   - E3: the series near r = 0.
   - E4/E5: input checks.
   - L2: C_D is returned.
   - L3: the work is chunked by frequency.
   The defaults reproduce MENP exactly in air for x-polarisation, so old results remain comparable.
4. **An anapole indicator.** It uses several criteria together and states a confidence level.
   - **A. Scattering dip in the ED channel.** A local minimum of the exact C_p versus wavelength, with its depth.
   - **B. Cancellation.** |p| ≈ |i k n_m T| with opposite phase, that is p ≈ −i k n_m T:
     - the cancellation ratio C_lw = |D| / max(|p|, |k n_m T|);
     - the phase Δφ = arg(p) − arg(−i k n_m T), which is 0 at an ideal anapole (MENP's convention).
   - **C. Near-field energy.** The mean internal |E|²/|E₀|² peaks at or near the dip. Miroshnichenko et al. 2015 (doi:10.1038/ncomms9069) report this energy concentration. Shown for information only.
   - **D. Validity of the split.** δ = |p_exact − D| / |p|. A large δ means the toroidal picture is unreliable at that size parameter, and the confidence is lowered.
   - **Hybrid anapole.** Dips in the other channels (m, Qᵉ, Qᵐ) at the same wavelength. References:
     - B. Luk'yanchuk et al., *Phys. Rev. A* **95**, 063820 (2017), "Hybrid anapole modes of high-index dielectric nanoparticles", doi:10.1103/PhysRevA.95.063820 (to confirm);
     - A. Canós Valero et al., *Laser Photonics Rev.* **15**, 2100114 (2021), doi:10.1002/lpor.202100114.
   - **Confidence.** The output is a rule-based level (strong / probable / weak) with each criterion's value shown. It is not a black box. The limits are calibrated on Mie spheres, where the answers are exact (§8, D7).
   - **Caution, written in the output.** The p/T split depends on the basis and the origin, and the literature debates what an "anapole" is (MENP paper refs 25–28; Baryshnikova et al. 2019). The indicator reports *ED-channel suppression with p–T cancellation*, not a claim about a hidden physical object.
5. **Not included:** metasurfaces, substrates (beyond an origin shift and a warning), and an FDTD solver of its own.

## 3. Later: metasurfaces

The aim is a periodic unit cell (Bloch-periodic boundaries in the solver), with a lattice multipole decomposition of reflection and transmission. The method in the literature:
- compute the multipoles of the particle *inside* the lattice, from the unit-cell current;
- the far field of the array is then a sum of the zeroth diffraction order of each multipole;
- this gives the r and t coefficients per multipole, and with them lattice anapoles, lattice Kerker effects and BIC-like states.

Literature ("to confirm" marks references not yet checked against the journal):

| Topic | Reference |
|---|---|
| Cartesian multipole decomposition of r/t for metasurfaces of non-spherical particles | A. V. Terekhov, V. E. Babicheva, K. V. Baryshnikova, A. S. Shalin, A. Karabchevsky, A. B. Evlyukhin, *Phys. Rev. B* **99**, 045424 (2019), doi:10.1103/PhysRevB.99.045424 |
| Full multipolar theory of periodic metasurfaces (T-matrix + lattice coupling, Cartesian and spherical, up to octupoles, oblique incidence) | A. Rahimzadegan et al., *Adv. Opt. Mater.* **10**, 2102059 (2022); arXiv:2108.12364 |
| Coupled-dipole model of Si nanoparticle arrays | A. B. Evlyukhin et al., *Phys. Rev. B* **82**, 045404 (2010) (to confirm) |
| Lattice Kerker effect | V. E. Babicheva, A. B. Evlyukhin, *Laser Photonics Rev.* **11**, 1700132 (2017) (to confirm) |
| Review: multipole lattice effects | V. E. Babicheva, A. B. Evlyukhin, *J. Appl. Phys.* **129**, 040902 (2021) (to confirm) |
| Toroidal (anapole) modes in a Si nanodisk metasurface (MENP's own group) | Hasebe et al. 2020, doi:10.1002/adom.202001148 (MENP ref 3) |
| Substrates | "Multipolar angular scattering of substrated metasurfaces", arXiv:2504.20724 (not read yet) |
| Independent T-matrix/lattice code for checks | treams (MIT): D. Beutel, I. Fernandez-Corbaton, C. Rockstuhl, *Comput. Phys. Commun.* **297**, 109076 (2024) |

## 4. What is new compared with MENP

- The errors E1–E3 are fixed, and E4–E5 are caught by input checks (`MENP-REVIEW.md`).
- A particle in any background medium (water, glass), checked against Mie theory.
- The GPU (CuPy), including the spherical Bessel functions, which CuPy does not provide.
- Built-in Mie theory for spheres: the exact internal field, for tests and for spheres themselves.
- Exact spherical multipoles of any order (octupoles and above).
- Readers for MEEP files, a free solver, next to MENP's Lumerical exports.
- The anapole indicator (§2.4), calibrated on Mie spheres.

## 5. Solvers: where do the fields come from?

The package is a post-processor. It reads fields from any solver. "Which solver" is a separate choice:

| Option | GPU? | Licence | Cost | Note |
|---|---|---|---|---|
| **MEEP** | No. CPU, with MPI if built with it | GPL-2.0-or-later | Free | Mature, dispersive materials, subpixel smoothing. The package only *reads* its output files, so the GPL does not reach the package (see §6). |
| **fdtd** (flaport) | Yes (PyTorch backend) | MIT (to confirm) | Free | Simple 3D FDTD. Support for dispersive materials and TFSF sources still to check. |
| **FDTDX** (ymahlau) | Yes (JAX) | MIT (to confirm) | Free | Built for inverse design (JOSS paper). A GPU candidate for later. |
| **gprMax** | Yes (CUDA) | GPL-3.0-or-later | Free | Made for ground-penetrating radar; not a natural fit for optics. |
| **Tidy3D** | Yes (cloud) | Client LGPL-2.1; the solver is closed | Paid (credits) | Fast, but paid and in the cloud. |
| **Lumerical / COMSOL** | Lumerical has GPU options | Commercial | Paid | The package reads Lumerical exports, so old projects keep working; COMSOL fields go in as arrays until a reader exists (§9). |
| **Mie / T-matrix** | Yes | Mie built in (MIT); treams MIT | Free | Exact and instant for spheres. Gives the internal field, so the toroidal split works too. |

**Chosen (D4):**
- The package ships the readers plus a built-in Mie internal-field generator, used for tests and for spheres.
- MEEP is the free solver for arbitrary shapes, run as a separate program (`tools/meep_*.py`).
- A GPU FDTD is left for later; FDTDX or `fdtd` would be tried first.

## 6. Licences

The package is MIT, like MENP. The parts translated from MENP keep MENP's MIT notice (`third_party/MENP_LICENSE.txt`).

- **MIT (MENP, CuPy).** Anyone may use, change, sell or close the code. The only condition is to keep the copyright and licence notice. MIT does not require anyone to cite you; citation is asked for in `CITATION.cff` and the README.
- **BSD-3 (NumPy, SciPy, h5py).** The same as MIT, plus a "no endorsement" clause.
- **GPL-2/3 (MEEP).** If you **distribute** a program that is a derivative of GPL code, or combined with it, you must give the whole program's source under the GPL. In the FSF's reading, `import meep` in Python counts as combining. Exchanging data files with a separately run GPL program does not make your code a derivative (FSF FAQ, "aggregate" and "arm's length" communication).
- **How this package stays MIT:** the package never imports MEEP. The scripts in `tools/` that run MEEP write data files, and the package and the tests only read those files. The scripts themselves are MIT; MEEP stays GPL.

## 7. Validation (simulation ≠ validation ≠ measurement)

- **V1. Parity with MENP.** In air, x-polarised, the code must reproduce MENP's `demo_exact.csv`, `demo_approx.csv` and `demo_toroidal.csv` to the rounding of the CSV. Done: every column within half a rounding step of 5 significant digits (`tests/test_parity.py`).
- **V2. Mie.** Sphere internal fields from Mie: n = 4 with D = 180 nm (MENP paper, Fig. 2), Si with r = 100 nm, and a constant index (3.5 + 0.05i) in air, water and silica. The exact multipoles must equal the Mie a₁, b₁, a₂, b₂ cross-sections.
  - **Done 1 Dec 2026** (`tests/test_mie.py`). Agreement is 10⁻¹³ to 2×10⁻¹³ in air, water and silica, so the medium formulas are confirmed.
  - On a 5 nm grid the worst error is 3.1 % in air and 0.69 % in water.
- **V3. Invariance tests** (`tests/test_invariance.py`).
  - Rotation by 90° about x, y and z must leave the cross-sections unchanged (catches E1).
  - The empty box in a medium must give zero (catches E2).
  - An odd grid through the origin must give finite values (catches E3).
  - GPU and CPU must agree in float64.
- **V4. Published results** (`tests/test_published.py`).
  - Miroshnichenko et al., *Nat. Commun.* **6**, 8069 (2015) (open access, CC BY 4.0):
    - Sphere (Fig. 2): the anapole diameter is 204.03 nm (paper: about 204), and the p_car zero is at 196.67 nm (paper: around 196).
    - Disk (Fig. 3), on MENP's Lumerical data: the dip is at 633.9 nm, against the paper's CST value of 650 nm (−2.5 %). p and −ikT cancel there, and the magnetic quadrupole dominates.
  - Si sphere, Fu et al., *Nat. Commun.* **4**, 1527 (2013), doi:10.1038/ncomms2538, Fig. 1, radius 75 nm, with the Si index of MENP's sphere demo: the forward-to-backward ratio is 1 at 499.4 and 603.3 nm (paper: 500, 603), its maximum is 7.50 at 659.7 nm (paper: ~8 at 660) and its minimum 0.418 at 565.8 nm (paper: <0.5 at 564). The far field of the multipoles (Alaee et al. 2018, eq. 174, `far_field()`) gives Mie's angular pattern to 3×10⁻¹⁴ in air and water, so their phases are right, and F/B is within 0.14 % of full Mie.
  - Canós Valero 2021 hybrid anapole: done with MEEP, see V5.
  - **Note for the indicator (§2):** on the disk, the anapole criteria do not fall at one wavelength:
    - the phases match (arg p = arg(−ikT)) at about 622 nm;
    - |D|/max is smallest (0.29) at 628 nm;
    - C_p is smallest at 634 nm;
    - the energy inside the disk peaks at 641 nm;
    - the magnitudes match (|p| = |kT|) at about 645 nm.

    For this disk the five diagnostics span roughly 20 nm. The indicator reports a band based on its acceptance criteria. The width depends on the particle and the sampled wavelengths.
- **V5. MEEP runs** (`tools/meep_*.py`, `tests/test_meep.py`).
  - **Sphere, 2 Dec 2026:** n = 4, radius 90 nm, air, 600–1000 nm, cells of 20, 10 and 6.7 nm.
    - The current comes from MEEP's polarisation P = D − ε₀E (the `P=` option). (ε − 1)E gave 5–97 % errors, because the normal E is interpolated across the surface.
    - The sum Cp + Cm + CQe + CQm equals MEEP's own box flux within 0.9 % at every cell size: the pipeline reads the solver correctly.
    - MEEP's magnetic dipole peak is red-shifted by 20.6, 5.8 and 2.8 nm (Mie: 748.0 nm), falling as (cell size)². Extrapolated to zero cell size, every channel is within 4.4 % of Mie.
    - With a serial MEEP build, one run took 36 s / 7 min / 27 min on one CPU core. The multipole step runs on the GPU in under 1 s.
  - **Hybrid anapole cylinder, 2 Dec 2026:** Canós Valero et al. 2021 (doi:10.1002/lpor.202100114, Fig. 1–2), H = 367 nm, D = 252 nm, n = 3.87, air.
    - Scattering dip at 784.4 nm with 6.7 nm cells (783.8 nm extrapolated; paper: 782 nm). The minima of p, m, Qᵉ and Qᵐ all fall within 779–785 nm, and the dip is about 1 % of the nearby peak.
    - The four-multipole sum misses up to 25 % of MEEP's flux at the narrow 705 nm resonance and up to 26 % inside the anapole dip at 785 nm. With the spherical multipoles up to l = 3 the gap falls to 0.5 %: the missing light is a magnetic octupole (§10).
    - Energy inside: ours is the time-averaged energy density over the incident one (ε₀|E₀|²/2); the paper divides by ε₀E₀² (Fig. 2 caption, arXiv:2009.00322v1), twice as much. On the paper's scale (ours ÷ 2) we get 22.9 / 3.84 / 7.74 / 18.4 at the 709 nm peak, the 745 nm minimum, 782 nm and the 801 nm peak; Fig. 2b shows about 22 / 3.5–4 / 7.5 / 18.5. The paper's text says "around nine times" at the hybrid anapole; its own figure and our run give about 7.5–7.9.
    - Runs: 17 min (10 nm cells) and 67 min (6.7 nm) on one CPU core each.

## 8. Design decisions

- **D1. Licence:** MIT, like MENP (§6).
- **D2. Written fresh** from the published formulas, starting from the small validated reference `reference/minimal_me.py`.
- **D3. GPU framework:** a NumPy core with optional CuPy (lighter than PyTorch; the same code runs on the CPU and the GPU).
- **D4. Solver:** §5. MEEP for arbitrary shapes, run as a separate program; Mie theory built in for spheres; Lumerical and COMSOL through readers (the COMSOL reader is deferred, §9).
- **D5. Install:** a standard `pyproject.toml` (setuptools); numpy and scipy required; extras `[gpu]` (cupy-cuda12x) and `[h5]` (h5py).
- **D6. Name:** `elyvris-multipoles` (import `elyvris_multipoles`, short alias `em`), with "based on MENP" in the README and the citation, so it is not mistaken for an official MENP release.
- **D7. Indicator limits,** calibrated on Mie spheres (`tools/calibrate_indicator.py`, `study/calibration/report.md`). Truth: a minimum of Mie's exact electric-dipole scattering 6π|a₁|²/k² at least 10× below its neighbouring peaks. Set: 627 spheres (n = 2–4.5 with κ = 0, 0.02, 0.1, and silicon; n_m = 1, 1.33, 1.5; r = 50–300 nm; 400–1200 nm), a random third held out.
  - Adopted: the depth limit of sign A 10× (it was 3×); ratio, phase and split unchanged; a separate hybrid depth limit of 3× (hybrids were not calibrated).
  - On the held-out spheres: "probable or better" 100 % right (before: 86–88 %), finding 93–99 % (2–15 nm steps) and 96 % on a staircase grid; "strong" 100 % right, finding 45 % (96 % at k·r < 1.5, 89 % at 1.5–2, few above).
  - Limits: the test is partly circular (for a sphere the exact Cp is the truth's quantity), so it mainly measures robustness to the wavelength step and the grid; against a 20× truth the same limits are 82 % right; sign B2 (phase) separates poorly on spheres; disks and cylinders rest on the published cases only.

## 9. Not done yet

- A COMSOL file reader. Deferred on 9 Dec 2026: COMSOL's documentation does not define how its text export writes complex values or frequency sweeps ([data formats](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_api_fileformats.54.03.html), [Data export node](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_results.37.224.html)), so a reader cannot be tested without a real export file. It will be written when a sample file is available.
- A toroidal split for orders l ≥ 3 (Gurvitz et al. 2019 would be the route).
- Metasurfaces (§3).

## 10. Package status

- `elyvris_multipoles/core.py`: `multipoles()` (grid), `multipoles_points()` (any quadrature), `spherical_multipoles()` and `spherical_multipoles_points()`, `far_field()`. Corrected expansion only (E1–E3 fixed); options `P=`, `origin=`, `n_medium=`, `gpu=`, `freq_chunk=` (L3); input checks (E4, E5).
- `elyvris_multipoles/readers.py`: `read_meep_npz()` for the files of `tools/meep_*.py`; `read_meep_h5()` for the `.h5` file of MEEP's own `sim.output_dft()` (it uses P = D − n_m²E; on a real MEEP run it gives the same result as the `.npz` route); `read_lumerical_mat()` for MENP's EField2MAT.lsf exports, MATLAB v5 (SciPy) and v7.3 (h5py).
- `elyvris_multipoles/indicator.py`: the anapole indicator of §2.4, `anapole_report()` and `find_anapoles()`, with the limits of D7. The energy sign (C) is information only: on the cylinder it peaks at 709 nm, 74 nm from the anapole.
- `spherical_multipoles()`: exact multipoles of every order l (Grahn, Shevchenko & Kaivola, *New J. Phys.* **14**, 093033 (2012), doi:10.1088/1367-2630/14/9/093033). Every order l ≤ 4 equals Mie to 4×10⁻¹³; l = 1, 2 equal the Cartesian code to 2×10⁻¹⁵. On the Canós Valero cylinder, l ≤ 3 closes the gap to MEEP's flux from 26 % to 0.5 %: the missing light at 705 nm is a magnetic octupole, and in the anapole dip the magnetic octupole scatters about as much as the magnetic dipole (not suppressed).
- `elyvris_multipoles/mie.py`: Mie theory (Bohren & Huffman 1983, ch. 4): coefficients, cross-sections, far-field amplitudes, and the fields inside and outside a sphere. Multipoles of its fields equal Mie to 5×10⁻¹⁴.
- `elyvris_multipoles/_bessel.py`: spherical Bessel functions of all orders at once, with recurrences (Miller downward for j_n, real or complex argument; upward for y_n), on NumPy or CuPy. Agreement with SciPy: 8×10⁻¹⁵ of the envelope (real), 4×10⁻¹⁴ relative (complex); near the zeros of j_n closer to 40-digit values than SciPy (`tests/test_bessel.py`).
- `tests/test_package.py`: the package equals the reference code on every validated input, so V1–V5 apply to it.
- Speed (RTX 5070 laptop GPU, float64): the 6.7 nm cylinder (44 × 44 × 62 points, 51 frequencies) takes 0.51 s for the exact multipoles and 0.54 s for the spherical ones up to l = 3; Mie fields for 18 432 points × 61 wavelengths take 0.35 s (3 s on the CPU).
- Tests: 81, all passing (one skipped where h5py is installed); see `tests/README.md`.
