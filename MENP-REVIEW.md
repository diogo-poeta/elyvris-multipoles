# Review of MENP (study, 1 December 2026)

Written before the package code existed. The scripts in `study/` are the checks behind it. The fixes are now in `elyvris_multipoles` (see `PLAN.md` §2), and the tests named below run against it.

## 1. What MENP is

- **Code:** https://github.com/Hinamoooon/MENP. MATLAB; last code change 7 Dec 2020, last commit (README) 7 May 2022. MIT licence, "Copyright (c) 2020 Tatsuki Hinamoto".
- **Paper:** T. Hinamoto and M. Fujii, "MENP: an open-source MATLAB implementation of multipole expansion for nanophotonics", *OSA Continuum* **4**(5), 1640–1648 (2021). DOI 10.1364/OSAC.425189 (the arXiv page lists this as the related DOI). Preprint arXiv:2011.03661. Open access. I read pages 1–8 of the arXiv version: the theory, overview and sphere benchmark.
- **What it does:** it reads E(x, y, z, f) and n(x, y, z, f) on a grid, usually from a Lumerical 3D monitor. It forms the induced current J = −iωε₀(n² − 1)E and integrates it with `trapz` to get the following:
  - `exactME.m`: the exact multipoles p, m, Qᵉ, Qᵐ of Alaee 2018.
  - `approxME.m`: the long-wavelength versions.
  - `toroidalME.m`: p, T, m, Qᵉ, Qᵐ, using p + ikT.
  - `toroidalME_phase.m`: arg(p) and arg(−ikT).

### The three references the README cites

| # | Reference | DOI | Access |
|---|---|---|---|
| 1 | R. Alaee, C. Rockstuhl, I. Fernandez-Corbaton, "An electromagnetic multipole expansion beyond the long-wavelength approximation", *Opt. Commun.* **407**, 17–21 (2018) | 10.1016/j.optcom.2017.08.064 | Elsevier, paywalled |
| 2 | K. V. Baryshnikova, D. A. Smirnova, B. S. Luk'yanchuk, Y. S. Kivshar, "Optical anapoles: concepts and applications", *Adv. Opt. Mater.* **7**, 1801350 (2019) | 10.1002/adom.201801350 | Wiley, paywalled |
| 3 | H. Hasebe, H. Sugimoto, T. Hinamoto, M. Fujii, "Coupled toroidal dipole modes in silicon nanodisk metasurface: polarization independent narrow band absorption and directional emission", *Adv. Opt. Mater.* **8**, 2001148 (2020) | 10.1002/adom.202001148 | Wiley, paywalled |

The disk demo also cites A. E. Miroshnichenko et al., "Nonradiating anapole modes in dielectric nanoparticles", *Nat. Commun.* **6**, 8069 (2015), DOI 10.1038/ncomms9069 (open access).

References 1–3 were not read in full for this review. The checks below use the formulas as printed in the MENP paper (eqs. 2, 4–6).

## 2. Code errors and limitations

How the claims were checked:
- I ported `exactME.m` and `toroidalME.m` line by line to NumPy/CuPy (float64, GPU) in `study/menp_bug_check.py`.
- I ran the port on MENP's own demo data (the Lumerical exports in the repo).
- The port matches MENP's published CSV output to 4×10⁻⁵ in every column. That is the rounding of the 5-digit CSV, so the port is faithful.
- Full output: `study/menp_bug_check_output.txt`.

**The rotation test** (new, and independent of physics and mesh quality):
- Rotate all the field and index data by 90° about an axis.
- Every cross-section is a sum of |components|², so it is a rotation-invariant scalar. A correct code must give the same numbers to round-off (~10⁻¹⁵).
- Rotating about z turns the x-polarised demo into a y-polarised one, with the same physics.

### E1. Q^m_xz typo — confirmed, and larger than expected

- **Where:**
  - `exactME.m:128`: `dQmxz = (x4d.*rxJz+x4d.*rxJz)...`
  - `approxME.m:121` and `toroidalME.m:140`: the same line without the Bessel factor.
- **Correct form:** `x4d.*rxJz + z4d.*rxJx`, as in the paper's own eq. 2. So the theory in the paper is right and the code has a typo.
- **What goes wrong:** MENP's Q^m_xz differs from the correct value by
  ΔQ^m_xz = ∫ w(r) [x(r×J)_z − z(r×J)_x] d³r = ∫ w(r) [r² J_y − y (r·J)] d³r
  (w = 15 j₂(kr)/(kr)² for the exact form, 1 for the long-wavelength forms).
  - This term involves the **y-current**, which is large near the electric-dipole and toroidal response. That is the anapole region.
  - For x-polarised light along z it is zero by symmetry, so all MENP demos look correct.
  - For y-polarised light it is not zero.
- **Measured on MENP's demo data:**

| Case | MENP as written | With Q^m_xz corrected |
|---|---|---|
| Si sphere r = 100 nm, exactME, rotated x→y polarisation | C_Qm changes by up to 16×; total C_sca off by **16 %** of the total (562 nm: C_Qm 8.98×10³ vs correct 1.47×10⁴ nm²) | identical to x-pol (≤ 10⁻¹⁵) |
| Si disk D = 310 nm, H = 50 nm, toroidalME, rotated x→y | total off by up to **81 %** (622 nm: C_Qm 7.74×10⁴ vs correct 3.08×10⁴ nm², total 5.78×10⁴ nm²). At the ED dip (635 nm), C_Qm is 2.5× too large. Measured as the relative error of the total at each wavelength, the largest is **116 %**, near the dip (`tests/test_invariance.py`) | identical to x-pol (≤ 10⁻¹⁵) |
| Sphere, rotations about x and y (polarisation stays in the xz plane) | ≤ 5×10⁻⁵ relative | ≤ 4×10⁻¹⁴ |

- **Consequence:** for any y-polarised, oblique or asymmetric case, MENP's Qᵐ, and hence its total, is wrong near the anapole. The x-polarised literature results made with MENP are unaffected.
- **Test for v2:** the rotation test above, for all three axes, on real data and on Mie data.

### E2. Particle in a medium — outside MENP's scope, but not warned about in the code or README

- **Scope:** the paper states the scope: "a resonator in free space" (§2) and "with a background refractive index of 1" (§3.1). The README and the code comments do not say it.
- **Where:**
  - `E2J.m:14–16`: J = −iωε₀(n² − 1)E.
  - every `k = omega/c`;
  - `const = k.^4/(6*pi*eps0^2)`;
  - `toroidalME.m:78–80`: pT = p + ikT.
- **What goes wrong in water or glass (n_m ≠ 1):**
  1. Every background cell inside the monitor box carries a false current, −iωε₀(n_m² − 1)E. The incident and scattered fields there are integrated as if they were the particle.
  2. k must be the wavenumber in the medium, n_m ω/c.
  3. The cross-section prefactor must include ε_m.
  4. The toroidal correction must be **D = p + i k n_m T**, with k = n_m ω/c and T defined as in MENP (with 1/(10c)).
- **Check of point 4:**
  - The long-wavelength p contains the term −(1/iω)(k²/10)∫[(r·J)r − 2r²J].
  - In a medium, k² = n_m² ω²/c², so this term equals i k n_m T.
  - In air (n_m = 1) it reduces to MENP's p + ikT. The package uses this form, and it agrees with Mie in water and silica to 10⁻¹³ (`tests/test_mie.py`).
- **Reference for multipoles in a medium:** A. B. Evlyukhin, T. Fischer, C. Reinhardt, B. N. Chichkov, *Phys. Rev. B* **94**, 205434 (2016), DOI 10.1103/PhysRevB.94.205434 (DOI from memory; to confirm).
- **Measured (1 Dec 2026, `tests/test_mie.py`):**
  - We took a sphere's exact Mie internal field (n = 3.5 + 0.05i, r = 100 nm) and ran MENP's free-space formulas on it.
    - Integrating over the sphere only, the worst multipole channel is off by 817 % in water and 7838 % in silica. These largest errors are where a channel is small.
    - On a 5 nm grid box in water, which includes the false background current, the worst channel is off by 113 %.
  - The corrected formulas agree with Mie to 10⁻¹³.
- **Tests for v2:**
  - (a) *Empty-box test:* a uniform medium with no particle, and a plane wave E. All multipoles must be 0. MENP gives non-zero values.
  - (b) A sphere in water: the internal field from Mie. Exact p, m, Qᵉ, Qᵐ must match the Mie coefficients a₁, b₁, a₂, b₂.

### E3. NaN when a grid point sits at the origin

- **Where:** `exactME.m:54–57`. `sqrt(pi./(2*k4d.*r)).*besselj(n+1/2, k4d.*r)` gives Inf·0 = NaN at r = 0. The divisions by (kr)ⁿ (lines 61–63, 74–76, 84–101, 126–134) do the same.
- **What goes wrong:** one NaN point makes `trapz` return NaN, so every exact multipole is NaN at every frequency.
  - Symmetric grids with an odd number of points (common in COMSOL and MEEP exports) contain the origin.
  - The MENP demo grids do not (checked), so the demos run.
- **Test:** a symmetric grid with odd N. The result must be finite and equal to the same field on a grid shifted by half a cell. Fix: use the series for jₙ(x)/xⁿ near 0, as the package does (`elyvris_multipoles/_bessel.py`).

### E4. Lumerical export: a missing index component becomes n = 0

- **Where:** `lumerical_script/EField2MAT.lsf:23–25`. `else { n_x = 0; }`
- **What goes wrong:** n² − 1 = −1, so a current +iωε₀E appears in **every** cell, including vacuum. There is no warning.
- **Test:** export with `index_z` absent. The result must stop with an error, or use n = 1, not change silently.

### E5. Frequency vector orientation (robustness)

- **Where:** all main functions. `k` has the shape of `f`, while `trapz4Dto1D` returns an Nf×1 column.
- **What goes wrong:** if `f` is a 1×Nf row, as from many non-Lumerical exports, MATLAB's implicit expansion silently gives Nf×Nf matrices. The README asks for len×1 arrays, but the code does not check.
- **Test:** a row and a column `f` must give identical results.

### Limitations (not errors)

- **L1:** The expansion origin is fixed at (0, 0, 0) of the solver coordinates. For a disk on a substrate, or an off-centre particle, the user must shift the data by hand.
- **L2:** `toroidalME` computes C_D = const·|p + ikT|² (line 82) and uses it in the total, but it does not return it. The demo plots C_p and C_T separately. C_D is the channel that shows the anapole dip.
- **L3:** Memory. Every 4D intermediate array (about 40 of them, complex) is held at once. A 300³ grid × 100 frequencies × 16 B is about 43 GB per array, which is not practical. v2 must work in frequency chunks.
- **L4:** The long-wavelength and toroidal split drifts at short wavelengths. The paper says this (§3.3). The package measures it with δ = |p_exact − D| / |p|, sign D of the anapole indicator.
- **L5 (paper only):** eqs. 3 and 6 print |E₀| where |E₀|² is meant. This is harmless because E₀ = 1 V/m.
- **L6:** Normalisation. Fields must correspond to |E₀| = 1 V/m. Lumerical TFSF with the default normalisation does this. COMSOL and MEEP users must scale the fields themselves.
