# elyvris_multipoles: a short guide

`elyvris_multipoles` (the package `elyvris-multipoles`) is based on MENP (Hinamoto and Fujii 2021), rewritten in Python for the GPU. Import it as `import elyvris_multipoles as em`. It reads the electric field inside a particle from a solver export. From that field it computes:
- the particle's Cartesian multipoles (electric dipole p, magnetic dipole m, electric quadrupole Qᵉ, magnetic quadrupole Qᵐ, and the toroidal dipole T);
- the scattering cross-section of each multipole;
- the anapole indicator: whether the electric dipole channel is suppressed by p–T cancellation.

The guide is one worked example in four parts: the hybrid anapole cylinder of Canós Valero et al. 2021, computed with MEEP. Each part is complete code, followed by what it does and what you should see.

## Before you start

- **Install** (Python 3.10 or newer), with the GPU extra for an NVIDIA GPU with CUDA 12:

  ```bash
  pip install "elyvris-multipoles[gpu]"
  ```

  - The newest code, before a release: `pip install "elyvris-multipoles[gpu] @ git+https://github.com/diogo-poeta/elyvris-multipoles"`.
  - Without a GPU, leave out `[gpu]`: the same code runs on the CPU with NumPy.
  - Add `h5` (`[gpu,h5]`) to read MEEP `.h5` files and Lumerical MATLAB v7.3 files.
  - To change the code, clone the repository and install it in editable mode: `pip install -e ".[gpu,h5]"` in its folder.
- **The data:** the example reads `tests/data/meep_cylinder_res150.npz`, made by `tools/meep_cylinder.py` with MEEP (about 70 min on one CPU core; see `tests/README.md`).
- **Make the script:** in the repository folder (the example reads `tests/data/...` by a relative path), create a file such as `try_cylinder.py`, paste the four parts below into it, one after the other, and run it with `python try_cylinder.py`.

## Part 1: tools and the field file

```python
import numpy as np
import matplotlib
matplotlib.use("Agg")                     # draw to a file (works without a screen)
import matplotlib.pyplot as plt

import elyvris_multipoles as em

path = "tests/data/meep_cylinder_res150.npz"      # MEEP run, 6.7 nm cells
fields = em.read_meep_npz(path)                 # grid (m), f (Hz), P = D - E, n_medium
with np.load(path) as d:
    flux = d["Csca_flux"]                          # MEEP's own total scattering (m^2)
    energy = d["W_inside"]                         # mean energy inside / incident energy
wavelength_nm = em.C0 / fields["f"] * 1e9
print(f"grid {fields['P'][0].shape[:3]} points, {len(wavelength_nm)} wavelengths "
      f"{wavelength_nm.min():.0f}-{wavelength_nm.max():.0f} nm")
```

**Field arrays and units**
- `read_meep_npz` returns a dictionary with:
  - the grid `x, y, z` in metres;
  - the frequencies `f` in Hz;
  - the polarisation `P` (one array per component, shape x × y × z × frequency);
  - `n_medium = 1` (air).
- The reader also checks the units and the shapes, and stops with a message if something is wrong.
- The fields are scaled so that the incident wave has |E₀| = 1 V/m, which the cross-section formulas assume.

**Expected output:** `grid (44, 44, 62) points, 51 wavelengths 650-900 nm`.

**For a Lumerical export:** use `fields = em.read_lumerical_mat("ENxyzf.mat", n_medium=1.0)` instead, for a file made with MENP's `EField2MAT.lsf` script.
- If the particle sits in water, give `n_medium=1.33`. The file does not record the medium, and the cross-sections depend on it.
- Lumerical files of the newer MATLAB format (v7.3) need h5py (the `h5` extra).

**For your own MEEP script:** let MEEP write its own `.h5` file, and add the three things MEEP leaves out: the grid, the frequencies and the incident field E₀. Add these lines to the MEEP script:

```python
dft = sim.add_dft_fields([mp.Ex, mp.Ey, mp.Ez, mp.Dx, mp.Dy, mp.Dz], fcen, df, nfreq, where=vol)
sim.run(until_after_sources=mp.stop_when_dft_decayed(tol=1e-8))
sim.output_dft(dft, "fields")                     # MEEP writes fields.h5
x, y, z, w = sim.get_array_metadata(dft_cell=dft)
with h5py.File("fields.h5", "a") as fh:           # import h5py at the top
    fh["x"], fh["y"], fh["z"] = x, y, z           # grid, MEEP units
    fh["freq"] = np.array(dft.freq)               # frequencies, c/a
    fh["E0"] = E0                                 # incident field at the origin, per frequency
```

Then read it with `fields = em.read_meep_h5("fields.h5", a=1e-6)`.
- `a` is your MEEP length unit in metres: `1e-6` if one MEEP unit is 1 µm.
- `E0` comes from a run with the same source and no particle: the complex field `Ex` at the origin, one value per frequency. The reader divides by it, so that |E₀| = 1 V/m with phase 0 at the origin.
- The monitor must record D as well as E. The reader uses P = D − n_m²E, which is 0 outside the particle and more accurate at the surface than (n² − n_m²)E.
- If the particle sits in a medium, give `n_medium` as for Lumerical.
- A full working example is `tools/meep_sphere.py --h5`.

## Part 2: multipoles

```python
result = em.multipoles(**fields, method="exact")          # GPU if available
for name in ("Cp", "Cm", "CQe", "CQm", "Csum"):
    print(f"{name:5s} largest {result[name].max() * 1e12:.4f} um^2")
gap = np.abs(result["Csum"] / flux - 1)          # relative gap: what higher orders carry
for lo, hi in ((650, 740), (740, 820), (820, 900)):
    sel = (wavelength_nm >= lo) & (wavelength_nm <= hi)
    i = np.flatnonzero(sel)[gap[sel].argmax()]
    print(f"{lo}-{hi} nm: sum of four vs MEEP flux differs by up to {gap[i]:.1%} "
          f"({abs(flux[i] - result['Csum'][i]) * 1e12:.5f} um^2) at {wavelength_nm[i]:.0f} nm")
```

**Expansion methods**
- `**fields` passes everything the reader returned as named arguments.
- `method="exact"` uses the exact multipoles (Alaee et al. 2018).
- `result` is a dictionary:
  - moments `p`, `m`, `Qe`, `Qm`, one row per frequency;
  - cross-sections `Cp`, `Cm`, `CQe`, `CQm` and their sum `Csum`, in m² (`* 1e12` converts to µm²).
- **GPU or CPU:** it runs on the GPU when CuPy finds one, which takes about 3 s here, against 8 s on the CPU. Add `gpu=False` to force the CPU.

**The comparison with MEEP:** MEEP also measured the total scattered power directly, through a box around the cylinder. The gap between that and our four-multipole sum is the light carried by higher orders (octupoles and above). Part 2b computes them.

**Expected output:**

```
650-740 nm: sum of four vs MEEP flux differs by up to 25.3% (0.02275 um^2) at 705 nm
740-820 nm: sum of four vs MEEP flux differs by up to 26.3% (0.00048 um^2) at 785 nm
820-900 nm: sum of four vs MEEP flux differs by up to 0.2% (0.00022 um^2) at 824 nm
```

So four multipoles are enough at long wavelengths. They miss a quarter near the narrow 705 nm resonance, and a quarter of the very little light scattered inside the anapole dip.

## Part 2b: all orders, octupoles included

```python
spherical = em.spherical_multipoles(**fields, l_max=4)       # orders l = 1 .. 4
for L in (2, 3, 4):
    total = spherical["CE"][:, :L].sum(axis=1) + spherical["CM"][:, :L].sum(axis=1)
    print(f"orders up to l = {L}: gap to MEEP's flux at most {np.max(np.abs(total / flux - 1)):.2%}")
for target in (705, 785):
    j = np.argmin(np.abs(wavelength_nm - target))
    print(f"{wavelength_nm[j]:.0f} nm: magnetic octupole {spherical['CM'][j, 2] * 1e12:.5f} um^2, "
          f"electric octupole {spherical['CE'][j, 2] * 1e12:.5f} um^2, "
          f"magnetic dipole {result['Cm'][j] * 1e12:.5f} um^2")
```

**Order indexing**
- `spherical_multipoles` computes the exact spherical multipole coefficients a_E(l, m) and a_M(l, m) of every order up to `l_max`: l = 1 dipole, 2 quadrupole, 3 octupole, 4 hexadecapole. The method is Grahn, Shevchenko & Kaivola, *New J. Phys.* **14**, 093033 (2012).
- `CE[:, l-1]` and `CM[:, l-1]` are the electric and magnetic cross-sections of order l (m²).
- For l = 1, 2 they equal `Cp`, `Cm`, `CQe`, `CQm` from Part 2. For a sphere, every order equals Mie theory (`tests/test_spherical.py`).
- It has no toroidal split: use `multipoles(..., method="toroidal")` for that.

**Expected output:**

```
orders up to l = 2: gap to MEEP's flux at most 26.27%
orders up to l = 3: gap to MEEP's flux at most 0.51%
orders up to l = 4: gap to MEEP's flux at most 0.13%
705 nm: magnetic octupole 0.02235 um^2, electric octupole 0.00042 um^2, magnetic dipole 0.01437 um^2
785 nm: magnetic octupole 0.00047 um^2, electric octupole 0.00000 um^2, magnetic dipole 0.00060 um^2
```

**Reading it:**
- The octupoles close the gap to MEEP almost completely.
- The light missing at 705 nm is a magnetic octupole resonance.
- Inside the anapole dip, the magnetic octupole scatters about as much as the magnetic dipole. It is not suppressed with the other four, so it sets part of the floor of the dip.

## Part 3: the anapole indicator

```python
found = em.anapole_report(**fields, energy=energy)
for anapole in found:
    print(anapole.summary())
```

The indicator compares the exact and toroidal expansions at each minimum of Cp using four checks.
- **A:** a dip in the electric dipole channel Cp, at least 10× below the peaks on either side.
- **B1:** the cancellation ratio |D| / max(|p|, |kT|) falls below 0.5, where D = p + i k n_m T. A value of 0 means perfect cancellation.
- **B2:** the phase difference arg p − arg(−ikT) at the dip is within ±0.5 rad of 0. On spheres this sign tells true and false dips apart poorly; it is kept because it is MENP's convention.
- **D:** δ = |p_exact − D| / |p| is below 0.2, so the toroidal picture can be trusted at this size.

**The result:**
- **Level:** strong if all four signs hold, probable if A holds with one of B1 and B2, weak if only one sign holds.
- **Band:** the wavelength range covered by the Cp dip, the C_D dip and the ratio minimum.
- **Hybrid:** any other channels (m, Qᵉ, Qᵐ) with a dip at least 3× deep within 10 nm of the band.
- **Energy (sign C):** printed for information only. On this cylinder it peaks at 709 nm, far from the anapole.

**Changing the limits:** e.g. `anapole_report(**fields, thresholds={"ratio": 0.2})`. The keys are `depth`, `ratio`, `phase`, `split`, `hybrid_depth` and `hybrid_window`.

**How good the levels are (decision D7, 5 Dec 2026):** the depth limit is calibrated on 627 Mie spheres (n = 2–4.5, with and without absorption, and silicon; in air, water and glass; radius 50–300 nm; 400–1200 nm). A true anapole was defined as a dip of Mie's exact electric-dipole scattering at least 10× below its neighbouring peaks. On a third of the spheres held out from the choice:
- **probable or better** was right 100 % of the time and found 93–99 % of the true anapoles (15 to 2 nm wavelength steps; 96 % on a staircase grid with cells of radius/20);
- **strong** was right 100 % of the time and found 45 %: it also needs the p–T picture to hold (sign D), which is true for small particles (k·r below about 2) and rarely above;
- with the first limit (3×), one report in seven was a shallow 3–10× dip; all 25 of these (5 nm steps) were in absorbing spheres (κ > 0, or silicon), where absorption keeps a₁ from reaching zero.

This calibrates spheres only. Disks and cylinders rest on the published cases in `tests/test_indicator.py`. Details: `study/calibration/report.md`, made by `tools/calibrate_indicator.py`.

**Expected output:**

```
STRONG: ED-channel suppression with p-T cancellation at 783.2 nm (band 780.0-783.2 nm)
  [yes] A  Cp dip, 0.00645 of the neighbouring peaks
  [yes] B1 cancellation ratio |D|/max(|p|,|kT|) = 0.02 at 780.0 nm
  [yes] B2 phase arg p - arg(-ikT) = +0.06 rad at the dip
  [yes] D  toroidal split error delta = 0.10
        C_D dip at 780.0 nm
  hybrid: also dips in Cm (780.7 nm), CQe (785.4 nm), CQm (779.4 nm)
  C  energy inside peaks at 709.1 nm (information only)
```

**Reading it:** the paper places the hybrid anapole at 782 nm. Its 4-channel suppression shows up here as the "hybrid" line.

## Part 4: the figure

```python
order = np.argsort(wavelength_nm)
lam = wavelength_nm[order]
plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(figsize=(8, 4.5))
curves = [("Cp", "electric dipole p"), ("Cm", "magnetic dipole m"),
          ("CQe", "electric quadrupole $Q^e$"), ("CQm", "magnetic quadrupole $Q^m$"),
          ("Csum", "sum of the four")]
for key, label in curves:
    ax.semilogy(lam, result[key][order] * 1e12, label=label, lw=2 if key == "Csum" else 1.5)
ax.semilogy(lam, flux[order] * 1e12, "k:", lw=2, label="MEEP total (flux)")
for anapole in found:
    ax.axvspan(*anapole.band_nm, color="0.85", zorder=0)
    ax.axvline(anapole.wavelength_nm, color="0.4", ls="--", lw=1)
ax.set_xlabel("wavelength (nm)")
ax.set_ylabel("scattering cross-section (µm²)")
ax.set_xlim(lam[0], lam[-1])
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)    # outside the data
fig.tight_layout()
fig.savefig("cylinder_anapole.png", dpi=200)
print("saved cylinder_anapole.png")
```

**Plot conventions**
- It plots the four cross-sections, their sum and MEEP's total on a log scale. MEEP gives the frequencies from high to low, so `np.argsort` puts the wavelengths in order first.
- The legend sits outside the data area.
- The file `cylinder_anapole.png` is saved in the folder the script runs from.

**Figure caption:** *Scattering cross-sections of a silicon-like cylinder (height 367 nm, diameter 252 nm, constant index n = 3.87, no loss, in air) under an x-polarised plane wave along its axis, from a MEEP FDTD simulation with 6.7 nm cells.*
- The coloured lines are the exact multipole cross-sections from elyvris_multipoles: electric dipole, magnetic dipole, electric quadrupole and magnetic quadrupole. The thick line is their sum.
- The dotted black line is MEEP's total scattering, from the energy flux through a box around the cylinder.
- The grey band (780.0–783.2 nm) and the dashed line (783.2 nm) mark the anapole the indicator found.
- All four multipoles reach a minimum there, which is the hybrid anapole reported by Canós Valero et al., *Laser Photonics Rev.* **15**, 2100114 (2021), at 782 nm.
- The sum stays below MEEP's total near 705 nm and inside the dip, where octupoles carry the rest (Part 2b).
- This is a simulation compared with a published simulation. It is not a measurement.

## Further reading

| Function | Use |
|---|---|
| `em.multipoles(x, y, z, f, E, n, ...)` | Fields on a grid. Give `E` and `n`, or `P`. Options: `method`, `n_medium`, `origin`, `gpu`, `freq_chunk`. |
| `em.multipoles_points(points, weights, f, ...)` | Fields on any set of points with quadrature weights (a COMSOL mesh, Gauss quadrature). |
| `em.spherical_multipoles(x, y, z, f, ..., l_max=3)` | Exact multipoles of every order (octupoles and beyond), and `spherical_multipoles_points` for any quadrature. No toroidal split. |
| `em.far_field(result, f, directions)` | Far-field pattern of the four multipoles, e.g. for forward/backward scattering (Kerker effect). |
| `em.find_anapoles(exact, toroidal, f)` | The indicator on results you already have. |
| `em.read_meep_h5(path, a, n_medium)` | MEEP's own `sim.output_dft()` file (Part 1). `read_meep_npz` and `read_lumerical_mat` read the other two formats. |
| `em.mie` | Mie theory for a sphere: exact internal and outside fields (`mie.fields`), multipole cross-sections, quadrature points. To check elyvris_multipoles on a known answer; the docstring has a complete example. |

- **Behind the numbers:** what each check covers is in `tests/README.md`; the design, the validation and the decisions are in `PLAN.md`; MENP's errors are in `MENP-REVIEW.md`.
- **Not done yet:**
  - a COMSOL file reader (deferred until a real export file is available to test it; until then, load COMSOL fields into NumPy arrays yourself and pass them to `em.multipoles` (a regular grid) or `em.multipoles_points` (mesh points with volume weights)).

## Licence

MIT (see `LICENSE`). The parts translated from MENP keep MENP's own MIT notice, Copyright (c) 2020 Tatsuki Hinamoto (`third_party/MENP_LICENSE.txt`). If you use elyvris_multipoles in published work, please cite it (`CITATION.cff`) and MENP: T. Hinamoto and M. Fujii, OSA Continuum 4, 1640 (2021), doi:10.1364/OSAC.425189.
