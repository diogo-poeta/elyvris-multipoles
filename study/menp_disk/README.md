# Replication: MENP's silicon-nanodisk anapole, with MEEP

**What this is.** This study checks our package against another group's published case: the silicon nanodisk anapole in

- T. Hinamoto and M. Fujii, "MENP: an open-source MATLAB implementation of multipole expansion for nanophotonics", *OSA Continuum* **4**, 1640 (2021), Fig. 4. doi:10.1364/OSAC.425189 (open access; also arXiv:2011.03661).
- Their demo data: github.com/Hinamoooon/MENP. This is the Lumerical project `MENP_SiND_D310H50.fsp` and its field export, kept here as `tests/data/disk.npz`.

There are two independent checks:

1. **Their Lumerical fields → our package.** This tests our multipole code on someone else's FDTD fields.
2. **Our own MEEP simulation of the same disk → our package.** This tests whether a second solver gives the same answer.

These are simulations compared with simulations. There is no measurement here.

## Setup (from the paper and the demo file)

| | MENP (Lumerical) | This study (MEEP 1.x, `meep_disk.py`) |
|---|---|---|
| Particle | Si disk, diameter 310 nm, height 50 nm | same |
| Medium | free space | same |
| Source | plane wave (TFSF), along z, E along x | plane wave along z, E along x |
| Boundaries | PML | PML 0.4 µm; 0.2 µm (side) and 0.25 µm (top and bottom) of air around the disk |
| Mesh | override mesh 4 / 8 nm (paper) | uniform cubes of 10, 5 and 3.3 nm |
| Silicon | Palik, from Lumerical's material database | Lorentz fit (`fit_si.py`) to the n + ik that Lumerical itself exported at the disk centre. Fit error: \|Δn\| ≤ 0.0005, \|Δk\| ≤ 0.0005 (`si_fit.png`) |
| Band | 550–750 nm | same, 41 frequencies |

**Units.** MEEP works in µm, with frequency f = 1/λ (µm⁻¹) and time dependence exp(−iωt). The saved files use SI units. P = D − E is the induced polarisation divided by ε0. It is scaled to the incident field at the disk centre.

## Results (`compare_output.txt`, `disk_compare.png`)

| Source | Dip of the multipole sum | Dip of exact electric dipole | Dip of MEEP's own scattered flux | Indicator |
|---|---|---|---|---|
| Lumerical fields (MENP) | 634.9 nm | 634.1 nm | – | strong |
| MEEP, 10 nm cells | 640.6 nm | 639.6 nm | 640.6 nm | strong |
| MEEP, 5 nm cells | 646.8 nm | 645.7 nm | 646.8 nm | strong |
| MEEP, 3.3 nm cells | 637.9 nm | 636.8 nm | 638.0 nm | strong |

The table below compares MEEP at 3.3 nm with Lumerical. It gives the median relative difference over the band, evaluated at Lumerical's 31 wavelengths:

| Channel | Median difference | Note |
|---|---|---|
| Total (sum of multipoles) | 2.8 % | |
| Electric dipole p | 3.1 % | |
| Toroidal dipole T | 4.7 % | |
| Magnetic dipole m | 5.7 % | |
| Magnetic quadrupole Qm | 6.4 % | |
| Electric quadrupole Qe | 87 % | about 10⁻⁴ of the total; see below |

**Fields inside the disk.** At 3.3 nm, after removing one complex factor per wavelength (the two solvers use a different phase reference), MEEP's E differs from Lumerical's by 3–7 %. The phase difference arg p − arg(−ikT), which marks the anapole, follows Lumerical's closely.

**What we can say:**

- Both solvers find a strong anapole near 635–640 nm. At 3.3 nm cells, MEEP puts it 3 nm (0.5 %) to the red of Lumerical.
- In every MEEP run, the dip of the multipole sum equals the dip of MEEP's directly computed scattered flux. So the multipole sum accounts for all the scattering.

**What is not settled:**

1. **Convergence is not smooth.** The dip moves 640.6 → 646.8 → 637.9 nm as the cells shrink. MEEP smooths only the frequency-independent part ε∞ at material edges. It does not smooth the Lorentz (dispersive) part, and its documentation expects only first-order convergence in that case (meep.readthedocs.io, "Subpixel Smoothing", section on dispersive materials). In our fit, about 61 % of ε(Si) at 635 nm is in that unsmoothed part.
   - A rough count (`get_epsilon`, scratch test) suggests the 5 nm grid holds about 3 % more of the dispersive silicon than the 3.3 nm grid. That would fit its red shift, but it is a hint, not a proof.
   - Putting more of ε into ε∞ was tested. It made the index fit 50–100× worse, so it was not used.
2. **The electric quadrupole Qe disagrees.** Lumerical shows a dip near 640 nm; MEEP shows a smooth decrease. Qe is very small here (under 100 nm², while the total is about 10⁵ nm²), so a small field error changes it a lot. We have not found the cause.

## Files

- `fit_si.py` writes `si_lorentz.json` and `si_fit.png` (the silicon Lorentz fit).
- `meep_disk.py --res R --out disk_resR.npz` is the MEEP run. Run times on this laptop, single core: about 5 min at R = 100, 65 min at R = 200 and 3.6 h at R = 300.
- `compare_disk.py` writes `compare_output.txt` and `disk_compare.png`.

The `.npz` field files (51 MB to 756 MB) and the run logs are not kept in git. Rerun `meep_disk.py` to make them.

Run from the `menp-v2` folder with a Python that has MEEP (for `meep_disk.py`) or numpy, scipy and matplotlib (for the other two scripts).
