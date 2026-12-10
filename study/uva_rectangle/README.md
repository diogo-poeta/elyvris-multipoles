# UV-A anapole of the TiO2 nano-rectangle: check of Poeta et al. 2024

Paper: D. Poeta, R. Vilarinho, M. López-García, P. A. A. De Beule, "Optical anapoles excited by UV-A
illumination", Opt. Lett. 49(24), 7198 (2024), doi:10.1364/OL.536925. Fig. 2c: dip of the total
multipole scattering ("anapole state") at about 366.5 nm, fields from Lumerical FDTD, multipoles from MENP.

This is a **simulation-to-simulation comparison** (MEEP + elyvris_multipoles against Lumerical + MENP),
not a measurement. Run on 10 Dec 2026.

## Setup
- Free-standing amorphous TiO2 block, L = 190 nm along E (x), w = 160 nm (y), h = 100 nm along k (z), in air.
- Material: Jolivet et al., Appl. Surf. Sci. 608, 155214 (2023), from refractiveindex.info
  (`data/Jolivet-amorphous.yml`, CC0), fitted with 3 Lorentz poles over 330-550 nm (`fit_tio2.py`,
  `tio2_lorentz.json`, `tio2_fit.png`). Fit error at 366.8 nm: n 2.8015 vs 2.8059 in the data; the fit
  leaves k ≈ 0.008 where the data has k = 0 (Lorentz tails; minimum damping 0.02/um so MEEP runs end).
- MEEP 1.30 (`meep_rectangle.py`), plane wave along +z, x-polarised, 41 wavelengths 340-420 nm,
  cells of 10, 6.7 and 5 nm. One core per run (this MEEP has no MPI); 3, 10 and 23 min.
- Multipoles: `analyse_rectangle.py` (output in `analysis_output.txt`, figure `rect_multipoles.png`).

## Result
| cell | dip of total | dip of exact Cp (p + T) | dip of MEEP flux |
|---|---|---|---|
| 10 nm | 375.2 nm | 372.7 nm | 375.2 nm |
| 6.7 nm | 372.0 nm | 369.8 nm | 372.0 nm |
| 5 nm | 371.6 nm | 369.6 nm | 371.6 nm |

- The dip moves to shorter wavelengths as the cells shrink. A straight-line extrapolation to zero cell
  size gives 367.5 nm (total) and 365.8 nm (Cp), but the three points do not lie on a line (the 6.7 nm
  grid does not fit the block edges exactly), so the zero-cell value is only known to be about 367-371 nm.
- Paper: 366.5 nm. Difference: 5.1 nm on the finest grid, 1-5 nm after extrapolation (the agreed limit was ±5 nm).
- Same physics: the exact electric dipole drops 17× (0.057 of its neighbouring peaks) because p and the
  toroidal dipole T cancel; anapole indicator STRONG at 369.6 nm (5 nm cells). The phase
  arg p_x - arg(-ik T_x) crosses 0 at about 363 nm and peaks at 1.80 rad at 392 nm, the same shape as Fig. 2d.
- The total peaks at 2.17 × 10^5 nm² at 345 nm (Fig. 2c: about 2.2 at about 345 nm on its axis).
- Internal check: MEEP's flux and the sum of the multipoles agree within 0.05 % at the dip.
- MENP's Qm_xz typo (E1) changes nothing here: for normal incidence on a block with two mirror planes,
  Qm_xz is zero by symmetry with the right formula and with the wrong one (0.00 % in every run).

## Width sweep (Fig. 3c)
L = 190 nm and h = 100 nm fixed, w varied, 5 nm cells (`analyse_sweep.py`, output `sweep_output.txt`,
figure `sweep_width.png`; fields in `sweep/`). Paper values read by eye from the published figure
(low-resolution page, so about ±2 nm).

| w (nm) | paper | dip of total | dip of exact Cp | total − paper | indicator |
|---|---|---|---|---|---|
| 145 | 356 | 357.8 | 354.5 | +1.8 | strong |
| 150 | 359 | 363.1 | 360.6 | +4.1 | strong |
| 155 | 363 | 365.7 | 363.1 | +2.7 | strong |
| 160 | 367 | 371.6 | 369.6 | +4.6 | strong |
| 165 | 373 | 374.4 | 372.3 | +1.4 | strong |
| 170 | 377 | 380.5 | 378.7 | +3.5 | strong |
| 175 | 380 | 383.2 | 381.6 | +3.2 | strong |
| 180 | 383 | 389.6 | 388.2 | +6.6 | strong |
| 190 | none | 398.6 | 397.6 | − | weak (Cp dip only 8.5×, below the 10× limit) |

- Same trend: the anapole moves 0.88 nm per nm of width here, 0.81 in the paper; ours is on average
  3.5 nm to the red (spread 1.5 nm), as for w = 160 nm.
- The offset zigzags: widths whose half-width is a whole number of 5 nm cells (150, 160, 170, 180)
  are about 2 nm redder than the others. That is a grid effect, so ±2 nm is the grid uncertainty here.
- w = 190 nm: the paper reports no anapole. We still find a p-T cancellation at 398 nm, but weaker
  (the indicator drops from strong to weak). So both agree that the anapole fades at this width;
  ours has not vanished completely. Possible reasons: the material fit, or the criterion used in the paper.
