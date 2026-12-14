# Replication: GaN nanodisk anapoles (Wang et al.), with MEEP

**What this is.** This study checks our package and our MEEP setup against a second group's published simulations:

- H. Wang, J. Wang, S. Li, K. H. Li, H.-Q. Lin and L. Shao, "Anapole-Mediated Emission Enhancement in Gallium Nitride Nanocavities", arXiv:2111.08937 (2021), Figs. 1–2.

The paper's own figure data are not available. We compare with the four numbers it states in the text. This is simulation against simulation; there is no measurement here.

## Setup

| | Paper (Methods) | This study (`meep_gan.py`) |
|---|---|---|
| Solver | Lumerical FDTD | MEEP FDTD |
| Particle | GaN disk, in vacuum | same |
| Source | total-field scattered-field plane wave, x-polarised, from the top | plane wave along z, x-polarised (the disk is mirror-symmetric in z, so the side it comes from does not matter) |
| Boundaries | PML | PML 0.5 µm; 0.2 µm (side) and 0.25 µm (top and bottom) of vacuum around the disk |
| Mesh | 2.5 nm around the disk | uniform cubes of 10 nm and 5 nm |
| GaN | Barker and Ilegems, Phys. Rev. B 7, 743 (1973) | the same formula, from refractiveindex.info (GaN, Barker-o, ordinary ray, public domain) |
| Band | – | 400–650 nm, 51 frequencies |

**GaN material.** The formula is n² − 1 = 2.60 + 1.75 λ²/(λ² − 0.256²) + 4.1 λ²/(λ² − 17.86²), with λ in µm and k = 0.

- It has the same form as MEEP's Lorentz model, so it goes in directly, with no fitting: ε∞ = 3.60 and one pole of strength 1.75 at 256 nm.
- The infrared term (pole at 17.86 µm) is only −0.003 in this band. We add its band-centre value to ε∞ instead of giving MEEP a second pole.
- The UV pole gets a damping of 10⁻⁴ µm⁻¹ so that MEEP's equations stay well behaved.
- The result differs from the formula by at most 5 × 10⁻⁴ in n, with k ≈ 10⁻⁵.

**Assumption.** The paper does not say whether it used the ordinary or the extraordinary index. We use the ordinary one, which is the one that matters for a c-plane disk lit from the top, where the field is mostly in the disk plane.

**W_V.** The paper's "normalised internal electric energy" is the integral of |E|² over the disk, divided by |E0|² times the disk volume. The paper's formula also contains n², which cancels for a single material.

## Results (`analysis_output.txt`)

Wavelengths in nm. "Dip Cp" is the dip of the exact electric dipole, where the electric dipole p and the toroidal dipole T cancel.

| D/H (nm) | Paper: W_V peak | MEEP 10 nm | MEEP 5 nm | Dip Cp (10 / 5 nm) | Dip of scattering, MEEP flux (10 / 5 nm) | Indicator (5 nm) |
|---|---|---|---|---|---|---|
| 400/50 (Fig. 1) | 490 | 493.4 | 497.7 | 498.4 / 503.3 | 514.8 / 519.0 | weak |
| 346/50 (Fig. 2) | 450 | 452.5 | 455.8 | 456.9 / 460.6 | 468.4 / 471.6 | weak |
| 298/75 (Fig. 2) | 450 | 448.4 | 452.0 | 452.9 / 456.4 | 460.7 / 464.3 | weak |
| 268/100 (Fig. 2) | 450 | 455.0 | 451.6 | 454.5 / 451.7 | near the band edge, not reliable | strong |

**What we can say:**

- MEEP reproduces all four W_V peaks stated in the paper. The differences are −1.6 to +5.0 nm at 10 nm cells and +1.6 to +7.7 nm at 5 nm cells, i.e. at most 1.6 % of the wavelength.
- The three disks that the paper tuned to the same W_V peak (450 nm) peak within 4.2 nm of each other in MEEP at 5 nm cells (`gan_450nm_disks.png`).
- In the Fig. 1 disk, the electric dipole and the magnetic quadrupole carry most of the scattering. The paper states the same (`gan_D400H50.png`).
- The sum of our multipoles matches MEEP's directly computed scattered flux: the dips agree within 0.6 nm wherever the dip lies inside the band.
- The electric-dipole dip (p–T cancellation) lies 1–5 nm to the red of the W_V peak.

**What is not settled:**

1. **Cell-size dependence.** From 10 to 5 nm cells, the two 50 nm-thick disks moved 3–4 nm to the red, away from the paper's values. As in the MENP silicon study (`../menp_disk/README.md`), MEEP smooths only ε∞ at material edges, not the Lorentz part, and that part is 40 % of ε(GaN) at 490 nm.
   - Moving more of ε into ε∞ was tested. It makes the index 40–100 times less accurate (Δn 0.02–0.06), so it was not used.
   - The paper's 2.5 nm mesh would need about a day per disk on this laptop (estimated from the 10 to 5 nm run times); it has not been run.
2. **Scattering dip vs W_V peak in Fig. 1.** In MEEP, the total-scattering dip (519 nm at 5 nm cells) lies about 20 nm to the red of the W_V peak. The paper says only that the dip is "around" the peak, so this cannot be checked more closely without their figure data.

## Files

- `meep_gan.py --diameter D --height H --res R --out DxxxHyy_resR.npz` is the MEEP run (µm). On this laptop, with eight runs in parallel on one core each, it took 16–17 min at R = 100 and 1.8–2.0 h at R = 200.
- `analyse_gan.py` writes `analysis_output.txt`, `gan_D400H50.png` and `gan_450nm_disks.png`.

The `.npz` field files and the logs are not kept in git. Run from the `menp-v2` folder, with a Python that has MEEP for `meep_gan.py`, or numpy, scipy and matplotlib for `analyse_gan.py`.
