# Results: how we know the package works

A multipole code can look right and still be wrong. The checks below go from the strictest to the most realistic:

1. [Against exact theory](#1-against-exact-theory)
2. [Turning the particle](#2-turning-the-particle)
3. [Counting all the scattered light](#3-counting-all-the-scattered-light)
4. [Published anapoles, simulated again](#4-published-anapoles-simulated-again)

Checks 1 and 2 test the package alone. Checks 3 and 4 also contain the error of the simulation that made the fields, which is larger. Everything here is theory or simulation. Nothing has been compared with a laboratory measurement.

## 1. Against exact theory

For a sphere, Mie theory gives the exact strength of every multipole. The package receives only the field inside the sphere and must find the same numbers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="mie-dark.svg">
  <img src="mie-light.svg" alt="Scattering of four multipoles for a sphere in air, water and glass. The package's points lie on the Mie theory curves." width="100%">
</picture>

*Scattering cross-section of each multipole for a sphere of radius 100 nm and refractive index 3.5 + 0.05i, in air, water and glass. Wide lines: Mie theory. Points: the package (one in five shown).*

| Medium | Largest relative difference, any multipole, 450–850 nm |
|---|---|
| Air | 3 × 10⁻¹⁴ |
| Water | 2 × 10⁻¹⁴ |
| Glass | 7 × 10⁻¹⁵ |

This is the rounding error of the computer. It shows that the formulas are coded correctly, also when the particle is not in air. The Mie code is our own (`elyvris_multipoles/mie.py`); the [tests](../../tests/README.md) check it separately, for example through the boundary conditions at the surface of the sphere. The field is given at ideal points, so this check contains no grid error.

## 2. Turning the particle

Turn the particle and the light together by 90°, and the scattered light cannot change. This simple test finds mistakes that a single orientation hides.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="rotation-dark.svg">
  <img src="rotation-light.svg" alt="Total scattering of a silicon disk before and after a 90 degree rotation. MENP's result changes by up to 116 percent, the package's result does not change." width="100%">
</picture>

*MENP's own demo fields (Lumerical), as supplied and turned by 90° about the direction of the light, so that x-polarised light becomes y-polarised. Left: total scattering of the silicon disk (310 nm wide, 50 nm high). Right: the change caused by the rotation, for the disk (solid) and a silicon sphere of radius 100 nm (dotted). Orange: MENP. Blue: the package.*

| Particle | MENP, largest change | Package, largest change |
|---|---|---|
| Silicon disk | 116 % (at 635 nm) | 8 × 10⁻¹⁶ |
| Silicon sphere | 16 % (at 562 nm) | 9 × 10⁻¹⁶ |

The cause is a typo in one line of MENP's code, the xz component of the magnetic quadrupole. The theory in the MENP paper is correct. For x-polarised light along z, as in MENP's demos, the typo has no effect, and the two codes agree to 10⁻¹² or better. Details: [`MENP-REVIEW.md`](../../MENP-REVIEW.md), E1. MENP's results here come from a Python port of its code ([`study/menp_bug_check.py`](../../study/menp_bug_check.py)), which reproduces MENP's published output to the digits in its files.

## 3. Counting all the scattered light

The multipoles together must carry all the light the particle scatters. MEEP gives that total in a separate way: it adds up the power that crosses a closed box around the particle. The package never sees this number.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="flux-dark.svg">
  <img src="flux-light.svg" alt="Total scattering of a cylinder from the multipole sum and from MEEP. With octupoles the difference is at most 0.5 percent." width="100%">
</picture>

*Cylinder with refractive index 3.87, 252 nm wide and 367 nm high, in air, from Canós Valero et al. (2021), simulated with MEEP (6.7 nm cells). Left: total scattering. Right: the difference between the multipole sum and MEEP.*

| Multipoles included | Largest difference, 650–900 nm |
|---|---|
| Dipoles and quadrupoles (as in MENP) | 26 % |
| With octupoles | 0.51 % |
| With order 4 | 0.13 % |

So the package accounts for the light almost completely, and it shows what a dipole-and-quadrupole analysis leaves out. The deep minimum near 784 nm is the hybrid anapole, which the paper reports at 782 nm.

## 4. Published anapoles, simulated again

Here we repeat the whole chain: build the published particle, simulate it with MEEP, and analyse the fields with the package. Checks 1 and 2 show that the package itself adds almost no error, so the differences come mainly from the simulations.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="published-dark.svg">
  <img src="published-light.svg" alt="Three published particles simulated again: shift of the anapoles of a sphere against cell size, scattering of a silicon disk, and anapole wavelength of titanium dioxide rectangles against width." width="100%">
</picture>

*Left: sphere with n = 4 and radius 100 nm. Shift of each anapole from exact theory as the MEEP cells become smaller; zero is a perfect result. Centre: total scattering of the silicon disk, from MENP's Lumerical fields and from our MEEP fields (3.3 nm cells). Right: anapole wavelength of TiO₂ rectangles (190 nm long, 100 nm high) against width, from the published figure, read by eye to about ±2 nm, and from our simulations (5 nm cells).*

| Particle | Published | Ours (MEEP and the package) | Study |
|---|---|---|---|
| Sphere, n = 4: electric dipole | kr = 1.165 | 1.162 | [sphere_n4](../../study/sphere_n4/README.md) |
| Sphere, n = 4: magnetic dipole | kr = 1.461 | 1.452 | |
| Sphere, n = 4: electric quadrupole | kr = 1.476 | 1.470 | |
| Sphere, n = 4: magnetic quadrupole | kr = 1.764 | 1.753 | |
| Silicon disk | 634.9 nm, from MENP's fields | 637.9 nm | [menp_disk](../../study/menp_disk/README.md) |
| TiO₂ rectangle, 160 nm wide | 366.5 nm | 371.6 nm | [uva_rectangle](../../study/uva_rectangle/README.md) |
| TiO₂ rectangles, 145 to 180 nm wide | 356 to 383 nm | 1.4 to 6.6 nm higher, 3.5 nm on average | |

kr = 2πr/λ is the size parameter: the radius r compared with the wavelength λ.

**What is still open:**
- **Sphere:** the anapoles approach the exact values steadily, but at 5 nm cells they are still 0.3 to 0.6 % low.
- **Silicon disk:** the result does not settle steadily with cell size (640.6, 646.8 and 637.9 nm for cells of 10, 5 and 3.3 nm). The very weak electric quadrupole does not agree between the two solvers.
- **TiO₂ rectangles:** our wavelengths are always higher. The 5 nm grid explains about ±2 nm: widths that fit the grid exactly come out about 2 nm higher than the others. Both works use the same published TiO₂ data (Jolivet et al. 2023), but our fit to it and the solver are different. For a ninth width, 190 nm, the paper reports no anapole, while we still find a weak one at 398 nm.

A fourth study, GaN disks from Wang et al. (2021), compares the energy inside the disk, which MEEP gives without the package. It tests our simulations, not the package: [gan_disk](../../study/gan_disk/README.md).

## Do it yourself

- **Redraw the figures:** `python docs/results/make_figures.py`. It reads [`results.json`](results.json), which holds every plotted value, and needs matplotlib.
- **Compute the numbers again:** `python docs/results/compute_results.py`, about half a minute on a laptop GPU. It needs the field files, which are too large for the repository; the top of the script says how to make each one. Its output is in [`compute_output.txt`](compute_output.txt).
- **Run the tests:** `python -m unittest discover -s tests -t .` from the repository folder. Tests that need the large files are skipped if the files are missing.

## References

- T. Hinamoto and M. Fujii, *OSA Continuum* **4**, 1640 (2021), [doi:10.1364/OSAC.425189](https://doi.org/10.1364/OSAC.425189): MENP, its demo fields and the silicon disk.
- E. A. Gurvitz et al., *Laser & Photonics Reviews* **13**, 1800266 (2019), [arXiv:1810.04945](https://arxiv.org/abs/1810.04945): the sphere with n = 4.
- A. Canós Valero et al., *Laser & Photonics Reviews* **15**, 2100114 (2021), [doi:10.1002/lpor.202100114](https://doi.org/10.1002/lpor.202100114): the cylinder.
- D. Poeta et al., *Optics Letters* **49**, 7198 (2024), [doi:10.1364/OL.536925](https://doi.org/10.1364/OL.536925): the TiO₂ rectangles.
- R. Alaee, C. Rockstuhl and I. Fernandez-Corbaton, *Optics Communications* **407**, 17 (2018), [doi:10.1016/j.optcom.2017.08.064](https://doi.org/10.1016/j.optcom.2017.08.064): the exact multipole formulas.
- P. Grahn, A. Shevchenko and M. Kaivola, *New Journal of Physics* **14**, 093033 (2012), [doi:10.1088/1367-2630/14/9/093033](https://doi.org/10.1088/1367-2630/14/9/093033): the multipoles of any order.
