# elyvris-multipoles

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-257de0)](pyproject.toml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-257de0)](LICENSE)
[![Runs on GPU or CPU](https://img.shields.io/badge/runs%20on-GPU%20or%20CPU-257de0)](#install)

**elyvris-multipoles** calculates multipole scattering cross-sections from electric fields exported by Meep or Lumerical. Its anapole indicator reports candidate wavelengths, a confidence level and the tests behind each result.

[Installation guide](GETTING-STARTED.md#2-install-it) · [Sphere example](#try-it) · [Validation](docs/results/README.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results/anapole-dark.svg">
  <img src="docs/results/anapole-light.svg" alt="At 634.6 nm the midplane field forms two loops. The exact electric-dipole cross-section drops below both individual terms." width="100%">
</picture>

*Silicon disk in air, 310 nm across and 50 nm thick, simulated in Meep. The marker identifies the sampled wavelength used for the field map. Colour gives the relative field magnitude and arrows trace the in-plane field at one phase. [Geometry and mesh study](study/menp_disk/README.md).*

The package is based on [MENP](https://github.com/Hinamoooon/MENP) by T. Hinamoto and M. Fujii (*OSA Continuum* **4**, 1640 (2021), [doi:10.1364/OSAC.425189](https://doi.org/10.1364/OSAC.425189)). It is not an official MENP release.

## Install

With Python 3.10 or newer (on Windows, write `py -m pip` instead of `pip`):

```bash
pip install elyvris-multipoles
```

For CUDA 12 on a compatible NVIDIA GPU, install CuPy as well. On an RTX 5070 laptop the multipole calculation ran [8–18 times faster than on the CPU](GETTING-STARTED.md#5-make-it-faster-with-a-graphics-card-optional) for the tested grids. This excludes the field simulation and file input.

```bash
pip install "cupy-cuda12x[ctk]"
```

Install `h5py` to read Meep `.h5` and Lumerical MATLAB v7.3 files. See [installation troubleshooting](GETTING-STARTED.md#6-if-something-goes-wrong).

## Try it

A sphere with refractive index 4 and diameter 204 nm in air has an anapole at 550 nm (Miroshnichenko et al., *Nat. Commun.* **6**, 8069 (2015)). This example takes its exact internal field from Mie theory, so it needs no solver:

```python
import numpy as np
import elyvris_multipoles as em

# A sphere with n = 4 and diameter 204 nm in air (Miroshnichenko et al. 2015: anapole at 550 nm)
wavelength, radius, n_p = np.linspace(450e-9, 650e-9, 41), 102e-9, 4.0
pts, w = em.mie.sphere_quadrature(radius, n_r=20, n_theta=20, n_phi=16)
E = em.mie.fields(pts, wavelength, radius, n_p, 1.0, "inside")    # exact internal field (Mie)
n = np.full((1, 1), complex(n_p))
f = em.C0 / wavelength
exact = em.multipoles_points(pts, w, f, E, (n, n, n), method="exact")
toroidal = em.multipoles_points(pts, w, f, E, (n, n, n), method="toroidal")
for anapole in em.find_anapoles(exact, toroidal, f):
    print(anapole.summary())
```

Output:

```
STRONG: ED-channel suppression with p-T cancellation at 550.0 nm (band 550.0-550.0 nm)
  [yes] A  Cp dip, 3.06e-06 of the neighbouring peaks
  [yes] B1 cancellation ratio |D|/max(|p|,|kT|) = 0.07 at 550.0 nm
  [yes] B2 phase arg p - arg(-ikT) = +0.00 rad at the dip
  [yes] D  toroidal split error delta = 0.07
        C_D dip at 550.0 nm
```

This example samples 41 wavelengths at 5 nm intervals. The [beginner guide](GETTING-STARTED.md#3-your-first-result) uses 2 nm intervals, resolving a cancellation minimum at 548 nm. Both grids put the exact dipole minimum at 550 nm.

## Comparison with MENP

| | MENP | elyvris-multipoles |
|---|---|---|
| Language | MATLAB | Python, on an NVIDIA GPU or any CPU |
| Multipoles | dipoles, quadrupoles, toroidal dipole | the same, plus exact orders of any degree (octupoles and above) |
| Surroundings | free space | air, water, glass or any lossless medium |
| Reads fields from | Lumerical script, or a `.mat` file | Lumerical `.mat`, MEEP `.h5` and `.npz`, or your own arrays |
| Anapoles | phase of p and T | automatic search, with a confidence level and the reason |
| Magnetic quadrupole | typo in one component (Qᵐ_xz) | corrected ([details](MENP-REVIEW.md)) |

## Validation

The [validation results](docs/results/README.md) compare numerical calculations. The comparisons below do not include laboratory measurements.

| Check | Compared with | Result |
|---|---|---|
| Sphere in air, water and glass | Mie theory | agreement to at least 12 digits |
| MENP's own demo particles | MENP's published output | equal to the digits in its files |
| Rotation by 90° | Original orientation | Total cross-section unchanged within numerical precision (up to 116% change in MENP) |
| Cylinder, all orders up to 4 | power through a box in MEEP | within 0.13 % at every wavelength |
| Sphere with n = 4, simulated with MEEP | Gurvitz et al. 2019 and Mie theory | four anapoles within 0.7 %, closer with smaller cells |
| Silicon disk in Meep | MENP’s Lumerical fields | Minimum of the multipole sum at 637.9 vs 634.9 nm. Electric-dipole minimum at 636.8 vs 634.1 nm. |
| TiO₂ rectangles, simulated with MEEP | Poeta et al. 2024 (Lumerical and MENP) | same trend with width, 3.5 nm higher on average |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results/flux-dark.svg">
  <img src="docs/results/flux-light.svg" alt="Total scattering of a cylinder from the multipole sum and from MEEP. With octupoles the difference is at most 0.5 percent." width="100%">
</picture>

*Cylinder in air, n = 3.87, diameter 252 nm, height 367 nm (Canós Valero et al., 2021). Compared with the flux through a closed box in Meep, the maximum difference falls from 26% at order 2 to 0.5% at order 3 and 0.13% at order 4.*

## Documentation

- [Meep cylinder tutorial and field import](elyvris_multipoles/README.md)
- [Tests](tests/README.md): what each automatic test measures and its limit.
- [Review of MENP](MENP-REVIEW.md): the code errors found and how large their effect is.
- [Plan](PLAN.md): the design decisions and the formulas, with sources.

## Feedback and contributing

If a result looks wrong, include the solver, surrounding medium and wavelength range in your [report](https://github.com/diogo-poeta/elyvris-multipoles/issues/new/choose). Keep confidential field files private.

[Contribution guide](CONTRIBUTING.md) · [Thin-film reviews](https://diogo-poeta.github.io/elyvris/services.html)

## Citation

If you use this package in published work, please cite it ([`CITATION.cff`](CITATION.cff)) and MENP: T. Hinamoto and M. Fujii, *OSA Continuum* **4**, 1640 (2021), doi:10.1364/OSAC.425189.

## Licence

MIT ([`LICENSE`](LICENSE)). The parts translated from MENP keep MENP's own MIT notice ([`third_party/MENP_LICENSE.txt`](third_party/MENP_LICENSE.txt)).

Part of [Elyvris](https://diogo-poeta.github.io/elyvris/), a project on computational optics and photonics.

This project is made with the assistance of artificial intelligence.
