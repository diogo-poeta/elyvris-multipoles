# elyvris-multipoles

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-257de0)](pyproject.toml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-257de0)](LICENSE)
[![Runs on GPU or CPU](https://img.shields.io/badge/runs%20on-GPU%20or%20CPU-257de0)](#install)

**Find out why a nanoparticle scatters light, or why it does not.** Give this Python package the electric field inside a particle, from MEEP, Lumerical or Mie theory. It splits the scattered light into multipoles and tells you whether there is an anapole.

**New here?** [Getting started](GETTING-STARTED.md) explains everything step by step, also if you have never used Python or GitHub.

**Tried it?** Tell us how it went with the [feedback form](https://github.com/diogo-poeta/elyvris-multipoles/issues/new?template=feedback.yml): what worked, what didn't, what you would need. If the package is useful to you, a ⭐ star on this repository helps other people in nanophotonics find it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results/anapole-dark.svg">
  <img src="docs/results/anapole-light.svg" alt="Left: electric field loops inside a silicon disk at 635 nm. Right: the electric dipole and the toroidal dipole each scatter light, but together they nearly cancel at 635 nm." width="100%">
</picture>

*An anapole in a silicon disk (310 nm wide, 50 nm high, in air), simulated with MEEP. Left: at 635 nm the field forms two loops inside the disk (lines: field direction at one instant; colour: strength relative to the incoming light). Right: the electric dipole p and the toroidal dipole T each scatter light, but at 635 nm they nearly cancel, and the electric dipole channel goes almost dark. Particle from Hinamoto and Fujii (2021).*

The package is based on [MENP](https://github.com/Hinamoooon/MENP) by T. Hinamoto and M. Fujii (*OSA Continuum* **4**, 1640 (2021), [doi:10.1364/OSAC.425189](https://doi.org/10.1364/OSAC.425189)). It is not an official MENP release.

| | MENP | elyvris-multipoles |
|---|---|---|
| Language | MATLAB | Python, on an NVIDIA GPU or any CPU |
| Multipoles | dipoles, quadrupoles, toroidal dipole | the same, plus exact orders of any degree (octupoles and above) |
| Surroundings | free space | air, water, glass or any lossless medium |
| Reads fields from | Lumerical script, or a `.mat` file | Lumerical `.mat`, MEEP `.h5` and `.npz`, or your own arrays |
| Anapoles | phase of p and T | automatic search, with a confidence level and the reason |
| Magnetic quadrupole | typo in one component (Qᵐ_xz) | corrected ([details](MENP-REVIEW.md)) |

## Does it work?

Every check compares the package with an answer obtained in another way. All of them are theory or simulation, not laboratory measurements. The figures, the method and the limits are on the **[results page](docs/results/README.md)**.

| Check | Compared with | Result |
|---|---|---|
| Sphere in air, water and glass | Mie theory | equal to 12 digits or more |
| MENP's own demo particles | MENP's published output | equal to the digits in its files |
| Particle turned by 90° | the same particle, not turned | unchanged (MENP changes by up to 116 %) |
| Cylinder, all orders up to 4 | power through a box in MEEP | within 0.13 % at every wavelength |
| Sphere with n = 4, simulated with MEEP | Gurvitz et al. 2019 and Mie theory | four anapoles within 0.7 %, closer with smaller cells |
| Silicon disk, simulated with MEEP | MENP's Lumerical fields | anapole at 637.9 nm against 634.9 nm |
| TiO₂ rectangles, simulated with MEEP | Poeta et al. 2024 (Lumerical and MENP) | same trend with width, 3.5 nm higher on average |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results/flux-dark.svg">
  <img src="docs/results/flux-light.svg" alt="Total scattering of a cylinder from the multipole sum and from MEEP. With octupoles the difference is at most 0.5 percent." width="100%">
</picture>

*The sum of the multipoles must equal all the light the particle scatters. Here the second number comes from MEEP alone, which adds up the power crossing a closed box. Dipoles and quadrupoles miss up to 26 %. With the octupoles, which MENP does not compute, the difference is at most 0.5 %. Silicon-like cylinder (n = 3.87, 252 nm wide, 367 nm high, in air) from Canós Valero et al. (2021).*

## Install

With Python 3.10 or newer (on Windows, write `py -m pip` instead of `pip`):

```bash
pip install https://github.com/diogo-poeta/elyvris-multipoles/archive/refs/heads/main.zip
```

With an NVIDIA graphics card, add CuPy and the NVIDIA files it needs (close to 2 GB). It is [8 to 18 times faster](GETTING-STARTED.md#5-make-it-faster-with-a-graphics-card-optional), with the same results:

```bash
pip install "cupy-cuda12x[ctk]"
```

To read MEEP `.h5` and Lumerical MATLAB v7.3 files, add `pip install h5py`. Trouble installing? See [If something goes wrong](GETTING-STARTED.md#6-if-something-goes-wrong).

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

**Next:** the [guide](elyvris_multipoles/README.md) works through a MEEP simulation of a cylinder step by step, and shows how to read your own files.

## More

- [Results](docs/results/README.md): what was checked, how, and what is still open.
- [Tests](tests/README.md): what each automatic test measures and its limit.
- [Review of MENP](MENP-REVIEW.md): the code errors found and how large their effect is.
- [Plan](PLAN.md): the design decisions and the formulas, with sources.

## Feedback and contributing

Feedback from people who ran it, on their own particles, is the most useful help right now: [feedback form](https://github.com/diogo-poeta/elyvris-multipoles/issues/new?template=feedback.yml). Problems and ideas: [issues](https://github.com/diogo-poeta/elyvris-multipoles/issues/new/choose). Code: [CONTRIBUTING.md](CONTRIBUTING.md).

For companies: multipole and anapole analysis of your own structures, UV nanostructures and coatings, as a project: see [Work with me](https://diogo-poeta.github.io/elyvris/services.html).

## Citation

If you use this package in published work, please cite it ([`CITATION.cff`](CITATION.cff)) and MENP: T. Hinamoto and M. Fujii, *OSA Continuum* **4**, 1640 (2021), doi:10.1364/OSAC.425189.

## Licence

MIT ([`LICENSE`](LICENSE)). The parts translated from MENP keep MENP's own MIT notice ([`third_party/MENP_LICENSE.txt`](third_party/MENP_LICENSE.txt)).

Part of [Elyvris](https://diogo-poeta.github.io/elyvris/), a project on computational optics and photonics.

This project is made with the assistance of artificial intelligence.
