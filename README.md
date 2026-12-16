# elyvris-multipoles

Multipole analysis of light scattering by a single nanoparticle, in Python, on the GPU. It is based on MENP (T. Hinamoto and M. Fujii, *OSA Continuum* **4**, 1640 (2021), doi:10.1364/OSAC.425189), but it is not an official MENP release.

From the electric field inside a particle, exported from a solver (MEEP, Lumerical) or computed with the built-in Mie theory, it gives:
- the Cartesian multipoles: electric dipole p, magnetic dipole m, electric quadrupole Qᵉ, magnetic quadrupole Qᵐ, and the toroidal dipole T, with the scattering cross-section of each;
- exact spherical multipoles of any order (octupoles and above);
- an anapole indicator: whether the electric dipole channel is suppressed by p–T cancellation, with a confidence level (strong, probable, weak) and the value of each criterion.

**Compared with MENP:** errors in MENP's code are fixed (`MENP-REVIEW.md`), a particle can sit in water or glass, and it runs on an NVIDIA GPU (CuPy) or on the CPU (NumPy), in double precision.

## Install

Python 3.10 or newer:

```bash
pip install "elyvris-multipoles[gpu] @ git+https://github.com/diogo-poeta/elyvris-multipoles"
```

Leave out `[gpu]` without an NVIDIA GPU with CUDA 12. Add `h5` (`[gpu,h5]`) to read MEEP `.h5` and Lumerical MATLAB v7.3 files.

## Example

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

A worked example with a MEEP simulation of a cylinder, the readers and a figure is in [`elyvris_multipoles/README.md`](elyvris_multipoles/README.md).

## How it was checked

- **MENP:** reproduces MENP's own demo outputs to the rounding of its CSV files.
- **Mie theory:** the multipoles of a sphere equal the exact Mie values to about 10⁻¹³, in air, water and glass.
- **Physics checks:** a rotated particle gives the same cross-sections, and an empty box gives zero.
- **Published results:** anapoles and directional scattering from Miroshnichenko et al. 2015, Fu et al. 2013 and Canós Valero et al. 2021, the last one with a MEEP simulation.
- **The anapole indicator:** calibrated on 627 Mie spheres (`study/calibration/report.md`).
- **Replication studies with MEEP:** four published cases, each with its setup, results and open questions: a TiO2 rectangle ([`study/uva_rectangle`](study/uva_rectangle/README.md)), MENP's silicon disk ([`study/menp_disk`](study/menp_disk/README.md)), GaN disks ([`study/gan_disk`](study/gan_disk/README.md)) and a sphere with n = 4 ([`study/sphere_n4`](study/sphere_n4/README.md)).

These are checks against theory and other simulations, not against measurements. Details: [`tests/README.md`](tests/README.md) and [`PLAN.md`](PLAN.md).

## Citation

If you use this package in published work, please cite it ([`CITATION.cff`](CITATION.cff)) and MENP: T. Hinamoto and M. Fujii, *OSA Continuum* **4**, 1640 (2021), doi:10.1364/OSAC.425189.

## Licence

MIT ([`LICENSE`](LICENSE)). The parts translated from MENP keep MENP's own MIT notice ([`third_party/MENP_LICENSE.txt`](third_party/MENP_LICENSE.txt)).

Part of [Elyvris](https://diogo-poeta.github.io/elyvris/), a project on computational optics and photonics.

This project is made with the assistance of artificial intelligence.
