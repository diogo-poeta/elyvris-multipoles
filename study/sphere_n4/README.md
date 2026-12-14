# n = 4 sphere: anapoles of Gurvitz et al. (2019) with MEEP

**Paper:** E. A. Gurvitz, K. S. Ladutenko, P. A. Dergachev, A. B. Evlyukhin, A. E. Miroshnichenko and A. S. Shalin, "The high-order toroidal moments and anapole states in all-dielectric photonics", *Laser & Photonics Reviews* 13, 1800266 (2019), [arXiv:1810.04945](https://arxiv.org/abs/1810.04945). The study uses Section 3 and Figs. 3 and 5.

**Their setup:**
- a sphere with a constant refractive index n = 4 (no loss, no dispersion), in air, lit by a plane wave;
- results given against the size parameter kr = 2πr/λ, so the sphere size does not matter;
- computed with COMSOL and exact Mie theory; no mesh is given.

**What this study checks:**
1. Does MEEP plus our multipole code (`elyvris_multipoles`) find the paper's anapoles?
2. Does MEEP converge cleanly when the material has no dispersion? In the silicon (`study/menp_disk`) and GaN (`study/gan_disk`) studies the results did not move steadily as the cells got smaller. We think the reason is that MEEP's subpixel smoothing treats only the non-dispersive part of ε. Here ε = 16 is all non-dispersive, so the smoothing is complete.

## Setup

- **Particle:** sphere, r = 100 nm, ε = 16, in vacuum.
- **Band:** kr from 0.97 to 2.09 (λ = 650–300 nm), 101 frequencies (kr step 0.011).
- **Source:** x-polarised plane wave along +z (a Gaussian pulse in time).
- **Boundaries:** absorbing layer (PML) 350 nm thick, 150 nm gap between sphere and PML. A test with 20 nm cells and a much bigger box (PML 600 nm, gap 300 nm) changed the total scattering by about 1 %, so the small box is enough.
- **Runs:** stop when the recorded fields have decayed to 1e-6. Mirror symmetries in x and y.
- **Cell sizes:** 10, 6.7 and 5 nm. A 3.3 nm run would take about a day, so we left it out.
- **Run time:** 19, 83 and 371 min, all three running in parallel on one core each.
- **Same method as the GaN study:**
  - an empty run gives the incident field at the origin and the incident power;
  - the sphere run records E and D inside the sphere (P = D − E) and the scattered power through a closed box.
- **Multipoles:** `em.multipoles(..., method="exact")` on P.
- **Reference:** exact Mie theory from `elyvris_multipoles.mie` (a_n, b_n up to n = 20 for the total).

## How to run

From the `menp-v2` folder:

```
python study/sphere_n4/meep_sphere.py --res 100 --out study/sphere_n4/sphere_res100.npz   # MEEP Python
python study/sphere_n4/analyse_sphere.py > study/sphere_n4/analysis_output.txt             # GPU Python
```

`--res` is pixels per µm: 100, 150 and 200 give 10, 6.7 and 5 nm cells. The `.npz` field files are 170–940 MB and are not in Git.

## Results

**Finding the extrema.**
- **Dips:** for a lossless sphere each Mie coefficient crosses exactly zero at its anapole, so we fit a parabola through the cross-section at the 3 points around the minimum.
- **Peaks:** we fit a parabola through the logarithm of the cross-section.
- **Accuracy limit:** the same method applied to exact Mie values at the MEEP frequencies ("Mie on MEEP grid") shows that the frequency spacing alone limits positions to about ±0.001 in kr.

**Extrapolation to zero cell size.** "→ 0 nm" fits kr(h) = kr₀ + C hᵖ through the three cell sizes h (Richardson extrapolation). It gives the zero-cell-size estimate kr₀ and the convergence order p.

### Anapoles (dips), in kr

| | Paper | Mie exact | Mie on MEEP grid | MEEP 10 nm | MEEP 6.7 nm | MEEP 5 nm | → 0 nm | order p |
|---|---|---|---|---|---|---|---|---|
| ED | 1.165 | 1.1654 | 1.1659 | 1.1540 | 1.1595 | 1.1615 | 1.1642 | 1.9 |
| MD | 1.461 | 1.4609 | 1.4598 | 1.4398 | 1.4488 | 1.4523 | 1.4578 | 1.7 |
| EQ | 1.476 | 1.4751 | 1.4760 | 1.4562 | 1.4664 | 1.4701 | 1.4752 | 1.9 |
| MQ | 1.764 | 1.7640 | 1.7633 | 1.7300 | 1.7462 | 1.7527 | 1.7639 | 1.6 |

### Peaks, in kr

| | Paper | Mie exact | MEEP 10 nm | MEEP 6.7 nm | MEEP 5 nm | → 0 nm | order p |
|---|---|---|---|---|---|---|---|
| ED | 1.853 | 1.8535 | 1.8226 | 1.8355 | 1.8428 | 1.8782 | 0.65 |
| MD | 1.568 | 1.5682 | 1.5473 | 1.5574 | 1.5616 | 1.5690 | 1.6 |
| MQ | 1.898 | 1.8987 | 1.8623 | 1.8800 | 1.8863 | 1.8946 | 2.0 |

The EQ peak (kr = 2.162) is outside our band.

### Whole-band agreement

This is the median of |MEEP/Mie − 1| over the band, in %. The full table, including the largest differences, is in `analysis_output.txt`.

| Cell | ED | MD | EQ | MQ | Total (flux) | Total (multipole sum) |
|---|---|---|---|---|---|---|
| 10 nm | 10.1 | 4.7 | 12.6 | 21.5 | 8.7 | 8.8 |
| 6.7 nm | 4.9 | 2.2 | 5.7 | 12.6 | 5.0 | 4.7 |
| 5 nm | 3.0 | 1.3 | 3.1 | 8.5 | 3.0 | 3.1 |

## What this shows

- **Exact Mie gives the paper's numbers.** Our Mie code reproduces all of the paper's anapole and peak positions within 0.001 in kr.
- **MEEP finds all four anapoles, and the error shrinks steadily.**
  - **Error at 5 nm cells:** all four anapoles sit 0.004–0.011 below the Mie values (0.3–0.7 %), always on the low-kr side, i.e. at longer wavelength.
  - **Convergence:** the error shrinks at order 1.6–1.9 as the cells get smaller, close to MEEP's ideal second order. It never jumps around.
  - **Extrapolated to zero cell size:** the anapoles land within 0.0012 of exact Mie for ED, EQ and MQ, and 0.003 below it for MD.
- **Total scattering agrees two ways:** the flux through the box and the sum of our multipoles both agree with Mie to 3 % at 5 nm cells.
- **This supports the dispersion explanation.** With a non-dispersive material, MEEP converges steadily and at nearly second order, as its documentation leads one to expect. In the dispersive silicon and GaN disks it did not. That matches the explanation that MEEP smooths only the non-dispersive part of ε. It is not proof, because the geometry also differs: a smooth sphere here, disks with sharp edges there.

## Limits

- **Only quadrupoles.** Our package stops at quadrupoles, so the paper's electric-octupole anapole (kr = 1.778) and the higher toroidal moments it discusses are not tested.
- **The ED peak extrapolation (p = 0.65) is not reliable.** The ED peak is broad and flat, and the fit through three points is poorly conditioned there.
- **A few small one-frequency kinks** appear in the MEEP multipole curves, for example in ED near kr = 1.72 and in MD near kr = 1.42 with 10 nm cells. They raise the largest-difference numbers but not the medians. Their cause was not checked.
- **This is simulation against theory.** Neither the paper nor this study contains a measurement.
