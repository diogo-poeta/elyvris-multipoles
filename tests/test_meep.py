"""Solver pipeline check (V5): MEEP's fields of a sphere -> our multipoles -> Mie theory.

The sphere is the "air" case of test_mie.py: n = 4 (constant, lossless), radius 90 nm, in air,
lit by an x-polarised plane wave along +z, 600-1000 nm (41 wavelengths). The fields come from
tools/meep_sphere.py (FDTD, MEEP 1.x, cubic cells of 20, 10 and 6.7 nm). This test only reads
the .npz files that script writes; it never imports MEEP (GPL, decision D1).

The current inside the sphere is J = -i omega P, with the polarisation P = D - eps0 E taken
straight from MEEP. Rebuilding it as (eps - 1) E fails: MEEP's E normal to the surface jumps
across a cell, and interpolating it gave 5-97 % errors at 20 nm.

Two different questions:
  1. Does our code read the solver correctly? MEEP also gives the scattered power directly, as the
     flux through a closed box around the sphere. Our sum Cp + Cm + CQe + CQm must equal it.
     This is independent of MEEP's grid error, because both numbers come from the same fields.
  2. Does MEEP converge to Mie? On a grid, the sphere's magnetic dipole resonance moves to the red.
     MEEP's method is second order, so the shift must fall as (cell size)^2, and the spectra
     extrapolated to zero cell size must approach Mie.

Measured on 2 Dec 2026 (MEEP times on one CPU core; the multipole step runs on the GPU in < 1 s):
  cell    MEEP time  sum vs flux  MD peak (Mie 748.0 nm)  worst Cp, CQe   worst Cm, CQm
  20 nm   36 s       0.9 %        768.5 nm                4.8 %, 6.8 %    165 %, 153 %
  10 nm   7 min      0.2 %        753.8 nm                1.2 %, 1.0 %    35 %, 28 %
  6.7 nm  27 min     0.5 %        750.8 nm                0.8 %, 0.3 %    17 %, 14 %
  extrapolated from 10 and 6.7 nm:                        0.9 %, 0.8 %    4.4 %, 2.7 %
The large magnetic errors are on the sides of the narrow resonance: a 3 nm shift is enough.

Without the .npz files the tests are skipped. To make them (about 30 min, three runs in parallel), with a Python that has MEEP:
    for R in 50 100 150; do python tools/meep_sphere.py \
        --res $R --nfreq 41 --out tests/data/meep_sphere_res$R.npz & done; wait
"""
import functools
import unittest

import numpy as np

from elyvris_multipoles.mie import coefficients, multipole_cross_sections, n_max_for
from reference.minimal_me import C0, multipoles
from tests._helpers import DATA_DIR

RESOLUTIONS = (50, 100, 150)  # pixels per um: cells of 20, 10 and 6.7 nm
CHANNELS = ("Cp", "Cm", "CQe", "CQm")


def meep_available():
    return all((DATA_DIR / f"meep_sphere_res{r}.npz").exists() for r in RESOLUTIONS)


NO_MEEP_MSG = "MEEP sphere data missing: run tools/meep_sphere.py (see tests/test_meep.py)"


@functools.lru_cache(maxsize=None)
def load(res):
    """One MEEP run, with our multipoles from P and the Mie values at the same wavelengths."""
    with np.load(DATA_DIR / f"meep_sphere_res{res}.npz") as d:
        d = {k: d[k] for k in d.files}
    f = d["f"]
    out = multipoles(d["x"], d["y"], d["z"], f, None, None, "exact", P=(d["Px"], d["Py"], d["Pz"]))
    lam = C0 / f
    k, R, n_p = 2 * np.pi / lam, float(d["radius"]), float(d["index"])
    a, b, _, _ = coefficients(n_max_for((k * R).max()), np.full(len(k), n_p), k * R)
    nn = np.arange(1, a.shape[0] + 1)[:, None]
    mie = multipole_cross_sections(lam, R, n_p, 1.0)
    mie["Csca"] = 2 * np.pi / k**2 * ((2 * nn + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2)).sum(0)  # all orders
    return d, out, mie, lam


def peak(lam, y):
    """Wavelength of the largest value, refined with a parabola through the 3 highest points."""
    i = min(max(int(np.argmax(y)), 1), len(y) - 2)
    c = np.polyfit(lam[i - 1:i + 2], y[i - 1:i + 2], 2)
    return -c[1] / (2 * c[0])


def extrapolate(c_coarse, c_fine, h_coarse, h_fine):
    """Richardson extrapolation to zero cell size, for an error that goes as h^2."""
    return (c_fine * h_coarse**2 - c_coarse * h_fine**2) / (h_coarse**2 - h_fine**2)


@unittest.skipUnless(meep_available(), NO_MEEP_MSG)
class TestMeepPipeline(unittest.TestCase):

    def test_incident_phase(self):
        """The fields are scaled so that E_inc = 1 at the origin. Then 0.1 um further along z the
        empty-run field must be exp(+ik 0.1 um): this checks MEEP's exp(-i omega t) convention,
        which our multipoles also use. Measured: 1.6e-3 (20 nm) down to 2.8e-4 (6.7 nm)."""
        for res in RESOLUTIONS:
            d, _, _, lam = load(res)
            with self.subTest(res=res):
                err = np.max(np.abs(d["Ex_z01"] - np.exp(2j * np.pi / lam * 0.1e-6)))
                self.assertLess(err, 3e-3)

    def test_multipoles_equal_meep_flux(self):
        """Our Cp + Cm + CQe + CQm, from the fields inside the sphere, equals the scattered power
        MEEP counts through a box around it. Limit 1.5 %; measured 0.9 %, 0.2 %, 0.5 %."""
        for res in RESOLUTIONS:
            d, out, _, _ = load(res)
            with self.subTest(res=res):
                self.assertLess(np.max(np.abs(out["Csum"] / d["Csca_flux"] - 1)), 0.015)


@unittest.skipUnless(meep_available(), NO_MEEP_MSG)
class TestMeepConvergesToMie(unittest.TestCase):

    def test_resonance_shift_falls_as_cell_size_squared(self):
        """The magnetic dipole peak (largest Cm) moves towards Mie's 748.0 nm as the cells shrink.
        From 10 nm to 6.7 nm cells the shift must fall by about 1.5^2 = 2.25 (limit 1.6-3.0;
        measured 5.8 nm -> 2.8 nm, ratio 2.1), and be below 4 nm at 6.7 nm."""
        _, _, mie, lam = load(150)
        target = peak(lam * 1e9, mie["Cm"])
        shift = {r: peak(lam * 1e9, load(r)[1]["Cm"]) - target for r in (100, 150)}
        self.assertTrue(0 < shift[150] < 4, f"shift {shift[150]:.2f} nm")
        ratio = shift[100] / shift[150]
        self.assertTrue(1.6 < ratio < 3.0, f"ratio {ratio:.2f}")

    def test_electric_channels_at_finest_grid(self):
        """p and Qe vary slowly in this band, so the shift hardly matters for them: with 6.7 nm
        cells they equal Mie within 1.5 % (measured 0.8 % and 0.3 %)."""
        _, out, mie, _ = load(150)
        for ch in ("Cp", "CQe"):
            with self.subTest(channel=ch):
                self.assertLess(np.max(np.abs(out[ch] / mie[ch] - 1)), 0.015)

    def test_extrapolated_spectra_approach_mie(self):
        """Extrapolating the 10 and 6.7 nm results to zero cell size removes most of the error:
        every channel and the flux within 6 % of Mie at every wavelength (measured worst 4.4 %, for
        Cm; it was 17 % at 6.7 nm). This shows the remaining gap is MEEP's grid, not our code."""
        (d1, o1, mie, _), (d2, o2, _, _) = load(100), load(150)
        h1, h2 = 1 / 100, 1 / 150
        pairs = {ch: (o1[ch], o2[ch], mie[ch]) for ch in CHANNELS}
        pairs["flux"] = (d1["Csca_flux"], d2["Csca_flux"], mie["Csca"])
        for name, (coarse, fine, exact) in pairs.items():
            with self.subTest(channel=name):
                err = np.max(np.abs(extrapolate(coarse, fine, h1, h2) / exact - 1))
                self.assertLess(err, 0.06)


# ---------------------------------------------------------------------------------------------
# Hybrid anapole cylinder: Canós Valero et al., Laser Photonics Rev. 15, 2100114 (2021),
# doi:10.1002/lpor.202100114 (arXiv:2009.00322), Fig. 1-2. Height 367 nm, diameter 252 nm,
# constant n = 3.87, air, x-polarised wave along the axis, 650-900 nm (51 wavelengths).
# Fields from tools/meep_cylinder.py with 10 and 6.7 nm cells.
#
# Measured on 2 Dec 2026 (MEEP 17 min and 67 min on one CPU core each):
#   cell    dip (flux)          minima of Cp, Cm, CQe, CQm        peaks either side
#   20 nm   791.3 nm, 0.0023    791.7, 787.1, 793.1, 789.0 nm     718, 820 nm
#   10 nm   785.1 nm, 0.0017    785.1, 782.1, 786.2, 780.6 nm     714, 814 nm
#   6.7 nm  784.4 nm, 0.0018    783.2, 780.7, 785.4, 779.4 nm     712, 813 nm   (um^2)
#   extrapolated to zero cell size: dip 783.8 nm.   Paper: hybrid anapole at 782 nm.
# The four-multipole sum misses up to 25 % of the flux at the narrow 705 nm resonance (0.023 um^2)
# and up to 26 % inside the anapole dip at 785 nm (only 0.0005 um^2, since everything is small
# there), and 2-3 % below 700 nm, the same at both cell sizes: scattering into higher orders
# (octupoles). Above 820 nm it matches to 0.2 %. With spherical_multipoles up to l = 3 the gap
# falls to 0.5 % everywhere: near 705 nm the missing light is a magnetic octupole
# (tests/test_spherical.py).
# Energy inside (meep_cylinder.py, W_inside): ours is the time-averaged energy density over the
# incident one, eps0 |E0|^2 / 2. The paper's Fig. 2b divides by eps0 E0^2 (caption of Fig. 2 in
# arXiv:2009.00322v1), twice as much, so its values are W / 2. With that factor (6.7 nm cells):
#   point                 paper Fig. 2b (read by eye)   ours W / 2
#   peak near 705 nm      ~22                           22.9 at 709 nm
#   minimum               ~3.5-4                        3.84 at 745 nm
#   hybrid anapole 782    ~7.5                          7.74 (7.86 extrapolated to zero cell size)
#   peak near 800 nm      ~18.5                         18.4 at 801 nm
# The paper's text says the energy at the hybrid anapole is "around nine times" the incident one;
# its own Fig. 2b and our run give about 7.5-7.9 on its scale (about 15-16 on ours).
# To make the data (about 70 min, two runs in parallel), with a Python that has MEEP:
#     for R in 100 150; do python tools/meep_cylinder.py \
#         --res $R --out tests/data/meep_cylinder_res$R.npz & done; wait
# ---------------------------------------------------------------------------------------------
CYL_RESOLUTIONS = (100, 150)
PAPER_HA_NM = 782.0
# Fig. 2b of the paper, read by eye: (wavelength window nm, "max" / "min" / a wavelength, value)
PAPER_ENERGY = (("peak", (690.0, 730.0), 22.0), ("min", (730.0, 770.0), 3.75),
                ("at 782 nm", 782.0, 7.5), ("peak", (785.0, 830.0), 18.5))


def cylinder_available():
    return all((DATA_DIR / f"meep_cylinder_res{r}.npz").exists() for r in CYL_RESOLUTIONS)


@functools.lru_cache(maxsize=None)
def load_cylinder(res):
    """Wavelengths (nm, increasing), MEEP's flux and our four channels, all in um^2."""
    with np.load(DATA_DIR / f"meep_cylinder_res{res}.npz") as d:
        d = {k: d[k] for k in d.files}
    out = multipoles(d["x"], d["y"], d["z"], d["f"], None, None, "exact", P=(d["Px"], d["Py"], d["Pz"]))
    lam = C0 / d["f"] * 1e9
    s = np.argsort(lam)
    spectra = {ch: out[ch][s] * 1e12 for ch in CHANNELS + ("Csum",)}
    spectra["flux"] = d["Csca_flux"][s] * 1e12
    return lam[s], spectra


def minimum(lam, y, lo=760.0, hi=805.0):
    """Wavelength of the smallest value between lo and hi nm, from a parabola through log(y)
    at the 3 lowest points (a deep dip is close to a parabola on a log scale)."""
    sel = (lam > lo) & (lam < hi)
    lam, y = lam[sel], np.log(y[sel])
    i = min(max(int(np.argmin(y)), 1), len(y) - 2)
    c = np.polyfit(lam[i - 1:i + 2], y[i - 1:i + 2], 2)
    return -c[1] / (2 * c[0])


@unittest.skipUnless(cylinder_available(), "MEEP cylinder data missing: run tools/meep_cylinder.py (see tests/test_meep.py)")
class TestHybridAnapoleCylinder(unittest.TestCase):

    def test_multipoles_equal_flux_at_long_wavelengths(self):
        """Above 820 nm the cylinder is small enough for p, m, Qe, Qm to carry all the scattering:
        our sum equals MEEP's flux within 0.5 % (measured 0.2 %). Over the whole band the sum may
        only fall short of the flux (higher orders are missing), never exceed it."""
        for res in CYL_RESOLUTIONS:
            lam, s = load_cylinder(res)
            ratio = s["Csum"] / s["flux"]
            with self.subTest(res=res):
                self.assertLess(np.max(np.abs(ratio[lam > 820] - 1)), 0.005)
                self.assertLess(np.max(ratio), 1.005)

    def test_dip_at_the_papers_wavelength(self):
        """The scattering dip is within 5 nm of the paper's 782 nm (measured 784.4 nm with
        6.7 nm cells, 783.8 nm extrapolated), and it is deep: at most 2 % of the scattering
        at the peak on its red side (measured 1.1 %)."""
        lam, s = load_cylinder(150)
        self.assertLess(abs(minimum(lam, s["flux"]) - PAPER_HA_NM), 5.0)
        self.assertLess(s["flux"][(lam > 760) & (lam < 805)].min() / s["flux"][lam > 795].max(), 0.02)

    def test_all_four_multipoles_vanish_together(self):
        """The hybrid anapole: p, m, Qe and Qm each have their minimum near the dip. All four
        minima lie within 8 nm of each other (measured 6.0 nm, 779.4-785.4 nm) and within
        6 nm of the paper's 782 nm."""
        lam, s = load_cylinder(150)
        where = {ch: minimum(lam, s[ch]) for ch in CHANNELS}
        self.assertLess(max(where.values()) - min(where.values()), 8.0, where)
        for ch, w in where.items():
            with self.subTest(channel=ch):
                self.assertLess(abs(w - PAPER_HA_NM), 6.0)

    def test_dip_has_converged_with_cell_size(self):
        """From 10 to 6.7 nm cells the dip moves by less than 2 nm (measured 0.7 nm), so the
        grid error in its position is small next to the 5 nm limit above."""
        (l1, s1), (l2, s2) = load_cylinder(100), load_cylinder(150)
        self.assertLess(abs(minimum(l1, s1["flux"]) - minimum(l2, s2["flux"])), 2.0)

    def test_energy_inside_matches_paper_fig_2b(self):
        """The mean energy inside, on the paper's scale (W / 2: the paper divides by eps0 E0^2,
        twice the incident time-averaged energy density), matches Fig. 2b at both peaks, the
        minimum and the hybrid anapole within 15 % (figure read by eye; measured within 4.1 %)."""
        with np.load(DATA_DIR / "meep_cylinder_res150.npz") as d:
            lam, W = C0 / d["f"] * 1e9, d["W_inside"] / 2
        s = np.argsort(lam)
        lam, W = lam[s], W[s]
        for kind, where, paper in PAPER_ENERGY:
            if kind == "at 782 nm":
                ours = float(np.interp(where, lam, W))
            else:
                sel = (lam > where[0]) & (lam < where[1])
                ours = float(W[sel].max() if kind == "peak" else W[sel].min())
            with self.subTest(point=kind, window=where):
                self.assertLess(abs(ours / paper - 1), 0.15)


if __name__ == "__main__":
    unittest.main()
