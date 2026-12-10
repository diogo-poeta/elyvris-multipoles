"""The anapole indicator (elyvris_multipoles/indicator.py, PLAN.md §2.4).

Positive cases: Mie spheres with an anapole (where Mie's a1 = 0, the exact p vanishes:
Miroshnichenko et al. 2015), MENP's lossy Si sphere and disk, and the Canos Valero 2021 cylinder.
Negative cases: Mie spheres whose band has no anapole (a small sphere; the magnetic dipole peak).
The first thresholds were set on the three solver cases; since D7 (5 Dec 2026) the depth limit
is calibrated on 627 Mie spheres (tools/calibrate_indicator.py, study/calibration/report.md).

Measured on 3 Dec 2026:
  Mie n = 4, D = 204.03 nm, 450-650 nm  strong at 550.0 nm (the paper's anapole wavelength)
  Mie n = 4, r = 90 nm, 400-1000 nm     strong at 486.5 nm; Mie's a1 = 0 at 485.2 nm (wavelength step 15 nm)
  Mie n = 4, r = 50 nm, 600-1000 nm     nothing found
  Mie n = 4, r = 90 nm, 650-900 nm      nothing found (only the magnetic dipole peak)
  Mie n = 3+0.1i, r = 125 nm, 420-560   weak at 482.5 nm (Mie ED dip 4.9x deep; strong before D7)
  MENP Si sphere                        strong at 548.8 nm (band 543.5-548.8); weak at 412.2 nm
  MENP Si disk                          strong at 634.1 nm (band 628.2-634.6); hybrid with Qe at 639.7 nm
  Canos Valero cylinder (MEEP 6.7 nm)   strong at 783.2 nm; hybrid with m, Qe, Qm (779.4-785.4 nm)
"""
import functools
import unittest

import numpy as np
from scipy.optimize import minimize_scalar

import elyvris_multipoles
from elyvris_multipoles.indicator import THRESHOLDS_BEFORE_D7
from elyvris_multipoles.mie import coefficients, fields, sphere_quadrature
from tests._helpers import DATA_DIR, NO_DEMO_MSG, demo_available, load_demo

CYLINDER = DATA_DIR / "meep_cylinder_res150.npz"


def mie_results(radius, lam_nm, n_p=4.0):
    """Exact and toroidal multipoles of the Mie internal field of a sphere in air (41 wavelengths)."""
    lam = np.linspace(*lam_nm, 41) * 1e-9
    pts, w = sphere_quadrature(radius, n_r=20, n_theta=20, n_phi=16)
    E = fields(pts, lam, radius, n_p, 1.0, "inside")
    n = np.full((1, 1), complex(n_p))
    f = elyvris_multipoles.C0 / lam
    res = {m: elyvris_multipoles.multipoles_points(pts, w, f, E, (n, n, n), method=m) for m in ("exact", "toroidal")}
    return res["exact"], res["toroidal"], f


@functools.lru_cache(maxsize=None)
def mie_case(radius, lam_nm, n_p=4.0, thresholds=None):
    """Indicator on mie_results(); thresholds: None (the default limits) or a sorted tuple of items."""
    return elyvris_multipoles.find_anapoles(*mie_results(radius, lam_nm, n_p),
                                            thresholds=dict(thresholds) if thresholds else None)


def demo_case(name, **kw):
    d = load_demo(name)
    return elyvris_multipoles.anapole_report(d["x"], d["y"], d["z"], d["f"], (d["Ex"], d["Ey"], d["Ez"]),
                                (d["n_x"], d["n_y"], d["n_z"]), **kw)


def strongest(found):
    rank = {"strong": 3, "probable": 2, "weak": 1}
    return max(found, key=lambda a: rank[a.level])


class TestMieSpheres(unittest.TestCase):

    def test_published_anapole(self):
        """n = 4, D = 204.03 nm (Miroshnichenko 2015, Fig. 2: anapole at 550 nm): one strong
        anapole within 1 nm of 550 nm."""
        found = mie_case(102.015e-9, (450, 650))
        self.assertEqual([a.level for a in found], ["strong"])
        self.assertLess(abs(found[0].wavelength_nm - 550.0), 1.0)

    def test_dip_at_mie_a1_zero(self):
        """n = 4, r = 90 nm over 400-1000 nm: the strong anapole sits where Mie's a1 = 0 (the
        exact p vanishes there), within 2 nm (measured 1.3 nm, with a 15 nm wavelength step)."""
        a = strongest(mie_case(90e-9, (400, 1000)))
        absa1 = lambda l: abs(coefficients(1, np.array([4.0]), np.array([2 * np.pi * 90 / l]))[0][0, 0])  # noqa: E731
        root = minimize_scalar(absa1, bounds=(450, 520), method="bounded").x
        self.assertEqual(a.level, "strong")
        self.assertLess(abs(a.wavelength_nm - root), 2.0)

    def test_no_anapole_small_sphere(self):
        """A small sphere (r = 50 nm, 600-1000 nm) has no ED dip: nothing is reported."""
        self.assertEqual(mie_case(50e-9, (600, 1000)), [])

    def test_no_anapole_at_magnetic_dipole_peak(self):
        """r = 90 nm over 650-900 nm holds only the magnetic dipole peak: nothing is reported."""
        self.assertEqual(mie_case(90e-9, (650, 900)), [])

    def test_shallow_lossy_dip_is_weak(self):
        """n = 3 + 0.1i, r = 125 nm, 420-560 nm: absorption keeps Mie's a1 from reaching 0, so the
        ED scattering dip at 482.5 nm is only 4.9x deep, not an anapole by the D7 truth (10x).
        The limits before D7 (depth 3x) called it strong; the calibrated limits call it weak."""
        old = tuple(sorted(THRESHOLDS_BEFORE_D7.items()))
        self.assertEqual([a.level for a in mie_case(125e-9, (420, 560), 3.0 + 0.1j, old)], ["strong"])
        found = mie_case(125e-9, (420, 560), 3.0 + 0.1j)
        self.assertEqual([a.level for a in found], ["weak"])
        self.assertLess(abs(found[0].wavelength_nm - 482.5), 1.0)


@unittest.skipUnless(demo_available(), NO_DEMO_MSG)
class TestMenpDemos(unittest.TestCase):

    def test_sphere(self):
        """MENP's Si sphere (lossy): a strong anapole near 550 nm; the band covers the Cp dip
        (548.8 nm) and the C_D dip and ratio minimum (543.5 nm)."""
        a = strongest(demo_case("sphere"))
        self.assertEqual(a.level, "strong")
        self.assertLess(abs(a.wavelength_nm - 549.0), 3.0)
        self.assertTrue(a.band_nm[0] <= 544.0 and a.band_nm[1] >= 548.0, a.band_nm)

    def test_disk(self):
        """MENP's Si disk (Miroshnichenko 2015, Fig. 3): strong at 634 nm, band 628-635 nm.
        Lossy silicon never cancels fully: ratio 0.29, phase 0.33 rad. A Qe dip lies 6 nm away."""
        a = strongest(demo_case("disk"))
        self.assertEqual(a.level, "strong")
        self.assertLess(abs(a.wavelength_nm - 634.1), 2.0)
        self.assertIn("CQe", a.hybrid)

    def test_stricter_thresholds_lower_the_level(self):
        """With a stricter ratio limit (0.2 instead of 0.5) the disk is only probable: the level
        follows the stated rules, and the thresholds can be changed by the user."""
        a = strongest(demo_case("disk", thresholds={"ratio": 0.2}))
        self.assertEqual(a.level, "probable")
        self.assertFalse(a.signs["B1"])


@unittest.skipUnless(CYLINDER.exists(), "MEEP cylinder data missing (see tests/test_meep.py)")
class TestHybridCylinder(unittest.TestCase):

    def test_hybrid_anapole(self):
        """Canos Valero 2021: strong ED anapole near 782 nm, with m, Qe and Qm also dipping
        (a hybrid anapole). The energy spectrum is reported but does not change the level
        (it peaks at 709 nm, not at the anapole)."""
        fields_ = elyvris_multipoles.read_meep_npz(CYLINDER)
        with np.load(CYLINDER) as d:
            W = d["W_inside"]
        with_e = strongest(elyvris_multipoles.anapole_report(**fields_, energy=W))
        without = strongest(elyvris_multipoles.anapole_report(**fields_))
        self.assertEqual(with_e.level, "strong")
        self.assertLess(abs(with_e.wavelength_nm - 782.0), 5.0)
        self.assertEqual(set(with_e.hybrid), {"Cm", "CQe", "CQm"})
        self.assertEqual(without.level, with_e.level)
        self.assertGreater(abs(with_e.energy_peak_nm - with_e.wavelength_nm), 50.0)


class TestInputs(unittest.TestCase):

    def test_too_few_wavelengths(self):
        r = {"Cp": np.ones(3), "p": np.ones((3, 3)), "D": np.ones((3, 3)), "CD": np.ones(3)}
        with self.assertRaises(ValueError):
            elyvris_multipoles.find_anapoles(r, r, np.array([3e14, 4e14, 5e14]))

    def test_summary_text(self):
        """The summary says what is claimed (the cancellation), with each sign's value."""
        text = mie_case(102.015e-9, (450, 650))[0].summary()
        self.assertIn(elyvris_multipoles.indicator.WORDING, text)
        for sign in ("A ", "B1", "B2", "D "):
            self.assertIn(sign, text)


if __name__ == "__main__":
    unittest.main()
