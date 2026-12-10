"""Spherical multipoles of every order (elyvris_multipoles.spherical_multipoles; Grahn et al., New J. Phys. 14,
093033 (2012), doi:10.1088/1367-2630/14/9/093033).

Three independent checks:
  1. Mie: for a sphere, the cross-section of each order l equals Mie's
     C_l = 2 pi / k^2 (2l+1) |a_l|^2 (electric) and |b_l|^2 (magnetic), here up to l = 4.
  2. Cartesian: for l = 1, 2 the spherical cross-sections equal the exact Cartesian Cp, Cm, CQe,
     CQm of multipoles() (Alaee et al. 2018), also on grids with points on the z axis and at r = 0,
     where the angle functions need care.
  3. MEEP: on the Canos Valero cylinder, adding the octupoles (l = 3) closes the gap between the
     multipole sum and MEEP's flux, which is 26 % with l <= 2.

Measured on 3 Dec 2026:
  Mie, n = 4, a = 150 nm, air; n = 3.5 + 0.05i, a = 100 nm, water: every order l <= 4 within 4e-13.
  Cartesian: 1.6e-15 at worst (synthetic N = 24 and 25 in water; MENP disk with the z axis on grid).
  Cylinder (6.7 nm cells), worst gap to MEEP's flux over 650-900 nm:
      l <= 2: 26.3 % (785 nm)   l <= 3: 0.51 % (785 nm)   l <= 4: 0.13 % (657 nm)
  The light missing near 705 nm is a magnetic octupole (C_M3 = 0.022 um^2 at 705 nm).
"""
import unittest

import numpy as np

import elyvris_multipoles
from elyvris_multipoles._backend import backend
from elyvris_multipoles.mie import coefficients, fields, sphere_quadrature
from tests._helpers import DATA_DIR, NO_DEMO_MSG, demo_available, load_demo, synthetic

CYLINDER = DATA_DIR / "meep_cylinder_res150.npz"
PAIRS = (("CE", 0, "Cp"), ("CM", 0, "Cm"), ("CE", 1, "CQe"), ("CM", 1, "CQm"))


def worst_vs_cartesian(kw):
    s = elyvris_multipoles.spherical_multipoles(**kw, l_max=2)
    c = elyvris_multipoles.multipoles(**kw)
    return max(float(np.max(np.abs(s[a][:, i] / c[b] - 1))) for a, i, b in PAIRS)


def grid_kw(d, n_medium=1.0):
    return dict(x=d["x"], y=d["y"], z=d["z"], f=d["f"], E=(d["Ex"], d["Ey"], d["Ez"]),
                n=(d["n_x"], d["n_y"], d["n_z"]), n_medium=n_medium)


class TestMie(unittest.TestCase):

    def test_every_order_equals_mie(self):
        lam = np.array([500e-9, 650e-9, 800e-9])
        for a, n_p, n_m in ((150e-9, 4.0, 1.0), (100e-9, 3.5 + 0.05j, 1.33)):
            pts, w = sphere_quadrature(a, n_r=30, n_theta=30, n_phi=32)
            E = fields(pts, lam, a, n_p, n_m, "inside")
            n = np.full((1, 1), complex(n_p))
            s = elyvris_multipoles.spherical_multipoles_points(pts, w, elyvris_multipoles.C0 / lam, E, (n, n, n), l_max=4, n_medium=n_m)
            k = 2 * np.pi * n_m / lam
            A, B, _, _ = coefficients(4, np.full(len(lam), n_p / n_m), k * a)
            l = np.arange(1, 5)[:, None]
            for name, coef in (("CE", A), ("CM", B)):
                mie = (2 * np.pi / k**2 * (2 * l + 1) * np.abs(coef) ** 2).T
                with self.subTest(radius=a, n_medium=n_m, kind=name):
                    self.assertLess(np.max(np.abs(s[name] / mie - 1)), 1e-11)


class TestSameAsCartesian(unittest.TestCase):

    def test_synthetic_with_and_without_origin_point(self):
        for N in (24, 25):
            with self.subTest(N=N):
                self.assertLess(worst_vs_cartesian(grid_kw(synthetic(N=N, n_medium=1.33), 1.33)), 1e-12)

    @unittest.skipUnless(demo_available(), NO_DEMO_MSG)
    def test_menp_disk_with_z_axis_on_grid(self):
        self.assertLess(worst_vs_cartesian(grid_kw(load_demo("disk"))), 1e-12)


class TestOptions(unittest.TestCase):

    def setUp(self):
        self.kw = grid_kw(synthetic(n_medium=1.33, wavelengths_nm=(450.0, 550.0, 650.0, 800.0)), 1.33)

    def test_frequency_chunks(self):
        a = elyvris_multipoles.spherical_multipoles(**self.kw, freq_chunk=100)
        b = elyvris_multipoles.spherical_multipoles(**self.kw, freq_chunk=1)
        self.assertLess(float(np.max(np.abs(a["Csum"] / b["Csum"] - 1))), 1e-13)

    @unittest.skipUnless(backend() is not np, "no GPU")
    def test_gpu_equals_cpu(self):
        a = elyvris_multipoles.spherical_multipoles(**self.kw, gpu=True)
        b = elyvris_multipoles.spherical_multipoles(**self.kw, gpu=False)
        self.assertLess(float(np.max(np.abs(a["aE"] - b["aE"]))) / float(np.max(np.abs(b["aE"]))), 1e-12)

    def test_bad_l_max(self):
        for bad in (0, 2.5):
            with self.subTest(l_max=bad), self.assertRaises(ValueError):
                elyvris_multipoles.spherical_multipoles(**self.kw, l_max=bad)


@unittest.skipUnless(CYLINDER.exists(), "MEEP cylinder data missing (see tests/test_meep.py)")
class TestCylinderOctupoles(unittest.TestCase):

    def test_octupoles_close_the_gap_to_meep(self):
        """Up to l = 2 the sum misses 26 % of MEEP's flux; with l = 3 the gap is below 1 %
        everywhere (measured 0.51 %), with l = 4 below 0.3 % (measured 0.13 %)."""
        F = elyvris_multipoles.read_meep_npz(CYLINDER)
        with np.load(CYLINDER) as d:
            flux = d["Csca_flux"]
        s = elyvris_multipoles.spherical_multipoles(**F, l_max=4)
        gap = {L: np.max(np.abs((s["CE"][:, :L].sum(1) + s["CM"][:, :L].sum(1)) / flux - 1)) for L in (2, 3, 4)}
        self.assertGreater(gap[2], 0.2)
        self.assertLess(gap[3], 0.01)
        self.assertLess(gap[4], 0.003)


if __name__ == "__main__":
    unittest.main()
