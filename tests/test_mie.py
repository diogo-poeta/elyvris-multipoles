"""V2 in PLAN.md: the multipoles of a sphere must equal Mie theory.

For a sphere centred at the origin, Mie theory gives the exact field inside the sphere and
the exact strength of each multipole: the coefficients a_1 (electric dipole), b_1 (magnetic
dipole), a_2 (electric quadrupole) and b_2 (magnetic quadrupole). The exact multipoles of
Alaee et al. (2018), computed from the induced current inside the sphere, must give the same
cross-sections. This is the first test of the physics, including a sphere in water and in silica,
where MENP's free-space formulas do not apply (error E2).

Three levels:
  1. Check the Mie code itself: the plane wave written as a Mie series, and the boundary
     conditions on the sphere's surface.
  2. Multipoles from the Mie internal field with Gauss quadrature (no grid error):
     measured agreement 1e-13 to 2e-13 (1 Dec 2026), limit 1e-10.
  3. Multipoles from the same field sampled on a Cartesian grid with 5 nm cells, like a solver
     export: the sphere's surface becomes a staircase, so the error is the grid's, not the
     formulas'. Measured 3.1 % (air) and 0.69 % (water) for the worst channel and wavelength.

Cases (index n_p constant over wavelength, 400-1000 nm):
  air:    n_p = 4,           radius 90 nm   (MENP paper, Fig. 2: D = 180 nm, n = 4)
  water:  n_p = 3.5 + 0.05i, radius 100 nm  (absorbing, Si-like), n_m = 1.33
  silica: n_p = 3.5 + 0.05i, radius 100 nm, n_m = 1.45
"""
import unittest

import numpy as np

from elyvris_multipoles.mie import amplitudes, fields, multipole_cross_sections, sphere_quadrature
from reference.minimal_me import C0, far_field, multipoles, multipoles_points

WAVELENGTHS = np.array([400, 500, 600, 700, 800, 1000.0]) * 1e-9
CASES = {"air": (4.0, 1.0, 90e-9), "water": (3.5 + 0.05j, 1.33, 100e-9), "silica": (3.5 + 0.05j, 1.45, 100e-9)}
CHANNELS = ("Cp", "Cm", "CQe", "CQm")


def worst_error(result, mie):
    """Largest relative difference from Mie, over the four channels and all wavelengths."""
    return max(float(np.max(np.abs(result[k] - mie[k]) / mie[k])) for k in CHANNELS)


class TestMieCode(unittest.TestCase):
    """Level 1: the Mie code is checked against two facts that fix the solution uniquely."""

    def test_incident_series_is_the_plane_wave(self):
        """sum_n E_n (M_o1n - i N_e1n) with j_n(kr) must equal exp(i k z) x_hat."""
        P = np.random.default_rng(1).uniform(-150e-9, 150e-9, (500, 3))
        for n_m in (1.0, 1.33):
            with self.subTest(n_m=n_m):
                Ex, Ey, Ez = fields(P, WAVELENGTHS, 100e-9, 3.5, n_m, "incident")
                plane = np.exp(1j * (2 * np.pi * n_m / WAVELENGTHS)[None, :] * P[:, 2:3])
                self.assertLess(np.max(np.abs(Ex - plane)), 1e-13)     # measured 2e-15
                self.assertLess(np.max(np.abs(Ey) + np.abs(Ez)), 1e-13)

    def test_boundary_conditions(self):
        """On the surface: tangential E is continuous, and n^2 E_r (normal D) is continuous.
        Points sit at a(1 -+ 1e-12); measured mismatch <= 5e-12 of the field."""
        a = 100e-9
        u = np.random.default_rng(2).normal(size=(300, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        for name, (n_p, n_m, _) in CASES.items():
            with self.subTest(medium=name):
                Ei = np.array(fields(u * a * (1 - 1e-12), WAVELENGTHS, a, n_p, n_m, "inside"))
                Eo = np.array(fields(u * a * (1 + 1e-12), WAVELENGTHS, a, n_p, n_m, "outside"))
                normal = u.T[:, :, None]
                Er_i, Er_o = np.sum(Ei * normal, axis=0), np.sum(Eo * normal, axis=0)
                scale = np.max(np.abs(Eo))
                self.assertLess(np.max(np.abs((Ei - Er_i * normal) - (Eo - Er_o * normal))) / scale, 1e-10)
                self.assertLess(np.max(np.abs(n_p**2 * Er_i - n_m**2 * Er_o)) / (abs(n_p) ** 2 * scale), 1e-10)


class TestMultipolesEqualMie(unittest.TestCase):
    """Level 2: exact multipoles from the Mie internal field, Gauss quadrature over the sphere."""

    @staticmethod
    def quadrature_case(name, **kw):
        n_p, n_m, radius = CASES[name]
        pts, w = sphere_quadrature(radius, n_r=24, n_theta=24, n_phi=32)
        E = fields(pts, WAVELENGTHS, radius, n_p, n_m, "inside")
        n = np.full((len(pts), 1), n_p, dtype=complex)
        result = multipoles_points(pts, w, C0 / WAVELENGTHS, E, (n, n, n), "exact", n_medium=n_m, **kw)
        return result, multipole_cross_sections(WAVELENGTHS, radius, n_p, n_m)

    def test_air_water_silica(self):
        for name in CASES:
            with self.subTest(medium=name):
                result, mie = self.quadrature_case(name)
                self.assertLess(worst_error(result, mie), 1e-10)

    def test_menp_formulas_fail_in_a_medium(self):
        """E2: MENP's free-space formulas (n^2 - 1, k = omega/c, no eps_m) on the same current.
        Only the sphere's interior is integrated here; a real export would add a false
        current in every background cell too (see the grid test)."""
        for name in ("water", "silica"):
            with self.subTest(medium=name):
                result, mie = self.quadrature_case(name, menp_compat=True)
                err = worst_error(result, mie)
                print(f"\n    MENP as written, sphere in {name}: worst channel off by {err:.0%}", end="")
                self.assertGreater(err, 0.1)


class TestFarField(unittest.TestCase):
    """The far field of the multipoles needs their phases, not only their sizes: directional
    scattering (Kerker effects, Fu 2013 in test_published.py) is interference between them.
    Check: the field of p, m, Qe, Qm (minimal_me.far_field, Alaee 2018 eq. 174) must give Mie's
    angular pattern with only the n <= 2 terms. Measured 2e-14 (1 Dec 2026), limit 1e-10.
    Flipping the sign of any one term gives errors of 1.5-10 %, so the phases are tested."""

    def test_angular_pattern(self):
        mu, _ = np.polynomial.legendre.leggauss(40)
        phi = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        TH, PH = np.meshgrid(np.arccos(mu), phi, indexing="ij")
        dirs = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1).reshape(-1, 3)
        for name in ("air", "water"):
            n_p, n_m, a = CASES[name]
            with self.subTest(case=name):
                pts, w = sphere_quadrature(a, n_r=24, n_theta=24, n_phi=32)
                E = fields(pts, WAVELENGTHS, a, n_p, n_m, "inside")
                n = np.full((len(pts), len(WAVELENGTHS)), n_p, dtype=complex)
                out = multipoles_points(pts, w, C0 / WAVELENGTHS, E, (n, n, n), "exact", n_medium=n_m)
                ours = np.sum(np.abs(far_field(out, C0 / WAVELENGTHS, dirs, n_m)) ** 2, axis=-1)
                S1, S2 = amplitudes(mu, WAVELENGTHS, a, n_p, n_m, n_max=2)
                k = 2 * np.pi * n_m / WAVELENGTHS
                mie = ((np.abs(S2[:, None]) ** 2 * np.cos(PH)[..., None] ** 2
                        + np.abs(S1[:, None]) ** 2 * np.sin(PH)[..., None] ** 2) / k**2).reshape(-1, len(k)).T
                err = np.max(np.abs(ours - mie) / mie.max(axis=1, keepdims=True))
                print(f"\n    far field vs Mie (n <= 2), {name}: {err:.1e}", end="")
                self.assertLess(err, 1e-10)


def staircase_sphere(name, h, wavelengths):
    """The Mie field sampled on a Cartesian grid with cell size h, as a solver would export it.
    Cell centres at +-h/2, +-3h/2, ... (no point at r = 0). Inside r <= a: n_p and the internal
    field; outside: n_m and incident + scattered field."""
    n_p, n_m, radius = CASES[name]
    N = int(np.ceil((radius + 2 * h) / h))
    g = (np.arange(-N, N) + 0.5) * h
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    inside = np.linalg.norm(P, axis=1) <= radius
    E = [np.zeros((len(P), len(wavelengths)), complex) for _ in range(3)]
    for region, mask in (("inside", inside), ("outside", ~inside)):
        for c, values in enumerate(fields(P[mask], wavelengths, radius, n_p, n_m, region)):
            E[c][mask] = values
    shape = X.shape + (len(wavelengths),)
    n = np.broadcast_to(np.where(inside, n_p, n_m).astype(complex)[:, None], (len(P), len(wavelengths)))
    return g, [e.reshape(shape) for e in E], n.reshape(shape)


class TestGridSampledMie(unittest.TestCase):
    """Level 3: the realistic case. Measured worst errors with 5 nm cells: 3.1 % (air, at the
    ED dip where C_p is small) and 0.69 % (water). With 2.5 nm cells: 0.8 % and 0.06 %."""

    def test_5nm_grid(self):
        wavelengths = WAVELENGTHS[1:]
        for name, limit in (("air", 0.05), ("water", 0.01)):
            with self.subTest(medium=name):
                n_p, n_m, radius = CASES[name]
                g, E, n = staircase_sphere(name, 5e-9, wavelengths)
                result = multipoles(g, g, g, C0 / wavelengths, E, (n, n, n), "exact", n_medium=n_m)
                err = worst_error(result, multipole_cross_sections(wavelengths, radius, n_p, n_m))
                self.assertLess(err, limit)
                if name == "water":
                    bug = multipoles(g, g, g, C0 / wavelengths, E, (n, n, n), "exact", menp_compat=True)
                    bug_err = worst_error(bug, multipole_cross_sections(wavelengths, radius, n_p, n_m))
                    print(f"\n    5 nm grid in water: corrected {err:.2%}, MENP as written {bug_err:.0%}", end="")
                    self.assertGreater(bug_err, 0.3)


if __name__ == "__main__":
    unittest.main()
