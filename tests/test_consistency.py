"""Consistency checks between MENP's three methods, and input handling.

Measured on 1 Dec 2026 (synthetic fields, water, n_m = 1.33):
  approx p vs toroidal D:  2e-16 relative
  exact -> approx as the particle shrinks by 5x: Cp and CQe errors fall by 626x (expected 5^4),
  Cm and CQm errors fall by 25x (expected 5^2).
"""
import unittest

import numpy as np

from reference.minimal_me import multipoles
from tests._helpers import max_rel_change, run, synthetic

N_M = 1.33  # water: tests the medium terms (k = n_m omega / c, D = p + i k n_m T)


class TestMethodsAgree(unittest.TestCase):

    def test_approx_dipole_equals_toroidal_D(self):
        """The long-wavelength p (approxME) contains the k^2/10 term. In a medium this term is
        exactly i k n_m T, so it must equal D = p + i k n_m T from the toroidal method.
        With MENP's p + ikT (no n_m) the two would differ by the factor n_m on T."""
        s = synthetic(n_medium=N_M)
        a, t = run(s, "approx", n_medium=N_M), run(s, "toroidal", n_medium=N_M)
        self.assertLess(np.max(np.abs(a["p"] - t["D"]) / np.abs(t["D"])), 1e-12)

    def test_exact_tends_to_approx_for_small_particles(self):
        """The exact multipoles reduce to the long-wavelength ones as k*size -> 0.
        The leftover error must shrink with the right power of the size:
          p and Qe: the long-wavelength forms keep the k^2 terms, so the error goes as (ka)^4;
          m and Qm: the long-wavelength forms have no k^2 term,  so the error goes as (ka)^2.
        Shrinking the particle (and box) by 5x must divide the errors by 5^4 = 625 and 5^2 = 25."""
        def errors(scale):
            s = synthetic(half=200e-9 * scale, sigma=40e-9 * scale, n_medium=N_M)
            ex, ap = run(s, "exact", n_medium=N_M), run(s, "approx", n_medium=N_M)
            return {k: np.max(np.abs(ex[k] - ap[k]) / np.abs(ap[k])) for k in ("Cp", "Cm", "CQe", "CQm")}

        big, small = errors(0.1), errors(0.02)
        for key, expected in (("Cp", 625), ("CQe", 625), ("Cm", 25), ("CQm", 25)):
            with self.subTest(key=key):
                ratio = big[key] / small[key]
                self.assertTrue(0.8 * expected < ratio < 1.2 * expected, f"{key}: ratio {ratio:.1f}")


class TestInputs(unittest.TestCase):

    def test_frequency_row_or_column(self):
        """E5: f given as a row (1, Nf) or column (Nf, 1) must give the same result as a 1D f.
        In MATLAB, a row f silently gives Nf x Nf matrices."""
        s = synthetic()
        ref = run(s, "toroidal")
        for shape in ((-1, 1), (1, -1)):
            with self.subTest(shape=shape):
                self.assertEqual(max_rel_change(run(dict(s, f=s["f"].reshape(shape)), "toroidal"), ref), 0.0)

    def test_polarisation_input(self):
        """Giving P = (n^2 - n_m^2) E directly (as a solver's D - eps0 n_m^2 E) must give the
        same multipoles as giving E and n."""
        s = synthetic(n_medium=N_M)
        P = tuple((s[c] ** 2 - N_M**2) * s[e] for c, e in (("n_x", "Ex"), ("n_y", "Ey"), ("n_z", "Ez")))
        for method in ("exact", "toroidal"):
            with self.subTest(method=method):
                ref = run(s, method, n_medium=N_M)
                viaP = multipoles(s["x"], s["y"], s["z"], s["f"], None, None, method, n_medium=N_M, P=P)
                self.assertLess(max_rel_change(viaP, ref), 1e-13)


if __name__ == "__main__":
    unittest.main()
