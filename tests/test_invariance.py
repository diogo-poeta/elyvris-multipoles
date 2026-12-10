"""V3 in PLAN.md: tests that need no reference values, only physics that must hold.

Each test checks the corrected code, and also checks that MENP as written (menp_compat=True)
shows the error. The second part documents MENP's errors E1-E3 (MENP-REVIEW.md) and makes
sure the compatibility mode stays faithful to MENP.

Measured on 1 Dec 2026 (GPU, float64) for the corrected code:
  rotation, demo data:       <= 4e-14 relative change
  rotation, synthetic data:  <= 4e-15
  GPU vs CPU:                ~ 1e-15
Limits are set at 1e-12: far above round-off, far below any physical error.
"""
import unittest

import numpy as np

from reference.minimal_me import backend, sbj
from tests._helpers import NO_DEMO_MSG, demo_available, load_demo, max_rel_change, rotate, run, synthetic

ROUND_OFF = 1e-12
METHODS = ("exact", "approx", "toroidal")


class TestRotation(unittest.TestCase):
    """Cross-sections are sums of |components|^2, so they do not change when the whole
    problem (field and particle) is rotated. A correct code gives the same numbers to round-off.
    Rotating x-polarised data by 90 degrees about z gives the y-polarised problem: this is
    where MENP's Q^m_xz typo (E1) shows."""

    def test_synthetic_all_axes(self):
        s = synthetic()
        for method in METHODS:
            base = run(s, method)
            bug_base = run(s, method, menp_compat=True)
            for axis in "xyz":
                with self.subTest(method=method, axis=axis):
                    r = rotate(s, axis)
                    self.assertLess(max_rel_change(run(r, method), base), ROUND_OFF)
                    # MENP as written changes by more than 10 % for this field without symmetry
                    self.assertGreater(max_rel_change(run(r, method, menp_compat=True), bug_base), 0.1)

    @unittest.skipUnless(demo_available(), NO_DEMO_MSG)
    def test_demo_sphere_and_disk(self):
        cases = [("sphere", "exact", "xyz"), ("sphere", "approx", "z"), ("disk", "toroidal", "z")]
        for name, method, axes in cases:
            d = load_demo(name)
            base = run(d, method)
            for axis in axes:
                with self.subTest(demo=name, method=method, axis=axis):
                    self.assertLess(max_rel_change(run(rotate(d, axis), method), base), ROUND_OFF)

    @unittest.skipUnless(demo_available(), NO_DEMO_MSG)
    def test_demo_menp_error_for_y_polarisation(self):
        """Size of MENP's error E1 on its own demo data, light turned to y-polarisation.
        Measured 1 Dec 2026: total C_sca off by up to 16 % (sphere, exact) and 116 % (disk,
        toroidal; largest relative error near the scattering dip)."""
        for name, method in (("sphere", "exact"), ("disk", "toroidal")):
            with self.subTest(demo=name):
                d = load_demo(name)
                x_pol = run(d, method, menp_compat=True)
                y_pol = run(rotate(d, "z"), method, menp_compat=True)
                err = np.max(np.abs(y_pol["Csum"] - x_pol["Csum"]) / x_pol["Csum"])
                print(f"\n    MENP as written, {name}, y-pol: total C_sca off by up to {err:.0%}", end="")
                self.assertGreater(err, 0.1)


class TestEmptyBox(unittest.TestCase):
    """E2: a box filled with the surrounding medium and no particle has no induced current,
    so every multipole must be exactly 0. MENP uses n^2 - 1 instead of n^2 - n_m^2, so in water
    every cell carries a false current."""

    def test_empty_water_box(self):
        n_m = 1.33
        box = synthetic(n_medium=n_m, eps_particle=n_m**2)   # eps = n_m^2 everywhere
        for method in METHODS:
            with self.subTest(method=method):
                r = run(box, method, n_medium=n_m)
                for key in ("p", "m", "Qe", "Qm", "Csum"):
                    self.assertEqual(np.max(np.abs(r[key])), 0.0, key)
                self.assertGreater(np.max(run(box, method, menp_compat=True)["Csum"]), 0.0)


class TestOrigin(unittest.TestCase):
    """E3: a grid point at r = 0 (odd, symmetric grid) makes MENP's exact multipoles NaN.
    The corrected code must give finite values that agree with an even grid (no point at 0)."""

    def test_odd_grid_through_origin(self):
        odd, even = synthetic(N=25), synthetic(N=24)
        self.assertEqual(np.min(np.abs(odd["x"])), 0.0)       # the grid really contains 0
        r_odd = run(odd, "exact")
        for key, v in r_odd.items():
            self.assertTrue(np.all(np.isfinite(v)), key)
        # Two different grids: they differ only by the trapezoidal-rule error.
        # Measured 7e-6 (N = 24 vs 25); limit 5e-5.
        self.assertLess(max_rel_change(r_odd, run(even, "exact")), 5e-5)
        self.assertTrue(np.all(np.isnan(run(odd, "exact", menp_compat=True)["Csum"])))

    def test_bessel_series_matches_formula(self):
        """sbj(n, x) = j_n(x)/x^n: the series used near 0 equals MENP's formula where both work,
        and gives 1/(2n+1)!! at x = 0."""
        x = np.linspace(0.02, 0.3, 200)
        for n, at_zero in zip(range(4), (1.0, 1 / 3, 1 / 15, 1 / 105)):
            with self.subTest(n=n):
                series, formula = sbj(n, x, series=True), sbj(n, x, series=False)
                self.assertLess(np.max(np.abs(series - formula) / np.abs(formula)), ROUND_OFF)
                self.assertAlmostEqual(sbj(n, np.array([0.0]))[0], at_zero, places=15)


@unittest.skipUnless(backend() is not np, "no CUDA GPU / CuPy")
class TestGpuCpu(unittest.TestCase):
    def test_gpu_equals_cpu(self):
        s = synthetic()
        for method in METHODS:
            with self.subTest(method=method):
                self.assertLess(max_rel_change(run(s, method, gpu=True), run(s, method, gpu=False)), ROUND_OFF)


if __name__ == "__main__":
    unittest.main()
