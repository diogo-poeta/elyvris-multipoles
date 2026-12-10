"""V1 in PLAN.md: parity with MENP's own demo outputs.

MENP's repository contains Lumerical field exports (a Si sphere, r = 100 nm, and a Si disk,
D = 310 nm, H = 50 nm, both in air, x-polarised, light along z) and the CSV files its MATLAB
demos wrote from them. The reference function must reproduce every CSV column to the CSV's
rounding (5 significant digits): the difference may be at most half a rounding step.

Measured on 1 Dec 2026: the largest difference is 0.4996 of a step (sphere and disk), so the
limit below is 0.5 plus a small margin for floating-point round-off.
"""
import unittest

import numpy as np

from reference.minimal_me import C0
from tests._helpers import CSV_COLUMNS, NO_DEMO_MSG, csv_rounding_error, demo_available, load_csv, load_demo, run

HALF_STEP = 0.505

CASES = [  # (demo field data, method, CSV written by MENP)
    ("sphere", "exact", "demo_sphere/demo_exact.csv"),
    ("sphere", "approx", "demo_sphere/demo_approx.csv"),
    ("disk", "toroidal", "demo_disk/demo_toroidal.csv"),
]


@unittest.skipUnless(demo_available(), NO_DEMO_MSG)
class TestParityWithMENP(unittest.TestCase):

    def check_case(self, name, method, csv, menp_compat):
        d, ref = load_demo(name), load_csv(csv)
        lam_nm = C0 / d["f"].ravel() * 1e9
        self.assertLessEqual(np.max(csv_rounding_error(lam_nm, ref[:, 0])), HALF_STEP, "wavelength column")
        r = run(d, method, menp_compat=menp_compat)
        for i, key in enumerate(CSV_COLUMNS[method]):
            worst = np.max(csv_rounding_error(r[key], ref[:, i + 1]))
            self.assertLessEqual(worst, HALF_STEP, f"{csv}, column {key}: {worst:.3f} rounding steps")

    def test_menp_as_written_matches_demo_csv(self):
        """MENP's formulas (bugs included) give MENP's published numbers."""
        for name, method, csv in CASES:
            with self.subTest(csv=csv):
                self.check_case(name, method, csv, menp_compat=True)

    def test_corrected_matches_demo_csv(self):
        """The corrected code gives the same numbers here. The demos are x-polarised with light
        along z, where the Q^m_xz error term is zero by symmetry, the medium is air and no grid
        point sits at r = 0. So the demos cannot show MENP's errors (see test_invariance.py)."""
        for name, method, csv in CASES:
            with self.subTest(csv=csv):
                self.check_case(name, method, csv, menp_compat=False)

    def test_toroidal_phases(self):
        """demo_toroidal_phase.csv: arg(p_x) and arg(-i k T_x) of the disk (MENP's toroidalME_phase)."""
        ref = load_csv("demo_disk/demo_toroidal_phase.csv")
        r = run(load_demo("disk"), "toroidal", menp_compat=True)
        for col, values in ((1, r["arg_p"][:, 0]), (2, r["arg_mikT"][:, 0])):
            self.assertLessEqual(np.max(csv_rounding_error(values, ref[:, col])), HALF_STEP, f"phase column {col}")


if __name__ == "__main__":
    unittest.main()
