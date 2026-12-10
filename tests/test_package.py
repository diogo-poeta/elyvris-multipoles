"""The elyvris_multipoles package against the reference code, and the package's own features.

reference/minimal_me.py (menp_compat=False) is validated by the other test files: MENP's demos,
Mie theory, published results and MEEP. If the package gives the same numbers on the same
inputs, all those checks apply to the package too. Every moment and cross-section is compared,
relative to its largest value over frequency; the limit is 1e-12 (round-off).
"""
import os
import tempfile
import unittest

import numpy as np

import elyvris_multipoles
from elyvris_multipoles._backend import backend
from reference import minimal_me as ref
from elyvris_multipoles.mie import fields, sphere_quadrature
from tests._helpers import DATA_DIR, NO_DEMO_MSG, demo_available, load_demo, synthetic

N_M = 1.33
LIMIT = 1e-12
GPU = backend() is not np


def worst(a, b):
    """Largest difference over all outputs, relative to each output's largest value."""
    assert a.keys() == b.keys(), (sorted(a), sorted(b))
    return max(float(np.max(np.abs(a[k] - b[k])) / np.max(np.abs(b[k]))) for k in b)


def E_n(d):
    return (d["Ex"], d["Ey"], d["Ez"]), (d["n_x"], d["n_y"], d["n_z"])


class TestSameAsReference(unittest.TestCase):

    def test_synthetic_in_water(self):
        """All three methods, on a grid without (N = 24) and with (N = 25) a point at r = 0."""
        for N in (24, 25):
            s = synthetic(N=N, n_medium=N_M)
            E, n = E_n(s)
            for method in elyvris_multipoles.core.METHODS:
                with self.subTest(N=N, method=method):
                    new = elyvris_multipoles.multipoles(s["x"], s["y"], s["z"], s["f"], E, n, method=method, n_medium=N_M)
                    old = ref.multipoles(s["x"], s["y"], s["z"], s["f"], E, n, method, n_medium=N_M)
                    self.assertLess(worst(new, old), LIMIT)

    @unittest.skipUnless(demo_available(), NO_DEMO_MSG)
    def test_menp_demos(self):
        """MENP's Lumerical sphere (30 x 30 x 30 points, 51 frequencies) and disk (51 x 51 x 22,
        31 frequencies), all methods. Measured on 3 Dec 2026: identical, bit for bit. Since 4 Dec (own
        Bessel recurrences in the package, SciPy in the reference): exact within 2.8e-15, others identical."""
        for name in ("sphere", "disk"):
            d = load_demo(name)
            E, n = E_n(d)
            for method in elyvris_multipoles.core.METHODS:
                with self.subTest(demo=name, method=method):
                    new = elyvris_multipoles.multipoles(d["x"], d["y"], d["z"], d["f"], E, n, method=method)
                    old = ref.multipoles(d["x"], d["y"], d["z"], d["f"], E, n, method)
                    self.assertLess(worst(new, old), LIMIT)

    def test_mie_quadrature_points(self):
        """Gauss quadrature over a sphere (n = 3.5 + 0.05i, r = 100 nm) in water, with Mie's field."""
        lam = np.array([500e-9, 650e-9, 800e-9])
        pts, w = sphere_quadrature(100e-9, n_r=12, n_theta=12, n_phi=16)
        E = fields(pts, lam, 100e-9, 3.5 + 0.05j, N_M, "inside")
        n = np.full((1, 1), 3.5 + 0.05j)
        new = elyvris_multipoles.multipoles_points(pts, w, elyvris_multipoles.C0 / lam, E, (n, n, n), n_medium=N_M)
        old = ref.multipoles_points(pts, w, elyvris_multipoles.C0 / lam, E, (n, n, n), "exact", n_medium=N_M)
        self.assertLess(worst(new, old), LIMIT)

    def test_far_field(self):
        s = synthetic(n_medium=N_M)
        res = elyvris_multipoles.multipoles(s["x"], s["y"], s["z"], s["f"], *E_n(s), n_medium=N_M)
        dirs = np.random.default_rng(1).normal(size=(20, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        new = elyvris_multipoles.far_field(res, s["f"], dirs, n_medium=N_M)
        old = ref.far_field(res, s["f"], dirs, n_medium=N_M)
        self.assertLess(float(np.max(np.abs(new - old)) / np.max(np.abs(old))), LIMIT)

    @unittest.skipUnless((DATA_DIR / "meep_cylinder_res100.npz").exists(), "MEEP cylinder data missing")
    def test_meep_reader(self):
        """read_meep_npz() + multipoles() equals the reference fed with the file's P by hand."""
        path = DATA_DIR / "meep_cylinder_res100.npz"
        new = elyvris_multipoles.multipoles(**elyvris_multipoles.read_meep_npz(path))
        with np.load(path) as d:
            old = ref.multipoles(d["x"], d["y"], d["z"], d["f"], None, None, "exact", P=(d["Px"], d["Py"], d["Pz"]))
        self.assertLess(worst(new, old), LIMIT)


class TestPackageFeatures(unittest.TestCase):

    def setUp(self):
        self.s = synthetic(n_medium=N_M, wavelengths_nm=(450.0, 500.0, 600.0, 650.0, 800.0))
        self.E, self.n = E_n(self.s)

    def run_(self, **kw):
        s = self.s
        kw = {"E": self.E, "n": self.n, "n_medium": N_M, **kw}
        return elyvris_multipoles.multipoles(s["x"], s["y"], s["z"], s["f"], **kw)

    def test_frequency_chunks(self):
        """Doing the frequencies in chunks of 1 or 2 (to save GPU memory) changes nothing."""
        whole = self.run_(freq_chunk=100)
        for chunk in (1, 2):
            with self.subTest(chunk=chunk):
                self.assertLess(worst(self.run_(freq_chunk=chunk), whole), LIMIT)

    def test_index_without_frequency_axis(self):
        """A constant-in-frequency index can be given once, shape (Nx, Ny, Nz, 1)."""
        n1 = tuple(a[..., :1] for a in self.n)
        self.assertLess(worst(self.run_(n=n1, freq_chunk=2), self.run_()), LIMIT)

    def test_origin(self):
        """Moving the grid by a and the expansion origin by a gives the same result."""
        a = np.array([30e-9, -20e-9, 10e-9])
        s = self.s
        moved = elyvris_multipoles.multipoles(s["x"] + a[0], s["y"] + a[1], s["z"] + a[2], s["f"], self.E, self.n,
                                 n_medium=N_M, origin=a)
        self.assertLess(worst(moved, self.run_()), 1e-10)   # the shift itself rounds the grid at 1e-16 m

    @unittest.skipUnless(GPU, "no GPU")
    def test_gpu_equals_cpu(self):
        self.assertLess(worst(self.run_(gpu=True), self.run_(gpu=False)), LIMIT)

    def test_input_checks(self):
        s = self.s
        bad = {
            "E with the wrong shape": dict(E=tuple(e[..., :2] for e in self.E)),
            "index 0 everywhere (MENP E4)": dict(n=tuple(np.zeros_like(c) for c in self.n)),
            "E and P together": dict(P=self.E),
            "unknown method": dict(method="exactt"),
            "n_medium 0": dict(n_medium=0.0),
        }
        for what, kw in bad.items():
            with self.subTest(what), self.assertRaises(ValueError):
                self.run_(**kw)
        with self.assertRaises(ValueError):   # grid not increasing
            elyvris_multipoles.multipoles(s["x"][::-1], s["y"], s["z"], s["f"], self.E, self.n)

    def test_reader_rejects_um(self):
        """A file with the grid in um instead of m is refused with a clear message."""
        g = np.linspace(-0.2, 0.2, 4)                 # um, wrong
        P = np.zeros((4, 4, 4, 2), complex)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.npz")
            np.savez(path, x=g, y=g, z=g, f=np.array([3e14, 4e14]), Px=P, Py=P, Pz=P)
            with self.assertRaisesRegex(ValueError, "metres"):
                elyvris_multipoles.read_meep_npz(path)


if __name__ == "__main__":
    unittest.main()
