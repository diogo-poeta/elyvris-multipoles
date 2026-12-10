"""elyvris_multipoles's field readers.

Lumerical: MENP's script EField2MAT.lsf saves Ex, Ey, Ez, n_x, n_y, n_z, x, y, z, f with
Lumerical's matlabsave, as a MATLAB v5 file or, for large files, v7.3 (HDF5).
  - v7.3: MENP's own demo files (third_party/MENP/demo_*/ENxyzf.mat). Needs h5py; without it
    these tests are skipped.
  - v5: written here with SciPy from synthetic fields, laid out as Lumerical does (x, y, z, f as
    columns), so these tests always run.

MEEP .h5: the file of MEEP's sim.output_dft(dft, name), one array per component and frequency
(ex_0.r, ex_0.i, ...), in MEEP units (lengths in a, frequency in c/a, eps0 = 1).
  - synthetic files laid out the same way, in water, with an arbitrary complex source amplitude;
  - a real MEEP file, tests/data/meep_sphere_res30.h5, made with
        python tools/meep_sphere.py --res 30 --out tests/data/meep_sphere_res30_h5.npz --h5 tests/data/meep_sphere_res30.h5
    (6 s, with a Python that has MEEP). From the same run, read_meep_h5 must give what read_meep_npz gives.
"""
import importlib.util
import os
import tempfile
import unittest

import numpy as np
from scipy.io import savemat

import elyvris_multipoles
from elyvris_multipoles import C0
from reference import minimal_me as ref
from tests._helpers import DATA_DIR, MENP_DIR, synthetic

HAVE_H5PY = importlib.util.find_spec("h5py") is not None
MEEP_H5 = DATA_DIR / "meep_sphere_res30.h5"
MEEP_H5_NPZ = DATA_DIR / "meep_sphere_res30_h5.npz"
DEMO_MATS = {name: MENP_DIR / f"demo_{name}" / "ENxyzf.mat" for name in ("sphere", "disk")}


def as_lumerical(d, nf=None):
    """A dict laid out like EField2MAT.lsf's output: grid and frequency as column vectors."""
    sl = slice(None) if nf is None else slice(0, nf)
    out = {k: np.asarray(d[k])[..., sl] for k in ("Ex", "Ey", "Ez", "n_x", "n_y", "n_z")}
    out.update({k: np.asarray(d[k]).reshape(-1, 1) for k in ("x", "y", "z")})
    out["f"] = np.asarray(d["f"]).ravel()[sl].reshape(-1, 1)
    return out


class TestLumericalV5(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = synthetic(n_medium=1.33)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, data):
        path = os.path.join(self.tmp.name, "ENxyzf.mat")
        savemat(path, data)
        return path

    def test_round_trip(self):
        """The arrays come back unchanged, and the multipoles equal the reference on the
        original arrays (water, n_medium given to the reader)."""
        s = self.s
        got = elyvris_multipoles.read_lumerical_mat(self.save(as_lumerical(s)), n_medium=1.33)
        for k in ("x", "y", "z", "f"):
            np.testing.assert_array_equal(got[k], np.ravel(s[k]))
        for a, k in zip(got["E"] + got["n"], ("Ex", "Ey", "Ez", "n_x", "n_y", "n_z")):
            np.testing.assert_array_equal(a, s[k])
        new = elyvris_multipoles.multipoles(**got)
        old = ref.multipoles(s["x"], s["y"], s["z"], s["f"], (s["Ex"], s["Ey"], s["Ez"]),
                             (s["n_x"], s["n_y"], s["n_z"]), "exact", n_medium=1.33)
        for k in ("Cp", "Cm", "CQe", "CQm"):
            np.testing.assert_allclose(new[k], old[k], rtol=1e-12)

    def test_single_frequency(self):
        """With one frequency MATLAB stores 3D arrays (Nx, Ny, Nz): the reader adds the axis back."""
        data = as_lumerical(self.s, nf=1)
        data.update({k: v[..., 0] for k, v in data.items() if k[0] in "En"})
        got = elyvris_multipoles.read_lumerical_mat(self.save(data))
        self.assertEqual(got["E"][0].shape, self.s["Ex"].shape[:3] + (1,))
        self.assertEqual(elyvris_multipoles.multipoles(**got)["Cp"].shape, (1,))

    def test_index_zero_is_refused(self):
        """E4: without index data the script saves n_x = n_y = n_z = 0 (a scalar)."""
        data = as_lumerical(self.s)
        data.update(n_x=0.0, n_y=0.0, n_z=0.0)
        with self.assertRaisesRegex(ValueError, "E4"):
            elyvris_multipoles.read_lumerical_mat(self.save(data))

    def test_wrong_units_are_refused(self):
        """A grid in um (a common slip when exporting by hand) is refused."""
        data = as_lumerical(self.s)
        data.update({k: data[k] * 1e6 for k in ("x", "y", "z")})
        with self.assertRaisesRegex(ValueError, "metres"):
            elyvris_multipoles.read_lumerical_mat(self.save(data))

    def test_missing_variable(self):
        data = as_lumerical(self.s)
        del data["Ez"]
        with self.assertRaisesRegex(ValueError, "missing"):
            elyvris_multipoles.read_lumerical_mat(self.save(data))


@unittest.skipUnless(all(p.exists() for p in DEMO_MATS.values()), "MENP demo .mat files missing (tools/get_menp_demo.sh)")
class TestLumericalV73(unittest.TestCase):

    @unittest.skipUnless(HAVE_H5PY, "h5py not installed (optional extra: elyvris-multipoles[h5])")
    def test_menp_demo_files(self):
        """MENP's sphere and disk exports read directly give the same arrays as the .npz copies
        made by tools/mat_to_npz.py, which the parity tests check against MENP's CSV results."""
        for name, path in DEMO_MATS.items():
            npz = DATA_DIR / f"{name}.npz"
            if not npz.exists():
                self.skipTest(f"{npz} missing")
            got = elyvris_multipoles.read_lumerical_mat(path)
            with np.load(npz) as d:
                with self.subTest(demo=name):
                    for k in ("x", "y", "z", "f"):
                        np.testing.assert_array_equal(got[k], d[k].ravel())
                    for a, k in zip(got["E"] + got["n"], ("Ex", "Ey", "Ez", "n_x", "n_y", "n_z")):
                        np.testing.assert_array_equal(a, d[k])

    @unittest.skipIf(HAVE_H5PY, "h5py is installed")
    def test_clear_message_without_h5py(self):
        with self.assertRaisesRegex(ImportError, "h5py"):
            elyvris_multipoles.read_lumerical_mat(DEMO_MATS["sphere"])


@unittest.skipUnless(HAVE_H5PY, "h5py not installed")
class TestMeepH5(unittest.TestCase):
    """Synthetic files laid out as MEEP's sim.output_dft() writes them."""

    A = 1e-6                                  # MEEP length unit: 1 um

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = synthetic(n_medium=1.33)
        nf = len(self.s["f"])
        self.E0 = 0.37 * np.exp(1j * np.arange(1, nf + 1))   # an arbitrary source spectrum

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, extras=True, d_fields=True):
        """MEEP units: x / a, freq = f a / c, eps0 = 1 so D = n^2 E; fields carry the source E0."""
        import h5py
        s, path = self.s, os.path.join(self.tmp.name, "fields.h5")
        with h5py.File(path, "w") as fh:
            for c in "xyz":
                E = s["E" + c] * self.E0
                arrays = {"e": E, "d": s["n_" + c] ** 2 * E} if d_fields else {"e": E}
                for kind, F in arrays.items():
                    for i in range(F.shape[-1]):
                        fh[f"{kind}{c}_{i}.r"] = F[..., i].real
                        fh[f"{kind}{c}_{i}.i"] = F[..., i].imag
            if extras:
                fh.update(x=s["x"] / self.A, y=s["y"] / self.A, z=s["z"] / self.A,
                          freq=s["f"] * self.A / C0, E0=self.E0)
        return path

    def extras(self):
        s = self.s
        return dict(x=s["x"] / self.A, y=s["y"] / self.A, z=s["z"] / self.A, freq=s["f"] * self.A / C0, E0=self.E0)

    def test_round_trip_in_water(self):
        """SI units come back, P = D - n_m^2 E = (n^2 - n_m^2) E / E0, and the multipoles equal the
        reference on the original arrays."""
        s = self.s
        got = elyvris_multipoles.read_meep_h5(self.save(), a=self.A, n_medium=1.33)
        for k in ("x", "y", "z", "f"):
            np.testing.assert_allclose(got[k], np.ravel(s[k]), rtol=1e-15)
        for P, c in zip(got["P"], "xyz"):
            np.testing.assert_allclose(P, (s["n_" + c] ** 2 - 1.33**2) * s["E" + c], rtol=1e-12, atol=1e-12)
        new = elyvris_multipoles.multipoles(**got)
        old = ref.multipoles(s["x"], s["y"], s["z"], s["f"], (s["Ex"], s["Ey"], s["Ez"]),
                             (s["n_x"], s["n_y"], s["n_z"]), "exact", n_medium=1.33)
        for k in ("Cp", "Cm", "CQe", "CQm"):
            np.testing.assert_allclose(new[k], old[k], rtol=1e-12)

    def test_grid_frequencies_and_E0_as_arguments(self):
        """MEEP's own file has no grid, frequencies or E0: they can be given as arguments."""
        path = self.save(extras=False)
        with self.assertRaisesRegex(ValueError, "get_array_metadata"):
            elyvris_multipoles.read_meep_h5(path)
        got = elyvris_multipoles.read_meep_h5(path, a=self.A, n_medium=1.33, **self.extras())
        ref_got = elyvris_multipoles.read_meep_h5(self.save(), a=self.A, n_medium=1.33)
        for a, b in zip(got["P"], ref_got["P"]):
            np.testing.assert_array_equal(a, b)

    def test_without_D_is_refused(self):
        with self.assertRaisesRegex(ValueError, "mp.Dx"):
            elyvris_multipoles.read_meep_h5(self.save(d_fields=False))

    def test_wrong_length_unit_is_refused(self):
        """Lengths in um read with a = 1 (metres) give a 0.4 m particle: refused."""
        with self.assertRaisesRegex(ValueError, "metres"):
            elyvris_multipoles.read_meep_h5(self.save(), a=1.0)


@unittest.skipUnless(HAVE_H5PY and MEEP_H5.exists() and MEEP_H5_NPZ.exists(),
                     "MEEP .h5 test file missing (see the top of this file) or no h5py")
class TestMeepH5RealFile(unittest.TestCase):

    def test_same_as_npz_of_the_same_run(self):
        """A file written by MEEP itself (with MEEP's x/y mirror symmetries on) gives the same grid,
        frequencies, P and cross-sections as the .npz route, whose results test_meep.py checks
        against Mie."""
        h5 = elyvris_multipoles.read_meep_h5(MEEP_H5)
        npz = elyvris_multipoles.read_meep_npz(MEEP_H5_NPZ)
        for k in ("x", "y", "z", "f"):
            np.testing.assert_allclose(h5[k], npz[k], rtol=1e-15)
        for a, b in zip(h5["P"], npz["P"]):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * np.max(np.abs(b)))
        ch, cn = elyvris_multipoles.multipoles(**h5), elyvris_multipoles.multipoles(**npz)
        for k in ("Cp", "Cm", "CQe", "CQm"):
            np.testing.assert_allclose(ch[k], cn[k], rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
