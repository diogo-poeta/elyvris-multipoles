"""Shared tools for the tests: data files, rotation of field data, synthetic fields."""
import functools
import pathlib

import numpy as np

from reference.minimal_me import C0, multipoles

ROOT = pathlib.Path(__file__).resolve().parents[1]
MENP_DIR = ROOT / "third_party" / "MENP"
DATA_DIR = ROOT / "tests" / "data"

# Columns of MENP's demo CSV files (written by demo_exact.m, demo_approx.m, demo_toroidal.m)
CSV_COLUMNS = {
    "exact": ["Cp", "Cm", "CQe", "CQm", "Csum"],
    "approx": ["Cp", "Cm", "CQe", "CQm", "Csum"],
    "toroidal": ["Cp", "CT", "Cm", "CQe", "CQm", "Csum"],
}
CROSS_SECTIONS = ["Cp", "Cm", "CQe", "CQm", "Csum"]


def demo_available():
    return all((DATA_DIR / f"{d}.npz").exists() for d in ("sphere", "disk")) and MENP_DIR.exists()


NO_DEMO_MSG = "MENP demo data missing: run  bash tools/get_menp_demo.sh  (see tests/README.md)"


@functools.lru_cache(maxsize=None)
def load_demo(name):
    """MENP demo fields as a dict: x, y, z (m), f (Hz), Ex, Ey, Ez, n_x, n_y, n_z."""
    with np.load(DATA_DIR / f"{name}.npz") as d:
        return {k: d[k] for k in d.files}


def load_csv(path):
    return np.loadtxt(MENP_DIR / path, delimiter=",")


def run(d, method, **kw):
    """multipoles() on a data dict."""
    return multipoles(d["x"], d["y"], d["z"], d["f"],
                      (d["Ex"], d["Ey"], d["Ez"]), (d["n_x"], d["n_y"], d["n_z"]), method=method, **kw)


def csv_rounding_error(ours, ref, digits=5):
    """|ours - ref| in units of the CSV's rounding step.

    MATLAB's csvwrite keeps 5 significant digits, so a correct value differs from the
    printed one by at most half a step in the 5th digit: the returned ratio must be <= 0.5."""
    step = 10.0 ** (np.floor(np.log10(np.abs(ref))) - (digits - 1))
    return np.abs(ours - ref) / step


def rotate(d, axis):
    """Rotate the field and index data by +90 degrees about `axis` ("x", "y" or "z").

    The two other axes must have equal grids, symmetric about 0. For a vector field the new
    field is A'(r) = R A(R^-1 r): the values move on the grid and the components turn too.
    The index components (n_x, n_y, n_z) are swapped without a sign."""
    a, b = {"z": (0, 1), "x": (1, 2), "y": (2, 0)}[axis]
    ga, gb = d["xyz"[a]].ravel(), d["xyz"[b]].ravel()
    assert np.allclose(ga, gb) and np.allclose(ga, -ga[::-1]), "grid not symmetric or not equal"

    def turn(A):  # A'[.., i_a, .., i_b] = A[.., i_b, .., N-1-i_a]
        return np.swapaxes(np.flip(A, axis=b), a, b)

    E = [turn(d[k]) for k in ("Ex", "Ey", "Ez")]
    N = [turn(d[k]) for k in ("n_x", "n_y", "n_z")]
    newE, newN = list(E), list(N)
    newE[b], newE[a] = E[a], -E[b]          # unit vectors: e_a -> e_b, e_b -> -e_a
    newN[b], newN[a] = N[a], N[b]
    out = dict(d)
    out["Ex"], out["Ey"], out["Ez"] = newE
    out["n_x"], out["n_y"], out["n_z"] = newN
    return out


def max_rel_change(new, old, keys=CROSS_SECTIONS):
    """Largest relative change of the cross-sections, over all keys and frequencies."""
    return max(float(np.max(np.abs(new[k] - old[k]) / np.abs(old[k]))) for k in keys)


def synthetic(N=24, half=200e-9, sigma=40e-9, wavelengths_nm=(500.0, 650.0, 800.0),
              n_medium=1.0, eps_particle=12.0, seed=0):
    """A small, smooth test case that needs no solver (it is NOT a solution of Maxwell's equations).

    - Grid: N points from -half to +half on each axis. Even N has no point at r = 0;
      odd N has one.
    - "Particle": eps(r) = n_m^2 + (eps_particle - n_m^2) exp(-r^2 / (2 sigma^2)), a smooth bump,
      so the induced current goes smoothly to 0 at the box edge and the trapezoidal rule is
      very accurate.
    - Field: a random complex polynomial of degree 2 in x, y, z for each component and frequency
      (fixed seed). It has no symmetry, so every multipole component is non-zero.
    """
    g = np.linspace(-half, half, N)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    f = C0 / (np.asarray(wavelengths_nm) * 1e-9)
    env = np.exp(-(X**2 + Y**2 + Z**2) / (2 * sigma**2))
    n = np.sqrt(n_medium**2 + (eps_particle - n_medium**2) * env + 0j)
    n4 = np.repeat(n[..., None], len(f), axis=3)
    u, v, w = X / half, Y / half, Z / half
    monomials = [np.ones_like(u), u, v, w, u * v, u * w, v * w, u * u, v * v, w * w]
    rng = np.random.default_rng(seed)
    d = {"x": g, "y": g.copy(), "z": g.copy(), "f": f}
    for comp in ("Ex", "Ey", "Ez"):
        c = rng.normal(size=(len(monomials), len(f))) + 1j * rng.normal(size=(len(monomials), len(f)))
        d[comp] = np.einsum("jxyz,jf->xyzf", np.array(monomials), c)
    d["n_x"], d["n_y"], d["n_z"] = n4, n4.copy(), n4.copy()
    return d
