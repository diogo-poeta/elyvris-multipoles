"""Readers: turn a solver's field export into the inputs of elyvris_multipoles.multipoles().

Each reader returns a dict that can be passed straight on:
    from elyvris_multipoles import multipoles, read_lumerical_mat
    result = multipoles(**read_lumerical_mat("ENxyzf.mat"), method="exact")

So far:
  - read_lumerical_mat: the ENxyzf.mat file of MENP's Lumerical script (EField2MAT.lsf);
  - read_meep_npz: the .npz files written by tools/meep_sphere.py and tools/meep_cylinder.py;
  - read_meep_h5: the .h5 file of MEEP's own sim.output_dft() (any MEEP script).
Planned (PLAN.md §2): COMSOL text/CSV.
"""
import re

import numpy as np

from elyvris_multipoles.core import C0

_LUMERICAL_KEYS = ("Ex", "Ey", "Ez", "n_x", "n_y", "n_z", "x", "y", "z", "f")


def read_lumerical_mat(path, n_medium=1.0, check=True):
    """Fields and refractive index from a Lumerical export made with MENP's EField2MAT.lsf.

    That script saves Ex, Ey, Ez (Nx, Ny, Nz, Nf), the index n_x, n_y, n_z from an index
    monitor on the same grid, the grid x, y, z (m) and the frequencies f (Hz), with
    Lumerical's matlabsave. Both MATLAB file versions are read:
      - v5 (the usual one) with SciPy;
      - v7.3 (HDF5, used for large files; MENP's demo files) with h5py, if it is installed.
    The fields must come from a simulation whose source has amplitude 1 V/m (Lumerical's
    default for a plane wave), so that |E0| = 1 V/m as the cross-sections assume.

    n_medium : index of the surrounding medium (the reader cannot know it; air by default).

    Returns dict(x, y, z, f, E, n, n_medium) for multipoles(). With check=True it also tests:
      - the index is not 0 everywhere (MENP error E4: the script writes n = 0 when the index
        monitor has no data, which gives zero current and zero cross-sections, silently);
      - the grid is in metres and the frequencies are optical (catches files in um or in c/um);
      - every array has the shape (Nx, Ny, Nz, Nf). A file with a single frequency, where
        MATLAB drops the last axis, is accepted and given back its frequency axis."""
    raw = _load_mat(path)
    missing = [k for k in _LUMERICAL_KEYS if k not in raw]
    if missing:
        raise ValueError(f"{path}: not an EField2MAT.lsf export (missing {missing})")
    out = {a: np.asarray(raw[a], dtype=np.float64).ravel() for a in ("x", "y", "z", "f")}
    full = tuple(len(out[a]) for a in "xyz") + (len(out["f"]),)

    def field(name):
        a = np.asarray(raw[name])
        if a.ndim == 3 and full[3] == 1:       # one frequency: MATLAB dropped the last axis
            a = a[..., None]
        return a

    E = tuple(field(c) for c in ("Ex", "Ey", "Ez"))
    n = tuple(field(c) for c in ("n_x", "n_y", "n_z"))
    if check:
        if all(not np.any(c) for c in n):
            raise ValueError(f"{path}: the refractive index is 0 everywhere. EField2MAT.lsf writes "
                             "n = 0 when the index monitor 'multipole::index' has no data (MENP error E4): "
                             "check that the index monitor exists and recorded n_x, n_y, n_z")
        for name, a in zip(("Ex", "Ey", "Ez", "n_x", "n_y", "n_z"), E + n):
            if a.shape != full:
                raise ValueError(f"{path}: {name} has shape {a.shape}, expected {full} (x, y, z, f)")
        _check_units(path, out)
    out.update(E=E, n=n, n_medium=float(n_medium))
    return out


def read_meep_npz(path, check=True):
    """Fields from tools/meep_sphere.py or tools/meep_cylinder.py.

    Those scripts already convert MEEP's units (um, f in c/um) to SI and scale the fields to the
    incident field at the origin (|E0| = 1 V/m, phase 0). They store the polarisation
    P = D - eps0 E (divided by eps0), which avoids interpolating E across the particle surface.

    Returns dict(x, y, z, f, P, n_medium) for multipoles(). With check=True it tests that the
    file looks like such an export: grid in m (not um), frequencies in the optical range, and
    P of shape (Nx, Ny, Nz, Nf)."""
    with np.load(path) as d:
        missing = [k for k in ("x", "y", "z", "f", "Px", "Py", "Pz") if k not in d.files]
        if missing:
            raise ValueError(f"{path}: not a MEEP export of tools/meep_*.py (missing {missing})")
        out = {"x": d["x"], "y": d["y"], "z": d["z"], "f": d["f"],
               "P": (d["Px"], d["Py"], d["Pz"]), "n_medium": 1.0}
    if check:
        _check_units(path, out)
        full = tuple(len(out[a]) for a in "xyz") + (len(out["f"]),)
        if any(p.shape != full for p in out["P"]):
            raise ValueError(f"{path}: P has shape {out['P'][0].shape}, expected {full}")
    return out


_MEEP_NAME = re.compile(r"^([ed][xyz])_(\d+)\.([ri])$")
_MEEP_EXTRAS = ("x", "y", "z", "freq", "E0")


def read_meep_h5(path, a=1e-6, n_medium=1.0, *, x=None, y=None, z=None, freq=None, E0=None, check=True):
    """Fields from the .h5 file of MEEP's sim.output_dft(dft, name).

    The DFT monitor must record E and D, so that the polarisation P = D - eps0 E can be used
    (more accurate at the particle surface than (n^2 - n_m^2) E; see tests/test_meep.py):
        dft = sim.add_dft_fields([mp.Ex, mp.Ey, mp.Ez, mp.Dx, mp.Dy, mp.Dz], fcen, df, nfreq, where=vol)
        sim.run(...)
        sim.output_dft(dft, "fields")                 # writes fields.h5
    MEEP writes one array per component and frequency (ex_0.r, ex_0.i, ..., dz_9.i) and nothing
    else: no grid, no frequencies, no source amplitude. Give these here, in MEEP units, or store
    them in the same file as datasets x, y, z, freq, E0 (an argument wins over the file):
      x, y, z : the grid, from  x, y, z, w = sim.get_array_metadata(dft_cell=dft);
      freq    : the frequencies in units of c/a, from  np.array(dft.freq);
      E0      : the incident field at the expansion origin, one complex value per frequency (or one
                for all), along the source polarisation, from an empty run with the same source.
                The fields are divided by it, so |E0| = 1 V/m with phase 0 at the origin.
    a        : MEEP's length unit in metres (default 1e-6: lengths in um and freq in c/um).
    n_medium : index of the surrounding medium (MEEP's default_material; the file does not say).

    Returns dict(x, y, z, f, P, n_medium) for multipoles(), in SI units, with
    P = (D - n_medium^2 E) / E0 (MEEP units: eps0 = 1), which is the induced polarisation / eps0
    and is 0 outside the particle. With check=True: grid in metres and optical frequencies after
    the conversion with a (catches a wrong a), and every array of shape (Nx, Ny, Nz)."""
    try:
        import h5py
    except ImportError:
        raise ImportError(f"{path}: reading MEEP .h5 files needs h5py") from None
    given = dict(x=x, y=y, z=z, freq=freq, E0=E0)
    with h5py.File(path, "r") as fh:
        found = {}
        for name in fh:
            hit = _MEEP_NAME.match(name)
            if hit:
                found.setdefault(hit.group(1), set()).add(int(hit.group(2)))
        if not found:
            raise ValueError(f"{path}: no MEEP DFT fields (datasets ex_0.r, ex_0.i, ...); "
                             "write the file with sim.output_dft(dft, name)")
        missing = [c for c in ("ex", "ey", "ez", "dx", "dy", "dz") if c not in found]
        if missing:
            raise ValueError(f"{path}: missing {missing}. The DFT monitor must record "
                             "mp.Ex, mp.Ey, mp.Ez, mp.Dx, mp.Dy, mp.Dz (P = D - eps0 E needs both)")
        nf = len(found["ex"])
        if any(found[c] != set(range(nf)) for c in found):
            raise ValueError(f"{path}: the components do not all have frequencies 0..{nf - 1}")
        for k in _MEEP_EXTRAS:
            if given[k] is None and k in fh:
                given[k] = fh[k][()]
        absent = [k for k in _MEEP_EXTRAS if given[k] is None]
        if absent:
            raise ValueError(f"{path}: give {absent} (MEEP units) as arguments or store them in the "
                             "file: x, y, z from sim.get_array_metadata(dft_cell=dft), freq from "
                             "np.array(dft.freq), E0 = incident field at the origin from an empty run")
        g = [np.asarray(given[k], dtype=np.float64).ravel() for k in "xyz"]
        fr = np.asarray(given["freq"], dtype=np.float64).ravel()
        e0 = np.broadcast_to(np.asarray(given["E0"], dtype=np.complex128).ravel(), (nf,))
        if len(fr) != nf:
            raise ValueError(f"{path}: {len(fr)} frequencies given, the file has {nf}")
        if not np.all(np.abs(e0) > 0):
            raise ValueError(f"{path}: E0 is 0 at some frequency")
        shape = tuple(len(v) for v in g)
        nm2 = float(n_medium) ** 2
        P = []
        for c in "xyz":
            out = np.empty(shape + (nf,), dtype=np.complex128)
            for i in range(nf):
                e = fh[f"e{c}_{i}.r"][()] + 1j * fh[f"e{c}_{i}.i"][()]
                d = fh[f"d{c}_{i}.r"][()] + 1j * fh[f"d{c}_{i}.i"][()]
                if check and d.shape != shape:
                    raise ValueError(f"{path}: d{c}_{i} has shape {d.shape}, but the grid is {shape}")
                out[..., i] = (d - nm2 * e) / e0[i]
            P.append(out)
    res = {"x": g[0] * a, "y": g[1] * a, "z": g[2] * a, "f": fr * C0 / a, "P": tuple(P), "n_medium": float(n_medium)}
    if check:
        _check_units(path, res)
    return res


# ---------------------------------------------------------------------------------------------

def _check_units(path, out):
    """Grid in metres (a particle between 1 nm and 1 mm) and optical frequencies in Hz."""
    span = max(np.ptp(out[a]) for a in "xyz")
    if not 1e-9 < span < 1e-3:
        raise ValueError(f"{path}: the grid spans {span:g}; expected metres (1 nm to 1 mm)")
    lam = C0 / np.asarray(out["f"], dtype=np.float64)
    if not (np.all(lam > 1e-8) and np.all(lam < 1e-3)):
        raise ValueError(f"{path}: wavelengths {lam.min():g}-{lam.max():g} m are not optical; is f in Hz?")


def _load_mat(path):
    """All arrays of a MATLAB file, in MATLAB's axis order, for both file versions."""
    with open(path, "rb") as fh:
        header = fh.read(128)
    if b"MATLAB 7.3" in header:
        try:
            import h5py
        except ImportError:
            raise ImportError(f"{path} is a MATLAB v7.3 (HDF5) file, which needs h5py: "
                              "install it, or re-save the file as v5") from None
        out = {}
        with h5py.File(path, "r") as f:
            for key in f:
                if key.startswith("#"):        # MATLAB's internal bookkeeping entries
                    continue
                a = f[key][()]
                if a.dtype.names and "real" in a.dtype.names:   # complex stored as (real, imag)
                    a = a["real"] + 1j * a["imag"]
                out[key] = np.asarray(a).T     # HDF5 holds MATLAB's column-major arrays reversed
        return out
    from scipy.io import loadmat
    return {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
