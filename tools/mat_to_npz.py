"""Convert one of MENP's demo field files (MATLAB v7.3 = HDF5) to a NumPy .npz file.

Needs numpy and h5py. tools/get_menp_demo.sh runs it with the Python named in PYTHON_H5
(default: python3).

MATLAB stores arrays column by column, so h5py returns them with the axes reversed.
We transpose them back to MATLAB's order: (x, y, z, f).

Usage: python mat_to_npz.py ENxyzf.mat out.npz
"""
import sys

import h5py
import numpy as np


def main(src, dst):
    out = {}
    with h5py.File(src, "r") as f:
        for key in f:
            if key.startswith("#"):  # MATLAB's internal bookkeeping entries
                continue
            a = f[key][()]
            if a.dtype.names and "real" in a.dtype.names:  # complex numbers are stored as (real, imag)
                a = a["real"] + 1j * a["imag"]
            out[key] = np.asarray(a).T
            print(f"  {key:4s} shape {out[key].shape} {out[key].dtype}")
    np.savez(dst, **out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
