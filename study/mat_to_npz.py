"""Convert a MATLAB v7.3 ENxyzf.mat (HDF5) to .npz. MATLAB stores arrays column-major,
so h5py returns them with reversed axes; we transpose back to MATLAB order (x,y,z,f)."""
import sys, h5py, numpy as np
src, dst = sys.argv[1], sys.argv[2]
out = {}
with h5py.File(src, "r") as f:
    for k in f:
        if k.startswith("#"): continue
        a = f[k][()]
        if a.dtype.names and "real" in a.dtype.names:
            a = a["real"] + 1j * a["imag"]
        a = np.asarray(a).T
        out[k] = a
        print(k, a.shape, a.dtype)
np.savez(dst, **out)
