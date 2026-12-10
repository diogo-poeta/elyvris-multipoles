"""Choice of array library: CuPy on the GPU when there is one, NumPy on the CPU otherwise."""
import numpy as np


def backend(gpu=None):
    """Return the array module.

    gpu=None : CuPy if CuPy and a CUDA GPU are available, else NumPy.
    gpu=True : CuPy, or an error if it is not available.
    gpu=False: NumPy."""
    if gpu is False:
        return np
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
        return cupy
    except Exception:
        if gpu:
            raise RuntimeError("gpu=True, but CuPy or a CUDA GPU is not available")
        return np


def to_numpy(a):
    """CuPy array -> NumPy array; anything else -> NumPy array."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


def free_bytes(xp):
    """Memory the calculation may use: half of the free GPU memory, or 4 GB on the CPU."""
    if xp is np:
        return 4 * 1024**3
    free, _total = xp.cuda.Device().mem_info
    return free // 2
