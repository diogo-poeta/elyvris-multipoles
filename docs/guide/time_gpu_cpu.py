"""Time elyvris-multipoles on the GPU and on the CPU, with the same data and the same precision (float64).

The fields are made up (random numbers), because only the number of points matters for the time:
a cube of N x N x N points at 50 wavelengths. "first" is the first GPU call after Python starts,
which also prepares the GPU programs; the other times are the best of 3 calls.
Only the multipole step is timed: not the field simulation, and not reading the file.

Run from the repository folder:   python docs/guide/time_gpu_cpu.py        (needs an NVIDIA GPU and CuPy)
"""
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import elyvris_multipoles as em                     # noqa: E402

N_FREQ = 50
KEYS = ("Cp", "Cm", "CQe", "CQm", "Csum")


def clock(fn, repeat):
    best, out = np.inf, None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()                                  # results come back as NumPy arrays, so the GPU has finished
        best = min(best, time.perf_counter() - t)
    return best, out


def main():
    rng = np.random.default_rng(1)
    f = np.linspace(400e12, 700e12, N_FREQ)
    rows, first = [], None
    print("  points per side   points      GPU (s)    CPU (s)   CPU/GPU   largest difference")
    for n in (20, 40, 60, 80, 100):
        x = np.linspace(-100e-9, 100e-9, n)
        P = tuple(1e-11 * (rng.standard_normal((n, n, n, N_FREQ)) + 1j * rng.standard_normal((n, n, n, N_FREQ))) for _ in range(3))
        run = lambda gpu: em.multipoles(x, x, x, f, P=P, gpu=gpu)        # noqa: E731
        if first is None:
            first, _ = clock(lambda: run(True), 1)
        gpu, a = clock(lambda: run(True), 3)
        cpu, b = clock(lambda: run(False), 3 if n <= 60 else 1)
        diff = max(float(np.max(np.abs(a[k] / b[k] - 1))) for k in KEYS)
        rows.append({"side": n, "points": n**3, "gpu_s": round(gpu, 4), "cpu_s": round(cpu, 4), "max_rel_diff": diff})
        print(f"  {n:8d}       {n**3:9d}   {gpu:8.3f}   {cpu:8.2f}   {cpu / gpu:7.0f}   {diff:.1e}", flush=True)
    print(f"first GPU call (smallest case, includes preparing the GPU): {first:.2f} s")
    (HERE / "timing.json").write_text(json.dumps({"n_freq": N_FREQ, "first_gpu_s": round(first, 3), "rows": rows}, indent=1),
                                      encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
