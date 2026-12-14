"""Fit Lorentz poles to the silicon index that Lumerical used in MENP's nanodisk demo.

Source of the index: MENP's demo export (tests/data/disk.npz, the 'index' monitor of
MENP_SiND_D310H50.fsp; Hinamoto and Fujii, OSA Continuum 4, 1640 (2021)). Their paper takes silicon
from Palik's handbook. We read n + ik at the disk centre, 550-750 nm (31 wavelengths), so MEEP gets the
same material as their FDTD run, not a different silicon table.

MEEP model (exp(-i omega t), f in 1/um):  eps(f) = eps_inf + sum sigma f0^2 / (f0^2 - f^2 - i f gamma)
Run from the menp-v2 folder:  python study/menp_disk/fit_si.py   (writes si_lorentz.json, si_fit.png)
"""
import json
import pathlib

import numpy as np
from scipy.optimize import least_squares

HERE = pathlib.Path(__file__).resolve().parent
NPOLES = 2
GMIN = 0.01          # 1/um: minimum damping, so MEEP runs ring down
C0 = 299792458.0


def model(p, f):
    eps = p[0] + 0j
    for i in range(NPOLES):
        s, f0, g = p[1 + 3 * i: 4 + 3 * i]
        eps = eps + s * f0**2 / (f0**2 - f**2 - 1j * f * g)
    return eps


def main():
    d = np.load(HERE.parents[1] / "tests" / "data" / "disk.npz")
    nx = d["n_x"]
    c = tuple(s // 2 for s in nx.shape[:3])
    nk = nx[c]                                   # n + ik at the centre, one per frequency
    wl = C0 / d["f"].ravel() * 1e6               # um
    f = 1 / wl
    n, k = nk.real, nk.imag

    def resid(p):
        m = np.sqrt(model(p, f))
        return np.concatenate([m.real - n, 3 * (m.imag - k)])   # k is small: weight it more

    lo = [1.0] + [0, 1.5, GMIN] * NPOLES
    hi = [20.0] + [50, 10, 5] * NPOLES
    best = None
    rng = np.random.default_rng(1)
    p0 = np.array([5.0, 6.0, 2.9, 0.2, 2.0, 4.0, 0.5])
    for t in range(60):
        start = p0 if t == 0 else np.clip(p0 * rng.uniform(0.5, 1.5, p0.size), lo, hi)
        r = least_squares(resid, start, bounds=(lo, hi), x_scale="jac", max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    fit = np.sqrt(model(p, f))
    rep = {"eps_inf": p[0],
           "poles": [{"sigma": p[1 + 3 * i], "f0_per_um": p[2 + 3 * i], "gamma_per_um": p[3 + 3 * i]} for i in range(NPOLES)],
           "max_abs_dn": float(np.abs(fit.real - n).max()), "max_abs_dk": float(np.abs(fit.imag - k).max()),
           "max_rel_dk": float(np.abs(fit.imag / k - 1).max()),
           "source": "Lumerical index export in MENP's demo (Palik Si), tests/data/disk.npz"}
    (HERE / "si_lorentz.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, a1 = plt.subplots(figsize=(8, 4.5))
    a2 = a1.twinx()
    a1.plot(wl * 1e3, n, "k.", label="n, Lumerical export")
    a1.plot(wl * 1e3, fit.real, "C0-", label="n, Lorentz fit")
    a2.plot(wl * 1e3, k, "s", color="0.4", ms=3, label="k, Lumerical export")
    a2.plot(wl * 1e3, fit.imag, "C3-", label="k, Lorentz fit")
    a1.set_xlabel("Wavelength (nm)", fontsize=12)
    a1.set_ylabel("n", fontsize=12)
    a2.set_ylabel("k", fontsize=12)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1.12, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "si_fit.png", dpi=150)


if __name__ == "__main__":
    main()
