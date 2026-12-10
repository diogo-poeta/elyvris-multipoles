"""Fit a sum of Lorentz oscillators to amorphous TiO2 (Jolivet et al. 2023) for MEEP.

Data: refractiveindex.info, TiO2 / Jolivet-amorphous (CC0), from
A. Jolivet et al., Appl. Surf. Sci. 608, 155214 (2023), doi:10.1016/j.apsusc.2022.155214.
This is the material the 2024 Optics Letters paper (doi:10.1364/OL.536925) used.

MEEP model (exp(-i omega t), frequencies f in 1/um, so f = 1/wavelength_um):
    eps(f) = eps_inf + sum_n  sigma_n f_n^2 / (f_n^2 - f^2 - i f gamma_n)
All sigma_n, f_n, gamma_n >= 0 and eps_inf >= 1, so the model is causal, passive and stable in FDTD.

Run:  python study/uva_rectangle/fit_tio2.py   (writes tio2_lorentz.json and fit plot next to this file)
"""
import json
import pathlib

import numpy as np
from scipy.optimize import least_squares

HERE = pathlib.Path(__file__).resolve().parent
WL_FIT = (0.330, 0.550)          # um: fit window around the 340-420 nm run band
NPOLES = 3
GMIN = 0.02                      # 1/um: minimum damping, so every pole rings down in MEEP (time ~ 1/(pi*gamma))
F0MIN = 2.95                     # 1/um: poles at or below 339 nm, outside the 340-420 nm run band


def read_nk(path):
    """Read the 'tabulated nk' block: lines of 'wavelength_um n k'. Plain text parsing, no YAML eval."""
    rows = []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 3:
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                pass
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2]


def model(p, f):
    eps = p[0] + 0j
    for i in range(NPOLES):
        s, f0, g = p[1 + 3 * i: 4 + 3 * i]
        eps = eps + s * f0**2 / (f0**2 - f**2 - 1j * f * g)
    return eps


def main():
    wl, n, k = read_nk(HERE / "data" / "Jolivet-amorphous.yml")
    m = (wl >= WL_FIT[0]) & (wl <= WL_FIT[1])
    wl, n, k = wl[m], n[m], k[m]
    f = 1 / wl
    eps = (n + 1j * k) ** 2

    # Fit n and k directly. The data has k = 0 above ~357 nm (below the band gap), and the anapole
    # (~366 nm) sits there, so k errors in that transparent part get a weight of 10 and n errors
    # in 340-420 nm a weight of 3. Lorentz tails always leave some k; the weights push it down.
    w_n = np.where((wl >= 0.340) & (wl <= 0.420), 3.0, 1.0)
    w_k = np.where(wl >= 0.357, 20.0, 1.0)

    def resid(p):
        nk = np.sqrt(model(p, f))
        return np.concatenate([w_n * (nk.real - n), w_k * (nk.imag - k)])

    # start: two poles at the absorption edge (290-335 nm), one far-UV pole
    p0 = [2.5, 0.02, 3.0, 0.05, 1.2, 3.4, 0.05, 1.0, 6.0, 0.1]
    lo = [1.0] + [0, F0MIN, GMIN] * NPOLES
    hi = [10.0] + [50, 20, 10] * NPOLES
    best = None
    rng = np.random.default_rng(0)
    for trial in range(40):
        start = np.array(p0) if trial == 0 else np.clip(np.array(p0) * rng.uniform(0.5, 1.5, len(p0)), lo, hi)
        r = least_squares(resid, start, bounds=(lo, hi), x_scale="jac", max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    nk_fit = np.sqrt(model(p, f))
    # errors in n and k, reported in the run band 340-420 nm and in the whole fit window
    band = (wl >= 0.340) & (wl <= 0.420)
    dn, dk = nk_fit.real - n, nk_fit.imag - k
    report = {
        "eps_inf": p[0],
        "poles": [{"sigma": p[1 + 3 * i], "f0_per_um": p[2 + 3 * i], "gamma_per_um": p[3 + 3 * i]} for i in range(NPOLES)],
        "fit_window_um": WL_FIT,
        "max_abs_dn_340_420": float(np.abs(dn[band]).max()),
        "max_abs_dk_340_420": float(np.abs(dk[band]).max()),
        "max_abs_dn_window": float(np.abs(dn).max()),
        "max_abs_dk_window": float(np.abs(dk).max()),
        "source": "refractiveindex.info TiO2/Jolivet-amorphous (CC0); Jolivet et al., Appl. Surf. Sci. 608, 155214 (2023)",
    }
    (HERE / "tio2_lorentz.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    # a few spot values around the anapole
    for w in (0.330, 0.350, 0.3665, 0.380, 0.400, 0.420):
        i = np.argmin(np.abs(wl - w))
        print(f"  {wl[i]*1e3:6.1f} nm  data n={n[i]:.4f} k={k[i]:.4f}   fit n={nk_fit[i].real:.4f} k={nk_fit[i].imag:.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(wl * 1e3, n, "k.", ms=3, label="n, data (Jolivet 2023)")
    ax.plot(wl * 1e3, nk_fit.real, "C0-", label="n, Lorentz fit")
    ax.plot(wl * 1e3, k, "s", color="0.4", ms=2, label="k, data")
    ax.plot(wl * 1e3, nk_fit.imag, "C3-", label="k, Lorentz fit")
    ax.axvspan(340, 420, color="C2", alpha=0.08, label="run band 340-420 nm")
    ax.axvline(366.5, color="C1", ls="--", lw=1, label="paper anapole 366.5 nm")
    ax.set_xlabel("Wavelength (nm)", fontsize=12)
    ax.set_ylabel("n, k", fontsize=12)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "tio2_fit.png", dpi=150)


if __name__ == "__main__":
    main()
