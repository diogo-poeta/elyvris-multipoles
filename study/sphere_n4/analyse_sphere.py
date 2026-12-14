"""Analyse the MEEP n = 4 sphere runs (meep_sphere.py) against exact Mie theory and Gurvitz et al. 2019.

Reference: Gurvitz, Ladutenko, Dergachev, Evlyukhin, Miroshnichenko and Shalin, Laser Photonics Rev. 13,
1800266 (2019), arXiv:1810.04945, Section 3 and Figs. 3, 5. Their numbers (size parameter kr = 2 pi r / lambda):
  anapoles (multipole scattering goes to zero): ED 1.165, MD 1.461, EQ 1.476, MQ 1.764
  peaks: ED 1.853, MD 1.568, EQ 2.162, MQ 1.898   (EQ peak lies outside our band, kr <= 2.09)

For a lossless sphere each Mie coefficient a_n, b_n crosses exactly zero at its anapole, so near it the
cross-section grows like (kr - kr0)^2. We therefore find a dip with a parabola through the 3 points around the
minimum of C itself, and a peak with a parabola through log C (as in the other studies).
Exact Mie positions come from a fine kr grid (step 1e-5). "Mie on MEEP grid" applies the same 3-point method to
Mie values at the MEEP frequencies, to show how much of a difference comes only from the frequency spacing.

With three cell sizes we also fit kr(h) = kr0 + C h^p (Richardson extrapolation): kr0 estimates the
zero-cell-size result and p the order of convergence (p = 2 would be MEEP's ideal second order).

Run from the menp-v2 folder with the GPU Python:   python study/sphere_n4/analyse_sphere.py
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import elyvris_multipoles as em                     # noqa: E402
from elyvris_multipoles import mie                  # noqa: E402

KEYS = ("Cp", "Cm", "CQe", "CQm")
NAMES = {"Cp": "ED", "Cm": "MD", "CQe": "EQ", "CQm": "MQ"}
PAPER_DIP = {"Cp": 1.165, "Cm": 1.461, "CQe": 1.476, "CQm": 1.764}
PAPER_PEAK = {"Cp": 1.853, "Cm": 1.568, "CQe": 2.162, "CQm": 1.898}
WINDOW = 0.06                                       # search +-0.06 in kr around the exact Mie position


def extremum(kr, y, kind, centre):
    """kr of the min or max of y within centre +- WINDOW, from a parabola through 3 points around it."""
    sel = (kr > centre - WINDOW) & (kr < centre + WINDOW)
    k, v = kr[sel], (y[sel] if kind == "min" else np.log(y[sel]))
    i = int(np.argmin(v) if kind == "min" else np.argmax(v))
    if i == 0 or i == len(v) - 1:
        return np.nan                               # extremum at the window edge: not found
    c = np.polyfit(k[i - 1:i + 2], v[i - 1:i + 2], 2)
    return -c[1] / (2 * c[0])


def extrapolate(h, v):
    """Richardson extrapolation from 3 cell sizes h: fit v(h) = v0 + C h^p and return (v0, p)."""
    from scipy.optimize import brentq
    (h1, h2, h3), (v1, v2, v3) = h, v
    ratio = (v1 - v2) / (v2 - v3)
    g = lambda p: (h1**p - h2**p) / (h2**p - h3**p) - ratio      # noqa: E731
    try:
        p = brentq(g, 0.2, 5.0)
    except ValueError:
        return np.nan, np.nan
    c = (v1 - v2) / (h1**p - h2**p)
    return v1 - c * h1**p, p


def mie_all(kr, n, r):
    """Mie multipole cross-sections and the total (all orders) at size parameters kr."""
    wl = 2 * np.pi * r / kr
    out = mie.multipole_cross_sections(wl, r, n, 1.0)
    a, b, _, _ = mie.coefficients(20, np.full(kr.shape, n), kr)
    order = np.arange(1, 21)[:, None]
    out["total"] = (wl**2 / (2 * np.pi) * (2 * order + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2)).sum(0)
    return out


def analyse(path):
    d = np.load(path)
    x, y, z, f = d["x"], d["y"], d["z"], d["f"]
    r, n = float(d["radius"]), float(d["index"])
    kr = 2 * np.pi * r * f / em.C0
    ex = em.multipoles(x, y, z, f, P=(d["Px"], d["Py"], d["Pz"]), method="exact")
    ref = mie_all(kr, n, r)
    geo = np.pi * r**2
    o = dict(res=float(d["res"]), cell=1e3 / float(d["res"]), r=r, n=n, kr=kr, minutes=float(d["seconds_total"]) / 60,
             Q={k: ex[k] / geo for k in KEYS}, Q_sum=ex["Csum"] / geo, Q_flux=d["Csca_flux"] / geo,
             M={k: ref[k] / geo for k in KEYS}, M_total=ref["total"] / geo)
    return o


def main():
    runs = sorted((analyse(p) for p in HERE.glob("sphere_res*.npz")), key=lambda o: o["res"])
    if not runs:
        sys.exit("no sphere_res*.npz files found")
    r, n = runs[0]["r"], runs[0]["n"]
    fine = np.arange(1.0, 2.1, 1e-5)
    M = mie_all(fine, n, r)
    kr_max = runs[0]["kr"].max()
    near = lambda c: (fine > c - 0.05) & (fine < c + 0.05)       # noqa: E731
    exact_dip = {k: fine[near(PAPER_DIP[k])][np.argmin(M[k][near(PAPER_DIP[k])])] for k in KEYS}
    exact_peak = {k: (fine[near(PAPER_PEAK[k])][np.argmax(M[k][near(PAPER_PEAK[k])])]
                      if PAPER_PEAK[k] < kr_max - 0.02 else np.inf) for k in KEYS}

    print(f"n = {n} sphere, r = {r*1e9:.0f} nm, kr {runs[0]['kr'].min():.3f}-{kr_max:.3f}, "
          f"{len(runs[0]['kr'])} frequencies (kr step {np.diff(np.sort(runs[0]['kr'])).mean():.4f}).")
    print("MEEP (this study) vs exact Mie (our elyvris_multipoles.mie) vs Gurvitz et al. 2019. Values are kr.\n")
    for kind, paper, exact in (("anapole (dip)", PAPER_DIP, exact_dip), ("peak", PAPER_PEAK, exact_peak)):
        mode = "min" if kind.startswith("anapole") else "max"
        print(f"{kind}:")
        head = f"  {'':4} {'paper':>7} {'Mie':>7} {'Mie on':>8}" + "".join(f" {'MEEP':>7}" for _ in runs)
        print(head)
        three = len(runs) == 3
        print(f"  {'':4} {'':>7} {'exact':>7} {'MEEP grid':>8}" + "".join(f" {o['cell']:>5.1f}nm" for o in runs)
              + (f" {'-> 0 nm':>8} {'order p':>8}" if three else ""))
        for k in KEYS:
            if exact[k] > kr_max - 0.01 or exact[k] < 1.0 + 0.01:
                print(f"  {NAMES[k]:4} {paper[k]:>7.3f}   (outside our band)")
                continue
            on_grid = extremum(runs[0]["kr"], runs[0]["M"][k], mode, exact[k])
            ks = [extremum(o['kr'], o['Q'][k], mode, exact[k]) for o in runs]
            vals = "".join(f" {v:>7.4f}" for v in ks)
            if three:
                v0, p = extrapolate([o['cell'] for o in runs], ks)
                vals += f" {v0:>8.4f} {p:>8.2f}"
            print(f"  {NAMES[k]:4} {paper[k]:>7.3f} {exact[k]:>7.4f} {on_grid:>8.4f}{vals}")
        print()

    print("Size of the differences over the whole band, MEEP vs Mie (percent):")
    print("  'median' = median of |MEEP/Mie - 1| (robust to the near-zero points at the anapoles);")
    print("  'max/peak' = largest |MEEP - Mie| divided by the largest Mie value in the band.")
    print(f"  {'cell':>7} {'minutes':>8}" + "".join(f" {NAMES[k] + ' med':>8} {'max/peak':>8}" for k in KEYS)
          + f" {'flux med':>9} {'sum med':>8}")
    for o in runs:
        row = f"  {o['cell']:>5.1f}nm {o['minutes']:>8.0f}"
        for k in KEYS:
            med = np.median(np.abs(o["Q"][k] / o["M"][k] - 1)) * 100
            mx = np.max(np.abs(o["Q"][k] - o["M"][k])) / o["M"][k].max() * 100
            row += f" {med:>8.2f} {mx:>8.2f}"
        row += f" {np.median(np.abs(o['Q_flux'] / o['M_total'] - 1)) * 100:>9.2f}"
        row += f" {np.median(np.abs(o['Q_sum'] / o['M_total'] - 1)) * 100:>8.2f}"
        print(row)
    plot(runs, fine, M, exact_dip)


def plot(runs, fine, M, exact_dip):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    geo = np.pi * runs[0]["r"] ** 2
    lo, hi = runs[0]["kr"].min(), runs[0]["kr"].max()
    sel = (fine >= lo) & (fine <= hi)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, k in zip(axes.ravel(), KEYS):
        ax.semilogy(fine[sel], M[k][sel] / geo, "k-", lw=2, label="exact Mie")
        for i, o in enumerate(runs):
            ax.semilogy(o["kr"], o["Q"][k], f"C{i}--", lw=1.2, label=f"MEEP, {o['cell']:.1f} nm cells")
        ax.axvline(PAPER_DIP[k], color="0.5", ls=":", lw=1.2, label="paper: anapole kr")
        ax.set_title(f"{NAMES[k]} ({k})", fontsize=12)
        ax.set_ylabel("Scattering efficiency", fontsize=11)
        ax.set_ylim(1e-5, None)
    for ax in axes[1]:
        ax.set_xlabel("Size parameter kr = 2πr/λ", fontsize=11)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "sphere_multipoles.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8, 5))
    cells = np.array([o["cell"] for o in runs])
    for i, k in enumerate(KEYS):
        err = [abs(extremum(o["kr"], o["Q"][k], "min", exact_dip[k]) - exact_dip[k]) for o in runs]
        ax.loglog(cells, err, f"C{i}o-", label=f"{NAMES[k]} anapole")
    ref = np.array([cells.min(), cells.max()])
    scale = abs(extremum(runs[0]["kr"], runs[0]["Q"]["Cm"], "min", exact_dip["Cm"]) - exact_dip["Cm"])
    ax.loglog(ref, scale * (ref / cells.max()) ** 2, "k:", label="slope 2 (second order)")
    ax.loglog(ref, scale * (ref / cells.max()), "k--", lw=0.8, label="slope 1 (first order)")
    ax.set_xticks(cells, [f"{c:.1f}" for c in cells])
    ax.minorticks_off()
    ax.set_xlabel("MEEP cell size (nm)", fontsize=12)
    ax.set_ylabel("|kr(MEEP) − kr(Mie)| at the anapole", fontsize=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "sphere_convergence.png", dpi=150)


if __name__ == "__main__":
    main()
