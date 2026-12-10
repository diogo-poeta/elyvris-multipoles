"""Multipoles of the UV-A TiO2 rectangle (meep_rectangle.py output) and comparison with the paper.

Paper: Poeta et al., Opt. Lett. 49, 7198 (2024), doi:10.1364/OL.536925: anapole = dip of the total
multipole scattering near 366.5 nm (Fig. 2c), with the p - T phase difference in Fig. 2d.

For each cell size it computes, from the same MEEP fields:
  - the exact multipoles (Cp, Cm, CQe, CQm and their sum) with elyvris_multipoles,
  - the toroidal split (p, T, D = p + ikT) and our anapole indicator,
  - MENP's own formulas with its Q^m_xz typo (E1), via reference/minimal_me.py menp_compat=True,
and the wavelength of the dip of the total, then an extrapolation to zero cell size.

Run from the menp-v2 folder with the GPU Python:
    python study/uva_rectangle/analyse_rectangle.py
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import elyvris_multipoles as em                     # noqa: E402
from reference import minimal_me                   # noqa: E402

PAPER_NM = 366.5
RESOLUTIONS = [r for r in (100, 150, 200) if (HERE / f"rect_res{r}.npz").exists()]


def dip(lam, y, lo=345.0, hi=400.0):
    """Wavelength of the smallest value between lo and hi nm: parabola through log(y) at the 3 lowest points."""
    sel = (lam > lo) & (lam < hi)
    lam, ly = lam[sel], np.log(y[sel])
    i = min(max(int(np.argmin(ly)), 1), len(ly) - 2)
    c = np.polyfit(lam[i - 1:i + 2], ly[i - 1:i + 2], 2)
    return -c[1] / (2 * c[0])


def analyse(res):
    d = em.read_meep_npz(HERE / f"rect_res{res}.npz")
    with np.load(HERE / f"rect_res{res}.npz") as raw:
        flux = raw["Csca_flux"]
    lam = em.C0 / d["f"] * 1e9
    ex = em.multipoles(**d, method="exact")
    to = em.multipoles(**d, method="toroidal")
    old = minimal_me.multipoles(d["x"], d["y"], d["z"], d["f"], None, None, "exact", menp_compat=True, P=d["P"])
    rep = em.find_anapoles(ex, to, d["f"])
    s = np.argsort(lam)
    nm2 = 1e18
    out = {"lam": lam[s], "flux": flux[s] * nm2, "rep": rep,
           "Cp": ex["Cp"][s] * nm2, "Cm": ex["Cm"][s] * nm2, "CQe": ex["CQe"][s] * nm2, "CQm": ex["CQm"][s] * nm2,
           "Csum": ex["Csum"][s] * nm2, "Cp_only": to["Cp"][s] * nm2, "CT": to["CT"][s] * nm2,
           "CD": to["CD"][s] * nm2, "Csum_menp": old["Csum"][s] * nm2, "CQm_menp": old["CQm"][s] * nm2,
           "dphase": np.angle(np.exp(1j * (to["arg_p"][:, 0] - to["arg_mikT"][:, 0])))[s]}   # x component (along E)
    out["dip_sum"] = dip(out["lam"], out["Csum"])
    out["dip_Cp"] = dip(out["lam"], out["Cp"])
    out["dip_flux"] = dip(out["lam"], out["flux"])
    out["dip_menp"] = dip(out["lam"], out["Csum_menp"])
    return out


def main():
    runs = {r: analyse(r) for r in RESOLUTIONS}
    print(f"Paper (Fig. 2c): dip of the total at {PAPER_NM} nm\n")
    print(" cell (nm)  dip total  dip Cp(exact)  dip flux  dip total, MENP formulas (E1)")
    for r, o in runs.items():
        print(f"   {1000 / r:5.1f}    {o['dip_sum']:7.1f}      {o['dip_Cp']:7.1f}     {o['dip_flux']:7.1f}     {o['dip_menp']:7.1f}")
    if len(runs) >= 2:
        h = np.array([1000 / r for r in runs])
        for key, name in (("dip_sum", "total"), ("dip_Cp", "Cp")):
            v = np.array([o[key] for o in runs.values()])
            a = np.polyfit(h, v, 1)
            print(f"  extrapolated to zero cell size (straight line in cell size): dip {name} {a[1]:.1f} nm")
    best = runs[max(runs)]
    i = np.argmin(np.abs(best["lam"] - best["dip_sum"]))
    print(f"\nFinest grid ({1000 / max(runs):.1f} nm) at the dip, {best['lam'][i]:.1f} nm (nm^2):")
    for k in ("Csum", "Cp", "Cp_only", "CT", "Cm", "CQe", "CQm", "flux"):
        print(f"  {k:8s} {best[k][i]:10.2f}")
    print(f"  E1 effect on Csum at the dip: {100 * (best['Csum_menp'][i] / best['Csum'][i] - 1):+.2f} %;"
          f" largest anywhere: {100 * np.max(np.abs(best['Csum_menp'] / best['Csum'] - 1)):.2f} %")
    print(f"  CQm: ours {best['CQm'][i]:.3f}, MENP formulas {best['CQm_menp'][i]:.3f} nm^2")
    print("\nAnapole indicator (finest grid):")
    for a in best["rep"]:
        print(" ", a.summary())
    plot(runs)


def plot(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    best = runs[max(runs)]
    lam = best["lam"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for k, lab, st in (("Csum", "total (sum of exact multipoles)", "k-"), ("flux", "total, MEEP flux", "k:"),
                       ("Cp_only", "p (electric dipole only)", "C0--"), ("CT", "T (toroidal dipole)", "C1--"),
                       ("Cp", "p + T (exact electric dipole)", "C0-"), ("Cm", "m (magnetic dipole)", "C2-"),
                       ("CQe", "Qe (electric quadrupole)", "C3-"), ("CQm", "Qm (magnetic quadrupole)", "C4-")):
        a1.plot(lam, best[k], st, label=lab)
    for r, o in runs.items():
        if r != max(runs):
            a1.plot(o["lam"], o["Csum"], "-", color="0.6", lw=1, label=f"total, {1000 / r:.1f} nm cells")
    a1.axvline(PAPER_NM, color="C1", ls=":", lw=1.5, label=f"paper anapole {PAPER_NM} nm")
    a1.set_yscale("log")
    a1.set_ylabel("Scattering cross-section (nm$^2$)", fontsize=12)
    a1.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    a2.plot(lam, best["dphase"], "C5-", label="arg p$_x$ - arg(-ikT$_x$)")
    a2.axhline(0, color="0.5", lw=0.8)
    a2.axvline(PAPER_NM, color="C1", ls=":", lw=1.5)
    a2.set_ylabel("Phase difference (rad)", fontsize=12)
    a2.set_xlabel("Wavelength (nm)", fontsize=12)
    a2.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "rect_multipoles.png", dpi=150)


if __name__ == "__main__":
    main()
