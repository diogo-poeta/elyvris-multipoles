"""Compare MEEP (meep_disk.py) with Lumerical (MENP's own demo export) for the silicon-nanodisk anapole.

Paper: Hinamoto and Fujii, OSA Continuum 4, 1640 (2021), Fig. 4 (D = 310 nm, H = 50 nm, free space).
Lumerical fields: tests/data/disk.npz (E and n on a 6.9 nm grid, 31 wavelengths, 550-750 nm).

Three comparisons, all with elyvris_multipoles on both solvers' fields:
  1. multipole spectra (exact: Cp, Cm, CQe, CQm, sum; toroidal: p only, T),
  2. anapole wavelength (dip of the sum, dip of exact Cp, our indicator) and the p - T phase,
  3. the field E inside the disk, point by point, at the 11 wavelengths both runs share.
     Lumerical's TFSF source sets its own phase reference, so each wavelength gets one complex factor
     a (fitted); |a| should be close to 1, and what is left after it is the real field difference.

Run from the menp-v2 folder with the GPU Python:
    python study/menp_disk/compare_disk.py
"""
import pathlib
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import elyvris_multipoles as em                     # noqa: E402

RESOLUTIONS = [r for r in (100, 200, 300) if (HERE / f"disk_res{r}.npz").exists()]
NM2 = 1e18


def dip(lam, y, lo=580.0, hi=700.0):
    """Wavelength of the smallest value in (lo, hi): parabola through log(y) at the 3 lowest points."""
    sel = (lam > lo) & (lam < hi)
    lam, ly = lam[sel], np.log(y[sel])
    i = min(max(int(np.argmin(ly)), 1), len(ly) - 2)
    c = np.polyfit(lam[i - 1:i + 2], ly[i - 1:i + 2], 2)
    return -c[1] / (2 * c[0])


def spectra(args, f):
    ex = em.multipoles(**args, f=f, method="exact")
    to = em.multipoles(**args, f=f, method="toroidal")
    lam = em.C0 / f * 1e9
    s = np.argsort(lam)
    out = {"lam": lam[s], "rep": em.find_anapoles(ex, to, f)}
    for k in ("Cp", "Cm", "CQe", "CQm", "Csum"):
        out[k] = ex[k][s] * NM2
    out["Cp_only"], out["CT"] = to["Cp"][s] * NM2, to["CT"][s] * NM2
    out["dphase"] = np.angle(np.exp(1j * (to["arg_p"][:, 0] - to["arg_mikT"][:, 0])))[s]
    out["dip_sum"], out["dip_Cp"] = dip(out["lam"], out["Csum"]), dip(out["lam"], out["Cp"])
    return out


def lumerical():
    d = np.load(HERE.parents[1] / "tests" / "data" / "disk.npz")
    xyz = {k: d[k].ravel() for k in "xyz"}
    f = d["f"].ravel()
    sp = spectra(dict(**xyz, E=(d["Ex"], d["Ey"], d["Ez"]), n=(d["n_x"], d["n_y"], d["n_z"])), f)
    return sp, d


def meep(res):
    p = HERE / f"disk_res{res}.npz"
    args = em.read_meep_npz(p)
    f = args.pop("f")
    sp = spectra(args, f)
    with np.load(p) as raw:
        sp["flux"] = raw["Csca_flux"][np.argsort(em.C0 / f)] * NM2
        sp["dip_flux"] = dip(sp["lam"], sp["flux"])
        field = {k: raw[k] for k in ("x", "y", "z", "f", "Ex", "Ey", "Ez")}
    return sp, field


def field_compare(lum, mp_field):
    """Relative difference of E inside the disk (away from its surface) at shared frequencies."""
    fl, fm = lum["f"].ravel(), mp_field["f"]
    x, y, z = (lum[k].ravel() for k in "xyz")
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    core = (np.hypot(X, Y) < 135e-9) & (np.abs(Z) < 16e-9)       # >= 20 nm from the side, >= 9 nm from the faces
    pts = np.stack([X[core], Y[core], Z[core]], axis=-1)
    rows = []
    for i, f in enumerate(fl):
        j = int(np.argmin(np.abs(fm - f)))
        if abs(fm[j] / f - 1) > 1e-6:
            continue
        lum_v, mp_v = [], []
        for c in ("Ex", "Ey", "Ez"):
            lum_v.append(lum[c][..., i][core])
            g = mp_field[c][..., j]
            interp = lambda a: RegularGridInterpolator((mp_field["x"], mp_field["y"], mp_field["z"]), a)(pts)  # noqa: E731
            mp_v.append(interp(g.real) + 1j * interp(g.imag))
        L, M = np.concatenate(lum_v), np.concatenate(mp_v)
        a = np.vdot(M, L) / np.vdot(M, M)
        rows.append((em.C0 / f * 1e9, abs(a), np.angle(a), np.linalg.norm(L - a * M) / np.linalg.norm(L),
                     np.linalg.norm(np.abs(L) - np.abs(M)) / np.linalg.norm(L)))
    return sorted(rows), core.sum()


def main():
    lum, lraw = lumerical()
    runs = {r: meep(r) for r in RESOLUTIONS}
    print("Lumerical = MENP's demo export (their FDTD), MEEP = ours; multipoles from elyvris_multipoles for both.\n")
    print(" source            dip of sum  dip of exact Cp  dip of MEEP flux   indicator")
    print(f" Lumerical (MENP)   {lum['dip_sum']:7.1f}     {lum['dip_Cp']:7.1f}            -          "
          + "; ".join(f"{q.level} at {q.wavelength_nm:.1f} nm" for q in lum["rep"]))
    for r, (sp, _) in runs.items():
        print(f" MEEP {1000 / r:4.1f} nm        {sp['dip_sum']:7.1f}     {sp['dip_Cp']:7.1f}        {sp['dip_flux']:7.1f}       "
              + "; ".join(f"{q.level} at {q.wavelength_nm:.1f} nm" for q in sp["rep"]))
    best_r = max(runs)
    sp, field = runs[best_r]
    print(f"\nSpectra, MEEP {1000 / best_r:.1f} nm vs Lumerical, at Lumerical's wavelengths (relative difference):")
    for k in ("Csum", "Cp", "Cm", "CQe", "CQm", "CT"):
        m = np.interp(lum["lam"], sp["lam"], sp[k])
        rel = m / lum[k] - 1
        print(f"  {k:5s} median {100 * np.median(np.abs(rel)):5.1f} %, largest {100 * np.max(np.abs(rel)):5.1f} % at {lum['lam'][np.argmax(np.abs(rel))]:.0f} nm")
    for r, (_, fld) in runs.items():
        rows, npts = field_compare(lraw, fld)
        print(f"\nField E inside the disk ({npts} points of Lumerical's grid), MEEP {1000 / r:.1f} nm:")
        print("  lambda (nm)   |a|    arg a (rad)   difference after a   difference of |E|")
        for lam, aa, ph, dlt, dab in rows:
            print(f"   {lam:6.1f}     {aa:5.3f}   {ph:+6.3f}          {100 * dlt:5.1f} %              {100 * dab:5.1f} %")
    plot(lum, runs)


def plot(lum, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    best = runs[max(runs)][0]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for k, lab, col in (("Csum", "sum of exact multipoles", "k"), ("Cp", "p + T (exact electric dipole)", "C0"),
                        ("Cp_only", "p only", "C9"), ("CT", "T (toroidal)", "C1"), ("Cm", "m", "C2"),
                        ("CQe", "Qe", "C3"), ("CQm", "Qm", "C4")):
        a1.plot(best["lam"], best[k], "-", color=col, label=f"{lab}, MEEP")
        a1.plot(lum["lam"], lum[k], "o", color=col, ms=4, mfc="none", label=f"{lab}, Lumerical (MENP demo)")
    a1.plot(best["lam"], best["flux"], "k:", label="total, MEEP flux")
    a1.set_yscale("log")
    a1.set_ylabel("Scattering cross-section (nm$^2$)", fontsize=12)
    a1.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    a2.plot(best["lam"], best["dphase"], "C5-", label="MEEP")
    a2.plot(lum["lam"], lum["dphase"], "o", color="C5", mfc="none", ms=4, label="Lumerical (MENP demo)")
    a2.axhline(0, color="0.5", lw=0.8)
    a2.set_ylabel("arg p$_x$ - arg(-ikT$_x$) (rad)", fontsize=11)
    a2.set_xlabel("Wavelength (nm)", fontsize=12)
    a2.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "disk_compare.png", dpi=150)


if __name__ == "__main__":
    main()
