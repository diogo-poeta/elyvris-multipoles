"""Analyse the MEEP GaN-nanodisk runs (meep_gan.py) and compare with Wang et al., arXiv:2111.08937.

What the paper states (checked against here):
  Fig. 1: D = 400 nm, H = 50 nm -> internal electric energy W_V peaks at 490 nm, scattering dip near it.
  Fig. 2: (D, H) = (346, 50), (298, 75), (268, 100) nm -> W_V peaks at 450 nm for all three.

W_V (paper's normalised internal electric energy) = integral of |E|^2 over the disk / (|E0|^2 * disk volume).
The paper also has the refractive index n^2 in the integral and the normalisation; for one material it cancels.
Scattering efficiency Q = C_sca / (pi R^2). Multipoles from elyvris_multipoles (exact and toroidal).

Run from the menp-v2 folder with the GPU Python:   python study/gan_disk/analyse_gan.py
"""
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import elyvris_multipoles as em                     # noqa: E402

PAPER_WV = {(400, 50): 490.0, (346, 50): 450.0, (298, 75): 450.0, (268, 100): 450.0}


def extremum(lam, y, kind, lo=410.0, hi=640.0):
    """Wavelength of the min or max of y in (lo, hi): parabola through log(y) at the 3 points around it."""
    sel = (lam > lo) & (lam < hi)
    lam, ly = lam[sel], np.log(y[sel])
    i = int(np.argmin(ly) if kind == "min" else np.argmax(ly))
    i = min(max(i, 1), len(ly) - 2)
    c = np.polyfit(lam[i - 1:i + 2], ly[i - 1:i + 2], 2)
    return -c[1] / (2 * c[0])


def analyse(path):
    d = np.load(path)
    x, y, z, f = d["x"], d["y"], d["z"], d["f"]
    R, H = float(d["diameter"]) / 2, float(d["height"])
    P = (d["Px"], d["Py"], d["Pz"])
    lam = em.C0 / f * 1e9
    s = np.argsort(lam)
    ex = em.multipoles(x, y, z, f, P=P, method="exact")
    to = em.multipoles(x, y, z, f, P=P, method="toroidal")
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    inside = (np.hypot(X, Y) < R) & (np.abs(Z) < H / 2)
    E2 = sum(np.abs(d[c]) ** 2 for c in ("Ex", "Ey", "Ez"))
    Wv = E2[inside].mean(axis=0)                 # mean of |E/E0|^2 over grid points inside the disk
    geo = np.pi * R**2
    out = dict(lam=lam[s], Wv=Wv[s], Q_flux=d["Csca_flux"][s] / geo, Q_sum=ex["Csum"][s] / geo,
               Q={k: ex[k][s] / geo for k in ("Cp", "Cm", "CQe", "CQm")}, Q_ponly=to["Cp"][s] / geo,
               Q_T=to["CT"][s] / geo,
               dphase=np.angle(np.exp(1j * (to["arg_p"][:, 0] - to["arg_mikT"][:, 0])))[s],
               rep=em.find_anapoles(ex, to, f), D=round(2 * R * 1e9), H=round(H * 1e9), res=float(d["res"]))
    out["peak_Wv"] = extremum(out["lam"], out["Wv"], "max")
    out["dip_flux"] = extremum(out["lam"], out["Q_flux"], "min")
    out["dip_sum"] = extremum(out["lam"], out["Q_sum"], "min")
    out["dip_Cp"] = extremum(out["lam"], out["Q"]["Cp"], "min")
    return out


def main():
    files = sorted(HERE.glob("D*H*_res*.npz"))
    runs = [analyse(p) for p in files]
    print("MEEP (this study) vs Wang et al., arXiv:2111.08937 (Lumerical, 2.5 nm mesh). Wavelengths in nm.\n")
    print(f"{'D/H (nm)':>10} {'cell':>7} {'W_V peak':>9} {'paper':>6} {'dip flux':>9} {'dip sum':>8} "
          f"{'dip Cp':>7}  indicator")
    for o in runs:
        ind = ", ".join(f"{a.level} at {a.wavelength_nm:.1f} (Cp dip depth {a.depth:.2g})" for a in o["rep"]) or "none"
        print(f"{o['D']:>5}/{o['H']:<4} {1e3 / o['res']:>5.1f}nm {o['peak_Wv']:>9.1f} "
              f"{PAPER_WV.get((o['D'], o['H']), float('nan')):>6.0f} {o['dip_flux']:>9.1f} {o['dip_sum']:>8.1f} "
              f"{o['dip_Cp']:>7.1f}  {ind}")
    plot(runs)


def plot(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig1 = [o for o in runs if (o["D"], o["H"]) == (400, 50)]
    if fig1:
        o = max(fig1, key=lambda o: o["res"])
        fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 11), sharex=True,
                                         gridspec_kw={"height_ratios": [1.2, 1.6, 0.9]})
        a1.plot(o["lam"], o["Q_flux"], "C3-", label="Q_sca, MEEP flux")
        a1.plot(o["lam"], o["Q_sum"], "k:", label="Q_sca, sum of exact multipoles")
        a1b = a1.twinx()
        a1b.plot(o["lam"], o["Wv"], "C0-", label="W_V (internal electric energy)")
        a1.axvline(490, color="0.5", ls="--", lw=1, label="paper: W_V peak 490 nm")
        a1.set_ylabel("Scattering efficiency", fontsize=12)
        a1b.set_ylabel("W_V", fontsize=12)
        h1, l1 = a1.get_legend_handles_labels()
        h2, l2 = a1b.get_legend_handles_labels()
        a1.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1.1, 1), fontsize=9)
        names = {"Cp": "ED (p + T, exact)", "Cm": "MD", "CQe": "EQ", "CQm": "MQ"}
        for i, (k, lab) in enumerate(names.items()):
            a2.semilogy(o["lam"], o["Q"][k], f"C{i}-", label=lab)
        a2.semilogy(o["lam"], o["Q_ponly"], "C0--", label="p only")
        a2.semilogy(o["lam"], o["Q_T"], "C4--", label="T (toroidal)")
        a2.semilogy(o["lam"], o["Q_sum"], "k-", label="sum")
        a2.set_ylabel("Scattering efficiency", fontsize=12)
        a2.legend(loc="upper left", bbox_to_anchor=(1.1, 1), fontsize=9)
        a3.plot(o["lam"], o["dphase"], "C5-", label="arg p_x - arg(-ikT_x)")
        a3.axhline(0, color="0.5", lw=1)
        a3.set_ylabel("Phase (rad)", fontsize=12)
        a3.set_xlabel("Wavelength (nm)", fontsize=12)
        a3.legend(loc="upper left", bbox_to_anchor=(1.1, 1), fontsize=9)
        fig.tight_layout()
        fig.savefig(HERE / "gan_D400H50.png", dpi=150)
    opt = [o for o in runs if PAPER_WV.get((o["D"], o["H"])) == 450.0]
    if opt:
        best = {}
        for o in opt:
            if (o["D"], o["H"]) not in best or o["res"] > best[(o["D"], o["H"])]["res"]:
                best[(o["D"], o["H"])] = o
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for i, o in enumerate(best.values()):
            ax.plot(o["lam"], o["Wv"] / o["Wv"].max(), f"C{i}-", label=f"D {o['D']} nm, H {o['H']} nm")
        ax.axvline(450, color="0.5", ls="--", lw=1, label="paper: W_V peak 450 nm")
        ax.set_xlabel("Wavelength (nm)", fontsize=12)
        ax.set_ylabel("W_V / max", fontsize=12)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
        fig.tight_layout()
        fig.savefig(HERE / "gan_450nm_disks.png", dpi=150)


if __name__ == "__main__":
    main()
