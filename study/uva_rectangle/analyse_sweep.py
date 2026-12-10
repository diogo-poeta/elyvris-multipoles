"""Width sweep of the UV-A TiO2 rectangle (Fig. 3c of Poeta et al., Opt. Lett. 49, 7198 (2024)).

L = 190 nm and h = 100 nm fixed, width w from 145 to 190 nm, MEEP with 5 nm cells (meep_rectangle.py).
For each width: dip of the total multipole scattering, dip of the exact electric dipole Cp, and the
anapole indicator. Compared with the paper's Fig. 3c, read by eye (about +-2 nm).

Run from the menp-v2 folder with the GPU Python:
    python study/uva_rectangle/analyse_sweep.py
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import elyvris_multipoles as em                     # noqa: E402
from analyse_rectangle import dip                  # noqa: E402

# Fig. 3c, read by eye from the published figure (nm); None = the paper reports no anapole
PAPER = {145: 356, 150: 359, 155: 363, 160: 367, 165: 373, 170: 377, 175: 380, 180: 383, 190: None}


def path(w):
    return HERE / "rect_res200.npz" if w == 160 else HERE / "sweep" / f"rect_w{w}_res200.npz"


def main():
    rows = []
    for w in PAPER:
        if not path(w).exists():
            print(f"w = {w}: no data yet")
            continue
        d = em.read_meep_npz(path(w))
        lam = em.C0 / d["f"] * 1e9
        ex = em.multipoles(**d, method="exact")
        to = em.multipoles(**d, method="toroidal")
        rep = em.find_anapoles(ex, to, d["f"])
        s = np.argsort(lam)
        tot, cp = ex["Csum"][s] * 1e18, ex["Cp"][s] * 1e18
        best = max(rep, key=lambda a: ["none", "weak", "probable", "strong"].index(a.level)) if rep else None
        rows.append((w, dip(lam[s], tot), dip(lam[s], cp), best, lam[s], tot))
    print(" w (nm)  paper   dip total  dip Cp   total - paper   indicator")
    for w, dt, dc, best, _, _ in rows:
        p = PAPER[w]
        diff = f"{dt - p:+6.1f}" if p else "   -  "
        ind = f"{best.level} at {best.wavelength_nm:.1f} nm, Cp depth {best.depth:.3f}" if best else "none found"
        print(f"  {w:4d}   {str(p) if p else 'none':>5s}    {dt:7.1f}   {dc:7.1f}      {diff}        {ind}")
    both = [(w, dt) for w, dt, *_ in rows if PAPER[w]]
    if len(both) >= 3:
        w_, dt_ = np.array(both, dtype=float).T
        pw = np.array([PAPER[int(w)] for w in w_], dtype=float)
        a_ours, a_pap = np.polyfit(w_, dt_, 1)[0], np.polyfit(w_, pw, 1)[0]
        print(f"\nSlope d(lambda)/dw: ours {a_ours:.2f}, paper {a_pap:.2f} (nm of wavelength per nm of width)")
        print(f"Mean offset ours - paper: {np.mean(dt_ - pw):+.1f} nm, spread (std) {np.std(dt_ - pw):.1f} nm")
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    cmap = plt.get_cmap("viridis")
    for i, (w, dt, _, _, lam, tot) in enumerate(rows):
        a1.plot(lam, tot, color=cmap(i / max(len(rows) - 1, 1)), label=f"w = {w} nm")
    a1.set_yscale("log")
    a1.set_xlabel("Wavelength (nm)", fontsize=12)
    a1.set_ylabel("Total scattering cross-section (nm$^2$)", fontsize=12)
    a1.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    w_ = [r[0] for r in rows if PAPER[r[0]]]
    a2.plot(w_, [PAPER[w] for w in w_], "ks", label="paper Fig. 3c (read by eye)")
    a2.plot([r[0] for r in rows], [r[1] for r in rows], "C0o-", label="MEEP + elyvris_multipoles, dip of total (5 nm cells)")
    a2.plot([r[0] for r in rows], [r[2] for r in rows], "C1^--", label="same, dip of exact Cp")
    a2.set_xlabel("Width w (nm)", fontsize=12)
    a2.set_ylabel("Anapole wavelength (nm)", fontsize=12)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "sweep_width.png", dpi=150)


if __name__ == "__main__":
    main()
