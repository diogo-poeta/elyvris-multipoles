"""Draw the figures of the results page from results.json, in a light and a dark version (SVG).

Run from the repository folder:   python docs/results/make_figures.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle
from matplotlib.transforms import Bbox               # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e6e6e6", ref="#b9b9b9",
                  s=["#257de0", "#f47230", "#00b894", "#6a4ce2"], ramp=["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"]),
    "dark": dict(bg="#0d1117", ink="#efefef", ink2="#a6a6a6", grid="#262c36", ref="#6d747e",
                 s=["#338ced", "#e76624", "#00a888", "#9887ef"], ramp=["#0d1117", "#0e3d7e", "#257de0", "#84b9f3", "#e6f1fe"]),
}
T = {}                                              # the theme in use


def style(theme):
    T.clear()
    T.update(THEMES[theme])
    plt.rcParams.update({
        "font.family": ["Ubuntu Sans", "DejaVu Sans"], "font.size": 12, "mathtext.fontset": "dejavusans",
        "figure.facecolor": T["bg"], "axes.facecolor": T["bg"], "savefig.facecolor": T["bg"], "text.color": T["ink"],
        "axes.edgecolor": T["ref"], "axes.labelcolor": T["ink2"], "xtick.color": T["ink2"], "ytick.color": T["ink2"],
        "axes.titlecolor": T["ink"], "axes.titlesize": 13, "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.grid": True, "grid.color": T["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 12, "svg.hashsalt": "elyvris-multipoles"})


def save_svg(fig, path, **options):
    """Keep Matplotlib path data free of trailing spaces in Git diffs."""
    fig.savefig(path, metadata={"Date": None}, **options)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")


def save(fig, name, theme):
    fig.savefig(HERE / f"{name}-{theme}.svg", metadata={"Date": None})
    plt.close(fig)


def legend(fig, ax, top=0.995, ncol=4, x=0.5, **kw):
    """One legend for the whole figure, above the panels."""
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(x, top), ncol=ncol, handlelength=1.8, columnspacing=1.6, **kw)


def dipole_style(theme):
    # The same channels and dash patterns are used in the sphere guide and Atlas.
    if theme == "dark":
        return "#b09ade", "#ddd9d0", "#efb653", ["#11161d", "#332c4b", "#59507e", "#816796"]
    return "#6a4d95", "#414853", "#995500", ["#ffffff", "#eae6f3", "#d0c4e3", "#ae99cc"]


def anapole(theme):
    d = R["disk"]
    m = d["map"]
    electric, toroidal, exact, ramp = dipole_style(theme)
    fig = plt.figure(figsize=(11.25, 4.7))
    if theme == "dark":
        fig.set_facecolor("#11161d")
    a = fig.add_axes([0.065, 0.165, 0.286, 0.685], facecolor="none")
    x, y = (np.linspace(m[k][0], m[k][-1], len(m[k])) for k in ("x_nm", "y_nm"))
    im = a.imshow(np.array(m["absE"]).T, extent=[x[0], x[-1], y[0], y[-1]], origin="lower",
                  interpolation="bilinear", vmin=0, cmap=LinearSegmentedColormap.from_list("field", ramp))
    a.streamplot(x, y, np.array(m["ReEx"]).T, np.array(m["ReEy"]).T,
                 color=T["ink"], linewidth=0.8, density=0.58, arrowsize=0.85)
    a.add_patch(Circle((0, 0), 155, fill=False, ec=exact, lw=1.2))
    a.grid(False)
    a.set(xlabel="x (nm)", ylabel="y (nm)", xticks=[-150, 0, 150], yticks=[-150, 0, 150])
    a.set_title(f"(a)  Midplane field at {m['at_nm']:.1f} nm")
    c = fig.colorbar(im, cax=fig.add_axes([0.36, 0.165, 0.012, 0.685]))
    c.outline.set_visible(False)
    c.set_label("|E| / |E₀|")
    b = fig.add_axes([0.535, 0.165, 0.44, 0.685], facecolor="none")
    lam = np.array(d["wavelength_nm"])
    for key, col, ls, label in (("Cp_only", electric, "--", "Electric term p"),
                                 ("CT", toroidal, ":", "Toroidal term T"),
                                 ("Cp_exact", exact, "-", "Exact electric dipole")):
        b.semilogy(lam, np.array(d[key]) * 1e-6, color=col, ls=ls, lw=2.3 if key == "Cp_exact" else 1.65, label=label)
    i = np.argmin(abs(lam - m["at_nm"]))
    b.axvline(lam[i], color=T["ref"], ls="--", lw=1, zorder=1)
    b.plot(lam[i], d["Cp_exact"][i] * 1e-6, "o", ms=5, color=exact)
    b.text(lam[i] + 4, 0.0065, f"{lam[i]:.1f} nm", ha="left", va="top", fontsize=11, color=exact)
    b.set(xlabel="Wavelength (nm)", ylabel="Cross-section (µm²)", xlim=(550, 750),
          xticks=[550, 600, 650, 700, 750], ylim=(0.0005, 0.7))
    b.grid(axis="x", visible=False)
    b.set_title("(b)  Dipole scattering")
    b.legend(loc="lower left", fontsize=11.5, labelspacing=0.38, handlelength=2.0)
    # Atlas stacks the two panels on narrow screens. Crop the same canvas at the gutter.
    if theme == "dark":
        for name, left, right in (("field", 0, 5), ("spectrum", 5, 11.25)):
            save_svg(fig, HERE / f"disk-{name}.svg", bbox_inches=Bbox.from_extents(left, 0, right, 4.7),
                     facecolor="auto")
    save_svg(fig, HERE / f"anapole-{theme}.svg", facecolor="auto")
    plt.close(fig)


def mie(theme):
    d = R["against_mie"]
    lam = np.array(d["wavelength_nm"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for ax, c in zip(axes, d["cases"]):
        for i, (k, lab) in enumerate((("Cp", "Electric dipole"), ("Cm", "Magnetic dipole"),
                                      ("CQe", "Electric quadrupole"), ("CQm", "Magnetic quadrupole"))):
            ax.plot(lam, np.array(c["mie"][k]) / 1e5, color=T["s"][i], alpha=0.45, lw=5, label=f"{lab}")
            ax.plot(lam[::5], np.array(c["package"][k])[::5] / 1e5, "o", color=T["s"][i], ms=5, mec=T["bg"], mew=0.8)
        ax.set_title(f"In {c['medium']} (n = {c['n_medium']:g})")
        ax.set(xlabel="Wavelength (nm)", xlim=(lam[0], lam[-1]), ylim=(0, None), xticks=[500, 600, 700, 800])
    axes[0].set_ylabel("Scattering cross-section (10⁵ nm²)")
    h, lab = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=T["ref"], lw=5), plt.Line2D([], [], color=T["ink2"], marker="o", ls="", ms=5)]
    fig.legend(h, lab + ["Mie theory", "elyvris-multipoles"], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=6,
               handlelength=1.2, columnspacing=1.2, fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.81, bottom=0.14, wspace=0.12)
    save(fig, "mie", theme)


def rotation(theme):
    cases = {c["particle"]: c for c in R["rotation"]}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    c = cases["disk"]
    lam = np.array(c["wavelength_nm"])
    a.plot(lam, np.array(c["menp"]) / 1e5, color=T["ref"], lw=7, label="Original data, both codes")
    a.plot(lam, np.array(c["menp_rotated"]) / 1e5, color=T["s"][1], label="Rotated by 90°, MENP")
    a.plot(lam, np.array(c["package_rotated"]) / 1e5, color=T["s"][0], ls=(0, (4, 2)), label="Rotated by 90°, elyvris-multipoles")
    a.set(xlabel="Wavelength (nm)", ylabel="Total scattering cross-section (10⁵ nm²)", xlim=(lam[0], lam[-1]), ylim=(0, None))
    a.set_title("Silicon disk")
    for name, ls in (("disk", "-"), ("sphere", (0, (1, 1.4)))):
        c = cases[name]
        lam = np.array(c["wavelength_nm"])
        for key, col in (("menp", T["s"][1]), ("package", T["s"][0])):
            change = 100 * (np.array(c[key + "_rotated"]) / np.array(c[key]) - 1)
            b.plot(lam, change, color=col, ls=ls)
            if key == "menp":
                i = int(np.argmax(np.abs(change)))
                b.annotate(f"{name}: {change[i]:+.0f} %".replace("-", "−"), (lam[i], change[i]), xytext=(10, 0) if name == "disk" else (-16, 2),
                           textcoords="offset points", ha="left" if name == "disk" else "right", va="center")
    b.set(xlabel="Wavelength (nm)", ylabel="Change after the rotation (%)", xlim=(400, 800))
    b.set_title("Error: disk (solid) and sphere (dotted)")
    legend(fig, a, ncol=3)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.81, bottom=0.14, wspace=0.17)
    save(fig, "rotation", theme)


def flux(theme):
    d = R["flux"]
    lam, ref = np.array(d["wavelength_nm"]), np.array(d["meep_flux"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    a.semilogy(lam, ref, color=T["ref"], lw=7, label="MEEP, power through a box")
    for L, col, ls, lab in (("2", T["s"][1], "-", "Dipoles and quadrupoles"), ("3", T["s"][0], (0, (4, 2)), "With octupoles"),
                            ("4", T["s"][2], "-", "With order 4")):
        tot = np.array(d["orders"][L]["total"])
        if L != "4":
            a.semilogy(lam, tot, color=col, ls=ls, label=lab)
        b.semilogy(lam, 100 * np.abs(tot / ref - 1), color=col, label=lab)
    a.set_title("Total scattering of the cylinder")
    a.set(xlabel="Wavelength (nm)", ylabel="Scattering cross-section (nm²)", xlim=(lam[0], lam[-1]))
    b.set_title("Difference from MEEP")
    b.set(xlabel="Wavelength (nm)", ylabel="Difference (%)", xlim=(lam[0], lam[-1]), yticks=[0.001, 0.01, 0.1, 1, 10],
          yticklabels=["0.001", "0.01", "0.1", "1", "10"])
    ha, la = a.get_legend_handles_labels()
    hb, lb = b.get_legend_handles_labels()
    fig.legend(ha[:1] + hb, la[:1] + lb, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.8)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.81, bottom=0.14, wspace=0.2)
    save(fig, "flux", theme)


def published(theme):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11, 5.0))
    s = R["sphere"]
    cell = np.array(s["cell_nm"])
    names = {"ED": "Electric dipole", "MD": "Magnetic dipole", "EQ": "Electric quadrupole", "MQ": "Magnetic quadrupole"}
    for i, (k, o) in enumerate(s["anapoles"].items()):
        a.plot(cell, 100 * (np.array(o["meep_kr"]) / o["mie_kr"] - 1), "o-", color=T["s"][i], ms=6, label=names[k])
    a.axhline(0, color=T["ink2"], lw=1.2)
    a.set(xlabel="MEEP cell size (nm)", ylabel="Shift of the anapole from theory (%)", xlim=(0, 10.6), ylim=(-2.15, 0.15))
    a.set_title("Sphere with n = 4")
    d = R["disk"]
    b.plot(d["lumerical"]["wavelength_nm"], np.array(d["lumerical"]["Csum"]) / 1e5, "o", color=T["ink2"], mfc="none", ms=5.5, mew=1.3,
           label="MENP's Lumerical fields")
    b.plot(d["wavelength_nm"], np.array(d["Csum"]) / 1e5, color=T["s"][0], label="Our MEEP fields")
    b.set(xlabel="Wavelength (nm)", ylabel="Total scattering (10⁵ nm²)", xlim=(550, 750), ylim=(0, None), xticks=[550, 600, 650, 700, 750])
    b.set_title("Silicon disk")
    rows = R["rectangle"]
    both = [r for r in rows if r["paper_nm"]]
    c.plot([r["width_nm"] for r in both], [r["paper_nm"] for r in both], "o", color=T["ink2"], mfc="none", ms=7, mew=1.5,
           label="Published figure")
    c.plot([r["width_nm"] for r in both], [r["dip_nm"] for r in both], "o-", color=T["s"][0], ms=5, label="Our MEEP fields")
    c.set(xlabel="Width (nm)", ylabel="Anapole wavelength (nm)")
    c.set_title("TiO₂ rectangle, UV-A")
    for ax in (a, b, c):
        ax.legend(loc="upper left", bbox_to_anchor=(-0.04, -0.17), ncol=1, fontsize=11, labelspacing=0.3, handlelength=1.4)
    fig.subplots_adjust(left=0.07, right=0.975, top=0.92, bottom=0.36, wspace=0.3)
    save(fig, "published", theme)


if __name__ == "__main__":
    for theme in THEMES:
        style(theme)
        for figure in (anapole, mie, rotation, flux, published):
            figure(theme)
    print("saved", len(list(HERE.glob("*.svg"))), "SVG files in", HERE.name)
