"""Draw the pictures of GETTING-STARTED.md, in a light and a dark version (SVG).
Timings come from timing.json (time_gpu_cpu.py). Run from the repository folder:  python docs/guide/make_figures.py"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "results"))
import make_figures as base                         # noqa: E402  (docs/results/make_figures.py: colours and style)
import elyvris_multipoles as em                     # noqa: E402

plt, T = base.plt, base.T
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch    # noqa: E402


def save(fig, name, theme):
    fig.savefig(HERE / f"{name}-{theme}.svg", metadata={"Date": None})
    plt.close(fig)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, text="", edge=None, fill=None, size=15):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill or T["bg"], ec=edge or T["ref"], lw=2))
    ax.text(x + w / 2, y + h * (0.66 if text else 0.5), title, ha="center", va="center", fontsize=size, color=T["ink"])
    if text:
        ax.text(x + w / 2, y + h * 0.29, text, ha="center", va="center", fontsize=12, color=T["ink2"])


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=18, color=T["ink2"], lw=2))


def before_now(theme):
    fig, ax = canvas(9.6, 4.9)
    o, b = T["s"][1], T["s"][0]
    ax.text(0.2, 4.55, "Before", fontsize=19, color=o)
    box(ax, 0.2, 3.0, 2.5, 1.2, "Lumerical", "simulation, paid", o)
    box(ax, 3.55, 3.0, 2.5, 1.2, "MATLAB + MENP", "MATLAB is paid, MENP is free", o, size=14)
    box(ax, 6.9, 3.0, 2.5, 1.2, "Your result", "particle in empty space or air")
    ax.text(0.2, 2.2, "Now", fontsize=19, color=b)
    box(ax, 0.2, 0.35, 2.5, 1.5, "Any of these", "MEEP, free\nor Lumerical, if you have it\nor a sphere, built in", b)
    box(ax, 3.55, 0.35, 2.5, 1.5, "elyvris-multipoles", "free, runs in Python", b, size=14)
    box(ax, 6.9, 0.35, 2.5, 1.5, "Your result", "in air, water or glass")
    for y in (3.6, 1.1):
        arrow(ax, 2.78, 3.48, y)
        arrow(ax, 6.13, 6.83, y)
    save(fig, "before-now", theme)


def page_map(theme):
    fig, ax = canvas(9.6, 5.3)
    g, b = T["grid"], T["s"][0]
    ax.add_patch(FancyBboxPatch((0.15, 0.15), 5.2, 5.0, boxstyle="round,pad=0,rounding_size=0.12", fc=T["bg"], ec=T["ref"], lw=2))
    ax.text(0.4, 4.78, "diogo-poeta / elyvris-multipoles", fontsize=12.5, va="center")
    ax.text(0.4, 4.3, "Code", fontsize=12, va="center")
    ax.text(1.35, 4.3, "Issues", fontsize=12, va="center")
    ax.plot([0.15, 5.35], [4.05, 4.05], color=T["ref"], lw=1)
    ax.add_patch(FancyBboxPatch((3.75, 3.5), 1.1, 0.38, boxstyle="round,pad=0,rounding_size=0.08", fc="#238636", ec="none"))
    ax.text(4.3, 3.69, "Code ▾", fontsize=12, color="white", ha="center", va="center", family="DejaVu Sans")
    for i, name in enumerate(("docs", "elyvris_multipoles", "examples", "GETTING-STARTED.md", "README.md")):
        y = 3.2 - 0.3 * i
        ax.add_patch(FancyBboxPatch((0.4, y - 0.09), 0.2, 0.17, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=b if i < 3 else T["bg"], ec=b if i < 3 else T["ink2"], lw=1.2))
        ax.text(0.75, y, name, fontsize=11.5, va="center", color=T["ink2"])
    ax.add_patch(FancyBboxPatch((0.4, 0.35), 4.7, 1.25, boxstyle="round,pad=0,rounding_size=0.08", fc=T["bg"], ec=T["ref"], lw=1.2))
    ax.text(0.6, 1.32, "elyvris-multipoles", fontsize=13, va="center")
    for y, w in ((1.0, 4.2), (0.78, 3.9), (0.56, 3.2)):
        ax.plot([0.6, w], [y, y], color=g, lw=5)
    notes = ((1, 2.2, 4.3, 4.3, "Issues", "ask a question or report a problem"),
             (2, 5.08, 3.69, 3.4, "Green Code button", "then Download ZIP: get everything"),
             (3, 3.15, 2.6, 2.5, "Files and folders", "blue squares are folders; click to look inside"),
             (4, 4.75, 1.32, 1.3, "The front page", "scroll down to read it"))
    for num, x, y, ty, title, text in notes:
        for cx, cy in ((x, y), (5.8, ty)):
            ax.add_patch(Circle((cx, cy), 0.17, fc=T["s"][1], ec="none", zorder=5))
            ax.text(cx, cy - 0.01, str(num), color="white", ha="center", va="center", fontsize=12, zorder=6)
        ax.text(6.12, ty + 0.02, title, fontsize=14, va="center")
        ax.text(6.12, ty - 0.3, text, fontsize=11, va="center", color=T["ink2"])
    save(fig, "page-map", theme)


def speed(theme):
    rows = json.loads((HERE / "timing.json").read_text(encoding="utf-8"))["rows"][1:]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    y = np.arange(len(rows))[::-1].astype(float)
    top = max(r["cpu_s"] for r in rows)
    for yi, r in zip(y, rows):
        for dy, key, col in ((0.19, "cpu_s", T["s"][1]), (-0.19, "gpu_s", T["s"][0])):
            ax.barh(yi + dy, r[key], height=0.33, color=col, label={"cpu_s": "CPU (the normal processor)", "gpu_s": "GPU (the graphics card)"}[key] if yi == y[0] else None)
            v = r[key]
            ax.text(v + top * 0.01, yi + dy, f"{v:.1f} s" if v < 10 else f"{v:.0f} s", va="center", fontsize=12.5)
    ax.set_yticks(y, [f"{r['side']} × {r['side']} × {r['side']}" for r in rows], fontsize=12.5)
    ax.set(xlabel="Time (seconds), shorter is better", ylabel="Grid points in the particle's box", xlim=(0, top * 1.1))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=2)
    fig.subplots_adjust(left=0.19, right=0.975, top=0.88, bottom=0.14)
    save(fig, "speed", theme)


def first(theme):
    """The curves of examples/first_anapole.py, in the colours of the other figures."""
    wl, radius, index = np.linspace(450e-9, 650e-9, 101), 102e-9, 4.0
    pts, w = em.mie.sphere_quadrature(radius, n_r=20, n_theta=20, n_phi=16)
    E = em.mie.fields(pts, wl, radius, index, 1.0, "inside")
    n = np.full((1, 1), complex(index))
    r = em.multipoles_points(pts, w, em.C0 / wl, E, (n, n, n), method="exact")
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for i, (k, lab) in enumerate((("Cp", "Electric dipole"), ("Cm", "Magnetic dipole"), ("CQe", "Electric quadrupole"), ("CQm", "Magnetic quadrupole"))):
        ax.plot(wl * 1e9, r[k] * 1e12, color=T["s"][i], lw=3 if k == "Cp" else 2, label=lab)
    top = max(r[k].max() for k in ("Cp", "Cm", "CQe", "CQm")) * 1e12
    ax.annotate("the anapole:\nthe electric dipole goes dark", (550, 0.0), xytext=(485, top * 0.45), fontsize=12.5, color=T["ink"], ha="left",
                arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.6, shrinkB=4))
    ax.set(xlabel="Wavelength (nm)", ylabel="Scattered light (µm²)", xlim=(450, 650), ylim=(0, None))
    base.legend(fig, ax, top=1.0)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.88, bottom=0.14)
    save(fig, "first-anapole", theme)


if __name__ == "__main__":
    for theme in base.THEMES:
        base.style(theme)
        for figure in (before_now, page_map, speed, first):
            figure(theme)
    print("saved the pictures in docs/guide")
