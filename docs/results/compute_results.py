"""Compute every number shown on the results page (docs/results/README.md) and save it in results.json.

It needs the field files, which are too large for the repository (about 2 GB). Each one can be made again:
  tests/data/sphere.npz, disk.npz        MENP's own demo fields      tools/get_menp_demo.sh
  tests/data/meep_cylinder_res150.npz    MEEP, silicon-like cylinder tools/meep_cylinder.py
  study/menp_disk/disk_res300.npz        MEEP, silicon disk          study/menp_disk/meep_disk.py
  study/sphere_n4/sphere_res*.npz        MEEP, sphere with n = 4     study/sphere_n4/meep_sphere.py
  study/uva_rectangle/...                MEEP, TiO2 rectangles       study/uva_rectangle/meep_rectangle.py
To redraw the figures you do not need them: make_figures.py reads results.json, which is in the repository.

Run from the repository folder:   python docs/results/compute_results.py
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in (ROOT, ROOT / "study", ROOT / "study" / "uva_rectangle", ROOT / "study" / "sphere_n4"):
    sys.path.insert(0, str(folder))
import elyvris_multipoles as em                     # noqa: E402
from elyvris_multipoles import mie                  # noqa: E402

NM2 = 1e18                                          # m^2 -> nm^2
KEYS = ("Cp", "Cm", "CQe", "CQm")
num = lambda a: [float(f"{v:.6g}") for v in np.ravel(a)]         # noqa: E731


def worst(a, b):
    """Largest relative difference |a / b - 1|."""
    return float(np.max(np.abs(np.asarray(a) / np.asarray(b) - 1)))


def against_mie():
    """Sphere of radius 100 nm in air, water and glass: multipoles from the internal field vs Mie theory."""
    wl, r, n_p = np.linspace(450e-9, 850e-9, 161), 100e-9, 3.5 + 0.05j
    pts, w = mie.sphere_quadrature(r, n_r=24, n_theta=24, n_phi=16)
    out = {"wavelength_nm": num(wl * 1e9), "cases": []}
    for name, n_m in (("air", 1.0), ("water", 1.33), ("glass", 1.45)):
        E = mie.fields(pts, wl, r, n_p, n_m, "inside")
        n = np.full((1, 1), n_p)
        ours = em.multipoles_points(pts, w, em.C0 / wl, E, (n, n, n), n_medium=n_m)
        ref = mie.multipole_cross_sections(wl, r, n_p, n_m)
        out["cases"].append({"medium": name, "n_medium": n_m, "max_rel_diff": max(worst(ours[k], ref[k]) for k in KEYS),
                             "package": {k: num(ours[k] * NM2) for k in KEYS}, "mie": {k: num(ref[k] * NM2) for k in KEYS}})
    return out


def rotation():
    """MENP's demo fields, as supplied and turned by 90 degrees about z. The cross-section must not change."""
    import menp_bug_check as mb
    out = []
    for name, fn, method in (("sphere", mb.exact_me, "exact"), ("disk", mb.toroidal_me, "toroidal")):
        d = dict(np.load(ROOT / "tests" / "data" / f"{name}.npz"))
        rot = mb.rotate(d, "z")
        lam = mb.c / d["f"].ravel() * 1e9
        s = np.argsort(lam)

        def package(q):
            return em.multipoles(*[q[k].ravel() for k in "xyzf"], (q["Ex"], q["Ey"], q["Ez"]),
                                 (q["n_x"], q["n_y"], q["n_z"]), method=method)["Csum"][s] * NM2
        menp0, menp90 = (mb.nm2(fn(mb.setup(q), fix_qm=False)["Csum"])[s] for q in (d, rot))
        ours0, ours90 = package(d), package(rot)
        i = int(np.argmax(np.abs(menp90 / menp0 - 1)))
        out.append({"particle": name, "wavelength_nm": num(lam[s]), "menp": num(menp0), "menp_rotated": num(menp90),
                    "package": num(ours0), "package_rotated": num(ours90), "menp_max_change": worst(menp90, menp0),
                    "menp_max_change_at_nm": float(lam[s][i]), "package_max_change": worst(ours90, ours0),
                    "package_vs_menp_unrotated": worst(ours0, menp0)})
    return out


def flux():
    """Cylinder of Canos Valero et al. 2021: sum of the multipoles vs the power MEEP measures through a box."""
    path = ROOT / "tests" / "data" / "meep_cylinder_res150.npz"
    d = em.read_meep_npz(path)
    with np.load(path) as raw:
        ref = raw["Csca_flux"]
    sph = em.spherical_multipoles(**d, l_max=4)
    lam = em.C0 / d["f"] * 1e9
    s = np.argsort(lam)
    out = {"wavelength_nm": num(lam[s]), "meep_flux": num(ref[s] * NM2), "orders": {}}
    for L in (2, 3, 4):
        tot = sph["CE"][:, :L].sum(1) + sph["CM"][:, :L].sum(1)
        out["orders"][str(L)] = {"total": num(tot[s] * NM2), "max_rel_diff": worst(tot, ref)}
    return out


def disk():
    """Silicon disk (D 310 nm, H 50 nm) of the MENP paper: our MEEP run vs MENP's Lumerical demo fields."""
    path = ROOT / "study" / "menp_disk" / "disk_res300.npz"
    d = em.read_meep_npz(path)
    lam = em.C0 / d["f"] * 1e9
    s = np.argsort(lam)
    ex, to = em.multipoles(**d), em.multipoles(**d, method="toroidal")
    q = dict(np.load(ROOT / "tests" / "data" / "disk.npz"))
    lum = em.multipoles(*[q[k].ravel() for k in "xyzf"], (q["Ex"], q["Ey"], q["Ez"]), (q["n_x"], q["n_y"], q["n_z"]))
    lam_l = em.C0 / q["f"].ravel() * 1e9
    t = np.argsort(lam_l)
    # |E| and Re(E) in the middle plane, at the wavelength where the exact electric dipole is smallest
    i = int(s[np.argmin(np.where((lam[s] > 600) & (lam[s] < 680), ex["Cp"][s], np.inf))])
    with np.load(path) as raw:
        E = np.stack([raw[c][:, :, :, i] for c in ("Ex", "Ey", "Ez")])
        z = raw["z"]
    k = np.flatnonzero(np.isclose(np.abs(z), np.abs(z).min()))       # the one or two planes nearest z = 0
    E = E[:, :, :, k].mean(axis=-1)
    amp = np.sqrt((np.abs(E) ** 2).sum(0))
    E = E * np.exp(-1j * np.angle(E[0][np.unravel_index(np.argmax(np.abs(E[0])), E[0].shape)]))   # phase of largest Ex
    return {"wavelength_nm": num(lam[s]), "Csum": num(ex["Csum"][s] * NM2), "Cp_exact": num(ex["Cp"][s] * NM2),
            "Cp_only": num(to["Cp"][s] * NM2), "CT": num(to["CT"][s] * NM2),
            "lumerical": {"wavelength_nm": num(lam_l[t]), "Csum": num(lum["Csum"][t] * NM2)},
            "map": {"at_nm": float(lam[i]), "x_nm": num(d["x"] * 1e9), "y_nm": num(d["y"] * 1e9),
                    "absE": [num(np.round(row, 3)) for row in amp],
                    "ReEx": [num(np.round(row, 3)) for row in E[0].real], "ReEy": [num(np.round(row, 3)) for row in E[1].real]}}


def sphere():
    """Sphere with n = 4 (Gurvitz et al. 2019): anapole positions from MEEP vs exact Mie theory."""
    import analyse_sphere as a
    runs = sorted((a.analyse(p) for p in a.HERE.glob("sphere_res*.npz")), key=lambda o: o["res"])
    fine = np.arange(1.0, 2.1, 1e-5)
    M = a.mie_all(fine, runs[0]["n"], runs[0]["r"])
    out = {"cell_nm": num([o["cell"] for o in runs]), "anapoles": {}}
    for k in KEYS:
        sel = np.abs(fine - a.PAPER_DIP[k]) < 0.05
        exact = fine[sel][np.argmin(M[k][sel])]
        out["anapoles"][a.NAMES[k]] = {"paper_kr": a.PAPER_DIP[k], "mie_kr": float(round(exact, 5)),
                                       "meep_kr": num([a.extremum(o["kr"], o["Q"][k], "min", exact) for o in runs])}
    return out


def rectangle():
    """TiO2 rectangle of Poeta et al. 2024: anapole wavelength against width (paper values read from Fig. 3c by eye)."""
    import analyse_sweep as a
    rows = []
    for w, paper in a.PAPER.items():
        d = em.read_meep_npz(a.path(w))
        lam = em.C0 / d["f"] * 1e9
        s = np.argsort(lam)
        rows.append({"width_nm": w, "paper_nm": paper, "dip_nm": round(float(a.dip(lam[s], em.multipoles(**d)["Csum"][s])), 2)})
    return rows


if __name__ == "__main__":
    res = {fn.__name__: fn() for fn in (against_mie, rotation, flux, disk, sphere, rectangle)}
    (HERE / "results.json").write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8", newline="\n")
    print("Package vs exact Mie theory, largest relative difference of any multipole:")
    for c in res["against_mie"]["cases"]:
        print(f"  {c['medium']:6s} {c['max_rel_diff']:.1e}")
    print("Rotation of MENP's demo fields by 90 degrees, largest change of the total:")
    for c in res["rotation"]:
        print(f"  {c['particle']:6s} MENP {100 * c['menp_max_change']:.1f} % at {c['menp_max_change_at_nm']:.0f} nm,"
              f" package {c['package_max_change']:.1e};  unrotated, package vs MENP {c['package_vs_menp_unrotated']:.1e}")
    print("Cylinder, sum of multipoles vs MEEP's flux, largest difference:")
    for L, o in res["flux"]["orders"].items():
        print(f"  orders up to {L}: {100 * o['max_rel_diff']:.2f} %")
    print("Sphere n = 4, anapole position kr: paper, exact Mie, MEEP at", res["sphere"]["cell_nm"], "nm cells")
    for k, o in res["sphere"]["anapoles"].items():
        print(f"  {k} {o['paper_kr']:.3f} {o['mie_kr']:.4f} {o['meep_kr']}  finest {100 * (o['meep_kr'][-1] / o['mie_kr'] - 1):+.2f} %")
    diff = [o["dip_nm"] - o["paper_nm"] for o in res["rectangle"] if o["paper_nm"]]
    print(f"TiO2 rectangles, ours minus paper: mean {np.mean(diff):+.1f} nm, from {min(diff):+.1f} to {max(diff):+.1f} nm")
    print(f"Silicon disk: field map at {res['disk']['map']['at_nm']:.1f} nm")
