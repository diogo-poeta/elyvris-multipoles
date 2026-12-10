"""Calibrate the anapole indicator on Mie spheres (decision D7, approved by Diogo on 5 Dec 2026).

Two steps, run in the project folder (the run step needs CuPy and a CUDA GPU):
    python tools/calibrate_indicator.py run        # GPU, writes study/calibration/candidates.npz
    python tools/calibrate_indicator.py analyse    # CPU, writes study/calibration/report.md
Options of run: --quick (6 spheres, to test the script), --staircase-every N (default 6).

TRUTH (the definition approved on 5 Dec 2026). For a sphere, Mie theory gives the exact electric
dipole scattering C_ED = (6 pi / k^2) |a_1|^2 (Bohren & Huffman 1983, ch. 4). A true anapole is a
local minimum of C_ED, computed with 0.05 nm wavelength steps, that is at least 10x below the
smaller of its two neighbouring peaks (Miroshnichenko et al., Nat. Commun. 6, 8069 (2015)). The
p-T split is not part of the truth: it depends on the basis and the origin. Truth with 5x and 20x
is reported too. Minima closer than 20 nm to the band edges are not scored, and neither are reports
there (a dip at the edge of a spectrum cannot be seen as a dip).

WHAT IS TESTED. The indicator as users run it: exact and toroidal multipoles from the internal
field, with wavelength steps of 2, 5, 10 and 15 nm, from
  - "quad": Gauss quadrature over the sphere (no grid error), for every sphere;
  - "grid": the field sampled at the centres of cubic cells of size radius/20 that lie inside the
    sphere (a staircase surface, as in a solver export), 5 nm steps, for every N-th sphere.
For every local minimum of the exact Cp, the run stores the values behind the signs (depth, ratio,
phase, split delta), using find_anapoles() with limits that let every dip through. The analysis then
applies any set of limits without recomputing.

THE SET. Constant index n = 2.0 ... 4.5 with absorption kappa = 0, 0.02, 0.1; silicon from MENP's
sphere demo (dispersive, 400-1000 nm only); in air (1.0), water (1.33) and glass (1.5); radius
50-300 nm in 25 nm steps; wavelength 400-1200 nm. Spheres are split at random (seed 7) into
two thirds for choosing the limits and one third for reporting the accuracy.

HOW THE LIMITS WERE CHOSEN (5 Dec 2026). A first automatic search (best F1 on the two thirds) was
degenerate: it switched signs B2 and D off, because on spheres the Cp depth alone separates true
anapoles from other dips (for a sphere the exact Cp is the truth's own quantity). The adopted
change is the one the data support: the depth limit 3x -> 10x, which matches the truth's
definition; ratio, phase and split stay (0.5, 0.5, 0.2), so that "strong" keeps its meaning (the
p-T picture holds). The report (study/calibration/report.md) shows both sets on the test third.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import elyvris_multipoles as em
from elyvris_multipoles import mie
from elyvris_multipoles.indicator import THRESHOLDS, _local_minima, _neighbourhood, _refine_min

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "study" / "calibration"
NM = 1e-9
TRUTH_STEP = 0.05          # nm
EDGE = 20.0                # nm: minima and reports this close to a band edge are not scored
STEPS = (2, 5, 10, 15)     # nm
TRUTH_DEPTHS = (5, 10, 20)
MAIN_DEPTH = 10
SEED = 7


# ------------------------------------------------------------------------------------- the set

def silicon_index():
    """n(lambda) of silicon, 400-1000 nm, from MENP's sphere demo (as in tests/test_published.py)."""
    sys.path.insert(0, str(ROOT))
    from tests._helpers import load_demo
    d = load_demo("sphere")
    lam = em.C0 / d["f"].ravel() / NM
    n = np.array([d["n_x"][..., i].flat[np.argmax(np.abs(d["n_x"][..., i]))] for i in range(len(lam))])
    o = np.argsort(lam)
    return lambda l: np.interp(l, lam[o], n[o].real) + 1j * np.interp(l, lam[o], n[o].imag)


def sphere_set():
    out = []
    for n_m in (1.0, 1.33, 1.5):
        for r in range(50, 301, 25):
            for n in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
                for kappa in (0.0, 0.02, 0.1):
                    out.append(dict(material=f"n={n}+{kappa}i", n=n + 1j * kappa, n_m=n_m, r=float(r), band=(400.0, 1200.0)))
            out.append(dict(material="Si (MENP demo)", n=None, n_m=n_m, r=float(r), band=(400.0, 1000.0)))
    for i, s in enumerate(out):
        s["id"] = i
    return out


def index_of(s, lam_nm, si):
    return si(lam_nm) if s["n"] is None else np.full(len(lam_nm), s["n"], dtype=complex)


# ------------------------------------------------------------------------------------- truth

def truth(s, si):
    """Minima of the exact ED scattering C_ED = 6 pi |a_1|^2 / k^2, 0.05 nm steps: (lambda, depth)."""
    lam = np.arange(s["band"][0], s["band"][1] + TRUTH_STEP / 2, TRUTH_STEP)
    k = 2 * np.pi * s["n_m"] / (lam * NM)
    m = index_of(s, lam, si) / s["n_m"]
    a1 = mie.coefficients(1, m, k * s["r"] * NM)[0][0]
    C = 6 * np.pi * np.abs(a1) ** 2 / k**2
    out = []
    for i in _local_minima(C):
        lo, hi = _neighbourhood(C, i)
        depth = C[i] / min(C[lo:i + 1].max(), C[i:hi + 1].max())
        out.append((_refine_min(lam, C, i), depth))
    return out


# ------------------------------------------------------------------------------------- run (GPU)

def wavelengths(band):
    """Union of the 2 nm and 5 nm grids over the band (10 and 15 nm steps are subsets of 5 nm)."""
    a = np.arange(band[0], band[1] + 0.5, 2.0)
    b = np.arange(band[0], band[1] + 0.5, 5.0)
    return np.unique(np.round(np.concatenate([a, b]), 6))


def subset(lam, band, step):
    want = np.arange(band[0], band[1] + 0.5, step)
    return np.flatnonzero(np.isin(np.round(lam, 6), np.round(want, 6)))


def quadrature(s, lam):
    """Gauss points for the sphere, enough for the internal field's oscillations."""
    kmax = 2 * np.pi * s["n_m"] / (lam.min() * NM)
    nq = int(np.clip(np.ceil(abs(s["n_max_index"]) / s["n_m"] * kmax * s["r"] * NM) + 10, 16, 40))
    return mie.sphere_quadrature(s["r"] * NM, n_r=nq, n_theta=nq, n_phi=nq)


def staircase(s):
    h = s["r"] * NM / 20
    ax = (np.arange(-21, 21) + 0.5) * h
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    inside = X**2 + Y**2 + Z**2 < (s["r"] * NM) ** 2
    pts = np.stack([X[inside], Y[inside], Z[inside]], axis=1)
    return pts, np.full(len(pts), h**3)


def spectra(s, pts, w, lam, n_p):
    """Exact and toroidal multipoles from the Mie internal field on the points."""
    E = mie.fields(pts, lam * NM, s["r"] * NM, n_p, s["n_m"], "inside")
    P = tuple((n_p[None, :] ** 2 - s["n_m"] ** 2) * e for e in E)
    f = em.C0 / (lam * NM)
    ex = em.multipoles_points(pts, w, f, P=P, n_medium=s["n_m"], method="exact")
    to = em.multipoles_points(pts, w, f, P=P, n_medium=s["n_m"], method="toroidal")
    return ex, to


ALL_DIPS = {"depth": 1.0, "ratio": 1e9, "phase": 1e9, "split": 1e9}    # every Cp minimum is reported


def candidates(ex, to, lam, idx):
    f = em.C0 / (lam[idx] * NM)
    sel = lambda d: {k: v[idx] for k, v in d.items() if k in ("Cp", "Cm", "CQe", "CQm", "p", "D", "CD")}  # noqa: E731
    found = em.find_anapoles(sel(ex), sel(to), f, thresholds=ALL_DIPS)
    return [(a.wavelength_nm, a.depth, a.ratio, a.phase_rad, a.split_delta) for a in found]


def run(quick, staircase_every):
    import cupy as cp
    OUT.mkdir(parents=True, exist_ok=True)
    si = silicon_index()
    spheres = sphere_set()
    if quick:
        spheres = [spheres[i] for i in (0, 40, 120, 250, 400, 600)]
    rows, truths, quad_err = [], [], []
    t0 = time.time()
    for count, s in enumerate(spheres):
        lam = wavelengths(s["band"])
        n_p = index_of(s, lam, si)
        s["n_max_index"] = np.max(np.abs(n_p))
        for lam_t, depth in truth(s, si):
            truths.append((s["id"], lam_t, depth))
        pts, w = quadrature(s, lam)
        ex, to = spectra(s, pts, w, lam, n_p)
        # quality of the quadrature: exact Cp against Mie's a_1 (no grid error expected)
        k = 2 * np.pi * s["n_m"] / (lam * NM)
        a1 = mie.coefficients(1, n_p / s["n_m"], k * s["r"] * NM)[0][0]
        Cp_mie = 6 * np.pi * np.abs(a1) ** 2 / k**2
        quad_err.append((s["id"], float(np.max(np.abs(ex["Cp"] - Cp_mie)) / np.max(Cp_mie)), len(pts)))
        for step in STEPS:
            for c in candidates(ex, to, lam, subset(lam, s["band"], step)):
                rows.append((s["id"], 0, step) + c)
        if s["id"] % staircase_every == 0:
            pts, w = staircase(s)
            idx5 = subset(lam, s["band"], 5)
            ex, to = spectra(s, pts, w, lam[idx5], n_p[idx5])
            for c in candidates(ex, to, lam[idx5], np.arange(len(idx5))):
                rows.append((s["id"], 1, 5) + c)
        cp.get_default_memory_pool().free_all_blocks()
        if count % 20 == 0 or quick:
            print(f"{count + 1}/{len(spheres)} spheres, {time.time() - t0:.0f} s; last: {s['material']} "
                  f"in n_m={s['n_m']}, r={s['r']:.0f} nm, {len(pts)} grid points, quadrature error "
                  f"{quad_err[-1][1]:.1e}", flush=True)
    meta = [{k: (str(v) if k == "n" else v) for k, v in s.items() if k != "n_max_index"} for s in spheres]
    np.savez(OUT / ("candidates_quick.npz" if quick else "candidates.npz"),
             rows=np.array(rows, dtype=float), truths=np.array(truths, dtype=float),
             quad_err=np.array(quad_err, dtype=float), spheres=json.dumps(meta),
             staircase_every=staircase_every)
    print(f"done: {len(spheres)} spheres, {len(rows)} candidate dips, {len(truths)} truth minima, "
          f"{time.time() - t0:.0f} s; worst quadrature error {max(q[1] for q in quad_err):.1e}")


# ------------------------------------------------------------------------------------- analyse (CPU)

def score(rows, truths, spheres, th, level, truth_depth):
    """Precision and recall of the reports at `level` or better, against truth minima of the
    given depth. rows: (sphere, kind, step, lam, depth, ratio, phase, delta)."""
    band = {s["id"]: s["band"] for s in spheres}
    A = rows[:, 4] <= 1 / th["depth"]
    B1 = rows[:, 5] < th["ratio"]
    B2 = np.abs(rows[:, 6]) < th["phase"]
    D = rows[:, 7] < th["split"]
    strong = A & B1 & B2 & D
    probable = A & (B1 | B2)
    weak = A | B1 | B2
    rep = {"strong": strong, "probable": strong | probable, "weak": strong | probable | weak}[level]
    lo = np.array([band[int(i)][0] for i in rows[:, 0]]) + EDGE
    hi = np.array([band[int(i)][1] for i in rows[:, 0]]) - EDGE
    rep = rep & (rows[:, 3] >= lo) & (rows[:, 3] <= hi)
    t = truths[truths[:, 2] <= 1 / truth_depth]
    tlo = np.array([band[int(i)][0] for i in t[:, 0]]) + EDGE
    thi = np.array([band[int(i)][1] for i in t[:, 0]]) - EDGE
    t = t[(t[:, 1] >= tlo) & (t[:, 1] <= thi)]
    tol = np.maximum(2.0, rows[:, 2] / 2)
    true_rep, found = 0, set()
    for j in np.flatnonzero(rep):
        near = np.flatnonzero((t[:, 0] == rows[j, 0]) & (np.abs(t[:, 1] - rows[j, 3]) <= tol[j]))
        if len(near):
            true_rep += 1
            found.add(int(near[np.argmin(np.abs(t[near, 1] - rows[j, 3]))]))
    n_rep = int(rep.sum())
    return dict(reports=n_rep, true_reports=true_rep, truths=len(t), found=len(found),
                precision=true_rep / n_rep if n_rep else float("nan"),
                recall=len(found) / len(t) if len(t) else float("nan"))


def load(quick=False):
    """The run's data, and the random split into choosing (2/3) and test (1/3) spheres."""
    d = np.load(OUT / ("candidates_quick.npz" if quick else "candidates.npz"))
    rows, truths, spheres = d["rows"], d["truths"], json.loads(str(d["spheres"]))
    ids = np.array([s["id"] for s in spheres])
    test_ids = set(np.random.default_rng(SEED).choice(ids, size=len(ids) // 3, replace=False).tolist())
    every = int(d["staircase_every"]) if "staircase_every" in d.files else 6
    return dict(rows=rows, truths=truths, spheres=spheres, test_ids=test_ids, every=every,
                quad_err=d["quad_err"])


def test_part(data, kind, step):
    """Rows and truth minima of the test spheres, for one input kind (0 quad, 1 grid) and step."""
    rows, truths, test_ids = data["rows"], data["truths"], data["test_ids"]
    m = np.array([int(i) in test_ids for i in rows[:, 0]]) & (rows[:, 1] == kind) & (rows[:, 2] == step)
    t = truths[np.array([int(i) in test_ids for i in truths[:, 0]])]
    if kind == 1:                       # only the spheres that were also run on a grid
        t = t[t[:, 0].astype(int) % data["every"] == 0]
    return rows[m], t


def analyse(quick):
    from elyvris_multipoles.indicator import THRESHOLDS_BEFORE_D7
    data = load(quick)
    rows, truths, spheres = data["rows"], data["truths"], data["spheres"]
    sx = {s["id"]: s for s in spheres}
    fmt = lambda sc: f"{sc['reports']} | {sc['precision']:.3f} | {sc['recall']:.3f}"  # noqa: E731
    lines = ["# Anapole indicator calibration on Mie spheres (D7)", "",
             f"Run: {len(spheres)} spheres, {len(data['test_ids'])} of them held out for this report "
             f"(seed {SEED}); {len(rows)} Cp dips; {len(truths)} minima of the exact ED scattering.",
             f"Worst quadrature error (exact Cp against Mie, relative to the peak): {data['quad_err'][:, 1].max():.1e}.",
             "Definitions: tools/calibrate_indicator.py. \"Right\" = share of reports that are true anapoles "
             f"(truth depth {MAIN_DEPTH}x); \"found\" = share of true anapoles reported.", ""]

    # 1. what the signs look like at true anapoles and at other Cp dips (test spheres, quad, 5 nm)
    R, T = test_part(data, 0, 5)
    band = {s["id"]: s["band"] for s in spheres}
    inner = lambda i, l: band[int(i)][0] + EDGE <= l <= band[int(i)][1] - EDGE  # noqa: E731
    R = R[[inner(r[0], r[3]) for r in R]]
    T = T[[inner(t[0], t[1]) for t in T] if len(T) else []]
    deep = T[T[:, 2] <= 1 / MAIN_DEPTH]
    is_true = np.array([np.any((deep[:, 0] == r[0]) & (np.abs(deep[:, 1] - r[3]) <= max(2, r[2] / 2))) for r in R])
    pct = lambda v: " / ".join(f"{p:.3g}" for p in np.percentile(v, [5, 50, 95])) if len(v) else "-"  # noqa: E731
    lines += ["## The signs at true anapoles and at other Cp dips (test spheres, exact field, 5 nm)", "",
              f"{is_true.sum()} dips at a true anapole, {(~is_true).sum()} other dips. Percentiles 5 / 50 / 95.", "",
              "| sign | true anapoles | other dips |", "|---|---|---|"]
    for name, col in (("A depth (Cp dip / peaks)", 4), ("B1 ratio", 5), ("B2 abs(phase) (rad)", 6), ("D split delta", 7)):
        v = np.abs(R[:, col])
        lines.append(f"| {name} | {pct(v[is_true])} | {pct(v[~is_true])} |")
    lines.append("")

    # 2. old and adopted limits on the test spheres
    for name, th in (("before D7", THRESHOLDS_BEFORE_D7), ("adopted (D7)", THRESHOLDS)):
        lim = {k: th[k] for k in ("depth", "ratio", "phase", "split")}
        lines += [f"## Limits {name}: {json.dumps(lim)}", "",
                  "| input | step (nm) | strong: reports / right / found | probable or better: reports / right / found |",
                  "|---|---|---|---|"]
        for kind, steps in ((0, STEPS), (1, (5,))):
            for step in steps:
                part = test_part(data, kind, step)
                s1 = score(*part, spheres, th, "strong", MAIN_DEPTH)
                s2 = score(*part, spheres, th, "probable", MAIN_DEPTH)
                label = "exact field" if kind == 0 else f"grid r/20 ({s1['truths']} true)"
                lines.append(f"| {label} | {step} | {fmt(s1)} | {fmt(s2)} |")
        lines.append("")

    # 3. "strong" by sphere size (adopted limits, exact field, 5 nm)
    R5, T5 = test_part(data, 0, 5)
    T5 = T5[T5[:, 2] <= 1 / MAIN_DEPTH]
    x = np.array([2 * np.pi * sx[int(t[0])]["n_m"] * sx[int(t[0])]["r"] / t[1] for t in T5])
    lines += ["## \"Strong\" by size parameter k r (adopted limits, exact field, 5 nm)", "",
              "| k r | true anapoles | strong found |", "|---|---|---|"]
    for lo, hi in ((0, 1.5), (1.5, 2), (2, 3), (3, 9)):
        sub = T5[(x >= lo) & (x < hi)]
        if len(sub):
            sc = score(R5[np.isin(R5[:, 0], sub[:, 0])], sub, spheres, THRESHOLDS, "strong", MAIN_DEPTH)
            lines.append(f"| {lo}-{hi} | {sc['truths']} | {sc['recall']:.2f} |")
    lines.append("")

    # 4. other definitions of the truth
    lines += ["## Adopted limits against other truth depths (exact field, 5 nm)", "",
              "| truth depth | strong: right / found | probable or better: right / found |", "|---|---|---|"]
    for td in TRUTH_DEPTHS:
        s1 = score(*test_part(data, 0, 5), spheres, THRESHOLDS, "strong", td)
        s2 = score(*test_part(data, 0, 5), spheres, THRESHOLDS, "probable", td)
        lines.append(f"| {td}x | {s1['precision']:.3f} / {s1['recall']:.3f} | {s2['precision']:.3f} / {s2['recall']:.3f} |")
    text = "\n".join(lines) + "\n"
    (OUT / ("report_quick.md" if quick else "report.md")).write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "analyse"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--staircase-every", type=int, default=6)
    a = ap.parse_args()
    run(a.quick, a.staircase_every) if a.what == "run" else analyse(a.quick)
