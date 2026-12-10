"""Anapole indicator: rule-based signs of electric-dipole (ED) suppression with p-T cancellation.

What it reports, and what it does not: the indicator finds wavelengths where the ED channel is
suppressed because the electric dipole p and the toroidal dipole term i k n_m T cancel, so that
D = p + i k n_m T is small. That is the usual operational definition of an (electric) anapole
(Miroshnichenko et al., Nat. Commun. 6, 8069 (2015), doi:10.1038/ncomms9069). The split of D
into p and T depends on the basis and the origin, and the literature debates what an "anapole"
is; the output describes the cancellation, not a hidden physical object.

The signs, all on spectra sampled over wavelength:
  A  dip    : a local minimum of the exact Cp, at least `depth` times below the peaks on both
              sides (default 10x). Its wavelength, refined with a parabola on log(Cp), is the
              reported anapole wavelength.
  B1 ratio  : the cancellation ratio |D| / max(|p|, |i k n_m T|) has a minimum below `ratio`
              (0.5) near the dip. 0 is perfect cancellation, 1 none.
  B2 phase  : the phase difference arg(p) - arg(-i k n_m T) of the dominant component, at the
              dip, is within +-`phase` rad (0.5) of 0 (MENP's convention: 0 at an ideal anapole).
              On spheres it tells true and false dips apart poorly (both are near 0); kept
              because it is MENP's convention, and harmless.
  D  split  : delta = |p_exact - D| / |p| at the dip is below `split` (0.2). A large delta means
              the long-wavelength toroidal picture is not reliable at this size.
  C  energy : optional and for information only. On the Canos Valero cylinder the energy inside
              peaks 70 nm away from the hybrid anapole, so it is not used for the level.

Levels: strong = A, B1, B2 and D; probable = A and B1 or B2; weak = one of A, B1, B2; none.
The band is the wavelength range spanned by the Cp dip, the C_D dip and the ratio minimum:
real (lossy, non-spherical) anapoles are bands, not points (PLAN.md §7, MENP disk: 622-645 nm).
Hybrid anapole: other exact channels (m, Qe, Qm) with a dip at least `hybrid_depth` times below
its peaks (3x) within the band +- `hybrid_window` nm (Canos Valero et al., Laser Photonics Rev.
15, 2100114 (2021)). This rule is not calibrated.

Calibration (decision D7, 5 Dec 2026; tools/calibrate_indicator.py, study/calibration/report.md).
Truth: a true anapole is a minimum of Mie's exact electric-dipole scattering 6 pi |a_1|^2 / k^2
at least 10x below its neighbouring peaks. Set: 627 spheres (n = 2-4.5 with kappa = 0, 0.02, 0.1,
and silicon; in air, water and glass; radius 50-300 nm; 400-1200 nm); limits checked on a random
third (209 spheres) not used to choose them. With the limits below:
  - "probable or better" was right 100 % of the time and found 99 % (2 nm steps) to 93 % (15 nm)
    of the true anapoles; on a staircase grid (cell = radius/20, 5 nm steps) 100 % right, 96 % found;
  - "strong" was right 100 % of the time and found 45 % of them: strong also needs the
    long-wavelength p-T picture to hold within 20 % (sign D), which is true for small spheres
    (96 % found at k r < 1.5, 89 % at 1.5-2) and rarely above k r = 2;
  - with the earlier depth limit 3x, about one report in seven was a 3-10x dip (86 % right), all
    in absorbing spheres, where absorption keeps a_1 from reaching zero.
The depth limit follows the truth's definition: against a 20x truth the same limits are 82 % right.
This calibrates spheres only; disks and cylinders rest on the published cases in the tests.
"""
from dataclasses import dataclass, field

import numpy as np

from elyvris_multipoles.core import C0, multipoles

THRESHOLDS = {"depth": 10.0, "ratio": 0.5, "phase": 0.5, "split": 0.2,
              "hybrid_depth": 3.0, "hybrid_window": 10.0}
THRESHOLDS_BEFORE_D7 = {"depth": 3.0, "ratio": 0.5, "phase": 0.5, "split": 0.2,
                        "hybrid_depth": 3.0, "hybrid_window": 10.0}   # first version, 3 Dec 2026
WORDING = "ED-channel suppression with p-T cancellation"


@dataclass
class Anapole:
    wavelength_nm: float                 # the Cp dip (sign A)
    level: str                           # strong / probable / weak / none
    band_nm: tuple                       # (shortest, longest) of the Cp dip, C_D dip, ratio minimum
    depth: float                         # Cp at the dip / smaller of the two neighbouring peaks
    ratio: float                         # smallest cancellation ratio near the dip
    ratio_nm: float
    phase_rad: float                     # arg p - arg(-i k n_m T) at the dip
    split_delta: float                   # |p_exact - D| / |p| at the dip
    cd_dip_nm: float
    signs: dict = field(default_factory=dict)       # A, B1, B2, D -> True/False
    hybrid: dict = field(default_factory=dict)      # channel -> dip wavelength (nm)
    energy_peak_nm: float = None                    # sign C, information only

    def summary(self):
        s = self.signs
        mark = lambda ok: "[yes]" if ok else "[no] "   # noqa: E731
        lines = [f"{self.level.upper()}: {WORDING} at {self.wavelength_nm:.1f} nm "
                 f"(band {self.band_nm[0]:.1f}-{self.band_nm[1]:.1f} nm)",
                 f"  {mark(s['A'])} A  Cp dip, {self.depth:.3g} of the neighbouring peaks",
                 f"  {mark(s['B1'])} B1 cancellation ratio |D|/max(|p|,|kT|) = {self.ratio:.2f} at {self.ratio_nm:.1f} nm",
                 f"  {mark(s['B2'])} B2 phase arg p - arg(-ikT) = {self.phase_rad:+.2f} rad at the dip",
                 f"  {mark(s['D'])} D  toroidal split error delta = {self.split_delta:.2f}",
                 f"        C_D dip at {self.cd_dip_nm:.1f} nm"]
        if self.hybrid:
            lines.append("  hybrid: also dips in " + ", ".join(f"{k} ({v:.1f} nm)" for k, v in self.hybrid.items()))
        if self.energy_peak_nm is not None:
            lines.append(f"  C  energy inside peaks at {self.energy_peak_nm:.1f} nm (information only)")
        return "\n".join(lines)


def anapole_report(x, y, z, f, E=None, n=None, *, P=None, n_medium=1.0, energy=None,
                   thresholds=None, **kw):
    """Run the exact and toroidal expansions on a grid and return find_anapoles() of them.
    Takes the same field arguments as multipoles() (so read_*() output can be passed with **)."""
    args = dict(E=E, n=n, P=P, n_medium=n_medium, **kw)
    exact = multipoles(x, y, z, f, method="exact", **args)
    toroidal = multipoles(x, y, z, f, method="toroidal", **args)
    return find_anapoles(exact, toroidal, f, energy=energy, thresholds=thresholds)


def find_anapoles(exact, toroidal, f, energy=None, thresholds=None):
    """The indicator on results already computed. exact, toroidal: outputs of multipoles() with
    those methods, on the same fields. f: the frequencies (Hz). energy: optional (Nf,) spectrum
    of the energy inside the particle. Returns a list of Anapole, one per Cp dip, sorted by
    wavelength; each has .summary(). Dips that meet no sign are left out."""
    th = {**THRESHOLDS, **(thresholds or {})}
    lam = C0 / np.asarray(f, dtype=np.float64).ravel() * 1e9
    order = np.argsort(lam)
    lam = lam[order]
    if len(lam) < 5:
        raise ValueError("the indicator needs at least 5 wavelengths")
    Cp = exact["Cp"][order]
    p, D, p_ex = toroidal["p"][order], toroidal["D"][order], exact["p"][order]
    mikT = p - D                                   # -i k n_m T, since D = p + i k n_m T
    norm = lambda v: np.linalg.norm(v, axis=1)     # noqa: E731
    ratio = norm(D) / np.maximum(norm(p), norm(mikT))
    CD = toroidal["CD"][order]

    found = []
    for i in _local_minima(Cp):
        lo, hi = _neighbourhood(Cp, i)
        depth = Cp[i] / min(Cp[lo:i + 1].max(), Cp[i:hi + 1].max())
        dip_nm = _refine_min(lam, Cp, i)
        win = slice(lo, hi + 1)
        j = lo + int(np.argmin(ratio[win]))
        c = lo + int(np.argmin(CD[win]))
        comp = int(np.argmax(np.abs(p[win]).sum(axis=0)))
        phase = float(np.angle(p[i, comp] / mikT[i, comp]))
        delta = float(norm(p_ex - D)[i] / norm(p)[i])
        signs = {"A": depth <= 1 / th["depth"], "B1": ratio[j] < th["ratio"],
                 "B2": abs(phase) < th["phase"], "D": delta < th["split"]}
        n_core = signs["A"] + signs["B1"] + signs["B2"]
        if signs["A"] and signs["B1"] and signs["B2"] and signs["D"]:
            level = "strong"
        elif signs["A"] and (signs["B1"] or signs["B2"]):
            level = "probable"
        elif n_core >= 1:
            level = "weak"
        else:
            continue
        band = (min(dip_nm, lam[j], lam[c]), max(dip_nm, lam[j], lam[c]))
        hybrid = {}
        for ch in ("Cm", "CQe", "CQm"):
            y = exact[ch][order]
            for k in _local_minima(y):
                a, b = _neighbourhood(y, k)
                deep = y[k] / min(y[a:k + 1].max(), y[k:b + 1].max()) <= 1 / th["hybrid_depth"]
                w = _refine_min(lam, y, k)
                if deep and band[0] - th["hybrid_window"] <= w <= band[1] + th["hybrid_window"]:
                    hybrid[ch] = w
        e_peak = None
        if energy is not None:
            e = np.asarray(energy)[order]
            e_peak = float(lam[lo + int(np.argmax(e[win]))])
        found.append(Anapole(dip_nm, level, band, float(depth), float(ratio[j]), float(lam[j]), phase,
                             delta, float(lam[c]), signs, hybrid, e_peak))
    return found


def _local_minima(y):
    """Indices of strict interior local minima (the band edges are not dips)."""
    return [i for i in range(1, len(y) - 1) if y[i] < y[i - 1] and y[i] < y[i + 1]]


def _neighbourhood(y, i):
    """From the peak on the left of the minimum i to the peak on its right (or the band edges)."""
    lo = i
    while lo > 0 and y[lo - 1] > y[lo]:
        lo -= 1
    hi = i
    while hi < len(y) - 1 and y[hi + 1] > y[hi]:
        hi += 1
    return lo, hi


def _refine_min(lam, y, i):
    """Wavelength of the minimum from a parabola through log(y) at i-1, i, i+1."""
    c = np.polyfit(lam[i - 1:i + 2], np.log(y[i - 1:i + 2]), 2)
    return float(-c[1] / (2 * c[0])) if c[0] > 0 else float(lam[i])
