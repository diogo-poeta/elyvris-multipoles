"""V4 in PLAN.md: comparison with published results.

Two papers: Miroshnichenko 2015 (anapoles, below) and Fu 2013 (forward and backward
scattering of a Si sphere; see TestSphereFu2013).

Source: A. E. Miroshnichenko et al., "Nonradiating anapole modes in dielectric nanoparticles",
Nat. Commun. 6, 8069 (2015), doi:10.1038/ncomms9069 (open access, CC BY 4.0). Numbers used:
  Fig. 2 (sphere, n = 4, wavelength 550 nm, in air, varying diameter D):
    - the spherical electric dipole vanishes, a_1 = 0, at D ~ 204 nm (the anapole);
    - the Cartesian dipole p_car = -1/(i omega) int J dV vanishes at D ~ 196 nm.
  Fig. 3e,f (Si disk, D = 310 nm, H = 50 nm, normal incidence, CST Microwave Studio):
    - the spherical electric dipole is suppressed at 650 nm;
    - there p_car and the toroidal dipole are out of phase and cancel;
    - magnetic quadrupole scattering then dominates the far field;
    - Fig. 3a,b: the scattering dip comes with a strong electric field inside the disk.
  (Experiment: disks on quartz; near-field hotspot in the disk centre near 640 nm for
  D = 310 nm. Not tested here: it is a measurement with a substrate, not this simulation.)

Our disk data are MENP's demo: Lumerical FDTD, Si disk D = 310 nm, H = 50 nm, in air, no
substrate, 6.9 nm grid, 31 wavelengths 550-750 nm (steps of about 9 nm). The two simulations
differ in solver, mesh and probably the silicon data (the paper's main text does not give
its source), so we expect agreement to a few percent, not exactly.

Measured on 1 Dec 2026:
  sphere: a_1 = 0 at D = 204.03 nm; min |p_car| at 196.67 nm; exact p = 0 at 204.03 nm
          (the same root as a_1, to 1e-4 nm); D = p + ikT = 0 at 204.69 nm.
  disk:   exact C_p minimum at 633.9 nm (paper 650 nm: -2.5 %); C_D minimum at 632.4 nm;
          at the dip |D| / max(|p|, |kT|) = 0.33, phase mismatch 0.33 rad, C_p / C_Qm = 0.39;
          electric energy inside the disk peaks at 641 nm, 7 nm from the dip.
"""
import unittest

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from elyvris_multipoles.mie import coefficients, fields, forward_backward, sphere_quadrature
from reference.minimal_me import C0, far_field, multipoles_points
from tests._helpers import NO_DEMO_MSG, demo_available, load_demo, run

NM = 1e-9


class TestSphereFig2(unittest.TestCase):
    """Sphere, n = 4, wavelength 550 nm, air: where do the dipoles vanish as D grows?"""
    wavelength = 550 * NM

    def a1(self, D):
        return coefficients(1, np.array([4.0]), np.array([2 * np.pi / self.wavelength * D / 2]))[0][0, 0]

    def dipoles(self, D):
        """|exact p|, |p_car| and |D| = |p_car + ikT| from the Mie internal field (quadrature)."""
        pts, w = sphere_quadrature(D / 2, n_r=24, n_theta=24, n_phi=16)
        E = fields(pts, np.array([self.wavelength]), D / 2, 4.0, 1.0, "inside")
        n = np.full((len(pts), 1), 4.0 + 0j)
        ex = multipoles_points(pts, w, [C0 / self.wavelength], E, (n, n, n), "exact", gpu=False)
        to = multipoles_points(pts, w, [C0 / self.wavelength], E, (n, n, n), "toroidal", gpu=False)
        return np.linalg.norm(ex["p"][0]), np.linalg.norm(to["p"][0]), np.linalg.norm(to["D"][0])

    @staticmethod
    def argmin(fun, lo, hi):
        return minimize_scalar(fun, bounds=(lo * NM, hi * NM), method="bounded", options={"xatol": 1e-13}).x / NM

    def test_anapole_diameter(self):
        D_a1 = self.argmin(lambda D: abs(self.a1(D)), 190, 215)
        D_exact = self.argmin(lambda D: self.dipoles(D)[0], 190, 215)
        D_car = self.argmin(lambda D: self.dipoles(D)[1], 185, 205)
        D_tor = self.argmin(lambda D: self.dipoles(D)[2], 190, 215)
        print(f"\n    sphere n=4, 550 nm: a1=0 at {D_a1:.2f} nm (paper ~204), exact p=0 at {D_exact:.2f}, "
              f"p_car=0 at {D_car:.2f} (paper ~196), D=p+ikT=0 at {D_tor:.2f} nm", end="")
        self.assertLess(abs(D_a1 - 204), 1.0)          # paper: "~204 nm"
        self.assertLess(abs(D_car - 196), 1.0)         # paper: "around 196 nm"
        self.assertLess(abs(D_exact - D_a1), 0.01)     # exact multipole p is the spherical dipole
        self.assertLess(abs(D_tor - D_a1), 1.0)        # long-wavelength p + ikT: close, not exact


@unittest.skipUnless(demo_available(), NO_DEMO_MSG)
class TestDiskFig3(unittest.TestCase):
    """Si disk D = 310 nm, H = 50 nm: MENP's Lumerical demo data vs the paper's CST simulation."""

    @classmethod
    def setUpClass(cls):
        d = load_demo("disk")
        cls.lam = C0 / d["f"].ravel() / NM
        cls.exact, cls.tor = run(d, "exact"), run(d, "toroidal")
        E2 = sum(np.abs(d[c]) ** 2 for c in ("Ex", "Ey", "Ez"))
        inside = d["n_x"].real > 2.0                       # silicon cells
        cls.energy = np.array([E2[..., i][inside[..., i]].sum() for i in range(len(cls.lam))])

    def dip(self, y):
        """Wavelength of the minimum of y: parabola through the lowest grid point and its neighbours."""
        i = int(np.argmin(y))
        c = np.polyfit(self.lam[i - 1:i + 2], y[i - 1:i + 2], 2)
        return i, -c[1] / (2 * c[0])

    def test_dip_wavelength(self):
        """Spherical (exact) electric dipole suppressed near 650 nm. Limit: within 5 %, because
        solver, mesh and silicon data differ. Measured 633.9 nm (-2.5 %)."""
        _, lam_dip = self.dip(self.exact["Cp"])
        print(f"\n    disk D=310 H=50: exact C_p dip at {lam_dip:.1f} nm (paper, CST: 650 nm)", end="")
        self.assertLess(abs(lam_dip - 650) / 650, 0.05)

    def test_dipole_and_toroid_cancel_at_the_dip(self):
        """At the dip of C_D = |p + ikT|^2: p and -ikT have similar size and phase, and the
        magnetic quadrupole dominates the scattering (paper, Fig. 3e,f)."""
        i, _ = self.dip(self.tor["CD"])
        k = 2 * np.pi / (self.lam[i] * NM)
        p, ikT = self.tor["p"][i, 0], 1j * k * self.tor["T"][i, 0]
        self.assertLess(abs(p + ikT) / max(abs(p), abs(ikT)), 0.5)      # measured 0.33
        self.assertLess(abs(np.angle(p / -ikT)), 0.5)                    # measured 0.33 rad
        self.assertGreater(self.exact["CQm"][i], self.exact["Cp"][i])    # measured C_p/C_Qm = 0.39

    def test_energy_inside_peaks_near_the_dip(self):
        """The scattering dip comes with a strong electric field inside the disk (paper, Fig. 3a,b).
        Limit: the energy peak within 15 nm of the dip. Measured 641 nm vs 634 nm."""
        _, lam_dip = self.dip(self.exact["Cp"])
        self.assertLess(abs(self.lam[np.argmax(self.energy)] - lam_dip), 15)


def silicon_index():
    """n(lambda) of silicon, 400-1000 nm, as stored in MENP's sphere demo (Lumerical's material
    model; MENP does not say which dataset). Returns a function of the wavelength in nm."""
    d = load_demo("sphere")
    lam = C0 / d["f"].ravel() / NM
    n = np.array([d["n_x"][..., i].flat[np.argmax(np.abs(d["n_x"][..., i]))] for i in range(len(lam))])
    o = np.argsort(lam)
    return lambda l: np.interp(l, lam[o], n[o].real) + 1j * np.interp(l, lam[o], n[o].imag)


@unittest.skipUnless(demo_available(), NO_DEMO_MSG)
class TestSphereFu2013(unittest.TestCase):
    """Forward and backward scattering of a Si sphere, radius 75 nm, in air.

    Source: Y. H. Fu et al., "Directional visible light scattering by silicon nanoparticles",
    Nat. Commun. 4, 1527 (2013), doi:10.1038/ncomms2538, Fig. 1 (Mie theory). The forward (F)
    and backward (B) scattering are integrated over the two hemispheres. The paper gives:
      F/B = 1 at 500 nm (electric dipole) and 603 nm (magnetic dipole);
      F/B maximum ~8 at 660 nm (a "Huygens source": almost no back-scattering);
      F/B minimum below 0.5 at 564 nm.
    The paper does not name its silicon data; we use the index in MENP's sphere demo, so small
    differences are expected. Measured 1 Dec 2026: F/B = 1 at 499.44 and 603.30 nm, maximum
    7.50 at 659.71 nm, minimum 0.418 at 565.79 nm. With the multipoles p, m, Qe, Qm instead of
    the full Mie series, F/B differs by at most 0.14 % at 500-660 nm (octupoles left out)."""
    radius = 75.0                                     # nm

    @classmethod
    def setUpClass(cls):
        cls.n_si = staticmethod(silicon_index())

    def ratio(self, lam_nm):
        F, B = forward_backward(np.atleast_1d(lam_nm) * NM, self.radius * NM, self.n_si(lam_nm), 1.0)
        return (F / B)[0]

    def test_mie_matches_the_paper(self):
        cross = [brentq(lambda l: self.ratio(l) - 1, lo, hi) for lo, hi in ((480, 520), (580, 630))]
        hi = minimize_scalar(lambda l: -self.ratio(l), bounds=(620, 720), method="bounded")
        lo = minimize_scalar(self.ratio, bounds=(520, 600), method="bounded")
        print(f"\n    Si r=75 nm: F/B=1 at {cross[0]:.1f} and {cross[1]:.1f} nm (paper 500, 603); "
              f"max {-hi.fun:.2f} at {hi.x:.1f} nm (paper ~8 at 660); min {lo.fun:.3f} at {lo.x:.1f} nm "
              f"(paper <0.5 at 564)", end="")
        self.assertLess(abs(cross[0] - 500), 2)       # limits: our judgement, given the unknown Si data
        self.assertLess(abs(cross[1] - 603), 2)
        self.assertLess(abs(hi.x - 660), 3)
        self.assertTrue(7 < -hi.fun < 9)              # paper: "~8"
        self.assertLess(abs(lo.x - 564), 3)
        self.assertLess(lo.fun, 0.5)                  # paper: "below 0.5"

    def test_multipoles_give_the_same_directivity(self):
        """F/B from the far field of our exact multipoles (Mie internal field, Gauss quadrature)
        equals the full Mie F/B within 1 %: the multipoles carry the right phases."""
        mu, wmu = np.polynomial.legendre.leggauss(60)
        phi = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        TH, PH = np.meshgrid(np.arccos(mu), phi, indexing="ij")
        dirs = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1).reshape(-1, 3)
        lam = np.array([500.0, 564.0, 603.0, 660.0])
        n_p = self.n_si(lam)
        pts, w = sphere_quadrature(self.radius * NM, n_r=24, n_theta=24, n_phi=32)
        E = fields(pts, lam * NM, self.radius * NM, n_p, 1.0, "inside")
        n = np.broadcast_to(n_p, (len(pts), len(lam)))
        out = multipoles_points(pts, w, C0 / (lam * NM), E, (n, n, n), "exact")
        dC = np.sum(np.abs(far_field(out, C0 / (lam * NM), dirs)) ** 2, axis=-1).reshape(len(lam), *TH.shape)
        per_mu = dC.mean(axis=2) * 2 * np.pi * wmu       # integrate over phi, weight in mu
        ours = per_mu[:, mu > 0].sum(axis=1) / per_mu[:, mu < 0].sum(axis=1)
        F, B = forward_backward(lam * NM, self.radius * NM, n_p, 1.0)
        err = np.abs(ours / (F / B) - 1)
        print("\n    F/B multipoles vs full Mie: " + ", ".join(f"{l:.0f} nm {e:.1e}" for l, e in zip(lam, err)), end="")
        self.assertLess(err.max(), 0.01)


if __name__ == "__main__":
    unittest.main()
