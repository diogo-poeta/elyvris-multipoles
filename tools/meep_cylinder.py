"""MEEP run of the Canós Valero 2021 hybrid-anapole cylinder (V4/V5 in PLAN.md).

Paper: A. Canós Valero et al., "Theory, observation, and ultrafast response of novel hybrid anapole
states", Laser Photonics Rev. 15, 2100114 (2021), doi:10.1002/lpor.202100114 (arXiv:2009.00322).
Their Fig. 2 case: a cylinder of height H = 367 nm and diameter D = 252 nm, constant index
n = 3.87 (lossless, no dispersion), in air, lit by an x-polarised plane wave along the axis.
They find the hybrid anapole (p, m, Qe and Qm all suppressed) near 782 nm.

Run with a Python that has MEEP (conda-forge package pymeep); elyvris_multipoles itself does not need MEEP:
    python tools/meep_cylinder.py --res 100 --out tests/data/meep_cylinder_res100.npz

Licence note: this script imports MEEP (GPL-2.0-or-later). It only writes an .npz file; the tests
read that file and never import MEEP (PLAN.md §5-6). This script is MIT like the rest of elyvris_multipoles
(D1); MIT is GPL-compatible, and MEEP itself stays GPL.

Same method as tools/meep_sphere.py (MEEP units: um, f = 1/wavelength in um, exp(-i omega t)):
  1. Empty run: incident field at the origin (to scale to |E0| = 1, phase 0), incident intensity,
     and the flux through a closed box, to subtract it from run 2.
  2. Cylinder run: E, D and H inside a box around the cylinder (DFT fields), and the scattered
     flux through the closed box (total scattering cross-section).
The paper sends the wave along -z; we send it along +z. The cylinder is symmetric under z -> -z,
so cross-sections and stored energy are the same; only the signs of some moments differ.

Saved: P = D - E (the polarisation / eps0, for the multipoles), and the mean electromagnetic
energy density inside the cylinder, normalised to that of the incident wave in air:
    W = < Re(E . D*) + |H|^2 > / (2 |E0|^2)      (MEEP units: eps0 = mu0 = 1, |H0| = |E0|)
This is the time-averaged energy density inside over that of the incident wave, whose time average
is eps0 |E0|^2 / 4 + mu0 |H0|^2 / 4 = eps0 |E0|^2 / 2. The paper's Fig. 2b ("Norm. Energy") divides
instead by eps0 E0^2 (its caption), twice as much, so its values are W / 2 (checked in
tests/test_meep.py).
"""
import argparse
import time

import meep as mp
import numpy as np

C0 = 299792458.0

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=float, default=50, help="pixels per um (50 -> 20 nm cells)")
ap.add_argument("--height", type=float, default=0.367, help="cylinder height, um")
ap.add_argument("--diameter", type=float, default=0.252, help="cylinder diameter, um")
ap.add_argument("--index", type=float, default=3.87, help="refractive index (constant, lossless)")
ap.add_argument("--wl-min", type=float, default=0.65, help="shortest wavelength, um")
ap.add_argument("--wl-max", type=float, default=0.90, help="longest wavelength, um")
ap.add_argument("--nfreq", type=int, default=51)
ap.add_argument("--decay", type=float, default=1e-8, help="stop when all DFTs change by less than this (relative)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

res, r, hh = args.res, args.diameter / 2, args.height / 2
dpml, pad = 0.5, 0.3                                      # PML thickness and air gap, um
sxy, sz = 2 * (dpml + pad + r), 2 * (dpml + pad + hh)     # cell sides, um
cell = mp.Vector3(sxy, sxy, sz)
fmin, fmax = 1 / args.wl_max, 1 / args.wl_min
fcen, df = (fmin + fmax) / 2, fmax - fmin
sources = [mp.Source(mp.GaussianSource(fcen, fwidth=df, is_integrated=True),
                     center=mp.Vector3(0, 0, -0.5 * sz + dpml), size=mp.Vector3(sxy, sxy, 0), component=mp.Ex)]
# Ex polarisation along z: fields even under y -> -y, odd under x -> -x (as for the sphere).
symmetries = [mp.Mirror(mp.Y), mp.Mirror(mp.X, phase=-1)]
pml = [mp.PML(dpml)]

gx, gz = r + 2 / res, hh + 2 / res                        # field box: the cylinder plus two cells of air
field_vol = mp.Volume(center=mp.Vector3(), size=mp.Vector3(2 * gx, 2 * gx, 2 * gz))
bx, bz = r + 0.1, hh + 0.1                                # flux box half-sides, um
faces = [(mp.Vector3(-bx, 0, 0), mp.Vector3(0, 2 * bx, 2 * bz), -1), (mp.Vector3(bx, 0, 0), mp.Vector3(0, 2 * bx, 2 * bz), +1),
         (mp.Vector3(0, -bx, 0), mp.Vector3(2 * bx, 0, 2 * bz), -1), (mp.Vector3(0, bx, 0), mp.Vector3(2 * bx, 0, 2 * bz), +1),
         (mp.Vector3(0, 0, -bz), mp.Vector3(2 * bx, 2 * bx, 0), -1), (mp.Vector3(0, 0, bz), mp.Vector3(2 * bx, 2 * bx, 0), +1)]


def make(geometry):
    return mp.Simulation(resolution=res, cell_size=cell, boundary_layers=pml, sources=sources,
                         symmetries=symmetries, geometry=geometry)


def add_box(sim):
    return [sim.add_flux(fcen, df, args.nfreq, mp.FluxRegion(center=c, size=sz_)) for c, sz_, _ in faces]


def run(sim):
    sim.run(until_after_sources=mp.stop_when_dft_decayed(tol=args.decay))


t0 = time.time()
# ---- 1. empty run
sim = make([])
box_flux = add_box(sim)
inc_plane = sim.add_flux(fcen, df, args.nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, -bz), size=mp.Vector3(2 * bx, 2 * bx, 0)))
origin = sim.add_dft_fields([mp.Ex], fcen, df, args.nfreq, center=mp.Vector3(), size=mp.Vector3())
run(sim)
freqs = np.array(mp.get_flux_freqs(inc_plane))
E0 = np.array([complex(np.asarray(sim.get_dft_array(origin, mp.Ex, i)).ravel()[0]) for i in range(args.nfreq)])
intensity = np.array(mp.get_fluxes(inc_plane)) / (2 * bx) ** 2
box_data = [sim.get_flux_data(b) for b in box_flux]
t_empty = time.time() - t0
sim.reset_meep()

# ---- 2. cylinder run (axis along z)
sim = make([mp.Cylinder(radius=r, height=args.height, axis=mp.Vector3(0, 0, 1), material=mp.Medium(index=args.index))])
box_flux = add_box(sim)
for b, dat in zip(box_flux, box_data):
    sim.load_minus_flux_data(b, dat)
comps = [mp.Ex, mp.Ey, mp.Ez, mp.Dx, mp.Dy, mp.Dz, mp.Hx, mp.Hy, mp.Hz]
dft = sim.add_dft_fields(comps, fcen, df, args.nfreq, where=field_vol)
run(sim)
scat = sum(sign * np.array(mp.get_fluxes(b)) for b, (_, _, sign) in zip(box_flux, faces))
get = lambda c: np.stack([np.asarray(sim.get_dft_array(dft, c, i)) for i in range(args.nfreq)], axis=-1)  # noqa: E731
E = [get(c) for c in comps[0:3]]
D = [get(c) for c in comps[3:6]]
H = [get(c) for c in comps[6:9]]
P = [d - e for d, e in zip(D, E)]                         # polarisation / eps0; exactly 0 outside
x, y, z, w = sim.get_array_metadata(dft_cell=dft)
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
inside = (X**2 + Y**2 <= r**2) & (np.abs(Z) <= hh)
dens = sum(np.real(e * np.conj(d)) for e, d in zip(E, D)) + sum(np.abs(h) ** 2 for h in H)
W = dens[inside].mean(axis=0) / (2 * np.abs(E0) ** 2)
t_total = time.time() - t0

if mp.am_master():
    np.savez(args.out,
             x=np.asarray(x) * 1e-6, y=np.asarray(y) * 1e-6, z=np.asarray(z) * 1e-6,   # m
             f=freqs * C0 / 1e-6,                                                        # Hz
             Px=P[0] / E0, Py=P[1] / E0, Pz=P[2] / E0,                                   # P / eps0, |E0| = 1, phase 0 at origin
             Csca_flux=scat / intensity * 1e-12,                                         # m^2
             W_inside=W, inside=inside, E0=E0, res=res, height=args.height * 1e-6,
             diameter=args.diameter * 1e-6, index=args.index,
             seconds_empty=t_empty, seconds_total=t_total)
    print(f"res {res}: grid {P[0].shape}, empty run {t_empty:.0f} s, total {t_total:.0f} s")
