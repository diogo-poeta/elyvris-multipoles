"""MEEP run of a sphere in air, to check the solver pipeline against Mie theory (V5 in PLAN.md).

Run with a Python that has MEEP (conda-forge package pymeep); elyvris_multipoles itself does not need MEEP:
    python tools/meep_sphere.py --res 50 --out tests/data/meep_sphere_res50.npz
With --h5 PATH it also writes MEEP's own sim.output_dft() file of the same fields, with the grid,
frequencies and E0 added (MEEP units), for elyvris_multipoles.read_meep_h5 (tests/test_readers.py).

Licence note: this script imports MEEP (GPL-2.0-or-later). It is a separate program that only
writes data files (.npz, and .h5 with --h5); the tests read them and never import MEEP (PLAN.md §5-6).
This script is MIT like the rest of elyvris_multipoles (D1); MIT is GPL-compatible, and MEEP itself stays GPL.

What it does (MEEP units: lengths in um, frequency f in c/um, so f = 1/wavelength in um):
  1. An empty run: a plane wave E_x travelling along +z (pulse covering 600-1000 nm). We record
       - the incident field E_inc at the origin, per frequency, used to scale the fields to
         |E0| = 1 V/m with phase 0 at the origin (the Mie convention, Bohren & Huffman ch. 4);
       - the incident flux through a plane, giving the intensity;
       - the flux through a closed box, to subtract it from the second run.
  2. The run with the sphere (n = 4, radius 90 nm, as in tests/test_mie.py, case "air"):
       - E_x, E_y, E_z on a grid that covers the sphere (frequency-domain, "DFT" fields);
       - the permittivity on the same grid, in two forms: MEEP's subpixel-averaged values and
         the sharp sphere (eps = 16 inside, 1 outside) sampled at the grid points;
       - the scattered flux through the closed box, giving the total scattering cross-section.
The time dependence is exp(-i omega t), as in MEEP and in our multipole code.
"""
import argparse
import time

import meep as mp
import numpy as np

C0 = 299792458.0

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=float, default=50, help="pixels per um (50 -> 20 nm cells)")
ap.add_argument("--radius", type=float, default=0.09, help="sphere radius, um")
ap.add_argument("--index", type=float, default=4.0, help="sphere refractive index (constant, lossless)")
ap.add_argument("--nfreq", type=int, default=21)
ap.add_argument("--decay", type=float, default=1e-8, help="stop when all DFTs change by less than this (relative)")
ap.add_argument("--out", required=True)
ap.add_argument("--h5", help="also write MEEP's own sim.output_dft() file here (.h5), with x, y, z, freq, E0 added")
args = ap.parse_args()

r, res = args.radius, args.res
dpml, pad = 0.5, 0.3                        # PML thickness and air gap, um
s = 2 * (dpml + pad + r)                    # cubic cell side, um
cell = mp.Vector3(s, s, s)
fmin, fmax = 1 / 1.0, 1 / 0.6               # 1000 nm .. 600 nm
fcen, df = (fmin + fmax) / 2, fmax - fmin
src_z = -0.5 * s + dpml
sources = [mp.Source(mp.GaussianSource(fcen, fwidth=df, is_integrated=True),
                     center=mp.Vector3(0, 0, src_z), size=mp.Vector3(s, s, 0), component=mp.Ex)]
# Ex polarisation, travelling along z: the fields are even under y -> -y and odd under x -> -x.
symmetries = [mp.Mirror(mp.Y), mp.Mirror(mp.X, phase=-1)]
pml = [mp.PML(dpml)]

half = r + 2 / res                          # field grid: the sphere plus two cells of air
field_vol = mp.Volume(center=mp.Vector3(), size=mp.Vector3(2 * half, 2 * half, 2 * half))
box = r + 0.1                               # flux box half-side, um
faces = [(mp.Vector3(-box, 0, 0), mp.Vector3(0, 2 * box, 2 * box), -1), (mp.Vector3(box, 0, 0), mp.Vector3(0, 2 * box, 2 * box), +1),
         (mp.Vector3(0, -box, 0), mp.Vector3(2 * box, 0, 2 * box), -1), (mp.Vector3(0, box, 0), mp.Vector3(2 * box, 0, 2 * box), +1),
         (mp.Vector3(0, 0, -box), mp.Vector3(2 * box, 2 * box, 0), -1), (mp.Vector3(0, 0, box), mp.Vector3(2 * box, 2 * box, 0), +1)]


def make(geometry):
    return mp.Simulation(resolution=res, cell_size=cell, boundary_layers=pml, sources=sources,
                         symmetries=symmetries, geometry=geometry)


def add_box(sim):
    return [sim.add_flux(fcen, df, args.nfreq, mp.FluxRegion(center=c, size=sz)) for c, sz, _ in faces]


def run(sim):
    # Stop when every recorded DFT (fields and fluxes) has stopped changing. A single probe at the
    # origin is not enough: a magnetic dipole has no electric field at the centre of the sphere.
    sim.run(until_after_sources=mp.stop_when_dft_decayed(tol=args.decay))


t0 = time.time()
# ---- 1. empty run
sim = make([])
box_flux = add_box(sim)
inc_plane = sim.add_flux(fcen, df, args.nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, -box), size=mp.Vector3(2 * box, 2 * box, 0)))
origin = sim.add_dft_fields([mp.Ex], fcen, df, args.nfreq, center=mp.Vector3(), size=mp.Vector3())
probe = sim.add_dft_fields([mp.Ex], fcen, df, args.nfreq, center=mp.Vector3(0, 0, 0.1), size=mp.Vector3())
run(sim)
freqs = np.array(mp.get_flux_freqs(inc_plane))
E0 = np.array([complex(np.asarray(sim.get_dft_array(origin, mp.Ex, i)).ravel()[0]) for i in range(args.nfreq)])
Ex_z01 = np.array([complex(np.asarray(sim.get_dft_array(probe, mp.Ex, i)).ravel()[0]) for i in range(args.nfreq)])
intensity = np.array(mp.get_fluxes(inc_plane)) / (2 * box) ** 2
box_data = [sim.get_flux_data(b) for b in box_flux]
t_empty = time.time() - t0
sim.reset_meep()

# ---- 2. sphere run
sim = make([mp.Sphere(radius=r, material=mp.Medium(index=args.index))])
box_flux = add_box(sim)
for b, dat in zip(box_flux, box_data):
    sim.load_minus_flux_data(b, dat)
dft = sim.add_dft_fields([mp.Ex, mp.Ey, mp.Ez, mp.Dx, mp.Dy, mp.Dz], fcen, df, args.nfreq, where=field_vol)
run(sim)
scat = sum(sign * np.array(mp.get_fluxes(b)) for b, (_, _, sign) in zip(box_flux, faces))
get = lambda c: np.stack([np.asarray(sim.get_dft_array(dft, c, i)) for i in range(args.nfreq)], axis=-1)  # noqa: E731
E = [get(c) for c in (mp.Ex, mp.Ey, mp.Ez)]
# Polarisation P = D - eps0 E (MEEP units: eps0 = 1). Outside the sphere D = E at every Yee point,
# so P is exactly 0 there even after interpolation to the common grid; (eps - 1) E is not.
P = [get(cD) - e for cD, e in zip((mp.Dx, mp.Dy, mp.Dz), E)]
x, y, z, w = sim.get_array_metadata(dft_cell=dft)
if args.h5:                                 # the same DFT fields, as MEEP itself writes them
    sim.output_dft(dft, args.h5[:-3] if args.h5.endswith(".h5") else args.h5)   # MEEP adds .h5
eps_avg = np.asarray(sim.get_array(component=mp.Dielectric, vol=field_vol))
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
eps_point = np.where(X**2 + Y**2 + Z**2 <= r**2, args.index**2, 1.0)
t_total = time.time() - t0

if mp.am_master():
    np.savez(args.out,
             x=np.asarray(x) * 1e-6, y=np.asarray(y) * 1e-6, z=np.asarray(z) * 1e-6,   # m
             f=freqs * C0 / 1e-6,                                                        # Hz
             Ex=E[0] / E0, Ey=E[1] / E0, Ez=E[2] / E0,                                   # |E0| = 1, phase 0 at origin
             Px=P[0] / E0, Py=P[1] / E0, Pz=P[2] / E0,                                   # P / eps0, same scaling
             eps_avg=eps_avg, eps_point=eps_point,
             Csca_flux=scat / intensity * 1e-12,                                         # m^2
             E0=E0, Ex_z01=Ex_z01 / E0, res=res, radius=r * 1e-6, index=args.index,
             seconds_empty=t_empty, seconds_total=t_total)
    if args.h5:                             # MEEP stores no grid, frequencies or E0: add them (MEEP units)
        import h5py
        with h5py.File(args.h5 if args.h5.endswith(".h5") else args.h5 + ".h5", "a") as fh:
            for k, v in dict(x=x, y=y, z=z, freq=freqs, E0=E0).items():
                fh[k] = np.asarray(v)
    print(f"res {res}: grid {E[0].shape}, eps_avg {eps_avg.shape}, empty run {t_empty:.0f} s, total {t_total:.0f} s")
