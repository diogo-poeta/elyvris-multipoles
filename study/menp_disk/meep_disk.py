"""MEEP run of MENP's silicon-nanodisk anapole (Hinamoto and Fujii, OSA Continuum 4, 1640 (2021), Fig. 4).

Their setup (paper §3.3 and the demo file MENP_SiND_D310H50.fsp): a silicon disk, diameter 310 nm,
height 50 nm, in free space, lit by an x-polarised plane wave along z (TFSF source in Lumerical FDTD),
PML on all sides, 550-750 nm. Silicon: the index Lumerical exported in the demo (Palik), fitted with
Lorentz poles by fit_si.py (si_lorentz.json).

Same method as study/uva_rectangle/meep_rectangle.py (MEEP units: um, f = 1/wavelength in um,
exp(-i omega t)): an empty run for the incident field at the origin and the flux box, then the disk run.
Saved (SI units): P = D - E and E itself (both scaled to the incident field at the origin), and the
scattered flux. E is kept to compare the fields with Lumerical's point by point.

Run with a Python that has MEEP:
    python study/menp_disk/meep_disk.py --res 100 --out study/menp_disk/disk_res100.npz
"""
import argparse
import json
import pathlib
import time

import meep as mp
import numpy as np

C0 = 299792458.0
HERE = pathlib.Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=float, default=100, help="pixels per um (100 -> 10 nm cells)")
ap.add_argument("--diameter", type=float, default=0.310, help="um")
ap.add_argument("--height", type=float, default=0.050, help="um")
ap.add_argument("--wl-min", type=float, default=0.55, help="um")
ap.add_argument("--wl-max", type=float, default=0.75, help="um")
ap.add_argument("--nfreq", type=int, default=41)
ap.add_argument("--decay", type=float, default=1e-6)
ap.add_argument("--until", type=float, default=None, help="fixed run time instead (timing tests)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

fit = json.loads((HERE / "si_lorentz.json").read_text())
si = mp.Medium(epsilon=fit["eps_inf"], E_susceptibilities=[
    mp.LorentzianSusceptibility(frequency=p["f0_per_um"], gamma=p["gamma_per_um"], sigma=p["sigma"]) for p in fit["poles"]])

res, r, hh = args.res, args.diameter / 2, args.height / 2
dpml, pad, padz = 0.4, 0.2, 0.25
cell = mp.Vector3(2 * (dpml + pad + r), 2 * (dpml + pad + r), 2 * (dpml + padz + hh))
fmin, fmax = 1 / args.wl_max, 1 / args.wl_min
fcen, df = (fmin + fmax) / 2, fmax - fmin
sources = [mp.Source(mp.GaussianSource(fcen, fwidth=df, is_integrated=True),
                     center=mp.Vector3(0, 0, -0.5 * cell.z + dpml), size=mp.Vector3(cell.x, cell.y, 0), component=mp.Ex)]
symmetries = [mp.Mirror(mp.Y), mp.Mirror(mp.X, phase=-1)]
pml = [mp.PML(dpml)]

g = 2 / res
field_vol = mp.Volume(center=mp.Vector3(), size=mp.Vector3(2 * (r + g), 2 * (r + g), 2 * (hh + g)))
b, bz = r + 0.1, hh + 0.1
faces = [(mp.Vector3(-b, 0, 0), mp.Vector3(0, 2 * b, 2 * bz), -1), (mp.Vector3(b, 0, 0), mp.Vector3(0, 2 * b, 2 * bz), +1),
         (mp.Vector3(0, -b, 0), mp.Vector3(2 * b, 0, 2 * bz), -1), (mp.Vector3(0, b, 0), mp.Vector3(2 * b, 0, 2 * bz), +1),
         (mp.Vector3(0, 0, -bz), mp.Vector3(2 * b, 2 * b, 0), -1), (mp.Vector3(0, 0, bz), mp.Vector3(2 * b, 2 * b, 0), +1)]


def make(geometry):
    return mp.Simulation(resolution=res, cell_size=cell, boundary_layers=pml, sources=sources,
                         symmetries=symmetries, geometry=geometry)


def add_box(sim):
    return [sim.add_flux(fcen, df, args.nfreq, mp.FluxRegion(center=c, size=s)) for c, s, _ in faces]


def run(sim):
    if args.until:
        sim.run(until=args.until)
    else:
        sim.run(until_after_sources=mp.stop_when_dft_decayed(tol=args.decay))


t0 = time.time()
sim = make([])
box_flux = add_box(sim)
inc_plane = sim.add_flux(fcen, df, args.nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, -bz), size=mp.Vector3(2 * b, 2 * b, 0)))
origin = sim.add_dft_fields([mp.Ex], fcen, df, args.nfreq, center=mp.Vector3(), size=mp.Vector3())
run(sim)
freqs = np.array(mp.get_flux_freqs(inc_plane))
E0 = np.array([complex(np.asarray(sim.get_dft_array(origin, mp.Ex, i)).ravel()[0]) for i in range(args.nfreq)])
intensity = np.array(mp.get_fluxes(inc_plane)) / (2 * b) ** 2
box_data = [sim.get_flux_data(fb) for fb in box_flux]
t_empty = time.time() - t0
sim.reset_meep()

sim = make([mp.Cylinder(radius=r, height=args.height, axis=mp.Vector3(0, 0, 1), material=si)])
box_flux = add_box(sim)
for fb, dat in zip(box_flux, box_data):
    sim.load_minus_flux_data(fb, dat)
comps = [mp.Ex, mp.Ey, mp.Ez, mp.Dx, mp.Dy, mp.Dz]
dft = sim.add_dft_fields(comps, fcen, df, args.nfreq, where=field_vol)
t1 = time.time()
run(sim)
t_disk = time.time() - t1
scat = sum(sign * np.array(mp.get_fluxes(fb)) for fb, (_, _, sign) in zip(box_flux, faces))
get = lambda c: np.stack([np.asarray(sim.get_dft_array(dft, c, i)) for i in range(args.nfreq)], axis=-1)  # noqa: E731
E = [get(c) for c in comps[0:3]]
D = [get(c) for c in comps[3:6]]
P = [dd - e for dd, e in zip(D, E)]
x, y, z, _ = sim.get_array_metadata(dft_cell=dft)
t_total = time.time() - t0

if mp.am_master():
    np.savez(args.out,
             x=np.asarray(x) * 1e-6, y=np.asarray(y) * 1e-6, z=np.asarray(z) * 1e-6, f=freqs * C0 / 1e-6,
             Px=P[0] / E0, Py=P[1] / E0, Pz=P[2] / E0, Ex=E[0] / E0, Ey=E[1] / E0, Ez=E[2] / E0,
             Csca_flux=scat / intensity * 1e-12, E0=E0, res=res,
             meep_time=sim.meep_time(), seconds_empty=t_empty, seconds_disk=t_disk, seconds_total=t_total)
    print(f"res {res}: grid {P[0].shape}, meep time {sim.meep_time():.1f}, empty {t_empty:.0f} s, "
          f"disk {t_disk:.0f} s, total {t_total:.0f} s")
