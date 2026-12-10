"""MEEP run of the UV-A anapole TiO2 nano-rectangle (Poeta et al. 2024).

Paper: D. Poeta, R. Vilarinho, M. Lopez-Garcia, P. A. A. De Beule, "Optical anapoles excited by
UV-A illumination", Opt. Lett. 49(24), 7198 (2024), doi:10.1364/OL.536925.
Their Fig. 2 case: a free-standing amorphous TiO2 block, L = 190 nm along E (x), w = 160 nm (y),
h = 100 nm along the light (z), in air. Anapole: dip of the total multipole scattering near 366.5 nm.
Material: Jolivet et al. 2023 (refractiveindex.info, Jolivet-amorphous), fitted with Lorentz
poles by fit_tio2.py (tio2_lorentz.json).

Run with a Python that has MEEP:
    python study/uva_rectangle/meep_rectangle.py --res 100 --out study/uva_rectangle/rect_res100.npz

Same method as tools/meep_cylinder.py (MEEP units: um, f = 1/wavelength in um, exp(-i omega t)):
  1. Empty run: incident field at the origin (to scale to |E0| = 1, phase 0), incident intensity,
     and the flux through a closed box, to subtract it from run 2.
  2. Block run: E and D inside a box around the block (DFT fields), and the scattered flux.
Saved: P = D - E (polarisation / eps0; MEEP's D includes the Lorentz polarisation), on the grid, in m and Hz.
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
ap.add_argument("--L", type=float, default=0.190, help="length along E (x), um")
ap.add_argument("--w", type=float, default=0.160, help="width (y), um")
ap.add_argument("--h", type=float, default=0.100, help="height along k (z), um")
ap.add_argument("--wl-min", type=float, default=0.34, help="shortest wavelength, um")
ap.add_argument("--wl-max", type=float, default=0.42, help="longest wavelength, um")
ap.add_argument("--nfreq", type=int, default=41)
ap.add_argument("--decay", type=float, default=1e-6, help="stop when all DFTs change by less than this (relative)")
ap.add_argument("--until", type=float, default=None, help="fixed run time instead (for timing tests)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

fit = json.loads((HERE / "tio2_lorentz.json").read_text())
tio2 = mp.Medium(epsilon=fit["eps_inf"], E_susceptibilities=[
    mp.LorentzianSusceptibility(frequency=p["f0_per_um"], gamma=p["gamma_per_um"], sigma=p["sigma"]) for p in fit["poles"]])

res = args.res
hx, hy, hz = args.L / 2, args.w / 2, args.h / 2
dpml, pad, padz = 0.3, 0.15, 0.2                          # PML thickness and air gaps, um
cell = mp.Vector3(2 * (dpml + pad + hx), 2 * (dpml + pad + hy), 2 * (dpml + padz + hz))
fmin, fmax = 1 / args.wl_max, 1 / args.wl_min
fcen, df = (fmin + fmax) / 2, fmax - fmin
sources = [mp.Source(mp.GaussianSource(fcen, fwidth=df, is_integrated=True),
                     center=mp.Vector3(0, 0, -0.5 * cell.z + dpml), size=mp.Vector3(cell.x, cell.y, 0), component=mp.Ex)]
symmetries = [mp.Mirror(mp.Y), mp.Mirror(mp.X, phase=-1)]  # Ex along z: even in y, odd in x
pml = [mp.PML(dpml)]

g = 2 / res                                               # field box: the block plus two cells of air
field_vol = mp.Volume(center=mp.Vector3(), size=mp.Vector3(2 * (hx + g), 2 * (hy + g), 2 * (hz + g)))
bx, by, bz = hx + 0.075, hy + 0.075, hz + 0.075           # flux box half-sides, um
faces = [(mp.Vector3(-bx, 0, 0), mp.Vector3(0, 2 * by, 2 * bz), -1), (mp.Vector3(bx, 0, 0), mp.Vector3(0, 2 * by, 2 * bz), +1),
         (mp.Vector3(0, -by, 0), mp.Vector3(2 * bx, 0, 2 * bz), -1), (mp.Vector3(0, by, 0), mp.Vector3(2 * bx, 0, 2 * bz), +1),
         (mp.Vector3(0, 0, -bz), mp.Vector3(2 * bx, 2 * by, 0), -1), (mp.Vector3(0, 0, bz), mp.Vector3(2 * bx, 2 * by, 0), +1)]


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
# ---- 1. empty run
sim = make([])
box_flux = add_box(sim)
inc_plane = sim.add_flux(fcen, df, args.nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, -bz), size=mp.Vector3(2 * bx, 2 * by, 0)))
origin = sim.add_dft_fields([mp.Ex], fcen, df, args.nfreq, center=mp.Vector3(), size=mp.Vector3())
run(sim)
freqs = np.array(mp.get_flux_freqs(inc_plane))
E0 = np.array([complex(np.asarray(sim.get_dft_array(origin, mp.Ex, i)).ravel()[0]) for i in range(args.nfreq)])
intensity = np.array(mp.get_fluxes(inc_plane)) / (4 * bx * by)
box_data = [sim.get_flux_data(b) for b in box_flux]
t_empty = time.time() - t0
sim.reset_meep()

# ---- 2. block run
sim = make([mp.Block(size=mp.Vector3(args.L, args.w, args.h), center=mp.Vector3(), material=tio2)])
box_flux = add_box(sim)
for b, dat in zip(box_flux, box_data):
    sim.load_minus_flux_data(b, dat)
comps = [mp.Ex, mp.Ey, mp.Ez, mp.Dx, mp.Dy, mp.Dz]
dft = sim.add_dft_fields(comps, fcen, df, args.nfreq, where=field_vol)
t1 = time.time()
run(sim)
t_block = time.time() - t1
scat = sum(sign * np.array(mp.get_fluxes(b)) for b, (_, _, sign) in zip(box_flux, faces))
get = lambda c: np.stack([np.asarray(sim.get_dft_array(dft, c, i)) for i in range(args.nfreq)], axis=-1)  # noqa: E731
E = [get(c) for c in comps[0:3]]
D = [get(c) for c in comps[3:6]]
P = [d - e for d, e in zip(D, E)]                         # polarisation / eps0; 0 in air
x, y, z, _ = sim.get_array_metadata(dft_cell=dft)
t_total = time.time() - t0

if mp.am_master():
    np.savez(args.out,
             x=np.asarray(x) * 1e-6, y=np.asarray(y) * 1e-6, z=np.asarray(z) * 1e-6,   # m
             f=freqs * C0 / 1e-6,                                                        # Hz
             Px=P[0] / E0, Py=P[1] / E0, Pz=P[2] / E0,                                   # |E0| = 1, phase 0 at origin
             Csca_flux=scat / intensity * 1e-12,                                         # m^2
             E0=E0, res=res, L=args.L * 1e-6, w=args.w * 1e-6, h=args.h * 1e-6,
             meep_time=sim.meep_time(), seconds_empty=t_empty, seconds_block=t_block, seconds_total=t_total)
    print(f"res {res}: grid {P[0].shape}, meep time {sim.meep_time():.1f}, empty {t_empty:.0f} s, "
          f"block {t_block:.0f} s, total {t_total:.0f} s")
