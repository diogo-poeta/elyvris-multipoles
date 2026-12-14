"""MEEP run of a GaN nanodisk anapole (Wang, Wang, Li, Li, Lin and Shao, arXiv:2111.08937, Figs. 1-2).

Their setup (Methods): Lumerical FDTD, GaN disk in vacuum, total-field scattered-field plane wave,
x-polarised, from the top; PML; mesh 2.5 nm around the disk. GaN from Barker and Ilegems,
Phys. Rev. B 7, 743 (1973), as given on refractiveindex.info (GaN, Barker-o, ordinary ray, 0.35-10 um):
    n^2 - 1 = 2.60 + 1.75 L^2 / (L^2 - 0.256^2) + 4.1 L^2 / (L^2 - 17.86^2)      (L in um, k = 0)

The Sellmeier formula maps exactly onto MEEP's Lorentz model (units: um, f = 1/L):
    eps(f) = 3.60 + 1.75 f0^2 / (f0^2 - f^2) + (infrared term),   f0 = 1 / 0.256 um^-1.
The infrared term (pole at 17.86 um) is only -0.003 in 400-650 nm; we add its band-centre value to
eps_inf instead of giving MEEP an extra pole (error in n below 5e-4 over 400-650 nm). The UV pole gets a tiny damping
(GAMMA) so MEEP's equations stay well behaved; it gives k ~ 1e-5, i.e. GaN stays lossless in practice.

Same method as study/menp_disk/meep_disk.py: an empty run (incident field at the origin, flux box data),
then the disk run (DFT of E and D inside, scattered flux). Saved in SI units.

Run with a Python that has MEEP, from the menp-v2 folder:
    python study/gan_disk/meep_gan.py --diameter 0.400 --height 0.050 --res 100 --out study/gan_disk/D400H50_res100.npz
"""
import argparse
import time

import meep as mp
import numpy as np

C0 = 299792458.0
GAMMA = 1e-4                      # 1/um, damping of the UV pole (negligible loss)

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=float, default=100, help="pixels per um (100 -> 10 nm cells)")
ap.add_argument("--diameter", type=float, default=0.400, help="um")
ap.add_argument("--height", type=float, default=0.050, help="um")
ap.add_argument("--wl-min", type=float, default=0.40, help="um")
ap.add_argument("--wl-max", type=float, default=0.65, help="um")
ap.add_argument("--nfreq", type=int, default=51)
ap.add_argument("--decay", type=float, default=1e-6)
ap.add_argument("--until", type=float, default=None, help="fixed run time instead (timing tests)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

fmin, fmax = 1 / args.wl_max, 1 / args.wl_min
fcen, df = (fmin + fmax) / 2, fmax - fmin
L_ir = 17.86
ir_term = 4.1 * fcen**-2 / (fcen**-2 - L_ir**2)          # value of the infrared term at band centre
f_uv = 1 / 0.256
gan = mp.Medium(epsilon=3.60 + ir_term,
                E_susceptibilities=[mp.LorentzianSusceptibility(frequency=f_uv, gamma=GAMMA, sigma=1.75)])

res, r, hh = args.res, args.diameter / 2, args.height / 2
dpml, pad, padz = 0.5, 0.2, 0.25
cell = mp.Vector3(2 * (dpml + pad + r), 2 * (dpml + pad + r), 2 * (dpml + padz + hh))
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

sim = make([mp.Cylinder(radius=r, height=args.height, axis=mp.Vector3(0, 0, 1), material=gan)])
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
             Csca_flux=scat / intensity * 1e-12, E0=E0, res=res, diameter=args.diameter * 1e-6,
             height=args.height * 1e-6, meep_time=sim.meep_time(), seconds_empty=t_empty,
             seconds_disk=t_disk, seconds_total=t_total)
    print(f"res {res}: D {args.diameter*1e3:.0f} nm H {args.height*1e3:.0f} nm, grid {P[0].shape}, meep time "
          f"{sim.meep_time():.1f}, empty {t_empty:.0f} s, disk {t_disk:.0f} s, total {t_total:.0f} s")
