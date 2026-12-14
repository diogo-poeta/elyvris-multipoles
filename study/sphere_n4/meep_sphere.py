"""MEEP run of the n = 4 sphere of Gurvitz et al., "The high-order toroidal moments and anapole states
in all-dielectric photonics", Laser Photonics Rev. 13, 1800266 (2019), arXiv:1810.04945 (Section 3, Figs. 3, 5, 6).

Their setup: a sphere with constant refractive index n = 4 (no loss, no dispersion) in air, lit by a plane wave;
results given against the size parameter kr = 2 pi r / lambda, checked with COMSOL and exact Mie theory.
The paper gives no mesh, so here we only fix the physics and test several MEEP cell sizes.

Because the paper works in kr, the sphere size is free: we take r = 100 nm, so kr = 1.0-2.0 means
lambda = 628-314 nm. The material is eps = 16 with no frequency dependence. MEEP's subpixel smoothing
then treats the whole permittivity at the sphere edge (unlike the dispersive Si and GaN of the other studies).

Same method as study/gan_disk/meep_gan.py: an empty run (incident field at the origin, flux box data),
then the sphere run (DFT of E and D inside, scattered flux). Saved in SI units.

Run with a Python that has MEEP, from the menp-v2 folder:
    python study/sphere_n4/meep_sphere.py --res 100 --out study/sphere_n4/sphere_res100.npz
"""
import argparse
import time

import meep as mp
import numpy as np

C0 = 299792458.0

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=float, default=100, help="pixels per um (100 -> 10 nm cells)")
ap.add_argument("--radius", type=float, default=0.100, help="um")
ap.add_argument("--index", type=float, default=4.0)
ap.add_argument("--wl-min", type=float, default=0.30, help="um")
ap.add_argument("--wl-max", type=float, default=0.65, help="um")
ap.add_argument("--nfreq", type=int, default=101)
ap.add_argument("--dpml", type=float, default=0.35, help="um")
ap.add_argument("--pad", type=float, default=0.15, help="um, gap between sphere and PML")
ap.add_argument("--decay", type=float, default=1e-6)
ap.add_argument("--until", type=float, default=None, help="fixed run time instead (timing tests)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

fmin, fmax = 1 / args.wl_max, 1 / args.wl_min
fcen, df = (fmin + fmax) / 2, fmax - fmin
material = mp.Medium(index=args.index)

res, r = args.res, args.radius
dpml, pad = args.dpml, args.pad
L = 2 * (dpml + pad + r)
cell = mp.Vector3(L, L, L)
sources = [mp.Source(mp.GaussianSource(fcen, fwidth=df, is_integrated=True),
                     center=mp.Vector3(0, 0, -0.5 * L + dpml), size=mp.Vector3(L, L, 0), component=mp.Ex)]
symmetries = [mp.Mirror(mp.Y), mp.Mirror(mp.X, phase=-1)]
pml = [mp.PML(dpml)]

g = 2 / res
field_vol = mp.Volume(center=mp.Vector3(), size=mp.Vector3(2 * (r + g), 2 * (r + g), 2 * (r + g)))
b = r + 0.5 * pad                 # half-side of the flux box, halfway between sphere and PML
faces = [(mp.Vector3(-b, 0, 0), mp.Vector3(0, 2 * b, 2 * b), -1), (mp.Vector3(b, 0, 0), mp.Vector3(0, 2 * b, 2 * b), +1),
         (mp.Vector3(0, -b, 0), mp.Vector3(2 * b, 0, 2 * b), -1), (mp.Vector3(0, b, 0), mp.Vector3(2 * b, 0, 2 * b), +1),
         (mp.Vector3(0, 0, -b), mp.Vector3(2 * b, 2 * b, 0), -1), (mp.Vector3(0, 0, b), mp.Vector3(2 * b, 2 * b, 0), +1)]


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
inc_plane = sim.add_flux(fcen, df, args.nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, -b), size=mp.Vector3(2 * b, 2 * b, 0)))
origin = sim.add_dft_fields([mp.Ex], fcen, df, args.nfreq, center=mp.Vector3(), size=mp.Vector3())
run(sim)
freqs = np.array(mp.get_flux_freqs(inc_plane))
E0 = np.array([complex(np.asarray(sim.get_dft_array(origin, mp.Ex, i)).ravel()[0]) for i in range(args.nfreq)])
intensity = np.array(mp.get_fluxes(inc_plane)) / (2 * b) ** 2
box_data = [sim.get_flux_data(fb) for fb in box_flux]
t_empty = time.time() - t0
sim.reset_meep()

sim = make([mp.Sphere(radius=r, material=material)])
box_flux = add_box(sim)
for fb, dat in zip(box_flux, box_data):
    sim.load_minus_flux_data(fb, dat)
comps = [mp.Ex, mp.Ey, mp.Ez, mp.Dx, mp.Dy, mp.Dz]
dft = sim.add_dft_fields(comps, fcen, df, args.nfreq, where=field_vol)
t1 = time.time()
run(sim)
t_sphere = time.time() - t1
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
             Csca_flux=scat / intensity * 1e-12, E0=E0, res=res, radius=r * 1e-6, index=args.index,
             dpml=dpml * 1e-6, pad=pad * 1e-6, meep_time=sim.meep_time(), seconds_empty=t_empty,
             seconds_sphere=t_sphere, seconds_total=t_total)
    print(f"res {res}: r {r*1e3:.0f} nm n {args.index}, dpml {dpml} pad {pad}, grid {P[0].shape}, meep time "
          f"{sim.meep_time():.1f}, empty {t_empty:.0f} s, sphere {t_sphere:.0f} s, total {t_total:.0f} s")
