import numpy as np
import matplotlib.pyplot as plt
import elyvris_multipoles as em

# 1. Sphere in air and vacuum wavelengths
radius = 102e-9                                   # 102 nm, written in metres
index = 4.0                                       # refractive index of the sphere
wavelength = np.linspace(450e-9, 650e-9, 101)     # 450 to 650 nm

# 2. Internal field from Mie theory
points, weights = em.mie.sphere_quadrature(radius, n_r=20, n_theta=20, n_phi=16)
E = em.mie.fields(points, wavelength, radius, index, 1.0, "inside")
n = np.full((1, 1), complex(index))
frequency = em.C0 / wavelength

# 3. Evaluate the exact channel and the toroidal approximation separately
parts = em.multipoles_points(points, weights, frequency, E, (n, n, n), method="exact")
split = em.multipoles_points(points, weights, frequency, E, (n, n, n), method="toroidal")
for anapole in em.find_anapoles(parts, split, frequency):
    print(anapole.summary())

# 4. Compare multipole cross-sections and the electric-dipole terms
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
names = {"Cp": "Electric dipole", "Cm": "Magnetic dipole", "CQe": "Electric quadrupole", "CQm": "Magnetic quadrupole"}
for key, name in names.items():
    left.plot(wavelength * 1e9, parts[key] * 1e12, label=name)
right.semilogy(wavelength * 1e9, split["Cp"] * 1e12, "--", color="#6a4d95", label="Electric term p")
right.semilogy(wavelength * 1e9, split["CT"] * 1e12, ":", color="#414853", label="Toroidal term T")
right.semilogy(wavelength * 1e9, parts["Cp"] * 1e12, color="#995500", label="Exact electric dipole")
right.set_ylim(1e-5, 1)
for ax in (left, right):
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Cross-section (µm²)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
plt.savefig("first_anapole.png", dpi=150, bbox_inches="tight")
print("Picture saved: first_anapole.png")
