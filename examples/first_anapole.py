import numpy as np
import matplotlib.pyplot as plt
import elyvris_multipoles as em

# 1. The particle: a sphere in air, and the colours of light to try
radius = 102e-9                                   # 102 nm, written in metres
index = 4.0                                       # refractive index of the sphere
wavelength = np.linspace(450e-9, 650e-9, 101)     # 450 to 650 nm

# 2. The light inside the sphere (exact theory, so no simulation program is needed)
points, weights = em.mie.sphere_quadrature(radius, n_r=20, n_theta=20, n_phi=16)
E = em.mie.fields(points, wavelength, radius, index, 1.0, "inside")
n = np.full((1, 1), complex(index))
frequency = em.C0 / wavelength

# 3. Split the scattered light into its parts, and look for an anapole
parts = em.multipoles_points(points, weights, frequency, E, (n, n, n), method="exact")
split = em.multipoles_points(points, weights, frequency, E, (n, n, n), method="toroidal")
for anapole in em.find_anapoles(parts, split, frequency):
    print(anapole.summary())

# 4. Draw the result
names = {"Cp": "Electric dipole", "Cm": "Magnetic dipole", "CQe": "Electric quadrupole", "CQm": "Magnetic quadrupole"}
for key, name in names.items():
    plt.plot(wavelength * 1e9, parts[key] * 1e12, label=name)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Scattered light (µm²)")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
plt.savefig("first_anapole.png", dpi=150, bbox_inches="tight")
print("Picture saved: first_anapole.png")
