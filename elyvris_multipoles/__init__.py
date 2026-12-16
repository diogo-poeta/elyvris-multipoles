"""elyvris_multipoles (package elyvris-multipoles): multipole analysis of light scattering by a single particle.

Based on MENP (Hinamoto and Fujii, OSA Continuum 4, 1640 (2021), MIT licence), in Python, on the GPU.
It reads the field inside a particle from a solver export and returns the Cartesian multipoles
(p, m, Qe, Qm, and the toroidal dipole) and their scattering cross-sections.

    import elyvris_multipoles as em
    result = em.multipoles(**em.read_meep_npz("tests/data/meep_sphere_res100.npz"))
    result["Cp"], result["Cm"], result["CQe"], result["CQm"]   # m^2, one value per frequency

The GPU is used when CuPy and a CUDA GPU are available (gpu=None), otherwise NumPy.
elyvris_multipoles.mie gives a sphere's exact fields and multipoles (Mie theory), to check the code on a known answer.
"""
from elyvris_multipoles import mie
from elyvris_multipoles.core import (C0, EPS0, far_field, multipoles, multipoles_points, spherical_multipoles,
                         spherical_multipoles_points)
from elyvris_multipoles.indicator import Anapole, anapole_report, find_anapoles
from elyvris_multipoles.readers import read_lumerical_mat, read_meep_h5, read_meep_npz

__version__ = "0.1.0"          # keep equal to pyproject.toml and CITATION.cff

__all__ = ["Anapole", "C0", "EPS0", "anapole_report", "far_field", "find_anapoles", "mie", "multipoles", "multipoles_points", "read_lumerical_mat", "read_meep_h5", "read_meep_npz",
           "spherical_multipoles", "spherical_multipoles_points"]
