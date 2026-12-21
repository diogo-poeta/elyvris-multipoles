# Getting started

This example finds an electric anapole in a sphere using Mie theory. You need Python and a terminal. The calculation runs on a CPU, with optional NVIDIA GPU support.

1. [Why we made this](#1-why-we-made-this)
2. [Install it](#2-install-it)
3. [Your first result](#3-your-first-result)
4. [Use your own simulation](#4-use-your-own-simulation)
5. [Make it faster with a graphics card](#5-make-it-faster-with-a-graphics-card-optional)
6. [If something goes wrong](#6-if-something-goes-wrong)
7. [Finding your way on GitHub](#7-finding-your-way-on-github) (optional)

## 1. Why we made this

Finding the anapole in our [2024 UV-A paper](https://doi.org/10.1364/OL.536925) took me almost a year of simulations. For each new shape I exported the fields from Lumerical and opened them in MATLAB to run [MENP](https://github.com/Hinamoooon/MENP), by Tatsuki Hinamoto and Minoru Fujii. I wanted to process a whole set of geometries in one run.

We revisited the TiO₂ rectangle from the paper at nine widths. The Meep simulations took about nine hours. Once the files were ready, [one script](study/uva_rectangle/analyse_sweep.py) analysed all nine in six seconds on the GPU or 30 seconds on the CPU. The [width sweep](study/uva_rectangle/README.md) shows how the minimum moved.

The Python package takes internal fields from a simulation and calculates how much light each multipole scatters. For a sphere, the built-in Mie calculation supplies the fields. For other shapes you choose the geometry and run a solver such as Meep or Lumerical first.


## 2. Install it

Run each command in a terminal. The examples below use Python 3.10 or later.

### On Windows

1. **Get Python.** Go to [python.org/downloads](https://www.python.org/downloads/), download the installer and open it.
2. **Open the terminal.** Press the Windows key, type `terminal`, and press Enter.
3. **Check your Python version.**

   ```
   py --version
   ```

   You should see something like `Python 3.13.1`. Version 3.10 or newer is fine.
4. **Install the package and Matplotlib.**

   ```
   py -m pip install matplotlib elyvris-multipoles
   ```

### On a Mac or Linux

1. **Get Python** if you do not have it: [python.org/downloads](https://www.python.org/downloads/). Most Linux systems already have it.
2. **Open the terminal.** On a Mac, press Cmd + Space, type `terminal`, and press Enter.
3. **Create a virtual environment and install the package.**

   ```
   python3 -m venv elyvris
   source elyvris/bin/activate
   python -m pip install matplotlib elyvris-multipoles
   ```

   Each time you open a new terminal, type the second line again first. In the rest of this guide, write `python` where you see `py`.

### Check it

```
py -c "import elyvris_multipoles as em; print(em.__version__)"
```

The command prints the installed version number.

## 3. Your first result

The first calculation uses a 102 nm radius sphere with refractive index 4 in air.

1. Open a simple text editor, such as Notepad.
2. Copy the code below and paste it there. (On GitHub, the two small squares at the top right of the code copy all of it.)
3. Save it in your Documents folder with the name `first_anapole.py`. In Notepad, choose "All files" under "Save as type".
4. In the terminal, go to that folder and run it:

   ```
   cd Documents
   py first_anapole.py
   ```

   If Windows says it cannot find the folder or the file, see [section 6](#6-if-something-goes-wrong).

```python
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
```

The same code is in [`examples/first_anapole.py`](examples/first_anapole.py).

The program prints the candidate wavelength and the individual checks.

```
STRONG: ED-channel suppression with p-T cancellation at 550.0 nm (band 548.0-550.0 nm)
  [yes] A  Cp dip, 3.06e-06 of the neighbouring peaks
  [yes] B1 cancellation ratio |D|/max(|p|,|kT|) = 0.01 at 548.0 nm
  [yes] B2 phase arg p - arg(-ikT) = +0.00 rad at the dip
  [yes] D  toroidal split error delta = 0.07
        C_D dip at 548.0 nm
Picture saved: first_anapole.png
```

The electric-dipole cross-section reaches its minimum at **550 nm** (A). The current distribution still produces a strong field inside the sphere. Other multipoles can still radiate.

The second calculation resolves the Cartesian electric term *p* and the toroidal term *T*. Their contributions to the radiated field are nearly equal and opposite near the dip. B1 tests the residual amplitude and B2 checks the phase. The approximation gives its closest cancellation at **548 nm**. Line D reports the difference between the approximate and exact descriptions.

The script writes `first_anapole.png` using 101 wavelengths at 2 nm intervals. The figure below uses a finer grid of 401 wavelengths over the same range.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/guide/first-anapole-dark.svg">
  <img src="docs/guide/first-anapole-light.svg" alt="Four multipole cross-sections and a log-scale comparison of the exact dipole with its electric and toroidal terms. The exact curve dips near 550 nm." width="100%">
</picture>

*The minimum near 570 nm belongs to the Cartesian term alone. The exact electric-dipole channel still scatters at that wavelength.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/guide/light-inside-dark.svg">
  <img src="docs/guide/light-inside-light.svg" alt="The electric-dipole field forms two loops inside the sphere at 550 nm. Its scattered field outside is very weak." width="100%">
</picture>

*Midplane section of the electric-dipole field at 550 nm from Mie theory. The field inside reaches 2.4 times the incident amplitude. Outside, only the scattered field of this channel is shown.*

Increasing `radius` to `110e-9` moves the minimum to about 593 nm. Use a finer wavelength grid to resolve it.

## 4. Use your own simulation

**From Lumerical.** Export your fields with MENP's script [`EField2MAT.lsf`](https://github.com/Hinamoooon/MENP/blob/main/lumerical_script/EField2MAT.lsf). It makes a file called `ENxyzf.mat`. Then:

```python
import elyvris_multipoles as em

fields = em.read_lumerical_mat("ENxyzf.mat", n_medium=1.0)     # 1.0 is air, 1.33 is water
parts = em.multipoles(**fields, method="exact")
split = em.multipoles(**fields, method="toroidal")
for anapole in em.find_anapoles(parts, split, fields["f"]):
    print(anapole.summary())
```

Large files need one more tool: `py -m pip install h5py`.

**From MEEP.** The [longer guide](elyvris_multipoles/README.md) has a complete example, from the simulation to the picture.

## 5. Make it faster with a graphics card (optional)

CuPy enables GPU processing on supported NVIDIA systems. The benefit depends on grid size and the number of wavelengths.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/guide/speed-dark.svg">
  <img src="docs/guide/speed-light.svg" alt="Time on the CPU and on the GPU for four sizes. For 100 by 100 by 100 points the CPU takes 74 seconds and the GPU 4.3 seconds." width="100%">
</picture>

*Time to split the light into multipoles at 50 wavelengths. Same data, same precision, on one laptop: Intel i7-13650HX processor and NVIDIA RTX 5070 Laptop graphics card, plugged in.*

| Grid points | CPU | GPU | GPU is faster by |
|---|---|---|---|
| 20 × 20 × 20 | 0.30 s | 0.04 s | 8 times |
| 40 × 40 × 40 | 3.9 s | 0.23 s | 17 times |
| 60 × 60 × 60 | 15 s | 0.83 s | 18 times |
| 80 × 80 × 80 | 39 s | 2.1 s | 18 times |
| 100 × 100 × 100 | 74 s | 4.3 s | 17 times |

For these benchmarks the CPU and GPU results agreed to about 15 digits. The timings exclude file input, the field simulation and GPU initialisation. On small grids the initialisation cost can exceed the calculation time.

To use the card, update its NVIDIA driver, then type:

```
py -m pip install "cupy-cuda12x[ctk]"
```

This downloads close to 2 GB, so it takes a while. Then check it:

```
py -c "import cupy; print(cupy.arange(4).sum())"
```

A result of `6` confirms that CuPy ran the test. To run the multipole calculation on the CPU, pass `gpu=False`, as in `em.multipoles(**fields, gpu=False)`.

On macOS, use the CPU installation above.

## 6. If something goes wrong

| What you see | What to do |
|---|---|
| `py` is not recognised | Python is not installed, or the terminal was open before you installed it. Close the terminal, open it again, and repeat step 3. |
| The Microsoft Store opens when you type `python` | Type `py` instead. |
| `externally-managed-environment` (Linux, Mac) | Create and activate a virtual environment using the commands under [Mac or Linux](#on-a-mac-or-linux), then install the package inside it. |
| A long red text about building or compiling `scipy` or `numpy` | Your Python may be too new for these tools. Install an older one, such as 3.13, and use `py -3.13` instead of `py`. |
| `No module named 'elyvris_multipoles'` | The install went to a different Python. Run the install command again, with the same word (`py` or `python`) that you use to run your file. |
| `can't open file 'first_anapole.py'` | The terminal is looking in another folder. Type `cd`, a space, then drag the folder into the window and press Enter. Also check that the file is not called `first_anapole.py.txt`. |
| An error that mentions `cupy`, `CUDA` or `nvrtc` | The graphics card is not set up. Remove CuPy with `py -m pip uninstall cupy-cuda12x`, and everything works on the processor again. |
| Another error | [Open an issue](https://github.com/diogo-poeta/elyvris-multipoles/issues) with your operating system, Python version and the last lines of the error. Remove private paths or data. |

To update, run `py -m pip install --upgrade elyvris-multipoles`. To uninstall, run `py -m pip uninstall elyvris-multipoles`. On macOS or Linux, use `python` in the active environment.

## 7. Finding your way on GitHub

<details>
<summary>Where to find files, downloads and issues</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/guide/page-map-dark.svg">
  <img src="docs/guide/page-map-light.svg" alt="A drawing of the GitHub page with four numbered places: 1 Issues, to ask a question; 2 the green Code button, to download everything; 3 the files and folders; 4 the front page, below the files." width="100%">
</picture>

*A simplified drawing. On your screen, some things may be in a slightly different place, and on a phone some are hidden in menus.*

You do not need an account to read or download. You need a free one to ask a question under Issues.

</details>

[Validation results](docs/results/README.md) · [Meep cylinder tutorial](elyvris_multipoles/README.md)

This project is made with the assistance of artificial intelligence.
