# Getting started

This guide is for everyone, also if you have never used Python or GitHub. You do not need a special computer, and you do not need to pay for anything. Plan about 15 minutes.

1. [Why we made this](#1-why-we-made-this)
2. [Install it](#2-install-it)
3. [Your first result](#3-your-first-result)
4. [Use your own simulation](#4-use-your-own-simulation)
5. [Make it faster with a graphics card](#5-make-it-faster-with-a-graphics-card-optional)
6. [If something goes wrong](#6-if-something-goes-wrong)
7. [Finding your way on GitHub](#7-finding-your-way-on-github)

## 1. Why we made this

Shine light on a very small particle, hundreds of times thinner than a hair, and it throws some of that light back out. At certain colours it almost stops doing so: the light goes in, swirls around inside, and very little comes out. This is called an **anapole**. It is useful when you want to keep light inside something tiny, for example in a sensor.

To find an anapole, you split the scattered light into simple parts, called **multipoles**, and look at each one.

A good free tool for this already exists: **MENP**, by Tatsuki Hinamoto and Minoru Fujii. This project is built on it.

### My own story

I am Diogo Poeta, a physicist. In 2024 my colleagues and I published [a paper on anapoles in the UV-A](https://doi.org/10.1364/OL.536925), the ultraviolet light just beyond violet. Finding that anapole took me almost a year of simulations.

It was a new region: no anapoles had been reported at these wavelengths, and I had no idea which shape to simulate. So I tried one. I ran the simulation, exported the file, opened it in MATLAB, and looked at the result: no anapole. Then I changed the shape and did it all again. And again.

Without MENP it would have taken even longer than a year, I am sure of that. But most of those steps were the same every time, and a computer can repeat them for us.

### What made it slow

The usual way of working has some obstacles:

- **You need two paid programs.** MENP is free, but it runs inside MATLAB, which is not. Its export script is made for Lumerical, a simulation program that is not free either. Without the licences, this route is closed.
- **There are many steps.** You simulate in one program, export a large file, and open it in another.
- **The particle has to be in empty space or air.** In water or glass the result is wrong, and there is no warning.
- **A small typo was hiding in the code.** It does not matter for light polarised in one direction, but it does for the other. If you turn the particle and the light by 90°, the answer changes, and it should not.

So we wrote the same idea again in Python, which is free, and worked on each of these points.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/guide/before-now-dark.svg">
  <img src="docs/guide/before-now-light.svg" alt="Before: Lumerical, paid, then MATLAB with MENP, then your result for a particle in empty space or air. Now: MEEP, Lumerical or a built-in sphere, then elyvris-multipoles in Python, then your result in air, water or glass." width="100%">
</picture>

**What changes in practice.** We went back to the particle from my paper, a tiny block of titanium dioxide, and simulated it again with nine different widths. One command then checked all nine for an anapole, in 6 seconds with a graphics card, or 30 seconds without one. No opening files one by one in another program, and nothing to repeat by hand.

The simulations are still the slow part: those nine took about 9 hours of computer time. But the computer can run them one after the other while you sleep. The script is [`analyse_sweep.py`](study/uva_rectangle/analyse_sweep.py), and the results are in [this study](study/uva_rectangle/README.md).

**What it does not do:** it does not tell you which shape to try first. You still choose the shapes, but trying many of them is easier. Also, it does not simulate the light for you, except for a sphere, which is built in. For other shapes you still need a simulation. [MEEP](https://meep.readthedocs.io/) does that for free.

## 2. Install it

You will type a few commands in a window called the **terminal**. Copy each line, paste it, and press Enter.

### On Windows

1. **Get Python.** Go to [python.org/downloads](https://www.python.org/downloads/), download the installer and open it. If it asks questions, the suggested answers are fine.
2. **Open the terminal.** Press the Windows key, type `terminal`, and press Enter.
3. **Check that Python is there:**

   ```
   py --version
   ```

   You should see something like `Python 3.13.1`. Version 3.10 or newer is fine.
4. **Install the package.** This also installs the free tools it needs:

   ```
   py -m pip install matplotlib https://github.com/diogo-poeta/elyvris-multipoles/archive/refs/heads/main.zip
   ```

   Wait until the text stops moving. A line that starts with `Successfully installed` means it worked.

### On a Mac or Linux

1. **Get Python** if you do not have it: [python.org/downloads](https://www.python.org/downloads/). Most Linux systems already have it.
2. **Open the terminal.** On a Mac, press Cmd + Space, type `terminal`, and press Enter.
3. **Make a separate space for it, and install.** One line at a time:

   ```
   python3 -m venv elyvris
   source elyvris/bin/activate
   python -m pip install matplotlib https://github.com/diogo-poeta/elyvris-multipoles/archive/refs/heads/main.zip
   ```

   Each time you open a new terminal, type the second line again first. In the rest of this guide, write `python` where you see `py`.

### Check it

```
py -c "import elyvris_multipoles as em; print('It works! Version', em.__version__)"
```

You should see `It works! Version 0.1.0`.

## 3. Your first result

We will find an anapole in a small sphere. No simulation program is needed.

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

# 4. Draw the result: on the left all the parts, on the right the proof
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
names = {"Cp": "Electric dipole", "Cm": "Magnetic dipole", "CQe": "Electric quadrupole", "CQm": "Magnetic quadrupole"}
for key, name in names.items():
    left.plot(wavelength * 1e9, parts[key] * 1e12, label=name)
right.semilogy(wavelength * 1e9, split["Cp"] * 1e12, label="p alone")
right.semilogy(wavelength * 1e9, split["CT"] * 1e12, label="T alone")
right.semilogy(wavelength * 1e9, parts["Cp"] * 1e12, label="Both together")
right.set_ylim(1e-5, 1)
for ax in (left, right):
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Scattered light (µm²)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
plt.savefig("first_anapole.png", dpi=150, bbox_inches="tight")
print("Picture saved: first_anapole.png")
```

The same code is in [`examples/first_anapole.py`](examples/first_anapole.py).

**What you should see.** The first line is the answer:

```
STRONG: ED-channel suppression with p-T cancellation at 550.0 nm (band 548.0-550.0 nm)
  [yes] A  Cp dip, 3.06e-06 of the neighbouring peaks
  [yes] B1 cancellation ratio |D|/max(|p|,|kT|) = 0.01 at 548.0 nm
  [yes] B2 phase arg p - arg(-ikT) = +0.00 rad at the dip
  [yes] D  toroidal split error delta = 0.07
        C_D dip at 548.0 nm
Picture saved: first_anapole.png
```

In plain words: at 550 nm, which is green light, the sphere has a clear anapole.

**How do we know it is really an anapole?** It is not enough that the electric dipole goes dark. That could also happen because the light hardly moves anything inside the particle. In an anapole, two things inside the sphere both shine, and cancel each other: the electric dipole **p** (charges moving back and forth) and the toroidal dipole **T** (currents flowing in loops, like around a doughnut). So there are three things to check:

| Check | What we find | In the text above |
|---|---|---|
| The electric dipole goes dark | Yes, at 550 nm | line A |
| p and T are equally strong and opposite, so they cancel | Yes. At 548 nm each one alone would scatter 0.014 µm², and their phases are opposite | lines B1 and B2 |
| There is still light inside | Yes, up to 2.4 times the incoming light | second picture below |

Line D says that splitting the light into p and T works well for a sphere of this size. It is an approximation, which is why p and T cancel at 548 nm and the exact calculation says 550 nm.

The program also saves a picture, `first_anapole.png`, in the same folder. It has the same curves as this one:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/guide/first-anapole-dark.svg">
  <img src="docs/guide/first-anapole-light.svg" alt="Left: light scattered by a sphere, split into four multipoles; the electric dipole falls to zero at 550 nm. Right: p alone and T alone both scatter light at 550 nm, but both together fall to almost zero." width="100%">
</picture>

*Left: each line is one part of the light that the sphere scatters. The thick line, the electric dipole, falls to zero at 550 nm. The other parts are not zero there, so the sphere still scatters a little. Right: the proof. Each step on this scale is 10 times more light. At 550 nm, p alone and T alone would both scatter light, but both together scatter almost nothing. Near 570 nm p alone is zero too, but that is not an anapole: T is still there, and the sphere scatters.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/guide/light-inside-dark.svg">
  <img src="docs/guide/light-inside-light.svg" alt="Electric-dipole part of the light at 550 nm: strong loops inside the sphere, and no scattered light outside." width="70%">
</picture>

*The electric-dipole part of the light at 550 nm, in a cut through the middle of the sphere. Inside, the field runs in two loops and is up to 2.4 times as strong as the incoming light. Outside, the light scattered by this part is zero. The incoming light is not drawn. This is a calculation with exact (Mie) theory, not a measurement.*

**Now play with it.** Change `radius = 102e-9` to `110e-9` and run it again. The anapole moves to a longer wavelength: from 550 to 593 nm.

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

Everything above works on any computer. With an **NVIDIA** graphics card, the calculation is much faster, and you do not have to change your code.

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

- **Is the answer the same?** Yes. The two agree to about 15 digits.
- **When is it worth it?** For one small particle, the CPU is fine: it takes less than a second, up to a few seconds. The GPU helps with fine grids, or when you compare many shapes.
- **What is not included:** the time to simulate the light and to read the file. The first GPU run also takes a second or two longer, while the card gets ready.

To use the card, update its NVIDIA driver, then type:

```
py -m pip install "cupy-cuda12x[ctk]"
```

This downloads close to 2 GB, so it takes a while. Then check it:

```
py -c "import cupy; print(cupy.arange(4).sum())"
```

If you see `6`, the card is ready, and the package will use it from now on. To go back to the processor, add `gpu=False`, for example `em.multipoles(**fields, gpu=False)`.

Macs do not have NVIDIA cards today, so there the package uses the processor.

## 6. If something goes wrong

| What you see | What to do |
|---|---|
| `py` is not recognised | Python is not installed, or the terminal was open before you installed it. Close the terminal, open it again, and repeat step 3. |
| The Microsoft Store opens when you type `python` | Type `py` instead. |
| `externally-managed-environment` (Linux, Mac) | You skipped the separate space. Type the three lines for Mac and Linux, starting with `python3 -m venv elyvris`. |
| A long red text about building or compiling `scipy` or `numpy` | Your Python may be too new for these tools. Install an older one, such as 3.13, and use `py -3.13` instead of `py`. |
| `No module named 'elyvris_multipoles'` | The install went to a different Python. Run the install command again, with the same word (`py` or `python`) that you use to run your file. |
| `can't open file 'first_anapole.py'` | The terminal is looking in another folder. Type `cd`, a space, then drag the folder into the window and press Enter. Also check that the file is not called `first_anapole.py.txt`. |
| An error that mentions `cupy`, `CUDA` or `nvrtc` | The graphics card is not set up. Remove CuPy with `py -m pip uninstall cupy-cuda12x`, and everything works on the processor again. |
| Something else | [Tell us](https://github.com/diogo-poeta/elyvris-multipoles/issues). Copy the last lines of the message and say which computer you have. No question is too simple. |

**To update** to the newest version, run the install command again with `--force-reinstall --no-deps` at the end. **To remove it:** `py -m pip uninstall elyvris-multipoles`.

## 7. Finding your way on GitHub

GitHub is a website where people share code. It can look crowded, but you only need four things:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/guide/page-map-dark.svg">
  <img src="docs/guide/page-map-light.svg" alt="A drawing of the GitHub page with four numbered places: 1 Issues, to ask a question; 2 the green Code button, to download everything; 3 the files and folders; 4 the front page, below the files." width="100%">
</picture>

*A simplified drawing. On your screen, some things may be in a slightly different place, and on a phone some are hidden in menus.*

You do not need an account to read or download. You need a free one to ask a question under Issues.

**Where to go next:** [the results](docs/results/README.md) show how we checked that the package is right, and the [longer guide](elyvris_multipoles/README.md) goes through a real simulation.

This project is made with the assistance of artificial intelligence.
