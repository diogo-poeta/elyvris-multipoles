"""Mie theory for a homogeneous sphere: exact fields and multipole coefficients.

Use it to check elyvris_multipoles on a known answer before trusting a solver run, or to get a sphere's
multipoles without any solver. For example, from the field inside a sphere (SI units):
    import numpy as np
    from elyvris_multipoles import C0, mie, multipoles_points
    wavelength, radius, n_p, n_m = np.linspace(400e-9, 1000e-9, 61), 90e-9, 4.0, 1.0
    pts, w = mie.sphere_quadrature(radius, n_r=24, n_theta=24, n_phi=32)
    E = mie.fields(pts, wavelength, radius, n_p, n_m, "inside")
    n = np.full((len(pts), 1), n_p, dtype=complex)
    result = multipoles_points(pts, w, C0 / wavelength, E, (n, n, n), n_medium=n_m)
    exact = mie.multipole_cross_sections(wavelength, radius, n_p, n_m)
result["Cp"] equals exact["Cp"] (and Cm, CQe, CQm) to about 1e-13 (tests/test_mie.py).
Speed, measured 4 Dec 2026: the cross-sections take about 1 ms; the fields of the example
(18 432 points x 61 wavelengths) take 0.35 s on the GPU and 3 s on the CPU (fields(..., gpu=)),
with the Bessel functions of elyvris_multipoles._bessel (SciPy, one order at a time, took 14 s).

Source: C. F. Bohren and D. R. Huffman, "Absorption and Scattering of Light by Small Particles"
(Wiley, 1983), chapter 4, doi:10.1002/9783527618156. We use their notation:
  - time dependence exp(-i omega t);
  - incident plane wave E_i = E0 exp(i k z) x_hat, travelling along +z, E0 = 1 V/m;
  - surrounding medium: real index n_m, wavenumber k = n_m omega / c;
  - sphere: radius a, index n_p (may be complex = absorbing), centred at the origin;
  - relative index m = n_p / n_m, size parameter x = k a.

Field expansions (vector spherical harmonics M_o1n, N_e1n; E_n = i^n E0 (2n+1) / (n(n+1))):
  incident  E_i = sum_n E_n (M_o1n^(1) - i N_e1n^(1))           radial function j_n(k r)
  inside    E_1 = sum_n E_n (c_n M_o1n^(1) - i d_n N_e1n^(1))   radial function j_n(m k r)
  scattered E_s = sum_n E_n (i a_n N_e1n^(3) - b_n M_o1n^(3))   radial function h_n^(1)(k r)
Scattering cross-section of each multipole (n = 1 dipole, n = 2 quadrupole):
  electric: (2 pi / k^2) (2n+1) |a_n|^2,   magnetic: (2 pi / k^2) (2n+1) |b_n|^2.

The tests do not take these formulas on trust: they check that the incident series equals the
plane wave, and that the fields obey the boundary conditions on the sphere's surface. Those two
checks fix the Mie solution uniquely.
"""
import numpy as np

from elyvris_multipoles._backend import backend, free_bytes, to_numpy
from elyvris_multipoles._bessel import spherical_jn_all, spherical_yn_all


def _zs(kind, n_max, rho, xp=np):
    """[z_0(rho), ..., z_{n_max}(rho)]: spherical Bessel j_n (kind 1, real or complex rho) or
    Hankel h_n^(1) = j_n + i y_n (kind 3, real rho > 0). All orders at once (elyvris_multipoles._bessel)."""
    j = spherical_jn_all(n_max, rho, xp)
    if kind == 1:
        return j
    return [a + 1j * b for a, b in zip(j, spherical_yn_all(n_max, rho, xp))]


def _dpsi(zs, n, rho):
    """[rho z_n(rho)]' = rho z_{n-1}(rho) - n z_n(rho), for n >= 1 (from z_n' = z_{n-1} - (n+1) z_n / rho)."""
    return rho * zs[n - 1] - n * zs[n]


def n_max_for(x):
    """Number of terms: Wiscombe's rule x + 4 x^(1/3) + 2, plus a margin of 10."""
    x = float(np.max(np.abs(x)))
    return int(np.ceil(x + 4 * x ** (1 / 3) + 2)) + 10


def coefficients(n_max, m, x):
    """Mie coefficients a_n, b_n (scattered) and c_n, d_n (inside), for n = 1..n_max.

    m, x: arrays of shape (Nf,). Returns four arrays of shape (n_max, Nf); row 0 is n = 1."""
    m, x = np.asarray(m, dtype=complex).ravel(), np.asarray(x, dtype=float).ravel()
    mx = m * x
    Jx, Jmx, Hx = _zs(1, n_max, x), _zs(1, n_max, mx), _zs(3, n_max, x)
    orders = range(1, n_max + 1)
    jx, jmx, hx = (np.stack(Z[1:]) for Z in (Jx, Jmx, Hx))
    djx, djmx, dhx = (np.stack([_dpsi(Z, n, arg) for n in orders]) for Z, arg in ((Jx, x), (Jmx, mx), (Hx, x)))
    m = m[None, :]
    a = (m**2 * jmx * djx - jx * djmx) / (m**2 * jmx * dhx - hx * djmx)
    b = (jmx * djx - jx * djmx) / (jmx * dhx - hx * djmx)
    c = (jx * dhx - hx * djx) / (jmx * dhx - hx * djmx)
    d = (m * jx * dhx - m * hx * djx) / (m**2 * jmx * dhx - hx * djmx)
    return a, b, c, d


def multipole_cross_sections(wavelength, radius, n_p, n_m):
    """Mie cross-sections (m^2) of the electric and magnetic dipole and quadrupole.

    wavelength: vacuum wavelengths (m), shape (Nf,). Returns a dict with keys matching the
    multipole code: Cp (a_1), Cm (b_1), CQe (a_2), CQm (b_2)."""
    k = 2 * np.pi * n_m / np.asarray(wavelength, dtype=float)
    a, b, _, _ = coefficients(2, np.broadcast_to(n_p / n_m, k.shape), k * radius)
    pre = 2 * np.pi / k**2
    return {"Cp": pre * 3 * np.abs(a[0]) ** 2, "Cm": pre * 3 * np.abs(b[0]) ** 2,
            "CQe": pre * 5 * np.abs(a[1]) ** 2, "CQm": pre * 5 * np.abs(b[1]) ** 2}


def _angular(n_max, mu, xp=np):
    """pi_n and tau_n of Bohren & Huffman (eq. 4.47), n = 1..n_max, for mu = cos(theta)."""
    pi = xp.zeros((n_max + 1,) + mu.shape)
    tau = xp.zeros_like(pi)
    pi[1] = 1.0
    for n in range(2, n_max + 1):
        pi[n] = (2 * n - 1) / (n - 1) * mu * pi[n - 1] - n / (n - 1) * pi[n - 2]
    for n in range(1, n_max + 1):
        tau[n] = n * mu * pi[n] - (n + 1) * pi[n - 1]
    return pi, tau


def amplitudes(mu, wavelength, radius, n_p, n_m, n_max=None):
    """Far-field amplitudes S1, S2 (B&H eq. 4.74) at mu = cos(theta), shape (Nmu, Nf).

    For x-polarised incidence the differential scattering cross-section is
      dC/dOmega = (|S2|^2 cos^2 phi + |S1|^2 sin^2 phi) / k^2   (B&H eq. 4.75 with 3.16).
    n_max=None uses all orders; n_max=2 keeps only dipoles and quadrupoles."""
    wavelength = np.atleast_1d(np.asarray(wavelength, dtype=float))
    k = 2 * np.pi * n_m / wavelength
    x = k * radius
    N = n_max or n_max_for(x.max())
    a, b, _, _ = coefficients(N, np.broadcast_to(n_p / n_m, k.shape), x)
    pi, tau = _angular(N, np.asarray(mu, dtype=float))
    n = np.arange(1, N + 1)
    e = ((2 * n + 1) / (n * (n + 1)))[:, None, None]
    pi, tau = pi[1:, :, None], tau[1:, :, None]
    S1 = np.sum(e * (a[:, None, :] * pi + b[:, None, :] * tau), axis=0)
    S2 = np.sum(e * (a[:, None, :] * tau + b[:, None, :] * pi), axis=0)
    return S1, S2


def forward_backward(wavelength, radius, n_p, n_m, n_max=None, n_mu=200):
    """Scattering into the forward (theta < 90 deg) and backward hemispheres (m^2), shape (Nf,).

    This is Fu et al. 2013's quantity (doi:10.1038/ncomms2538, Fig. 1a). After the phi integral,
    dC/dmu = pi (|S1|^2 + |S2|^2) / k^2; mu is integrated with Gauss-Legendre on each half."""
    wavelength = np.atleast_1d(np.asarray(wavelength, dtype=float))
    k = 2 * np.pi * n_m / wavelength
    x, w = np.polynomial.legendre.leggauss(n_mu)
    out = []
    for sign in (+1, -1):                                   # forward: mu in (0, 1); backward: (-1, 0)
        mu = sign * (x + 1) / 2
        S1, S2 = amplitudes(mu, wavelength, radius, n_p, n_m, n_max)
        out.append(np.pi / k**2 * np.sum(w[:, None] / 2 * (np.abs(S1) ** 2 + np.abs(S2) ** 2), axis=0))
    return out[0], out[1]


def fields(points, wavelength, radius, n_p, n_m, region, n_max=None, gpu=None):
    """Electric field (V/m, for E0 = 1 V/m) at the given points.

    points: (Np, 3) positions (m), none at r = 0. wavelength: vacuum wavelengths (m), (Nf,).
    region: "inside" (internal field, valid for r < a), "outside" (incident + scattered,
    valid for r > a) or "incident" (the plane wave, written as its Mie series).
    gpu: None = CuPy if available, else NumPy (as in elyvris_multipoles.multipoles); True or False to choose.
    Returns (Ex, Ey, Ez) as NumPy arrays, each of shape (Np, Nf)."""
    if region not in ("inside", "outside", "incident"):
        raise ValueError(region)
    P = np.asarray(points, dtype=float)
    r = np.linalg.norm(P, axis=1)
    if np.any(r == 0):
        raise ValueError("the series uses theta and phi, which are undefined at r = 0")
    k = 2 * np.pi * n_m / np.asarray(wavelength, dtype=float)       # (Nf,)
    m = np.broadcast_to(np.asarray(n_p / n_m, dtype=complex), k.shape)
    if n_max is None:
        n_max = n_max_for(np.concatenate([k * radius, np.abs(m) * k * radius, k * np.max(r)]))
    a, b, c, d = coefficients(n_max, m, k * radius)
    if region == "inside":
        alpha, beta = c, d
    elif region == "outside":
        alpha, beta = -b, -a
    else:
        alpha, beta = np.ones_like(a), np.ones_like(a)

    xp = backend(gpu)
    # all orders are held at once: about (n_max + 12) complex arrays of shape (points, Nf)
    per_point = (n_max + 12) * len(k) * 16 * 2
    chunk = max(1, int(free_bytes(xp) // per_point))
    out = [np.empty((len(P), len(k)), complex) for _ in range(3)]
    for s in range(0, len(P), chunk):
        part = _fields_chunk(xp, P[s:s + chunk], r[s:s + chunk], k, m, n_max, region,
                             xp.asarray(alpha), xp.asarray(beta))
        for o, v in zip(out, part):
            o[s:s + chunk] = to_numpy(v)
    return tuple(out)


def _fields_chunk(xp, P, r, k, m, n_max, region, alpha, beta):
    """fields() for one block of points, on the array library xp."""
    P, r, k, m = xp.asarray(P), xp.asarray(r), xp.asarray(k), xp.asarray(m)
    theta = xp.arccos(xp.clip(P[:, 2] / r, -1, 1))
    phi = xp.arctan2(P[:, 1], P[:, 0])
    pi, tau = _angular(n_max, xp.cos(theta), xp)
    if region == "inside":
        kind, rho = 1, (m[None, :] * k[None, :]) * r[:, None]
    elif region == "outside":
        kind, rho = 3, k[None, :] * r[:, None]
    else:
        kind, rho = 1, k[None, :] * r[:, None]
    Z = _zs(kind, n_max, rho, xp)

    cp, sp = xp.cos(phi)[:, None], xp.sin(phi)[:, None]
    st = xp.sin(theta)[:, None]
    Er = xp.zeros(rho.shape, complex)
    Et = xp.zeros(rho.shape, complex)
    Ep = xp.zeros(rho.shape, complex)
    for n in range(1, n_max + 1):
        En = 1j**n * (2 * n + 1) / (n * (n + 1))
        zn = Z[n]
        dzn = _dpsi(Z, n, rho) / rho                          # [rho z_n]' / rho
        pin, taun = pi[n][:, None], tau[n][:, None]
        al, be = alpha[n - 1][None, :], beta[n - 1][None, :]
        # M_o1n = cos(phi) pi_n z_n theta_hat - sin(phi) tau_n z_n phi_hat
        # N_e1n = cos(phi) n(n+1) sin(theta) pi_n z_n/rho r_hat + cos(phi) tau_n dzn theta_hat
        #         - sin(phi) pi_n dzn phi_hat
        Er += En * (-1j * be) * cp * n * (n + 1) * st * pin * zn / rho
        Et += En * (al * cp * pin * zn - 1j * be * cp * taun * dzn)
        Ep += En * (-al * sp * taun * zn + 1j * be * sp * pin * dzn)
    if region == "outside":   # add the incident plane wave, exactly
        Ex_inc = xp.exp(1j * k[None, :] * P[:, 2][:, None])
    else:
        Ex_inc = 0.0
    # spherical -> Cartesian components
    ct = xp.cos(theta)[:, None]
    Ex = Er * st * cp + Et * ct * cp - Ep * sp + Ex_inc
    Ey = Er * st * sp + Et * ct * sp + Ep * cp
    Ez = Er * ct - Et * st
    return Ex, Ey, Ez


def sphere_quadrature(radius, n_r=40, n_theta=40, n_phi=32):
    """Quadrature points and weights (m^3) filling a sphere: Gauss-Legendre in r and theta,
    equal steps in phi. The integrands are smooth inside the sphere, so this converges
    exponentially fast. Returns points (Np, 3) and weights (Np,)."""
    xr, wr = np.polynomial.legendre.leggauss(n_r)
    xt, wt = np.polynomial.legendre.leggauss(n_theta)
    r, wr = radius * (xr + 1) / 2, wr * radius / 2
    t, wt = np.pi * (xt + 1) / 2, wt * np.pi / 2
    p = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    R, T, Pp = np.meshgrid(r, t, p, indexing="ij")
    W = (wr[:, None, None] * R**2) * (wt[None, :, None] * np.sin(T)) * (2 * np.pi / n_phi)
    pts = np.stack([R * np.sin(T) * np.cos(Pp), R * np.sin(T) * np.sin(Pp), R * np.cos(T)], axis=-1)
    return pts.reshape(-1, 3), W.ravel()
