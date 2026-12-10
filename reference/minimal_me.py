"""Minimal multipole expansion: the reference the tests run against (not the v2 package).

It computes the Cartesian multipole moments of the current induced in a particle, and the
scattering cross-section of each multipole, from the electric field E and refractive index n
on a 3D grid. It follows MENP:
  T. Hinamoto and M. Fujii, OSA Continuum 4, 1640 (2021), doi:10.1364/OSAC.425189,
which uses the multipoles of
  R. Alaee, C. Rockstuhl, I. Fernandez-Corbaton, Opt. Commun. 407, 17 (2018),
  doi:10.1016/j.optcom.2017.08.064.
The formulas are a line-by-line translation of MENP's MATLAB code (MIT licence,
Copyright (c) 2020 Tatsuki Hinamoto; see third_party/MENP_LICENSE.txt).

Three methods, as in MENP:
  "exact"     exactME.m:    exact multipoles, with spherical Bessel weights j_n(kr)/(kr)^n
  "approx"    approxME.m:   long-wavelength multipoles (p includes the k^2/10 term)
  "toroidal"  toroidalME.m: p, toroidal dipole T and D = p + i k n_m T, plus m, Qe, Qm

Two modes:
  menp_compat=True   reproduce MENP exactly, errors included:
                       E1  the Q^m_xz typo  (x*(rxJ)_z + x*(rxJ)_z),
                       E2  free space only  (n_medium is ignored: J uses n^2 - 1, k = omega/c),
                       E3  NaN when a grid point sits at r = 0.
                     Used only to check that we reproduce MENP's published demo outputs.
  menp_compat=False  corrected: symmetric Q^m, a background medium of index n_medium,
                     and finite values at r = 0 (Taylor series of j_n(x)/x^n).

Conventions: SI units (x, y, z in m; f in Hz; cross-sections in m^2), time dependence
exp(-i omega t), incident amplitude |E0| = 1 V/m (the field files must be normalised so).
Everything is float64 / complex128.

The medium prefactors of the cross-sections (the eps_m and n_m factors below) are checked
against Mie theory for spheres in air, water and silica in tests/test_mie.py (agreement 1e-13).
"""
import numpy as np
from scipy import special

C0 = 299792458.0         # speed of light in vacuum (m/s), as in MENP's PhysConst.m
EPS0 = 8.854187817e-12   # vacuum permittivity (F/m), as in MENP's PhysConst.m

X_SERIES = 0.1           # below this x, j_n(x)/x^n uses the Taylor series
N_SERIES_TERMS = 10


def backend(gpu=None):
    """Return the array library: CuPy on the GPU if available, else NumPy.

    gpu=None: use the GPU if there is one. gpu=True: require it. gpu=False: NumPy (CPU)."""
    if gpu is False:
        return np
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
        return cupy
    except Exception:
        if gpu:
            raise RuntimeError("gpu=True, but CuPy or a CUDA GPU is not available")
        return np


def to_numpy(a):
    """CuPy array -> NumPy array; NumPy arrays are returned unchanged."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


def sbj(n, x, series=True):
    """j_n(x) / x**n for real x >= 0 (a NumPy array), where j_n is the spherical Bessel function.

    Away from 0 we use sqrt(pi / (2x)) J_{n+1/2}(x) / x**n, the formula MENP uses.
    That formula gives 0/0 = NaN at x = 0 (MENP's error E3). With series=True, points with
    x < X_SERIES use the Taylor series instead, which is finite at 0:
        j_n(x) / x^n = sum_k (-x^2/2)^k / (k! (2n+2k+1)!!),   value 1/(2n+1)!! at x = 0.
    """
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(all="ignore"):
        out = np.sqrt(np.pi / (2 * x)) * special.jv(n + 0.5, x) / x**n
    if series:
        small = x < X_SERIES
        xs = x[small]
        term = np.full_like(xs, 1.0 / special.factorial2(2 * n + 1, exact=True))
        total = term.copy()
        for k in range(1, N_SERIES_TERMS):
            term = term * (-xs**2 / 2) / (k * (2 * n + 2 * k + 1))
            total += term
        out[small] = total
    return out


def multipoles(x, y, z, f, E, n, method="exact", n_medium=1.0, menp_compat=False, gpu=None, P=None):
    """Multipole moments and scattering cross-sections from fields on a grid.

    x, y, z : 1D grid coordinates (m). The expansion origin is (0, 0, 0).
    f       : frequencies (Hz), any shape with Nf elements (a row or a column, error E5).
    E       : (Ex, Ey, Ez), each of shape (Nx, Ny, Nz, Nf), complex, for |E0| = 1 V/m.
    n       : (n_x, n_y, n_z), refractive index on the same grid (same shape as E, or broadcastable).
    method  : "exact", "approx" or "toroidal".
    n_medium: refractive index of the surrounding medium (real). Ignored if menp_compat=True.
    P       : optional (Px, Py, Pz) = induced polarisation / eps0 (V/m), same shape as E. If given,
              J = -i omega eps0 P is used, and E and n are ignored (pass None). Solvers such as
              MEEP give P = D/eps0 - n_m^2 E directly; near the particle's surface this is more
              accurate than (n^2 - n_m^2) E with E interpolated across the jump of its normal part.

    Returns a dict of NumPy arrays over frequency:
      moments   p (Nf, 3), m (Nf, 3), Qe (Nf, 3, 3), Qm (Nf, 3, 3); for "toroidal" also T, D (Nf, 3)
      cross-sections (m^2): Cp, Cm, CQe, CQm, Csum; for "toroidal" also CT, CD and the
      phases arg_p, arg_mikT (= arg(p) and arg(-i k n_m T), as MENP's toroidalME_phase).
    """
    xp = backend(gpu)
    x, y, z = (xp.asarray(np.asarray(v, dtype=np.float64).ravel()) for v in (x, y, z))
    R = [x[:, None, None, None], y[None, :, None, None], z[None, None, :, None]]

    def integ(F):
        """Trapezoidal rule over x, y, z (MENP's trapz4Dto1D). Returns shape (Nf,)."""
        return xp.trapezoid(xp.trapezoid(xp.trapezoid(F, x, axis=0), y, axis=0), z, axis=0)

    return _expand(xp, R, integ, f, E, n, method, n_medium, menp_compat, P)


def multipoles_points(points, weights, f, E, n, method="exact", n_medium=1.0, menp_compat=False, gpu=None, P=None):
    """The same expansion with any quadrature rule: the integral of F is sum_i weights_i F(points_i).

    points : (Np, 3) positions (m). weights: (Np,) quadrature weights (m^3).
    E, n   : (Ex, Ey, Ez) and (n_x, n_y, n_z), each of shape (Np, Nf) or broadcastable.
    P      : optional polarisation / eps0, as in multipoles().
    Used for the Mie test: Gauss quadrature in spherical coordinates over the sphere is far
    more accurate than a Cartesian grid, whose cells cut the sphere's surface in a staircase."""
    xp = backend(gpu)
    pts = xp.asarray(np.asarray(points, dtype=np.float64))
    w = xp.asarray(np.asarray(weights, dtype=np.float64))[:, None]
    R = [pts[:, a:a + 1] for a in range(3)]

    def integ(F):
        return xp.sum(w * F, axis=0)

    return _expand(xp, R, integ, f, E, n, method, n_medium, menp_compat, P)


def far_field(out, f, directions, n_medium=1.0):
    """Far field of the four multipoles p, m, Qe, Qm, in the directions n (unit vectors).

    Returns r exp(-i k r) E(r n) (units V), shape (Nf, Nd, 3); |that|^2 is the differential
    scattering cross-section dC/dOmega (m^2/sr) for |E0| = 1 V/m. Free space: Alaee et al. 2018
    (arXiv:1701.00755v2, Appendix G, eq. 174), with (Q n) for their "Q x n":
      E = k^2/(4 pi eps0) e^{ikr}/r [ n x (p x n) + (1/c) m x n
                                      - (ik/6) n x ((Qe n) x n) - (ik/(6c)) (Qm n) x n ].
    In a medium, eps0 -> eps0 n_m^2 and c -> c / n_m. tests/test_mie.py checks this against
    Mie's angular pattern, in air and in water. Octupoles and higher are left out."""
    f = np.asarray(f, dtype=np.float64).ravel()
    nm = float(n_medium)
    k = (2 * np.pi * f * nm / C0)[:, None, None]
    n = np.asarray(directions, dtype=np.float64)[None]            # (1, Nd, 3)
    p, m = out["p"][:, None, :], out["m"][:, None, :]
    Qe_n = np.einsum("fab,db->fda", out["Qe"], n[0])
    Qm_n = np.einsum("fab,db->fda", out["Qm"], n[0])
    transverse = lambda v: v - n * np.sum(n * v, axis=-1, keepdims=True)   # n x (v x n)  # noqa: E731
    bracket = (transverse(p) + nm / C0 * np.cross(m, n)
               - 1j * k / 6 * transverse(Qe_n) - 1j * k * nm / (6 * C0) * np.cross(Qm_n, n))
    return k**2 / (4 * np.pi * EPS0 * nm**2) * bracket


def _expand(xp, R, integ, f, E, n, method, n_medium, menp_compat, P=None):
    """Shared core. R = [X, Y, Z] broadcasts against the field arrays, whose last axis is
    frequency; integ(F) integrates over all positions and returns shape (Nf,)."""
    if method not in ("exact", "approx", "toroidal"):
        raise ValueError(f"unknown method {method!r}")

    # ---- frequency and the induced current J = -i omega eps0 (n^2 - n_m^2) E  (or -i omega eps0 P)
    X, Y, Z = R
    f = xp.asarray(np.asarray(f, dtype=np.float64).ravel())
    omega = 2 * np.pi * f                       # angular frequency, shape (Nf,): broadcasts on the last axis
    nm = 1.0 if menp_compat else float(n_medium)
    k = nm * omega / C0                         # wavenumber in the medium, shape (Nf,)
    if P is not None:
        J = [-1j * omega * EPS0 * xp.asarray(a, dtype=xp.complex128) for a in P]
    else:
        E = [xp.asarray(a, dtype=xp.complex128) for a in E]
        n = [xp.asarray(a, dtype=xp.complex128) for a in n]
        J = [-1j * omega * EPS0 * (nn**2 - nm**2) * EE for nn, EE in zip(n, E)]

    rr = X**2 + Y**2 + Z**2                                   # |r|^2
    rJ = X * J[0] + Y * J[1] + Z * J[2]                      # r . J
    M = [Y * J[2] - Z * J[1], Z * J[0] - X * J[2], X * J[1] - Y * J[0]]   # r x J

    def qm_pair(a, b):
        """Integrand of Q^m_ab: r_a (r x J)_b + r_b (r x J)_a. MENP's xz entry is wrong (E1)."""
        if menp_compat and (a, b) == (0, 2):
            return R[0] * M[2] + R[0] * M[2]       # exactME.m:128, approxME.m:121, toroidalME.m:140
        return R[a] * M[b] + R[b] * M[a]

    pairs = [(a, b) for a in range(3) for b in range(3)]
    delta = lambda a, b: 1.0 if a == b else 0.0  # noqa: E731
    S = lambda a, b: R[a] * J[b] + R[b] * J[a]   # noqa: E731
    out = {}

    if method == "exact":
        # Bessel weights g_n = j_n(kr)/(kr)^n, computed on the CPU with SciPy
        kr = to_numpy(k * xp.sqrt(rr))
        g0, g1, g2, g3 = (xp.asarray(sbj(nn, kr, series=not menp_compat)) for nn in range(4))
        p = [-1 / (1j * omega) * (integ(J[a] * g0)
                                  + k**2 / 2 * integ((3 * rJ * R[a] - rr * J[a]) * g2)) for a in range(3)]
        m = [1.5 * integ(M[a] * g1) for a in range(3)]
        Qe = [-3 / (1j * omega) * (integ((3 * S(a, b) - 2 * rJ * delta(a, b)) * g1)
                                   + 2 * k**2 * integ((5 * R[a] * R[b] * rJ - rr * S(a, b)
                                                       - rr * rJ * delta(a, b)) * g3)) for a, b in pairs]
        Qm = [15 * integ(qm_pair(a, b) * g2) for a, b in pairs]
    else:
        m = [0.5 * integ(M[a]) for a in range(3)]
        Qe = [-1 / (1j * omega) * (integ(3 * S(a, b) - 2 * rJ * delta(a, b))
                                   + k**2 / 14 * integ(4 * R[a] * R[b] * rJ - 5 * rr * S(a, b)
                                                       + 2 * rr * rJ * delta(a, b))) for a, b in pairs]
        Qm = [integ(qm_pair(a, b)) for a, b in pairs]
        dT = [rJ * R[a] - 2 * rr * J[a] for a in range(3)]
        if method == "approx":
            p = [-1 / (1j * omega) * (integ(J[a]) + k**2 / 10 * integ(dT[a])) for a in range(3)]
        else:  # toroidal
            p = [-1 / (1j * omega) * integ(J[a]) for a in range(3)]
            T = [1 / (10 * C0) * integ(dT[a]) for a in range(3)]
            D = [p[a] + 1j * k * nm * T[a] for a in range(3)]   # MENP: p + ikT (n_m = 1)

    # ---- cross-sections: C = k^4 / (6 pi eps0^2 eps_m^2 |E0|^2) * |moment terms|^2
    sq = lambda L: sum(xp.abs(v) ** 2 for v in L)  # noqa: E731
    const = k**4 / (6 * np.pi * EPS0**2 * nm**4)
    out["Cp"] = const * sq(p)
    out["Cm"] = const * nm**2 * sq(m) / C0**2
    out["CQe"] = const * k**2 / 120 * sq(Qe)
    out["CQm"] = const * (k * nm / C0) ** 2 / 120 * sq(Qm)
    if method == "toroidal":
        out["CT"] = const * (k * nm) ** 2 * sq(T)
        out["CD"] = const * sq(D)
        out["Csum"] = out["CD"] + out["Cm"] + out["CQe"] + out["CQm"]
        out["arg_p"] = xp.stack([xp.angle(v) for v in p], axis=-1)
        out["arg_mikT"] = xp.stack([xp.angle(-1j * k * nm * v) for v in T], axis=-1)
        out["T"] = xp.stack(T, axis=-1)
        out["D"] = xp.stack(D, axis=-1)
    else:
        out["Csum"] = out["Cp"] + out["Cm"] + out["CQe"] + out["CQm"]
    out["p"] = xp.stack(p, axis=-1)
    out["m"] = xp.stack(m, axis=-1)
    out["Qe"] = xp.stack(Qe, axis=-1).reshape(-1, 3, 3)
    out["Qm"] = xp.stack(Qm, axis=-1).reshape(-1, 3, 3)
    return {key: to_numpy(v) for key, v in out.items()}
