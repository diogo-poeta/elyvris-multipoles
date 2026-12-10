"""Cartesian multipoles of the current induced in a particle, and their scattering cross-sections.

Method: R. Alaee, C. Rockstuhl, I. Fernandez-Corbaton, Opt. Commun. 407, 17 (2018),
doi:10.1016/j.optcom.2017.08.064, as implemented in MENP:
T. Hinamoto and M. Fujii, OSA Continuum 4, 1640 (2021), doi:10.1364/OSAC.425189
(MIT licence, Copyright (c) 2020 Tatsuki Hinamoto; see third_party/MENP_LICENSE.txt).

This module is the corrected expansion only. It gives the same numbers as
reference/minimal_me.py with menp_compat=False (checked in tests/test_package.py), so every
validation of the reference (MENP demos, Mie, published results, MEEP) applies here too.
Compared with MENP it has:
  - the symmetric magnetic quadrupole (MENP's Q^m_xz typo, error E1, is fixed);
  - a surrounding medium of index n_medium (E2): J = -i omega eps0 (n^2 - n_m^2) E,
    k = n_m omega / c, and the toroidal sum D = p + i k n_m T;
  - finite values at r = 0 (E3), from the Taylor series of j_n(x)/x^n;
  - input checks (E4, E5), a choice of expansion origin, the polarisation P as an input,
    and frequency chunks so that large exports fit in GPU memory (L3).

Units: SI (positions in m, f in Hz, cross-sections in m^2). Time dependence exp(-i omega t).
Fields must be normalised to an incident amplitude |E0| = 1 V/m. All maths in float64/complex128.
"""
import numpy as np

from elyvris_multipoles._backend import backend, free_bytes, to_numpy
from elyvris_multipoles._bessel import sbj_all

C0 = 299792458.0         # speed of light in vacuum (m/s)
EPS0 = 8.854187817e-12   # vacuum permittivity (F/m), the value MENP uses

METHODS = ("exact", "approx", "toroidal")
_BYTES_PER_POINT_AND_FREQ = 16 * 40   # complex128 values times a generous count of temporaries


def sbj(n, x):
    """j_n(x) / x**n for real x >= 0, where j_n is the spherical Bessel function of order n.

    Finite at x = 0 (Taylor series below x = 0.1). Since 4 Dec 2026 this is elyvris_multipoles._bessel.sbj_all
    (recurrences, CPU or GPU) instead of SciPy; it agrees with SciPy to rounding, and near the
    zeros of j_n it is closer to 40-digit values than SciPy (tests/test_bessel.py)."""
    return sbj_all(n, np.asarray(x, dtype=np.float64), np)[n]


def multipoles(x, y, z, f, E=None, n=None, *, P=None, method="exact", n_medium=1.0,
               origin=(0.0, 0.0, 0.0), gpu=None, freq_chunk=None):
    """Multipole moments and cross-sections from fields on a rectangular grid.

    x, y, z    : 1D grid coordinates (m), increasing.
    f          : frequencies (Hz), Nf values in any shape (a row, a column or 1D).
    E, n       : (Ex, Ey, Ez) and (n_x, n_y, n_z), each of shape (Nx, Ny, Nz, Nf), or n
                 broadcastable to it (for example (Nx, Ny, Nz, 1)). E for |E0| = 1 V/m.
    P          : instead of E and n: (Px, Py, Pz) = induced polarisation / eps0 (V/m), the same
                 shape. Solvers such as MEEP give it as D/eps0 - n_m^2 E. It is more accurate
                 near the surface than (n^2 - n_m^2) E (see tests/test_meep.py).
    method     : "exact" (default), "approx" (long-wavelength) or "toroidal" (p, T, D = p + i k n_m T).
    n_medium   : refractive index of the surrounding medium (real, > 0).
    origin     : expansion centre (m). The default is the grid's (0, 0, 0).
    gpu        : None (GPU if available), True (require it) or False (CPU).
    freq_chunk : how many frequencies to process at once. None chooses it from the free memory.

    Returns a dict of NumPy arrays (Nf first):
      p, m (Nf, 3); Qe, Qm (Nf, 3, 3); cross-sections Cp, Cm, CQe, CQm, Csum (m^2);
      for "toroidal" also T, D (Nf, 3), CT, CD, and the phases arg_p and arg_mikT
      (arg p and arg(-i k n_m T), equal at an ideal anapole)."""
    place, shape = _grid(x, y, z, origin)
    return _run(place, shape, f, E, n, P, method, n_medium, gpu, freq_chunk, _cartesian(method))


def spherical_multipoles(x, y, z, f, E=None, n=None, *, P=None, l_max=3, n_medium=1.0,
                         origin=(0.0, 0.0, 0.0), gpu=None, freq_chunk=None):
    """Exact spherical multipole coefficients of every order l = 1 .. l_max, from fields on a grid.

    Same field arguments as multipoles(). l = 1 is the dipole, 2 the quadrupole, 3 the octupole,
    4 the hexadecapole. Formulas: P. Grahn, A. Shevchenko, M. Kaivola, New J. Phys. 14, 093033
    (2012), doi:10.1088/1367-2630/14/9/093033, eqs. (15)-(20), written with the vector spherical
    harmonics so that no angle function is divided by sin(theta) (see _expand_spherical).

    Returns a dict of NumPy arrays (Nf first):
      aE, aM   (Nf, l_max, 2 l_max + 1): a_E(l, m), a_M(l, m); row l-1, column m + l_max
               (entries with |m| > l are 0). |E0| = 1 V/m.
      CE, CM   (Nf, l_max): scattering cross-section of each electric and magnetic order (m^2),
               C = pi/k^2 (2l+1) sum_m |a(l, m)|^2 (Grahn eq. 20).
      Csum     (Nf,): sum of all orders up to l_max.
    For l = 1, 2 these equal the exact Cartesian Cp, Cm, CQe, CQm of multipoles() (Alaee 2018),
    and for a sphere they equal Mie's a_l, b_l (tests/test_spherical.py)."""
    place, shape = _grid(x, y, z, origin)
    return _run(place, shape, f, E, n, P, None, n_medium, gpu, freq_chunk, _spherical(l_max))


def spherical_multipoles_points(points, weights, f, E=None, n=None, *, P=None, l_max=3, n_medium=1.0,
                                origin=(0.0, 0.0, 0.0), gpu=None, freq_chunk=None):
    """spherical_multipoles() with any quadrature rule, as multipoles_points()."""
    place, shape = _points(points, weights, origin)
    return _run(place, shape, f, E, n, P, None, n_medium, gpu, freq_chunk, _spherical(l_max))


def multipoles_points(points, weights, f, E=None, n=None, *, P=None, method="exact", n_medium=1.0,
                      origin=(0.0, 0.0, 0.0), gpu=None, freq_chunk=None):
    """The same expansion with any quadrature rule: integral of F = sum_i weights_i F(points_i).

    points : (Np, 3) positions (m); weights : (Np,) quadrature weights (m^3).
    E, n, P: as in multipoles(), each of shape (Np, Nf) or broadcastable.
    Use it for unstructured meshes (COMSOL) or for Gauss quadrature over a sphere."""
    place, shape = _points(points, weights, origin)
    return _run(place, shape, f, E, n, P, method, n_medium, gpu, freq_chunk, _cartesian(method))


def far_field(result, f, directions, n_medium=1.0):
    """Far field of p, m, Qe, Qm in the unit directions `directions` (Nd, 3).

    Returns r exp(-i k r) E(r n) in V, shape (Nf, Nd, 3); its squared modulus is the differential
    scattering cross-section dC/dOmega (m^2/sr) for |E0| = 1 V/m. Alaee et al. 2018
    (arXiv:1701.00755v2, Appendix G, eq. 174), with eps0 -> eps0 n_m^2 and c -> c/n_m in a medium:
      E = k^2/(4 pi eps0) e^{ikr}/r [ n x (p x n) + (1/c) m x n
                                      - (ik/6) n x ((Qe n) x n) - (ik/(6c)) (Qm n) x n ].
    Octupoles and higher orders are not included."""
    f = np.asarray(f, dtype=np.float64).ravel()
    nm = float(n_medium)
    k = (2 * np.pi * f * nm / C0)[:, None, None]
    d = np.asarray(directions, dtype=np.float64)
    nvec = d[None]
    p, m = result["p"][:, None, :], result["m"][:, None, :]
    Qe_n = np.einsum("fab,db->fda", result["Qe"], d)
    Qm_n = np.einsum("fab,db->fda", result["Qm"], d)

    def transverse(v):   # n x (v x n)
        return v - nvec * np.sum(nvec * v, axis=-1, keepdims=True)

    bracket = (transverse(p) + nm / C0 * np.cross(m, nvec)
               - 1j * k / 6 * transverse(Qe_n) - 1j * k * nm / (6 * C0) * np.cross(Qm_n, nvec))
    return k**2 / (4 * np.pi * EPS0 * nm**2) * bracket


# ---------------------------------------------------------------------------------------------
# Input checks and frequency chunks

def _axis(v, name):
    a = np.asarray(v, dtype=np.float64).ravel()
    if len(a) < 2 or not np.all(np.diff(a) > 0):
        raise ValueError(f"{name} must be a 1D grid of at least 2 increasing values (m)")
    return a


def _grid(x, y, z, origin):
    """Positions and the trapezoidal rule for a rectangular grid."""
    axes = [_axis(v, name) for v, name in ((x, "x"), (y, "y"), (z, "z"))]

    def place(xp):
        g = [xp.asarray(a - o) for a, o in zip(axes, origin)]
        R = [g[0][:, None, None, None], g[1][None, :, None, None], g[2][None, None, :, None]]

        def integ(F):   # trapezoidal rule over x, y, z (as MENP's trapz4Dto1D); returns (Nf,)
            return xp.trapezoid(xp.trapezoid(xp.trapezoid(F, g[0], axis=0), g[1], axis=0), g[2], axis=0)
        return R, integ
    return place, tuple(len(a) for a in axes)


def _points(points, weights, origin):
    """Positions and the quadrature sum for a list of points with weights."""
    pts = np.asarray(points, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).ravel()
    if pts.ndim != 2 or pts.shape[1] != 3 or len(w) != len(pts):
        raise ValueError(f"points must be (Np, 3) and weights (Np,); got {pts.shape} and {w.shape}")
    pts = pts - np.asarray(origin, dtype=np.float64)

    def place(xp):
        P_ = xp.asarray(pts)
        W = xp.asarray(w)[:, None]

        def integ(F):
            return xp.sum(W * F, axis=0)
        return [P_[:, a:a + 1] for a in range(3)], integ
    return place, (len(pts),)


def _cartesian(method):
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    return lambda xp, R, integ, f, nm, J: _expand(xp, R, integ, f, nm, J, method)


def _spherical(l_max):
    if int(l_max) != l_max or l_max < 1:
        raise ValueError(f"l_max must be an integer >= 1, not {l_max!r}")
    return lambda xp, R, integ, f, nm, J: _expand_spherical(xp, R, integ, f, nm, J, int(l_max))


def _check_inputs(shape, f, E, n, P, method, n_medium):
    nm = float(n_medium)
    if not nm > 0:
        raise ValueError(f"n_medium must be a real number > 0, not {n_medium!r}")
    f = np.asarray(f, dtype=np.float64).ravel()            # E5: a row or column f is fine
    if f.size == 0 or not np.all(f > 0):
        raise ValueError("f must hold positive frequencies (Hz)")
    full = shape + (len(f),)
    if P is not None:
        if E is not None or n is not None:
            raise ValueError("give either P, or E and n, not both")
        fields = {"P": P}
    else:
        if E is None or n is None:
            raise ValueError("give E and n (or P)")
        fields = {"E": E, "n": n}
    for name, group in fields.items():
        if len(group) != 3:
            raise ValueError(f"{name} must have 3 components")
        for c, a in zip("xyz", group):
            s = np.shape(a)
            try:
                np.broadcast_shapes(s, full)
            except ValueError:
                raise ValueError(f"{name}{c} has shape {s}; expected {full} (grid x frequency)") from None
            if name in ("E", "P") and s != full:
                raise ValueError(f"{name}{c} has shape {s}; expected {full} (grid x frequency)")
    if P is None and all(not np.any(np.asarray(a)) for a in n):
        # E4: MENP's Lumerical export script can write n = 0 everywhere
        raise ValueError("the refractive index is 0 everywhere: the field export probably failed")
    return f, nm


def _run(place, shape, f, E, n, P, method, n_medium, gpu, freq_chunk, expand):
    f, nm = _check_inputs(shape, f, E, n, P, method, n_medium)
    xp = backend(gpu)
    R, integ = place(xp)
    nf = len(f)
    if freq_chunk is None:
        freq_chunk = int(free_bytes(xp) // (int(np.prod(shape)) * _BYTES_PER_POINT_AND_FREQ))
    freq_chunk = max(1, min(nf, int(freq_chunk)))

    def take(group, sl):
        """Frequencies sl of each component. A component that has no frequency axis of length
        Nf (an index given once for all frequencies) is used as it is."""
        out = []
        for a in map(np.asarray, group):
            has_f = a.ndim == len(shape) + 1 and a.shape[-1] == nf
            out.append(a[..., sl] if has_f else a)
        return out

    parts = []
    for start in range(0, nf, freq_chunk):
        sl = slice(start, min(nf, start + freq_chunk))
        if P is not None:
            J = _current(xp, f[sl], nm, P=take(P, sl))
        else:
            J = _current(xp, f[sl], nm, E=take(E, sl), n=take(n, sl))
        parts.append(expand(xp, R, integ, f[sl], nm, J))
        del J
    return {key: np.concatenate([p[key] for p in parts], axis=0) for key in parts[0]}


def _current(xp, f, nm, E=None, n=None, P=None):
    """J = -i omega eps0 (n^2 - n_m^2) E, or -i omega eps0 P."""
    omega = xp.asarray(2 * np.pi * f)
    if P is not None:
        return [-1j * omega * EPS0 * xp.asarray(a, dtype=xp.complex128) for a in P]
    return [-1j * omega * EPS0 * (xp.asarray(nn, dtype=xp.complex128) ** 2 - nm**2)
            * xp.asarray(EE, dtype=xp.complex128) for nn, EE in zip(n, E)]


# ---------------------------------------------------------------------------------------------
# The expansion (Alaee 2018; MENP's exactME.m, approxME.m, toroidalME.m)

def _expand(xp, R, integ, f, nm, J, method):
    X, Y, Z = R
    omega = xp.asarray(2 * np.pi * f)          # shape (Nf,): broadcasts on the last axis
    k = nm * omega / C0                        # wavenumber in the medium

    rr = X**2 + Y**2 + Z**2                                            # |r|^2
    rJ = X * J[0] + Y * J[1] + Z * J[2]                               # r . J
    M = [Y * J[2] - Z * J[1], Z * J[0] - X * J[2], X * J[1] - Y * J[0]]   # r x J
    pairs = [(a, b) for a in range(3) for b in range(3)]

    def delta(a, b):
        return 1.0 if a == b else 0.0

    def S(a, b):
        return R[a] * J[b] + R[b] * J[a]

    def Qm_integrand(a, b):      # symmetric; MENP's xz entry has x where z belongs (E1)
        return R[a] * M[b] + R[b] * M[a]

    if method == "exact":
        # weights g_n = j_n(kr)/(kr)^n, on the same device as the fields (elyvris_multipoles._bessel)
        g0, g1, g2, g3 = sbj_all(3, k * xp.sqrt(rr), xp)
        p = [-1 / (1j * omega) * (integ(J[a] * g0)
                                  + k**2 / 2 * integ((3 * rJ * R[a] - rr * J[a]) * g2)) for a in range(3)]
        m = [1.5 * integ(M[a] * g1) for a in range(3)]
        Qe = [-3 / (1j * omega) * (integ((3 * S(a, b) - 2 * rJ * delta(a, b)) * g1)
                                   + 2 * k**2 * integ((5 * R[a] * R[b] * rJ - rr * S(a, b)
                                                       - rr * rJ * delta(a, b)) * g3)) for a, b in pairs]
        Qm = [15 * integ(Qm_integrand(a, b) * g2) for a, b in pairs]
    else:
        m = [0.5 * integ(M[a]) for a in range(3)]
        Qe = [-1 / (1j * omega) * (integ(3 * S(a, b) - 2 * rJ * delta(a, b))
                                   + k**2 / 14 * integ(4 * R[a] * R[b] * rJ - 5 * rr * S(a, b)
                                                       + 2 * rr * rJ * delta(a, b))) for a, b in pairs]
        Qm = [integ(Qm_integrand(a, b)) for a, b in pairs]
        dT = [rJ * R[a] - 2 * rr * J[a] for a in range(3)]
        if method == "approx":
            p = [-1 / (1j * omega) * (integ(J[a]) + k**2 / 10 * integ(dT[a])) for a in range(3)]
        else:
            p = [-1 / (1j * omega) * integ(J[a]) for a in range(3)]
            T = [1 / (10 * C0) * integ(dT[a]) for a in range(3)]
            D = [p[a] + 1j * k * nm * T[a] for a in range(3)]

    def sq(L):
        return sum(xp.abs(v) ** 2 for v in L)

    # C = k^4 / (6 pi eps0^2 n_m^4 |E0|^2) |moment terms|^2   (checked against Mie in a medium)
    const = k**4 / (6 * np.pi * EPS0**2 * nm**4)
    out = {"Cp": const * sq(p), "Cm": const * nm**2 * sq(m) / C0**2,
           "CQe": const * k**2 / 120 * sq(Qe), "CQm": const * (k * nm / C0) ** 2 / 120 * sq(Qm)}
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


# ---------------------------------------------------------------------------------------------
# Spherical multipoles of any order (Grahn, Shevchenko, Kaivola, New J. Phys. 14, 093033 (2012))

def _legendre(xp, l_max, cos_t, sin_t):
    """Associated Legendre functions P_l^m(cos theta) for 0 <= m <= l <= l_max, with the
    Condon-Shortley phase (as in Jackson). Standard recurrences; sin(theta)^m is used directly,
    so the functions are exact on the z axis too. Returns a dict (l, m) -> array."""
    P = {}
    for m in range(l_max + 1):
        pmm = (-1) ** m * float(np.prod(np.arange(1, 2 * m, 2))) * sin_t ** m   # (-1)^m (2m-1)!! sin^m
        P[(m, m)] = pmm
        if m + 1 <= l_max:
            P[(m + 1, m)] = cos_t * (2 * m + 1) * pmm
        for l in range(m + 2, l_max + 1):
            P[(l, m)] = ((2 * l - 1) * cos_t * P[(l - 1, m)] - (l + m - 1) * P[(l - 2, m)]) / (l - m)
    return P


def _expand_spherical(xp, R, integ, f, nm, J, l_max):
    """Grahn et al. 2012, eqs. (15), (16), (20), rewritten with Y_lm and L Y_lm.

    With Y_lm = N_lm P_l^m(cos t) e^{im phi}, the angular factors of eqs. (15)-(16) are
        e^{-im phi} [i pi_lm theta^ + tau_lm phi^] = -i (L Y_lm)* / N_lm
        e^{-im phi} [tau_lm theta^ - i pi_lm phi^] = (grad_Omega Y_lm)* / N_lm = i r^ x (L Y_lm)* / N_lm
    where L = -i r x grad. L Y_lm is built from Y_{l,m+-1} with the ladder relations
    L+- Y_lm = sqrt((l -+ m)(l +- m + 1)) Y_{l,m+-1}, L_z Y_lm = m Y_lm, so nothing is divided by
    sin(theta). The radial factors use psi_l(x) + psi_l''(x) = l(l+1) j_l(x)/x (Riccati-Bessel
    equation) and psi_l'(x)/x = j_l(x)/x + j_l'(x), with j_l'(x) = l j_l(x)/x - j_{l+1}(x),
    all from j_n(x)/x^n (sbj), which is finite at x = 0.
    Then, with E0 = 1 V/m and eta = Z0 / n_m the impedance of the medium:
        a_E(l,m) = (-i)^(l-1) k^2 eta / sqrt(pi (2l+1) l (l+1))
                   * Int [ l(l+1) j_l(kr)/(kr) Y* r^.J + psi_l'(kr)/(kr) (i r^ x (L Y)*) . J ] d3r
        a_M(l,m) = (-i)^(l+1) k^2 eta / sqrt(pi (2l+1) l (l+1)) * Int j_l(kr) (-i (L Y)*) . J d3r
        C = pi / k^2 * sum_l (2l+1) sum_m (|a_E|^2 + |a_M|^2)."""
    X, Y, Z = R
    omega = xp.asarray(2 * np.pi * f)
    k = nm * omega / C0
    eta = 1.0 / (EPS0 * C0 * nm)

    # directions: r^ = r / |r|; at r = 0 any direction works (the integrand's limit does not depend
    # on it), so take z^
    r = xp.sqrt(X**2 + Y**2 + Z**2)
    at0 = r == 0
    rs = xp.where(at0, 1.0, r)
    u = [xp.where(at0, 0.0, X / rs), xp.where(at0, 0.0, Y / rs), xp.where(at0, 1.0, Z / rs)]
    sin_t = xp.sqrt(u[0] ** 2 + u[1] ** 2)
    eiphi = xp.where(sin_t > 0, (u[0] + 1j * u[1]) / xp.where(sin_t > 0, sin_t, 1.0), 1.0)
    Pl = _legendre(xp, l_max, u[2], sin_t)

    def Ylm(l, m):
        if abs(m) > l:
            return None
        a = abs(m)
        N = np.sqrt((2 * l + 1) / (4 * np.pi) * _fact(l - a) / _fact(l + a))
        y = N * Pl[(l, a)] * eiphi ** a
        return y if m >= 0 else (-1) ** a * xp.conj(y)

    # radial functions of x = k r, on the same device as the fields (elyvris_multipoles._bessel)
    x = k * r
    gs = sbj_all(l_max + 1, x, xp)                        # j_n(x)/x^n, n = 0..l_max+1
    uJ = u[0] * J[0] + u[1] * J[1] + u[2] * J[2]
    nf = len(f)
    aE = np.zeros((nf, l_max, 2 * l_max + 1), complex)
    aM = np.zeros_like(aE)
    for l in range(1, l_max + 1):
        g, g_next = gs[l], gs[l + 1]
        jl = x ** l * g                                   # j_l(x)
        jl_x = x ** (l - 1) * g                           # j_l(x)/x
        dpsi_x = jl_x + (l * jl_x - x ** (l + 1) * g_next)   # psi_l'(x)/x
        pref = k**2 * eta / np.sqrt(np.pi * (2 * l + 1) * l * (l + 1))
        Ys = {m: Ylm(l, m) for m in range(-l - 1, l + 2)}
        for m in range(-l, l + 1):
            cp = np.sqrt((l - m) * (l + m + 1))
            cm = np.sqrt((l + m) * (l - m + 1))
            Lp = cp * Ys[m + 1] if Ys[m + 1] is not None else 0.0
            Lm = cm * Ys[m - 1] if Ys[m - 1] is not None else 0.0
            LYc = [xp.conj((Lp + Lm) / 2), xp.conj((Lp - Lm) / 2j), xp.conj(m * Ys[m])]   # (L Y)*
            LYc = [a if not np.isscalar(a) else xp.zeros_like(u[0]) + a for a in LYc]
            cross = [u[1] * LYc[2] - u[2] * LYc[1], u[2] * LYc[0] - u[0] * LYc[2], u[0] * LYc[1] - u[1] * LYc[0]]
            tangE = 1j * (cross[0] * J[0] + cross[1] * J[1] + cross[2] * J[2])     # (i r^ x (LY)*) . J
            tangM = -1j * (LYc[0] * J[0] + LYc[1] * J[1] + LYc[2] * J[2])         # (-i (LY)*) . J
            IE = integ(l * (l + 1) * jl_x * xp.conj(Ys[m]) * uJ + dpsi_x * tangE)
            IM = integ(jl * tangM)
            aE[:, l - 1, m + l_max] = to_numpy((-1j) ** (l - 1) * pref * IE)
            aM[:, l - 1, m + l_max] = to_numpy((-1j) ** (l + 1) * pref * IM)
    kk = to_numpy(k)[:, None]
    orders = np.arange(1, l_max + 1)[None, :]
    CE = np.pi / kk**2 * (2 * orders + 1) * np.sum(np.abs(aE) ** 2, axis=2)
    CM = np.pi / kk**2 * (2 * orders + 1) * np.sum(np.abs(aM) ** 2, axis=2)
    return {"aE": aE, "aM": aM, "CE": CE, "CM": CM, "Csum": CE.sum(axis=1) + CM.sum(axis=1)}


def _fact(n):
    return float(np.prod(np.arange(1, n + 1)))
