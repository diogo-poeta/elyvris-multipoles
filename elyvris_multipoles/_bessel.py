"""Spherical Bessel functions of all orders 0..n_max at once, on the CPU (NumPy) or the GPU (CuPy).

SciPy computes one order at a time, on the CPU only; CuPy has no spherical j_n. These functions
use only +, *, /, sin and cos, so they run on either library (xp = numpy or cupy), in float64 /
complex128. Formulas: Abramowitz & Stegun, Handbook of Mathematical Functions, ch. 10
(10.1.11-12 for j_0, j_1, y_0, y_1; 10.1.19 for the recurrence f_{n-1} + f_{n+1} = (2n+1)/z f_n).

  j_n (real or complex z): Miller's downward recurrence. The recurrence is run from a high order
      N down to 0, starting from j_{N+1} = 0, j_N = 1. Going down, the wanted solution j_n grows
      and the unwanted one (y_n) dies away, so every order comes out right up to one common
      factor. That factor is fixed with the exact j_0 = sin z / z, or with j_1 where j_0 is near
      a zero (j_0 and j_1 are never both small). Going *up* would be unstable for n > |z|.
      Values are rescaled when they pass 1e150, so nothing overflows.
  y_n (real x > 0): upward recurrence from y_0 and y_1, which is stable for y_n.

Accuracy against SciPy is checked in tests/test_bessel.py.
"""
import numpy as np

_BIG, _SHRINK = 1e150, 1e-150
_EXTRA_ORDERS = 30          # Miller start order: n_max + |z|max + this margin (checked in the tests)
_X_SERIES, _N_SERIES_TERMS = 0.1, 10


def spherical_jn_all(n_max, z, xp=np):
    """[j_0(z), ..., j_{n_max}(z)] for real or complex z of any shape (z = 0 allowed)."""
    z = xp.asarray(z)
    top = max(n_max, 1)                                  # j_1 is needed for the normalisation
    zmax = float(xp.max(xp.abs(z))) if z.size else 0.0
    start = top + int(np.ceil(zmax)) + _EXTRA_ORDERS
    at0 = z == 0
    zs = xp.where(at0, 1.0, z)                           # avoid 1/0; fixed at the end
    up, cur = xp.zeros_like(zs), xp.ones_like(zs)        # j_{n+1}, j_n (unnormalised)
    out = [None] * (top + 1)
    for n in range(start, 0, -1):
        cur, up = (2 * n + 1) / zs * cur - up, cur       # j_{n-1}, j_n
        s = xp.where(xp.abs(cur) > _BIG, _SHRINK, 1.0)   # rescale before overflow
        cur, up = cur * s, up * s
        for i in range(n, top + 1):
            out[i] = out[i] * s
        if n - 1 <= top:
            out[n - 1] = cur
    j0 = xp.sin(zs) / zs
    j1 = (j0 - xp.cos(zs)) / zs
    use0 = xp.abs(out[0]) >= xp.abs(out[1])
    c = xp.where(use0, j0 / xp.where(use0, out[0], 1.0), j1 / xp.where(use0, 1.0, out[1]))
    res = [o * c for o in out[:n_max + 1]]
    res[0] = xp.where(at0, 1.0, res[0])
    for n in range(1, n_max + 1):
        res[n] = xp.where(at0, 0.0, res[n])
    return res


def spherical_yn_all(n_max, x, xp=np):
    """[y_0(x), ..., y_{n_max}(x)] for real x > 0 (upward recurrence)."""
    x = xp.asarray(x)
    y = [-xp.cos(x) / x]
    if n_max >= 1:
        y.append((y[0] - xp.sin(x)) / x)
    for n in range(1, n_max):
        y.append((2 * n + 1) / x * y[n] - y[n - 1])
    return y


def sbj_all(n_max, x, xp=np):
    """[j_n(x) / x^n for n = 0..n_max], real x >= 0, finite at x = 0.

    For x >= 0.1: Miller's j_n divided by x^n. Below 0.1, the Taylor series
        j_n(x) / x^n = sum_k (-x^2/2)^k / (k! (2n+2k+1)!!),   equal to 1/(2n+1)!! at x = 0,
    as before in elyvris_multipoles.core.sbj (ten terms: exact to rounding for x < 0.1)."""
    x = xp.asarray(x, dtype=xp.float64)
    j = spherical_jn_all(n_max, x, xp)
    small = x < _X_SERIES
    xs = xp.where(small, x, 1.0)                         # the series' argument
    xl = xp.where(small, 1.0, x)                         # the formula's argument (no 1/0)
    out = []
    for n in range(n_max + 1):
        term = xp.full_like(x, 1.0 / float(np.prod(np.arange(1, 2 * n + 2, 2))))   # 1/(2n+1)!!
        total = term
        for k in range(1, _N_SERIES_TERMS):
            term = term * (-xs**2 / 2) / (k * (2 * n + 2 * k + 1))
            total = total + term
        out.append(xp.where(small, total, j[n] / xl**n))
    return out
