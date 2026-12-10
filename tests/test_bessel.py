"""elyvris_multipoles._bessel: spherical Bessel functions of all orders at once, on the CPU or the GPU.

They replace SciPy (4 Dec 2026) so that the multipole weights and the Mie fields can be computed
on the GPU. SciPy is the reference here; near the zeros of j_n, 40-digit mpmath decides.

How errors are measured: j_n has zeros, where a relative error means nothing. So the error is
divided by the envelope sqrt(j_n^2 + y_n^2), the size of the oscillation around that point.
"""
import unittest

import numpy as np
from scipy import special

from elyvris_multipoles._backend import backend
from elyvris_multipoles._bessel import sbj_all, spherical_jn_all, spherical_yn_all

GPU = backend() is not np
N = 12
X = np.concatenate([np.linspace(1e-4, 0.1, 200), np.linspace(0.1, 60, 6000)])


def libraries():
    return [np, backend(True)] if GPU else [np]


def host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


class TestRealArgument(unittest.TestCase):
    def test_jn_and_yn_equal_scipy(self):
        """Orders 0-12, x from 1e-4 to 60: |error| / envelope below 1e-13 (measured 8e-15)."""
        for xp in libraries():
            with self.subTest(xp=xp.__name__):
                J = spherical_jn_all(N, xp.asarray(X), xp)
                Y = spherical_yn_all(N, xp.asarray(X), xp)
                for n in range(N + 1):
                    j, y = special.spherical_jn(n, X), special.spherical_yn(n, X)
                    env = np.sqrt(j**2 + y**2)
                    self.assertLess(np.max(np.abs(host(J[n]) - j) / env), 1e-13)
                    self.assertLess(np.max(np.abs(host(Y[n]) - y) / env), 1e-13)

    def test_at_zero(self):
        """j_0(0) = 1, j_n(0) = 0; j_n(x)/x^n at 0 is 1/(2n+1)!!."""
        J = spherical_jn_all(4, np.array([0.0, 1.0]))
        self.assertEqual([float(v[0]) for v in J], [1.0, 0.0, 0.0, 0.0, 0.0])
        g = sbj_all(4, np.array([0.0]))
        for n, dfact in enumerate((1, 3, 15, 105, 945)):
            self.assertAlmostEqual(float(g[n][0]) * dfact, 1.0, places=15)

    def test_near_zeros_of_jn(self):
        """Where SciPy and the recurrence differ most (near zeros of j_n, about 1e-11 relative),
        the recurrence is at least as close to the 40-digit value as SciPy."""
        try:
            import mpmath as mp
        except ImportError:
            self.skipTest("mpmath not installed")
        mp.mp.dps = 40
        x = np.linspace(0.2, 20, 5000)
        g = sbj_all(4, x)
        for n in range(5):
            old = np.sqrt(np.pi / (2 * x)) * special.jv(n + 0.5, x) / x**n
            i = int(np.argmax(np.abs(g[n] - old) / np.abs(old)))
            xv = mp.mpf(float(x[i]))
            exact = float(mp.sqrt(mp.pi / (2 * xv)) * mp.besselj(n + mp.mpf(1) / 2, xv) / xv**n)
            with self.subTest(n=n, x=float(x[i])):
                self.assertLessEqual(abs(g[n][i] - exact), abs(old[i] - exact) * 1.01)


class TestComplexArgument(unittest.TestCase):
    def test_jn_equals_scipy(self):
        """z = m x for absorbing and strongly complex m, orders 0-12: relative error below 1e-12
        (measured 4e-14)."""
        for xp in libraries():
            for m in (4 + 0.05j, 3.5 + 0.05j, 1.5 + 0.5j, 0.2 + 3j):
                with self.subTest(xp=xp.__name__, m=m):
                    z = m * np.linspace(1e-3, 15, 3000)
                    J = spherical_jn_all(N, xp.asarray(z), xp)
                    for n in range(N + 1):
                        ref = special.spherical_jn(n, z)
                        self.assertLess(np.max(np.abs(host(J[n]) - ref) / np.abs(ref)), 1e-12)


if __name__ == "__main__":
    unittest.main()
