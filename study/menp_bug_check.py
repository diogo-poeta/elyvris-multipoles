"""Check of MENP code errors on MENP's own demo data (study script, not package code).

1. A faithful NumPy/CuPy port of MENP exactME.m and toroidalME.m (same formulas, same trapz),
   with a switch for the Q^m_xz line. Port check: x-polarised demo data vs MENP's own CSV output.
2. Rotation test: rotate the whole field and index data by 90 degrees about an axis.
   Cross-sections are sums of |components|^2, so a correct code must give the same numbers
   (to round-off). Any difference is a code error, whatever the physics or the mesh quality.
Units: SI (x, y, z in m, f in Hz). Cross-sections printed in nm^2. float64 / complex128.
"""
import sys
import numpy as np
import scipy.special as sp

try:
    import cupy as xp
    xp.cuda.runtime.getDeviceCount()
    GPU = True
except Exception:  # GPU not available: fall back to NumPy
    xp, GPU = np, False

c = 299792458.0
eps0 = 8.854187817e-12


def trapz3(F, x, y, z):
    """MENP trapz4Dto1D: integrate over the first three axes, keep frequency."""
    return xp.trapezoid(xp.trapezoid(xp.trapezoid(F, x, axis=0), y, axis=0), z, axis=0)


def setup(d):
    x, y, z, f = (xp.asarray(d[k].ravel()) for k in "xyzf")
    X, Y, Z, F = xp.meshgrid(x, y, z, f, indexing="ij")
    E = [xp.asarray(d[k]) for k in ("Ex", "Ey", "Ez")]
    n = [xp.asarray(d[k]) for k in ("n_x", "n_y", "n_z")]
    J = [-1j * 2 * np.pi * F * eps0 * (nn**2 - 1) * EE for nn, EE in zip(n, E)]  # E2J.m
    rJ = X * J[0] + Y * J[1] + Z * J[2]
    rr = X**2 + Y**2 + Z**2
    rxJ = [Y * J[2] - Z * J[1], Z * J[0] - X * J[2], X * J[1] - Y * J[0]]
    om = 2 * np.pi * f
    k = om / c
    return dict(x=x, y=y, z=z, f=f, R=[X, Y, Z], F=F, J=J, rJ=rJ, rr=rr, rxJ=rxJ, om=om, k=k)


def qm_tensor(s, w, fix_qm):
    """Q^m integrand pairs; MENP's xz line is x*(rxJ)_z + x*(rxJ)_z."""
    R, M = s["R"], s["rxJ"]
    out = {}
    for a in range(3):
        for b in range(3):
            if (a, b) == (0, 2) and not fix_qm:
                integrand = R[0] * M[2] + R[0] * M[2]          # MENP exactME.m:128, toroidalME.m:140
            else:
                integrand = R[a] * M[b] + R[b] * M[a]
            out[a, b] = trapz3(integrand * w, s["x"], s["y"], s["z"])
    return out


def sbj(n, kr):
    """j_n(kr)/(kr)^n as MENP computes it (sqrt(pi/2x) J_{n+1/2}(x) / x^n); NaN at x = 0 like MATLAB."""
    kr_cpu = xp.asnumpy(kr) if GPU else kr
    with np.errstate(all="ignore"):
        v = np.sqrt(np.pi / (2 * kr_cpu)) * sp.jv(n + 0.5, kr_cpu) / kr_cpu**n
    return xp.asarray(v)


def exact_me(s, fix_qm):
    X, Y, Z = s["R"]
    J, rJ, rr, M = s["J"], s["rJ"], s["rr"], s["rxJ"]
    k4 = 2 * np.pi * s["F"] / c
    kr = k4 * xp.sqrt(rr)
    g0, g1, g2, g3 = (sbj(n, kr) for n in range(4))
    om, k = s["om"], s["k"]
    tz = lambda A: trapz3(A, s["x"], s["y"], s["z"])  # noqa: E731
    R = [X, Y, Z]
    p = [-1 / (1j * om) * (tz(J[a] * g0) + k**2 / 2 * tz((3 * rJ * R[a] - rr * J[a]) * g2)) for a in range(3)]
    m = [1.5 * tz(M[a] * g1) for a in range(3)]
    Qe = []
    for a in range(3):
        for b in range(3):
            S = R[a] * J[b] + R[b] * J[a]
            d = 1.0 if a == b else 0.0
            t1 = (3 * S - 2 * rJ * d) * g1
            t2 = (5 * R[a] * R[b] * rJ - rr * S - rr * rJ * d) * g3
            Qe.append(-3 / (1j * om) * (tz(t1) + 2 * k**2 * tz(t2)))
    Qm = [15 * v for v in qm_tensor(s, g2, fix_qm).values()]
    const = k**4 / (6 * np.pi * eps0**2)
    sq = lambda L: sum(xp.abs(v) ** 2 for v in L)  # noqa: E731
    Cp, Cm = const * sq(p), const * sq(m) / c**2
    CQe, CQm = const / 120 * k**2 * sq(Qe), const / 120 * (k / c) ** 2 * sq(Qm)
    return dict(Cp=Cp, Cm=Cm, CQe=CQe, CQm=CQm, Csum=Cp + Cm + CQe + CQm)


def toroidal_me(s, fix_qm):
    X, Y, Z = s["R"]
    J, rJ, rr, M = s["J"], s["rJ"], s["rr"], s["rxJ"]
    om, k = s["om"], s["k"]
    tz = lambda A: trapz3(A, s["x"], s["y"], s["z"])  # noqa: E731
    R = [X, Y, Z]
    p = [-1 / (1j * om) * tz(J[a]) for a in range(3)]
    T = [1 / (10 * c) * tz(rJ * R[a] - 2 * rr * J[a]) for a in range(3)]
    pT = [p[a] + 1j * k * T[a] for a in range(3)]
    m = [0.5 * tz(M[a]) for a in range(3)]
    Qe = []
    for a in range(3):
        for b in range(3):
            S = R[a] * J[b] + R[b] * J[a]
            d = 1.0 if a == b else 0.0
            Qe.append(-1 / (1j * om) * (tz(3 * S - 2 * rJ * d)
                                        + k**2 / 14 * tz(4 * R[a] * R[b] * rJ - 5 * rr * S + 2 * rr * rJ * d)))
    Qm = list(qm_tensor(s, 1.0, fix_qm).values())
    const = k**4 / (6 * np.pi * eps0**2)
    sq = lambda L: sum(xp.abs(v) ** 2 for v in L)  # noqa: E731
    Cp, CT, CpT = const * sq(p), const * k**2 * sq(T), const * sq(pT)
    Cm, CQe, CQm = const * sq(m) / c**2, const / 120 * k**2 * sq(Qe), const / 120 * (k / c) ** 2 * sq(Qm)
    return dict(Cp=Cp, CT=CT, Cm=Cm, CQe=CQe, CQm=CQm, Csum=CpT + Cm + CQe + CQm, CpT=CpT)


def rotate(d, axis):
    """Rotate field and index data by +90 deg about `axis` (needs equal symmetric grids on the two
    other axes). New A'(r) = R A(R^-1 r) for vectors."""
    a, b = {"z": (0, 1), "x": (1, 2), "y": (2, 0)}[axis]
    ga, gb = d["xyz"[a]].ravel(), d["xyz"[b]].ravel()
    assert np.allclose(ga, gb) and np.allclose(ga, -ga[::-1]), "grid not symmetric/equal"

    def rot_scalar(A):  # A'[.., i_a, .., i_b] = A[.., i_b, .., N-1-i_a]
        B = np.flip(A, axis=b)
        return np.swapaxes(B, a, b)

    out = dict(d)
    Es = [d["Ex"], d["Ey"], d["Ez"]]
    Ns = [d["n_x"], d["n_y"], d["n_z"]]
    Er = [rot_scalar(v) for v in Es]
    Nr = [rot_scalar(v) for v in Ns]
    newE, newN = list(Er), list(Nr)
    # vector components: e_a -> e_b, e_b -> -e_a
    newE[b], newE[a] = Er[a], -Er[b]
    newN[b], newN[a] = Nr[a], Nr[b]
    out["Ex"], out["Ey"], out["Ez"] = newE
    out["n_x"], out["n_y"], out["n_z"] = newN
    return out


def nm2(v):
    return (xp.asnumpy(v) if GPU else v) * 1e18


def main(sphere, disk, sphere_csv, disk_csv):
    print("GPU (CuPy):", GPU)
    ds = dict(np.load(sphere))
    dd = dict(np.load(disk))
    for name, d in (("sphere", ds), ("disk", dd)):
        print(f"{name}: grid {d['Ex'].shape}, origin on grid: "
              f"{all(np.any(np.isclose(d[a].ravel(), 0, atol=1e-15)) for a in 'xyz')}")

    # ---- 1. port check against MENP's own CSV output
    s = setup(ds)
    ex = exact_me(s, fix_qm=False)
    ref = np.loadtxt(sphere_csv, delimiter=",")
    keys = ["Cp", "Cm", "CQe", "CQm", "Csum"]
    print("\n[1] exactME port vs MENP demo_exact.csv (sphere, x-pol): max relative difference per column")
    for i, kk in enumerate(keys):
        ours = nm2(ex[kk]) * 1e-18
        print(f"   {kk:5s} {np.max(np.abs(ours - ref[:, i + 1]) / np.abs(ref[:, i + 1])):.1e}")
    sd = setup(dd)
    tor = toroidal_me(sd, fix_qm=False)
    ref = np.loadtxt(disk_csv, delimiter=",")
    print("[1] toroidalME port vs MENP demo_toroidal.csv (disk, x-pol):")
    for i, kk in enumerate(["Cp", "CT", "Cm", "CQe", "CQm", "Csum"]):
        ours = nm2(tor[kk]) * 1e-18
        print(f"   {kk:5s} {np.max(np.abs(ours - ref[:, i + 1]) / np.abs(ref[:, i + 1])):.1e}")

    # ---- 2. rotation test
    def rot_report(label, d, fn, axes):
        base_bug = fn(setup(d), fix_qm=False)
        base_fix = fn(setup(d), fix_qm=True)
        lam = c / d["f"].ravel() * 1e9
        for ax in axes:
            r = rotate(d, ax)
            bug = fn(setup(r), fix_qm=False)
            fix = fn(setup(r), fix_qm=True)
            print(f"\n[2] {label}: rotate 90 deg about {ax}. Max relative change of each cross-section")
            print("    (a correct code gives ~1e-15). MENP as written | with Q^m_xz corrected:")
            for kk in base_bug:
                rb = np.max(np.abs(nm2(bug[kk]) - nm2(base_bug[kk])) / np.abs(nm2(base_bug[kk])))
                rf = np.max(np.abs(nm2(fix[kk]) - nm2(base_fix[kk])) / np.abs(nm2(base_fix[kk])))
                print(f"    {kk:5s} {rb:9.2e} | {rf:9.2e}")
            # where it matters most: C_Qm of the rotated (y-pol) case, bug vs fix, vs total
            qb, qf, tot = nm2(bug["CQm"]), nm2(fix["CQm"]), nm2(fix["Csum"])
            i = np.argmax(np.abs(qb - qf))
            print(f"    worst wavelength {lam[i]:.0f} nm: C_Qm MENP {qb[i]:.3g} nm^2 vs correct {qf[i]:.3g} nm^2 "
                  f"(total {tot[i]:.3g} nm^2; error = {abs(qb[i]-qf[i])/tot[i]*100:.2g} % of total)")
            if "CpT" in fix:
                j = np.argmin(nm2(fix["CpT"]))
                print(f"    at the ED dip ({lam[j]:.0f} nm): C_D {nm2(fix['CpT'])[j]:.3g}, "
                      f"C_Qm MENP {qb[j]:.3g} vs correct {qf[j]:.3g} nm^2")

    axes_s = [a for a in "zxy" if True]
    rot_report("sphere, exactME", ds, exact_me, axes_s)
    rot_report("sphere, toroidalME", ds, toroidal_me, ["z"])
    rot_report("disk, toroidalME", dd, toroidal_me, ["z"])


if __name__ == "__main__":
    main(*sys.argv[1:5])
