"""E3: independent checks and wall-clock comparison (one thread).
 half    : engine against the closed H = 1/2 law of the first version (different formula and code path)
 finite n: exact time-domain laws of T_n under fractional Gaussian noise, n = 250 ... 4000, against the certified limit
 clock   : certified truncation at J = 16384 with adaptive ball quadrature (code/p3) against the contour formula, same machine, same cutoffs
usage: python e3_checks.py half|finite <H>|clock|merge [path of the first version's code folder]"""
import json, math, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from coscert.law import *
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
CUT = {"0.05": 5.4927, "0.10": 7.26035, "0.20": 11.9328, "0.35": 23.4689, "0.50": 45.5261, "0.65": 92.0, "0.80": 227.7, "0.90": 564.47}


def finite_sf(H, n, c):
    """exact P(T_n > c) for fGn: eigenvalues of the time-domain covariance, scalar complex quadrature in double precision"""
    from scipy.linalg import toeplitz, eigh
    k = np.arange(n, dtype=float)
    g = .5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    G = toeplitz(g)
    s1 = G.sum(1)
    v = s1.sum()
    b = np.cumsum(s1 - s1.mean())[:-1] / math.sqrt(v)
    G -= G.mean(0, keepdims=True)
    G = np.cumsum(G, 0)[:-1]
    G -= G.mean(1, keepdims=True)
    G = np.cumsum(G, 1)[:, :-1]
    # T_n = n xbar^2 / (n^-2 sum S_t^2) = Z^2 / (sum S_t^2 / (n v)),  Z = sum u / sqrt(v),  S_t = partial sums of residuals
    lam, Q = eigh((G + G.T) / 2 / (n * v))
    w = (Q.T @ b / math.sqrt(n * v)) ** 2
    lam = np.clip(lam, 0, None)
    k_, phi = 0.02, 0.39
    t = (np.arange(400) + .5) * k_
    q = np.cosh(t + 1j * phi) ** 2
    z = c * q
    L = np.log1p(z[:, None] * lam).sum(1)
    u = 1 - z * (w / (1 + z[:, None] * lam)).sum(1)
    F = np.tanh(t + 1j * phi) * np.exp(-L / 2) / np.sqrt(1 - q * u)
    return 2 * k_ * F.imag.sum() / math.pi


def main():
    cmd = sys.argv[1]
    if cmd == "half":
        sys.path.insert(0, sys.argv[2])
        from p3 import laws
        S = Bridge(arb("0.5"))
        r = [[c, float(S.sf(arb(c)).mid()), float(1 - laws.cdf_T_half_fast(c))] for c in (0.5, 2, 5, 15, 45.5, 100, 150)]
        json.dump(r, open(os.path.join(RES, "E3_half.json"), "w"))
        print(max(abs(a - b) for _, a, b in r), r)
    if cmd == "finite":
        for H in sys.argv[2:]:
            S = Bridge(arb(H), h=32 if float(H) >= .5 else 128, J=1024)
            lim = float(S.sf(arb(CUT[H])).mid())
            f = [[n, finite_sf(float(H), n, CUT[H])] for n in (250, 500, 1000, 2000)]
            json.dump(dict(limit=lim, finite=f, c=CUT[H]), open(os.path.join(RES, f"E3_finite_{H}.json"), "w"))
            print(H, "limit %.8f" % lim, [(n, "%.2e" % (p - lim)) for n, p in f], flush=True)
    if cmd == "clock":
        sys.path.insert(0, sys.argv[2])
        from p3 import certify as cf
        out = {}
        for H, c in (("0.50", 45.5261), ("0.75", 163.284), ("0.95", 1255.25)):
            ctx.prec = 128
            t0 = time.perf_counter()
            O = cf.BridgeSystem(H, 16384)
            t1 = time.perf_counter()
            ev = []
            for _ in range(5):
                t = time.perf_counter()
                co = O.cdf_T_certified_quad(c)              # its fastest certified route (adaptive quadrature)
                ev.append(time.perf_counter() - t)
            ctx.prec = 100
            t2 = time.perf_counter()
            S = Bridge(arb(H))
            t3 = time.perf_counter()
            en = []
            for _ in range(20):
                t = time.perf_counter()
                p = S.sf(arb(c))
                en.append(time.perf_counter() - t)
            out[H] = dict(c=c, old_setup=t1 - t0, old_eval=sorted(ev)[2], old_width=co["hi"] - co["lo"], old_lo=1 - co["hi"], old_hi=1 - co["lo"],
                          new_setup=t3 - t2, new_eval=sorted(en)[10], new_width=2 * float(p.rad()), new_mid=float(p.mid()))
            print(H, out[H], flush=True)
        json.dump(out, open(os.path.join(RES, "E3_clock.json"), "w"), indent=1)


main()
